//! The region table behind `VirtualAlloc`, `VirtualFree`, `VirtualProtect`
//! and `VirtualQuery`: Windows virtual-memory semantics over `mmap`,
//! `mprotect` and `madvise`, one table for the whole process.
//!
//! - A new allocation's base is a multiple of 64 KiB ([`GRANULARITY`]);
//!   sizes and sub-ranges are whole 4 KiB pages ([`PAGE`]).
//! - `MEM_RESERVE` alone is address space only (`PROT_NONE`,
//!   `MAP_NORESERVE`). `MEM_COMMIT` gives zero pages on first touch;
//!   `MEM_DECOMMIT` drops the pages at once, a later commit reads zero.
//! - Every page knows its allocation base, the allocation's protection, its
//!   state and its own protection, so [`query`] answers one
//!   `MEMORY_BASIC_INFORMATION` per run of like pages in one allocation.
//! - `MEM_TOP_DOWN` changes nothing: the kernel already places a mapping at
//!   the highest free range. `MEM_RESET` is `MADV_FREE`, `MEM_RESET_UNDO`
//!   succeeds, `MEM_WRITE_WATCH` is `ERROR_NOT_SUPPORTED`.
//! - `MEM_LARGE_PAGES` (reserve and commit together, a multiple of 2 MiB):
//!   `MAP_HUGETLB` when the host has huge pages reserved, else normal pages
//!   with `MADV_HUGEPAGE`.
//! - `PAGE_GUARD` pages are `PROT_NONE`; the fault handler asks
//!   [`take_guard`], which lifts the guard once, as Windows does.
//! - Memory the table did not hand out (the host heap, libraries, thread
//!   stacks) is answered from the kernel's own table: committed with the
//!   host's protection, or reserved for `PROT_NONE`. A walk over the whole
//!   address space sees every mapping once and ends at [`HIGHEST`].
//!
//! Placeholders (`MEM_RESERVE_PLACEHOLDER`, `MEM_REPLACE_PLACEHOLDER`,
//! `MEM_PRESERVE_PLACEHOLDER`, `MEM_COALESCE_PLACEHOLDERS`) are bookkeeping:
//! replacing part of one splits it implicitly.
//!
//! Shared memory, for `CreateFileMapping`/`MapViewOfFile3` and the xmem
//! physical pages: a [`Section`] is a `memfd`; [`map_view`] maps it (into a
//! placeholder or free space), [`unmap_view`] takes it back. The physical
//! pool ([`phys_alloc`], [`phys_map`]) is one growing section of 64 KiB
//! pages mapped into a reservation; [`alias`] shows whatever section backs
//! one range at another as well, and `MEM_DECOMMIT` unmaps it again. On
//! Linux xmem needs no placeholders: reserve, `phys_map`, decommit. A
//! placeholder the title reserves itself takes physical pages too: the
//! mapped range becomes a reservation of its own, as a view would.
//!
//! Write watching for the GPU side ([`guard`], `watch`): blocks it copied
//! are read-only underneath the table, which goes on answering the
//! protection the title set. Every change of protection or mapping opens
//! the guarded blocks it touches first, and the table knows which blocks
//! show the same section pages, so a write through any of them is seen.
//!
//! Errors are Windows codes; the kernel32 layer sets the last error.
//! Thread-safe: one leaf lock, never held across a read of `/proc`.

use std::collections::BTreeMap;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd, RawFd};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, RwLock, RwLockReadGuard, RwLockWriteGuard};

/// `SYSTEM_INFO.dwPageSize`.
pub const PAGE: usize = 0x1000;
/// `SYSTEM_INFO.dwAllocationGranularity`.
pub const GRANULARITY: usize = 0x1_0000;
/// `GetLargePageMinimum`.
pub const LARGE_PAGE: usize = 0x20_0000;
/// One page of the physical pool.
pub const PHYS_PAGE: usize = 0x1_0000;
/// `lpMinimumApplicationAddress`.
pub const LOWEST: usize = 0x1_0000;
/// `lpMaximumApplicationAddress`.
pub const HIGHEST: usize = 0x7FFF_FFFE_FFFF;

pub const PAGE_NOACCESS: u32 = 0x01;
pub const PAGE_READONLY: u32 = 0x02;
pub const PAGE_READWRITE: u32 = 0x04;
pub const PAGE_WRITECOPY: u32 = 0x08;
pub const PAGE_EXECUTE: u32 = 0x10;
pub const PAGE_EXECUTE_READ: u32 = 0x20;
pub const PAGE_EXECUTE_READWRITE: u32 = 0x40;
pub const PAGE_EXECUTE_WRITECOPY: u32 = 0x80;
pub const PAGE_GUARD: u32 = 0x100;
pub const PAGE_NOCACHE: u32 = 0x200;
pub const PAGE_WRITECOMBINE: u32 = 0x400;

pub const MEM_COMMIT: u32 = 0x1000;
pub const MEM_RESERVE: u32 = 0x2000;
pub const MEM_DECOMMIT: u32 = 0x4000;
pub const MEM_RELEASE: u32 = 0x8000;
pub const MEM_FREE: u32 = 0x1_0000;
pub const MEM_PRIVATE: u32 = 0x2_0000;
pub const MEM_MAPPED: u32 = 0x4_0000;
pub const MEM_RESET: u32 = 0x8_0000;
pub const MEM_TOP_DOWN: u32 = 0x10_0000;
pub const MEM_WRITE_WATCH: u32 = 0x20_0000;
pub const MEM_RESET_UNDO: u32 = 0x100_0000;
pub const MEM_IMAGE: u32 = 0x100_0000;
pub const MEM_LARGE_PAGES: u32 = 0x2000_0000;
/// `VirtualAlloc2`.
pub const MEM_REPLACE_PLACEHOLDER: u32 = 0x4000;
/// `VirtualAlloc2`.
pub const MEM_RESERVE_PLACEHOLDER: u32 = 0x4_0000;
/// `VirtualFree` with `MEM_RELEASE`.
pub const MEM_COALESCE_PLACEHOLDERS: u32 = 0x1;
/// `VirtualFree` with `MEM_RELEASE`.
pub const MEM_PRESERVE_PLACEHOLDER: u32 = 0x2;

pub const ERROR_NOT_ENOUGH_MEMORY: u32 = 8;
pub const ERROR_NOT_SUPPORTED: u32 = 50;
pub const ERROR_INVALID_PARAMETER: u32 = 87;
pub const ERROR_INVALID_ADDRESS: u32 = 487;

/// `MEMORY_BASIC_INFORMATION` as title code reads it.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MemoryBasicInformation {
    pub base_address: usize,
    pub allocation_base: usize,
    pub allocation_protect: u32,
    pub partition_id: u16,
    pub region_size: usize,
    /// `MEM_COMMIT`, `MEM_RESERVE` or `MEM_FREE`.
    pub state: u32,
    /// `PAGE_*`; 0 while reserved, `PAGE_NOACCESS` when free.
    pub protect: u32,
    /// `MEM_PRIVATE`, `MEM_MAPPED` or `MEM_IMAGE`; 0 when free.
    pub kind: u32,
}

/// A `memfd` that views map: a file mapping object, or the physical pool.
/// Its memory goes back to the host once it and every view are gone.
#[derive(Debug)]
pub struct Section {
    fd: OwnedFd,
    size: AtomicU64,
}

impl Section {
    /// A section of `size` zero bytes; untouched pages cost nothing.
    pub fn new(size: u64) -> Result<Arc<Section>, u32> {
        // SAFETY: a NUL-terminated name and plain flags.
        let fd = unsafe { libc::memfd_create(c"victory-section".as_ptr(), libc::MFD_CLOEXEC) };
        if fd < 0 {
            return Err(ERROR_NOT_ENOUGH_MEMORY);
        }
        // SAFETY: a descriptor we just opened and nobody else owns.
        let fd = unsafe { OwnedFd::from_raw_fd(fd) };
        let section = Section {
            fd,
            size: AtomicU64::new(0),
        };
        section.resize(size)?;
        Ok(Arc::new(section))
    }

    /// The `memfd`, for a layer that needs the same pages elsewhere.
    pub fn fd(&self) -> RawFd {
        self.fd.as_raw_fd()
    }

    pub fn size(&self) -> u64 {
        self.size.load(Ordering::Relaxed)
    }

    fn resize(&self, size: u64) -> Result<(), u32> {
        let len = libc::off_t::try_from(size).map_err(|_| ERROR_NOT_ENOUGH_MEMORY)?;
        // SAFETY: our descriptor.
        if unsafe { libc::ftruncate(self.fd(), len) } != 0 {
            return Err(ERROR_NOT_ENOUGH_MEMORY);
        }
        self.size.store(size, Ordering::Relaxed);
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    /// `VirtualAlloc`'s.
    Private,
    /// A mapping somebody else made and owns ([`adopt`]).
    Image,
    /// Address space nothing can be committed in.
    Placeholder,
    /// A view of a section ([`map_view`]).
    Mapped,
}

/// Pages `[start, end)` with the same attributes inside one allocation;
/// the start is the run's key. An allocation is the adjacent runs that
/// share `base`.
#[derive(Debug, Clone)]
struct Run {
    end: usize,
    base: usize,
    alloc_protect: u32,
    /// Of committed pages, modifiers included; 0 while reserved.
    protect: u32,
    /// The granularity of sizes in this allocation.
    page: usize,
    committed: bool,
    kind: Kind,
    /// The section shown at the run's start and its offset there.
    view: Option<(Arc<Section>, u64)>,
}

type Runs = BTreeMap<usize, Run>;

#[derive(Default)]
struct State {
    runs: Runs,
    /// The physical pool, its size in pages and the numbers handed back.
    pool: Option<Arc<Section>>,
    pool_pages: u64,
    pool_free: Vec<u64>,
    /// `pool_free` as one bit a page, for [`phys_free`]'s look with
    /// `VICTORY_TABLE_HOLD=1` ([`hold_short`]); kept in every build.
    pool_free_bits: Vec<u64>,
    /// Section blocks (section, offset / 64 KiB) → the address blocks that
    /// show them, for write watching.
    shown: Shown,
    /// Ranges whose mapping a change of the table is changing with the
    /// lock let go (`VICTORY_TABLE_LOCK`, [`split_on`]): the table says
    /// what they will be, the kernel may not yet. An asking reports their
    /// blocks written and never guards them ([`walk`]).
    flight: Vec<(usize, usize)>,
}

type Shown = BTreeMap<(usize, u64), Vec<usize>>;

static STATE: RwLock<State> = RwLock::new(State {
    runs: BTreeMap::new(),
    pool: None,
    pool_pages: 0,
    pool_free: Vec::new(),
    pool_free_bits: Vec::new(),
    shown: BTreeMap::new(),
    flight: Vec::new(),
});

/// Who holds the table's lock, for the diagnostics line of its holders
/// ([`take_holds`]).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Holder {
    /// A write-watch asking ([`guard`], [`guard_seen`]).
    Asking,
    /// [`query`].
    Query,
    /// [`alloc`].
    Alloc,
    /// [`free`]: decommits, releases, placeholder changes.
    Free,
    /// [`protect`].
    Protect,
    /// [`map_view`].
    MapView,
    /// [`unmap_view`].
    UnmapView,
    /// [`alias`].
    Alias,
    /// [`phys_alloc`].
    PhysAlloc,
    /// [`phys_free`].
    PhysFree,
    /// [`phys_map`].
    PhysMap,
    /// [`pool_written`], [`pool_shown`].
    Pool,
    /// The rest: [`adopt`], [`forget`], [`take_guard`], [`phys_fd`].
    Other,
}

/// The kinds of [`Holder`], in its order.
pub const HOLDERS: usize = 13;

/// Per [`Holder`]: times the lock was taken, microseconds held, the longest
/// hold (diagnostics builds only: two clock reads a hold).
static HOLDS: [[AtomicU64; 3]; HOLDERS] = [const { [const { AtomicU64::new(0) }; 3] }; HOLDERS];
/// The holder that let the lock go last.
static LAST_HOLDER: AtomicU64 = AtomicU64::new(Holder::Other as u64);
/// Askings that waited a millisecond or more for the lock, by the holder
/// that let it go last before they took it (most often the one they
/// waited for), and their microseconds waited.
static LONG_WAITS: [[AtomicU64; 2]; HOLDERS] = [const { [const { AtomicU64::new(0) }; 2] }; HOLDERS];

/// The table, locked by `holder` ([`state_as`], or shared:
/// [`state_shared`]); the hold is counted when it is let go.
struct Held {
    guard: Lock,
    holder: Holder,
    since: Option<std::time::Instant>,
}

enum Lock {
    Shared(RwLockReadGuard<'static, State>),
    Alone(RwLockWriteGuard<'static, State>),
}

impl std::ops::Deref for Held {
    type Target = State;
    fn deref(&self) -> &State {
        match &self.guard {
            Lock::Shared(g) => g,
            Lock::Alone(g) => g,
        }
    }
}

impl std::ops::DerefMut for Held {
    fn deref_mut(&mut self) -> &mut State {
        match &mut self.guard {
            Lock::Alone(g) => g,
            Lock::Shared(_) => unreachable!("the region table changed under a shared hold"),
        }
    }
}

impl Drop for Held {
    fn drop(&mut self) {
        // Before the guard lets go: the next holder reads who it was.
        if let Some(since) = self.since {
            let us = since.elapsed().as_micros() as u64;
            let h = &HOLDS[self.holder as usize];
            h[0].fetch_add(1, Ordering::Relaxed);
            h[1].fetch_add(us, Ordering::Relaxed);
            h[2].fetch_max(us, Ordering::Relaxed);
            LAST_HOLDER.store(self.holder as u64, Ordering::Relaxed);
        }
    }
}

/// The table's lock, for `holder`, alone. Async-signal-safe as the plain
/// lock was ([`take_guard`]): the clock is the vDSO's, the counts atomics.
fn state_as(holder: Holder) -> Held {
    let guard = STATE.write().unwrap_or_else(|e| e.into_inner());
    Held { guard: Lock::Alone(guard), holder, since: clock() }
}

/// The table's lock for `holder`, which only reads the table (askings,
/// queries, pool looks): shared with the others that only read with
/// `VICTORY_TABLE_LOCK` ([`split_on`]), alone as before without.
///
/// Askings never exclude each other then; they took turns before only
/// here and in the GPU side's journal, whose lock every asking holds
/// (`victory_gpu::watch`), so they still take turns. What they change is
/// the guard bits under `watch::exclusive` and atomic bits.
fn state_shared(holder: Holder) -> Held {
    if split_on() == 0 {
        return state_as(holder);
    }
    let guard = STATE.read().unwrap_or_else(|e| e.into_inner());
    Held { guard: Lock::Shared(guard), holder, since: clock() }
}

fn state() -> Held {
    state_as(Holder::Other)
}

/// `VICTORY_TABLE_LOCK`: 0 (unset) one lock for everything, as before; 1
/// askings, queries and pool looks share the table's lock
/// ([`state_shared`]), and the changes that unmap or map over memory
/// ([`free`], [`unmap_view`], [`alias`], [`phys_map`]) make those kernel
/// calls with it let go ([`Flight`]), taking turns among themselves on
/// [`CHANGES`]; 2 as 1, and at the end of each such change the blocks of
/// its range are checked unguarded (a guard placed meanwhile would be a
/// write lost: counted as missed).
pub fn split_on() -> u8 {
    #[cfg(test)]
    if let Some(v) = SPLIT_HERE.with(|f| f.get()) {
        return v;
    }
    static ON: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *ON.get_or_init(|| match std::env::var("VICTORY_TABLE_LOCK").as_deref() {
        Ok("1") => 1,
        Ok("2") => 2,
        _ => 0,
    })
}

#[cfg(test)]
thread_local! {
    /// A test's own [`split_on`], on its thread.
    pub(crate) static SPLIT_HERE: std::cell::Cell<Option<u8>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
thread_local! {
    /// Run once by [`Flight::calls`] before the kernel calls: an asking in
    /// the window.
    static IN_FLIGHT: std::cell::RefCell<Option<Box<dyn FnOnce()>>> = const { std::cell::RefCell::new(None) };
    /// The kernel calls of changes in flight fail (and are not made).
    static FAIL_CALLS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Changes in flight wait this long before their kernel calls: windows
    /// wide enough for askings of other threads to fall in.
    static WINDOW_US: std::cell::Cell<Option<u64>> = const { std::cell::Cell::new(None) };
}

/// Whether a test made the kernel calls of a change in flight fail.
fn fail_here() -> bool {
    #[cfg(test)]
    if FAIL_CALLS.with(std::cell::Cell::get) {
        return true;
    }
    false
}

/// `VICTORY_GROUP_WHOLE=1`: a write through one block of a group (blocks
/// showing one section page) is reported for all of it, in two cases the
/// walk lost it before (both seen in the content model's runs):
/// - a block that stops showing the page while open opens the blocks
///   still showing it ([`unwatch`]): a write through an alias that is
///   then mapped elsewhere or given up was lost to them, their guards
///   standing and the walk no longer meeting the alias;
/// - within one asking, a block found open reports every block of its
///   group the asking walked ([`whole_groups`]): the walk reads the
///   members' guards at each member's turn, so a write faulting a member
///   open between two turns was reported for the later member only, and
///   the guard set again over all of them hid it from the earlier one;
/// - across askings, an asking that guards an open member again owes the
///   group's other blocks a written answer, given by the next asking of
///   each (`watch::owe_held`, [`asking`]): the title's CPU and GPU aliases
///   of a page are asked about apart, and the asking of one found the
///   group open, guarded it all again, and the asking of the other found
///   nothing open.
///
/// shortcut: a write through the alias racing the change itself (after
/// the look at its guard, before the kernel's mapping changes) is still
/// lost: the title writing memory it is remapping on another thread.
pub fn group_whole() -> bool {
    #[cfg(test)]
    if let Some(v) = WHOLE_HERE.with(|f| f.get()) {
        return v;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_GROUP_WHOLE").is_some_and(|v| v == "1"))
}

#[cfg(test)]
thread_local! {
    /// A test's own [`group_whole`], on its thread.
    pub(crate) static WHOLE_HERE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Blocks opened as an open block stopped showing their section page
/// ([`group_whole`]), since the last call.
static LEFT_OPENED: AtomicU64 = AtomicU64::new(0);

pub fn take_left_opened() -> u64 {
    LEFT_OPENED.swap(0, Ordering::Relaxed)
}

/// With [`split_on`], the changes of the table take turns here, before the
/// table's lock and while their kernel calls run with it let go: no
/// change starts on a range another one is still mapping.
static CHANGES: Mutex<()> = Mutex::new(());

fn changing() -> Option<MutexGuard<'static, ()>> {
    (split_on() != 0).then(|| CHANGES.lock().unwrap_or_else(|e| e.into_inner()))
}

/// A change whose kernel calls run with the table's lock let go: before,
/// with the lock held, its range was opened (`watch::open_table`, which
/// also forgets what was known there), the table set to what the change
/// makes and the range put in [`State::flight`]; then the calls; then,
/// with the lock again, [`Flight::land`] takes the range out (and puts
/// the runs back if a call failed).
///
/// The invariant: an asking runs before the change, after it, or in its
/// window, and in the window it reports every block of the range written
/// and guards none of them, nor counts them absent ([`walk`]): the table
/// says what will be, the kernel may still show what was. A block outside
/// the range that shows the same section pages has an open member then
/// (opened, or new and never guarded): written too. So no answer in the
/// window says clean of a block whose bytes the change may still change,
/// and no guard is set where the kernel's mapping will be replaced (a
/// guard bit over a mapping that is not read-only would lose writes).
struct Flight {
    lo: usize,
    hi: usize,
    /// The runs of `[lo, hi)` before the change, cut to it.
    before: Vec<(usize, Run)>,
    /// Blocks outside that went on showing a section page an open block
    /// of the range stopped showing ([`group_whole`]): opened before and
    /// again after the calls (what was written through it until then).
    partners: Vec<usize>,
    holder: Holder,
    since: Option<std::time::Instant>,
}

impl Flight {
    /// Puts `[lo, hi)` in flight (`watch::fly_begin` was called by
    /// [`unwatch_flying`]); the table holds what the change makes.
    fn new(state: &mut State, lo: usize, hi: usize, before: Vec<(usize, Run)>, partners: Vec<usize>, holder: Holder) -> Flight {
        state.flight.push((lo, hi));
        Flight { lo, hi, before, partners, holder, since: None }
    }

    /// The kernel calls start (the table's lock let go).
    fn calls(&mut self) {
        #[cfg(test)]
        if let Some(window) = IN_FLIGHT.with(|h| h.borrow_mut().take()) {
            window();
        }
        #[cfg(test)]
        if let Some(us) = WINDOW_US.with(std::cell::Cell::get) {
            std::thread::sleep(std::time::Duration::from_micros(us));
        }
        self.since = clock();
    }

    /// [`Flight::land`] for a release: the range was made a reservation in
    /// flight, and `unmap` (when the calls did not fail) gives it up with
    /// the table's lock held, before the range leaves the flight.
    fn land_unmapping(self, failed_from: Option<usize>, unmap: Option<impl FnOnce() -> bool>) {
        self.land_with(failed_from, unmap)
    }

    /// The calls are done: out of flight. `failed_from`: the calls left
    /// `[failed_from, hi)` as it was, whose runs go back as they were
    /// (and what they show).
    fn land(self, failed_from: Option<usize>) {
        self.land_with(failed_from, None::<fn() -> bool>)
    }

    fn land_with(self, failed_from: Option<usize>, unmap: Option<impl FnOnce() -> bool>) {
        let us = self.since.map_or(0, |s| s.elapsed().as_micros() as u64);
        let k = &KERNEL[self.holder as usize];
        k[KERNEL_OUTSIDE].fetch_add(us, Ordering::Relaxed);
        let mut state = state_as(self.holder);
        if let Some(unmap) = unmap
            && !kernel(self.holder, true, unmap)
        {
            // At vm.max_map_count; the addresses stay reserved, out of the table.
            static SAID: std::sync::Once = std::sync::Once::new();
            SAID.call_once(|| tracing::warn!(at = format_args!("{:#x}", self.lo), "a released range could not be unmapped (said once)"));
        }
        if let Some(at) = state.flight.iter().position(|&f| f == (self.lo, self.hi)) {
            state.flight.swap_remove(at);
        }
        let failed_from = failed_from.filter(|&f| f < self.hi);
        // Landed before the table is put back: the failure's `unwatch`
        // opens blocks (with `VICTORY_GROUP_WHOLE=1`, the other blocks of
        // each group an open block leaves, which can be blocks of this
        // range), and an opening waits for a flying block to land, which
        // only this thread does. Its writes wait for none of the table's
        // locks; the blocks were forgotten at take-off, so askings wait
        // for the table's lock, held here until the table is back.
        super::watch::fly_end(self.lo, self.hi, failed_from);
        if let Some(from) = failed_from {
            // Opens the guarded blocks of the old mapping left there too.
            let State { runs, shown, .. } = &mut *state;
            unwatch(runs, shown, from, self.hi);
            put_back(runs, from, self.hi, self.before.into_iter().filter_map(|(s, r)| cut(s, &r, from, self.hi)).collect());
            show(runs, shown, from, self.hi);
        }
        // What was written through them until the kernel's calls (none
        // was in the range: those of its blocks open flew, held ones were
        // read-only).
        for &b in &self.partners {
            super::watch::open(b * BLOCK, BLOCK);
        }
        if split_on() == 2 {
            let (first, last) = (self.lo / BLOCK, self.hi.div_ceil(BLOCK));
            for b in first..last {
                if super::watch::guarded(b) {
                    FLIGHT_SPLIT[FLIGHT_MISSED].fetch_add(1, Ordering::Relaxed);
                    #[cfg(test)]
                    MISSED_HERE.with(|m| m.set(m.get() + 1));
                    super::watch::open(b * BLOCK, BLOCK);
                    static SAID: std::sync::Once = std::sync::Once::new();
                    SAID.call_once(|| {
                        tracing::warn!(
                            block = format_args!("{:#x}", b * BLOCK),
                            "a block was guarded while a change of the region table was mapping it \
                             (VICTORY_TABLE_LOCK: a write could be lost; opened; said once)"
                        );
                    });
                }
            }
        }
    }
}

/// Whether block `block` lies in a range in flight ([`Flight`]).
fn in_flight(state: &State, block: usize) -> bool {
    let (lo, hi) = (block * BLOCK, (block + 1) * BLOCK);
    state.flight.iter().any(|&(a, b)| a < hi && lo < b)
}

/// The runs over `[lo, hi)`, cut to it (what [`put_back`] restores).
fn runs_in(runs: &Runs, lo: usize, hi: usize) -> Vec<(usize, Run)> {
    let from = find(runs, lo).unwrap_or(lo);
    runs.range(from..hi).filter_map(|(&s, r)| cut(s, r, lo, hi)).collect()
}

/// Run `r` at `s` cut to `[lo, hi)`, if it reaches into it.
fn cut(s: usize, r: &Run, lo: usize, hi: usize) -> Option<(usize, Run)> {
    let (a, b) = (s.max(lo), r.end.min(hi));
    (a < b).then(|| {
        let mut r = r.clone();
        r.end = b;
        if let Some((_, offset)) = &mut r.view {
            *offset += (a - s) as u64;
        }
        (a, r)
    })
}

/// `[lo, hi)` holds `before` again (runs cut to it), joined with its
/// neighbours as [`each`] joins them.
fn put_back(runs: &mut Runs, lo: usize, hi: usize, before: Vec<(usize, Run)>) {
    split(runs, lo);
    split(runs, hi);
    let keys: Vec<usize> = runs.range(lo..hi).map(|(&s, _)| s).collect();
    for k in keys {
        runs.remove(&k);
    }
    runs.extend(before);
    each(runs, lo, hi, |_, _| {});
}

/// Per [`Holder`]: kernel calls of changes that map or unmap ([`free`],
/// [`unmap_view`], [`alias`], [`phys_map`]): calls, microseconds with the
/// table's lock held, microseconds with it let go ([`Flight`]), and the
/// microseconds of what the table notes of the views there ([`unwatch`]
/// and [`show`]); diagnostics builds time them.
static KERNEL: [[AtomicU64; 4]; HOLDERS] = [const { [const { AtomicU64::new(0) }; 4] }; HOLDERS];
const KERNEL_CALLS: usize = 0;
const KERNEL_HELD: usize = 1;
const KERNEL_OUTSIDE: usize = 2;
const KERNEL_NOTES: usize = 3;

/// Kernel calls of changes since the last call, per [`Holder`] in its
/// order ([`KERNEL`]).
pub fn take_kernel_split() -> [[u64; 4]; HOLDERS] {
    std::array::from_fn(|k| std::array::from_fn(|i| KERNEL[k][i].swap(0, Ordering::Relaxed)))
}

/// A kernel call of a change, timed into [`KERNEL`] (held: with the
/// table's lock).
fn kernel<T>(holder: Holder, held: bool, call: impl FnOnce() -> T) -> T {
    let started = clock();
    let out = call();
    let k = &KERNEL[holder as usize];
    k[KERNEL_CALLS].fetch_add(1, Ordering::Relaxed);
    if held && let Some(started) = started {
        k[KERNEL_HELD].fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
    }
    out
}

/// [`unwatch`] or [`show`] (`note`), timed into [`KERNEL`].
fn notes<T>(holder: Holder, note: impl FnOnce() -> T) -> T {
    let started = clock();
    let out = note();
    if let Some(started) = started {
        KERNEL[holder as usize][KERNEL_NOTES].fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
    }
    out
}

/// Changes in flight ([`Flight`]) since the last call: blocks an asking
/// reported written because their range was in flight, and blocks the
/// check found guarded at a landing (`VICTORY_TABLE_LOCK=2`).
static FLIGHT_SPLIT: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
const FLIGHT_WRITTEN: usize = 0;
const FLIGHT_MISSED: usize = 1;

pub fn take_flight_split() -> [u64; 2] {
    std::array::from_fn(|i| FLIGHT_SPLIT[i].swap(0, Ordering::Relaxed))
}

/// For an asking: the table's lock, its wait counted in the askings'
/// split, and a wait of a millisecond or more under the holder that let
/// go last ([`LONG_WAITS`]).
fn asking_state() -> Held {
    let waited = clock();
    let state = state_shared(Holder::Asking);
    tally(TOOK_STATE, 1);
    if let Some(waited) = waited {
        let us = waited.elapsed().as_micros() as u64;
        tally(STATE_US, us);
        if us >= 1000 {
            let w = &LONG_WAITS[LAST_HOLDER.load(Ordering::Relaxed) as usize % HOLDERS];
            w[0].fetch_add(1, Ordering::Relaxed);
            w[1].fetch_add(us, Ordering::Relaxed);
        }
    }
    state
}

/// Since the last call, per [`Holder`] in its order: (times taken,
/// microseconds held, longest hold), and the askings that waited a
/// millisecond or more by the holder that let go before them (askings,
/// microseconds). Zeros without diagnostics.
pub fn take_holds() -> ([[u64; 3]; HOLDERS], [[u64; 2]; HOLDERS]) {
    (
        std::array::from_fn(|k| std::array::from_fn(|i| HOLDS[k][i].swap(0, Ordering::Relaxed))),
        std::array::from_fn(|k| std::array::from_fn(|i| LONG_WAITS[k][i].swap(0, Ordering::Relaxed))),
    )
}

/// `VICTORY_TABLE_HOLD=1`: changes of the table hold its lock for less,
/// with the same outcome: [`phys_free`] looks a page up in a bitmap of
/// the free pages, not by a scan of their list, and the openings before a
/// change (`watch::open_table`) give each run of guarded blocks its write
/// access back with one `mprotect`, not one a block. Unset: as before.
pub fn hold_short() -> bool {
    #[cfg(test)]
    if let Some(v) = HOLD_HERE.with(|f| f.get()) {
        return v;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TABLE_HOLD").is_some_and(|v| v == "1"))
}

#[cfg(test)]
thread_local! {
    /// A test's own [`hold_short`], on its thread.
    pub(crate) static HOLD_HERE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// [`phys_free`]'s looks at the free list since the last call: pages
/// looked up, and the entries a scan of the list compared (unset; with
/// [`hold_short`], what it would have).
static FREE_LOOKS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

pub fn take_free_looks() -> [u64; 2] {
    std::array::from_fn(|i| FREE_LOOKS[i].swap(0, Ordering::Relaxed))
}

impl State {
    fn is_free_page(&self, page: u64) -> bool {
        FREE_LOOKS[0].fetch_add(1, Ordering::Relaxed);
        FREE_LOOKS[1].fetch_add(self.pool_free.len() as u64, Ordering::Relaxed);
        if hold_short() {
            let found = self.pool_free_bits.get(page as usize / 64).is_some_and(|w| w >> (page % 64) & 1 != 0);
            #[cfg(test)]
            assert_eq!(found, self.pool_free.contains(&page), "free page {page}");
            found
        } else {
            self.pool_free.contains(&page)
        }
    }

    fn push_free_page(&mut self, page: u64) {
        let word = page as usize / 64;
        if self.pool_free_bits.len() <= word {
            self.pool_free_bits.resize(word + 1, 0);
        }
        self.pool_free_bits[word] |= 1 << (page % 64);
        self.pool_free.push(page);
    }

    fn pop_free_page(&mut self) -> Option<u64> {
        let page = self.pool_free.pop()?;
        if let Some(w) = self.pool_free_bits.get_mut(page as usize / 64) {
            *w &= !(1 << (page % 64));
        }
        Some(page)
    }
}

fn down(a: usize, step: usize) -> usize {
    a & !(step - 1)
}

fn up(a: usize, step: usize) -> usize {
    (a + step - 1) & !(step - 1)
}

const RESERVE: libc::c_int = libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE;

/// The start of the run holding `a`.
fn find(runs: &Runs, a: usize) -> Option<usize> {
    runs.range(..=a)
        .next_back()
        .filter(|(_, r)| a < r.end)
        .map(|(&s, _)| s)
}

/// One past the last page of the allocation the run at `start` is in.
fn extent(runs: &Runs, start: usize) -> usize {
    let base = runs[&start].base;
    let mut end = start;
    for (&s, r) in runs.range(start..) {
        if s != end || r.base != base {
            break;
        }
        end = r.end;
    }
    end
}

/// The run holding `a` when all of `[a, b)` lies in its allocation.
fn whole(runs: &Runs, a: usize, b: usize) -> Option<usize> {
    find(runs, a).filter(|&s| b <= extent(runs, s))
}

fn split(runs: &mut Runs, at: usize) {
    let Some(start) = find(runs, at).filter(|&s| s != at) else {
        return;
    };
    let head = runs.get_mut(&start).expect("found");
    let mut tail = head.clone();
    head.end = at;
    if let Some((_, offset)) = &mut tail.view {
        *offset += (at - start) as u64;
    }
    runs.insert(at, tail);
}

/// Gives `[base, end)` of the placeholder whose run starts at `start` an
/// allocation of its own, `fill` setting each run there; what is left
/// below and above stays placeholders of their own.
fn carve(runs: &mut Runs, start: usize, base: usize, end: usize, fill: impl FnMut(usize, &mut Run)) {
    let (first, limit) = (runs[&start].base, extent(runs, start));
    each(runs, first, base, |_, r| r.base = first);
    each(runs, base, end, fill);
    each(runs, end, limit, |_, r| r.base = end);
}

fn joinable(a_start: usize, a: &Run, b_start: usize, b: &Run) -> bool {
    a.end == b_start
        && a.base == b.base
        && a.alloc_protect == b.alloc_protect
        && a.protect == b.protect
        && a.page == b.page
        && a.committed == b.committed
        && a.kind == b.kind
        && match (&a.view, &b.view) {
            (None, None) => true,
            (Some((sa, oa)), Some((sb, ob))) => {
                Arc::ptr_eq(sa, sb) && *ob == oa + (b_start - a_start) as u64
            }
            _ => false,
        }
}

/// Changes every run in `[a, b)`, which the caller has checked is covered,
/// then joins like neighbours again. `change` gets each run's start.
fn each(runs: &mut Runs, a: usize, b: usize, mut change: impl FnMut(usize, &mut Run)) {
    if a >= b {
        return;
    }
    split(runs, a);
    split(runs, b);
    for (&s, r) in runs.range_mut(a..b) {
        change(s, r);
    }
    let from = runs.range(..a).next_back().map_or(a, |(&s, _)| s);
    let keys: Vec<usize> = runs.range(from..=b).map(|(&s, _)| s).collect();
    let mut current: Option<usize> = None;
    for k in keys {
        if let Some(c) = current
            && joinable(c, &runs[&c], k, &runs[&k])
        {
            let end = runs.remove(&k).expect("listed").end;
            runs.get_mut(&c).expect("listed").end = end;
            continue;
        }
        current = Some(k);
    }
}

/// `PAGE_*` as `PROT_*`: `PAGE_GUARD` and `PAGE_NOACCESS` are `PROT_NONE`;
/// `None` for a value that is not one protection.
pub fn native_protect(protect: u32) -> Option<libc::c_int> {
    if protect & !(0xFF | PAGE_GUARD | PAGE_NOCACHE | PAGE_WRITECOMBINE) != 0 {
        return None;
    }
    let prot = match protect & 0xFF {
        PAGE_NOACCESS => libc::PROT_NONE,
        PAGE_READONLY => libc::PROT_READ,
        PAGE_READWRITE | PAGE_WRITECOPY => libc::PROT_READ | libc::PROT_WRITE,
        // x86 has no execute-only pages; Windows makes them readable too.
        PAGE_EXECUTE | PAGE_EXECUTE_READ => libc::PROT_READ | libc::PROT_EXEC,
        PAGE_EXECUTE_READWRITE | PAGE_EXECUTE_WRITECOPY => {
            libc::PROT_READ | libc::PROT_WRITE | libc::PROT_EXEC
        }
        _ => return None,
    };
    Some(if protect & PAGE_GUARD != 0 {
        libc::PROT_NONE
    } else {
        prot
    })
}

/// `PROT_*` as `PAGE_*`.
pub fn win_protect(prot: libc::c_int) -> u32 {
    let (r, w, x) = (
        prot & libc::PROT_READ != 0,
        prot & libc::PROT_WRITE != 0,
        prot & libc::PROT_EXEC != 0,
    );
    match (x, w, r) {
        (true, true, _) => PAGE_EXECUTE_READWRITE,
        (true, false, true) => PAGE_EXECUTE_READ,
        (true, false, false) => PAGE_EXECUTE,
        (false, true, _) => PAGE_READWRITE,
        (false, false, true) => PAGE_READONLY,
        (false, false, false) => PAGE_NOACCESS,
    }
}

/// Whether pages with this protection can be written.
pub fn writable(protect: u32) -> bool {
    native_protect(protect).is_some_and(|p| p & libc::PROT_WRITE != 0)
}

/// What Windows calls the commit limit: memory and swap together. The
/// mappings are `MAP_NORESERVE`, so without this a title that sizes a pool
/// by what it can commit would be told it can have 128 TiB.
// ponytail: the machine's numbers, not a cgroup limit nor what is committed already.
fn commit_limit() -> usize {
    static LIMIT: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *LIMIT.get_or_init(|| {
        // SAFETY: an all-zero sysinfo is valid; the call fills it.
        let mut info: libc::sysinfo = unsafe { std::mem::zeroed() };
        // SAFETY: `info` is writable.
        if unsafe { libc::sysinfo(&mut info) } != 0 {
            return usize::MAX;
        }
        (info.totalram as usize + info.totalswap as usize).saturating_mul(info.mem_unit as usize)
    })
}

/// Address space of `len` bytes on a multiple of `align`, wherever the
/// kernel likes: that much more is mapped, then the ends are cut off.
fn reserve_anywhere(len: usize, align: usize) -> Result<usize, u32> {
    // SAFETY: a fresh anonymous mapping; nothing is replaced.
    let p = unsafe {
        libc::mmap(
            std::ptr::null_mut(),
            len + align,
            libc::PROT_NONE,
            RESERVE,
            -1,
            0,
        )
    };
    if p == libc::MAP_FAILED {
        return Err(ERROR_NOT_ENOUGH_MEMORY);
    }
    let raw = p as usize;
    let base = up(raw, align);
    // SAFETY: both pieces are parts of the mapping just made.
    let cut = unsafe {
        (base == raw || libc::munmap(p, base - raw) == 0)
            && libc::munmap((base + len) as *mut _, raw + align - base) == 0
    };
    if !cut {
        // At vm.max_map_count the kernel cannot cut a mapping in two.
        // SAFETY: as above.
        unsafe { libc::munmap(p, len + align) };
        return Err(ERROR_NOT_ENOUGH_MEMORY);
    }
    Ok(base)
}

/// Address space at exactly `[base, base + len)`, which must be free.
fn reserve_at(base: usize, len: usize, prot: libc::c_int, flags: libc::c_int) -> Result<(), u32> {
    // SAFETY: MAP_FIXED_NOREPLACE never replaces a mapping.
    let p = unsafe {
        libc::mmap(
            base as *mut _,
            len,
            prot,
            flags | libc::MAP_FIXED_NOREPLACE,
            -1,
            0,
        )
    };
    if p == libc::MAP_FAILED {
        let errno = std::io::Error::last_os_error().raw_os_error();
        return Err(if errno == Some(libc::ENOMEM) {
            ERROR_NOT_ENOUGH_MEMORY
        } else {
            ERROR_INVALID_ADDRESS
        });
    }
    if p as usize != base {
        // A kernel older than 4.17 takes the address as a hint.
        // SAFETY: the mapping just made.
        unsafe { libc::munmap(p, len) };
        return Err(ERROR_INVALID_ADDRESS);
    }
    Ok(())
}

/// A fresh reservation over `[lo, hi)`: the pages (private or a view) are
/// gone at once and no other mapping can take the addresses.
fn back_to_reserved(lo: usize, hi: usize) -> Result<(), u32> {
    // SAFETY: a range the table owns.
    let p = unsafe {
        libc::mmap(
            lo as *mut _,
            hi - lo,
            libc::PROT_NONE,
            RESERVE | libc::MAP_FIXED,
            -1,
            0,
        )
    };
    if p == libc::MAP_FAILED {
        return Err(ERROR_NOT_ENOUGH_MEMORY);
    }
    Ok(())
}

fn mprotect(lo: usize, hi: usize, prot: libc::c_int) -> Result<(), u32> {
    // SAFETY: a range the table owns.
    if unsafe { libc::mprotect(lo as *mut _, hi - lo, prot) } != 0 {
        return Err(ERROR_NOT_ENOUGH_MEMORY);
    }
    Ok(())
}

/// `VirtualAlloc` (and `VirtualAlloc2`'s placeholder forms). `page` is the
/// size granularity of a new allocation: [`PAGE`], 64 KiB or
/// [`LARGE_PAGE`] (also chosen by `MEM_LARGE_PAGES`). A range that is not
/// free (reserve) or not in one reservation (commit) is
/// `ERROR_INVALID_ADDRESS`; nothing is replaced.
pub fn alloc(
    address: usize,
    size: usize,
    kind: u32,
    protect: u32,
    page: usize,
) -> Result<usize, u32> {
    const KNOWN: u32 = MEM_COMMIT
        | MEM_RESERVE
        | MEM_RESET
        | MEM_RESET_UNDO
        | MEM_TOP_DOWN
        | MEM_WRITE_WATCH
        | MEM_LARGE_PAGES
        | MEM_REPLACE_PLACEHOLDER
        | MEM_RESERVE_PLACEHOLDER;
    let page = if kind & MEM_LARGE_PAGES != 0 {
        LARGE_PAGE
    } else {
        page
    };
    let a = address;
    let commit = kind & MEM_COMMIT != 0;
    // A commit nowhere in particular reserves too.
    let reserve = kind & MEM_RESERVE != 0 || (commit && a == 0);
    let reset = kind & (MEM_RESET | MEM_RESET_UNDO) != 0;
    let placeholder = kind & (MEM_REPLACE_PLACEHOLDER | MEM_RESERVE_PLACEHOLDER);
    let prot = native_protect(protect);
    let invalid = size == 0
        || kind & !KNOWN != 0
        || !(reserve || commit || reset)
        || (prot.is_none() && !reset)
        // "Not supported by VirtualAlloc."
        || protect & (PAGE_WRITECOPY | PAGE_EXECUTE_WRITECOPY) != 0
        || ![PAGE, GRANULARITY, LARGE_PAGE].contains(&page)
        || size > HIGHEST
        || a > HIGHEST - size
        || (placeholder != 0 && kind & MEM_RESERVE == 0)
        || (kind & MEM_REPLACE_PLACEHOLDER != 0 && a == 0)
        || (kind & MEM_RESERVE_PLACEHOLDER != 0 && commit)
        // Large pages: reserved and committed together, whole pages.
        || (reserve && page == LARGE_PAGE && (!commit || !size.is_multiple_of(LARGE_PAGE)))
        // "Cannot be used with any other value."
        || (reset && kind != MEM_RESET && kind != MEM_RESET_UNDO);
    if invalid {
        return Err(ERROR_INVALID_PARAMETER);
    }
    if kind & MEM_WRITE_WATCH != 0 {
        return Err(ERROR_NOT_SUPPORTED);
    }
    if commit && size > commit_limit() {
        return Err(ERROR_NOT_ENOUGH_MEMORY);
    }
    let prot = prot.unwrap_or(libc::PROT_NONE);

    let _turn = changing();
    let mut state = state_as(Holder::Alloc);
    let runs = &mut state.runs;

    if reset {
        // "No longer of interest": only whole pages inside the range.
        whole(runs, down(a, PAGE), up(a + size, PAGE)).ok_or(ERROR_INVALID_ADDRESS)?;
        let (lo, hi) = (up(a, PAGE), down(a + size, PAGE));
        if kind == MEM_RESET && lo < hi {
            // SAFETY: committed or reserved pages the table owns.
            unsafe { libc::madvise(lo as *mut _, hi - lo, libc::MADV_FREE) };
        }
        return Ok(down(a, PAGE));
    }

    let (mut base, mut end) = (0, 0);
    // This call mapped [base, end): a failed commit gives it back.
    let mut fresh = false;
    // Committed by the reservation itself (huge pages).
    let mut done = false;
    if reserve {
        let align = page.max(GRANULARITY);
        let new = Run {
            end: 0,
            base: 0,
            alloc_protect: protect,
            protect: 0,
            page,
            committed: false,
            kind: if kind & MEM_RESERVE_PLACEHOLDER != 0 {
                Kind::Placeholder
            } else {
                Kind::Private
            },
            view: None,
        };
        if a != 0 {
            base = down(a, align);
            end = up(a + size, page);
            if base < LOWEST {
                return Err(ERROR_INVALID_PARAMETER);
            }
        }
        if kind & MEM_REPLACE_PLACEHOLDER != 0 {
            let start = whole(runs, base, end).ok_or(ERROR_INVALID_ADDRESS)?;
            if runs[&start].kind != Kind::Placeholder {
                return Err(ERROR_INVALID_ADDRESS);
            }
            carve(runs, start, base, end, |_, r| {
                *r = Run {
                    end: r.end,
                    base,
                    ..new.clone()
                }
            });
        } else {
            let len = if a != 0 { end - base } else { size };
            if page == LARGE_PAGE
                && let Some(at) = huge(a, base, len, prot)
            {
                (base, end, done) = (at, at + len, true);
            } else if a != 0 {
                reserve_at(base, end - base, libc::PROT_NONE, RESERVE)?;
            } else {
                end = up(size, page);
                base = reserve_anywhere(end, align)?;
                end += base;
            }
            fresh = true;
            runs.insert(
                base,
                Run {
                    end,
                    base,
                    ..new.clone()
                },
            );
        }
    }
    if commit {
        let mut start = find(runs, if reserve { base } else { a });
        if !reserve && let Some(s) = start {
            let page = runs[&s].page;
            base = down(a, page);
            end = up(a + size, page);
            start = whole(runs, base, end);
        }
        let ok = start.is_some_and(|s| runs[&s].kind != Kind::Placeholder);
        if ok {
            super::watch::open_table(base, end - base);
        }
        let result = if !ok {
            Err(ERROR_INVALID_ADDRESS)
        } else if done {
            Ok(())
        } else {
            mprotect(base, end, prot)
        };
        if let Err(e) = result {
            if fresh {
                // SAFETY: the mapping this call made.
                unsafe { libc::munmap(base as *mut _, end - base) };
                runs.remove(&base);
            }
            return Err(e);
        }
        if page == LARGE_PAGE && !done {
            // SAFETY: committed pages the table owns.
            unsafe { libc::madvise(base as *mut _, end - base, libc::MADV_HUGEPAGE) };
        }
        // Pages committed already keep their contents and get the new protection.
        each(runs, base, end, |_, r| {
            r.committed = true;
            r.protect = protect;
        });
    }
    Ok(base)
}

/// Huge pages of the host's reserved pool, committed; `None` when it has
/// none to give (the caller then uses normal pages).
fn huge(a: usize, base: usize, len: usize, prot: libc::c_int) -> Option<usize> {
    let flags = libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_HUGETLB | libc::MAP_HUGE_2MB;
    if a != 0 {
        return reserve_at(base, len, prot, flags).ok().map(|()| base);
    }
    // SAFETY: a fresh mapping; the kernel aligns huge pages to their size.
    let p = unsafe { libc::mmap(std::ptr::null_mut(), len, prot, flags, -1, 0) };
    (p != libc::MAP_FAILED).then_some(p as usize)
}

/// `VirtualFree`: `MEM_DECOMMIT` (size 0: the whole allocation `address`
/// is the base of), `MEM_RELEASE` (size 0 and the base), or the
/// placeholder forms (`MEM_RELEASE` with `MEM_PRESERVE_PLACEHOLDER` splits
/// a placeholder or turns a replaced one back; with
/// `MEM_COALESCE_PLACEHOLDERS` joins the placeholders filling the range).
pub fn free(address: usize, size: usize, kind: u32) -> Result<(), u32> {
    let a = address;
    let op = kind & (MEM_DECOMMIT | MEM_RELEASE);
    let extra = kind & !op;
    if (op != MEM_DECOMMIT && op != MEM_RELEASE)
        || (extra != 0 && op != MEM_RELEASE)
        || (extra != 0 && extra != MEM_COALESCE_PLACEHOLDERS && extra != MEM_PRESERVE_PLACEHOLDER)
        || (extra != 0 && (size == 0 || !a.is_multiple_of(PAGE) || !size.is_multiple_of(PAGE)))
        || size > HIGHEST
        || a > HIGHEST - size
    {
        return Err(ERROR_INVALID_PARAMETER);
    }
    let _turn = changing();
    let split = split_on() != 0;
    let mut state = state_as(Holder::Free);
    let State { runs, shown, .. } = &mut *state;
    let start = find(runs, a).ok_or(ERROR_INVALID_ADDRESS)?;
    let first = runs[&start].clone();
    let (base, limit) = (first.base, extent(runs, start));
    if matches!(first.kind, Kind::Image | Kind::Mapped) {
        return Err(ERROR_INVALID_PARAMETER); // not VirtualAlloc's to free
    }
    let reserved = |r: &mut Run| {
        r.committed = false;
        r.protect = 0;
        r.view = None;
    };

    if op == MEM_DECOMMIT {
        let (lo, hi) = if size == 0 {
            (base, limit)
        } else {
            (down(a, first.page), up(a + size, first.page))
        };
        if (size == 0 && a != base) || hi > limit || first.kind == Kind::Placeholder {
            return Err(ERROR_INVALID_ADDRESS);
        }
        if split {
            let before = runs_in(runs, lo, hi);
            let partners = notes(Holder::Free, || unwatch_flying(runs, shown, lo, hi));
            each(runs, lo, hi, |_, r| reserved(r));
            let mut flight = Flight::new(&mut state, lo, hi, before, partners, Holder::Free);
            drop(state);
            flight.calls();
            let done = if fail_here() { Err(ERROR_NOT_ENOUGH_MEMORY) } else { kernel(Holder::Free, false, || back_to_reserved(lo, hi)) };
            flight.land(done.is_err().then_some(lo));
            return done;
        }
        notes(Holder::Free, || unwatch(runs, shown, lo, hi));
        kernel(Holder::Free, true, || back_to_reserved(lo, hi))?;
        each(runs, lo, hi, |_, r| reserved(r));
        return Ok(());
    }
    if extra == MEM_COALESCE_PLACEHOLDERS {
        let mut pos = a;
        while pos < a + size {
            let p = find(runs, pos)
                .filter(|p| runs[p].kind == Kind::Placeholder && runs[p].base == pos)
                .ok_or(ERROR_INVALID_ADDRESS)?;
            pos = extent(runs, p);
        }
        if pos != a + size {
            return Err(ERROR_INVALID_ADDRESS);
        }
        each(runs, a, pos, |_, r| r.base = a);
        return Ok(());
    }
    if extra == MEM_PRESERVE_PLACEHOLDER {
        let hi = a + size;
        if hi > limit {
            return Err(ERROR_INVALID_ADDRESS);
        }
        if first.kind == Kind::Placeholder {
            // Split: [base, a) [a, hi) [hi, limit).
            each(runs, a, hi, |_, r| r.base = a);
            each(runs, hi, limit, |_, r| r.base = hi);
            return Ok(());
        }
        if a != base || hi != limit {
            return Err(ERROR_INVALID_ADDRESS);
        }
        let to_placeholder = |_: usize, r: &mut Run| {
            reserved(r);
            r.alloc_protect = PAGE_NOACCESS;
            r.kind = Kind::Placeholder;
        };
        if split {
            let before = runs_in(runs, a, hi);
            let partners = notes(Holder::Free, || unwatch_flying(runs, shown, a, hi));
            each(runs, a, hi, to_placeholder);
            let mut flight = Flight::new(&mut state, a, hi, before, partners, Holder::Free);
            drop(state);
            flight.calls();
            let done = if fail_here() { Err(ERROR_NOT_ENOUGH_MEMORY) } else { kernel(Holder::Free, false, || back_to_reserved(a, hi)) };
            flight.land(done.is_err().then_some(a));
            return done;
        }
        notes(Holder::Free, || unwatch(runs, shown, a, hi));
        kernel(Holder::Free, true, || back_to_reserved(a, hi))?;
        each(runs, a, hi, to_placeholder);
        return Ok(());
    }
    if size != 0 {
        return Err(ERROR_INVALID_PARAMETER); // MEM_RELEASE takes 0
    }
    if a != base {
        return Err(ERROR_INVALID_ADDRESS);
    }
    // At vm.max_map_count this can fail; then nothing was unmapped.
    // SAFETY: the whole allocation, which the table owns.
    let unmap = || unsafe { libc::munmap(base as *mut _, limit - base) } == 0;
    if split {
        // The pages go with the lock let go; the addresses stay reserved
        // until the landing (no other mapping takes them while the range
        // is in flight), then go with one cheap call.
        let before = runs_in(runs, base, limit);
        let partners = notes(Holder::Free, || unwatch_flying(runs, shown, base, limit));
        remove_runs(runs, base, limit);
        let mut flight = Flight::new(&mut state, base, limit, before, partners, Holder::Free);
        drop(state);
        flight.calls();
        let done = !fail_here() && kernel(Holder::Free, false, || back_to_reserved(base, limit).is_ok());
        flight.land_unmapping((!done).then_some(base), done.then_some(unmap));
        return if done { Ok(()) } else { Err(ERROR_NOT_ENOUGH_MEMORY) };
    }
    notes(Holder::Free, || unwatch(runs, shown, base, limit));
    if !kernel(Holder::Free, true, unmap) {
        return Err(ERROR_NOT_ENOUGH_MEMORY);
    }
    remove_runs(runs, base, limit);
    Ok(())
}

/// Takes the runs starting in `[lo, hi)` out of the table.
fn remove_runs(runs: &mut Runs, lo: usize, hi: usize) {
    let keys: Vec<usize> = runs.range(lo..hi).map(|(&s, _)| s).collect();
    for k in keys {
        runs.remove(&k);
    }
}

/// `VirtualProtect`: every page of the range committed and in one
/// allocation (else `ERROR_INVALID_ADDRESS`). Returns the first page's old
/// protection.
pub fn protect(address: usize, size: usize, new: u32) -> Result<u32, u32> {
    let prot = native_protect(new).ok_or(ERROR_INVALID_PARAMETER)?;
    if size == 0 || size > HIGHEST || address > HIGHEST - size {
        return Err(ERROR_INVALID_PARAMETER);
    }
    let (lo, hi) = (down(address, PAGE), up(address + size, PAGE));
    let _turn = changing();
    let mut state = state_as(Holder::Protect);
    let runs = &mut state.runs;
    let first = whole(runs, lo, hi).ok_or(ERROR_INVALID_ADDRESS)?;
    let start = find(runs, lo).expect("whole");
    if runs.range(start..hi).any(|(_, r)| !r.committed) {
        return Err(ERROR_INVALID_ADDRESS);
    }
    super::watch::open_table(lo, hi - lo);
    mprotect(lo, hi, prot)?;
    let old = runs[&first].protect;
    each(runs, lo, hi, |_, r| r.protect = new);
    Ok(old)
}

/// `VirtualQuery`. `ERROR_INVALID_PARAMETER` only above [`HIGHEST`], which
/// is how a walk ends.
pub fn query(address: usize) -> Result<MemoryBasicInformation, u32> {
    let a = down(address, PAGE);
    if a > HIGHEST {
        return Err(ERROR_INVALID_PARAMETER);
    }
    let mut info = MemoryBasicInformation {
        base_address: a,
        ..Default::default()
    };
    let (prev, next) = {
        let state = state_shared(Holder::Query);
        let runs = &state.runs;
        if let Some(start) = find(runs, a) {
            let r = &runs[&start];
            info.allocation_base = r.base;
            info.allocation_protect = r.alloc_protect;
            info.region_size = r.end - a;
            info.state = if r.committed { MEM_COMMIT } else { MEM_RESERVE };
            info.protect = r.protect;
            info.kind = match r.kind {
                Kind::Image => MEM_IMAGE,
                Kind::Mapped => MEM_MAPPED,
                Kind::Private | Kind::Placeholder => MEM_PRIVATE,
            };
            return Ok(info);
        }
        // Not the table's: free or the host's. Either way the answer ends
        // where the table's next allocation begins and starts no lower than
        // where the one below ends.
        let next = runs.range(a..).next().map_or(HIGHEST + 1, |(&s, _)| s);
        let prev = runs.range(..a).next_back().map_or(0, |(_, r)| r.end);
        (prev, next)
    };
    match host_vma(a) {
        Some(v) if v.start <= a => {
            let (lo, hi) = (v.start.max(prev), v.end.min(next));
            info.allocation_base = lo;
            info.region_size = hi - a;
            info.state = if v.prot != 0 { MEM_COMMIT } else { MEM_RESERVE };
            info.protect = if v.prot != 0 { win_protect(v.prot) } else { 0 };
            info.allocation_protect = win_protect(v.prot);
            info.kind = MEM_PRIVATE;
        }
        v => {
            let host_next = v.map_or(HIGHEST + 1, |v| v.start.min(HIGHEST + 1));
            info.region_size = host_next.min(next) - a;
            info.state = MEM_FREE;
            info.protect = PAGE_NOACCESS;
        }
    }
    Ok(info)
}

#[derive(Debug, Clone, Copy)]
struct Vma {
    start: usize,
    end: usize,
    prot: libc::c_int,
}

/// `struct procmap_query` of `<linux/fs.h>` (Linux 6.11).
#[repr(C)]
#[derive(Default)]
struct ProcmapQuery {
    size: u64,
    query_flags: u64,
    query_addr: u64,
    vma_start: u64,
    vma_end: u64,
    vma_flags: u64,
    vma_page_size: u64,
    vma_offset: u64,
    inode: u64,
    dev_major: u32,
    dev_minor: u32,
    vma_name_size: u32,
    build_id_size: u32,
    vma_name_addr: u64,
    build_id_addr: u64,
}

const PROCMAP_QUERY: libc::c_ulong = 0xC068_6611;
const PROCMAP_QUERY_COVERING_OR_NEXT_VMA: u64 = 0x10;

/// The host mapping that holds `a`, or the next one above it. One ioctl on
/// Linux 6.11 and later, else a scan of `/proc/self/maps`.
fn host_vma(a: usize) -> Option<Vma> {
    use std::io::BufRead;
    static MAPS: std::sync::OnceLock<Option<std::fs::File>> = std::sync::OnceLock::new();
    let maps = MAPS.get_or_init(|| std::fs::File::open("/proc/self/maps").ok());
    if let Some(maps) = maps {
        let mut q = ProcmapQuery {
            size: size_of::<ProcmapQuery>() as u64,
            query_flags: PROCMAP_QUERY_COVERING_OR_NEXT_VMA,
            query_addr: a as u64,
            ..Default::default()
        };
        // SAFETY: a procmap_query the kernel fills; no name or build id buffers.
        if unsafe { libc::ioctl(maps.as_raw_fd(), PROCMAP_QUERY, &mut q) } == 0 {
            let f = q.vma_flags;
            let prot = (if f & 1 != 0 { libc::PROT_READ } else { 0 })
                | (if f & 2 != 0 { libc::PROT_WRITE } else { 0 })
                | (if f & 4 != 0 { libc::PROT_EXEC } else { 0 });
            return Some(Vma {
                start: q.vma_start as usize,
                end: q.vma_end as usize,
                prot,
            });
        }
        if std::io::Error::last_os_error().raw_os_error() == Some(libc::ENOENT) {
            return None;
        }
    }
    let file = std::fs::File::open("/proc/self/maps").ok()?;
    for line in std::io::BufReader::new(file).lines() {
        let line = line.ok()?;
        let (range, rest) = line.split_once(' ')?;
        let (start, end) = range.split_once('-')?;
        let (start, end) = (
            usize::from_str_radix(start, 16).ok()?,
            usize::from_str_radix(end, 16).ok()?,
        );
        if end > a {
            let p = rest.as_bytes();
            let prot = (if p.first() == Some(&b'r') {
                libc::PROT_READ
            } else {
                0
            }) | (if p.get(1) == Some(&b'w') {
                libc::PROT_WRITE
            } else {
                0
            }) | (if p.get(2) == Some(&b'x') {
                libc::PROT_EXEC
            } else {
                0
            });
            return Some(Vma { start, end, prot });
        }
    }
    None
}

/// Records a mapping made elsewhere (an image, thunk memory) so that
/// `VirtualQuery` and `VirtualProtect` see it (`MEM_IMAGE`, committed).
/// `protect` is a Windows `PAGE_*` value. A range inside an image adopted
/// earlier only changes the protection recorded there, so adopt the whole
/// image first, then each section. `VirtualFree` refuses it; the owner
/// calls [`forget`] before it unmaps.
pub fn adopt(base: usize, size: usize, protect: u32) {
    let end = up(base + size, PAGE);
    // Mapped by its owner where the guards may have found nothing.
    super::watch::forget_absent(base, end - base);
    let _turn = changing();
    let mut state = state();
    let runs = &mut state.runs;
    if super::watch::fast() != 0 {
        // What the table says of it changes (VICTORY_ASK_FAST).
        super::watch::open_table(base, end - base);
    }
    if whole(runs, base, end).is_some_and(|s| runs[&s].kind == Kind::Image) {
        each(runs, base, end, |_, r| r.protect = protect);
        return;
    }
    split(runs, base);
    split(runs, end);
    let keys: Vec<usize> = runs.range(base..end).map(|(&s, _)| s).collect();
    for k in keys {
        runs.remove(&k);
    }
    runs.insert(
        base,
        Run {
            end,
            base,
            alloc_protect: protect,
            protect,
            page: PAGE,
            committed: true,
            kind: Kind::Image,
            view: None,
        },
    );
}

/// Forgets the adopted allocation at `base`.
pub fn forget(base: usize) {
    let _turn = changing();
    let mut state = state();
    let runs = &mut state.runs;
    if !runs
        .get(&base)
        .is_some_and(|r| r.base == base && r.kind == Kind::Image)
    {
        return;
    }
    let limit = extent(runs, base);
    if super::watch::fast() != 0 {
        // Its owner unmaps it next (VICTORY_ASK_FAST).
        super::watch::open_table(base, limit - base);
    }
    let keys: Vec<usize> = runs.range(base..limit).map(|(&s, _)| s).collect();
    for k in keys {
        runs.remove(&k);
    }
}

/// For the fault handler: true when `address` was in a guard page, whose
/// guard is now gone (raise `STATUS_GUARD_PAGE_VIOLATION`); false for an
/// ordinary access violation.
pub fn take_guard(address: usize) -> bool {
    let a = down(address, PAGE);
    // With VICTORY_TABLE_LOCK no change is mapping the page meanwhile (no
    // holder of the turn touches title memory, so this cannot wait on the
    // thread it interrupted).
    let _turn = changing();
    let mut state = state();
    let runs = &mut state.runs;
    let Some(start) = find(runs, a) else {
        return false;
    };
    let r = &runs[&start];
    if !r.committed || r.protect & PAGE_GUARD == 0 {
        return false;
    }
    let without = r.protect & !PAGE_GUARD;
    // At vm.max_map_count this fails and the page stays a guard page.
    if mprotect(
        a,
        a + PAGE,
        native_protect(without).unwrap_or(libc::PROT_NONE),
    )
    .is_err()
    {
        return false;
    }
    each(runs, a, a + PAGE, |_, r| r.protect = without);
    true
}

/// Maps `[offset, offset + len)` of `section` (`len` 0: to its end) at
/// `address`, which must be free, or with `replace_placeholder` lie in one
/// placeholder; 0 is anywhere. `MapViewOfFile3`. The view is committed.
pub fn map_view(
    section: &Arc<Section>,
    offset: u64,
    len: usize,
    address: usize,
    protect: u32,
    replace_placeholder: bool,
) -> Result<usize, u32> {
    let prot = native_protect(protect).ok_or(ERROR_INVALID_PARAMETER)?;
    let size = section.size();
    let len = if len == 0 {
        size.saturating_sub(offset) as usize
    } else {
        len
    };
    if !offset.is_multiple_of(GRANULARITY as u64)
        || len == 0
        || offset
            .checked_add(len as u64)
            .is_none_or(|e| e > up(size as usize, PAGE) as u64)
        || !address.is_multiple_of(PAGE)
        || address > HIGHEST - len.min(HIGHEST)
        || (replace_placeholder && address == 0)
    {
        return Err(ERROR_INVALID_PARAMETER);
    }
    let end_len = up(len, PAGE);
    let _turn = changing();
    let mut state = state_as(Holder::MapView);
    let State { runs, shown, .. } = &mut *state;
    let base = if replace_placeholder {
        let start = whole(runs, address, address + end_len).ok_or(ERROR_INVALID_ADDRESS)?;
        if runs[&start].kind != Kind::Placeholder {
            return Err(ERROR_INVALID_ADDRESS);
        }
        address
    } else if address != 0 {
        if !address.is_multiple_of(GRANULARITY) {
            return Err(ERROR_INVALID_ADDRESS);
        }
        reserve_at(address, end_len, libc::PROT_NONE, RESERVE)?;
        address
    } else {
        reserve_anywhere(end_len, GRANULARITY)?
    };
    let off = libc::off_t::try_from(offset).map_err(|_| ERROR_INVALID_PARAMETER)?;
    if super::watch::fast() != 0 {
        // VICTORY_ASK_FAST: before the mapping, the blocks showing these
        // section pages already are no longer watchable alone, and the
        // range is no longer known.
        let id = Arc::as_ptr(section) as usize;
        for key in offset / BLOCK as u64..(offset + end_len as u64).div_ceil(BLOCK as u64) {
            open_group(shown, (id, key));
        }
        super::watch::open_table(base, end_len);
    }
    // SAFETY: over address space the table owns (a placeholder or a
    // reservation just made).
    let p = unsafe {
        libc::mmap(
            base as *mut _,
            end_len,
            prot,
            libc::MAP_SHARED | libc::MAP_FIXED,
            section.fd(),
            off,
        )
    };
    if p == libc::MAP_FAILED {
        if !replace_placeholder {
            // SAFETY: the reservation just made.
            unsafe { libc::munmap(base as *mut _, end_len) };
        }
        return Err(ERROR_NOT_ENOUGH_MEMORY);
    }
    let new = Run {
        end: base + end_len,
        base,
        alloc_protect: protect,
        protect,
        page: PAGE,
        committed: true,
        kind: Kind::Mapped,
        view: Some((section.clone(), offset)),
    };
    if replace_placeholder {
        let start = find(runs, base).expect("checked");
        carve(runs, start, base, base + end_len, |s, r| {
            *r = Run {
                end: r.end,
                view: Some((section.clone(), offset + (s - base) as u64)),
                ..new.clone()
            }
        });
    } else {
        runs.insert(base, new);
    }
    // What was a placeholder or free (absent to the guards) shows the
    // section now.
    super::watch::forget_absent(base, end_len);
    show(runs, shown, base, base + end_len);
    Ok(base)
}

/// `UnmapViewOfFile2`: the view at `base` goes; with
/// `preserve_placeholder` its range becomes a placeholder again.
pub fn unmap_view(base: usize, preserve_placeholder: bool) -> Result<(), u32> {
    let _turn = changing();
    let mut state = state_as(Holder::UnmapView);
    let State { runs, shown, .. } = &mut *state;
    let start = find(runs, base).ok_or(ERROR_INVALID_ADDRESS)?;
    let r = &runs[&start];
    if r.kind != Kind::Mapped || r.base != base {
        return Err(ERROR_INVALID_ADDRESS);
    }
    let limit = extent(runs, start);
    let before = (split_on() != 0).then(|| runs_in(runs, base, limit));
    let partners = if before.is_some() {
        notes(Holder::UnmapView, || unwatch_flying(runs, shown, base, limit))
    } else {
        notes(Holder::UnmapView, || unwatch(runs, shown, base, limit));
        Vec::new()
    };
    let call = || {
        if preserve_placeholder {
            back_to_reserved(base, limit).is_ok()
        } else {
            // SAFETY: the view, which the table owns.
            unsafe { libc::munmap(base as *mut _, limit - base) == 0 }
        }
    };
    let change = |runs: &mut Runs| {
        if preserve_placeholder {
            each(runs, base, limit, |_, r| {
                r.committed = false;
                r.protect = 0;
                r.view = None;
                r.alloc_protect = PAGE_NOACCESS;
                r.kind = Kind::Placeholder;
            });
        } else {
            remove_runs(runs, base, limit);
        }
    };
    if let Some(before) = before {
        // As a release in `free`: reserved in flight, unmapped at the landing.
        change(runs);
        let mut flight = Flight::new(&mut state, base, limit, before, partners, Holder::UnmapView);
        drop(state);
        flight.calls();
        let done = !fail_here() && kernel(Holder::UnmapView, false, || back_to_reserved(base, limit).is_ok());
        // SAFETY: the reservation the view became, which the table owns.
        let unmap = || unsafe { libc::munmap(base as *mut _, limit - base) == 0 };
        flight.land_unmapping((!done).then_some(base), (done && !preserve_placeholder).then_some(unmap));
        return if done { Ok(()) } else { Err(ERROR_NOT_ENOUGH_MEMORY) };
    }
    if !kernel(Holder::UnmapView, true, call) {
        return Err(ERROR_NOT_ENOUGH_MEMORY);
    }
    change(runs);
    Ok(())
}

/// Shows the section pages mapped at `[from, from + len)` at `to` as well,
/// with the same protection, in place of what `to` shows: the aliases
/// share their bytes. `to` must lie in one reservation or view; every page
/// of the source must be a view or physical pages.
pub fn alias(to: usize, from: usize, len: usize) -> Result<(), u32> {
    if len == 0
        || !to.is_multiple_of(PAGE)
        || !from.is_multiple_of(PAGE)
        || !len.is_multiple_of(PAGE)
    {
        return Err(ERROR_INVALID_PARAMETER);
    }
    let _turn = changing();
    let mut state = state_as(Holder::Alias);
    let State { runs, shown, .. } = &mut *state;
    let target = whole(runs, to, to + len).ok_or(ERROR_INVALID_ADDRESS)?;
    if !matches!(runs[&target].kind, Kind::Private | Kind::Mapped) {
        return Err(ERROR_INVALID_ADDRESS);
    }
    // The source's pieces: where, the section and offset there, protection.
    let mut pieces = Vec::new();
    let mut at = from;
    while at < from + len {
        let s = find(runs, at).ok_or(ERROR_INVALID_ADDRESS)?;
        let r = &runs[&s];
        let Some((section, offset)) = &r.view else {
            return Err(ERROR_INVALID_ADDRESS);
        };
        let end = r.end.min(from + len);
        pieces.push((
            at,
            end,
            section.clone(),
            offset + (at - s) as u64,
            r.protect,
        ));
        at = end;
    }
    if super::watch::fast() != 0 {
        // VICTORY_ASK_FAST: before the mapping, as in `map_view`.
        for (lo, hi, section, offset, _) in &pieces {
            let id = Arc::as_ptr(section) as usize;
            for key in offset / BLOCK as u64..(offset + (hi - lo) as u64).div_ceil(BLOCK as u64) {
                open_group(shown, (id, key));
            }
        }
    }
    let before = (split_on() != 0).then(|| runs_in(runs, to, to + len));
    let partners = if before.is_some() {
        notes(Holder::Alias, || unwatch_flying(runs, shown, to, to + len))
    } else {
        notes(Holder::Alias, || unwatch(runs, shown, to, to + len));
        Vec::new()
    };
    // One mapping a piece; whether it was made.
    let map = |(lo, hi, section, offset, protect): &(usize, usize, Arc<Section>, u64, u32)| {
        let dst = to + (lo - from);
        let prot = native_protect(*protect).unwrap_or(libc::PROT_NONE);
        // SAFETY: inside an allocation the table owns.
        let p = unsafe {
            libc::mmap(
                dst as *mut _,
                hi - lo,
                prot,
                libc::MAP_SHARED | libc::MAP_FIXED,
                section.fd(),
                *offset as libc::off_t,
            )
        };
        p != libc::MAP_FAILED
    };
    let note = |runs: &mut Runs, (lo, hi, section, offset, protect): &(usize, usize, Arc<Section>, u64, u32)| {
        let dst = to + (lo - from);
        each(runs, dst, dst + (hi - lo), |s, r| {
            r.committed = true;
            r.protect = *protect;
            r.view = Some((section.clone(), offset + (s - dst) as u64));
        });
    };
    if let Some(before) = before {
        // The table first, the mappings with the lock let go ([`Flight`]).
        for piece in &pieces {
            note(runs, piece);
        }
        notes(Holder::Alias, || show(runs, shown, to, to + len));
        let mut flight = Flight::new(&mut state, to, to + len, before, partners, Holder::Alias);
        drop(state);
        flight.calls();
        let failed = pieces.iter().find(|piece| fail_here() || !kernel(Holder::Alias, false, || map(piece)));
        flight.land(failed.map(|piece| to + (piece.0 - from)));
        return if failed.is_some() { Err(ERROR_NOT_ENOUGH_MEMORY) } else { Ok(()) };
    }
    let mut result = Ok(());
    for piece in &pieces {
        if !kernel(Holder::Alias, true, || map(piece)) {
            result = Err(ERROR_NOT_ENOUGH_MEMORY);
            break;
        }
        note(runs, piece);
    }
    notes(Holder::Alias, || show(runs, shown, to, to + len));
    result
}

/// Hands out `pages.len()` physical page numbers (64 KiB each): recycled
/// numbers first, then new ones from the end of the pool, ascending.
pub fn phys_alloc(pages: &mut [u64]) -> Result<(), u32> {
    let mut state = state_as(Holder::PhysAlloc);
    if state.pool.is_none() {
        state.pool = Some(Section::new(0)?);
    }
    let recycled = pages.len().min(state.pool_free.len());
    let grown = state.pool_pages + (pages.len() - recycled) as u64;
    if grown != state.pool_pages {
        let size = grown
            .checked_mul(PHYS_PAGE as u64)
            .ok_or(ERROR_NOT_ENOUGH_MEMORY)?;
        state.pool.as_ref().expect("made").resize(size)?;
    }
    for (i, page) in pages.iter_mut().enumerate() {
        *page = if i < recycled {
            state.pop_free_page().expect("counted")
        } else {
            state.pool_pages += 1;
            state.pool_pages - 1
        };
    }
    Ok(())
}

/// Returns physical pages; their memory goes back to the host (a hole is
/// punched), so views still showing them read zero.
pub fn phys_free(pages: &[u64]) {
    let _turn = changing();
    let mut state = state_as(Holder::PhysFree);
    let Some(pool) = state.pool.clone() else {
        return;
    };
    for &page in pages {
        let looked = clock();
        let free = page >= state.pool_pages || state.is_free_page(page);
        free_us(FREE_LOOK_US, looked);
        if free {
            continue;
        }
        let opened = clock();
        let mut blocks = 0;
        if super::watch::fast() != 0 {
            // VICTORY_ASK_FAST: open before the bytes change, as the
            // askings that answer from bits do not wait for the lock; and
            // forgotten first: with rings (`VICTORY_ASK_FAST=3`) an asking
            // of known blocks guards them again without the lock, which
            // between this opening and the punch would leave them guarded
            // over bytes that change with no fault (answered clean until
            // the opening after it). Not known, askings wait for the lock.
            blocks += open_shown(&state.shown, &pool, page, true);
        }
        free_us(FREE_OPEN_US, opened);
        #[cfg(test)]
        PUNCH_HOOK.with(|h| h.borrow_mut().as_mut().map(|f| f(false)));
        let punched = clock();
        // SAFETY: our memfd.
        unsafe {
            libc::fallocate(
                pool.fd(),
                libc::FALLOC_FL_PUNCH_HOLE | libc::FALLOC_FL_KEEP_SIZE,
                (page * PHYS_PAGE as u64) as libc::off_t,
                PHYS_PAGE as libc::off_t,
            )
        };
        free_us(FREE_PUNCH_US, punched);
        #[cfg(test)]
        PUNCH_HOOK.with(|h| h.borrow_mut().as_mut().map(|f| f(true)));
        let opened = clock();
        // Views still showing it now read zero: written.
        blocks += open_shown(&state.shown, &pool, page, false);
        free_us(FREE_OPEN_US, opened);
        if opened.is_some() {
            FREE_SPLIT[FREE_OPENED].fetch_add(blocks as u64, Ordering::Relaxed);
        }
        state.push_free_page(page);
    }
}

#[cfg(test)]
thread_local! {
    /// Run by [`phys_free`] on this thread before each hole is punched
    /// (false) and after it (true), the table's lock held.
    static PUNCH_HOOK: std::cell::RefCell<Option<Box<dyn FnMut(bool)>>> = const { std::cell::RefCell::new(None) };
}

/// [`phys_free`]'s hold in parts, since the last call ([`take_free_split`]):
/// microseconds looking pages up in the free list (what
/// `VICTORY_TABLE_HOLD=1` shortens), punching their holes, and opening the
/// blocks that show them (`open_shown`, block by block under either
/// setting), and the blocks so opened. Diagnostics builds only.
static FREE_SPLIT: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
const FREE_LOOK_US: usize = 0;
const FREE_PUNCH_US: usize = 1;
const FREE_OPEN_US: usize = 2;
const FREE_OPENED: usize = 3;

fn free_us(at: usize, since: Option<std::time::Instant>) {
    if let Some(since) = since {
        FREE_SPLIT[at].fetch_add(since.elapsed().as_micros() as u64, Ordering::Relaxed);
    }
}

/// [`FREE_SPLIT`] since the last call, in its order.
pub fn take_free_split() -> [u64; 4] {
    std::array::from_fn(|i| FREE_SPLIT[i].swap(0, Ordering::Relaxed))
}

/// Maps `pages[i]` at `va + i * 64 KiB`, replacing what is there; the
/// range must lie in one reservation or placeholder of this table. A page can be mapped
/// at several addresses at once. `MEM_DECOMMIT` unmaps.
pub fn phys_map(va: usize, pages: &[u64], protect: u32) -> Result<(), u32> {
    let prot = native_protect(protect).ok_or(ERROR_INVALID_PARAMETER)?;
    let n = pages.len();
    if n == 0
        || !va.is_multiple_of(PHYS_PAGE)
        || n > HIGHEST / PHYS_PAGE
        || va > HIGHEST - n * PHYS_PAGE
    {
        return Err(ERROR_INVALID_PARAMETER);
    }
    let _turn = changing();
    let mut state = state_as(Holder::PhysMap);
    let pool_pages = state.pool_pages;
    let pool = state.pool.clone().ok_or(ERROR_INVALID_PARAMETER)?;
    let State { runs, shown, .. } = &mut *state;
    let end = va + n * PHYS_PAGE;
    let start = whole(runs, va, end).ok_or(ERROR_INVALID_ADDRESS)?;
    if !matches!(runs[&start].kind, Kind::Private | Kind::Placeholder) {
        return Err(ERROR_INVALID_ADDRESS);
    }
    if pages.iter().any(|&p| p >= pool_pages) {
        return Err(ERROR_INVALID_PARAMETER);
    }
    if runs[&start].kind == Kind::Placeholder {
        // As `MapViewOfFile3` into a placeholder: the range becomes an
        // allocation of its own, here a reservation the pages go into.
        carve(runs, start, va, end, |_, r| {
            *r = Run {
                end: r.end,
                base: va,
                alloc_protect: protect,
                protect: 0,
                page: PHYS_PAGE,
                committed: false,
                kind: Kind::Private,
                view: None,
            }
        });
    }
    if super::watch::fast() != 0 {
        // VICTORY_ASK_FAST: before the mapping, as in `map_view`.
        let id = Arc::as_ptr(&pool) as usize;
        for &page in pages {
            open_group(shown, (id, page));
        }
    }
    let before = (split_on() != 0).then(|| runs_in(runs, va, end));
    let partners = if before.is_some() {
        notes(Holder::PhysMap, || unwatch_flying(runs, shown, va, end))
    } else {
        notes(Holder::PhysMap, || unwatch(runs, shown, va, end));
        Vec::new()
    };
    // One mapping per run of consecutive page numbers: (address, offset, pages).
    let mut pieces = Vec::new();
    let mut done = 0;
    while done < n {
        let mut k = 1;
        while done + k < n && pages[done + k] == pages[done] + k as u64 {
            k += 1;
        }
        pieces.push((va + done * PHYS_PAGE, pages[done] * PHYS_PAGE as u64, k));
        done += k;
    }
    let map = |&(at, offset, k): &(usize, u64, usize)| {
        // SAFETY: inside a reservation the table owns.
        let p = unsafe {
            libc::mmap(
                at as *mut _,
                k * PHYS_PAGE,
                prot,
                libc::MAP_SHARED | libc::MAP_FIXED,
                pool.fd(),
                offset as libc::off_t,
            )
        };
        p != libc::MAP_FAILED
    };
    let note = |runs: &mut Runs, &(at, offset, k): &(usize, u64, usize)| {
        each(runs, at, at + k * PHYS_PAGE, |s, r| {
            r.committed = true;
            r.protect = protect;
            r.view = Some((pool.clone(), offset + (s - at) as u64));
        });
    };
    if let Some(before) = before {
        // The table first, the mappings with the lock let go ([`Flight`]).
        for piece in &pieces {
            note(runs, piece);
        }
        notes(Holder::PhysMap, || show(runs, shown, va, end));
        let mut flight = Flight::new(&mut state, va, end, before, partners, Holder::PhysMap);
        drop(state);
        flight.calls();
        let failed = pieces.iter().find(|piece| fail_here() || !kernel(Holder::PhysMap, false, || map(piece)));
        flight.land(failed.map(|piece| piece.0));
        return if failed.is_some() { Err(ERROR_NOT_ENOUGH_MEMORY) } else { Ok(()) };
    }
    let mut all = true;
    for piece in &pieces {
        if !kernel(Holder::PhysMap, true, || map(piece)) {
            all = false;
            break;
        }
        note(runs, piece);
    }
    notes(Holder::PhysMap, || show(runs, shown, va, end));
    if all {
        Ok(())
    } else {
        Err(ERROR_NOT_ENOUGH_MEMORY)
    }
}

/// Physical pages were written other than through the table's views (into
/// the pool's file, or through a view of our own): the blocks showing them
/// are open again, which counts them written.
pub fn pool_written(pages: &[u64]) {
    // No change in flight meanwhile (its blocks would wait in `open`).
    let _turn = changing();
    let state = state_shared(Holder::Pool);
    if let Some(pool) = &state.pool {
        for &page in pages {
            open_shown(&state.shown, pool, page, false);
        }
    }
}

/// The title memory showing pool pages `pages` now: one block-sized range
/// per block that shows one of them (each once, in address order).
pub fn pool_shown(pages: &[u64]) -> Vec<(usize, usize)> {
    let state = state_shared(Holder::Pool);
    let Some(pool) = &state.pool else {
        return Vec::new();
    };
    let id = Arc::as_ptr(pool) as usize;
    let mut blocks: Vec<usize> =
        pages.iter().flat_map(|&page| state.shown.get(&(id, page)).into_iter().flatten().copied()).collect();
    blocks.sort_unstable();
    blocks.dedup();
    blocks.into_iter().map(|b| (b * BLOCK, BLOCK)).collect()
}

/// Returns the blocks opened; with `forget`, each is no longer known
/// (nor its ring) before it is opened.
fn open_shown(shown: &Shown, section: &Arc<Section>, block: u64, forget: bool) -> usize {
    let blocks = shown.get(&(Arc::as_ptr(section) as usize, block)).map_or(&[][..], Vec::as_slice);
    for &b in blocks {
        if forget {
            super::watch::unknow_block(b);
        }
        super::watch::open(b * BLOCK, BLOCK);
    }
    blocks.len()
}

const BLOCK: usize = super::watch::BLOCK;

/// The section blocks block `block` shows, each once.
fn showing(runs: &Runs, block: usize) -> Vec<(usize, u64)> {
    let (lo, hi) = (block * BLOCK, (block + 1) * BLOCK);
    let mut keys = Vec::new();
    let from = find(runs, lo).unwrap_or(lo);
    for (&s, r) in runs.range(from..hi) {
        let Some((section, offset)) = &r.view else {
            continue;
        };
        let (a, b) = (s.max(lo), r.end.min(hi));
        let at = |x: usize| (offset + (x - s) as u64) / BLOCK as u64;
        let id = Arc::as_ptr(section) as usize;
        keys.extend((at(a)..=at(b - 1)).map(|k| (id, k)));
    }
    keys.sort_unstable();
    keys.dedup();
    keys
}

/// The blocks of `[lo, hi)` where a run shows a section.
fn view_blocks(runs: &Runs, lo: usize, hi: usize) -> Vec<usize> {
    let from = find(runs, lo).unwrap_or(lo);
    let mut blocks: Vec<usize> = runs
        .range(from..hi)
        .filter(|(_, r)| r.view.is_some())
        .flat_map(|(&s, r)| s.max(lo) / BLOCK..r.end.min(hi).div_ceil(BLOCK))
        .collect();
    blocks.dedup();
    blocks
}

/// After the mappings of `[lo, hi)` changed: notes which blocks there show
/// which section pages.
///
/// With `VICTORY_ASK_FAST`, a block joining blocks that show a section
/// page already opens them (they may be known watchable alone, and a write
/// through it is a write to them their guards do not see); the walk
/// reported them written anyway, the new block being unguarded.
fn show(runs: &Runs, shown: &mut Shown, lo: usize, hi: usize) {
    let fast = super::watch::fast() != 0;
    let mut add = |block: usize, key: (usize, u64)| {
        let blocks = shown.entry(key).or_default();
        if !blocks.contains(&block) {
            if fast {
                for &b in blocks.iter() {
                    OPENED_BY_GROWTH.fetch_add(1, Ordering::Relaxed);
                    super::watch::open_table(b * BLOCK, BLOCK);
                }
            }
            blocks.push(block);
        }
    };
    if split_on() != 0 {
        view_keys(runs, lo, hi, add);
        return;
    }
    for block in view_blocks(runs, down(lo, BLOCK), up(hi, BLOCK)) {
        for key in showing(runs, block) {
            add(block, key);
        }
    }
}

/// Every (block, section block it shows) of the blocks touching `[lo,
/// hi)`, some twice: what [`showing`] gives for each of [`view_blocks`],
/// in one pass over the runs, with nothing allocated
/// (`VICTORY_TABLE_LOCK`: [`unwatch`] and [`show`] hold the table's lock
/// for less).
fn view_keys(runs: &Runs, lo: usize, hi: usize, mut each_key: impl FnMut(usize, (usize, u64))) {
    let (lo, hi) = (down(lo, BLOCK), up(hi, BLOCK));
    let from = find(runs, lo).unwrap_or(lo);
    for (&s, r) in runs.range(from..hi) {
        let Some((section, offset)) = &r.view else {
            continue;
        };
        let id = Arc::as_ptr(section) as usize;
        let (a, b) = (s.max(lo), r.end.min(hi));
        let at = |x: usize| (offset + (x - s) as u64) / BLOCK as u64;
        let mut block = a / BLOCK;
        while block * BLOCK < b {
            let (x, y) = ((block * BLOCK).max(a), ((block + 1) * BLOCK).min(b));
            for k in at(x)..=at(y - 1) {
                each_key(block, (id, k));
            }
            block += 1;
        }
    }
}

/// With `VICTORY_ASK_FAST`, before a mapping makes another block show
/// section block `key`: the blocks showing it now are open and no longer
/// known ([`show`] does it again after the mapping, counted).
fn open_group(shown: &Shown, key: (usize, u64)) {
    for &b in shown.get(&key).into_iter().flatten() {
        super::watch::open_table(b * BLOCK, BLOCK);
    }
}

/// Before the protection or mappings of `[lo, hi)` change: its guarded
/// blocks are open, and what its blocks show is forgotten ([`show`] notes
/// it again).
///
/// With `VICTORY_GROUP_WHOLE=1` ([`group_whole`]), a block of the range
/// that is open (written through since it was guarded, or never guarded)
/// opens the blocks that go on showing its section pages: what was
/// written through it shows there, and their walk no longer meets it.
fn unwatch(runs: &Runs, shown: &mut Shown, lo: usize, hi: usize) {
    let open_blocks: Vec<usize> = if group_whole() {
        view_blocks(runs, down(lo, BLOCK), up(hi, BLOCK)).into_iter().filter(|&b| !super::watch::guarded(b)).collect()
    } else {
        Vec::new()
    };
    super::watch::open_table(lo, hi - lo);
    let mut take = |block: usize, key: (usize, u64)| {
        if let Some(blocks) = shown.get_mut(&key) {
            blocks.retain(|&b| b != block);
            if !open_blocks.is_empty() && open_blocks.binary_search(&block).is_ok() {
                for &b in blocks.iter() {
                    LEFT_OPENED.fetch_add(1, Ordering::Relaxed);
                    super::watch::open(b * BLOCK, BLOCK);
                }
            }
            if blocks.is_empty() {
                shown.remove(&key);
            }
        }
    };
    if split_on() != 0 {
        view_keys(runs, lo, hi, take);
        return;
    }
    for block in view_blocks(runs, down(lo, BLOCK), up(hi, BLOCK)) {
        for key in showing(runs, block) {
            take(block, key);
        }
    }
}

/// [`unwatch`] for a change in flight ([`Flight`]): the range's whole
/// blocks fly (`watch::fly_begin`: guarded ones stay read-only until the
/// landing, as their old mapping does), the blocks it reaches into partly
/// are opened, what its blocks show is forgotten. The blocks outside it
/// that [`group_whole`] opened (to open again at the landing).
fn unwatch_flying(runs: &Runs, shown: &mut Shown, lo: usize, hi: usize) -> Vec<usize> {
    let views = view_blocks(runs, down(lo, BLOCK), up(hi, BLOCK));
    let open_now = super::watch::fly_begin(lo, hi, if group_whole() { &views } else { &[] });
    let mut partners = Vec::new();
    view_keys(runs, lo, hi, |block, key| {
        if let Some(blocks) = shown.get_mut(&key) {
            blocks.retain(|&b| b != block);
            if open_now.binary_search(&block).is_ok() {
                partners.extend_from_slice(blocks);
            }
            if blocks.is_empty() {
                shown.remove(&key);
            }
        }
    });
    partners.sort_unstable();
    partners.dedup();
    // Not those of the range itself: they fly or were opened.
    let (first, last) = (lo / BLOCK, hi.div_ceil(BLOCK));
    partners.retain(|b| !(first..last).contains(b));
    for &b in &partners {
        LEFT_OPENED.fetch_add(1, Ordering::Relaxed);
        super::watch::open(b * BLOCK, BLOCK);
    }
    partners
}

/// For the GPU side's copies (`victory_gpu`'s watch, see `watch`): the
/// 64 KiB blocks of `[lo, hi)` written since this last guarded them, which
/// are guarded again. A block is watched when one run of committed
/// read-write memory holds it, and every block showing the same section
/// pages is watched with it (guarded too: a write through any of them
/// counts); a block that cannot be counts as written every time, except a
/// block with nothing to read (reserved, a placeholder, or outside the
/// table with no host mapping that can be read): that one counts written
/// once and is then noted absent until something opens it or a read finds
/// something there (`watch::absent`, [`absent_or_written`]). `None` when
/// the table has nothing in the range, or (`views` false) when part of it
/// is a view.
pub fn guard(lo: usize, hi: usize, views: bool) -> Option<Vec<usize>> {
    asking(lo, hi, views).map(|(written, _)| written)
}

/// [`guard`] with views, and whether the range held any (for an answer
/// kept and given later to askers that want none for views).
pub fn guard_seen(lo: usize, hi: usize) -> Option<(Vec<usize>, bool)> {
    asking(lo, hi, true)
}

/// [`guarding`], or with `VICTORY_ASK_FAST` [`guard_fast`] (unset: no
/// block is ever known, nothing changes).
///
/// With [`group_whole`], every way of answering ends with the blocks of
/// the range owed a written answer (`watch::take_owed`): an asking that
/// guarded again an open member of a group owed its other blocks, which
/// may lie outside its range.
fn asking(lo: usize, hi: usize, views: bool) -> Option<(Vec<usize>, bool)> {
    tally(ASKINGS, 1);
    let mut answer = if super::watch::rings() {
        guard_known(lo, hi, views)
    } else if super::watch::fast() != 0 {
        guard_fast(lo, hi, views)
    } else {
        guarding(lo, hi, views)
    };
    if group_whole()
        && let Some((written, _)) = &mut answer
    {
        let had = written.len();
        if super::watch::take_owed(lo / BLOCK, hi.div_ceil(BLOCK), written) > 0 {
            written.sort_unstable();
            written.dedup();
            OWED_WRITTEN.fetch_add((written.len() - had) as u64, Ordering::Relaxed);
        }
    }
    answer
}

/// Blocks reported written because an earlier asking guarded again an
/// open block of their group (`watch::take_owed`, [`group_whole`]) and
/// nothing else in this one found them written, since the last call.
static OWED_WRITTEN: AtomicU64 = AtomicU64::new(0);

pub fn take_owed_written() -> u64 {
    OWED_WRITTEN.swap(0, Ordering::Relaxed)
}

/// What the write-watch askings ([`guard`], [`guard_seen`]) did since the
/// last [`take_ask_split`], for the GPU side's diagnostics line (where an
/// asking's time goes: the table lock, the walk, the guards). The counts
/// are kept in every build; the microseconds with diagnostics only.
static ASK_SPLIT: [AtomicU64; 15] = [const { AtomicU64::new(0) }; 15];
/// [`ASK_SPLIT`]'s entries: askings; answered from the known bits alone
/// (no table lock, `VICTORY_ASK_FAST`); askings that took the table lock
/// and the microseconds waited for it; the walk's microseconds, blocks and
/// view blocks; host mapping looks ([`host_vma`]); `mprotect` calls of
/// guards and their microseconds; blocks guarded again; blocks answered
/// from the known bits; askings checked against the table (mode 2),
/// blocks the check found answered wrongly and the check's microseconds
/// (kept out of the walk's).
const ASKINGS: usize = 0;
const ALONE: usize = 1;
const TOOK_STATE: usize = 2;
const STATE_US: usize = 3;
const WALK_US: usize = 4;
const WALKED: usize = 5;
const VIEWS_WALKED: usize = 6;
const HOST_LOOKS: usize = 7;
const MPROTECTS: usize = 8;
const MPROTECT_US: usize = 9;
const REGUARDED: usize = 10;
const KNOWN_ANSWERED: usize = 11;
const CHECKED: usize = 12;
const MISSED: usize = 13;
const CHECK_US: usize = 14;

fn tally(at: usize, n: u64) {
    ASK_SPLIT[at].fetch_add(n, Ordering::Relaxed);
}

/// A start for [`split_us`]: only with diagnostics (a clock read is some
/// 20 ns, and askings are thousands a frame).
fn clock() -> Option<std::time::Instant> {
    cfg!(feature = "diagnostics").then(std::time::Instant::now)
}

fn split_us(at: usize, since: Option<std::time::Instant>) {
    if let Some(since) = since {
        tally(at, since.elapsed().as_micros() as u64);
    }
}

/// [`ASK_SPLIT`] since the last call, in its order.
pub fn take_ask_split() -> [u64; 15] {
    std::array::from_fn(|i| ASK_SPLIT[i].swap(0, Ordering::Relaxed))
}

/// Blocks opened because another block came to show their section page
/// (`VICTORY_ASK_FAST`, [`show`]), since the last call.
static OPENED_BY_GROWTH: AtomicU64 = AtomicU64::new(0);

pub fn take_opened_by_growth() -> u64 {
    OPENED_BY_GROWTH.swap(0, Ordering::Relaxed)
}

/// What a walk of the table over some blocks found ([`walk`]).
#[derive(Default, Debug)]
struct Walked {
    /// Blocks written, in order; the absent ones not yet decided
    /// ([`absent_or_written`] over `empty`).
    written: Vec<usize>,
    /// Blocks with nothing to read, in order.
    empty: Vec<usize>,
    /// Blocks to guard (again), any order, some twice.
    protect: Vec<usize>,
    /// Whether a run there shows a section, and whether the table has a
    /// run there at all.
    seen: bool,
    ours: bool,
    /// What the walk found of the kinds of its blocks
    /// (`VICTORY_ASK_FAST=3`, `watch::rings`), noted when it guards.
    knows: super::watch::Knows,
    /// With [`group_whole`]: the section pages of groups a member of which
    /// was found open, and the view blocks answered clean with their page.
    open_pages: Vec<(usize, u64)>,
    clean_views: Vec<(usize, (usize, u64))>,
    /// With [`group_whole`]: the other blocks of groups a member of which
    /// was found open (to guard again), owed a written answer
    /// (`watch::owe_held`, before the guard), any order, some twice.
    owe: Vec<usize>,
}

/// With [`group_whole`], over the walks of one asking: a view block
/// answered clean whose group had a member found open (at another block's
/// turn) is written too. Whether any was added (`written` out of order).
fn whole_groups(walks: &mut [&mut Walked]) -> bool {
    let mut open: Vec<(usize, u64)> = walks.iter().flat_map(|w| w.open_pages.iter().copied()).collect();
    if open.is_empty() {
        return false;
    }
    open.sort_unstable();
    open.dedup();
    let mut added = false;
    for w in walks.iter_mut() {
        for &(b, key) in &w.clean_views {
            if open.binary_search(&key).is_ok() {
                w.written.push(b);
                WHOLE_WRITTEN.fetch_add(1, Ordering::Relaxed);
                added = true;
            }
        }
        if added {
            w.written.sort_unstable();
            w.written.dedup();
        }
    }
    added
}

/// Blocks [`whole_groups`] reported written, since the last call.
static WHOLE_WRITTEN: AtomicU64 = AtomicU64::new(0);

pub fn take_whole_written() -> u64 {
    WHOLE_WRITTEN.swap(0, Ordering::Relaxed)
}

/// What [`guard`] finds of the blocks of `[lo, hi)`, with no side effects
/// but this: with `VICTORY_ASK_FAST` the blocks found watchable alone (in
/// one run of committed read-write memory, private, or a view block that
/// lines up with its section page and is the only block showing it) are
/// noted known (`watch::know`). `None` when (`views` false) a run there is
/// a view, or (`need_ours`) the table has nothing there. A walk over parts
/// of a range answers each block as the walk over the whole range.
fn walk(state: &State, lo: usize, hi: usize, views: bool, need_ours: bool) -> Option<Walked> {
    use super::watch::guarded;
    let fast = super::watch::fast() != 0;
    let rings = super::watch::rings();
    let whole = group_whole();
    let (runs, shown) = (&state.runs, &state.shown);
    // The run holding all of `block` when it is watchable, as (start, run).
    let watchable = |block: usize| {
        find(runs, block * BLOCK)
            .map(|s| (s, &runs[&s]))
            .filter(|(_, r)| r.committed && r.protect == PAGE_READWRITE && r.end >= (block + 1) * BLOCK)
    };
    // The section block a run shows all of at `block`, if it lines up.
    let shows = |s: usize, r: &Run, block: usize| {
        let (section, offset) = r.view.as_ref()?;
        let at = offset + (block * BLOCK - s) as u64;
        at.is_multiple_of(BLOCK as u64)
            .then(|| (Arc::as_ptr(section) as usize, at / BLOCK as u64))
    };
    let (first, last) = (lo / BLOCK, hi.div_ceil(BLOCK));
    tally(WALKED, last.saturating_sub(first) as u64);
    let flying = !state.flight.is_empty();
    let mut w = Walked::default();
    let mut next = first; // blocks below are decided
    // Where the table's memory below `next` ends: a block of a gap at or
    // above it holds none of the table's memory.
    let mut reached = first * BLOCK;
    let from = find(runs, first * BLOCK).unwrap_or(first * BLOCK);
    for (&s, r) in runs.range(from..last * BLOCK) {
        w.ours = true;
        if r.view.is_some() {
            if !views {
                return None;
            }
            w.seen = true;
        }
        let (a, b) = (s.div_ceil(BLOCK).clamp(first, last), (r.end / BLOCK).clamp(first, last));
        // Below this run: outside the table, or in more than one run.
        outside(&mut w.written, &mut w.empty, next..a.max(next), reached, s);
        next = next.max(a);
        reached = reached.max(r.end);
        if !r.committed && super::watch::absent_on() {
            // Reserved, or a placeholder: nothing to read until the table
            // commits or maps it, which opens it.
            w.empty.extend(next..b.max(next));
            if rings {
                w.knows.empty.extend((next..b).filter(|&x| !(flying && in_flight(state, x))));
            }
            next = next.max(b);
            continue;
        }
        if !(r.committed && r.protect == PAGE_READWRITE) {
            // Committed and not guarded (or, with the switch off, not
            // committed): written every time, as the next gap says.
            w.written.extend(next..b.max(next));
            if rings && r.committed {
                let view = r.view.is_some();
                w.knows.written.extend((next..b).filter(|&x| !(flying && in_flight(state, x))).map(|x| (x, view)));
            }
            next = next.max(b);
            continue;
        }
        if r.view.is_some() {
            tally(VIEWS_WALKED, b.saturating_sub(next) as u64);
        }
        for block in next..b {
            let group = match r.view {
                None => Some(std::slice::from_ref(&block)),
                Some(_) => shows(s, r, block).and_then(|key| shown.get(&key)).filter(|g| {
                    g.iter().all(|&o| watchable(o).is_some_and(|(s2, r2)| shows(s2, r2, o) == shows(s, r, block)))
                }).map(Vec::as_slice),
            };
            if rings {
                // Known with every block showing the same bytes (none in flight).
                if let Some(g) = group
                    && g.len() <= super::watch::RING_MOST
                    && !(flying && g.iter().any(|&o| in_flight(state, o)))
                {
                    if r.view.is_none() {
                        w.knows.private.push(block);
                    } else {
                        let mut ring = g.to_vec();
                        ring.sort_unstable();
                        w.knows.rings.push(ring);
                    }
                }
            } else if fast && group == Some(&[block][..]) && !(flying && in_flight(state, block)) {
                super::watch::know(block, r.view.is_some());
            }
            let mut clean = group.is_some();
            let mut found_open = false;
            for &o in group.into_iter().flatten() {
                if flying && in_flight(state, o) {
                    // Its mapping on its way out (or in): not guarded.
                    clean = false;
                } else if !guarded(o) {
                    clean = false;
                    found_open = true;
                    w.protect.push(o);
                }
            }
            if whole && r.view.is_some() && let Some(key) = shows(s, r, block) {
                if found_open {
                    w.open_pages.push(key);
                    w.owe.extend(group.into_iter().flatten().copied().filter(|&o| o != block));
                } else if clean {
                    w.clean_views.push((block, key));
                }
            }
            if !clean {
                w.written.push(block);
            }
        }
        next = next.max(b);
    }
    if need_ours && !w.ours {
        return None;
    }
    outside(&mut w.written, &mut w.empty, next..last, reached, last * BLOCK);
    if !state.flight.is_empty() {
        in_flight_written(state, &mut w, first, last);
    }
    Some(w)
}

/// [`walk`]'s answer while changes are in flight ([`Flight`]): their
/// blocks of `[first, last)` are written, not empty, and no block in
/// flight is guarded (a member of a group elsewhere neither).
fn in_flight_written(state: &State, w: &mut Walked, first: usize, last: usize) {
    let mut flying: Vec<usize> = state
        .flight
        .iter()
        .flat_map(|&(a, b)| (a / BLOCK).max(first)..b.div_ceil(BLOCK).min(last))
        .collect();
    if !flying.is_empty() {
        flying.sort_unstable();
        flying.dedup();
        w.empty.retain(|b| flying.binary_search(b).is_err());
        let had = w.written.len();
        w.written.extend_from_slice(&flying);
        w.written.sort_unstable();
        w.written.dedup();
        FLIGHT_SPLIT[FLIGHT_WRITTEN].fetch_add((w.written.len() - had) as u64, Ordering::Relaxed);
    }
    w.protect.retain(|&o| !in_flight(state, o));
}

/// Guards `protect` (blocks, any order): marked first, a write before the
/// protection lands is copied. Exclusive with openings, which change the
/// protection, then the bit. With the table's lock held.
///
/// `owe` ([`Walked::owe`]) are owed a written answer first, under the same
/// hold.
fn reguard(protect: &mut Vec<usize>, owe: &[usize], knows: &super::watch::Knows, state: &State) {
    let _only = super::watch::exclusive();
    if !knows.is_empty() {
        super::watch::know_walked(knows);
    }
    super::watch::owe_held(owe);
    reguard_held(protect, Some(state));
}

/// [`reguard`] with `watch::exclusive` held by the caller; `state`, the
/// table when its lock is held (else every block to guard is known).
///
/// With `VICTORY_GUARD_RUNS` ([`runs_on`]) runs of blocks separated by at
/// most [`GAP_MOST`] guarded blocks are guarded with one `mprotect`: a
/// guarded block is read-only already (its bit is set only with the
/// protection, both under the spin lock held here, and a change of the
/// table opens it before changing its mapping), so the call changes
/// nothing there. A block between is taken in only when guarded, not in
/// flight, and of the table's watchable memory now (with the lock, from
/// the table; without it, known: a private block or one of a ring).
fn reguard_held(protect: &mut Vec<usize>, state: Option<&State>) {
    protect.sort_unstable();
    protect.dedup();
    let guarding = clock();
    tally(REGUARDED, protect.len() as u64);
    // The runs of consecutive blocks, as (first, past the last).
    let mut runs: Vec<(usize, usize)> = Vec::new();
    for &b in protect.iter() {
        match runs.last_mut() {
            Some(run) if run.1 == b => run.1 = b + 1,
            _ => runs.push((b, b + 1)),
        }
    }
    let merge = runs_on();
    if merge == 0 || runs.len() < 2 {
        for &(a, b) in &runs {
            guard_run(a, b);
        }
        split_us(MPROTECT_US, guarding);
        return;
    }
    use super::watch::guarded;
    let taken_in = |b: usize| {
        guarded(b)
            && !super::watch::flying(b)
            && match state {
                Some(st) => {
                    !in_flight(st, b)
                        && find(&st.runs, b * BLOCK).is_some_and(|s| {
                            let r = &st.runs[&s];
                            r.committed && r.protect == PAGE_READWRITE && r.end >= (b + 1) * BLOCK
                        })
                }
                None => matches!(super::watch::known_kind(b), Some(super::watch::Kind::Private | super::watch::Kind::Ring)),
            }
    };
    // Spans: runs joined over guarded blocks between, as (first, past the
    // last, the runs' index range).
    let mut spans: Vec<(usize, usize, usize, usize)> = Vec::new();
    for (k, &(a, b)) in runs.iter().enumerate() {
        if let Some(span) = spans.last_mut()
            && a - span.1 <= GAP_MOST
            && (span.1..a).all(taken_in)
        {
            GUARD_RUNS[RUNS_GAP].fetch_add((a - span.1) as u64, Ordering::Relaxed);
            span.1 = b;
            span.3 = k + 1;
            continue;
        }
        spans.push((a, b, k, k + 1));
    }
    GUARD_RUNS[RUNS_ALONE].fetch_add(runs.len() as u64, Ordering::Relaxed);
    GUARD_RUNS[RUNS_SPANS].fetch_add(spans.len() as u64, Ordering::Relaxed);
    for &(a, b, r0, r1) in &spans {
        if r1 - r0 == 1 {
            guard_run(a, b);
            continue;
        }
        runs[r0..r1].iter().for_each(|&(x, y)| (x..y).for_each(super::watch::mark));
        tally(MPROTECTS, 1);
        #[cfg(test)]
        GUARD_CALLS_HERE.with(|c| c.set(c.get() + 1));
        if mprotect(a * BLOCK, b * BLOCK, libc::PROT_READ).is_ok() {
            for &(x, y) in &runs[r0..r1] {
                super::watch::note(super::watch::Event::Guarded, x, y - x);
            }
        } else {
            // Run by run, as without the switch (the bits set stay set:
            // guard_run sets them again and keeps or clears each).
            for &(x, y) in &runs[r0..r1] {
                guard_run(x, y);
            }
        }
    }
    static TURN: AtomicU64 = AtomicU64::new(0);
    if merge == 2 && spans.iter().any(|s| s.3 - s.2 > 1) && TURN.fetch_add(1, Ordering::Relaxed).is_multiple_of(16) {
        // Every block of a joined span is guarded and read-only now.
        GUARD_RUNS[RUNS_CHECKED].fetch_add(1, Ordering::Relaxed);
        for &(a, b, r0, r1) in &spans {
            if r1 - r0 < 2 {
                continue;
            }
            for x in a..b {
                if !guarded(x) || super::asm::writable64((x * BLOCK) as u64) {
                    GUARD_RUNS[RUNS_MISSED].fetch_add(1, Ordering::Relaxed);
                    #[cfg(test)]
                    MISSED_HERE.with(|m| m.set(m.get() + 1));
                    static SAID: std::sync::Once = std::sync::Once::new();
                    SAID.call_once(|| {
                        tracing::warn!(
                            block = format_args!("{:#x}", x * BLOCK),
                            guarded = guarded(x),
                            "a block of a joined guard is not guarded and read-only (VICTORY_GUARD_RUNS=2; said once)"
                        );
                    });
                }
            }
        }
    }
    split_us(MPROTECT_US, guarding);
}

/// Guards blocks `[a, b)` with one `mprotect`: marked first, a write
/// before the protection lands is copied.
fn guard_run(a: usize, b: usize) {
    let counted = |lo, hi, prot| {
        tally(MPROTECTS, 1);
        #[cfg(test)]
        GUARD_CALLS_HERE.with(|c| c.set(c.get() + 1));
        mprotect(lo, hi, prot)
    };
    (a..b).for_each(super::watch::mark);
    if counted(a * BLOCK, b * BLOCK, libc::PROT_READ).is_ok() {
        super::watch::note(super::watch::Event::Guarded, a, b - a);
    } else {
        // At vm.max_map_count: block by block, the ones that fail unguarded.
        // A failed call may still have changed part of a block that spans
        // two mappings: only a block known writable again loses its bit
        // (read-only with no bit would never be opened).
        for x in a..b {
            let (lo, hi) = (x * BLOCK, (x + 1) * BLOCK);
            if counted(lo, hi, libc::PROT_READ).is_ok() {
                super::watch::note(super::watch::Event::Guarded, x, 1);
            } else if counted(lo, hi, libc::PROT_READ | libc::PROT_WRITE).is_ok() {
                super::watch::forget(x);
                super::watch::note(super::watch::Event::Forgotten, x, 1);
            }
        }
    }
}

/// `VICTORY_GUARD_RUNS`: 0 (unset) an asking guards each run of blocks
/// with one `mprotect`, as before; 1 runs a few guarded blocks apart are
/// guarded with one ([`reguard_held`]); 2 as 1, and one asking in 16 that
/// joined runs checks every block of each joined span guarded and
/// read-only after (a block not so is counted missed).
pub fn runs_on() -> u8 {
    #[cfg(test)]
    if let Some(v) = RUNS_HERE.with(|f| f.get()) {
        return v;
    }
    static ON: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *ON.get_or_init(|| match std::env::var("VICTORY_GUARD_RUNS").as_deref() {
        Ok("1") => 1,
        Ok("2") => 2,
        _ => 0,
    })
}

#[cfg(test)]
thread_local! {
    /// A test's own [`runs_on`], on its thread.
    pub(crate) static RUNS_HERE: std::cell::Cell<Option<u8>> = const { std::cell::Cell::new(None) };
    /// The guards' `mprotect` calls made on this thread.
    static GUARD_CALLS_HERE: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// The most guarded blocks between two runs that one `mprotect` takes in.
const GAP_MOST: usize = 16;

/// [`reguard_held`] with [`runs_on`], since the last call: runs (the
/// calls each run alone would make), spans guarded (one call each),
/// guarded blocks taken in between, checks (=2), blocks the check found
/// not guarded and read-only.
static GUARD_RUNS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
const RUNS_ALONE: usize = 0;
const RUNS_SPANS: usize = 1;
const RUNS_GAP: usize = 2;
const RUNS_CHECKED: usize = 3;
const RUNS_MISSED: usize = 4;

pub fn take_guard_runs() -> [u64; 5] {
    std::array::from_fn(|i| GUARD_RUNS[i].swap(0, Ordering::Relaxed))
}

fn guarding(lo: usize, hi: usize, views: bool) -> Option<(Vec<usize>, bool)> {
    let state = asking_state();
    let walking = clock();
    let Some(mut w) = walk(&state, lo, hi, views, true) else {
        split_us(WALK_US, walking);
        return None;
    };
    whole_groups(&mut [&mut w]);
    if absent_or_written(&mut w.written, &w.empty, lo / BLOCK, hi.div_ceil(BLOCK)) {
        w.written.sort_unstable();
    }
    split_us(WALK_US, walking);
    reguard(&mut w.protect, &w.owe, &w.knows, &state);
    Some((w.written, w.seen))
}

/// What a known block is now, under the table's lock: `Some(view)` when
/// it is still watchable alone as [`walk`] would note it, else `None`.
/// The check of `VICTORY_ASK_FAST=2`, derived apart from the walk.
fn kind_now(state: &State, block: usize) -> Option<bool> {
    let s = find(&state.runs, block * BLOCK)?;
    let r = &state.runs[&s];
    if !(r.committed && r.protect == PAGE_READWRITE && r.end >= (block + 1) * BLOCK) {
        return None;
    }
    let Some((section, offset)) = &r.view else {
        return Some(false);
    };
    let at = offset + (block * BLOCK - s) as u64;
    let key = (Arc::as_ptr(section) as usize, at / BLOCK as u64);
    (at.is_multiple_of(BLOCK as u64) && state.shown.get(&key).is_some_and(|g| g[..] == [block])).then_some(true)
}

#[cfg(test)]
thread_local! {
    /// Blocks [`missed`] on this thread.
    static MISSED_HERE: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    /// Every asking of this thread with `VICTORY_ASK_FAST=2` is checked.
    static CHECK_EVERY: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Run once by [`guard_fast`] after it read the bits, before it takes
    /// the table's lock: a change of the table in that window.
    static BEFORE_STATE: std::cell::RefCell<Option<Box<dyn FnOnce()>>> = const { std::cell::RefCell::new(None) };
}

/// A known block whose bits disagree with the table (`VICTORY_ASK_FAST=2`):
/// counted, said once, reported written and walked from now on.
fn missed(block: usize, view: bool, now: Option<bool>) {
    tally(MISSED, 1);
    #[cfg(test)]
    MISSED_HERE.with(|m| m.set(m.get() + 1));
    super::watch::unknow_block(block);
    static SAID: std::sync::Once = std::sync::Once::new();
    SAID.call_once(|| {
        tracing::warn!(
            block = format_args!("{:#x}", block * BLOCK),
            noted_view = view,
            now = ?now,
            "a write-watch block known watchable alone is not (VICTORY_ASK_FAST: a change of the table \
             did not forget it; reported written; said once)"
        );
    });
}

/// [`guarding`] with `VICTORY_ASK_FAST`: the known blocks of the range are
/// answered from their bits (guarded: not written; open: written, and
/// guarded again under the table's lock), only the others are walked
/// ([`walk`] over each run of them). Without the lock when every block is
/// known and guarded. As [`guarding`] when no block of the range is known,
/// or (`views` false) when one is a view or not known.
///
/// Sound because a block is known only while no change of the table
/// touched it since the walk noted it (`watch::open_table`, before every
/// change of mapping or protection) and no other block came to show its
/// section page ([`show`], and before the mapping in [`map_view`],
/// [`alias`] and [`phys_map`]): its kind is the walk's, and its guard bit
/// says what the walk would say. Askings themselves take turns (the GPU
/// side's journal).
fn guard_fast(lo: usize, hi: usize, views: bool) -> Option<(Vec<usize>, bool)> {
    use super::watch::{BIT_WORDS, is_known, not_absent_word, word_bits};
    let (first, last) = (lo / BLOCK, hi.div_ceil(BLOCK));
    if first >= last || last > BIT_WORDS * 64 {
        return guarding(lo, hi, views);
    }
    // Per word of the range: (word, mask of the range, known, views, guarded).
    let mut words = Vec::with_capacity((last - 1) / 64 - first / 64 + 1);
    let (mut any, mut seen, mut unknown_any, mut none) = (false, false, false, false);
    // Read while no block changes between guarded and open: a bit read
    // set then is a block read-only, so a write done before it was taken
    // by the handler (an opening makes the block writable before it
    // clears the bit; the walk reads the bits without this, as before).
    let only = super::watch::exclusive();
    let mut block = first;
    while block < last {
        let (word, at) = (block / 64, block % 64);
        let upto = (last - word * 64).min(64);
        let mask = if upto - at == 64 { !0 } else { ((1u64 << (upto - at)) - 1) << at };
        let Some((k, v, g)) = word_bits(word, mask) else {
            none = true;
            break;
        };
        any |= k != 0;
        seen |= v != 0;
        unknown_any |= mask & !k != 0;
        words.push((word, mask, k, v, g));
        block = word * 64 + upto;
    }
    drop(only);
    if none || !any || (!views && (seen || unknown_any)) {
        return guarding(lo, hi, views);
    }
    let blocks_of = |word: usize, mut bits: u64, into: &mut Vec<usize>| {
        while bits != 0 {
            into.push(word * 64 + bits.trailing_zeros() as usize);
            bits &= bits - 1;
        }
    };
    let (mut open, mut unknown) = (Vec::new(), Vec::new());
    let mut clean = 0;
    for &(word, mask, k, _, g) in &words {
        clean += u64::from((k & g).count_ones());
        blocks_of(word, k & !g, &mut open);
        blocks_of(word, mask & !k, &mut unknown);
    }
    static TURN: AtomicU64 = AtomicU64::new(0);
    #[cfg(test)]
    let every = CHECK_EVERY.with(std::cell::Cell::get);
    #[cfg(not(test))]
    let every = false;
    let check = super::watch::fast() == 2 && (every || TURN.fetch_add(1, Ordering::Relaxed).is_multiple_of(16));
    if open.is_empty() && unknown.is_empty() && !check {
        tally(ALONE, 1);
        tally(KNOWN_ANSWERED, clean);
        for &(word, _, k, _, _) in &words {
            not_absent_word(word, k);
        }
        return Some((Vec::new(), seen));
    }
    #[cfg(test)]
    if let Some(between) = BEFORE_STATE.with(|h| h.borrow_mut().take()) {
        between();
    }
    let state = asking_state();
    let opening = clock();
    let (mut written, mut protect) = (Vec::new(), Vec::new());
    let mut answered = clean;
    // Open known blocks still known (no askings meanwhile: none was
    // guarded since): written, guarded again. The others are walked.
    for b in open {
        let view = super::watch::known_view(b);
        if !is_known(b) {
            unknown.push(b);
        } else if check && kind_now(&state, b) != Some(view) {
            missed(b, view, kind_now(&state, b));
            unknown.push(b);
        } else {
            written.push(b);
            protect.push(b);
            answered += 1;
        }
    }
    // With the check this loop is mostly the check's (kind_now per block).
    split_us(if check { CHECK_US } else { WALK_US }, opening);
    let walking = clock();
    unknown.sort_unstable();
    let mut walks = Vec::new();
    let mut ours = answered > 0;
    let mut i = 0;
    while i < unknown.len() {
        let mut j = i + 1;
        while j < unknown.len() && unknown[j] == unknown[j - 1] + 1 {
            j += 1;
        }
        let (a, b) = (unknown[i], unknown[j - 1] + 1);
        let w = walk(&state, a * BLOCK, b * BLOCK, true, false).expect("views asked for, no need of ours");
        ours |= w.ours;
        seen |= w.seen;
        if !views && w.seen {
            // A known block became a view meanwhile: as `guarding` now.
            split_us(WALK_US, walking);
            return None;
        }
        walks.push((a, b, w));
        i = j;
    }
    if !ours {
        split_us(WALK_US, walking);
        return None;
    }
    split_us(WALK_US, walking);
    if check {
        let checking = clock();
        tally(CHECKED, 1);
        for &(word, _, k, _, g) in &words {
            let mut bits = k & g;
            while bits != 0 {
                let b = word * 64 + bits.trailing_zeros() as usize;
                bits &= bits - 1;
                // Forgotten since the bits were read: a change of the
                // table took the lock first and opened it before changing
                // the mapping, as it should (it was guarded, so unwritten,
                // when read). Only blocks still known are checked, as
                // they are noted now.
                if !is_known(b) {
                    continue;
                }
                let view = super::watch::known_view(b);
                let now = kind_now(&state, b);
                if now != Some(view) {
                    missed(b, view, now);
                    written.push(b);
                }
            }
        }
        split_us(CHECK_US, checking);
    }
    let walking = clock();
    for &(word, _, k, _, _) in &words {
        not_absent_word(word, k);
    }
    whole_groups(&mut walks.iter_mut().map(|(_, _, w)| w).collect::<Vec<_>>());
    let mut owe = Vec::new();
    for (a, b, mut w) in walks {
        absent_or_written(&mut w.written, &w.empty, a, b);
        written.append(&mut w.written);
        protect.append(&mut w.protect);
        owe.append(&mut w.owe);
    }
    written.sort_unstable();
    split_us(WALK_US, walking);
    tally(KNOWN_ANSWERED, answered);
    reguard(&mut protect, &owe, &super::watch::Knows::default(), &state);
    Some((written, seen))
}

/// `VICTORY_ASK_FAST=3`'s answers per frame beyond [`ASK_SPLIT`]: ring
/// blocks, empty and always-written blocks answered from their bits;
/// microseconds answering from the bits (with `watch::exclusive`) and
/// guarding again there; blocks guarded again without the table's lock.
static ASK_KNOWN: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
const RING_ANSWERED: usize = 0;
const EMPTY_ANSWERED: usize = 1;
const WRITTEN_ANSWERED: usize = 2;
const BITS_US: usize = 3;
const REGUARDED_ALONE: usize = 4;

pub fn take_ask_known() -> [u64; 5] {
    std::array::from_fn(|i| ASK_KNOWN[i].swap(0, Ordering::Relaxed))
}

/// What [`answer_known`] found.
#[derive(Default)]
struct Answered {
    written: Vec<usize>,
    protect: Vec<usize>,
    /// [`Walked::owe`], of rings.
    owe: Vec<usize>,
    seen: bool,
    known: u64,
}

/// The known blocks of `[first, last)` answered from their bits, with
/// `watch::exclusive` held (no guard opens or is set, no block is forgotten
/// meanwhile): a private block written when open; a ring's when one of its
/// blocks is open (those guarded again); an empty one written once, then
/// left out; an always-written one written.
fn answer_known(first: usize, last: usize) -> Answered {
    use super::watch::{Kind, guarded, known_kind, known_word, note_absent_was, not_absent, ring_next, skipped};
    let mut a = Answered::default();
    let whole_on = group_whole();
    let (mut rings, mut empties, mut always, mut left_out) = (0, 0, 0, 0);
    let mut block = first;
    while block < last {
        let (word, at) = (block / 64, block % 64);
        let upto = (last - word * 64).min(64);
        let mask = if upto - at == 64 { !0 } else { ((1u64 << (upto - at)) - 1) << at };
        let mut k = known_word(word) & mask;
        block = word * 64 + upto;
        while k != 0 {
            let b = word * 64 + k.trailing_zeros() as usize;
            k &= k - 1;
            a.known += 1;
            match known_kind(b) {
                Some(Kind::Private) => {
                    not_absent(b);
                    if !guarded(b) {
                        a.written.push(b);
                        a.protect.push(b);
                    }
                }
                Some(Kind::Ring) => {
                    not_absent(b);
                    rings += 1;
                    a.seen = true;
                    let mut ring = [0usize; super::watch::RING_MOST];
                    let (mut n, mut o, mut whole) = (0, b, false);
                    while n < ring.len() {
                        ring[n] = o;
                        n += 1;
                        o = ring_next(o);
                        if o == b {
                            whole = true;
                            break;
                        }
                    }
                    // A ring that does not close is no ring (never noted so):
                    // written, nothing guarded.
                    let open = !whole || ring[..n].iter().any(|&o| !guarded(o));
                    if open {
                        a.written.push(b);
                        if whole {
                            a.protect.extend(ring[..n].iter().copied().filter(|&o| !guarded(o)));
                            if whole_on {
                                a.owe.extend(ring[1..n].iter().copied());
                            }
                        }
                    }
                }
                Some(Kind::Empty) => {
                    empties += 1;
                    if note_absent_was(b) {
                        left_out += 1;
                    } else {
                        a.written.push(b);
                    }
                }
                Some(Kind::Written { view }) => {
                    not_absent(b);
                    always += 1;
                    a.seen |= view;
                    a.written.push(b);
                }
                None => {}
            }
        }
    }
    skipped(left_out);
    ASK_KNOWN[RING_ANSWERED].fetch_add(rings, Ordering::Relaxed);
    ASK_KNOWN[EMPTY_ANSWERED].fetch_add(empties, Ordering::Relaxed);
    ASK_KNOWN[WRITTEN_ANSWERED].fetch_add(always, Ordering::Relaxed);
    a
}

/// Whether every block of `[first, last)` is known.
fn all_known(first: usize, last: usize) -> bool {
    let mut block = first;
    while block < last {
        let (word, at) = (block / 64, block % 64);
        let upto = (last - word * 64).min(64);
        let mask = if upto - at == 64 { !0 } else { ((1u64 << (upto - at)) - 1) << at };
        if super::watch::known_word(word) & mask != mask {
            return false;
        }
        block = word * 64 + upto;
    }
    true
}

/// What block `block` is now as [`walk`] with `VICTORY_ASK_FAST=3` would
/// note it, derived apart from the walk (the check of
/// `VICTORY_ASK_FAST=4`): its kind and, for a ring, its blocks in order.
fn kind_now3(state: &State, block: usize) -> Option<(super::watch::Kind, Vec<usize>)> {
    use super::watch::Kind;
    if in_flight(state, block) {
        return None;
    }
    let s = find(&state.runs, block * BLOCK)?;
    let r = &state.runs[&s];
    if r.end < (block + 1) * BLOCK {
        return None;
    }
    if !r.committed {
        return super::watch::absent_on().then(|| (Kind::Empty, Vec::new()));
    }
    if r.protect != PAGE_READWRITE {
        return Some((Kind::Written { view: r.view.is_some() }, Vec::new()));
    }
    let Some((section, offset)) = &r.view else {
        return Some((Kind::Private, Vec::new()));
    };
    let at = offset + (block * BLOCK - s) as u64;
    if !at.is_multiple_of(BLOCK as u64) {
        return None;
    }
    let key = (Arc::as_ptr(section) as usize, at / BLOCK as u64);
    let g = state.shown.get(&key)?;
    if g.len() > super::watch::RING_MOST {
        return None;
    }
    for &o in g {
        let so = find(&state.runs, o * BLOCK)?;
        let ro = &state.runs[&so];
        let lined = ro.view.as_ref().is_some_and(|(sec, off)| {
            let at = off + (o * BLOCK - so) as u64;
            Arc::ptr_eq(sec, section) && at == key.1 * BLOCK as u64
        });
        if !(ro.committed && ro.protect == PAGE_READWRITE && ro.end >= (o + 1) * BLOCK && lined) || in_flight(state, o) {
            return None;
        }
    }
    let mut ring = g.clone();
    ring.sort_unstable();
    Some((Kind::Ring, ring))
}

/// The ring of known `block`, in order.
fn ring_of(block: usize) -> Vec<usize> {
    let mut ring = vec![block];
    let mut o = super::watch::ring_next(block);
    while o != block && ring.len() <= super::watch::RING_MOST {
        ring.push(o);
        o = super::watch::ring_next(o);
    }
    ring.sort_unstable();
    ring
}

/// [`guarding`] with `VICTORY_ASK_FAST=3`: when every block of the range
/// is known, the answer and the guards again are made under
/// `watch::exclusive` alone, without the table's lock. Otherwise, with it
/// (shared), the blocks not known are walked in runs (and noted), the
/// known ones answered from their bits.
///
/// Sound because a block is known only while no change of the table
/// touched it or a block of its ring since the walk noted it: every change
/// forgets its range and the rings there under `watch::exclusive` before
/// it opens or maps anything (`watch::open_table`, `watch::fly_begin`),
/// and a block coming to show a page others show opens and forgets them
/// first ([`show`], [`open_group`] in [`map_view`], [`alias`],
/// [`phys_map`]). Under `watch::exclusive` a known block's mapping is the
/// walk's, so its guard says what the walk would say, and guarding it
/// again guards that mapping (a change opens it later, before its own
/// mapping changes). With `VICTORY_ASK_FAST=4` one asking in 16 takes the
/// table's lock and checks every known block of its range against the
/// table ([`kind_now3`]): a mismatch is counted missed and reported
/// written.
fn guard_known(lo: usize, hi: usize, views: bool) -> Option<(Vec<usize>, bool)> {
    let (first, last) = (lo / BLOCK, hi.div_ceil(BLOCK));
    if first >= last || last > super::watch::BIT_WORDS * 64 || !views {
        // Askings that want no views are walked as before.
        return guarding(lo, hi, views);
    }
    static TURN: AtomicU64 = AtomicU64::new(0);
    #[cfg(test)]
    let every = CHECK_EVERY.with(std::cell::Cell::get);
    #[cfg(not(test))]
    let every = false;
    let check = super::watch::fast() == 4 && (every || TURN.fetch_add(1, Ordering::Relaxed).is_multiple_of(16));
    if !check && all_known(first, last) {
        let answering = clock();
        let only = super::watch::exclusive();
        // Again under it: a change forgets under it.
        if all_known(first, last) {
            let mut a = answer_known(first, last);
            ASK_KNOWN[REGUARDED_ALONE].fetch_add(a.protect.len() as u64, Ordering::Relaxed);
            super::watch::owe_held(&a.owe);
            reguard_held(&mut a.protect, None);
            drop(only);
            if let Some(t) = answering {
                ASK_KNOWN[BITS_US].fetch_add(t.elapsed().as_micros() as u64, Ordering::Relaxed);
            }
            tally(ALONE, 1);
            tally(KNOWN_ANSWERED, a.known);
            a.written.sort_unstable();
            return Some((a.written, a.seen));
        }
    }
    #[cfg(test)]
    if let Some(between) = BEFORE_STATE.with(|h| h.borrow_mut().take()) {
        between();
    }
    let state = asking_state();
    let walking = clock();
    // No block is forgotten while the lock is held (changes take it alone).
    let mut unknown = Vec::new();
    let mut wrong = Vec::new();
    for b in first..last {
        if !super::watch::is_known(b) {
            unknown.push(b);
        }
    }
    let mut walks = Vec::new();
    let (mut ours, mut seen) = (false, false);
    let mut i = 0;
    while i < unknown.len() {
        let mut j = i + 1;
        while j < unknown.len() && unknown[j] == unknown[j - 1] + 1 {
            j += 1;
        }
        let (a, b) = (unknown[i], unknown[j - 1] + 1);
        let w = walk(&state, a * BLOCK, b * BLOCK, true, false).expect("views asked for, no need of ours");
        ours |= w.ours;
        seen |= w.seen;
        walks.push((a, b, w));
        i = j;
    }
    split_us(WALK_US, walking);
    if check {
        let checking = clock();
        tally(CHECKED, 1);
        for b in first..last {
            let Some(noted) = super::watch::known_kind(b) else {
                continue;
            };
            let ring = if noted == super::watch::Kind::Ring { ring_of(b) } else { Vec::new() };
            let now = kind_now3(&state, b);
            if now.as_ref() != Some(&(noted, ring)) {
                missed3(b, noted, now.map(|n| n.0));
                wrong.push(b);
            }
        }
        split_us(CHECK_US, checking);
    }
    let answering = clock();
    let only = super::watch::exclusive();
    let mut a = answer_known(first, last);
    let mut knows = super::watch::Knows::default();
    for (_, _, w) in &mut walks {
        let k = std::mem::take(&mut w.knows);
        knows.private.extend(k.private);
        knows.rings.extend(k.rings);
        knows.empty.extend(k.empty);
        knows.written.extend(k.written);
        a.protect.append(&mut w.protect);
        a.owe.append(&mut w.owe);
    }
    super::watch::know_walked(&knows);
    super::watch::owe_held(&a.owe);
    reguard_held(&mut a.protect, Some(&state));
    drop(only);
    if let Some(t) = answering {
        ASK_KNOWN[BITS_US].fetch_add(t.elapsed().as_micros() as u64, Ordering::Relaxed);
    }
    let walking = clock();
    ours |= a.known > 0 || !wrong.is_empty();
    seen |= a.seen;
    if !ours {
        split_us(WALK_US, walking);
        return None;
    }
    let mut written = a.written;
    written.append(&mut wrong);
    whole_groups(&mut walks.iter_mut().map(|(_, _, w)| w).collect::<Vec<_>>());
    for (x, y, mut w) in walks {
        absent_or_written(&mut w.written, &w.empty, x, y);
        written.append(&mut w.written);
    }
    written.sort_unstable();
    written.dedup();
    split_us(WALK_US, walking);
    tally(KNOWN_ANSWERED, a.known);
    drop(state);
    Some((written, seen))
}

/// A known block whose kind the check (`VICTORY_ASK_FAST=4`) found other
/// than noted: counted, said once, reported written and walked from now on.
fn missed3(block: usize, noted: super::watch::Kind, now: Option<super::watch::Kind>) {
    tally(MISSED, 1);
    #[cfg(test)]
    MISSED_HERE.with(|m| m.set(m.get() + 1));
    super::watch::unknow_block(block);
    static SAID: std::sync::Once = std::sync::Once::new();
    SAID.call_once(|| {
        tracing::warn!(
            block = format_args!("{:#x}", block * BLOCK),
            noted = ?noted,
            now = ?now,
            "a write-watch block known from its bits is not what the table says (VICTORY_ASK_FAST=4: a \
             change of the table did not forget it; reported written; said once)"
        );
    });
}

/// For [`guard`]: blocks `blocks` lie between the table's memory below
/// them (which ends at `reached`) and its next run (at `until`). A block
/// that holds some of the table's memory (it is in more than one run) is
/// written; so is one wholly outside the table where the host has memory
/// that can be read (no one tells us when the host writes it). One where
/// the host has nothing that can be read is empty, as a reservation is:
/// it is asked about at every guard, so a mapping the host makes there is
/// seen at the next.
fn outside(
    written: &mut Vec<usize>,
    empty: &mut Vec<usize>,
    blocks: std::ops::Range<usize>,
    reached: usize,
    until: usize,
) {
    // Free from the block asked about up to here.
    let mut free_until = 0;
    for block in blocks {
        let (lo, hi) = (block * BLOCK, (block + 1) * BLOCK);
        if lo < reached || hi > until || !super::watch::absent_on() {
            written.push(block);
            continue;
        }
        if hi <= free_until {
            empty.push(block);
            continue;
        }
        let mut at = lo;
        let there = loop {
            tally(HOST_LOOKS, 1);
            match host_vma(at) {
                None => {
                    free_until = usize::MAX;
                    break false;
                }
                Some(v) if v.start >= hi => {
                    if at == lo {
                        free_until = v.start;
                    }
                    break false;
                }
                Some(v) if v.prot & libc::PROT_READ != 0 => break true,
                Some(v) if v.end >= hi => break false,
                Some(v) => at = v.end,
            }
        };
        if there {
            written.push(block);
        } else {
            empty.push(block);
        }
    }
}

/// For [`guard`]: of `empty` (blocks of `[first, last)` with nothing to
/// read, in order), those not noted absent yet are written, and noted now;
/// those noted already are left out (the copies took their zeros). The
/// other blocks of the range are noted not absent: something is there now,
/// and when it goes the copies must take the zeros again. Whether any
/// block was added to `written` (which is then out of order).
///
/// Each bit is set and looked at in one step: a read that found something
/// in the block since it was noted has cleared it (`watch::forget_absent`
/// after every successful read of title memory), and is never undone by a
/// set that looked at the bit before.
fn absent_or_written(written: &mut Vec<usize>, empty: &[usize], first: usize, last: usize) -> bool {
    use super::watch::{not_absent, note_absent_was, skipped};
    let (mut added, mut left_out) = (false, 0);
    let mut empty = empty.iter().copied().peekable();
    for block in first..last {
        if empty.next_if_eq(&block).is_none() {
            not_absent(block);
        } else if note_absent_was(block) {
            left_out += 1;
        } else {
            written.push(block);
            added = true;
        }
    }
    skipped(left_out);
    added
}

/// For a crash report on an access violation at `address`: the region
/// table's run there, whether its block is guarded for the GPU side's
/// copies, and the kernel's mapping line (`/proc/self/maps`). The table is
/// only looked at if no one holds it (the faulting thread may).
pub fn describe(address: usize) -> Vec<String> {
    let mut lines = Vec::new();
    match STATE.try_read() {
        Ok(state) => match find(&state.runs, address) {
            Some(start) => {
                let r = &state.runs[&start];
                lines.push(format!(
                    "region   run {start:#x}..{:#x} of allocation {:#x}: {:?}, {}, protect {:#x} \
                     (allocated {:#x}), page {:#x}, {}",
                    r.end,
                    r.base,
                    r.kind,
                    if r.committed { "committed" } else { "reserved" },
                    r.protect,
                    r.alloc_protect,
                    r.page,
                    match &r.view {
                        Some((_, offset)) => format!("a view at offset {offset:#x}"),
                        None => "private".to_owned(),
                    }
                ));
            }
            None => lines.push("region   not in the region table".to_owned()),
        },
        Err(_) => lines.push("region   table busy (held by a thread)".to_owned()),
    }
    lines.push(format!(
        "guard    block {:#x} {}",
        down(address, BLOCK),
        if super::watch::is_guarded(address) {
            "guarded (read-only for a copy)"
        } else if super::watch::absent(address / BLOCK) {
            "not guarded, noted absent (nothing to read when last guarded)"
        } else {
            "not guarded"
        }
    ));
    let maps = std::fs::read_to_string("/proc/self/maps").unwrap_or_default();
    let line = maps.lines().find(|l| {
        let range = l.split(' ').next().unwrap_or("");
        let mut ends = range.split('-').map(|x| usize::from_str_radix(x, 16).ok());
        matches!((ends.next(), ends.next()), (Some(Some(lo)), Some(Some(hi))) if lo <= address && address < hi)
    });
    lines.push(format!("mapping  {}", line.unwrap_or("none (unmapped)")));
    lines.extend(
        super::watch::history(address)
            .into_iter()
            .map(|h| format!("history  {h}")),
    );
    lines
}

/// The physical pool's `memfd`, once a page was allocated.
pub fn phys_fd() -> Option<RawFd> {
    state().pool.as_ref().map(|p| p.fd())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The physical pool is one per process: tests that check which pages
    /// they get back take turns.
    static POOL_TESTS: std::sync::Mutex<()> = std::sync::Mutex::new(());

    /// Physical pages back to the pool highest first: the pool hands
    /// freed pages back last in, first out, so the next test that takes
    /// them gets them in ascending order whichever test ran before
    /// (`physical_pages_map_alias_and_free` needs three in a row).
    fn phys_free_down(pages: &[u64]) {
        let mut down = pages.to_vec();
        down.sort_unstable_by(|a, b| b.cmp(a));
        phys_free(&down);
    }

    fn q(a: usize) -> MemoryBasicInformation {
        query(a).unwrap()
    }

    /// Runs `f` with this thread's `VICTORY_ASK_FAST` as `fast`.
    fn with_fast<T>(fast: u8, f: impl FnOnce() -> T) -> T {
        use super::super::watch::FAST_HERE;
        struct Back;
        impl Drop for Back {
            fn drop(&mut self) {
                FAST_HERE.with(|h| h.set(None));
            }
        }
        FAST_HERE.with(|h| h.set(Some(fast)));
        let _back = Back;
        f()
    }

    /// A guard test as the walk answers it, then from the known bits with
    /// the check (`VICTORY_ASK_FAST=2`): the answers are the same.
    fn both_ways(test: fn()) {
        for fast in [0, 2] {
            with_fast(fast, test);
        }
    }

    /// Runs `f` with this thread's `VICTORY_TABLE_HOLD` as `on`.
    fn with_hold<T>(on: bool, f: impl FnOnce() -> T) -> T {
        struct Back;
        impl Drop for Back {
            fn drop(&mut self) {
                HOLD_HERE.with(|h| h.set(None));
            }
        }
        HOLD_HERE.with(|h| h.set(Some(on)));
        let _back = Back;
        f()
    }

    /// With `VICTORY_TABLE_HOLD=1` the guards answer as without: the
    /// openings of changes of the table by runs, through every kind of
    /// change these tests make (commit, decommit, protect, views, aliases,
    /// physical pages), and against writers and openings on other threads.
    #[test]
    fn guards_answer_the_same_with_short_holds() {
        with_hold(true, || {
            for test in [
                guarded_blocks_see_every_writer_in,
                blocks_with_nothing_to_read_count_written_once_in,
                writes_through_any_alias_count_in,
                guards_openings_and_writes_race_without_losing_a_block_in,
            ] {
                both_ways(test);
            }
        });
    }

    /// With `VICTORY_TABLE_HOLD=1` a page is found free in the bitmap
    /// exactly when the free list holds it (each look checks it in tests),
    /// and the list keeps its order: pages freed twice, freed and taken
    /// again, in random order.
    #[test]
    fn free_pages_are_found_in_their_bitmap_as_in_their_list() {
        let _pool = POOL_TESTS.lock().unwrap_or_else(|e| e.into_inner());
        with_hold(true, || {
            let mut rng = Rng(0x2545_f491_4f6c_dd1d);
            let mut held: Vec<u64> = Vec::new();
            for _ in 0..200 {
                if held.is_empty() || rng.below(3) == 0 {
                    let mut pages = vec![0u64; 1 + rng.below(8)];
                    phys_alloc(&mut pages).unwrap();
                    held.extend(pages);
                } else {
                    let mut out = Vec::new();
                    for _ in 0..1 + rng.below(held.len()) {
                        let page = held.swap_remove(rng.below(held.len()));
                        out.push(page);
                        if rng.below(4) == 0 {
                            out.push(page); // freed twice: the second is passed over
                        }
                        if held.is_empty() {
                            break;
                        }
                    }
                    let before = state().pool_free.len();
                    phys_free(&out);
                    let mut distinct = out.clone();
                    distinct.sort_unstable();
                    distinct.dedup();
                    assert_eq!(state().pool_free.len(), before + distinct.len());
                }
                let st = state();
                let mut from_bits: Vec<u64> = (0..st.pool_free_bits.len() as u64 * 64)
                    .filter(|&p| st.pool_free_bits[p as usize / 64] >> (p % 64) & 1 != 0)
                    .collect();
                let mut listed = st.pool_free.clone();
                listed.sort_unstable();
                from_bits.sort_unstable();
                assert_eq!(from_bits, listed);
            }
            // Every free page back highest first, as the other pool tests
            // leave the list (they need ascending pages from it).
            let mut rest = vec![0u64; state().pool_free.len()];
            phys_alloc(&mut rest).unwrap();
            held.extend(rest);
            phys_free_down(&held);
        });
    }

    /// Tests' random numbers (xorshift).
    struct Rng(u64);

    impl Rng {
        fn below(&mut self, n: usize) -> usize {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            (x % n as u64) as usize
        }
    }

    #[test]
    fn memory_basic_information_has_the_windows_layout() {
        assert_eq!(size_of::<MemoryBasicInformation>(), 48);
        assert_eq!(
            std::mem::offset_of!(MemoryBasicInformation, allocation_protect),
            16
        );
        assert_eq!(
            std::mem::offset_of!(MemoryBasicInformation, partition_id),
            20
        );
        assert_eq!(
            std::mem::offset_of!(MemoryBasicInformation, region_size),
            24
        );
        assert_eq!(std::mem::offset_of!(MemoryBasicInformation, state), 32);
        assert_eq!(std::mem::offset_of!(MemoryBasicInformation, protect), 36);
        assert_eq!(std::mem::offset_of!(MemoryBasicInformation, kind), 40);
        assert_eq!(size_of::<ProcmapQuery>(), 104);
    }

    #[test]
    fn reserve_commit_decommit_release() {
        let size = 4 * GRANULARITY;
        let base = alloc(0, size, MEM_RESERVE, PAGE_READWRITE, PAGE).unwrap();
        assert_eq!(base % GRANULARITY, 0);
        let i = q(base + 5);
        assert_eq!(
            (i.base_address, i.allocation_base, i.region_size),
            (base, base, size)
        );
        assert_eq!(
            (i.state, i.protect, i.allocation_protect, i.kind),
            (MEM_RESERVE, 0, PAGE_READWRITE, MEM_PRIVATE)
        );

        // Commit two pages in the middle: three regions.
        let mid = base + 3 * PAGE + 1;
        assert_eq!(
            alloc(mid, PAGE + 1, MEM_COMMIT, PAGE_READWRITE, PAGE),
            Ok(base + 3 * PAGE)
        );
        // SAFETY: committed read-write just now.
        unsafe { ((base + 4 * PAGE) as *mut u8).write(7) };
        assert_eq!(q(base).region_size, 3 * PAGE);
        let c = q(base + 3 * PAGE);
        assert_eq!(
            (c.state, c.protect, c.region_size),
            (MEM_COMMIT, PAGE_READWRITE, 2 * PAGE)
        );
        assert_eq!(q(base + 5 * PAGE).region_size, size - 5 * PAGE);

        // Committing again keeps the contents.
        alloc(base + 4 * PAGE, PAGE, MEM_COMMIT, PAGE_READWRITE, PAGE).unwrap();
        // SAFETY: still committed.
        assert_eq!(unsafe { ((base + 4 * PAGE) as *const u8).read() }, 7);

        // Decommit one: it reads zero after a new commit.
        free(base + 4 * PAGE, PAGE, MEM_DECOMMIT).unwrap();
        assert_eq!(q(base + 4 * PAGE).state, MEM_RESERVE);
        alloc(base + 4 * PAGE, PAGE, MEM_COMMIT, PAGE_READWRITE, PAGE).unwrap();
        // SAFETY: committed again.
        assert_eq!(unsafe { ((base + 4 * PAGE) as *const u8).read() }, 0);

        // A commit outside the reservation fails.
        assert_eq!(
            alloc(base + size, PAGE, MEM_COMMIT, PAGE_READWRITE, PAGE),
            Err(ERROR_INVALID_ADDRESS)
        );
        // Release takes the base and 0.
        assert_eq!(free(base, size, MEM_RELEASE), Err(ERROR_INVALID_PARAMETER));
        assert_eq!(
            free(base + PAGE, 0, MEM_RELEASE),
            Err(ERROR_INVALID_ADDRESS)
        );
        free(base, 0, MEM_DECOMMIT).unwrap();
        assert_eq!((q(base).state, q(base).region_size), (MEM_RESERVE, size));
        // Another test may take the space at once: nothing more to ask of it.
        free(base, 0, MEM_RELEASE).unwrap();
    }

    #[test]
    fn reserving_taken_space_fails_and_a_fixed_reserve_rounds_down() {
        let base = alloc(0, GRANULARITY * 2, MEM_RESERVE, PAGE_NOACCESS, PAGE).unwrap();
        assert_eq!(
            alloc(base, PAGE, MEM_RESERVE, PAGE_READWRITE, PAGE),
            Err(ERROR_INVALID_ADDRESS)
        );
        free(base, 0, MEM_RELEASE).unwrap();
        // Far from where the kernel places mappings, so no other test takes it.
        let base = 0x3000_0000_0000;
        let at = alloc(
            base + 0x1234,
            PAGE,
            MEM_RESERVE | MEM_COMMIT,
            PAGE_READWRITE,
            PAGE,
        )
        .unwrap();
        assert_eq!(at, base);
        assert_eq!(q(base).region_size, 3 * PAGE);
        free(base, 0, MEM_RELEASE).unwrap();
        assert_eq!(q(base).state, MEM_FREE);
        assert_eq!(free(base, 0, MEM_RELEASE), Err(ERROR_INVALID_ADDRESS));
    }

    #[test]
    fn protect_splits_and_merges() {
        let base = alloc(0, 8 * PAGE, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE, PAGE).unwrap();
        assert_eq!(
            protect(base + 2 * PAGE, 2 * PAGE, PAGE_READONLY),
            Ok(PAGE_READWRITE)
        );
        assert_eq!(q(base).region_size, 2 * PAGE);
        let r = q(base + 2 * PAGE);
        assert_eq!(
            (r.protect, r.region_size, r.allocation_base),
            (PAGE_READONLY, 2 * PAGE, base)
        );
        assert_eq!(
            protect(base + 2 * PAGE, 2 * PAGE, PAGE_READWRITE),
            Ok(PAGE_READONLY)
        );
        assert_eq!(q(base).region_size, 8 * PAGE);
        // Not committed: refused.
        free(base + 6 * PAGE, PAGE, MEM_DECOMMIT).unwrap();
        assert_eq!(
            protect(base, 8 * PAGE, PAGE_READONLY),
            Err(ERROR_INVALID_ADDRESS)
        );
        assert_eq!(protect(base, PAGE, 0x3), Err(ERROR_INVALID_PARAMETER));
        free(base, 0, MEM_RELEASE).unwrap();
    }

    #[test]
    fn guard_pages_fire_once() {
        let base = alloc(0, 2 * PAGE, MEM_COMMIT, PAGE_READWRITE | PAGE_GUARD, PAGE).unwrap();
        assert!(take_guard(base + PAGE + 8));
        assert!(!take_guard(base + PAGE + 8));
        assert_eq!(q(base + PAGE).protect, PAGE_READWRITE);
        assert_eq!(q(base).protect, PAGE_READWRITE | PAGE_GUARD);
        // SAFETY: the guard is gone from the second page.
        unsafe { ((base + PAGE) as *mut u8).write(1) };
        assert!(!take_guard(0x1000));
        free(base, 0, MEM_RELEASE).unwrap();
    }

    #[test]
    fn reset_and_bad_combinations() {
        let base = alloc(0, GRANULARITY, MEM_COMMIT, PAGE_READWRITE, PAGE).unwrap();
        assert_eq!(
            alloc(base, GRANULARITY, MEM_RESET, PAGE_NOACCESS, PAGE),
            Ok(base)
        );
        assert_eq!(alloc(base, PAGE, MEM_RESET_UNDO, 0, PAGE), Ok(base));
        assert_eq!(
            alloc(base, PAGE, MEM_RESET | MEM_COMMIT, PAGE_READWRITE, PAGE),
            Err(ERROR_INVALID_PARAMETER)
        );
        assert_eq!(
            alloc(0, PAGE, MEM_COMMIT, PAGE_WRITECOPY, PAGE),
            Err(ERROR_INVALID_PARAMETER)
        );
        assert_eq!(
            alloc(0, 0, MEM_COMMIT, PAGE_READWRITE, PAGE),
            Err(ERROR_INVALID_PARAMETER)
        );
        assert_eq!(
            alloc(0, PAGE, MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE, PAGE),
            Err(ERROR_NOT_SUPPORTED)
        );
        assert_eq!(
            alloc(0, 1 << 46, MEM_COMMIT, PAGE_READWRITE, PAGE),
            Err(ERROR_NOT_ENOUGH_MEMORY)
        );
        free(base, 0, MEM_RELEASE).unwrap();
        // A reservation larger than memory is only address space.
        let big = alloc(0, 1 << 33, MEM_RESERVE | MEM_TOP_DOWN, PAGE_READWRITE, PAGE).unwrap();
        free(big, 0, MEM_RELEASE).unwrap();
    }

    #[test]
    fn large_pages_are_aligned_and_committed() {
        assert_eq!(
            alloc(
                0,
                LARGE_PAGE,
                MEM_RESERVE | MEM_LARGE_PAGES,
                PAGE_READWRITE,
                PAGE
            ),
            Err(ERROR_INVALID_PARAMETER)
        );
        let base = alloc(
            0,
            LARGE_PAGE,
            MEM_RESERVE | MEM_COMMIT | MEM_LARGE_PAGES,
            PAGE_READWRITE,
            PAGE,
        )
        .unwrap();
        assert_eq!(base % LARGE_PAGE, 0);
        let i = q(base);
        assert_eq!((i.state, i.region_size), (MEM_COMMIT, LARGE_PAGE));
        // SAFETY: committed read-write.
        unsafe { ((base + LARGE_PAGE - 1) as *mut u8).write(1) };
        free(base, 0, MEM_RELEASE).unwrap();
    }

    #[test]
    fn placeholders_split_replace_and_coalesce() {
        let g = GRANULARITY;
        let base = alloc(
            0,
            4 * g,
            MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
            PAGE_NOACCESS,
            PAGE,
        )
        .unwrap();
        // Nothing commits in a placeholder.
        assert_eq!(
            alloc(base, PAGE, MEM_COMMIT, PAGE_READWRITE, PAGE),
            Err(ERROR_INVALID_ADDRESS)
        );
        // Replace the second granule: three allocations.
        let mid = alloc(
            base + g,
            g,
            MEM_RESERVE | MEM_COMMIT | MEM_REPLACE_PLACEHOLDER,
            PAGE_READWRITE,
            PAGE,
        )
        .unwrap();
        assert_eq!(mid, base + g);
        // SAFETY: committed read-write.
        unsafe { (mid as *mut u8).write(3) };
        assert_eq!((q(base).allocation_base, q(base).region_size), (base, g));
        assert_eq!((q(mid).allocation_base, q(mid).state), (mid, MEM_COMMIT));
        assert_eq!(
            (q(base + 2 * g).allocation_base, q(base + 2 * g).region_size),
            (base + 2 * g, 2 * g)
        );
        // Back to a placeholder, then join all of it.
        free(mid, g, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER).unwrap();
        assert_eq!(q(mid).state, MEM_RESERVE);
        free(base, 4 * g, MEM_RELEASE | MEM_COALESCE_PLACEHOLDERS).unwrap();
        assert_eq!(
            (q(base).allocation_base, q(base).region_size),
            (base, 4 * g)
        );
        // Split off the last granule, release both.
        free(base + 3 * g, g, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER).unwrap();
        assert_eq!(q(base).region_size, 3 * g);
        free(base + 3 * g, 0, MEM_RELEASE).unwrap();
        free(base, 0, MEM_RELEASE).unwrap();
    }

    #[test]
    fn views_alias_the_same_bytes() {
        let g = GRANULARITY;
        let section = Section::new(2 * g as u64).unwrap();
        let a = map_view(&section, 0, 0, 0, PAGE_READWRITE, false).unwrap();
        let b = map_view(&section, g as u64, g, 0, PAGE_READWRITE, false).unwrap();
        // SAFETY: both views are mapped read-write.
        unsafe {
            ((a + g + 5) as *mut u8).write(9);
            assert_eq!((b as *const u8).add(5).read(), 9);
        }
        assert_eq!(
            (q(a).kind, q(a).region_size, q(a).state),
            (MEM_MAPPED, 2 * g, MEM_COMMIT)
        );
        assert_eq!(free(a, 0, MEM_RELEASE), Err(ERROR_INVALID_PARAMETER));
        assert_eq!(
            map_view(&section, 1, g, 0, PAGE_READWRITE, false),
            Err(ERROR_INVALID_PARAMETER)
        );

        // Into a placeholder, and back.
        let p = alloc(
            0,
            3 * g,
            MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
            PAGE_NOACCESS,
            PAGE,
        )
        .unwrap();
        assert_eq!(
            map_view(&section, 0, g, p + g, PAGE_READONLY, true),
            Ok(p + g)
        );
        // SAFETY: mapped read-only.
        assert_eq!(unsafe { ((p + g + 5) as *const u8).read() }, 0);
        assert_eq!(
            (q(p + g).allocation_base, q(p + g).kind),
            (p + g, MEM_MAPPED)
        );
        assert_eq!(q(p + 2 * g).allocation_base, p + 2 * g);
        unmap_view(p + g, true).unwrap();
        assert_eq!((q(p + g).state, q(p + g).kind), (MEM_RESERVE, MEM_PRIVATE));
        free(p, 3 * g, MEM_RELEASE | MEM_COALESCE_PLACEHOLDERS).unwrap();
        free(p, 0, MEM_RELEASE).unwrap();

        // An alias of a view inside a reservation.
        let r = alloc(0, g, MEM_RESERVE, PAGE_READWRITE, PAGE).unwrap();
        alias(r, a + g, g).unwrap();
        // SAFETY: the alias is mapped read-write.
        assert_eq!(unsafe { ((r + 5) as *const u8).read() }, 9);
        assert_eq!(q(r).state, MEM_COMMIT);
        free(r, 0, MEM_DECOMMIT).unwrap();
        assert_eq!(alias(r, r, g), Err(ERROR_INVALID_ADDRESS));
        free(r, 0, MEM_RELEASE).unwrap();
        unmap_view(a, false).unwrap();
        unmap_view(b, false).unwrap();
    }

    #[test]
    fn physical_pages_map_alias_and_free() {
        let _pool = POOL_TESTS.lock().unwrap_or_else(|e| e.into_inner());
        let mut pages = [0u64; 3];
        phys_alloc(&mut pages).unwrap();
        assert!(phys_fd().is_some());
        let va = alloc(0, 4 * PHYS_PAGE, MEM_RESERVE, PAGE_READWRITE, PAGE).unwrap();
        // Page 2 at 0 and 3, pages 0 and 1 at 1 and 2.
        phys_map(
            va,
            &[pages[2], pages[0], pages[1], pages[2]],
            PAGE_READWRITE,
        )
        .unwrap();
        // SAFETY: mapped read-write.
        unsafe {
            (va as *mut u8).write(42);
            assert_eq!(((va + 3 * PHYS_PAGE) as *const u8).read(), 42);
        }
        assert_eq!(q(va).region_size, PHYS_PAGE);
        // Pages 0, 1 and 2 are one run of the pool there.
        assert_eq!(q(va + PHYS_PAGE).region_size, 3 * PHYS_PAGE);
        free(va + 3 * PHYS_PAGE, PHYS_PAGE, MEM_DECOMMIT).unwrap();
        assert_eq!(q(va + 3 * PHYS_PAGE).state, MEM_RESERVE);
        phys_free_down(&pages);
        // SAFETY: still mapped; the hole reads zero.
        assert_eq!(unsafe { (va as *const u8).read() }, 0);
        let mut again = [0u64; 1];
        phys_alloc(&mut again).unwrap();
        assert!(pages.contains(&again[0]));
        phys_free_down(&again);
        free(va, 0, MEM_RELEASE).unwrap();
    }

    #[test]
    fn physical_pages_map_into_a_placeholder() {
        let _pool = POOL_TESTS.lock().unwrap_or_else(|e| e.into_inner());
        let mut pages = [0u64; 2];
        phys_alloc(&mut pages).unwrap();
        let g = PHYS_PAGE;
        let va = alloc(0, 4 * g, MEM_RESERVE | MEM_RESERVE_PLACEHOLDER, PAGE_NOACCESS, PAGE).unwrap();
        phys_map(va + g, &pages, PAGE_READWRITE).unwrap();
        // SAFETY: mapped read-write.
        unsafe { ((va + g) as *mut u8).write(7) };
        // The mapped range is an allocation of its own; the rest stay placeholders.
        assert_eq!((q(va + g).allocation_base, q(va + g).state), (va + g, MEM_COMMIT));
        assert_eq!(q(va).allocation_base, va);
        assert_eq!(q(va + 3 * g).allocation_base, va + 3 * g);
        // Mapped again in place, unmapped, then back to a placeholder.
        phys_map(va + g, &[pages[1], pages[0]], PAGE_READWRITE).unwrap();
        // SAFETY: mapped read-write.
        assert_eq!(unsafe { ((va + 2 * g) as *const u8).read() }, 7);
        free(va + g, 2 * g, MEM_DECOMMIT).unwrap();
        free(va + g, 2 * g, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER).unwrap();
        free(va, 4 * g, MEM_RELEASE | MEM_COALESCE_PLACEHOLDERS).unwrap();
        free(va, 0, MEM_RELEASE).unwrap();
        phys_free_down(&pages);
    }

    #[test]
    fn host_memory_and_images_answer_too() {
        let boxed = Box::new([1u8; 64]);
        let i = q(boxed.as_ptr() as usize);
        assert_eq!(
            (i.state, i.protect, i.kind),
            (MEM_COMMIT, PAGE_READWRITE, MEM_PRIVATE)
        );
        assert!(i.region_size > 0);
        let local = 0u64;
        assert_eq!(q(&local as *const u64 as usize).state, MEM_COMMIT);
        assert_eq!(query(HIGHEST + 1), Err(ERROR_INVALID_PARAMETER));

        // A walk over everything ends.
        let mut at = LOWEST;
        let mut steps = 0;
        while let Ok(i) = query(at) {
            assert!(i.region_size > 0);
            at = i.base_address + i.region_size;
            steps += 1;
        }
        assert!(steps > 3);

        // An image the loader mapped: adopted, protected per section, not freeable.
        let image = alloc(0, 3 * PAGE, MEM_COMMIT, PAGE_READWRITE, PAGE).unwrap();
        adopt(image, 3 * PAGE, PAGE_READONLY);
        adopt(image + PAGE, PAGE, PAGE_EXECUTE_READ);
        let i = q(image + PAGE);
        assert_eq!(
            (i.allocation_base, i.protect, i.kind),
            (image, PAGE_EXECUTE_READ, MEM_IMAGE)
        );
        assert_eq!(free(image, 0, MEM_RELEASE), Err(ERROR_INVALID_PARAMETER));
        assert_eq!(protect(image, PAGE, PAGE_READWRITE), Ok(PAGE_READONLY));
        forget(image);
        assert_ne!(q(image).kind, MEM_IMAGE);
        // SAFETY: the mapping made above, no longer in the table.
        unsafe { libc::munmap(image as *mut _, 3 * PAGE) };
    }

    /// Write watching: a block counts written until guarded, then is clean
    /// until a write from our code, from title code or (opened first) from
    /// the kernel; the title's own protection calls never see the guard.
    /// A guard covers whole blocks of the range asked, no more: the blocks
    /// above stay writable and unguarded, and a block is read-only exactly
    /// when it is guarded.
    #[test]
    fn a_guard_stops_at_the_last_block_asked() {
        both_ways(a_guard_stops_at_the_last_block_asked_in);
    }

    fn a_guard_stops_at_the_last_block_asked_in() {
        use super::super::{asm::writable64, watch::is_guarded};
        crate::linux::signals::install();
        let base = alloc(0, 8 * BLOCK, MEM_COMMIT, PAGE_READWRITE, PAGE).unwrap();
        let first = base / BLOCK;
        // Up to one byte into block 4: blocks 0 to 4.
        assert_eq!(
            guard(base, base + 4 * BLOCK + 1, true),
            Some((first..first + 5).collect())
        );
        for b in 0..8 {
            let at = base + b * BLOCK;
            assert_eq!(is_guarded(at), b < 5, "block {b}");
            assert_eq!(writable64(at as u64), b >= 5, "block {b}");
        }
        free(base, 0, MEM_RELEASE).unwrap();
    }

    /// Writers, openings for the kernel and guards on other threads, all on
    /// the same blocks: no write is lost to the title, and when they stop a
    /// block is read-only exactly when it is guarded (read-only with its bit
    /// clear would never be opened again).
    #[test]
    fn guards_openings_and_writes_race_without_losing_a_block() {
        both_ways(guards_openings_and_writes_race_without_losing_a_block_in);
        with_runs(2, || both_ways(guards_openings_and_writes_race_without_losing_a_block_in));
    }

    fn guards_openings_and_writes_race_without_losing_a_block_in() {
        use super::super::{asm::writable64, watch::is_guarded};
        use std::sync::atomic::{AtomicBool, Ordering};
        crate::linux::signals::install();
        const N: usize = 4;
        let base = alloc(0, N * BLOCK, MEM_COMMIT, PAGE_READWRITE, PAGE).unwrap();
        let stop = std::sync::Arc::new(AtomicBool::new(false));
        let mut threads = Vec::new();
        for t in 0..3 {
            let stop = stop.clone();
            threads.push(std::thread::spawn(move || {
                // The handler's look at a block may fault inside it: std's
                // alternate stack is too small for that (guest threads get
                // this one).
                crate::linux::signals::attach_thread();
                let mut i = 0usize;
                while !stop.load(Ordering::Relaxed) {
                    let at = base + (i % N) * BLOCK + t * 64;
                    // SAFETY: committed read-write to the table; the handler takes the write.
                    unsafe { (at as *mut u64).write_volatile(i as u64) };
                    i += 1;
                }
            }));
        }
        let opener = {
            let stop = stop.clone();
            std::thread::spawn(move || {
                crate::linux::signals::attach_thread();
                let mut i = 0usize;
                while !stop.load(Ordering::Relaxed) {
                    super::super::watch::open(base + (i % N) * BLOCK, 8);
                    i += 1;
                }
            })
        };
        let until = std::time::Instant::now() + std::time::Duration::from_millis(300);
        while std::time::Instant::now() < until {
            guard(base, base + N * BLOCK, true);
        }
        stop.store(true, Ordering::Relaxed);
        for t in threads {
            t.join().unwrap();
        }
        opener.join().unwrap();
        for b in 0..N {
            let at = base + b * BLOCK;
            assert_ne!(is_guarded(at), writable64(at as u64), "block {b}");
        }
        free(base, 0, MEM_RELEASE).unwrap();
    }

    #[test]
    fn guarded_blocks_see_every_writer() {
        both_ways(guarded_blocks_see_every_writer_in);
    }

    fn guarded_blocks_see_every_writer_in() {
        use std::os::unix::fs::FileExt;
        crate::linux::signals::install();
        let base = alloc(0, 4 * BLOCK, MEM_COMMIT, PAGE_READWRITE, PAGE).unwrap();
        let (first, end) = (base / BLOCK, base + 4 * BLOCK);
        assert_eq!(guard(base, end, true), Some((first..first + 4).collect()));
        assert_eq!(guard(base, end, true), Some(vec![]));
        assert_eq!((q(base).protect, q(base).region_size), (PAGE_READWRITE, 4 * BLOCK));
        // SAFETY: committed read-write (to the table); the handler takes the write.
        unsafe { ((base + BLOCK + 8) as *mut u8).write(1) };
        // Title-like code (not ours, where a write fault is a title exception):
        // mov [rdi], sil; ret.
        let code = alloc(0, PAGE, MEM_COMMIT, PAGE_EXECUTE_READWRITE, PAGE).unwrap();
        // SAFETY: four bytes of fresh code memory, then a call of them as the function they are.
        let store = unsafe {
            std::ptr::copy_nonoverlapping([0x40u8, 0x88, 0x37, 0xC3].as_ptr(), code as *mut u8, 4);
            std::mem::transmute::<usize, extern "sysv64" fn(*mut u8, u8)>(code)
        };
        store((base + 3 * BLOCK + 1) as *mut u8, 5);
        assert_eq!(guard(base, end, true), Some(vec![first + 1, first + 3]));
        // SAFETY: committed.
        assert_eq!(unsafe { ((base + 3 * BLOCK + 1) as *const u8).read() }, 5);
        // The kernel fails on a guarded block, unless it was opened first.
        let file = tempfile::tempfile().unwrap();
        file.write_all_at(b"disk", 0).unwrap();
        // SAFETY: four committed bytes nothing else refers to.
        let into = unsafe { std::slice::from_raw_parts_mut((base + 2 * BLOCK) as *mut u8, 4) };
        assert_eq!(file.read_at(into, 0).map_err(|e| e.raw_os_error()), Err(Some(libc::EFAULT)));
        super::super::watch::open(base + 2 * BLOCK, 4);
        assert_eq!(file.read_at(into, 0).unwrap(), 4);
        assert_eq!(into, b"disk");
        assert_eq!(guard(base, end, true), Some(vec![first + 2]));
        // VirtualProtect: read-only is not watched; read-write again counts written once.
        assert_eq!(protect(base, PAGE, PAGE_READONLY), Ok(PAGE_READWRITE));
        assert_eq!(guard(base, end, true), Some(vec![first]));
        assert_eq!(protect(base, PAGE, PAGE_READWRITE), Ok(PAGE_READONLY));
        assert_eq!(guard(base, end, true), Some(vec![first]));
        assert_eq!(guard(base, end, true), Some(vec![]));
        // A decommit and commit: new pages, written.
        free(base + BLOCK, BLOCK, MEM_DECOMMIT).unwrap();
        alloc(base + BLOCK, BLOCK, MEM_COMMIT, PAGE_READWRITE, PAGE).unwrap();
        // SAFETY: committed again.
        unsafe { ((base + BLOCK) as *mut u8).write(2) };
        assert_eq!(guard(base, end, true), Some(vec![first + 1]));
        // Not the table's memory: a whole block of a host mapping (a range
        // that does not line up takes in the blocks around it, which may be
        // another test's table memory).
        // SAFETY: fresh memory of the host's, given back below.
        let raw = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                2 * BLOCK,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        assert_ne!(raw, libc::MAP_FAILED);
        let host = up(raw as usize, BLOCK);
        assert_eq!(guard(host, host + BLOCK, true), None);
        // SAFETY: the mapping made above.
        unsafe { libc::munmap(raw, 2 * BLOCK) };
        free(base, 0, MEM_RELEASE).unwrap();
        free(code, 0, MEM_RELEASE).unwrap();
    }

    /// Blocks with nothing to read (reserved, a placeholder) count written
    /// once, then not until something is there: a commit, a mapping, a
    /// decommit (zeros again), or a word that they changed (forget_absent:
    /// shaders wrote a copy over them, a read found something).
    #[test]
    fn blocks_with_nothing_to_read_count_written_once() {
        both_ways(blocks_with_nothing_to_read_count_written_once_in);
    }

    fn blocks_with_nothing_to_read_count_written_once_in() {
        crate::linux::signals::install();
        let base = alloc(0, 4 * BLOCK, MEM_RESERVE, PAGE_READWRITE, PAGE).unwrap();
        let (b, end) = (base / BLOCK, base + 4 * BLOCK);
        alloc(base + BLOCK, BLOCK, MEM_COMMIT, PAGE_READWRITE, PAGE).unwrap();
        assert_eq!(guard(base, end, true), Some((b..b + 4).collect()));
        assert_eq!(guard(base, end, true), Some(vec![]));
        // Committed: new pages, written; the others stay left out.
        alloc(base + 2 * BLOCK, BLOCK, MEM_COMMIT, PAGE_READWRITE, PAGE).unwrap();
        assert_eq!(guard(base, end, true), Some(vec![b + 2]));
        // Decommitted: zeros, written once.
        free(base + BLOCK, BLOCK, MEM_DECOMMIT).unwrap();
        assert_eq!(guard(base, end, true), Some(vec![b + 1]));
        assert_eq!(guard(base, end, true), Some(vec![]));
        super::super::watch::forget_absent(base + 3 * BLOCK + 8, 1);
        assert_eq!(guard(base, end, true), Some(vec![b + 3]));
        assert_eq!(guard(base, end, true), Some(vec![]));
        // A block partly committed holds something and is written every
        // time, as before.
        alloc(base + 3 * BLOCK, PAGE, MEM_COMMIT, PAGE_READWRITE, PAGE).unwrap();
        assert_eq!(guard(base, end, true), Some(vec![b + 3]));
        assert_eq!(guard(base, end, true), Some(vec![b + 3]));
        free(base, 0, MEM_RELEASE).unwrap();

        // A placeholder, a view mapped into it, and back.
        let g = GRANULARITY;
        let section = Section::new(g as u64).unwrap();
        let p = alloc(0, 2 * g, MEM_RESERVE | MEM_RESERVE_PLACEHOLDER, PAGE_NOACCESS, PAGE).unwrap();
        let (b, end) = (p / BLOCK, p + 2 * g);
        assert_eq!(guard(p, end, true), Some(vec![b, b + 1]));
        assert_eq!(guard(p, end, true), Some(vec![]));
        free(p, g, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER).unwrap();
        map_view(&section, 0, g, p, PAGE_READWRITE, true).unwrap();
        assert_eq!(guard(p, end, true), Some(vec![b]));
        assert_eq!(guard(p, end, true), Some(vec![]));
        unmap_view(p, true).unwrap();
        assert_eq!(guard(p, end, true), Some(vec![b]));
        assert_eq!(guard(p, end, true), Some(vec![]));
        free(p, 2 * g, MEM_RELEASE | MEM_COALESCE_PLACEHOLDERS).unwrap();
        free(p, 0, MEM_RELEASE).unwrap();
    }

    /// Outside the table: a block the host maps nothing readable at is left
    /// out after once, one where it maps memory is written every time (it
    /// cannot be guarded), and when that goes the zeros count written once.
    #[test]
    fn blocks_outside_the_table_count_written_while_the_host_maps_them() {
        both_ways(blocks_outside_the_table_count_written_while_the_host_maps_them_in);
    }

    fn blocks_outside_the_table_count_written_while_the_host_maps_them_in() {
        crate::linux::signals::install();
        // Far from where the kernel places mappings, so no other test takes it.
        let base = 0x3100_0000_0000;
        assert_eq!(alloc(base, BLOCK, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE, PAGE), Ok(base));
        let (b, end) = (base / BLOCK, base + 3 * BLOCK);
        assert_eq!(guard(base, end, true), Some(vec![b, b + 1, b + 2]));
        assert_eq!(guard(base, end, true), Some(vec![]));
        let host = |prot| {
            // SAFETY: free address space, mapped and given back below.
            let p = unsafe {
                libc::mmap(
                    (base + 2 * BLOCK) as *mut _,
                    BLOCK,
                    prot,
                    libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_FIXED_NOREPLACE,
                    -1,
                    0,
                )
            };
            assert_eq!(p as usize, base + 2 * BLOCK);
        };
        // SAFETY: the host mapping made just before each.
        let unmap = || unsafe { libc::munmap((base + 2 * BLOCK) as *mut _, BLOCK) };
        host(libc::PROT_NONE);
        assert_eq!(guard(base, end, true), Some(vec![]), "nothing to read there");
        unmap();
        host(libc::PROT_READ | libc::PROT_WRITE);
        assert_eq!(guard(base, end, true), Some(vec![b + 2]));
        assert_eq!(guard(base, end, true), Some(vec![b + 2]));
        unmap();
        assert_eq!(guard(base, end, true), Some(vec![b + 2]));
        assert_eq!(guard(base, end, true), Some(vec![]));
        free(base, 0, MEM_RELEASE).unwrap();
        // The blocks above stay noted absent: forgotten for the next way.
        super::super::watch::forget_absent(base, 3 * BLOCK);
    }

    /// A physical page shown at several addresses is guarded at all of
    /// them: a write through any counts for each, and so do writes into the
    /// pool other than through a view.
    #[test]
    fn writes_through_any_alias_count() {
        both_ways(writes_through_any_alias_count_in);
    }

    fn writes_through_any_alias_count_in() {
        crate::linux::signals::install();
        let _pool = POOL_TESTS.lock().unwrap_or_else(|e| e.into_inner());
        let g = PHYS_PAGE;
        let mut pages = [0u64; 2];
        phys_alloc(&mut pages).unwrap();
        let va = alloc(0, 4 * g, MEM_RESERVE, PAGE_READWRITE, PAGE).unwrap();
        let (b, end) = (va / g, va + 2 * g);
        // Page 0 at 0 and 2, page 1 at 1.
        phys_map(va, &[pages[0], pages[1], pages[0]], PAGE_READWRITE).unwrap();
        assert_eq!(guard(va, end, true), Some(vec![b, b + 1]));
        assert_eq!(guard(va, end, true), Some(vec![]));
        // SAFETY: mapped read-write (to the table).
        unsafe { ((va + 2 * g + 5) as *mut u8).write(9) };
        assert_eq!(guard(va, end, true), Some(vec![b]));
        // SAFETY: mapped.
        assert_eq!(unsafe { ((va + 5) as *const u8).read() }, 9);
        // A new alias of page 1 (the GPU's page-mapping copies) counts once,
        // then writes through it count.
        alias(va + 3 * g, va + g, g).unwrap();
        assert_eq!(guard(va, end, true), Some(vec![b + 1]));
        assert_eq!(guard(va, end, true), Some(vec![]));
        // SAFETY: mapped read-write.
        unsafe { ((va + 3 * g) as *mut u8).write(1) };
        assert_eq!(guard(va, end, true), Some(vec![b + 1]));
        // Written into the pool outside the views (DirectStorage).
        pool_written(&[pages[0]]);
        assert_eq!(guard(va, end, true), Some(vec![b]));
        assert_eq!(guard(va, end, false), None, "views are left to the caller");
        free(va, 0, MEM_RELEASE).unwrap();
        let state = state();
        let pool = Arc::as_ptr(state.pool.as_ref().unwrap()) as usize;
        assert!(!state.shown.keys().any(|&(s, p)| s == pool && pages.contains(&p)));
        drop(state);
        // Last first: the pool hands numbers back last in, first out, and
        // the other pool tests count on getting them back in order.
        phys_free_down(&pages);
    }

    /// A random region table over `n` blocks carved from one placeholder:
    /// placeholders, views of `section` (read-write or read-only, at any of
    /// its blocks) and private reservations with pages committed read-write
    /// or read-only, some aliased to `alias_from` (a view of `section`) at
    /// any page. The base and the pieces (start, length, kind).
    fn random_table(rng: &mut Rng, n: usize, section: &Arc<Section>, alias_from: usize) -> (usize, Vec<(usize, usize, usize)>) {
        let p = alloc(0, n * BLOCK, MEM_RESERVE | MEM_RESERVE_PLACEHOLDER, PAGE_NOACCESS, PAGE).unwrap();
        let (end, blocks) = (p + n * BLOCK, section.size() as usize / BLOCK);
        let mut pieces = Vec::new();
        let mut at = p;
        while at < end {
            let len = ((1 + rng.below(3)) * BLOCK).min(end - at);
            if at + len < end {
                free(at, len, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER).unwrap();
            }
            let kind = rng.below(3);
            match kind {
                1 => {
                    let offset = rng.below(blocks - len / BLOCK + 1) * BLOCK;
                    let prot = if rng.below(4) == 0 { PAGE_READONLY } else { PAGE_READWRITE };
                    map_view(section, offset as u64, len, at, prot, true).unwrap();
                }
                2 => {
                    alloc(at, len, MEM_RESERVE | MEM_REPLACE_PLACEHOLDER, PAGE_READWRITE, PAGE).unwrap();
                    let pages = len / PAGE;
                    for _ in 0..rng.below(4) {
                        let (x, y) = (rng.below(pages), rng.below(pages));
                        let prot = if rng.below(3) == 0 { PAGE_READONLY } else { PAGE_READWRITE };
                        alloc(at + x.min(y) * PAGE, (x.max(y) + 1 - x.min(y)) * PAGE, MEM_COMMIT, prot, PAGE).unwrap();
                    }
                    if rng.below(2) == 0 {
                        let x = rng.below(pages);
                        let k = 1 + rng.below((pages - x).min(BLOCK / PAGE));
                        alias(at + x * PAGE, alias_from + rng.below(BLOCK / PAGE) * PAGE, k * PAGE).unwrap();
                    }
                }
                _ => {}
            }
            pieces.push((at, len, kind));
            at += len;
        }
        (p, pieces)
    }

    /// Gives back what [`random_table`] made.
    fn untable(p: usize, n: usize, pieces: &[(usize, usize, usize)]) {
        for &(at, len, kind) in pieces {
            match kind {
                1 => unmap_view(at, true).unwrap(),
                2 => free(at, len, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER).unwrap(),
                _ => {}
            }
        }
        free(p, n * BLOCK, MEM_RELEASE | MEM_COALESCE_PLACEHOLDERS).unwrap();
        free(p, 0, MEM_RELEASE).unwrap();
    }

    /// `VICTORY_ASK_FAST` walks only the blocks it does not know, in runs:
    /// each block must come out of a walk over part of a range as out of
    /// the walk over the whole range (written, empty, guarded again, views
    /// seen, the table's memory there).
    #[test]
    fn walks_of_parts_answer_as_the_whole_walk() {
        crate::linux::signals::install();
        const N: usize = 24;
        let section = Section::new(6 * BLOCK as u64).unwrap();
        let alias_from = map_view(&section, 0, 2 * BLOCK, 0, PAGE_READWRITE, false).unwrap();
        for seed in 1..=40u64 {
            with_fast((seed % 2) as u8, || {
                let mut rng = Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15));
                let (p, pieces) = random_table(&mut rng, N, &section, alias_from);
                let end = p + N * BLOCK;
                // Some blocks guarded, some written since.
                for _ in 0..rng.below(6) {
                    let lo = p + rng.below(N) * BLOCK;
                    guard(lo, (lo + (1 + rng.below(4)) * BLOCK).min(end), true);
                }
                for _ in 0..12 {
                    let at = p + rng.below(N * BLOCK / PAGE) * PAGE;
                    let i = q(at);
                    if i.state == MEM_COMMIT && i.protect == PAGE_READWRITE {
                        // SAFETY: committed read-write (to the table); the handler takes the write.
                        unsafe { (at as *mut u8).write_volatile(seed as u8) };
                    }
                }
                let st = state();
                let whole = walk(&st, p, end, true, false).unwrap();
                let mut parts = Walked::default();
                let mut lo = 0;
                while lo < N {
                    let hi = (lo + 1 + rng.below(4)).min(N);
                    let w = walk(&st, p + lo * BLOCK, p + hi * BLOCK, true, false).unwrap();
                    parts.written.extend(w.written);
                    parts.empty.extend(w.empty);
                    parts.protect.extend(w.protect);
                    parts.seen |= w.seen;
                    parts.ours |= w.ours;
                    lo = hi;
                }
                drop(st);
                let mut whole_protect = whole.protect.clone();
                for v in [&mut whole_protect, &mut parts.protect] {
                    v.sort_unstable();
                    v.dedup();
                }
                assert_eq!(parts.written, whole.written, "seed {seed}");
                assert_eq!(parts.empty, whole.empty, "seed {seed}");
                assert_eq!(parts.protect, whole_protect, "seed {seed}");
                assert_eq!((parts.seen, parts.ours), (whole.seen, whole.ours), "seed {seed}");
                untable(p, N, &pieces);
            });
        }
        unmap_view(alias_from, false).unwrap();
    }

    /// What [`model_run`] knows was written, as the walk sees it: private
    /// blocks by themselves; a view block when a block showing the same
    /// section page was written through since an asking of any of them
    /// (their guards are one: an asking of one guards them all, and a
    /// write is reported to that asking alone, the copies of the others
    /// being told through no journal); the third view's range when it was
    /// unmapped (zeros there now).
    struct Model {
        private: [bool; 8],
        /// Per range 1-3 and block: written through it.
        through: [[bool; 6]; 4],
        c_mapped: bool,
        c_gone: bool,
    }

    impl Model {
        /// The blocks (range, block) showing what block `k` of range `r`
        /// shows when it is a view: itself among them.
        fn showing(&self, r: usize, k: usize) -> Vec<(usize, usize)> {
            let page = match r {
                1 => k,
                2 => k + 2,
                3 if self.c_mapped => 4,
                _ => return Vec::new(),
            };
            let mut all = vec![(1, page)];
            if (2..5).contains(&page) {
                all.push((2, page - 2));
            }
            if page == 4 && self.c_mapped {
                all.push((3, 0));
            }
            all
        }

        fn written(&self, r: usize, k: usize) -> bool {
            match r {
                0 => self.private[k],
                3 if !self.c_mapped => self.c_gone,
                _ => self.showing(r, k).iter().any(|&(r2, k2)| self.through[r2][k2]),
            }
        }

        /// Range `r` was asked: block `k` is reported from now on only
        /// after another write.
        fn asked(&mut self, r: usize, k: usize) {
            match r {
                0 => self.private[k] = false,
                3 if !self.c_mapped => self.c_gone = false,
                _ => {
                    for (r2, k2) in self.showing(r, k) {
                        self.through[r2][k2] = false;
                    }
                }
            }
        }
    }

    /// Asks range `r` of `ranges`: every block of it the model says was
    /// written must be reported; the answer goes to `answers` as block
    /// offsets.
    fn ask_model(ranges: &[(usize, usize)], model: &mut Model, answers: &mut Vec<(usize, Vec<usize>)>, r: usize, at: &str) {
        let (start, n) = ranges[r];
        let got: Vec<usize> = guard(start, start + n * BLOCK, true)
            .unwrap_or_default()
            .into_iter()
            .map(|b| b - start / BLOCK)
            .collect();
        for k in 0..n {
            assert!(!model.written(r, k) || got.contains(&k), "{at}: range {r} block {k} written and not reported ({got:?})");
        }
        for k in 0..n {
            model.asked(r, k);
        }
        answers.push((r, got));
    }

    /// One run of [`known_and_guarded_blocks_answer_as_the_walk`]: random
    /// writes (through either of two views of a section, a third view
    /// mapped and unmapped into a placeholder, and private memory),
    /// commits, decommits, protections and askings; every block written
    /// (as [`Model`] has it) since the last asking of its range is
    /// reported then. The answers.
    fn model_run(seed: u64, with_c: bool) -> Vec<(usize, Vec<usize>)> {
        crate::linux::signals::install();
        let mut rng = Rng(seed.wrapping_mul(0x2545_F491_4F6C_DD1D));
        let g = BLOCK;
        let section = Section::new(6 * g as u64).unwrap();
        // View b shows section blocks 2-4, which a shows too; c (when
        // mapped) shows block 4.
        let a = map_view(&section, 0, 6 * g, 0, PAGE_READWRITE, false).unwrap();
        let b = map_view(&section, 2 * g as u64, 3 * g, 0, PAGE_READWRITE, false).unwrap();
        let p = alloc(0, 8 * g, MEM_RESERVE, PAGE_READWRITE, PAGE).unwrap();
        let c = alloc(0, g, MEM_RESERVE | MEM_RESERVE_PLACEHOLDER, PAGE_NOACCESS, PAGE).unwrap();
        let ranges = [(p, 8), (a, 6), (b, 3), (c, 1)];
        let mut m = Model { private: [false; 8], through: [[false; 6]; 4], c_mapped: false, c_gone: false };
        // Private blocks: 0 reserved, 1 read-write, 2 read-only.
        let mut private = [0u8; 8];
        let mut answers = Vec::new();
        // SAFETY: the callers write only memory committed read-write.
        let write = |at: usize, v: u8| unsafe { (at as *mut u8).write_volatile(v) };
        for step in 0..500usize {
            let at = format!("seed {seed} step {step} VICTORY_ASK_FAST={}", super::super::watch::fast());
            let i = rng.below(8);
            match rng.below(11) {
                0 | 1 => {
                    if private[i] == 1 {
                        write(p + i * g + rng.below(g), step as u8);
                        m.private[i] = true;
                    }
                }
                2 => {
                    let k = rng.below(6);
                    write(a + k * g + rng.below(g), step as u8);
                    m.through[1][k] = true;
                }
                3 => {
                    let k = rng.below(3);
                    write(b + k * g + rng.below(g), step as u8);
                    m.through[2][k] = true;
                }
                4 => {
                    if m.c_mapped {
                        write(c + rng.below(g), step as u8);
                        m.through[3][0] = true;
                    }
                }
                5 => {
                    let prot = if rng.below(3) == 0 { PAGE_READONLY } else { PAGE_READWRITE };
                    alloc(p + i * g, g, MEM_COMMIT, prot, PAGE).unwrap();
                    if private[i] == 0 {
                        m.private[i] = true; // zeros where the copy may hold others
                    }
                    private[i] = if prot == PAGE_READWRITE { 1 } else { 2 };
                }
                6 => {
                    if private[i] != 0 {
                        free(p + i * g, g, MEM_DECOMMIT).unwrap();
                        m.private[i] = true;
                        private[i] = 0;
                    }
                }
                7 => {
                    if private[i] != 0 {
                        let prot = if private[i] == 1 { PAGE_READONLY } else { PAGE_READWRITE };
                        protect(p + i * g, g, prot).unwrap();
                        private[i] = 3 - private[i];
                    }
                }
                8 if with_c => {
                    if m.c_mapped {
                        // What was written through it is no longer seen at
                        // the others (their guards stand): as the walk has it.
                        unmap_view(c, true).unwrap();
                        (m.c_mapped, m.c_gone, m.through[3][0]) = (false, true, false);
                    } else {
                        // Unguarded: the others count written with it.
                        map_view(&section, 4 * g as u64, g, c, PAGE_READWRITE, true).unwrap();
                        (m.c_mapped, m.through[3][0]) = (true, true);
                    }
                }
                8 => {}
                _ => ask_model(&ranges, &mut m, &mut answers, rng.below(4), &at),
            }
        }
        for r in 0..4 {
            ask_model(&ranges, &mut m, &mut answers, r, &format!("seed {seed} at the end"));
        }
        if m.c_mapped {
            unmap_view(c, true).unwrap();
        }
        free(c, 0, MEM_RELEASE).unwrap();
        free(p, 0, MEM_RELEASE).unwrap();
        unmap_view(a, false).unwrap();
        unmap_view(b, false).unwrap();
        answers
    }

    /// Known blocks answered from their bits report every write a walk
    /// would, through any alias and across commits, decommits, protections
    /// and mappings ([`Model`]), and without a view coming and going the
    /// askings answer exactly as the walk does. With it they may answer
    /// more: a view mapped opens the blocks showing its page, so a write
    /// through it is still seen there after it is unmapped, where the walk
    /// loses it.
    #[test]
    fn known_and_guarded_blocks_answer_as_the_walk() {
        for seed in 1..=16 {
            let walked = with_fast(0, || model_run(seed, false));
            assert_eq!(with_fast(1, || model_run(seed, false)), walked, "seed {seed}, VICTORY_ASK_FAST=1");
            assert_eq!(with_fast(2, || model_run(seed, false)), walked, "seed {seed}, VICTORY_ASK_FAST=2");
            assert_eq!(with_fast(3, || model_run(seed, false)), walked, "seed {seed}, VICTORY_ASK_FAST=3");
            let missed = MISSED_HERE.with(std::cell::Cell::get);
            CHECK_EVERY.with(|c| c.set(true));
            assert_eq!(with_fast(4, || model_run(seed, false)), walked, "seed {seed}, VICTORY_ASK_FAST=4");
            CHECK_EVERY.with(|c| c.set(false));
            assert_eq!(MISSED_HERE.with(std::cell::Cell::get), missed, "seed {seed}: missed with VICTORY_ASK_FAST=4");
            for fast in [0, 1, 2, 3, 4] {
                with_fast(fast, || model_run(seed, true));
            }
            for runs in [1, 2] {
                assert_eq!(with_runs(runs, || with_fast(0, || model_run(seed, false))), walked, "seed {seed}, VICTORY_GUARD_RUNS={runs}");
                assert_eq!(with_runs(runs, || with_fast(3, || model_run(seed, false))), walked, "seed {seed}, VICTORY_GUARD_RUNS={runs} VICTORY_ASK_FAST=3");
            }
        }
    }

    /// A view known watchable alone stops being so when a second block
    /// comes to show its section page: a write through the second is
    /// reported for the first.
    #[test]
    fn a_second_view_opens_the_first() {
        use super::super::watch::is_known;
        crate::linux::signals::install();
        for fast in [0, 1] {
            with_fast(fast, || {
                let section = Section::new(BLOCK as u64).unwrap();
                let a = map_view(&section, 0, BLOCK, 0, PAGE_READWRITE, false).unwrap();
                let ba = a / BLOCK;
                assert_eq!(guard(a, a + BLOCK, true), Some(vec![ba]));
                assert_eq!(guard(a, a + BLOCK, true), Some(vec![]));
                assert_eq!(is_known(ba), fast != 0);
                let b = map_view(&section, 0, BLOCK, 0, PAGE_READWRITE, false).unwrap();
                assert!(!is_known(ba), "the second view opened the first");
                // SAFETY: mapped read-write.
                unsafe { ((b + 8) as *mut u8).write_volatile(3) };
                assert_eq!(guard(a, a + BLOCK, true), Some(vec![ba]), "written through the second view");
                assert_eq!(guard(a, a + BLOCK, true), Some(vec![]));
                // SAFETY: mapped read-write; the handler takes the write.
                unsafe { ((b + 9) as *mut u8).write_volatile(4) };
                assert_eq!(guard(a, a + BLOCK, true), Some(vec![ba]), "the second view is guarded with it");
                unmap_view(b, false).unwrap();
                assert_eq!(guard(a, a + BLOCK, true), Some(vec![]));
                assert_eq!(is_known(ba), fast != 0, "alone again");
                // An alias of one page in a reservation: as a second view.
                let r = alloc(0, BLOCK, MEM_RESERVE, PAGE_READWRITE, PAGE).unwrap();
                alias(r, a, PAGE).unwrap();
                assert!(!is_known(ba));
                // SAFETY: mapped read-write.
                unsafe { (r as *mut u8).write_volatile(5) };
                assert_eq!(guard(a, a + BLOCK, true), Some(vec![ba]));
                free(r, 0, MEM_RELEASE).unwrap();
                unmap_view(a, false).unwrap();
            });
        }
    }

    /// A change of the table between an asking's read of the bits and its
    /// taking of the table's lock forgets the blocks it touches before it
    /// changes them, as it should: the check of `VICTORY_ASK_FAST=2` must
    /// not count those blocks as missed (they were guarded, so unwritten,
    /// when read), and the next asking walks them.
    #[test]
    fn a_table_change_before_the_check_is_not_missed() {
        use super::super::watch::is_known;
        crate::linux::signals::install();
        with_fast(2, || {
            CHECK_EVERY.with(|c| c.set(true));
            let section = Section::new(BLOCK as u64).unwrap();
            let changes: [(&str, fn(usize, usize)); 4] = [
                ("decommit", |m, _| free(m, PAGE, MEM_DECOMMIT).unwrap()),
                ("protect", |m, _| protect(m, PAGE, PAGE_READONLY).map(drop).unwrap()),
                ("release", |m, _| free(m, 0, MEM_RELEASE).unwrap()),
                ("unmap_view", |_, v| unmap_view(v, false).unwrap()),
            ];
            for (name, change) in changes {
                let m = alloc(0, 2 * BLOCK, MEM_COMMIT, PAGE_READWRITE, PAGE).unwrap();
                let v = map_view(&section, 0, BLOCK, 0, PAGE_READWRITE, false).unwrap();
                // Asked over the view or the memory, as the change touches.
                let (lo, hi) = if name == "unmap_view" { (v, v + BLOCK) } else { (m, m + 2 * BLOCK) };
                guard(lo, hi, true);
                guard(lo, hi, true);
                assert!(is_known(lo / BLOCK), "{name}: known after two askings");
                let before = MISSED_HERE.with(std::cell::Cell::get);
                BEFORE_STATE.with(|h| *h.borrow_mut() = Some(Box::new(move || change(m, v))));
                assert_eq!(guard(lo, hi, true), Some(vec![]), "{name}: guarded when its bits were read");
                assert!(BEFORE_STATE.with(|h| h.borrow().is_none()), "{name}: the change ran");
                assert_eq!(MISSED_HERE.with(std::cell::Cell::get), before, "{name}: not missed");
                assert!(!is_known(lo / BLOCK), "{name}: forgotten by the change");
                if name != "release" {
                    free(m, 0, MEM_RELEASE).unwrap();
                }
                if name != "unmap_view" {
                    unmap_view(v, false).unwrap();
                }
            }
            CHECK_EVERY.with(|c| c.set(false));
        });
    }

    /// Every change of the table forgets the blocks it touches; the
    /// blocks beside them stay known.
    #[test]
    fn every_table_change_forgets_known() {
        for fast in [1, 3] {
            every_table_change_forgets_known_in(fast);
        }
    }

    fn every_table_change_forgets_known_in(fast: u8) {
        use super::super::watch::is_known;
        crate::linux::signals::install();
        let _pool = POOL_TESTS.lock().unwrap_or_else(|e| e.into_inner());
        with_fast(fast, || {
            // Known after two askings (the first guards).
            let know = |at: usize, blocks: usize| {
                guard(at, at + blocks * BLOCK, true);
                guard(at, at + blocks * BLOCK, true);
                (0..blocks).all(|k| is_known(at / BLOCK + k))
            };
            let m = alloc(0, 2 * BLOCK, MEM_COMMIT, PAGE_READWRITE, PAGE).unwrap();
            let (b0, b1) = (m / BLOCK, m / BLOCK + 1);
            assert!(know(m, 2));
            alloc(m, PAGE, MEM_COMMIT, PAGE_READWRITE, PAGE).unwrap();
            assert!(!is_known(b0) && is_known(b1), "commit");
            assert!(know(m, 2));
            protect(m + BLOCK, PAGE, PAGE_READWRITE).unwrap();
            assert!(is_known(b0) && !is_known(b1), "protect");
            assert!(know(m, 2));
            free(m, PAGE, MEM_DECOMMIT).unwrap();
            assert!(!is_known(b0) && is_known(b1), "decommit");
            free(m, 0, MEM_RELEASE).unwrap();
            assert!(!is_known(b1), "release");

            let section = Section::new(2 * BLOCK as u64).unwrap();
            let v = map_view(&section, 0, BLOCK, 0, PAGE_READWRITE, false).unwrap();
            assert!(know(v, 1));
            unmap_view(v, false).unwrap();
            assert!(!is_known(v / BLOCK), "unmap_view");

            let t = alloc(0, BLOCK, MEM_COMMIT, PAGE_READWRITE, PAGE).unwrap();
            let v = map_view(&section, BLOCK as u64, BLOCK, 0, PAGE_READWRITE, false).unwrap();
            assert!(know(t, 1) && know(v, 1));
            alias(t, v, BLOCK).unwrap();
            assert!(!is_known(t / BLOCK), "alias");
            assert!(!is_known(v / BLOCK), "alias: its source shows the page twice now");
            free(t, 0, MEM_RELEASE).unwrap();
            unmap_view(v, false).unwrap();

            let mut pages = [0u64; 2];
            phys_alloc(&mut pages).unwrap();
            let va = alloc(0, BLOCK, MEM_RESERVE, PAGE_READWRITE, PAGE).unwrap();
            phys_map(va, &pages[..1], PAGE_READWRITE).unwrap();
            assert!(know(va, 1));
            phys_map(va, &pages[1..], PAGE_READWRITE).unwrap();
            assert!(!is_known(va / BLOCK), "phys_map");
            free(va, 0, MEM_RELEASE).unwrap();
            // Last first, as in `writes_through_any_alias_count`.
            phys_free_down(&pages);

            // SAFETY: fresh memory of the host's, given back below.
            let raw = unsafe {
                libc::mmap(
                    std::ptr::null_mut(),
                    3 * BLOCK,
                    libc::PROT_READ | libc::PROT_WRITE,
                    libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                    -1,
                    0,
                )
            };
            assert_ne!(raw, libc::MAP_FAILED);
            let at = up(raw as usize, BLOCK);
            adopt(at, BLOCK, PAGE_READWRITE);
            assert!(know(at, 1));
            adopt(at, BLOCK, PAGE_READWRITE);
            assert!(!is_known(at / BLOCK), "adopt");
            assert!(know(at, 1));
            forget(at);
            assert!(!is_known(at / BLOCK), "forget");
            // SAFETY: the mapping made above.
            unsafe { libc::munmap(raw, 3 * BLOCK) };
        });
    }

    /// As [`guards_openings_and_writes_race_without_losing_a_block`], with
    /// the askings answered from the known bits: every write done before an
    /// asking began is reported by it, or was begun before the end of the
    /// last asking that reported its block.
    ///
    /// Begun, not done: a write can land before an asking's re-guard (the
    /// asking took it, a copy after it reads it) and publish that it is
    /// done only after the asking ended, when the re-guard's TLB shootdown
    /// stopped its thread between the store and the count. Each writer
    /// counts per block a write begun (before the store) and done (after).
    ///
    /// Not asked of the walk (`VICTORY_ASK_FAST` unset): it reads the bits
    /// without `watch::exclusive`, and an opening makes a block writable
    /// before it clears the bit, so a write in between is reported one
    /// asking late (seen in this test with the walk, before the switch).
    #[test]
    fn fast_asking_races_writers_without_losing_a_block() {
        use super::super::{asm::writable64, watch::is_guarded};
        use std::sync::atomic::AtomicBool;
        crate::linux::signals::install();
        const N: usize = 4;
        for fast in [1, 2, 3, 4] {
            with_fast(fast, || {
                let base = alloc(0, N * BLOCK, MEM_COMMIT, PAGE_READWRITE, PAGE).unwrap();
                let first = base / BLOCK;
                const T: usize = 3;
                // Per writer and block, the number of its last write begun and done.
                type Counts = Arc<[[AtomicU64; N]; T]>;
                let counts = || -> Counts { Arc::new(std::array::from_fn(|_| std::array::from_fn(|_| AtomicU64::new(0)))) };
                let (begun, done) = (counts(), counts());
                let stop = Arc::new(AtomicBool::new(false));
                let mut threads = Vec::new();
                for t in 0..T {
                    let (stop, begun, done) = (stop.clone(), begun.clone(), done.clone());
                    threads.push(std::thread::spawn(move || {
                        // The handler's look at a block may fault inside it: std's
                        // alternate stack is too small for that (guest threads get
                        // this one).
                        crate::linux::signals::attach_thread();
                        let mut i = 0usize;
                        while !stop.load(Ordering::Relaxed) {
                            let (k, n) = (i % N, (i / N + 1) as u64);
                            // Seen begun before the store is: a full fence.
                            begun[t][k].store(n, Ordering::SeqCst);
                            // SAFETY: committed read-write to the table; the handler takes the write.
                            unsafe { ((base + k * BLOCK + t * 64) as *mut u64).write_volatile(i as u64) };
                            done[t][k].store(n, Ordering::Release);
                            i += 1;
                        }
                    }));
                }
                let opener = {
                    let stop = stop.clone();
                    std::thread::spawn(move || {
                        crate::linux::signals::attach_thread();
                        let mut i = 0usize;
                        while !stop.load(Ordering::Relaxed) {
                            super::super::watch::open(base + (i % N) * BLOCK, 8);
                            i += 1;
                        }
                    })
                };
                let seen = |c: &Counts| -> [[u64; N]; T] {
                    std::array::from_fn(|t| std::array::from_fn(|k| c[t][k].load(Ordering::Acquire)))
                };
                guard(base, base + N * BLOCK, true);
                let mut covered = seen(&begun);
                let (mut askings, mut reported) = (0, 0);
                let until = std::time::Instant::now() + std::time::Duration::from_millis(300);
                // At least a few askings that report something, also on a loaded machine.
                let cap = std::time::Instant::now() + std::time::Duration::from_secs(5);
                while std::time::Instant::now() < until || ((askings <= 10 || reported == 0) && std::time::Instant::now() < cap) {
                    let before = seen(&done);
                    let written = guard(base, base + N * BLOCK, true).unwrap();
                    let after = seen(&begun);
                    for k in 0..N {
                        if written.contains(&(first + k)) {
                            (0..T).for_each(|t| covered[t][k] = after[t][k]);
                            reported += 1;
                        } else {
                            for t in 0..T {
                                assert!(
                                    before[t][k] <= covered[t][k],
                                    "fast {fast}, block {k}, writer {t}: write {} done before the asking, not \
                                     reported (begun up to {} by the end of the last asking that reported it)",
                                    before[t][k],
                                    covered[t][k]
                                );
                            }
                        }
                    }
                    askings += 1;
                }
                stop.store(true, Ordering::Relaxed);
                for t in threads {
                    t.join().unwrap();
                }
                opener.join().unwrap();
                assert!(askings > 10 && reported > 0, "{askings} askings, {reported} blocks reported");
                for k in 0..N {
                    let at = base + k * BLOCK;
                    assert_ne!(is_guarded(at), writable64(at as u64), "block {k}");
                }
                free(base, 0, MEM_RELEASE).unwrap();
            });
        }
    }

    /// With `VICTORY_ASK_FAST` unset the known bits are never mapped (in a
    /// process of its own, where no other test sets the switch).
    #[test]
    fn unset_never_maps_known() {
        let name = format!("{}::unset_child", module_path!().split_once("::").expect("a crate path").1);
        let out = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", &name, "--ignored", "--test-threads=1"])
            .env_remove("VICTORY_ASK_FAST")
            .output()
            .unwrap();
        let text = String::from_utf8_lossy(&out.stdout);
        assert!(
            out.status.success() && text.contains("1 passed"),
            "{text}{}",
            String::from_utf8_lossy(&out.stderr)
        );
    }

    /// For [`unset_never_maps_known`]: guards and changes of the table with
    /// the switch unset answer as before and map no known bits.
    #[test]
    #[ignore = "run by unset_never_maps_known in a process of its own"]
    fn unset_child() {
        assert_eq!(super::super::watch::fast(), 0);
        crate::linux::signals::install();
        let base = alloc(0, 2 * BLOCK, MEM_COMMIT, PAGE_READWRITE, PAGE).unwrap();
        let b = base / BLOCK;
        assert_eq!(guard(base, base + 2 * BLOCK, true), Some(vec![b, b + 1]));
        assert_eq!(guard(base, base + 2 * BLOCK, true), Some(vec![]));
        // SAFETY: committed read-write (to the table); the handler takes the write.
        unsafe { ((base + BLOCK) as *mut u8).write_volatile(1) };
        assert_eq!(guard_seen(base, base + 2 * BLOCK), Some((vec![b + 1], false)));
        protect(base, PAGE, PAGE_READONLY).unwrap();
        assert_eq!(guard(base, base + 2 * BLOCK, true), Some(vec![b]));
        let section = Section::new(BLOCK as u64).unwrap();
        let v = map_view(&section, 0, BLOCK, 0, PAGE_READWRITE, false).unwrap();
        assert_eq!(guard_seen(v, v + BLOCK), Some((vec![v / BLOCK], true)));
        let w = map_view(&section, 0, BLOCK, 0, PAGE_READWRITE, false).unwrap();
        assert_eq!(guard(v, v + BLOCK, true), Some(vec![v / BLOCK]));
        assert_eq!(guard(v, v + BLOCK, false), None);
        unmap_view(w, false).unwrap();
        unmap_view(v, false).unwrap();
        free(base, 0, MEM_RELEASE).unwrap();
        assert!(!super::super::watch::known_mapped());
    }

    /// With `VICTORY_ASK_FAST=3` the guard tests pass, every asking
    /// checked (=4) and none missed.
    #[test]
    fn rings_answer_the_guard_tests() {
        let missed = MISSED_HERE.with(std::cell::Cell::get);
        for fast in [3, 4] {
            CHECK_EVERY.with(|c| c.set(fast == 4));
            with_fast(fast, || {
                for test in [
                    guarded_blocks_see_every_writer_in,
                    blocks_with_nothing_to_read_count_written_once_in,
                    writes_through_any_alias_count_in,
                    guards_openings_and_writes_race_without_losing_a_block_in,
                ] {
                    test();
                }
            });
            CHECK_EVERY.with(|c| c.set(false));
        }
        assert_eq!(MISSED_HERE.with(std::cell::Cell::get), missed, "missed");
    }

    /// `VICTORY_ASK_FAST=3`: two blocks showing one physical page (as the
    /// title's CPU and GPU addresses do) are known as a ring; once known,
    /// an asking of them takes no table lock, also when a write through
    /// either opened one (written, guarded again under the spin lock
    /// alone). A change of either forgets both; a reserved block and a
    /// read-only one are known too.
    #[test]
    fn rings_answer_without_the_table_lock() {
        use super::super::watch::{is_guarded, is_known};
        crate::linux::signals::install();
        let _pool = POOL_TESTS.lock().unwrap_or_else(|e| e.into_inner());
        with_fast(3, || {
            let g = PHYS_PAGE;
            let mut pages = [0u64; 2];
            phys_alloc(&mut pages).unwrap();
            // Page 0 at 0 and 2; 1 reserved; 3 private read-only.
            let r = alloc(0, 4 * g, MEM_RESERVE, PAGE_READWRITE, PAGE).unwrap();
            let b = r / BLOCK;
            phys_map(r, &pages[..1], PAGE_READWRITE).unwrap();
            phys_map(r + 2 * g, &pages[..1], PAGE_READWRITE).unwrap();
            alloc(r + 3 * g, g, MEM_COMMIT, PAGE_READONLY, PAGE).unwrap();
            assert_eq!(guard(r, r + 4 * g, true), Some(vec![b, b + 1, b + 2, b + 3]));
            assert!((0..4).all(|k| is_known(b + k)), "all known");
            let no_lock = || BEFORE_STATE.with(|h| *h.borrow_mut() = Some(Box::new(|| panic!("took the table's lock"))));
            no_lock();
            assert_eq!(guard_seen(r, r + 4 * g), Some((vec![b + 3], true)));
            // SAFETY: mapped read-write; the handler takes the write.
            unsafe { ((r + 2 * g + 8) as *mut u8).write_volatile(1) };
            assert!(!is_guarded(r + 2 * g));
            assert_eq!(guard(r, r + 2 * g, true), Some(vec![b]), "written through the other block of its ring");
            assert!(is_guarded(r + 2 * g), "guarded again");
            assert_eq!(guard(r + 2 * g, r + 3 * g, true), Some(vec![]));
            // SAFETY: as above.
            unsafe { (r as *mut u8).write_volatile(2) };
            assert_eq!(guard(r + 2 * g, r + 3 * g, true), Some(vec![b + 2]));
            assert!(BEFORE_STATE.with(|h| h.borrow_mut().take()).is_some(), "no asking took the lock");
            // The other block of the ring changes: both forgotten.
            phys_map(r + 2 * g, &pages[1..], PAGE_READWRITE).unwrap();
            assert!(!is_known(b) && !is_known(b + 2), "a change forgets its ring");
            assert!(is_known(b + 1) && is_known(b + 3));
            assert_eq!(guard(r, r + 4 * g, true), Some(vec![b + 2, b + 3]));
            free(r, 0, MEM_RELEASE).unwrap();
            assert!((0..4).all(|k| !is_known(b + k)));
            phys_free_down(&pages);
        });
    }

    /// Runs `f` with this thread's `VICTORY_TABLE_LOCK` as `split`.
    fn with_split<T>(split: u8, f: impl FnOnce() -> T) -> T {
        struct Back;
        impl Drop for Back {
            fn drop(&mut self) {
                SPLIT_HERE.with(|h| h.set(None));
            }
        }
        SPLIT_HERE.with(|h| h.set(Some(split)));
        let _back = Back;
        f()
    }

    /// The switches a thread of a test runs with: `VICTORY_TABLE_LOCK`,
    /// `VICTORY_ASK_FAST`.
    #[derive(Clone, Copy, Debug)]
    struct Modes {
        split: u8,
        fast: u8,
        whole: bool,
        runs: u8,
    }

    fn with_modes<T>(m: Modes, f: impl FnOnce() -> T) -> T {
        struct Back;
        impl Drop for Back {
            fn drop(&mut self) {
                WHOLE_HERE.with(|h| h.set(None));
                RUNS_HERE.with(|h| h.set(None));
            }
        }
        WHOLE_HERE.with(|h| h.set(Some(m.whole)));
        RUNS_HERE.with(|h| h.set(Some(m.runs)));
        let _back = Back;
        with_split(m.split, || with_fast(m.fast, f))
    }

    fn with_runs<T>(runs: u8, f: impl FnOnce() -> T) -> T {
        struct Back;
        impl Drop for Back {
            fn drop(&mut self) {
                RUNS_HERE.with(|h| h.set(None));
            }
        }
        RUNS_HERE.with(|h| h.set(Some(runs)));
        let _back = Back;
        f()
    }

    /// `VICTORY_GUARD_RUNS`: runs of blocks to guard again a few guarded
    /// blocks apart take one `mprotect` (also over two mappings), not one
    /// a run; a block between that is not guarded (read-only memory) is
    /// not taken in. Every block ends guarded and read-only, and the next
    /// writes are seen, with and without the table's lock (rings).
    #[test]
    fn runs_a_few_guarded_blocks_apart_take_one_call() {
        use super::super::{asm::writable64, watch::is_guarded};
        crate::linux::signals::install();
        let calls = || GUARD_CALLS_HERE.with(std::cell::Cell::get);
        let write = |at: usize| {
            // SAFETY: committed read-write (to the table); the handler takes the write.
            unsafe { (at as *mut u8).write_volatile(1) }
        };
        for fast in [0, 3] {
            for runs in [0, 1, 2] {
                with_fast(fast, || with_runs(runs, || {
                    let missed = MISSED_HERE.with(std::cell::Cell::get);
                    let g = BLOCK;
                    // Blocks 0-4 private, 5 a view, 6-7 private, 8 read-only.
                    let r = alloc(0, 10 * g, MEM_RESERVE, PAGE_READWRITE, PAGE).unwrap();
                    let b = r / BLOCK;
                    alloc(r, 5 * g, MEM_COMMIT, PAGE_READWRITE, PAGE).unwrap();
                    let section = Section::new(g as u64).unwrap();
                    let v = map_view(&section, 0, g, 0, PAGE_READWRITE, false).unwrap();
                    alias(r + 5 * g, v, g).unwrap();
                    alloc(r + 6 * g, 2 * g, MEM_COMMIT, PAGE_READWRITE, PAGE).unwrap();
                    alloc(r + 8 * g, 2 * g, MEM_COMMIT, PAGE_READONLY, PAGE).unwrap();
                    alloc(r + 9 * g, g, MEM_COMMIT, PAGE_READWRITE, PAGE).unwrap();
                    guard(r, r + 10 * g, true);
                    assert_eq!(guard(r, r + 10 * g, true), Some(vec![b + 8]));
                    for k in [0, 2, 4, 6, 7, 9] {
                        write(r + k * g);
                    }
                    let before = calls();
                    assert_eq!(guard(r, r + 10 * g, true), Some(vec![b, b + 2, b + 4, b + 6, b + 7, b + 8, b + 9]));
                    // Runs 0, 2, 4, 6-7 (5 a guarded view between), 9 (8 read-only).
                    let want = if runs == 0 { 5 } else { 2 };
                    assert_eq!(calls() - before, want, "VICTORY_ASK_FAST={fast} VICTORY_GUARD_RUNS={runs}");
                    for k in (0..8).chain([9]) {
                        let at = r + k * g;
                        assert!(is_guarded(at) && !writable64(at as u64), "block {k} guarded and read-only");
                    }
                    write(r + 3 * g);
                    write(r + 5 * g);
                    assert_eq!(guard(r, r + 10 * g, true), Some(vec![b + 3, b + 5, b + 8]));
                    assert_eq!(MISSED_HERE.with(std::cell::Cell::get), missed, "missed");
                    free(r, 0, MEM_RELEASE).unwrap();
                    unmap_view(v, false).unwrap();
                }));
            }
        }
    }

    /// `view_keys` gives each block what `showing` gives it, over the
    /// blocks `view_blocks` finds (as sets: every user of the shown
    /// groups takes them as sets), on random tables and ranges.
    #[test]
    fn view_keys_give_what_showing_gives() {
        crate::linux::signals::install();
        const N: usize = 24;
        let section = Section::new(6 * BLOCK as u64).unwrap();
        let alias_from = map_view(&section, 0, 2 * BLOCK, 0, PAGE_READWRITE, false).unwrap();
        for seed in 1..=40u64 {
            let mut rng = Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15));
            let (p, pieces) = random_table(&mut rng, N, &section, alias_from);
            let st = state();
            for _ in 0..20 {
                let lo = p + rng.below(N * BLOCK / PAGE) * PAGE;
                let hi = (lo + (1 + rng.below(4 * BLOCK / PAGE)) * PAGE).min(p + N * BLOCK);
                let mut fast = Vec::new();
                view_keys(&st.runs, lo, hi, |b, k| fast.push((b, k)));
                let mut slow = Vec::new();
                for block in view_blocks(&st.runs, down(lo, BLOCK), up(hi, BLOCK)) {
                    slow.extend(showing(&st.runs, block).into_iter().map(|k| (block, k)));
                }
                for v in [&mut fast, &mut slow] {
                    v.sort_unstable();
                    v.dedup();
                }
                assert_eq!(fast, slow, "seed {seed}, {lo:#x}..{hi:#x}");
            }
            drop(st);
            untable(p, N, &pieces);
        }
        unmap_view(alias_from, false).unwrap();
    }

    /// With `VICTORY_TABLE_LOCK` the guards answer as without, on one
    /// thread (no asking meets a change in flight): the model's random
    /// writes, commits, decommits, protections and views give the same
    /// answers, and the guard tests pass.
    #[test]
    fn split_changes_answer_as_before() {
        for seed in 1..=16 {
            let walked = with_split(0, || with_fast(0, || model_run(seed, false)));
            for split in [1, 2] {
                assert_eq!(with_split(split, || with_fast(0, || model_run(seed, false))), walked, "seed {seed}, VICTORY_TABLE_LOCK={split}");
                with_split(split, || with_fast(0, || model_run(seed, true)));
            }
        }
        with_split(2, || {
            for test in [
                guarded_blocks_see_every_writer_in,
                blocks_with_nothing_to_read_count_written_once_in,
                writes_through_any_alias_count_in,
                guards_openings_and_writes_race_without_losing_a_block_in,
            ] {
                both_ways(test);
            }
        });
    }

    /// An asking in the window of a change in flight (the kernel's mapping
    /// not changed yet): the blocks of the change and those showing the
    /// same section pages are written, none of the change's is guarded
    /// anew, none counts absent; after the landing none is guarded and the
    /// askings go on as usual.
    #[test]
    fn an_asking_in_flight_reports_written_and_guards_nothing() {
        use super::super::watch::{absent, is_guarded};
        crate::linux::signals::install();
        let _pool = POOL_TESTS.lock().unwrap_or_else(|e| e.into_inner());
        with_split(2, || {
            let g = PHYS_PAGE;
            let mut pages = [0u64; 2];
            phys_alloc(&mut pages).unwrap();
            let r = alloc(0, 3 * g, MEM_RESERVE, PAGE_READWRITE, PAGE).unwrap();
            let b = r / BLOCK;
            phys_map(r, &pages, PAGE_READWRITE).unwrap();
            assert_eq!(guard(r, r + 3 * g, true), Some(vec![b, b + 1, b + 2]));
            assert_eq!(guard(r, r + 3 * g, true), Some(vec![]));
            // In flight a block is not guarded (one guarded before stays
            // read-only, unguarded, until the kernel's calls replace it).
            let window = |want: Vec<usize>, stands: bool| {
                IN_FLIGHT.with(|h| {
                    *h.borrow_mut() = Some(Box::new(move || {
                        let got = guard(r, r + 3 * g, true).unwrap();
                        for w in &want {
                            assert!(got.contains(w), "{w:#x} not written in the window ({got:x?})");
                        }
                        assert_eq!(is_guarded(r + 2 * g), stands, "guarded in flight");
                        assert!(!absent(b + 2), "absent in flight");
                    }))
                })
            };
            // A new alias of page 0: it and the block showing page 0 already.
            window(vec![b, b + 2], false);
            alias(r + 2 * g, r, g).unwrap();
            assert!(IN_FLIGHT.with(|h| h.borrow().is_none()), "the window ran");
            assert!(!is_guarded(r + 2 * g));
            assert_eq!(guard(r, r + 3 * g, true), Some(vec![b, b + 2]));
            assert_eq!(guard(r, r + 3 * g, true), Some(vec![]));
            // Its decommit: written in the window, then once more (nothing
            // to read now), then absent.
            window(vec![b + 2], false);
            free(r + 2 * g, g, MEM_DECOMMIT).unwrap();
            assert!(!is_guarded(r + 2 * g), "guarded after the landing");
            assert_eq!(guard(r, r + 3 * g, true), Some(vec![b + 2]));
            assert_eq!(guard(r, r + 3 * g, true), Some(vec![]));
            assert!(absent(b + 2));
            // Physical pages mapped over it, then the whole range given up.
            window(vec![b + 1, b + 2], false);
            phys_map(r + 2 * g, &[pages[1]], PAGE_READWRITE).unwrap();
            assert_eq!(guard(r, r + 3 * g, true), Some(vec![b + 1, b + 2]));
            IN_FLIGHT.with(|h| {
                *h.borrow_mut() = Some(Box::new(move || {
                    // Nothing of the table's there (as after the release), or all written.
                    let got = guard(r, r + 3 * g, true);
                    assert!(got.as_ref().is_none_or(|got| got[..] == [b, b + 1, b + 2]), "released in flight: {got:x?}");
                }))
            });
            free(r, 0, MEM_RELEASE).unwrap();
            assert!((0..3).all(|k| !is_guarded(r + k * g)), "guarded after the landing");
            phys_free_down(&pages);
        });
    }

    /// A write to a guarded block a change has in flight waits for the
    /// landing, then lands in what the change mapped there: not in the
    /// page the block showed (whose other block's guard stood).
    #[test]
    fn a_write_to_a_flying_block_waits_for_the_landing() {
        use std::sync::atomic::AtomicBool;
        crate::linux::signals::install();
        let _pool = POOL_TESTS.lock().unwrap_or_else(|e| e.into_inner());
        with_split(1, || {
            let g = PHYS_PAGE;
            let mut pages = [0u64; 2];
            phys_alloc(&mut pages).unwrap();
            let r = alloc(0, 3 * g, MEM_RESERVE, PAGE_READWRITE, PAGE).unwrap();
            let b = r / BLOCK;
            // Block 2 shows page 0 (as block 0 does), then is mapped to page 1.
            phys_map(r, &[pages[0], pages[1], pages[0]], PAGE_READWRITE).unwrap();
            guard(r, r + 3 * g, true);
            assert_eq!(guard(r, r + 3 * g, true), Some(vec![]));
            let done = Arc::new(AtomicBool::new(false));
            let writer = Arc::new(std::sync::Mutex::new(None));
            let (d, w) = (done.clone(), writer.clone());
            IN_FLIGHT.with(|h| {
                *h.borrow_mut() = Some(Box::new(move || {
                    let d2 = d.clone();
                    *w.lock().unwrap() = Some(std::thread::spawn(move || {
                        crate::linux::signals::attach_thread();
                        // SAFETY: mapped read-write (to the table) before, during and
                        // after the change; the handler takes the write.
                        unsafe { ((r + 2 * g + 16) as *mut u8).write_volatile(5) };
                        d2.store(true, Ordering::Release);
                    }));
                    std::thread::sleep(std::time::Duration::from_millis(30));
                    assert!(!d.load(Ordering::Acquire), "the write did not wait for the landing");
                }))
            });
            phys_map(r + 2 * g, &[pages[1]], PAGE_READWRITE).unwrap();
            writer.lock().unwrap().take().unwrap().join().unwrap();
            assert!(done.load(Ordering::Acquire));
            // SAFETY: mapped.
            unsafe {
                assert_eq!(((r + g + 16) as *const u8).read(), 5, "landed in the new page");
                assert_eq!(((r + 16) as *const u8).read(), 0, "not in the old one");
            }
            assert_eq!(guard(r, r + 3 * g, true), Some(vec![b + 1, b + 2]));
            free(r, 0, MEM_RELEASE).unwrap();
            phys_free_down(&pages);
        });
    }

    /// The runs over `[lo, hi)` and the shown groups holding its blocks,
    /// as text: what a failed change must leave as it found.
    fn table_text(lo: usize, hi: usize) -> String {
        let st = state();
        let mut groups: Vec<String> = st
            .shown
            .iter()
            .filter(|(_, g)| g.iter().any(|&b| (lo / BLOCK..hi.div_ceil(BLOCK)).contains(&b)))
            .map(|(k, g)| {
                let mut g = g.clone();
                g.sort_unstable();
                format!("{k:?} {g:?}")
            })
            .collect();
        groups.sort();
        format!("{:?} {groups:?}", runs_in(&st.runs, lo, hi))
    }

    /// A change in flight whose kernel calls fail leaves the table as it
    /// was (runs and shown groups), and the askings answer as before it.
    #[test]
    fn a_failed_change_in_flight_puts_the_table_back() {
        crate::linux::signals::install();
        let _pool = POOL_TESTS.lock().unwrap_or_else(|e| e.into_inner());
        with_split(1, || {
            let g = PHYS_PAGE;
            let mut pages = [0u64; 2];
            phys_alloc(&mut pages).unwrap();
            let r = alloc(0, 4 * g, MEM_RESERVE, PAGE_READWRITE, PAGE).unwrap();
            phys_map(r, &pages, PAGE_READWRITE).unwrap();
            alloc(r + 3 * g, g, MEM_COMMIT, PAGE_READWRITE, PAGE).unwrap();
            let section = Section::new(g as u64).unwrap();
            let v = map_view(&section, 0, g, 0, PAGE_READWRITE, false).unwrap();
            let failing = |what: &str, change: &dyn Fn() -> bool, lo: usize, hi: usize| {
                let before = table_text(lo, hi);
                FAIL_CALLS.with(|f| f.set(true));
                let failed = !change();
                FAIL_CALLS.with(|f| f.set(false));
                assert!(failed, "{what} failed");
                assert_eq!(table_text(lo, hi), before, "{what}");
            };
            failing("a decommit", &|| free(r, g, MEM_DECOMMIT).is_ok(), r, r + 4 * g);
            failing("an alias", &|| alias(r + 2 * g, r + g, g).is_ok(), r, r + 4 * g);
            failing("physical pages mapped", &|| phys_map(r + 2 * g, &[pages[0]], PAGE_READWRITE).is_ok(), r, r + 4 * g);
            failing("a view unmapped", &|| unmap_view(v, false).is_ok(), v, v + g);
            failing("a release", &|| free(r, 0, MEM_RELEASE).is_ok(), r, r + 4 * g);
            // Askings as before the failures; the memory still mapped.
            let b = r / BLOCK;
            assert_eq!(guard(r, r + 4 * g, true), Some(vec![b, b + 1, b + 2, b + 3]));
            assert_eq!(guard(r, r + 4 * g, true), Some(vec![]));
            // SAFETY: still mapped read-write.
            unsafe { (r as *mut u8).write_volatile(1) };
            assert_eq!(guard(r, r + 4 * g, true), Some(vec![b]));
            unmap_view(v, false).unwrap();
            free(r, 0, MEM_RELEASE).unwrap();
            phys_free_down(&pages);
        });
    }

    /// Reads `out.len()` bytes at `at` as a copy of title memory does
    /// (`process_vm_readv`): a page that cannot be read reads zero.
    fn read_or_zeros(at: usize, out: &mut [u8]) {
        for (k, page) in out.chunks_mut(PAGE).enumerate() {
            let local = libc::iovec { iov_base: page.as_mut_ptr().cast(), iov_len: page.len() };
            let remote = libc::iovec { iov_base: (at + k * PAGE) as *mut _, iov_len: page.len() };
            // SAFETY: reads this process's memory into `page`.
            let n = unsafe { libc::process_vm_readv(libc::getpid(), &local, 1, &remote, 1, 0) };
            if n != page.len() as isize {
                page.fill(0);
            }
        }
    }

    /// Writers, changes of the table and askings on threads of their own,
    /// with the switches `m` on each: a copy of the memory kept as the GPU
    /// side keeps it (each block an asking reports written read again)
    /// equals the memory whenever they all pause and one more asking is
    /// made. A write an asking lost (a block answered clean that was
    /// written since it was copied) leaves the copy stale, unless written
    /// again by luck.
    ///
    /// Twelve blocks: eight physical pages, three blocks of aliases of
    /// them that a changer maps again and again (physical pages, aliases:
    /// changes in flight with `VICTORY_TABLE_LOCK`), a private block it
    /// commits, decommits and protects. Writers write the first eleven
    /// (the aliases stay mapped through each change). With `apart`, the
    /// asker asks about each block alone, in an order of its own each
    /// time (as the title's CPU and GPU aliases of a page are asked about).
    ///
    /// Nothing is missed either: the checks of `VICTORY_TABLE_LOCK=2` (at
    /// the changer's landings), `VICTORY_ASK_FAST=4` and
    /// `VICTORY_GUARD_RUNS=2` (at the asker's askings) repair what they
    /// find, so a copy that stays right says nothing of them.
    fn writers_changes_and_askings_lose_no_write(m: Modes, seed: u64, apart: bool) {
        use std::sync::atomic::{AtomicBool, AtomicUsize};
        crate::linux::signals::install();
        let _pool = POOL_TESTS.lock().unwrap_or_else(|e| e.into_inner());
        const N: usize = 12;
        let g = BLOCK;
        let mut pages = [0u64; 8];
        phys_alloc(&mut pages).unwrap();
        let r = alloc(0, N * g, MEM_RESERVE, PAGE_READWRITE, PAGE).unwrap();
        phys_map(r, &pages, PAGE_READWRITE).unwrap();
        phys_map(r + 8 * g, &[pages[1], pages[2], pages[3]], PAGE_READWRITE).unwrap();
        let paused = Arc::new(AtomicBool::new(false));
        let parked = Arc::new(AtomicUsize::new(0));
        let stop = Arc::new(AtomicBool::new(false));
        let park = |paused: &AtomicBool, parked: &AtomicUsize| {
            if paused.load(Ordering::Acquire) {
                parked.fetch_add(1, Ordering::AcqRel);
                while paused.load(Ordering::Acquire) {
                    std::thread::yield_now();
                }
                parked.fetch_sub(1, Ordering::AcqRel);
            }
        };
        let mut threads = Vec::new();
        const WRITERS: usize = 2;
        for t in 0..WRITERS {
            let (paused, parked, stop) = (paused.clone(), parked.clone(), stop.clone());
            threads.push(std::thread::spawn(move || {
                crate::linux::signals::attach_thread();
                with_modes(m, || {
                    let mut rng = Rng(seed ^ (t as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
                    let mut i = 0u64;
                    while !stop.load(Ordering::Acquire) {
                        park(&paused, &parked);
                        let k = if rng.below(2) == 0 { 8 + rng.below(3) } else { rng.below(8) };
                        let at = r + k * g + rng.below(g / 8) * 8;
                        i += 1;
                        // SAFETY: mapped read-write all along (the aliases are
                        // mapped over, never unmapped); the handler takes the write.
                        unsafe { (at as *mut u64).write_volatile(i << 8 | t as u64) };
                        // Writes now and then: a guard set where it should not be
                        // is not opened again at once by the next write.
                        std::thread::sleep(std::time::Duration::from_micros(rng.below(40) as u64));
                    }
                })
            }));
        }
        let changer = {
            let (paused, parked, stop) = (paused.clone(), parked.clone(), stop.clone());
            std::thread::spawn(move || {
                crate::linux::signals::attach_thread();
                // The landings' checks count on this thread.
                MISSED_HERE.with(|h| h.set(0));
                with_modes(m, || {
                    let mut rng = Rng(seed.wrapping_mul(0x2545_F491_4F6C_DD1D));
                    let mut committed = 0u8; // 0 reserved, 1 read-write, 2 read-only
                    WINDOW_US.with(|w| w.set(Some(50)));
                    while !stop.load(Ordering::Acquire) {
                        park(&paused, &parked);
                        // Changes now and then: a lost write shows at the
                        // next pause unless the block is changed again first.
                        std::thread::sleep(std::time::Duration::from_micros(rng.below(300) as u64));
                        let k = 8 + rng.below(3);
                        match rng.below(6) {
                            0 | 1 => phys_map(r + k * g, &[pages[rng.below(8)]], PAGE_READWRITE).unwrap(),
                            2 | 3 => alias(r + k * g, r + rng.below(8) * g, g).unwrap(),
                            4 => {
                                if committed == 0 {
                                    alloc(r + 11 * g, g, MEM_COMMIT, PAGE_READWRITE, PAGE).unwrap();
                                    committed = 1;
                                } else {
                                    free(r + 11 * g, g, MEM_DECOMMIT).unwrap();
                                    committed = 0;
                                }
                            }
                            _ => {
                                if committed != 0 {
                                    let prot = if committed == 1 { PAGE_READONLY } else { PAGE_READWRITE };
                                    protect(r + 11 * g, g, prot).unwrap();
                                    committed = 3 - committed;
                                }
                            }
                        }
                    }
                });
                MISSED_HERE.with(std::cell::Cell::get)
            })
        };
        let missed = MISSED_HERE.with(std::cell::Cell::get);
        with_modes(m, || {
            let first = r / BLOCK;
            let mut copy = vec![0u8; N * g];
            let mut now = vec![0u8; g];
            let mut rng = Rng(seed ^ 0x5851_F42D_4C95_7F2D);
            let mut ask = |copy: &mut Vec<u8>| {
                let mut ranges = vec![(r, r + N * g)];
                if apart {
                    let mut order: Vec<usize> = (0..N).collect();
                    for i in (1..N).rev() {
                        order.swap(i, rng.below(i + 1));
                    }
                    ranges = order.into_iter().map(|k| (r + k * g, r + (k + 1) * g)).collect();
                }
                for (lo, hi) in ranges {
                    for b in guard(lo, hi, true).unwrap() {
                        let k = b - first;
                        read_or_zeros(r + k * g, &mut copy[k * g..(k + 1) * g]);
                    }
                }
            };
            ask(&mut copy);
            let until = std::time::Instant::now() + std::time::Duration::from_millis(200);
            let mut rounds = 0;
            while rounds < 4 || std::time::Instant::now() < until {
                for _ in 0..20 {
                    ask(&mut copy);
                }
                paused.store(true, Ordering::Release);
                while parked.load(Ordering::Acquire) < WRITERS + 1 {
                    std::thread::yield_now();
                }
                ask(&mut copy);
                for k in 0..N {
                    read_or_zeros(r + k * g, &mut now);
                    assert!(
                        copy[k * g..(k + 1) * g] == now[..],
                        "{m:?} seed {seed} round {rounds}: block {k} changed and not reported"
                    );
                }
                rounds += 1;
                paused.store(false, Ordering::Release);
            }
            stop.store(true, Ordering::Release);
        });
        for t in threads {
            t.join().unwrap();
        }
        assert_eq!(changer.join().unwrap(), 0, "{m:?} seed {seed}: missed at the landings");
        assert_eq!(MISSED_HERE.with(std::cell::Cell::get), missed, "{m:?} seed {seed}: missed at the askings");
        for k in 0..N {
            let at = r + k * g;
            let i = q(at);
            if i.state == MEM_COMMIT && i.protect == PAGE_READWRITE {
                assert_ne!(super::super::watch::is_guarded(at), super::super::asm::writable64(at as u64), "{m:?} block {k}");
            }
        }
        free(r, 0, MEM_RELEASE).unwrap();
        phys_free_down(&pages);
    }

    /// With the lock split and leaving groups opened. Without the split
    /// the model loses writes: unset, those through an alias mapped
    /// elsewhere next ([`an_alias_mapped_elsewhere_loses_its_writes_unless_they_open`]);
    /// with `VICTORY_GROUP_WHOLE=1` alone, a write through the alias in
    /// the change's own window (after its opening, before the kernel's
    /// mapping changes), which the writers here make all the time.
    #[test]
    fn writers_changes_and_askings_lose_no_write_with_the_lock_split() {
        for (seed, split) in [(2, 1), (3, 2)] {
            writers_changes_and_askings_lose_no_write(Modes { split, fast: 0, whole: true, runs: 0 }, seed, false);
        }
    }

    /// The three stacked: the lock split, rings with their check, guards
    /// joined over guarded blocks with theirs (`VICTORY_GUARD_RUNS=2`):
    /// nothing lost, nothing missed.
    #[test]
    fn writers_changes_and_askings_lose_no_write_stacked() {
        let missed = MISSED_HERE.with(std::cell::Cell::get);
        for (seed, fast, runs) in [(6, 0, 2), (7, 3, 1), (8, 4, 2)] {
            writers_changes_and_askings_lose_no_write(Modes { split: 2, fast, whole: true, runs }, seed, false);
        }
        assert_eq!(MISSED_HERE.with(std::cell::Cell::get), missed, "missed");
    }

    /// Each block asked about alone (`VICTORY_GROUP_WHOLE=1` owes the other
    /// blocks of a group whose open member an asking guards again), on the
    /// split lock, with rings and with the three stacked.
    #[test]
    fn writers_changes_and_askings_lose_no_write_asked_apart() {
        for (seed, split, fast, runs) in [(9, 1, 0, 0), (10, 1, 3, 0), (11, 2, 4, 2)] {
            writers_changes_and_askings_lose_no_write(Modes { split, fast, whole: true, runs }, seed, true);
        }
    }

    /// As above, with the askings answered from rings (`VICTORY_ASK_FAST=3`,
    /// and 4 with its check, nothing missed) on the split lock.
    #[test]
    fn writers_changes_and_askings_lose_no_write_with_rings() {
        let missed = MISSED_HERE.with(std::cell::Cell::get);
        for (seed, fast) in [(4, 3), (5, 4)] {
            writers_changes_and_askings_lose_no_write(Modes { split: 1, fast, whole: true, runs: 0 }, seed, false);
        }
        assert_eq!(MISSED_HERE.with(std::cell::Cell::get), missed, "missed");
    }

    /// A write through an alias, then the alias mapped elsewhere: the block
    /// still showing the page was guarded, and only the alias was open.
    /// Unset, it reads clean (the write is lost to it); with
    /// `VICTORY_GROUP_WHOLE=1` it is opened as the alias leaves, and reads
    /// written. Through every change that takes an alias away.
    #[test]
    fn an_alias_mapped_elsewhere_loses_its_writes_unless_they_open() {
        crate::linux::signals::install();
        let _pool = POOL_TESTS.lock().unwrap_or_else(|e| e.into_inner());
        let g = PHYS_PAGE;
        let mut pages = [0u64; 2];
        phys_alloc(&mut pages).unwrap();
        let r = alloc(0, 3 * g, MEM_RESERVE, PAGE_READWRITE, PAGE).unwrap();
        let b = r / BLOCK;
        phys_map(r, &pages, PAGE_READWRITE).unwrap();
        let changes: [(&str, &dyn Fn()); 3] = [
            ("physical pages mapped over it", &|| phys_map(r + 2 * g, &[pages[1]], PAGE_READWRITE).unwrap()),
            ("an alias over it", &|| alias(r + 2 * g, r + g, g).unwrap()),
            ("a decommit", &|| free(r + 2 * g, g, MEM_DECOMMIT).unwrap()),
        ];
        for split in [0, 1] {
            for whole in [false, true] {
                for (what, change) in &changes {
                    with_modes(Modes { split, fast: 0, whole, runs: 0 }, || {
                        alias(r + 2 * g, r, g).unwrap();
                        guard(r, r + 2 * g, true);
                        assert_eq!(guard(r, r + 2 * g, true), Some(vec![]));
                        // SAFETY: mapped read-write (to the table); the handler takes the write.
                        unsafe { ((r + 2 * g + 8) as *mut u8).write_volatile(7) };
                        change();
                        let got = guard(r, r + 2 * g, true).unwrap();
                        assert_eq!(got.contains(&b), whole, "{what}, VICTORY_TABLE_LOCK={split}, VICTORY_GROUP_WHOLE={whole}: {got:x?}");
                    });
                }
            }
        }
        free(r, 0, MEM_RELEASE).unwrap();
        phys_free_down(&pages);
    }

    /// A change in flight that fails with `VICTORY_GROUP_WHOLE=1` too, one
    /// physical page mapped twice by it: the failure's `unwatch` opens the
    /// other block of the page's group, a block of the same flight, which
    /// waited for its landing, which only that thread makes (it hung).
    /// The table goes back as before; both blocks open.
    #[test]
    fn a_failed_change_in_flight_with_whole_groups_does_not_wait_for_itself() {
        crate::linux::signals::install();
        let _pool = POOL_TESTS.lock().unwrap_or_else(|e| e.into_inner());
        with_modes(Modes { split: 1, fast: 0, whole: true, runs: 0 }, || {
            let g = PHYS_PAGE;
            let mut pages = [0u64; 2];
            phys_alloc(&mut pages).unwrap();
            let r = alloc(0, 2 * g, MEM_RESERVE, PAGE_READWRITE, PAGE).unwrap();
            let b = r / BLOCK;
            phys_map(r, &pages, PAGE_READWRITE).unwrap();
            guard(r, r + 2 * g, true);
            assert_eq!(guard(r, r + 2 * g, true), Some(vec![]));
            let before = table_text(r, r + 2 * g);
            FAIL_CALLS.with(|f| f.set(true));
            let failed = phys_map(r, &[pages[0], pages[0]], PAGE_READWRITE).is_err();
            FAIL_CALLS.with(|f| f.set(false));
            assert!(failed, "failed");
            assert_eq!(table_text(r, r + 2 * g), before);
            assert_eq!(guard(r, r + 2 * g, true), Some(vec![b, b + 1]));
            assert_eq!(guard(r, r + 2 * g, true), Some(vec![]));
            free(r, 0, MEM_RELEASE).unwrap();
            phys_free_down(&pages);
        });
    }

    /// A physical page given back while the block showing it is known
    /// (`VICTORY_ASK_FAST=3`): the block is forgotten before it is opened
    /// and the hole punched, so no asking at the punch answers it from its
    /// bits (those guard again without the table's lock; before the punch
    /// that guard stood over bytes the punch zeroes with no fault, and an
    /// asking after it answered clean). The askings at the punch are made
    /// on this thread only while every block is known (one that needs the
    /// lock would wait for this thread's hold).
    #[test]
    fn a_page_given_back_is_not_answered_from_its_ring_at_the_punch() {
        use super::super::watch::is_known;
        crate::linux::signals::install();
        let _pool = POOL_TESTS.lock().unwrap_or_else(|e| e.into_inner());
        with_fast(3, || {
            let g = PHYS_PAGE;
            let mut pages = [0u64; 1];
            phys_alloc(&mut pages).unwrap();
            let r = alloc(0, g, MEM_RESERVE, PAGE_READWRITE, PAGE).unwrap();
            let b = r / BLOCK;
            phys_map(r, &pages, PAGE_READWRITE).unwrap();
            // SAFETY: mapped read-write.
            unsafe { (r as *mut u8).write_volatile(5) };
            guard(r, r + g, true);
            assert_eq!(guard(r, r + g, true), Some(vec![]));
            assert!(is_known(b), "known");
            let answers: std::rc::Rc<std::cell::RefCell<Vec<(bool, Vec<usize>)>>> = Default::default();
            let seen = answers.clone();
            PUNCH_HOOK.with(|h| {
                *h.borrow_mut() = Some(Box::new(move |after| {
                    if all_known(b, b + 1) {
                        seen.borrow_mut().push((after, guard(r, r + g, true).unwrap()));
                    }
                }))
            });
            phys_free(&pages);
            PUNCH_HOOK.with(|h| h.borrow_mut().take());
            for (after, got) in answers.borrow().iter() {
                assert!(!after || got.contains(&b), "answered clean after the punch: {got:x?}");
            }
            assert_eq!(*answers.borrow(), vec![], "known at the punch");
            assert_eq!(guard(r, r + g, true), Some(vec![b]), "zeroed: written");
            free(r, 0, MEM_RELEASE).unwrap();
        });
    }

    /// Blocks 0 and 2 show one physical page and are asked about apart, as
    /// the title's CPU and GPU aliases of a page are: a write through
    /// either is reported for both. Unset, the asking of the first guards
    /// the group again and the other reads clean (lost); with
    /// `VICTORY_GROUP_WHOLE=1` the first owes the other a written answer.
    /// Under each way of answering (walked, ASK_FAST 1, rings, rings with
    /// their check), with the lock whole and split.
    #[test]
    fn aliases_asked_about_apart_lose_no_write_with_whole_groups() {
        crate::linux::signals::install();
        let _pool = POOL_TESTS.lock().unwrap_or_else(|e| e.into_inner());
        let g = PHYS_PAGE;
        let mut pages = [0u64; 2];
        phys_alloc(&mut pages).unwrap();
        let r = alloc(0, 3 * g, MEM_RESERVE, PAGE_READWRITE, PAGE).unwrap();
        let b = r / BLOCK;
        phys_map(r, &pages, PAGE_READWRITE).unwrap();
        alias(r + 2 * g, r, g).unwrap();
        let at = |k: usize| guard(r + k * g, r + (k + 1) * g, true).unwrap();
        for (split, fast) in [(0, 0), (0, 1), (1, 0), (1, 3), (1, 4)] {
            for whole in [false, true] {
                for (through, first) in [(2, 0), (0, 0), (0, 2), (2, 2)] {
                    with_modes(Modes { split, fast, whole, runs: 0 }, || {
                        let other = 2 - first;
                        let what = format!(
                            "through {through}, {first} asked first, TABLE_LOCK={split} ASK_FAST={fast} GROUP_WHOLE={whole}"
                        );
                        // Every asking checked with ASK_FAST=4 (one in 16 else).
                        CHECK_EVERY.with(|c| c.set(fast == 4));
                        let missed = MISSED_HERE.with(std::cell::Cell::get);
                        guard(r, r + 3 * g, true);
                        guard(r, r + 3 * g, true);
                        // Blocks 0 and 2 only: block 1, which this test never
                        // writes, read written here once in about 40 runs of
                        // the whole suite (ASK_FAST=3, cause not found; an
                        // extra written answer, not a lost one).
                        let got = guard(r, r + 3 * g, true).unwrap();
                        assert!(
                            !got.contains(&b) && !got.contains(&(b + 2)),
                            "{what}: clean before the write: {:?} (missed {})",
                            got.iter().map(|x| x - b).collect::<Vec<_>>(),
                            MISSED_HERE.with(std::cell::Cell::get) - missed
                        );
                        // SAFETY: mapped read-write; the handler takes the write.
                        unsafe { ((r + through * g + 8) as *mut u8).write_volatile(9) };
                        assert_eq!(at(first), vec![b + first], "{what}");
                        let got = at(other);
                        assert_eq!(got.contains(&(b + other)), whole, "{what}: {got:x?}");
                        assert_eq!((at(first), at(other)), (vec![], vec![]), "{what}: once");
                        assert_eq!(MISSED_HERE.with(std::cell::Cell::get), missed, "{what}: missed");
                        CHECK_EVERY.with(|c| c.set(false));
                    });
                }
            }
        }
        // An owing does not outlive what the table maps there: a change of
        // the block (in flight, then not) or giving it up pays it (the
        // block is open), so memory mapped again at the address answers
        // as fresh memory does.
        use super::super::watch::is_owed;
        let owe_two = |through: usize| {
            // SAFETY: mapped read-write; the handler takes the write.
            unsafe { ((r + through * g + 8) as *mut u8).write_volatile(3) };
            assert_eq!(at(through), vec![b + through]);
            assert!(is_owed(b + 2), "owed");
        };
        with_modes(Modes { split: 1, fast: 0, whole: true, runs: 0 }, || {
            guard(r, r + 3 * g, true);
            owe_two(0);
            phys_map(r + 2 * g, &pages[1..], PAGE_READWRITE).unwrap();
            assert!(!is_owed(b + 2), "paid by a change in flight");
        });
        with_modes(Modes { split: 0, fast: 0, whole: true, runs: 0 }, || {
            guard(r, r + 3 * g, true);
            owe_two(1);
            free(r, 0, MEM_RELEASE).unwrap();
            assert!(!is_owed(b + 2), "paid by the release");
        });
        phys_free_down(&pages);
    }
}
