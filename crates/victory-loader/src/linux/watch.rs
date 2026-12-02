//! Write watching for the GPU side's copies of title memory (Linux has no
//! `GetWriteWatch`). A 64 KiB block a copy took is made read-only and
//! noted guarded; the first write to it, from title code or ours, is taken
//! in the fault handler before anything else sees it ([`take_write`]): the
//! block is writable again and no longer guarded, which is what "written"
//! means. [`super::vm::guard`] asks and guards again, and keeps the guard
//! out of what `VirtualQuery` and `VirtualProtect` see.
//!
//! The kernel does not fault into the handler: a system call writing a
//! guarded block fails (`read(2)` returns `EFAULT`), so whoever lets the
//! kernel write title memory opens it first ([`open`]).
//!
//! What the handler touches is lock-free and allocates nothing: one bit per
//! block of the address space, in a reservation whose pages cost memory
//! once a block near them is guarded.
//!
//! A block with nothing to read (reserved, a placeholder, or not mapped at
//! all) cannot be guarded; it is reported written once and then noted
//! absent ([`absent`]): it reads as zeros, which the copies hold already,
//! until something opens it ([`open`]: every commit, mapping, protection
//! change and release in the region table, and every kernel write).
//!
//! With `VICTORY_ASK_FAST` ([`fast`]) a block the region table's walk found
//! watchable alone (private read-write memory, or a view whose section
//! page no other block shows) is noted known ([`know`]): until a change of
//! the table touches it ([`open_table`]), an asking answers it from its
//! bits without the table's lock (guarded: not written; open: written,
//! guarded again under the lock).

use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU64, Ordering};

use super::vm::HIGHEST;

pub const BLOCK: usize = 0x1_0000;
const WORDS: usize = (HIGHEST + 1) / BLOCK / 64;

static BITS: AtomicPtr<AtomicU64> = AtomicPtr::new(std::ptr::null_mut());
/// Blocks noted absent, one bit each as [`BITS`].
static ABSENT: AtomicPtr<AtomicU64> = AtomicPtr::new(std::ptr::null_mut());
/// Writes taken by the handler, for the diagnostics line.
static FAULTS: AtomicU64 = AtomicU64::new(0);
/// Blocks a guard did not report written because they were absent, for
/// the diagnostics line.
static SKIPPED: AtomicU64 = AtomicU64::new(0);

fn bits() -> Option<&'static [AtomicU64]> {
    loaded(&BITS)
}

fn loaded(slot: &AtomicPtr<AtomicU64>) -> Option<&'static [AtomicU64]> {
    let p = slot.load(Ordering::Acquire);
    // SAFETY: once set, a mapping of WORDS words that is never unmapped.
    (!p.is_null()).then(|| unsafe { std::slice::from_raw_parts(p, WORDS) })
}

/// The bits, reserved on first use (never from the handler).
fn made() -> &'static [AtomicU64] {
    made_in(&BITS)
}

fn made_in(slot: &AtomicPtr<AtomicU64>) -> &'static [AtomicU64] {
    if let Some(b) = loaded(slot) {
        return b;
    }
    // SAFETY: a fresh anonymous mapping; zero pages are read until written.
    let p = unsafe {
        libc::mmap(
            std::ptr::null_mut(),
            WORDS * 8,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE,
            -1,
            0,
        )
    };
    assert!(p != libc::MAP_FAILED, "no room for the write-watch bits");
    if slot
        .compare_exchange(std::ptr::null_mut(), p.cast(), Ordering::AcqRel, Ordering::Acquire)
        .is_err()
    {
        // SAFETY: ours, never published.
        unsafe { libc::munmap(p, WORDS * 8) };
    }
    loaded(slot).expect("set")
}

/// `VICTORY_ASK_FAST`: 0 (unset) askings walk the region table as before;
/// 1 they answer known blocks from their bits ([`know`]); 2 as 1, and one
/// asking in 16 that did checks under the table's lock that every block
/// it answered clean is still of the kind its bits say.
pub fn fast() -> u8 {
    #[cfg(test)]
    if let Some(v) = FAST_HERE.with(|f| f.get()) {
        return v;
    }
    static ON: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *ON.get_or_init(|| match std::env::var("VICTORY_ASK_FAST").as_deref() {
        Ok("1") => 1,
        Ok("2") => 2,
        Ok("3") => 3,
        Ok("4") => 4,
        _ => 0,
    })
}

/// `VICTORY_ASK_FAST=3` ([`fast`] 3, or 4 with the check): the kinds the
/// table's walk notes go further ([`know_walked`]): a view block is known
/// with every block showing its section page (a ring of up to
/// [`RING_MOST`], [`ring_next`]), a reserved block as empty, a committed
/// block that cannot be guarded as written; and an asking whose blocks
/// are all known is answered, and its open blocks guarded again, under
/// [`exclusive`] alone (`vm::guard_known`), without the table's lock.
pub(crate) fn rings() -> bool {
    fast() >= 3
}

/// The most blocks a known ring holds; a bigger group is walked.
pub(crate) const RING_MOST: usize = 8;

/// Of known blocks, the reserved ones ([`know_walked`]): nothing to read.
static KNOWN_EMPTY: AtomicPtr<AtomicU64> = AtomicPtr::new(std::ptr::null_mut());
/// Of known blocks, those written at every asking (committed, not
/// read-write: they cannot be guarded).
static KNOWN_WRITTEN: AtomicPtr<AtomicU64> = AtomicPtr::new(std::ptr::null_mut());

/// Per block, the next block of its ring (a known view block's, the
/// blocks showing its section page, in address order, the last pointing
/// back at the first): 2^15 leaves of 2^16 entries, made by the walk.
const LEAF: usize = 1 << 16;
static RING: [AtomicPtr<std::sync::atomic::AtomicU32>; WORDS * 64 / LEAF] =
    [const { AtomicPtr::new(std::ptr::null_mut()) }; WORDS * 64 / LEAF];

fn ring_leaf(block: usize, make: bool) -> Option<&'static [std::sync::atomic::AtomicU32]> {
    let slot = RING.get(block / LEAF)?;
    let mut p = slot.load(Ordering::Acquire);
    if p.is_null() && make {
        // SAFETY: a fresh anonymous mapping; zero pages are read until written.
        let m = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                LEAF * 4,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE,
                -1,
                0,
            )
        };
        assert!(m != libc::MAP_FAILED, "no room for the write-watch rings");
        match slot.compare_exchange(std::ptr::null_mut(), m.cast(), Ordering::AcqRel, Ordering::Acquire) {
            Ok(_) => p = m.cast(),
            Err(other) => {
                // SAFETY: ours, never published.
                unsafe { libc::munmap(m, LEAF * 4) };
                p = other;
            }
        }
    }
    // SAFETY: once set, a mapping of LEAF entries that is never unmapped.
    (!p.is_null()).then(|| unsafe { std::slice::from_raw_parts(p, LEAF) })
}

/// The block after `block` in its ring; `block` itself when it has none.
pub(crate) fn ring_next(block: usize) -> usize {
    ring_leaf(block, false).map_or(block, |l| {
        let next = l[block % LEAF].load(Ordering::Relaxed) as usize;
        if next == 0 { block } else { next }
    })
}

/// What a walk found of blocks, for [`know_walked`].
#[derive(Default, Debug)]
pub(crate) struct Knows {
    /// Private read-write blocks, each the only block showing its bytes.
    pub(crate) private: Vec<usize>,
    /// View blocks with every block showing the same section page, all
    /// watchable (in address order, at most [`RING_MOST`]).
    pub(crate) rings: Vec<Vec<usize>>,
    /// Reserved blocks (nothing to read).
    pub(crate) empty: Vec<usize>,
    /// Committed blocks that cannot be guarded, and whether each is a view.
    pub(crate) written: Vec<(usize, bool)>,
}

impl Knows {
    pub(crate) fn is_empty(&self) -> bool {
        self.private.is_empty() && self.rings.is_empty() && self.empty.is_empty() && self.written.is_empty()
    }
}

/// Notes what a walk found ([`rings`]); with the table's lock held (no
/// change of the table meanwhile) and [`exclusive`] (the askings that
/// read the bits without the table's lock read them under it): a ring's
/// links and every kind go in before the known bits.
pub(crate) fn know_walked(k: &Knows) {
    let set = |slot: &AtomicPtr<AtomicU64>, b: usize, on: bool| {
        let (word, bit) = (b / 64, 1u64 << (b % 64));
        let bits = made_in(slot);
        if on {
            bits[word].fetch_or(bit, Ordering::Relaxed);
        } else if bits[word].load(Ordering::Relaxed) & bit != 0 {
            bits[word].fetch_and(!bit, Ordering::Relaxed);
        }
    };
    let kinds = |b: usize, view: bool, empty: bool, written: bool| {
        set(&KNOWN_VIEW, b, view);
        set(&KNOWN_EMPTY, b, empty);
        set(&KNOWN_WRITTEN, b, written);
    };
    let known = made_in(&KNOWN);
    let on = |b: usize| known[b / 64].fetch_or(1 << (b % 64), Ordering::Release);
    for &b in k.private.iter().filter(|&&b| b / 64 < WORDS) {
        kinds(b, false, false, false);
        on(b);
    }
    for ring in &k.rings {
        if ring.iter().any(|&b| b / 64 >= WORDS) {
            continue;
        }
        for (i, &b) in ring.iter().enumerate() {
            let next = ring[(i + 1) % ring.len()];
            ring_leaf(b, true).expect("in range")[b % LEAF].store(next as u32, Ordering::Relaxed);
            kinds(b, true, false, false);
        }
        for &b in ring {
            on(b);
        }
    }
    for &b in k.empty.iter().filter(|&&b| b / 64 < WORDS) {
        kinds(b, false, true, false);
        on(b);
    }
    for &(b, view) in k.written.iter().filter(|&&(b, _)| b / 64 < WORDS) {
        kinds(b, view, false, true);
        on(b);
    }
}

/// The kind a known block was noted with ([`know_walked`]): with the
/// caller holding [`exclusive`], or the table's lock (no change forgets
/// a block meanwhile).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Kind {
    Private,
    Ring,
    Empty,
    Written { view: bool },
}

pub(crate) fn known_kind(block: usize) -> Option<Kind> {
    if !is_known(block) {
        return None;
    }
    let on = |slot: &AtomicPtr<AtomicU64>| loaded(slot).is_some_and(|b| is_set(b, block));
    let view = on(&KNOWN_VIEW);
    Some(if on(&KNOWN_EMPTY) {
        Kind::Empty
    } else if on(&KNOWN_WRITTEN) {
        Kind::Written { view }
    } else if view {
        Kind::Ring
    } else {
        Kind::Private
    })
}

#[cfg(test)]
thread_local! {
    /// A test's own [`fast`], on its thread.
    pub(crate) static FAST_HERE: std::cell::Cell<Option<u8>> = const { std::cell::Cell::new(None) };
}

/// Blocks known watchable alone since the table's walk noted them, one bit
/// each as [`BITS`] ([`know`]); [`KNOWN_VIEW`]: of those, the views.
/// Mapped by the first [`know`], so never with the switch unset.
static KNOWN: AtomicPtr<AtomicU64> = AtomicPtr::new(std::ptr::null_mut());
static KNOWN_VIEW: AtomicPtr<AtomicU64> = AtomicPtr::new(std::ptr::null_mut());

/// The table's walk found `block` watchable alone: private read-write
/// memory in one run, or (`view`) a view block that lines up with its
/// section page and is the only block showing it. Called with the table's
/// lock held, never from the handler. The kind goes in before the bit.
pub(crate) fn know(block: usize, view: bool) {
    if block / 64 >= WORDS {
        return;
    }
    let (word, bit) = (block / 64, 1u64 << (block % 64));
    let views = made_in(&KNOWN_VIEW);
    if view {
        views[word].fetch_or(bit, Ordering::Relaxed);
    } else if views[word].load(Ordering::Relaxed) & bit != 0 {
        views[word].fetch_and(!bit, Ordering::Relaxed);
    }
    for kind in [&KNOWN_EMPTY, &KNOWN_WRITTEN] {
        if let Some(k) = loaded(kind) {
            k[word].fetch_and(!bit, Ordering::Relaxed);
        }
    }
    made_in(&KNOWN)[word].fetch_or(bit, Ordering::Release);
}

/// The blocks of `[at, at + len)` (every block it touches) are no longer
/// known, nor the other blocks of their rings ([`know_walked`]). Under
/// [`exclusive`]: an asking that reads the bits under it without the
/// table's lock either sees a block known, and no change of the table
/// touched it yet (they forget before they open or map anything), or
/// not known.
fn unknow(at: usize, len: usize) {
    if loaded(&KNOWN).is_some() {
        let _only = exclusive();
        unknow_held(at, len);
    }
}

/// [`unknow`] with [`exclusive`] held by the caller.
pub(crate) fn unknow_held(at: usize, len: usize) {
    let Some(bits) = loaded(&KNOWN) else {
        return;
    };
    let views = loaded(&KNOWN_VIEW);
    let end = at.saturating_add(len).div_ceil(BLOCK).min(WORDS * 64);
    let mut block = at / BLOCK;
    while block < end {
        let (word, lo) = (block / 64, block % 64);
        let hi = (end - word * 64).min(64);
        let mask = if hi - lo == 64 { !0 } else { ((1u64 << (hi - lo)) - 1) << lo };
        let known = bits[word].load(Ordering::Relaxed) & mask;
        if known != 0 {
            // The rings of known views of the range go with them.
            let mut ringed = known & views.map_or(0, |v| v[word].load(Ordering::Relaxed));
            while ringed != 0 {
                let b = word * 64 + ringed.trailing_zeros() as usize;
                ringed &= ringed - 1;
                let mut o = ring_next(b);
                for _ in 0..RING_MOST {
                    if o == b {
                        break;
                    }
                    if o / 64 < WORDS {
                        bits[o / 64].fetch_and(!(1 << (o % 64)), Ordering::Release);
                    }
                    o = ring_next(o);
                }
            }
            bits[word].fetch_and(!mask, Ordering::Release);
        }
        block = word * 64 + hi;
    }
}

/// `block` is no longer known (a check found it of another kind).
pub(crate) fn unknow_block(block: usize) {
    unknow(block * BLOCK, 1);
}

/// Whether `block` is known ([`know`]).
pub(crate) fn is_known(block: usize) -> bool {
    loaded(&KNOWN).is_some_and(|b| block / 64 < WORDS && is_set(b, block))
}

/// The known bits of word `word` (0 while nothing was ever known).
pub(crate) fn known_word(word: usize) -> u64 {
    loaded(&KNOWN).map_or(0, |b| if word < WORDS { b[word].load(Ordering::Acquire) } else { 0 })
}

/// Whether known `block` was noted a view.
pub(crate) fn known_view(block: usize) -> bool {
    loaded(&KNOWN_VIEW).is_some_and(|b| block / 64 < WORDS && is_set(b, block))
}

/// Whether any block was ever known (the switch was used).
#[cfg(test)]
pub(crate) fn known_mapped() -> bool {
    loaded(&KNOWN).is_some()
}

/// For an asking, the blocks `mask` of word `word`: (known, known views,
/// guarded); the caller holds [`exclusive`]. Known is read first: a change
/// of the table opens a block's guard before it forgets the block, and
/// both before the mapping changes, so a block read known and then
/// guarded was unchanged when its guard was read. `None` while no block
/// was ever known.
pub(crate) fn word_bits(word: usize, mask: u64) -> Option<(u64, u64, u64)> {
    let known = loaded(&KNOWN)?;
    if word >= WORDS {
        return None;
    }
    let k = known[word].load(Ordering::Acquire) & mask;
    let v = loaded(&KNOWN_VIEW).map_or(0, |b| b[word].load(Ordering::Relaxed)) & k;
    let g = bits().map_or(0, |b| b[word].load(Ordering::Acquire)) & mask;
    Some((k, v, g))
}

/// The blocks `mask` of word `word` hold something (an asking answered
/// them from their bits): no longer noted absent.
pub(crate) fn not_absent_word(word: usize, mask: u64) {
    if let Some(b) = loaded(&ABSENT)
        && word < WORDS
        && b[word].load(Ordering::Relaxed) & mask != 0
    {
        b[word].fetch_and(!mask, Ordering::AcqRel);
    }
}

/// The words of the bits, for an asking's range checks.
pub(crate) const BIT_WORDS: usize = WORDS;

/// Whether absent blocks are left out of what a guard reports
/// (`VICTORY_GUARD_ABSENT=0` reports them written every time, as before).
pub(crate) fn absent_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_GUARD_ABSENT").is_none_or(|v| v != "0"))
}

/// Whether block number `block` is noted absent: reported written once
/// while it had nothing to read, not opened since.
pub(crate) fn absent(block: usize) -> bool {
    loaded(&ABSENT).is_some_and(|b| block / 64 < WORDS && is_set(b, block))
}

/// Notes `block` absent (a guard found nothing to read there); whether it
/// was noted absent already.
pub(crate) fn note_absent_was(block: usize) -> bool {
    block / 64 < WORDS
        && made_in(&ABSENT)[block / 64].fetch_or(1 << (block % 64), Ordering::AcqRel) >> (block % 64) & 1 != 0
}

/// Notes `block` no longer absent (a guard found something there).
pub(crate) fn not_absent(block: usize) {
    if let Some(b) = loaded(&ABSENT)
        && block / 64 < WORDS
        && is_set(b, block)
    {
        clear(b, block);
    }
}

/// A guard left `blocks` absent blocks out of its answer.
pub(crate) fn skipped(blocks: usize) {
    SKIPPED.fetch_add(blocks as u64, Ordering::Relaxed);
}

/// Absent blocks left out of guards' answers since the last call.
pub fn take_skipped() -> u64 {
    SKIPPED.swap(0, Ordering::Relaxed)
}

/// What `[at, at + len)` shows may differ from the zeros a copy took of
/// it: its absent blocks are reported written again at the next guard.
/// [`open`] does this; the GPU side calls it where shaders wrote a copy
/// over title memory that cannot be read (copy-back leaves such memory
/// alone, and the next refresh must put the zeros back, as it did when
/// such blocks counted written at every guard).
pub fn forget_absent(at: usize, len: usize) {
    let Some(bits) = loaded(&ABSENT) else {
        return;
    };
    let end = at.saturating_add(len).div_ceil(BLOCK).min(WORDS * 64);
    let mut block = at / BLOCK;
    while block < end {
        let (word, lo) = (block / 64, block % 64);
        let hi = (end - word * 64).min(64);
        let mask = if hi - lo == 64 { !0 } else { ((1u64 << (hi - lo)) - 1) << lo };
        if bits[word].load(Ordering::Relaxed) & mask != 0 {
            bits[word].fetch_and(!mask, Ordering::AcqRel);
        }
        block = word * 64 + hi;
    }
}

/// Whether block number `block` is guarded.
pub(crate) fn guarded(block: usize) -> bool {
    bits().is_some_and(|b| block / 64 < WORDS && b[block / 64].load(Ordering::Acquire) >> (block % 64) & 1 != 0)
}

/// Notes `block` guarded; the caller then makes it read-only.
pub(crate) fn mark(block: usize) {
    made()[block / 64].fetch_or(1 << (block % 64), Ordering::AcqRel);
}

/// Notes `block` not guarded, when making it read-only failed.
pub(crate) fn forget(block: usize) {
    clear(made(), block);
}

fn clear(bits: &[AtomicU64], block: usize) -> bool {
    bits[block / 64].fetch_and(!(1 << (block % 64)), Ordering::AcqRel) >> (block % 64) & 1 != 0
}

fn writable(block: usize) -> bool {
    // SAFETY: a guarded block is committed read-write memory of the region
    // table; only its protection changes back.
    unsafe {
        libc::mprotect((block * BLOCK) as *mut _, BLOCK, libc::PROT_READ | libc::PROT_WRITE) == 0
    }
}

/// Opens guarded `block`: writable, and no longer guarded (written). The
/// protection goes back before the bit, so a thread that faulted on the
/// block meanwhile and finds the bit clear finds the block writable too.
/// False if it was not guarded, or if the protection could not go back (the
/// kernel out of mappings): then it stays guarded, never read-only with its
/// bit clear, which no one would open again.
///
/// Exclusive with a guard's marking and protecting ([`exclusive`]):
/// otherwise a guard that marked the block could make it read-only between
/// this protection change and this bit, which leaves it read-only with its
/// bit clear (a thread whose fault on the block's previous guard was taken
/// late, or a [`open`] for the kernel, opening the guard just set).
fn open_block(bits: &[AtomicU64], block: usize, how: Event) -> bool {
    let _only = exclusive();
    open_held(bits, block, how)
}

/// [`open_block`] with [`exclusive`] held by the caller.
fn open_held(bits: &[AtomicU64], block: usize, how: Event) -> bool {
    if !is_set(bits, block) || !writable(block) {
        return false;
    }
    clear(bits, block);
    note(how, block, 1);
    true
}

static EXCLUSIVE: AtomicBool = AtomicBool::new(false);

/// Held while blocks change between guarded and open (a spin lock: the
/// fault handler takes it, and no holder faults or waits).
pub(crate) struct Exclusive(());

pub(crate) fn exclusive() -> Exclusive {
    while EXCLUSIVE
        .compare_exchange_weak(false, true, Ordering::Acquire, Ordering::Relaxed)
        .is_err()
    {
        std::hint::spin_loop();
    }
    Exclusive(())
}

impl Drop for Exclusive {
    fn drop(&mut self) {
        EXCLUSIVE.store(false, Ordering::Release);
    }
}

/// What changed a block's guard, for the crash report's history.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Event {
    /// A copy guarded the blocks (bits set, read-only).
    Guarded = 1,
    /// A write fault opened it.
    Faulted = 2,
    /// Opened for the kernel or a remapping ([`open`]).
    Opened = 3,
    /// Guarding failed and the block stays open.
    Forgotten = 4,
}

/// The last guard changes: (sequence, first block | event << 56, blocks).
const HISTORY: usize = 256;
#[allow(clippy::declare_interior_mutable_const)]
const EMPTY: [AtomicU64; 3] = [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)];
static LOG: [[AtomicU64; 3]; HISTORY] = [EMPTY; HISTORY];
static NEXT: AtomicU64 = AtomicU64::new(0);

/// Notes a change of `blocks` blocks from `first` (async-signal-safe).
pub(crate) fn note(event: Event, first: usize, blocks: usize) {
    let n = NEXT.fetch_add(1, Ordering::Relaxed) + 1;
    let slot = &LOG[n as usize % HISTORY];
    slot[1].store(first as u64 | (event as u64) << 56, Ordering::Relaxed);
    slot[2].store(blocks as u64, Ordering::Relaxed);
    slot[0].store(n, Ordering::Release);
}

/// The noted changes that covered `address`'s block, newest first: what
/// the crash report prints.
pub fn history(address: usize) -> Vec<String> {
    let block = (address / BLOCK) as u64;
    let mut seen: Vec<(u64, Event, u64, u64)> = LOG
        .iter()
        .filter_map(|slot| {
            let n = slot[0].load(Ordering::Acquire);
            let (word, blocks) = (
                slot[1].load(Ordering::Relaxed),
                slot[2].load(Ordering::Relaxed),
            );
            let first = word & ((1 << 56) - 1);
            let event = match word >> 56 {
                1 => Event::Guarded,
                2 => Event::Faulted,
                3 => Event::Opened,
                4 => Event::Forgotten,
                _ => return None,
            };
            (n != 0 && first <= block && block < first + blocks)
                .then_some((n, event, first, blocks))
        })
        .collect();
    seen.sort_unstable_by_key(|e| std::cmp::Reverse(e.0));
    let newest = NEXT.load(Ordering::Relaxed);
    seen.iter()
        .map(|&(n, event, first, blocks)| {
            format!(
                "{event:?} {:#x}..{:#x}, {} changes ago",
                first as usize * BLOCK,
                (first + blocks) as usize * BLOCK,
                newest - n
            )
        })
        .collect()
}

fn is_set(bits: &[AtomicU64], block: usize) -> bool {
    bits[block / 64].load(Ordering::Acquire) >> (block % 64) & 1 != 0
}

/// Before a change of the region table over `[at, at + len)` (with its
/// lock held, before the mapping or protection changes): [`open`], then,
/// with [`fast`], its blocks are no longer known. The handler's openings
/// and [`open`] for kernel writes keep them known: those are writes, the
/// kind of memory is the same.
///
/// With `VICTORY_TABLE_HOLD=1` (`vm::hold_short`) or `VICTORY_TABLE_LOCK`
/// (`vm::split_on`) each run of guarded blocks gets its write access back
/// with one `mprotect` ([`open_runs`]): the same blocks open, the table's
/// lock held for less.
pub(crate) fn open_table(at: usize, len: usize) {
    let started = cfg!(feature = "diagnostics").then(std::time::Instant::now);
    // Forgotten first (nothing is known unless the switch was used).
    unknow(at, len);
    let by_runs = super::vm::hold_short() || super::vm::split_on() != 0;
    let (opened, calls) = if by_runs { open_runs(at, len) } else { open_each(at, len) };
    paid_open(at, len);
    TABLE_OPENS[0].fetch_add(1, Ordering::Relaxed);
    TABLE_OPENS[1].fetch_add(opened as u64, Ordering::Relaxed);
    TABLE_OPENS[2].fetch_add(calls as u64, Ordering::Relaxed);
    if let Some(started) = started {
        TABLE_OPENS[3].fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
    }
}

/// [`open_table`]'s openings since the last [`take_table_opens`]: calls,
/// blocks opened, `mprotect` calls for them, microseconds (diagnostics
/// builds; the counts in every build). All with the table's lock held.
static TABLE_OPENS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

pub fn take_table_opens() -> [u64; 4] {
    std::array::from_fn(|i| TABLE_OPENS[i].swap(0, Ordering::Relaxed))
}

/// [`open`] by runs: the guarded blocks of each bit word in the range,
/// under [`exclusive`], one `mprotect` a run of them, then their bits
/// cleared (the protection goes back before the bit, as in
/// [`open_block`]); a run whose `mprotect` fails is opened block by block
/// as [`open_block`] does. (Blocks opened, `mprotect` calls.)
fn open_runs(at: usize, len: usize) -> (usize, usize) {
    forget_absent(at, len);
    let Some(bits) = bits() else {
        return (0, 0);
    };
    let end = (at.saturating_add(len)).div_ceil(BLOCK).min(WORDS * 64);
    let (mut opened, mut calls) = (0, 0);
    let mut block = at / BLOCK;
    while block < end {
        let (word, lo) = (block / 64, block % 64);
        let hi = (end - word * 64).min(64);
        let mask = if hi - lo == 64 { !0 } else { ((1u64 << (hi - lo)) - 1) << lo };
        block = word * 64 + hi;
        if bits[word].load(Ordering::Relaxed) & mask == 0 {
            continue;
        }
        let _only = exclusive();
        let mut set = bits[word].load(Ordering::Acquire) & mask;
        while set != 0 {
            let first = set.trailing_zeros() as usize;
            let n = (set >> first).trailing_ones() as usize;
            let run = if n == 64 { !0 } else { ((1u64 << n) - 1) << first };
            set &= !run;
            let b0 = word * 64 + first;
            calls += 1;
            // SAFETY: guarded blocks are committed read-write memory of the
            // region table made read-only by a guard; only that goes back.
            let ok = unsafe {
                libc::mprotect((b0 * BLOCK) as *mut _, n * BLOCK, libc::PROT_READ | libc::PROT_WRITE) == 0
            };
            if ok {
                bits[word].fetch_and(!run, Ordering::AcqRel);
                note(Event::Opened, b0, n);
                opened += n;
            } else {
                for b in b0..b0 + n {
                    calls += 1;
                    opened += usize::from(open_held(bits, b, Event::Opened));
                }
            }
        }
    }
    (opened, calls)
}

/// Before the kernel (or anything that does not fault into our handler)
/// writes `[at, at + len)`: opens the guarded blocks there. Its absent
/// blocks count written again ([`forget_absent`]): the region table opens
/// what it commits, maps, protects or gives up. A block a change of the
/// table is mapping with its lock let go ([`fly_begin`]) is waited for.
pub fn open(at: usize, len: usize) {
    if let Some(flying) = loaded(&FLYING) {
        let end = at.saturating_add(len).div_ceil(BLOCK).min(WORDS * 64);
        for block in at / BLOCK..end {
            if is_set(flying, block) {
                wait_landing(flying, block);
            }
        }
    }
    open_each(at, len);
}

/// Blocks wholly inside a change of the region table whose kernel calls
/// run with the table's lock let go (`VICTORY_TABLE_LOCK`, `vm::Flight`),
/// one bit each as [`BITS`]: a write to one (the handler, [`open`]) waits
/// for the landing, then goes to whatever the change mapped. Mapped by the
/// first [`fly_begin`], so never with the switch unset.
static FLYING: AtomicPtr<AtomicU64> = AtomicPtr::new(std::ptr::null_mut());
/// Flying blocks that were guarded when they took off: no longer guarded
/// (their bits cleared), still read-only (the old mapping, until the
/// kernel's calls replace it), so a write through them waits.
static HELD: AtomicPtr<AtomicU64> = AtomicPtr::new(std::ptr::null_mut());

/// `VICTORY_GROUP_WHOLE=1` (`vm::group_whole`): blocks owed a written
/// answer, one bit each as [`BITS`]. An asking that finds a member of a
/// group (blocks showing one section page) open and guards it again owes
/// the group's other blocks: their bytes changed with the open member's,
/// and with every guard of the group set again the next asking of one of
/// them would find nothing open. Set before that guard, under
/// [`exclusive`] ([`owe_held`]); taken, under it too, by every asking of
/// the block, which reports it written ([`take_owed`]). Mapped by the
/// first [`owe_held`], so never with the switch unset.
static OWED: AtomicPtr<AtomicU64> = AtomicPtr::new(std::ptr::null_mut());

/// Blocks `blocks` are owed a written answer ([`OWED`]); [`exclusive`]
/// held by the caller, before it guards the open blocks of their groups.
pub(crate) fn owe_held(blocks: &[usize]) {
    if blocks.is_empty() {
        return;
    }
    let owed = made_in(&OWED);
    for &b in blocks {
        if b / 64 < WORDS {
            owed[b / 64].fetch_or(1 << (b % 64), Ordering::AcqRel);
        }
    }
}

/// The blocks of `[first, last)` owed a written answer ([`OWED`]), pushed
/// onto `into` and no longer owed. Under [`exclusive`], taken here: an
/// owing set after it was set with a guard after this asking's walk,
/// which then saw the open member (or the block was not this asking's to
/// answer yet). How many were taken.
pub(crate) fn take_owed(first: usize, last: usize, into: &mut Vec<usize>) -> usize {
    let Some(owed) = loaded(&OWED) else {
        return 0;
    };
    let last = last.min(WORDS * 64);
    let _only = exclusive();
    let mut taken = 0;
    let mut block = first;
    while block < last {
        let (word, lo) = (block / 64, block % 64);
        let hi = (last - word * 64).min(64);
        let mask = if hi - lo == 64 { !0 } else { ((1u64 << (hi - lo)) - 1) << lo };
        let mut got = owed[word].fetch_and(!mask, Ordering::AcqRel) & mask;
        while got != 0 {
            into.push(word * 64 + got.trailing_zeros() as usize);
            got &= got - 1;
            taken += 1;
        }
        block = word * 64 + hi;
    }
    taken
}

/// Whether `block` is owed a written answer ([`OWED`]).
#[cfg(test)]
pub(crate) fn is_owed(block: usize) -> bool {
    loaded(&OWED).is_some_and(|o| block / 64 < WORDS && is_set(o, block))
}

/// After [`open_table`] over `[at, at + len)`: its blocks open now are
/// owed nothing ([`OWED`]): open, the next asking of each reports it
/// written anyway, and the bit would outlive what the table maps there
/// (memory given up and mapped again at the same address would answer
/// written once for nothing). One that stayed guarded (its protection
/// could not go back) stays owed.
fn paid_open(at: usize, len: usize) {
    let Some(owed) = loaded(&OWED) else {
        return;
    };
    let bits = bits();
    let end = at.saturating_add(len).div_ceil(BLOCK).min(WORDS * 64);
    let _only = exclusive();
    let mut block = at / BLOCK;
    while block < end {
        let (word, lo) = (block / 64, block % 64);
        let hi = (end - word * 64).min(64);
        let mask = if hi - lo == 64 { !0 } else { ((1u64 << (hi - lo)) - 1) << lo };
        let guarded = bits.map_or(0, |g| g[word].load(Ordering::Acquire));
        if owed[word].load(Ordering::Relaxed) & mask & !guarded != 0 {
            owed[word].fetch_and(!(mask & !guarded), Ordering::AcqRel);
        }
        block = word * 64 + hi;
    }
}

/// The blocks wholly inside `[lo, hi)`.
fn inside(lo: usize, hi: usize) -> std::ops::Range<usize> {
    lo.div_ceil(BLOCK)..(hi / BLOCK).min(WORDS * 64)
}

/// A change of the table starts mapping `[lo, hi)` with its lock let go:
/// its whole blocks fly; a guarded one is no longer guarded but stays
/// read-only until the kernel's calls replace its mapping, so no write
/// goes through it meanwhile (a write waits for [`fly_end`]); the blocks
/// it only reaches into are opened as [`open_table`] opens, and what is
/// known of the range is forgotten (as `open_table` does). Of `views`
/// (blocks of the range, in order), those open when it took off: written
/// through since they were guarded, or never guarded.
pub(crate) fn fly_begin(lo: usize, hi: usize, views: &[usize]) -> Vec<usize> {
    let whole = inside(lo, hi);
    unknow(lo, hi - lo);
    let open_now = {
        let _only = exclusive();
        let (flying, held, bits) = (made_in(&FLYING), made_in(&HELD), made());
        let open_now = views.iter().copied().filter(|&b| !is_set(bits, b)).collect::<Vec<usize>>();
        if let Some(owed) = loaded(&OWED) {
            // Open from the landing on (or written while in flight).
            for b in whole.clone() {
                clear(owed, b);
            }
        }
        for b in whole.clone() {
            flying[b / 64].fetch_or(1 << (b % 64), Ordering::AcqRel);
            if clear(bits, b) {
                held[b / 64].fetch_or(1 << (b % 64), Ordering::AcqRel);
                note(Event::Opened, b, 1);
            }
        }
        open_now
    };
    // The blocks it reaches into partly: opened (part of them keeps its
    // mapping and must be writable again).
    let first = (!lo.is_multiple_of(BLOCK)).then_some(lo / BLOCK);
    let last = (!hi.is_multiple_of(BLOCK)).then_some(hi / BLOCK).filter(|&b| Some(b) != first);
    for b in first.into_iter().chain(last) {
        open_table(b * BLOCK, BLOCK);
    }
    forget_absent(lo, hi - lo);
    TABLE_OPENS[0].fetch_add(1, Ordering::Relaxed);
    open_now
}

/// The change of [`fly_begin`] landed: its kernel calls replaced the
/// mapping of `[lo, hi)` (with `failed_from`, only below it: above it the
/// old mapping stands, and a block held read-only there is made writable
/// again, open). Then the writes waiting go on.
pub(crate) fn fly_end(lo: usize, hi: usize, failed_from: Option<usize>) {
    let (Some(flying), Some(held)) = (loaded(&FLYING), loaded(&HELD)) else {
        return;
    };
    let _only = exclusive();
    for b in inside(lo, hi) {
        let b_hi = (b + 1) * BLOCK;
        if is_set(held, b) {
            let old_from = failed_from.map_or(b_hi, |f| f.max(b * BLOCK));
            if old_from < b_hi {
                // SAFETY: the part of a block the change left as it was:
                // committed read-write memory of the table, read-only for
                // the guard it had.
                unsafe { libc::mprotect(old_from as *mut _, b_hi - old_from, libc::PROT_READ | libc::PROT_WRITE) };
            }
            clear(held, b);
        }
        clear(flying, b);
    }
}

/// Whether block `block` flies ([`fly_begin`]).
pub(crate) fn flying(block: usize) -> bool {
    loaded(&FLYING).is_some_and(|f| block / 64 < WORDS && is_set(f, block))
}

/// A write to flying `block` (the handler, or [`open`] before the kernel
/// writes) waits for the landing. Async-signal-safe; the change that lands
/// needs nothing this thread holds (no holder of the region table's locks
/// writes title memory).
fn wait_landing(flying: &[AtomicU64], block: usize) {
    while is_set(flying, block) {
        // SAFETY: no arguments; async-signal-safe.
        unsafe { libc::sched_yield() };
    }
}

/// [`open`], block by block: (blocks opened, `mprotect` calls).
fn open_each(at: usize, len: usize) -> (usize, usize) {
    forget_absent(at, len);
    let Some(bits) = bits() else {
        return (0, 0);
    };
    let end = (at.saturating_add(len)).div_ceil(BLOCK).min(WORDS * 64);
    let (mut opened, mut calls) = (0, 0);
    let mut block = at / BLOCK;
    while block < end {
        if block.is_multiple_of(64) && bits[block / 64].load(Ordering::Relaxed) == 0 {
            block += 64; // nothing guarded in this word (releases of big reservations)
            continue;
        }
        // A block whose bit reads clear here makes no protection call in
        // open_block either (counted as one only when it reads set).
        calls += usize::from(is_set(bits, block));
        opened += usize::from(open_block(bits, block, Event::Opened));
        block += 1;
    }
    (opened, calls)
}

/// For the fault handler, a write fault at `address`: true when it was a
/// guarded block (now open) or one another thread opened since (writable
/// now), so the write is retried. Async-signal-safe.
///
/// Another thread may open the block and a copy guard it again between
/// this thread's fault and its look at the bit: the bit then reads clear
/// while the block is read-only again. A guard sets the bit before it
/// protects, so read-only with the bit clear is never ours for long; the
/// look is repeated until the bit or the protection says which it is, and
/// "not ours" is said only from looks taken together under [`exclusive`]
/// (an opening and a guard can both land between two looks taken apart).
pub(crate) fn take_write(address: usize) -> bool {
    let Some(bits) = bits() else {
        return false;
    };
    let block = address / BLOCK;
    if block / 64 >= WORDS {
        return false;
    }
    if let Some(flying) = loaded(&FLYING)
        && is_set(flying, block)
    {
        // A change of the table is mapping it: retried after the landing.
        wait_landing(flying, block);
        FAULTS.fetch_add(1, Ordering::Relaxed);
        return true;
    }
    take(
        || {
            let opened = open_block(bits, block, Event::Faulted);
            between_looks();
            opened
        },
        || is_set(bits, block),
        || {
            let now = super::asm::writable64(address as u64 & !7);
            between_looks();
            now
        },
        || settle(bits, block, address),
    )
}

/// [`take_write`]'s last word, its looks taken together while no block
/// changes between guarded and open: guarded, it is opened (true, or
/// false when the protection cannot go back); open, the write is ours to
/// retry exactly when the address is writable. The probe's own fault is
/// answered before the handler takes any lock (`signals::on_signal`), and
/// no holder of [`exclusive`] writes title memory, so this cannot wait on
/// the thread it interrupted.
fn settle(bits: &[AtomicU64], block: usize, address: usize) -> bool {
    let only = exclusive();
    if let Some(flying) = loaded(&FLYING)
        && is_set(flying, block)
    {
        // It took off since the look before the first ([`fly_begin`]
        // clears a guard bit and keeps the block read-only): retried after
        // the landing.
        drop(only);
        wait_landing(flying, block);
        SETTLED.fetch_add(1, Ordering::Relaxed);
        return true;
    }
    let ours = if is_set(bits, block) {
        let opened = open_held(bits, block, Event::Faulted);
        if opened {
            FAULTS.fetch_add(1, Ordering::Relaxed);
        }
        opened
    } else {
        super::asm::writable64(address as u64 & !7)
    };
    if ours {
        SETTLED.fetch_add(1, Ordering::Relaxed);
    }
    ours
}

/// Write faults the looks taken apart read "read-only and not ours" and
/// [`settle`] found ours (before the fix, each a title exception or our
/// crash): the race's counter.
static SETTLED: AtomicU64 = AtomicU64::new(0);

/// [`SETTLED`] since the last call.
pub fn take_settled() -> u64 {
    SETTLED.swap(0, Ordering::Relaxed)
}

#[cfg(test)]
thread_local! {
    /// Run one at a time by [`take_write`] after its looks at the bit's
    /// opening and at the protection: another thread's change landing
    /// between two looks.
    static BETWEEN_LOOKS: std::cell::RefCell<std::collections::VecDeque<Box<dyn FnOnce()>>> =
        const { std::cell::RefCell::new(std::collections::VecDeque::new()) };
}

#[inline(always)]
fn between_looks() {
    #[cfg(test)]
    if let Some(hook) = BETWEEN_LOOKS.with(|h| h.borrow_mut().pop_front()) {
        hook();
    }
}

/// [`take_write`]'s decision, over its looks (open the block if guarded;
/// is it guarded; is the address writable now; and the last word,
/// [`settle`], when the looks say read-only and not guarded).
fn take(
    mut open: impl FnMut() -> bool,
    mut guarded: impl FnMut() -> bool,
    mut writable: impl FnMut() -> bool,
    settle: impl FnOnce() -> bool,
) -> bool {
    // Each round sees a guard or an opening finish; a block that stays
    // guarded and cannot be opened (no mappings left) ends as a fault.
    for _ in 0..64 {
        if open() {
            FAULTS.fetch_add(1, Ordering::Relaxed);
            return true;
        }
        if writable() {
            return true;
        }
        if !guarded() {
            // Read-only and not guarded, by looks taken apart: a guard
            // after the first and an opening after the second read so
            // too. Said again from looks taken together.
            return settle();
        }
    }
    false
}

/// For a crash report: whether `address`'s block is guarded now.
pub fn is_guarded(address: usize) -> bool {
    guarded(address / BLOCK)
}

/// For the GPU side's geometry lag check: the guard bits of the 64 blocks
/// of bit word `word` (block `word * 64 + i` is bit `i`), 0 where none was
/// ever guarded. A plain read: no lock, nothing changes.
pub fn guard_word(word: usize) -> u64 {
    bits().map_or(0, |b| if word < WORDS { b[word].load(Ordering::Acquire) } else { 0 })
}

/// For the GPU side's count of picked buffers (`VICTORY_PICK_FRESH`): the
/// blocks of bit word `word` noted absent ([`absent`]), as [`guard_word`].
pub fn absent_word(word: usize) -> u64 {
    loaded(&ABSENT).map_or(0, |b| if word < WORDS { b[word].load(Ordering::Acquire) } else { 0 })
}

/// Whether `[first, last)` contains an open, present block or a block
/// owed a written answer by an asking through an alias. Lets a caller
/// discard a cached answer without taking or re-arming any guards here.
pub fn needs_asking(first: usize, last: usize) -> bool {
    let mut block = first;
    let owed = loaded(&OWED);
    while block < last {
        let (word, lo) = (block / 64, block % 64);
        let hi = (last - word * 64).min(64);
        let mask = (u64::MAX << lo) & (u64::MAX >> (64 - hi));
        // An alias's owed bits are set before it re-arms the guard.
        let open = !guard_word(word) & !absent_word(word);
        let owed = owed.and_then(|bits| bits.get(word)).map_or(0, |b| b.load(Ordering::Acquire));
        if mask & (open | owed) != 0 {
            return true;
        }
        block = word * 64 + hi;
    }
    false
}

/// For the GPU side's stale copy probe: whether `address`'s block is noted
/// absent now ([`absent`]).
pub fn is_absent(address: usize) -> bool {
    absent(address / BLOCK)
}

/// Writes the handler took since the last call.
pub fn take_faults() -> u64 {
    FAULTS.swap(0, Ordering::Relaxed)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    /// Scripted looks: each call takes the next answer, the last repeats.
    fn script(answers: &'static [bool]) -> impl FnMut() -> bool {
        let at = Cell::new(0);
        move || {
            let i = at.get();
            at.set(i + 1);
            answers[i.min(answers.len() - 1)]
        }
    }

    #[test]
    fn a_block_guarded_again_after_another_thread_opened_it_is_taken() {
        // This thread finds the bit clear (opened by another), then the
        // block read-only (a copy guarded it again): the next look opens it.
        assert!(take(
            script(&[false, true]),
            script(&[true]),
            script(&[false]),
            || unreachable!()
        ));
    }

    #[test]
    fn a_block_another_thread_opened_is_retried_as_is() {
        assert!(take(script(&[false]), script(&[false]), script(&[true]), || unreachable!()));
    }

    #[test]
    fn read_only_memory_that_is_not_guarded_is_a_fault() {
        assert!(!take(script(&[false]), script(&[false]), script(&[false]), || false));
    }

    /// Looks taken apart that read "read-only, not guarded" are said again
    /// from looks taken together: what those say is the answer.
    #[test]
    fn the_last_word_on_read_only_and_not_guarded_is_the_settled_look() {
        assert!(take(script(&[false]), script(&[false]), script(&[false]), || true));
    }

    /// The race of a write fault with an opening and a guard on other
    /// threads, made to happen: the block was opened before this thread's
    /// look (its open finds the bit clear), a copy guards it again before
    /// the look at the protection (read-only), and another write opens it
    /// before the look at the bit (clear). Each look is right when taken,
    /// together they read "read-only and not ours", which the handler
    /// took for a title exception (the write to a block that was writable
    /// again faulted to the title, or in our code crashed the process).
    #[test]
    fn a_write_racing_an_opening_and_a_guard_is_retried() {
        crate::linux::signals::install();
        // SAFETY: a fresh anonymous mapping, unmapped at the end.
        let p = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                2 * BLOCK,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        assert!(p != libc::MAP_FAILED);
        let block = (p as usize).div_ceil(BLOCK);
        let at = block * BLOCK + 0x40;
        // A copy's guard, as `vm::reguard` makes it.
        let guard = move || {
            let _only = exclusive();
            mark(block);
            // SAFETY: the block of the mapping above.
            assert_eq!(unsafe { libc::mprotect((block * BLOCK) as *mut _, BLOCK, libc::PROT_READ) }, 0);
        };
        let opening = move || assert!(open_block(made(), block, Event::Opened));
        guard();
        // The fault was on this guard; another thread opened it before
        // this thread's look.
        opening();
        BETWEEN_LOOKS.with(|h| {
            let mut h = h.borrow_mut();
            h.push_back(Box::new(guard));
            h.push_back(Box::new(opening));
        });
        let settled = SETTLED.load(Ordering::Relaxed);
        assert!(take_write(at), "a write to a block open again was taken for a fault");
        assert!(SETTLED.load(Ordering::Relaxed) > settled, "counted");
        assert!(BETWEEN_LOOKS.with(|h| h.borrow().is_empty()), "both changes landed between the looks");
        assert!(!guarded(block));
        assert!(super::super::asm::writable64(at as u64));
        // SAFETY: writable (checked above), in the mapping.
        unsafe { (at as *mut u64).write_volatile(7) };
        // SAFETY: the mapping made above.
        unsafe { libc::munmap(p, 2 * BLOCK) };
    }

    #[test]
    fn the_history_lists_the_changes_that_covered_a_block_newest_first() {
        // Far from any block the other tests touch.
        let first = (1usize << 40) / BLOCK;
        note(Event::Guarded, first, 4);
        note(Event::Faulted, first + 2, 1);
        note(Event::Opened, first + 9, 1);
        let at = (first + 2) * BLOCK + 0x66c;
        let seen = history(at);
        assert_eq!(seen.len(), 2, "{seen:?}");
        assert!(
            seen[0].starts_with("Faulted 0x10000020000..0x10000030000"),
            "{seen:?}"
        );
        assert!(
            seen[1].starts_with("Guarded 0x10000000000..0x10000040000"),
            "{seen:?}"
        );
        assert!(history((first + 5) * BLOCK).is_empty());
    }

    /// Openings by runs (`VICTORY_TABLE_HOLD=1`) leave the same blocks
    /// guarded and the same ones writable as openings block by block, over
    /// random guards and ranges across bit words.
    #[test]
    fn openings_by_runs_open_what_openings_block_by_block_do() {
        crate::linux::signals::install();
        const N: usize = 3 * 64;
        let map = || {
            // SAFETY: a fresh anonymous mapping, unmapped at the end.
            let p = unsafe {
                libc::mmap(
                    std::ptr::null_mut(),
                    (N + 1) * BLOCK,
                    libc::PROT_READ | libc::PROT_WRITE,
                    libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE,
                    -1,
                    0,
                )
            };
            assert!(p != libc::MAP_FAILED);
            (p, (p as usize).div_ceil(BLOCK * 64) * 64)
        };
        // Two areas, each starting on a bit word when it can (else anywhere).
        let ((pa, a), (pb, b)) = (map(), map());
        let (a, b) = (
            if (a + N) * BLOCK <= pa as usize + (N + 1) * BLOCK { a } else { (pa as usize).div_ceil(BLOCK) },
            if (b + N) * BLOCK <= pb as usize + (N + 1) * BLOCK { b } else { (pb as usize).div_ceil(BLOCK) },
        );
        let guard = |block: usize| {
            let _only = exclusive();
            mark(block);
            // SAFETY: a block of the mappings above.
            assert_eq!(unsafe { libc::mprotect((block * BLOCK) as *mut _, BLOCK, libc::PROT_READ) }, 0);
        };
        let mut seed = 0x1234_5678_9abc_def1u64;
        let mut below = move |n: usize| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed % n as u64) as usize
        };
        for _ in 0..300 {
            for _ in 0..below(40) {
                let k = below(N);
                if !guarded(a + k) {
                    guard(a + k);
                    guard(b + k);
                }
            }
            let (from, len) = (below(N), 1 + below(N / 2));
            let len = len.min(N - from);
            let skew = below(BLOCK);
            let runs = open_runs((a + from) * BLOCK + skew, len * BLOCK - skew);
            let each = open_each((b + from) * BLOCK + skew, len * BLOCK - skew);
            assert_eq!(runs.0, each.0, "blocks opened over {from}+{len}");
            assert!(runs.1 <= each.1);
            for k in 0..N {
                assert_eq!(guarded(a + k), guarded(b + k), "block {k}");
                let (wa, wb) = (
                    super::super::asm::writable64(((a + k) * BLOCK) as u64),
                    super::super::asm::writable64(((b + k) * BLOCK) as u64),
                );
                assert_eq!(wa, wb, "block {k}");
                assert_ne!(wa, guarded(a + k), "block {k}");
            }
        }
        // Everything open again, then gone.
        open_runs(a * BLOCK, N * BLOCK);
        open_each(b * BLOCK, N * BLOCK);
        // SAFETY: the mappings made above.
        unsafe {
            libc::munmap(pa, (N + 1) * BLOCK);
            libc::munmap(pb, (N + 1) * BLOCK);
        }
    }

    #[test]
    fn a_guarded_block_that_cannot_be_opened_ends_as_a_fault() {
        assert!(!take(script(&[false]), script(&[true]), script(&[false]), || unreachable!()));
    }
}
