//! Which title memory the title wrote since a host copy took it (decision
//! 0007, "Copies of title memory"). The runtime reserves title GPU memory
//! with write watching (`victory-hle` xmem), so the kernel keeps a dirty bit
//! per 4 KiB page; asking for a range's written pages also clears them. Host
//! copies of the same memory can overlap (nested buffers, textures in
//! buffers), so what one asks is kept here for the others: a journal of
//! each page's last write, numbered by the asking.
//!
//! Physical-page views (xmem's sections) cannot be write-watched. There a
//! copy leaves each 64 KiB block it took read-only, and our vectored handler
//! takes the first write to it: it notes the block as written and gives the
//! write access back. The runtime tells us when it maps or unmaps views
//! ([`title_memory_remapped`]), which resets their protection. Blocks found
//! wholly uncommitted are skipped while they remain so; one query can
//! confirm a whole region, including ordinary reservations between views.
//!
//! Linux has no write watch: the region table guards every block (64 KiB)
//! a copy took the same way, private memory and views alike, and keeps the
//! blocks showing the same physical pages guarded together
//! (`victory_loader::linux::vm::guard`, `watch`); there the runtime's
//! remappings matter only to placed textures ([`title_memory_remapped`]).
//! The askings made ahead for a submission ([`ask_ahead`], [`ask_once`])
//! are one `GetWriteWatch` on Windows, one guard of the region table on
//! Linux (views too: an entry notes that it may hold them, for the askers
//! that want no answer for view memory).
//!
//! shortcut (Windows): writes into physical pages through another view
//! (xmem's `write_physical`, DirectStorage's page destinations) are not
//! seen at the guarded addresses; they go to the texture pool, whose
//! textures are hashed, not guarded. Either OS: a system call writing into
//! a guarded block fails, unless the runtime opened it first
//! ([`writing`]).

// The guards here serve Windows' answers only.
#![cfg_attr(not(windows), allow(dead_code))]

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Mutex;

/// The unit tracked and copied: 64 KiB, the console's page (the kernel's
/// 4 KiB pages fold into it). Finer units made the checks of the world's
/// big buffers cost more than the copies they saved.
pub(crate) const PAGE: usize = 64 << 10;
/// The kernel's page, the unit of its answers.
const KERNEL_PAGE: usize = 4096;

struct Journal {
    /// Numbers the askings; 0 is "never".
    asked: u64,
    /// Page number → the asking that last found it written.
    written: BTreeMap<usize, u64>,
    /// Room for the kernel's answer.
    found: Vec<usize>,
    /// Page ranges asked ahead for a submission's refreshes ([`ask_ahead`])
    /// and the asking that did: `writes` answers for a range inside one
    /// from the journal, without another kernel call. The flag: the range
    /// may hold view memory (Linux), which `writes` without `guarded`
    /// does not answer for.
    ahead: Vec<(usize, usize, bool)>,
    /// `ahead` indexed for "which range holds `[first, last)`": all of
    /// it, and the ranges without views ([`Cover`]).
    ahead_all: Cover,
    ahead_plain: Cover,
    ahead_asked: u64,
    /// The ahead asking stands for a whole submission ([`ask_once`]): no
    /// other ahead asking is made, and `ahead` stays, until
    /// [`ask_once_end`].
    kept: bool,
}

static JOURNAL: Mutex<Journal> = Mutex::new(Journal {
    asked: 0,
    written: BTreeMap::new(),
    found: Vec::new(),
    ahead: Vec::new(),
    ahead_all: Cover::new(),
    ahead_plain: Cover::new(),
    ahead_asked: 0,
    kept: false,
});

/// Page ranges `[a, b)` indexed for [`Cover::holds`]: of the ranges added,
/// only those no other holds, by start; their ends then rise with their
/// starts, so of the ranges starting at or below a page the last one
/// reaches furthest. A range that holds `[first, last)` exists among those
/// added exactly when the last kept range starting at or below `first`
/// ends at or above `last`: a range left out or dropped is held by a kept
/// one, which starts no later and ends no earlier. The linear scans this
/// replaced compared 6.6-6.8 million entries a frame in the diner (the
/// submission's one asking holds some 2,000 ranges, and every refresh
/// looked through them).
struct Cover(BTreeMap<usize, usize>);

impl Cover {
    const fn new() -> Self {
        Cover(BTreeMap::new())
    }

    /// Whether a range added holds `[first, last)`: `a <= first && last <= b`.
    fn holds(&self, first: usize, last: usize) -> bool {
        self.0.range(..=first).next_back().is_some_and(|(_, &b)| last <= b)
    }

    fn add(&mut self, a: usize, b: usize) {
        if self.holds(a, b) {
            return;
        }
        // The ranges the new one holds start at or above it and end at or
        // below it: the first ones from `a` up, as ends rise.
        while let Some((&a2, &b2)) = self.0.range(a..).next()
            && b2 <= b
        {
            self.0.remove(&a2);
        }
        self.0.insert(a, b);
    }

    fn clear(&mut self) {
        self.0.clear();
    }
}

impl Journal {
    /// Notes page range `[a, b)` asked ahead (views: it may hold some).
    fn push_ahead(&mut self, a: usize, b: usize, views: bool) {
        self.ahead.push((a, b, views));
        self.ahead_all.add(a, b);
        if !views {
            self.ahead_plain.add(a, b);
        }
    }

    fn clear_ahead(&mut self) {
        self.ahead.clear();
        self.ahead_all.clear();
        self.ahead_plain.clear();
    }

    /// Whether a range asked ahead holds pages `[first, last)` (with
    /// `views` false: one without views), from the index; the scan it
    /// replaced checks it in tests and debug builds, and 1 lookup in 64
    /// with diagnostics (mismatches counted for the split line, and both
    /// timed side by side: [`INDEX_TIMES`]).
    fn ahead_holds(&self, first: usize, last: usize, views: bool) -> bool {
        let index = if views { &self.ahead_all } else { &self.ahead_plain };
        scanned(self.ahead.len());
        #[cfg(feature = "diagnostics")]
        ASK_ONCE[3].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        #[cfg(any(test, debug_assertions))]
        let check = true;
        #[cfg(all(feature = "diagnostics", not(any(test, debug_assertions))))]
        let check = LOOKUPS.fetch_add(1, std::sync::atomic::Ordering::Relaxed).is_multiple_of(64);
        #[cfg(not(any(test, debug_assertions, feature = "diagnostics")))]
        let check = false;
        if !check {
            return index.holds(first, last);
        }
        // Checked: the index, then the scan as it was (it stops at its
        // first hit), timed one after the other with diagnostics. Each
        // span holds one clock read; the empty span `t0..t1` is that read,
        // taken off both.
        #[cfg(feature = "diagnostics")]
        let t0 = std::time::Instant::now();
        #[cfg(feature = "diagnostics")]
        let t1 = std::time::Instant::now();
        let found = index.holds(first, last);
        #[cfg(feature = "diagnostics")]
        let t2 = std::time::Instant::now();
        let hit = std::hint::black_box(&self.ahead)
            .iter()
            .position(|&(a, b, v)| a <= first && last <= b && (views || !v));
        #[cfg_attr(not(any(test, debug_assertions, feature = "diagnostics")), allow(unused_variables))]
        let scan = hit.is_some();
        #[cfg(feature = "diagnostics")]
        {
            use std::sync::atomic::Ordering::Relaxed;
            let t3 = std::time::Instant::now();
            let read = t1.duration_since(t0).as_nanos() as u64;
            let ns = |a: std::time::Instant, b: std::time::Instant| {
                (b.duration_since(a).as_nanos() as u64).saturating_sub(read)
            };
            if found != scan {
                ASK_ONCE[2].fetch_add(1, Relaxed);
            }
            INDEX_TIMES[0].fetch_add(1, Relaxed);
            INDEX_TIMES[1].fetch_add(ns(t1, t2), Relaxed);
            INDEX_TIMES[2].fetch_add(ns(t2, t3), Relaxed);
            INDEX_TIMES[3].fetch_add(hit.map_or(self.ahead.len(), |i| i + 1) as u64, Relaxed);
            if IN_ONCE.with(std::cell::Cell::get) {
                INDEX_TIMES[4].fetch_add(1, Relaxed);
                INDEX_TIMES[5].fetch_add(ns(t2, t3), Relaxed);
            }
        }
        #[cfg(any(test, debug_assertions))]
        assert_eq!(found, scan, "the index of askings made ahead, pages {first}..{last}");
        found
    }
}

/// The 1 in 64 lookups checked against the scan (diagnostics builds):
/// lookups checked, nanoseconds the index took for them, nanoseconds the
/// scan took, entries the scan compared (it stops at its first hit), and
/// of those lookups the ones in [`ask_once`] and their scan's nanoseconds.
/// Times 64 they say what the index saves a frame, in one run.
#[cfg(feature = "diagnostics")]
static INDEX_TIMES: [std::sync::atomic::AtomicU64; 6] = [const { std::sync::atomic::AtomicU64::new(0) }; 6];

/// [`INDEX_TIMES`], taken, in its order.
#[cfg(feature = "diagnostics")]
pub(crate) fn index_times() -> [u64; 6] {
    std::array::from_fn(|i| INDEX_TIMES[i].swap(0, std::sync::atomic::Ordering::Relaxed))
}

/// Lookups in the index of askings made ahead, for its 1 in 64 check.
#[cfg(all(feature = "diagnostics", not(any(test, debug_assertions))))]
static LOOKUPS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Ranges of one submission closer than this are asked about together:
/// walking the pages between them costs less than another kernel call (a
/// call that resets written pages costs 30-70 microseconds whatever the
/// range).
#[cfg(windows)]
const AHEAD_GAP: usize = (8 << 20) / PAGE;
/// Linux: only ranges that overlap or touch. A guard of the memory between
/// them would make it read-only, and the title's first write to each of
/// its blocks a fault, for memory no copy asked about.
#[cfg(not(windows))]
const AHEAD_GAP: usize = 0;
/// The most one asking covers (its answer needs 8 bytes per 4 KiB page).
const AHEAD_MAX: usize = (1 << 30) / PAGE;

/// Asks the kernel about many ranges `(start, end)` at once, before the
/// [`writes`] of each: ranges close together are one asking, and `writes`
/// then answers from the journal until [`ask_ahead_done`]. The world's
/// submissions refresh thousands of host copies (6,664 askings a frame,
/// 456 ms, in run 14). Ranges that are not write-watched, or lie alone, are
/// left to `writes`.
pub(crate) fn ask_ahead(ranges: &[(usize, usize)]) {
    let mut pieces: Vec<(usize, usize)> = ranges
        .iter()
        .filter(|r| r.0 < r.1)
        .map(|&(start, end)| (start / PAGE, end.div_ceil(PAGE)))
        .collect();
    if pieces.len() < 2 {
        return;
    }
    pieces.sort_unstable();
    let mut j = journal();
    let j = &mut *j;
    // The submission's one asking stands ([`ask_once`]): what it does not
    // hold is left to `writes`.
    if j.kept {
        return;
    }
    j.asked += 1;
    j.ahead_asked = j.asked;
    j.clear_ahead();
    let mut i = 0;
    while i < pieces.len() {
        let first = pieces[i].0;
        let mut last = pieces[i].1;
        let mut k = i + 1;
        while k < pieces.len()
            && pieces[k].0 <= last + AHEAD_GAP
            && last.max(pieces[k].1) - first <= AHEAD_MAX
        {
            last = last.max(pieces[k].1);
            k += 1;
        }
        ask_run(j, &pieces[i..k]);
        i = k;
    }
}

/// Since the last frame line: the kernel askings that took a millisecond
/// or more, their microseconds, and the longest asking's. An asking walks
/// page tables, some ten microseconds for most ranges; in run 75 the 2,644
/// askings of a frame took 219 ms in the lines where the pass over the
/// heap's views ran long, 25-50 ms in the others. These numbers say
/// whether a few askings wait for something or all of them are slow.
#[cfg(feature = "diagnostics")]
static SLOW: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

#[cfg(feature = "diagnostics")]
fn slow(us: u64) {
    use std::sync::atomic::Ordering::Relaxed;
    if us >= 1000 {
        SLOW[0].fetch_add(1, Relaxed);
        SLOW[1].fetch_add(us, Relaxed);
    }
    SLOW[2].fetch_max(us, Relaxed);
}

/// [`SLOW`], taken.
#[cfg(feature = "diagnostics")]
pub(crate) fn slow_asks() -> [u64; 3] {
    [0, 1, 2].map(|i| SLOW[i].swap(0, std::sync::atomic::Ordering::Relaxed))
}

/// Microseconds in [`ask_once`] (in 'preparing', in no other split); the
/// entries of `ahead` the linear scans of [`ask_once`], [`writes`] and
/// [`asked`] would compare at most (what the index saves); lookups the
/// check found the index answer unlike the scan; and lookups. Then
/// [`ask_once`]'s parts: microseconds waited for the journal's lock, in
/// the region table's guards (`vm::guard_seen`, the askings: their own
/// split is the askings' line) and how many, noting their written pages
/// in the journal; and microseconds others waited for the journal's lock
/// ([`writes`], [`asked`], [`wrote`]: the recording threads' askings hold
/// it while they ask).
#[cfg(feature = "diagnostics")]
static ASK_ONCE: [std::sync::atomic::AtomicU64; 9] = [const { std::sync::atomic::AtomicU64::new(0) }; 9];

#[cfg(feature = "diagnostics")]
thread_local! {
    /// This thread is in [`ask_once`] (its parts go to its split).
    static IN_ONCE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Adds `us` to [`ASK_ONCE`]`[at]` if this thread is in [`ask_once`], else
/// to `[otherwise]` (when that is given).
#[cfg(feature = "diagnostics")]
fn once_part(at: usize, otherwise: Option<usize>, us: u64) {
    let to = if IN_ONCE.with(std::cell::Cell::get) { Some(at) } else { otherwise };
    if let Some(to) = to {
        ASK_ONCE[to].fetch_add(us, std::sync::atomic::Ordering::Relaxed);
    }
}

/// The journal, its lock's wait counted with diagnostics.
fn journal() -> std::sync::MutexGuard<'static, Journal> {
    #[cfg(feature = "diagnostics")]
    let waited = std::time::Instant::now();
    let j = JOURNAL.lock().unwrap_or_else(|e| e.into_inner());
    #[cfg(feature = "diagnostics")]
    once_part(4, Some(8), waited.elapsed().as_micros() as u64);
    j
}

#[cfg(feature = "diagnostics")]
fn scanned(entries: usize) {
    ASK_ONCE[1].fetch_add(entries as u64, std::sync::atomic::Ordering::Relaxed);
}

#[cfg(not(feature = "diagnostics"))]
fn scanned(_: usize) {}

/// [`ASK_ONCE`], taken, in its order.
#[cfg(feature = "diagnostics")]
pub(crate) fn ask_once_split() -> [u64; 9] {
    std::array::from_fn(|i| ASK_ONCE[i].swap(0, std::sync::atomic::Ordering::Relaxed))
}

/// The submission's refreshes are done: `writes` asks the kernel again.
pub(crate) fn ask_ahead_done() {
    let mut j = journal();
    if !j.kept {
        j.clear_ahead();
    }
}

/// Whether a submission asks the kernel once, before its first refresh,
/// about every range its lists refresh (`VICTORY_ASK_ONCE=1`; off by
/// default).
///
/// A submission's refreshes are done in groups, between the title's own
/// buffer copies (each copy flushes the refreshes recorded before it), and
/// every group asked the kernel again: 2,644 askings a frame, 70 a
/// submission. With the switch the journal answers all of them from one
/// asking made when the submission starts.
///
/// The journal serves later groups while its answer is current. On Linux,
/// a refresh asks again if the title reopened a page or an alias owes a
/// written answer. Our own writes into title memory while preparing are
/// told to the journal ([`wrote`]) or end the asking ([`ask_once_end`]).
pub(crate) fn once() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    // On by default since run 81 (with card buffers: 375-450 ms a frame
    // against 573-647, the picture unchanged over four minutes);
    // `VICTORY_ASK_ONCE=0` asks per range, as before.
    *ON.get_or_init(|| std::env::var_os("VICTORY_ASK_ONCE").is_none_or(|v| v != "0"))
}

/// With [`once`]: asks about `ranges` (everything a submission's lists
/// refresh) as [`ask_ahead`] does, and lets that asking stand until
/// [`ask_once_end`].
pub(crate) fn ask_once(ranges: &[(usize, usize)]) {
    if !once() {
        return;
    }
    #[cfg(feature = "diagnostics")]
    let started = std::time::Instant::now();
    #[cfg(feature = "diagnostics")]
    IN_ONCE.with(|f| f.set(true));
    ask_once_end();
    ask_ahead(ranges);
    let mut j = journal();
    let j = &mut *j;
    if j.ahead.is_empty() {
        // `ask_ahead` asked nothing (fewer than two ranges).
        j.asked += 1;
        j.ahead_asked = j.asked;
    }
    // `ask_ahead` leaves a range that lies alone to `writes`, which asks
    // once per flush: with one asking for the submission that was every
    // such range asked again at each of its 70 flushes (run 76: 2,300
    // askings a frame with the switch on, as without it). They are asked
    // here, once; what is not write-watched stays with `writes`.
    for &(start, end) in ranges {
        if start >= end {
            continue;
        }
        let (first, last) = (start / PAGE, end.div_ceil(PAGE));
        if !j.ahead_holds(first, last, true)
            && let Some(views) = ask_kernel(j, first, last)
        {
            j.push_ahead(first, last, views);
        }
    }
    j.kept = !j.ahead.is_empty();
    #[cfg(feature = "diagnostics")]
    {
        IN_ONCE.with(|f| f.set(false));
        ASK_ONCE[0].fetch_add(started.elapsed().as_micros() as u64, std::sync::atomic::Ordering::Relaxed);
    }
}

/// The submission's one asking stands no longer: its refreshes are done,
/// or title memory was written in a way the journal was not told.
pub(crate) fn ask_once_end() {
    let mut j = journal();
    if j.kept {
        j.kept = false;
        j.clear_ahead();
    }
}

/// We wrote title memory `[at, at + len)` while a submission's one asking
/// stands (the title's buffer copies, done at submission): its pages count
/// as written after that asking, so the refreshes that follow copy them.
pub(crate) fn wrote(at: usize, len: usize) {
    let mut j = journal();
    if !j.kept || len == 0 {
        return;
    }
    j.asked += 1;
    let now = j.asked;
    for page in at / PAGE..at.saturating_add(len).div_ceil(PAGE) {
        j.written.insert(page, now);
    }
    crate::pick_fresh::wrote(at, len);
    #[cfg(feature = "diagnostics")]
    crate::geo_lag::wrote(at, len);
}

/// One kernel asking for `pieces` (page ranges in order); by halves if it
/// fails, as a run across two reservations or into memory that is not
/// write-watched does. A piece alone is left to [`writes`].
fn ask_run(j: &mut Journal, pieces: &[(usize, usize)]) {
    if pieces.len() < 2 {
        return;
    }
    let first = pieces[0].0;
    let last = pieces.iter().map(|p| p.1).max().unwrap_or(first);
    if let Some(views) = ask_kernel(j, first, last) {
        j.push_ahead(first, last, views);
        return;
    }
    let (a, b) = pieces.split_at(pieces.len() / 2);
    ask_run(j, a);
    ask_run(j, b);
}

/// Asks the kernel for the written pages of pages `[first, last)` and notes
/// them in the journal under the ahead asking; `None` (and nothing changed)
/// if the range is not write-watched memory of one reservation. Else
/// whether the range may hold view memory, which [`writes`] without
/// `guarded` must not answer for from the journal.
///
/// Linux: one guard of the region table ([`written_since`] with views),
/// what [`writes`] would have done for the range; `None` where the table
/// has nothing.
#[cfg(not(windows))]
fn ask_kernel(j: &mut Journal, first: usize, last: usize) -> Option<bool> {
    #[cfg(feature = "diagnostics")]
    let started = std::time::Instant::now();
    let seen = victory_loader::linux::vm::guard_seen(first * PAGE, last * PAGE);
    #[cfg(feature = "diagnostics")]
    {
        once_part(5, None, started.elapsed().as_micros() as u64);
        once_part(6, None, 1);
    }
    let (pages, views) = seen?;
    #[cfg(feature = "diagnostics")]
    {
        use crate::copystat::{C, add};
        add(C::Watches, 1);
        add(C::AheadWatches, 1);
        add(C::WatchUs, started.elapsed().as_micros() as u64);
        add(C::GuardFaults, victory_loader::linux::watch::take_faults());
        add(C::AbsentBytes, victory_loader::linux::watch::take_skipped() * PAGE as u64);
        slow(started.elapsed().as_micros() as u64);
    }
    #[cfg(feature = "diagnostics")]
    let noting = std::time::Instant::now();
    crate::pick_fresh::found_written(&pages);
    #[cfg(feature = "diagnostics")]
    crate::geo_lag::found_written(&pages);
    let now = j.ahead_asked;
    for page in pages {
        j.written.insert(page, now);
    }
    #[cfg(feature = "diagnostics")]
    once_part(7, None, noting.elapsed().as_micros() as u64);
    Some(views)
}

#[cfg(windows)]
fn ask_kernel(j: &mut Journal, first: usize, last: usize) -> Option<bool> {
    use windows_sys::Win32::System::Memory::GetWriteWatch;
    const WRITE_WATCH_FLAG_RESET: u32 = 1;
    let mut count = (last - first) * PAGE / KERNEL_PAGE;
    j.found.resize(count.max(j.found.len()), 0);
    let mut granularity = 0;
    #[cfg(feature = "diagnostics")]
    let started = std::time::Instant::now();
    // SAFETY: the answer buffer holds `count` entries.
    let failed = unsafe {
        GetWriteWatch(
            WRITE_WATCH_FLAG_RESET,
            (first * PAGE) as *const _,
            (last - first) * PAGE,
            j.found.as_mut_ptr().cast(),
            &mut count,
            &mut granularity,
        )
    } != 0;
    if failed {
        return None;
    }
    #[cfg(feature = "diagnostics")]
    {
        use crate::copystat::{C, add};
        add(C::Watches, 1);
        add(C::AheadWatches, 1);
        add(C::WatchUs, started.elapsed().as_micros() as u64);
        slow(started.elapsed().as_micros() as u64);
    }
    let now = j.ahead_asked;
    for k in 0..count {
        let page = j.found[k] / PAGE;
        j.written.insert(page, now);
    }
    // Write-watched memory is no view.
    Some(false)
}

/// The latest write-watch answer for this range, if it is still current.
/// This does not ask the kernel or mark a new page as watched.
pub(crate) fn asked(start: usize, end: usize) -> Option<(u64, Vec<(usize, u64)>)> {
    let (first, last) = (start / PAGE, end.div_ceil(PAGE));
    let j = journal();
    (j.ahead_holds(first, last, true) && ahead_current(first, last))
        .then(|| (j.ahead_asked, j.written.range(first..last).map(|(&p, &w)| (p, w)).collect()))
}

fn ahead_current(first: usize, last: usize) -> bool {
    #[cfg(not(windows))]
    return !victory_loader::linux::watch::needs_asking(first, last);
    #[cfg(windows)]
    {
        let _ = (first, last);
        true
    }
}

/// The pages of `[start, end)` (whole pages) as last written, for pages
/// written since tracking began: `(page number, asking)` in page order, and
/// this asking's number, which is higher than any in the list but those the
/// kernel just reported. `None` if the memory is not write-watched (nor,
/// with `guarded`, view memory, which is then guarded).
pub(crate) fn writes(start: usize, end: usize, guarded: bool) -> Option<(u64, Vec<(usize, u64)>)> {
    let (first, last) = (start / PAGE, end.div_ceil(PAGE));
    let mut j = journal();
    let j = &mut *j;
    // A title thread can reopen pages after the submission's asking and
    // before this refresh. On Linux, detect that before using the journal.
    if j.ahead_holds(first, last, guarded) && ahead_current(first, last) {
        #[cfg(feature = "diagnostics")]
        crate::geo_lag::trace_watch(start, end, j.ahead_asked, true);
        return Some((
            j.ahead_asked,
            j.written
                .range(first..last)
                .map(|(&p, &w)| (p, w))
                .collect(),
        ));
    }
    #[cfg(feature = "diagnostics")]
    let started = std::time::Instant::now();
    let pages = written_since(&mut j.found, first, last, guarded)?;
    #[cfg(feature = "diagnostics")]
    {
        use crate::copystat::{C, add};
        add(C::Watches, 1);
        add(C::WatchUs, started.elapsed().as_micros() as u64);
        #[cfg(not(windows))]
        {
            add(C::GuardFaults, victory_loader::linux::watch::take_faults());
            add(C::AbsentBytes, victory_loader::linux::watch::take_skipped() * PAGE as u64);
        }
        slow(started.elapsed().as_micros() as u64);
    }
    crate::pick_fresh::found_written(&pages);
    #[cfg(feature = "diagnostics")]
    crate::geo_lag::found_written(&pages);
    j.asked += 1;
    let now = j.asked;
    for page in pages {
        j.written.insert(page, now);
    }
    #[cfg(feature = "diagnostics")]
    crate::geo_lag::trace_watch(start, end, now, false);
    Some((
        now,
        j.written
            .range(first..last)
            .map(|(&p, &w)| (p, w))
            .collect(),
    ))
}

/// Pages `[first, last)` written since the last asking (by anyone), as
/// page numbers; `found` is room for the kernel's answer.
#[cfg(not(windows))]
fn written_since(_: &mut Vec<usize>, first: usize, last: usize, guarded: bool) -> Option<Vec<usize>> {
    const _: () = assert!(PAGE == victory_loader::linux::watch::BLOCK);
    victory_loader::linux::vm::guard(first * PAGE, last * PAGE, guarded)
}

#[cfg(windows)]
fn written_since(found: &mut Vec<usize>, first: usize, last: usize, guarded: bool) -> Option<Vec<usize>> {
    use windows_sys::Win32::System::Memory::GetWriteWatch;
    const WRITE_WATCH_FLAG_RESET: u32 = 1;
    let mut count = (last - first) * PAGE / KERNEL_PAGE;
    found.resize(count.max(found.len()), 0);
    let mut granularity = 0;
    // SAFETY: the answer buffer holds `count` entries.
    let failed = unsafe {
        GetWriteWatch(
            WRITE_WATCH_FLAG_RESET,
            (first * PAGE) as *const _,
            (last - first) * PAGE,
            found.as_mut_ptr().cast(),
            &mut count,
            &mut granularity,
        )
    } != 0;
    if failed {
        if !guarded {
            return None;
        }
        #[cfg(feature = "diagnostics")]
        let guarding = std::time::Instant::now();
        let written = guard(first * PAGE, last * PAGE);
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::GuardUs, guarding.elapsed().as_micros() as u64);
        return written;
    }
    let mut pages: Vec<usize> = found[..count].iter().map(|&at| at / PAGE).collect();
    pages.dedup();
    Some(pages)
}

/// Guarded blocks of view memory.
const BLOCK: usize = PAGE;

struct Guards {
    /// Blocks we made read-only.
    protected: BTreeSet<usize>,
    /// Of those, the ones not written since a copy took them.
    clean: BTreeSet<usize>,
    /// Blocks already copied as zeros. While they remain wholly uncommitted,
    /// the copy can skip hundreds of MB of failing kernel reads per world frame.
    absent: BTreeSet<usize>,
}

static GUARDS: Mutex<Guards> = Mutex::new(Guards {
    protected: BTreeSet::new(),
    clean: BTreeSet::new(),
    absent: BTreeSet::new(),
});

fn guards() -> std::sync::MutexGuard<'static, Guards> {
    GUARDS.lock().unwrap_or_else(|e| e.into_inner())
}

/// For view memory: the pages of `[start, end)`'s blocks written since
/// they were last guarded (all of a block's pages), guarding them again
/// before the caller copies them. `None` if the memory is not a view.
#[cfg(windows)]
fn guard(start: usize, end: usize) -> Option<Vec<usize>> {
    // A range whose first block the guards hold already (read-only by our
    // hand, or noted absent) is a view: no question to Windows. The
    // question walks the page tables to the end of the pages that share the
    // first one's state, and a guarded view is one long run of read-only
    // pages: 0.6 ms for the title's 174 MB heap, 16 times a frame, and most
    // of the 68 ms a frame of "guards" (run 58).
    // `VICTORY_GUARD_ASK=1` asks every time, as before.
    static ASK: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let known = !*ASK.get_or_init(|| std::env::var_os("VICTORY_GUARD_ASK").is_some_and(|v| v == "1")) && {
        let g = guards();
        let first = start / BLOCK;
        g.protected.contains(&first) || g.absent.contains(&first)
    };
    if !known && !is_view(start, end) {
        return None;
    }
    install();
    let mut g = guards();
    let mut written = Vec::new();
    let mut run: Option<usize> = None;
    let (first, last) = (start / BLOCK, end.div_ceil(BLOCK));
    // The range's clean blocks, in order: read off the set in one pass,
    // not looked up one block at a time. A frame asks about some 10 GB of
    // view memory, 150,000 blocks, nearly all clean: the lookups were most
    // of the 60-90 ms a frame of "guards" (run 54). What the loop adds to
    // the set meanwhile is the block it stands at or ones before it.
    let clean: Vec<usize> = g.clean.range(first..last).copied().collect();
    if clean.len() == last - first {
        // Nothing written, mapped or new since the range was last taken.
        return Some(written);
    }
    let mut next_clean = 0;
    let mut uncommitted_until = first;
    for block in first..=last {
        while next_clean < clean.len() && clean[next_clean] < block {
            next_clean += 1;
        }
        let is_clean = next_clean < clean.len() && clean[next_clean] == block;
        let mut open = block < last && !is_clean;
        if open && g.absent.contains(&block) {
            // Ordinary commits need no runtime mapping notification. Reuse
            // this asking's query for the following blocks in the same region.
            if block >= uncommitted_until {
                uncommitted_until = uncommitted_end(block);
            }
            open = block >= uncommitted_until;
            if open {
                g.absent.remove(&block);
            }
        }
        if open {
            written.extend(block * BLOCK / PAGE..(block + 1) * BLOCK / PAGE);
            if g.protected.contains(&block) {
                // Written through the runtime, still read-only.
                g.clean.insert(block);
            } else {
                run.get_or_insert(block);
                continue;
            }
        }
        if let Some(from) = run.take() {
            protect(&mut g, from, block);
        }
    }
    Some(written)
}

/// Whether `[start, end)` is view memory. The title's views lie in
/// placeholders, mapped and unmapped block by block as it streams, so a
/// range can begin in a block that is not mapped right now: the first
/// pages of the range that are there decide. A range with nothing there
/// counts as a view (its blocks are noted absent, and looked at again when
/// the runtime maps them).
///
/// Looking at the first address only took such a range for "not a view":
/// its copy was marked not watched for good and copied whole at every
/// refresh, around its unmapped pages (run 54: 300 such ranges, 570 MB
/// copied a frame for them, 255 copies a frame reading around holes).
/// `VICTORY_GUARD_HOLES=0` looks at the first address only, as before.
#[cfg(windows)]
fn is_view(start: usize, end: usize) -> bool {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_MAPPED, MEMORY_BASIC_INFORMATION, VirtualQuery,
    };
    static HOLES: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let holes = *HOLES.get_or_init(|| std::env::var_os("VICTORY_GUARD_HOLES").is_none_or(|v| v != "0"));
    let mut at = start;
    loop {
        // SAFETY: plain data filled in by the query.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a valid out pointer of the right size.
        let n = unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) };
        if n == 0 {
            return false;
        }
        if info.Type == MEM_MAPPED {
            return true;
        }
        // Committed memory that is no view (the title's heaps, ours), or
        // the answer as it was before.
        if info.State == MEM_COMMIT || !holes {
            return false;
        }
        // A hole (a placeholder, or free): on to what follows it.
        let next = (info.BaseAddress as usize).saturating_add(info.RegionSize);
        if next <= at || next >= end {
            return true;
        }
        at = next;
    }
}

/// Makes blocks `[from, to)` read-only and notes them guarded and clean;
/// block by block if they span views, leaving out any that fail, and
/// noting those not committed (unmapped) absent.
#[cfg(windows)]
fn protect(g: &mut Guards, from: usize, to: usize) {
    use windows_sys::Win32::System::Memory::{PAGE_READONLY, VirtualProtect};
    let set = |from: usize, to: usize| {
        let mut old = 0;
        // SAFETY: title view memory; only its protection changes.
        unsafe {
            VirtualProtect(
                (from * BLOCK) as *const _,
                (to - from) * BLOCK,
                PAGE_READONLY,
                &mut old,
            ) != 0
        }
    };
    let note = |g: &mut Guards, from: usize, to: usize| {
        g.protected.extend(from..to);
        g.clean.extend(from..to);
    };
    if set(from, to) {
        note(g, from, to);
        return;
    }
    for block in from..to {
        if set(block, block + 1) {
            note(g, block, block + 1);
        } else if block < uncommitted_end(block) {
            g.absent.insert(block);
        }
    }
}

/// The end (exclusive) of the whole uncommitted blocks starting at `block`.
#[cfg(windows)]
fn uncommitted_end(block: usize) -> usize {
    use windows_sys::Win32::System::Memory::{
        MEM_FREE, MEM_RESERVE, MEMORY_BASIC_INFORMATION, VirtualQuery,
    };
    // SAFETY: plain data filled in by the query.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer of the right size.
    let n = unsafe { VirtualQuery((block * BLOCK) as *const _, &mut info, size_of_val(&info)) };
    if n != 0 && matches!(info.State, MEM_RESERVE | MEM_FREE) {
        (info.BaseAddress as usize).saturating_add(info.RegionSize) / BLOCK
    } else {
        block
    }
}

/// Gives write access back to the guarded blocks of `[start, end)` and
/// notes them written; true if any was guarded.
#[cfg(windows)]
fn open(g: &mut Guards, start: usize, end: usize) -> bool {
    use windows_sys::Win32::System::Memory::{PAGE_READWRITE, VirtualProtect};
    let blocks: Vec<usize> = g
        .protected
        .range(start / BLOCK..end.div_ceil(BLOCK))
        .copied()
        .collect();
    for &block in &blocks {
        g.protected.remove(&block);
        g.clean.remove(&block);
        let mut old = 0;
        // SAFETY: a block we made read-only.
        unsafe { VirtualProtect((block * BLOCK) as *const _, BLOCK, PAGE_READWRITE, &mut old) };
    }
    !blocks.is_empty()
}

/// Before our own write into title memory `[at, at + len)` through the
/// kernel (which does not fault into our handler): opens its guarded blocks.
/// The runtime calls it (as `kernel_will_write`) before the title's kernel
/// reads into its own memory.
pub fn writing(at: usize, len: usize) {
    // The length is the title's (`fread`'s size times count, saturated).
    #[cfg(windows)]
    open(&mut guards(), at, at.saturating_add(len));
    #[cfg(not(windows))]
    victory_loader::linux::watch::open(at, len);
    // A placed texture there changes with no descriptor written.
    crate::descriptor::host::remapped(at, len);
}

/// Before the kernel writes title memory `[at, at + len)` for a file read of
/// the title's (DirectStorage, ReadFile, fread): [`writing`]. With
/// `VICTORY_GEO_CHECK` the opening is noted as a file read's
/// (`crate::geo_lag`).
pub fn kernel_will_write(at: usize, len: usize) {
    #[cfg(feature = "diagnostics")]
    crate::geo_lag::file_write(at, len);
    writing(at, len);
}

/// Whether `VICTORY_GEO_CHECK` is on (diagnostics builds; false in others):
/// the runtime then tells [`files_wrote`] and [`file_read_faulted`].
pub fn geometry_check_on() -> bool {
    #[cfg(feature = "diagnostics")]
    return crate::geo_lag::on();
    #[cfg(not(feature = "diagnostics"))]
    false
}

/// DirectStorage wrote title memory `ranges` (address, bytes) through the
/// physical pages, past the views' guards (`crate::geo_lag`).
pub fn files_wrote(ranges: &[(usize, usize)]) {
    #[cfg(feature = "diagnostics")]
    crate::geo_lag::files_wrote(ranges);
    #[cfg(not(feature = "diagnostics"))]
    let _ = ranges;
}

/// A DirectStorage request starts filling title memory `ranges` (its
/// destination address, or the title memory that shows its physical
/// pages), with `VICTORY_GEO_CHECK` (`crate::geo_lag`): what it writes
/// until [`file_reads_end`] is a file read's.
pub fn file_reads_begin(ranges: &[(usize, usize)]) {
    #[cfg(feature = "diagnostics")]
    crate::geo_lag::file_reads_begin(ranges);
    #[cfg(not(feature = "diagnostics"))]
    let _ = ranges;
}

/// The request of [`file_reads_begin`] is done.
pub fn file_reads_end(ranges: &[(usize, usize)]) {
    #[cfg(feature = "diagnostics")]
    crate::geo_lag::file_reads_end(ranges);
    #[cfg(not(feature = "diagnostics"))]
    let _ = ranges;
}

/// A file read into title memory `[at, at + len)` failed with `EFAULT`
/// after `done` bytes (`crate::geo_lag`).
pub fn file_read_faulted(at: usize, len: usize, done: usize) {
    #[cfg(feature = "diagnostics")]
    crate::geo_lag::file_fault(at, len, done);
    #[cfg(not(feature = "diagnostics"))]
    let _ = (at, len, done);
}

/// Whether the 64 KiB block of title memory at `address` is guarded now
/// (taken by its next write), for `crate::title_race`; `None` where the
/// guards are not bits one can look at (Windows).
#[cfg(feature = "diagnostics")]
pub(crate) fn guarded_now(address: usize) -> Option<bool> {
    #[cfg(not(windows))]
    return Some(victory_loader::linux::watch::is_guarded(address));
    #[cfg(windows)]
    {
        let _ = address;
        None
    }
}

/// `VICTORY_TEXTURE_WRITE_WAIT=1` (off unless set): title memory a
/// DirectStorage request is writing is noted from before its first byte
/// until its last ([`title_writes_begin`], [`title_writes_end`]), and the
/// pass over textures picked by index uploads no texture with memory
/// under way (`draw.rs` `heap_textures`): it looks again the next frame, and
/// the end makes its slots due. A request decodes into the title's memory
/// over tens of milliseconds, a placed texture's blocks show as they land,
/// and the runtime told of the write only at its start, so the slots were
/// due again from the next frame, often mid-write: an upload of half-
/// written BC blocks shows as multicolour noise (the mosaic faces) until a
/// later look finds the memory changed (30,000-51,000 such finds a run,
/// most 4 frames after the upload), and one whose change misses the look's
/// three 16 KiB samples stays so.
pub fn title_writes_tracked() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("VICTORY_TEXTURE_WRITE_WAIT").is_some_and(|v| v == "1");
        if on {
            tracing::info!(
                "textures picked by index: none is uploaded while a DirectStorage request writes its memory \
                 (VICTORY_TEXTURE_WRITE_WAIT)"
            );
        }
        on
    })
}

/// Title memory writes under way ([`title_writes_tracked`]): one entry per
/// range per request, removed by its end.
static UNDER_WAY: std::sync::Mutex<Vec<(usize, usize)>> = std::sync::Mutex::new(Vec::new());

/// Since the start: writes begun, ended, and uploads put off for them
/// (`draw.rs`).
pub(crate) static WRITES: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// A request begins writing title memory `ranges` (address, bytes).
pub fn title_writes_begin(ranges: &[(usize, usize)]) {
    if !title_writes_tracked() || ranges.is_empty() {
        return;
    }
    UNDER_WAY.lock().unwrap_or_else(|e| e.into_inner()).extend(ranges.iter().filter(|r| r.1 > 0));
    WRITES[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// The request that began writing `ranges` has written them (or failed):
/// they are no longer under way, and the placed textures there are due
/// again (`crate::descriptor::host::remapped`).
pub fn title_writes_end(ranges: &[(usize, usize)]) {
    if !title_writes_tracked() || ranges.is_empty() {
        return;
    }
    {
        let mut under_way = UNDER_WAY.lock().unwrap_or_else(|e| e.into_inner());
        for r in ranges.iter().filter(|r| r.1 > 0) {
            if let Some(k) = under_way.iter().position(|u| u == r) {
                under_way.swap_remove(k);
            }
        }
    }
    for &(at, len) in ranges {
        crate::descriptor::host::remapped(at, len);
    }
    WRITES[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// A request wrote title memory `ranges` it had not said it would
/// ([`title_writes_begin`]; physical pages the title mapped meanwhile):
/// the placed textures there are due again.
pub fn title_memory_written(ranges: &[(usize, usize)]) {
    if !title_writes_tracked() {
        return;
    }
    for &(at, len) in ranges {
        crate::descriptor::host::remapped(at, len);
    }
}

/// Whether a write of a request is under way anywhere in `[at, at + len)`.
pub(crate) fn being_written(at: usize, len: usize) -> bool {
    let end = at.saturating_add(len);
    overlaps(&UNDER_WAY.lock().unwrap_or_else(|e| e.into_inner()), at, end)
}

/// Whether any of `ranges` overlaps `[at, end)`. Pure, for testing.
fn overlaps(ranges: &[(usize, usize)], at: usize, end: usize) -> bool {
    ranges.iter().any(|&(s, n)| s < end && at < s.saturating_add(n))
}

/// Shaders wrote a host copy at `[at, at + len)` where title memory cannot
/// be read, and the copy-back left the copy so: the next refresh takes
/// title memory there again (its zeros), as it did when such memory
/// counted written at every asking. Linux: its blocks are no longer noted
/// absent (`victory_loader::linux::watch::forget_absent`). Windows' write
/// watch never reported uncommitted pages written: nothing changes there.
pub(crate) fn unreadable(at: usize, len: usize) {
    #[cfg(not(windows))]
    victory_loader::linux::watch::forget_absent(at, len);
    #[cfg(windows)]
    let _ = (at, len);
}

/// Held shared by a read of title memory in place, and alone by the runtime
/// while it changes what title memory shows.
///
/// The runtime does not change a mapping in one step. To unmap one page of
/// a view it unmaps the whole view and maps what stays again
/// (`xmem.rs` `unmap`), and a view it maps is a reservation until the next
/// call commits it (`map`, then `commit`). For that moment pages the title
/// never gave up are "reserved, never committed", and a thread reading
/// them in place takes an access violation: run 71 in `Layout::detile`,
/// run 74 in the hash before it, both under `Staging::refresh_now`, which
/// had asked whether the texture was all mapped and been told yes. Asking
/// cannot help; not changing the mapping while such a read is under way
/// does.
static MAPPING: std::sync::RwLock<()> = std::sync::RwLock::new(());

/// What the runtime holds while it changes what title memory shows
/// ([`title_memory_remapping`]).
pub struct Remapping(#[allow(dead_code)] std::sync::RwLockWriteGuard<'static, ()>);

/// The runtime is about to map, unmap or move physical pages of title
/// memory: until what it returns is dropped, no read of title memory in
/// place is under way and none begins ([`title_memory_reading`]). Taken
/// around the whole change, the unmapping and the mapping again.
pub fn title_memory_remapping() -> Remapping {
    Remapping(MAPPING.write().unwrap_or_else(|e| e.into_inner()))
}

/// What a read of title memory in place holds ([`title_memory_reading`]).
pub struct Reading(#[allow(dead_code)] std::sync::RwLockReadGuard<'static, ()>);

/// For reading title memory in place: until what it returns is dropped,
/// the runtime changes no mapping, so memory found mapped stays mapped.
/// Not to be taken twice by one thread, nor held across anything that
/// maps title memory.
pub fn title_memory_reading() -> Reading {
    Reading(MAPPING.read().unwrap_or_else(|e| e.into_inner()))
}

/// [`title_memory_reading`] if it can be had at once: `None` while the
/// runtime changes a mapping (or waits to), for a caller that has another
/// way to read and would rather not wait.
pub fn title_memory_reading_now() -> Option<Reading> {
    match MAPPING.try_read() {
        Ok(guard) => Some(Reading(guard)),
        Err(std::sync::TryLockError::Poisoned(e)) => Some(Reading(e.into_inner())),
        Err(std::sync::TryLockError::WouldBlock) => None,
    }
}

/// The runtime mapped or unmapped title memory `[at, at + len)`: what it
/// shows is new and read-write, so it is no longer guarded (nor known
/// unmapped).
pub fn title_memory_remapped(at: usize, len: usize) {
    // A placed texture there arrives, goes or changes with no descriptor
    // written.
    crate::descriptor::host::remapped(at, len);
    // The views the runtime told us of there are no longer what it shows.
    #[cfg(windows)]
    crate::inplace::views_gone(at, len);
    // And nothing stays in place over it.
    #[cfg(windows)]
    crate::inplace::title_memory_freeing(at, len);
    let mut g = guards();
    let range = at / BLOCK..at.saturating_add(len).div_ceil(BLOCK);
    let absent: Vec<usize> = g.absent.range(range.clone()).copied().collect();
    for block in absent {
        g.absent.remove(&block);
    }
    let blocks: Vec<usize> = g.protected.range(range).copied().collect();
    for block in blocks {
        g.protected.remove(&block);
        g.clean.remove(&block);
    }
}

/// Registers the handler that takes writes to guarded blocks, once, ahead
/// of the crash reporter's.
#[cfg(windows)]
fn install() {
    use windows_sys::Win32::Foundation::{EXCEPTION_ACCESS_VIOLATION, NTSTATUS};
    use windows_sys::Win32::System::Diagnostics::Debug::{
        AddVectoredExceptionHandler, EXCEPTION_CONTINUE_EXECUTION, EXCEPTION_CONTINUE_SEARCH,
        EXCEPTION_POINTERS,
    };
    unsafe extern "system" fn on_write(info: *mut EXCEPTION_POINTERS) -> i32 {
        // SAFETY: the system passes the exception being dispatched.
        let r = unsafe { &*(*info).ExceptionRecord };
        const WRITE: usize = 1;
        if r.ExceptionCode != EXCEPTION_ACCESS_VIOLATION as NTSTATUS
            || r.NumberParameters < 2
            || r.ExceptionInformation[0] != WRITE
        {
            return EXCEPTION_CONTINUE_SEARCH;
        }
        let at = r.ExceptionInformation[1];
        // Held across both checks: another thread may have opened the block
        // since this one faulted, and a copy may have guarded it again since
        // (then it is ours again, not read-only for some other reason).
        let mut g = guards();
        if open(&mut g, at, at + 1) {
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::GuardFaults, 1);
            return EXCEPTION_CONTINUE_EXECUTION;
        }
        if writable(at) {
            EXCEPTION_CONTINUE_EXECUTION
        } else {
            EXCEPTION_CONTINUE_SEARCH
        }
    }
    static ONCE: std::sync::Once = std::sync::Once::new();
    // SAFETY: the handler only touches our guard state and protections.
    ONCE.call_once(|| unsafe {
        AddVectoredExceptionHandler(1, Some(on_write));
    });
}

/// Whether `at` is committed read-write memory now.
#[cfg(windows)]
fn writable(at: usize) -> bool {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_READWRITE, VirtualQuery,
    };
    // SAFETY: plain data filled in by the query.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer of the right size.
    let n = unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) };
    n != 0 && info.State == MEM_COMMIT && info.Protect == PAGE_READWRITE
}

#[cfg(all(test, windows))]
mod tests {
    use super::*;
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
    };
    const MEM_WRITE_WATCH: u32 = 0x20_0000;

    #[test]
    fn written_pages_are_reported_to_every_asker() {
        // SAFETY: a fresh write-watched allocation, freed at the end.
        let p = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                4 * PAGE,
                MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
                PAGE_READWRITE,
            )
        } as usize;
        assert_ne!(p, 0);
        let (start, end) = (p, p + 4 * PAGE);
        let (_, before) = writes(start, end, false).expect("watched");
        assert!(before.is_empty());
        // SAFETY: committed pages of ours.
        unsafe { ((p + PAGE + 8) as *mut u8).write(1) };
        let (now, after) = writes(start, end, false).expect("watched");
        assert_eq!(after, [(p / PAGE + 1, now)]);
        // Another asker after the kernel's bit was cleared still sees it.
        let (later, again) = writes(p + PAGE, p + 2 * PAGE, false).expect("watched");
        assert!(later > now);
        assert_eq!(again, [(p / PAGE + 1, now)]);
        let mut plain = vec![0u8; PAGE];
        assert!(
            writes(
                plain.as_mut_ptr() as usize,
                plain.as_ptr() as usize + PAGE,
                true
            )
            .is_none()
        );
        // SAFETY: our allocation.
        unsafe { VirtualFree(p as *mut _, 0, MEM_RELEASE) };
    }

    /// A kernel read into a guarded view block fails; opened first, it
    /// lands and the block counts as written.
    #[test]
    fn kernel_reads_into_guarded_blocks_after_opening() {
        use std::io::{Read, Seek, Write};
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, FILE_MAP_WRITE, MapViewOfFile, UnmapViewOfFile,
        };
        // SAFETY: a pagefile section of two blocks, mapped read-write.
        let view = unsafe {
            let section = CreateFileMappingW(
                -1isize as _,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                (2 * BLOCK) as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, 2 * BLOCK).Value as usize
        };
        assert_ne!(view, 0);
        assert!(guard(view, view + 2 * BLOCK).is_some()); // now read-only
        let mut file = tempfile::tempfile().unwrap();
        file.write_all(b"from the disk").unwrap();
        // `ReadFile` inside: the kernel writes the view.
        let read = |file: &mut std::fs::File| {
            file.rewind().unwrap();
            // SAFETY: 13 bytes of our view, nothing else refers to them.
            let into = unsafe { std::slice::from_raw_parts_mut((view + 100) as *mut u8, 13) };
            file.read(into).is_ok_and(|n| n == 13)
        };
        assert!(
            !read(&mut file),
            "the kernel does not fault into our handler"
        );
        writing(view + 100, 13);
        assert!(read(&mut file));
        // SAFETY: the bytes just read.
        let landed = unsafe { std::slice::from_raw_parts((view + 100) as *const u8, 13) };
        assert_eq!(landed, b"from the disk");
        assert_eq!(
            guard(view, view + 2 * BLOCK),
            Some((view / PAGE..view / PAGE + 1).collect())
        );
        // SAFETY: our view.
        unsafe {
            UnmapViewOfFile(
                windows_sys::Win32::System::Memory::MEMORY_MAPPED_VIEW_ADDRESS {
                    Value: view as *mut _,
                },
            )
        };
        title_memory_remapped(view, 2 * BLOCK);
    }

    #[test]
    fn writes_in_partly_committed_view_blocks_are_reported() {
        use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, FILE_MAP_WRITE, MEMORY_MAPPED_VIEW_ADDRESS, MapViewOfFile,
            SEC_RESERVE, UnmapViewOfFile,
        };

        const SIZE: usize = 3 * BLOCK;
        struct View(MEMORY_MAPPED_VIEW_ADDRESS);
        impl Drop for View {
            fn drop(&mut self) {
                title_memory_remapped(self.0.Value as usize, SIZE);
                // SAFETY: our view is still mapped.
                unsafe { UnmapViewOfFile(self.0) };
            }
        }
        // SAFETY: a new reserved pagefile section. The view holds its own
        // reference after we close the handle, including on assertion failure.
        let view = unsafe {
            let section = CreateFileMappingW(
                INVALID_HANDLE_VALUE,
                std::ptr::null(),
                PAGE_READWRITE | SEC_RESERVE,
                0,
                SIZE as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            let view = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, SIZE);
            CloseHandle(section);
            assert!(!view.Value.is_null());
            View(view)
        };
        let start = view.0.Value as usize;
        let commit = |at: usize, len| {
            // SAFETY: these pages belong to our reserved view.
            let committed = unsafe { VirtualAlloc(at as _, len, MEM_COMMIT, PAGE_READWRITE) };
            assert_eq!(committed as usize, at);
        };
        let early = start + BLOCK + 3 * KERNEL_PAGE;
        let late = start + 2 * BLOCK + 3 * KERNEL_PAGE;
        commit(start, BLOCK);
        commit(early, KERNEL_PAGE);
        let refresh = || guard(start, start + SIZE).unwrap();
        assert_eq!(refresh(), [start / PAGE, early / PAGE, late / PAGE]);
        // The last block is still entirely reserved.
        assert!(!refresh().contains(&(late / PAGE)));

        commit(late, KERNEL_PAGE); // Ordinary commit, without a runtime mapping notification.
        for at in [early, late] {
            assert!(writable(at));
            // SAFETY: each address is inside its committed read-write page.
            unsafe { (at as *mut u8).write_volatile(1) };
        }
        assert_eq!(refresh(), [early / PAGE, late / PAGE]);
    }

    /// A range of view memory whose first block is not mapped is a view
    /// all the same: its blocks are reported once, then the ones written
    /// or mapped since.
    #[test]
    fn a_range_that_begins_in_an_unmapped_block_is_guarded() {
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, MEM_PRESERVE_PLACEHOLDER, MEM_REPLACE_PLACEHOLDER,
            MEM_RESERVE_PLACEHOLDER, MapViewOfFile3, PAGE_NOACCESS, UnmapViewOfFile2,
            VirtualAlloc2,
        };
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        // SAFETY: a fresh placeholder of three blocks and a pagefile
        // section of three; the middle block is mapped first.
        let (p, section) = unsafe {
            let p = VirtualAlloc2(
                GetCurrentProcess(),
                std::ptr::null(),
                3 * BLOCK,
                MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                PAGE_NOACCESS,
                std::ptr::null_mut(),
                0,
            ) as usize;
            assert_ne!(p, 0);
            let section = CreateFileMappingW(
                -1isize as _,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                (3 * BLOCK) as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            (p, section)
        };
        let map = |block: usize| {
            // SAFETY: splits the placeholder at the block and maps the
            // section's block there.
            let view = unsafe {
                VirtualFree(
                    (p + block * BLOCK) as *mut _,
                    BLOCK,
                    MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER,
                );
                MapViewOfFile3(
                    section,
                    GetCurrentProcess(),
                    (p + block * BLOCK) as *const _,
                    (block * BLOCK) as u64,
                    BLOCK,
                    MEM_REPLACE_PLACEHOLDER,
                    PAGE_READWRITE,
                    std::ptr::null_mut(),
                    0,
                )
            };
            assert_eq!(view.Value as usize, p + block * BLOCK);
            view
        };
        let pages = |block: usize| (p + block * BLOCK) / PAGE..(p + (block + 1) * BLOCK) / PAGE;
        let all: Vec<usize> = (0..3).flat_map(pages).collect();
        // Nothing mapped at all: a view with every block absent.
        assert!(is_view(p, p + 3 * BLOCK));
        let middle = map(1);
        title_memory_remapped(p + BLOCK, BLOCK);
        // The range begins in the placeholder, its middle block is a view.
        assert!(is_view(p, p + 3 * BLOCK));
        assert_eq!(guard(p, p + 3 * BLOCK), Some(all));
        assert_eq!(guard(p, p + 3 * BLOCK), Some(Vec::new()), "nothing written since");
        // SAFETY: inside the mapped middle block.
        unsafe { ((p + BLOCK + 8) as *mut u8).write_volatile(1) };
        assert_eq!(guard(p, p + 3 * BLOCK), Some(pages(1).collect()));
        let first = map(0);
        title_memory_remapped(p, BLOCK);
        assert_eq!(guard(p, p + 3 * BLOCK), Some(pages(0).collect()));
        assert_eq!(guard(p, p + 3 * BLOCK), Some(Vec::new()));
        // Memory of ours that is no view stays none.
        let mut local = [0u8; 16];
        let at = local.as_mut_ptr() as usize;
        assert!(!is_view(at, at + local.len()));
        // SAFETY: our views and placeholder.
        unsafe {
            UnmapViewOfFile2(GetCurrentProcess(), first, MEM_PRESERVE_PLACEHOLDER);
            UnmapViewOfFile2(GetCurrentProcess(), middle, MEM_PRESERVE_PLACEHOLDER);
            for block in 0..3 {
                VirtualFree((p + block * BLOCK) as *mut _, 0, MEM_RELEASE);
            }
            windows_sys::Win32::Foundation::CloseHandle(section);
        }
        title_memory_remapped(p, 3 * BLOCK);
    }

    /// Blocks of a placeholder between views are reported once, then not
    /// again (they cannot be guarded) until the runtime maps them.
    #[test]
    fn unmapped_blocks_are_reported_once_until_mapped() {
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, MEM_PRESERVE_PLACEHOLDER, MEM_REPLACE_PLACEHOLDER,
            MEM_RESERVE_PLACEHOLDER, MapViewOfFile3, PAGE_NOACCESS, UnmapViewOfFile2,
            VirtualAlloc2,
        };
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        // SAFETY: a fresh placeholder of three blocks and a pagefile
        // section of two; block 0 shows the section's first block, as the
        // runtime maps physical pages.
        let (p, section) = unsafe {
            let p = VirtualAlloc2(
                GetCurrentProcess(),
                std::ptr::null(),
                3 * BLOCK,
                MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                PAGE_NOACCESS,
                std::ptr::null_mut(),
                0,
            ) as usize;
            assert_ne!(p, 0);
            let section = CreateFileMappingW(
                -1isize as _,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                (2 * BLOCK) as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            (p, section)
        };
        let map = |block: usize| {
            // SAFETY: splits the placeholder at the block and maps the
            // section's block there.
            let view = unsafe {
                VirtualFree(
                    (p + block * BLOCK) as *mut _,
                    BLOCK,
                    MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER,
                );
                MapViewOfFile3(
                    section,
                    GetCurrentProcess(),
                    (p + block * BLOCK) as *const _,
                    (block * BLOCK) as u64,
                    BLOCK,
                    MEM_REPLACE_PLACEHOLDER,
                    PAGE_READWRITE,
                    std::ptr::null_mut(),
                    0,
                )
            };
            assert_eq!(view.Value as usize, p + block * BLOCK);
            view
        };
        let first = map(0);
        let pages = |block: usize| (p + block * BLOCK) / PAGE..(p + (block + 1) * BLOCK) / PAGE;
        let all: Vec<usize> = (0..3).flat_map(pages).collect();
        assert_eq!(guard(p, p + 3 * BLOCK), Some(all));
        assert_eq!(
            guard(p, p + 3 * BLOCK),
            Some(Vec::new()),
            "nothing written since"
        );
        let second = map(1);
        title_memory_remapped(p + BLOCK, BLOCK);
        assert_eq!(guard(p, p + 3 * BLOCK), Some(pages(1).collect()));
        assert_eq!(guard(p, p + 3 * BLOCK), Some(Vec::new()));
        // SAFETY: our views and placeholder.
        unsafe {
            UnmapViewOfFile2(GetCurrentProcess(), first, MEM_PRESERVE_PLACEHOLDER);
            UnmapViewOfFile2(GetCurrentProcess(), second, MEM_PRESERVE_PLACEHOLDER);
            for block in 0..3 {
                VirtualFree((p + block * BLOCK) as *mut _, 0, MEM_RELEASE);
            }
            windows_sys::Win32::Foundation::CloseHandle(section);
        }
        title_memory_remapped(p, 3 * BLOCK);
    }

    /// A write or mapping that runs past the end of the address space (a
    /// title's `fread` with a huge count) covers up to the end; the sum used
    /// to overflow. Up there no test has guarded blocks.
    #[test]
    fn ranges_past_the_address_space_end_do_not_overflow() {
        let top = usize::MAX - 16;
        writing(top, PAGE);
        title_memory_remapped(top, usize::MAX);
    }
}

/// Linux: the askings made ahead are guards of the region table, and the
/// journal answers from them as from `GetWriteWatch`'s.
#[cfg(all(test, not(windows)))]
mod linux_tests {
    use super::*;
    use victory_loader::linux::vm;

    /// The journal is one for the process: the tests here take turns.
    static TURNS: Mutex<()> = Mutex::new(());

    #[test]
    fn ranges_asked_ahead_are_answered_from_the_journal() {
        let _turn = TURNS.lock().unwrap_or_else(|e| e.into_inner());
        victory_loader::linux::signals::install();
        let base = vm::alloc(0, 8 * PAGE, vm::MEM_RESERVE | vm::MEM_COMMIT, vm::PAGE_READWRITE, vm::PAGE).unwrap();
        let first = base / PAGE;
        // Two ranges that overlap: one asking.
        ask_ahead(&[(base, base + 4 * PAGE), (base + 2 * PAGE, base + 6 * PAGE)]);
        let (now, written) = asked(base, base + 6 * PAGE).expect("asked ahead");
        assert_eq!(written, (first..first + 6).map(|p| (p, now)).collect::<Vec<_>>());
        // Answered from the journal, not asked again.
        assert_eq!(writes(base + 2 * PAGE, base + 4 * PAGE, true).map(|w| w.0), Some(now));
        // Past what was asked ahead: asked by itself, a later asking.
        let (later, rest) = writes(base + 6 * PAGE, base + 8 * PAGE, true).unwrap();
        assert!(later > now);
        assert_eq!(rest, vec![(first + 6, later), (first + 7, later)]);
        ask_ahead_done();
        // SAFETY: committed read-write; the handler takes the write.
        unsafe { ((base + PAGE + 8) as *mut u8).write_volatile(1) };
        let (again, written) = writes(base, base + 4 * PAGE, true).unwrap();
        assert!(again > later);
        assert_eq!(written, vec![(first, now), (first + 1, again), (first + 2, now), (first + 3, now)]);
        vm::free(base, 0, vm::MEM_RELEASE).unwrap();
    }

    #[test]
    fn a_page_reopened_after_the_submission_asking_is_reported_again() {
        let _turn = TURNS.lock().unwrap_or_else(|e| e.into_inner());
        victory_loader::linux::signals::install();
        let base = vm::alloc(0, 2 * PAGE, vm::MEM_RESERVE | vm::MEM_COMMIT, vm::PAGE_READWRITE, vm::PAGE).unwrap();
        let end = base + 2 * PAGE;
        ask_once(&[(base, end)]);
        let (early, _) = asked(base, end).expect("cached submission asking");
        // SAFETY: our allocation, write-watched by the installed handler.
        unsafe { ((base + PAGE + 8) as *mut u8).write_volatile(1) };
        assert!(asked(base, end).is_none());
        let (later, written) = writes(base, end, true).expect("fresh asking");
        assert!(later > early);
        assert_eq!(written, [(base / PAGE, early), (base / PAGE + 1, later)]);
        assert!(asked(base, end).is_some());
        ask_once_end();
        vm::free(base, 0, vm::MEM_RELEASE).unwrap();
    }

    /// A range asked ahead that holds a view is not answered from the
    /// journal to an asker that wants no answer for views (a texture's
    /// first question): it is told so, as before.
    #[test]
    fn views_asked_ahead_are_answered_only_to_those_that_guard_them() {
        let _turn = TURNS.lock().unwrap_or_else(|e| e.into_inner());
        victory_loader::linux::signals::install();
        let section = vm::Section::new(2 * PAGE as u64).unwrap();
        let view = vm::map_view(&section, 0, 2 * PAGE, 0, vm::PAGE_READWRITE, false).unwrap();
        ask_ahead(&[(view, view + PAGE), (view + PAGE, view + 2 * PAGE)]);
        assert!(asked(view, view + 2 * PAGE).is_some());
        assert_eq!(writes(view, view + 2 * PAGE, false), None);
        assert!(writes(view, view + 2 * PAGE, true).is_some());
        ask_ahead_done();
        vm::unmap_view(view, false).unwrap();
    }
}

#[cfg(test)]
mod mapping_tests {
    /// A write under way counts wherever it overlaps, touching ends not.
    #[test]
    fn writes_under_way_overlap_by_their_bytes() {
        let ranges = [(0x1000, 0x1000), (0x10000, 0x10000)];
        assert!(super::overlaps(&ranges, 0x1800, 0x1900));
        assert!(super::overlaps(&ranges, 0x0, 0x1001));
        assert!(!super::overlaps(&ranges, 0x2000, 0x10000));
        assert!(super::overlaps(&ranges, 0x1ffff, 0x30000));
        assert!(!super::overlaps(&ranges, 0x20000, 0x30000));
        assert!(!super::overlaps(&[], 0, usize::MAX));
    }

    use super::{title_memory_reading, title_memory_remapping};
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, mpsc};
    use std::time::Duration;

    /// A change of mapping waits for a read in place that is under way, and
    /// a read in place waits for a change of mapping.
    #[test]
    fn reads_in_place_and_remappings_wait_for_each_other() {
        // A reader holds; the change does not begin until it lets go.
        let changed = Arc::new(AtomicBool::new(false));
        let reading = title_memory_reading();
        let (began, wait) = mpsc::channel();
        let change = {
            let changed = changed.clone();
            std::thread::spawn(move || {
                began.send(()).unwrap();
                let _changing = title_memory_remapping();
                changed.store(true, Ordering::SeqCst);
            })
        };
        wait.recv().unwrap();
        std::thread::sleep(Duration::from_millis(100));
        assert!(!changed.load(Ordering::SeqCst), "the mapping changed under a read in place");
        drop(reading);
        change.join().unwrap();
        assert!(changed.load(Ordering::SeqCst));
        // A change holds; the read does not begin until it is done.
        let read = Arc::new(AtomicBool::new(false));
        let changing = title_memory_remapping();
        let (began, wait) = mpsc::channel();
        let reader = {
            let read = read.clone();
            std::thread::spawn(move || {
                began.send(()).unwrap();
                let _reading = title_memory_reading();
                read.store(true, Ordering::SeqCst);
            })
        };
        wait.recv().unwrap();
        std::thread::sleep(Duration::from_millis(100));
        assert!(!read.load(Ordering::SeqCst), "a read in place began during a change of mapping");
        drop(changing);
        reader.join().unwrap();
        assert!(read.load(Ordering::SeqCst));
    }
}

#[cfg(test)]
mod cover_tests {
    use super::Cover;

    /// The index answers as the linear scan it replaced, over random
    /// ranges added in random order (nested, equal, touching, apart), with
    /// lookups between additions, as `ask_once` makes them.
    #[test]
    fn the_index_of_askings_made_ahead_answers_as_the_scan() {
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = move |n: usize| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed % n as u64) as usize
        };
        let mut lookups = 0;
        for round in 0..2_000 {
            let span = [8, 64, 1024, 1 << 20][round % 4];
            let mut cover = Cover::new();
            let mut ranges: Vec<(usize, usize)> = Vec::new();
            for _ in 0..1 + next(60) {
                let a = next(span);
                let b = a + 1 + next(span / 4 + 1);
                ranges.push((a, b));
                cover.add(a, b);
                for _ in 0..8 {
                    let first = next(span + 8);
                    // Mostly ordinary queries; some empty or inverted.
                    let last = match next(8) {
                        0 => first,
                        1 => first.saturating_sub(1 + next(4)),
                        _ => first + 1 + next(span / 4 + 2),
                    };
                    let scan = ranges.iter().any(|&(a, b)| a <= first && last <= b);
                    assert_eq!(cover.holds(first, last), scan, "round {round}, {first}..{last} in {ranges:?}");
                    lookups += 1;
                }
                // Every range added is held.
                assert!(ranges.iter().all(|&(a, b)| cover.holds(a, b)));
                // What is kept: no range holds another, ends rise with starts.
                let kept: Vec<(usize, usize)> = cover.0.iter().map(|(&a, &b)| (a, b)).collect();
                assert!(kept.windows(2).all(|w| w[0].0 < w[1].0 && w[0].1 < w[1].1), "{kept:?}");
            }
            cover.clear();
            assert!(!cover.holds(0, 0));
        }
        assert!(lookups > 100_000);
    }

    /// With diagnostics every checked lookup (all of them in tests) is
    /// timed against the scan, and the scan's compares are counted to its
    /// first hit, not as the whole list.
    #[cfg(feature = "diagnostics")]
    #[test]
    fn checked_lookups_time_the_index_beside_the_scan() {
        use super::{index_times, Journal};
        let mut j = Journal {
            asked: 0,
            written: std::collections::BTreeMap::new(),
            found: Vec::new(),
            ahead: Vec::new(),
            ahead_all: Cover::new(),
            ahead_plain: Cover::new(),
            ahead_asked: 0,
            kept: false,
        };
        for i in 0..100 {
            j.push_ahead(i * 10, i * 10 + 5, i % 2 == 1);
        }
        index_times();
        // A hit in the first range (1 compare), a miss (100 compares).
        assert!(j.ahead_holds(1, 3, true));
        assert!(!j.ahead_holds(6, 8, true));
        let [timed, _, _, compared, _, _] = index_times();
        // Other tests may look up meanwhile: at least ours.
        assert!(timed >= 2, "{timed}");
        assert!(compared >= 101, "{compared}");
    }
}
