//! Diagnostics: where the submission copies of title memory go (which
//! ranges, how often, of what memory) and what limits their rate, logged
//! with the frame-rate line. `VICTORY_COPY_MODE=plain` copies without the
//! mapped-page guard, `none` skips the copies (both for timing only).

use std::collections::HashMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// Counters since the last line.
pub(crate) enum C {
    Submissions,
    Copies,
    CopyBytes,
    Refreshes,
    RefreshBytes,
    Skipped,
    SkippedBytes,
    Runs,
    RunUs,
    Queries,
    QueryUs,
    MoveUs,
    Unmapped,
    /// Write-watch askings and their time.
    Watches,
    WatchUs,
    /// Bytes of watched ranges checked, and of those found unchanged.
    Checked,
    Unchanged,
    /// Copies that met an unmapped page.
    Fallbacks,
    /// Writes taken by the guard on view memory.
    GuardFaults,
    /// Texture bytes detiled after a watched write; hashed; detiled after a
    /// hash change.
    TexWatched,
    TexHashed,
    TexChanged,
    /// Frames presented since the last line (what the line divides by).
    Frames,
    /// Calls of list methods that record into a host list, and the
    /// nanoseconds they took, summed over the title's recording threads.
    RecordCalls,
    RecordNs,
    /// Waiting for host pipelines being made (`pipeline::make`).
    PipelineWaitUs,
    /// Dynamic descriptor slots: tables asked for, refused (no free run),
    /// and the nanoseconds of the searches.
    DynamicAsked,
    DynamicRefused,
    DynamicNs,
    /// Marker texts for device-removed data (`HostList::note`).
    NoteNs,
    /// Ranges given to shaders (steps), their snapshots, and the bytes
    /// compared after the submission.
    GpuWrites,
    SnapshotUs,
    BackCompared,
    /// Reading around unmapped pages after a failed bulk read.
    SparseUs,
    /// Guarding view memory (part of the write-watch askings' time).
    GuardUs,
    /// Bytes copied whole because their memory is neither write-watched
    /// nor a view (`Shadow::update_free`).
    WholeBytes,
    /// Submissions with ranges shaders write (they need the GPU's results
    /// before they return).
    BackSubmissions,
    /// The title's frame waits (`frame::wait`) and the time slept in them,
    /// over all its threads.
    PaceWaits,
    PaceUs,
    /// After a present: until the title's first list call and until its
    /// first submission; and from its last submission to its next present.
    UntilRecordUs,
    UntilSubmitUs,
    TailUs,
    /// Resetting host lists (`HostList::reset`).
    ResetNs,
    /// What shaders wrote: finding the 64 KiB pieces that differ, how many
    /// do, and putting them into title memory.
    BackScanUs,
    BackDiffer,
    BackSyncUs,
    /// Texture uploads recorded, and left out as unchanged.
    TexUploads,
    TexSkipped,
    /// Held submissions a present ran although their waits were not met.
    Forced,
    /// Ranges named through unordered access views by shaders that cannot
    /// store to buffers, not given to shaders as written, and their bytes.
    GpuWritesLeftOut,
    GpuWritesLeftOutBytes,
    /// Waits for memory values looked at (`list::ValueWait::met`) and the
    /// nanoseconds the looks took, on every thread.
    WaitChecks,
    WaitCheckNs,
    /// Host lists made (`Host::new_list`: for the lists a queue holds and
    /// for the parts of lists cut at waits) and the nanoseconds that took.
    HostLists,
    HostListNs,
    /// Parts of held submissions that ran while the part behind them could
    /// have run with them (its waits were met already).
    PartsTogether,
    /// Microseconds of the copies counted in `WholeBytes`.
    WholeUs,
    /// Submissions by how long the card was waited for (under 2 ms, 2-8,
    /// 8-32, longer), and the microseconds waited in each class.
    CardUnder2,
    Card2To8,
    Card8To32,
    CardOver32,
    CardUnder2Us,
    Card2To8Us,
    Card8To32Us,
    CardOver32Us,
    /// Submissions that hand nothing back to the title (no range shaders
    /// write, no value written when done), and the microseconds the card
    /// was waited for them.
    NothingBack,
    NothingBackUs,
    /// Waits for every earlier shader write recorded into host lists: for
    /// the title's barrier groups, for its barriers on buffers, and the
    /// indirect commands bounded (each a dispatch of ours between two such
    /// waits).
    WaitsForGroups,
    WaitsForBuffers,
    IndirectBounded,
    /// Of the clamps' waits for every earlier shader write, the ones left
    /// out before the pass (the list had waited since its last write) and
    /// after it (`crate::indirect`, `VICTORY_CLAMP_WAITS`); the scratch
    /// buffer's moves made as enhanced barriers of their stages
    /// (`VICTORY_CLAMP_SYNC=1`); and windows of indirect records opened
    /// where the title jumped along their step (`VICTORY_WINDOW_JUMPS=1`).
    ClampWaitsBeforeLeftOut,
    ClampWaitsAfterLeftOut,
    ClampNarrowMoves,
    WindowJumps,
    /// Bytes of blocks with nothing to read (reserved, placeholders, not
    /// mapped) that the write-watch askings left out, the copies holding
    /// their zeros already (Linux: `victory_loader::linux::watch::absent`);
    /// before, every asking reported them written and every refresh read
    /// around them (the "fallbacks", "sparse reads" and "MB unmapped").
    AbsentBytes,
    /// Of the write-watch askings, those made ahead for a submission
    /// (`crate::watch::ask_ahead`, `ask_once`; on Linux a guard of the
    /// region table, as the others).
    AheadWatches,
    /// Bytes of refreshes found current only through what a copy holds of
    /// a page in part (`crate::shadow::Held`): copied again at every
    /// refresh before.
    PartsHeld,
    /// Submissions of no host lists, skipped (`Host::submit`).
    EmptySubmissions,
    /// Bytes of write-watched textures found written whose written blocks
    /// held the bytes they were detiled from (left as they were,
    /// `crate::texture::block_hashes`), and the bytes of blocks hashed.
    TexSame,
    TexSameHashed,
}
const COUNTERS: usize = 80;
static COUNT: [AtomicU64; COUNTERS] = [const { AtomicU64::new(0) }; COUNTERS];

pub(crate) fn add(c: C, n: u64) {
    COUNT[c as usize].fetch_add(n, Relaxed);
}

/// How copies run: 0 guarded (as always), 1 plain, 2 not at all.
pub(crate) fn mode() -> u8 {
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("VICTORY_COPY_MODE").as_deref() {
        Ok("plain") => 1,
        Ok("none") => 2,
        _ => 0,
    })
}

/// Per source range (start, length): copies, bytes, microseconds, memory type.
type Ranges = HashMap<(usize, usize), (u64, u64, u64, u32)>;
static RANGES: Mutex<Option<Ranges>> = Mutex::new(None);

/// Per range copied whole because its memory is not watched (start,
/// length): copies and microseconds.
static WHOLE: Mutex<Option<HashMap<(usize, usize), (u64, u64)>>> = Mutex::new(None);

/// `len` bytes at `src`, memory that is not watched, were copied whole in
/// `us`.
pub(crate) fn whole(src: usize, len: usize, us: u64) {
    add(C::WholeUs, us);
    let mut map = WHOLE.lock().unwrap_or_else(|e| e.into_inner());
    let e = map.get_or_insert_with(HashMap::new).entry((src, len)).or_insert((0, 0));
    e.0 += 1;
    e.1 += us;
}

/// The longest wait for the card since the last line: microseconds, and
/// what ran (lists and pipelines).
static LONGEST: Mutex<(u64, String)> = Mutex::new((0, String::new()));

/// The waits for the card since the last line by what ran (lists and
/// pipelines): how many, and their microseconds.
static WAITS_BY_WORK: Mutex<Option<HashMap<String, (u64, u64)>>> = Mutex::new(None);

/// With `VICTORY_GPU_TIMING`: the commands' time on the card since the last
/// line by what they ran (a pipeline, or the kind of command): how many,
/// their microseconds, and the longest one's.
static COMMANDS_BY_WORK: Mutex<Option<HashMap<String, (u64, u64, u64)>>> = Mutex::new(None);

/// A command took `ms` on the card (timing run). `op` is its note: the
/// kind and size first, then the pipeline in brackets, then what it binds.
pub(crate) fn command_took(op: &str, ms: f64) {
    let us = (ms * 1e3) as u64;
    let mut by = COMMANDS_BY_WORK.lock().unwrap_or_else(|e| e.into_inner());
    let e = by.get_or_insert_with(HashMap::new).entry(command_key(op)).or_insert((0, 0, 0));
    e.0 += 1;
    e.1 += us;
    e.2 = e.2.max(us);
}

/// What a command's note is summed under: its pipeline (`[compute ...]`,
/// `[mesh ..., pixel ...]`) with the command's first word, or without a
/// pipeline its first two words.
fn command_key(op: &str) -> String {
    let head = op.split(" | ").next().unwrap_or(op);
    let word = head.split(' ').next().unwrap_or("");
    match (head.find('['), head.find(']')) {
        (Some(a), Some(b)) if a < b => format!("{word} {}", &head[a..=b]),
        _ => head.split(' ').take(2).collect::<Vec<_>>().join(" "),
    }
}

/// The card was waited for `us` for a submission; `what` names it if it is
/// the longest since the last line.
pub(crate) fn card_waited(us: u64, what: impl FnOnce() -> String) {
    let (n, t) = match us {
        0..2_000 => (C::CardUnder2, C::CardUnder2Us),
        2_000..8_000 => (C::Card2To8, C::Card2To8Us),
        8_000..32_000 => (C::Card8To32, C::Card8To32Us),
        _ => (C::CardOver32, C::CardOver32Us),
    };
    add(n, 1);
    add(t, us);
    // Every submission is named (some forty a frame): the same lists run
    // every frame, and the eight longest waits of a line were one list
    // eight times.
    let text = what();
    {
        let mut by = WAITS_BY_WORK.lock().unwrap_or_else(|e| e.into_inner());
        let e = by.get_or_insert_with(HashMap::new).entry(text.clone()).or_insert((0, 0));
        e.0 += 1;
        e.1 += us;
    }
    let mut longest = LONGEST.lock().unwrap_or_else(|e| e.into_inner());
    if us > longest.0 {
        *longest = (us, text);
    }
}

/// Whether an experiment on barriers is on (`VICTORY_BARRIER_TEST`): bit 0
/// for `groups` (the title's barrier groups record no wait for earlier
/// shader writes), bit 1 for `indirect` (the pass that bounds an indirect
/// command runs without its two such waits; its state changes stay), both
/// bits for `both`. For timing only: without the waits a shader may read
/// what another has not finished writing.
pub(crate) fn barrier_test() -> u8 {
    static TEST: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *TEST.get_or_init(|| match std::env::var("VICTORY_BARRIER_TEST").as_deref() {
        Ok("groups") => 1,
        Ok("indirect") => 2,
        Ok("both") => 3,
        _ => 0,
    })
}

/// Per range compared after a submission (start, length): times, and the
/// bytes of it written back to the title.
static COMPARED: Mutex<Option<HashMap<(usize, usize), (u64, u64)>>> = Mutex::new(None);

/// `len` bytes at `src` were compared after a submission and `written` of
/// them put back into title memory.
pub(crate) fn compared(src: usize, len: usize, written: usize) {
    let mut map = COMPARED.lock().unwrap_or_else(|e| e.into_inner());
    let e = map.get_or_insert_with(HashMap::new).entry((src, len)).or_insert((0, 0));
    e.0 += 1;
    e.1 += written as u64;
}

/// What one declared range (or a joined range of the line, marked) made
/// settles do since the last line, by reason (title memory changed under
/// shader writes; else read): settles, microseconds they waited, bytes of
/// the reads that met it, and the kinds of those reads (bits: 1 a buffer
/// copy, 2 a fill of upload memory, 4 a texture, 8 a refresh).
#[derive(Default, Clone, Copy, Debug, PartialEq)]
struct Cause {
    settles: u64,
    us: u64,
    read: u64,
    kinds: u8,
}

/// Key: (changed under shader writes, from, to, a joined range).
static CAUSES: Mutex<Option<HashMap<(bool, usize, usize, bool), Cause>>> = Mutex::new(None);

/// Of a declared range of a copy in the card's memory, since the last
/// line: times its compare ran, its pieces in them and the pieces found
/// written; times it was fetched whole, not compared, and its pieces in
/// them; and whether these are the sums of the declared ranges inside the
/// range asked about ([`card_seen`]), not its own.
#[derive(Default, Clone, Copy, Debug, PartialEq)]
struct CardSeen {
    compared: u64,
    pieces: u64,
    written: u64,
    whole: u64,
    whole_pieces: u64,
    within: bool,
}

/// [`CardSeen`] by the range as a flight declared it.
static CARD_DECLARED: Mutex<Option<HashMap<(usize, usize), CardSeen>>> = Mutex::new(None);

/// A settle for title memory changed under shader writes (`stale`) or
/// read waited `us` on each of `causes` ([`crate::host`]'s `causes_of`);
/// `read` is the kind (0 copy, 1 fill, 2 texture, 3 refresh) and bytes of
/// what met them.
pub(crate) fn settled_by(stale: bool, causes: &[((usize, usize), bool)], read: (u8, u64), us: u64) {
    let mut map = CAUSES.lock().unwrap_or_else(|e| e.into_inner());
    let map = map.get_or_insert_with(HashMap::new);
    for &((from, to), joined) in causes {
        let e = map.entry((stale, from, to, joined)).or_default();
        e.settles += 1;
        e.us += us;
        e.read += read.1;
        e.kinds |= 1 << read.0.min(3);
    }
}

/// A declared range of a copy in the card's memory came back: `pieces`
/// pieces, `written` of them found written by its compare, or `None`: not
/// compared, fetched whole.
pub(crate) fn card_declared(declared: (usize, usize), pieces: u64, written: Option<u64>) {
    let mut map = CARD_DECLARED.lock().unwrap_or_else(|e| e.into_inner());
    let e = map.get_or_insert_with(HashMap::new).entry(declared).or_default();
    match written {
        Some(written) => {
            e.compared += 1;
            e.pieces += pieces;
            e.written += written;
        }
        None => {
            e.whole += 1;
            e.whole_pieces += pieces;
        }
    }
}

/// What came back of `[from, to)`: as declared so, else the sum of the
/// declared ranges inside it (a joined range of the line), marked.
fn card_seen(card: &HashMap<(usize, usize), CardSeen>, from: usize, to: usize) -> Option<CardSeen> {
    if let Some(seen) = card.get(&(from, to)) {
        return Some(*seen);
    }
    card.iter().filter(|((a, b), _)| from <= *a && *b <= to).fold(None, |acc, (_, s)| {
        let a = acc.unwrap_or(CardSeen { within: true, ..CardSeen::default() });
        Some(CardSeen {
            compared: a.compared + s.compared,
            pieces: a.pieces + s.pieces,
            written: a.written + s.written,
            whole: a.whole + s.whole,
            whole_pieces: a.whole_pieces + s.whole_pieces,
            within: true,
        })
    })
}

/// The `n` causes first by settles and the `n` first by wait (ties by
/// address, so the lines do not change with the map's order).
fn top_causes<K: Copy + Ord>(causes: &[(K, Cause)], n: usize) -> (Vec<(K, Cause)>, Vec<(K, Cause)>) {
    let mut by_count = causes.to_vec();
    by_count.sort_by(|a, b| b.1.settles.cmp(&a.1.settles).then(b.1.us.cmp(&a.1.us)).then(a.0.cmp(&b.0)));
    by_count.truncate(n);
    let mut by_wait = causes.to_vec();
    by_wait.sort_by(|a, b| b.1.us.cmp(&a.1.us).then(b.1.settles.cmp(&a.1.settles)).then(a.0.cmp(&b.0)));
    by_wait.truncate(n);
    (by_count, by_wait)
}

/// How much of a declared range of `declared` bytes was found written per
/// landing: from the compares of copies in the card's memory, else from
/// the PC copies' compares of the spans holding it (times, span bytes,
/// written bytes); "coarse" under a tenth. Landings of the card's copies
/// fetched whole say nothing of it, and are said apart.
fn written_text(declared: u64, card: Option<CardSeen>, pc: Option<(u64, u64, u64)>) -> String {
    let verdict = |share: f64| if share < 0.1 { "coarse" } else { "tight" };
    let card = card.unwrap_or_default();
    let within = if card.within { "of the declared ranges inside it: " } else { "" };
    let whole = format!(
        "not compared (fetched whole {}x, {:.1} pieces each)",
        card.whole,
        card.whole_pieces as f64 / card.whole.max(1) as f64
    );
    if card.compared > 0 && card.pieces > 0 {
        let share = card.written as f64 / card.pieces as f64;
        let n = card.compared as f64;
        return format!(
            "{within}{:.1} of its {:.1} pieces found written a landing compared ({:.0}%, {}){}",
            card.written as f64 / n,
            card.pieces as f64 / n,
            100.0 * share,
            verdict(share),
            if card.whole > 0 { format!("; {whole}") } else { String::new() }
        );
    }
    if let Some((n, span, written)) = pc
        && n > 0
        && span > 0
    {
        let share = written as f64 / span as f64;
        return format!(
            "{} bytes a landing found written in the {} bytes compared around it ({:.1}%, {}; declared {declared})",
            written / n,
            span / n,
            100.0 * share,
            verdict(share)
        );
    }
    if card.whole > 0 {
        return format!("{within}{whole}");
    }
    "written bytes not known (no landing of it seen)".to_owned()
}

/// The kinds of reads of a [`Cause`], in words.
fn kinds_text(kinds: u8) -> String {
    let names = ["buffer copies", "fills of upload memory", "textures", "refreshes"];
    let text: Vec<&str> = (0..4).filter(|i| kinds & (1 << i) != 0).map(|i| names[i]).collect();
    text.join(" and ")
}

/// The lines of the settles' causes since the last line, from
/// [`CAUSES`], [`CARD_DECLARED`] and `compared` (the PC copies' compares:
/// (start, length) and (times, written bytes)).
fn log_causes(frames: f64, compared: &[((usize, usize), (u64, u64))]) {
    let causes = CAUSES.lock().unwrap_or_else(|e| e.into_inner()).take().unwrap_or_default();
    let card = CARD_DECLARED.lock().unwrap_or_else(|e| e.into_inner()).take().unwrap_or_default();
    for (stale, reason) in [(false, "title memory read"), (true, "title memory changed under shader writes")] {
        let these: Vec<((usize, usize, bool), Cause)> =
            causes.iter().filter(|(k, _)| k.0 == stale).map(|(k, c)| ((k.1, k.2, k.3), *c)).collect();
        if these.is_empty() {
            continue;
        }
        let item = |&((from, to, joined), c): &((usize, usize, bool), Cause)| {
            let pc = compared
                .iter()
                .filter(|((start, len), _)| *start <= from && to <= start + len)
                .fold(None, |acc: Option<(u64, u64, u64)>, ((_, len), (n, written))| {
                    let (a, b, w) = acc.unwrap_or_default();
                    Some((a + n, b + *len as u64 * n, w + written))
                });
            format!(
                "{from:#x}+{:#x}{} ({:.2} MB) {:.2}x {:.1} ms, met by {:.2} MB of {}, {}",
                to - from,
                if joined { " (joined; its flights were being landed)" } else { "" },
                (to - from) as f64 / 1e6,
                c.settles as f64 / frames,
                c.us as f64 / 1e3 / frames,
                c.read as f64 / 1e6 / c.settles.max(1) as f64,
                kinds_text(c.kinds),
                written_text((to - from) as u64, card_seen(&card, from, to), pc)
            )
        };
        let (by_count, by_wait) = top_causes(&these, 8);
        tracing::info!(
            "  settles for {reason} by the ranges flights declared they may write, per frame ({} ranges; a settle counts \
             for each range it waited on), the most often: {}",
            these.len(),
            by_count.iter().map(item).collect::<Vec<_>>().join("; ")
        );
        tracing::info!(
            "  settles for {reason} by the ranges flights declared they may write, per frame, the longest waited on: {}",
            by_wait.iter().map(item).collect::<Vec<_>>().join("; ")
        );
    }
}

/// A copy of `len` bytes from `src` (memory type `kind`) took `us`.
pub(crate) fn range(src: usize, len: usize, us: u64, kind: u32) {
    let mut map = RANGES.lock().unwrap_or_else(|e| e.into_inner());
    let e = map
        .get_or_insert_with(HashMap::new)
        .entry((src, len))
        .or_insert((0, 0, 0, kind));
    e.0 += 1;
    e.1 += len as u64;
    e.2 += us;
}

/// Our own allocations alive now, by size of block (under 4 KiB, to 64 KiB,
/// to 1 MiB, larger): bytes, then blocks. "Our own" is the Rust code of
/// every crate in the process: in diagnostics builds [`Counting`] stands in
/// front of the system's heap. The memory map's "process heap segments"
/// hold the blocks under about half a megabyte of ours, of the graphics
/// runtime and of the driver alike (3.5 GB in run 60's gameplay, growing by
/// some 2 MB a frame, and nothing said whose): this says which part is
/// ours. Bigger blocks are allocations of their own in the map.
static OWN: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];

/// The class of [`OWN`] a block of `size` bytes counts in.
fn block_class(size: usize) -> usize {
    match size {
        0..0x1000 => 0,
        0x1000..0x1_0000 => 1,
        0x1_0000..0x10_0000 => 2,
        _ => 3,
    }
}

fn own(size: usize, made: bool) {
    let class = block_class(size);
    if made {
        OWN[class].fetch_add(size as u64, Relaxed);
        OWN[4 + class].fetch_add(1, Relaxed);
    } else {
        OWN[class].fetch_sub(size as u64, Relaxed);
        OWN[4 + class].fetch_sub(1, Relaxed);
    }
}

/// Our own blocks of [`BIG`] bytes and more alive now: where each is (0:
/// none) and its bytes. The memory map lists the process's big allocations
/// by size without saying whose they are (run 65: one of 544 MB, one of
/// 401 MB, two of 174 MB, two of 115 MB); the sizes here say which of them
/// are ours.
static BIG_AT: [std::sync::atomic::AtomicUsize; 64] = [const { std::sync::atomic::AtomicUsize::new(0) }; 64];
static BIG_BYTES: [AtomicU64; 64] = [const { AtomicU64::new(0) }; 64];
const BIG: usize = 32 << 20;

/// A block of [`BIG`] bytes or more was made at `at`, or released there.
fn big(at: *mut u8, size: usize, made: bool) {
    if size < BIG {
        return;
    }
    for (place, bytes) in BIG_AT.iter().zip(&BIG_BYTES) {
        if made {
            if place.compare_exchange(0, at as usize, Relaxed, Relaxed).is_ok() {
                bytes.store(size as u64, Relaxed);
                return;
            }
        } else if place.load(Relaxed) == at as usize {
            bytes.store(0, Relaxed);
            place.store(0, Relaxed);
            return;
        }
    }
}

/// The sizes of our own big blocks alive, largest first, in MB.
fn big_blocks() -> String {
    let mut sizes: Vec<u64> = BIG_BYTES.iter().map(|b| b.load(Relaxed)).filter(|&b| b != 0).collect();
    sizes.sort_unstable_by(|a, b| b.cmp(a));
    let text: Vec<String> = sizes.iter().map(|b| format!("{:.2}", *b as f64 / (1 << 20) as f64)).collect();
    if text.is_empty() { "none".into() } else { text.join(", ") }
}

/// The system's allocator with every block counted in [`OWN`] (two atomic
/// additions per allocation and per release: diagnostics builds only).
struct Counting;

// SAFETY: every call goes to the system's allocator unchanged; only
// counters are kept beside it.
unsafe impl std::alloc::GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: std::alloc::Layout) -> *mut u8 {
        // SAFETY: the caller's contract, passed on.
        let at = unsafe { std::alloc::System.alloc(layout) };
        if !at.is_null() {
            own(layout.size(), true);
            big(at, layout.size(), true);
        }
        at
    }

    unsafe fn alloc_zeroed(&self, layout: std::alloc::Layout) -> *mut u8 {
        // SAFETY: the caller's contract, passed on.
        let at = unsafe { std::alloc::System.alloc_zeroed(layout) };
        if !at.is_null() {
            own(layout.size(), true);
            big(at, layout.size(), true);
        }
        at
    }

    unsafe fn dealloc(&self, at: *mut u8, layout: std::alloc::Layout) {
        own(layout.size(), false);
        big(at, layout.size(), false);
        // SAFETY: the caller's contract, passed on.
        unsafe { std::alloc::System.dealloc(at, layout) };
    }

    unsafe fn realloc(&self, at: *mut u8, layout: std::alloc::Layout, size: usize) -> *mut u8 {
        // SAFETY: the caller's contract, passed on.
        let moved = unsafe { std::alloc::System.realloc(at, layout, size) };
        if !moved.is_null() {
            own(layout.size(), false);
            own(size, true);
            big(at, layout.size(), false);
            big(moved, size, true);
        }
        moved
    }
}

#[global_allocator]
static HEAP: Counting = Counting;

#[cfg(test)]
mod command_tests {
    /// Commands are summed by pipeline and first word; those without a
    /// pipeline by their first two words.
    #[test]
    fn commands_are_named_by_their_pipeline() {
        use super::command_key;
        assert_eq!(
            command_key("dispatch 182x1x1 [compute 24f989b98dcb03f0] | 24f989b98dcb03f0: u4=0xa6b080 [heap 341380: x]"),
            "dispatch [compute 24f989b98dcb03f0]"
        );
        assert_eq!(
            command_key("indirect kind 10 max 1 at 0xd9358fce0 [mesh 0750cb2d975c7563, pixel 085d374c5a795549] | t"),
            "indirect [mesh 0750cb2d975c7563, pixel 085d374c5a795549]"
        );
        assert_eq!(command_key("texture upload 0x271b61c28b0 (2048x2048x1 f99 mips 10) sub 0"), "texture upload");
        assert_eq!(command_key("alias copy of 0x26f66aca780 into 0x26fbdc93890"), "alias copy");
    }
}

#[cfg(test)]
mod cause_tests {
    use super::{Cause, CardSeen, card_seen, kinds_text, top_causes, written_text};
    use std::collections::HashMap;

    /// The settles' causes are listed by count and by wait, ties by range.
    #[test]
    fn causes_are_ranked_by_count_and_by_wait() {
        let c = |settles, us| Cause { settles, us, read: 0, kinds: 0 };
        let causes = [((30, 40), c(5, 100)), ((10, 20), c(5, 100)), ((50, 60), c(1, 900)), ((70, 80), c(2, 50))];
        let (by_count, by_wait) = top_causes(&causes, 3);
        let ranges = |v: &[((u32, u32), Cause)]| v.iter().map(|x| x.0).collect::<Vec<_>>();
        assert_eq!(ranges(&by_count), [(10, 20), (30, 40), (70, 80)]);
        assert_eq!(ranges(&by_wait), [(50, 60), (10, 20), (30, 40)]);
    }

    /// What was found written of a declared range says whether it was
    /// declared coarsely: under a tenth is coarse.
    #[test]
    fn written_shares_tell_coarse_declarations() {
        let compared = CardSeen { compared: 2, pieces: 32, written: 2, ..CardSeen::default() };
        assert_eq!(
            written_text(1 << 20, Some(compared), None),
            "1.0 of its 16.0 pieces found written a landing compared (6%, coarse)"
        );
        // Fetched whole: nothing known of what was written, no verdict.
        let whole = CardSeen { whole: 2, whole_pieces: 32, ..CardSeen::default() };
        assert_eq!(written_text(1 << 20, Some(whole), None), "not compared (fetched whole 2x, 16.0 pieces each)");
        assert_eq!(
            written_text(1 << 20, Some(CardSeen { whole: 1, whole_pieces: 8, ..compared }), None),
            "1.0 of its 16.0 pieces found written a landing compared (6%, coarse); not compared (fetched whole 1x, 8.0 \
             pieces each)"
        );
        // A PC compare of the span says more than a fetch whole.
        assert!(written_text(4096, Some(whole), Some((4, 16384, 8192))).starts_with("2048 bytes"));
        assert_eq!(
            written_text(4096, None, Some((4, 16384, 8192))),
            "2048 bytes a landing found written in the 4096 bytes compared around it (50.0%, tight; declared 4096)"
        );
        assert_eq!(written_text(4096, None, None), "written bytes not known (no landing of it seen)");
        assert_eq!(kinds_text(0b0110), "fills of upload memory and textures");
    }

    /// A range is found as declared, else as the sum of the declared
    /// ranges inside it (a joined range), marked; ranges only touching it
    /// do not count.
    #[test]
    fn card_landings_are_found_by_range_or_inside_it() {
        let seen = |compared, pieces, written| CardSeen { compared, pieces, written, ..CardSeen::default() };
        let card: HashMap<(usize, usize), CardSeen> =
            [((100, 200), seen(1, 4, 1)), ((200, 300), seen(2, 6, 3)), ((250, 400), seen(1, 9, 9))].into_iter().collect();
        assert_eq!(card_seen(&card, 100, 200), Some(seen(1, 4, 1)));
        assert_eq!(card_seen(&card, 100, 300), Some(CardSeen { within: true, ..seen(3, 10, 4) }));
        assert_eq!(card_seen(&card, 120, 180), None);
        assert!(written_text(1, card_seen(&card, 100, 300), None).starts_with("of the declared ranges inside it: 1.3 of"));
    }
}

#[cfg(test)]
mod own_tests {
    use super::{OWN, block_class};
    use std::sync::atomic::Ordering::Relaxed;

    #[test]
    fn blocks_count_in_their_size_class() {
        assert_eq!(block_class(0), 0);
        assert_eq!(block_class(4095), 0);
        assert_eq!(block_class(4096), 1);
        assert_eq!(block_class(65535), 1);
        assert_eq!(block_class(65536), 2);
        assert_eq!(block_class((1 << 20) - 1), 2);
        assert_eq!(block_class(1 << 20), 3);
    }

    /// A block of 32 MiB or more is listed by its size while it lives.
    #[test]
    fn big_blocks_are_listed_while_they_live() {
        let size = (48usize << 20) + 4096;
        let listed = |at: usize| {
            super::BIG_AT
                .iter()
                .zip(&super::BIG_BYTES)
                .any(|(place, bytes)| place.load(Relaxed) == at && bytes.load(Relaxed) == size as u64)
        };
        let block = vec![0u8; size];
        let at = block.as_ptr() as usize;
        assert!(listed(at));
        assert!(super::big_blocks().contains("48.00"));
        drop(block);
        assert!(!listed(at));
    }

    /// A big block shows in the counters while it lives (other tests
    /// allocate small blocks meanwhile: only the big class is looked at,
    /// and only for at least this block).
    #[test]
    fn a_block_is_counted_while_it_lives() {
        let block = vec![1u8; 8 << 20];
        assert!(OWN[3].load(Relaxed) >= 8 << 20);
        assert!(OWN[7].load(Relaxed) >= 1);
        drop(block);
        assert!(OWN[7].load(Relaxed) < u64::MAX / 2, "no count below zero");
    }
}

/// The process's memory in bytes: in physical memory, and committed
/// (private bytes).
#[cfg(not(windows))]
fn process_memory() -> (u64, u64) {
    crate::linux::process_memory()
}

/// The PC's memory in bytes: physical memory free, and what is left to
/// commit.
#[cfg(not(windows))]
fn system_memory() -> (u64, u64) {
    crate::linux::system_memory()
}

/// Linux: the address space is not walked (the region table is the
/// loader's; `/proc/self/maps` would be the source).
// shortcut: no memory map line on Linux.
#[cfg(not(windows))]
fn log_memory_map() {}

#[cfg(windows)]
fn process_memory() -> (u64, u64) {
    use windows_sys::Win32::System::ProcessStatus::{
        K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut c = PROCESS_MEMORY_COUNTERS {
        cb: size_of::<PROCESS_MEMORY_COUNTERS>() as u32,
        ..Default::default()
    };
    // SAFETY: our own process and a sized structure.
    unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.cb) };
    (c.WorkingSetSize as u64, c.PagefileUsage as u64)
}

/// The PC's memory in bytes: physical memory free, and what is left to
/// commit.
#[cfg(windows)]
fn system_memory() -> (u64, u64) {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    // SAFETY: plain data the call fills in.
    let mut m: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    m.dwLength = size_of::<MEMORYSTATUSEX>() as u32;
    // SAFETY: a sized structure.
    unsafe { GlobalMemoryStatusEx(&mut m) };
    (m.ullAvailPhys, m.ullAvailPageFile)
}

/// Whether the address space is walked for the memory map line
/// ([`log_memory_map`]). On by default (this module is in diagnostics
/// builds only); `VICTORY_MEMORY_MAP=0` leaves the walk out.
fn memory_map() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_MEMORY_MAP").is_none_or(|v| v != "0"))
}

/// Asks which of the pages in `asked` (address, answer) are in physical
/// memory and adds the bytes each stands for (kind, bytes) to its kind.
#[cfg(windows)]
fn in_memory(asked: &mut Vec<[usize; 2]>, stands: &mut Vec<(usize, u64)>, present: &mut [u64; 10]) {
    use windows_sys::Win32::System::ProcessStatus::K32QueryWorkingSetEx;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    // SAFETY: our own process; `asked` holds that many entries of two
    // words each, as the call fills them in.
    let ok = unsafe {
        K32QueryWorkingSetEx(GetCurrentProcess(), asked.as_mut_ptr().cast(), (asked.len() * 16) as u32)
    } != 0;
    if ok {
        for (a, &(kind, bytes)) in asked.iter().zip(stands.iter()) {
            // Bit 0 of the answer: the page is in the process's memory.
            if a[1] & 1 != 0 {
                present[kind] += bytes;
            }
        }
    }
    asked.clear();
    stands.clear();
}

/// Logs what the process has committed by kind, from a walk of its address
/// space, and how much of each kind is in physical memory (one page in
/// sixteen is asked about). The kinds tell the title's own memory from
/// ours: the title's heaps and page views lie at console addresses (below
/// 1 TiB), everything the host allocates lies far above. Run 30, seen
/// from outside at 18.0 GB private: 4.6 GB the title's heaps, 2.6 GB in
/// 162 segments of the process heap, 2.7 GB in 707 allocations of 4 MiB
/// (windows of title memory), 0.46 GB the pipeline library's file; mapped
/// and so not private: 6.2 GB the title's page pool, 2.0 GB the driver's
/// shader cache file.
/// shortcut: the walk takes about 0.6 s on a thread of its own, and a
/// query of a region of gigabytes holds up other threads' memory calls
/// for its length (89 ms for the 6.2 GB pool), so it runs with every
/// sixth memory line only.
#[cfg(windows)]
fn log_memory_map() {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_FREE, MEM_IMAGE, MEM_MAPPED, MEMORY_BASIC_INFORMATION, PAGE_WRITECOMBINE,
        VirtualQuery,
    };
    const KINDS: [&str; 10] = [
        "the title's heaps (private, console addresses)",
        "views of the title's pages (mapped, console addresses)",
        "the title's page pool (mapped, 1 GB and more)",
        "process heap segments (private, 15.8 MB each)",
        "windows of title memory and other 4 MiB allocations",
        "write-combined (buffers shared with the card)",
        "other private allocations of 1 MB and more",
        "other private allocations under 1 MB",
        "files and other mappings at host addresses",
        "programs and libraries",
    ];
    /// Console addresses lie below this.
    const HOST: usize = 1 << 40;
    /// One page asked about stands for this much.
    const STEP: usize = 64 << 10;
    let started = std::time::Instant::now();
    // Allocation, start, bytes, committed, type, protection.
    type Region = (usize, usize, usize, bool, u32, u32);
    let mut regions: Vec<Region> = Vec::new();
    let mut at = 0usize;
    loop {
        // SAFETY: plain data filled in by the query.
        let mut m: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a valid out pointer of the right size.
        if unsafe { VirtualQuery(at as *const _, &mut m, size_of_val(&m)) } == 0 {
            break;
        }
        if m.State != MEM_FREE {
            regions.push((
                m.AllocationBase as usize,
                m.BaseAddress as usize,
                m.RegionSize,
                m.State == MEM_COMMIT,
                m.Type,
                m.Protect,
            ));
        }
        let next = (m.BaseAddress as usize).saturating_add(m.RegionSize);
        if next <= at {
            break;
        }
        at = next;
    }
    // Each allocation's whole size, reserved parts included.
    let mut whole: HashMap<usize, usize> = HashMap::new();
    for r in &regions {
        *whole.entry(r.0).or_default() += r.2;
    }
    let kind = |r: &Region| -> usize {
        let size = whole.get(&r.0).copied().unwrap_or(0);
        let console = r.0 < HOST;
        if r.4 == MEM_IMAGE {
            9
        } else if r.4 == MEM_MAPPED {
            match (console, size >= 1 << 30) {
                (false, _) => 8,
                (true, true) => 2,
                (true, false) => 1,
            }
        } else if console {
            0
        } else if size == 0xfd_0000 {
            3
        } else if size == 4 << 20 {
            4
        } else if r.5 & PAGE_WRITECOMBINE != 0 {
            5
        } else if size >= 1 << 20 {
            6
        } else {
            7
        }
    };
    let mut committed = [0u64; 10];
    let mut present = [0u64; 10];
    let mut asked: Vec<[usize; 2]> = Vec::with_capacity(4096);
    let mut stands: Vec<(usize, u64)> = Vec::with_capacity(4096);
    for r in regions.iter().filter(|r| r.3) {
        let k = kind(r);
        committed[k] += r.2 as u64;
        let mut offset = 0;
        while offset < r.2 {
            asked.push([r.1 + offset, 0]);
            stands.push((k, STEP.min(r.2 - offset) as u64));
            if asked.len() == 4096 {
                in_memory(&mut asked, &mut stands, &mut present);
            }
            offset += STEP;
        }
    }
    if !asked.is_empty() {
        in_memory(&mut asked, &mut stands, &mut present);
    }
    let text: Vec<String> = (0..KINDS.len())
        .filter(|&k| committed[k] > 0)
        .map(|k| format!("{} {} MB ({} MB in memory)", KINDS[k], committed[k] >> 20, present[k] >> 20))
        .collect();
    tracing::info!(
        "memory map ({} regions, {} ms): {}",
        regions.len(),
        started.elapsed().as_millis(),
        text.join("; ")
    );
    // The private allocations the kinds above leave as "other" (and the
    // write-combined ones), grouped by their size: the sizes name their
    // owners (the pipeline library's file to the byte, a snapshot buffer
    // of a title heap's size, the driver's blocks). Committed bytes by
    // allocation first, then allocations by (kind, whole size).
    let mut by_allocation: HashMap<usize, (usize, u64)> = HashMap::new();
    for r in regions.iter().filter(|r| r.3) {
        let k = kind(r);
        if k == 5 || k == 6 {
            by_allocation.entry(r.0).or_insert((k, 0)).1 += r.2 as u64;
        }
    }
    let mut groups: HashMap<(usize, usize), (u64, u64)> = HashMap::new();
    for (base, &(k, bytes)) in &by_allocation {
        let group = groups.entry((k, whole.get(base).copied().unwrap_or(0))).or_default();
        group.0 += 1;
        group.1 += bytes;
    }
    let mut groups: Vec<((usize, usize), (u64, u64))> = groups.into_iter().collect();
    groups.sort_by_key(|g| std::cmp::Reverse(g.1.1));
    let biggest: Vec<String> = groups
        .iter()
        .take(20)
        .map(|&((k, size), (n, bytes))| {
            format!(
                "{n} of {:.2} MB{}: {} MB",
                size as f64 / (1 << 20) as f64,
                if k == 5 { " write-combined" } else { "" },
                bytes >> 20
            )
        })
        .collect();
    tracing::info!(
        "memory map, other private allocations by size, the {} biggest groups of {} (committed): {}",
        biggest.len(),
        groups.len(),
        biggest.join("; ")
    );
}

/// Logs where the memory is: the process and the PC, then what this crate
/// holds by kind (alive now), then the host buffers made since the start.
fn log_memory() {
    use std::sync::atomic::Ordering::Relaxed;
    let mb = |v: u64| v as f64 / (1 << 20) as f64;
    let (working, private) = process_memory();
    let (free, left) = system_memory();
    let copies = crate::shadow::memory();
    let staged = crate::texture::memory();
    let textures = [0, 1].map(|i| crate::resource::HOST_TEXTURES[i].load(Relaxed));
    let made: Vec<u64> = crate::host::MADE.iter().map(|m| m.load(Relaxed)).collect();
    let windows = crate::shadow::windows();
    let stagings = crate::texture::let_go();
    let census = crate::resource::census();
    let kinds: Vec<u64> = crate::resource::KINDS.iter().map(|k| k.load(Relaxed)).collect();
    let card = crate::host::host()
        .and_then(|h| h.video_memory())
        .unwrap_or_default();
    // Everything the system says of the two memory groups, beside the
    // budget and use the lines below print.
    if let Some(h) = crate::host::host() {
        h.log_video_memory("with the memory line");
    }
    // What else holds memory: the map, on a thread of its own, with every
    // sixth line; and what the shader table and the pipeline library keep.
    static LINES: AtomicU64 = AtomicU64::new(0);
    static WALKING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if memory_map() && LINES.fetch_add(1, Relaxed) % 6 == 5 && !WALKING.swap(true, Relaxed) {
        let walk = std::thread::Builder::new().name("victory-memory-map".into()).spawn(|| {
            log_memory_map();
            WALKING.store(false, Relaxed);
        });
        if walk.is_err() {
            WALKING.store(false, Relaxed);
        }
    }
    let kept = crate::pipeline::kept();
    tracing::info!(
        "memory kept beside the lines below: {} shader containers {:.0} MB, {} translations \
         {:.0} MB; the pipeline library's file {:.0} MB (its last save wrote {:.0} MB)",
        kept[0],
        mb(kept[1]),
        kept[2],
        mb(kept[3]),
        mb(kept[4]),
        mb(kept[5]),
    );
    tracing::info!(
        "memory of textures: {} title textures have no host copy yet ({:.0} MB of title memory); \
         host copies the host renders to or writes: {} alive {:.0} MB; host copies the title \
         fills: {} alive {:.0} MB ({} of them placed), {} let go {:.0} MB and {} made again \
         {:.0} MB since the start; {} host copies made in all; passes that made none for lack of \
         room: {}; the card: {:.0} MB in use of a budget of {:.0} MB, {:.0} MB of the PC's memory \
         shared with it in use",
        census[2],
        mb(census[3]),
        census[0],
        mb(census[1]),
        census[4],
        mb(census[5]),
        census[6],
        kinds[2],
        mb(kinds[3]),
        kinds[4],
        mb(kinds[5]),
        kinds[6],
        crate::draw::HEAP_TEXTURES_FULL.load(Relaxed),
        mb(card[1]),
        mb(card[0]),
        mb(card[3]),
    );
    tracing::info!(
        "memory let go since the start: {} windows outside buffers {:.0} MB, {} staging buffers \
         {:.0} MB; of the windows alive, {:.0} MB lie between the lowest and highest address \
         asked for in each",
        windows[0],
        mb(windows[1]),
        stagings[0],
        mb(stagings[1]),
        mb(windows[2]),
    );
    tracing::info!(
        "memory: {:.0} MB private ({:.0} MB of it in memory; the PC has {:.0} MB free and {:.0} MB \
         left to commit); host copies of title memory: {} alive {:.0} MB, of them {} windows \
         outside buffers {:.0} MB; snapshot buffers kept: {} reserving {:.0} MB; staging of \
         textures: {} alive {:.0} MB, {} kept by their texture; host textures: {} alive {:.0} MB, \
         {} placed in title memory; made so far: {} upload buffers {:.0} MB, {} shared buffers \
         {:.0} MB, {} device-local buffers {:.0} MB (every one made: card copies, their hashes, scratch; not what is live)",
        mb(private),
        mb(working),
        mb(free),
        mb(left),
        copies[0],
        mb(copies[1]),
        copies[2],
        mb(copies[3]),
        copies[4],
        mb(copies[5]),
        staged[0],
        mb(staged[1]),
        staged[2],
        textures[0],
        mb(textures[1]),
        crate::resource::placed_textures(),
        made[0],
        mb(made[1]),
        made[2],
        mb(made[3]),
        made[4],
        mb(made[5]),
    );
    tracing::info!(
        "memory, placed textures: {} of them were asked for again with other filler words in their description          (one resource and host copy each since the filler left the key; VICTORY_PLACED_FILLER=1 keeps it)",
        crate::resource::placed_filler_twins()
    );
    // What the line above leaves open: what is alive of the buffers "made
    // so far", what the windows hold and what holds them, and what our own
    // code has allocated.
    let alive: Vec<u64> = crate::host::ALIVE.iter().map(|a| a.load(Relaxed)).collect();
    let window = crate::shadow::window_use();
    let views = crate::descriptor::views_kept();
    let own: Vec<u64> = OWN.iter().map(|o| o.load(Relaxed)).collect();
    tracing::info!(
        "memory, what holds it: {} host lists alive; their scratch memory: {} chunks {:.0} MB, of          them {} chunks {:.0} MB spare ({} taken from the spare ones so far); their other upload          buffers: {} alive {:.0} MB; windows outside buffers (grid {} KiB): {:.0} MB of their          pages ever copied, {} shown by descriptor slots {:.0} MB, {} held by lists or the pass          over the heap {:.0} MB, {} asked for without a length {:.0} MB; buffer views of the heap          whose slot showed another copy than the one brought up to date: {}; distinct views          kept: {} ({} free) {:.0} MB; our own allocations: {:.0} MB in {} blocks (under 4 KiB          {:.0} MB in {}, to 64 KiB {:.0} MB in {}, to 1 MiB {:.0} MB in {}, larger {:.0} MB in {})",
        alive[0],
        alive[1],
        mb(alive[2]),
        alive[3],
        mb(alive[4]),
        alive[5],
        alive[6],
        mb(alive[7]),
        window[7] >> 10,
        mb(window[0]),
        window[1],
        mb(window[2]),
        window[3],
        mb(window[4]),
        window[5],
        mb(window[6]),
        crate::draw::HEAP_VIEWS_ELSEWHERE.load(Relaxed),
        views[0],
        views[1],
        mb(views[2]),
        mb(own[..4].iter().sum()),
        own[4..].iter().sum::<u64>(),
        mb(own[0]),
        own[4],
        mb(own[1]),
        own[5],
        mb(own[2]),
        own[6],
        mb(own[3]),
        own[7],
    );
    // The host lists' indirect argument scratch (device-local), its share
    // of the card's memory.
    let args: Vec<u64> = crate::host::INDIRECT_SCRATCH.iter().map(|a| a.load(Relaxed)).collect();
    tracing::info!(
        "memory, indirect argument scratch on the card: {} buffers alive {:.1} MB (held by host lists \
         or spare), of them {} spare {:.1} MB; {} taken from the spare ones so far \
         (VICTORY_INDIRECT_SCRATCH_POOL=1 shares them between lists)",
        args[0],
        args[1] as f64 / (1 << 20) as f64,
        args[2],
        args[3] as f64 / (1 << 20) as f64,
        args[4],
    );
    // Round 2: what the view table still holds and what goes around it,
    // what host lists cost, the card's share that is the layer's own or
    // the title's no more, and which big blocks are ours.
    let lists: Vec<u64> = crate::host::LISTS.iter().map(|l| l.load(Relaxed)).collect();
    tracing::info!(
        "memory, more: views named whole in their records since the start: {} constant buffer \
         views, {} views of placed memory; of the view table's entries {} are constant buffer \
         views and {} views of placed memory; shapes of placed views kept: {}; host lists: {} \
         made by the host, {} preludes made for them, private bytes grew {:.0} MB while \
         lists were made; twins of depth textures: {:.0} MB; host copies of \
         placed textures whose title memory is not mapped any more (estimate): {:.0} MB, of \
         them still shown by a descriptor slot {:.0} MB; the pipeline library's mapped file \
         let go from memory so far: {:.0} MB; our own blocks of 32 MB and more, in MB: {}",
        views[6],
        views[7],
        views[3],
        views[4],
        views[5],
        lists[0],
        lists[1],
        lists[2] as i64 as f64 / (1 << 20) as f64,
        mb(census[7]),
        mb(census[8]),
        mb(census[9]),
        mb(kept[6]),
        big_blocks(),
    );
    // Round 3: whether windows hold the same memory more than once (they
    // can, once they are cut finer than 4 MiB), and how many host lists
    // the title made and never used.
    tracing::info!(
        "memory, windows: the {:.0} MB of windows lie over {:.0} MB of title memory (the rest is \
         memory that is in more than one window, and is copied once for each); host lists never \
         reset since they were made: {}",
        mb(copies[3]),
        mb(crate::shadow::window_cover()),
        lists[3],
    );
}

/// Microseconds since the first call.
/// The write-watch askings' split (`victory_loader::linux::vm::take_ask_split`)
/// and 'preparing' split (`crate::host::PREP_SPLIT`), per frame.
fn log_splits(frames: f64) {
    let ms = |us: u64| us as f64 / 1e3 / frames;
    let per = |n: u64| n as f64 / frames;
    #[cfg(not(windows))]
    {
        let [
            askings,
            alone,
            took,
            wait_us,
            walk_us,
            walked,
            views_walked,
            host_looks,
            mprotects,
            mprotect_us,
            reguarded,
            known,
            checked,
            missed,
            check_us,
        ] = victory_loader::linux::vm::take_ask_split();
        let [once_us, scanned, unlike, lookups, once_wait, once_ask_us, once_asks, once_note, others_wait] =
            crate::watch::ask_once_split();
        tracing::info!(
            "write-watch askings split per frame (VICTORY_ASK_FAST={}): {:.0} askings, {:.0} answered from bits \
             alone, {:.0} took \
             the table lock ({:.2} ms waiting for it); walks {:.2} ms over {:.0} blocks ({:.0} of views), \
             {:.0} host mapping looks; guards {:.0} mprotect calls {:.2} ms, {:.0} blocks guarded again; \
             {:.0} blocks answered from bits; checked {:.1} askings ({:.2} ms, not in the walks), missed \
             {missed} blocks (since the last line); {:.1} blocks opened as another came to show their section page; the submission's one \
             asking (ask_once) {:.2} ms; {:.0} lookups in the index of askings made ahead, where linear \
             scans would hold {:.0} entries (a bound, not what they compared: the index line has that), {unlike} answered unlike the scan (1 lookup in 64 \
             checked, since the last line)",
            victory_loader::linux::watch::fast(),
            per(askings),
            per(alone),
            per(took),
            ms(wait_us),
            ms(walk_us),
            per(walked),
            per(views_walked),
            per(host_looks),
            per(mprotects),
            ms(mprotect_us),
            per(reguarded),
            per(known),
            per(checked),
            ms(check_us),
            per(victory_loader::linux::vm::take_opened_by_growth()),
            ms(once_us),
            per(lookups),
            per(scanned),
        );
        // `VICTORY_ASK_FAST=3`: what the rings answered without the walk.
        let [rings, empties, always, bits_us, reguarded_alone] = victory_loader::linux::vm::take_ask_known();
        if rings + empties + always + bits_us > 0 {
            tracing::info!(
                "write-watch askings from bits per frame (VICTORY_ASK_FAST={}): {:.0} view blocks answered from \
                 their rings, {:.0} reserved and {:.0} always-written blocks from their bits, {:.2} ms answering \
                 and guarding again under the spin lock, {:.0} blocks guarded again without the table lock",
                victory_loader::linux::watch::fast(),
                per(rings),
                per(empties),
                per(always),
                ms(bits_us),
                per(reguarded_alone),
            );
        }
        // `VICTORY_GUARD_RUNS`: guards again joined over guarded blocks.
        let [runs_alone, spans, gap_blocks, runs_checked, runs_missed] = victory_loader::linux::vm::take_guard_runs();
        if victory_loader::linux::vm::runs_on() != 0 {
            tracing::info!(
                "write-watch guards joined per frame (VICTORY_GUARD_RUNS={}): {:.0} runs to guard again in \
                 askings with two or more, guarded with {:.0} mprotect calls (one a run without the switch), \
                 {:.0} guarded blocks taken in between; checked {:.1} askings, missed {runs_missed} blocks \
                 (since the last line)",
                victory_loader::linux::vm::runs_on(),
                per(runs_alone),
                per(spans),
                per(gap_blocks),
                per(runs_checked),
            );
        }
        // The index against the scan it replaced, timed side by side on
        // the lookups the check takes (1 in 64): what the index saves, in
        // one run, whichever thread looked.
        let [timed, index_ns, scan_ns, compared, timed_once, scan_once_ns] = crate::watch::index_times();
        let scaled = |ns: u64| ns as f64 * 64.0 / 1e6 / frames;
        tracing::info!(
            "index of askings made ahead per frame: {:.1} lookups timed (1 in 64; clock read taken off) \
             in {:.3} ms by the index and {:.3} ms by the scan it replaced, which compared {:.0} entries \
             (to its first hit); times 64: index {:.2} ms, scan {:.2} ms, of the scan {:.2} ms in \
             ask_once ({:.1} of the timed lookups)",
            per(timed),
            index_ns as f64 / 1e6 / frames,
            scan_ns as f64 / 1e6 / frames,
            per(compared),
            scaled(index_ns),
            scaled(scan_ns),
            scaled(scan_once_ns),
            per(timed_once),
        );
        // Who held the region table's lock, and after whom the askings
        // waited long (`victory_loader::linux::vm::take_holds`).
        const NAMES: [&str; victory_loader::linux::vm::HOLDERS] = [
            "askings", "queries", "allocs", "frees", "protects", "view maps", "view unmaps", "aliases",
            "page allocs", "page frees", "page maps", "pool looks", "other",
        ];
        let (holds, waits) = victory_loader::linux::vm::take_holds();
        let mut held = String::new();
        let mut after = String::new();
        for (k, name) in NAMES.iter().enumerate() {
            let [n, us, longest] = holds[k];
            if n > 0 {
                held += &format!("{name} {:.0} ({:.2} ms, longest {:.2} ms), ", per(n), ms(us), longest as f64 / 1e3);
            }
            let [w, wus] = waits[k];
            if w > 0 {
                after += &format!("{name} {:.1} ({:.2} ms), ", per(w), ms(wus));
            }
        }
        tracing::info!(
            "the submission's one asking split per frame: {:.2} ms (ask_once); waiting for the journal's lock \
             {:.2} ms (others waited {:.2} ms for it); {:.0} guards of the region table {:.2} ms (the askings \
             above); noting their written pages {:.2} ms; the rest (lookups, sorting) {:.2} ms",
            ms(once_us),
            ms(once_wait),
            ms(others_wait),
            per(once_asks),
            ms(once_ask_us),
            ms(once_note),
            ms(once_us.saturating_sub(once_wait + once_ask_us + once_note)),
        );
        let [changes, opened, opening_calls, opening_us] = victory_loader::linux::watch::take_table_opens();
        let [free_looks, free_scanned] = victory_loader::linux::vm::take_free_looks();
        let [look_us, punch_us, free_open_us, free_opened] = victory_loader::linux::vm::take_free_split();
        tracing::info!(
            "region table lock per frame (VICTORY_TABLE_HOLD={}, VICTORY_TABLE_LOCK={}): held by {}; askings that waited a \
             millisecond or more, by the holder before them: {}; {:.0} changes of the table opened {:.0} \
             blocks with {:.0} mprotect calls in {:.2} ms (held); physical page frees looked up {:.0} pages, \
             a scan of the free list compares {:.0} entries for them; page frees held for looks in the free \
             list {:.2} ms, hole punches {:.2} ms, opening {:.0} blocks that show them {:.2} ms (block by \
             block either way); {} write faults that looks taken apart called not ours were retried (since \
             the last line)",
            u8::from(victory_loader::linux::vm::hold_short()),
            victory_loader::linux::vm::split_on(),
            held.trim_end_matches(", "),
            if after.is_empty() { "none" } else { after.trim_end_matches(", ") },
            per(changes),
            per(opened),
            per(opening_calls),
            ms(opening_us),
            per(free_looks),
            per(free_scanned),
            ms(look_us),
            ms(punch_us),
            per(free_opened),
            ms(free_open_us),
            victory_loader::linux::watch::take_settled(),
        );
        // The changes' kernel calls, with the lock held or let go
        // (`VICTORY_TABLE_LOCK`, `victory_loader::linux::vm::take_kernel_split`).
        let kernel = victory_loader::linux::vm::take_kernel_split();
        let mut calls = String::new();
        for (k, name) in NAMES.iter().enumerate() {
            let [n, held_us, outside_us, notes_us] = kernel[k];
            if n > 0 || notes_us > 0 {
                calls += &format!(
                    "{name} {:.1} calls ({:.2} ms held, {:.2} ms let go; noting views {:.2} ms held), ",
                    per(n),
                    ms(held_us),
                    ms(outside_us),
                    ms(notes_us)
                );
            }
        }
        let [flight_written, flight_missed] = victory_loader::linux::vm::take_flight_split();
        tracing::info!(
            "region table changes' kernel calls per frame (VICTORY_TABLE_LOCK={}): {}; blocks askings reported \
             written because a change was mapping them with the lock let go {:.1}; missed {flight_missed} \
             (guarded while in flight, VICTORY_TABLE_LOCK=2; since the last line); VICTORY_GROUP_WHOLE={}: \
             blocks opened as an open block stopped showing their section page {:.1}, blocks reported written \
             as another block of their group was found open in the same asking {:.1}, in an earlier asking \
             (owed) {:.1}",
            victory_loader::linux::vm::split_on(),
            if calls.is_empty() { "none".to_owned() } else { calls.trim_end_matches(", ").to_owned() },
            per(flight_written),
            u8::from(victory_loader::linux::vm::group_whole()),
            per(victory_loader::linux::vm::take_left_opened()),
            per(victory_loader::linux::vm::take_whole_written()),
            per(victory_loader::linux::vm::take_owed_written()),
        );
    }
    use crate::host::{
        PREP_FILLS, PREP_FINAL_FLUSH, PREP_FLUSH_ONE, PREP_PRELUDES, PREP_RUNS, PREP_SPLIT, PREP_TITLE_WRITTEN,
        PREP_TOTAL,
    };
    let split: [u64; 6] = std::array::from_fn(|i| PREP_SPLIT[i].swap(0, Relaxed));
    let total = PREP_TOTAL.swap(0, Relaxed);
    tracing::info!(
        "preparing split per frame: {:.1} ms preparing; flushes before title writes {:.1} ms, final flush \
         {:.1} ms, flushes of one copy for shaders {:.1} ms, fills {:.1} ms, preludes {:.1} ms, runs {:.1} \
         ms; the rest (card_before and settle-side work) {:.1} ms",
        ms(total),
        ms(split[PREP_TITLE_WRITTEN]),
        ms(split[PREP_FINAL_FLUSH]),
        ms(split[PREP_FLUSH_ONE]),
        ms(split[PREP_FILLS]),
        ms(split[PREP_PRELUDES]),
        ms(split[PREP_RUNS]),
        ms(total.saturating_sub(split.iter().sum())),
    );
}

/// Each thread's processor time since the last call: on the processor and
/// waiting in the run queue (nanoseconds, `/proc/self/task/*/schedstat`).
#[cfg(not(windows))]
static THREAD_TIMES: Mutex<Option<HashMap<u32, (u64, u64)>>> = Mutex::new(None);

/// The threads that ran most since the last line: on the processor and
/// waiting to run, a frame, and of the time on the processor what was not
/// ours (`ours`: microseconds in submissions, in list calls, by thread).
#[cfg(not(windows))]
fn log_threads(frames: f64, ours: &HashMap<u32, (u64, u64)>) {
    let Ok(tasks) = std::fs::read_dir("/proc/self/task") else {
        return;
    };
    let mut now = HashMap::new();
    let mut names = HashMap::new();
    for task in tasks.flatten() {
        let Some(id) = task.file_name().to_str().and_then(|t| t.parse::<u32>().ok()) else {
            continue;
        };
        let stat = std::fs::read_to_string(task.path().join("schedstat")).unwrap_or_default();
        let mut fields = stat.split_whitespace().map(|f| f.parse::<u64>().unwrap_or(0));
        let (Some(on), Some(waiting)) = (fields.next(), fields.next()) else {
            continue;
        };
        now.insert(id, (on, waiting));
        let name = std::fs::read_to_string(task.path().join("comm")).unwrap_or_default();
        names.insert(id, name.trim().to_owned());
    }
    let before = THREAD_TIMES.lock().unwrap_or_else(|e| e.into_inner()).replace(now.clone()).unwrap_or_default();
    let mut ran: Vec<(u32, u64, u64)> = now
        .iter()
        .map(|(&id, &(on, waiting))| {
            let (on0, waiting0) = before.get(&id).copied().unwrap_or((0, 0));
            (id, on.saturating_sub(on0), waiting.saturating_sub(waiting0))
        })
        .collect();
    ran.sort_by_key(|r| std::cmp::Reverse(r.1));
    let ms = |ns: u64| ns as f64 / 1e6 / frames;
    let text: Vec<String> = ran
        .iter()
        .take(12)
        .map(|&(id, on, waiting)| {
            let (inside, calls) = ours.get(&id).copied().unwrap_or((0, 0));
            let own = on.saturating_sub((inside + calls) * 1000);
            let mut t = format!("{} {id} {:.1} ms (waiting to run {:.1} ms", names[&id], ms(on), ms(waiting));
            if inside > 0 {
                t += &format!(", in submissions {:.1}", ms(inside * 1000));
            }
            if calls > 0 {
                t += &format!(", in list calls {:.1}", ms(calls * 1000));
            }
            if inside + calls > 0 {
                t += &format!(", the rest {:.1}", ms(own));
            }
            t + ")"
        })
        .collect();
    tracing::info!(
        "  threads by processor time per frame ({} threads, the busiest; the rest is the title's own and \
         our work outside submissions and list calls): {}",
        ran.len(),
        text.join(", ")
    );
}

fn now_us() -> u64 {
    static EPOCH: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    EPOCH.get_or_init(std::time::Instant::now).elapsed().as_micros() as u64
}

/// When the last frame was presented and when the last submission returned
/// ([`now_us`]), and whether a list call and a submission followed that
/// present yet.
static PRESENTED_AT: AtomicU64 = AtomicU64::new(0);
static SUBMITTED_AT: AtomicU64 = AtomicU64::new(0);
static RECORDED_SINCE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);
static SUBMITTED_SINCE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

/// What a thread that submits did between its submissions and in them
/// (microseconds; list calls in nanoseconds).
#[derive(Default, Clone, Copy)]
struct Submitter {
    submissions: u64,
    /// From a submission's return to the next one's call: wall time, of it
    /// the thread running (user, kernel), and inside our list calls.
    between: u64,
    between_user: u64,
    between_kernel: u64,
    between_ours: u64,
    /// Before preparing: waiting for the submission lock, settling flights
    /// first, the rest (`Host::submit`'s `before_preparing`); running
    /// inside submissions.
    lock: u64,
    settle_first: u64,
    other_first: u64,
    inside_user: u64,
    inside_kernel: u64,
}

/// By thread: the submitting threads, and list-call time (nanoseconds,
/// calls) of every recording thread.
static SUBMITTERS: Mutex<Vec<(u32, Submitter)>> = Mutex::new(Vec::new());
static RECORDERS: Mutex<Vec<(u32, u64, u64)>> = Mutex::new(Vec::new());

thread_local! {
    /// This thread's last submission: when it returned ([`now_us`]) and the
    /// thread's processor time then (user, kernel).
    static LEFT: std::cell::Cell<Option<(u64, u64, u64)>> = const { std::cell::Cell::new(None) };
    /// The thread's processor time when its running submission was called.
    static ENTERED: std::cell::Cell<(u64, u64)> = const { std::cell::Cell::new((0, 0)) };
    /// List-call nanoseconds of this thread since its last submission.
    static OURS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    /// List-call time not yet added to `RECORDERS` (nanoseconds, calls).
    static UNSENT: std::cell::Cell<(u64, u64)> = const { std::cell::Cell::new((0, 0)) };
}

fn thread_id() -> u32 {
    crate::host::thread_id()
}

/// This thread's processor time so far (user, kernel), in microseconds.
#[cfg(not(windows))]
fn thread_times() -> (u64, u64) {
    crate::linux::cpu_times(true)
}

/// The process's processor time so far (user, kernel), in microseconds.
#[cfg(not(windows))]
fn process_times() -> (u64, u64) {
    crate::linux::cpu_times(false)
}

#[cfg(windows)]
fn micros(t: windows_sys::Win32::Foundation::FILETIME) -> u64 {
    (u64::from(t.dwHighDateTime) << 32 | u64::from(t.dwLowDateTime)) / 10
}

/// This thread's processor time so far (user, kernel), in microseconds.
#[cfg(windows)]
fn thread_times() -> (u64, u64) {
    use windows_sys::Win32::Foundation::FILETIME;
    use windows_sys::Win32::System::Threading::{GetCurrentThread, GetThreadTimes};
    let zero = FILETIME { dwLowDateTime: 0, dwHighDateTime: 0 };
    let (mut created, mut exited, mut kernel, mut user) = (zero, zero, zero, zero);
    // SAFETY: our own thread and four valid out pointers.
    unsafe { GetThreadTimes(GetCurrentThread(), &mut created, &mut exited, &mut kernel, &mut user) };
    (micros(user), micros(kernel))
}

/// The process's processor time so far (user, kernel), in microseconds.
#[cfg(windows)]
fn process_times() -> (u64, u64) {
    use windows_sys::Win32::Foundation::FILETIME;
    use windows_sys::Win32::System::Threading::{GetCurrentProcess, GetProcessTimes};
    let zero = FILETIME { dwLowDateTime: 0, dwHighDateTime: 0 };
    let (mut created, mut exited, mut kernel, mut user) = (zero, zero, zero, zero);
    // SAFETY: our own process and four valid out pointers.
    unsafe { GetProcessTimes(GetCurrentProcess(), &mut created, &mut exited, &mut kernel, &mut user) };
    (micros(user), micros(kernel))
}

fn submitter(all: &mut Vec<(u32, Submitter)>, id: u32) -> &mut Submitter {
    let at = match all.iter().position(|s| s.0 == id) {
        Some(at) => at,
        None => {
            all.push((id, Submitter::default()));
            all.len() - 1
        }
    };
    &mut all[at].1
}

/// A list call on this thread that began at `started` has returned.
pub(crate) fn recorded(started: std::time::Instant) {
    let ns = started.elapsed().as_nanos() as u64;
    add(C::RecordCalls, 1);
    add(C::RecordNs, ns);
    if !RECORDED_SINCE.load(Relaxed) && !RECORDED_SINCE.swap(true, Relaxed) {
        let began = now_us().saturating_sub(ns / 1000);
        add(C::UntilRecordUs, began.saturating_sub(PRESENTED_AT.load(Relaxed)));
    }
    OURS.with(|o| o.set(o.get() + ns));
    let (unsent, calls) = UNSENT.with(|u| u.get());
    let (unsent, calls) = (unsent + ns, calls + 1);
    // By thread, a couple of milliseconds at a time.
    if unsent < 2_000_000 {
        UNSENT.with(|u| u.set((unsent, calls)));
        return;
    }
    UNSENT.with(|u| u.set((0, 0)));
    let id = thread_id();
    let mut all = RECORDERS.lock().unwrap_or_else(|e| e.into_inner());
    match all.iter_mut().find(|r| r.0 == id) {
        Some(r) => (r.1, r.2) = (r.1 + unsent, r.2 + calls),
        None => all.push((id, unsent, calls)),
    }
}

/// A submission is called on this thread (before it waits for the
/// submission lock).
pub(crate) fn submission_begins() {
    let now = now_us();
    if !SUBMITTED_SINCE.load(Relaxed) && !SUBMITTED_SINCE.swap(true, Relaxed) {
        add(C::UntilSubmitUs, now.saturating_sub(PRESENTED_AT.load(Relaxed)));
    }
    let (user, kernel) = thread_times();
    ENTERED.with(|e| e.set((user, kernel)));
    let ours = OURS.with(|o| o.replace(0));
    if let Some((left, u, k)) = LEFT.with(|l| l.get()) {
        let mut all = SUBMITTERS.lock().unwrap_or_else(|e| e.into_inner());
        let s = submitter(&mut all, thread_id());
        s.between += now.saturating_sub(left);
        s.between_user += user.saturating_sub(u);
        s.between_kernel += kernel.saturating_sub(k);
        s.between_ours += ours;
    }
}

/// The submission returns; before preparing it waited `lock`
/// microseconds for the submission lock, then settled flights and did the
/// rest ([`Submitter`]).
pub(crate) fn submission_ends([lock, settle_first, other_first]: [u64; 3]) {
    let now = now_us();
    SUBMITTED_AT.store(now, Relaxed);
    let (user, kernel) = thread_times();
    let (u, k) = ENTERED.with(|e| e.get());
    LEFT.with(|l| l.set(Some((now, user, kernel))));
    OURS.with(|o| o.set(0));
    let mut all = SUBMITTERS.lock().unwrap_or_else(|e| e.into_inner());
    let s = submitter(&mut all, thread_id());
    s.submissions += 1;
    s.lock += lock;
    s.settle_first += settle_first;
    s.other_first += other_first;
    s.inside_user += user.saturating_sub(u);
    s.inside_kernel += kernel.saturating_sub(k);
}

/// The title calls its present (before our own copy to the window runs).
pub(crate) fn present_begins() {
    add(C::TailUs, now_us().saturating_sub(SUBMITTED_AT.load(Relaxed)));
}

/// A frame was presented.
pub(crate) fn presented() {
    add(C::Frames, 1);
    PRESENTED_AT.store(now_us(), Relaxed);
    RECORDED_SINCE.store(false, Relaxed);
    SUBMITTED_SINCE.store(false, Relaxed);
}

#[cfg(not(windows))]
fn page_faults() -> u64 {
    // SAFETY: plain data, filled in by the call.
    let mut usage: libc::rusage = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer.
    unsafe { libc::getrusage(libc::RUSAGE_SELF, &mut usage) };
    (usage.ru_minflt + usage.ru_majflt) as u64
}

#[cfg(windows)]
fn page_faults() -> u64 {
    use windows_sys::Win32::System::ProcessStatus::{
        K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut c = PROCESS_MEMORY_COUNTERS {
        cb: size_of::<PROCESS_MEMORY_COUNTERS>() as u32,
        ..Default::default()
    };
    // SAFETY: our own process and a sized structure.
    unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.cb) };
    u64::from(c.PageFaultCount)
}

/// With `VICTORY_GPU_TIMING`: forgets the card's time by command so far
/// (a replay's untimed first pass). Used by the replay (diagnostics).
#[allow(dead_code)]
pub(crate) fn commands_reset() {
    let _ = COMMANDS_BY_WORK.lock().unwrap_or_else(|e| e.into_inner()).take();
    for k in CLAMP_COUNTERS {
        COUNT[k as usize].store(0, Relaxed);
    }
}

/// The counters of the indirect clamps and the waits around them.
const CLAMP_COUNTERS: [C; 7] = [
    C::WaitsForGroups,
    C::WaitsForBuffers,
    C::IndirectBounded,
    C::ClampWaitsBeforeLeftOut,
    C::ClampWaitsAfterLeftOut,
    C::ClampNarrowMoves,
    C::WindowJumps,
];

/// What the clamps' counters say, per frame (`per` gives a counter's
/// value a frame).
fn clamp_text(per: impl Fn(C) -> f64) -> String {
    let bounded = per(C::IndirectBounded);
    let (before, after) = (per(C::ClampWaitsBeforeLeftOut), per(C::ClampWaitsAfterLeftOut));
    format!(
        "the clamps' waits recorded: {:.0} before, {:.0} after ({before:.0} and {after:.0} left out, \
         VICTORY_CLAMP_WAITS); {:.0} scratch moves as enhanced barriers (VICTORY_CLAMP_SYNC); \
         {:.0} windows opened by a jump (VICTORY_WINDOW_JUMPS)",
        (bounded - before).max(0.0),
        (bounded - after).max(0.0),
        per(C::ClampNarrowMoves),
        per(C::WindowJumps)
    )
}

/// The replay's line of the clamps and waits over its timed passes
/// (`frames` of them), from the counters since [`commands_reset`].
#[allow(dead_code)]
pub(crate) fn clamps_report(frames: f64) {
    let c: Vec<f64> = COUNT.iter().map(|a| a.load(Relaxed) as f64 / frames).collect();
    tracing::info!(
        "  waits for every earlier shader write, per timed frame: {:.0} for the title's barrier groups, \
         {:.0} for its barriers on buffers; {:.0} indirect commands bounded; {}",
        c[C::WaitsForGroups as usize],
        c[C::WaitsForBuffers as usize],
        c[C::IndirectBounded as usize],
        clamp_text(|k| c[k as usize])
    );
}

/// With `VICTORY_GPU_TIMING`: the card's time by command since the last
/// report or reset, over `frames` frames (all kinds, then the heaviest 40).
pub(crate) fn commands_report(frames: f64) {
    let by = COMMANDS_BY_WORK.lock().unwrap_or_else(|e| e.into_inner()).take();
    let mut by: Vec<_> = by.into_iter().flatten().collect();
    by.sort_by_key(|&(_, (_, us, _))| std::cmp::Reverse(us));
    // All of them together, and by their first word: the forty lines below
    // are the heaviest only (100 of 226 ms waited in run 102), and what the
    // commands do not account for is the layer's own lists (the card
    // copies' passes, preludes) and the waits themselves.
    if !by.is_empty() {
        let mut kinds: Vec<(String, u64, u64)> = Vec::new();
        for (what, (n, us, _)) in &by {
            let word = what.split(' ').next().unwrap_or("").to_owned();
            match kinds.iter_mut().find(|k| k.0 == word) {
                Some(k) => (k.1, k.2) = (k.1 + n, k.2 + us),
                None => kinds.push((word, *n, *us)),
            }
        }
        kinds.sort_by_key(|k| std::cmp::Reverse(k.2));
        let all: u64 = kinds.iter().map(|k| k.2).sum();
        let text: Vec<String> =
            kinds.iter().map(|(word, n, us)| format!("{word} {:.1} ms in {:.0}", *us as f64 / 1e3 / frames, *n as f64 / frames)).collect();
        tracing::info!(
            "  the card's time by command (timing run), all {} kinds together: {:.1} ms a frame; by first word: {}",
            by.len(),
            all as f64 / 1e3 / frames,
            text.join(", ")
        );
    }
    for (what, (n, us, longest)) in by.into_iter().take(40) {
        tracing::info!(
            "  the card's time by command (timing run): {:.2} ms a frame in {:.1} commands a frame, the longest {:.2} ms: {what}",
            us as f64 / 1e3 / frames,
            n as f64 / frames,
            longest as f64 / 1e3
        );
    }
}


/// Logs the counters per frame, and the ranges that took most bytes. The
/// counters run from line to line, so they are divided by the frames
/// presented since the last line, not by `frames` (the frames of the last
/// second or more: a 4 s frame after an unlogged 4 s frame showed two
/// frames' counts as one's).
pub(crate) fn log(frames: f64) {
    tracing::info!("{}", crate::bound_slots::line());
    let counted = COUNT[C::Frames as usize].swap(0, Relaxed);
    let frames = if counted > 0 { counted as f64 } else { frames };
    static FAULTS: AtomicU64 = AtomicU64::new(0);
    let faults = page_faults();
    let faults = faults - FAULTS.swap(faults, Relaxed).min(faults);
    let c: Vec<f64> = COUNT
        .iter()
        .map(|a| a.swap(0, Relaxed) as f64 / frames)
        .collect();
    let mb = |v: f64| v / 1e6;
    let ms = |v: f64| v / 1e3;
    tracing::info!(
        "copies per frame: {:.1} submissions (and {:.1} of no host lists, skipped); {:.0} title \
         copies {:.1} MB; {:.0} refreshes {:.1} MB, {:.0} skipped {:.1} MB; {:.0} runs {:.1} ms; {:.0} queries {:.2} ms, moves {:.2} ms, \
         {:.2} MB unmapped; {:.0} page faults; {:.0} watches ({:.0} ahead) {:.2} ms, {:.1} MB \
         checked, {:.1} MB unchanged ({:.1} MB of it held in part), {:.1} MB left out with nothing \
         to read; {:.1} fallbacks; \
         {:.0} guard faults; textures {:.1} MB watched and changed, {:.1} MB watched and found \
         the same ({:.1} MB of their written blocks hashed), {:.1} MB hashed, {:.1} MB of them \
         changed",
        c[C::Submissions as usize],
        c[C::EmptySubmissions as usize],
        c[C::Copies as usize],
        mb(c[C::CopyBytes as usize]),
        c[C::Refreshes as usize],
        mb(c[C::RefreshBytes as usize]),
        c[C::Skipped as usize],
        mb(c[C::SkippedBytes as usize]),
        c[C::Runs as usize],
        ms(c[C::RunUs as usize]),
        c[C::Queries as usize],
        ms(c[C::QueryUs as usize]),
        ms(c[C::MoveUs as usize]),
        mb(c[C::Unmapped as usize]),
        faults as f64 / frames,
        c[C::Watches as usize],
        c[C::AheadWatches as usize],
        ms(c[C::WatchUs as usize]),
        mb(c[C::Checked as usize]),
        mb(c[C::Unchanged as usize]),
        mb(c[C::PartsHeld as usize]),
        mb(c[C::AbsentBytes as usize]),
        c[C::Fallbacks as usize],
        c[C::GuardFaults as usize],
        mb(c[C::TexWatched as usize]),
        mb(c[C::TexSame as usize]),
        mb(c[C::TexSameHashed as usize]),
        mb(c[C::TexHashed as usize]),
        mb(c[C::TexChanged as usize]),
    );
    log_splits(frames);
    tracing::info!(
        "recording per frame ({frames:.0} frames): {:.0} list calls {:.1} ms (all recording \
         threads); {:.1} ms waiting for pipelines; dynamic slots: {:.0} tables asked, {:.0} \
         refused, {:.1} ms searching; notes {:.1} ms; shader-written ranges: {:.0} steps in \
         {:.1} submissions, snapshots {:.1} ms, {:.1} MB compared back; sparse reads {:.1} ms; \
         guards {:.1} ms; {:.1} MB copied whole (memory not watched); {:.1} frame waits \
         sleeping {:.1} ms (all threads); ranges of shaders that cannot store to buffers: \
         {:.0} steps {:.1} MB left out",
        c[C::RecordCalls as usize],
        c[C::RecordNs as usize] / 1e6,
        ms(c[C::PipelineWaitUs as usize]),
        c[C::DynamicAsked as usize],
        c[C::DynamicRefused as usize],
        c[C::DynamicNs as usize] / 1e6,
        c[C::NoteNs as usize] / 1e6,
        c[C::GpuWrites as usize],
        c[C::BackSubmissions as usize],
        ms(c[C::SnapshotUs as usize]),
        mb(c[C::BackCompared as usize]),
        ms(c[C::SparseUs as usize]),
        ms(c[C::GuardUs as usize]),
        mb(c[C::WholeBytes as usize]),
        c[C::PaceWaits as usize],
        ms(c[C::PaceUs as usize]),
        c[C::GpuWritesLeftOut as usize],
        mb(c[C::GpuWritesLeftOutBytes as usize]),
    );
    // Where the wall clock of a frame goes: the phases of a frame, the
    // processor time of the whole process, and what each submitting and
    // recording thread did.
    static CPU: Mutex<(u64, u64)> = Mutex::new((0, 0));
    let (user, kernel) = process_times();
    let (user, kernel) = {
        let mut last = CPU.lock().unwrap_or_else(|e| e.into_inner());
        let spent = (user.saturating_sub(last.0), kernel.saturating_sub(last.1));
        *last = (user, kernel);
        (spent.0 as f64 / 1e3 / frames, spent.1 as f64 / 1e3 / frames)
    };
    tracing::info!(
        "frame account per frame: after a present {:.1} ms until the first list call and {:.1} ms \
         until the first submission; {:.1} ms from the last submission to the present call; \
         lists reset in {:.1} ms; the process ran {user:.0} ms user + {kernel:.0} ms kernel on \
         all threads; what shaders wrote: {:.1} ms finding {:.0} pieces that differ, {:.1} ms \
         putting them back; texture uploads: {:.0} recorded, {:.0} left out; {:.1} held \
         submissions run at the present with their waits not met; waits for memory values: \
         {:.0} looks {:.1} ms; {:.0} host lists made {:.1} ms; {:.0} parts of held submissions \
         ran alone that the next part could have run with",
        ms(c[C::UntilRecordUs as usize]),
        ms(c[C::UntilSubmitUs as usize]),
        ms(c[C::TailUs as usize]),
        c[C::ResetNs as usize] / 1e6,
        ms(c[C::BackScanUs as usize]),
        c[C::BackDiffer as usize],
        ms(c[C::BackSyncUs as usize]),
        c[C::TexUploads as usize],
        c[C::TexSkipped as usize],
        c[C::Forced as usize],
        c[C::WaitChecks as usize],
        c[C::WaitCheckNs as usize] / 1e6,
        c[C::HostLists as usize],
        c[C::HostListNs as usize] / 1e6,
        c[C::PartsTogether as usize],
    );
    // What is copied whole, largest first: memory nobody tells us about.
    let whole = WHOLE.lock().unwrap_or_else(|e| e.into_inner()).take();
    let mut whole: Vec<_> = whole.into_iter().flatten().collect();
    whole.sort_by_key(|&((_, len), (n, _))| std::cmp::Reverse(len as u64 * n));
    tracing::info!(
        "  copied whole (memory not watched): {:.1} ms per frame in {} ranges; the largest follow",
        ms(c[C::WholeUs as usize]),
        whole.len()
    );
    for ((src, len), (n, us)) in whole.into_iter().take(6) {
        tracing::info!(
            "  copied whole from {src:#x}+{len:#x}: {:.1}x/frame, {:.2} MB/frame, {:.2} ms/frame",
            n as f64 / frames,
            (len as u64 * n) as f64 / 1e6 / frames,
            us as f64 / 1e3 / frames
        );
    }
    // The waiting for the card: many short waits or a few long ones, how
    // much of it is for submissions the title gets nothing back from, and
    // the longest one.
    let longest = std::mem::take(&mut *LONGEST.lock().unwrap_or_else(|e| e.into_inner()));
    tracing::info!(
        "  waiting for the card per frame: {:.1} submissions under 2 ms ({:.1} ms), {:.1} of 2-8 ms \
         ({:.1} ms), {:.1} of 8-32 ms ({:.1} ms), {:.1} longer ({:.1} ms); {:.1} submissions hand \
         nothing back to the title ({:.1} ms of the waiting); the longest since the last line: \
         {:.1} ms, {}",
        c[C::CardUnder2 as usize],
        ms(c[C::CardUnder2Us as usize]),
        c[C::Card2To8 as usize],
        ms(c[C::Card2To8Us as usize]),
        c[C::Card8To32 as usize],
        ms(c[C::Card8To32Us as usize]),
        c[C::CardOver32 as usize],
        ms(c[C::CardOver32Us as usize]),
        c[C::NothingBack as usize],
        ms(c[C::NothingBackUs as usize]),
        longest.0 as f64 / 1e3,
        longest.1
    );
    let by = WAITS_BY_WORK.lock().unwrap_or_else(|e| e.into_inner()).take();
    let mut by: Vec<_> = by.into_iter().flatten().collect();
    by.sort_by_key(|&(_, (_, us))| std::cmp::Reverse(us));
    for (what, (n, us)) in by.into_iter().take(12) {
        tracing::info!(
            "  the card's time by what ran: {:.1} ms a frame in {:.1} submissions a frame: {}",
            us as f64 / 1e3 / frames,
            n as f64 / frames,
            what.chars().take(700).collect::<String>()
        );
    }
    commands_report(frames);
    tracing::info!(
        "  waits for every earlier shader write, per frame: {:.0} for the title's barrier groups, {:.0} \
         for its barriers on buffers; {:.0} indirect commands bounded (a dispatch of ours between two \
         such waits each); barrier experiment {}; {}",
        c[C::WaitsForGroups as usize],
        c[C::WaitsForBuffers as usize],
        c[C::IndirectBounded as usize],
        barrier_test(),
        clamp_text(|k| c[k as usize])
    );
    // What is compared after submissions, largest first, and how much of
    // it shaders had written.
    let compared = COMPARED.lock().unwrap_or_else(|e| e.into_inner()).take();
    let mut compared: Vec<_> = compared.into_iter().flatten().collect();
    log_causes(frames, &compared);
    compared.sort_by_key(|&((_, len), (n, _))| std::cmp::Reverse(len as u64 * n));
    tracing::info!("  compared after submissions: {} ranges; the largest follow", compared.len());
    for ((src, len), (n, written)) in compared.into_iter().take(8) {
        tracing::info!(
            "  compared {src:#x}+{len:#x}: {:.1}x/frame, {:.2} MB/frame, {:.3} MB/frame of it written back",
            n as f64 / frames,
            (len as u64 * n) as f64 / 1e6 / frames,
            written as f64 / 1e6 / frames
        );
    }
    let mut submitters = std::mem::take(&mut *SUBMITTERS.lock().unwrap_or_else(|e| e.into_inner()));
    submitters.sort_by_key(|s| std::cmp::Reverse(s.1.submissions));
    // Per thread: what its submissions ran, and its list calls (both
    // microseconds since the last line), for the processor time line.
    let mut ours: HashMap<u32, (u64, u64)> = HashMap::new();
    for (id, s) in &submitters {
        ours.entry(*id).or_default().0 += s.inside_user + s.inside_kernel;
    }
    for &(id, ns, _) in RECORDERS.lock().unwrap_or_else(|e| e.into_inner()).iter() {
        ours.entry(id).or_default().1 += ns / 1000;
    }
    for (id, s) in submitters.into_iter().take(4) {
        let per = |v: u64| v as f64 / 1e3 / frames;
        tracing::info!(
            "  thread {id} submitted {:.1}x/frame: between its submissions {:.1} ms (running \
             {:.1} ms user + {:.1} ms kernel; {:.1} ms in list calls), in them running {:.1} ms \
             user + {:.1} ms kernel; before preparing {:.1} ms ({:.1} ms waiting for the submission lock alone, \
             {:.1} ms settling flights first, {:.1} ms sweeping and making slots that waited; the whole was \
             \"waiting for the submission lock\" before)",
            s.submissions as f64 / frames,
            per(s.between),
            per(s.between_user),
            per(s.between_kernel),
            s.between_ours as f64 / 1e6 / frames,
            per(s.inside_user),
            per(s.inside_kernel),
            per(s.lock + s.settle_first + s.other_first),
            per(s.lock),
            per(s.settle_first),
            per(s.other_first),
        );
    }
    let mut recorders = std::mem::take(&mut *RECORDERS.lock().unwrap_or_else(|e| e.into_inner()));
    recorders.sort_by_key(|r| std::cmp::Reverse(r.1));
    let busiest: Vec<String> = recorders
        .iter()
        .take(6)
        .map(|r| format!("thread {} {:.0} ms in {:.0} calls", r.0, r.1 as f64 / 1e6 / frames, r.2 as f64 / frames))
        .collect();
    tracing::info!("  list calls by thread: {} threads; {}", recorders.len(), busiest.join(", "));
    #[cfg(not(windows))]
    log_threads(frames, &ours);
    #[cfg(windows)]
    let _ = ours;
    log_memory();
    let ranges = RANGES.lock().unwrap_or_else(|e| e.into_inner()).take();
    let mut ranges: Vec<_> = ranges.into_iter().flatten().collect();
    ranges.sort_by_key(|&(_, (_, bytes, _, _))| std::cmp::Reverse(bytes));
    for ((src, len), (n, bytes, us, _)) in ranges.into_iter().take(10) {
        #[cfg(windows)]
        let kind = {
            use windows_sys::Win32::System::Memory::{MEMORY_BASIC_INFORMATION, VirtualQuery};
            // SAFETY: plain data filled in by the query.
            let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
            // SAFETY: a valid out pointer of the right size.
            unsafe { VirtualQuery(src as *const _, &mut info, size_of_val(&info)) };
            info.Type
        };
        #[cfg(not(windows))]
        let kind = 0;
        tracing::info!(
            "  copied from {src:#x}+{len:#x} (memory {kind:#x}): {:.1}x/frame, {:.2} MB/frame, {:.2} ms/frame",
            n as f64 / frames,
            bytes as f64 / 1e6 / frames,
            us as f64 / 1e3 / frames
        );
    }
}
