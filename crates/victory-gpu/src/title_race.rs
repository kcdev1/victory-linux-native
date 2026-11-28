//! Races between the title's own writes of its memory and our reads and
//! writes of the same bytes (diagnostics builds, with
//! `VICTORY_RACE_CHECK=1`; off unless set, as it adds work on the
//! submitting and relay threads). Counted per frame on the 5 s lines
//! ([`line`]), and each find said in a `title race:` line (rate limited,
//! [`said`]) that names the frame, the copy, the title range and the
//! submission, whether the frame is captured or not.
//!
//! It looks for three ways the card can be given bytes no moment of title
//! memory held, or title memory can lose a write:
//!
//! - refresh torn ([`refresh_begin`], [`refresh_end`]): a 64 KiB block the
//!   submission's asking guarded took its first write while
//!   `Shadow::copy`, `merge_under_writes`, `stage_exact` or a fill of
//!   constants at submission (`Host`'s fills from title memory) read it.
//!   The bytes read may hold part of the block from before the write and
//!   part from after, and nothing reads it again until the next asking.
//! - copy-back over newer title bytes ([`back_begin`], [`back_keep`],
//!   [`back_check`]): our merges of what shaders wrote read title memory
//!   from the first to the last differing byte, merge, and write the
//!   whole span back. A title write between that read and that write is
//!   undone. Per span, its blocks' guard bits are looked at before the
//!   read and before the write (free); a span with a block open at the
//!   read (the bits cannot see a write there) of up to [`BACK_OPEN_MOST`]
//!   bytes, and any span of [`SMALL`] bytes or less, is also read again
//!   just before the write and compared with the first read, byte by
//!   byte, up to [`BACK_BUDGET`] bytes and [`BACK_SPANS_MOST`] spans a
//!   frame. Spans neither compared nor guarded whole are counted as blind,
//!   per copy.
//! - sends overtaken ([`Sends`]): a copy in the card's memory has one CPU
//!   side; a send up copies ranges of it to the card when the card
//!   reaches it in its queue. A later refresh that rewrites those bytes
//!   before then gives the earlier submission's lists the later bytes. At
//!   each send the ranges taken are checked against the ranges of earlier
//!   sends the card may not have run when the rewrite was made, by two
//!   readings of the host fence ([`preparing`], [`taking`]): one from
//!   before any of the rewrites (an earlier send it shows run ran before
//!   them: let go), and one after them all (an earlier send it shows not
//!   begun had not begun at any rewrite: sure); in between is "may". For
//!   ranges of [`SMALL`] bytes or less the bytes sent are kept (up to
//!   [`SAVE_BUDGET`] a frame), so the find says how many bytes the earlier
//!   lists will read that are not the ones sent for them.
//!
//! Nothing here waits, queries the card, copies on the card or settles:
//! the guard bits are atomics, the host fence's completed value is read
//! twice per send and once per submission, and the byte compares are
//! bounded per frame. The own time of the copy-back and send parts is
//! measured and printed on the line; the refresh part is two bit reads per
//! 64 KiB block read, one look in 64 timed.
//!
//! shortcut: the guard bits tell a block's first write since it was last
//! guarded only. A block already written since the asking (open) takes
//! later writes unseen; a write through another view of the same pages is
//! not seen by this view's guard; a second thread's write while the fault
//! handler of a first is between making the page writable and clearing
//! the bit lands unseen if our second look is in that window too. A
//! block opens for writes of ours (counted apart where one was under way)
//! and for changes of the region table (not told apart). So the refresh
//! and the bit counts are lower bounds. The byte compares see what the
//! title wrote between our first read and our read again; a write between
//! that read again and our write is still undone unseen.
#![cfg_attr(not(feature = "diagnostics"), allow(dead_code))]

use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

/// The write watch's block.
const BLOCK: usize = 0x1_0000;

/// Spans and ranges compared byte by byte are of this many bytes or fewer
/// (the per-draw rings of small constant and instance views are tens to
/// hundreds of bytes; the big buffers' guarded spans are left to the bits).
pub(crate) const SMALL: usize = 8 << 10;

/// Copy-back spans with a block open at the first read (which the bits
/// cannot see) are compared up to this many bytes: a merge's span lies in
/// one 64 KiB piece.
pub(crate) const BACK_OPEN_MOST: usize = 64 << 10;

/// Bytes of copy-back spans compared a frame, at most (each read twice
/// more: about 1 MiB of copying a frame on the thread that merges).
pub(crate) const BACK_BUDGET: u64 = 512 << 10;

/// Copy-back spans compared a frame, at most (each compare is one more
/// read of title memory: a system call with `VICTORY_READ_FAST`).
pub(crate) const BACK_SPANS_MOST: u64 = 1024;

/// Bytes of small sent ranges kept a frame, at most, and alive at once.
pub(crate) const SAVE_BUDGET: u64 = 512 << 10;
const SAVED_MOST: u64 = 4 << 20;

/// The check's parts: refresh, copy-back, sends.
const REFRESH: u8 = 1;
const BACK: u8 = 2;
const SENDS_PART: u8 = 4;

/// `VICTORY_RACE_CHECK` as asked: unset or `0` none; `1` every part; else
/// words joined by commas, `refresh`, `back`, `sends` (a word it does not
/// know is left out). Pure, for testing.
fn parse_parts(asked: Option<&str>) -> u8 {
    match asked.map(str::trim) {
        None | Some("0" | "") => 0,
        Some("1") => REFRESH | BACK | SENDS_PART,
        Some(words) => words
            .split(',')
            .map(|w| match w.trim() {
                "refresh" => REFRESH,
                "back" => BACK,
                "sends" => SENDS_PART,
                _ => 0,
            })
            .fold(0, |a, b| a | b),
    }
}

fn parts() -> u8 {
    static PARTS: OnceLock<u8> = OnceLock::new();
    *PARTS.get_or_init(|| parse_parts(std::env::var("VICTORY_RACE_CHECK").ok().as_deref()))
}

/// Whether any part of the check is on (`VICTORY_RACE_CHECK`).
pub(crate) fn on() -> bool {
    parts() != 0
}

fn part(p: u8) -> bool {
    parts() & p != 0
}

/// Whether the sends part is on (its fence readings are taken).
pub(crate) fn sends_on() -> bool {
    part(SENDS_PART)
}

#[derive(Clone, Copy)]
enum N {
    RefreshGuarded,
    RefreshTorn,
    RefreshTornOurs,
    RefreshOpen,
    FillGuarded,
    FillTorn,
    FillTornOurs,
    FillOpen,
    BackSpans,
    BackOpened,
    BackOpenedOurs,
    BackCompared,
    BackComparedBytes,
    BackOverBudget,
    BackLostSpans,
    BackLostOurs,
    BackLostBytes,
    BackContestedBytes,
    BackBlind,
    BackBlindBytes,
    SendRanges,
    SendSure,
    SendSureBytes,
    SendMaybe,
    SendMaybeBytes,
    SendCompared,
    SendChanged,
    SendChangedBytes,
    SendChangedSure,
    SendUnkept,
    SendDropped,
    SendTight,
    SendLoose,
    CostSendNs,
    CostBackNs,
    CostRefreshNs,
    Count,
}

static COUNTS: [AtomicU64; N::Count as usize] = [const { AtomicU64::new(0) }; N::Count as usize];

fn add(n: N, v: u64) {
    if v != 0 {
        COUNTS[n as usize].fetch_add(v, Ordering::Relaxed);
    }
}

/// Our own writes into title memory (copy-backs, the title's buffer copies
/// done on the CPU): begun and ended so far. A block that opened while one
/// was under way may have been opened by it.
static OURS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Held from before our write opens the guards (`crate::watch::writing`)
/// until the write is done.
pub(crate) struct Ours(());

/// A write of ours into title memory begins (with the check on).
pub(crate) fn ours() -> Option<Ours> {
    if !on() {
        return None;
    }
    OURS[0].fetch_add(1, Ordering::AcqRel);
    Some(Ours(()))
}

impl Drop for Ours {
    fn drop(&mut self) {
        OURS[1].fetch_add(1, Ordering::AcqRel);
    }
}

/// Mark taken before a look: [`ours_since`] says whether a write of ours
/// was under way at the mark or began after it.
fn ours_mark() -> u64 {
    OURS[1].load(Ordering::Acquire)
}

fn ours_since(mark: u64) -> bool {
    OURS[0].load(Ordering::Acquire) > mark
}

/// The blocks of `[at, at + n)`: their count, at most 64 (the rest are
/// not looked at), and one bit for each from the first.
fn block_mask(at: usize, n: usize) -> u64 {
    let blocks = ((at + n.max(1) - 1) / BLOCK - at / BLOCK + 1).min(64) as u32;
    if blocks == 64 { u64::MAX } else { (1u64 << blocks) - 1 }
}

/// The guard bits of the blocks of `[at, at + n)`, one bit per block from
/// the first (at most 64 blocks are looked at; the rest count as open).
fn guard_bits(at: usize, n: usize) -> u64 {
    let (first, last) = (at / BLOCK, (at + n.max(1) - 1) / BLOCK);
    let mut bits = 0u64;
    for (i, block) in (first..=last).take(64).enumerate() {
        if crate::watch::guarded_now(block * BLOCK) == Some(true) {
            bits |= 1 << i;
        }
    }
    bits
}

/// The frame a per-frame budget is spent in, and what is spent.
struct Budget {
    frame: AtomicU64,
    spent: AtomicU64,
}

impl Budget {
    const fn new() -> Budget {
        Budget { frame: AtomicU64::new(u64::MAX), spent: AtomicU64::new(0) }
    }

    /// Whether `n` more fit in `most` this frame (they are spent).
    fn take(&self, n: u64, most: u64) -> bool {
        let frame = crate::frame::current();
        if self.frame.swap(frame, Ordering::Relaxed) != frame {
            self.spent.store(0, Ordering::Relaxed);
        }
        if self.spent.fetch_add(n, Ordering::Relaxed) + n > most {
            self.spent.fetch_sub(n, Ordering::Relaxed);
            return false;
        }
        true
    }

    /// `n` taken in `frame` were not used: given back if it is still the
    /// budget's frame.
    fn give(&self, frame: u64, n: u64) {
        if self.frame.load(Ordering::Relaxed) == frame {
            let _ = self.spent.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |s| Some(s.saturating_sub(n)));
        }
    }
}

/// What read title memory, for the counts and lines of the refresh part.
#[derive(Clone, Copy)]
pub(crate) enum Reader {
    /// A host copy (id, title start, bytes).
    Copy(u64, u64, u64),
    /// A fill of constants at submission into our memory.
    Fill,
}

/// Before title memory `[from, to)` is read.
pub(crate) struct Refresh {
    guarded: u64,
    mark: u64,
    /// The begin's own time, when this look is one of those timed.
    timed: Option<std::time::Duration>,
}

pub(crate) fn refresh_begin(from: usize, to: usize) -> Option<Refresh> {
    if !part(REFRESH) || from >= to {
        return None;
    }
    // One look in 64 is timed, for the line's own time of this part.
    let timed = REFRESH_LOCAL.with(|l| {
        let mut l = l.borrow_mut();
        l.looks += 1;
        l.looks.is_multiple_of(64).then(std::time::Instant::now)
    });
    let r = Refresh { mark: ours_mark(), guarded: guard_bits(from, to - from), timed: None };
    Some(Refresh { timed: timed.map(|t| t.elapsed()), ..r })
}

/// Of the refresh part, on one thread: added to the counts every 256 looks
/// and at the first look of a frame.
struct RefreshLocal {
    guarded: u64,
    open: u64,
    fill_guarded: u64,
    fill_open: u64,
    /// Nanoseconds of the timed looks, times 64.
    ns: u64,
    looks: u64,
    frame: u64,
}

thread_local! {
    static REFRESH_LOCAL: RefCell<RefreshLocal> = const {
        RefCell::new(RefreshLocal { guarded: 0, open: 0, fill_guarded: 0, fill_open: 0, ns: 0, looks: 0, frame: 0 })
    };
}

/// After the read of `[from, to)` by `reader`.
pub(crate) fn refresh_end(r: Refresh, reader: Reader, from: usize, to: usize) {
    let started = r.timed.map(|_| std::time::Instant::now());
    let after = guard_bits(from, to - from);
    let all = block_mask(from, to - from);
    let torn = r.guarded & !after;
    let fill = matches!(reader, Reader::Fill);
    REFRESH_LOCAL.with(|l| {
        let mut l = l.borrow_mut();
        let (guarded, open) = (u64::from(r.guarded.count_ones()), u64::from((all & !r.guarded).count_ones()));
        if fill {
            l.fill_guarded += guarded;
            l.fill_open += open;
        } else {
            l.guarded += guarded;
            l.open += open;
        }
        if let (Some(begin), Some(started)) = (r.timed, started) {
            l.ns += 64 * (begin + started.elapsed()).as_nanos() as u64;
        }
        let frame = crate::frame::current();
        if l.looks.is_multiple_of(256) || l.frame != frame {
            l.frame = frame;
            add(N::RefreshGuarded, std::mem::take(&mut l.guarded));
            add(N::RefreshOpen, std::mem::take(&mut l.open));
            add(N::FillGuarded, std::mem::take(&mut l.fill_guarded));
            add(N::FillOpen, std::mem::take(&mut l.fill_open));
            add(N::CostRefreshNs, std::mem::take(&mut l.ns));
        }
    });
    if torn == 0 {
        return;
    }
    let ours = ours_since(r.mark);
    let n = u64::from(torn.count_ones());
    add(if fill { N::FillTorn } else { N::RefreshTorn }, n);
    if ours {
        add(if fill { N::FillTornOurs } else { N::RefreshTornOurs }, n);
    }
    let block = (from / BLOCK + torn.trailing_zeros() as usize) * BLOCK;
    let kind = match (fill, ours) {
        (false, false) => Kind::RefreshTorn,
        (false, true) => Kind::RefreshTornOurs,
        (true, false) => Kind::FillTorn,
        (true, true) => Kind::FillTornOurs,
    };
    said(kind, || {
        let what = match reader {
            Reader::Copy(id, start, len) => format!("copy {id} {start:#x}+{len:#x}, title {from:#x}..{to:#x} copied"),
            Reader::Fill => format!("constants filled from title {from:#x}..{to:#x}"),
        };
        format!(
            "{what} for submission {}: block {block:#x} ({} of the range's blocks) took its first write since the \
             asking while we read it{}",
            crate::shadow::prepared_now(),
            torn.count_ones(),
            if ours { " (a write of ours into title memory was under way too)" } else { "" }
        )
    });
}

/// A copy-back span: `[at, at + n)` of title memory.
pub(crate) struct Back {
    at: usize,
    n: usize,
    guarded: u64,
    all: u64,
    mark: u64,
    /// The first read is kept for a compare (budget taken in `frame`).
    kept: bool,
    checked: bool,
    frame: u64,
}

impl Drop for Back {
    /// A span kept whose merge wrote nothing gives its budget back.
    fn drop(&mut self) {
        if self.kept && !self.checked {
            BACK_BUDGET_SPENT.give(self.frame, self.n as u64);
            BACK_SPANS_SPENT.give(self.frame, 1);
        }
    }
}

thread_local! {
    /// The first read of a span compared ([`back_keep`]), and the read
    /// again before the write.
    static KEPT: RefCell<(Vec<u8>, Vec<u8>)> = const { RefCell::new((Vec::new(), Vec::new())) };
}

static BACK_BUDGET_SPENT: Budget = Budget::new();
static BACK_SPANS_SPENT: Budget = Budget::new();

/// Whether a copy-back span of `n` bytes is compared byte by byte: a
/// small one, or one with a block open at the first read (the bits do
/// not see a write there) up to [`BACK_OPEN_MOST`]. Pure, for testing.
fn back_wanted(n: usize, open_at_read: bool) -> bool {
    n <= SMALL || (open_at_read && n <= BACK_OPEN_MOST)
}

/// Before a merge reads title memory `[at, at + n)`.
pub(crate) fn back_begin(at: usize, n: usize) -> Option<Back> {
    if !part(BACK) || n == 0 {
        return None;
    }
    let started = std::time::Instant::now();
    let b = Back {
        at,
        n,
        guarded: guard_bits(at, n),
        all: block_mask(at, n),
        mark: ours_mark(),
        kept: false,
        checked: false,
        frame: 0,
    };
    add(N::CostBackNs, started.elapsed().as_nanos() as u64);
    Some(b)
}

/// The merge read `title` (the span's bytes) from title memory.
pub(crate) fn back_keep(b: &mut Option<Back>, title: &[u8]) {
    let Some(b) = b.as_mut() else {
        return;
    };
    if !back_wanted(b.n, b.guarded != b.all) || title.len() < b.n {
        return;
    }
    if !BACK_SPANS_SPENT.take(1, BACK_SPANS_MOST) {
        add(N::BackOverBudget, 1);
        return;
    }
    if !BACK_BUDGET_SPENT.take(b.n as u64, BACK_BUDGET) {
        BACK_SPANS_SPENT.give(crate::frame::current(), 1);
        add(N::BackOverBudget, 1);
        return;
    }
    let started = std::time::Instant::now();
    KEPT.with(|k| {
        let k = &mut k.borrow_mut().0;
        k.clear();
        k.extend_from_slice(&title[..b.n]);
    });
    b.kept = true;
    b.frame = crate::frame::current();
    add(N::CostBackNs, started.elapsed().as_nanos() as u64);
}

/// Where a copy-back's merge ran, for its line.
#[derive(Clone, Copy)]
pub(crate) enum BackPath {
    CardRelay,
    CardSettled,
    PcRelay,
    PcSettled,
}

impl BackPath {
    fn text(self) -> &'static str {
        match self {
            BackPath::CardRelay => "a copy in the card's memory, merged by the relay",
            BackPath::CardSettled => "a copy in the card's memory, merged after a wait",
            BackPath::PcRelay => "a copy in the PC's memory, merged by the relay",
            BackPath::PcSettled => "a copy in the PC's memory, merged after a wait",
        }
    }
}

/// Copy-back spans neither compared nor guarded whole, per copy, since the
/// last line: (title start, bytes, spans, span bytes).
static BLIND: Mutex<Option<HashMap<u64, (u64, u64, u64, u64)>>> = Mutex::new(None);

/// Just before the merge writes `merged` over the span (before it opens
/// the guards): what the title wrote there since the first read.
pub(crate) fn back_check(b: Option<Back>, merged: &[u8], path: BackPath, copy: (u64, u64, u64)) {
    let Some(mut b) = b else {
        return;
    };
    b.checked = true;
    let started = std::time::Instant::now();
    add(N::BackSpans, 1);
    let opened = b.guarded & !guard_bits(b.at, b.n);
    let ours = ours_since(b.mark);
    if opened != 0 {
        add(N::BackOpened, 1);
        if ours {
            add(N::BackOpenedOurs, 1);
        }
    }
    let mut found = None;
    if b.kept && merged.len() >= b.n {
        add(N::BackCompared, 1);
        add(N::BackComparedBytes, b.n as u64);
        found = KEPT.with(|k| {
            let (first, now) = &mut *k.borrow_mut();
            now.clear();
            now.resize(b.n, 0);
            if !crate::host::read_quiet(b.at as *const u8, now) {
                return None;
            }
            let (lost, contested) = lost_bytes(first, now, &merged[..b.n]);
            (lost + contested > 0).then_some((lost, contested))
        });
    } else if b.guarded != b.all {
        // A block open at the first read takes the title's writes unseen.
        add(N::BackBlind, 1);
        add(N::BackBlindBytes, b.n as u64);
        let mut blind = BLIND.lock().unwrap_or_else(|e| e.into_inner());
        let e = blind.get_or_insert_with(HashMap::new).entry(copy.0).or_insert((copy.1, copy.2, 0, 0));
        e.2 += 1;
        e.3 += b.n as u64;
    }
    add(N::CostBackNs, started.elapsed().as_nanos() as u64);
    match found {
        Some((lost, contested)) => {
            add(N::BackLostSpans, 1);
            if ours {
                add(N::BackLostOurs, 1);
            }
            add(N::BackLostBytes, lost);
            add(N::BackContestedBytes, contested);
            said(if ours { Kind::BackLostOurs } else { Kind::BackLost }, || {
                format!(
                    "copy {} {:#x}+{:#x}, title {:#x}..{:#x} ({} bytes; {}): {} bytes of it changed between our read and \
                     our write; {lost} of them the card did not write (our write puts the older bytes back), {contested} \
                     the card wrote too{}",
                    copy.0,
                    copy.1,
                    copy.2,
                    b.at,
                    b.at + b.n,
                    b.n,
                    path.text(),
                    lost + contested,
                    if ours { " (a write of ours into title memory was under way too: it may be ours)" } else { "" }
                )
            });
        }
        None if opened != 0 && !b.kept => said(if ours { Kind::BackOpenedOurs } else { Kind::BackOpened }, || {
            format!(
                "copy {} {:#x}+{:#x}, title {:#x}..{:#x} ({} bytes, not compared; {}): block {:#x} took its first write \
                 between our read and our write{}",
                copy.0,
                copy.1,
                copy.2,
                b.at,
                b.at + b.n,
                b.n,
                path.text(),
                (b.at / BLOCK + opened.trailing_zeros() as usize) * BLOCK,
                if ours { " (a write of ours into title memory was under way too)" } else { "" }
            )
        }),
        None => {}
    }
}

/// Of a span read as `first`, found `now` just before our write of
/// `merged`: bytes the title changed meanwhile where the merge kept the
/// title's byte (lost: our write puts `first` back), and where the merge
/// put the card's byte (contested). Pure, for testing.
fn lost_bytes(first: &[u8], now: &[u8], merged: &[u8]) -> (u64, u64) {
    let (mut lost, mut contested) = (0, 0);
    for ((f, n), m) in first.iter().zip(now).zip(merged) {
        if f != n {
            if m == f {
                lost += 1;
            } else {
                contested += 1;
            }
        }
    }
    (lost, contested)
}

/// One range of a send in a 64 KiB piece, at offsets in the piece.
struct Part {
    lo: u32,
    hi: u32,
    /// The bytes sent, for a small range.
    saved: Option<Box<[u8]>>,
}

impl Part {
    fn saved_len(&self) -> u64 {
        self.saved.as_ref().map_or(0, |s| s.len() as u64)
    }
}

/// What one send sent of a 64 KiB piece of a copy, kept until the card
/// has run the send: its ranges there, apart, in order.
struct Slot {
    /// The host fence's value signalled last before the send.
    before: u64,
    submission: u64,
    /// The first part, and the others (most slots hold one: no
    /// allocation for them).
    first: Part,
    rest: Vec<Part>,
}

impl Slot {
    fn saved_len(&self) -> u64 {
        self.first.saved_len() + self.rest.iter().map(Part::saved_len).sum::<u64>()
    }

    /// The parts that end after offset `at` in the piece, in order.
    fn parts_after(&self, at: u32) -> impl Iterator<Item = &Part> {
        let from = self.rest.partition_point(|q| q.hi <= at);
        std::iter::once(&self.first).filter(move |q| q.hi > at).chain(&self.rest[from..])
    }

    fn last_mut(&mut self) -> &mut Part {
        self.rest.last_mut().unwrap_or(&mut self.first)
    }
}

#[derive(Default)]
struct CopySends {
    pieces: Vec<[Option<Slot>; 2]>,
    /// The send that last touched it, to let go of copies no longer sent.
    touched: u64,
}

/// What one send's check found (also what the tests read).
#[derive(Default, Debug, PartialEq, Eq)]
pub(crate) struct SendFound {
    pub(crate) ranges: u64,
    pub(crate) sure: u64,
    pub(crate) sure_bytes: u64,
    pub(crate) maybe: u64,
    pub(crate) maybe_bytes: u64,
    pub(crate) compared: u64,
    pub(crate) changed: u64,
    pub(crate) changed_bytes: u64,
    pub(crate) changed_sure: u64,
    pub(crate) unkept: u64,
    pub(crate) dropped: u64,
}

/// One find of a send's check, for its line: the copy's offsets, the
/// earlier send's submission, sure or may, bytes changed (`None`: not
/// kept).
pub(crate) struct Overtaken {
    pub(crate) lo: usize,
    pub(crate) hi: usize,
    pub(crate) submission: u64,
    pub(crate) sure: bool,
    pub(crate) changed: Option<u64>,
}

/// The ranges sent up to copies in the card's memory, by copy id.
#[derive(Default)]
pub(crate) struct Sends {
    copies: HashMap<u64, CopySends>,
    sends: u64,
    saved_alive: u64,
}

/// An earlier send, by the host fence's two readings.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Ran {
    /// It ran before any of this send's rewrites.
    Before,
    /// It had not begun when the last of them was made.
    NotBegun,
    /// Either may be.
    May,
}

/// Of a send made after signal `before`: with the host fence at `early`
/// before any of the rewrites and at `late` after them all.
fn ran(before: u64, early: u64, late: u64) -> Ran {
    if early > before {
        Ran::Before
    } else if late < before {
        Ran::NotBegun
    } else {
        Ran::May
    }
}

impl Sends {
    /// A send of `ranges` (offsets, in order, apart) of copy `id` (`len`
    /// bytes) after host signal `before`, for `submission`, with the host
    /// fence at `early` before the CPU side took any of these ranges' bytes
    /// and at `late` after. `cpu` reads the CPU side's bytes at an offset
    /// now. `keep` says whether a small range's bytes may be kept (the
    /// budget). Each find goes to `found_one`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn send(
        &mut self,
        id: u64,
        len: usize,
        ranges: &[(usize, usize)],
        before: u64,
        submission: u64,
        (early, late): (u64, u64),
        mut cpu: impl FnMut(usize, &mut [u8]),
        mut keep: impl FnMut(u64) -> bool,
        found: &mut SendFound,
        mut found_one: impl FnMut(Overtaken),
    ) {
        self.sends += 1;
        let sends = self.sends;
        let copy = self.copies.entry(id).or_default();
        copy.touched = sends;
        let pieces = len.div_ceil(BLOCK);
        if copy.pieces.len() < pieces {
            copy.pieces.resize_with(pieces, Default::default);
        }
        let mut now = Vec::new();
        for &(a, b) in ranges {
            let b = b.min(len);
            if a >= b {
                continue;
            }
            found.ranges += 1;
            let small = b - a <= SMALL;
            // The range's bytes as this send takes them (a small one).
            let mut sent: Option<Vec<u8>> = None;
            if small && self.saved_alive + (b - a) as u64 <= SAVED_MOST && keep((b - a) as u64) {
                let mut v = vec![0; b - a];
                cpu(a, &mut v);
                sent = Some(v);
            }
            // Each find counts once per range and earlier send (the first
            // few told apart; a range under more counts again).
            let mut seen = [(u64::MAX, false); 4];
            let mut seen_n = 0;
            for p in a / BLOCK..=(b - 1) / BLOCK {
                let base = p * BLOCK;
                let (pa, pb) = (a.max(base), b.min((p + 1) * BLOCK));
                for slot in copy.pieces[p].iter_mut() {
                    let Some(s) = slot else {
                        continue;
                    };
                    // This send's own earlier ranges in the piece.
                    if s.before == before && s.submission == submission {
                        continue;
                    }
                    let state = ran(s.before, early, late);
                    if state == Ran::Before {
                        self.saved_alive = self.saved_alive.saturating_sub(s.saved_len());
                        *slot = None;
                        continue;
                    }
                    let sure = state == Ran::NotBegun;
                    // The slot's parts are in order and apart: from the
                    // first that ends after `pa`.
                    for q in s.parts_after((pa - base) as u32) {
                        let (qa, qb) = (base + q.lo as usize, base + q.hi as usize);
                        if qa >= pb {
                            break;
                        }
                        let (oa, ob) = (pa.max(qa), pb.min(qb));
                        if oa >= ob {
                            continue;
                        }
                        let first = !seen[..seen_n].contains(&(s.before, sure));
                        if first && seen_n < seen.len() {
                            seen[seen_n] = (s.before, sure);
                            seen_n += 1;
                        }
                        if sure {
                            found.sure += u64::from(first);
                            found.sure_bytes += (ob - oa) as u64;
                        } else {
                            found.maybe += u64::from(first);
                            found.maybe_bytes += (ob - oa) as u64;
                        }
                        let changed = q.saved.as_ref().map(|saved| {
                            now.resize(ob - oa, 0);
                            cpu(oa, &mut now);
                            let at = oa - qa;
                            saved[at..at + (ob - oa)].iter().zip(&now).filter(|(x, y)| x != y).count() as u64
                        });
                        match changed {
                            Some(c) => {
                                found.compared += 1;
                                if c > 0 {
                                    found.changed += 1;
                                    found.changed_bytes += c;
                                    if sure {
                                        found.changed_sure += 1;
                                    }
                                }
                            }
                            None => found.unkept += 1,
                        }
                        if first || changed.is_some_and(|c| c > 0) {
                            found_one(Overtaken { lo: oa, hi: ob, submission: s.submission, sure, changed });
                        }
                    }
                }
                // This send's part of the piece: the newest slot; the one
                // before it moves down, and the oldest is let go.
                let saved = sent.as_ref().map(|v| v[pa - a..pb - a].to_vec().into_boxed_slice());
                let (lo, hi) = ((pa - base) as u32, (pb - base) as u32);
                let slots = &mut copy.pieces[p];
                if let Some(s0) = &mut slots[0]
                    && s0.before == before
                    && s0.submission == submission
                {
                    // The same send again: a range of its own, or one part
                    // with the last if they touch (bytes joined if both
                    // were kept; the gap between ranges is never taken).
                    let last = s0.last_mut();
                    if lo <= last.hi && lo >= last.lo {
                        let had = last.saved.take();
                        self.saved_alive = self.saved_alive.saturating_sub(had.as_ref().map_or(0, |h| h.len() as u64));
                        if let (Some(had), Some(new)) = (had, saved) {
                            let mut v = had.into_vec();
                            if hi > last.hi {
                                v.extend_from_slice(&new[(last.hi - lo) as usize..]);
                            }
                            self.saved_alive += v.len() as u64;
                            last.saved = Some(v.into_boxed_slice());
                        }
                        last.hi = last.hi.max(hi);
                    } else {
                        self.saved_alive += saved.as_ref().map_or(0, |s| s.len() as u64);
                        s0.rest.push(Part { lo, hi, saved });
                    }
                    continue;
                }
                if let Some(old) = slots[1].take() {
                    if ran(old.before, early, late) != Ran::Before {
                        found.dropped += 1;
                    }
                    self.saved_alive = self.saved_alive.saturating_sub(old.saved_len());
                }
                slots[1] = slots[0].take();
                self.saved_alive += saved.as_ref().map_or(0, |s| s.len() as u64);
                slots[0] = Some(Slot { before, submission, first: Part { lo, hi, saved }, rest: Vec::new() });
            }
        }
    }

    /// Lets go of the slots the card ran before `early` (a fence reading
    /// from before any later rewrite), and of copies no send touched in the
    /// last 4,096 sends (a copy let go is never sent again).
    pub(crate) fn sweep(&mut self, early: u64) {
        let sends = self.sends;
        let mut alive = 0;
        self.copies.retain(|_, c| {
            for slot in c.pieces.iter_mut().flatten() {
                if slot.as_ref().is_some_and(|s| early > s.before) {
                    *slot = None;
                }
                if let Some(s) = slot.as_ref() {
                    alive += s.saved_len();
                }
            }
            sends - c.touched < 4096
        });
        // Copies let go above held some of the bytes counted.
        self.saved_alive = alive;
    }
}

static SENDS: Mutex<Option<Sends>> = Mutex::new(None);
static SAVE_BUDGET_SPENT: Budget = Budget::new();

/// Bumped at each note that a copy's CPU side changed
/// (`Shadow::card_changed`), for [`taking`].
static CHANGES: AtomicU64 = AtomicU64::new(0);

/// A copy in the card's memory: its CPU side changed (after the write).
pub(crate) fn card_side_changed() {
    if part(SENDS_PART) {
        CHANGES.fetch_add(1, Ordering::AcqRel);
    }
}

/// The host fence's readings for the sends: at the start of the
/// submission being prepared (with [`CHANGES`] then), and at the last
/// taking of the CPU sides' changes (with [`CHANGES`] just before it).
struct Looks {
    prep: Option<(u64, u64)>,
    taken: (u64, u64),
}

static LOOKS: Mutex<Looks> = Mutex::new(Looks { prep: None, taken: (0, 0) });

/// A submission's preparation begins (under the submission lock, before
/// it refreshes or settles anything), with the host fence at `completed`.
pub(crate) fn preparing(completed: u64) {
    if !part(SENDS_PART) {
        return;
    }
    let changes = CHANGES.load(Ordering::Acquire);
    LOOKS.lock().unwrap_or_else(|e| e.into_inner()).prep = Some((completed, changes));
}

/// The CPU sides' changes are about to be taken for a send
/// (`crate::shadow::card_dirty`), with the host fence at `completed`: the
/// fence's reading from before any of the changes taken now was made.
/// That is the preparation's own if no change was noted between the last
/// taking and its start (on another thread: the relay's merges), else the
/// last taking's. Pure but for the statics; [`early_of`] decides.
pub(crate) fn taking(completed: u64) -> u64 {
    let changes = CHANGES.load(Ordering::Acquire);
    let mut looks = LOOKS.lock().unwrap_or_else(|e| e.into_inner());
    let (early, tight) = early_of(looks.prep.take(), looks.taken);
    add(if tight { N::SendTight } else { N::SendLoose }, 1);
    looks.taken = (completed, changes);
    early
}

/// Of the preparation's reading (fence, changes) and the last taking's:
/// the early reading, and whether it is the preparation's. Pure, for
/// testing.
fn early_of(prep: Option<(u64, u64)>, taken: (u64, u64)) -> (u64, bool) {
    match prep {
        Some((fence, changes)) if changes == taken.1 => (fence.max(taken.0), true),
        _ => (taken.0, false),
    }
}

/// One send up of changed CPU-side ranges (`Host::card_before`): `dirty`
/// per copy (id, title start, bytes, ranges at offsets, the CPU side's
/// reader). `before` is the host fence's value signalled last before the
/// send; `early` the fence's reading from before the CPU sides took any
/// of the bytes ([`taking`]), `late` the fence now.
pub(crate) fn sent<'a>(
    dirty: impl Iterator<Item = (u64, u64, u64, &'a [(usize, usize)], Box<dyn Fn(usize, &mut [u8]) + 'a>)>,
    before: u64,
    early: u64,
    late: u64,
) {
    if !part(SENDS_PART) {
        return;
    }
    let started = std::time::Instant::now();
    let submission = crate::shadow::prepared_now();
    let mut sends = SENDS.lock().unwrap_or_else(|e| e.into_inner());
    let sends = sends.get_or_insert_with(Sends::default);
    let mut found = SendFound::default();
    for (id, start, len, ranges, cpu) in dirty {
        sends.send(
            id,
            len as usize,
            ranges,
            before,
            submission,
            (early, late),
            |at, out| cpu(at, out),
            |n| SAVE_BUDGET_SPENT.take(n, SAVE_BUDGET),
            &mut found,
            |o| {
                // A rewrite with the same bytes is counted, not said, and
                // one under a send that may have run, not compared, too.
                let kind = match (o.changed, o.sure) {
                    (Some(0), _) | (None, false) => return,
                    (Some(_), true) => Kind::SendChanged,
                    (Some(_), false) => Kind::SendMayChanged,
                    (None, true) => Kind::SendOvertaken,
                };
                said(kind, || {
                    format!(
                        "copy {id} {start:#x}+{len:#x}, title {:#x}..{:#x} ({} bytes): rewritten on the CPU side for \
                         submission {submission} while the send for submission {} {} (host fence {early} before the \
                         rewrites, {late} after){}",
                        start as usize + o.lo,
                        start as usize + o.hi,
                        o.hi - o.lo,
                        o.submission,
                        if o.sure { "had not begun" } else { "may not have run" },
                        match o.changed {
                            Some(c) => format!(", {c} bytes of it changed: its lists read the later ones"),
                            None => ", bytes not kept (not compared)".to_string(),
                        }
                    )
                });
            },
        );
    }
    if sends.sends.is_multiple_of(64) {
        sends.sweep(early);
    }
    add(N::SendRanges, found.ranges);
    add(N::SendSure, found.sure);
    add(N::SendSureBytes, found.sure_bytes);
    add(N::SendMaybe, found.maybe);
    add(N::SendMaybeBytes, found.maybe_bytes);
    add(N::SendCompared, found.compared);
    add(N::SendChanged, found.changed);
    add(N::SendChangedBytes, found.changed_bytes);
    add(N::SendChangedSure, found.changed_sure);
    add(N::SendUnkept, found.unkept);
    add(N::SendDropped, found.dropped);
    add(N::CostSendNs, started.elapsed().as_nanos() as u64);
}

#[derive(Clone, Copy)]
enum Kind {
    RefreshTorn,
    RefreshTornOurs,
    FillTorn,
    FillTornOurs,
    BackLost,
    BackLostOurs,
    BackOpened,
    BackOpenedOurs,
    SendOvertaken,
    SendChanged,
    SendMayChanged,
}

const KINDS: usize = 11;

impl Kind {
    fn text(self) -> &'static str {
        match self {
            Kind::RefreshTorn => "refresh torn",
            Kind::RefreshTornOurs => "refresh torn, ours under way",
            Kind::FillTorn => "fill torn",
            Kind::FillTornOurs => "fill torn, ours under way",
            Kind::BackLost => "copy-back over newer title bytes",
            Kind::BackLostOurs => "copy-back over newer bytes, ours under way",
            Kind::BackOpened => "copy-back span written meanwhile",
            Kind::BackOpenedOurs => "copy-back span written meanwhile, ours under way",
            Kind::SendOvertaken => "send overtaken, bytes not compared",
            Kind::SendChanged => "send overtaken, bytes changed",
            Kind::SendMayChanged => "send may be overtaken, bytes changed",
        }
    }
}

/// Lines said per kind, and per kind in the current frame.
static SAID: [AtomicU64; KINDS] = [const { AtomicU64::new(0) }; KINDS];
static SAID_FRAME: [Budget; KINDS] = [const { Budget::new() }; KINDS];

/// Whether the `n`-th line of a kind (from 1) is said: the first 32, then
/// each power of two. Pure, for testing.
fn says(n: u64) -> bool {
    n <= 32 || n.is_power_of_two()
}

/// One `title race:` line for a find of `kind`, rate limited per kind:
/// [`says`], and at most 4 lines a frame (so that common finds of one
/// kind do not hide another's).
fn said(kind: Kind, text: impl FnOnce() -> String) {
    let n = SAID[kind as usize].fetch_add(1, Ordering::Relaxed) + 1;
    if !says(n) || !SAID_FRAME[kind as usize].take(1, 4) {
        return;
    }
    tracing::warn!(
        frame = crate::frame::current(),
        found = n,
        "title race: {}: {} (VICTORY_RACE_CHECK)",
        kind.text(),
        text()
    );
}

/// The copies with the most blind copy-back bytes since the last line, up
/// to 3, per frame over `frames`, as text.
fn blind_most(frames: f64) -> String {
    let taken = BLIND.lock().unwrap_or_else(|e| e.into_inner()).take().unwrap_or_default();
    let mut all: Vec<_> = taken.into_iter().collect();
    all.sort_unstable_by(|a, b| b.1.3.cmp(&a.1.3).then(a.0.cmp(&b.0)));
    if all.is_empty() {
        return "none".into();
    }
    all.iter()
        .take(3)
        .map(|(id, (start, len, spans, bytes))| {
            format!("copy {id} {start:#x}+{len:#x} {:.1} spans {:.4} MB", *spans as f64 / frames, *bytes as f64 / frames / 1e6)
        })
        .collect::<Vec<_>>()
        .join(", ")
}

/// The 5 s line's text, per frame over `frames`, the counts taken.
pub(crate) fn line(frames: f64) -> String {
    if !on() {
        return "races with the title: not looked for (VICTORY_RACE_CHECK unset or 0)".into();
    }
    let frames = frames.max(1.0);
    let c: Vec<f64> = COUNTS.iter().map(|a| a.swap(0, Ordering::Relaxed) as f64 / frames).collect();
    let g = |n: N| c[n as usize];
    let mb = |n: N| c[n as usize] / 1e6;
    format!(
        "races with the title per frame (VICTORY_RACE_CHECK; the finds must be 0): refresh: {:.1} guarded blocks copied, \
         {:.2} of them took a write while we read them (torn; {:.2} while a write of ours into title memory was under \
         way), {:.1} blocks copied open (written after the asking, before the copy: not seen); constant fills: {:.1} \
         guarded blocks read, {:.2} torn ({:.2} ours under way), {:.1} read open; copy-back: {:.1} spans written back, \
         {:.2} whose block took a first write between our read and our write ({:.2} while a write of ours was under \
         way), {:.1} spans compared ({:.3} MB; {:.1} past the budget of 512 KiB or 1,024 spans a frame), {:.2} of them \
         with bytes changed between our read and our write ({:.2} while a write of ours was under way): {:.1} bytes \
         the card did not write (lost), {:.1} the card wrote too; {:.1} spans neither compared nor guarded whole \
         (blind, {:.4} MB; most: {}); sends up: {:.1} ranges, {:.2} rewritten on the CPU side while an earlier send of \
         them had not begun ({:.4} MB), {:.2} while it may not have run ({:.4} MB); of those {:.2} small ones compared, \
         {:.2} with bytes changed ({:.1} bytes; {:.2} of them sure), {:.2} not compared (bytes not kept), {:.2} earlier \
         sends no longer followed; fence before the rewrites from the preparation's start {:.1} sends, from the send \
         before {:.1}; the check's own time {:.3} ms (sends) + {:.3} ms (copy-back) + about {:.3} ms (refresh, 1 look \
         in 64 timed){}",
        g(N::RefreshGuarded),
        g(N::RefreshTorn),
        g(N::RefreshTornOurs),
        g(N::RefreshOpen),
        g(N::FillGuarded),
        g(N::FillTorn),
        g(N::FillTornOurs),
        g(N::FillOpen),
        g(N::BackSpans),
        g(N::BackOpened),
        g(N::BackOpenedOurs),
        g(N::BackCompared),
        mb(N::BackComparedBytes),
        g(N::BackOverBudget),
        g(N::BackLostSpans),
        g(N::BackLostOurs),
        g(N::BackLostBytes),
        g(N::BackContestedBytes),
        g(N::BackBlind),
        mb(N::BackBlindBytes),
        blind_most(frames),
        g(N::SendRanges),
        g(N::SendSure),
        mb(N::SendSureBytes),
        g(N::SendMaybe),
        mb(N::SendMaybeBytes),
        g(N::SendCompared),
        g(N::SendChanged),
        g(N::SendChangedBytes),
        g(N::SendChangedSure),
        g(N::SendUnkept),
        g(N::SendDropped),
        g(N::SendTight),
        g(N::SendLoose),
        g(N::CostSendNs) / 1e6,
        g(N::CostBackNs) / 1e6,
        g(N::CostRefreshNs) / 1e6,
        match parts() {
            7 => String::new(),
            p => format!(
                " (parts on: refresh {}, copy-back {}, sends {})",
                p & REFRESH != 0,
                p & BACK != 0,
                p & SENDS_PART != 0
            ),
        }
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A title byte written between our read and our write is lost where
    /// the merge kept the title's byte, contested where it put the card's.
    #[test]
    fn copy_back_counts_title_writes_between_read_and_write() {
        let first = [1u8, 2, 3, 4, 5, 6];
        // The card wrote bytes 1 and 4.
        let merged = [1u8, 9, 3, 4, 9, 6];
        // The title wrote bytes 2 and 4 meanwhile, and byte 5 to its old value.
        let now = [1u8, 2, 7, 4, 8, 6];
        assert_eq!(lost_bytes(&first, &now, &merged), (1, 1));
        assert_eq!(lost_bytes(&first, &first, &merged), (0, 0));
    }

    fn cpu_of(side: &[u8]) -> impl FnMut(usize, &mut [u8]) + '_ {
        move |at, out: &mut [u8]| out.copy_from_slice(&side[at..at + out.len()])
    }

    /// A range rewritten before the card ran the earlier send of it is
    /// found: sure while the signal before that send is not reached, "may"
    /// at it, nothing after it; with the bytes kept, how many changed.
    #[test]
    fn a_rewrite_under_a_send_not_run_is_found_by_the_fence() {
        let mut side = vec![0u8; 3 * BLOCK];
        let mut s = Sends::default();
        let mut f = SendFound::default();
        // Send 1 after signal 10: a small range and a big one.
        s.send(7, side.len(), &[(100, 200), (BLOCK, 3 * BLOCK)], 10, 1, (9, 9), cpu_of(&side), |_| true, &mut f, |_| {});
        assert_eq!(f, SendFound { ranges: 2, ..Default::default() });
        // The title's later bytes in part of the small range.
        side[150] = 1;
        side[151] = 2;
        // Send 2 after signal 11, the card still before signal 10.
        let mut f = SendFound::default();
        let mut finds = Vec::new();
        s.send(7, side.len(), &[(140, 160)], 11, 2, (9, 9), cpu_of(&side), |_| true, &mut f, |o| {
            finds.push((o.lo, o.hi, o.submission, o.sure, o.changed))
        });
        assert_eq!((f.sure, f.sure_bytes, f.compared, f.changed, f.changed_bytes, f.changed_sure), (1, 20, 1, 1, 2, 1));
        assert_eq!(finds, [(140, 160, 1, true, Some(2))]);
        // At signal 10 send 1 may be running; send 2 is not reached.
        let mut f = SendFound::default();
        s.send(7, side.len(), &[(2 * BLOCK, 2 * BLOCK + 8)], 12, 3, (10, 10), cpu_of(&side), |_| true, &mut f, |_| {});
        assert_eq!((f.sure, f.maybe, f.maybe_bytes, f.unkept), (0, 1, 8, 1));
        // Past signal 10 send 1 ran: the same bytes again find nothing.
        let mut f = SendFound::default();
        s.send(7, side.len(), &[(100, 140)], 13, 4, (11, 11), cpu_of(&side), |_| true, &mut f, |_| {});
        assert_eq!((f.sure, f.maybe), (0, 0));
        // Another copy's offsets are not this one's.
        let mut f = SendFound::default();
        s.send(8, side.len(), &[(140, 160)], 13, 4, (9, 9), cpu_of(&side), |_| true, &mut f, |_| {});
        assert_eq!((f.sure, f.maybe), (0, 0));
    }

    /// Bytes rewritten with the same values are found but counted
    /// unchanged; ranges of one send that touch in a piece are one part.
    #[test]
    fn a_rewrite_with_the_same_bytes_is_not_a_change() {
        let side = vec![5u8; BLOCK];
        let mut s = Sends::default();
        let mut f = SendFound::default();
        s.send(1, side.len(), &[(0, 64), (64, 128)], 4, 1, (0, 0), cpu_of(&side), |_| true, &mut f, |_| {});
        let mut f = SendFound::default();
        s.send(1, side.len(), &[(32, 96)], 5, 2, (0, 0), cpu_of(&side), |_| true, &mut f, |_| {});
        assert_eq!((f.sure, f.sure_bytes, f.compared, f.changed), (1, 64, 1, 0));
        assert_eq!(s.saved_alive, 128 + 64);
    }

    /// Two ranges of one send apart in one piece stay apart: a later send
    /// of bytes between them, rewritten since, finds nothing (the earlier
    /// send never took them); one over both finds each, and its bytes are
    /// compared with what each took.
    #[test]
    fn ranges_of_one_send_apart_in_a_piece_are_not_joined() {
        let mut side = vec![0u8; BLOCK];
        let mut s = Sends::default();
        let mut f = SendFound::default();
        s.send(1, side.len(), &[(0, 64), (4096, 4160)], 10, 1, (9, 9), cpu_of(&side), |_| true, &mut f, |_| {});
        assert_eq!(s.saved_alive, 128);
        side[1000] = 7;
        let mut f = SendFound::default();
        let mut finds = Vec::new();
        s.send(1, side.len(), &[(1000, 1010)], 11, 2, (9, 9), cpu_of(&side), |_| true, &mut f, |o| {
            finds.push((o.lo, o.hi, o.changed))
        });
        assert_eq!(f, SendFound { ranges: 1, ..Default::default() });
        assert!(finds.is_empty());
        // Over both of send 1's ranges, one byte of the second rewritten.
        side[4100] = 3;
        let mut f = SendFound::default();
        let mut finds = Vec::new();
        s.send(1, side.len(), &[(32, 4128)], 12, 3, (9, 9), cpu_of(&side), |_| true, &mut f, |o| {
            if o.submission == 1 {
                finds.push((o.lo, o.hi, o.changed))
            }
        });
        // Send 2's (1000, 1010) is under it too, unchanged since.
        assert_eq!((f.sure, f.sure_bytes, f.compared, f.changed, f.changed_bytes), (2, 32 + 32 + 10, 3, 1, 1));
        assert_eq!(finds, [(32, 64, Some(0)), (4096, 4128, Some(1))]);
    }

    /// The fence's two readings: an earlier send the early one shows run
    /// is let go; one the late one shows not begun is sure; else "may".
    #[test]
    fn the_early_and_late_fence_readings_decide_run_sure_and_may() {
        assert_eq!(ran(10, 11, 11), Ran::Before);
        assert_eq!(ran(10, 9, 9), Ran::NotBegun);
        assert_eq!(ran(10, 9, 10), Ran::May);
        assert_eq!(ran(10, 9, 12), Ran::May);
        assert_eq!(ran(10, 10, 10), Ran::May);
        // The card ran send 1 between the early reading and the late one:
        // the rewrite may have come first, so it is found ("may").
        let mut side = vec![0u8; BLOCK];
        let mut s = Sends::default();
        let mut f = SendFound::default();
        s.send(1, side.len(), &[(0, 16)], 10, 1, (9, 9), cpu_of(&side), |_| true, &mut f, |_| {});
        side[4] = 1;
        let mut f = SendFound::default();
        s.send(1, side.len(), &[(0, 16)], 11, 2, (9, 11), cpu_of(&side), |_| true, &mut f, |_| {});
        assert_eq!((f.sure, f.maybe, f.changed, f.changed_sure), (0, 1, 1, 0));
    }

    /// The early reading is the preparation's only if no change of a CPU
    /// side was noted since the last taking; never below the last taking's.
    #[test]
    fn the_early_reading_is_the_preparations_only_without_changes_between() {
        assert_eq!(early_of(Some((20, 5)), (15, 5)), (20, true));
        assert_eq!(early_of(Some((20, 6)), (15, 5)), (15, false));
        assert_eq!(early_of(None, (15, 5)), (15, false));
        assert_eq!(early_of(Some((14, 5)), (15, 5)), (15, true));
    }

    /// Copy-back spans compared: small ones, and those with a block open at
    /// the read up to one piece.
    #[test]
    fn copy_back_compares_small_spans_and_open_ones_up_to_a_piece() {
        assert!(back_wanted(SMALL, false));
        assert!(!back_wanted(SMALL + 1, false));
        assert!(back_wanted(BACK_OPEN_MOST, true));
        assert!(!back_wanted(BACK_OPEN_MOST + 1, true));
        assert_eq!(block_mask(0, 1), 1);
        assert_eq!(block_mask(BLOCK - 1, 2), 3);
        assert_eq!(block_mask(0, 64 * BLOCK), u64::MAX);
        assert_eq!(block_mask(5, 100 * BLOCK), u64::MAX);
    }

    /// A slot the card ran is let go by the sweep; one it has not run stays.
    #[test]
    fn the_sweep_lets_go_of_sends_the_card_ran() {
        let side = vec![0u8; BLOCK];
        let mut s = Sends::default();
        let mut f = SendFound::default();
        s.send(1, side.len(), &[(0, 16)], 4, 1, (0, 0), cpu_of(&side), |_| true, &mut f, |_| {});
        s.send(2, side.len(), &[(0, 16)], 6, 2, (0, 0), cpu_of(&side), |_| true, &mut f, |_| {});
        assert_eq!(s.saved_alive, 32);
        s.sweep(5);
        assert_eq!(s.saved_alive, 16);
        let mut f = SendFound::default();
        s.send(2, side.len(), &[(0, 8)], 7, 3, (5, 5), cpu_of(&side), |_| true, &mut f, |_| {});
        assert_eq!(f.sure, 1);
        let mut f = SendFound::default();
        s.send(1, side.len(), &[(0, 8)], 7, 3, (5, 5), cpu_of(&side), |_| true, &mut f, |_| {});
        assert_eq!((f.sure, f.maybe), (0, 0));
    }

    /// `VICTORY_RACE_CHECK`: none unset or at 0, every part at 1, else the
    /// named.
    #[test]
    fn the_switch_names_its_parts() {
        assert_eq!(parse_parts(None), 0);
        assert_eq!(parse_parts(Some("1")), 7);
        assert_eq!(parse_parts(Some("0")), 0);
        assert_eq!(parse_parts(Some("sends, back")), SENDS_PART | BACK);
        assert_eq!(parse_parts(Some("refresh,bogus")), REFRESH);
    }

    /// The line's rate: the first 32 finds of a kind, then powers of two.
    #[test]
    fn finds_are_said_first_then_at_powers_of_two() {
        assert!((1..=32).all(says));
        assert!(!says(33) && says(64) && !says(65) && says(1024));
    }

    /// The check's cost for a frame like w1's at the waitress shot (11,340
    /// ranges sent up in 34 submissions, one copy, the card two sends
    /// behind): printed, not asserted (timings vary by machine).
    #[test]
    fn the_send_check_costs_little_for_a_frame() {
        let side = vec![0u8; 0xae0_0000];
        let mut s = Sends::default();
        let sends: Vec<Vec<(usize, usize)>> = (0..34usize)
            .map(|send| {
                let mut r: Vec<(usize, usize)> = (0..333)
                    .map(|i| (i * 524_287 + send * 4096) % (side.len() - 8192))
                    .map(|a| (a, a + 5_800))
                    .collect();
                r.sort_unstable();
                r
            })
            .collect();
        let started = std::time::Instant::now();
        let mut found = SendFound::default();
        // The frame's budget of kept bytes, as `sent` gives it.
        let mut kept = 0u64;
        for (send, ranges) in (0..34u64).zip(&sends) {
            let keep = |n: u64| {
                kept += n;
                kept <= SAVE_BUDGET
            };
            s.send(1, side.len(), ranges, send + 10, send, (send + 8, send + 8), cpu_of(&side), keep, &mut found, |_| {});
        }
        eprintln!("send check, the card two sends behind: 34 sends of 333 ranges in {:?} ({found:?})", started.elapsed());
        assert_eq!(found.ranges, 34 * 333);
        // The card caught up at every send.
        let mut s = Sends::default();
        let started = std::time::Instant::now();
        let mut found = SendFound::default();
        let mut kept = 0u64;
        for (send, ranges) in (0..34u64).zip(&sends) {
            let keep = |n: u64| {
                kept += n;
                kept <= SAVE_BUDGET
            };
            s.send(1, side.len(), ranges, send + 10, send, (send + 10, send + 10), cpu_of(&side), keep, &mut found, |_| {});
        }
        eprintln!("send check, the card caught up: 34 sends of 333 ranges in {:?} ({found:?})", started.elapsed());
        assert_eq!((found.sure, found.maybe), (0, 0));
    }
}
