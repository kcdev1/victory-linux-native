//! Card time stamps at the boundaries of our sends (diagnostics,
//! `VICTORY_CARD_STAMPS=1`, or `=parts` for every list of them too; off
//! when unset).
//!
//! Every `ExecuteCommandLists` of ours on the host queue
//! (`Host::send`) gets a list of one time stamp first and one last, in the
//! same call: what the card spent between them is that send's time on the
//! card, with the lists of it running as they do without stamps (unlike
//! `VICTORY_GPU_TIMING`, which runs lists one at a time). With `=1` no
//! stamp goes inside a send: a stamp at `ALL_COMMANDS` may drain the card
//! on NVIDIA.
//!
//! The stamp lists are recorded once, one per slot of a ring ([`Ring`]), a
//! send taking two slots in a row; each resolves its own stamp into the
//! slot's place in a read-back buffer (one query per list, so vkd3d-proton
//! finds no query reset hazard in the call and keeps hoisting resets). The
//! slots are taken before the send, without waiting (a full or busy ring
//! drops the stamps and counts them), and get their ticket after the
//! call: the value of the card clock's next signal (`CardClock`), which
//! the queue meets only after the send, its resolves included. The card clock's thread only
//! passes on how far its fence got ([`landed`]); the stamps' own thread
//! (which also made the heap and the lists, so no send waits for that)
//! reads the slots whose ticket was reached: never the submitting thread,
//! never before the resolve ran, and not the clock's thread, whose idle
//! times would grow by the reading.
//!
//! Each frame-rate line then says, per frame ([`line`]): the card's time
//! in our sends (spans merged), the gaps between a send's end and the next
//! one's start while that one was already sent (apart: those after the
//! present's copy, which hold vkd3d-proton's present blit, sent on the
//! same queue from its own thread without stamps), what the card clock's
//! busy time holds beyond both (the hop to the card and the clock's wake),
//! the time by kind of send, and the largest sends of the last whole
//! frame read.
//!
//! `VICTORY_CARD_STAMPS=parts` splits each send on the card's clock: a
//! stamp before its first list and one after EVERY list of it (stand-ins,
//! uploads ahead, preludes, the title's parts, the check), all in the same
//! call. Each list is labelled where the send is made ([`Label`]); a
//! list's time is from the stamp before it to the stamp after it. The
//! send takes one slot more than its lists then, in a row
//! ([`Ring::take`]). A second line per frame-rate line
//! ([`parts_text`]) gives the card's time by kind of list over all sends
//! and the largest send of the last whole frame read, list by list. The
//! cost: a stamp waits for the lists before it to finish, so lists of one
//! send that overlapped run one after the other, and on NVIDIA each stamp
//! may drain the card; the sends' times may grow by that. `=1` is as
//! before.

use std::cell::Cell;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, TryLockError};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
use windows::core::Interface;

/// How sends are stamped (`VICTORY_CARD_STAMPS`): not at all, first and
/// last (`1`), or after every list too (`parts`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mode {
    Off,
    Sends,
    Parts,
}

fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    if !cfg!(feature = "diagnostics") {
        return Mode::Off;
    }
    *MODE.get_or_init(|| match std::env::var_os("VICTORY_CARD_STAMPS") {
        Some(v) if v == "1" => Mode::Sends,
        Some(v) if v == "parts" => Mode::Parts,
        _ => Mode::Off,
    })
}

/// Whether sends are stamped (`VICTORY_CARD_STAMPS=1` or `=parts`;
/// diagnostics builds only).
pub(crate) fn on() -> bool {
    mode() != Mode::Off
}

/// Whether every list of a send is stamped too (`VICTORY_CARD_STAMPS=parts`):
/// the sends' makers then label their lists ([`Label`]).
pub(crate) fn parts() -> bool {
    mode() == Mode::Parts
}

/// The switch's value, as the lines name it.
fn setting() -> &'static str {
    if parts() { "parts" } else { "1" }
}

/// Kinds of send, as the line names them ([`KIND_NAMES`]).
pub(crate) const TITLE_DIRECT: usize = 0;
pub(crate) const TITLE_COMPUTE: usize = 1;
pub(crate) const TITLE_COPY: usize = 2;
pub(crate) const TITLE_OTHER: usize = 3;
pub(crate) const PRESENT: usize = 4;
pub(crate) const OURS: usize = 5;
pub(crate) const SYNC: usize = 6;
pub(crate) const CARD_COPY: usize = 7;
pub(crate) const FETCH: usize = 8;
pub(crate) const RELAY_FETCH: usize = 9;
pub(crate) const KINDS: usize = 10;

const KIND_NAMES: [&str; KINDS] = [
    "title q0 (direct)",
    "title q2 (compute)",
    "title q3 (copy)",
    "title (other queue)",
    "present",
    "ours",
    "sync",
    "card copy",
    "fetch",
    "relay fetch",
];

thread_local! {
    /// The console queue kind whose submission this thread is handing to
    /// the host now ([`title_queue`]).
    static TITLE_QUEUE: Cell<Option<u32>> = const { Cell::new(None) };
    /// This thread sends the present's copy now ([`presenting`]).
    static PRESENTING: Cell<bool> = const { Cell::new(false) };
}

/// Puts back what [`title_queue`] or [`presenting`] found.
pub(crate) struct Restore(Option<Option<u32>>, Option<bool>);

impl Drop for Restore {
    fn drop(&mut self) {
        if let Some(queue) = self.0 {
            TITLE_QUEUE.with(|q| q.set(queue));
        }
        if let Some(present) = self.1 {
            PRESENTING.with(|p| p.set(present));
        }
    }
}

/// Until the guard goes: what this thread submits is the title's, from a
/// console queue of `kind` (its `D3D12_COMMAND_LIST_TYPE`). Nothing when
/// stamps are off.
pub(crate) fn title_queue(kind: u32) -> Restore {
    if !on() {
        return Restore(None, None);
    }
    Restore(Some(TITLE_QUEUE.with(|q| q.replace(Some(kind)))), None)
}

/// Until the guard goes: what this thread submits is the present's copy.
pub(crate) fn presenting() -> Restore {
    if !on() {
        return Restore(None, None);
    }
    Restore(None, Some(PRESENTING.with(|p| p.replace(true))))
}

/// What a send holds: its kind ([`KIND_NAMES`]) and its lists.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct What {
    pub(crate) kind: usize,
    /// Title parts (or lists of ours in a send of ours).
    pub(crate) lists: u16,
    pub(crate) preludes: u16,
    pub(crate) checks: u16,
}

impl What {
    /// A send of one list of ours of `kind`.
    pub(crate) fn one(kind: usize) -> Self {
        What { kind, lists: 1, preludes: 0, checks: 0 }
    }

    /// A submission's send (`Host::submit`): the title's when this thread
    /// hands one over ([`title_queue`]), the present's when it is the
    /// present's copy, ours otherwise.
    pub(crate) fn submission(present: bool, lists: usize, preludes: usize, checks: usize) -> Self {
        let kind = if present || PRESENTING.with(Cell::get) {
            PRESENT
        } else {
            match TITLE_QUEUE.with(Cell::get) {
                Some(0) => TITLE_DIRECT,
                Some(2) => TITLE_COMPUTE,
                Some(3) => TITLE_COPY,
                Some(_) => TITLE_OTHER,
                None => OURS,
            }
        };
        let n = |v: usize| v.min(u16::MAX as usize) as u16;
        What { kind, lists: n(lists), preludes: n(preludes), checks: n(checks) }
    }

    fn text(&self) -> String {
        let plural = |n: u16, one: &str, many: &str| format!("{n} {}", if n == 1 { one } else { many });
        let title = self.kind <= TITLE_OTHER;
        let mut parts = vec![if title { plural(self.lists, "part", "parts") } else { plural(self.lists, "list", "lists") }];
        if self.preludes > 0 {
            parts.push(plural(self.preludes, "prelude", "preludes"));
        }
        if self.checks > 0 {
            parts.push(plural(self.checks, "check", "checks"));
        }
        parts.join(", ")
    }
}

/// Kinds of list, as the parts line names them ([`Label::key`]).
const LIST_KINDS: usize = 13;

const LIST_NAMES: [&str; LIST_KINDS] = [
    "stand-in",
    "upload",
    "prelude",
    "title part",
    "present list",
    "list of ours",
    "check",
    "mend",
    "sync",
    "card copy",
    "fetch",
    "relay fetch",
    "other",
];

/// What a list of a send is (`VICTORY_CARD_STAMPS=parts`), from what the
/// send's maker knows (`Host::submit`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Label {
    /// `VICTORY_TEXTURE_STANDIN`: the stand-ins' fills ahead of the lists.
    StandIn,
    /// `VICTORY_UPLOADS_AHEAD`: the preludes' uploads ahead of the lists.
    Upload,
    /// A list's prelude (its transitions and twin copies), just before it.
    Prelude,
    /// The submission's n-th list (from 1): a title part in a title
    /// submission; with the first pipeline it binds (its shaders' hashes),
    /// when known.
    Part(u16, Option<Arc<str>>),
    /// The compare of the declared ranges of copies in the card's memory
    /// with their bytes from before, after the lists.
    Check,
    /// `VICTORY_CROSS_COPY_OWN`: the mend in front of a list.
    Mend,
    /// The one list of a send of ours of a kind ([`KIND_NAMES`]).
    One(usize),
    Other,
}

impl Label {
    /// Its place in [`LIST_NAMES`], in a send of `kind`.
    fn key(&self, kind: usize) -> usize {
        match self {
            Label::StandIn => 0,
            Label::Upload => 1,
            Label::Prelude => 2,
            Label::Part(..) if kind <= TITLE_OTHER => 3,
            Label::Part(..) if kind == PRESENT => 4,
            Label::Part(..) => 5,
            Label::Check => 6,
            Label::Mend => 7,
            Label::One(SYNC) => 8,
            Label::One(CARD_COPY) => 9,
            Label::One(FETCH) => 10,
            Label::One(RELAY_FETCH) => 11,
            Label::One(_) | Label::Other => 12,
        }
    }

    /// As the listing of a send of `kind` names it.
    fn text(&self, kind: usize) -> String {
        let Label::Part(n, program) = self else {
            return LIST_NAMES[self.key(kind)].to_owned();
        };
        let name = match self.key(kind) {
            3 => format!("title part {n}"),
            4 => format!("present list {n}"),
            _ => format!("list {n} of ours"),
        };
        match program {
            Some(program) => format!("{name} {program}"),
            None => name,
        }
    }
}

/// The labels of a send whose maker gave none: its one list of ours by
/// the send's kind, else "other".
fn labels_for(what: What, lists: usize) -> Vec<Label> {
    if lists == 1 && what.kind > OURS { vec![Label::One(what.kind)] } else { vec![Label::Other; lists] }
}

/// What the ring holds for a send while it is on the card (at the slot of
/// its first stamp).
#[derive(Clone, Debug, Default)]
struct Meta {
    what: What,
    frame: u64,
    /// The CPU's clock just before the call ([`cpu_now`]).
    sent: u64,
    /// Its stamps: slots of the ring in a row, from its own.
    stamps: usize,
    /// `VICTORY_CARD_STAMPS=parts`: its lists' labels, one less than its
    /// stamps (else none).
    labels: Vec<Label>,
}

/// The ring's bookkeeping (no device): a slot is a stamp; a send takes the
/// slots of its stamps in a row (wrapping), and sends are read in order,
/// each once its ticket is met. Tickets are set without the lock, after
/// the send, at a send's first slot. The lock is held only for the
/// bookkeeping, never while slots are read (the reader holds `reading`
/// for that).
pub(crate) struct Ring {
    state: Mutex<RingState>,
    /// One reader at a time ([`Ring::landed`]).
    reading: Mutex<()>,
    /// Per slot: 0 while taken and not sent yet (or free, or not a send's
    /// first), else the card clock's signal value that follows the send.
    tickets: Box<[AtomicU64]>,
    /// Stamps dropped: the ring full, the ring busy (its lock held past
    /// [`TRIES`] tries, by another send or by the reader's bookkeeping).
    dropped: [AtomicU64; 2],
}

/// Tries at the ring's lock before a send drops its stamps: the lock is
/// held for a few loads and stores at a time, so two sends at once, or a
/// send and the reader, meet without a drop; never a wait.
const TRIES: usize = 64;

struct RingState {
    /// Slots taken so far, and read so far (`read <= next`).
    next: u64,
    read: u64,
    meta: Vec<Meta>,
}

impl Ring {
    pub(crate) fn new(slots: usize) -> Self {
        Ring {
            state: Mutex::new(RingState { next: 0, read: 0, meta: vec![Meta::default(); slots] }),
            reading: Mutex::new(()),
            tickets: (0..slots).map(|_| AtomicU64::new(0)).collect(),
            dropped: [const { AtomicU64::new(0) }; 2],
        }
    }

    fn slots(&self) -> usize {
        self.tickets.len()
    }

    /// The ring's lock within [`TRIES`] tries, or none.
    fn try_state(&self) -> Option<MutexGuard<'_, RingState>> {
        for _ in 0..TRIES {
            match self.state.try_lock() {
                Ok(state) => return Some(state),
                Err(TryLockError::Poisoned(e)) => return Some(e.into_inner()),
                Err(TryLockError::WouldBlock) => std::hint::spin_loop(),
            }
        }
        None
    }

    /// `stamps` slots in a row for a send, without waiting: the first, or
    /// none when fewer are free (still on the card or not read yet), or the
    /// lock stayed held (both counted).
    fn take(&self, mut meta: Meta, stamps: usize) -> Option<usize> {
        let Some(mut state) = self.try_state() else {
            self.dropped[1].fetch_add(1, Ordering::Relaxed);
            return None;
        };
        if stamps == 0 || state.next - state.read + stamps as u64 > self.slots() as u64 {
            drop(state);
            self.dropped[0].fetch_add(1, Ordering::Relaxed);
            return None;
        }
        let slot = (state.next % self.slots() as u64) as usize;
        state.next += stamps as u64;
        meta.stamps = stamps;
        state.meta[slot] = meta;
        Some(slot)
    }

    /// The send of `slot` went to the queue; `ticket` (above 0) is a
    /// signal value the queue meets only after it.
    fn sent(&self, slot: usize, ticket: u64) {
        self.tickets[slot].store(ticket.max(1), Ordering::Release);
    }

    /// Reads, in order, the sends whose ticket `completed` has reached,
    /// and frees their slots; stops at the first that is not sent yet or
    /// not met. Sends read. `read` (given a send's first slot) runs without
    /// the ring's lock (sends take slots meanwhile): the slots it is given
    /// stay taken until it is done.
    fn landed(&self, completed: u64, mut read: impl FnMut(usize, &Meta)) -> usize {
        let _reading = self.reading.lock().unwrap_or_else(|e| e.into_inner());
        let (ready, slots): (Vec<(usize, Meta)>, u64) = {
            let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let mut ready = Vec::new();
            let mut at = state.read;
            while at < state.next {
                let slot = (at % self.slots() as u64) as usize;
                let ticket = self.tickets[slot].load(Ordering::Acquire);
                if ticket == 0 || ticket > completed {
                    break;
                }
                let meta = std::mem::take(&mut state.meta[slot]);
                at += meta.stamps.max(1) as u64;
                ready.push((slot, meta));
            }
            let slots = at - state.read;
            (ready, slots)
        };
        for (slot, meta) in &ready {
            read(*slot, meta);
        }
        if !ready.is_empty() {
            let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            for (slot, _) in &ready {
                self.tickets[*slot].store(0, Ordering::Relaxed);
            }
            state.read += slots;
        }
        ready.len()
    }

    fn take_dropped(&self) -> [u64; 2] {
        [0, 1].map(|i| self.dropped[i].swap(0, Ordering::Relaxed))
    }
}

/// A send read back: its first stamp and last (card ticks), when it was
/// sent (card ticks, through the queue's clock calibration; none without
/// one), what it held, the frame it was sent in, how many stamps it had,
/// and with `VICTORY_CARD_STAMPS=parts` its lists in order with their card
/// ticks ([`split`]; none if its stamps did not split).
#[derive(Clone, Debug)]
pub(crate) struct Rec {
    pub(crate) begin: u64,
    pub(crate) end: u64,
    pub(crate) sent: Option<u64>,
    pub(crate) what: What,
    pub(crate) frame: u64,
    pub(crate) stamps: usize,
    pub(crate) lists: Option<Vec<(Label, u64)>>,
}

/// What [`sums`] makes of a window's sends, in card ticks.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct Sums {
    /// The union of the sends' spans.
    pub(crate) exec: u64,
    /// Between the end of what ran before and a send's start, where that
    /// send had been sent by then; and of those, the ones after the
    /// present's copy (vkd3d-proton's present blit runs there, unstamped).
    pub(crate) gaps: u64,
    pub(crate) after_present: u64,
    /// Sends that found the card done with what was before them (sent
    /// later than it ended), and their time from the send to their start.
    pub(crate) waited: u64,
    pub(crate) hop: u64,
    /// Per kind: the sends' own spans, and how many.
    pub(crate) by_kind: [u64; KINDS],
    pub(crate) sends_by_kind: [u64; KINDS],
    /// The latest end seen (for the next window).
    pub(crate) last_end: Option<Last>,
}

/// The latest end of our sends seen, and whether the send that ended there
/// was the present's copy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Last {
    pub(crate) end: u64,
    pub(crate) present: bool,
}

/// The window's sends, sorted by start, merged: `last_end` the latest end
/// of the window before. Spans that overlap count once in `exec`; a gap
/// counts only if the send after it was already sent when what was before
/// it ended (else the card stood with nothing of ours: the hop, counted
/// apart).
pub(crate) fn sums(recs: &mut [Rec], last_end: Option<Last>) -> Sums {
    recs.sort_by_key(|r| (r.begin, r.end));
    let mut s = Sums { last_end, ..Sums::default() };
    for r in recs.iter() {
        let end = r.end.max(r.begin);
        s.by_kind[r.what.kind] += end - r.begin;
        s.sends_by_kind[r.what.kind] += 1;
        match s.last_end {
            None => s.exec += end - r.begin,
            Some(Last { end: before, present }) => {
                if r.begin > before {
                    match r.sent {
                        Some(sent) if sent > before => {
                            s.waited += 1;
                            s.hop += r.begin - sent.min(r.begin);
                        }
                        _ => {
                            s.gaps += r.begin - before;
                            if present {
                                s.after_present += r.begin - before;
                            }
                        }
                    }
                }
                let from = r.begin.max(before);
                s.exec += end.saturating_sub(from);
            }
        }
        if s.last_end.is_none_or(|l| end > l.end) {
            s.last_end = Some(Last { end, present: r.what.kind == PRESENT });
        }
    }
    s
}

/// The `n` largest sends of the last whole frame among `recs` (the frame
/// before the newest one read), largest first.
pub(crate) fn largest(recs: &[Rec], n: usize) -> Option<(u64, Vec<Rec>)> {
    let newest = recs.iter().map(|r| r.frame).max()?;
    let frame = newest.checked_sub(1)?;
    let mut of: Vec<Rec> = recs.iter().filter(|r| r.frame == frame).cloned().collect();
    if of.is_empty() {
        return None;
    }
    of.sort_by_key(|r| std::cmp::Reverse(r.end.saturating_sub(r.begin)));
    of.truncate(n);
    Some((frame, of))
}

/// A send's stamps (`VICTORY_CARD_STAMPS=parts`: before its first list and
/// after each) as its lists' card ticks, in order: each from the stamp
/// before it to the stamp after it. None when a stamp is 0 (never
/// written) or earlier than the one before it, or there are fewer than two.
pub(crate) fn split(stamps: &[u64]) -> Option<Vec<u64>> {
    if stamps.len() < 2 || stamps.contains(&0) || stamps.windows(2).any(|w| w[1] < w[0]) {
        return None;
    }
    Some(stamps.windows(2).map(|w| w[1] - w[0]).collect())
}

/// Per kind of list ([`LIST_NAMES`]), over every send split by list: the
/// card ticks and how many lists.
pub(crate) fn by_list(recs: &[Rec]) -> [(u64, u64); LIST_KINDS] {
    let mut out = [(0, 0); LIST_KINDS];
    for r in recs {
        for (label, ticks) in r.lists.iter().flatten() {
            let at = label.key(r.what.kind);
            out[at].0 += ticks;
            out[at].1 += 1;
        }
    }
    out
}

/// Lists named one by one in [`listing`] up to [`ALL`] (a title
/// submission of about 100 lists, a prelude and a part each, is named
/// whole); past that the first [`HEAD`] and the last [`TAIL`], those
/// between as one, with the [`BETWEEN`] largest of them named too, each
/// with its place in the send (from 1).
const ALL: usize = 256;
const HEAD: usize = 16;
const TAIL: usize = 32;
const BETWEEN: usize = 8;

/// A send's lists in order, each with its ms on the card (`frequency`
/// card ticks a second); past [`ALL`] lists, those between the first
/// [`HEAD`] and the last [`TAIL`] as one, with the largest of them.
pub(crate) fn listing(rec: &Rec, frequency: u64) -> String {
    let ms = |ticks: u64| ticks as f64 * 1e3 / frequency.max(1) as f64;
    let Some(lists) = &rec.lists else {
        return "not split by list (a stamp 0 or out of order)".to_owned();
    };
    let one = |(label, ticks): &(Label, u64)| format!("{} {:.2}", label.text(rec.what.kind), ms(*ticks));
    if lists.len() <= ALL {
        return lists.iter().map(one).collect::<Vec<_>>().join(", ");
    }
    let between = &lists[HEAD..lists.len() - TAIL];
    let mut largest: Vec<usize> = (0..between.len()).collect();
    // Largest first; of equal ones, the earlier.
    largest.sort_by_key(|&i| (std::cmp::Reverse(between[i].1), i));
    largest.truncate(BETWEEN);
    let named: Vec<String> = largest.iter().map(|&i| format!("#{} {}", HEAD + i + 1, one(&between[i]))).collect();
    let mut out: Vec<String> = lists[..HEAD].iter().map(one).collect();
    out.push(format!(
        "{} lists between {:.2} (the largest of them: {})",
        between.len(),
        ms(between.iter().map(|l| l.1).sum()),
        named.join("; ")
    ));
    out.extend(lists[lists.len() - TAIL..].iter().map(one));
    out.join(", ")
}

/// The parts line's text (`VICTORY_CARD_STAMPS=parts`), per frame over
/// `frames` frames: the card's time by kind of list over every send, and
/// the largest send of the last whole frame among `recs`, list by list;
/// `unsplit` sends whose stamps did not split, `too_many` sends of more
/// lists than the ring takes at once (not stamped).
pub(crate) fn parts_text(recs: &[Rec], frames: f64, frequency: u64, unsplit: u64, too_many: u64) -> String {
    let frequency = frequency.max(1);
    let ms = |ticks: u64| ticks as f64 * 1e3 / frequency as f64;
    let sums = by_list(recs);
    let kinds: Vec<String> = (0..LIST_KINDS)
        .filter(|&k| sums[k].1 > 0)
        .map(|k| format!("{} {:.1} ({:.1} lists)", LIST_NAMES[k], ms(sums[k].0) / frames, sums[k].1 as f64 / frames))
        .collect();
    let largest = match largest(recs, 1) {
        Some((frame, of)) => {
            let r = &of[0];
            format!(
                "frame {frame}'s largest send: {} {:.2} ms ({}), its lists in order, ms: {}",
                KIND_NAMES[r.what.kind],
                ms(r.end - r.begin),
                r.what.text(),
                listing(r, frequency)
            )
        }
        None => "no whole frame read".to_owned(),
    };
    format!(
        "card stamps by list per frame (VICTORY_CARD_STAMPS=parts): card ms by kind of list: {}; not split by list: \
         a stamp 0 or out of order {unsplit}, more lists than the ring takes at once {too_many}; {largest}",
        if kinds.is_empty() { "none".to_owned() } else { kinds.join(", ") },
    )
}

/// The CPU clock the queue's calibration uses: CLOCK_MONOTONIC in ns on
/// Linux (vkd3d-proton's `VK_TIME_DOMAIN_CLOCK_MONOTONIC`), the
/// performance counter on Windows; and its ticks a second.
fn cpu_now() -> (u64, u64) {
    #[cfg(not(windows))]
    {
        let mut now = libc::timespec { tv_sec: 0, tv_nsec: 0 };
        // SAFETY: a valid out pointer.
        unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut now) };
        (now.tv_sec as u64 * 1_000_000_000 + now.tv_nsec as u64, 1_000_000_000)
    }
    #[cfg(windows)]
    {
        let (mut count, mut frequency) = (0, 0);
        // SAFETY: valid out pointers.
        unsafe {
            windows_sys::Win32::System::Performance::QueryPerformanceCounter(&mut count);
            windows_sys::Win32::System::Performance::QueryPerformanceFrequency(&mut frequency);
        }
        (count as u64, frequency.max(1) as u64)
    }
}

/// Slots of the ring: sends on the card or not read yet. About 60 sends a
/// frame and a few frames in the air. Each holds two stamps.
const SLOTS: usize = 512;

/// Stamps of the ring with `VICTORY_CARD_STAMPS=parts`: one more than its
/// lists a send (about 60 sends a frame, most of one list, and the title's
/// submissions of up to a few dozen parts and their preludes), a few
/// frames in the air. A send of more lists than half of them is not
/// stamped (counted).
const PART_STAMPS: usize = 4096;

/// Sends not stamped by list for having too many lists, and sends whose
/// stamps did not split ([`split`]), since the last line.
static TOO_MANY: AtomicU64 = AtomicU64::new(0);
static UNSPLIT: AtomicU64 = AtomicU64::new(0);

/// The most sends kept for one frame-rate line (about 5 s).
const KEPT: usize = 1 << 16;

/// The device side: the query heap, the read-back buffer (mapped), the
/// stamp lists of each slot, the queue (for its calibration) and what was
/// read since the last line.
struct Stamps {
    _heap: ID3D12QueryHeap,
    _back: ID3D12Resource,
    _allocator: ID3D12CommandAllocator,
    /// The mapped read-back buffer: per slot of the ring, its stamp.
    data: *const u64,
    /// Per slot of the ring, the list of its stamp (a time stamp and its
    /// resolve into the slot's place).
    lists: Vec<ID3D12CommandList>,
    ring: Ring,
    queue: ID3D12CommandQueue,
    /// Card ticks a second.
    frequency: u64,
    /// The latest calibration (card ticks, CPU clock, CPU ticks a second),
    /// and when it was taken ([`cpu_now`]).
    calibration: Mutex<Option<((u64, u64, u64), u64)>>,
    /// Read since the last line: the sends, and those beyond [`KEPT`].
    read: Mutex<(Vec<Rec>, u64)>,
}

// SAFETY: free-threaded D3D12 objects; the mapping is read by one thread
// (under the ring's lock) at slots no send is using.
unsafe impl Send for Stamps {}
// SAFETY: as above.
unsafe impl Sync for Stamps {}

static STAMPS: OnceLock<Option<Stamps>> = OnceLock::new();

/// The window carried from line to line: the latest end read.
static LAST_END: Mutex<Option<Last>> = Mutex::new(None);

/// The newest card clock value passed on by [`landed`], and the stamps'
/// thread, which reads up to it.
static LANDED: AtomicU64 = AtomicU64::new(0);
static READER: OnceLock<std::thread::Thread> = OnceLock::new();

/// What the stamps' thread makes its objects with.
struct Device(ID3D12Device, ID3D12CommandQueue);

// SAFETY: free-threaded D3D12 objects.
unsafe impl Send for Device {}

/// The stamps once made; until then (and if they could not be made) none,
/// and the first ask starts the stamps' thread, which makes them: no send
/// waits for the heap and the lists.
fn stamps(device: &ID3D12Device, queue: &ID3D12CommandQueue) -> Option<&'static Stamps> {
    static STARTED: AtomicBool = AtomicBool::new(false);
    if let Some(stamps) = STAMPS.get() {
        return stamps.as_ref();
    }
    if !STARTED.swap(true, Ordering::AcqRel) {
        let with = Device(device.clone(), queue.clone());
        if let Err(e) = std::thread::Builder::new().name("victory-card-stamps".into()).spawn(move || make_and_read(with)) {
            tracing::warn!(error = %e, "no card stamps: no thread for them");
            let _ = STAMPS.set(None);
        }
    }
    None
}

/// The stamps' thread: makes the heap and the lists, then reads the slots
/// up to what [`landed`] passed on, each time it does.
fn make_and_read(with: Device) {
    let made = make(&with.0, &with.1);
    match &made {
        Ok(_) if parts() => tracing::info!(
            "card stamps on (VICTORY_CARD_STAMPS=parts): a time stamp before the first list of each send of ours to the \
             host queue and after every list of it, in the same call, {PART_STAMPS} stamps; costs: a stamp between lists \
             waits for the lists before it (lists of a send that overlapped run one after the other) and may drain the \
             card on NVIDIA, so the sends' card times may grow"
        ),
        Ok(_) => tracing::info!(
            "card stamps on (VICTORY_CARD_STAMPS=1): a time stamp first and last in each send of ours to the host queue, \
             {SLOTS} slots"
        ),
        Err(e) => tracing::warn!(error = %e, "no card stamps: the query heap or the stamp lists could not be made"),
    }
    let _ = STAMPS.set(made.ok());
    let Some(Some(stamps)) = STAMPS.get() else {
        return;
    };
    let _ = READER.set(std::thread::current());
    let mut done = 0;
    loop {
        let completed = LANDED.load(Ordering::Acquire);
        if completed > done {
            read_landed(stamps, completed);
            done = completed;
        } else {
            std::thread::park();
        }
    }
}

fn make(device: &ID3D12Device, queue: &ID3D12CommandQueue) -> windows::core::Result<Stamps> {
    // A list run again after it closed is fine unless vkd3d-proton records
    // lists for one submission only.
    if std::env::var("VKD3D_CONFIG").is_ok_and(|c| c.contains("one_time_submit")) {
        return Err(windows::core::Error::empty());
    }
    let count = if parts() { PART_STAMPS } else { 2 * SLOTS } as u32;
    let mut heap: Option<ID3D12QueryHeap> = None;
    let mut back: Option<ID3D12Resource> = None;
    let readback = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: u64::from(count) * 8,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        ..Default::default()
    };
    // SAFETY: plain object creation and recording of our own lists; the
    // read-back buffer stays mapped for its life (allowed for read-back
    // heaps).
    unsafe {
        device.CreateQueryHeap(&D3D12_QUERY_HEAP_DESC { Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP, Count: count, NodeMask: 0 }, &mut heap)?;
        device.CreateCommittedResource(&readback, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COPY_DEST, None, &mut back)?;
        let (Some(heap), Some(back)) = (heap, back) else {
            return Err(windows::core::Error::empty());
        };
        let mut data = std::ptr::null_mut();
        back.Map(0, Some(&D3D12_RANGE { Begin: 0, End: count as usize * 8 }), Some(&mut data))?;
        let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)?;
        // With `=1` a send takes two slots in a row from an even one: the
        // pair of lists of each, as before.
        let mut lists = Vec::with_capacity(count as usize);
        for at in 0..count {
            let list: ID3D12GraphicsCommandList = device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None)?;
            list.EndQuery(&heap, D3D12_QUERY_TYPE_TIMESTAMP, at);
            list.ResolveQueryData(&heap, D3D12_QUERY_TYPE_TIMESTAMP, at, 1, &back, u64::from(at) * 8);
            list.Close()?;
            lists.push(list.cast()?);
        }
        let frequency = queue.GetTimestampFrequency()?;
        Ok(Stamps {
            _heap: heap,
            _back: back,
            _allocator: allocator,
            data: data.cast::<u64>().cast_const(),
            lists,
            ring: Ring::new(count as usize),
            queue: queue.clone(),
            frequency: frequency.max(1),
            calibration: Mutex::new(None),
            read: Mutex::new((Vec::new(), 0)),
        })
    }
}

/// `ExecuteCommandLists(lists)` on `queue`, stamped first and last when
/// stamps are on and the ring has room, and after every list too with
/// `VICTORY_CARD_STAMPS=parts` (`labels`: what each list is, from the
/// send's maker; given none, or not one each, [`labels_for`]); `ticket`
/// gives the value of the card clock's next signal, asked after the call.
///
/// # Safety
/// As `ExecuteCommandLists`: closed lists whose objects live until they ran.
pub(crate) unsafe fn send(
    device: &ID3D12Device,
    queue: &ID3D12CommandQueue,
    lists: &[Option<ID3D12CommandList>],
    what: What,
    labels: &[Label],
    ticket: impl FnOnce() -> u64,
) {
    let stamps = if on() { stamps(device, queue) } else { None };
    let Some(stamps) = stamps else {
        // SAFETY: the caller's.
        unsafe { queue.ExecuteCommandLists(lists) };
        return;
    };
    // A send of no lists gets two stamps, as with `=1`.
    let by_list = parts() && !lists.is_empty();
    let count = if by_list { lists.len() + 1 } else { 2 };
    if count > stamps.lists.len() / 2 {
        TOO_MANY.fetch_add(1, Ordering::Relaxed);
        // SAFETY: the caller's.
        unsafe { queue.ExecuteCommandLists(lists) };
        return;
    }
    let labels = match by_list {
        false => Vec::new(),
        true if labels.len() == lists.len() => labels.to_vec(),
        true => labels_for(what, lists.len()),
    };
    let meta = Meta { what, frame: crate::frame::current(), sent: cpu_now().0, stamps: count, labels };
    let Some(slot) = stamps.ring.take(meta, count) else {
        // SAFETY: the caller's.
        unsafe { queue.ExecuteCommandLists(lists) };
        return;
    };
    let stamp = |k: usize| Some(stamps.lists[(slot + k) % stamps.lists.len()].clone());
    let mut all: Vec<Option<ID3D12CommandList>> = Vec::with_capacity(lists.len() + count);
    all.push(stamp(0));
    if by_list {
        for (i, list) in lists.iter().enumerate() {
            all.push(list.clone());
            all.push(stamp(i + 1));
        }
    } else {
        all.extend(lists.iter().cloned());
        all.push(stamp(1));
    }
    // SAFETY: the caller's lists; the slots' stamp lists are closed and
    // not on the card (their slots were read, or never used).
    unsafe { queue.ExecuteCommandLists(&all) };
    stamps.ring.sent(slot, ticket());
}

/// The card clock's fence reached `completed` (its thread, after its wait):
/// the stamps' thread reads the slots it covers. Only an atomic and a wake
/// here, so the clock's idle times stay as they were.
pub(crate) fn landed(completed: u64) {
    if !matches!(STAMPS.get(), Some(Some(_))) {
        return;
    }
    LANDED.fetch_max(completed, Ordering::Release);
    if let Some(reader) = READER.get() {
        reader.unpark();
    }
}

/// The stamps' thread: the slots whose ticket `completed` reached are read.
fn read_landed(stamps: &Stamps, completed: u64) {
    // The calibration, at most four times a second.
    let (now, _) = cpu_now();
    let calibration = {
        let mut c = stamps.calibration.lock().unwrap_or_else(|e| e.into_inner());
        if c.is_none_or(|(_, at)| now.saturating_sub(at) > 250_000_000) {
            let (mut gpu, mut cpu) = (0u64, 0u64);
            // SAFETY: valid out pointers.
            let ok = unsafe { stamps.queue.GetClockCalibration(&mut gpu, &mut cpu) }.is_ok() && gpu != 0 && cpu != 0;
            let (_, per_second) = cpu_now();
            *c = Some((if ok { (gpu, cpu, per_second) } else { (0, 0, 0) }, now));
        }
        c.and_then(|(cal, _)| (cal.0 != 0).then_some(cal))
    };
    let to_card = |cpu: u64| {
        calibration.map(|(gpu, at, per_second)| {
            let delta = (i128::from(cpu) - i128::from(at)) * i128::from(stamps.frequency) / i128::from(per_second);
            (i128::from(gpu) + delta).max(0) as u64
        })
    };
    let mut got: Vec<Rec> = Vec::new();
    let slots = stamps.lists.len();
    stamps.ring.landed(completed, |slot, meta| {
        // SAFETY: the slots' resolves ran (the send's ticket was met) and no
        // send uses them until they are freed.
        let values: Vec<u64> =
            (0..meta.stamps.max(1)).map(|k| unsafe { stamps.data.add((slot + k) % slots).read_volatile() }).collect();
        let (begin, end) = (values[0], values[values.len() - 1]);
        let lists = if meta.labels.is_empty() {
            None
        } else {
            match split(&values) {
                Some(ticks) if ticks.len() == meta.labels.len() => Some(meta.labels.iter().cloned().zip(ticks).collect()),
                _ => {
                    UNSPLIT.fetch_add(1, Ordering::Relaxed);
                    None
                }
            }
        };
        got.push(Rec {
            begin,
            end,
            sent: to_card(meta.sent),
            what: meta.what,
            frame: meta.frame,
            stamps: values.len(),
            lists,
        });
    });
    if got.is_empty() {
        return;
    }
    let mut read = stamps.read.lock().unwrap_or_else(|e| e.into_inner());
    let room = KEPT.saturating_sub(read.0.len());
    read.1 += got.len().saturating_sub(room) as u64;
    got.truncate(room);
    read.0.extend(got);
}

/// The frame-rate line's part: per frame over `frames` frames, with
/// `busy_ms` the card clock's busy time a frame.
pub(crate) fn line(frames: f64, busy_ms: f64) {
    let Some(Some(stamps)) = STAMPS.get() else {
        return;
    };
    let (mut recs, beyond) = std::mem::take(&mut *stamps.read.lock().unwrap_or_else(|e| e.into_inner()));
    let [full, busy] = stamps.ring.take_dropped();
    let calibrated = stamps.calibration.lock().unwrap_or_else(|e| e.into_inner()).is_some_and(|(c, _)| c.0 != 0);
    let bad = recs.iter().filter(|r| r.begin == 0 || r.end < r.begin).count();
    recs.retain(|r| r.begin != 0 && r.end >= r.begin);
    let s = {
        let mut last = LAST_END.lock().unwrap_or_else(|e| e.into_inner());
        let s = sums(&mut recs, *last);
        *last = s.last_end;
        s
    };
    let ms = |ticks: u64| ticks as f64 * 1e3 / stamps.frequency as f64 / frames;
    let (exec, gaps, after_present) = (ms(s.exec), ms(s.gaps), ms(s.after_present));
    let by_kind: Vec<String> = (0..KINDS)
        .filter(|&k| s.sends_by_kind[k] > 0)
        .map(|k| format!("{} {:.1} ({:.1} sends)", KIND_NAMES[k], ms(s.by_kind[k]), s.sends_by_kind[k] as f64 / frames))
        .collect();
    let largest = match largest(&recs, 12) {
        Some((frame, of)) => {
            let sends: Vec<String> = of
                .iter()
                .map(|r| {
                    let ticks = r.end - r.begin;
                    format!("{} {:.2} ms ({})", KIND_NAMES[r.what.kind], ticks as f64 * 1e3 / stamps.frequency as f64, r.what.text())
                })
                .collect();
            format!("frame {frame}'s 12 largest sends: {}", sends.join(", "))
        }
        None => "no whole frame read".to_owned(),
    };
    tracing::info!(
        "card stamps per frame (VICTORY_CARD_STAMPS={}): card exec ms {exec:.1}, card gaps ms {gaps:.1} (after the present's \
         copy {after_present:.1}: holds vkd3d-proton's present blit, not stamped), hop and wake ms {:.1} (card busy \
         {busy_ms:.1} less exec and gaps); sends that found the card done before them {:.1}, their send to start \
         ms {:.1}; card exec ms by kind: {}; stamps read {:.1} ({:.1} sends), dropped: ring full {full}, ring busy {busy}, \
         beyond the window {beyond}, bad {bad}{}; {largest}",
        setting(),
        busy_ms - exec - gaps,
        s.waited as f64 / frames,
        ms(s.hop),
        if by_kind.is_empty() { "none".to_owned() } else { by_kind.join(", ") },
        recs.iter().map(|r| r.stamps).sum::<usize>() as f64 / frames,
        recs.len() as f64 / frames,
        if calibrated { "" } else { " (no clock calibration: every gap counted)" },
    );
    if parts() {
        let (unsplit, too_many) = (UNSPLIT.swap(0, Ordering::Relaxed), TOO_MANY.swap(0, Ordering::Relaxed));
        tracing::info!("{}", parts_text(&recs, frames, stamps.frequency, unsplit, too_many));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rec(begin: u64, end: u64, sent: Option<u64>, kind: usize) -> Rec {
        Rec { begin, end, sent, what: What::one(kind), frame: 0, stamps: 2, lists: None }
    }

    #[test]
    fn spans_merge_and_gaps_count_only_while_the_next_send_was_sent() {
        // Out of order on purpose: they are sorted by start.
        let mut recs = vec![
            // Sent at 5 before the one before ended (10): a gap 10..12.
            rec(12, 20, Some(5), TITLE_DIRECT),
            rec(0, 10, Some(0), SYNC),
            // Overlaps 12..20: counts 20..25 only.
            rec(15, 25, Some(14), CARD_COPY),
            // Sent at 40, after the card ended at 25: no gap, a hop 40..42.
            rec(42, 50, Some(40), PRESENT),
            // Inside 42..50 entirely.
            rec(44, 46, Some(41), OURS),
        ];
        let s = sums(&mut recs, None);
        assert_eq!(s.exec, 10 + 8 + 5 + 8);
        assert_eq!(s.gaps, 2);
        assert_eq!((s.waited, s.hop), (1, 2));
        assert_eq!(s.by_kind[TITLE_DIRECT], 8);
        assert_eq!(s.by_kind[CARD_COPY], 10);
        assert_eq!(s.by_kind[OURS], 2);
        assert_eq!(s.sends_by_kind.iter().sum::<u64>(), 5);
        // The present's copy ended last (50): the next window's first gap
        // is after it.
        assert_eq!(s.last_end, Some(Last { end: 50, present: true }));
        assert_eq!(s.after_present, 0);
    }

    #[test]
    fn gaps_after_the_present_copy_are_counted_apart() {
        let mut recs = vec![
            rec(0, 10, Some(0), PRESENT),
            // Sent at 5, starts at 13: the 3 after the present's copy.
            rec(13, 20, Some(5), TITLE_DIRECT),
            // Sent at 15, starts at 22: a gap of 2 after a title send.
            rec(22, 30, Some(15), SYNC),
        ];
        let s = sums(&mut recs, None);
        assert_eq!((s.gaps, s.after_present), (5, 3));
        assert_eq!(s.last_end, Some(Last { end: 30, present: false }));
        // Carried over: the window before ended with the present's copy.
        let mut recs = vec![rec(104, 110, Some(90), TITLE_DIRECT)];
        let s = sums(&mut recs, Some(Last { end: 100, present: true }));
        assert_eq!((s.gaps, s.after_present), (4, 4));
    }

    #[test]
    fn the_window_before_carries_its_last_end() {
        // The window before ended at 100; this one's first send was sent
        // at 90: a gap 100..103; its start before 100 is not counted twice.
        let mut recs = vec![rec(103, 110, Some(90), TITLE_COMPUTE)];
        let before = Some(Last { end: 100, present: false });
        let s = sums(&mut recs, before);
        assert_eq!((s.exec, s.gaps, s.waited, s.after_present), (7, 3, 0, 0));
        let mut recs = vec![rec(95, 110, Some(90), TITLE_COMPUTE)];
        let s = sums(&mut recs, before);
        assert_eq!((s.exec, s.gaps), (10, 0));
        assert_eq!(s.by_kind[TITLE_COMPUTE], 15);
    }

    #[test]
    fn without_a_calibration_every_gap_counts() {
        let mut recs = vec![rec(0, 10, None, SYNC), rec(30, 40, None, SYNC)];
        let s = sums(&mut recs, None);
        assert_eq!((s.exec, s.gaps, s.waited, s.hop), (20, 20, 0, 0));
    }

    #[test]
    fn an_empty_window_keeps_the_last_end() {
        let last = Some(Last { end: 7, present: true });
        let s = sums(&mut [], last);
        assert_eq!(s, Sums { last_end: last, ..Sums::default() });
    }

    #[test]
    fn the_largest_sends_are_of_the_last_whole_frame() {
        let mut recs = Vec::new();
        for (frame, len) in [(4u64, 50u64), (5, 1), (5, 9), (5, 3), (6, 70)] {
            recs.push(Rec { frame, ..rec(0, len, None, TITLE_DIRECT) });
        }
        let (frame, of) = largest(&recs, 2).unwrap();
        assert_eq!(frame, 5);
        assert_eq!(of.iter().map(|r| r.end).collect::<Vec<_>>(), [9, 3]);
        assert!(largest(&[], 12).is_none());
    }

    #[test]
    fn ring_reads_in_order_only_what_the_fence_reached() {
        let ring = Ring::new(4);
        let meta = |frame| Meta { frame, ..Meta::default() };
        let a = ring.take(meta(1), 1).unwrap();
        let b = ring.take(meta(2), 1).unwrap();
        let c = ring.take(meta(3), 1).unwrap();
        assert_eq!((a, b, c), (0, 1, 2));
        // b and c sent, a not yet: nothing is read past a.
        ring.sent(b, 5);
        ring.sent(c, 6);
        assert_eq!(ring.landed(100, |_, _| panic!("a is not sent")), 0);
        ring.sent(a, 7);
        // The fence at 6: a's ticket 7 is not met, so b and c wait too.
        assert_eq!(ring.landed(6, |_, _| panic!("a's ticket is not met")), 0);
        let mut frames = Vec::new();
        assert_eq!(ring.landed(7, |slot, m| frames.push((slot, m.frame))), 3);
        assert_eq!(frames, [(0, 1), (1, 2), (2, 3)]);
        // Read slots are free again, and taken in turn.
        assert_eq!(ring.take(meta(4), 1), Some(3));
        assert_eq!(ring.take(meta(5), 1), Some(0));
    }

    #[test]
    fn a_full_ring_drops_and_counts() {
        let ring = Ring::new(2);
        let first = ring.take(Meta::default(), 1).unwrap();
        ring.take(Meta::default(), 1).unwrap();
        assert_eq!(ring.take(Meta::default(), 1), None);
        assert_eq!(ring.take(Meta::default(), 1), None);
        assert_eq!(ring.take_dropped(), [2, 0]);
        assert_eq!(ring.take_dropped(), [0, 0]);
        ring.sent(first, 1);
        assert_eq!(ring.landed(1, |_, _| {}), 1);
        assert!(ring.take(Meta::default(), 1).is_some());
    }

    #[test]
    fn a_ring_whose_lock_stays_held_drops_without_waiting() {
        let ring = Ring::new(2);
        let held = ring.state.lock().unwrap();
        assert_eq!(ring.take(Meta::default(), 1), None);
        drop(held);
        assert_eq!(ring.take_dropped(), [0, 1]);
    }

    #[test]
    fn sends_take_slots_while_the_reader_reads() {
        let ring = Ring::new(3);
        let a = ring.take(Meta::default(), 1).unwrap();
        ring.sent(a, 1);
        let mut taken = Vec::new();
        assert_eq!(
            ring.landed(1, |slot, _| {
                // Not free yet while it is read: the ring of 3 has 2 left.
                taken.push(ring.take(Meta::default(), 1));
                taken.push(ring.take(Meta::default(), 1));
                taken.push(ring.take(Meta::default(), 1));
                assert_eq!(slot, a);
            }),
            1
        );
        assert_eq!(taken, [Some(1), Some(2), None]);
        assert_eq!(ring.take_dropped(), [1, 0]);
        // Read, it is free again.
        assert_eq!(ring.take(Meta::default(), 1), Some(0));
    }

    #[test]
    fn two_sends_at_once_both_get_a_slot() {
        let ring = std::sync::Arc::new(Ring::new(4096));
        let threads: Vec<_> = (0..4)
            .map(|_| {
                let ring = ring.clone();
                std::thread::spawn(move || (0..1000).filter(|_| ring.take(Meta::default(), 1).is_some()).count())
            })
            .collect();
        let got: usize = threads.into_iter().map(|t| t.join().unwrap()).sum();
        // A drop is right only when a holder was put off the core inside
        // the lock: rare, and every one is counted.
        let [full, busy] = ring.take_dropped();
        assert_eq!((full, got as u64 + busy), (0, 4000));
        assert!(busy < 400, "{busy} of 4000 sends dropped as busy");
    }

    #[test]
    fn a_ticket_of_zero_still_counts_as_sent() {
        let ring = Ring::new(2);
        let slot = ring.take(Meta::default(), 1).unwrap();
        ring.sent(slot, 0);
        assert_eq!(ring.landed(1, |_, _| {}), 1);
    }

    #[test]
    fn sends_are_named_by_what_they_hold() {
        let w = What { kind: TITLE_DIRECT, lists: 3, preludes: 2, checks: 1 };
        assert_eq!(w.text(), "3 parts, 2 preludes, 1 check");
        assert_eq!(What::one(SYNC).text(), "1 list");
        // A queue kind is noted only with stamps on.
        let _q = title_queue(2);
        assert_eq!(What::submission(false, 1, 0, 0).kind, if on() { TITLE_COMPUTE } else { OURS });
        assert_eq!(What::submission(true, 1, 0, 1).kind, PRESENT);
    }

    fn part(n: u16) -> Label {
        Label::Part(n, None)
    }

    /// A send of `kind` in `frame` split by list: its stamps from 1000 on,
    /// each list `ticks` long.
    fn split_rec(kind: usize, frame: u64, lists: &[(Label, u64)]) -> Rec {
        let mut stamps = vec![1000];
        for (_, ticks) in lists {
            stamps.push(stamps[stamps.len() - 1] + ticks);
        }
        let ticks = split(&stamps).unwrap();
        Rec {
            begin: stamps[0],
            end: stamps[stamps.len() - 1],
            sent: None,
            what: What { kind, lists: 1, preludes: 0, checks: 0 },
            frame,
            stamps: stamps.len(),
            lists: Some(lists.iter().map(|(l, _)| l.clone()).zip(ticks).collect()),
        }
    }

    #[test]
    fn a_sends_stamps_split_into_its_lists() {
        assert_eq!(split(&[10, 12, 12, 30]), Some(vec![2, 0, 18]));
        assert_eq!(split(&[10, 11]), Some(vec![1]));
        // Never written, out of order, or too few: not split.
        assert_eq!(split(&[10, 0, 30]), None);
        assert_eq!(split(&[10, 9, 30]), None);
        assert_eq!(split(&[10]), None);
        assert_eq!(split(&[]), None);
    }

    #[test]
    fn lists_are_named_by_their_kind_and_the_sends() {
        assert_eq!(part(3).text(TITLE_DIRECT), "title part 3");
        assert_eq!(part(1).text(PRESENT), "present list 1");
        assert_eq!(part(2).text(OURS), "list 2 of ours");
        let program = Label::Part(4, Some(Arc::from("[compute 1234abcd]")));
        assert_eq!(program.text(TITLE_COMPUTE), "title part 4 [compute 1234abcd]");
        assert_eq!(Label::Check.text(TITLE_DIRECT), "check");
        assert_eq!(Label::One(SYNC).text(SYNC), "sync");
        assert_eq!(Label::One(RELAY_FETCH).text(RELAY_FETCH), "relay fetch");
        // Sends whose maker gave no labels: their one list by the send.
        assert_eq!(labels_for(What::one(CARD_COPY), 1), [Label::One(CARD_COPY)]);
        assert_eq!(labels_for(What::one(OURS), 2), [Label::Other, Label::Other]);
        assert_eq!(labels_for(What { kind: TITLE_DIRECT, lists: 1, preludes: 0, checks: 0 }, 1), [Label::Other]);
    }

    #[test]
    fn lists_are_summed_by_kind_over_every_send() {
        let recs = vec![
            split_rec(TITLE_DIRECT, 5, &[(Label::StandIn, 1), (Label::Prelude, 2), (part(1), 10), (Label::Prelude, 3), (part(2), 20), (Label::Check, 40)]),
            split_rec(PRESENT, 5, &[(part(1), 4)]),
            split_rec(SYNC, 6, &[(Label::One(SYNC), 7)]),
            // Not split: counts nowhere.
            Rec { lists: None, ..split_rec(TITLE_DIRECT, 6, &[(part(1), 100)]) },
        ];
        let sums = by_list(&recs);
        let at = |name: &str| sums[LIST_NAMES.iter().position(|n| *n == name).unwrap()];
        assert_eq!(at("stand-in"), (1, 1));
        assert_eq!(at("prelude"), (5, 2));
        assert_eq!(at("title part"), (30, 2));
        assert_eq!(at("present list"), (4, 1));
        assert_eq!(at("check"), (40, 1));
        assert_eq!(at("sync"), (7, 1));
        assert_eq!(sums.iter().map(|s| s.1).sum::<u64>(), 8);
    }

    #[test]
    fn the_largest_send_is_listed_list_by_list() {
        let recs = vec![
            split_rec(TITLE_DIRECT, 4, &[(part(1), 900_000)]),
            split_rec(TITLE_DIRECT, 5, &[(Label::Upload, 1_000), (Label::Prelude, 2_000), (part(1), 10_000), (Label::Check, 300_000)]),
            split_rec(SYNC, 5, &[(Label::One(SYNC), 5_000)]),
            split_rec(SYNC, 6, &[(Label::One(SYNC), 1)]),
        ];
        // 1 MHz: a tick is a microsecond.
        let (frame, of) = largest(&recs, 1).unwrap();
        assert_eq!(frame, 5);
        assert_eq!(listing(&of[0], 1_000_000), "upload 1.00, prelude 2.00, title part 1 10.00, check 300.00");
        let text = parts_text(&recs, 2.0, 1_000_000, 3, 0);
        assert_eq!(
            text,
            "card stamps by list per frame (VICTORY_CARD_STAMPS=parts): card ms by kind of list: upload 0.5 (0.5 \
             lists), prelude 1.0 (0.5 lists), title part 455.0 (1.0 lists), check 150.0 (0.5 lists), sync 2.5 (1.0 \
             lists); not split by list: a stamp 0 or out of order 3, more lists than the ring takes at once 0; frame \
             5's largest send: title q0 (direct) 313.00 ms (1 part), its lists in order, ms: upload 1.00, prelude \
             2.00, title part 1 10.00, check 300.00"
        );
        assert_eq!(parts_text(&[], 1.0, 1, 0, 0).rsplit("; ").next(), Some("no whole frame read"));
        let unsplit = Rec { lists: None, ..recs[1].clone() };
        assert_eq!(listing(&unsplit, 1), "not split by list (a stamp 0 or out of order)");
    }

    #[test]
    fn a_title_submission_is_listed_whole_with_a_slow_list_in_the_middle() {
        // About 60 parts, a prelude each, plus upload and check: 122
        // lists, the slow one far from either end.
        let mut lists = vec![(Label::Upload, 1_000)];
        for n in 1..=60 {
            lists.push((Label::Prelude, 1_000));
            lists.push((part(n), if n == 20 { 250_000 } else { 1_000 }));
        }
        lists.push((Label::Check, 1_000));
        let r = split_rec(TITLE_DIRECT, 0, &lists);
        let text = listing(&r, 1_000_000);
        let items: Vec<&str> = text.split(", ").collect();
        assert_eq!(items.len(), 122);
        assert_eq!(items[0], "upload 1.00");
        assert_eq!(items[40], "title part 20 250.00");
        assert_eq!(items[121], "check 1.00");
        assert!(!text.contains("between"));
    }

    #[test]
    fn a_very_long_send_names_the_largest_lists_between_its_head_and_tail() {
        let lists: Vec<(Label, u64)> = (1..=300)
            .map(|n| {
                let ticks = match n {
                    100 => 250_000,
                    150 | 200 => 5_000,
                    _ => 1_000,
                };
                (part(n), ticks)
            })
            .collect();
        let r = split_rec(TITLE_DIRECT, 0, &lists);
        let text = listing(&r, 1_000_000);
        let items: Vec<&str> = text.split(", ").collect();
        assert_eq!(items.len(), HEAD + 1 + TAIL);
        assert_eq!(items[0], "title part 1 1.00");
        assert_eq!(items[HEAD - 1], "title part 16 1.00");
        // 252 lists between: 249 of 1.00, one of 250.00, two of 5.00.
        assert_eq!(
            items[HEAD],
            "252 lists between 509.00 (the largest of them: #100 title part 100 250.00; #150 title part 150 5.00; \
             #200 title part 200 5.00; #17 title part 17 1.00; #18 title part 18 1.00; #19 title part 19 1.00; #20 \
             title part 20 1.00; #21 title part 21 1.00)"
        );
        assert_eq!(items[HEAD + 1], "title part 269 1.00");
        assert_eq!(items[items.len() - 1], "title part 300 1.00");
    }

    #[test]
    fn sends_take_their_stamps_in_a_row_and_wrap() {
        let ring = Ring::new(6);
        let meta = |frame| Meta { frame, ..Meta::default() };
        // A send of three lists (four stamps), one of one list (two).
        assert_eq!(ring.take(meta(1), 4), Some(0));
        assert_eq!(ring.take(meta(2), 2), Some(4));
        // Full: no room for one more stamp.
        assert_eq!(ring.take(meta(3), 1), None);
        // Never more stamps than the ring holds.
        assert_eq!(ring.take(meta(3), 7), None);
        assert_eq!(ring.take_dropped(), [2, 0]);
        ring.sent(0, 1);
        ring.sent(4, 2);
        let mut read = Vec::new();
        assert_eq!(ring.landed(1, |slot, m| read.push((slot, m.frame, m.stamps))), 1);
        assert_eq!(read, [(0, 1, 4)]);
        // Its four slots are free again: the next send of three stamps
        // takes 0..3 (the one of 4..6 is still on the card).
        assert_eq!(ring.take(meta(4), 3), Some(0));
        assert_eq!(ring.take(meta(5), 2), None);
        assert_eq!(ring.take_dropped(), [1, 0]);
        ring.sent(0, 3);
        read.clear();
        assert_eq!(ring.landed(3, |slot, m| read.push((slot, m.frame, m.stamps))), 2);
        assert_eq!(read, [(4, 2, 2), (0, 4, 3)]);
        // Slots 3 and 4, then one that wraps: 5, 0 and 1.
        assert_eq!(ring.take(meta(6), 2), Some(3));
        assert_eq!(ring.take(meta(7), 3), Some(5));
        assert_eq!(ring.take(meta(8), 2), None);
        ring.sent(3, 4);
        ring.sent(5, 5);
        read.clear();
        assert_eq!(ring.landed(5, |slot, m| read.push((slot, m.frame, m.stamps))), 2);
        assert_eq!(read, [(3, 6, 2), (5, 7, 3)]);
        assert_eq!(ring.take(meta(9), 6), Some(2));
    }

    #[test]
    fn pairs_stay_on_even_slots() {
        // `=1`: every send takes two, so each pair is the two lists of a
        // slot of the ring as it was (2s, 2s + 1).
        let ring = Ring::new(8);
        for round in 0..5u64 {
            let slots: Vec<usize> = (0..4).map(|_| ring.take(Meta::default(), 2).unwrap()).collect();
            assert_eq!(slots, [0, 2, 4, 6]);
            for (i, slot) in slots.iter().enumerate() {
                ring.sent(*slot, round * 4 + i as u64 + 1);
            }
            assert_eq!(ring.landed(round * 4 + 4, |_, m| assert_eq!(m.stamps, 2)), 4);
        }
    }
}
