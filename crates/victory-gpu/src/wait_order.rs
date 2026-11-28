//! Whether a queue's work reached the host queue only behind what it
//! waited for (diagnostics builds; always on there).
//!
//! The console runs nothing a queue is given after `Wait(F, v)`, or after
//! a list's wait for a memory value, until F reaches v or the value is in
//! memory. Our layer has one host queue: a waiting queue's part keeps that
//! order if it is sent after the host submission that signals F or writes
//! the value (`crate::queue::release_held`). This counts the parts handed
//! to the host queue while that was not so: a wait passed at a present
//! with nothing meeting it, a wait for a memory value said met without a
//! value read (address 0, memory not readable or not committed, a
//! comparison code not known), a fence wait not held at all
//! (`VICTORY_QUEUE_WAIT=0`). For each such submission it keeps the wait
//! until a later host submission writes the value or a signal sets the
//! fence, and the gap between the two numbers is the size of the fault.
//! The waits passed in order are counted beside them: met when their
//! write or signal had landed, or behind the flight on the host queue
//! that writes the value.
//!
//! Those labels are [`crate::queue::release_line`]'s own, so they are
//! checked apart from it: every bottom-of-pipe write of a value a host
//! submission makes, and every fence signal, is kept with the number of
//! the host submission it went behind ([`Order::wrote`],
//! [`Order::signalled`]). A wait passed in order is tied to the next host
//! submission that carries its queue's work, and counted by the write or
//! signal that meets it: one of an earlier host submission (in order), one
//! of the same or a later one (not in order whatever the label said), or
//! none seen (the fence or value was set some other way: by the title's
//! processor, a shader, a list's own write into a fence's memory, or long
//! enough ago that it is no longer kept).
//!
//! Logged every 5 s with the frame-rate lines ([`line`]), and, in captured
//! frames, one `EARLY` line per such submission (and one `EARLY met` line
//! when its wait is met) in the frame's listing, and one `UNMATCHED` line
//! per wait passed in order that no write or signal of an earlier host
//! submission meets.
//!
//! shortcut: a write is kept as the host submission declares it (its
//! value, at its address); a flight whose write is cut or dropped before
//! the card makes it is not seen here.
#![cfg_attr(not(feature = "diagnostics"), allow(dead_code))]

use std::collections::BTreeMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::list::ValueWait;
use crate::queue::Written;

/// What a queue waited for.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Waited {
    /// The fence (its address) to reach the value.
    Fence(usize, u64),
    /// A memory value.
    Value(ValueWait),
}

/// Why a held wait was passed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Pass {
    /// The fence or memory holds the value: what set it has landed.
    Landed,
    /// What meets it is in a flight already sent to the host queue.
    Ahead,
    /// Passed at a present with nothing meeting it.
    Forced,
    /// Said met without a value read (why).
    Blind(&'static str),
    /// Not held at all (`VICTORY_QUEUE_WAIT=0`).
    NotHeld,
}

impl Pass {
    /// Whether what meets the wait had been sent ahead of the work behind it.
    pub(crate) fn in_order(self) -> bool {
        matches!(self, Pass::Landed | Pass::Ahead)
    }
}

/// A wait passed out of order, not attached to a host submission yet, or
/// attached (`sent`) and not met yet.
#[derive(Clone, Copy, Debug)]
struct Early {
    queue: usize,
    what: Waited,
    pass: Pass,
    /// The host submission that carried the queue's work behind it.
    sent: Option<u64>,
    /// The host submission that met the wait, if one did before `sent`
    /// was known.
    met: Option<u64>,
}

/// A wait passed in order, not tied to a host submission of its queue
/// yet, and the host submission whose write or signal meets it, as kept
/// when it was passed (`None`: none kept meets it).
#[derive(Clone, Copy, Debug)]
struct InOrder {
    queue: usize,
    what: Waited,
    by: Option<u64>,
}

/// Open waits (and waits passed in order not tied yet) kept at most; older
/// ones are dropped (and counted).
const OPEN: usize = 256;
/// Writes and signals kept at most; past it those of host submissions
/// [`KEPT_FOR`] or more before the newest are let go (a wait they meet
/// then counts as met by none seen).
const KEPT: usize = 4096;
const KEPT_FOR: u64 = 1024;

/// The counts since the last line, and the waits passed out of order.
#[derive(Default, Debug)]
pub(crate) struct Order {
    /// Host submissions that carried a queue's work past a wait out of order.
    pub early: u64,
    /// Waits passed out of order, by why.
    pub forced: u64,
    pub blind: u64,
    pub not_held: u64,
    /// Waits passed in order.
    pub landed: u64,
    pub ahead: u64,
    /// The largest gap in host submissions from an early submission to the
    /// one that met its wait, since the last line.
    pub gap: u64,
    /// Waits dropped from `open` or `pending` for room.
    pub dropped: u64,
    /// Waits passed in order and tied to their queue's next host
    /// submission, by what meets them: a write or signal of an earlier
    /// host submission, none seen, one of the same or a later one.
    pub before: u64,
    pub unseen: u64,
    pub not_before: u64,
    open: Vec<Early>,
    pending: Vec<InOrder>,
    /// The last bottom-of-pipe write of a value at each address: the
    /// value, its bytes and the host submission.
    writes: BTreeMap<usize, (u64, usize, u64)>,
    /// The last signal of each fence (its address): the value and the host
    /// submission it went behind.
    signals: BTreeMap<usize, (u64, u64)>,
}

impl Order {
    /// Queue `queue` passed a wait for `what` (why: `pass`).
    pub(crate) fn passed(&mut self, queue: usize, what: Waited, pass: Pass) {
        match pass {
            Pass::Landed => self.landed += 1,
            Pass::Ahead => self.ahead += 1,
            Pass::Forced => self.forced += 1,
            Pass::Blind(_) => self.blind += 1,
            Pass::NotHeld => self.not_held += 1,
        }
        if pass.in_order() {
            if self.pending.len() >= OPEN {
                self.pending.remove(0);
                self.dropped += 1;
            }
            let by = self.meeting(what);
            self.pending.push(InOrder { queue, what, by });
            return;
        }
        if self.open.len() >= OPEN {
            self.open.remove(0);
            self.dropped += 1;
        }
        self.open.push(Early { queue, what, pass, sent: None, met: None });
    }

    /// The host submission whose kept write or signal meets `what`.
    fn meeting(&self, what: Waited) -> Option<u64> {
        match what {
            Waited::Fence(fence, value) => {
                self.signals.get(&fence).filter(|&&(reached, _)| reached >= value).map(|&(_, number)| number)
            }
            Waited::Value(wait) => {
                let (address, bytes) = wait.place();
                self.writes
                    .get(&address)
                    .filter(|&&(value, n, _)| n >= bytes && wait.holds_for(value))
                    .map(|&(.., number)| number)
            }
        }
    }

    /// Host submission `number` carries work of queue `queue`: the waits it
    /// passed in order since its last one are tied to it and counted by
    /// what meets them ([`InOrder`]). The text of those not met by a write
    /// or signal of an earlier host submission.
    pub(crate) fn checked(&mut self, queue: usize, number: u64) -> Vec<String> {
        let mut text = Vec::new();
        if number == 0 {
            return text;
        }
        let mut i = 0;
        while i < self.pending.len() {
            let w = self.pending[i];
            if w.queue != queue {
                i += 1;
                continue;
            }
            self.pending.remove(i);
            let what = describe_what(w.what);
            match w.by {
                Some(by) if by < number => self.before += 1,
                Some(by) => {
                    self.not_before += 1;
                    text.push(format!("{what}, passed in order, is met by submission {by}, not an earlier one"));
                }
                None => {
                    self.unseen += 1;
                    text.push(format!("{what}, passed in order, is met by no write or signal kept"));
                }
            }
        }
        text
    }

    /// Host submission `number` carries work of queue `queue`: the waits it
    /// passed out of order since its last one are tied to it. Their text, if
    /// there are any (the submission is counted early once). Number 0 is
    /// no host submission (one of no lists): nothing is tied to it.
    pub(crate) fn sent(&mut self, queue: usize, number: u64) -> Option<String> {
        let mut text = String::new();
        if number == 0 {
            return None;
        }
        let mut i = 0;
        while i < self.open.len() {
            let e = &mut self.open[i];
            if e.queue != queue || e.sent.is_some() {
                i += 1;
                continue;
            }
            match e.met {
                // Met by an earlier submission: nothing ran ahead of it.
                Some(met) if met < number => {
                    self.open.remove(i);
                    continue;
                }
                // Met by this submission's own writes, or by a later one
                // sent meanwhile: early, and met.
                Some(met) => {
                    let gap = met - number;
                    self.gap = self.gap.max(gap);
                    if !text.is_empty() {
                        text += ", ";
                    }
                    text += &format!("{} (met by submission {met}, gap {gap})", describe(e));
                    self.open.remove(i);
                    continue;
                }
                None => {
                    e.sent = Some(number);
                    if !text.is_empty() {
                        text += ", ";
                    }
                    text += &describe(e);
                }
            }
            i += 1;
        }
        if text.is_empty() {
            return None;
        }
        self.early += 1;
        Some(text)
    }

    /// Host submission `number` writes `what` at `at` (`bytes` bytes) at the
    /// bottom of the pipe: the open waits that write meets. Their text.
    pub(crate) fn wrote(&mut self, number: u64, at: usize, what: Written, bytes: usize) -> Vec<(usize, String)> {
        let Written::Value(v) = what else {
            return Vec::new();
        };
        self.writes.insert(at, (v, bytes, number));
        if self.writes.len() > KEPT {
            self.writes.retain(|_, &mut (.., n)| n + KEPT_FOR > number);
            if self.writes.len() > KEPT {
                self.writes.clear();
            }
        }
        self.met(number, |w| match w {
            Waited::Value(wait) => {
                let (address, n) = wait.place();
                address == at && bytes >= n && wait.holds_for(v)
            }
            Waited::Fence(..) => false,
        })
    }

    /// Fence `fence` is signalled to `value` behind host submission
    /// `number` (the last one sent): the open waits it meets. Their text.
    pub(crate) fn signalled(&mut self, number: u64, fence: usize, value: u64) -> Vec<(usize, String)> {
        self.signals.insert(fence, (value, number));
        if self.signals.len() > KEPT {
            self.signals.retain(|_, &mut (_, n)| n + KEPT_FOR > number);
            if self.signals.len() > KEPT {
                self.signals.clear();
            }
        }
        self.met(number, |w| matches!(w, Waited::Fence(f, v) if f == fence && v <= value))
    }

    /// The open waits `meets` says host submission `number` meets: each
    /// with its queue and text.
    fn met(&mut self, number: u64, meets: impl Fn(Waited) -> bool) -> Vec<(usize, String)> {
        let mut text = Vec::new();
        let mut i = 0;
        while i < self.open.len() {
            let e = self.open[i];
            if !meets(e.what) {
                i += 1;
                continue;
            }
            // Not sent yet: [`Self::sent`] says whether this was ahead of it.
            let Some(sent) = e.sent else {
                self.open[i].met.get_or_insert(number);
                i += 1;
                continue;
            };
            self.open.remove(i);
            let gap = number.saturating_sub(sent);
            self.gap = self.gap.max(gap);
            text.push((e.queue, format!("{} of submission {sent} met by submission {number} (gap {gap})", describe(&e))));
        }
        text
    }

    /// Waits passed out of order and not met by a later submission yet.
    #[cfg(test)]
    pub(crate) fn open(&self) -> usize {
        self.open.len()
    }

    /// Waits [`Self::sent`] or [`Self::checked`] has to look at.
    fn looked_for(&self) -> u64 {
        (self.open.len() + self.pending.len()) as u64
    }

    /// The line's text over `frames` frames; the counts start again.
    pub(crate) fn take_line(&mut self, frames: u64) -> String {
        let per = |n: u64| n as f64 / frames.max(1) as f64;
        let text = format!(
            "wait order over {frames} frames: {} submissions sent to the host queue before what their queue \
             waited for had been sent ({:.2} a frame; the waits passed so: {} forced at a present, {} met \
             without a value read, {} not held (VICTORY_QUEUE_WAIT=0)); largest gap {} host submissions; \
             {} such waits not met by a later submission yet ({} dropped); waits passed in order: {:.1} a \
             frame met (their write or signal had landed), {:.1} a frame behind the flight on the host \
             queue that meets them; of those tied to their queue's next host submission, {} met by a \
             write or signal of an earlier host submission, {} by none kept (set otherwise: the title's \
             processor, a shader, a list's own write into a fence; or too long ago), {} only by one of \
             the same or a later host submission",
            self.early,
            per(self.early),
            self.forced,
            self.blind,
            self.not_held,
            self.gap,
            self.open.len(),
            self.dropped,
            per(self.landed),
            per(self.ahead),
            self.before,
            self.unseen,
            self.not_before,
        );
        let kept = Order {
            open: std::mem::take(&mut self.open),
            pending: std::mem::take(&mut self.pending),
            writes: std::mem::take(&mut self.writes),
            signals: std::mem::take(&mut self.signals),
            ..Order::default()
        };
        *self = kept;
        text
    }
}

fn describe_what(what: Waited) -> String {
    match what {
        Waited::Fence(fence, value) => format!("a wait for fence {fence:#x} to reach {value}"),
        Waited::Value(wait) => {
            let (address, bytes) = wait.place();
            format!("a wait for the {bytes}-byte value at {address:#x} ({wait:?})")
        }
    }
}

fn describe(e: &Early) -> String {
    let what = describe_what(e.what);
    let why = match e.pass {
        Pass::Forced => "forced at a present".to_string(),
        Pass::Blind(why) => format!("met without a value read: {why}"),
        Pass::NotHeld => "not held (VICTORY_QUEUE_WAIT=0)".to_string(),
        Pass::Landed | Pass::Ahead => "in order".to_string(),
    };
    format!("{what}, {why}")
}

/// The run's counts (diagnostics builds).
static ORDER: Mutex<Order> = Mutex::new(Order {
    early: 0,
    forced: 0,
    blind: 0,
    not_held: 0,
    landed: 0,
    ahead: 0,
    gap: 0,
    dropped: 0,
    before: 0,
    unseen: 0,
    not_before: 0,
    open: Vec::new(),
    pending: Vec::new(),
    writes: BTreeMap::new(),
    signals: BTreeMap::new(),
});
/// Waits [`sent`] has to look at (so a submission takes the lock only when
/// there are some).
static OPEN_NOW: AtomicU64 = AtomicU64::new(0);

fn order() -> std::sync::MutexGuard<'static, Order> {
    ORDER.lock().unwrap_or_else(|e| e.into_inner())
}

/// [`Order::passed`] on the run's counts.
pub(crate) fn passed(queue: usize, what: Waited, pass: Pass) {
    let mut o = order();
    o.passed(queue, what, pass);
    OPEN_NOW.store(o.looked_for(), Ordering::Relaxed);
}

/// [`Order::sent`] and [`Order::checked`] on the run's counts, with their
/// listing lines: host submission `number` carries work of queue `queue`
/// (0: no host submission, as `crate::host::Host::execute` gives it for
/// none; the waits are tied to the queue's next one).
pub(crate) fn sent(queue: usize, number: u64) {
    if number == 0 || OPEN_NOW.load(Ordering::Relaxed) == 0 {
        return;
    }
    let (early, checked) = {
        let mut o = order();
        let early = o.sent(queue, number);
        let checked = o.checked(queue, number);
        OPEN_NOW.store(o.looked_for(), Ordering::Relaxed);
        (early, checked)
    };
    #[cfg(feature = "diagnostics")]
    {
        if let Some(text) = early {
            crate::capture::op(queue, || {
                format!("EARLY submission {number} of queue {queue:#x}: sent before what it waited for: {text}")
            });
        }
        for text in checked {
            crate::capture::op(queue, || format!("UNMATCHED submission {number} of queue {queue:#x}: {text}"));
        }
    }
    #[cfg(not(feature = "diagnostics"))]
    let _ = (early, checked);
}

/// [`Order::wrote`] for each of a host submission's bottom-of-pipe writes.
/// Kept whatever is open ([`Order::writes`]).
pub(crate) fn wrote<'a>(number: u64, writes: impl Iterator<Item = &'a (usize, Written, usize)>) {
    let mut writes = writes.filter(|w| matches!(w.1, Written::Value(_))).peekable();
    if writes.peek().is_none() {
        return;
    }
    let mut o = order();
    let mut text = Vec::new();
    for &(at, what, bytes) in writes {
        text.extend(o.wrote(number, at, what, bytes));
    }
    OPEN_NOW.store(o.looked_for(), Ordering::Relaxed);
    drop(o);
    listed_met(text);
}

/// [`Order::signalled`] for a fence signal behind the last host submission
/// (kept whatever is open).
/// shortcut: "the last" is the last any thread started; a signal another
/// thread's submission started just before is said to go behind it.
pub(crate) fn signalled(fence: usize, value: u64) {
    let mut o = order();
    let text = o.signalled(crate::host::started(), fence, value);
    OPEN_NOW.store(o.looked_for(), Ordering::Relaxed);
    drop(o);
    listed_met(text);
}

fn listed_met(text: Vec<(usize, String)>) {
    #[cfg(feature = "diagnostics")]
    for (queue, t) in text {
        crate::capture::op(queue, || format!("EARLY met: {t}"));
    }
    #[cfg(not(feature = "diagnostics"))]
    let _ = text;
}

/// The 5 s line ([`Order::take_line`]) over the frames presented since
/// the last one.
pub(crate) fn line() -> String {
    static LAST: AtomicU64 = AtomicU64::new(0);
    let now = crate::queue::frames();
    let frames = now - LAST.swap(now, Ordering::Relaxed).min(now);
    order().take_line(frames)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn value(address: u64, reference: u64) -> ValueWait {
        // 7: the value at least the reference.
        ValueWait::for_test(address, 7, reference, false)
    }

    #[test]
    fn waits_passed_in_order_count_no_early_submission() {
        let mut o = Order::default();
        o.passed(1, Waited::Fence(0x10, 3), Pass::Landed);
        o.passed(1, Waited::Value(value(0x20, 5)), Pass::Ahead);
        assert_eq!(o.sent(1, 7), None);
        assert_eq!((o.early, o.landed, o.ahead, o.open()), (0, 1, 1, 0));
    }

    #[test]
    fn a_forced_wait_is_tied_to_its_queues_next_submission_and_met_by_a_later_signal() {
        let mut o = Order::default();
        o.passed(1, Waited::Fence(0x10, 3), Pass::Forced);
        // Another queue's submission carries nothing of it.
        assert_eq!(o.sent(2, 4), None);
        assert!(o.sent(1, 5).is_some());
        // Its queue's next submission is not early again.
        assert_eq!(o.sent(1, 6), None);
        assert_eq!(o.early, 1);
        // A lower value does not meet it; the signal to 3 does, 4 submissions on.
        assert!(o.signalled(8, 0x10, 2).is_empty());
        assert_eq!(o.signalled(9, 0x10, 3).len(), 1);
        assert_eq!((o.gap, o.open()), (4, 0));
    }

    #[test]
    fn a_blind_value_wait_is_met_by_the_write_of_its_value() {
        let mut o = Order::default();
        o.passed(1, Waited::Value(value(0x20, 5)), Pass::Blind("memory not readable"));
        assert!(o.sent(1, 10).is_some());
        // Another address, a value below the reference, a timestamp: no.
        assert!(o.wrote(11, 0x24, Written::Value(9), 4).is_empty());
        assert!(o.wrote(12, 0x20, Written::Value(4), 4).is_empty());
        assert!(o.wrote(13, 0x20, Written::GpuTimestamp, 8).is_empty());
        assert_eq!(o.wrote(14, 0x20, Written::Value(5), 4).len(), 1);
        assert_eq!((o.early, o.blind, o.gap, o.open()), (1, 1, 4, 0));
    }

    #[test]
    fn a_wait_met_before_its_queue_sent_anything_leaves_no_gap() {
        let mut o = Order::default();
        o.passed(1, Waited::Fence(0x10, 3), Pass::Forced);
        assert!(o.signalled(4, 0x10, 3).is_empty());
        assert_eq!(o.sent(1, 5), None);
        assert_eq!((o.early, o.forced, o.gap, o.open()), (0, 1, 0, 0));
    }

    #[test]
    fn a_wait_met_by_the_writes_of_the_submission_that_carries_its_work_is_early() {
        let mut o = Order::default();
        o.passed(1, Waited::Value(value(0x20, 5)), Pass::Forced);
        // The host submission's writes are looked at before its queue is
        // told it was sent.
        assert!(o.wrote(5, 0x20, Written::Value(5), 4).is_empty());
        assert!(o.sent(1, 5).is_some());
        assert_eq!((o.early, o.gap, o.open()), (1, 0, 0));
    }

    #[test]
    fn the_line_starts_its_counts_again_and_keeps_open_waits() {
        let mut o = Order::default();
        o.passed(1, Waited::Fence(0x10, 3), Pass::Forced);
        o.sent(1, 5);
        let text = o.take_line(10);
        assert!(text.starts_with("wait order over 10 frames: 1 submissions sent to the host queue before"), "{text}");
        assert!(text.contains("1 forced at a present"), "{text}");
        assert_eq!((o.early, o.forced, o.open()), (0, 0, 1));
        assert_eq!(o.signalled(7, 0x10, 3).len(), 1);
        assert_eq!(o.gap, 2);
    }

    /// A wait passed in order is tied to its queue's next host submission
    /// and counted by the kept write or signal that meets it.
    #[test]
    fn waits_passed_in_order_are_checked_against_what_meets_them() {
        let mut o = Order::default();
        // Submission 3 writes 5 at 0x20; fence 0x10 is signalled to 2
        // behind submission 4.
        o.wrote(3, 0x20, Written::Value(5), 4);
        o.signalled(4, 0x10, 2);
        o.passed(1, Waited::Value(value(0x20, 5)), Pass::Landed);
        o.passed(1, Waited::Fence(0x10, 2), Pass::Landed);
        // Met by nothing kept: a value set some other way, a fence signal
        // below the value waited for.
        o.passed(1, Waited::Value(value(0x24, 1)), Pass::Ahead);
        o.passed(1, Waited::Fence(0x10, 3), Pass::Landed);
        // Another queue's submission ties none of them, nor no submission.
        assert!(o.checked(2, 5).is_empty());
        assert!(o.checked(1, 0).is_empty());
        assert_eq!(o.sent(1, 5), None);
        assert_eq!(o.checked(1, 5).len(), 2);
        assert_eq!((o.before, o.unseen, o.not_before, o.early), (2, 2, 0, 0));
        // Tied once: the queue's next submission has nothing left.
        assert!(o.checked(1, 7).is_empty());
        // A write of the submission that carries the work is not before it.
        o.wrote(8, 0x28, Written::Value(1), 4);
        o.passed(1, Waited::Value(value(0x28, 1)), Pass::Landed);
        assert_eq!(o.checked(1, 8).len(), 1);
        assert_eq!(o.not_before, 1);
        // A narrower write does not meet a wider wait.
        o.wrote(9, 0x30, Written::Value(1), 4);
        o.passed(1, Waited::Value(ValueWait::for_test(0x30, 7, 1, true)), Pass::Landed);
        assert_eq!(o.checked(1, 10).len(), 1);
        assert_eq!(o.unseen, 3);
        // The line starts the counts again and keeps what is kept.
        let text = o.take_line(1);
        assert!(text.contains("2 met by a write or signal of an earlier host submission, 3 by none kept"), "{text}");
        assert!(text.contains("1 only by one of the same or a later host submission"), "{text}");
        o.passed(1, Waited::Value(value(0x20, 5)), Pass::Landed);
        assert!(o.checked(1, 11).is_empty());
        assert_eq!((o.before, o.unseen), (1, 0));
    }

    /// No host submission (number 0: one of no lists) carries a queue's
    /// work: a wait passed out of order is tied to the next real one.
    #[test]
    fn no_submission_carries_no_early_wait() {
        let mut o = Order::default();
        o.passed(1, Waited::Fence(0x10, 3), Pass::Forced);
        assert_eq!(o.sent(1, 0), None);
        assert!(o.sent(1, 6).is_some());
        assert_eq!(o.signalled(9, 0x10, 3).len(), 1);
        assert_eq!((o.early, o.gap), (1, 3));
    }

    /// Writes kept are let go past the bound, oldest submissions first.
    #[test]
    fn kept_writes_are_bounded() {
        let mut o = Order::default();
        for i in 0..KEPT as u64 + 1 {
            o.wrote(i + 1, 0x1000 + 4 * i as usize, Written::Value(1), 4);
        }
        assert!(o.writes.len() <= KEPT);
        o.passed(1, Waited::Value(value(0x1000 + 4 * KEPT as u64, 1)), Pass::Landed);
        o.passed(1, Waited::Value(value(0x1000, 1)), Pass::Landed);
        o.checked(1, KEPT as u64 + 2);
        assert_eq!((o.before, o.unseen), (1, 1));
    }

    #[test]
    fn open_waits_are_kept_up_to_a_bound() {
        let mut o = Order::default();
        for i in 0..OPEN as u64 + 3 {
            o.passed(1, Waited::Fence(0x10, i + 1), Pass::Forced);
        }
        assert_eq!((o.open(), o.dropped), (OPEN, 3));
    }
}
