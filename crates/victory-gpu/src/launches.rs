//! The last launches each host list recorded (diagnostics builds) and the
//! lists of each submission, so that the line which says the host device
//! went names the launches of the submission the card did not finish.
//!
//! The card ends a launch it cannot schedule with a kernel-log line only
//! (sx1, Series X, frame 1219: Xid 13 `SKEDCHECK11_TOTAL_THREADS` and
//! `SKEDCHECK16_CTA_THREAD_DIMENSION_ZERO`, a compute launch); the host
//! fence then stops and nothing in our log named the launch. Each list
//! keeps a [`Ring`] of its last [`MOST`] launches (dispatches, mesh
//! dispatches, indirect executions, our clamp's and compares' dispatches)
//! with the title pipeline's programs (as text made while the pipeline was
//! live, so a line said after the title released it reads no freed
//! memory), kind and group counts, cleared at its reset; each submission is
//! noted with its fence value and the rings of its lists ([`Sends`]), and a
//! fetch of card pieces (copies only, no list of the title's) as such. A
//! list is reset only after every submission of it has run, so the rings of
//! the first unfinished submission still hold what it recorded when the
//! device goes.
//!
//! Also here: [`ours_sent`], whether a dispatch of ours with a zero group
//! count is sent. Only the bookkeeping is here (no device).

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

/// What a launch is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Kind {
    /// The title's direct dispatch.
    Dispatch,
    /// The title's direct mesh dispatch (sent as x by 1 by 1).
    Mesh,
    /// The title's indirect execution: its signature's kind (0 and 1 draws,
    /// 2 dispatches, 10 mesh dispatches) and most records. The group
    /// counts the card reads are the clamp's (not known here).
    Indirect(u32, u32),
    /// A dispatch of ours, by what it is.
    Ours(&'static str),
}

/// One launch a list recorded: its place among the list's launches since
/// its reset, its kind, the programs of the title pipeline bound (none for
/// ours; `crate::pipeline::names`) and the group counts it was recorded
/// with.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Launch {
    pub(crate) index: u64,
    pub(crate) kind: Kind,
    pub(crate) pipeline: Option<Arc<str>>,
    pub(crate) groups: [u32; 3],
}

/// The launches a ring keeps.
pub(crate) const MOST: usize = 48;

/// A list's last [`MOST`] launches since its reset, how many it recorded
/// in all, and its resets so far (a submission noted at one reset does
/// not read the ring after the next).
#[derive(Debug, Default)]
pub(crate) struct Ring {
    last: VecDeque<Launch>,
    total: u64,
    epoch: u64,
}

impl Ring {
    pub(crate) fn push(&mut self, kind: Kind, pipeline: Option<Arc<str>>, groups: [u32; 3]) {
        if self.last.len() >= MOST {
            self.last.pop_front();
        }
        self.last.push_back(Launch { index: self.total, kind, pipeline, groups });
        self.total += 1;
    }

    pub(crate) fn reset(&mut self) {
        self.last.clear();
        self.total = 0;
        self.epoch += 1;
    }
}

/// A list's ring, shared with the submissions that hold it.
pub(crate) type Shared = Arc<Mutex<Ring>>;

fn lock(ring: &Shared) -> std::sync::MutexGuard<'_, Ring> {
    ring.lock().unwrap_or_else(|e| e.into_inner())
}

/// One submission: the host fence value signalled behind it, the frame it
/// was sent in, what it is when it holds no list of the title's (a fetch),
/// and the rings of its lists in order with the epoch each had then.
struct Sent {
    fence: u64,
    frame: u64,
    what: Option<&'static str>,
    lists: Vec<(Shared, u64)>,
}

/// The submissions kept: at most [`SENDS`], the oldest unfinished one
/// always among them ([`Sends::push`]). Runs xr and xa had 103 and 145
/// submissions past the completed value when the device went (about 0.4 s
/// sent after the card stopped); with 64 kept and the oldest dropped first,
/// their lines named the 40th and the 82nd unfinished submission, not the
/// first.
pub(crate) const SENDS: usize = 256;

/// The submissions kept ([`SENDS`]), oldest first, how many unfinished
/// ones were dropped because all kept ones were unfinished, and the highest
/// host fence value the ones let go as finished were let go at.
#[derive(Default)]
pub(crate) struct Sends {
    sent: VecDeque<Sent>,
    dropped: u64,
    let_go_to: u64,
}

/// What [`Sends::unfinished`] finds: the submission's fence value, frame,
/// what it is if not title lists, its lists, and how many noted
/// submissions are unfinished in all.
pub(crate) type Unfinished = (u64, u64, Option<&'static str>, Vec<ListLaunches>, usize);

/// What [`Sends::later`] finds of one submission: its fence value, frame,
/// what it is if not title lists, and its lists.
pub(crate) type Later = (u64, u64, Option<&'static str>, Vec<ListLaunches>);

/// What [`Sends::unfinished`] finds of one list: its place in the
/// submission, the launches it recorded in all, its last ones (none if it
/// was reset since: the card ran it), and the compute launches kept before
/// those (title dispatches, indirect dispatches and ours: what the card's
/// launch checks of Xid 13 are about), newest last, at most
/// [`COMPUTE_SAID`].
#[derive(Debug, PartialEq)]
pub(crate) struct ListLaunches {
    pub(crate) place: usize,
    pub(crate) total: u64,
    pub(crate) last: Vec<Launch>,
    pub(crate) compute: Vec<Launch>,
}

/// The compute launches named of a list, before its last ones.
pub(crate) const COMPUTE_SAID: usize = 24;

fn is_compute(kind: Kind) -> bool {
    matches!(kind, Kind::Dispatch | Kind::Indirect(2, _) | Kind::Ours(_))
}

impl Sends {
    /// Submission `fence` of `lists` was sent in `frame`; `what` it is when
    /// it holds no list of the title's.
    ///
    /// When [`SENDS`] are kept, the ones finished at `completed()` (the
    /// host fence's value, asked only then) go first; if every kept one is
    /// unfinished, the second oldest goes and is counted (the oldest
    /// unfinished is what the device-loss line names).
    pub(crate) fn push(
        &mut self,
        fence: u64,
        frame: u64,
        what: Option<&'static str>,
        lists: impl IntoIterator<Item = Shared>,
        completed: impl FnOnce() -> u64,
    ) {
        if self.sent.len() >= SENDS {
            let completed = completed();
            self.sent.retain(|s| s.fence > completed);
            // The device-loss line may be given an older value (the loss
            // watch's last look when a removed device reads all ones): what
            // was let go here is not 'not noted'.
            self.let_go_to = self.let_go_to.max(completed);
        }
        if self.sent.len() >= SENDS {
            self.sent.remove(1);
            self.dropped += 1;
        }
        let lists = lists
            .into_iter()
            .map(|ring| {
                let epoch = lock(&ring).epoch;
                (ring, epoch)
            })
            .collect();
        self.sent.push_back(Sent { fence, frame, what, lists });
    }

    /// The first submission the card has not finished when its fence has
    /// reached `completed`: its fence value, frame, what it is, and lists
    /// (with at most `last` launches each, the newest), and how many noted
    /// submissions are unfinished in all.
    pub(crate) fn unfinished(&self, completed: u64, last: usize) -> Option<Unfinished> {
        let behind = self.sent.iter().filter(|s| s.fence > completed).count();
        let first = self.sent.iter().filter(|s| s.fence > completed).min_by_key(|s| s.fence)?;
        Some((first.fence, first.frame, first.what, Self::lists_of(first, last, COMPUTE_SAID), behind))
    }

    /// Up to `more` unfinished submissions after the first at `completed`,
    /// oldest first, with at most `last` launches a list (no compute ones
    /// apart).
    pub(crate) fn later(&self, completed: u64, more: usize, last: usize) -> Vec<Later> {
        let mut after: Vec<&Sent> = self.sent.iter().filter(|s| s.fence > completed).collect();
        after.sort_by_key(|s| s.fence);
        after.iter().skip(1).take(more).map(|s| (s.fence, s.frame, s.what, Self::lists_of(s, last, 0))).collect()
    }

    /// Unfinished submissions dropped so far because every kept one was
    /// unfinished ([`Sends::push`]).
    pub(crate) fn dropped(&self) -> u64 {
        self.dropped
    }

    /// The highest host fence value submissions were let go as finished at
    /// ([`Sends::push`]); 0 before the first time.
    pub(crate) fn let_go_to(&self) -> u64 {
        self.let_go_to
    }

    fn lists_of(sent: &Sent, last: usize, compute: usize) -> Vec<ListLaunches> {
        sent.lists
            .iter()
            .enumerate()
            .map(|(place, (ring, epoch))| {
                let ring = lock(ring);
                if ring.epoch != *epoch {
                    return ListLaunches { place, total: 0, last: Vec::new(), compute: Vec::new() };
                }
                let skip = ring.last.len().saturating_sub(last);
                let mut earlier: Vec<Launch> =
                    ring.last.iter().take(skip).filter(|l| is_compute(l.kind)).cloned().collect();
                earlier.drain(..earlier.len().saturating_sub(compute));
                ListLaunches {
                    place,
                    total: ring.total,
                    last: ring.last.iter().skip(skip).cloned().collect(),
                    compute: earlier,
                }
            })
            .collect()
    }
}

static SENT: Mutex<Sends> = Mutex::new(Sends { sent: VecDeque::new(), dropped: 0, let_go_to: 0 });

fn sends() -> std::sync::MutexGuard<'static, Sends> {
    SENT.lock().unwrap_or_else(|e| e.into_inner())
}

/// A submission of title lists went to the host queue, `fence` signalled
/// behind it (diagnostics builds).
/// `completed()` is the host fence's value, asked only when the kept
/// submissions are full.
pub(crate) fn sent(fence: u64, lists: impl IntoIterator<Item = Shared>, completed: impl FnOnce() -> u64) {
    sends().push(fence, crate::frame::current(), None, lists, completed);
}

/// A submission of ours holding no list of the title's (`what` it is, e.g.
/// a fetch of card pieces) went to the host queue, `fence` signalled behind
/// it (diagnostics builds): so that the first unfinished submission is not
/// taken for a later one.
pub(crate) fn sent_ours(fence: u64, what: &'static str, completed: impl FnOnce() -> u64) {
    sends().push(fence, crate::frame::current(), Some(what), [], completed);
}

/// A launch `list` records with the title pipeline `pipeline` bound (0 for
/// ours), its programs read now, while it is live (diagnostics builds;
/// nothing otherwise).
#[inline]
pub(crate) fn note(list: &crate::host::HostList, kind: Kind, pipeline: usize, groups: [u32; 3]) {
    #[cfg(feature = "diagnostics")]
    list.launch(kind, crate::pipeline::names(pipeline as crate::object::This), groups);
    #[cfg(not(feature = "diagnostics"))]
    let _ = (list, kind, pipeline, groups);
}

/// Dispatches of ours with a zero group count since the last frame line
/// ([`ours_sent`]).
static OURS_ZERO: AtomicU64 = AtomicU64::new(0);

/// [`OURS_ZERO`] since the last call.
pub(crate) fn take_ours_zero() -> u64 {
    OURS_ZERO.swap(0, Ordering::Relaxed)
}

/// Whether a dispatch of ours of `groups` (`what` it is) goes to the
/// driver: one with a zero group count runs nothing on the API's terms, so
/// with `crate::indirect::launch_guard` (the default) it is not sent; it is
/// counted either way and the first is named once.
pub(crate) fn ours_sent(groups: [u32; 3], what: &'static str) -> bool {
    if !groups.contains(&0) {
        return true;
    }
    if OURS_ZERO.fetch_add(1, Ordering::Relaxed) == 0 {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::info!(?groups, what, "a dispatch of ours with a zero group count (said once)"));
    }
    !crate::indirect::launch_guard()
}

/// A launch as the device-loss line names it.
pub(crate) fn describe(launch: &Launch) -> String {
    let [x, y, z] = launch.groups;
    let what = match launch.kind {
        Kind::Dispatch => format!("dispatch {x}x{y}x{z}"),
        Kind::Mesh => format!("mesh {x}x{y}x{z}"),
        Kind::Indirect(kind, max) => format!("indirect kind {kind} max {max}"),
        Kind::Ours(what) => format!("ours ({what}) {x}x{y}x{z}"),
    };
    match &launch.pipeline {
        None => format!("#{} {what}", launch.index),
        Some(names) => format!("#{} {what} {names}", launch.index),
    }
}

/// The launches of one submission's lists, as the device-loss line says
/// them.
fn lists_text(text: &mut String, lists: &[ListLaunches]) {
    use std::fmt::Write;
    for list in lists {
        if list.total == 0 {
            let _ = write!(text, "; list {} recorded no launch (or was reset)", list.place);
            continue;
        }
        let said: Vec<String> = list.last.iter().map(describe).collect();
        let _ = write!(text, "; list {} of {} launches, its last {}: {}", list.place, list.total, said.len(), said.join(", "));
        if !list.compute.is_empty() {
            let earlier: Vec<String> = list.compute.iter().map(describe).collect();
            let _ = write!(text, " (compute launches before those, newest last: {})", earlier.join(", "));
        }
    }
}

/// The later unfinished submissions the device-loss line names, and their
/// launches a list.
pub(crate) const LATER_SAID: usize = 2;
const LATER_LAST: usize = 6;
/// The device-loss line's launches text at most, in bytes.
const TEXT_MOST: usize = 48 * 1024;

/// The text of the first submission the card has not finished when its
/// fence has reached `completed`: its lists' last launches, newest last,
/// and the compute launches before those; host fence values between
/// `completed` and it that were let go as finished at a later fence read
/// (`completed` may be the loss watch's older value) and that no
/// submission noted; then the next
/// [`LATER_SAID`] unfinished submissions; and how many unfinished ones were
/// not kept. Cut to [`TEXT_MOST`] bytes.
pub(crate) fn unfinished_text(completed: u64) -> String {
    let sends = sends();
    let mut text = unfinished_text_of(&sends, completed);
    drop(sends);
    if text.len() > TEXT_MOST {
        let mut at = TEXT_MOST;
        while !text.is_char_boundary(at) {
            at -= 1;
        }
        text.truncate(at);
        text.push_str(" ... (cut)");
    }
    text
}

fn unfinished_text_of(sends: &Sends, completed: u64) -> String {
    use std::fmt::Write;
    const SAID: usize = 12;
    let dropped = match sends.dropped() {
        0 => String::new(),
        n => format!("; {n} unfinished submissions were not kept (all {SENDS} kept ones were unfinished)"),
    };
    // Let go as finished at a fence read above `completed`: finished, not
    // unfinished and not 'not noted'.
    let from = completed.max(sends.let_go_to());
    let let_go = if from > completed {
        format!("; host fence values {}..{from} were let go as finished (the fence read {from})", completed + 1)
    } else {
        String::new()
    };
    let Some((fence, frame, what, lists, behind)) = sends.unfinished(from, SAID) else {
        return format!("no submission past host fence value {from} was noted{let_go}{dropped}");
    };
    let gap = if fence > from + 1 {
        format!("{let_go}; host fence values {}..{} were not noted", from + 1, fence - 1)
    } else {
        let_go
    };
    let mut text = match what {
        Some(what) => format!(
            "the first unfinished submission is host fence value {fence}, sent in frame {frame}: {what}, no list of the \
             title's ({behind} noted submissions unfinished){gap}{dropped}"
        ),
        None => format!(
            "the first unfinished submission of title lists is host fence value {fence}, sent in frame {frame}, of {} \
             lists ({behind} noted submissions unfinished){gap}{dropped}",
            lists.len()
        ),
    };
    lists_text(&mut text, &lists);
    for (fence, frame, what, lists) in sends.later(from, LATER_SAID, LATER_LAST) {
        match what {
            Some(what) => {
                let _ = write!(text, "; NEXT unfinished: host fence value {fence}, frame {frame}: {what}");
            }
            None => {
                let _ = write!(text, "; NEXT unfinished: host fence value {fence}, frame {frame}, of {} lists", lists.len());
            }
        }
        lists_text(&mut text, &lists);
    }
    text
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ring() -> Shared {
        Arc::new(Mutex::new(Ring::default()))
    }

    /// A ring keeps its newest [`MOST`] launches, numbered from its
    /// reset; a reset empties it.
    #[test]
    fn a_ring_keeps_the_newest_launches() {
        let mut r = Ring::default();
        for n in 0..(MOST as u32 + 5) {
            r.push(Kind::Dispatch, Some("cs 7".into()), [n, 1, 1]);
        }
        assert_eq!(r.total, MOST as u64 + 5);
        assert_eq!(r.last.len(), MOST);
        assert_eq!(r.last.front().map(|l| (l.index, l.groups[0])), Some((5, 5)));
        assert_eq!(r.last.back().map(|l| l.index), Some(MOST as u64 + 4));
        r.reset();
        assert_eq!((r.total, r.last.len(), r.epoch), (0, 0, 1));
    }

    /// The first submission past the completed value is found with its
    /// lists' last launches; a list reset since (the card ran it) shows
    /// none; nothing past the value, nothing found.
    #[test]
    fn the_first_unfinished_submission_names_its_launches() {
        let (a, b, c) = (ring(), ring(), ring());
        let mut sends = Sends::default();
        lock(&a).push(Kind::Dispatch, Some("cs 0x10".into()), [4, 0, 1]);
        sends.push(10, 100, None, [a.clone()], || 0);
        lock(&b).push(Kind::Indirect(2, 1), Some("cs 0x20".into()), [0; 3]);
        lock(&b).push(Kind::Ours("argument clamp"), None, [1, 1, 1]);
        lock(&b).push(Kind::Mesh, Some("ms 0x30".into()), [39, 1, 1]);
        sends.push(11, 101, None, [b.clone(), c.clone()], || 0);
        sends.push(12, 101, None, [a.clone()], || 0);
        assert_eq!(sends.unfinished(12, 8), None);
        let (fence, frame, what, lists, behind) = sends.unfinished(10, 2).unwrap();
        assert_eq!((fence, frame, what, behind), (11, 101, None, 2));
        assert_eq!(lists[0].total, 3);
        assert_eq!(lists[0].last.iter().map(|l| l.index).collect::<Vec<_>>(), [1, 2]);
        assert_eq!(lists[1], ListLaunches { place: 1, total: 0, last: Vec::new(), compute: Vec::new() });
        // Reset after its submission ran: its ring is not read for it.
        let (_, _, _, lists, _) = sends.unfinished(9, 8).unwrap();
        assert_eq!(lists[0].total, 1);
        lock(&a).reset();
        let (_, _, _, lists, _) = sends.unfinished(9, 8).unwrap();
        assert_eq!(lists[0].total, 0);
        let names = Some("cs 0x10".into());
        assert_eq!(describe(&Launch { index: 3, kind: Kind::Dispatch, pipeline: names, groups: [4, 0, 1] }), "#3 dispatch 4x0x1 cs 0x10");
        assert_eq!(describe(&Launch { index: 0, kind: Kind::Ours("argument clamp"), pipeline: None, groups: [1, 1, 1] }), "#0 ours (argument clamp) 1x1x1");
    }

    /// A fetch (no list of the title's) is a submission of its own: one
    /// stuck is named, not the title submission after it.
    #[test]
    fn a_fetch_is_the_unfinished_submission_it_is() {
        let a = ring();
        let mut sends = Sends::default();
        sends.push(20, 7, Some("a fetch of card pieces"), [], || 0);
        lock(&a).push(Kind::Dispatch, None, [1, 1, 1]);
        sends.push(21, 7, None, [a.clone()], || 0);
        let (fence, _, what, lists, behind) = sends.unfinished(19, 4).unwrap();
        assert_eq!((fence, what, lists.len(), behind), (20, Some("a fetch of card pieces"), 0, 2));
        assert_eq!(sends.unfinished(20, 4).map(|u| (u.0, u.2)), Some((21, None)));
    }

    /// A dispatch of ours is held back only for a zero count, and only
    /// with the launch guard; it is counted.
    #[test]
    fn ours_with_a_zero_count_are_held_back() {
        let guard = crate::indirect::launch_guard();
        assert!(ours_sent([1, 1, 1], "test"));
        assert!(ours_sent([65536, 1, 1], "test"));
        let before = OURS_ZERO.load(Ordering::Relaxed);
        assert_eq!(ours_sent([0, 1, 1], "test"), !guard);
        assert_eq!(ours_sent([3, 0, 1], "test"), !guard);
        assert!(OURS_ZERO.load(Ordering::Relaxed) >= before + 2);
    }

    /// At most [`SENDS`] submissions are kept, and the oldest unfinished
    /// one stays: when every kept one is unfinished the second oldest goes
    /// and is counted (runs xr and xa: 103 and 145 unfinished; with the
    /// oldest dropped first the line named a later one).
    #[test]
    fn the_oldest_unfinished_submission_is_kept() {
        let mut sends = Sends::default();
        let mut asked = 0;
        for fence in 1..=(SENDS as u64 + 44) {
            sends.push(fence, 0, None, [ring()], || {
                asked += 1;
                0
            });
        }
        assert_eq!(sends.sent.len(), SENDS);
        assert_eq!(sends.dropped(), 44);
        assert_eq!(asked, 44, "the fence is asked only when full");
        assert_eq!(sends.unfinished(0, 1).map(|u| (u.0, u.4)), Some((1, SENDS)));
        assert!(unfinished_text_of(&sends, 0).contains("44 unfinished submissions were not kept"));
    }

    /// When full, the finished ones go first and nothing is counted.
    #[test]
    fn finished_submissions_go_first() {
        let mut sends = Sends::default();
        for fence in 1..=(SENDS as u64 + 10) {
            sends.push(fence, 0, None, [ring()], || 200);
        }
        assert_eq!(sends.dropped(), 0);
        assert_eq!(sends.sent.front().map(|s| s.fence), Some(201));
        assert_eq!(sends.unfinished(200, 1).map(|u| (u.0, u.4)), Some((201, SENDS - 200 + 10)));
    }

    /// The line names the compute launches before a list's last ones, the
    /// fence values no submission noted, and the next unfinished
    /// submissions.
    #[test]
    fn the_loss_line_names_compute_launches_gaps_and_later_submissions() {
        let (a, b, c, d) = (ring(), ring(), ring(), ring());
        lock(&a).push(Kind::Dispatch, Some("cs 0x40".into()), [0, 3, 1]);
        lock(&a).push(Kind::Ours("argument clamp"), None, [2, 1, 1]);
        for _ in 0..20 {
            lock(&a).push(Kind::Indirect(0, 1), Some("vs 1 ps 2".into()), [0; 3]);
        }
        lock(&b).push(Kind::Indirect(2, 1), Some("cs 0x50".into()), [0; 3]);
        lock(&c).push(Kind::Mesh, Some("ms 0x60".into()), [9, 1, 1]);
        let mut sends = Sends::default();
        sends.push(13, 5, None, [a.clone()], || 0);
        sends.push(14, 5, None, [b.clone()], || 0);
        sends.push(15, 6, None, [c.clone()], || 0);
        sends.push(16, 6, None, [d.clone()], || 0);
        let (_, _, _, lists, _) = sends.unfinished(10, 12).unwrap();
        assert_eq!(lists[0].last.len(), 12);
        assert_eq!(lists[0].compute.iter().map(|l| l.index).collect::<Vec<_>>(), [0, 1]);
        let text = unfinished_text_of(&sends, 10);
        assert!(text.contains("host fence values 11..12 were not noted"), "{text}");
        assert!(text.contains("compute launches before those, newest last: #0 dispatch 0x3x1 cs 0x40, #1 ours (argument clamp) 2x1x1"), "{text}");
        assert!(text.contains("NEXT unfinished: host fence value 14, frame 5, of 1 lists; list 0 of 1 launches, its last 1: #0 indirect kind 2 max 1 cs 0x50"), "{text}");
        assert!(text.contains("NEXT unfinished: host fence value 15"), "{text}");
        assert!(!text.contains("host fence value 16"), "at most {LATER_SAID} later ones: {text}");
        assert!(!unfinished_text_of(&sends, 12).contains("not noted"));
    }

    /// Submissions let go as finished at a fence read are not named 'not
    /// noted' (nor unfinished) when the line is given an older value: the
    /// loss watch's last look, when a removed device reads all ones.
    #[test]
    fn submissions_let_go_as_finished_are_not_called_not_noted() {
        let mut sends = Sends::default();
        for fence in 1..=(SENDS as u64 + 10) {
            sends.push(fence, 0, None, [ring()], || 200);
        }
        assert_eq!(sends.let_go_to(), 200);
        let text = unfinished_text_of(&sends, 150);
        assert!(text.contains("host fence value 201,"), "{text}");
        assert!(text.contains("host fence values 151..200 were let go as finished (the fence read 200)"), "{text}");
        assert!(!text.contains("not noted"), "{text}");
        assert!(text.contains(&format!("({} noted submissions unfinished)", SENDS - 200 + 10)), "{text}");
        // A value at or past the one read says nothing of it.
        let text = unfinished_text_of(&sends, 200);
        assert!(!text.contains("let go") && !text.contains("not noted"), "{text}");
    }
}
