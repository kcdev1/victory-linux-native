//! The pop-out census (diagnostics builds, on unless
//! `VICTORY_POPOUT_CENSUS=0`; release builds count nothing): title view
//! slots that showed a host copy and stopped showing one, by why, and
//! whether shaders saw the gap.
//!
//! A slot made from a title view whose host slot holds a host copy (the
//! texture's copy, not a stand-in) that goes to null or to a stand-in
//! opens a gap ([`dropped`]), with its cause ([`Cause`]), whether it was a
//! placed texture's view or a texture object's, and whether it was read
//! lately at the drop: sampled (texture feedback) or read through a table
//! within [`READ_FRAMES`] frames. The gap closes when the slot shows a
//! host copy again ([`shown`]); a stand-in shown meanwhile is noted
//! ([`standin`]), and so is the slot going null after it ([`nulled`]: a
//! stand-in let go for the pool's room). Each read back of texture
//! feedback ([`read_back`]) marks the gaps of the slots it saw read in the
//! frames strictly inside the gap (after the drop's frame, before the
//! frame a copy showed again: reads of those two frames may be of the
//! copy, before the drop or after it came back, and are not counted): a
//! gap of a slot read lately at the drop and read again inside it is a
//! visible pop-out. A gap closed in the frame it opened is counted apart
//! (lists recorded between the two read null; whether any ran between
//! them is not known). Closed gaps wait [`SETTLE_FRAMES`] frames for the
//! read backs of their frames before they are counted. A read back holds
//! at most `crate::feedback::RECENT_MAX` slots: those past it are not
//! seen, and such read backs are counted.
//!
//! Beside it: the swaps of `VICTORY_TEXTURE_SWAP` (`crate::swap`), slots
//! that kept their old copy instead, and the slot-frames feedback saw such
//! a slot read while it kept it (each a frame the slot showed the old copy
//! where the title asked for the new view); and the 'live' class, slots of
//! textures picked by index found changed after their upload again and
//! again since the title last wrote them ([`found_changed`]).
//!
//! One line every five seconds ([`line`]).

use std::collections::HashMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU8, Ordering::Relaxed};

/// Whether the census runs (diagnostics builds, unless
/// `VICTORY_POPOUT_CENSUS=0`).
pub(crate) fn on() -> bool {
    #[cfg(feature = "diagnostics")]
    {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| std::env::var_os("VICTORY_POPOUT_CENSUS").is_none_or(|v| v != "0"))
    }
    #[cfg(not(feature = "diagnostics"))]
    {
        false
    }
}

/// A slot sampled or read through a table within this many frames before
/// its drop was read lately.
pub(crate) const READ_FRAMES: u64 = 30;

/// A closed gap waits this many frames for the read backs of its frames
/// (texture feedback is read back two to four frames late).
pub(crate) const SETTLE_FRAMES: u64 = 8;

/// A gap open this long is given up on (counted, then forgotten).
const OPEN_MOST: u64 = 2048;

/// Why a slot stopped showing its host copy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Cause {
    /// The title wrote another view; null, a stand-in asked for.
    WriteAsk = 0,
    /// The same, of a slot read through a table lately: null, no stand-in.
    WriteTabled,
    /// The same, of a view of a texture object with no host copy yet.
    WriteObject,
    /// The same, any other way (no stand-in to ask: a view the rule does
    /// not take, the rule off).
    WriteOther,
    /// A newer view of other memory there made it stale (`Spans`).
    Stale,
    /// Let go for room (`HostHeap::make_room`).
    Room,
    /// Its memory is not mapped (`HostHeap::texture_slot_gone`).
    Gone,
    /// Made again after an upgrade, and the host made nothing of it.
    UpgradeFail,
    /// A draw or the pass made it, and the host made nothing of its view
    /// (the cap, a format that does not fit).
    MakeFailed,
    /// The title wrote a record that is not a view of ours.
    NotOurs,
    /// `VICTORY_TEXTURE_SWAP`: kept its copy for as long as it may, and
    /// went the old way after.
    SwapGaveUp,
}

const CAUSES: [&str; 11] = [
    "write_ask",
    "write_tabled",
    "write_object",
    "write_other",
    "stale",
    "room",
    "gone",
    "upgrade_fail",
    "make_failed",
    "not_ours",
    "swap_gave_up",
];

#[derive(Clone, Copy, Debug)]
struct Gap {
    cause: Cause,
    object: bool,
    read: bool,
    since: u64,
    standin: Option<u64>,
    /// Went null again after its stand-in.
    nulled: bool,
    end: Option<u64>,
    read_in: bool,
}

/// One cause and kind's count over a window.
#[derive(Default, Clone, Debug)]
struct Tally {
    dropped: u64,
    read: u64,
    visible: u64,
    visible_null: u64,
    visible_standin: u64,
    /// Of `visible_standin`: the stand-in went and the slot was null.
    visible_standin_null: u64,
    same_frame: u64,
    /// Slot-frames of the visible ones.
    visible_frames: u64,
    /// Frames to a copy again, of slots read lately at the drop.
    refill: Vec<u32>,
    /// Frames to a stand-in, of slots read lately at the drop that got one.
    to_standin: Vec<u32>,
    expired: u64,
}

#[derive(Default)]
struct Live {
    write: u64,
    finds: u32,
    last: u64,
    least: u64,
    object: bool,
}

#[derive(Default)]
struct State {
    open: HashMap<u32, Gap>,
    settling: HashMap<u32, Gap>,
    tally: Vec<Tally>,
    live: HashMap<u32, Live>,
    /// Slots `VICTORY_TEXTURE_DONE_LOOKS` put back in the queue after a
    /// find ([`found_put_back`]), by slot, with the queue's write of the
    /// put-back: the pass's look at it finds that same change.
    put_back: HashMap<u32, u64>,
    swap_frames: Vec<u32>,
    swaps_begun: u64,
    /// `VICTORY_TEXTURE_SWAP`: slots keeping their old copy, from the frame
    /// the swap began.
    swaps: HashMap<u32, u64>,
    /// Slot-frames feedback saw a slot read while it kept its old copy,
    /// and the slots, in this line's time.
    swap_read: u64,
    swap_read_slots: std::collections::HashSet<u32>,
    /// Read backs that held `crate::feedback::RECENT_MAX` slots, in this
    /// line's time.
    capped: u64,
    line_frame: u64,
}

static STATE: Mutex<Option<State>> = Mutex::new(None);

/// Per title slot: [`GAP`] while it has a gap open or settling, [`SWAP`]
/// while it keeps its old copy (looked at without the lock on every making
/// of a slot).
static MARKED: std::sync::OnceLock<Box<[AtomicU8]>> = std::sync::OnceLock::new();
const MARKED_SLOTS: usize = 1 << 21;
const GAP: u8 = 1;
const SWAP: u8 = 2;

fn marked() -> &'static [AtomicU8] {
    MARKED.get_or_init(|| (0..MARKED_SLOTS).map(|_| AtomicU8::new(0)).collect())
}

fn mark_as(index: u32, bit: u8, on: bool) {
    if let Some(m) = marked().get(index as usize) {
        if on {
            m.fetch_or(bit, Relaxed);
        } else {
            m.fetch_and(!bit, Relaxed);
        }
    }
}

fn mark(index: u32, on: bool) {
    mark_as(index, GAP, on);
}

fn marked_as(index: u32, bit: u8) -> bool {
    marked().get(index as usize).is_some_and(|m| m.load(Relaxed) & bit != 0)
}

fn is_marked(index: u32) -> bool {
    marked_as(index, GAP)
}

fn with<T>(f: impl FnOnce(&mut State) -> T) -> T {
    let mut state = STATE.lock().unwrap_or_else(|e| e.into_inner());
    let state = state.get_or_insert_with(|| State { tally: vec![Tally::default(); CAUSES.len() * 2], ..State::default() });
    f(state)
}

fn tally_of<'a>(state: &'a mut State, gap: &Gap) -> &'a mut Tally {
    &mut state.tally[gap.cause as usize * 2 + usize::from(gap.object)]
}

/// Counts a closed gap (pure on the state).
fn count(state: &mut State, gap: Gap) {
    let t = tally_of(state, &gap);
    t.dropped += 1;
    let Some(end) = gap.end else {
        t.expired += 1;
        return;
    };
    if end == gap.since {
        t.same_frame += 1;
        return;
    }
    if gap.read {
        t.read += 1;
        t.refill.push(end.saturating_sub(gap.since).min(u64::from(u32::MAX)) as u32);
        if let Some(at) = gap.standin {
            t.to_standin.push(at.saturating_sub(gap.since).min(u64::from(u32::MAX)) as u32);
        }
        if gap.read_in {
            t.visible += 1;
            t.visible_frames += end.saturating_sub(gap.since);
            if gap.standin.is_some() {
                t.visible_standin += 1;
                t.visible_standin_null += u64::from(gap.nulled);
            } else {
                t.visible_null += 1;
            }
        }
    }
}

/// Title slot `index` stopped showing its host copy in `frame`, for
/// `cause`; `object`, its view was a texture object's; `read`, read lately
/// at the drop. A gap already open goes on (its first cause stays).
pub(crate) fn dropped(index: u32, cause: Cause, object: bool, read: bool, frame: u64) {
    if !on() {
        return;
    }
    with(|state| {
        if state.open.contains_key(&index) {
            return;
        }
        if let Some(old) = state.settling.remove(&index) {
            count(state, old);
        }
        state.open.insert(
            index,
            Gap { cause, object, read, since: frame, standin: None, nulled: false, end: None, read_in: false },
        );
        mark(index, true);
    });
}

/// Title slot `index` shows a stand-in from `frame` on.
pub(crate) fn standin(index: u32, frame: u64) {
    if !on() || !is_marked(index) {
        return;
    }
    with(|state| {
        if let Some(gap) = state.open.get_mut(&index)
            && gap.standin.is_none()
        {
            gap.standin = Some(frame);
        }
    });
}

/// Title slot `index` shows nothing again (its stand-in let go).
pub(crate) fn nulled(index: u32) {
    if !on() || !is_marked(index) {
        return;
    }
    with(|state| {
        if let Some(gap) = state.open.get_mut(&index)
            && gap.standin.is_some()
        {
            gap.nulled = true;
        }
    });
}

/// Title slot `index` shows a host copy again in `frame`.
pub(crate) fn shown(index: u32, frame: u64) {
    if !on() || !is_marked(index) {
        return;
    }
    with(|state| {
        if let Some(mut gap) = state.open.remove(&index) {
            gap.end = Some(frame);
            if let Some(old) = state.settling.insert(index, gap) {
                count(state, old);
            }
        }
    });
}

/// Texture feedback read back the slots `slots` read in frame `frame`'s
/// copy: their gaps open then are seen, and their swaps' reads counted.
pub(crate) fn read_back(frame: u64, slots: &[u32]) {
    if !on() {
        return;
    }
    let capped = slots.len() >= crate::feedback::RECENT_MAX;
    // The slots with a gap or a swap first, without the lock (most have
    // neither).
    let slots: Vec<u32> = slots.iter().copied().filter(|&i| marked_as(i, GAP | SWAP)).collect();
    with(|state| {
        state.capped += u64::from(capped);
        mark_reads(state, frame, &slots);
        settle(state, frame);
    });
}

/// [`read_back`]'s marks (pure on the state): a gap is seen by a read of
/// a frame strictly inside it; a swap begun before `frame` is read.
fn mark_reads(state: &mut State, frame: u64, slots: &[u32]) {
    for &index in slots {
        if let Some(gap) = state.open.get_mut(&index)
            && gap.since < frame
        {
            gap.read_in = true;
        }
        if let Some(gap) = state.settling.get_mut(&index)
            && gap.since < frame
            && gap.end.is_some_and(|end| frame < end)
        {
            gap.read_in = true;
        }
        if state.swaps.get(&index).is_some_and(|&since| since < frame) {
            state.swap_read += 1;
            state.swap_read_slots.insert(index);
        }
    }
}

/// Counts the settled gaps, as of `frame`.
fn settle(state: &mut State, frame: u64) {
    let done: Vec<u32> = state
        .settling
        .iter()
        .filter(|(_, g)| g.end.is_some_and(|end| end + SETTLE_FRAMES <= frame))
        .map(|(&i, _)| i)
        .collect();
    for index in done {
        if let Some(gap) = state.settling.remove(&index) {
            count(state, gap);
            if !state.open.contains_key(&index) {
                mark(index, false);
            }
        }
    }
}

/// `VICTORY_TEXTURE_SWAP`: title slot `index` kept its copy at a write in
/// `frame`.
pub(crate) fn swap_started(index: u32, frame: u64) {
    if on() {
        with(|state| {
            state.swaps_begun += 1;
            state.swaps.insert(index, frame);
        });
        mark_as(index, SWAP, true);
    }
}

/// `VICTORY_TEXTURE_SWAP`: title slot `index` keeps its old copy no
/// longer (changed over, gone the old way, ended).
pub(crate) fn swap_closed(index: u32) {
    if on() && marked_as(index, SWAP) {
        mark_as(index, SWAP, false);
        with(|state| state.swaps.remove(&index));
    }
}

/// `VICTORY_TEXTURE_SWAP`: a swap changed over after `frames` frames.
pub(crate) fn swap_switched(frames: u64) {
    if on() {
        with(|state| state.swap_frames.push(frames.min(u64::from(u32::MAX)) as u32));
    }
}

/// The pass found title slot `index`'s texture changed after its upload
/// in `frame`, with the queue's write `write` (`object`: a texture
/// object's view): one more find since that write.
pub(crate) fn found_changed(index: u32, write: u64, frame: u64, object: bool) {
    if !on() {
        return;
    }
    with(|state| found(state, index, write, frame, object));
}

/// `VICTORY_TEXTURE_DONE_LOOKS` (`crate::relook`): the ring found title
/// slot `index`'s texture, called done as the queue's write `done_as`,
/// changed in `frame` and put it back in the queue as the queue's write
/// `write` (`object`: a texture object's view). One more find since
/// `done_as`, the last write the pass was handed (the title's, or a
/// put-back of it): the put-back is no write of the title's, so the
/// slot's count goes on (`crate::relook`'s re-upload of a finished texture
/// is a change, as the pass's own finds are), from `done_as`, not from the
/// last write the census saw found changed (one the title wrote over
/// since is another write); the pass's look at the put-back finds the
/// same change and is not counted again.
pub(crate) fn found_put_back(index: u32, done_as: u64, write: u64, frame: u64, object: bool) {
    if !on() {
        return;
    }
    with(|state| put_back(state, index, done_as, write, frame, object));
}

/// [`found_changed`] on `state` (pure, for testing): the pass's look at a
/// slot the ring put back as `write` is that find again, not counted.
fn found(state: &mut State, index: u32, write: u64, frame: u64, object: bool) {
    if state.put_back.remove(&index) == Some(write) {
        return;
    }
    find(state.live.entry(index).or_default(), write, frame, object);
}

/// [`found_put_back`] on `state` (pure, for testing): one more find of
/// `done_as` (anew if the slot is counted from another write), then
/// counted from the put-back's write (which the pass hands on with its
/// looks at the slot).
fn put_back(state: &mut State, index: u32, done_as: u64, write: u64, frame: u64, object: bool) {
    let live = state.live.entry(index).or_default();
    find(live, done_as, frame, object);
    live.write = write;
    state.put_back.insert(index, write);
}

/// One more find of a slot's texture changed (pure on `live`): counted
/// since the write `write`, anew from another.
fn find(live: &mut Live, write: u64, frame: u64, object: bool) {
    if live.finds == 0 || live.write != write {
        *live = Live { write, finds: 1, last: frame, least: u64::MAX, object };
    } else {
        live.finds += 1;
        live.least = live.least.min(frame.saturating_sub(live.last));
        live.last = frame;
    }
}

/// The median and the most of `v` (sorted here).
fn median_most(v: &mut [u32]) -> (u32, u32) {
    if v.is_empty() {
        return (0, 0);
    }
    v.sort_unstable();
    (v[v.len() / 2], v[v.len() - 1])
}

/// The live class's counts over the slots found changed since frame
/// `from` (pure on the map): finds 1, 2, 3-9, 10+; of 3+: sampled lately
/// (by `sampled`), placed, object, the least frames between finds, the
/// most finds; and the class (3+, sampled lately, least gap 16 or less).
fn live_counts(live: &HashMap<u32, Live>, from: u64, sampled: &dyn Fn(u32) -> bool) -> [u64; 10] {
    let mut out = [0u64; 10];
    out[7] = u64::MAX;
    for (&index, l) in live {
        if l.last < from {
            continue;
        }
        match l.finds {
            0 => continue,
            1 => out[0] += 1,
            2 => out[1] += 1,
            3..=9 => out[2] += 1,
            _ => out[3] += 1,
        }
        if l.finds >= 3 {
            let s = sampled(index);
            out[4] += u64::from(s);
            out[5] += u64::from(!l.object);
            out[6] += u64::from(l.object);
            out[7] = out[7].min(l.least);
            out[8] = out[8].max(u64::from(l.finds));
            out[9] += u64::from(s && l.least <= 16);
        }
    }
    if out[7] == u64::MAX {
        out[7] = 0;
    }
    out
}

/// The five-second line, as of `frame` (`None` with the census off).
pub(crate) fn line(frame: u64) -> Option<String> {
    use std::fmt::Write;
    if !on() {
        return None;
    }
    let sampled = |index: u32| crate::feedback::on() && crate::feedback::sampled_within(index, 64);
    with(|state| {
        settle(state, frame);
        // Gaps open too long: counted as given up on.
        let old: Vec<u32> =
            state.open.iter().filter(|(_, g)| frame.saturating_sub(g.since) > OPEN_MOST).map(|(&i, _)| i).collect();
        for index in old {
            if let Some(gap) = state.open.remove(&index) {
                count(state, gap);
                if !state.settling.contains_key(&index) {
                    mark(index, false);
                }
            }
        }
        let frames = frame.saturating_sub(state.line_frame).max(1);
        let from = state.line_frame;
        state.line_frame = frame;
        let tally = std::mem::replace(&mut state.tally, vec![Tally::default(); CAUSES.len() * 2]);
        let (visible, visible_frames): (u64, u64) =
            tally.iter().fold((0, 0), |(v, f), t| (v + t.visible, f + t.visible_frames));
        let mut text = String::new();
        let _ = write!(
            text,
            "texture pop-outs per 5 s (VICTORY_POPOUT_CENSUS; slots that showed a host copy and stopped; read lately: \
             sampled or read through a table within {READ_FRAMES} frames before; visible: read lately and read again \
             before a copy showed): {frames} frames, visible {:.2} a frame, {:.2} slot-frames a frame;",
            visible as f64 / frames as f64,
            visible_frames as f64 / frames as f64,
        );
        let mut any = false;
        for (i, t) in tally.into_iter().enumerate() {
            if t.dropped == 0 {
                continue;
            }
            any = true;
            let mut t = t;
            let (refill_median, refill_most) = median_most(&mut t.refill);
            let (standin_median, standin_most) = median_most(&mut t.to_standin);
            let _ = write!(
                text,
                " {} {}: {} dropped, {} read lately, {} visible ({} null throughout, {} with a stand-in ({} of them null \
                 after it), {:.1} slot-frames), {} back in the same frame, {} given up on, copy again after median {} worst \
                 {} frames, a stand-in after median {} worst {};",
                CAUSES[i / 2],
                if i % 2 == 1 { "object" } else { "placed" },
                t.dropped,
                t.read,
                t.visible,
                t.visible_null,
                t.visible_standin,
                t.visible_standin_null,
                t.visible_frames as f64,
                t.same_frame,
                t.expired,
                refill_median,
                refill_most,
                standin_median,
                standin_most,
            );
        }
        if !any {
            text.push_str(" none dropped;");
        }
        let open_read = state.open.values().filter(|g| g.read).count();
        let open_seen = state.open.values().filter(|g| g.read && g.read_in).count();
        let oldest = state.open.values().map(|g| frame.saturating_sub(g.since)).max().unwrap_or(0);
        let _ = write!(
            text,
            " open now {} ({open_read} read lately at the drop, {open_seen} of them read since), the oldest {oldest} frames;",
            state.open.len(),
        );
        {
            use crate::swap::{AWAY_KEPT, BESIDE_DRAW, COUNTS, ENDED, GAVE_UP, NOT_SAME, OBJECTS, STARTED, SWITCHED};
            let c = |i: usize| COUNTS[i].load(Relaxed);
            let (median, most) = median_most(&mut state.swap_frames);
            let _ = write!(
                text,
                " kept their old copy (VICTORY_TEXTURE_SWAP {}), since the start: {} begun ({} of objects), {} changed over \
                 ({} begun and {} changed over in this line's time, after median {median} worst {most} frames), {} gone the \
                 old way, {} ended by the title or a let-go, {} writes passed over as the old copy is no picture of the new \
                 view, {} kept while the new memory is away, {} stand-ins' copies made beside by a draw; in this line's \
                 time {} slot-frames read while keeping ({} slots), {} keeping now; {} read backs full ({} slots: reads past \
                 them not seen);",
                if crate::swap::on() { "on" } else { "off" },
                c(STARTED),
                c(OBJECTS),
                c(SWITCHED),
                state.swaps_begun,
                state.swap_frames.len(),
                c(GAVE_UP),
                c(ENDED),
                c(NOT_SAME),
                c(AWAY_KEPT),
                c(BESIDE_DRAW),
                state.swap_read,
                state.swap_read_slots.len(),
                state.swaps.len(),
                state.capped,
                crate::feedback::RECENT_MAX,
            );
            state.swap_frames.clear();
            state.swaps_begun = 0;
            state.swap_read = 0;
            state.swap_read_slots.clear();
            state.capped = 0;
        }
        let l = live_counts(&state.live, from, &sampled);
        let _ = write!(
            text,
            " live class (slots picked by index found changed after their upload, since their last write; found in this \
             line's time): {} once, {} twice, {} 3-9 times, {} 10 times or more; of 3 or more: {} sampled lately (64 \
             frames), {} placed, {} object, least frames between finds {}, most finds {}; the class (3 or more, sampled \
             lately, least gap 16 frames or less): {}",
            l[0], l[1], l[2], l[3], l[4], l[5], l[6], l[7], l[8], l[9],
        );
        // Slots not found changed for long are forgotten.
        state.live.retain(|_, l| frame.saturating_sub(l.last) <= 4096);
        let live = &state.live;
        state.put_back.retain(|index, _| live.contains_key(index));
        Some(text)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gap(read: bool, since: u64, end: Option<u64>, read_in: bool, standin: Option<u64>) -> Gap {
        Gap { cause: Cause::WriteAsk, object: false, read, since, standin, nulled: false, end, read_in }
    }

    fn state() -> State {
        State { tally: vec![Tally::default(); CAUSES.len() * 2], ..State::default() }
    }

    #[test]
    fn only_reads_of_frames_inside_a_gap_make_it_visible() {
        let mut s = state();
        // Dropped in 10, a copy again in 11: reads of 10 (before the drop
        // in its frame, perhaps) and of 11 (after the copy came) are not
        // the gap's.
        s.settling.insert(1, gap(true, 10, Some(11), false, None));
        mark_reads(&mut s, 10, &[1]);
        mark_reads(&mut s, 11, &[1]);
        assert!(!s.settling[&1].read_in);
        // Dropped in 10, back in 13: a read of 12 is inside.
        s.settling.insert(2, gap(true, 10, Some(13), false, None));
        mark_reads(&mut s, 13, &[2]);
        assert!(!s.settling[&2].read_in);
        mark_reads(&mut s, 12, &[2]);
        assert!(s.settling[&2].read_in);
        // Open: any read after the drop's frame.
        s.open.insert(3, gap(true, 10, None, false, None));
        mark_reads(&mut s, 10, &[3]);
        assert!(!s.open[&3].read_in);
        mark_reads(&mut s, 11, &[3]);
        assert!(s.open[&3].read_in);
    }

    #[test]
    fn reads_of_a_slot_keeping_its_old_copy_are_counted() {
        let mut s = state();
        s.swaps.insert(5, 20);
        mark_reads(&mut s, 20, &[5]);
        assert_eq!(s.swap_read, 0, "the frame of the write: perhaps before it");
        mark_reads(&mut s, 21, &[5]);
        mark_reads(&mut s, 22, &[5, 6]);
        assert_eq!((s.swap_read, s.swap_read_slots.len()), (2, 1));
    }

    #[test]
    fn a_stand_in_let_go_inside_a_gap_is_told_apart() {
        let mut s = state();
        let mut g = gap(true, 10, Some(20), true, Some(12));
        g.nulled = true;
        count(&mut s, g);
        count(&mut s, gap(true, 10, Some(20), true, Some(12)));
        let t = &s.tally[0];
        assert_eq!((t.visible_standin, t.visible_standin_null), (2, 1));
    }

    #[test]
    fn a_gap_is_visible_only_if_read_lately_and_read_again_before_its_copy() {
        let mut state = State { tally: vec![Tally::default(); CAUSES.len() * 2], ..State::default() };
        count(&mut state, gap(true, 10, Some(14), true, None));
        count(&mut state, gap(true, 10, Some(14), false, None));
        count(&mut state, gap(false, 10, Some(14), true, None));
        count(&mut state, gap(true, 10, Some(10), true, None));
        count(&mut state, gap(true, 10, Some(20), true, Some(12)));
        let t = &state.tally[0];
        assert_eq!(t.dropped, 5);
        assert_eq!(t.read, 3, "read lately at the drop, not back in its frame");
        assert_eq!(t.visible, 2);
        assert_eq!((t.visible_null, t.visible_standin), (1, 1));
        assert_eq!(t.same_frame, 1);
        assert_eq!(t.visible_frames, 4 + 10);
        assert_eq!(t.to_standin, vec![2]);
        let mut refill = t.refill.clone();
        assert_eq!(median_most(&mut refill), (4, 10));
    }

    #[test]
    fn finds_count_from_the_slots_last_write() {
        let mut live = Live::default();
        find(&mut live, 7, 100, false);
        find(&mut live, 7, 104, false);
        find(&mut live, 7, 120, false);
        assert_eq!((live.finds, live.least, live.last), (3, 4, 120));
        // Written again: counted anew.
        find(&mut live, 8, 130, true);
        assert_eq!((live.finds, live.least, live.object), (1, u64::MAX, true));
    }

    /// A find of `VICTORY_TEXTURE_DONE_LOOKS` (the ring's, put back in the
    /// queue as a write of the queue's) reaches the live class as one more
    /// find since the title's last write, and the pass's look at the
    /// put-back, which finds the same change, is not counted twice.
    #[test]
    fn a_done_looks_find_is_one_more_find_since_the_titles_write() {
        let mut s = state();
        // The title's write 7: the pass found the slot changed once.
        found(&mut s, 9, 7, 100, false);
        // The ring found it changed after it was called done (as write 7),
        // put back as the queue's write 12: a second find of write 7's
        // count.
        put_back(&mut s, 9, 7, 12, 140, false);
        let live = &s.live[&9];
        assert_eq!((live.finds, live.least, live.last, live.write), (2, 40, 140, 12));
        // The pass's look at the put-back (same frame): the same change.
        found(&mut s, 9, 12, 140, false);
        assert_eq!(s.live[&9].finds, 2);
        // Its later looks find more changes: counted on.
        found(&mut s, 9, 12, 150, false);
        assert_eq!((s.live[&9].finds, s.live[&9].least), (3, 10));
        // The title writes the slot again: counted anew.
        found(&mut s, 9, 13, 160, false);
        assert_eq!(s.live[&9].finds, 1);
        // A slot the pass never found changed: the ring's find is its
        // first; a put-back the title wrote over before the pass looked is
        // forgotten, and the newer write counted.
        put_back(&mut s, 4, 19, 20, 300, true);
        assert_eq!((s.live[&4].finds, s.live[&4].write, s.live[&4].object), (1, 20, true));
        found(&mut s, 4, 21, 310, true);
        assert_eq!((s.live[&4].finds, s.live[&4].write), (1, 21));
        assert!(!s.put_back.contains_key(&4));
        found(&mut s, 4, 21, 320, true);
        assert_eq!(s.live[&4].finds, 2);
    }

    /// The ring's find counts from the write the slot was called done as:
    /// a title write the pass uploaded and called done with no find since
    /// the census's last one starts the count anew, and a put-back called
    /// done again goes on from the put-back's write.
    #[test]
    fn a_done_looks_find_counts_from_the_write_called_done() {
        let mut s = state();
        // Write 7 found changed by the pass in frame 100.
        found(&mut s, 9, 7, 100, false);
        // The title wrote it again (write 8), uploaded, found the same at
        // the rechecks, called done as 8. The ring's find in frame 900:
        // write 8's first, not write 7's second.
        put_back(&mut s, 9, 8, 20, 900, false);
        let live = &s.live[&9];
        assert_eq!((live.finds, live.least, live.last, live.write), (1, u64::MAX, 900, 20));
        // The pass's look at the put-back: the same change.
        found(&mut s, 9, 20, 900, false);
        assert_eq!(s.live[&9].finds, 1);
        // Uploaded, called done as 20; the ring finds it changed again,
        // put back as 31: write 20's count goes on.
        put_back(&mut s, 9, 20, 31, 1500, false);
        assert_eq!((s.live[&9].finds, s.live[&9].least, s.live[&9].write), (2, 600, 31));
    }

    #[test]
    fn the_live_class_counts_finds_since_the_last_write() {
        let mut live = HashMap::new();
        live.insert(1, Live { write: 5, finds: 3, last: 100, least: 4, object: false });
        live.insert(2, Live { write: 5, finds: 12, last: 100, least: 30, object: true });
        live.insert(3, Live { write: 5, finds: 1, last: 100, least: u64::MAX, object: false });
        live.insert(4, Live { write: 5, finds: 2, last: 10, least: 1, object: false });
        let l = live_counts(&live, 50, &|i| i != 2);
        assert_eq!(&l[..4], &[1, 0, 1, 1]);
        assert_eq!(l[4], 1, "sampled lately");
        assert_eq!((l[5], l[6]), (1, 1));
        assert_eq!((l[7], l[8]), (4, 12));
        assert_eq!(l[9], 1, "slot 1 only: slot 2 is not sampled");
    }
}
