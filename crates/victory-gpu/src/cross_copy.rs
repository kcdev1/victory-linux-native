//! `VICTORY_CROSS_COPY=1` (off unless set; `=merge` for the form with the
//! writer's merge, below; meant to run with
//! `VICTORY_MERGE_UNDER_WRITES=1`, the wait off): refreshes of a host copy
//! over title memory that a flight in the air writes through ANOTHER copy
//! of the same memory are mended on the card, without waiting for the
//! flight. Unset, nothing here runs but the finder the diagnostics count
//! uses (`crate::crossing`).
//!
//! The case (`crate::crossing` tells it at length): the same title bytes
//! lie under two host copies, a compute pass writes them through one, and
//! a draw of a later submission reads them through the other. Title
//! memory gets the pass's bytes only when its submission lands, so the
//! reading copy is refreshed from bytes of before the pass: a mesh of the
//! frame before, or of nothing, for one frame. Settling every flight
//! before such a refresh cures it and costs the frame 19 ms (cell, run
//! m0 against m1 of 2026-12-01).
//!
//! What is done instead, at each submission sent behind flights
//! (`crate::host`, `Host::cross_first`, `Host::cross_mend`,
//! `Host::card_before`):
//!
//! 1. Of every range the submission refreshes, the bytes whose NEWEST
//!    declared writer among the flights in the line is another copy than
//!    the one refreshed ([`find`]; the reader's own newer flight over
//!    another's is no crossing).
//! 2. Each such part is mended or waited for ([`decide`]). Mended: the
//!    reader is in the card's memory (its sends go in the queue's order,
//!    so nothing of the CPU's can come between the copy and the lists),
//!    and nothing declares the part written through the reader itself,
//!    nor does a flight through a third copy (the writer is the newest
//!    DECLARED; a declared range says where shaders may write, and one
//!    flight's ranges stand in the line by copy, not by its dispatches'
//!    order: with two copies over the bytes no one card side is known to
//!    hold the newest of each).
//! 3. The part must still be the writer's flight's
//!    (`Shadow::pending_within`): a flight that landed meanwhile left its
//!    bytes in title memory, and the reader's part is refreshed again
//!    from there (what is left of the part in the air is mended behind
//!    that). So is a part looked at before the refreshes that crosses
//!    nothing after them ([`landed_since`]): the refresh in between read
//!    title memory before, while or after the landing wrote it. A flight
//!    being landed still has its copy named
//!    (`Line::landing`) and is mended from like one in the air: its
//!    ranges are done with only when title memory holds all it wrote.
//! 4. `CopyBufferRegion(reader <- writer)` in a list of ours, on the
//!    queue behind the list that sends the copies' changed bytes up and
//!    ahead of the submission's lists; the writer's flight is ahead of
//!    both. The reader's hashed pieces are hashed again, as after a send:
//!    the bytes are no shader write of the reader's.
//! 5. The reader forgets that it holds the part's pages
//!    (`Shadow::forget`): its CPU side has title memory's older bytes
//!    there, so its next refresh takes the part from title memory again
//!    and sends it up, whether or not the landing changes a byte of the
//!    page. Until the flight has landed that refresh crosses it again and
//!    is mended the same way; afterwards the reader's two sides and title
//!    memory hold the same.
//!
//! The writer's card side is taken AS IT IS. mandy first puts the
//! title's changes under the flight's writes into the writer
//! (`Shadow::merge_under_writes`), so that bytes of the declared range
//! the shader did not write are the title's newest. We do not, by
//! default: that merge cannot tell a byte the title wrote BEFORE the
//! shader wrote it (a pool allocation cleared, then skinned into) from one
//! written after, and sends the title's byte up over the shader's either
//! way: the zeros of our stretched meshes (the log, 2026-11-29: "the
//! relay merge is the step that assembles the bad mix"). Without it a
//! byte of the declared range the shader did not write reaches the
//! reader as the writer last took it from title memory (at its flight's
//! preparation at the latest), for as long as step 5 says: older than
//! what the refresh brought if the title, or another copy's landing,
//! wrote it since. How often that can be is counted with each mend
//! (`Shadow::title_differs`; "from a writer that differs from title
//! memory now" on the line): at none, the mend is exact.
//! `VICTORY_CROSS_COPY=merge` is mandy's form (a merge that says to
//! settle is waited for), for a run to tell the two apart.
//!
//! Where a part cannot be mended the flights that wrote it are waited for
//! before the refresh (the picture comes first), counted by reason: the
//! reader is in the PC's memory (a refresh writes it at once, not in the
//! queue's order: a later one could land under an earlier submission's
//! copy), shaders write the part through the reader too, a copy is title
//! memory in place or does not hold the part, the line names no copy
//! for the writer, flights declare the part through a third copy too, or
//! (`=merge`) the writer's merge could not be done.
//!
//! Beside it: what the submission's OWN shaders write through another
//! copy, counted by where the write stands ([`own_order`]). Every refresh
//! of a submission runs before any of its lists, so a draw behind such a
//! dispatch reads the bytes of before it, wait or no wait. A write in an
//! EARLIER LIST than the reading one is mended with
//! `VICTORY_CROSS_COPY_OWN=1` (off unless set; a switch of its own, so
//! that a run tells the two mends apart): the same copy on the card, in a
//! list of ours in front of the reading list, which then begins a call of
//! its own on the queue (the buffers decay to the common state between
//! two calls, so the copy promotes them as the flights' mend does). A
//! write earlier in the SAME list would need a copy inside the title's
//! list, where the buffers' states are not ours to know: counted, not
//! mended. A write behind the refresh is read rightly by the command that
//! asked for the refresh; a later command of that list reading the same
//! range asks for no second refresh and is not seen (counted as written
//! behind).
//!
//! shortcut: a later submission may declare the mended part written
//! through the reader while the reader's CPU side still holds the older
//! bytes. If its compare flags the piece, its landing takes the mended
//! bytes for its own shaders' and puts them into title memory: what the
//! writer's flight put there already (it landed first), unless the title
//! wrote the bytes between the two landings; its byte is then put back to
//! the flight's.
//!
//! shortcut: a reader in the PC's memory is waited for, not mended. A
//! mend of it needs its refreshes in the queue's order too (a card side,
//! or the changed bytes sent through upload memory): if the line's waits
//! "the reader is in the PC's memory" are what is left of the frame's
//! settle time, that is the next step.
//!
//! Not touched: the title's bytes merged under a flight's writes of the
//! SAME copy (`Shadow::merge_under_writes`, what
//! `VICTORY_MERGE_UNDER_WRITES=1` turns back on). Exact ranges of what a
//! shader wrote (`crate::gpu_write::Write`) are what would cure that one;
//! they name bytes a copy's own landing takes as written, which a mend's
//! bytes are not, so the mend does not use them.
//!
//! The mechanism is mandy's (leonida-gpu `host/cross.rs`, 4c51c01bf and
//! 5474e5aab), understood and written afresh for our line; the rule that
//! a part shaders write through the reader is not mended, the look
//! whether the writer's flight landed, the hashing again, the forgetting,
//! the writer taken as it is, and the mend between lists are ours.

use std::collections::BTreeSet;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use crate::shadow::Owner;

/// The switch (`VICTORY_CROSS_COPY`; read once): 0 off (unset, or any
/// other value), 1 the mend (`=1`), 2 the mend with the writer's merge
/// first (`=merge`).
fn mode() -> u8 {
    static MODE: OnceLock<u8> = OnceLock::new();
    *MODE.get_or_init(|| {
        let mode = match std::env::var("VICTORY_CROSS_COPY").as_deref() {
            Ok("1") => 1,
            Ok("merge") => 2,
            _ => 0,
        };
        if mode != 0 {
            tracing::info!(
                "refreshes that cross a flight's writes through another copy of the same title memory are mended on the \
                 card, or their flights waited for where that cannot be done (VICTORY_CROSS_COPY={}: {}; meant to run \
                 with VICTORY_MERGE_UNDER_WRITES=1)",
                if mode == 2 { "merge" } else { "1" },
                if mode == 2 {
                    "the title's changes under the flight's writes are merged into the writer first"
                } else {
                    "the writer's card side is taken as it is"
                }
            );
        }
        mode
    })
}

/// Whether crossing refreshes are mended on the card
/// (`VICTORY_CROSS_COPY=1` or `=merge`; off unless set).
pub(crate) fn on() -> bool {
    mode() != 0
}

/// Whether the title's changes under the flight's writes are merged into
/// the writer before a mend (`VICTORY_CROSS_COPY=merge`, mandy's form).
pub(crate) fn merge_first() -> bool {
    mode() == 2
}

/// Whether what a submission's own shaders write in an earlier list than
/// the one that reads it through another copy is mended by a copy between
/// the lists (`VICTORY_CROSS_COPY_OWN=1`, with `VICTORY_CROSS_COPY=1`;
/// off unless set; read once). Off in the timing run
/// (`VICTORY_GPU_TIMING`), which sends each list on its own.
pub(crate) fn own_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let asked = std::env::var_os("VICTORY_CROSS_COPY_OWN").is_some_and(|v| v == "1");
        let on = asked && on() && std::env::var_os("VICTORY_GPU_TIMING").is_none();
        if on {
            tracing::info!(
                "what a submission's own shaders write in an earlier list than the one that reads it through another \
                 copy is mended by a copy between the two lists (VICTORY_CROSS_COPY_OWN=1)"
            );
        } else if asked {
            tracing::warn!("VICTORY_CROSS_COPY_OWN=1 does nothing without VICTORY_CROSS_COPY=1, or in the timing run");
        }
        on
    })
}

/// A range a submission refreshes: the copy (`Shadow::id`), from, to.
pub(crate) type Refreshed = (u64, usize, usize);

/// Title memory `[from, to)` refreshed in copy `reader` whose last
/// declared writer is copy `writer` (both `Shadow::id`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct Crossing {
    pub(crate) reader: u64,
    pub(crate) writer: u64,
    pub(crate) from: usize,
    pub(crate) to: usize,
}

/// Of `refreshed`, the parts whose last writer in `writes` is another copy
/// than the one refreshed, in order of copy and address. `writes` are
/// declared ranges with their copies, an older declaration first (as
/// `crate::host`'s line keeps its owners: a later flight's behind an
/// earlier one's). One copy's refreshes are joined first: a part is told
/// once however many of its steps cover it.
pub(crate) fn find(refreshed: &[Refreshed], writes: &[Owner]) -> Vec<Crossing> {
    let mut all = Vec::new();
    crate::host::join_ranges(&mut all, writes.iter().map(|w| (w.0, w.1)));
    if all.is_empty() {
        return Vec::new();
    }
    let mut spans: Vec<Refreshed> =
        refreshed.iter().copied().filter(|r| crate::host::touches(&all, r.1, r.2)).collect();
    spans.sort_unstable();
    let mut out = Vec::new();
    let mut i = 0;
    while i < spans.len() {
        let (reader, from, mut to) = spans[i];
        i += 1;
        while i < spans.len() && spans[i].0 == reader && spans[i].1 <= to {
            to = to.max(spans[i].2);
            i += 1;
        }
        last_writers(reader, from, to, writes, &mut out);
    }
    out
}

/// [`find`] for one joined span of `reader`: a walk over the ends of the
/// declared ranges that meet it, with the declarations open over each
/// piece between two ends kept by their place; the last of them is the
/// piece's writer.
fn last_writers(reader: u64, from: usize, to: usize, writes: &[Owner], out: &mut Vec<Crossing>) {
    // The declarations over the span, cut to it, in their order.
    let over: Vec<Owner> = writes
        .iter()
        .filter(|w| w.0 < w.1 && w.0 < to && from < w.1)
        .map(|&(a, e, id)| (a.max(from), e.min(to), id))
        .collect();
    if over.iter().all(|w| w.2 == reader) {
        return;
    }
    let mut starts: Vec<(usize, usize)> = over.iter().enumerate().map(|(place, w)| (w.0, place)).collect();
    let mut ends: Vec<(usize, usize)> = over.iter().enumerate().map(|(place, w)| (w.1, place)).collect();
    starts.sort_unstable();
    ends.sort_unstable();
    let mut cuts: Vec<usize> = over.iter().flat_map(|w| [w.0, w.1]).collect();
    cuts.sort_unstable();
    cuts.dedup();
    let mut open: BTreeSet<usize> = BTreeSet::new();
    let (mut s, mut e) = (0, 0);
    for piece in cuts.windows(2) {
        let (a, b) = (piece[0], piece[1]);
        while s < starts.len() && starts[s].0 <= a {
            open.insert(starts[s].1);
            s += 1;
        }
        while e < ends.len() && ends[e].0 <= a {
            open.remove(&ends[e].1);
            e += 1;
        }
        let Some(&newest) = open.last() else {
            continue;
        };
        let writer = over[newest].2;
        if writer == reader {
            continue;
        }
        match out.last_mut() {
            Some(last) if last.reader == reader && last.writer == writer && last.to == a => last.to = b,
            _ => out.push(Crossing { reader, writer, from: a, to: b }),
        }
    }
}

/// The bytes of `[from, to)` that `ranges` (in any order, overlapping or
/// not) hold: in order, joined where they overlap or touch. All of it is
/// `[(from, to)]`.
pub(crate) fn within(ranges: &[(usize, usize)], from: usize, to: usize) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    crate::host::join_ranges(&mut out, ranges.iter().map(|&(a, e)| (a.max(from), e.min(to))));
    out
}

/// What a copy is, for [`decide`]: the title memory it is of, whether it
/// is in the card's memory, whether it is title memory in place.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Side {
    pub(crate) start: usize,
    pub(crate) end: usize,
    pub(crate) carded: bool,
    pub(crate) in_place: bool,
}

/// Why a part is not mended ([`decide`], and the two the host finds).
/// The reader is in the PC's memory.
pub(crate) const WHY_READER_PC: usize = 0;
/// Shaders write the part through the reader too (a flight in the line,
/// or the submission itself).
pub(crate) const WHY_READER_WRITTEN: usize = 1;
/// A copy is title memory in place, or does not hold all of the part.
pub(crate) const WHY_PLACE: usize = 2;
/// The line names no copy for the writer (its owners are there, its
/// flight is not: not seen with the relay, which names the copies of the
/// flights it is landing).
pub(crate) const WHY_LANDING: usize = 3;
/// With [`merge_first`]: the title's changes could not be put into the
/// writer (`Shadow::merge_under_writes` said to settle).
pub(crate) const WHY_MERGE: usize = 4;
/// Flights declare bytes of the part through a third copy too: no one
/// copy's card side holds the newest of every byte (a declared range says
/// where shaders MAY write, and one flight's ranges stand in the line by
/// copy, not by the order of its dispatches).
pub(crate) const WHY_SEVERAL: usize = 5;
const WHYS: usize = 6;

/// Whether the part `c` is mended by a copy on the card; else why not (a
/// `WHY_` place). `writer`: `None` if the line names no copy for it.
/// `reader_written`: the ranges declared written
/// through the reader itself, by flights in the line and by the
/// submission. `others`: the ranges flights in the line declare through
/// copies that are neither the reader nor the writer.
///
/// The order of the looks is the order of what is told: where the reader
/// is decides first, since it is what the run is read for.
pub(crate) fn decide(
    c: &Crossing,
    reader: &Side,
    writer: Option<&Side>,
    reader_written: &[(usize, usize)],
    others: &[(usize, usize)],
) -> Result<(), usize> {
    if reader.in_place {
        return Err(WHY_PLACE);
    }
    if !reader.carded {
        return Err(WHY_READER_PC);
    }
    let Some(writer) = writer else {
        return Err(WHY_LANDING);
    };
    let inside = |s: &Side| s.start <= c.from && c.to <= s.end;
    if writer.in_place || c.from >= c.to || !inside(reader) || !inside(writer) {
        return Err(WHY_PLACE);
    }
    let meets = |ranges: &[(usize, usize)]| ranges.iter().any(|&(a, e)| a < c.to && c.from < e);
    if meets(reader_written) {
        return Err(WHY_READER_WRITTEN);
    }
    // The writer is the newest DECLARED over the part; under its range a
    // third copy's flight may have written bytes the writer's shaders did
    // not, and the writer's card side does not hold those.
    if meets(others) {
        return Err(WHY_SEVERAL);
    }
    Ok(())
}

/// Of the parts `left` for a mend at a look before the refreshes, the bytes
/// that cross no flight at the look after them (`now`), per reader, in
/// order and joined: their flights landed in between, so the refresh read
/// title memory before, during or after the landing wrote it, and is made
/// again.
pub(crate) fn landed_since(left: &[Crossing], now: &[Crossing]) -> Vec<Refreshed> {
    let mut out: Vec<Refreshed> = Vec::new();
    let mut readers: Vec<u64> = left.iter().map(|c| c.reader).collect();
    readers.sort_unstable();
    readers.dedup();
    for reader in readers {
        let mut still = Vec::new();
        crate::host::join_ranges(&mut still, now.iter().filter(|c| c.reader == reader).map(|c| (c.from, c.to)));
        let mut was = Vec::new();
        crate::host::join_ranges(&mut was, left.iter().filter(|c| c.reader == reader).map(|c| (c.from, c.to)));
        for (from, to) in was {
            let mut at = from;
            for &(a, e) in still.iter().filter(|s| s.0 < to && from < s.1) {
                if a > at {
                    out.push((reader, at, a));
                }
                at = at.max(e);
            }
            if at < to {
                out.push((reader, at, to));
            }
        }
    }
    out
}

/// A step of a submission, for [`own_order`]: the list it is recorded in
/// (its place among the submission's lists), whether it declares a shader
/// write (else it is a refresh), the copy, and the range.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Placed {
    pub(crate) list: usize,
    pub(crate) write: bool,
    pub(crate) id: u64,
    pub(crate) from: usize,
    pub(crate) to: usize,
}

/// Where a write of the submission's own shaders stands against a refresh
/// of the same bytes through another copy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Order {
    /// The write is recorded behind the refresh: the command that asked
    /// for the refresh runs ahead of the dispatch and reads rightly. (A
    /// later command of the same list reading the same range asks for no
    /// second refresh, so one behind the dispatch is not seen here.)
    Ahead,
    /// The write is in an earlier list of the submission: the reading
    /// list runs behind it, and a copy between the two lists would mend it.
    Between,
    /// The write is earlier in the same list: the reader is behind it, and
    /// only a copy inside the title's list would mend it.
    Inside,
}

/// The ordering decision inside a submission. `steps`: its refreshes and
/// declared shader writes in the order they run on the card (list by
/// list, each in recorded order). For each refresh, the parts whose
/// newest declared writer among the writes recorded AHEAD of it is
/// another copy ([`Order::Between`], or [`Order::Inside`] if a write of
/// that copy over the part is in the refresh's own list), and the parts
/// another copy writes only behind it ([`Order::Ahead`]: what is also
/// written ahead is told as that). With each, the list of the refresh.
pub(crate) fn own_order(steps: &[Placed]) -> Vec<(Crossing, Order, usize)> {
    let mut all = Vec::new();
    crate::host::join_ranges(&mut all, steps.iter().filter(|s| s.write).map(|s| (s.from, s.to)));
    let mut out = Vec::new();
    if all.is_empty() {
        return out;
    }
    let owner = |s: &Placed| (s.from, s.to, s.id);
    for (at, r) in steps.iter().enumerate() {
        if r.write || !crate::host::touches(&all, r.from, r.to) {
            continue;
        }
        let refreshed = [(r.id, r.from, r.to)];
        // Only the writes that meet the refresh say anything of it (a
        // submission declares thousands: each refresh against all of them
        // was the submitting thread's time).
        let meets = |s: &&Placed| s.write && s.from < r.to && r.from < s.to;
        let ahead: Vec<Owner> = steps[..at].iter().filter(meets).map(owner).collect();
        let stale = find(&refreshed, &ahead);
        for c in &stale {
            let same_list = steps[..at]
                .iter()
                .any(|s| s.write && s.id == c.writer && s.list == r.list && s.from < c.to && c.from < s.to);
            out.push((*c, if same_list { Order::Inside } else { Order::Between }, r.list));
        }
        let behind: Vec<Owner> = steps[at + 1..].iter().filter(meets).map(owner).collect();
        for c in find(&refreshed, &behind) {
            // Less what is stale already: each byte is told once.
            let mut left = vec![(c.from, c.to)];
            for s in stale.iter().filter(|s| s.from < c.to && c.from < s.to) {
                left = left
                    .into_iter()
                    .flat_map(|(a, e)| [(a, e.min(s.from)), (a.max(s.to), e)])
                    .filter(|p| p.0 < p.1)
                    .collect();
            }
            out.extend(left.into_iter().map(|(from, to)| (Crossing { from, to, ..c }, Order::Ahead, r.list)));
        }
    }
    out
}

/// Since the last line: submissions looked at behind flights' declared
/// writes; of them with a crossing; parts found, their bytes; parts
/// mended, bytes copied; parts refreshed again after their flight landed
/// meanwhile; waits for flights, their microseconds; of the parts mended,
/// those where title memory differs from what the writer last took of it,
/// and the bytes that differ; then the parts not
/// mended by reason (the `WHY_` places); then the submission's own
/// writes through another copy: parts and bytes [`Order::Ahead`],
/// [`Order::Between`], [`Order::Inside`], and of the second those mended
/// by a copy between the lists ([`own_on`]).
static COUNTS: [AtomicU64; N] = [const { AtomicU64::new(0) }; N];
const LOOKED: usize = 0;
const CROSSED: usize = 1;
const FOUND: usize = 2;
const FOUND_BYTES: usize = 3;
const MENDED: usize = 4;
const MENDED_BYTES: usize = 5;
const AGAIN: usize = 6;
const WAITS: usize = 7;
const WAIT_US: usize = 8;
const BEHIND: usize = 9;
const BEHIND_BYTES: usize = 10;
const NOT: usize = 11;
const OWN: usize = NOT + WHYS;
const OWN_MENDED: usize = OWN + 6;
const N: usize = OWN + 8;

fn add(place: usize, n: u64) {
    COUNTS[place].fetch_add(n, Relaxed);
}

/// A submission was looked at behind flights' declared writes; `found`
/// are its crossings at the first look (none for most).
pub(crate) fn looked(found: &[Crossing]) {
    add(LOOKED, 1);
    if !found.is_empty() {
        add(CROSSED, 1);
        add(FOUND, found.len() as u64);
        add(FOUND_BYTES, found.iter().map(|c| (c.to - c.from) as u64).sum());
    }
}

/// `parts` copies of `bytes` in all were recorded for a submission.
pub(crate) fn mended(parts: usize, bytes: u64) {
    add(MENDED, parts as u64);
    add(MENDED_BYTES, bytes);
}

/// `parts` were refreshed again from title memory: their flight landed
/// between the look and the mend.
pub(crate) fn again(parts: usize) {
    add(AGAIN, parts as u64);
}

/// A mended part's writer holds `bytes` of it (more than none) otherwise
/// than title memory does now (`Shadow::title_differs`): the title, or
/// another copy's landing, wrote them since the writer took them, or its
/// own flight's landing is under way. Where its shaders did not write, the
/// reader gets the older byte until its next refresh. Counted only (in
/// the first MiB of a part): what tells whether the mend needs the
/// shaders' exact ranges.
pub(crate) fn behind(bytes: usize) {
    add(BEHIND, 1);
    add(BEHIND_BYTES, bytes as u64);
}

/// Flights were waited for, `us` microseconds, for parts not mended:
/// their reasons (`WHY_` places), one a part.
pub(crate) fn waited(whys: impl Iterator<Item = usize>, us: u64) {
    add(WAITS, 1);
    add(WAIT_US, us);
    for why in whys {
        add(NOT + why.min(WHYS - 1), 1);
    }
}

/// What a submission's own shaders write through another copy
/// ([`own_order`]'s answer for it).
pub(crate) fn own(found: &[(Crossing, Order, usize)]) {
    for (c, order, _) in found {
        let at = OWN + 2 * match order {
            Order::Ahead => 0,
            Order::Between => 1,
            Order::Inside => 2,
        };
        add(at, 1);
        add(at + 1, (c.to - c.from) as u64);
    }
}

/// `parts` copies of `bytes` in all were recorded between a submission's
/// lists ([`own_on`]).
pub(crate) fn own_mended(parts: usize, bytes: u64) {
    add(OWN_MENDED, parts as u64);
    add(OWN_MENDED + 1, bytes);
}

/// The line's text, per frame over `frames`. Pure, for testing.
fn text(c: &[u64; N], frames: f64) -> String {
    let f = |i: usize| c[i] as f64 / frames;
    let kb = |i: usize| f(i) / 1024.0;
    format!(
        "refreshes that cross a flight's writes through another copy, mended on the card (VICTORY_CROSS_COPY), per frame: \
         {:.2} parts found ({:.1} KB) in {:.2} submissions of {:.1} looked at behind flights; {:.2} parts mended ({:.1} KB \
         copied on the card), of them {:.2} from a writer that differs from title memory now ({:.1} KB differ: older in the \
         reader where its shaders did not write), {:.2} refreshed again after their flight landed; {:.2} waits for flights \
         where a mend was not possible ({:.2} ms), parts by reason: {:.2} the reader is in the PC's memory, {:.2} shaders \
         write the part through the reader too, {:.2} a copy in place or not holding the part, {:.2} no copy named for the \
         writer, {:.2} the writer's merge said to settle (=merge), {:.2} flights declare it through a third copy too; \
         the submission's own shaders through another copy: {:.2} parts ({:.1} KB) \
         written behind the refresh, {:.2} ({:.1} KB) written in an earlier list, of them {:.2} ({:.1} KB) mended by a \
         copy between the lists (VICTORY_CROSS_COPY_OWN=1), {:.2} ({:.1} KB) written earlier in the same list (not \
         mended)",
        f(FOUND),
        kb(FOUND_BYTES),
        f(CROSSED),
        f(LOOKED),
        f(MENDED),
        kb(MENDED_BYTES),
        f(BEHIND),
        kb(BEHIND_BYTES),
        f(AGAIN),
        f(WAITS),
        f(WAIT_US) / 1000.0,
        f(NOT + WHY_READER_PC),
        f(NOT + WHY_READER_WRITTEN),
        f(NOT + WHY_PLACE),
        f(NOT + WHY_LANDING),
        f(NOT + WHY_MERGE),
        f(NOT + WHY_SEVERAL),
        f(OWN),
        kb(OWN + 1),
        f(OWN + 2),
        kb(OWN + 3),
        f(OWN_MENDED),
        kb(OWN_MENDED + 1),
        f(OWN + 4),
        kb(OWN + 5),
    )
}

/// The line every five seconds, per frame over `frames`, the counts
/// taken; `None` with the switch off.
pub(crate) fn line(frames: f64) -> Option<String> {
    if !on() {
        return None;
    }
    let c: [u64; N] = std::array::from_fn(|i| COUNTS[i].swap(0, Relaxed));
    Some(text(&c, frames.max(1.0)))
}

#[cfg(test)]
mod tests {
    use super::*;

    const BIG: u64 = 1;
    const A: u64 = 2;
    const B: u64 = 3;

    fn part(reader: u64, writer: u64, from: usize, to: usize) -> Crossing {
        Crossing { reader, writer, from, to }
    }

    /// A big copy refreshed whole but for its first 4 KiB, two small ones
    /// inside it that flights write.
    #[test]
    fn the_last_declared_writer_of_each_byte_is_the_one_told() {
        let refreshed = [(BIG, 0x10_1000, 0x11_0000)];
        // b's flight is the later one: the bytes both declare are b's.
        let out = find(&refreshed, &[(0x10_1000, 0x10_1100, A), (0x10_1080, 0x10_1180, B)]);
        assert_eq!(out, vec![part(BIG, A, 0x10_1000, 0x10_1080), part(BIG, B, 0x10_1080, 0x10_1180)]);
        // a's is: they are a's.
        let out = find(&refreshed, &[(0x10_1080, 0x10_1180, B), (0x10_1000, 0x10_1100, A)]);
        assert_eq!(out, vec![part(BIG, A, 0x10_1000, 0x10_1100), part(BIG, B, 0x10_1100, 0x10_1180)]);
        // A later flight writes the big copy itself there: its card side
        // holds the newest bytes, and nothing of that part crosses.
        let out = find(&refreshed, &[(0x10_1000, 0x10_1100, A), (0x10_1000, 0x10_1040, BIG)]);
        assert_eq!(out, vec![part(BIG, A, 0x10_1040, 0x10_1100)]);
        // An older write of the big copy's under a newer one of a's: a's.
        let out = find(&refreshed, &[(0x10_1000, 0x10_1040, BIG), (0x10_1000, 0x10_1100, A)]);
        assert_eq!(out, vec![part(BIG, A, 0x10_1000, 0x10_1100)]);
        // What is declared outside the refresh is not told.
        let out = find(&refreshed, &[(0x10_0f00, 0x10_1040, A)]);
        assert_eq!(out, vec![part(BIG, A, 0x10_1000, 0x10_1040)]);
        // Two declarations of one copy that meet are one part.
        let out = find(&refreshed, &[(0x10_2000, 0x10_2100, A), (0x10_2100, 0x10_2200, A)]);
        assert_eq!(out, vec![part(BIG, A, 0x10_2000, 0x10_2200)]);
    }

    #[test]
    fn a_copys_own_flights_and_what_nothing_declares_do_not_cross() {
        // Only the refreshed copy's own flights declare the bytes.
        assert_eq!(find(&[(BIG, 100, 200)], &[(100, 200, BIG), (150, 180, BIG)]), vec![]);
        // Declared beside the refresh; half open: touching is not meeting.
        assert_eq!(find(&[(BIG, 100, 200)], &[(200, 300, A), (0, 100, A)]), vec![]);
        // Nothing declared, nothing refreshed, ranges of no bytes.
        assert_eq!(find(&[(BIG, 100, 200)], &[]), vec![]);
        assert_eq!(find(&[], &[(100, 200, A)]), vec![]);
        assert_eq!(find(&[(BIG, 150, 150)], &[(100, 200, A)]), vec![]);
        assert_eq!(find(&[(BIG, 100, 200)], &[(150, 150, A)]), vec![]);
        // The writer's own refresh of its range is none; the big copy's is.
        let out = find(&[(A, 120, 140), (BIG, 100, 200)], &[(120, 140, A)]);
        assert_eq!(out, vec![part(BIG, A, 120, 140)]);
    }

    /// Against the plain reading, byte by byte: a byte crosses if the last
    /// declaration over it is another copy's.
    #[test]
    fn the_walk_agrees_with_a_look_at_every_byte() {
        let mut seed = 0x2545_f491_4f6c_dd1du64;
        let mut next = |n: usize| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed % n as u64) as usize
        };
        for _ in 0..2000 {
            let writes: Vec<Owner> = (0..next(7))
                .map(|_| {
                    let a = next(60);
                    (a, a + next(20), 1 + next(4) as u64)
                })
                .collect();
            let refreshed: Vec<Refreshed> = (0..next(5))
                .map(|_| {
                    let a = next(60);
                    (1 + next(4) as u64, a, a + next(30))
                })
                .collect();
            let found = find(&refreshed, &writes);
            // No two parts of a reader share a byte, and none is empty.
            for (i, c) in found.iter().enumerate() {
                assert!(c.from < c.to && c.reader != c.writer, "{c:?}");
                for d in &found[i + 1..] {
                    assert!(c.reader != d.reader || c.to <= d.from || d.to <= c.from, "{c:?} {d:?}");
                }
            }
            for reader in 1..=4u64 {
                for at in 0..100usize {
                    let read = refreshed.iter().any(|r| r.0 == reader && r.1 <= at && at < r.2);
                    let last = writes.iter().rev().find(|w| w.0 <= at && at < w.1).map(|w| w.2);
                    let want = if read { last.filter(|&w| w != reader) } else { None };
                    let got = found.iter().find(|c| c.reader == reader && c.from <= at && at < c.to).map(|c| c.writer);
                    assert_eq!(got, want, "byte {at} of reader {reader}: {refreshed:?} {writes:?}");
                }
            }
        }
    }

    /// What of a part is still a flight's (`Shadow::pending_within`): all
    /// of it is mended whole, what is left of it is mended and the part
    /// refreshed again, none of it is refreshed again alone.
    #[test]
    fn the_bytes_of_a_part_that_ranges_hold_are_told_in_order_and_joined() {
        let whole = vec![(100, 200)];
        assert_eq!(within(&[(100, 200)], 100, 200), whole);
        assert_eq!(within(&[(0, 150), (150, 300)], 100, 200), whole, "two that touch");
        assert_eq!(within(&[(150, 300), (0, 160), (40, 60)], 100, 200), whole, "in any order, overlapping");
        assert_eq!(within(&[(0, 150), (151, 300)], 100, 200), vec![(100, 150), (151, 200)], "a byte between them");
        assert_eq!(within(&[(101, 300)], 100, 200), vec![(101, 200)], "the first byte");
        assert_eq!(within(&[(0, 199)], 100, 200), vec![(100, 199)], "the last byte");
        assert_eq!(within(&[], 100, 200), vec![]);
        assert_eq!(within(&[(0, 100), (200, 300)], 100, 200), vec![], "beside it: half open");
        assert_eq!(within(&[(0, 300)], 150, 150), vec![], "no bytes");
    }

    const CARD: Side = Side { start: 0x1000, end: 0x9000, carded: true, in_place: false };
    const PC: Side = Side { carded: false, ..CARD };

    /// The newest writer is chosen by the finder; what is done with the
    /// part is decided here, by what the two copies are.
    #[test]
    fn a_part_is_mended_only_into_a_reader_on_the_card_that_no_shader_writes_there() {
        let c = part(BIG, A, 0x2000, 0x2100);
        // On the card from a writer on the card, and from one in the PC's
        // memory (the copy runs in the queue's order either way).
        assert_eq!(decide(&c, &CARD, Some(&CARD), &[], &[]), Ok(()));
        assert_eq!(decide(&c, &CARD, Some(&PC), &[], &[]), Ok(()));
        // A reader in the PC's memory is refreshed at once, not in the
        // queue's order: waited for, whatever the writer is.
        assert_eq!(decide(&c, &PC, Some(&CARD), &[], &[]), Err(WHY_READER_PC));
        assert_eq!(decide(&c, &PC, None, &[(0x2000, 0x2100)], &[]), Err(WHY_READER_PC));
        // Shaders write the part through the reader too: one byte is enough,
        // a range beside it is not (half open).
        assert_eq!(decide(&c, &CARD, Some(&CARD), &[(0x20ff, 0x3000)], &[]), Err(WHY_READER_WRITTEN));
        assert_eq!(decide(&c, &CARD, Some(&CARD), &[(0x1000, 0x2000), (0x2100, 0x3000)], &[]), Ok(()));
        // The line names no copy for the writer: none to take the bytes from.
        assert_eq!(decide(&c, &CARD, None, &[], &[]), Err(WHY_LANDING));
        // Title memory in place on either side, a part outside a copy, no bytes.
        let placed = Side { in_place: true, ..CARD };
        assert_eq!(decide(&c, &placed, Some(&CARD), &[], &[]), Err(WHY_PLACE));
        assert_eq!(decide(&c, &CARD, Some(&placed), &[], &[]), Err(WHY_PLACE));
        let small = Side { start: 0x2000, end: 0x20f0, ..CARD };
        assert_eq!(decide(&c, &CARD, Some(&small), &[], &[]), Err(WHY_PLACE));
        assert_eq!(decide(&c, &small, Some(&CARD), &[], &[]), Err(WHY_PLACE));
        assert_eq!(decide(&part(BIG, A, 0x2000, 0x2000), &CARD, Some(&CARD), &[], &[]), Err(WHY_PLACE));
        // Flights declare the part through a third copy too: one byte is
        // enough, a range beside it is not; the reader's own writes are
        // told first.
        assert_eq!(decide(&c, &CARD, Some(&CARD), &[], &[(0x20ff, 0x3000)]), Err(WHY_SEVERAL));
        assert_eq!(decide(&c, &CARD, Some(&CARD), &[], &[(0x1000, 0x2000), (0x2100, 0x3000)]), Ok(()));
        assert_eq!(decide(&c, &CARD, Some(&CARD), &[(0x2000, 0x2001)], &[(0x2000, 0x2100)]), Err(WHY_READER_WRITTEN));
    }

    /// The finder and the decision together, as the host uses them: the
    /// line's owners in the flights' order, a reader on the card.
    #[test]
    fn the_newest_writer_is_the_source_and_the_readers_own_newer_flight_is_none() {
        let refreshed = [(BIG, 0x2000, 0x3000)];
        let written = |owners: &[Owner]| -> Vec<(usize, usize)> {
            owners.iter().filter(|o| o.2 == BIG).map(|o| (o.0, o.1)).collect()
        };
        let others = |owners: &[Owner], c: &Crossing| -> Vec<(usize, usize)> {
            owners.iter().filter(|o| o.2 != c.reader && o.2 != c.writer).map(|o| (o.0, o.1)).collect()
        };
        let decided = |owners: &[Owner], c: &Crossing| decide(c, &CARD, Some(&PC), &written(owners), &others(owners, c));
        // a's flight, then b's beside it: each part from its writer.
        let owners = [(0x2000, 0x2080, A), (0x2080, 0x2180, B)];
        let found = find(&refreshed, &owners);
        assert_eq!(found, vec![part(BIG, A, 0x2000, 0x2080), part(BIG, B, 0x2080, 0x2180)]);
        assert!(found.iter().all(|c| decided(&owners, c).is_ok()));
        // b's over half of a's: the newest declared is told for each byte,
        // but where both declare, b's card side has nothing of what a's
        // shaders wrote and b's did not: only a's own half is mended.
        let owners = [(0x2000, 0x2100, A), (0x2080, 0x2180, B)];
        let found = find(&refreshed, &owners);
        assert_eq!(found, vec![part(BIG, A, 0x2000, 0x2080), part(BIG, B, 0x2080, 0x2180)]);
        assert_eq!(decided(&owners, &found[0]), Ok(()));
        assert_eq!(decided(&owners, &found[1]), Err(WHY_SEVERAL));
        // The reader's own flight is the newest over the first half of
        // a's: its card side holds the newest bytes there, nothing is
        // copied over them; what is left of a's is not mended either,
        // only if the reader's declaration meets it.
        let owners = [(0x2000, 0x2100, A), (0x2000, 0x2080, BIG)];
        let found = find(&refreshed, &owners);
        assert_eq!(found, vec![part(BIG, A, 0x2080, 0x2100)]);
        assert_eq!(decided(&owners, &found[0]), Ok(()));
        // The reader's OLDER flight under a's newer one: a crossing, and
        // not mended (the reader's landing would take a's bytes for its
        // own shaders').
        let owners = [(0x2000, 0x2080, BIG), (0x2000, 0x2100, A)];
        let found = find(&refreshed, &owners);
        assert_eq!(found, vec![part(BIG, A, 0x2000, 0x2100)]);
        assert_eq!(decided(&owners, &found[0]), Err(WHY_READER_WRITTEN));
    }

    /// The parts left for a mend before the refreshes, against the look
    /// after them: what no longer crosses was refreshed while its flight
    /// landed, and is refreshed again.
    #[test]
    fn what_was_left_for_a_mend_and_crosses_no_more_is_told_for_a_second_refresh() {
        let left = [part(BIG, A, 100, 200), part(BIG, B, 200, 260), part(A, B, 500, 600)];
        // Nothing crosses any more (the line is empty, or holds none of it).
        assert_eq!(landed_since(&left, &[]), vec![(BIG, 100, 260), (A, 500, 600)]);
        // All of it still crosses: nothing.
        assert_eq!(landed_since(&left, &left), vec![]);
        // a's flight landed, b's is in the air; the other reader's too.
        let now = [part(BIG, B, 200, 260), part(A, B, 500, 600)];
        assert_eq!(landed_since(&left, &now), vec![(BIG, 100, 200)]);
        // A part still crossing in its middle: the two ends; half open.
        assert_eq!(landed_since(&left, &[part(BIG, A, 120, 180)]), vec![(BIG, 100, 120), (BIG, 180, 260), (A, 500, 600)]);
        assert_eq!(landed_since(&left, &[part(BIG, A, 100, 101), part(BIG, B, 259, 260)]), vec![(BIG, 101, 259), (A, 500, 600)]);
        // Another reader's crossing over the same bytes says nothing of this one.
        assert_eq!(landed_since(&[part(BIG, A, 100, 200)], &[part(B, A, 100, 200)]), vec![(BIG, 100, 200)]);
        // Nothing was left: nothing, whatever crosses now.
        assert_eq!(landed_since(&[], &left), vec![]);
    }

    fn refresh(list: usize, id: u64, from: usize, to: usize) -> Placed {
        Placed { list, write: false, id, from, to }
    }

    fn write(list: usize, id: u64, from: usize, to: usize) -> Placed {
        Placed { list, write: true, id, from, to }
    }

    #[test]
    fn a_write_stands_ahead_of_between_or_inside_the_list_of_the_refresh() {
        // List 0 dispatches through a; list 1 refreshes the big copy over it.
        let out = own_order(&[write(0, A, 100, 200), refresh(1, BIG, 0, 1000)]);
        assert_eq!(out, vec![(part(BIG, A, 100, 200), Order::Between, 1)]);
        // The same in one list, the dispatch first: inside.
        let out = own_order(&[write(0, A, 100, 200), refresh(0, BIG, 0, 1000)]);
        assert_eq!(out, vec![(part(BIG, A, 100, 200), Order::Inside, 0)]);
        // The refresh first: its command runs ahead of the dispatch.
        let out = own_order(&[refresh(0, BIG, 0, 1000), write(0, A, 100, 200)]);
        assert_eq!(out, vec![(part(BIG, A, 100, 200), Order::Ahead, 0)]);
        let out = own_order(&[refresh(0, BIG, 0, 1000), write(1, A, 100, 200)]);
        assert_eq!(out, vec![(part(BIG, A, 100, 200), Order::Ahead, 0)]);
        // An earlier list's write and one of the same list over part of
        // it: inside (the reader may be behind the nearer one).
        let out = own_order(&[write(0, A, 100, 200), write(1, A, 150, 160), refresh(1, BIG, 0, 1000)]);
        assert_eq!(out, vec![(part(BIG, A, 100, 200), Order::Inside, 1)]);
        // Each list's refresh is placed by itself: list 1 reads behind
        // list 0's write and ahead of list 2's; list 3 behind both.
        let steps = [
            write(0, A, 100, 200),
            refresh(1, BIG, 0, 1000),
            write(2, B, 150, 300),
            refresh(3, BIG, 0, 1000),
        ];
        let out = own_order(&steps);
        assert_eq!(
            out,
            vec![
                (part(BIG, A, 100, 200), Order::Between, 1),
                (part(BIG, B, 200, 300), Order::Ahead, 1),
                (part(BIG, A, 100, 150), Order::Between, 3),
                (part(BIG, B, 150, 300), Order::Between, 3),
            ]
        );
    }

    #[test]
    fn the_copys_own_writes_and_writes_beside_the_refresh_have_no_order() {
        // Written through the refreshed copy itself, ahead or behind.
        assert_eq!(own_order(&[write(0, BIG, 100, 200), refresh(1, BIG, 0, 1000), write(2, BIG, 0, 50)]), vec![]);
        // The copy's own newer write over another's: its card side holds it.
        assert_eq!(own_order(&[write(0, A, 100, 200), write(0, BIG, 100, 200), refresh(1, BIG, 0, 1000)]), vec![]);
        // Beside the refresh, no writes, no refreshes.
        assert_eq!(own_order(&[write(0, A, 1000, 2000), refresh(1, BIG, 0, 1000)]), vec![]);
        assert_eq!(own_order(&[refresh(0, BIG, 0, 1000), refresh(1, A, 0, 1000)]), vec![]);
        assert_eq!(own_order(&[write(0, A, 0, 1000)]), vec![]);
        assert_eq!(own_order(&[]), vec![]);
    }

    /// Against the plain reading of the ordering decision, byte by byte.
    #[test]
    fn the_ordering_agrees_with_a_look_at_every_byte() {
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = |n: usize| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed % n as u64) as usize
        };
        for _ in 0..1500 {
            let mut list = 0;
            let steps: Vec<Placed> = (0..next(8))
                .map(|_| {
                    list += next(2);
                    let a = next(40);
                    Placed { list, write: next(2) == 0, id: 1 + next(3) as u64, from: a, to: a + next(20) }
                })
                .collect();
            let found = own_order(&steps);
            for (at, r) in steps.iter().enumerate().filter(|(_, s)| !s.write) {
                for byte in 0..64usize {
                    let over = |s: &&Placed| s.write && s.from <= byte && byte < s.to;
                    let read = r.from <= byte && byte < r.to;
                    let newest = steps[..at].iter().rev().find(over).filter(|w| w.id != r.id);
                    let later = steps[at + 1..].iter().rev().find(over).filter(|w| w.id != r.id);
                    let got: Vec<&(Crossing, Order, usize)> = found
                        .iter()
                        .filter(|(c, _, l)| c.reader == r.id && *l == r.list && c.from <= byte && byte < c.to)
                        .collect();
                    // Several refreshes of one copy in one list tell the
                    // byte once each: every answer must be one a refresh of
                    // that copy and list over the byte would give.
                    if !read {
                        continue;
                    }
                    match (newest, later) {
                        (Some(w), _) => assert!(
                            got.iter().any(|(c, order, _)| c.writer == w.id && *order != Order::Ahead),
                            "byte {byte} of step {at}: {steps:?} {found:?}"
                        ),
                        (None, Some(w)) => assert!(
                            got.iter().any(|(c, order, _)| c.writer == w.id && *order == Order::Ahead),
                            "byte {byte} of step {at}: {steps:?} {found:?}"
                        ),
                        (None, None) => {}
                    }
                }
            }
            // Inside only with a write of that copy in the refresh's list.
            for (c, order, l) in &found {
                let same = steps.iter().any(|s| s.write && s.id == c.writer && s.list == *l && s.from < c.to && c.from < s.to);
                assert!(*order != Order::Inside || same, "{c:?} {steps:?}");
                assert!(c.from < c.to && c.reader != c.writer, "{c:?}");
            }
        }
    }

    #[test]
    fn the_line_tells_what_was_found_mended_and_waited_for() {
        let mut c = [0u64; N];
        // 60 frames: 90 parts found in 60 of 1,800 submissions.
        (c[LOOKED], c[CROSSED], c[FOUND], c[FOUND_BYTES]) = (1800, 60, 90, 90 * 2048);
        (c[MENDED], c[MENDED_BYTES], c[AGAIN]) = (60, 60 * 2048, 6);
        (c[BEHIND], c[BEHIND_BYTES]) = (3, 3 * 512);
        c[NOT + WHY_SEVERAL] = 24;
        (c[WAITS], c[WAIT_US]) = (12, 12 * 1500);
        c[NOT + WHY_READER_PC] = 18;
        c[NOT + WHY_MERGE] = 6;
        (c[OWN + 2], c[OWN + 3]) = (120, 120 * 1024);
        (c[OWN + 4], c[OWN + 5]) = (30, 30 * 4096);
        (c[OWN_MENDED], c[OWN_MENDED + 1]) = (90, 90 * 1024);
        let line = text(&c, 60.0);
        assert!(line.contains("per frame: 1.50 parts found (3.0 KB) in 1.00 submissions of 30.0 looked at behind flights"), "{line}");
        assert!(line.contains("1.00 parts mended (2.0 KB copied on the card), of them 0.05 from a writer that differs"), "{line}");
        assert!(line.contains("(0.0 KB differ: older in the reader where its shaders did not write), 0.10 refreshed again"), "{line}");
        assert!(line.contains("0.20 waits for flights where a mend was not possible (0.30 ms)"), "{line}");
        assert!(line.contains("0.30 the reader is in the PC's memory, 0.00 shaders write the part"), "{line}");
        assert!(line.contains("0.10 the writer's merge said to settle (=merge), 0.40 flights declare it through a third copy too;"), "{line}");
        assert!(line.contains("0.00 parts (0.0 KB) written behind the refresh, 2.00 (2.0 KB) written in an earlier list"), "{line}");
        assert!(line.contains("of them 1.50 (1.5 KB) mended by a copy between the lists (VICTORY_CROSS_COPY_OWN=1)"), "{line}");
        assert!(line.contains("0.50 (2.0 KB) written earlier in the same list (not mended)"), "{line}");
    }

    /// The counts, through the calls the host makes (the statics are this
    /// test's alone: no other test calls them).
    #[test]
    fn a_submissions_parts_are_counted_once_each() {
        looked(&[]);
        looked(&[part(BIG, A, 0, 100), part(BIG, B, 200, 250)]);
        mended(1, 100);
        again(1);
        waited([WHY_READER_PC, WHY_MERGE, WHY_SEVERAL, 99].into_iter(), 700);
        behind(48);
        own(&[(part(BIG, A, 0, 10), Order::Inside, 0), (part(BIG, A, 20, 40), Order::Ahead, 0)]);
        own_mended(2, 64);
        let c: [u64; N] = std::array::from_fn(|i| COUNTS[i].load(Relaxed));
        assert_eq!(c[..NOT], [2, 1, 2, 150, 1, 100, 1, 1, 700, 1, 48]);
        // A reason out of range counts as the last.
        assert_eq!(c[NOT..OWN], [1, 0, 0, 0, 1, 2]);
        assert_eq!(c[OWN..], [1, 20, 0, 0, 1, 10, 2, 64]);
    }
}
