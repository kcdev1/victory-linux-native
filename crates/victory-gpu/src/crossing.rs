//! Diagnostics, COUNTING ONLY: refreshes of a host copy over title memory
//! that a flight in the air may write through ANOTHER copy of the same
//! memory ("crossing refreshes"), on a 5 s line ([`line`]). Nothing here
//! waits, copies or mends; release builds do not hold the module.
//!
//! The case, in this tree's terms. The same title bytes can lie under two
//! shadows at once (`crate::shadow`): the title makes a large buffer and,
//! within its addresses, a smaller one its compute shaders fill, and the
//! host keeps a buffer on the card for each. On the console there is one
//! memory, so a dispatch's output is at once what a draw from the large
//! buffer reads. Here a dispatch writes the smaller shadow's card buffer
//! only, and title memory gets those bytes when its submission lands (the
//! copy-back of a flight, `crate::host`'s line). Until then title memory
//! is a submission behind there, and a submission prepared in that window
//! uploads the larger shadow from it: its draws would use the geometry or
//! instance data of before the dispatch, for one frame, wherever
//! something moves. The larger shadow catches up at its first refresh
//! after the landing.
//!
//! What waits today does not cover it: `Shadow::stale_under_writes` looks
//! at the refreshed copy's own pending writes, `blocked_reads` at title
//! buffer copies, fills, textures and card copy destinations. Whether
//! such refreshes happen in our scenes at all (the stretched meshes of the
//! diner) is what this counts, before any mend is built.
//!
//! Counted for each submission where the mend would stand: after its
//! first waits, before its refreshes run ([`submitted`], from
//! `Host::submit`). Of every range it refreshes, the bytes whose LAST
//! declared writer among the flights in the line is another copy than the
//! one refreshed ([`find`]): a range the refreshed copy's own newer flight
//! declared over another's is no crossing (its card side holds the newest
//! bytes). Flights may land between the count and the refresh, so the
//! count is what a mend prepared here would copy, not less.
//!
//! Beside it, apart: refreshes of what the SAME submission's shaders write
//! through another copy. Every refresh of a submission runs before any of
//! its lists, so a draw recorded behind such a dispatch reads the bytes of
//! before it; one recorded ahead of it reads rightly, and which is not
//! known here: an upper bound, and nothing a mend against flights touches.
//!
//! The mechanism and its diagnosis are mandy's (leonida-gpu
//! `host/cross.rs`, 4c51c01bf and 5474e5aab; the counting ahead of a cure
//! `host/upcheck.rs`), understood and written afresh for our line.

use std::collections::BTreeMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

// The finder is `crate::cross_copy`'s, which mends what this counts
// (`VICTORY_CROSS_COPY=1`): one finder for the count and the mend.
pub(crate) use crate::cross_copy::{Crossing, Refreshed, find};
use crate::shadow::Owner;

/// What a copy is, for the line: the title memory it is of (start, bytes),
/// whether it is in the card's memory, whether it is a window.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Noted {
    pub(crate) start: u64,
    pub(crate) len: u64,
    pub(crate) carded: bool,
    pub(crate) window: bool,
}

/// How many of `refreshed` (each once) meet one of `crossings`.
fn crossed(refreshed: &[Refreshed], crossings: &[Crossing]) -> u64 {
    if crossings.is_empty() {
        return 0;
    }
    refreshed.iter().filter(|r| crossings.iter().any(|c| c.reader == r.0 && c.from < r.2 && r.1 < c.to)).count() as u64
}

/// Since the last line: submissions looked at, of them prepared with
/// flights' declared writes in the line, of them with a crossing; the
/// refreshes that cross, the parts (what a mend would copy), their bytes;
/// and the same four for what the submission's own shaders write.
static COUNTS: [AtomicU64; 10] = [const { AtomicU64::new(0) }; 10];
const LOOKED: usize = 0;
const BEHIND: usize = 1;
const SUBMISSIONS: usize = 2;
const REFRESHES: usize = 3;
const PARTS: usize = 4;
const BYTES: usize = 5;
/// From here the four of the submission's own writes.
const OWN: usize = 6;

/// The most distinct parts kept for a line; the rest are counted.
const KEPT_MOST: usize = 4096;

/// Since the last line: the distinct parts and how often each came, across
/// flights and (apart) inside a submission; what their copies are; and
/// the parts that were not kept ([`KEPT_MOST`]).
#[derive(Default)]
struct Kept {
    parts: [BTreeMap<Crossing, u64>; 2],
    copies: BTreeMap<u64, Noted>,
    dropped: u64,
}

static KEPT: Mutex<Kept> =
    Mutex::new(Kept { parts: [BTreeMap::new(), BTreeMap::new()], copies: BTreeMap::new(), dropped: 0 });

/// Counts `crossings` (of a submission's deduplicated `refreshed`) at
/// `base` ([`SUBMISSIONS`] or [`OWN`]) and keeps them as `kind` (0 across
/// flights, 1 inside the submission).
fn tally(base: usize, kind: usize, refreshed: &[Refreshed], crossings: &[Crossing], noted: &dyn Fn(u64) -> Option<Noted>) {
    if crossings.is_empty() {
        return;
    }
    COUNTS[base].fetch_add(1, Relaxed);
    COUNTS[base + 1].fetch_add(crossed(refreshed, crossings), Relaxed);
    COUNTS[base + 2].fetch_add(crossings.len() as u64, Relaxed);
    COUNTS[base + 3].fetch_add(crossings.iter().map(|c| (c.to - c.from) as u64).sum(), Relaxed);
    let mut kept = KEPT.lock().unwrap_or_else(|e| e.into_inner());
    let Kept { parts, copies, dropped } = &mut *kept;
    for c in crossings {
        if let Some(times) = parts[kind].get_mut(c) {
            *times += 1;
            continue;
        }
        if parts[kind].len() >= KEPT_MOST {
            *dropped += 1;
            continue;
        }
        parts[kind].insert(*c, 1);
        for id in [c.reader, c.writer] {
            if let Some(what) = noted(id) {
                copies.insert(id, what);
            }
        }
    }
}

/// A submission was looked at with nothing declared in the line and no
/// shader of its own writing title memory: nothing can cross, and the
/// caller built nothing for it (most submissions; the count is what
/// [`found`] and [`submitted`] make of such a one).
pub(crate) fn looked() {
    COUNTS[LOOKED].fetch_add(1, Relaxed);
}

/// A submission is about to run its refreshes: `refreshed` are all of
/// them, `flights` the declared writes of the flights in the line that
/// touch them, an older flight's first (`None` with nothing declared in
/// the line: nothing can cross), `own` the ranges the submission's own
/// shaders write, in recorded order. The crossings across flights, and
/// those inside the submission. Counts nothing ([`submitted`] does, once
/// the caller knows which copies to tell of: most submissions have none).
pub(crate) fn found(refreshed: &mut Vec<Refreshed>, flights: Option<&[Owner]>, own: &[Owner]) -> [Vec<Crossing>; 2] {
    // A range asked by several lists is refreshed once.
    refreshed.sort_unstable();
    refreshed.dedup();
    [flights.map_or_else(Vec::new, |flights| find(refreshed, flights)), find(refreshed, own)]
}

/// Counts a submission whose crossings are `crossings` ([`found`], of the
/// same `refreshed`); `behind`: flights' declared writes were in the line.
/// `noted` says what a copy is, for the line: asked only for the copies
/// of a crossing not kept yet.
pub(crate) fn submitted(refreshed: &[Refreshed], behind: bool, crossings: &[Vec<Crossing>; 2], noted: &dyn Fn(u64) -> Option<Noted>) {
    COUNTS[LOOKED].fetch_add(1, Relaxed);
    if behind {
        COUNTS[BEHIND].fetch_add(1, Relaxed);
        tally(SUBMISSIONS, 0, refreshed, &crossings[0], noted);
    }
    tally(OWN, 1, refreshed, &crossings[1], noted);
}

/// What a copy is, in words.
fn copy_text(id: u64, copies: &BTreeMap<u64, Noted>) -> String {
    match copies.get(&id) {
        Some(n) => format!(
            "copy {id} ({:#x}, {} KiB, {}{})",
            n.start,
            n.len.div_ceil(1024),
            if n.carded { "in the card's memory" } else { "in the PC's memory" },
            if n.window { ", a window" } else { "" }
        ),
        None => format!("copy {id} (no longer in the line)"),
    }
}

/// The `most` largest of `parts` (by bytes, then by how often they came),
/// in words; `None` if there are none.
fn largest(parts: &BTreeMap<Crossing, u64>, copies: &BTreeMap<u64, Noted>, most: usize) -> Option<String> {
    let mut by_size: Vec<(&Crossing, &u64)> = parts.iter().collect();
    by_size.sort_by_key(|(c, times)| std::cmp::Reverse((c.to - c.from, **times)));
    let told: Vec<String> = by_size
        .iter()
        .take(most)
        .map(|(c, times)| {
            format!(
                "{} bytes at {:#x}, refreshed in {}, written through {}, {} times",
                c.to - c.from,
                c.from,
                copy_text(c.reader, copies),
                copy_text(c.writer, copies),
                times
            )
        })
        .collect();
    (!told.is_empty()).then(|| told.join("; "))
}

/// The line's text, per frame over `frames`. Pure, for testing.
fn text(c: &[u64; 10], frames: f64, kept: &Kept) -> String {
    let f = |i: usize| c[i] as f64 / frames;
    let mut out = format!(
        "refreshes that cross a flight's writes through another copy of the same title memory (counted only, nothing is mended; \
         diagnostics), per frame: {:.2} refreshes ({:.2} parts a mend would copy, {:.1} KB) in {:.2} submissions, of {:.1} \
         prepared with flights' declared writes in the line and {:.1} in all; refreshes of what the submission's own shaders \
         write through another copy (an upper bound: the order inside a submission is not known here): {:.2} ({:.2} parts, \
         {:.1} KB) in {:.2} submissions",
        f(REFRESHES),
        f(PARTS),
        f(BYTES) / 1024.0,
        f(SUBMISSIONS),
        f(BEHIND),
        f(LOOKED),
        f(OWN + 1),
        f(OWN + 2),
        f(OWN + 3) / 1024.0,
        f(OWN)
    );
    match largest(&kept.parts[0], &kept.copies, 3) {
        Some(told) => out.push_str(&format!(
            "; the largest across flights since the last line ({} distinct parts): {told}",
            kept.parts[0].len()
        )),
        None => out.push_str("; none across flights since the last line"),
    }
    if let Some(told) = largest(&kept.parts[1], &kept.copies, 1) {
        out.push_str(&format!("; the largest inside a submission ({} distinct parts): {told}", kept.parts[1].len()));
    }
    if kept.dropped > 0 {
        out.push_str(&format!("; {} parts past the {KEPT_MOST} kept are not among them", kept.dropped));
    }
    out
}

/// The line every five seconds, per frame over `frames`, the counts and
/// the kept parts taken; `None` if no submission was looked at since the
/// last one.
pub(crate) fn line(frames: f64) -> Option<String> {
    let c: [u64; 10] = std::array::from_fn(|i| COUNTS[i].swap(0, Relaxed));
    let kept = std::mem::take(&mut *KEPT.lock().unwrap_or_else(|e| e.into_inner()));
    (c[LOOKED] > 0).then(|| text(&c, frames.max(1.0), &kept))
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

    #[test]
    fn a_copys_refreshes_are_joined_and_each_crossing_refresh_counted_once() {
        // Three steps of the big copy, two of them over a's range, and one
        // of another reader over the same bytes.
        let mut refreshed = vec![(BIG, 100, 160), (BIG, 150, 300), (BIG, 400, 500), (B, 140, 170), (BIG, 100, 160)];
        refreshed.sort_unstable();
        refreshed.dedup();
        let out = find(&refreshed, &[(140, 170, A)]);
        assert_eq!(out, vec![part(BIG, A, 140, 170), part(B, A, 140, 170)]);
        assert_eq!(crossed(&refreshed, &out), 3, "two steps of the big copy and the other reader's");
        assert_eq!(crossed(&refreshed, &[]), 0);
    }

    #[test]
    fn the_line_names_the_three_largest_with_their_copies() {
        let mut kept = Kept::default();
        for (c, times) in [
            (part(BIG, A, 0x1000, 0x1004), 9),
            (part(BIG, B, 0x2000, 0xa000), 2),
            (part(BIG, A, 0x3000, 0x3100), 1),
            (part(BIG, A, 0x4000, 0x4100), 5),
        ] {
            kept.parts[0].insert(c, times);
        }
        kept.parts[1].insert(part(A, BIG, 0x5000, 0x5040), 7);
        kept.copies.insert(BIG, Noted { start: 0x1000, len: 0x40_0000, carded: true, window: false });
        kept.copies.insert(A, Noted { start: 0x1000, len: 0x200, carded: false, window: true });
        let told = largest(&kept.parts[0], &kept.copies, 3).expect("three of four");
        // By bytes, then by how often: the 4-byte part is left out.
        let order: Vec<usize> = ["at 0x2000", "at 0x4000", "at 0x3000"].map(|at| told.find(at).expect(at)).to_vec();
        assert!(order[0] < order[1] && order[1] < order[2], "{told}");
        assert!(!told.contains("at 0x1000,"), "{told}");
        assert!(told.contains("32768 bytes at 0x2000, refreshed in copy 1 (0x1000, 4096 KiB, in the card's memory)"), "{told}");
        assert!(told.contains("written through copy 3 (no longer in the line), 2 times"), "{told}");
        assert!(told.contains("written through copy 2 (0x1000, 1 KiB, in the PC's memory, a window), 5 times"), "{told}");
        assert_eq!(largest(&BTreeMap::new(), &kept.copies, 3), None);
        // 60 frames: 30 refreshes in 12 of 600 submissions behind flights.
        let c = [1200, 600, 12, 30, 24, 49152, 6, 18, 6, 384];
        let line = text(&c, 60.0, &kept);
        assert!(line.contains("per frame: 0.50 refreshes (0.40 parts a mend would copy, 0.8 KB) in 0.20 submissions, of 10.0"), "{line}");
        assert!(line.contains("and 20.0 in all"), "{line}");
        assert!(line.contains("0.30 (0.10 parts, 0.0 KB) in 0.10 submissions"), "{line}");
        assert!(line.contains("the largest across flights since the last line (4 distinct parts): 32768 bytes"), "{line}");
        assert!(line.contains("the largest inside a submission (1 distinct parts): 64 bytes at 0x5000"), "{line}");
        // Nothing crossed: the line still says so, with what was looked at.
        let none = text(&[1200, 600, 0, 0, 0, 0, 0, 0, 0, 0], 60.0, &Kept::default());
        assert!(none.contains("per frame: 0.00 refreshes"), "{none}");
        assert!(none.ends_with("none across flights since the last line"), "{none}");
    }

    /// The counts of one submission, through [`found`] and [`submitted`]
    /// (the statics are this test's alone: no other test calls them).
    #[test]
    fn a_submission_is_counted_across_flights_and_inside_itself() {
        // What a copy is is asked only for the copies of a crossing.
        let asked = std::cell::RefCell::new(Vec::new());
        let noted = |id: u64| {
            asked.borrow_mut().push(id);
            (id == BIG).then_some(Noted { start: 0, len: 0x1000, carded: true, window: false })
        };
        let count = |refreshed: &mut Vec<Refreshed>, flights: Option<&[Owner]>, own: &[Owner]| {
            let crossings = found(refreshed, flights, own);
            submitted(refreshed, flights.is_some(), &crossings, &noted);
            crossings
        };
        // Not behind flights: only looked at; so too by the short way, for
        // a submission nothing can cross in.
        assert_eq!(count(&mut vec![(BIG, 100, 200)], None, &[]), [vec![], vec![]]);
        looked();
        // Behind flights that declare nothing of it.
        assert_eq!(count(&mut vec![(BIG, 100, 200)], Some(&[]), &[]), [vec![], vec![]]);
        assert!(asked.borrow().is_empty());
        // A crossing of 20 bytes met by two refresh steps (one asked by
        // two lists), and 8 bytes its own dispatch writes through b.
        let mut refreshed = vec![(BIG, 100, 160), (BIG, 150, 300), (BIG, 100, 160)];
        let crossings = count(&mut refreshed, Some(&[(150, 170, A)]), &[(400, 410, B), (296, 304, B)]);
        assert_eq!(crossings[0], [part(BIG, A, 150, 170)]);
        assert_eq!(crossings[1].len(), 1);
        let mut told = asked.borrow().clone();
        told.sort_unstable();
        told.dedup();
        assert_eq!(told, [BIG, A, B]);
        let c: [u64; 10] = std::array::from_fn(|i| COUNTS[i].load(Relaxed));
        assert_eq!(c, [4, 2, 1, 2, 1, 20, 1, 1, 1, 4]);
        let line = line(1.0).expect("four submissions were looked at");
        assert!(line.contains("20 bytes at 0x96, refreshed in copy 1 (0x0, 4 KiB, in the card's memory)"), "{line}");
        assert!(line.contains("the largest inside a submission (1 distinct parts): 4 bytes at 0x128"), "{line}");
        // Taken: nothing looked at since.
        assert_eq!(super::line(1.0), None);
    }
}
