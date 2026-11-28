//! Bound buffer views against the host copy their range is on.
//!
//! A buffer view's host slot is made on the host copy `shadow::find` gives
//! for the view's buffer when the slot is made (`descriptor::host::make`).
//! A title slot is made again only when its record changes
//! (`HostHeap::mirror`); the copy its range is on can change without one: a
//! buffer registered again at its place drops the old copy, a smaller
//! buffer made inside it or a window outside buffers takes its range over
//! (`shadow::register`, the lookup's innermost entry), one let go falls back
//! to a window. Every bind brings the range up to date in the copy it is on
//! now (`readable`, `descriptor::host::buffer_copy`), and takes back what
//! shaders write through unordered access from there; a slot that shows
//! another copy reads bytes nothing brought up to date, and what is written
//! through it is never read back. With host ray tracing or without.
//!
//! The census (diagnostics) checks the slot against the copy at every bind
//! of a buffer view that reads a slot made before the bind: a title table's
//! slot (tables without a constant buffer), a view heap's slot shaders pick
//! by index (the heap pass, and with `VICTORY_HEAP_ENTRIES=1` per draw), a
//! table made afresh earlier in the same list and bound again. A table made
//! afresh for the bind is made on the copy of that moment, so it agrees by
//! construction and is not counted. `VICTORY_SLOT_FOLLOW=1` makes a title
//! slot that shows another copy again on the range's copy (at most once a
//! record, from the record it was made from: `HostHeap::remake_buffer`),
//! and makes a reused table afresh instead where dynamic slots are free.
//!
//! Cost: in diagnostics builds every buffer view bound through a slot made
//! before the bind takes the heap's `kept` lock and adds to shared
//! counters, with the switch off too; release builds only with the switch
//! on.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// Where a bound view's slot was made: a title table's slot, the view
/// heap's slot the pass over the heap brings up to date, the same per draw
/// (`VICTORY_HEAP_ENTRIES=1`), a table made afresh earlier in the list.
pub(crate) const PATH_TABLE: usize = 0;
pub(crate) const PATH_HEAP_PASS: usize = 1;
pub(crate) const PATH_HEAP_ENTRY: usize = 2;
pub(crate) const PATH_REUSED: usize = 3;
const PATHS: usize = 4;

/// Why a slot shows another copy: the range is now on its buffer's own
/// copy (the slot shows an older or another one), on a window or a larger
/// buffer's copy, or found by its range by design (a view past its
/// buffer's end, `VICTORY_VIEW_EXTENT=0`, a buffer no copy covers whole:
/// `descriptor::host::copy_by_range`).
pub(crate) const CAUSE_OWN: usize = 0;
pub(crate) const CAUSE_OTHER: usize = 1;
pub(crate) const CAUSE_RANGE: usize = 2;
const CAUSES: usize = 3;

/// `VICTORY_SLOT_FOLLOW=1`: slots follow their range's copy (off when unset).
pub(crate) fn follow() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_SLOT_FOLLOW").as_deref() == Ok("1"))
}

/// The cause of a slot on another copy: `copy` the span (start, length) of
/// the copy the range is on now, `extent` the view's whole buffer,
/// `by_range` whether the copy is found by the range by design.
pub(crate) fn cause(copy: (u64, u64), extent: Option<(u64, u64)>, by_range: bool) -> usize {
    if by_range {
        CAUSE_RANGE
    } else if extent == Some(copy) {
        CAUSE_OWN
    } else {
        CAUSE_OTHER
    }
}

#[allow(clippy::declare_interior_mutable_const)]
const ZERO: AtomicU64 = AtomicU64::new(0);
#[allow(clippy::declare_interior_mutable_const)]
const PAIR: [AtomicU64; 2] = [ZERO; 2];
static CHECKED: [AtomicU64; PATHS] = [ZERO; PATHS];
/// By path, SRV then UAV.
static ELSEWHERE: [[AtomicU64; 2]; PATHS] = [PAIR; PATHS];
static NOTHING: [AtomicU64; PATHS] = [ZERO; PATHS];
static CAUSE: [AtomicU64; CAUSES] = [ZERO; CAUSES];
/// Title slots made again on their range's copy, those that still showed
/// another after, those not made again (made from another record since
/// the bind's, the host makes nothing of the view, or made once for the
/// record without landing), reused tables made afresh instead, reused
/// tables bound again as they were for want of free dynamic slots.
static REMADE: [AtomicU64; 5] = [ZERO; 5];
/// Since the start: binds on another copy, slots made again.
static TOTAL: [AtomicU64; 2] = [ZERO; 2];

/// The title ranges (base, width) of the views found on another copy, by
/// count (diagnostics; at most [`MOST_RANGES`]).
#[cfg(feature = "diagnostics")]
static RANGES: std::sync::Mutex<Option<std::collections::HashMap<(u64, u64), u64>>> = std::sync::Mutex::new(None);
#[cfg(feature = "diagnostics")]
const MOST_RANGES: usize = 4096;
#[cfg(feature = "diagnostics")]
const TOP_RANGES: usize = 8;

/// A bound view's slot shows its range's copy.
pub(crate) fn same(path: usize) {
    if cfg!(feature = "diagnostics") {
        CHECKED[path].fetch_add(1, Relaxed);
    }
}

/// A bound view's slot shows nothing (its view could not be made).
pub(crate) fn nothing(path: usize) {
    if cfg!(feature = "diagnostics") {
        CHECKED[path].fetch_add(1, Relaxed);
        NOTHING[path].fetch_add(1, Relaxed);
    }
}

/// A bound view's slot shows another copy than its range's (`cause`), the
/// view's title range `range`.
pub(crate) fn elsewhere(path: usize, uav: bool, cause: usize, range: Option<(u64, u64)>) {
    CHECKED[path].fetch_add(1, Relaxed);
    ELSEWHERE[path][usize::from(uav)].fetch_add(1, Relaxed);
    CAUSE[cause].fetch_add(1, Relaxed);
    TOTAL[0].fetch_add(1, Relaxed);
    #[cfg(feature = "diagnostics")]
    if let Some(range) = range {
        let mut ranges = RANGES.lock().unwrap_or_else(|e| e.into_inner());
        let ranges = ranges.get_or_insert_with(Default::default);
        if ranges.len() < MOST_RANGES || ranges.contains_key(&range) {
            *ranges.entry(range).or_default() += 1;
        }
    }
    #[cfg(not(feature = "diagnostics"))]
    let _ = range;
}

/// A title slot on another copy than its range's, made again on it
/// (`HostHeap::remake_buffer`): whether it shows it after, `None` if it was
/// not made again.
pub(crate) fn remade(now: Option<bool>) {
    match now {
        Some(now) => {
            REMADE[0].fetch_add(1, Relaxed);
            REMADE[1].fetch_add(u64::from(!now), Relaxed);
            TOTAL[1].fetch_add(1, Relaxed);
        }
        None => {
            REMADE[2].fetch_add(1, Relaxed);
        }
    }
}

/// A table made afresh earlier in the list one of whose views' slots
/// showed another copy: made afresh again instead of bound again
/// (`afresh`), or bound again as it was for want of free dynamic slots.
pub(crate) fn reuse_dropped(afresh: bool) {
    REMADE[if afresh { 3 } else { 4 }].fetch_add(1, Relaxed);
}

/// The most frequent of `ranges`, at most `n`, by count then address.
#[cfg(any(feature = "diagnostics", test))]
fn top(ranges: &std::collections::HashMap<(u64, u64), u64>, n: usize) -> Vec<((u64, u64), u64)> {
    let mut v: Vec<_> = ranges.iter().map(|(&r, &c)| (r, c)).collect();
    v.sort_unstable_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    v.truncate(n);
    v
}

/// The census's line, for the window since the last (which starts again).
#[cfg(feature = "diagnostics")]
pub(crate) fn line() -> String {
    let take = |a: &AtomicU64| a.swap(0, Relaxed);
    let checked: Vec<u64> = CHECKED.iter().map(take).collect();
    let elsewhere: Vec<[u64; 2]> = ELSEWHERE.iter().map(|k| [take(&k[0]), take(&k[1])]).collect();
    let nothing: Vec<u64> = NOTHING.iter().map(take).collect();
    let cause: Vec<u64> = CAUSE.iter().map(take).collect();
    let remade: Vec<u64> = REMADE.iter().map(take).collect();
    let ranges = RANGES.lock().unwrap_or_else(|e| e.into_inner()).take().unwrap_or_default();
    let top: Vec<String> = top(&ranges, TOP_RANGES)
        .into_iter()
        .map(|((base, width), n)| format!("{base:#x}+{width} x{n}"))
        .collect();
    let e = |p: usize| format!("{}/{}", elsewhere[p][0], elsewhere[p][1]);
    format!(
        "bound buffer slots on another copy than their range's (binds since the last line; VICTORY_SLOT_FOLLOW={}): \
         checked: title tables {} heap pass {} heap entries {} tables reused in a list {}; on another copy \
         (SRV/UAV): title tables {} heap pass {} heap entries {} reused {}; showing nothing: {} {} {} {}; of those \
         on another copy: the range now on its buffer's own copy {}, on a window or a larger buffer's copy {}, \
         found by its range by design (past its buffer's end, VICTORY_VIEW_EXTENT=0, no copy covers its buffer \
         whole) {}; title slots made again \
         on their range's copy {} (still on another after {}; not made again: another record since the bind's, \
         nothing made of it, or made once for the record without landing {}), reused tables made afresh \
         instead {} (bound again as they were, no free dynamic slots {}); top ranges: \
         [{}]; since the start: binds on another copy {}, slots made again {}",
        u8::from(follow()),
        checked[PATH_TABLE],
        checked[PATH_HEAP_PASS],
        checked[PATH_HEAP_ENTRY],
        checked[PATH_REUSED],
        e(PATH_TABLE),
        e(PATH_HEAP_PASS),
        e(PATH_HEAP_ENTRY),
        e(PATH_REUSED),
        nothing[PATH_TABLE],
        nothing[PATH_HEAP_PASS],
        nothing[PATH_HEAP_ENTRY],
        nothing[PATH_REUSED],
        cause[CAUSE_OWN],
        cause[CAUSE_OTHER],
        cause[CAUSE_RANGE],
        remade[0],
        remade[1],
        remade[2],
        remade[3],
        remade[4],
        top.join(", "),
        TOTAL[0].load(Relaxed),
        TOTAL[1].load(Relaxed),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_slot_on_another_copy_is_told_by_cause() {
        // The range found by its range by design, whatever the copy.
        assert_eq!(cause((0x1000, 0x100), Some((0x1000, 0x100)), true), CAUSE_RANGE);
        // The range now on its buffer's own copy: the slot shows an older one.
        assert_eq!(cause((0x1000, 0x100), Some((0x1000, 0x100)), false), CAUSE_OWN);
        // On a window, or a larger buffer's copy.
        assert_eq!(cause((0x0, 0x40_0000), Some((0x1000, 0x100)), false), CAUSE_OTHER);
        assert_eq!(cause((0x1000, 0x100), None, false), CAUSE_OTHER);
    }

    #[test]
    fn the_top_ranges_are_the_most_frequent() {
        let mut ranges = std::collections::HashMap::new();
        ranges.insert((0x30, 8), 2);
        ranges.insert((0x10, 8), 5);
        ranges.insert((0x20, 8), 5);
        ranges.insert((0x40, 8), 1);
        let top = top(&ranges, 3);
        assert_eq!(top, vec![((0x10, 8), 5), ((0x20, 8), 5), ((0x30, 8), 2)]);
    }

    /// Slots made again, still on another, not made again; reused tables
    /// made afresh or bound again with no free slots: each on its field.
    #[cfg(feature = "diagnostics")]
    #[test]
    fn the_follow_outcomes_are_told_apart() {
        remade(Some(true));
        remade(Some(false));
        remade(None);
        remade(None);
        reuse_dropped(true);
        reuse_dropped(false);
        reuse_dropped(false);
        let line = line();
        assert!(
            line.contains(
                "on their range's copy 2 (still on another after 1; not made again: another record since the \
                 bind's, nothing made of it, or made once for the record without landing 2), reused tables made \
                 afresh instead 1 (bound again as they were, no free dynamic slots 2)"
            ),
            "{line}"
        );
    }

    #[test]
    fn slots_do_not_follow_unless_asked() {
        // The test environment does not set the switch.
        if std::env::var_os("VICTORY_SLOT_FOLLOW").is_none() {
            assert!(!follow());
        }
    }
}
