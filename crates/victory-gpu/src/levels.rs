//! `VICTORY_TEXTURE_LEVELS=1` (off unless set): a texture the title places
//! in its streaming pool gets a host copy from the first level its views
//! show, and only that level and the smaller ones are read from title
//! memory, uploaded and fingerprinted.
//!
//! The title describes such a texture with all its levels, but holds only
//! those it streamed in: they lie first in its memory (the tail block, then
//! the levels from the smallest up), and it puts the next texture right
//! after them. Its view says which it has: the most detailed level of the
//! view (word 4 of a 2D view). Whatever lies past those levels in the
//! texture's full span belongs to other textures. A copy of the whole span
//! was fingerprinted over that memory too, so a neighbour that streamed
//! made the copy "changed after its upload" four frames later, read,
//! detiled and uploaded whole again, and round once more (run m1: 4,000 of
//! these in 19 s, 213 uploads a second, 76 MB a second, against 210 blind
//! changes a second; 81 to 100 of about 200 sampled warned textures had
//! another warned texture starting 4 to 16 KiB after their start).
//!
//! A view that later shows a more detailed level grows the copy: a copy
//! from that level is made beside the old one and uploaded on the list the
//! pass serves, and the slots change over once that submission has run
//! (`HostHeap::upgrade_start`, `upgrade_finish`, as for copies made small).
//! Until then the slot shows the old copy, its view clamped to the levels
//! it has: blurry, never null.
//!
//! Idea from dfmbrollins/victory-linux-nvidia (commit 8d79927a, and
//! 9526cb28 for the bytes from a level), written afresh.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// Whether the rule is on (`VICTORY_TEXTURE_LEVELS=1`).
/// shortcut: our tree has no levels-on-demand tiles, with which theirs
/// turns it off; if such a mode comes, it must turn this off too.
pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("VICTORY_TEXTURE_LEVELS").is_some_and(|v| v == "1");
        if on {
            tracing::info!(
                "placed textures: host copies from the first level their views show, read, uploaded and \
                 fingerprinted from there (VICTORY_TEXTURE_LEVELS)"
            );
        }
        on
    })
}

/// The first level a console shader view (as words, the host's layout)
/// shows: the most detailed level of a 2D or 2D array view (word 4 in
/// both); 0 for any other kind, which keeps every level.
pub(crate) fn view_first(words: &[u32]) -> u32 {
    const TEXTURE_2D: u32 = 4;
    const TEXTURE_2D_ARRAY: u32 = 5;
    match words.get(1) {
        Some(&(TEXTURE_2D | TEXTURE_2D_ARRAY)) => words.get(4).copied().unwrap_or(0),
        _ => 0,
    }
}

/// The title level a host copy starts at for views from level `first` on,
/// of a texture `width` by `height` texels with `mips` levels in blocks of
/// `block` texels a side: `first`, lowered until that level's sides are
/// whole blocks reached by exact halving (so the copy's levels are the
/// title's, and a view's levels map one to one), with one level left.
/// Pure, for testing.
pub(crate) fn base(width: u64, height: u32, mips: u32, block: u32, first: u32) -> u32 {
    if mips < 2 || block == 0 {
        return 0;
    }
    let mut level = first.min(mips - 1);
    while level > 0 {
        let whole = |side: u64| side.is_multiple_of(u64::from(block) << level);
        if whole(width) && whole(u64::from(height)) {
            break;
        }
        level -= 1;
    }
    level
}

/// Whether a copy cut at title level `dropped` must grow for views from
/// level `wanted` on, whose copy would start at `wanted_base` ([`base`]).
/// Pure, for testing.
pub(crate) fn grows(dropped: u32, wanted_base: u32) -> bool {
    wanted_base < dropped
}

/// Title textures whose copy must grow (a view of a more detailed level
/// came), in the order they came; the pass starts their growth. Each is in
/// it once at most: the texture's own mark says so
/// (`crate::resource::view_from_level`), so the queue is no longer than
/// the textures alive and needs no bound; an ask is never dropped.
static GROW: std::sync::Mutex<Vec<usize>> = std::sync::Mutex::new(Vec::new());

/// Tests that use the queue take turns.
#[cfg(test)]
pub(crate) static TEST_QUEUE: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Title texture `resource`'s copy lacks levels a view shows: it grows at
/// the pass. The caller marks it queued first (one entry a texture).
pub(crate) fn grow_later(resource: usize) {
    GROW.lock().unwrap_or_else(|e| e.into_inner()).push(resource);
}

/// The first `most` textures waiting to grow, taken out.
pub(crate) fn take_grow(most: usize) -> Vec<usize> {
    let mut grow = GROW.lock().unwrap_or_else(|e| e.into_inner());
    let n = most.min(grow.len());
    grow.drain(..n).collect()
}

/// Textures put back to grow later (no room now, or an upgrade under way),
/// ahead of those that came since.
pub(crate) fn grow_again(resources: &[usize]) {
    if resources.is_empty() {
        return;
    }
    let mut grow = GROW.lock().unwrap_or_else(|e| e.into_inner());
    let mut all = resources.to_vec();
    all.append(&mut grow);
    *grow = all;
}

/// Textures waiting to grow now.
pub(crate) fn grow_waiting() -> usize {
    GROW.lock().unwrap_or_else(|e| e.into_inner()).len()
}

/// Since the start: host copies made from a level below the top by this
/// rule, the bytes of title memory they do not read (the full span less
/// the held one), and the VRAM they do not take (a whole copy's bytes,
/// about, less theirs).
pub(crate) static MADE: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// Since the start: growths started, finished (the copy from the lower
/// level in place), failed to start (no copy made: the cap refused it, or
/// the host), put back for the next pass (failed, or one under way), and
/// dropped when their upload had run (the copy they were to replace was
/// let go, released or written by the host meanwhile: a copy made after
/// it is made from the level asked then).
pub(crate) static GROWN: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
pub(crate) const GROWN_STARTED: usize = 0;
pub(crate) const GROWN_FINISHED: usize = 1;
pub(crate) const GROWN_FAILED: usize = 2;
pub(crate) const GROWN_AGAIN: usize = 3;
pub(crate) const GROWN_DROPPED: usize = 4;

/// Since the start: slots made with a view of a level their copy lacks,
/// of copies this rule cut (shown clamped to the copy's levels until it
/// grows); copies cut by the mip drop or for room are not counted.
pub(crate) static LACKING: AtomicU64 = AtomicU64::new(0);

/// Since the start: copies on the card into a level a copy this rule cut
/// lacks, left out (`crate::list`): what they wrote is lost for that copy,
/// which is never let go (the host wrote it). Must stay 0.
pub(crate) static COPIES_LOST: AtomicU64 = AtomicU64::new(0);

/// Since the start: refreshes that read the held span only, and the bytes
/// of title memory past it they did not read.
pub(crate) static HELD_READS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// The 5 s line's text (`crate::keep::tick`), from the counts now and
/// those at the last line.
pub(crate) fn line(now: &[u64; COUNTS], last: &[u64; COUNTS]) -> String {
    let d = |i: usize| now[i].saturating_sub(last[i]);
    format!(
        "texture levels (VICTORY_TEXTURE_LEVELS), last 5 s: copies made from a level below the top {} \
         ({} MB of title memory not read, {} MB of VRAM not made); grown later: {} started, {} finished, \
         {} failed to start, {} put back for the next pass, {} dropped after their upload, {} waiting now; slots \
         made with a view of a level the copy lacks {}; refreshes of the held levels only {} ({} MB not read); \
         copies on the card into a level the copy lacks, left out {}; since the start: {} made from a level \
         below the top, {} grown, {} copies on the card left out",
        d(0),
        d(1) >> 20,
        d(2) >> 20,
        d(3),
        d(4),
        d(5),
        d(6),
        d(7),
        now[8],
        d(9),
        d(10),
        d(11) >> 20,
        d(12),
        now[0],
        now[4],
        now[12],
    )
}

/// How many counts [`line`] takes.
pub(crate) const COUNTS: usize = 13;

/// The counts [`line`] takes.
pub(crate) fn counts() -> [u64; COUNTS] {
    [
        MADE[0].load(Relaxed),
        MADE[1].load(Relaxed),
        MADE[2].load(Relaxed),
        GROWN[GROWN_STARTED].load(Relaxed),
        GROWN[GROWN_FINISHED].load(Relaxed),
        GROWN[GROWN_FAILED].load(Relaxed),
        GROWN[GROWN_AGAIN].load(Relaxed),
        GROWN[GROWN_DROPPED].load(Relaxed),
        grow_waiting() as u64,
        LACKING.load(Relaxed),
        HELD_READS[0].load(Relaxed),
        HELD_READS[1].load(Relaxed),
        COPIES_LOST.load(Relaxed),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_first_level_comes_from_2d_views_only() {
        // Format, dimension, mapping, pad, most detailed level, levels.
        assert_eq!(view_first(&[71, 4, 0x1688, 0, 3, 7, 0, 0, 0, 0]), 3);
        assert_eq!(view_first(&[71, 5, 0x1688, 0, 2, 7, 0, 1, 0, 0]), 2);
        // A cube, a volume, a buffer: every level.
        assert_eq!(view_first(&[71, 9, 0x1688, 0, 3, 7, 0, 0, 0, 0]), 0);
        assert_eq!(view_first(&[71, 8, 0x1688, 0, 3, 7, 0, 0, 0, 0]), 0);
        assert_eq!(view_first(&[71, 1, 0x1688, 0, 3, 7, 0, 0, 0, 0]), 0);
        assert_eq!(view_first(&[71]), 0);
    }

    #[test]
    fn the_base_keeps_whole_blocks_and_a_level() {
        // 512x512 BC1, 10 levels.
        assert_eq!(base(512, 512, 10, 4, 0), 0);
        assert_eq!(base(512, 512, 10, 4, 3), 3);
        // 4x4 at level 7 is the last of whole blocks.
        assert_eq!(base(512, 512, 10, 4, 9), 7);
        // Past the levels: as the last there is.
        assert_eq!(base(512, 512, 10, 1, 40), 9);
        // Not a power of two: as far as halving is exact.
        assert_eq!(base(1000, 600, 10, 1, 5), 3);
        assert_eq!(base(1000, 600, 10, 4, 5), 1);
        assert_eq!(base(250, 175, 8, 1, 2), 0);
        // One level, or a block of nothing: all of it.
        assert_eq!(base(512, 512, 1, 4, 3), 0);
        assert_eq!(base(512, 512, 10, 0, 3), 0);
    }

    #[test]
    fn a_copy_grows_only_for_a_level_it_lacks() {
        assert!(grows(3, 1));
        assert!(grows(3, 0));
        assert!(!grows(3, 3));
        assert!(!grows(1, 3));
        assert!(!grows(0, 0));
    }

    #[test]
    fn growth_asks_keep_their_order_and_none_is_dropped() {
        let _queue = TEST_QUEUE.lock().unwrap_or_else(|e| e.into_inner());
        let kept = take_grow(usize::MAX);
        grow_later(10);
        grow_later(11);
        assert_eq!(grow_waiting(), 2);
        assert_eq!(take_grow(1), [10]);
        grow_later(12);
        grow_again(&[10]);
        assert_eq!(take_grow(8), [10, 11, 12]);
        // Past the 4,096 the queue once held: all stay.
        for t in 0..5000 {
            grow_later(100 + t);
        }
        assert_eq!(grow_waiting(), 5000);
        assert_eq!(take_grow(usize::MAX).len(), 5000);
        assert_eq!(grow_waiting(), 0);
        grow_again(&kept);
    }

    #[test]
    fn the_line_names_dropped_growths_and_lost_copies() {
        let last = [0u64; COUNTS];
        let mut now = [0u64; COUNTS];
        now[7] = 3;
        now[12] = 2;
        let text = line(&now, &last);
        assert!(text.contains("3 dropped after their upload"), "{text}");
        assert!(text.contains("copies on the card into a level the copy lacks, left out 2"), "{text}");
        assert!(text.contains("2 copies on the card left out"), "{text}");
    }
}
