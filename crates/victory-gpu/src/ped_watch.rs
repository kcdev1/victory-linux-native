//! `VICTORY_PED_WATCH` (diagnostics): what the texture slots that the
//! title's character shaders pick by index show when the list that draws
//! with them is submitted, not when it is recorded.
//!
//! The inmate's face is black (skin only, eyes lit) in single pictures, on
//! the main build and with `VICTORY_GPU_FILLED=1` (gf4 504, gb0 460 and
//! 500, gb1 528, gf5 462, 494, 496). The ped shader
//! (`PS_DeferredPedTexturedNC`, 94d281151ca58b4f) reads its albedo through
//! heap indices in a material record (`crate::draw`, `dump_ped_albedo`), so
//! the frame listing never names those textures. A host slot is written at
//! CPU time (`HostHeap::mirror` when the title writes it, the index-picked
//! pass when it makes the copy), while the copy's upload runs only when the
//! list carrying it runs: in every captured submission of more than one
//! list that carries such uploads (45 in gf3, gf4, gf5, gb0, gb1), 1 to 25
//! lists recorded before run ahead of that list (gf5 494 op 2129: 4 of 7;
//! gf5 498 op 3195: 20 of 25; gb1 528 op 9980: 4 of 7).
//! What a watched slot shows then is one of:
//! - null (never made, or nulled when the title wrote another view);
//! - null with the view's key kept (`made_null`): the view could not be
//!   made when it was mirrored (no host copy then, or the copy does not fit
//!   the view), and it is not made again while the key is unchanged;
//! - a resource that is not its texture's host copy now
//!   (`shows_other_resource`);
//! - a host copy no upload has run into yet: its upload is on a later list
//!   of the same submission, or on no list submitted so far;
//! - a filled copy (uploaded, written by a GPU copy, or the host's own).
//!
//! Told by what the host slot holds (`HostHeap::shown`), not by its key
//! alone.
//!
//! Also counted: slots whose host slot changed between the draw's recording
//! and its submission (the title or the pass re-pointed it under the
//! recorded list), and slots that changed before the next submission with
//! watched slots (they may have changed while the list ran on the card).
//!
//! The gate for a fix of the black face: null, made_null, no_host_copy,
//! shows_other_resource and not-filled at their level in good frames (0
//! is not established as that level) for the watched shaders in the frames
//! of the inmate shot. Changes nothing the
//! title sees: it reads the record words the shader reads and the host
//! heap's bookkeeping.
//!
//! `VICTORY_PED_WATCH=1` watches 94d281151ca58b4f, its `_Packed` twin
//! 62f761fb777fc811, 398971d1222d8f95 and 7fe75645c406cac6; a comma list
//! of hashes (or prefixes) watches those instead.

#![cfg_attr(not(feature = "diagnostics"), allow(dead_code))]

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// What a watched slot shows when its list is submitted.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Seen {
    /// The host slot is null.
    Null,
    /// The host slot was made from a view and is null: the view could not
    /// be made then (`HostHeap::mirror` keeps the view's key, so the slot
    /// is not made again until the title writes it).
    MadeNull,
    /// Made from a view whose texture has no host copy now.
    NoCopy,
    /// It shows a resource that is not its texture's host copy now.
    OtherResource,
    /// A host copy whose upload is on a later list of this submission.
    LaterHere,
    /// A host copy no upload has run into, and none in this submission.
    NotUploaded,
    /// Uploaded, written by a GPU copy, or the host's own.
    Filled,
    /// Null of the title's views, showing a stand-in
    /// (`VICTORY_TEXTURE_STANDIN`, `crate::standin`).
    Standin,
}

/// A host copy as [`classify`] sees it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Copy {
    /// The host slot shows it.
    pub(crate) shown: bool,
    /// An upload into it has run (been submitted), a GPU copy wrote it,
    /// or it is not a texture the title fills.
    pub(crate) filled: bool,
    /// Its upload is recorded on a list submitted after the one being
    /// classified, in the same submission (and not run ahead of it).
    pub(crate) later_here: bool,
}

/// The state of a slot with host key `key` (0: null) that shows a
/// resource or not (`shown`); `copy`: the host copy of the texture its key
/// names, if any. What the slot holds decides, not the key alone.
pub(crate) fn classify(key: u64, shown: bool, copy: Option<Copy>) -> Seen {
    match (key, copy) {
        (0, _) => Seen::Null,
        _ if !shown => Seen::MadeNull,
        (_, None) => Seen::NoCopy,
        (_, Some(c)) if !c.shown => Seen::OtherResource,
        (_, Some(c)) if c.filled => Seen::Filled,
        (_, Some(c)) if c.later_here => Seen::LaterHere,
        _ => Seen::NotUploaded,
    }
}

/// [`classify`] for a slot that may show a stand-in (`standin`): a slot
/// null of the title's views that shows one is [`Seen::Standin`].
pub(crate) fn classify_slot(standin: bool, key: u64, shown: bool, copy: Option<Copy>) -> Seen {
    if key == 0 && standin {
        Seen::Standin
    } else {
        classify(key, shown, copy)
    }
}

/// Counts for the line every five seconds ([`line`]), taken at each line.
pub(crate) static COUNTS: [AtomicU64; 16] = [const { AtomicU64::new(0) }; 16];
/// Watched draws recorded, and the slot reads noted for them.
pub(crate) const DRAWS: usize = 0;
pub(crate) const NOTED: usize = 1;
/// Noted slots that were null when the draw was recorded.
pub(crate) const NULL_RECORDED: usize = 2;
/// Slot reads submitted, by [`Seen`].
pub(crate) const NULL: usize = 3;
pub(crate) const NO_COPY: usize = 4;
pub(crate) const LATER_HERE: usize = 5;
pub(crate) const NOT_UPLOADED: usize = 6;
pub(crate) const FILLED: usize = 7;
/// Host slot changed between the draw's recording and its submission.
pub(crate) const REPOINTED: usize = 8;
/// Host slot changed between its submission and the next submission with
/// watched slots.
pub(crate) const CHANGED_AFTER: usize = 9;
/// Lists submitted with watched slots.
pub(crate) const LISTS: usize = 10;
/// Slot reads submitted: [`Seen::MadeNull`], [`Seen::OtherResource`].
pub(crate) const MADE_NULL: usize = 11;
pub(crate) const OTHER: usize = 12;
/// Record words left out when the draw was recorded: past the host heap's
/// slots, or naming a title view that is not of a texture.
pub(crate) const PAST_HEAP: usize = 13;
pub(crate) const NOT_TEXTURE: usize = 14;
/// Slot reads submitted: [`Seen::Standin`].
pub(crate) const STANDIN: usize = 15;

pub(crate) fn count(i: usize, n: u64) {
    COUNTS[i].fetch_add(n, Relaxed);
}

/// The counter of a [`Seen`].
pub(crate) fn counter(seen: Seen) -> usize {
    match seen {
        Seen::Null => NULL,
        Seen::MadeNull => MADE_NULL,
        Seen::NoCopy => NO_COPY,
        Seen::OtherResource => OTHER,
        Seen::LaterHere => LATER_HERE,
        Seen::NotUploaded => NOT_UPLOADED,
        Seen::Filled => FILLED,
        Seen::Standin => STANDIN,
    }
}

/// The shaders watched, if any (`VICTORY_PED_WATCH`).
fn hashes() -> &'static [String] {
    static HASHES: std::sync::OnceLock<Vec<String>> = std::sync::OnceLock::new();
    HASHES.get_or_init(|| {
        let v = std::env::var("VICTORY_PED_WATCH").unwrap_or_default();
        let v = v.trim();
        let list: Vec<String> = if v == "1" {
            ["94d281151ca58b4f", "62f761fb777fc811", "398971d1222d8f95", "7fe75645c406cac6"]
                .map(String::from)
                .to_vec()
        } else {
            v.split(',').map(|h| h.trim().to_ascii_lowercase()).filter(|h| !h.is_empty() && h != "0").collect()
        };
        if !list.is_empty() {
            tracing::info!(
                shaders = ?list,
                "VICTORY_PED_WATCH: the texture slots these shaders pick by index are looked at when their lists are submitted"
            );
        }
        list
    })
}

/// Whether the watch is on.
pub(crate) fn on() -> bool {
    cfg!(feature = "diagnostics") && !hashes().is_empty()
}

/// Whether shader `hash` is watched.
pub(crate) fn watched(hash: &str) -> bool {
    hashes().iter().any(|w| hash.starts_with(w.as_str()))
}

/// The line every five seconds, with the watch on.
pub(crate) fn line() -> Option<String> {
    if !on() {
        return None;
    }
    let c: Vec<u64> = COUNTS.iter().map(|c| c.swap(0, Relaxed)).collect();
    Some(format!(
        "ped slots at submission (VICTORY_PED_WATCH) per 5 s: {} draws, {} slot reads noted ({} null when recorded; not noted: \
         past_host_heap {}, not_texture_view {}); {} lists \
         submitted with them; slot reads at submission: null {}, made_null {}, no_host_copy {}, shows_other_resource {}, \
         not_filled_upload_later_in_submission {}, not_filled_no_upload_run {}, filled {}; repointed_between_record_and_submit \
         {}, changed_before_next_submission {}",
        c[DRAWS],
        c[NOTED],
        c[NULL_RECORDED],
        c[PAST_HEAP],
        c[NOT_TEXTURE],
        c[LISTS],
        c[NULL],
        c[MADE_NULL],
        c[NO_COPY],
        c[OTHER],
        c[LATER_HERE],
        c[NOT_UPLOADED],
        c[FILLED],
        c[REPOINTED],
        c[CHANGED_AFTER]
    ) + &if crate::standin::on() {
        format!("; showing a stand-in (VICTORY_TEXTURE_STANDIN) {}", c[STANDIN])
    } else {
        String::new()
    })
}

/// A slot a watched draw reads, as noted when the draw was recorded.
#[derive(Debug, Clone)]
pub(crate) struct Noted {
    /// The title's view heap (a `crate::descriptor::Heap`).
    pub(crate) heap: usize,
    pub(crate) index: u32,
    /// Where the index was read: the record's or instance's byte offset.
    pub(crate) word: u32,
    /// The host slot's key then (0: null).
    pub(crate) key: u64,
    /// The frame being built then.
    pub(crate) frame: u64,
}

#[cfg(feature = "diagnostics")]
mod run {
    use super::*;
    use crate::descriptor::View;
    use crate::object::This;

    /// The host key of title slot `index` of heap `heap` now (0: null, or
    /// the heap is gone).
    pub(crate) fn key(heap: usize, index: u32) -> u64 {
        // shortcut: a heap released and another made at the same address
        // is taken for the first (its slots then count as re-pointed).
        crate::descriptor::with_live_host(heap, |h| h.made_key(index)).unwrap_or(0)
    }

    /// The resource host slot `index` of heap `heap` shows now, as a raw
    /// pointer (`None`: none, the slot is null, or the heap is gone).
    pub(crate) fn shown(heap: usize, index: u32) -> Option<usize> {
        crate::descriptor::with_live_host(heap, |h| h.shown(index)).flatten()
    }

    /// Whether host slot `index` of heap `heap` shows a stand-in
    /// (`VICTORY_TEXTURE_STANDIN`).
    pub(crate) fn standin(heap: usize, index: u32) -> bool {
        crate::standin::on() && crate::descriptor::with_live_host(heap, |h| h.standin_shown(index)).unwrap_or(false)
    }

    /// The title texture the host slot with key `key` was made from.
    // shortcut: as every reader of a view, the resource is looked up while
    // its view is alive and read after; one the title releases in between
    // is read after its release.
    pub(crate) fn texture(key: u64) -> Option<This> {
        match crate::descriptor::view_of_record(key)? {
            View::Placed(false, r, d) if r[0] != 1 => {
                crate::resource::texture_at_made(u64::from(d[10]) | u64::from(d[11]) << 32, &r)
            }
            View::Shader(r, _) => Some(r as This),
            _ => None,
        }
    }

    /// The slots submitted last, with their keys then.
    static LAST: std::sync::Mutex<Vec<(usize, u32, u64)>> = std::sync::Mutex::new(Vec::new());

    /// The slots of the submission before: those whose host slot changed
    /// since are counted; `now` become the slots to look at next time.
    pub(crate) fn after(now: Vec<(usize, u32, u64)>) {
        let before = std::mem::replace(&mut *LAST.lock().unwrap_or_else(|e| e.into_inner()), now);
        let changed = before.iter().filter(|&&(heap, index, k)| key(heap, index) != k).count();
        count(CHANGED_AFTER, changed as u64);
    }

    /// Logs a slot read that shows nothing whole, the first few times and
    /// in captured frames.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn tell(
        list: usize,
        at: usize,
        of: usize,
        n: &Noted,
        seen: Seen,
        key: u64,
        resource: Option<This>,
        (shown, copy): (Option<usize>, Option<usize>),
    ) {
        static TOLD: AtomicU64 = AtomicU64::new(0);
        let frame = crate::queue::presented() + 1;
        let text = || {
            format!(
                "PED SLOT {seen:?} at submission: slot {} (word +{}) of heap {:#x}, recorded in frame {} with key {:#x}, key now {key:#x}, \
                 texture {resource:?}, slot shows {shown:#x?}, its host copy now {copy:#x?}; list {} of {of} in the submission",
                n.index, n.word, n.heap, n.frame, n.key, at
            )
        };
        crate::capture::op(list, text);
        if TOLD.fetch_add(1, Relaxed) < 64 {
            tracing::info!(frame, "{}", text());
        }
    }
}

#[cfg(feature = "diagnostics")]
pub(crate) use run::{after, key, shown, standin, tell, texture};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_slot_is_told_by_its_key_and_its_copy() {
        let filled = Copy { shown: true, filled: true, later_here: false };
        let later = Copy { shown: true, filled: false, later_here: true };
        let none = Copy { shown: true, filled: false, later_here: false };
        assert_eq!(classify(0, false, Some(filled)), Seen::Null);
        assert_eq!(classify(0, false, None), Seen::Null);
        assert_eq!(classify(7, true, None), Seen::NoCopy);
        assert_eq!(classify(7, true, Some(filled)), Seen::Filled);
        // Filled already: an upload later in the submission brings it up to
        // date, the list before it still reads a whole copy.
        assert_eq!(classify(7, true, Some(Copy { filled: true, later_here: true, shown: true })), Seen::Filled);
        assert_eq!(classify(7, true, Some(later)), Seen::LaterHere);
        assert_eq!(classify(7, true, Some(none)), Seen::NotUploaded);
        let all = [
            Seen::Null,
            Seen::MadeNull,
            Seen::NoCopy,
            Seen::OtherResource,
            Seen::LaterHere,
            Seen::NotUploaded,
            Seen::Filled,
            Seen::Standin,
        ]
        .map(counter);
        let mut sorted = all.to_vec();
        sorted.sort_unstable();
        sorted.dedup();
        assert_eq!(sorted.len(), 8);
        assert!(sorted.iter().all(|&i| i < COUNTS.len()));
    }

    /// `VICTORY_TEXTURE_STANDIN`: a slot null of the title's views that
    /// shows a stand-in is told apart; a made slot is told as before
    /// whatever the stand-in mark says.
    #[test]
    fn a_null_slot_showing_a_stand_in_is_told_apart() {
        let filled = Copy { shown: true, filled: true, later_here: false };
        assert_eq!(classify_slot(true, 0, false, None), Seen::Standin);
        assert_eq!(classify_slot(false, 0, false, None), Seen::Null);
        assert_eq!(classify_slot(true, 7, true, Some(filled)), Seen::Filled);
        assert_eq!(classify_slot(false, 7, true, None), Seen::NoCopy);
    }

    /// The review of f0dc63b3: a face slot mirrored while its texture's
    /// copy was refused for room is null with its key set, and stays so
    /// when the copy is made and filled for another slot. It is null, not
    /// filled; so is a slot whose copy did not fit the view.
    #[test]
    fn a_slot_with_its_key_set_and_nothing_shown_is_null() {
        let filled = Copy { shown: false, filled: true, later_here: false };
        assert_eq!(classify(7, false, Some(filled)), Seen::MadeNull);
        assert_eq!(classify(7, false, None), Seen::MadeNull);
        // It shows a resource, not the texture's host copy now (made again
        // since, or another texture's).
        assert_eq!(classify(7, true, Some(filled)), Seen::OtherResource);
    }
}
