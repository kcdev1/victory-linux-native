//! `VICTORY_TEXTURE_SWAP=1`: swap, do not drop. A title view slot that
//! shows a host copy and that shaders sampled lately keeps showing that
//! copy until the copy of what the title wrote there since is ready, when
//! the old copy is a picture of what the title wrote
//! (`crate::descriptor::host::HostHeap`):
//!
//! - the title writes a view of another texture into the slot (a placed
//!   texture view, or a view of a texture object with no host copy yet)
//!   that holds the same image: one description, and the print of the
//!   memory the old copy was made from that of both memories now
//!   (`crate::resource::pictures`: a texture the title moved or copied
//!   elsewhere). The slot was made null at the write, then got a stand-in
//!   once every earlier submission had finished, then the whole copy;
//!   each step left lists in the air and the frames between reading black
//!   or blurry. Now the old view stays; the pass (or the draw, or the
//!   making of a texture object's waiting slots) makes the new copy beside
//!   it, and the slot changes over once the submission with that copy's
//!   upload has run ([`decide`]). A view of another image goes the old way
//!   (null, a stand-in asked for): another texture's picture is no stand-in
//!   for it (`VICTORY_KEEP_VIEWS=2` is the switch that shows one);
//! - the new view's memory is not mapped yet: the old copy stays while the
//!   swap is under way (the slot went null and stayed so until the memory
//!   came);
//! - a slot showing a stand-in that a draw makes through a table gets its
//!   copy beside the stand-in, as the pass does (it was written at once,
//!   and lists submitted before read it ahead of its upload).
//!
//! Only for slots texture feedback saw sampled within [`READ_FRAMES`], and
//! not for slots a draw read through a table within them (such a draw
//! makes and reads its own copy of the slot; a table read says nothing of
//! a read of the title slot by index, and the title writes table slots
//! thousands of times a frame). Only between views a shader may read
//! through the same declaration: the same view dimension and the same kind
//! of format (float, unsigned or signed integer, [`compatible`]). At most
//! [`MOST_FRAMES`] frames: after that the slot goes the old way.
//!
//! Off when unset (`VICTORY_TEXTURE_SWAP=1` turns it on), for both console
//! profiles alike. What it did is on the pop-out census line in
//! diagnostics builds (`crate::popout`).

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// Whether the rule is on (`VICTORY_TEXTURE_SWAP=1`; off when unset).
pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("VICTORY_TEXTURE_SWAP").is_some_and(|v| v == "1");
        if on {
            tracing::info!(
                read_frames = READ_FRAMES,
                most_frames = MOST_FRAMES,
                "texture slots read lately keep their host copy until the next one is ready (VICTORY_TEXTURE_SWAP)"
            );
        }
        on
    })
}

/// A slot texture feedback saw sampled within this many frames, and that
/// no draw read through a table within them, keeps its copy.
pub(crate) const READ_FRAMES: u64 = 120;

/// A swap that has not changed over this many frames after the title's
/// write goes the old way.
pub(crate) const MOST_FRAMES: u64 = 120;

/// A new copy made beside the old one whose upload went to no submission
/// in this many frames is made again by the pass (as a stand-in's whole
/// copy is: `crate::standin`).
pub(crate) const AGAIN_FRAMES: u64 = 30;

/// Whether a slot that shows a view of dimension `old_dimension` with a
/// format of kind `old_integer` (`None`: float or normalized; `Some(signed)`:
/// an integer format) may go on showing it while the title has written a
/// view of `new_dimension` and `new_integer`: a shader reads a descriptor
/// through its own declaration, and a view of another dimension or another
/// kind of format there is a mismatch the hardware need not survive.
/// `None` for a dimension: unknown (a whole view), never compatible. Pure,
/// for testing.
pub(crate) fn compatible(
    old_dimension: Option<u32>,
    old_integer: Option<bool>,
    new_dimension: Option<u32>,
    new_integer: Option<bool>,
) -> bool {
    // D3D12_SRV_DIMENSION_BUFFER (1) and UNKNOWN (0): never texture swaps.
    old_dimension.is_some_and(|d| d > 1) && old_dimension == new_dimension && old_integer == new_integer
}

/// Whether a title write of a slot keeps the copy it shows (pure, for
/// testing): `shows_copy`, the slot was made from a view and shows a host
/// copy (not a stand-in); `sampled`, texture feedback saw it sampled
/// within [`READ_FRAMES`]; `tabled`, a draw read it through a table within
/// them; `texture`, the new view is of a texture the title fills that has
/// no copy to show yet (a placed texture view, a texture object waiting
/// for its copy); `compatible` as [`compatible`]; `same_picture`, the old
/// copy is a picture of the new view's memory now
/// (`crate::resource::pictures`); `from_copy`, the new view's texture has
/// a filled copy whose print matches its memory (shown at once,
/// `crate::standin::AtWrite::FromCopy`).
pub(crate) fn keeps(
    shows_copy: bool,
    sampled: bool,
    tabled: bool,
    texture: bool,
    compatible: bool,
    same_picture: bool,
    from_copy: bool,
) -> bool {
    shows_copy && sampled && !tabled && texture && compatible && same_picture && !from_copy
}

/// What the start of a pass does with a pending swap.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Step {
    /// Changes over to the new view now.
    Switch,
    /// Waits.
    Wait,
    /// The new copy's upload went to no submission: the pass serves the
    /// slot again (the copy is taken anew).
    Again,
    /// Goes the old way: null, a stand-in asked for.
    GiveUp,
}

/// [`Step`] for a swap the title wrote in frame `since` (pure, for
/// testing). `whole`: the frame the new copy was made beside the old one,
/// if it was; `host_own`, that copy holds the host's own contents (a copy
/// on the card or the host wrote it, or the title never fills it): nothing
/// to upload, and no new path uploads it from title memory; `switch`, the
/// number of the submission whose list uploads it (0: none yet); `fresh_fill`,
/// for a copy that had no fill when it was made beside, the submission of
/// its first fill (0: none yet); `finished`, the last finished submission.
pub(crate) fn decide(
    frame: u64,
    since: u64,
    whole: Option<u64>,
    host_own: bool,
    switch: u64,
    fresh_fill: Option<u64>,
    finished: u64,
) -> Step {
    let ready = |number: u64| number != 0 && number <= finished;
    if let Some(at) = whole {
        if host_own || ready(switch) || fresh_fill.is_some_and(ready) {
            return Step::Switch;
        }
        if frame > since + MOST_FRAMES {
            return Step::GiveUp;
        }
        if switch == 0 && fresh_fill.is_none_or(|f| f == 0) && frame > at + AGAIN_FRAMES {
            return Step::Again;
        }
        return Step::Wait;
    }
    if frame > since + MOST_FRAMES { Step::GiveUp } else { Step::Wait }
}

/// Since the start: swaps begun at a title write; changed over; gone the
/// old way after [`MOST_FRAMES`]; ended by the title (a rewrite with the
/// shown record, a record not of ours) or by a let-go; writes the rule
/// passed over because the old copy is no picture of the new view (all
/// else as [`keeps`] wants); slots kept while their new view's memory is
/// not mapped; makings of a stand-in's slot by a draw that made its copy
/// beside it; the frames from the write to the change-over, summed; and
/// the most.
pub(crate) static COUNTS: [AtomicU64; 10] = [const { AtomicU64::new(0) }; 10];
pub(crate) const STARTED: usize = 0;
pub(crate) const SWITCHED: usize = 1;
pub(crate) const GAVE_UP: usize = 2;
pub(crate) const ENDED: usize = 3;
pub(crate) const NOT_SAME: usize = 4;
pub(crate) const AWAY_KEPT: usize = 5;
pub(crate) const BESIDE_DRAW: usize = 6;
pub(crate) const SWITCH_FRAMES: usize = 7;
pub(crate) const SWITCH_MOST: usize = 8;
/// Of [`STARTED`]: of a texture object (the rest are placed views).
pub(crate) const OBJECTS: usize = 9;

pub(crate) fn count(i: usize, n: u64) {
    COUNTS[i].fetch_add(n, Relaxed);
}

/// A swap changed over `frames` frames after the title's write.
pub(crate) fn switched(frames: u64) {
    count(SWITCHED, 1);
    count(SWITCH_FRAMES, frames);
    COUNTS[SWITCH_MOST].fetch_max(frames, Relaxed);
    crate::popout::swap_switched(frames);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_views_of_one_dimension_and_kind_of_format_keep_the_old_copy() {
        // 2D (4) float over 2D float: yes.
        assert!(compatible(Some(4), None, Some(4), None));
        // A cube (9) where a 2D was: no.
        assert!(!compatible(Some(4), None, Some(9), None));
        // An unsigned integer view where a float one was: no.
        assert!(!compatible(Some(4), None, Some(4), Some(false)));
        // A whole view (dimension unknown), buffers: no.
        assert!(!compatible(None, None, None, None));
        assert!(!compatible(Some(1), None, Some(1), None));
    }

    #[test]
    fn a_write_keeps_the_copy_only_of_a_slot_sampled_lately_that_shows_the_same_picture() {
        assert!(keeps(true, true, false, true, true, true, false));
        // Without the rule's conditions, the old way (fails with any one
        // of them removed from `keeps`).
        assert!(!keeps(false, true, false, true, true, true, false), "a stand-in or null slot");
        assert!(!keeps(true, false, false, true, true, true, false), "not sampled lately");
        assert!(!keeps(true, true, true, true, true, true, false), "read through a table lately");
        assert!(!keeps(true, true, false, false, true, true, false), "not a texture to fill");
        assert!(!keeps(true, true, false, true, false, true, false), "another declaration");
        assert!(!keeps(true, true, false, true, true, false, false), "another image: no wrong picture");
        assert!(!keeps(true, true, false, true, true, true, true), "its filled copy is shown at once");
    }

    #[test]
    fn a_swap_changes_over_only_once_the_new_copys_upload_has_run() {
        // Made beside in 10, its upload on submission 50.
        assert_eq!(decide(11, 10, Some(10), false, 50, None, 49), Step::Wait);
        assert_eq!(decide(12, 10, Some(10), false, 50, None, 50), Step::Switch);
        // Not made beside yet (refused for room): it waits, then gives up.
        assert_eq!(decide(100, 10, None, false, 0, None, 1000), Step::Wait);
        assert_eq!(decide(10 + MOST_FRAMES + 1, 10, None, false, 0, None, 1000), Step::GiveUp);
        // A fresh copy (a texture object's): its first fill's submission.
        assert_eq!(decide(12, 10, Some(10), false, 0, Some(0), 99), Step::Wait);
        assert_eq!(decide(12, 10, Some(10), false, 0, Some(70), 69), Step::Wait);
        assert_eq!(decide(12, 10, Some(10), false, 0, Some(70), 70), Step::Switch);
        // Made beside, but no upload went to a submission: served again.
        assert_eq!(decide(10 + AGAIN_FRAMES + 1, 10, Some(10), false, 0, None, 1000), Step::Again);
    }

    #[test]
    fn a_copy_with_the_hosts_own_contents_changes_over_with_no_upload() {
        // The mosaic class: a GPU-filled copy (or one the title never
        // fills) is shown as it is; the rule asks for no upload of it from
        // title memory (`decide` has no step that uploads, and this one
        // switches with no submission named at all).
        assert_eq!(decide(11, 10, Some(10), true, 0, None, 0), Step::Switch);
        assert_eq!(decide(11, 10, Some(10), true, 0, Some(0), 0), Step::Switch);
    }
}
