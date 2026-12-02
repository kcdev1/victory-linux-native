//! Small texture rules: an upload that would give a host copy the bytes it
//! holds already, a slot whose memory is away for a moment, and counts of
//! what such rules would have to do (`VICTORY_TEXTURE_COUNTS=1`). One line
//! every five seconds ([`line`]), with a part for each switch that is on.
//! With none of the three set nothing here does anything: no lock taken, no
//! step added to a list, no line.
//!
//! - `VICTORY_TEXTURE_SAME=1` (off unless set): the pass over textures
//!   picked by index (`crate::draw`) leaves out an upload when the host
//!   copy was last filled, all of it, from the very bytes title memory
//!   holds now. The pass keeps no staging buffer (`crate::texture::
//!   unstage`), so every time it serves a slot again (the title wrote the
//!   slot's view anew, another slot views the same texture, a look found
//!   the fingerprint changed and changed back) the texture was read,
//!   detiled and copied whole once more, and its bytes counted against the
//!   pass's budget of the frame while other textures waited. A host copy
//!   remembers what it holds ([`Held`], noted when the upload goes to a
//!   submission: `crate::texture::plan_uploads`); with the switch the pass
//!   reads the memory, hashes it ([`look`]) and makes no staging buffer, no
//!   detiling and no copy when the digest is the one held. Never for a
//!   texture a draw reads through a table (it keeps its staging buffer and
//!   is checked at every submission), one a copy on the card wrote
//!   (`crate::filled`), a view placed in a texture the host writes
//!   (`crate::resource::alias_of`), or memory a DirectStorage request is
//!   writing; nor while an upload into the copy is recorded on a list that
//!   is not reset yet ([`Pending`]): it writes the copy at a submission to
//!   come, from what the memory holds then, and the look would compare with
//!   bytes the copy is about to lose. With `VICTORY_UPLOADS_AHEAD=1`
//!   nothing is noted, so nothing is left out.
//!   How often an upload gives a copy the bytes it held is counted with
//!   `VICTORY_TEXTURE_COUNTS=1` too, the rule off, from the hash the refresh
//!   takes anyway: one run tells whether the rule has anything to do.
//!   (Write-watched memory is not hashed whole without the rule: counted as
//!   not hashed.)
//! - `VICTORY_TEXTURE_AWAY_MS=<ms>` (off unless set; at most
//!   [`AWAY_MOST`]): a slot whose texture's memory is found not mapped
//!   keeps the host copy it shows until the memory is still away that long
//!   after it was first found away ([`away`]). At once, as without the
//!   switch, the slot went null and its copy could be let go: a title that
//!   moves a texture in its streaming memory unmaps it before it maps it
//!   again, and the slot read black in between. The cost: such a copy stays
//!   on the card that much longer (inside the cap, and room made for other
//!   textures still takes it: `crate::room`).
//! - `VICTORY_TEXTURE_COUNTS=1` (off unless set; counts only, nothing is
//!   shown differently): what a host copy holds is noted at every upload
//!   (the repeats above), and
//!   - slots that stopped showing a host copy and showed the same one again
//!     within [`BLIP_FRAMES`] frames ([`Blips`]), by what they showed in
//!     between (nothing, a stand-in, another copy). By the host resource's
//!     address, so approximate; a title that itself alternates two views in
//!     a slot counts under "another copy";
//!   - guarded textures (`VICTORY_TEXTURE_GUARD`) whose hash, taken every
//!     eighth frame, found a change the guard saw no write for: such a
//!     change shows up to eight frames late. What foxhound's
//!     `VICTORY_TEXTURE_HOT` cures (a video's frames in a ring written
//!     through another view of their pages); that rule is not built here,
//!     this count says whether it would have anything to do.
//!
//!   The counts cost work where the title is busiest (a lock, hash-set work
//!   and now and then a description asked of the host at every change of a
//!   title slot; a lock and a submission-time step at every upload), which
//!   is why they are not kept unless asked for: the cost is not measured.
//!
//! The rules are foxhound's (crates/victory-gpu/src/texture.rs `unchanged`
//! and `VICTORY_TEXTURE_SAME`, descriptor/host.rs `AWAY_MS`, as of commit
//! 94c3c5f); written afresh onto our staging buffers, prelude uploads and
//! slot queue. Its `VICTORY_PLANE_SAME` has nothing to do here: we have no
//! path that fills a linear plane by every list (a staging buffer is
//! uploaded only when detiled anew, `Staging::dirty`).

use std::cell::Cell;
use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, OnceLock};

/// Whether an upload of the bytes a host copy holds is left out
/// (`VICTORY_TEXTURE_SAME=1`; off unless set).
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("VICTORY_TEXTURE_SAME").is_some_and(|v| v == "1");
        if on {
            tracing::info!(
                "VICTORY_TEXTURE_SAME=1: the pass over textures picked by index leaves out an upload whose bytes the host \
                 copy holds already (it reads and hashes the memory; no staging buffer, detiling or copy then). Off unless \
                 set; write-watched textures are hashed whole at each detiling with it"
            );
        }
        on
    })
}

/// Whether the counts are kept (`VICTORY_TEXTURE_COUNTS=1`; off unless
/// set): the repeats of uploads, the blips of slots, the changes the guard
/// is blind to. They change nothing that is shown.
pub(crate) fn counting() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("VICTORY_TEXTURE_COUNTS").is_some_and(|v| v == "1");
        if on {
            tracing::info!(
                "VICTORY_TEXTURE_COUNTS=1: counted, on a line every 5 s: uploads that give a host copy the bytes it held,                  title slots that show the host copy they left a few frames before, and guarded textures changed with no                  write seen (a lock and some hash work at every change of a title slot and at every upload; off unless set)"
            );
        }
        on
    })
}

/// Whether what a host copy holds is noted at its uploads: for the rule
/// ([`on`]) or for the counts ([`counting`]). Neither set: nothing is.
pub(crate) fn noting() -> bool {
    on() || counting()
}

/// The longest [`away_ms`].
pub(crate) const AWAY_MOST: u64 = 30_000;

/// `VICTORY_TEXTURE_AWAY_MS` as a number: 0 (off) when unset, empty or not
/// a whole number; at most [`AWAY_MOST`]. Pure, for testing.
fn away_number(value: Option<&str>) -> u64 {
    value.and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(0).min(AWAY_MOST)
}

/// How long a slot whose memory is away keeps its host copy, in
/// milliseconds (`VICTORY_TEXTURE_AWAY_MS`); 0: not at all, as before.
pub(crate) fn away_ms() -> u64 {
    static MS: OnceLock<u64> = OnceLock::new();
    *MS.get_or_init(|| {
        let ms = away_number(std::env::var("VICTORY_TEXTURE_AWAY_MS").ok().as_deref());
        if ms != 0 {
            tracing::info!(
                "VICTORY_TEXTURE_AWAY_MS={ms}: a slot whose texture's memory is not mapped keeps the host copy it shows \
                 until the memory is still away that long after it was first found away (off unless set: null at once)"
            );
        }
        ms
    })
}

/// The switches that are on say so now (the device is being made).
pub(crate) fn startup() {
    let _ = (on(), counting(), away_ms());
}

/// What a host copy holds.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum Held {
    /// No upload of all of it from title memory was the last to write it:
    /// none ran yet, or a copy on the card wrote it since.
    #[default]
    Nothing,
    /// The last one was of bytes that were not hashed.
    Unhashed,
    /// The last one was of these bytes.
    Bytes(Given),
    /// The last one was of these bytes, and the staging buffer it copies
    /// from was detiled again since (a submission not run yet reads the new
    /// bytes): what the copy holds is not known until its next upload. For
    /// the count only.
    Was(Given),
}

/// The title memory an upload was made from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Given {
    pub(crate) digest: blake3::Hash,
    /// The bytes of title memory read.
    pub(crate) bytes: usize,
    /// The title's top levels the copy lacks.
    pub(crate) dropped: u32,
}

impl Held {
    /// The staging buffer the copy's last upload reads was detiled again.
    pub(crate) fn redetiled(self) -> Held {
        match self {
            Held::Bytes(given) => Held::Was(given),
            other => other,
        }
    }
}

/// The uploads into a host copy that are recorded on lists not reset yet
/// (with [`on`]): each writes the copy when its list is submitted, and
/// again at every later submission of that list, from what the staging
/// buffer is brought up to date with then. While there is one, what the
/// copy holds ([`Held`]) is not what it will hold: nothing is left out
/// against it ([`look`]).
#[derive(Debug, Default)]
pub(crate) struct Pending(Arc<AtomicU32>);

impl Pending {
    /// How many there are.
    pub(crate) fn count(&self) -> u32 {
        self.0.load(Relaxed)
    }

    /// One more: an upload was recorded. Kept with the list's steps, and
    /// one fewer when they go (the list's reset, or its end).
    pub(crate) fn recorded(&self) -> PendingUpload {
        self.0.fetch_add(1, Relaxed);
        PendingUpload(self.0.clone())
    }
}

/// An upload recorded on a list whose steps are still there
/// ([`Pending::recorded`]).
#[derive(Debug)]
pub(crate) struct PendingUpload(Arc<AtomicU32>);

impl Drop for PendingUpload {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Relaxed);
    }
}

/// What an upload going to a submission is to its host copy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Repeat {
    /// Not all of the copy's subresources (some hold what a copy on the
    /// card wrote).
    Part,
    /// The copy held no upload.
    First,
    /// It held other bytes.
    Changed,
    /// It held these very bytes: the upload changes nothing.
    Identical,
    /// It held an upload, and one of the two was not hashed.
    NotHashed,
}

/// An upload from a staging buffer detiled from `staged` (`None`: not
/// hashed) goes to a submission, `whole`: of every subresource of the host
/// copy, which held `before`. What the copy holds from then on, and what
/// the upload was to it. Pure, for testing.
pub(crate) fn planned(before: Held, whole: bool, staged: Option<Given>) -> (Held, Repeat) {
    if !whole {
        return (Held::Nothing, Repeat::Part);
    }
    let after = staged.map_or(Held::Unhashed, Held::Bytes);
    let repeat = match (before, staged) {
        (Held::Nothing, _) => Repeat::First,
        (Held::Bytes(was) | Held::Was(was), Some(now)) if was == now => Repeat::Identical,
        (Held::Bytes(_) | Held::Was(_), Some(_)) => Repeat::Changed,
        _ => Repeat::NotHashed,
    };
    (after, repeat)
}

/// Counts [`planned`]'s finding for an upload of `bytes` of staging buffer,
/// `pass`: recorded by the pass over textures picked by index for a texture
/// with no staging buffer kept (what the rule looks at).
pub(crate) fn count_planned(repeat: Repeat, bytes: u64, pass: bool) {
    match repeat {
        Repeat::Part | Repeat::First => {}
        Repeat::Changed => count(REPEATS, 1),
        Repeat::NotHashed => {
            count(REPEATS, 1);
            count(NOT_HASHED, 1);
        }
        Repeat::Identical => {
            count(REPEATS, 1);
            count(IDENTICAL, 1);
            count(IDENTICAL_BYTES, bytes);
            if pass {
                count(IDENTICAL_PASS, 1);
                count(IDENTICAL_PASS_BYTES, bytes);
            }
        }
    }
}

/// What a look at a texture's memory before its upload finds ([`look`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Look {
    /// The copy holds no upload whose bytes are known, or one of another
    /// span of the memory: uploaded, nothing read.
    Unknown,
    /// An upload into the copy is recorded on a list not reset yet: what
    /// the copy holds is about to be written. Uploaded, nothing read.
    Pending,
    /// Not all of the memory is there (`digest` gave none): uploaded.
    Unread,
    /// Other bytes: uploaded.
    Other,
    /// The bytes the copy holds: the upload is left out.
    Same,
}

/// [`Look`] for an upload of `bytes` of title memory into a host copy
/// without the title's top `dropped` levels that holds `held`, with
/// `pending` uploads into it recorded on lists not reset yet ([`Pending`]);
/// `digest` reads and hashes the memory as it is now (asked only when the
/// copy holds known bytes of that span and no upload is pending). Pure, for
/// testing.
pub(crate) fn look(
    held: Held,
    pending: u32,
    bytes: usize,
    dropped: u32,
    digest: impl FnOnce() -> Option<blake3::Hash>,
) -> Look {
    let Held::Bytes(given) = held else {
        return Look::Unknown;
    };
    if bytes == 0 || given.bytes != bytes || given.dropped != dropped {
        return Look::Unknown;
    }
    if pending != 0 {
        return Look::Pending;
    }
    match digest() {
        None => Look::Unread,
        Some(now) if now == given.digest => Look::Same,
        Some(_) => Look::Other,
    }
}

thread_local! {
    /// The pass over textures picked by index is making a texture with no
    /// staging buffer readable on this thread ([`in_pass`]).
    static PASS: Cell<bool> = const { Cell::new(false) };
    /// The upload it left out: the texture's memory, address and bytes.
    static LEFT: Cell<Option<(u64, u64)>> = const { Cell::new(None) };
}

/// Runs `f`, in which the pass over textures picked by index makes a slot's
/// texture readable (its upload is recorded there); `untabled`: the texture
/// has no staging buffer, so the pass's upload makes one and lets it go.
/// Returns `f`'s result and, if the upload was left out as the bytes the
/// host copy holds ([`on`]), the memory it would have read (address and
/// bytes).
pub(crate) fn in_pass<R>(untabled: bool, f: impl FnOnce() -> R) -> (R, Option<(u64, u64)>) {
    if !untabled {
        return (f(), None);
    }
    struct End;
    impl Drop for End {
        fn drop(&mut self) {
            PASS.set(false);
        }
    }
    LEFT.set(None);
    PASS.set(true);
    let end = End;
    let r = f();
    drop(end);
    (r, LEFT.take())
}

/// Whether this thread is inside [`in_pass`].
pub(crate) fn from_pass() -> bool {
    PASS.get()
}

/// The upload asked for inside [`in_pass`] was left out; its memory.
pub(crate) fn left_out(at: u64, bytes: u64) {
    LEFT.set(Some((at, bytes)));
}

/// What [`away`] does with a slot whose memory is not mapped.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Away {
    /// First found away now: noted, the slot keeps what it shows.
    First,
    /// Away for less than the wait: kept.
    Wait,
    /// Away for the wait: made null, as without the rule.
    Gone,
}

/// [`Away`] for a slot made from the title's record `key`, found away at
/// `now` (ms); `noted`: the record and the time it was first found away
/// (`None`: it was not), `wait` the rule's milliseconds (not 0). Another
/// record noted is another view: first found away now. Pure, for testing.
pub(crate) fn away(noted: Option<(u64, u64)>, key: u64, now: u64, wait: u64) -> Away {
    match noted {
        Some((was, since)) if was == key => {
            if now.saturating_sub(since) < wait {
                Away::Wait
            } else {
                Away::Gone
            }
        }
        _ => Away::First,
    }
}

/// A slot that shows the copy it left this many frames ago at most is a
/// blip.
pub(crate) const BLIP_FRAMES: u64 = 3;

/// What a slot showed between a host copy and the same copy again.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Blip {
    Null,
    Standin,
    Other,
    /// Away and back within one frame (lists recorded in between read the
    /// other; whether any ran is not known).
    SameFrame,
}

/// A host copy a slot stopped showing.
struct Left {
    /// The host resource, by address.
    from: usize,
    frame: u64,
    through: Blip,
}

/// A heap's slots that stopped showing a host copy lately, and those that
/// show a stand-in (one resource for all of them: not told apart by
/// address).
#[derive(Default)]
pub(crate) struct Blips {
    left: HashMap<u32, Left>,
    standins: HashSet<u32>,
}

impl Blips {
    /// The notes of slots that left a copy are pruned past this many.
    const MOST: usize = 4096;

    /// Slot `index` showed `old` (a host resource by address; `None`:
    /// nothing) and shows `new` from `frame` on, `standin`: `new` is a
    /// stand-in. `old_is_texture` (asked only when `old` leaves and was no
    /// stand-in): whether it is a texture; a buffer view's copy leaving is
    /// not noted (a slot of buffer views is null from the title's write to
    /// its draw every time). Returns the blip this ends, if one: `new` is
    /// the host copy the slot left within [`BLIP_FRAMES`] frames.
    pub(crate) fn change(
        &mut self,
        index: u32,
        old: Option<usize>,
        new: Option<usize>,
        standin: bool,
        frame: u64,
        old_is_texture: impl FnOnce() -> bool,
    ) -> Option<Blip> {
        let was_standin = if standin { !self.standins.insert(index) } else { self.standins.remove(&index) };
        if old == new && was_standin == standin {
            return None;
        }
        let mut blip = None;
        if !standin
            && let Some(new) = new
            && self.left.get(&index).is_some_and(|left| left.from == new)
            && let Some(left) = self.left.remove(&index)
        {
            let frames = frame.saturating_sub(left.frame);
            blip = match frames {
                0 => Some(Blip::SameFrame),
                f if f <= BLIP_FRAMES => Some(left.through),
                _ => None,
            };
        }
        // A host copy leaves the slot: noted until it comes back or is old.
        // One that left within the frames of a blip stays noted (it is named
        // by what the slot showed first after it).
        if let Some(from) = old
            && !was_standin
            && self.left.get(&index).is_none_or(|left| frame.saturating_sub(left.frame) > BLIP_FRAMES)
            && old_is_texture()
        {
            let through = match new {
                None => Blip::Null,
                Some(_) if standin => Blip::Standin,
                Some(_) => Blip::Other,
            };
            let noted = self.left.contains_key(&index);
            if !noted && self.left.len() >= Self::MOST {
                self.left.retain(|_, left| frame.saturating_sub(left.frame) <= BLIP_FRAMES);
            }
            if noted || self.left.len() < Self::MOST {
                self.left.insert(index, Left { from, frame, through });
            }
        }
        blip
    }
}

/// Counts a blip ([`Blips::change`]).
pub(crate) fn count_blip(blip: Blip) {
    count(
        match blip {
            Blip::Null => BLIP_NULL,
            Blip::Standin => BLIP_STANDIN,
            Blip::Other => BLIP_OTHER,
            Blip::SameFrame => BLIP_SAME_FRAME,
        },
        1,
    );
}

/// A guarded texture was hashed in its turn with no write seen by the
/// guard, and the hash found it `changed` (`crate::texture`). Counted with
/// [`counting`].
pub(crate) fn guard_turn(changed: bool) {
    if !counting() {
        return;
    }
    count(GUARD_TURNS, 1);
    if changed {
        count(GUARD_BLIND, 1);
    }
}

/// Uploads of a whole host copy that held an upload already; of them the
/// same bytes again, their staging bytes, those of them the pass recorded
/// for a texture with no staging buffer kept and their bytes; and those of
/// which one side was not hashed.
pub(crate) const REPEATS: usize = 0;
pub(crate) const IDENTICAL: usize = 1;
pub(crate) const IDENTICAL_BYTES: usize = 2;
pub(crate) const IDENTICAL_PASS: usize = 3;
pub(crate) const IDENTICAL_PASS_BYTES: usize = 4;
pub(crate) const NOT_HASHED: usize = 5;
/// The rule's looks, the bytes they read, their microseconds; uploads left
/// out and the title bytes not read again, detiled and copied; looks that
/// found other bytes, and looks not taken as not all of the memory was
/// mapped.
pub(crate) const LOOKS: usize = 6;
pub(crate) const LOOK_BYTES: usize = 7;
pub(crate) const LOOK_US: usize = 8;
pub(crate) const LEFT_OUT: usize = 9;
pub(crate) const LEFT_OUT_BYTES: usize = 10;
pub(crate) const LOOK_OTHER: usize = 11;
pub(crate) const LOOK_UNREAD: usize = 12;
/// [`guard_turn`].
pub(crate) const GUARD_TURNS: usize = 13;
pub(crate) const GUARD_BLIND: usize = 14;
/// [`Blip`], in its order.
pub(crate) const BLIP_NULL: usize = 15;
pub(crate) const BLIP_STANDIN: usize = 16;
pub(crate) const BLIP_OTHER: usize = 17;
pub(crate) const BLIP_SAME_FRAME: usize = 18;
/// [`Away`]: slots first found away and kept, slots whose memory was back
/// while they were kept, slots made null after the wait.
pub(crate) const AWAY_KEPT: usize = 19;
pub(crate) const AWAY_BACK: usize = 20;
pub(crate) const AWAY_GONE: usize = 21;
/// Looks not taken because an upload into the copy was recorded on a list
/// not reset yet ([`Look::Pending`]).
pub(crate) const LOOK_PENDING: usize = 22;
const COUNTS_LEN: usize = 23;

static COUNTS: [AtomicU64; COUNTS_LEN] = [const { AtomicU64::new(0) }; COUNTS_LEN];

pub(crate) fn count(which: usize, n: u64) {
    COUNTS[which].fetch_add(n, Relaxed);
}

/// The switches the line tells of: the rule, the counts, the wait (ms).
#[derive(Clone, Copy)]
struct Switches {
    same: bool,
    counts: bool,
    away: u64,
}

/// The line's text for counts `c`: a part for each switch of `on` that is
/// set (the repeats of uploads with the rule or the counts: what a host
/// copy holds is noted for both). Pure, for testing.
fn text(c: &[u64; COUNTS_LEN], on: Switches) -> String {
    let mut parts = Vec::new();
    if on.same || on.counts {
        parts.push(format!(
            "uploads of a whole host copy that held an upload already {}, of them the same bytes again {} ({} MB; {} of \
             them, {} MB, by the pass over textures picked by index: what VICTORY_TEXTURE_SAME=1 leaves out), not hashed {}",
            c[REPEATS],
            c[IDENTICAL],
            c[IDENTICAL_BYTES] >> 20,
            c[IDENTICAL_PASS],
            c[IDENTICAL_PASS_BYTES] >> 20,
            c[NOT_HASHED],
        ));
    }
    if on.same {
        parts.push(format!(
            "VICTORY_TEXTURE_SAME=1: {} looks ({} MB read, {} ms), {} uploads left out as the host copy held those bytes ({} \
             MB), {} found other bytes, {} not read as not all of the memory was mapped, {} not looked at as an upload \
             into the copy was recorded on a list not reset yet",
            c[LOOKS],
            c[LOOK_BYTES] >> 20,
            c[LOOK_US] / 1000,
            c[LEFT_OUT],
            c[LEFT_OUT_BYTES] >> 20,
            c[LOOK_OTHER],
            c[LOOK_UNREAD],
            c[LOOK_PENDING],
        ));
    }
    if on.counts {
        parts.push(format!(
            "VICTORY_TEXTURE_COUNTS=1: guarded textures hashed in their turn with no write seen {}, of them changed {} \
             (shown up to 8 frames late); slots that showed the host copy they had left at most {BLIP_FRAMES} frames \
             before: {} after nothing, {} after a stand-in, {} after another copy, {} within one frame",
            c[GUARD_TURNS], c[GUARD_BLIND], c[BLIP_NULL], c[BLIP_STANDIN], c[BLIP_OTHER], c[BLIP_SAME_FRAME],
        ));
    }
    if on.away != 0 {
        parts.push(format!(
            "VICTORY_TEXTURE_AWAY_MS={}: {} slots kept though their memory was away, {} back within the wait, {} made null \
             after it",
            on.away, c[AWAY_KEPT], c[AWAY_BACK], c[AWAY_GONE],
        ));
    }
    format!("small texture rules, since the start: {}", parts.join("; "))
}

/// The line every five seconds, once anything was counted (nothing is with
/// no switch set).
pub(crate) fn line() -> Option<String> {
    let c: [u64; COUNTS_LEN] = std::array::from_fn(|i| COUNTS[i].load(Relaxed));
    c.iter().any(|&n| n != 0).then(|| text(&c, Switches { same: on(), counts: counting(), away: away_ms() }))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn given(bytes: &[u8]) -> Given {
        Given { digest: blake3::hash(bytes), bytes: bytes.len(), dropped: 0 }
    }

    #[test]
    fn a_whole_upload_of_hashed_bytes_is_what_the_copy_holds() {
        let a = given(b"aaaa");
        assert_eq!(planned(Held::Nothing, true, Some(a)), (Held::Bytes(a), Repeat::First));
        assert_eq!(planned(Held::Bytes(a), true, Some(a)), (Held::Bytes(a), Repeat::Identical));
        let b = given(b"bbbb");
        assert_eq!(planned(Held::Bytes(a), true, Some(b)), (Held::Bytes(b), Repeat::Changed));
    }

    #[test]
    fn an_upload_of_part_of_a_copy_leaves_nothing_known() {
        // The other subresources hold what a copy on the card wrote.
        let a = given(b"aaaa");
        assert_eq!(planned(Held::Bytes(a), false, Some(a)), (Held::Nothing, Repeat::Part));
        assert_eq!(planned(Held::Nothing, false, None), (Held::Nothing, Repeat::Part));
    }

    #[test]
    fn an_upload_not_hashed_is_never_bytes_the_rule_trusts() {
        let a = given(b"aaaa");
        assert_eq!(planned(Held::Bytes(a), true, None), (Held::Unhashed, Repeat::NotHashed));
        assert_eq!(planned(Held::Unhashed, true, Some(a)), (Held::Bytes(a), Repeat::NotHashed));
        assert_eq!(planned(Held::Nothing, true, None), (Held::Unhashed, Repeat::First));
        assert_eq!(look(Held::Unhashed, 0, 4, 0, || panic!("not read")), Look::Unknown);
    }

    #[test]
    fn a_staging_buffer_detiled_again_ends_what_the_rule_trusts_but_not_the_count() {
        let a = given(b"aaaa");
        let was = Held::Bytes(a).redetiled();
        assert_eq!(was, Held::Was(a));
        assert_eq!(look(was, 0, 4, 0, || panic!("not read")), Look::Unknown);
        // The next upload is still told apart: the same bytes again, or others.
        assert_eq!(planned(was, true, Some(a)).1, Repeat::Identical);
        assert_eq!(planned(was, true, Some(given(b"bbbb"))).1, Repeat::Changed);
        assert_eq!(Held::Nothing.redetiled(), Held::Nothing);
        assert_eq!(Held::Unhashed.redetiled(), Held::Unhashed);
    }

    #[test]
    fn only_the_very_bytes_of_the_same_span_are_left_out() {
        let a = given(b"aaaa");
        let held = Held::Bytes(a);
        assert_eq!(look(held, 0, 4, 0, || Some(blake3::hash(b"aaaa"))), Look::Same);
        assert_eq!(look(held, 0, 4, 0, || Some(blake3::hash(b"aaab"))), Look::Other);
        assert_eq!(look(held, 0, 4, 0, || None), Look::Unread);
        // Another span of the memory, or a copy from another level: not read.
        assert_eq!(look(held, 0, 8, 0, || panic!("not read")), Look::Unknown);
        assert_eq!(look(held, 0, 4, 1, || panic!("not read")), Look::Unknown);
        assert_eq!(look(Held::Nothing, 0, 4, 0, || panic!("not read")), Look::Unknown);
        let none = Held::Bytes(Given { digest: blake3::hash(b""), bytes: 0, dropped: 0 });
        assert_eq!(look(none, 0, 0, 0, || panic!("not read")), Look::Unknown);
    }

    #[test]
    fn nothing_is_left_out_while_an_upload_into_the_copy_waits_on_a_list() {
        let d = given(b"dddd");
        // The memory is not even read: the copy is about to be written.
        assert_eq!(look(Held::Bytes(d), 1, 4, 0, || panic!("not read")), Look::Pending);
        assert_eq!(look(Held::Bytes(d), 3, 4, 0, || panic!("not read")), Look::Pending);
        // A copy with nothing known, or another span, is uploaded as ever.
        assert_eq!(look(Held::Nothing, 1, 4, 0, || panic!("not read")), Look::Unknown);
        assert_eq!(look(Held::Bytes(d), 1, 8, 0, || panic!("not read")), Look::Unknown);
    }

    #[test]
    fn an_upload_is_pending_from_its_record_until_its_lists_steps_go() {
        let pending = Pending::default();
        assert_eq!(pending.count(), 0);
        let on_one_list = pending.recorded();
        // A prelude's upload is cloned for the submission's plan: one upload.
        let on_another = Arc::new(pending.recorded());
        let planned = on_another.clone();
        assert_eq!(pending.count(), 2);
        drop(planned);
        assert_eq!(pending.count(), 2);
        drop(on_one_list);
        assert_eq!(pending.count(), 1);
        drop(on_another);
        assert_eq!(pending.count(), 0);
    }

    /// The case of the review of 67792579: the copy holds D; an upload is
    /// recorded on a list not submitted yet; a later list's pass looks while
    /// the memory still holds D.
    #[test]
    fn a_look_between_an_uploads_record_and_its_lists_reset_uploads() {
        let (d, e) = (given(b"dddd"), given(b"eeee"));
        let pending = Pending::default();
        let mut held = planned(Held::Nothing, true, Some(d)).0;
        let memory_d = || Some(blake3::hash(b"dddd"));
        assert_eq!(look(held, pending.count(), 4, 0, memory_d), Look::Same);
        // Recorded on L2, not submitted: the pass on L3 uploads although
        // the memory is what the copy holds.
        let on_l2 = pending.recorded();
        assert_eq!(look(held, pending.count(), 4, 0, || panic!("not read")), Look::Pending);
        // L2 is submitted, its staging buffer brought up to date with E:
        // still pending (the list may be submitted again) until its reset.
        held = planned(held, true, Some(e)).0;
        assert_eq!(look(held, pending.count(), 4, 0, || panic!("not read")), Look::Pending);
        drop(on_l2);
        // From then on the look is against what L2 gave the copy.
        assert_eq!(look(held, pending.count(), 4, 0, memory_d), Look::Other);
        assert_eq!(look(held, pending.count(), 4, 0, || Some(blake3::hash(b"eeee"))), Look::Same);
    }

    #[test]
    fn the_pass_is_told_of_an_upload_left_out_and_only_inside_it() {
        assert!(!from_pass());
        let (inside, left) = in_pass(true, || {
            left_out(0x1000, 64);
            from_pass()
        });
        assert!(inside && !from_pass());
        assert_eq!(left, Some((0x1000, 64)));
        // Nothing left out: none; a tabled texture: not asked at all.
        assert_eq!(in_pass(true, from_pass), (true, None));
        assert_eq!(in_pass(false, from_pass), (false, None));
        // What an earlier slot left out is not this one's.
        left_out(0x2000, 8);
        assert_eq!(in_pass(true, || ()).1, None);
    }

    #[test]
    fn a_slot_found_away_waits_and_then_goes() {
        assert_eq!(away(None, 7, 1000, 3000), Away::First);
        assert_eq!(away(Some((7, 1000)), 7, 1016, 3000), Away::Wait);
        assert_eq!(away(Some((7, 1000)), 7, 3999, 3000), Away::Wait);
        assert_eq!(away(Some((7, 1000)), 7, 4000, 3000), Away::Gone);
        // The title wrote another view there since: first found away now.
        assert_eq!(away(Some((7, 1000)), 8, 9000, 3000), Away::First);
        // A clock that went back never lets go early.
        assert_eq!(away(Some((7, 1000)), 7, 500, 3000), Away::Wait);
    }

    #[test]
    fn the_wait_is_off_unless_a_number_is_set() {
        assert_eq!(away_number(None), 0);
        assert_eq!(away_number(Some("")), 0);
        assert_eq!(away_number(Some("yes")), 0);
        assert_eq!(away_number(Some(" 3000 ")), 3000);
        assert_eq!(away_number(Some("999999999")), AWAY_MOST);
    }

    #[test]
    fn a_copy_gone_and_back_within_three_frames_is_a_blip() {
        let (a, b) = (Some(0xa000), Some(0xb000));
        let mut blips = Blips::default();
        assert_eq!(blips.change(1, None, a, false, 10, || true), None);
        assert_eq!(blips.change(1, a, None, false, 20, || true), None);
        assert_eq!(blips.change(1, None, a, false, 22, || true), Some(Blip::Null));
        // Later than three frames: none; nor when another copy comes.
        assert_eq!(blips.change(1, a, None, false, 30, || true), None);
        assert_eq!(blips.change(1, None, a, false, 34, || true), None);
        assert_eq!(blips.change(1, a, None, false, 40, || true), None);
        assert_eq!(blips.change(1, None, b, false, 41, || true), None);
        // Within one frame: counted apart.
        assert_eq!(blips.change(2, None, a, false, 50, || true), None);
        assert_eq!(blips.change(2, a, None, false, 51, || true), None);
        assert_eq!(blips.change(2, None, a, false, 51, || true), Some(Blip::SameFrame));
    }

    #[test]
    fn a_blip_is_named_by_what_the_slot_showed_first_after_the_copy() {
        let (a, b, pool) = (Some(0xa000), Some(0xb000), Some(0x9000));
        let mut blips = Blips::default();
        // Null, then a stand-in, then the copy again: black first.
        blips.change(1, None, a, false, 1, || true);
        assert_eq!(blips.change(1, a, None, false, 5, || true), None);
        assert_eq!(blips.change(1, None, pool, true, 6, || true), None);
        assert_eq!(blips.change(1, pool, a, false, 7, || true), Some(Blip::Null));
        // A stand-in at once.
        assert_eq!(blips.change(1, a, pool, true, 10, || true), None);
        assert_eq!(blips.change(1, pool, a, false, 12, || true), Some(Blip::Standin));
        // Another copy.
        assert_eq!(blips.change(1, a, b, false, 20, || true), None);
        assert_eq!(blips.change(1, b, a, false, 21, || true), Some(Blip::Other));
    }

    #[test]
    fn stand_ins_are_no_copies_though_they_share_a_resource() {
        let (a, pool) = (Some(0xa000), Some(0x9000));
        let mut blips = Blips::default();
        // Stand-in, copy, stand-in again (the pool's one resource): no blip,
        // and the stand-in leaving is no copy leaving.
        assert_eq!(blips.change(1, None, pool, true, 1, || true), None);
        assert_eq!(blips.change(1, pool, a, false, 2, || true), None);
        assert_eq!(blips.change(1, a, pool, true, 3, || true), None);
        assert_eq!(blips.change(1, pool, None, false, 4, || true), None);
        assert_eq!(blips.change(1, None, pool, true, 5, || true), None);
        // The same resource kept again changes nothing.
        assert_eq!(blips.change(3, None, a, false, 1, || true), None);
        assert_eq!(blips.change(3, a, a, false, 2, || true), None);
        assert_eq!(blips.change(3, a, None, false, 3, || true), None);
        assert_eq!(blips.change(3, None, a, false, 4, || true), Some(Blip::Null));
    }

    #[test]
    fn a_copy_that_left_long_ago_does_not_hide_the_next_one_leaving() {
        let (a, b) = (Some(0xa000), Some(0xb000));
        let mut blips = Blips::default();
        assert_eq!(blips.change(1, a, b, false, 1, || true), None);
        assert_eq!(blips.change(1, b, None, false, 100, || true), None);
        assert_eq!(blips.change(1, None, b, false, 101, || true), Some(Blip::Null));
    }

    #[test]
    fn a_buffer_views_copy_leaving_is_no_blip() {
        let a = Some(0xa000);
        let mut blips = Blips::default();
        assert_eq!(blips.change(1, a, None, false, 1, || false), None);
        assert_eq!(blips.change(1, None, a, false, 2, || panic!("nothing left")), None);
        // Nor is a stand-in's resource asked about.
        assert_eq!(blips.change(2, None, a, true, 1, || panic!("nothing left")), None);
        assert_eq!(blips.change(2, a, None, false, 2, || panic!("a stand-in left")), None);
    }

    #[test]
    fn the_notes_of_copies_that_left_stay_bounded() {
        let mut blips = Blips::default();
        for index in 0..(Blips::MOST as u32 + 100) {
            blips.change(index, Some(0xa000), None, false, 1, || true);
        }
        assert_eq!(blips.left.len(), Blips::MOST);
        // Old ones go when room is needed.
        blips.change(900_000, Some(0xa000), None, false, 100, || true);
        assert_eq!(blips.left.len(), 1);
    }

    #[test]
    fn the_line_names_every_count_of_the_switches_that_are_on() {
        let mut c = [0u64; COUNTS_LEN];
        for (i, n) in c.iter_mut().enumerate() {
            *n = 100 + i as u64;
        }
        c[IDENTICAL_BYTES] = 7 << 20;
        c[LOOK_US] = 9000;
        let repeats = ["held an upload already 100", "the same bytes again 101 (7 MB; 103 of them", "not hashed 105"];
        let same = [
            "VICTORY_TEXTURE_SAME=1: 106 looks",
            "9 ms), 109 uploads left out",
            "111 found other bytes, 112 not read as not all of the memory was mapped, 122 not looked at as an upload",
        ];
        let counts = [
            "VICTORY_TEXTURE_COUNTS=1: guarded textures",
            "no write seen 113, of them changed 114",
            "115 after nothing, 116 after a stand-in, 117 after another copy, 118 within one frame",
        ];
        let away = ["VICTORY_TEXTURE_AWAY_MS=3000: 119 slots kept", "120 back within the wait, 121 made null after it"];
        let all = text(&c, Switches { same: true, counts: true, away: 3000 });
        for want in repeats.iter().chain(&same).chain(&counts).chain(&away) {
            assert!(all.contains(want), "{want}: {all}");
        }
        // A switch that is off has no part: a 0 there would read as a count.
        let rule = text(&c, Switches { same: true, counts: false, away: 0 });
        assert!(repeats.iter().chain(&same).all(|want| rule.contains(want)), "{rule}");
        assert!(!rule.contains("VICTORY_TEXTURE_COUNTS") && !rule.contains("VICTORY_TEXTURE_AWAY_MS"), "{rule}");
        let counted = text(&c, Switches { same: false, counts: true, away: 0 });
        assert!(repeats.iter().chain(&counts).all(|want| counted.contains(want)), "{counted}");
        assert!(!counted.contains("looks (") && !counted.contains("VICTORY_TEXTURE_AWAY_MS"), "{counted}");
        let wait = text(&c, Switches { same: false, counts: false, away: 3000 });
        assert!(away.iter().all(|want| wait.contains(want)), "{wait}");
        assert!(!wait.contains("held an upload already") && !wait.contains("VICTORY_TEXTURE_COUNTS"), "{wait}");
    }
}
