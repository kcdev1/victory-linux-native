//! `VICTORY_SHOW_AFTER=1`: a title view slot shows a texture the title
//! fills only once the submission with the first upload into its host copy
//! has run.
//!
//! A host slot is read when a list runs on the card, by index, whatever
//! the list was recorded against. The pass over textures picked by index
//! (`crate::draw`) makes a slot's host copy and writes its view into the
//! slot at once, at CPU time; the upload that fills the copy is recorded
//! on the list the pass serves, which goes to the card later. Lists sent
//! between the title's write of the slot and that list (they are the
//! title's to read the slot by then), and still on the card, read a copy
//! nothing was uploaded into. Three rules hold such a slot back already,
//! each for its own case: a slot showing a stand-in keeps it
//! (`crate::standin`), a slot showing the same picture keeps that
//! (`crate::swap`), a copy made whole is put in place after its upload
//! (`HostHeap::upgrade_finish`); and `VICTORY_UPLOADS_AHEAD` moves the
//! uploads ahead of the lists of their own submission (the 45 submissions
//! of `crate::texture::uploads_ahead`). A slot that shows nothing, the
//! common case of a texture with no stand-in, is still written at once.
//!
//! With the switch ([`at_make`], `HostHeap::mirror`):
//!
//! - a making of a title slot from a view of a texture the title fills
//!   whose host copy has had no upload sent, or one sent that has not run,
//!   leaves the slot as it is: null, or the earlier view of the same
//!   placed texture; a stand-in just ended, or a view of another texture,
//!   is made null first. The copy is made and uploaded as before (the
//!   caller records the upload); the slot is made from its view at the
//!   start of a later pass, once that submission has run ([`decide`]);
//! - a slot showing a stand-in that a draw makes through a table of
//!   dynamic slots keeps the stand-in the same way;
//! - a draw that reads the title slot in place through a table
//!   ([`in_place`]) has it made at once, as before: its own list uploads
//!   the texture ahead of it, and held back the draw would read nothing;
//! - a slot held [`MOST_FRAMES`] frames with no upload run is made as
//!   before (some path filled or left the copy without telling);
//! - a held slot that reads nothing is given the stand-in queued for its
//!   record, if one's fill has run meanwhile ([`Holds::to_standin`],
//!   `HostHeap::standin_show`): the stand-in's own rule then changes the
//!   slot over once the copy's first upload has run, as for a slot that
//!   showed its stand-in already when its copy was made beside it.
//!
//! Left as they are: a slot the stand-in rule makes at the title's write
//! from a copy whose first upload was sent (it may not have run; counted
//! below as sent but not run), and the dynamic slots a draw's table is
//! made in afresh (the draw's own, read by its list alone).
//! shortcut: a held slot with no stand-in ready reads nothing for the
//! frame or two until the submission has run, also for the lists sent
//! after it, which read the texture at once before (the projects the rule
//! comes from show a neutral texture meanwhile; this tree has none).
//! shortcut: a copy a copy on the card filled counts as the host's own
//! from the submission that commits the fill (`VICTORY_GPU_FILLED`,
//! `crate::texture::host_wrote`), not from when it has run: such a slot is
//! not held, and its makings are counted apart ([`CARD_FILLED`]).
//!
//! With the switch, and in a diagnostics build without it ([`counting`]):
//! every making of a title slot from such a view is counted by what the
//! copy had then ([`made`]), on the line every five seconds ([`line`]),
//! and the number of a copy's first submission with an upload is noted for
//! it (`crate::resource::HostTexture::first_upload`). The count changes
//! nothing it looks at: no texture or copy is made for it, no level asked
//! for, no copy marked used.
//!
//! Off when unset, for both console profiles alike: a build without the
//! diagnostics feature then does nothing of the above (no count, no note,
//! no line).
//!
//! The mechanism is that of VICTORY_SHOW_AFTER in foxhound
//! (crates/victory-gpu/src/descriptor/host.rs, 4000506) and of
//! LEONIDA_SHOW_AFTER in mandy (d3d12/crates/leonida-gpu/src/descriptor/host.rs,
//! fee07ff77), written afresh on this tree's copies and passes.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// Whether the rule is on (`VICTORY_SHOW_AFTER=1`; off when unset).
pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("VICTORY_SHOW_AFTER").is_some_and(|v| v == "1");
        if on {
            tracing::info!(
                most_frames = MOST_FRAMES,
                "a title slot shows a texture the title fills only once the submission with its first upload has run \
                 (VICTORY_SHOW_AFTER)"
            );
        }
        on
    })
}

/// Whether makings are counted and first uploads noted: with the rule on,
/// and in a diagnostics build whether it is on or not (the numbers say how
/// often a slot is made ahead of its upload without the rule). Elsewhere
/// nothing is looked up, noted or said: as before the rule was written.
pub(crate) fn counting() -> bool {
    cfg!(feature = "diagnostics") || on()
}

/// A slot held this many frames whose copy has had no upload run is made
/// as before.
pub(crate) const MOST_FRAMES: u64 = 30;

/// What a host copy holds of its texture when a slot is made from it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Fill {
    /// The host's own contents (it renders to it or writes it, a copy on
    /// the card filled it, or it is filled from another texture on the
    /// card): no upload from title memory to wait for.
    Own,
    /// The submission with its first upload has run.
    Run,
    /// Its first upload went to a submission that has not run yet.
    Sent,
    /// No upload into it went to a submission.
    Unsent,
}

impl Fill {
    /// Whether a list on the card reads what was uploaded.
    pub(crate) fn ready(self) -> bool {
        matches!(self, Fill::Own | Fill::Run)
    }
}

/// [`Fill`] of a copy: `host_own`, it holds the host's own contents;
/// `first_upload`, the number of the first submission with an upload into
/// it (0: none); `finished`, the last submission that has run. Pure, for
/// testing.
pub(crate) fn fill(host_own: bool, first_upload: u64, finished: u64) -> Fill {
    if host_own {
        Fill::Own
    } else if first_upload == 0 {
        Fill::Unsent
    } else if first_upload <= finished {
        Fill::Run
    } else {
        Fill::Sent
    }
}

/// What a title slot shows when it is about to be made from a view.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Shows {
    /// Null.
    Nothing,
    /// A stand-in that this making just ended (its descriptor is still in
    /// the slot, its texture about to be let go).
    StandinLeft,
    /// The very copy the new view is of, through an earlier view.
    ThisCopy,
    /// An earlier copy of the same placed texture.
    SameTexture,
    /// A view of something else.
    Other,
}

/// What a making of a title slot does with the rule on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum AtMake {
    /// Made now, as without the rule.
    AsBefore,
    /// Held: the slot stays as it is (`null`: made null first) until the
    /// copy's first upload has run.
    Hold { null: bool },
}

/// [`AtMake`] for a making of a slot that shows `shows` from a view whose
/// copy is at `fill`; `in_place`, a draw reads the title slot itself
/// through a table ([`in_place`]). Pure, for testing.
pub(crate) fn at_make(in_place: bool, fill: Fill, shows: Shows) -> AtMake {
    if in_place || fill.ready() || shows == Shows::ThisCopy {
        return AtMake::AsBefore;
    }
    AtMake::Hold { null: matches!(shows, Shows::StandinLeft | Shows::Other) }
}

/// What the start of a pass does with a held slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Step {
    /// Made from its view now: the upload has run.
    Show,
    /// Waits.
    Wait,
    /// Made from its view as before, its upload not run in
    /// [`MOST_FRAMES`] frames.
    GiveUp,
    /// No longer held, and left as it is: the title wrote the slot, it was
    /// made or made null since, or its view or its texture's copy is gone.
    End,
}

/// [`Step`] for a slot held since frame `since`: `as_held`, the slot shows
/// what it did when it was held and the title's record there is the one
/// held; `fill`, what its view's copy holds now (`None`: no view, or no
/// copy). Pure, for testing.
pub(crate) fn decide(frame: u64, since: u64, as_held: bool, fill: Option<Fill>) -> Step {
    match fill {
        _ if !as_held => Step::End,
        None => Step::End,
        Some(fill) if fill.ready() => Step::Show,
        Some(_) if frame > since + MOST_FRAMES => Step::GiveUp,
        Some(_) => Step::Wait,
    }
}

/// A title slot held back ([`Holds`]). `C`: the view's host copy, kept
/// alive (and so not let go as idle) until the slot shows it.
pub(crate) struct Hold<C> {
    /// The title's record the slot is to be made from.
    pub(crate) key: u64,
    /// The slot's descriptor in title memory.
    pub(crate) handle: u64,
    /// The frame it was held in.
    pub(crate) since: u64,
    /// What the heap's `made` holds for the slot while it is held (0, or
    /// the record of the earlier view it still shows).
    pub(crate) shown: u64,
    pub(crate) copy: C,
}

/// What [`Holds::written`] found for a making of a slot from a record.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Written {
    /// The slot is not held.
    NotHeld,
    /// Held for that record, and it stays held: the making has nothing to
    /// do.
    Stays,
    /// Held for that record; the making goes on ([`at_make`] then makes it
    /// as before, and [`Holds::release`] ends the hold).
    GoesOn,
    /// Held for another record: no longer held, the slot left as it is,
    /// and the making goes on from what it shows.
    Ended,
}

/// How [`Holds::release`] ended a hold.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Released {
    /// The slot is made now, its upload run, this many frames after it was
    /// held.
    Shown(u64),
    /// The slot is made as before for another reason (a draw reads it in
    /// place, it shows the copy already, the view is no texture's).
    Ended,
}

/// What a held slot is found to be at the start of a pass
/// ([`Holds::finish`]).
pub(crate) struct Look<C> {
    /// The slot shows what it did when it was held, and the title's record
    /// there is the one held.
    pub(crate) as_held: bool,
    /// The record's view is still there.
    pub(crate) view: bool,
    /// What the view's copy holds now, and that copy (none: no view, or
    /// its texture has no copy).
    pub(crate) copy: Option<(Fill, C)>,
}

/// A hold [`Holds::finish`] took out, and what is to be done with its
/// slot; `no_copy`: its view is there and its texture has no copy (the
/// slot waits in the queue again).
pub(crate) struct Done<C> {
    pub(crate) index: u32,
    pub(crate) hold: Hold<C>,
    pub(crate) step: Step,
    pub(crate) no_copy: bool,
}

/// The title slots held back, by slot: the bookkeeping of
/// `HostHeap::holds`, apart from the heap so that it runs without a
/// device. It writes no slot and counts nothing: each method says what
/// the caller is to do and to count.
///
/// A slot enters with [`Holds::hold`] and leaves by exactly one of: its
/// upload run or its wait over at the start of a pass ([`Holds::finish`]:
/// `Show`, `GiveUp`, `End`), a making that goes on as before
/// ([`Holds::release`]), a making from another record
/// ([`Holds::written`]), its stand-in shown ([`Holds::to_standin`]), or
/// the slot made null, stale or gone ([`Holds::end`]). No hold outlives
/// [`MOST_FRAMES`] frames of passes.
pub(crate) struct Holds<C> {
    by_slot: std::collections::HashMap<u32, Hold<C>>,
}

impl<C> Default for Holds<C> {
    fn default() -> Self {
        Holds { by_slot: std::collections::HashMap::new() }
    }
}

impl<C> Holds<C> {
    /// How many slots are held.
    pub(crate) fn len(&self) -> usize {
        self.by_slot.len()
    }

    /// Whether slot `index` is held.
    pub(crate) fn contains(&self, index: u32) -> bool {
        self.by_slot.contains_key(&index)
    }

    /// Slot `index` is no longer held, if it was (true): it was made null,
    /// its memory went, or the title wrote it with what is no view.
    pub(crate) fn end(&mut self, index: u32) -> bool {
        self.by_slot.remove(&index).is_some()
    }

    /// A stand-in for record `key` is ready to be shown in slot `index`:
    /// the hold, taken out, if the slot is held for that record and reads
    /// nothing meanwhile (one that still shows an earlier view of its
    /// texture keeps that, a better picture than a stand-in; a hold for
    /// another record is not the stand-in's). The caller shows the
    /// stand-in and keeps the copy beside it, for the stand-in's rule to
    /// change the slot over once the copy's first upload has run.
    pub(crate) fn to_standin(&mut self, index: u32, key: u64) -> Option<Hold<C>> {
        let hold = self.by_slot.get(&index)?;
        if hold.key != key || hold.shown != 0 {
            return None;
        }
        self.by_slot.remove(&index)
    }

    /// Slot `index` is about to be made from record `key` (`for_draw`: by
    /// a draw; `in_place`, as in [`at_make`]); `ready`: whether a list on
    /// the card reads what was uploaded into a held copy. The title
    /// writing back the record the slot is held for changes nothing, nor
    /// does a draw or the pass making it again while no upload has run (a
    /// table made afresh for every draw asks at every draw); a draw that
    /// reads the slot in place, or a making once the upload has run, goes
    /// on; any other record ends the hold.
    pub(crate) fn written(&mut self, index: u32, key: u64, for_draw: bool, in_place: bool, ready: impl FnOnce(&C) -> bool) -> Written {
        let Some(hold) = self.by_slot.get(&index) else { return Written::NotHeld };
        if hold.key == key {
            return if !for_draw || (!in_place && !ready(&hold.copy)) { Written::Stays } else { Written::GoesOn };
        }
        self.by_slot.remove(&index);
        Written::Ended
    }

    /// Slot `index` is made now, as before ([`AtMake::AsBefore`]), in
    /// `frame`; `ready`: its copy's upload has run. How its hold ended, if
    /// it was held.
    pub(crate) fn release(&mut self, index: u32, ready: bool, frame: u64) -> Option<Released> {
        let hold = self.by_slot.remove(&index)?;
        Some(if ready { Released::Shown(frame.saturating_sub(hold.since)) } else { Released::Ended })
    }

    /// Slot `index` is held ([`AtMake::Hold`]) in `frame` for record `key`
    /// at `handle`, showing `shown` meanwhile, its view's copy `copy`.
    /// True if it was not held already (one that was keeps the frame it
    /// was first held in: its wait is not begun again).
    pub(crate) fn hold(&mut self, index: u32, key: u64, handle: u64, frame: u64, shown: u64, copy: C) -> bool {
        match self.by_slot.entry(index) {
            std::collections::hash_map::Entry::Occupied(mut entry) => {
                let hold = entry.get_mut();
                (hold.key, hold.handle, hold.shown, hold.copy) = (key, handle, shown, copy);
                false
            }
            std::collections::hash_map::Entry::Vacant(entry) => {
                entry.insert(Hold { key, handle, since: frame, shown, copy });
                true
            }
        }
    }

    /// The start of a pass in `frame`: each held slot is looked at
    /// (`look`) and decided ([`decide`]). One that waits stays, with the
    /// copy its view names now; the others are taken out and given back
    /// with what to do: made from its view (`Show`, `GiveUp`) or left as
    /// it is (`End`).
    pub(crate) fn finish(&mut self, frame: u64, mut look: impl FnMut(u32, &Hold<C>) -> Look<C>) -> Vec<Done<C>> {
        let mut todo: Vec<(u32, Step, bool)> = Vec::new();
        for (&index, hold) in self.by_slot.iter_mut() {
            let Look { as_held, view, copy } = look(index, hold);
            let step = decide(frame, hold.since, as_held, copy.as_ref().map(|(fill, _)| *fill));
            match (step, copy) {
                (Step::Wait, Some((_, copy))) => hold.copy = copy,
                (Step::Wait, None) => {}
                (step, copy) => todo.push((index, step, as_held && view && copy.is_none())),
            }
        }
        todo.into_iter()
            .filter_map(|(index, step, no_copy)| self.by_slot.remove(&index).map(|hold| Done { index, hold, step, no_copy }))
            .collect()
    }
}

thread_local! {
    static IN_PLACE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Runs `f`, a draw's making of a title slot it reads in place through a
/// table: the slot is made at once ([`at_make`]).
pub(crate) fn in_place<T>(f: impl FnOnce() -> T) -> T {
    let before = IN_PLACE.replace(true);
    let r = f();
    IN_PLACE.set(before);
    r
}

/// Whether [`in_place`] runs on this thread.
pub(crate) fn in_place_now() -> bool {
    IN_PLACE.get()
}

/// Since the start: title slots made from a view of a texture the title
/// fills (a copy with the host's own contents is not counted); of them,
/// with no upload into the copy sent, and with one sent that had not run;
/// of those two, for a draw that reads the slot in place; slots held by
/// the rule; slots that kept their stand-in for it; held slots made once
/// the upload had run, the frames they were held (summed) and the most;
/// held slots made after [`MOST_FRAMES`] with no upload run; holds ended
/// by something else; slots held now; held slots given the stand-in
/// queued for them; and, not among the first, title slots made from a copy
/// taken for the host's own because a copy on the card filled it.
pub(crate) static COUNTS: [AtomicU64; 14] = [const { AtomicU64::new(0) }; 14];
pub(crate) const MADE: usize = 0;
pub(crate) const UNSENT: usize = 1;
pub(crate) const UNRUN: usize = 2;
pub(crate) const EARLY_IN_PLACE: usize = 3;
pub(crate) const HELD: usize = 4;
pub(crate) const STANDIN_KEPT: usize = 5;
pub(crate) const SHOWN: usize = 6;
pub(crate) const FRAMES: usize = 7;
pub(crate) const FRAMES_MOST: usize = 8;
pub(crate) const GAVE_UP: usize = 9;
pub(crate) const ENDED: usize = 10;
pub(crate) const NOW: usize = 11;
/// Held slots that were given the stand-in queued for them
/// ([`Holds::to_standin`]).
pub(crate) const TO_STANDIN: usize = 12;
/// Title slots made from a copy of a texture the title fills that a copy
/// on the card filled (`VICTORY_GPU_FILLED`): the host's own, and so never
/// held nor counted in [`MADE`], from the submission that commits the
/// fill on, whether it has run or not. An upper bound of the makings
/// ahead of a fill: most are of copies filled long ago.
pub(crate) const CARD_FILLED: usize = 13;

pub(crate) fn count(i: usize, n: u64) {
    COUNTS[i].fetch_add(n, Relaxed);
}

/// A title slot was made from a view of a texture the title fills whose
/// copy was at `fill` (`in_place` as in [`at_make`]).
pub(crate) fn made(fill: Fill, in_place: bool) {
    let early = match fill {
        Fill::Own => return,
        Fill::Run => None,
        Fill::Sent => Some(UNRUN),
        Fill::Unsent => Some(UNSENT),
    };
    count(MADE, 1);
    if let Some(early) = early {
        count(early, 1);
        if in_place {
            count(EARLY_IN_PLACE, 1);
        }
    }
}

/// A held slot was made `frames` frames after it was held, its upload run.
pub(crate) fn shown(frames: u64) {
    count(SHOWN, 1);
    count(FRAMES, frames);
    COUNTS[FRAMES_MOST].fetch_max(frames, Relaxed);
}

/// The slots held now.
/// shortcut: of the heap whose holds changed last (one view heap in the
/// titles run so far).
pub(crate) fn holding(now: usize) {
    COUNTS[NOW].store(now as u64, Relaxed);
}

/// [`line`]'s text for counts `c` ([`COUNTS`]), `on` as [`on`]. Pure, for
/// testing.
fn text(c: &[u64; 14], on: bool) -> String {
    format!(
        "show after: title slots made from a texture the title fills {} since the start; of them before its first upload \
         was sent {}, sent but not run {} (of both, for a draw reading the slot in place {}); held {} (now {}), kept on \
         their stand-in {}, given their stand-in {}, shown after {} (frames held {}, most {}), shown without after \
         {MOST_FRAMES} frames {}, holds ended {}; made from a copy filled on the card, its fill run or not, and not \
         counted above {} (VICTORY_SHOW_AFTER {})",
        c[MADE],
        c[UNSENT],
        c[UNRUN],
        c[EARLY_IN_PLACE],
        c[HELD],
        c[NOW],
        c[STANDIN_KEPT],
        c[TO_STANDIN],
        c[SHOWN],
        c[FRAMES],
        c[FRAMES_MOST],
        c[GAVE_UP],
        c[ENDED],
        c[CARD_FILLED],
        if on { "on" } else { "off" }
    )
}

/// The line every five seconds: with the rule on, or when slots were made
/// since the last one (none is counted where [`counting`] is not).
pub(crate) fn line() -> Option<String> {
    static LAST: AtomicU64 = AtomicU64::new(0);
    let c: [u64; 14] = std::array::from_fn(|i| COUNTS[i].load(Relaxed));
    let on = on();
    // (A making from a card-filled copy says nothing new by itself.)
    if LAST.swap(c[MADE], Relaxed) == c[MADE] && !on {
        return None;
    }
    Some(text(&c, on))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_copy_is_ready_only_once_its_first_upload_has_run() {
        // No upload sent; sent on submission 50, run or not.
        assert_eq!(fill(false, 0, 1000), Fill::Unsent);
        assert_eq!(fill(false, 50, 49), Fill::Sent);
        assert_eq!(fill(false, 50, 50), Fill::Run);
        assert_eq!(fill(false, 50, 51), Fill::Run);
        // The host's own contents: nothing to wait for, upload or not.
        assert_eq!(fill(true, 0, 0), Fill::Own);
        assert_eq!(fill(true, 50, 49), Fill::Own);
        assert!(Fill::Own.ready() && Fill::Run.ready());
        // Fails with `Sent` called ready: a list sent before the upload's
        // and still on the card reads the copy empty.
        assert!(!Fill::Sent.ready() && !Fill::Unsent.ready());
    }

    /// Unset (as the tests run), nothing is counted or noted but in a
    /// diagnostics build.
    #[test]
    fn makings_are_counted_with_the_rule_or_in_a_diagnostics_build_only() {
        if std::env::var_os("VICTORY_SHOW_AFTER").is_none() {
            assert!(!on());
            assert_eq!(counting(), cfg!(feature = "diagnostics"));
        } else {
            assert!(counting() || !on());
        }
    }

    #[test]
    fn a_slot_is_held_only_for_a_copy_whose_upload_has_not_run() {
        for shows in [Shows::Nothing, Shows::StandinLeft, Shows::ThisCopy, Shows::SameTexture, Shows::Other] {
            // Uploaded and run, or the host's own: as before.
            assert_eq!(at_make(false, Fill::Run, shows), AtMake::AsBefore);
            assert_eq!(at_make(false, Fill::Own, shows), AtMake::AsBefore);
            // A draw that reads the slot in place uploads ahead of itself.
            assert_eq!(at_make(true, Fill::Unsent, shows), AtMake::AsBefore);
            assert_eq!(at_make(true, Fill::Sent, shows), AtMake::AsBefore);
        }
        for fill in [Fill::Unsent, Fill::Sent] {
            // A null slot stays null, an earlier copy of the texture stays.
            assert_eq!(at_make(false, fill, Shows::Nothing), AtMake::Hold { null: false });
            assert_eq!(at_make(false, fill, Shows::SameTexture), AtMake::Hold { null: false });
            // A stand-in let go, another texture's view: null meanwhile.
            assert_eq!(at_make(false, fill, Shows::StandinLeft), AtMake::Hold { null: true });
            assert_eq!(at_make(false, fill, Shows::Other), AtMake::Hold { null: true });
            // The slot shows that copy already: holding it back hides nothing.
            assert_eq!(at_make(false, fill, Shows::ThisCopy), AtMake::AsBefore);
        }
    }

    #[test]
    fn a_held_slot_is_made_when_the_upload_has_run_and_never_waits_for_good() {
        // Held in frame 10; the pass's list goes to submission 50.
        assert_eq!(decide(10, 10, true, Some(fill(false, 0, 49))), Step::Wait);
        assert_eq!(decide(11, 10, true, Some(fill(false, 50, 49))), Step::Wait);
        assert_eq!(decide(11, 10, true, Some(fill(false, 50, 50))), Step::Show);
        // A copy the card filled meanwhile.
        assert_eq!(decide(11, 10, true, Some(Fill::Own)), Step::Show);
        // No upload run in `MOST_FRAMES`: as before.
        assert_eq!(decide(10 + MOST_FRAMES, 10, true, Some(Fill::Unsent)), Step::Wait);
        assert_eq!(decide(10 + MOST_FRAMES + 1, 10, true, Some(Fill::Unsent)), Step::GiveUp);
        assert_eq!(decide(10 + MOST_FRAMES + 1, 10, true, Some(Fill::Sent)), Step::GiveUp);
        // Written, made or made null since; its view or copy gone: left.
        assert_eq!(decide(11, 10, false, Some(Fill::Run)), Step::End);
        assert_eq!(decide(11, 10, true, None), Step::End);
        assert_eq!(decide(10 + MOST_FRAMES + 1, 10, false, Some(Fill::Unsent)), Step::End);
    }

    /// The pass makes a null slot's copy in frame 10 and records its upload
    /// on a list that goes to submission `sent` some frames later; the
    /// card finishes one submission a frame, `lag` behind. Whatever the
    /// timing, the slot is made only in a frame where every submission up
    /// to the upload's has run: no list on the card reads the copy empty.
    #[test]
    fn no_list_on_the_card_reads_a_held_slots_copy_before_its_upload() {
        for sent_after in 0..4u64 {
            for lag in 0..6u64 {
                let sent = 100 + sent_after;
                assert_eq!(at_make(false, fill(false, 0, 99), Shows::Nothing), AtMake::Hold { null: false });
                let mut shown_at = None;
                for frame in 10..10 + MOST_FRAMES {
                    let started = 100 + (frame - 10);
                    let finished = started.saturating_sub(lag);
                    let first_upload = if started >= sent { sent } else { 0 };
                    match decide(frame, 10, true, Some(fill(false, first_upload, finished))) {
                        Step::Show => {
                            assert!(first_upload != 0 && finished >= sent, "shown with the upload not run");
                            shown_at = Some(frame);
                            break;
                        }
                        Step::Wait => assert!(first_upload == 0 || finished < sent, "waits for an upload that has run"),
                        step => panic!("{step:?} in frame {frame}"),
                    }
                }
                // As soon as it has run, and no later.
                assert_eq!(shown_at, Some(10 + sent_after + lag), "sent {sent_after} frames later, the card {lag} behind");
            }
        }
    }

    /// Each way out of the table, one at a time.
    #[test]
    fn a_hold_leaves_the_table_by_one_way_and_keeps_its_first_frame() {
        let mut holds: Holds<u32> = Holds::default();
        assert!(!holds.end(3) && holds.release(3, true, 9).is_none());
        assert_eq!(holds.written(3, 70, false, false, |_| unreachable!()), Written::NotHeld);
        // Held in frame 10 for record 70, copy 1.
        assert!(holds.hold(3, 70, 0x1000, 10, 0, 1));
        assert!(holds.contains(3) && !holds.contains(4) && holds.len() == 1);
        // The title writes the record back, the pass asks again: it stays,
        // whatever the copy holds (the start of a pass shows it).
        assert_eq!(holds.written(3, 70, false, false, |_| true), Written::Stays);
        // A draw asks again while the upload has not run: it stays; once
        // it has, or reading the slot in place, the making goes on.
        assert_eq!(holds.written(3, 70, true, false, |&copy| copy != 1), Written::Stays);
        assert_eq!(holds.written(3, 70, true, false, |&copy| copy == 1), Written::GoesOn);
        assert_eq!(holds.written(3, 70, true, true, |_| false), Written::GoesOn);
        assert!(holds.contains(3));
        // Held again (not reached through a making, which asks `written`
        // first): the frame it was first held in stays, so the wait ends.
        assert!(!holds.hold(3, 70, 0x1000, 25, 0, 2));
        assert_eq!(holds.release(3, true, 26), Some(Released::Shown(16)));
        assert!(holds.len() == 0);
        // Made as before with no upload run: ended, not shown.
        assert!(holds.hold(3, 70, 0x1000, 30, 0, 1));
        assert_eq!(holds.release(3, false, 31), Some(Released::Ended));
        // Another record: ended at once.
        assert!(holds.hold(3, 70, 0x1000, 40, 0, 1));
        assert_eq!(holds.written(3, 71, false, false, |_| unreachable!()), Written::Ended);
        assert!(!holds.contains(3) && !holds.end(3));
        // Made null: ended.
        assert!(holds.hold(5, 80, 0x2000, 40, 0, 1));
        assert!(holds.end(5) && holds.len() == 0);
        // A stand-in ready for the record held, the slot reading nothing:
        // the hold goes to it, with its copy. Not one for another record,
        // nor where the slot still shows an earlier view.
        assert!(holds.hold(6, 90, 0x3000, 50, 0, 7));
        assert!(holds.to_standin(6, 91).is_none() && holds.to_standin(7, 90).is_none() && holds.contains(6));
        let hold = holds.to_standin(6, 90).expect("held for that record");
        assert_eq!((hold.key, hold.handle, hold.since, hold.copy), (90, 0x3000, 50, 7));
        assert!(!holds.contains(6));
        assert!(holds.hold(6, 90, 0x3000, 50, 89, 7));
        assert!(holds.to_standin(6, 90).is_none() && holds.contains(6));
    }

    /// The start of a pass: a waiting hold stays (with the copy its view
    /// names now), the others leave with what to do.
    #[test]
    fn the_start_of_a_pass_takes_out_every_hold_that_does_not_wait() {
        let mut holds: Holds<u32> = Holds::default();
        for index in 0..6 {
            assert!(holds.hold(index, 100 + u64::from(index), 0, 10, 0, index));
        }
        let look = |index: u32, hold: &Hold<u32>| {
            assert_eq!((hold.key, hold.since, hold.copy), (100 + u64::from(index), 10, index));
            match index {
                // Upload run; upload sent, not run (a new copy since).
                0 => Look { as_held: true, view: true, copy: Some((Fill::Run, 0)) },
                1 => Look { as_held: true, view: true, copy: Some((Fill::Sent, 91)) },
                // No upload sent; the title wrote the slot; the view's
                // texture has no copy; the view is gone.
                2 => Look { as_held: true, view: true, copy: Some((Fill::Unsent, 2)) },
                3 => Look { as_held: false, view: false, copy: None },
                4 => Look { as_held: true, view: true, copy: None },
                _ => Look { as_held: true, view: false, copy: None },
            }
        };
        let mut done = holds.finish(11, look);
        done.sort_by_key(|d| d.index);
        let got: Vec<_> = done.iter().map(|d| (d.index, d.step, d.no_copy, d.hold.key)).collect();
        assert_eq!(got, [(0, Step::Show, false, 100), (3, Step::End, false, 103), (4, Step::End, true, 104), (5, Step::End, false, 105)]);
        assert!(holds.contains(1) && holds.contains(2) && holds.len() == 2);
        // The waiting ones give up after `MOST_FRAMES`, and not before;
        // slot 1 waits with the copy its view named at the last pass.
        let waits = |index: u32, hold: &Hold<u32>| {
            assert_eq!(hold.copy, if index == 1 { 91 } else { 2 });
            Look { as_held: true, view: true, copy: Some((Fill::Sent, hold.copy)) }
        };
        assert!(holds.finish(10 + MOST_FRAMES, waits).is_empty());
        let done = holds.finish(10 + MOST_FRAMES + 1, waits);
        assert!(done.len() == 2 && done.iter().all(|d| d.step == Step::GiveUp && !d.no_copy));
        assert!(holds.len() == 0);
    }

    /// A heap's slots without a device, driven as `HostHeap::mirror` and
    /// the pass drive the table: what each slot shows, the record the
    /// title has there, each copy's upload and the submission it went to.
    struct Slots {
        /// By slot: the record it shows (0: null) and the copy it shows.
        made: Vec<u64>,
        showing: Vec<Option<usize>>,
        /// By slot: the title's record there.
        record: Vec<u64>,
        holds: Holds<usize>,
        /// By copy: the number of the submission its first upload went to
        /// (0: none yet), as `HostTexture::first_upload` notes it; the
        /// submission its upload is to go to (`u64::MAX`: never: the copy
        /// is filled or left some way the rule is not told of); its
        /// texture.
        copies: Vec<(u64, u64, u32)>,
        /// By record: its copy.
        copy_of: std::collections::HashMap<u64, usize>,
        /// Held, shown after, given up, ended, given a stand-in.
        tally: [u64; 5],
        /// By slot: the copy made beside the stand-in it shows (the
        /// stand-in's rule changes the slot over once its upload has run).
        standin: Vec<Option<usize>>,
        /// The frame, the last submission sent and the last one run.
        frame: u64,
        started: u64,
        finished: u64,
        /// Makings that showed a copy whose upload had not run: by a draw
        /// reading the slot in place, by giving up, by any other way.
        early: [u64; 3],
    }

    impl Slots {
        /// Whether the submission with copy `c`'s first upload has run,
        /// by the card's own state (not by the note the rule reads).
        fn on_the_card(&self, c: usize) -> bool {
            self.copies[c].1 <= self.finished
        }

        fn fill(&self, c: usize) -> Fill {
            fill(false, self.copies[c].0, self.finished)
        }

        /// The title writes slot `i` with record `key`, a view of
        /// `texture` whose copy's upload is to go to submission `sends`.
        fn title_writes(&mut self, i: usize, key: u64, texture: u32, sends: u64) {
            self.record[i] = key;
            self.copies.push((0, sends, texture));
            self.copy_of.insert(key, self.copies.len() - 1);
            // (The model's stand-in is left at any other record.)
            self.standin[i] = None;
            // `mirror` for a write: a hold for another record ends.
            if self.holds.len() > 0 && self.holds.written(i as u32, key, false, false, |_| unreachable!()) == Written::Ended {
                self.tally[3] += 1;
            }
        }

        /// The slot is made null (stale, its memory gone).
        fn nulled(&mut self, i: usize) {
            if self.holds.end(i as u32) {
                self.tally[3] += 1;
            }
            (self.made[i], self.showing[i], self.record[i], self.standin[i]) = (0, None, 0, None);
        }

        /// A stand-in queued for slot `i`'s record has had its fill run:
        /// `HostHeap::standin_show`. Shown only on a slot that reads
        /// nothing; on a held one, in place of its wait.
        fn standin_ready(&mut self, i: usize) {
            if self.record[i] == 0 || self.made[i] != 0 || self.standin[i].is_some() {
                return;
            }
            if let Some(hold) = self.holds.to_standin(i as u32, self.record[i]) {
                self.tally[4] += 1;
                self.standin[i] = Some(hold.copy);
            } else {
                // Not held (a held slot's `made` is what it shows: 0 here,
                // so a hold there is for this record and was taken).
                assert!(!self.holds.contains(i as u32));
            }
        }

        /// A making of slot `i` from the title's record there, by the pass
        /// or (`for_draw`) a draw, `in_place` or not: `mirror`'s steps.
        fn make(&mut self, i: usize, for_draw: bool, in_place: bool) {
            let key = self.record[i];
            if key == 0 || self.made[i] == key {
                return;
            }
            // A slot showing a stand-in keeps it, its copy beside, unless
            // a draw reads the slot in place (the stand-in's rule; a slot
            // with a stand-in is not held).
            if self.standin[i].is_some() {
                assert!(!self.holds.contains(i as u32));
                if !in_place {
                    return;
                }
                self.standin[i] = None;
            }
            let (finished, copies) = (self.finished, &self.copies);
            if self.holds.len() > 0 {
                match self.holds.written(i as u32, key, for_draw, in_place, |&c| fill(false, copies[c].0, finished).ready()) {
                    Written::Stays => {
                        // A draw that reads the slot in place is never left
                        // with it held.
                        assert!(!in_place);
                        return;
                    }
                    Written::Ended => self.tally[3] += 1,
                    Written::NotHeld | Written::GoesOn => {}
                }
            }
            let copy = self.copy_of[&key];
            let fill = self.fill(copy);
            let shows = match self.showing[i] {
                None => Shows::Nothing,
                Some(c) if c == copy => Shows::ThisCopy,
                Some(c) if self.copies[c].2 == self.copies[copy].2 => Shows::SameTexture,
                Some(_) => Shows::Other,
            };
            // The caller records the copy's upload on its list either way
            // (it goes to the submission the model drew for it).
            match at_make(in_place, fill, shows) {
                AtMake::AsBefore => {
                    match self.holds.release(i as u32, fill.ready(), self.frame) {
                        Some(Released::Shown(_)) => self.tally[1] += 1,
                        Some(Released::Ended) => self.tally[3] += 1,
                        None => {}
                    }
                    if !self.on_the_card(copy) && shows != Shows::ThisCopy {
                        self.early[if in_place { 0 } else { 2 }] += 1;
                    }
                    (self.made[i], self.showing[i]) = (key, Some(copy));
                }
                AtMake::Hold { null } => {
                    if null {
                        // `unmake`: ends a hold of the slot's too.
                        if self.holds.end(i as u32) {
                            self.tally[3] += 1;
                        }
                        (self.made[i], self.showing[i]) = (0, None);
                    }
                    if self.holds.hold(i as u32, key, i as u64, self.frame, self.made[i], copy) {
                        self.tally[0] += 1;
                    }
                }
            }
        }

        /// The start of a pass: `HostHeap::standin_finish` (a slot on its
        /// stand-in changes over once its copy's first upload has run),
        /// then `HostHeap::show_after_finish`.
        fn pass_starts(&mut self) {
            for i in 0..self.made.len() {
                if let Some(copy) = self.standin[i]
                    && self.fill(copy).ready()
                {
                    assert!(self.on_the_card(copy), "slot {i} changed over from its stand-in with its upload not run");
                    (self.made[i], self.showing[i], self.standin[i]) = (self.record[i], Some(copy), None);
                }
            }
            let (made, record, copy_of, copies, finished) = (&self.made, &self.record, &self.copy_of, &self.copies, self.finished);
            let done = self.holds.finish(self.frame, |index, hold| {
                let i = index as usize;
                let as_held = record[i] == hold.key && made[i] == hold.shown;
                let copy = as_held.then(|| copy_of[&hold.key]);
                Look { as_held, view: as_held, copy: copy.map(|c| (fill(false, copies[c].0, finished), c)) }
            });
            for Done { index, hold, step, .. } in done {
                let i = index as usize;
                match step {
                    Step::Show => {
                        // By the card's own state: every submission up to
                        // the upload's has run.
                        assert!(self.on_the_card(hold.copy), "slot {i} shown with its upload not run");
                        self.tally[1] += 1;
                    }
                    Step::GiveUp => {
                        assert!(self.frame > hold.since + MOST_FRAMES);
                        self.early[1] += u64::from(!self.on_the_card(hold.copy));
                        self.tally[2] += 1;
                    }
                    Step::End => {
                        self.tally[3] += 1;
                        continue;
                    }
                    Step::Wait => unreachable!(),
                }
                (self.made[i], self.showing[i]) = (hold.key, Some(hold.copy));
            }
        }

        /// The frame ends: its submission is sent with the uploads that
        /// were to go to it, and the card finishes up to `lag` behind.
        fn frame_ends(&mut self, lag: u64) {
            self.started += 1;
            for copy in &mut self.copies {
                if copy.1 == self.started && copy.0 == 0 {
                    copy.0 = self.started;
                }
            }
            self.finished = self.finished.max(self.started.saturating_sub(lag));
            self.frame += 1;
        }

        /// What holds at every step.
        fn check(&self) {
            let [held, shown, gave_up, ended, to_standin] = self.tally;
            // Every hold is in the table or left it by exactly one way.
            assert_eq!(held, shown + gave_up + ended + to_standin + self.holds.len() as u64);
            for i in 0..self.made.len() {
                // A held slot never shows the record it is held for.
                assert!(!self.holds.contains(i as u32) || self.made[i] != self.record[i] || self.record[i] == 0);
            }
        }
    }

    /// The table over a heap's slots without a device, as `mirror` and the
    /// pass drive it, for thousands of frames of title writes, makings by
    /// the pass and by draws (reading the slot in place or not), stand-ins
    /// made ready, slots made null, uploads that go to a submission the
    /// same frame, frames later or never, and a card up to five
    /// submissions behind:
    ///
    /// - a held slot is shown only once every submission up to the one
    ///   with its copy's first upload has run, judged by the card's state
    ///   and not by the note the rule reads; apart from a draw reading the
    ///   slot in place and a slot given up after [`MOST_FRAMES`], no
    ///   making shows a copy whose upload has not run;
    /// - no hold is lost or left for good: each leaves the table by one
    ///   counted way, none is older than [`MOST_FRAMES`] frames after a
    ///   pass, and once the title stops, every hold is gone within
    ///   [`MOST_FRAMES`] + 1 passes, also those whose upload never comes;
    /// - a draw that reads its slot in place always has it made;
    /// - a stand-in ready for a held slot that reads nothing takes the
    ///   hold over, and the slot changes over from it only once the
    ///   copy's upload has run.
    #[test]
    fn the_table_over_a_heaps_slots_never_shows_early_and_never_holds_for_good() {
        const SLOTS: usize = 24;
        let mut dice = 0x5107_AF7E_u64;
        let mut roll = |n: u64| {
            dice ^= dice << 13;
            dice ^= dice >> 7;
            dice ^= dice << 17;
            dice % n
        };
        let mut s = Slots {
            made: vec![0; SLOTS],
            showing: vec![None; SLOTS],
            record: vec![0; SLOTS],
            holds: Holds::default(),
            copies: Vec::new(),
            copy_of: std::collections::HashMap::new(),
            tally: [0; 5],
            standin: vec![None; SLOTS],
            frame: 1,
            started: 100,
            finished: 100,
            early: [0; 3],
        };
        let (mut key, mut texture) = (1000u64, 1u32);
        let mut in_place_made = 0;
        for _ in 0..12_000 {
            s.pass_starts();
            s.check();
            // After a pass no hold is older than the wait allows.
            assert!(s.holds.by_slot.values().all(|hold| s.frame <= hold.since + MOST_FRAMES));
            for _ in 0..roll(6) {
                let i = roll(SLOTS as u64) as usize;
                match roll(11) {
                    // The title writes the slot: a new texture, or another
                    // view of the texture it has a view of there; its
                    // upload goes to this frame's submission, a later one,
                    // or none.
                    0..=3 => {
                        key += 1;
                        let of = if s.record[i] != 0 && roll(3) == 0 {
                            s.copies[s.copy_of[&s.record[i]]].2
                        } else {
                            texture += 1;
                            texture
                        };
                        let sends = match roll(8) {
                            0 => u64::MAX,
                            n => s.started + 1 + n % 4,
                        };
                        s.title_writes(i, key, of, sends);
                    }
                    4..=6 => s.make(i, false, false),
                    7 => s.make(i, true, false),
                    8 => {
                        let had = s.record[i] != 0;
                        s.make(i, true, true);
                        // In place: made, whatever the copy holds.
                        assert!(!had || s.made[i] == s.record[i]);
                        in_place_made += u64::from(had);
                    }
                    9 => s.nulled(i),
                    _ => s.standin_ready(i),
                }
                s.check();
            }
            s.frame_ends(roll(6));
        }
        // The title stops: every hold leaves within the wait, the ones
        // whose upload never comes too.
        for _ in 0..=MOST_FRAMES {
            s.pass_starts();
            s.check();
            s.frame_ends(0);
        }
        assert_eq!(s.holds.len(), 0, "holds left for good");
        let [held, shown, gave_up, ended, to_standin] = s.tally;
        assert_eq!(held, shown + gave_up + ended + to_standin);
        // Nothing shown ahead of its upload but in place or given up.
        assert_eq!(s.early[2], 0, "{} makings showed a copy whose upload had not run", s.early[2]);
        // The run held, showed, gave up and ended many slots, and made
        // many in place ahead of their upload.
        assert!(
            held > 1000
                && shown > 500
                && gave_up > 20
                && ended > 100
                && to_standin > 50
                && in_place_made > 500
                && s.early[0] > 100
                && s.early[1] > 20,
            "{:?} {in_place_made} {:?}",
            s.tally,
            s.early
        );
    }

    #[test]
    fn makings_are_counted_by_what_the_copy_held() {
        let before: [u64; 14] = std::array::from_fn(|i| COUNTS[i].load(Relaxed));
        made(Fill::Own, false);
        made(Fill::Run, false);
        made(Fill::Sent, false);
        made(Fill::Unsent, false);
        made(Fill::Unsent, true);
        shown(3);
        let d = |i: usize| COUNTS[i].load(Relaxed) - before[i];
        // The host's own copy is not one the title fills.
        assert_eq!([d(MADE), d(UNSENT), d(UNRUN), d(EARLY_IN_PLACE)], [4, 2, 1, 1]);
        assert_eq!([d(SHOWN), d(FRAMES)], [1, 3]);
        assert!(COUNTS[FRAMES_MOST].load(Relaxed) >= 3);
    }

    #[test]
    fn the_line_names_what_was_shown_early_and_what_was_held() {
        let mut c = [0u64; 14];
        c[TO_STANDIN] = 6;
        c[CARD_FILLED] = 77;
        c[MADE] = 900;
        c[UNSENT] = 40;
        c[UNRUN] = 2;
        c[EARLY_IN_PLACE] = 5;
        c[HELD] = 37;
        c[NOW] = 1;
        c[SHOWN] = 35;
        c[FRAMES] = 70;
        c[FRAMES_MOST] = 4;
        c[GAVE_UP] = 1;
        let t = text(&c, true);
        assert!(t.contains("made from a texture the title fills 900"), "{t}");
        assert!(t.contains("before its first upload was sent 40, sent but not run 2"), "{t}");
        assert!(t.contains("in place 5"), "{t}");
        assert!(t.contains("held 37 (now 1)"), "{t}");
        assert!(t.contains("given their stand-in 6, shown after 35 (frames held 70, most 4)"), "{t}");
        assert!(t.contains("its fill run or not, and not counted above 77"), "{t}");
        assert!(t.contains("shown without after 30 frames 1"), "{t}");
        assert!(t.ends_with("(VICTORY_SHOW_AFTER on)"), "{t}");
        assert!(text(&c, false).ends_with("(VICTORY_SHOW_AFTER off)"));
    }

    #[test]
    fn in_place_holds_only_while_the_draw_makes_its_slot() {
        assert!(!in_place_now());
        assert!(in_place(in_place_now));
        assert!(!in_place_now());
    }
}
