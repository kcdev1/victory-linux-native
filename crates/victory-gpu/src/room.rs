//! Room on the card for textures picked by index (`draw.rs`
//! `heap_textures`): when a due slot's texture does not fit under the line
//! of `crate::resource::room_balance`, host copies of textures the title
//! fills that nothing asked for lately are let go to make room for it,
//! instead of the slot being refused frame after frame.
//!
//! Why: on the Series S profile the pass refused some 570 due slots a frame
//! for want of room and uploaded about 6 fresh ones (pedS); a face's albedo
//! (256x256, slot 105596) waited 'due now' for 65 frames and more with its
//! memory all mapped, and the ped shader read null. The card held 2.2 GB of
//! host copies of title textures, each kept by the descriptor slots that
//! show it (`HostHeap::kept`), however long ago anything asked for it; the
//! idle sweep (`crate::resource::let_go_idle`) lets go only of copies no
//! slot shows.
//!
//! What goes, and what does not:
//! - only a copy the title fills and the host never wrote (its contents
//!   are in title memory, and the next use makes it again);
//! - not one a list holds, nor one any other slot (a list's table, another
//!   heap) or a submission that may still run names: the reference count
//!   of its host texture must be the copy's own and the heap's title slots
//!   that show it (none, for a copy no slot shows), checked before the
//!   slots are made null and again as it goes; both are retired
//!   (`crate::host::retire`) until the submissions running now are done;
//! - not one a draw read through a table lately ([`READ_FRAMES`]), nor one
//!   anything asked for within [`idle`] (60 s unless said): draws that read
//!   a texture through a table ask for it each time, and the pass notes
//!   when it last served each slot (an upload, a look again at whether the
//!   title filled it: `HostHeap::served`), which keeps the copy the slot
//!   shows for as long;
//! - of the rest, the ones no slot shows first (a slot made null when its
//!   memory was streamed out, or written with another view: speculative),
//!   then the least recently asked for or served, the largest first among
//!   equals, until the bytes let go meet the need ([`take_until`]: only
//!   copies that did go count).
//!
//! How much ([`need`]): what the refused slots want, plus at most a share
//! of what the card is over the line by, less what was let go and is not
//! freed yet; nothing at all when the idle copies could not bring the card
//! under the line with the wanted bytes (memory letting go cannot free:
//! targets, buffer copies). And a guard ([`Guard`]): when letting go of
//! copies does not lower the card's use as the driver tells it (a driver
//! that suballocates), no room is made for a while.
//!
//! A copy of a texture that may lose its top mip (`resource::mip_droppable`)
//! comes back without it when it is made again ([`mips`]), only where top
//! mips are dropped at all (`VICTORY_TEXTURE_MIP_DROP` 1 or auto).
//!
//! The room shows in the card's use only once the retired copies are freed;
//! the bytes let go and not freed yet ([`PENDING`]) count as room made, so
//! the next passes do not let go of more for the same slots. No new copy is
//! made past the line meanwhile: the pass hands out the room under the line
//! slot by slot ([`fits`]), where it used to make copies for the whole pass
//! once it found the card under the line. The cap is never raised.
//!
//! The title slots made null are due again in a turn of their own
//! (`TextureQueue`: one slot looked at before, one let go, one fresh), so
//! a backlog of fresh slots does not keep them null; each comes back with
//! the served mark that keeps it for [`idle`] again.
//! `VICTORY_TEXTURE_MAKE_ROOM=0`: slots that do not fit are refused, as
//! before.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// Whether room is made for textures picked by index
/// (`VICTORY_TEXTURE_MAKE_ROOM=0`: no). Not in a replay: its copies may
/// hold what title memory there cannot give again.
pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let on = *ON.get_or_init(|| {
        let on = std::env::var_os("VICTORY_TEXTURE_MAKE_ROOM").is_none_or(|v| v != "0");
        tracing::info!(
            on,
            idle_ms = idle().0,
            mips = mips(),
            "textures picked by index: room is made for due slots by letting go of idle host copies \
             (VICTORY_TEXTURE_MAKE_ROOM=0: they are refused)"
        );
        on
    });
    #[cfg(feature = "diagnostics")]
    let on = on && !crate::replay::replaying();
    on
}

/// How long a host copy must have gone unasked for and its slots unserved
/// to be let go for room: `VICTORY_TEXTURE_ROOM_IDLE_MS` milliseconds
/// (60,000 unless said, at least 1,000) and [`IDLE_FRAMES`] frames, both.
/// A face on screen is sampled by index, which nothing tells: the pass
/// serves its slot last at its final look again (`draw::RECHECK_FRAMES`,
/// 576 frames after the upload), and only this keeps the copy after that.
pub(crate) fn idle() -> (u64, u64) {
    static MS: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    let ms = *MS.get_or_init(|| {
        std::env::var("VICTORY_TEXTURE_ROOM_IDLE_MS")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .map_or(60_000, |ms| ms.max(1_000))
    });
    (ms, IDLE_FRAMES)
}

/// The frames of [`idle`]: at the title's six frames a second the
/// milliseconds decide, at sixty these.
pub(crate) const IDLE_FRAMES: u64 = 30;

/// A slot read through a table within this many frames keeps its copy.
pub(crate) const READ_FRAMES: u64 = 120;

/// Most host copies let go at one time.
pub(crate) const MOST: usize = 2048;

/// Whether copies let go for room that may lose their top mip come back
/// without it: only where top mips are dropped at all
/// (`VICTORY_TEXTURE_MIP_DROP` 1 or auto; unset or 0 keeps every mip, and
/// so does this), and not with `VICTORY_TEXTURE_ROOM_MIPS=0`.
pub(crate) fn mips() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        crate::resource::mip_drop_mode() != 0
            && std::env::var_os("VICTORY_TEXTURE_ROOM_MIPS").is_none_or(|v| v != "0")
    })
}

/// Bytes of host copies let go for room and not freed yet (a running
/// submission may still read them): [`Freeing`] gives them back.
pub(crate) static PENDING: AtomicU64 = AtomicU64::new(0);

/// Retired with a host copy let go for room: its bytes leave [`PENDING`]
/// when it is freed.
pub(crate) struct Freeing(u64);

impl Freeing {
    pub(crate) fn new(bytes: u64) -> Self {
        PENDING.fetch_add(bytes, Relaxed);
        Freeing(bytes)
    }
}

impl Drop for Freeing {
    fn drop(&mut self) {
        PENDING.fetch_sub(self.0, Relaxed);
    }
}

/// Since the last five-second line: times room was asked for; host copies
/// let go and their bytes; of them, copies that come back without their
/// top mip; title slots made null and due again; copies passed over (read
/// lately, served lately, or held by something else); bytes the refused
/// slots wanted; times nothing was let go because the idle copies could
/// not bring the card under the line; copies that failed the last check
/// as they went, their slots made again at once; times the guard said no.
pub(crate) static MADE: [AtomicU64; 10] = [const { AtomicU64::new(0) }; 10];
pub(crate) const MADE_TIMES: usize = 0;
pub(crate) const MADE_COPIES: usize = 1;
pub(crate) const MADE_BYTES: usize = 2;
pub(crate) const MADE_MIPS: usize = 3;
pub(crate) const MADE_SLOTS: usize = 4;
pub(crate) const MADE_PASSED: usize = 5;
pub(crate) const MADE_WANTED: usize = 6;
pub(crate) const MADE_SHORT: usize = 7;
pub(crate) const MADE_KEPT: usize = 8;
pub(crate) const MADE_GUARDED: usize = 9;

/// Whether a slot whose texture takes `bytes` fits in the `left` bytes
/// under the line; if so they are taken from `left`.
pub(crate) fn fits(left: &mut u64, bytes: u64) -> bool {
    if *left == 0 || bytes > *left {
        return false;
    }
    *left -= bytes;
    true
}

/// The bytes to let go of: what the refused slots `wanted`, plus at most
/// `share` of what the card is `over` the line by, less what was let go
/// and is not freed yet (`pending`). Nothing if the idle copies
/// (`available` bytes) could not bring the card under the line by the
/// wanted bytes: letting go of them all would leave every slot refused,
/// their own included (the card over the line for memory letting go cannot
/// free, or that the driver counts elsewhere).
pub(crate) fn need(over: u64, wanted: u64, pending: u64, share: u64, available: u64) -> u64 {
    let whole = over.saturating_add(wanted).saturating_sub(pending);
    if whole == 0 || available < whole {
        return 0;
    }
    over.min(share).saturating_add(wanted).saturating_sub(pending)
}

/// Whether room may be made in `frame`: once a frame (the pass runs for
/// each list), so the walks over the textures and the heap's slots
/// (some tens of thousands, a million) are made once.
pub(crate) fn once_in(frame: u64) -> bool {
    static LAST: AtomicU64 = AtomicU64::new(u64::MAX);
    LAST.swap(frame, Relaxed) != frame
}

/// A host copy that might be let go for room.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Candidate {
    /// Its bytes on the card.
    pub(crate) bytes: u64,
    /// When it was last asked for or one of its slots served, in tenths of
    /// a second since the start (as `crate::host::moment` counts them).
    pub(crate) used: u64,
    /// The heap's title slots that show it.
    pub(crate) shown: u32,
    /// Something else holds it: a list, a table's slot, another heap, a
    /// submission that may still run.
    pub(crate) held: bool,
    /// A draw read one of its slots through a table lately.
    pub(crate) read: bool,
    /// The pass served one of its slots within [`idle`] (an upload, a look
    /// again).
    pub(crate) served: bool,
    /// Texture feedback saw a shader read one of its slots lately
    /// (`crate::feedback::seen_keep`): it stays, served or not.
    pub(crate) sampled: bool,
}

impl Candidate {
    /// Whether it may go at all.
    fn free(&self) -> bool {
        !self.held && !self.read && !self.served && !self.sampled && self.bytes > 0
    }

    /// Whether it may go for room slots seen read ask
    /// (`crate::feedback::seen_size`), though [`Candidate::free`] says no:
    /// the pass served it lately, and no slot seen read lately shows it.
    fn free_for_seen(&self) -> bool {
        !self.held && !self.read && self.served && !self.sampled && self.bytes > 0
    }
}

/// The `candidates` that may go, in the order to let them go: none held,
/// read or served lately; those no slot shows first, then the least
/// recently asked for or served, the largest first among equals. Pure, for
/// testing.
pub(crate) fn order(candidates: &[Candidate]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..candidates.len()).filter(|&i| candidates[i].free()).collect();
    order.sort_by_key(|&i| {
        let c = &candidates[i];
        (c.shown != 0, c.used, std::cmp::Reverse(c.bytes), i)
    });
    order
}

/// The `candidates` that may go only for room slots seen read ask
/// ([`Candidate::free_for_seen`]), in the order to let them go: the least
/// recently asked for or served first, the largest first among equals.
/// None of them is in [`order`]'s. Pure, for testing.
pub(crate) fn order_for_seen(candidates: &[Candidate]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..candidates.len()).filter(|&i| candidates[i].free_for_seen()).collect();
    order.sort_by_key(|&i| {
        let c = &candidates[i];
        (c.used, std::cmp::Reverse(c.bytes), i)
    });
    order
}

/// Goes down `order`, letting go of each with `let_go` (its bytes freed,
/// or `None` if it may not go after all) until `need` bytes went or `most`
/// copies did. Only copies that went count. The copies that went and
/// their bytes.
pub(crate) fn take_until(
    order: &[usize],
    need: u64,
    most: usize,
    mut let_go: impl FnMut(usize) -> Option<u64>,
) -> (usize, u64) {
    let (mut went, mut freed) = (0usize, 0u64);
    for &i in order {
        if freed >= need || went >= most {
            break;
        }
        if let Some(bytes) = let_go(i) {
            went += 1;
            freed = freed.saturating_add(bytes);
        }
    }
    (went, freed)
}

/// How long the [`Guard`] waits after room was made before it judges what
/// the card's use did, at the least, and at the most if copies are still
/// being freed.
const JUDGE_MS: (u64, u64) = (1_000, 10_000);
/// The host copies' bytes that must have gone for the [`Guard`] to judge.
const JUDGE_BYTES: u64 = 64 << 20;
/// How long the [`Guard`] stops room being made once it found the card's
/// use did not fall.
pub(crate) const PAUSE_MS: u64 = 30_000;

/// Whether letting go of host copies lowers the card's use as the driver
/// tells it: if the host copies' bytes fell by [`JUDGE_BYTES`] or more and
/// the driver's use by less than a quarter of that (a driver that
/// suballocates images keeps the memory), no room is made for
/// [`PAUSE_MS`]: letting go would go on frame after frame with nothing to
/// show for it but null slots. Without the driver's use there is nothing
/// to judge (the line is by the copies' bytes then).
#[derive(Debug, Default)]
pub(crate) struct Guard {
    /// When room was last made with nothing judged yet, and the driver's
    /// use and the copies' bytes then.
    since: Option<(u64, u64, u64)>,
    /// No room is made before this moment (milliseconds).
    paused_until: u64,
}

/// What the [`Guard`] says.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Verdict {
    /// Room may be made.
    Go,
    /// Not now: paused.
    Wait,
    /// The copies' bytes fell by the first, the driver's use by the second
    /// only: paused from now.
    Paused(u64, u64),
}

impl Guard {
    /// At `now` (milliseconds), with the driver's `used` bytes, the host
    /// copies' `filled` bytes and those let go and not freed yet
    /// (`pending`): whether room may be made.
    pub(crate) fn allows(&mut self, now: u64, used: Option<u64>, filled: u64, pending: u64) -> Verdict {
        if now < self.paused_until {
            return Verdict::Wait;
        }
        let (Some(used), Some((at, used_then, filled_then))) = (used, self.since) else {
            return Verdict::Go;
        };
        let after = now.saturating_sub(at);
        if after < JUDGE_MS.0 || (pending > 0 && after < JUDGE_MS.1) {
            return Verdict::Go;
        }
        self.since = None;
        let went = filled_then.saturating_sub(filled);
        let fell = used_then.saturating_sub(used);
        if went >= JUDGE_BYTES && fell < went / 4 {
            self.paused_until = now + PAUSE_MS;
            return Verdict::Paused(went, fell);
        }
        Verdict::Go
    }

    /// Room was made at `now` with the driver's `used` bytes and the host
    /// copies' `filled` bytes before it: judged later, if nothing is yet.
    pub(crate) fn made(&mut self, now: u64, used: Option<u64>, filled: u64) {
        if let (Some(used), None) = (used, self.since) {
            self.since = Some((now, used, filled));
        }
    }
}

/// The [`Guard`] of the run.
pub(crate) static GUARD: std::sync::Mutex<Guard> = std::sync::Mutex::new(Guard { since: None, paused_until: 0 });

#[cfg(test)]
mod tests {
    use super::*;

    fn copy(bytes: u64, used: u64) -> Candidate {
        Candidate { bytes, used, shown: 1, held: false, read: false, served: false, sampled: false }
    }

    /// `order` then `take_until` with every copy going.
    fn choose(c: &[Candidate], need: u64, most: usize) -> Vec<usize> {
        let mut went = Vec::new();
        take_until(&order(c), need, most, |i| {
            went.push(i);
            Some(c[i].bytes)
        });
        went
    }

    #[test]
    fn the_least_recently_used_go_first_until_the_need_is_met() {
        let c = [copy(4 << 20, 30), copy(1 << 20, 10), copy(2 << 20, 20), copy(8 << 20, 40)];
        assert_eq!(choose(&c, 3 << 20, MOST), vec![1, 2]);
        // One byte more takes the next one too.
        assert_eq!(choose(&c, (3 << 20) + 1, MOST), vec![1, 2, 0]);
        assert_eq!(choose(&c, 0, MOST), Vec::<usize>::new());
        // All there is, short of the need.
        assert_eq!(choose(&c, 1 << 40, MOST), vec![1, 2, 0, 3]);
    }

    #[test]
    fn copies_read_served_or_held_elsewhere_stay() {
        let c = [
            Candidate { read: true, ..copy(1 << 20, 1) },
            Candidate { held: true, ..copy(1 << 20, 2) },
            Candidate { served: true, ..copy(1 << 20, 0) },
            copy(1 << 20, 3),
            copy(0, 0),
        ];
        assert_eq!(order(&c), vec![3]);
        // A copy no slot shows and something else holds stays too.
        let unshown = [Candidate { shown: 0, held: true, ..copy(1 << 20, 0) }, copy(1 << 20, 9)];
        assert_eq!(order(&unshown), vec![1]);
    }

    /// A copy a slot seen read lately shows stays, for room of any kind;
    /// one only served lately goes for room slots seen read ask, after the
    /// idle ones, the least recently used first.
    #[test]
    fn copies_seen_read_stay_and_served_ones_go_for_seen_slots_only() {
        let c = [
            Candidate { sampled: true, ..copy(1 << 20, 0) },
            Candidate { sampled: true, served: true, ..copy(1 << 20, 0) },
            Candidate { served: true, ..copy(1 << 20, 7) },
            Candidate { served: true, ..copy(2 << 20, 3) },
            Candidate { served: true, held: true, ..copy(1 << 20, 0) },
            Candidate { served: true, read: true, ..copy(1 << 20, 0) },
            copy(1 << 20, 9),
        ];
        assert_eq!(order(&c), [6]);
        assert_eq!(order_for_seen(&c), [3, 2]);
        assert!(order(&c).iter().all(|i| !order_for_seen(&c).contains(i)));
    }

    #[test]
    fn copies_no_slot_shows_go_before_shown_ones() {
        let c = [copy(1 << 20, 1), Candidate { shown: 0, ..copy(1 << 20, 50) }];
        assert_eq!(choose(&c, 1, MOST), vec![1]);
    }

    #[test]
    fn the_largest_goes_first_among_equally_old() {
        let c = [copy(1 << 20, 5), copy(6 << 20, 5), copy(3 << 20, 5)];
        assert_eq!(choose(&c, 1, MOST), vec![1]);
        assert_eq!(choose(&c, 7 << 20, MOST), vec![1, 2]);
    }

    #[test]
    fn at_most_so_many_go_at_once() {
        let c: Vec<Candidate> = (0..10).map(|i| copy(1, i)).collect();
        assert_eq!(choose(&c, 100, 3), vec![0, 1, 2]);
    }

    /// A copy that may not go after all frees nothing: the next ones are
    /// asked until the need is met, and `most` counts only those that went.
    #[test]
    fn only_copies_that_went_count() {
        let c: Vec<Candidate> = (0..6).map(|i| copy(10, i)).collect();
        let mut asked = Vec::new();
        let (went, freed) = take_until(&order(&c), 25, MOST, |i| {
            asked.push(i);
            (i % 2 == 1).then_some(10)
        });
        assert_eq!(asked, vec![0, 1, 2, 3, 4, 5]);
        assert_eq!((went, freed), (3, 30));
        let mut asked = Vec::new();
        let (went, _) = take_until(&order(&c), 1 << 40, 2, |i| {
            asked.push(i);
            (i != 0).then_some(10)
        });
        assert_eq!((went, asked), (2, vec![0, 1, 2]));
        // None can go: nothing freed, every one asked once.
        assert_eq!(take_until(&order(&c), 5, MOST, |_| None), (0, 0));
    }

    #[test]
    fn the_need_is_what_is_wanted_and_a_share_of_the_excess() {
        const MB: u64 = 1 << 20;
        let plenty = 1 << 40;
        assert_eq!(need(0, 0, 0, 64 * MB, plenty), 0);
        assert_eq!(need(5, 7, 0, 64 * MB, plenty), 12);
        assert_eq!(need(5, 7, 4, 64 * MB, plenty), 8);
        assert_eq!(need(5, 7, 20, 64 * MB, plenty), 0);
        // Far over the line: the wanted bytes and the share, no more.
        assert_eq!(need(4096 * MB, 10 * MB, 0, 64 * MB, plenty), 74 * MB);
        assert_eq!(need(u64::MAX, 7, 0, 64, plenty), 0, "no idle copies can make up for that");
    }

    /// Over the line by memory letting go cannot free: the idle copies
    /// cannot bring the card under it by the wanted bytes, and none go.
    #[test]
    fn nothing_goes_when_letting_go_cannot_make_the_room() {
        const MB: u64 = 1 << 20;
        // 900 MB over, 10 MB wanted, 500 MB of idle copies: no.
        assert_eq!(need(900 * MB, 10 * MB, 0, 64 * MB, 500 * MB), 0);
        // With 400 MB being freed already, 510 MB would do it: yes.
        assert_eq!(need(900 * MB, 10 * MB, 400 * MB, 64 * MB, 510 * MB), 0, "share less pending: nothing more now");
        assert_eq!(need(900 * MB, 10 * MB, 0, 64 * MB, 910 * MB), 74 * MB);
        // Under the line, short of the wanted bytes alone: no.
        assert_eq!(need(0, 10 * MB, 0, 64 * MB, 9 * MB), 0);
    }

    #[test]
    fn room_under_the_line_is_handed_out_slot_by_slot() {
        let mut left = 10;
        assert!(fits(&mut left, 4));
        assert_eq!(left, 6);
        assert!(!fits(&mut left, 7), "more than is left");
        assert_eq!(left, 6);
        assert!(fits(&mut left, 6));
        assert!(!fits(&mut left, 0), "nothing left");
        let mut none = 0;
        assert!(!fits(&mut none, 1));
    }

    #[test]
    fn bytes_being_freed_count_until_their_copy_is_dropped() {
        let before = PENDING.load(Relaxed);
        let freeing = Freeing::new(1 << 20);
        assert!(PENDING.load(Relaxed) >= before + (1 << 20));
        drop(freeing);
        // Other tests do not make any: back where it was.
        assert_eq!(PENDING.load(Relaxed), before);
    }

    /// Copies went and the driver's use fell with them: room goes on being
    /// made. Copies went and it did not: none for a while.
    #[test]
    fn the_guard_stops_room_being_made_when_the_card_does_not_free_it() {
        const MB: u64 = 1 << 20;
        let mut g = Guard::default();
        assert_eq!(g.allows(0, Some(9000 * MB), 3000 * MB, 0), Verdict::Go);
        g.made(0, Some(9000 * MB), 3000 * MB);
        // Too soon, and still being freed.
        assert_eq!(g.allows(500, Some(9000 * MB), 2800 * MB, 0), Verdict::Go);
        assert_eq!(g.allows(2_000, Some(9000 * MB), 2800 * MB, 50 * MB), Verdict::Go);
        // Freed: 200 MB of copies went, the use fell by 190 MB.
        assert_eq!(g.allows(2_000, Some(8810 * MB), 2800 * MB, 0), Verdict::Go);
        // Judged: a new round.
        g.made(3_000, Some(8810 * MB), 2800 * MB);
        g.made(3_100, Some(8000 * MB), 2000 * MB);
        // 300 MB more went and the use fell by 10 MB only.
        assert_eq!(g.allows(4_000, Some(8800 * MB), 2500 * MB, 0), Verdict::Paused(300 * MB, 10 * MB));
        assert_eq!(g.allows(4_000 + PAUSE_MS - 1, Some(8800 * MB), 2500 * MB, 0), Verdict::Wait);
        assert_eq!(g.allows(4_000 + PAUSE_MS, Some(8800 * MB), 2500 * MB, 0), Verdict::Go);
        // Still being freed after the longest wait: judged all the same.
        g.made(40_000, Some(8800 * MB), 2500 * MB);
        assert_eq!(g.allows(50_000, Some(8800 * MB), 2400 * MB, 1), Verdict::Paused(100 * MB, 0));
        // Little went: nothing to judge.
        let mut g = Guard::default();
        g.made(0, Some(100), 64 * MB);
        assert_eq!(g.allows(1_000, Some(100), 1, 0), Verdict::Go);
        // No driver's use: nothing to judge.
        let mut g = Guard::default();
        g.made(0, None, 3000 * MB);
        assert_eq!(g.allows(5_000, None, 0, 0), Verdict::Go);
    }
}
