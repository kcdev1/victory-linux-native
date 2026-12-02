//! Four guards on the card's memory around the moment a world starts, each
//! its own switch, each off unless set: unset, nothing here changes what
//! the layer does. Each says once at the start that it is on, and all that
//! are on share one line every 5 s ([`tick`]) with what each did.
//!
//! What was there already, and stays as it is: the cap on host textures and
//! on copies of title memory (`crate::vram`: `VICTORY_VRAM_CAP_MIB`, the
//! launcher sets it from what the card has free), its refusals, the room
//! kept for copies of title memory (`crate::vram::reserve`), the texture
//! queue's line at nine tenths of the budget (`crate::resource::
//! room_balance`), room made by letting idle copies go (`crate::room`), and
//! a watchdog outside the process that stops the title at a line of the
//! card's use. None of these is loosened by a switch here: every one of the
//! four can only leave less room, or keep an object longer.
//!
//! - `VICTORY_TARGET_RESERVE_MB=<MiB>` ([`queue_line`]): that much of the
//!   texture queue's room is kept for the textures the host writes (render
//!   targets, depth, unordered access) that are not made yet. A world makes
//!   them in its first frames, with no room test of the queue's, after the
//!   queue has filled the card to its line while the world loaded. Kept is
//!   the reserve less what such textures hold now, and nothing once they
//!   hold half of it and have not grown by [`GROWTH`] for [`SETTLE_MS`]
//!   ([`Settle`]); given back so, it stays given back, whatever they grow
//!   by, until they fall under half of it again (a world let go: the next
//!   one's targets are to come). xmem's rule brings the whole remainder
//!   back for another [`SETTLE_MS`] at any growth by [`GROWTH`]; here that
//!   would take hundreds of MiB from the queue in the middle of a world
//!   each time a cut scene makes a few targets (slots refused, null or
//!   stand-in, for 20 s). At most a third of the budget ([`within`]). Measured
//!   here on the Series S profile (run r1 of 2026-12-01): written textures
//!   220 MiB while loading, 815 MiB in the world's first frames, 1,118 MiB
//!   a minute on; Series X is not measured (its card use peaks 1.0 to
//!   1.25 GiB higher). The cost: textures picked by index wait that much
//!   earlier while a world loads (more of them blurred or missing until
//!   the reserve is given back), and for good if the written textures
//!   never reach half the reserve.
//! - `VICTORY_ROOM_MARGIN_MB=<MiB>` ([`queue_line`], [`floor_within`],
//!   [`margin_of`]): no read-only host copy is made that would leave less
//!   than the margin under the budget. The queue's line is at nine tenths
//!   of the budget already, so a margin under a tenth of the budget changes
//!   two things only: the 2 GiB of copies the queue makes whatever the card
//!   holds stop at the margin too, and a read-only copy made outside the
//!   queue (`crate::vram::admit`) is refused the margin under its cap. At
//!   most a third of the budget. The budget of both switches is the one
//!   the queue sees (`Host::video_memory`: on Linux the cap; with no cap
//!   there is none, and neither does anything).
//! - `VICTORY_RETIRE_LAG=<submissions>` (`crate::host::retire`): a host
//!   object let go is dropped that many submissions after the last one that
//!   may use it has finished, and one let go while nothing runs waits as
//!   well (lists recorded and not sent yet may name it). Its memory is
//!   counted in the ledger until it is dropped, so the cap holds; the cost
//!   is what is let go within that many submissions staying on the card
//!   (the line says how much). At most [`LAG_MOST`]. Bounded, so that it
//!   cannot hold a world's old targets beside its new ones: objects that
//!   wait hold at most [`LAG_BYTES_MOST`] of the card's memory by the
//!   ledger's count (one let go with nothing running while that much waits
//!   goes at once, and when more waits after a submission, everything
//!   whose submissions have finished goes: both as without the switch),
//!   and none waits longer than [`LAG_MS_MOST`] past its submissions,
//!   looked at whenever a submission starts or finishes ([`let_go`],
//!   [`burial`]). Never earlier than without the switch.
//! - `VICTORY_POOL_REST_MS=<ms>` (`crate::standin`): a piece of the
//!   stand-ins' pool given back is used again (for a stand-in of its shape,
//!   or its blocks for another) only after it has rested that long, beside
//!   the submissions that may read it having finished. The cost: the pool
//!   (16 MiB) holds fewer stand-ins while pieces rest. At most
//!   [`REST_MOST`]. Our host textures are committed resources, not pieces
//!   of blocks of ours: the stand-ins' pool is the one pool of texture
//!   memory whose pieces are handed on, and the retire lag is what keeps a
//!   committed texture's memory from going at once.
//!
//! One switch a run: each moves the card's peak or the queue's room, some
//! in opposite directions (the reserve lowers the queue's room, the lag
//! raises the card's use), so a run with several on cannot say which did
//! what; [`startup`] says so when more than one is on.
//!
//! The mechanisms are xmem's (crates/victory-gpu/src/resource.rs,
//! `targets_room_kept`, as of commit 37bb30f) and foxhound's
//! (crates/victory-gpu/src/resource.rs `VICTORY_ROOM_REAL`, host.rs
//! `bury_lag`, pool.rs `REST`, as of commit 94c3c5f); written afresh onto
//! our ledger, our queue's balance and our stand-ins' pool.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

/// A switch's number: 0 (off) when unset, empty or not a whole number.
fn number(value: Option<&str>) -> u64 {
    value.and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(0)
}

fn read(name: &str) -> u64 {
    number(std::env::var(name).ok().as_deref())
}

/// The most MiB a switch in MiB is read as (a TiB): more would be cut to a
/// third of the budget anyway ([`within`]), and a number past 2^44 would
/// lose its high bits when made bytes (2^44 gave 0: the line at the start
/// said on, the guard was off).
const MIB_MOST: u64 = 1 << 20;

/// A switch's MiB as it is taken: at most [`MIB_MOST`]. Pure, for testing.
fn mib(value: u64) -> u64 {
    value.min(MIB_MOST)
}

/// `VICTORY_TARGET_RESERVE_MB`, in bytes; 0: off.
pub(crate) fn target_reserve() -> u64 {
    static BYTES: OnceLock<u64> = OnceLock::new();
    *BYTES.get_or_init(|| {
        let mb = mib(read("VICTORY_TARGET_RESERVE_MB"));
        if mb != 0 {
            tracing::info!(
                "VICTORY_TARGET_RESERVE_MB={mb}: that much of the texture queue's room (at most a third of the budget) is kept \
                 for textures the host writes that are not made yet: less what such textures hold, and none once they hold \
                 half of it and have not grown by {} MiB for {} s, until they fall under half of it again (off unless \
                 set; the queue's room only shrinks by it)",
                GROWTH >> 20,
                SETTLE_MS / 1000
            );
        }
        mb << 20
    })
}

/// `VICTORY_ROOM_MARGIN_MB`, in bytes; 0: off.
pub(crate) fn room_margin() -> u64 {
    static BYTES: OnceLock<u64> = OnceLock::new();
    *BYTES.get_or_init(|| {
        let mb = mib(read("VICTORY_ROOM_MARGIN_MB"));
        if mb != 0 {
            tracing::info!(
                "VICTORY_ROOM_MARGIN_MB={mb}: no read-only host copy is made within that much of the budget (at most a third \
                 of it): the texture queue's line and its 2 GiB floor stop there, and copies made outside the queue are \
                 refused that much under their cap (off unless set; written textures as before)"
            );
        }
        mb << 20
    })
}

/// The most submissions an object waits ([`retire_lag`]).
pub(crate) const LAG_MOST: u64 = 1024;

/// `VICTORY_RETIRE_LAG`, in submissions; 0: off.
pub(crate) fn retire_lag() -> u64 {
    static LAG: OnceLock<u64> = OnceLock::new();
    *LAG.get_or_init(|| {
        let lag = read("VICTORY_RETIRE_LAG").min(LAG_MOST);
        if lag != 0 {
            tracing::info!(
                "VICTORY_RETIRE_LAG={lag}: a host object let go is dropped {lag} submissions after the last one that may use \
                 it has finished, also when nothing was running (at most {LAG_MOST}; off unless set; its memory stays \
                 counted under the cap until then). Bounded: at most {} MiB of the card's memory waits (past that, as \
                 without the switch), and nothing longer than {} ms past its submissions",
                LAG_BYTES_MOST >> 20,
                LAG_MS_MOST
            );
        }
        lag
    })
}

/// The longest rest ([`pool_rest_ms`]).
pub(crate) const REST_MOST: u64 = 60_000;

/// `VICTORY_POOL_REST_MS`, in milliseconds; 0: off.
pub(crate) fn pool_rest_ms() -> u64 {
    static MS: OnceLock<u64> = OnceLock::new();
    *MS.get_or_init(|| {
        let ms = read("VICTORY_POOL_REST_MS").min(REST_MOST);
        if ms != 0 {
            tracing::info!(
                "VICTORY_POOL_REST_MS={ms}: a piece of the texture stand-ins' pool given back is used again only after it \
                 has rested {ms} ms, beside its submissions having finished (at most {REST_MOST}; off unless set)"
            );
        }
        ms
    })
}

/// Reads the four switches, so that those that are on say so when the host
/// device is made and not at their first use; and says so when more than
/// one is on ([`together`]).
pub(crate) fn startup() {
    let on = [target_reserve(), room_margin(), retire_lag(), pool_rest_ms()];
    if let Some(text) = together(on) {
        tracing::warn!("{text}");
    }
}

/// The switches, in the order of [`startup`]'s and [`tick`]'s `on`.
const NAMES: [&str; 4] =
    ["VICTORY_TARGET_RESERVE_MB", "VICTORY_ROOM_MARGIN_MB", "VICTORY_RETIRE_LAG", "VICTORY_POOL_REST_MS"];

/// What is said at the start when more than one of the four is `on` (its
/// value; 0: off): a run with several cannot say which of them moved the
/// card's peak. The target reserve and the retire lag pull it opposite
/// ways and meet in the count: a written texture that waits the lag is
/// still in the ledger, so the reserve kept is smaller by it while it
/// waits (by [`LAG_BYTES_MOST`] at most once its submissions have
/// finished). Pure, for testing.
fn together(on: [u64; 4]) -> Option<String> {
    let names: Vec<&str> = NAMES.iter().zip(on).filter(|(_, value)| *value != 0).map(|(name, _)| *name).collect();
    if names.len() < 2 {
        return None;
    }
    let opposite = if on[0] != 0 && on[2] != 0 {
        format!(
            " The target reserve lowers the texture queue's room and the retire lag raises the card's use; and a written \
             texture waiting the lag still counts against the reserve (up to {} MiB of it).",
            LAG_BYTES_MOST >> 20
        )
    } else {
        String::new()
    };
    Some(format!(
        "{} memory guards are on together ({}): this run cannot tell which of them changed the card's peak or what is shown. \
         One switch a run to measure one.{opposite}",
        names.len(),
        names.join(", ")
    ))
}

/// Of `wanted` bytes, what a `budget` leaves to a guard: at most a third of
/// it, as `crate::vram::reserve` (the launcher sets the cap from what the
/// card has free, down to 1,024 MiB).
pub(crate) fn within(budget: u64, wanted: u64) -> u64 {
    wanted.min(budget / 3)
}

/// The written textures' bytes count as grown, or shrunk, by this much.
pub(crate) const GROWTH: u64 = 64 << 20;
/// How long they must not have grown for the reserve to be given back.
pub(crate) const SETTLE_MS: u64 = 20_000;

/// Whether the textures the host writes have stopped growing: the level
/// they were last seen to grow to (or shrink to), when they last grew, and
/// whether the reserve is given back.
#[derive(Debug, Default)]
pub(crate) struct Settle {
    level: u64,
    since: u64,
    given: bool,
}

impl Settle {
    pub(crate) const fn new() -> Settle {
        Settle { level: 0, since: 0, given: false }
    }

    /// Of `reserve` bytes, those still kept at `now_ms` with `written`
    /// bytes of textures the host writes alive: the reserve less them; and
    /// none once they hold half the reserve and have not grown by
    /// [`GROWTH`] for [`SETTLE_MS`]. Until then growth starts the wait
    /// again; a fall is followed down without starting it (targets let go
    /// are no sign of more to come). Once given back the reserve stays so
    /// whatever the growth, and is kept again only when they have fallen
    /// under half of it: for what went, with the wait to run anew.
    pub(crate) fn kept(&mut self, reserve: u64, written: u64, now_ms: u64) -> u64 {
        if written >= self.level.saturating_add(GROWTH) {
            self.level = written;
            self.since = now_ms;
        } else if written.saturating_add(GROWTH) <= self.level {
            self.level = written;
        }
        if written < reserve / 2 {
            self.given = false;
        } else if now_ms.saturating_sub(self.since) >= SETTLE_MS {
            self.given = true;
        }
        if self.given { 0 } else { reserve.saturating_sub(written) }
    }

    /// Whether the reserve is given back (as of the last [`Settle::kept`]).
    fn settled(&self) -> bool {
        self.given
    }
}

static SETTLE: Mutex<Settle> = Mutex::new(Settle::new());

/// The texture queue's line and what counts as used against it, from the
/// `line` under a `budget` and the `used` bytes: the line is no higher than
/// the budget less `margin`, and the `kept` bytes count as used. Pure, for
/// testing: never a higher line, never less used.
pub(crate) fn lowered(budget: u64, line: u64, used: u64, margin: u64, kept: u64) -> (u64, u64) {
    (line.min(budget.saturating_sub(margin)), used.saturating_add(kept))
}

/// What is left of the queue's `floor` (bytes of copies it makes whatever
/// the card holds) with `margin` kept under the `budget` at `used` bytes.
/// Pure, for testing: never more than the floor.
pub(crate) fn floor_left(floor: u64, budget: u64, used: u64, margin: u64) -> u64 {
    floor.min(budget.saturating_sub(margin).saturating_sub(used))
}

/// Since the start (the line says what each did since the line before).
static COUNTS: [AtomicU64; COUNTED] = [const { AtomicU64::new(0) }; COUNTED];
const COUNTED: usize = 15;
/// Askings of the queue's room with some of the target reserve kept, and
/// of them those the reserve alone left without room.
const RESERVE_KEPT: usize = 0;
const RESERVE_NO_ROOM: usize = 1;
/// Askings whose line the margin lowered, those it alone left without
/// room, and askings whose floor it cut.
const MARGIN_LOWERED: usize = 2;
const MARGIN_NO_ROOM: usize = 3;
const MARGIN_FLOOR: usize = 4;
/// Read-only copies the margin alone refused, and their bytes.
const MARGIN_REFUSED: usize = 5;
const MARGIN_REFUSED_BYTES: usize = 6;
/// Objects let go with nothing running that the lag kept; objects dropped
/// after waiting the lag, and the bytes of host textures and of copies of
/// title memory on the card those drops freed.
const LAG_IDLE: usize = 7;
const LAG_DROPPED: usize = 8;
const LAG_BYTES: usize = 9;
/// Pieces of the stand-ins' pool that became free after resting, and
/// stand-ins not made for want of blocks while pieces were not free yet.
const REST_PIECES: usize = 10;
const REST_FULL: usize = 11;
/// The lag's bounds: objects let go with nothing running that went at once
/// because [`LAG_BYTES_MOST`] waited already; objects dropped by the time
/// limit; objects dropped because more than that many bytes waited.
const LAG_FULL: usize = 12;
const LAG_TIMED: usize = 13;
const LAG_OVER: usize = 14;

/// As of the last asking: the reserve in effect, the bytes of it kept, the
/// written textures' bytes, and whether they had settled.
static RESERVE_NOW: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
/// Objects waiting the lag now, and the most at one time; then the bytes
/// of the card's memory they hold, now and the most.
static LAG_WAITING: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
/// Pieces of the stand-ins' pool given back and not free yet, and their
/// blocks.
static REST_NOW: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

fn count(what: usize, n: u64) {
    COUNTS[what].fetch_add(n, Relaxed);
}

/// [`queue_line`]'s arithmetic for a `reserve` and a `margin` asked for
/// (bytes; 0: off): each within a third of the `budget`, then [`lowered`]
/// with what `kept_of` says is kept of the reserve in effect (asked only
/// with a reserve). The line, the use and the bytes kept. Pure, for
/// testing; both off, the line and the use as they were given.
pub(crate) fn guarded(
    reserve: u64,
    margin: u64,
    budget: u64,
    line: u64,
    used: u64,
    kept_of: impl FnOnce(u64) -> u64,
) -> (u64, u64, u64) {
    let margin = within(budget, margin);
    let kept = if reserve == 0 { 0 } else { kept_of(within(budget, reserve)) };
    let (lower, at) = lowered(budget, line, used, margin, kept);
    (lower, at, kept)
}

/// [`lowered`] by the switches that are on, for `crate::resource::
/// room_balance`: with none on, the line and the use as they were given.
pub(crate) fn queue_line(budget: u64, line: u64, used: u64) -> (u64, u64) {
    let (reserve, margin) = (target_reserve(), room_margin());
    if reserve == 0 && margin == 0 {
        return (line, used);
    }
    let (lower, at, kept) = guarded(reserve, margin, budget, line, used, |reserve| {
        let written = crate::vram::written();
        let now = crate::host::now_ms();
        let mut settle = SETTLE.lock().unwrap_or_else(|e| e.into_inner());
        let kept = settle.kept(reserve, written, now);
        let settled = settle.settled();
        drop(settle);
        for (slot, value) in RESERVE_NOW.iter().zip([reserve, kept, written, u64::from(settled)]) {
            slot.store(value, Relaxed);
        }
        kept
    });
    if lower < line {
        count(MARGIN_LOWERED, 1);
        if used < line && used >= lower {
            count(MARGIN_NO_ROOM, 1);
        }
    }
    if kept != 0 {
        count(RESERVE_KEPT, 1);
        if used < lower && at >= lower {
            count(RESERVE_NO_ROOM, 1);
        }
    }
    (lower, at)
}

/// [`floor_within`]'s arithmetic for a `margin` asked for (bytes; 0: off):
/// [`floor_left`] with the margin within a third of the `budget`. Pure, for
/// testing; off, the floor as it was given (whatever the card holds, as
/// before: [`floor_left`] with no margin would still stop at the budget).
pub(crate) fn floor_guarded(margin: u64, floor: u64, budget: u64, used: u64) -> u64 {
    if margin == 0 {
        return floor;
    }
    floor_left(floor, budget, used, within(budget, margin))
}

/// [`floor_left`] with `VICTORY_ROOM_MARGIN_MB`; unset, the floor.
pub(crate) fn floor_within(floor: u64, budget: u64, used: u64) -> u64 {
    let left = floor_guarded(room_margin(), floor, budget, used);
    if left < floor {
        count(MARGIN_FLOOR, 1);
    }
    left
}

/// The bytes under a `cap` that `VICTORY_ROOM_MARGIN_MB` keeps free of
/// read-only copies; 0 unset.
pub(crate) fn margin_of(cap: u64) -> u64 {
    within(cap, room_margin())
}

/// A read-only copy of `bytes` the margin alone refused.
pub(crate) fn margin_refused(bytes: u64) {
    count(MARGIN_REFUSED, 1);
    count(MARGIN_REFUSED_BYTES, bytes);
}

/// Whether an object let go for submissions up to `at` may be dropped with
/// `finished` of them finished and a lag of `lag` submissions. Pure, for
/// testing; no lag: once they have finished, as before.
pub(crate) fn due(at: u64, finished: u64, lag: u64) -> bool {
    at <= finished.saturating_sub(lag)
}

/// The most of the card's memory (bytes, by the ledger's count) that
/// objects waiting the lag hold: the step by which the written textures
/// count as grown ([`GROWTH`]), and what `crate::room` judges a letting go
/// by. A world's start lets go of hundreds of MiB of targets while it makes
/// the new ones; the lag must not keep the two sets on the card together.
pub(crate) const LAG_BYTES_MOST: u64 = 64 << 20;
/// The longest an object waits the lag once its submissions have finished
/// (ms), however few submissions follow (a loading screen): well under the
/// 10 s after which `crate::room` judges whether letting go lowered the
/// card's use.
pub(crate) const LAG_MS_MOST: u64 = 2_000;

/// What becomes of an object let go ([`let_go`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum LetGo {
    /// Dropped at once: nothing runs that may use it.
    Now,
    /// Kept until the submissions running now have finished (and the lag).
    Wait,
    /// Nothing runs; kept by the lag alone (it went at once before).
    WaitIdle,
    /// Nothing runs, and the lag holds its bytes' worth already: dropped at
    /// once, as without the switch.
    Full,
}

/// [`LetGo`] for an object that holds `bytes` of the card's memory, let go
/// with a submission `running` or not, a lag of `lag` submissions and
/// `held` bytes waiting already. Pure, for testing; no lag: at once unless
/// a submission is running, as before.
pub(crate) fn let_go(running: bool, lag: u64, held: u64, bytes: u64) -> LetGo {
    match (running, lag) {
        (true, _) => LetGo::Wait,
        (false, 0) => LetGo::Now,
        (false, _) if held.saturating_add(bytes) > LAG_BYTES_MOST => LetGo::Full,
        (false, _) => LetGo::WaitIdle,
    }
}

/// An object that waits: the submissions it was let go for (up to `at`),
/// the bytes of the card's memory it holds, and when it was let go (ms).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Waiting {
    pub(crate) at: u64,
    pub(crate) bytes: u64,
    pub(crate) since: u64,
}

/// What a burial does with the objects that waited ([`burial`]).
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Burial<T> {
    /// Dropped now, and kept, each in the order they were let go.
    pub(crate) done: Vec<T>,
    pub(crate) keep: Vec<T>,
    /// Of `done`: those that went by the time limit, and those that went
    /// because more than [`LAG_BYTES_MOST`] waited.
    pub(crate) timed: usize,
    pub(crate) over: usize,
    /// The bytes those kept hold.
    pub(crate) held: u64,
}

/// Sorts the `waiting` objects (`facts` tells [`Waiting`] of each) with
/// `finished` submissions finished, a lag of `lag` submissions, at `now`
/// (ms). Pure, for testing. No lag: those whose submissions have finished
/// go, as before (`facts`' bytes and time are not looked at). With a lag an
/// object goes when its submissions and the lag are over ([`due`]), or its
/// submissions and [`LAG_MS_MOST`]; and if those left hold more than
/// [`LAG_BYTES_MOST`], every one of them whose submissions have finished
/// goes too (what holds no counted memory with them: a reference to a
/// texture another object waiting owns keeps it alive just as well). None
/// ever goes before its submissions have finished.
pub(crate) fn burial<T>(waiting: Vec<T>, facts: impl Fn(&T) -> Waiting, finished: u64, lag: u64, now: u64) -> Burial<T> {
    let mut b = Burial { done: Vec::new(), keep: Vec::new(), timed: 0, over: 0, held: 0 };
    for object in waiting {
        let w = facts(&object);
        if due(w.at, finished, lag) {
            b.done.push(object);
        } else if lag != 0 && w.at <= finished && now.saturating_sub(w.since) >= LAG_MS_MOST {
            b.timed += 1;
            b.done.push(object);
        } else {
            if lag != 0 {
                b.held = b.held.saturating_add(w.bytes);
            }
            b.keep.push(object);
        }
    }
    if b.held > LAG_BYTES_MOST {
        let (over, keep): (Vec<T>, Vec<T>) = std::mem::take(&mut b.keep).into_iter().partition(|o| facts(o).at <= finished);
        b.over = over.len();
        b.held = keep.iter().map(|o| facts(o).bytes).fold(0, u64::saturating_add);
        b.done.extend(over);
        b.keep = keep;
    }
    b
}

/// With the lag on: an object let go with nothing running: kept by the lag
/// (it went at once before), or `full`: dropped at once after all, as that
/// much waited already ([`LetGo::Full`]).
pub(crate) fn lagged_idle(full: bool) {
    count(if full { LAG_FULL } else { LAG_IDLE }, 1);
}

/// With the lag on: `waiting` objects that hold `bytes` wait now.
pub(crate) fn waiting(waiting: usize, bytes: u64) {
    LAG_WAITING[0].store(waiting as u64, Relaxed);
    LAG_WAITING[1].fetch_max(waiting as u64, Relaxed);
    LAG_WAITING[2].store(bytes, Relaxed);
    LAG_WAITING[3].fetch_max(bytes, Relaxed);
}

/// With the lag on: a burial dropped `timed` objects by the time limit and
/// `over` because too many bytes waited ([`burial`]).
pub(crate) fn bounded(timed: usize, over: usize) {
    count(LAG_TIMED, timed as u64);
    count(LAG_OVER, over as u64);
}

thread_local! {
    /// This thread is dropping objects that waited the lag ([`buried`]).
    static BURYING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Drops `objects` objects that waited the lag (`drop` does), counting them
/// and, through [`late`], the card memory that goes with them.
pub(crate) fn buried(objects: usize, drop: impl FnOnce()) {
    BURYING.with(|b| b.set(true));
    drop();
    BURYING.with(|b| b.set(false));
    count(LAG_DROPPED, objects as u64);
}

/// `bytes` of the card's memory are freed (a host texture, a copy of title
/// memory on the card): counted if it is by a drop that waited the lag.
pub(crate) fn late(bytes: u64) {
    if BURYING.try_with(std::cell::Cell::get).unwrap_or(false) {
        count(LAG_BYTES, bytes);
    }
}

/// `pieces` of the stand-ins' pool became free after resting; `waiting`
/// (pieces, their blocks) are given back and not free yet (for their rest,
/// or for their submissions).
pub(crate) fn rested(pieces: u32, waiting: (u32, u32)) {
    count(REST_PIECES, u64::from(pieces));
    REST_NOW[0].store(u64::from(waiting.0), Relaxed);
    REST_NOW[1].store(u64::from(waiting.1), Relaxed);
}

/// A stand-in was not made for want of blocks while pieces given back were
/// not free yet.
pub(crate) fn rest_full() {
    count(REST_FULL, 1);
}

/// Once a second, from the sweep (`crate::host`): every 5 s the line of the
/// switches that are on; nothing with none on.
pub(crate) fn tick() {
    let on = [target_reserve(), room_margin(), retire_lag(), pool_rest_ms()];
    if on == [0; 4] {
        return;
    }
    static LAST: Mutex<Option<(u64, [u64; COUNTED], u64)>> = Mutex::new(None);
    let now_ms = crate::host::now_ms();
    let now = COUNTS.each_ref().map(|c| c.load(Relaxed));
    let finished = crate::host::finished();
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    let Some((at, before, finished_before)) = last.as_ref() else {
        *last = Some((now_ms, now, finished));
        return;
    };
    if now_ms < at + 5000 {
        return;
    }
    let mut since = [0u64; COUNTED];
    for (slot, (now, before)) in since.iter_mut().zip(now.iter().zip(before)) {
        *slot = now.saturating_sub(*before);
    }
    let gauges = Gauges {
        reserve: RESERVE_NOW.each_ref().map(|g| g.load(Relaxed)),
        waiting: LAG_WAITING.each_ref().map(|g| g.load(Relaxed)),
        resting: REST_NOW.each_ref().map(|g| g.load(Relaxed)),
    };
    tracing::info!("{}", line(on, &since, &gauges, finished.saturating_sub(*finished_before)));
    *last = Some((now_ms, now, finished));
}

/// What stands now, for the line.
struct Gauges {
    reserve: [u64; 4],
    waiting: [u64; 4],
    resting: [u64; 2],
}

/// The 5 s line's text: a part for each switch that is `on` (its value,
/// 0: off), `d` the counts since the line before, `submissions` those
/// finished since. Pure, for testing.
fn line(on: [u64; 4], d: &[u64; COUNTED], g: &Gauges, submissions: u64) -> String {
    let mb = |b: u64| b >> 20;
    let mut parts = Vec::new();
    if on[0] != 0 {
        parts.push(format!(
            "target reserve (VICTORY_TARGET_RESERVE_MB) {} MiB of the {} asked: {} MiB kept now with {} MiB of written textures \
             ({}), kept in {} askings of the texture queue's room, {} of them left without room by it alone",
            mb(g.reserve[0]),
            mb(on[0]),
            mb(g.reserve[1]),
            mb(g.reserve[2]),
            if g.reserve[3] != 0 { "settled" } else { "not settled" },
            d[RESERVE_KEPT],
            d[RESERVE_NO_ROOM],
        ));
    }
    if on[1] != 0 {
        parts.push(format!(
            "room margin (VICTORY_ROOM_MARGIN_MB) {} MiB: the queue's line lowered in {} askings ({} left without room by it \
             alone), its floor cut in {}, {} read-only copies refused by it alone ({} MiB)",
            mb(on[1]),
            d[MARGIN_LOWERED],
            d[MARGIN_NO_ROOM],
            d[MARGIN_FLOOR],
            d[MARGIN_REFUSED],
            mb(d[MARGIN_REFUSED_BYTES]),
        ));
    }
    if on[2] != 0 {
        // What is let go in a submission, times the submissions it waits.
        let held = d[LAG_BYTES].checked_div(submissions).map_or(0, |a_submission| a_submission * on[2]);
        parts.push(format!(
            "retire lag (VICTORY_RETIRE_LAG) {} submissions: {} objects dropped after it ({} of them let go with nothing \
             running), {} MiB of host textures and card copies freed by those drops over {submissions} submissions, about \
             {} MiB kept longer at a time; {} objects waiting now (most {}) holding {} MiB (most {}); its bounds: {} of \
             those dropped went by the {} ms limit and {} as more than {} MiB waited, {} more let go with nothing running \
             went at once as that much waited",
            on[2],
            d[LAG_DROPPED],
            d[LAG_IDLE],
            mb(d[LAG_BYTES]),
            mb(held),
            g.waiting[0],
            g.waiting[1],
            mb(g.waiting[2]),
            mb(g.waiting[3]),
            d[LAG_TIMED],
            LAG_MS_MOST,
            d[LAG_OVER],
            mb(LAG_BYTES_MOST),
            d[LAG_FULL],
        ));
    }
    if on[3] != 0 {
        parts.push(format!(
            "pool rest (VICTORY_POOL_REST_MS) {} ms: {} pieces of the stand-ins' pool free again after resting, {} given back \
             and not free yet ({} blocks), {} stand-ins not made for want of blocks meanwhile",
            on[3], d[REST_PIECES], g.resting[0], g.resting[1], d[REST_FULL],
        ));
    }
    format!("VRAM guards per 5 s: {}", parts.join("; "))
}

#[cfg(test)]
mod tests {
    use super::*;

    const MB: u64 = 1 << 20;

    #[test]
    fn a_switch_is_off_unless_it_is_a_number() {
        assert_eq!(number(None), 0);
        assert_eq!(number(Some("")), 0);
        assert_eq!(number(Some("on")), 0);
        assert_eq!(number(Some("-5")), 0);
        assert_eq!(number(Some("0")), 0);
        assert_eq!(number(Some(" 1536 ")), 1536);
    }

    /// The review of c927404a: the runs proposed to prove the guards set
    /// the reserve and the lag together.
    #[test]
    fn guards_on_together_are_named_at_the_start() {
        assert_eq!(together([0; 4]), None);
        for alone in 0..4 {
            let mut on = [0; 4];
            on[alone] = 64;
            assert_eq!(together(on), None, "{alone}");
        }
        let text = together([2048 * MB, 0, 64, 0]).unwrap();
        assert!(text.starts_with("2 memory guards are on together (VICTORY_TARGET_RESERVE_MB, VICTORY_RETIRE_LAG)"), "{text}");
        assert!(text.contains("One switch a run") && text.contains("still counts against the reserve (up to 64 MiB"), "{text}");
        let text = together([1536 * MB, 256 * MB, 0, 2500]).unwrap();
        assert!(text.starts_with("3 memory guards are on together"), "{text}");
        assert!(!text.contains("retire lag raises"), "{text}");
    }

    /// 2^44 MiB shifted to bytes was 0: said on, and off.
    #[test]
    fn a_number_of_mib_past_all_sense_is_cut_and_not_wrapped() {
        assert_eq!(mib(0), 0);
        assert_eq!(mib(1536), 1536);
        for absurd in [1 << 20, (1 << 20) + 1, 1 << 44, (1 << 44) + 5, u64::MAX] {
            assert_eq!(mib(absurd), MIB_MOST, "{absurd}");
            assert_eq!(mib(absurd) << 20, 1 << 40, "{absurd}");
            // And a third of the budget is what it comes to.
            assert_eq!(within(6000 * MB, mib(absurd) << 20), 2000 * MB);
        }
    }

    /// The queue's line as the switches' values make it: none on, what was
    /// given; each within a third of the budget.
    #[test]
    fn the_queues_line_goes_by_the_reserve_and_the_margin_asked_for() {
        let budget = 6000 * MB;
        let line = budget / 100 * 90;
        for used in [0, 3000 * MB, 5400 * MB, 7000 * MB] {
            assert_eq!(guarded(0, 0, budget, line, used, |_| panic!("no reserve")), (line, used, 0));
            // A margin alone: the reserve's state is not asked.
            assert_eq!(guarded(0, 1000 * MB, budget, line, used, |_| panic!("no reserve")), (5000 * MB, used, 0));
            // The floor: as given with no margin, even past the budget.
            assert_eq!(floor_guarded(0, 2048 * MB, budget, used), 2048 * MB);
            assert_eq!(floor_guarded(0, 2048 * MB, 1024 * MB, used), 2048 * MB);
        }
        assert_eq!(floor_guarded(256 * MB, 2048 * MB, budget, 5000 * MB), 744 * MB);
        // A margin of 4 GiB is a third of the budget: 2,000 MiB.
        assert_eq!(floor_guarded(4096 * MB, 2048 * MB, budget, 3000 * MB), 1000 * MB);
        // The reserve in effect is what is asked about: 1,536 MiB as it
        // is, 4 GiB cut to a third of the budget.
        let kept_all = |reserve: u64| reserve;
        assert_eq!(guarded(1536 * MB, 0, budget, line, 3000 * MB, kept_all), (line, 4536 * MB, 1536 * MB));
        assert_eq!(guarded(4096 * MB, 0, budget, line, 3000 * MB, kept_all), (line, 5000 * MB, 2000 * MB));
        assert_eq!(guarded(4096 * MB, 9000 * MB, budget, line, 0, kept_all), (4000 * MB, 2000 * MB, 2000 * MB));
        // Kept through the settle rule, as `queue_line` asks it.
        let mut settle = Settle::new();
        let mut at = |written: u64, now: u64| guarded(1536 * MB, 0, budget, line, 3000 * MB, |r| settle.kept(r, written, now));
        assert_eq!(at(220 * MB, 1_000), (line, 4316 * MB, 1316 * MB));
        assert_eq!(at(815 * MB, 2_000), (line, 3721 * MB, 721 * MB));
        assert_eq!(at(815 * MB, 2_000 + SETTLE_MS), (line, 3000 * MB, 0));
    }

    /// The switches unset (as in a test run, unless the environment sets
    /// them: then nothing is asserted), what the layer asks of this module
    /// gives back what it was given.
    #[test]
    fn with_no_switch_set_every_asking_gives_back_what_it_was_given() {
        if NAMES.iter().any(|name| std::env::var_os(name).is_some()) {
            return;
        }
        assert_eq!([target_reserve(), room_margin(), retire_lag(), pool_rest_ms()], [0; 4]);
        let budget = 6000 * MB;
        for used in [0, 3000 * MB, 5400 * MB, 7000 * MB] {
            assert_eq!(queue_line(budget, budget / 100 * 90, used), (budget / 100 * 90, used));
            assert_eq!(floor_within(2048 * MB, budget, used), 2048 * MB);
        }
        assert_eq!(margin_of(budget), 0);
        assert_eq!(together([target_reserve(), room_margin(), retire_lag(), pool_rest_ms()]), None);
        // Nothing was counted by those askings (the reserve's and the
        // margin's counts of the queue's line and floor).
        assert!(COUNTS[RESERVE_KEPT..=MARGIN_FLOOR].iter().all(|c| c.load(Relaxed) == 0));
    }

    #[test]
    fn a_guard_takes_a_third_of_the_budget_at_most() {
        assert_eq!(within(6000 * MB, 1536 * MB), 1536 * MB);
        assert_eq!(within(1024 * MB, 1536 * MB), 1024 * MB / 3);
        assert_eq!(within(6000 * MB, 0), 0);
    }

    /// The reserve is what the written textures do not hold yet, while they
    /// grow and until they have stood still for long enough.
    #[test]
    fn the_reserve_is_kept_until_the_targets_have_settled() {
        let reserve = 1536 * MB;
        let mut s = Settle::new();
        // Loading: 220 MiB of them, for a long time. Under half the
        // reserve: kept however long they stand still.
        assert_eq!(s.kept(reserve, 220 * MB, 1_000), reserve - 220 * MB);
        assert_eq!(s.kept(reserve, 220 * MB, 90_000), reserve - 220 * MB);
        // The world's first frames: they grow, and the reserve gives way
        // to them byte for byte.
        assert_eq!(s.kept(reserve, 815 * MB, 91_000), reserve - 815 * MB);
        // Over half, but grown within the 20 s: still kept.
        assert_eq!(s.kept(reserve, 815 * MB, 91_000 + SETTLE_MS - 1), reserve - 815 * MB);
        // Growth by less than the step does not start the wait again.
        assert_eq!(s.kept(reserve, 870 * MB, 105_000), reserve - 870 * MB);
        assert_eq!(s.kept(reserve, 870 * MB, 91_000 + SETTLE_MS), 0);
        assert!(s.settled());
    }

    /// Before the reserve is given back, growth by the step starts the
    /// wait again (r1: 815 MiB in the world's first frames, 1,118 MiB a
    /// minute on).
    #[test]
    fn growth_before_the_reserve_is_given_back_starts_the_wait_again() {
        let reserve = 1536 * MB;
        let mut s = Settle::new();
        assert_eq!(s.kept(reserve, 815 * MB, 91_000), reserve - 815 * MB);
        assert_eq!(s.kept(reserve, 940 * MB, 105_000), reserve - 940 * MB);
        assert_eq!(s.kept(reserve, 940 * MB, 91_000 + SETTLE_MS), reserve - 940 * MB);
        assert_eq!(s.kept(reserve, 940 * MB, 105_000 + SETTLE_MS - 1), reserve - 940 * MB);
        assert_eq!(s.kept(reserve, 940 * MB, 105_000 + SETTLE_MS), 0);
    }

    /// The review of c927404a: a cut scene makes 64 MiB of targets a minute
    /// into the world. By xmem's rule the whole remainder came back for
    /// 20 s (here 532 MiB taken from the queue at once); it stays given.
    #[test]
    fn growth_after_the_reserve_is_given_back_does_not_bring_it_back() {
        let reserve = 1536 * MB;
        let mut s = Settle::new();
        assert_eq!(s.kept(reserve, 870 * MB, 1_000), reserve - 870 * MB);
        assert_eq!(s.kept(reserve, 870 * MB, 1_000 + SETTLE_MS), 0);
        for (written, at) in [(940, 60_000), (1004, 60_016), (1118, 90_000), (1500, 90_500), (1400, 95_000)] {
            assert_eq!(s.kept(reserve, written * MB, at), 0, "{written} MiB at {at}");
            assert!(s.settled());
        }
        // The world is let go (under half the reserve): kept again for the
        // next one, and that one's growth waits its 20 s anew.
        assert_eq!(s.kept(reserve, 220 * MB, 200_000), reserve - 220 * MB);
        assert!(!s.settled());
        assert_eq!(s.kept(reserve, 815 * MB, 260_000), reserve - 815 * MB);
        assert_eq!(s.kept(reserve, 815 * MB, 260_000 + SETTLE_MS - 1), reserve - 815 * MB);
        assert_eq!(s.kept(reserve, 815 * MB, 260_000 + SETTLE_MS), 0);
    }

    #[test]
    fn targets_past_the_reserve_keep_nothing_and_a_fall_brings_it_back() {
        let reserve = 1024 * MB;
        let mut s = Settle::new();
        // More written textures than the reserve: none of it is kept, grown
        // lately or not.
        assert_eq!(s.kept(reserve, 2000 * MB, 5_000), 0);
        assert_eq!(s.kept(reserve, 2000 * MB, 5_000 + SETTLE_MS), 0);
        // They are let go (back to a menu): under half the reserve, it is
        // kept again for the next world, with no wait to run out.
        assert_eq!(s.kept(reserve, 200 * MB, 60_000), reserve - 200 * MB);
        assert_eq!(s.kept(reserve, 200 * MB, 600_000), reserve - 200 * MB);
        // A fall that stays over half does not start the wait again.
        let mut s = Settle::new();
        assert_eq!(s.kept(reserve, 900 * MB, 1_000), reserve - 900 * MB);
        assert_eq!(s.kept(reserve, 700 * MB, 1_000 + SETTLE_MS), 0);
    }

    /// Whatever the switches say, the queue's line is no higher and the use
    /// no lower than without them, and with both off they are the same.
    #[test]
    fn the_guards_only_ever_leave_less_room() {
        let budget = 6000 * MB;
        let line = budget / 100 * 90;
        for used in (0..=7000).step_by(250).map(|mb| mb * MB) {
            assert_eq!(lowered(budget, line, used, 0, 0), (line, used));
            for margin in [0, 256 * MB, 1024 * MB, 9000 * MB] {
                for kept in [0, 300 * MB, 1536 * MB] {
                    let (lower, at) = lowered(budget, line, used, margin, kept);
                    assert!(lower <= line && at >= used, "{used} {margin} {kept}");
                    assert!(lower.saturating_sub(at) <= line.saturating_sub(used), "{used} {margin} {kept}");
                }
                for floor in [0, 500 * MB, 2048 * MB] {
                    assert!(floor_left(floor, budget, used, margin) <= floor, "{used} {margin} {floor}");
                }
            }
        }
    }

    #[test]
    fn the_margin_lowers_the_line_only_past_a_tenth_of_the_budget() {
        let budget = 6000 * MB;
        let line = budget / 100 * 90;
        // 256 MiB: the line at nine tenths is 600 MiB under the budget.
        assert_eq!(lowered(budget, line, 0, 256 * MB, 0).0, line);
        assert_eq!(lowered(budget, line, 0, 1000 * MB, 0).0, 5000 * MB);
        // The floor stops at the margin: 2 GiB of copies whatever the card
        // holds became what is left under the budget less the margin.
        assert_eq!(floor_left(2048 * MB, budget, 3000 * MB, 256 * MB), 2048 * MB);
        assert_eq!(floor_left(2048 * MB, budget, 5000 * MB, 256 * MB), 744 * MB);
        assert_eq!(floor_left(2048 * MB, budget, 5900 * MB, 256 * MB), 0);
    }

    #[test]
    fn the_reserve_counts_as_used_against_the_line() {
        let budget = 6000 * MB;
        let line = budget / 100 * 90;
        // 3,000 MiB in use and 1,316 MiB kept for targets: 1,084 MiB of
        // room where there were 2,400.
        let (lower, at) = lowered(budget, line, 3000 * MB, 0, 1316 * MB);
        assert_eq!(lower - at, 1084 * MB);
        // The targets made (800 MiB of them): the use grew by what the
        // reserve gave way by, and the room is the same.
        let (lower, at) = lowered(budget, line, 3800 * MB, 0, 516 * MB);
        assert_eq!(lower - at, 1084 * MB);
    }

    #[test]
    fn an_object_waits_the_lag_after_its_submissions() {
        // No lag: once the submissions running then have finished.
        assert!(!due(10, 9, 0));
        assert!(due(10, 10, 0));
        // A lag of 64: that many submissions later, and never earlier than
        // without it.
        assert!(!due(10, 10, 64));
        assert!(!due(10, 73, 64));
        assert!(due(10, 74, 64));
        for (at, finished, lag) in [(0, 0, 3), (5, 2, 1), (7, 300, 64)] {
            assert!(!due(at, finished, lag) || due(at, finished, 0));
        }
    }

    /// `crate::host::retire` and `bury` as they go through [`let_go`] and
    /// [`burial`]: objects are let go over some submissions, and after
    /// each one the waiting are sorted. Returns, by object, the number of
    /// the submission after which it was dropped (`None`: still waiting).
    fn drive(lag: u64, let_go_at: &[(u64, bool, u64)], submissions: u64, ms_a_submission: u64) -> Vec<Option<u64>> {
        let mut dropped = vec![None; let_go_at.len()];
        let mut queue: Vec<(usize, Waiting)> = Vec::new();
        let mut held = 0;
        for finished in 0..=submissions {
            let now = finished * ms_a_submission;
            // Let go after submission `finished` has finished: while the
            // next one runs, or with nothing running.
            for (id, &(at, running, bytes)) in let_go_at.iter().enumerate().filter(|(_, o)| o.0 == finished) {
                let started = if running { at + 1 } else { at };
                match let_go(running, lag, held, bytes) {
                    LetGo::Now | LetGo::Full => dropped[id] = Some(finished),
                    LetGo::Wait | LetGo::WaitIdle => {
                        queue.push((id, Waiting { at: started, bytes, since: now }));
                        held += bytes;
                    }
                }
            }
            let b = burial(std::mem::take(&mut queue), |o| o.1, finished, lag, now);
            for (id, _) in b.done {
                dropped[id] = Some(finished);
            }
            queue = b.keep;
            held = if lag == 0 { 0 } else { b.held };
        }
        dropped
    }

    /// Without the switch: at once with nothing running, else when the
    /// submission running then has finished. What `retire` and `bury` did
    /// before the lag, object by object.
    #[test]
    fn with_no_lag_objects_go_as_they_always_did() {
        let let_go_at = [(0, false, 500 * MB), (0, true, 500 * MB), (3, true, 0), (3, false, 9 * MB), (7, true, MB)];
        assert_eq!(drive(0, &let_go_at, 10, 1), [Some(0), Some(1), Some(4), Some(3), Some(8)]);
        // And whatever the time between submissions.
        assert_eq!(drive(0, &let_go_at, 10, 60_000), [Some(0), Some(1), Some(4), Some(3), Some(8)]);
        // The sorting itself is the old partition, in the old order.
        let waiting: Vec<u64> = vec![5, 9, 2, 7, 6, 12];
        for finished in 0..14 {
            let b = burial(waiting.clone(), |&at| Waiting { at, bytes: u64::MAX, since: 0 }, finished, 0, u64::MAX);
            let (done, keep): (Vec<u64>, Vec<u64>) = waiting.iter().partition(|&&at| at <= finished);
            assert_eq!((b.done, b.keep, b.timed, b.over, b.held), (done, keep, 0, 0, 0), "{finished}");
        }
        for (running, held) in [(false, 0), (false, u64::MAX), (true, 0)] {
            assert_eq!(let_go(running, 0, held, 900 * MB), if running { LetGo::Wait } else { LetGo::Now });
        }
    }

    #[test]
    fn with_a_lag_objects_go_that_many_submissions_later() {
        // Small objects, quick submissions: neither bound is met.
        let let_go_at = [(10, false, MB), (10, true, MB), (13, true, 0), (13, false, 2 * MB), (17, true, MB)];
        assert_eq!(drive(4, &let_go_at, 22, 1), [Some(14), Some(15), Some(18), Some(17), Some(22)]);
        // Never earlier than with no lag, whatever the bounds do.
        for ms in [1, 700, 5_000] {
            for lag in [1, 4, 64] {
                let (with, without) = (drive(lag, &let_go_at, 22, ms), drive(0, &let_go_at, 22, ms));
                for (with, without) in with.iter().zip(&without) {
                    assert!(with.is_none_or(|with| Some(with) >= *without), "{lag} {ms}: {with:?} {without:?}");
                }
            }
        }
    }

    /// The review of c927404a: a world's start lets go of hundreds of MiB
    /// while it makes as much anew.
    #[test]
    fn the_lag_never_holds_more_than_its_bytes_once_submissions_have_finished() {
        // With nothing running: the first 64 MiB wait, the rest goes at
        // once, as without the switch.
        assert_eq!(let_go(false, 64, 0, 64 * MB), LetGo::WaitIdle);
        assert_eq!(let_go(false, 64, 40 * MB, 24 * MB), LetGo::WaitIdle);
        assert_eq!(let_go(false, 64, 40 * MB, 25 * MB), LetGo::Full);
        assert_eq!(let_go(false, 64, 0, 300 * MB), LetGo::Full);
        // What holds no counted memory always waits; a running submission
        // is always waited for.
        assert_eq!(let_go(false, 64, 64 * MB, 0), LetGo::WaitIdle);
        assert_eq!(let_go(true, 64, 900 * MB, 300 * MB), LetGo::Wait);
        // Old targets let go while a submission runs: 8 of 40 MiB. When it
        // has finished they all go, with the references let go beside them.
        let mut waiting: Vec<Waiting> = (0..8).map(|_| Waiting { at: 10, bytes: 40 * MB, since: 0 }).collect();
        waiting.push(Waiting { at: 10, bytes: 0, since: 0 });
        // One let go for the next submission stays, as without the switch.
        waiting.push(Waiting { at: 11, bytes: 30 * MB, since: 0 });
        let b = burial(waiting.clone(), |w| *w, 9, 64, 5);
        assert_eq!((b.done.len(), b.keep.len(), b.held), (0, 10, 350 * MB), "their submission still runs");
        let b = burial(waiting, |w| *w, 10, 64, 5);
        assert_eq!((b.done.len(), b.over, b.timed), (9, 9, 0));
        assert_eq!((b.keep.as_slice(), b.held), ([Waiting { at: 11, bytes: 30 * MB, since: 0 }].as_slice(), 30 * MB));
        // 64 MiB or less waits the lag.
        let waiting: Vec<Waiting> = (0..4).map(|_| Waiting { at: 10, bytes: 16 * MB, since: 0 }).collect();
        let b = burial(waiting.clone(), |w| *w, 10, 64, 5);
        assert_eq!((b.done.len(), b.keep.len(), b.held, b.over), (0, 4, 64 * MB, 0));
        let b = burial(waiting, |w| *w, 74, 64, 5);
        assert_eq!((b.done.len(), b.keep.len(), b.held, b.over, b.timed), (4, 0, 0, 0, 0));
    }

    #[test]
    fn the_lag_never_holds_an_object_long_past_its_submissions() {
        // A loading screen: a submission every 700 ms. An object let go
        // with nothing running after submission 1 waits 64 submissions by
        // the lag: 45 s. It goes at the first burial 2 s on.
        let dropped = drive(64, &[(1, false, MB), (1, true, MB)], 10, 700);
        assert_eq!(dropped, [Some(4), Some(4)]);
        // Its submission still running, an object waits however long.
        let waiting = vec![Waiting { at: 5, bytes: MB, since: 0 }];
        let b = burial(waiting.clone(), |w| *w, 4, 64, 60_000);
        assert_eq!((b.done.len(), b.timed), (0, 0));
        let b = burial(waiting.clone(), |w| *w, 5, 64, LAG_MS_MOST - 1);
        assert_eq!((b.done.len(), b.timed), (0, 0));
        let b = burial(waiting, |w| *w, 5, 64, LAG_MS_MOST);
        assert_eq!((b.done.len(), b.timed, b.held), (1, 1, 0));
    }

    #[test]
    fn the_line_has_a_part_for_each_switch_that_is_on() {
        let mut d = [0u64; COUNTED];
        d[RESERVE_KEPT] = 40;
        d[RESERVE_NO_ROOM] = 12;
        d[LAG_DROPPED] = 3700;
        d[LAG_IDLE] = 9;
        d[LAG_BYTES] = 550 * MB;
        d[LAG_TIMED] = 30;
        d[LAG_OVER] = 12;
        d[LAG_FULL] = 4;
        let waiting = [210, 2048, 40 * MB, 64 * MB];
        let g = Gauges { reserve: [1536 * MB, 721 * MB, 815 * MB, 0], waiting, resting: [0, 0] };
        let text = line([1536 * MB, 0, 64, 0], &d, &g, 1280);
        assert_eq!(
            text,
            "VRAM guards per 5 s: target reserve (VICTORY_TARGET_RESERVE_MB) 1536 MiB of the 1536 asked: 721 MiB kept now with \
             815 MiB of written textures (not settled), kept in 40 askings of the texture queue's room, 12 of them left \
             without room by it alone; retire lag (VICTORY_RETIRE_LAG) 64 submissions: 3700 objects dropped after it (9 of \
             them let go with nothing running), 550 MiB of host textures and card copies freed by those drops over 1280 \
             submissions, about 27 MiB kept longer at a time; 210 objects waiting now (most 2048) holding 40 MiB (most 64); \
             its bounds: 30 of those dropped went by the 2000 ms limit and 12 as more than 64 MiB waited, 4 more let go with \
             nothing running went at once as that much waited"
        );
        d[MARGIN_FLOOR] = 2;
        d[MARGIN_REFUSED] = 5;
        d[MARGIN_REFUSED_BYTES] = 80 * MB;
        d[REST_PIECES] = 1700;
        d[REST_FULL] = 3;
        let g = Gauges { reserve: [0; 4], waiting: [0; 4], resting: [850, 1900] };
        let text = line([0, 256 * MB, 0, 2500], &d, &g, 0);
        assert_eq!(
            text,
            "VRAM guards per 5 s: room margin (VICTORY_ROOM_MARGIN_MB) 256 MiB: the queue's line lowered in 0 askings (0 left \
             without room by it alone), its floor cut in 2, 5 read-only copies refused by it alone (80 MiB); pool rest \
             (VICTORY_POOL_REST_MS) 2500 ms: 1700 pieces of the stand-ins' pool free again after resting, 850 given back and \
             not free yet (1900 blocks), 3 stand-ins not made for want of blocks meanwhile"
        );
    }
}
