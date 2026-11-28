//! Textures picked by index whose source read blank when they were
//! uploaded, and slots called done whose source changed since.
//!
//! The pass over textures picked by index (`crate::draw`, `heap_textures`)
//! uploads a slot whole and looks at its memory again at fixed frames
//! after the upload (`RECHECK_FRAMES`: 4, 16, 56, 176 and 576 frames on):
//! a look that finds the fingerprint changed uploads it again, the fifth
//! that finds it unchanged calls the slot done, and from then on only a
//! descriptor write, the runtime's memory events (placed views only), a
//! room let-go or a null slot seen read bring it back. A source that was
//! all zero at the upload (the title wrote the view before the bytes, or
//! filled them with stores nothing tells of) and that is filled after the
//! fifth look keeps its black host copy for good: on a face, a wall, a
//! poster, whatever the slot shows, of any format or shape. Nothing told
//! a blank source apart from any other.
//!
//! `VICTORY_TEXTURE_RELOOK=1` (off when unset or 0): a slot whose source
//! read blank where its fingerprint looks
//! (`crate::texture::fingerprint_and_zeros`, the same read) has the five
//! looks of the schedule above as every slot has, at the same frames and
//! with no cap; where the fifth would call it done while still blank, it
//! is looked at again every 64 frames (at most what about four seconds
//! is, [`wait`]), with no end while it stays blank. A look that finds it
//! no longer blank uploads it again, and the usual looks follow. It ends
//! as every slot of the queue ends otherwise too (written again, made due
//! by a memory event, let go for room). The looks past the schedule read
//! what the fingerprint reads (48 KiB at most), at most [`LOOKS_MAX`] of
//! them and [`BYTES_MAX`] bytes a frame, the rest put off a few frames
//! ([`put_off`]); they and the put-offs do not count as the pass serving
//! the slot, so a blank copy is let go for room when idle as a slot
//! called done is. Counted on a line every five seconds ([`line`]).
//!
//! Blank slots are told apart in the queue by their print: [`BLANK`], a
//! print no fingerprint of bytes gives in practice, and [`FOUND`] once a
//! look found such a slot filled and its new upload waits (counted once).
//! They are written only while [`watching`]; then an unchanged look of
//! such a slot is one that finds the memory still blank, which is what
//! comparing the fingerprint of zeros said before: without the rule the
//! schedule is the one above, and with the census alone (below) the pass
//! does what it did.
//!
//! `VICTORY_TEXTURE_STALE_CENSUS=1` (diagnostics builds): every slot the
//! fifth look calls done is noted ([`Census`], at most [`CENSUS_MAX`]),
//! and each frame [`census_looks`] of them in turn are read again (the
//! same fingerprint): how many differ now from what was uploaded, by the
//! frames since they were called done, whether they were blank then or
//! are now, whether the shaders read them lately. One served again by the
//! pass (made due by anything) leaves the census; so does one whose view
//! now names other memory. Read-only: it uploads nothing. Whether a
//! change is one nothing else brings up to date (no table read the slot
//! lately, its memory not blank now) is counted jointly, with and without
//! the shaders reading it lately.
//!
//! `VICTORY_TEXTURE_DONE_LOOKS=1` (off when unset or 0; any build): the
//! census made to act, for every slot the fifth look calls done after an
//! upload from title memory (placed textures and texture objects, any
//! format or shape). They are kept in the same bounded ring ([`Ring`]);
//! each frame at most [`DONE_LOOKS_MAX`] of them are looked at again, at
//! most [`DONE_BYTES_MAX`] bytes read, those the shaders read lately
//! (`crate::feedback`) first and the rest in turns ([`Ring::pick`]). A
//! slot whose source differs is put back in the queue as one the pass's
//! own look finds changed (`HostHeap::texture_slot_again`, [`stale_print`]):
//! uploaded again, with the usual looks after, and called done back into
//! the ring. A slot whose view shows other memory now leaves the ring
//! unread; one not all mapped is not read (asked as the pass asks); one
//! whose texture a copy on the GPU wrote (`VICTORY_GPU_FILLED`,
//! `crate::filled`) or that the host renders to leaves it unread and is
//! never put back by the rule. The bytes count against the pass's.
//! Over 48 KiB the fingerprint reads three windows of 16 KiB: every
//! second look of such a slot reads one of [`SPOTS`] other sets of three
//! windows instead ([`Window`]), whose print its first read notes, so a
//! change made since then outside the fingerprint's windows is found too.
//! Counted on a line of its own every five seconds ([`done_line`]), with
//! the census as well (the rule off). A slot found changed is stale there
//! until the pass records a copy of it (a staging buffer made by its
//! upload: `crate::texture::staged`), calls it done anew, or leaves it to
//! the tables, whether the rule put it back or not: an upload reached with
//! no copy recorded, or none within [`REQUEUED_FRAMES`], leaves it stale.
//! A slot uploaded again with a copy is checked at its next look in the
//! ring (same, or changed again). The ring holds the slots of one host
//! heap, the first that calls a slot done; another heap's are counted and
//! not kept (slot numbers are per heap).
//! shortcut: the ring's reads go through `crate::host::copy_mapped`,
//! which a replay capture notes as read; it is not for runs that capture.

#![cfg_attr(not(feature = "diagnostics"), allow(dead_code))]

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};

/// The print a blank slot keeps in the queue in place of its fingerprint.
/// Fingerprints are the first 8 bytes of a blake3 hash with the low bit
/// set: 1 only when those bytes are 0 or 1.
pub(crate) const BLANK: u64 = 1;
/// The print of a slot whose blank source a look found filled, until it
/// is uploaded again (which gives it a print of its bytes): it stays a
/// blank print to the looks, but is not found filled a second time when
/// the upload waits (a write under way, a stand-in, memory in part).
pub(crate) const FOUND: u64 = 3;

/// Whether `print` is one of the blank prints ([`BLANK`], [`FOUND`]).
pub(crate) fn is_blank(print: u64) -> bool {
    print == BLANK || print == FOUND
}

/// Looks of blank slots past the schedule that read title memory, at
/// most, a frame.
pub(crate) const LOOKS_MAX: u64 = 64;
/// Bytes those looks read at most a frame (64 of 48 KiB).
pub(crate) const BYTES_MAX: u64 = 3 << 20;

/// The frames the old schedule ends at: a slot looked at no more after.
pub(crate) const OLD_END: u64 = 576;

/// Whether the rule is on (`VICTORY_TEXTURE_RELOOK=1`).
pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("VICTORY_TEXTURE_RELOOK").is_some_and(|v| v == "1");
        if on {
            tracing::info!(
                "textures picked by index whose source read blank at the upload are looked at again until it is not \
                 (VICTORY_TEXTURE_RELOOK=1): the schedule's five looks, then every {PAST_WAIT} frames; at most \
                 {LOOKS_MAX} looks and {BYTES_MAX} bytes a frame past the schedule"
            );
        }
        on
    })
}

/// Whether blank sources are told apart and counted: with the rule, or
/// with the ring of slots called done (the census, the looks at them).
pub(crate) fn watching() -> bool {
    on() || ring_on()
}

/// The frames between a blank slot's looks past the schedule: 64, no
/// more than `most`, the pass's longest wait (about four seconds of
/// frames, at least 16), and never under 8.
pub(crate) fn wait(most: u64) -> u64 {
    PAST_WAIT.min(most.max(8))
}

/// [`wait`] before `most`.
const PAST_WAIT: u64 = 64;

/// Whether a slot that has had `looks` unchanged looks is past `schedule`
/// (the frames of the five looks every slot has): its next look is one
/// only the rule makes.
pub(crate) fn past(schedule: &[u64], looks: u8) -> bool {
    usize::from(looks) >= schedule.len()
}

/// Whether the look at a slot with print `print` and `looks` looks so far
/// is one of the rule's own (past the schedule, blank): it goes against
/// the frame's caps ([`take`]), and neither it nor its put-off counts as
/// the pass serving the slot. `rule`: [`on`].
pub(crate) fn capped(rule: bool, schedule: &[u64], print: u64, looks: u8) -> bool {
    rule && is_blank(print) && past(schedule, looks)
}

/// A look a blank slot could not have this frame (the cap): the frame it
/// waits for instead, spread over 8 frames by its slot so that a backlog
/// does not come due all at once.
pub(crate) fn put_off(frame: u64, index: u32) -> u64 {
    frame + 8 + u64::from(index % 8)
}

/// What a look at a slot uploaded whole finds, and what follows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Look {
    /// Unchanged: looked at again from frame `due`, as its `looks`-th look.
    Again { due: u64, looks: u8 },
    /// Unchanged at the last look of the schedule: out of the queue.
    /// `blank`: its source is still blank.
    Done { blank: bool },
    /// Changed (or no longer blank): uploaded again.
    Changed,
}

/// The look at a slot that was uploaded whole with print `print` and has
/// had `looks` looks so far, in `frame`; `now`: the fingerprint of its
/// memory now and whether that read was blank. `schedule`: the frames
/// between the looks every slot has. `rule`: [`on`]. A slot with a blank
/// print ([`is_blank`]) is unchanged while its memory reads blank; it has
/// the schedule's looks as any other, and with the rule it is not called
/// done at their end but looked at again for as long as it stays blank
/// ([`wait`]).
pub(crate) fn after_look(
    rule: bool,
    schedule: &[u64],
    print: u64,
    looks: u8,
    frame: u64,
    now: (u64, bool),
    most: u64,
) -> Look {
    let blank = is_blank(print);
    let unchanged = if blank { now.1 } else { now.0 == print };
    if !unchanged {
        return Look::Changed;
    }
    match schedule.get(usize::from(looks) + 1) {
        Some(&next) => Look::Again { due: frame + next, looks: looks + 1 },
        None if blank && rule => Look::Again { due: frame + wait(most), looks: looks.saturating_add(1) },
        None => Look::Done { blank },
    }
}

/// The print a slot uploaded whole keeps in the queue: [`BLANK`] when
/// the fingerprint's read of its source was all zeros (`blank`, told only
/// while [`watching`]), else its fingerprint `print`.
pub(crate) fn upload_print(print: u64, blank: bool) -> u64 {
    if blank { BLANK } else { print }
}

/// The print a look that found a slot's memory `Changed` leaves it with
/// until its upload: [`FOUND`] for a slot first found filled (counted
/// then, [`found_filled`]), `None` (as it was) for any other.
pub(crate) fn found_print(print: u64) -> Option<u64> {
    (print == BLANK).then_some(FOUND)
}

/// Before the pass serves a slot waiting for a look with print `print`
/// and `looks` looks so far: the frame its look is put off to, when it is
/// one of the rule's own ([`capped`]) of a slot not found filled yet
/// ([`BLANK`]: one whose upload waits is not held back) and `take` (the
/// frame's caps, for the bytes the look reads) says no. `None`: it is
/// served.
#[allow(clippy::too_many_arguments)]
pub(crate) fn put_off_before(
    rule: bool,
    schedule: &[u64],
    print: u64,
    looks: u8,
    len: u64,
    frame: u64,
    index: u32,
    take: &mut dyn FnMut(u64) -> bool,
) -> Option<u64> {
    let capped = print == BLANK && capped(rule, schedule, print, looks);
    (capped && !take(crate::texture::fingerprint_bytes(len))).then(|| put_off(frame, index))
}

/// What the pass does after a look ([`after_look`]), for `crate::draw`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Step {
    /// Looked at again from frame `due` as its `looks`-th look; `served`:
    /// noted as served by the pass (not so a look past the schedule);
    /// `still_blank`: a blank source found blank (`Some(past)`, [`still_blank`]).
    Again { due: u64, looks: u8, served: bool, still_blank: Option<bool> },
    /// Out of the queue; `blank`: called done while blank (watched).
    Done { blank: bool },
    /// Uploaded again; `found`: a blank source first found filled, with
    /// the print it keeps until then and whether a look of the rule's own
    /// found it ([`found_print`], [`found_filled`]).
    Changed { found: Option<(u64, bool)> },
}

/// [`after_look`] and what follows from it in the pass: `watching`:
/// [`watching`], the rest as there.
#[allow(clippy::too_many_arguments)]
pub(crate) fn decide(
    rule: bool,
    watching: bool,
    schedule: &[u64],
    print: u64,
    looks: u8,
    frame: u64,
    now: (u64, bool),
    most: u64,
) -> Step {
    let blank = watching && is_blank(print);
    let past = capped(rule, schedule, print, looks);
    match after_look(rule, schedule, print, looks, frame, now, most) {
        Look::Again { due, looks: next } => Step::Again {
            due,
            looks: next,
            served: !capped(rule, schedule, print, next),
            still_blank: blank.then_some(past),
        },
        Look::Done { blank } => Step::Done { blank: watching && blank },
        Look::Changed => Step::Changed { found: if blank { found_print(print).map(|p| (p, past)) } else { None } },
    }
}

/// The looks of blank slots taken this frame, against the caps.
#[derive(Debug, Default)]
pub(crate) struct Budget {
    frame: u64,
    looks: u64,
    bytes: u64,
}

impl Budget {
    pub(crate) const fn new() -> Self {
        Budget { frame: u64::MAX, looks: 0, bytes: 0 }
    }

    /// A look of `bytes` in `frame`, if the frame's caps leave room for it.
    pub(crate) fn take(&mut self, frame: u64, bytes: u64) -> bool {
        if frame != self.frame {
            (self.frame, self.looks, self.bytes) = (frame, 0, 0);
        }
        if self.looks >= LOOKS_MAX || self.bytes + bytes > BYTES_MAX {
            return false;
        }
        self.looks += 1;
        self.bytes += bytes;
        true
    }

    /// This frame's looks and bytes so far.
    pub(crate) fn spent(&self) -> (u64, u64) {
        (self.looks, self.bytes)
    }
}

static BUDGET: Mutex<Budget> = Mutex::new(Budget::new());

/// A look of `bytes` at a blank slot in `frame`, if the caps allow it
/// (counted either way).
pub(crate) fn take(frame: u64, bytes: u64) -> bool {
    let (taken, (looks, spent)) = {
        let mut budget = BUDGET.lock().unwrap_or_else(|e| e.into_inner());
        let taken = budget.take(frame, bytes);
        (taken, budget.spent())
    };
    if taken {
        count(LOOKED, 1);
        count(BYTES, bytes);
        COUNTS[MOST_LOOKS].fetch_max(looks, Relaxed);
        COUNTS[MOST_BYTES].fetch_max(spent, Relaxed);
    } else {
        count(PUT_OFF, 1);
    }
    taken
}

/// Counts for the line every five seconds, taken at each line (but the
/// census gauges).
pub(crate) static COUNTS: [AtomicU64; 32] = [const { AtomicU64::new(0) }; 32];
/// Slots uploaded whole whose source read blank: placed views, texture
/// objects; of them, slots that showed a stand-in then.
pub(crate) const BLANK_PLACED: usize = 0;
pub(crate) const BLANK_OBJECT: usize = 1;
pub(crate) const BLANK_OVER_STANDIN: usize = 2;
/// The rule's own looks of blank slots (past the schedule, [`capped`])
/// that read memory; bytes they read; such looks put off by the caps;
/// looks that found the source still blank, and of those the rule's own.
pub(crate) const LOOKED: usize = 3;
pub(crate) const BYTES: usize = 4;
pub(crate) const PUT_OFF: usize = 5;
pub(crate) const STILL_BLANK: usize = 6;
pub(crate) const STILL_BLANK_PAST_END: usize = 7;
/// Blank slots found filled (once each upload), by the frames since their
/// upload ([`FILLED_AT`]); and of them those the rule's own looks found,
/// which the schedule alone would have called done.
pub(crate) const FOUND_FILLED: usize = 8;
pub(crate) const FOUND_PAST_END: usize = 19;
const FILLED_BUCKETS: usize = 6;
/// The ages of [`FOUND_FILLED`]: under 16, 64, 256, [`OLD_END`], 2048, later.
const FILLED_AT: [u64; FILLED_BUCKETS - 1] = [16, 64, 256, OLD_END, 2048];
/// Slots the last look of the old schedule called done while blank.
pub(crate) const DONE_BLANK: usize = 14;
/// The most looks and bytes of blank slots in one frame.
pub(crate) const MOST_LOOKS: usize = 15;
pub(crate) const MOST_BYTES: usize = 16;
/// Gauges (not taken at the line): blank slots in the queue now, and of
/// them those past the schedule ([`gauge`]).
pub(crate) const NOW_BLANK: usize = 17;
pub(crate) const NOW_BLANK_PAST_END: usize = 18;
const GAUGES: [usize; 2] = [NOW_BLANK, NOW_BLANK_PAST_END];

pub(crate) fn count(i: usize, n: u64) {
    COUNTS[i].fetch_add(n, Relaxed);
}

/// The bucket of [`FOUND_FILLED`] for a slot found filled `age` frames
/// after its upload.
pub(crate) fn filled_bucket(age: u64) -> usize {
    FILLED_AT.iter().position(|&at| age < at).unwrap_or(FILLED_BUCKETS - 1)
}

/// A blank slot found filled `age` frames after its upload; `past`: by a
/// look of the rule's own ([`past`] of its looks before this one).
pub(crate) fn found_filled(age: u64, past: bool) {
    count(FOUND_FILLED + filled_bucket(age), 1);
    if past {
        count(FOUND_PAST_END, 1);
    }
}

/// A blank slot found still blank; `past`: by a look of the rule's own.
pub(crate) fn still_blank(past: bool) {
    count(STILL_BLANK, 1);
    if past {
        count(STILL_BLANK_PAST_END, 1);
    }
}

/// The queue's blank slots now (`HostHeap::texture_slots_printed`).
pub(crate) fn gauge(now: u64, past_end: u64) {
    COUNTS[NOW_BLANK].store(now, Relaxed);
    COUNTS[NOW_BLANK_PAST_END].store(past_end, Relaxed);
}

/// The line every five seconds, while blank sources are watched.
pub(crate) fn line() -> Option<String> {
    if !watching() {
        return None;
    }
    let c: Vec<u64> =
        COUNTS.iter().enumerate().map(|(i, c)| if GAUGES.contains(&i) { c.load(Relaxed) } else { c.swap(0, Relaxed) }).collect();
    let f = |i: usize| c[FOUND_FILLED + i];
    let filled: u64 = (0..FILLED_BUCKETS).map(f).sum();
    let mut text = format!(
        "textures picked by index read blank (VICTORY_TEXTURE_RELOOK={}) per 5 s: uploaded blank {} (placed {}, object {}; \
         over a stand-in {}); looks past the schedule {} ({} bytes; put off by the cap {}), still blank {} (at looks past \
         the schedule {}); found filled {} (at looks past the schedule {}; frames after the upload <16 {}, <64 {}, <256 \
         {}, <{OLD_END} {}, <2048 {}, later {}); called done while blank {}; blank slots waiting now {} (past the schedule \
         {}); most in a frame {} looks, {} bytes (cap {LOOKS_MAX}, {BYTES_MAX})",
        u8::from(on()),
        c[BLANK_PLACED] + c[BLANK_OBJECT],
        c[BLANK_PLACED],
        c[BLANK_OBJECT],
        c[BLANK_OVER_STANDIN],
        c[LOOKED],
        c[BYTES],
        c[PUT_OFF],
        c[STILL_BLANK],
        c[STILL_BLANK_PAST_END],
        filled,
        c[FOUND_PAST_END],
        f(0),
        f(1),
        f(2),
        f(3),
        f(4),
        f(5),
        c[DONE_BLANK],
        c[NOW_BLANK],
        c[NOW_BLANK_PAST_END],
        c[MOST_LOOKS],
        c[MOST_BYTES],
    );
    if let Some(census) = census_line() {
        text.push_str("; ");
        text.push_str(&census);
    }
    Some(text)
}

/// Slots in the ring of slots called done at most ([`Ring`]).
pub(crate) const CENSUS_MAX: usize = 1 << 16;

/// The census's looks a frame (`VICTORY_TEXTURE_STALE_CENSUS`: 1 is 16; a
/// number from 2 is that many, at most 64), 0 when off or not a
/// diagnostics build.
pub(crate) fn census_looks() -> u64 {
    static LOOKS: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *LOOKS.get_or_init(|| {
        if !cfg!(feature = "diagnostics") {
            return 0;
        }
        let looks = match std::env::var("VICTORY_TEXTURE_STALE_CENSUS").ok().and_then(|v| v.trim().parse::<u64>().ok()) {
            None | Some(0) => 0,
            Some(1) => 16,
            Some(n) => n.min(64),
        };
        if looks > 0 {
            tracing::info!(
                looks,
                "textures picked by index called done are read again, a few a frame, for a change since \
                 (VICTORY_TEXTURE_STALE_CENSUS): at most {} bytes a frame",
                looks * crate::texture::fingerprint_bytes(u64::MAX)
            );
        }
        looks
    })
}

pub(crate) fn census_on() -> bool {
    census_looks() > 0
}

/// Whether slots called done are looked at again, and put back in the
/// queue when their source differs from what was uploaded
/// (`VICTORY_TEXTURE_DONE_LOOKS=1`; off when unset or 0). Any build.
pub(crate) fn done_looks() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("VICTORY_TEXTURE_DONE_LOOKS").is_some_and(|v| v == "1");
        if on {
            tracing::info!(
                "textures picked by index called done are looked at again, a few a frame, those the shaders read lately \
                 first, and uploaded again when their source differs (VICTORY_TEXTURE_DONE_LOOKS=1): at most \
                 {DONE_LOOKS_MAX} looks and {DONE_BYTES_MAX} bytes a frame; never over a texture a copy on the GPU \
                 filled or one the host renders to"
            );
        }
        on
    })
}

/// Whether the ring of slots called done is kept: with the rule, or with
/// the census.
pub(crate) fn ring_on() -> bool {
    done_looks() || census_on()
}

/// The looks at slots called done a frame at most with the rule
/// ([`done_looks`]), and the bytes they read at most: 16 fingerprints of
/// 48 KiB. A look reads through the kernel's copy (about 0.6 ms a MiB,
/// `crate::texture`) and hashes what it read: about half a millisecond
/// of the pass's thread in a frame at the worst. The census runs ba and bb
/// (16 looks a frame) read about 320 KB a frame on average (ba: 22.8 MB
/// in the 1,136 looks of a 5 s line), most slots being under 48 KiB. The
/// bytes count against the pass's own (192 MiB a frame unless
/// `VICTORY_TEXTURE_STAGE_MB`; this is 0.4 percent of it) and the time
/// against its time, so the slots due are served first as before.
pub(crate) const DONE_LOOKS_MAX: u64 = 16;
pub(crate) const DONE_BYTES_MAX: u64 = 768 << 10;

/// The looks a frame, and the bytes they read at most: the rule's caps
/// with the rule (whatever the census asks), else the census's.
pub(crate) fn ring_caps() -> (u64, u64) {
    if done_looks() {
        (DONE_LOOKS_MAX, DONE_BYTES_MAX)
    } else {
        let looks = census_looks();
        (looks, looks * crate::texture::fingerprint_bytes(u64::MAX))
    }
}

/// Frames within which the shaders' reading a slot counts as lately
/// (`crate::feedback`), as the census counted it.
pub(crate) const SAMPLED_FRAMES: u64 = 64;
/// A slot read lately is looked at again no sooner than this many frames
/// after its last look.
pub(crate) const SAMPLED_EVERY: u64 = 16;
/// The slots of the ring asked a frame whether the shaders read them
/// lately (a load of a stamp each; no title memory is read).
pub(crate) const SCAN_MAX: usize = 2048;
/// Window sets of a slot over 48 KiB that its looks take turns with the
/// fingerprint's ([`Window`]).
pub(crate) const SPOTS: usize = 8;
/// The bytes of a window.
const SPOT_WINDOW: u64 = 16 << 10;
/// A slot put back in the queue whose upload has not come in this many
/// frames is no longer waited for (stale again).
const REQUEUED_FRAMES: u64 = 1024;
/// A slot uploaded again by the rule not looked at in the ring within
/// this many frames is no longer waited for (counted as not looked at).
const VERIFY_FRAMES: u64 = 8192;

/// Which bytes a look at a slot of the ring reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Window {
    /// Those the fingerprint reads (`crate::texture::fingerprint`): the
    /// print the slot was uploaded with tells whether they changed.
    Print,
    /// Over 48 KiB, every second look: three windows of 16 KiB in each
    /// third of the memory, the `n`-th set of [`SPOTS`] ([`spot_offsets`]),
    /// which the fingerprint does not read. The first look at a set notes
    /// its print; the next ones tell whether it changed since.
    Spot(usize),
}

/// The window a look at `e` reads ([`Window`]).
pub(crate) fn window_of(e: &Entry) -> Window {
    if e.len > crate::texture::fingerprint_bytes(u64::MAX) && e.looks % 2 == 1 {
        Window::Spot((e.looks / 2) as usize % SPOTS)
    } else {
        Window::Print
    }
}

/// Where the windows of set `spot` of memory of `len` bytes start: one in
/// each third, the sets [`SPOTS`] strides apart from the third's start
/// (pages apart at least), none past the end. A 700,416-byte texture: a
/// stride of 24 KiB, so the sets cover 384 KiB, which with the
/// fingerprint's 48 KiB (8 KiB of it shared) is 62 percent of it.
pub(crate) fn spot_offsets(len: u64, spot: usize) -> [u64; 3] {
    let third = len / 3;
    let stride = ((third.saturating_sub(SPOT_WINDOW) / SPOTS as u64) & !0xfff).max(0x1000);
    let last = len.saturating_sub(SPOT_WINDOW) & !0xfff;
    let at = |i: u64| ((i * third + (spot as u64 % SPOTS as u64 + 1) * stride) & !0xfff).min(last);
    [at(0), at(1), at(2)]
}

/// The print of set `spot`'s windows of `[at, at + len)` ([`spot_offsets`]),
/// never 0; read through the kernel as the fingerprint is, so pages not
/// there count as zeros.
pub(crate) fn spot_print(at: u64, len: u64, spot: usize) -> u64 {
    thread_local! {
        static READ: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
    }
    let mut hasher = blake3::Hasher::new();
    READ.with(|read| {
        let mut read = read.borrow_mut();
        read.resize(SPOT_WINDOW as usize, 0);
        for from in spot_offsets(len, spot) {
            let n = SPOT_WINDOW.min(len.saturating_sub(from)) as usize;
            read[..n].fill(0);
            crate::host::copy_mapped(read.as_mut_ptr(), (at + from) as *const u8, n, false);
            hasher.update(&read[..n]);
        }
    });
    let mut first = [0u8; 8];
    first.copy_from_slice(&hasher.finalize().as_bytes()[..8]);
    u64::from_le_bytes(first) | 1
}

/// The print a slot put back in the queue waits with: one its memory does
/// not have (the pass's look then finds it changed and uploads it, as it
/// does a slot its own looks found changed), never 0 nor a blank print
/// (which the look would take for "still blank").
pub(crate) fn stale_print(print: u64) -> u64 {
    if is_blank(print) { 5 } else { print ^ 2 }
}

/// A slot called done, as the ring keeps it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Entry {
    /// Its memory (address, bytes) and the print it was uploaded with.
    pub(crate) at: u64,
    pub(crate) len: u64,
    pub(crate) print: u64,
    /// The frame it was called done in, and the frame of its upload.
    pub(crate) done: u64,
    pub(crate) uploaded: u64,
    /// Looks at it in the ring that read its memory, and the frame of the
    /// last look (any).
    pub(crate) looks: u32,
    pub(crate) last: Option<u64>,
    /// The print of each window set when first read (0: not read yet).
    pub(crate) spots: [u32; SPOTS],
    /// The queue's write it was called done as (0: not told): the pop-out
    /// census counts a find of the ring's since that write
    /// (`crate::popout::found_put_back`).
    pub(crate) write: u64,
}

impl Entry {
    pub(crate) fn new(at: (u64, u64), print: u64, done: u64, uploaded: u64) -> Self {
        Entry { at: at.0, len: at.1, print, done, uploaded, looks: 0, last: None, spots: [0; SPOTS], write: 0 }
    }
}

/// The slots called done that nothing has served again since, by slot;
/// those found changed whose copy nothing brought up to date since
/// (`stale`, with the frame of the find); those put back in the queue by
/// the rule whose upload has not come yet (`requeued`, with the frame;
/// stale too); those the rule's put-back got a copy for, until their next
/// look in the ring (`verify`, with the frame of the upload); those it put
/// back at least once (`put_back`).
#[derive(Debug, Default)]
pub(crate) struct Ring {
    slots: BTreeMap<u32, Entry>,
    /// The slot after the last one looked at in turns, and after the last
    /// one asked whether the shaders read it.
    next: u32,
    scan: u32,
    stale: BTreeMap<u32, u64>,
    requeued: BTreeMap<u32, u64>,
    verify: BTreeMap<u32, u64>,
    put_back: BTreeSet<u32>,
}

/// What the pass's upload of a slot was to the ring ([`Ring::uploaded`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Upload {
    /// Not one the rule put back.
    Other,
    /// One the rule put back, a copy recorded.
    Again,
    /// One the rule put back, no copy recorded: stale still.
    NoCopy,
}

/// Puts `index` in a gauge's map, within [`CENSUS_MAX`].
fn note(map: &mut BTreeMap<u32, u64>, index: u32, frame: u64) {
    if map.len() < CENSUS_MAX || map.contains_key(&index) {
        map.insert(index, frame);
    }
}

impl Ring {
    pub(crate) const fn new() -> Self {
        Ring {
            slots: BTreeMap::new(),
            next: 0,
            scan: 0,
            stale: BTreeMap::new(),
            requeued: BTreeMap::new(),
            verify: BTreeMap::new(),
            put_back: BTreeSet::new(),
        }
    }

    /// Slot `index` was called done (the pass's look found its memory as
    /// uploaded: no longer stale): kept, unless the ring is full. Returns
    /// whether it is kept, and whether it had been put back by the rule
    /// and was called done with no upload since.
    pub(crate) fn done(&mut self, index: u32, entry: Entry) -> (bool, bool) {
        self.stale.remove(&index);
        let unuploaded = self.requeued.remove(&index).is_some();
        if self.slots.len() >= CENSUS_MAX && !self.slots.contains_key(&index) {
            return (false, unuploaded);
        }
        self.slots.insert(index, entry);
        (true, unuploaded)
    }

    /// Slot `index` was served by the pass again: out of the ring (stale
    /// still, if it was, until a copy is recorded). Returns whether the
    /// ring held it.
    pub(crate) fn served(&mut self, index: u32) -> bool {
        self.slots.remove(&index).is_some()
    }

    /// Slot `index` reached the pass's upload in `frame`, `copied` when a
    /// copy was recorded: no longer stale then, and, if the rule had put
    /// it back, no longer waited for (checked at its next look; stale
    /// again without a copy).
    pub(crate) fn uploaded(&mut self, index: u32, copied: bool, frame: u64) -> Upload {
        if copied {
            self.stale.remove(&index);
        }
        if self.requeued.remove(&index).is_none() {
            return Upload::Other;
        }
        if copied {
            note(&mut self.verify, index, frame);
            Upload::Again
        } else {
            note(&mut self.stale, index, frame);
            Upload::NoCopy
        }
    }

    /// Slot `index` was left to the tables by the pass (draws that read it
    /// through a table upload it and check it at their submissions): no
    /// longer stale nor waited for. Returns whether the rule had put it back.
    pub(crate) fn tabled(&mut self, index: u32) -> bool {
        self.stale.remove(&index);
        self.verify.remove(&index);
        self.requeued.remove(&index).is_some()
    }

    /// Up to `n` slots to look at in `frame`, each with whether it was
    /// taken as one the shaders read lately: first, of the next
    /// [`SCAN_MAX`] slots in turn, those `sampled` says were, not looked
    /// at in the last [`SAMPLED_EVERY`] frames, at most `sampled_max`;
    /// then the others in turns from where the last turn stopped (each
    /// once while fewer than `n` are kept).
    pub(crate) fn pick(
        &mut self,
        frame: u64,
        n: usize,
        sampled_max: usize,
        sampled: &dyn Fn(u32) -> bool,
    ) -> Vec<(u32, Entry, bool)> {
        let mut out: Vec<(u32, Entry, bool)> = Vec::new();
        if sampled_max > 0 {
            let start = self.scan;
            let mut last = None;
            for (scanned, (&i, e)) in self.slots.range(start..).chain(self.slots.range(..start)).enumerate() {
                if scanned >= SCAN_MAX || out.len() >= sampled_max.min(n) {
                    break;
                }
                last = Some(i);
                if e.last.is_none_or(|l| frame >= l + SAMPLED_EVERY) && sampled(i) {
                    out.push((i, *e, true));
                }
            }
            if let Some(last) = last {
                self.scan = last.wrapping_add(1);
            }
        }
        let left = n.saturating_sub(out.len());
        if left > 0 {
            let start = self.next;
            let picked: Vec<u32> = out.iter().map(|&(i, ..)| i).collect();
            let round: Vec<(u32, Entry, bool)> = self
                .slots
                .range(start..)
                .chain(self.slots.range(..start))
                .filter(|(i, _)| !picked.contains(i))
                .take(left)
                .map(|(&i, &e)| (i, e, false))
                .collect();
            if let Some(&(last, ..)) = round.last() {
                self.next = last.wrapping_add(1);
            }
            out.extend(round);
        }
        out
    }

    pub(crate) fn len(&self) -> usize {
        self.slots.len()
    }

    /// Slots found changed whose copy nothing brought up to date since
    /// (those put back that wait for their upload among them), and of them
    /// those `sampled` says the shaders read lately; the slots put back
    /// that wait for their upload; the slots of the ring `sampled` says
    /// the shaders read lately.
    pub(crate) fn gauges(&self, sampled: &dyn Fn(u32) -> bool) -> Gauges {
        let stale = self.stale.keys().chain(self.requeued.keys());
        Gauges {
            stale: (self.stale.len() + self.requeued.len()) as u64,
            stale_sampled: stale.filter(|&&i| sampled(i)).count() as u64,
            waiting: self.requeued.len() as u64,
            ring_sampled: self.slots.keys().filter(|&&i| sampled(i)).count() as u64,
        }
    }

    /// The slots put back before `frame - REQUEUED_FRAMES` no longer
    /// waited for (the pass found nothing to upload: the host's own, a
    /// write under way that ended otherwise), stale again; those uploaded
    /// again before `frame - VERIFY_FRAMES` and not looked at since no
    /// longer waited for: how many of each.
    fn forget_requeued(&mut self, frame: u64) -> (u64, u64) {
        let gone: Vec<u32> =
            self.requeued.iter().filter(|&(_, &at)| frame >= at + REQUEUED_FRAMES).map(|(&i, _)| i).collect();
        for &i in &gone {
            self.requeued.remove(&i);
            note(&mut self.stale, i, frame);
        }
        let before = self.verify.len();
        self.verify.retain(|_, &mut at| frame < at + VERIFY_FRAMES);
        (gone.len() as u64, (before - self.verify.len()) as u64)
    }
}

/// The ring's gauges ([`Ring::gauges`]).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Gauges {
    pub(crate) stale: u64,
    pub(crate) stale_sampled: u64,
    pub(crate) waiting: u64,
    pub(crate) ring_sampled: u64,
}

static RING: Mutex<Ring> = Mutex::new(Ring::new());

/// What a slot's view shows now, for a look at it in the ring.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Probe {
    /// Where its memory starts (`None`: no texture view there now).
    pub(crate) at: Option<u64>,
    pub(crate) kind: Kind,
    /// All of the memory the slot was uploaded from is mapped now (asked
    /// as the pass asks, `crate::texture::mapped_bytes`; nothing is read).
    pub(crate) mapped: bool,
}

/// Whose contents a slot's texture holds now.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Kind {
    /// Its host copy is made from title memory.
    Title,
    /// A copy on the GPU wrote it (`crate::texture::host_wrote`: with
    /// `VICTORY_GPU_FILLED` the subresources `crate::filled` holds, else
    /// any texture the host copied into): title memory holds nothing valid
    /// for it.
    GpuFilled,
    /// The host renders to it or writes it (not `crate::resource::title_fills`).
    HostOwn,
}

/// What a slot's view shows now ([`Probe`]), from where its memory starts
/// now (`at`) and the texture it names (`texture`, if known): a texture a
/// copy on the GPU wrote (`gpu_filled`, asked first) or the host's own
/// (not `title_fills`) is not the title's whatever its memory holds; the
/// memory is asked whether all of it is mapped (`mapped_bytes`, as the
/// pass asks) only for a view of the same memory whose texture is the
/// title's.
pub(crate) fn classify(
    at: Option<u64>,
    texture: Option<usize>,
    e: &Entry,
    gpu_filled: &dyn Fn(usize) -> bool,
    title_fills: &dyn Fn(usize) -> bool,
    mapped_bytes: &dyn Fn(u64, u64) -> u64,
) -> Probe {
    let kind = match texture {
        Some(t) if gpu_filled(t) => Kind::GpuFilled,
        Some(t) if !title_fills(t) => Kind::HostOwn,
        _ => Kind::Title,
    };
    let mapped = at == Some(e.at) && kind == Kind::Title && mapped_bytes(e.at, e.len) >= e.len;
    Probe { at, kind, mapped }
}

/// The host heap whose slots the ring holds (its address; 0: none yet).
static RING_HEAP: AtomicUsize = AtomicUsize::new(0);

/// Whether the ring is for host heap `heap`'s slots: the first heap that
/// calls a slot done (`claim`) has it; until then any.
pub(crate) fn ring_heap(heap: usize, claim: bool) -> bool {
    if claim {
        return match RING_HEAP.compare_exchange(0, heap, Relaxed, Relaxed) {
            Ok(_) => true,
            Err(now) => now == heap,
        };
    }
    let now = RING_HEAP.load(Relaxed);
    now == 0 || now == heap
}

/// What a turn of the ring asks of the rest ([`turn`]).
pub(crate) struct Hooks<'a> {
    /// Whether the queue holds the slot again (something told of it: left
    /// to the pass, which takes it out when it serves it), and whether a
    /// draw read it through a table lately.
    pub(crate) queued: &'a dyn Fn(u32) -> (bool, bool),
    /// What the slot's view shows now.
    pub(crate) probe: &'a dyn Fn(u32, &Entry) -> Probe,
    /// Whether the shaders read the slot lately ([`SAMPLED_FRAMES`]).
    pub(crate) sampled: &'a dyn Fn(u32) -> bool,
    /// The print of the slot's memory in a window, and whether all of it
    /// read zero (the fingerprint's windows only).
    pub(crate) read: &'a mut dyn FnMut(&Entry, Window) -> (u64, bool),
    /// Puts the slot back in the queue with a print (`HostHeap::texture_slot_again`).
    pub(crate) again: &'a mut dyn FnMut(u32, &Entry, u64) -> bool,
    /// Whether the slot keeps its old copy while the copy of what the
    /// title wrote there since is made (`VICTORY_TEXTURE_SWAP`, a swap
    /// under way: `HostHeap::swap_pending`).
    pub(crate) swapping: &'a dyn Fn(u32) -> bool,
}

/// What one turn of the ring did.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Turn {
    /// Slots taken for a look; of them, left to the pass (queued again),
    /// whose view shows other memory now (out of the ring), whose texture
    /// a copy on the GPU wrote or the host's own (out), whose memory is not
    /// all mapped (not read), not read for the bytes of the frame.
    pub(crate) visited: u64,
    pub(crate) left_to_pass: u64,
    /// Of the slots taken, those not read while a swap of theirs is under
    /// way ([`Hooks::swapping`]; they stay).
    pub(crate) swapping: u64,
    pub(crate) view_changed: u64,
    pub(crate) gpu_filled: u64,
    pub(crate) host_own: u64,
    pub(crate) not_mapped: u64,
    pub(crate) over_bytes: u64,
    /// Looks that read memory, as taken (read lately, in turns); the bytes;
    /// of the looks, those of window sets ([`Window::Spot`]).
    pub(crate) looked_sampled: u64,
    pub(crate) looked_round: u64,
    pub(crate) bytes: u64,
    pub(crate) spot_looks: u64,
    pub(crate) same: u64,
    /// Found changed (out of the ring): in a window set, read lately,
    /// read through a table lately, blank when done, blank now; neither of
    /// the last two nor read through a table (nothing else brings the copy
    /// up to date), and of them read lately; by the frames since done.
    pub(crate) differs: u64,
    pub(crate) differs_spot: u64,
    pub(crate) differs_sampled: u64,
    pub(crate) differs_tabled: u64,
    pub(crate) differs_was_blank: u64,
    pub(crate) differs_now_blank: u64,
    pub(crate) differs_untold: u64,
    pub(crate) differs_untold_sampled: u64,
    pub(crate) since: [u64; 4],
    /// Put back in the queue (with the rule), of them read lately, and put
    /// back before in the run.
    pub(crate) queued_again: u64,
    pub(crate) queued_again_sampled: u64,
    pub(crate) queued_repeat: u64,
    /// Slots the rule's put-back got a copy for, at their next look in the
    /// ring: the fingerprint's windows as uploaded, changed again since,
    /// or out of the ring unread.
    pub(crate) verified_same: u64,
    pub(crate) verified_differs: u64,
    pub(crate) verified_left: u64,
}

/// What a look found of one slot, applied to the ring after the looks:
/// `read` the fingerprint's windows were read and found the same or not.
enum Found {
    Stays { next: Entry, read: Option<bool> },
    Leaves,
    Changed { queued: bool, read: Option<bool> },
}

/// One turn of `ring` in `frame`: up to `looks` slots ([`Ring::pick`],
/// three in four of them at most read lately), each looked at unless the
/// queue holds it again; one whose view shows other memory, or whose
/// texture is GPU-filled or the host's own, leaves the ring unread; one
/// not all mapped is not read; the rest are read in their window while
/// the frame's `bytes` allow. Found changed: out of the ring, and with
/// `act` (the rule) put back in the queue; without it noted stale. The
/// ring is not locked while the hooks run.
pub(crate) fn turn(ring: &Mutex<Ring>, frame: u64, act: bool, looks: u64, bytes: u64, hooks: Hooks) -> Turn {
    let mut t = Turn::default();
    let n = looks as usize;
    let picks = ring.lock().unwrap_or_else(|e| e.into_inner()).pick(frame, n, n * 3 / 4, hooks.sampled);
    let mut found: Vec<(u32, Entry, Found)> = Vec::with_capacity(picks.len());
    for (index, e, first) in picks {
        t.visited += 1;
        let (queued, tabled) = (hooks.queued)(index);
        if queued {
            // Not taken again by the scan for slots read lately while the
            // queue holds it.
            t.left_to_pass += 1;
            found.push((index, e, Found::Stays { next: Entry { last: Some(frame), ..e }, read: None }));
            continue;
        }
        // `VICTORY_TEXTURE_SWAP`: a slot keeping its old copy while the
        // new one is made shows another copy than the one its entry
        // describes; a look now would compare the wrong copy (and a
        // put-back would serve a slot the swap holds). Not read while the
        // swap is under way; it stays, and is looked at after. Rare: the
        // title write that begins a swap queues the slot (left to the pass
        // above), and the pass serving it takes it out of the ring; only a
        // draw that reads it through a table takes it out of the queue
        // (`HostHeap::texture_slot_tabled`) with its change-over still to
        // come and the ring still holding it.
        if (hooks.swapping)(index) {
            t.swapping += 1;
            found.push((index, e, Found::Stays { next: Entry { last: Some(frame), ..e }, read: None }));
            continue;
        }
        let probe = (hooks.probe)(index, &e);
        if probe.at != Some(e.at) {
            t.view_changed += 1;
            found.push((index, e, Found::Leaves));
            continue;
        }
        match probe.kind {
            Kind::GpuFilled => t.gpu_filled += 1,
            Kind::HostOwn => t.host_own += 1,
            Kind::Title => {}
        }
        if probe.kind != Kind::Title {
            found.push((index, e, Found::Leaves));
            continue;
        }
        let mut next = e;
        next.last = Some(frame);
        if !probe.mapped {
            t.not_mapped += 1;
            found.push((index, e, Found::Stays { next, read: None }));
            continue;
        }
        let read = crate::texture::fingerprint_bytes(e.len);
        if t.bytes + read > bytes {
            t.over_bytes += 1;
            continue;
        }
        t.bytes += read;
        if first {
            t.looked_sampled += 1;
        } else {
            t.looked_round += 1;
        }
        let window = window_of(&e);
        let (print, blank) = (hooks.read)(&e, window);
        next.looks = e.looks.saturating_add(1);
        let same = match window {
            Window::Print => {
                if is_blank(e.print) {
                    blank
                } else {
                    print == e.print
                }
            }
            Window::Spot(s) => {
                t.spot_looks += 1;
                let p = (print >> 32) as u32 | 1;
                if e.spots[s] == 0 {
                    next.spots[s] = p;
                }
                e.spots[s] == 0 || e.spots[s] == p
            }
        };
        let spot = matches!(window, Window::Spot(_));
        let read = (!spot).then_some(same);
        if same {
            t.same += 1;
            found.push((index, e, Found::Stays { next, read }));
            continue;
        }
        let blank = blank && !spot;
        let sampled = (hooks.sampled)(index);
        t.differs += 1;
        t.differs_spot += u64::from(spot);
        t.differs_sampled += u64::from(sampled);
        t.differs_tabled += u64::from(tabled);
        t.differs_was_blank += u64::from(is_blank(e.print));
        t.differs_now_blank += u64::from(blank);
        if !tabled && !blank {
            t.differs_untold += 1;
            t.differs_untold_sampled += u64::from(sampled);
        }
        t.since[since_bucket(frame.saturating_sub(e.done))] += 1;
        let queued = act && (hooks.again)(index, &e, stale_print(e.print));
        if queued {
            t.queued_again += 1;
            t.queued_again_sampled += u64::from(sampled);
        }
        found.push((index, e, Found::Changed { queued, read }));
    }
    let mut ring = ring.lock().unwrap_or_else(|e| e.into_inner());
    for (index, e, what) in found {
        // Served again, or called done anew, while the ring was not held:
        // left as it is now.
        if ring.slots.get(&index) != Some(&e) {
            continue;
        }
        // One the rule's put-back got a copy for: its first look that read
        // the fingerprint's windows tells whether that copy holds what the
        // memory holds (a look at a fresh entry reads them).
        let read = match &what {
            Found::Stays { read, .. } | Found::Changed { read, .. } => *read,
            Found::Leaves => None,
        };
        if (read.is_some() || matches!(what, Found::Leaves)) && ring.verify.remove(&index).is_some() {
            match read {
                Some(true) => t.verified_same += 1,
                Some(false) => t.verified_differs += 1,
                None => t.verified_left += 1,
            }
        }
        match what {
            Found::Stays { next, .. } => {
                ring.slots.insert(index, next);
            }
            Found::Leaves => {
                ring.slots.remove(&index);
            }
            Found::Changed { queued, .. } => {
                ring.slots.remove(&index);
                note(if queued { &mut ring.requeued } else { &mut ring.stale }, index, frame);
                if queued {
                    if ring.put_back.contains(&index) {
                        t.queued_repeat += 1;
                    } else if ring.put_back.len() < CENSUS_MAX {
                        ring.put_back.insert(index);
                    }
                }
            }
        }
    }
    t
}

/// Counts of the census, for its part of the line ([`census_line`]).
pub(crate) static CENSUS_COUNTS: [AtomicU64; 20] = [const { AtomicU64::new(0) }; 20];
const C_ENTERED: usize = 0;
const C_FULL: usize = 1;
const C_SERVED: usize = 2;
const C_LOOKED: usize = 3;
const C_VIEW_CHANGED: usize = 4;
const C_SAME: usize = 5;
const C_DIFFERS: usize = 6;
const C_DIFFERS_SAMPLED: usize = 7;
const C_DIFFERS_WAS_BLANK: usize = 8;
const C_DIFFERS_NOW_BLANK: usize = 9;
/// [`C_DIFFERS`] by the frames since done ([`SINCE_DONE`]).
const C_SINCE: usize = 10;
const SINCE_DONE: [u64; 3] = [600, 1200, 2400];
const C_BYTES: usize = 14;
const C_MOST_LOOKS: usize = 15;
const C_QUEUED: usize = 16;
const C_DIFFERS_TABLED: usize = 17;
/// Of [`C_DIFFERS`], those no table read lately and whose memory is not
/// blank now (filled or changed since done, and nothing else brings the
/// copy up to date); and of them those the shaders read lately: the ones
/// a viewer sees stale.
const C_DIFFERS_UNTOLD: usize = 18;
const C_DIFFERS_UNTOLD_SAMPLED: usize = 19;

/// Counts of the ring's line ([`done_line`]), taken at each line.
pub(crate) static DONE_COUNTS: [AtomicU64; 40] = [const { AtomicU64::new(0) }; 40];
const D_ENTERED: usize = 0;
const D_FULL: usize = 1;
const D_SERVED: usize = 2;
const D_VISITED: usize = 3;
const D_LEFT: usize = 4;
const D_VIEW_CHANGED: usize = 5;
const D_GPU_FILLED: usize = 6;
const D_HOST_OWN: usize = 7;
const D_NOT_MAPPED: usize = 8;
const D_OVER_BYTES: usize = 9;
const D_LOOKED_SAMPLED: usize = 10;
const D_LOOKED_ROUND: usize = 11;
const D_BYTES: usize = 12;
const D_SPOT: usize = 13;
const D_SAME: usize = 14;
const D_DIFFERS: usize = 15;
const D_DIFFERS_SPOT: usize = 16;
const D_DIFFERS_SAMPLED: usize = 17;
/// [`D_DIFFERS`] by the frames since done ([`SINCE_DONE`]), 4 of them.
const D_SINCE: usize = 18;
const D_QUEUED: usize = 22;
const D_QUEUED_SAMPLED: usize = 23;
const D_UPLOADED: usize = 24;
const D_NOT_UPLOADED: usize = 25;
const D_MOST_LOOKS: usize = 26;
const D_MOST_BYTES: usize = 27;
/// Called done in another host heap than the ring's (not kept).
const D_OTHER_HEAP: usize = 28;
/// Of [`D_NOT_UPLOADED`], those whose upload was reached with no copy
/// recorded.
const D_NO_COPY: usize = 29;
/// Put back, and left to the tables by the pass.
const D_TABLED: usize = 30;
const D_QUEUED_REPEAT: usize = 31;
const D_VERIFIED_SAME: usize = 32;
const D_VERIFIED_DIFFERS: usize = 33;
const D_VERIFIED_LEFT: usize = 34;
/// Taken, and not read while a swap of theirs is under way.
const D_SWAPPING: usize = 35;

/// The bucket of a change found `since` frames after the slot was called
/// done: under 600, 1200, 2400, later.
pub(crate) fn since_bucket(since: u64) -> usize {
    SINCE_DONE.iter().position(|&at| since < at).unwrap_or(SINCE_DONE.len())
}

fn census_count(i: usize, n: u64) {
    CENSUS_COUNTS[i].fetch_add(n, Relaxed);
}

fn done_count(i: usize, n: u64) {
    DONE_COUNTS[i].fetch_add(n, Relaxed);
}

/// Slot `index` of host heap `heap` was called done in `frame` with
/// memory `at`, print `print`, uploaded in frame `uploaded`, as the
/// queue's write `write` (the ring, when kept: only the ring's heap's,
/// [`ring_heap`]).
pub(crate) fn census_done(heap: usize, index: u32, at: (u64, u64), print: u64, frame: u64, uploaded: u64, write: u64) {
    if !ring_on() {
        return;
    }
    if !ring_heap(heap, true) {
        done_count(D_OTHER_HEAP, 1);
        return;
    }
    let (kept, unuploaded) =
        RING.lock().unwrap_or_else(|e| e.into_inner()).done(index, Entry { write, ..Entry::new(at, print, frame, uploaded) });
    census_count(if kept { C_ENTERED } else { C_FULL }, 1);
    done_count(if kept { D_ENTERED } else { D_FULL }, 1);
    if unuploaded {
        done_count(D_NOT_UPLOADED, 1);
    }
}

/// Slot `index` of host heap `heap` is served by the pass (the ring, when
/// kept).
pub(crate) fn census_served(heap: usize, index: u32) {
    if !ring_on() || !ring_heap(heap, false) {
        return;
    }
    if RING.lock().unwrap_or_else(|e| e.into_inner()).served(index) {
        census_count(C_SERVED, 1);
        done_count(D_SERVED, 1);
    }
}

/// Slot `index` of host heap `heap` reached the pass's upload from title
/// memory in `frame`, `copied` when the upload recorded a copy (a staging
/// buffer was made for it: `crate::texture::staged`; none when the upload
/// found the texture host-written, already used on the list, or every
/// subresource GPU-filled). The ring, when kept ([`Ring::uploaded`]).
pub(crate) fn uploaded(heap: usize, index: u32, copied: bool, frame: u64) {
    if !ring_on() || !ring_heap(heap, false) {
        return;
    }
    match RING.lock().unwrap_or_else(|e| e.into_inner()).uploaded(index, copied, frame) {
        Upload::Other => {}
        Upload::Again => done_count(D_UPLOADED, 1),
        Upload::NoCopy => {
            done_count(D_NOT_UPLOADED, 1);
            done_count(D_NO_COPY, 1);
        }
    }
}

/// Slot `index` of host heap `heap` was left to the tables by the pass
/// (the ring, when kept: [`Ring::tabled`]).
pub(crate) fn tabled(heap: usize, index: u32) {
    if ring_on() && ring_heap(heap, false) && RING.lock().unwrap_or_else(|e| e.into_inner()).tabled(index) {
        done_count(D_TABLED, 1);
    }
}

/// The ring's looks of `frame` (once a frame; [`turn`] with the switches'
/// caps, [`ring_caps`]), counted: the bytes read, which the pass counts as
/// its own.
pub(crate) fn census_turn(frame: u64, hooks: Hooks) -> u64 {
    static FRAME: AtomicU64 = AtomicU64::new(u64::MAX);
    let (looks, bytes) = ring_caps();
    if looks == 0 || FRAME.swap(frame, Relaxed) == frame {
        return 0;
    }
    let t = turn(&RING, frame, done_looks(), looks, bytes, hooks);
    if frame.is_multiple_of(64) {
        let (requeued, verify) = RING.lock().unwrap_or_else(|e| e.into_inner()).forget_requeued(frame);
        done_count(D_NOT_UPLOADED, requeued);
        done_count(D_VERIFIED_LEFT, verify);
    }
    let census = [
        (C_LOOKED, t.visited - t.left_to_pass - t.swapping),
        (C_QUEUED, t.left_to_pass),
        (C_VIEW_CHANGED, t.view_changed),
        (C_SAME, t.same),
        (C_DIFFERS, t.differs),
        (C_DIFFERS_SAMPLED, t.differs_sampled),
        (C_DIFFERS_TABLED, t.differs_tabled),
        (C_DIFFERS_WAS_BLANK, t.differs_was_blank),
        (C_DIFFERS_NOW_BLANK, t.differs_now_blank),
        (C_DIFFERS_UNTOLD, t.differs_untold),
        (C_DIFFERS_UNTOLD_SAMPLED, t.differs_untold_sampled),
        (C_BYTES, t.bytes),
    ];
    for (i, n) in census {
        census_count(i, n);
    }
    CENSUS_COUNTS[C_MOST_LOOKS].fetch_max(t.visited, Relaxed);
    let done = [
        (D_VISITED, t.visited),
        (D_LEFT, t.left_to_pass),
        (D_SWAPPING, t.swapping),
        (D_VIEW_CHANGED, t.view_changed),
        (D_GPU_FILLED, t.gpu_filled),
        (D_HOST_OWN, t.host_own),
        (D_NOT_MAPPED, t.not_mapped),
        (D_OVER_BYTES, t.over_bytes),
        (D_LOOKED_SAMPLED, t.looked_sampled),
        (D_LOOKED_ROUND, t.looked_round),
        (D_BYTES, t.bytes),
        (D_SPOT, t.spot_looks),
        (D_SAME, t.same),
        (D_DIFFERS, t.differs),
        (D_DIFFERS_SPOT, t.differs_spot),
        (D_DIFFERS_SAMPLED, t.differs_sampled),
        (D_QUEUED, t.queued_again),
        (D_QUEUED_SAMPLED, t.queued_again_sampled),
        (D_QUEUED_REPEAT, t.queued_repeat),
        (D_VERIFIED_SAME, t.verified_same),
        (D_VERIFIED_DIFFERS, t.verified_differs),
        (D_VERIFIED_LEFT, t.verified_left),
    ];
    for (i, n) in done {
        done_count(i, n);
    }
    for (b, n) in t.since.iter().enumerate() {
        census_count(C_SINCE + b, *n);
        done_count(D_SINCE + b, *n);
    }
    DONE_COUNTS[D_MOST_LOOKS].fetch_max(t.looked_sampled + t.looked_round, Relaxed);
    DONE_COUNTS[D_MOST_BYTES].fetch_max(t.bytes, Relaxed);
    t.bytes
}

/// The census's part of the line, when on.
fn census_line() -> Option<String> {
    if !census_on() {
        return None;
    }
    let c: Vec<u64> = CENSUS_COUNTS.iter().map(|c| c.swap(0, Relaxed)).collect();
    let kept = RING.lock().unwrap_or_else(|e| e.into_inner()).len();
    Some(format!(
        "slots called done read again (VICTORY_TEXTURE_STALE_CENSUS): kept {kept}, entered {}, not kept (full) {}, served \
         again {}, queued again (left to the pass) {}, looked {} ({} bytes, most {} a frame), view changed {}, same {}, \
         differs {} (sampled lately {}, read through a table lately {}, blank when done {}, blank now {}; frames since \
         done <600 {}, <1200 {}, <2400 {}, later {}; no table lately and not blank now {}, of them sampled lately {})",
        c[C_ENTERED],
        c[C_FULL],
        c[C_SERVED],
        c[C_QUEUED],
        c[C_LOOKED],
        c[C_BYTES],
        c[C_MOST_LOOKS],
        c[C_VIEW_CHANGED],
        c[C_SAME],
        c[C_DIFFERS],
        c[C_DIFFERS_SAMPLED],
        c[C_DIFFERS_TABLED],
        c[C_DIFFERS_WAS_BLANK],
        c[C_DIFFERS_NOW_BLANK],
        c[C_SINCE],
        c[C_SINCE + 1],
        c[C_SINCE + 2],
        c[C_SINCE + 3],
        c[C_DIFFERS_UNTOLD],
        c[C_DIFFERS_UNTOLD_SAMPLED],
    ))
}

/// The ring's line every five seconds, while it is kept (with the rule or
/// the census): `sampled` as in [`Hooks`].
pub(crate) fn done_line(sampled: &dyn Fn(u32) -> bool) -> Option<String> {
    if !ring_on() {
        return None;
    }
    let c: Vec<u64> = DONE_COUNTS.iter().map(|c| c.swap(0, Relaxed)).collect();
    let (kept, g) = {
        let ring = RING.lock().unwrap_or_else(|e| e.into_inner());
        (ring.len(), ring.gauges(sampled))
    };
    let (looks, bytes) = ring_caps();
    Some(format!(
        "textures picked by index called done, looked at again (VICTORY_TEXTURE_DONE_LOOKS={}) per 5 s: ring {kept} \
         (sampled lately now {}; entered {}, not kept (full) {}, not kept (another heap) {}, served again {}); visited {} \
         (left to the pass {}, view changed {}, skipped as GPU-filled {}, as host-own {}, not mapped {}, over the bytes \
         {}); looked {} (sampled lately first {}, round robin {}; {} bytes; in window sets {}), same {}; differs {} (in \
         window sets {}, sampled lately {}; frames from done to the find <600 {}, <1200 {}, <2400 {}, later {}); queued \
         again {} (sampled lately {}, put back before {}), uploaded again with a copy {}, queued again and not uploaded \
         {} (upload reached with no copy {}), left to the tables {}; at the next look after the upload again: same {}, \
         differs again {}, not looked at {}; waiting for the upload now {}; stale now {} (sampled lately {}); most in a \
         frame {} looks, {} bytes (cap {looks}, {bytes}); not read while a swap of theirs is under way \
         (VICTORY_TEXTURE_SWAP) {}",
        u8::from(done_looks()),
        g.ring_sampled,
        c[D_ENTERED],
        c[D_FULL],
        c[D_OTHER_HEAP],
        c[D_SERVED],
        c[D_VISITED],
        c[D_LEFT],
        c[D_VIEW_CHANGED],
        c[D_GPU_FILLED],
        c[D_HOST_OWN],
        c[D_NOT_MAPPED],
        c[D_OVER_BYTES],
        c[D_LOOKED_SAMPLED] + c[D_LOOKED_ROUND],
        c[D_LOOKED_SAMPLED],
        c[D_LOOKED_ROUND],
        c[D_BYTES],
        c[D_SPOT],
        c[D_SAME],
        c[D_DIFFERS],
        c[D_DIFFERS_SPOT],
        c[D_DIFFERS_SAMPLED],
        c[D_SINCE],
        c[D_SINCE + 1],
        c[D_SINCE + 2],
        c[D_SINCE + 3],
        c[D_QUEUED],
        c[D_QUEUED_SAMPLED],
        c[D_QUEUED_REPEAT],
        c[D_UPLOADED],
        c[D_NOT_UPLOADED],
        c[D_NO_COPY],
        c[D_TABLED],
        c[D_VERIFIED_SAME],
        c[D_VERIFIED_DIFFERS],
        c[D_VERIFIED_LEFT],
        g.waiting,
        g.stale,
        g.stale_sampled,
        c[D_MOST_LOOKS],
        c[D_MOST_BYTES],
        c[D_SWAPPING],
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The schedule the pass has.
    const SCHEDULE: [u64; 5] = crate::draw::RECHECK_FRAMES;
    /// What the fingerprint of zeros is, and of the filled source.
    const ZERO: u64 = 0x77;
    const FILLED: u64 = 0x99;

    /// What one slot went through in [`run`].
    #[derive(Debug, Default)]
    struct Ran {
        /// The frame a look found it filled (counted as found filled, or
        /// changed without the blank print).
        found: Option<u64>,
        /// Finds counted as found filled, and of them by the rule's own looks.
        counted: u32,
        counted_past: u32,
        /// Frames of its looks, and whether each was noted as served.
        looks: Vec<(u64, bool)>,
        /// Frames it was put off in.
        put_off: Vec<u64>,
        /// Called done.
        done: bool,
    }

    /// One slot through the pass's decisions as `crate::draw` takes them
    /// ([`put_off_before`], [`decide`], [`upload_print`]): uploaded whole
    /// in frame 0 from a source that reads blank until frame `filled`, then
    /// filled; `upload_waits`: frames the upload after a find waits (a write
    /// under way: due the next frame, its print kept); `take`: the frame's
    /// caps. The pass runs once a frame, the slot served when due.
    fn run(
        rule: bool,
        watching: bool,
        filled: u64,
        frames: u64,
        upload_waits: u32,
        take: &mut dyn FnMut(u64, u64) -> bool,
    ) -> Ran {
        let mut ran = Ran::default();
        let blank_at_upload = watching && filled > 0;
        let mut print = upload_print(if filled > 0 { ZERO } else { FILLED }, blank_at_upload);
        let (mut due, mut looks, mut waits) = (SCHEDULE[0], 0u8, upload_waits);
        let len = 1 << 20;
        for frame in 0..frames {
            if due > frame {
                continue;
            }
            if let Some(later) = put_off_before(rule, &SCHEDULE, print, looks, len, frame, 5, &mut |b| take(frame, b)) {
                ran.put_off.push(frame);
                due = later;
                continue;
            }
            let now = if frame >= filled { (FILLED, false) } else { (ZERO, watching) };
            match decide(rule, watching, &SCHEDULE, print, looks, frame, now, 256) {
                Step::Again { due: next, looks: l, served, .. } => {
                    ran.looks.push((frame, served));
                    (due, looks) = (next, l);
                }
                Step::Done { .. } => {
                    ran.done = true;
                    return ran;
                }
                Step::Changed { found } => {
                    ran.found.get_or_insert(frame);
                    if let Some((p, past)) = found {
                        ran.counted += 1;
                        ran.counted_past += u32::from(past);
                        print = p;
                    }
                    if waits > 0 {
                        waits -= 1;
                        due = frame + 1;
                        continue;
                    }
                    // Uploaded whole again from the filled source.
                    return ran;
                }
            }
        }
        ran
    }

    fn free(_: u64, _: u64) -> bool {
        true
    }

    /// A blank source filled at any frame is found by the rule at the very
    /// frame the schedule finds it, while the schedule's looks can; filled
    /// after them (the case of the black faces and walls), the schedule
    /// calls the slot done and never sees it, and the rule finds it within
    /// 64 frames, by a look of its own.
    #[test]
    fn the_rule_finds_no_later_than_the_schedule() {
        let end: u64 = SCHEDULE.iter().sum();
        assert_eq!(end, OLD_END);
        for filled in 1..3000 {
            let old = run(false, false, filled, 10_000, 0, &mut free);
            let census = run(false, true, filled, 10_000, 0, &mut free);
            let rule = run(true, true, filled, 10_000, 0, &mut free);
            // The census alone: the schedule's decisions.
            assert_eq!((old.found, old.done, &old.looks), (census.found, census.done, &census.looks), "filled {filled}");
            if filled <= end {
                assert_eq!(rule.found, old.found, "filled {filled}");
                assert_eq!(rule.counted_past, 0);
            } else {
                assert!(old.done && old.found.is_none(), "filled {filled}");
                let found = rule.found.expect("found");
                assert!((filled..filled + 64).contains(&found), "filled {filled} found {found}");
                assert_eq!((rule.counted, rule.counted_past), (1, 1));
            }
            assert!(!rule.done);
        }
    }

    /// The schedule's looks of a blank slot are noted as served, as every
    /// slot's are; the rule's own are not, nor its put-offs, so its copy
    /// can be let go for room when idle as one called done can.
    #[test]
    fn a_blank_slot_past_the_schedule_is_not_served() {
        let ran = run(true, true, 5000, 3000, 0, &mut free);
        let frames: Vec<u64> = ran.looks.iter().map(|&(f, _)| f).collect();
        assert_eq!(&frames[..4], &[4, 16, 56, 176]);
        assert_eq!(frames[4], OLD_END);
        assert!(ran.looks[..4].iter().all(|&(_, served)| served));
        assert!(ran.looks[4..].iter().all(|&(_, served)| !served));
        // Past the schedule, every 64 frames.
        assert!(frames[4..].windows(2).all(|w| w[1] - w[0] == 64), "{frames:?}");
    }

    /// With the frame's caps spent, the schedule's looks of a blank slot
    /// still come at their frames; only the rule's own are put off, by 8
    /// to 15 frames, and each one put off is looked at once room is there.
    #[test]
    fn the_cap_puts_off_only_the_rules_own_looks() {
        let ran = run(true, true, 5000, 2000, 0, &mut |_, _| false);
        let frames: Vec<u64> = ran.looks.iter().map(|&(f, _)| f).collect();
        assert_eq!(frames, [4, 16, 56, 176, OLD_END]);
        assert_eq!(ran.put_off.first(), Some(&(OLD_END + 64)));
        assert!(ran.put_off.windows(2).all(|w| (8..16).contains(&(w[1] - w[0]))));
        // A frame in three refused: the looks go on, later.
        let ran = run(true, true, 5000, 3000, 0, &mut |frame, _| frame % 3 != 0);
        assert!(ran.looks.len() > 10 && !ran.put_off.is_empty());
        assert!(ran.looks[..4].iter().all(|&(_, served)| served));
    }

    /// A slot found filled whose upload waits keeps a blank print that is
    /// not found filled again: counted once, under the age of its find,
    /// and its later looks take nothing of the caps.
    #[test]
    fn found_filled_is_counted_once_while_the_upload_waits() {
        let mut takes = 0u32;
        let ran = run(true, true, 1000, 3000, 5, &mut |_, _| {
            takes += 1;
            true
        });
        assert_eq!((ran.counted, ran.counted_past), (1, 1));
        let found = ran.found.unwrap();
        // The looks past the schedule up to the find, and no more.
        assert_eq!(u64::from(takes), (found - OLD_END) / 64);
        // Found within the schedule: counted once, not past it.
        let ran = run(true, true, 30, 3000, 5, &mut free);
        assert_eq!((ran.counted, ran.counted_past, ran.found), (1, 0, Some(56)));
        assert_eq!(decide(true, true, &SCHEDULE, FOUND, 9, 2000, (FILLED, false), 256), Step::Changed { found: None });
        assert_eq!(decide(true, true, &SCHEDULE, BLANK, 9, 2000, (FILLED, false), 256), Step::Changed {
            found: Some((FOUND, true))
        });
        // Blank again before its upload: still a blank print.
        assert!(matches!(decide(true, true, &SCHEDULE, FOUND, 9, 2000, (ZERO, true), 256), Step::Again { .. }));
    }

    /// Without the rule a blank print gives the decisions the fingerprint
    /// of zeros gave: the census alone changes nothing the pass does.
    #[test]
    fn a_blank_print_without_the_rule_keeps_the_old_decisions() {
        for looks in 0..5u8 {
            for (now, blank) in [(ZERO, true), (FILLED, false)] {
                let old = decide(false, false, &SCHEDULE, ZERO, looks, 100, (now, false), 128);
                for print in [BLANK, FOUND] {
                    let new = decide(false, true, &SCHEDULE, print, looks, 100, (now, blank), 128);
                    match (old, new) {
                        (Step::Done { blank: false }, Step::Done { blank: true }) => {}
                        (Step::Changed { .. }, Step::Changed { .. }) => {}
                        (Step::Again { due, looks, served, .. }, Step::Again { due: d, looks: l, served: s, .. }) => {
                            assert_eq!((due, looks, served), (d, l, s), "looks {looks}");
                        }
                        (a, b) => panic!("looks {looks}: {a:?} against {b:?}"),
                    }
                }
            }
            assert_eq!(put_off_before(false, &SCHEDULE, BLANK, looks + 5, 1, 1, 1, &mut |_| false), None);
        }
    }

    /// A slot that is not blank keeps the schedule with the rule on.
    #[test]
    fn a_filled_source_keeps_the_old_schedule() {
        let p = 0x55;
        assert_eq!(after_look(true, &SCHEDULE, p, 0, 10, (p, false), 128), Look::Again { due: 22, looks: 1 });
        assert_eq!(after_look(true, &SCHEDULE, p, 4, 10, (p, false), 128), Look::Done { blank: false });
        assert_eq!(after_look(true, &SCHEDULE, p, 4, 10, (0x57, false), 128), Look::Changed);
        // A print that reads blank now differs from a filled one.
        assert_eq!(after_look(true, &SCHEDULE, p, 1, 10, (ZERO, true), 128), Look::Changed);
        assert!(!capped(true, &SCHEDULE, p, 9));
        assert_eq!(upload_print(p, false), p);
        assert_eq!(upload_print(p, true), BLANK);
    }

    /// The waits past the schedule: 64 frames, never over the pass's
    /// longest wait nor under 8; the looks count saturates.
    #[test]
    fn the_waits_past_the_schedule() {
        assert_eq!([256, 64, 16, 0].map(wait), [64, 64, 16, 8]);
        assert_eq!(after_look(true, &SCHEDULE, BLANK, 4, 1000, (ZERO, true), 256), Look::Again { due: 1064, looks: 5 });
        assert_eq!(after_look(true, &SCHEDULE, BLANK, 255, 1000, (ZERO, true), 256), Look::Again {
            due: 1064,
            looks: 255
        });
        assert_eq!(after_look(true, &SCHEDULE, BLANK, 3, 1000, (ZERO, true), 256), Look::Again { due: 1400, looks: 4 });
        assert!((0..5).all(|l| !capped(true, &SCHEDULE, BLANK, l)));
        assert_eq!(put_off_before(true, &SCHEDULE, FOUND, 9, 1, 1, 1, &mut |_| false), None);
        assert_eq!(put_off_before(true, &SCHEDULE, BLANK, 9, 1, 1, 1, &mut |_| false), Some(1 + 8 + 1));
        assert!(capped(true, &SCHEDULE, BLANK, 5) && capped(true, &SCHEDULE, FOUND, 200));
        assert!(!capped(false, &SCHEDULE, BLANK, 5));
        assert!((0..64).all(|i| (8..16).contains(&(put_off(100, i) - 100))));
    }

    /// The caps of a frame hold, by looks and by bytes, and a new frame
    /// starts afresh.
    #[test]
    fn the_caps_hold_each_frame() {
        let mut b = Budget::new();
        let big = 48 << 10;
        assert_eq!((0..100).filter(|_| b.take(7, big)).count() as u64, LOOKS_MAX.min(BYTES_MAX / big));
        assert!(b.spent().1 <= BYTES_MAX);
        assert!(b.take(8, big));
        assert_eq!(b.spent(), (1, big));
        let mut b = Budget::new();
        assert!(b.take(1, BYTES_MAX));
        assert!(!b.take(1, 1));
        let mut b = Budget::new();
        assert_eq!((0..1000).filter(|_| b.take(3, 1)).count() as u64, LOOKS_MAX);
    }

    #[test]
    fn found_filled_and_since_done_buckets() {
        assert_eq!([0, 15, 16, 63, 64, 255, 256, 575, 576, 2047, 2048, 1 << 40].map(filled_bucket), [
            0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5
        ]);
        assert_eq!([0, 599, 600, 1199, 1200, 2399, 2400, 99_999].map(since_bucket), [0, 0, 1, 1, 2, 2, 3, 3]);
    }

    /// The ring keeps slots until served, looks at them in turns, and
    /// keeps no more than its room.
    #[test]
    fn the_ring_takes_turns_and_forgets_served_slots() {
        let e = |done| Entry::new((0x1000, 4096), 3, done, 0);
        let mut c = Ring::new();
        for i in [5u32, 1, 9, 3] {
            assert_eq!(c.done(i, e(u64::from(i))), (true, false));
        }
        let take = |c: &mut Ring, n| c.pick(0, n, 0, &|_| false).into_iter().map(|(i, ..)| i).collect::<Vec<_>>();
        assert_eq!(take(&mut c, 2), [1, 3]);
        assert_eq!(take(&mut c, 2), [5, 9]);
        assert_eq!(take(&mut c, 3), [1, 3, 5]);
        // Fewer than asked: each once.
        assert_eq!(take(&mut c, 10), [9, 1, 3, 5]);
        assert!(c.served(3));
        assert!(!c.served(3));
        assert_eq!(c.len(), 3);
        let mut all = take(&mut c, 10);
        all.sort_unstable();
        assert_eq!(all, [1, 5, 9]);
        // Full: a new slot is not kept, one kept already is noted again.
        let mut c = Ring::new();
        for i in 0..CENSUS_MAX as u32 {
            assert!(c.done(i, e(0)).0);
        }
        assert!(!c.done(CENSUS_MAX as u32, e(0)).0);
        assert!(c.done(7, e(9)).0);
        assert_eq!(c.len(), CENSUS_MAX);
    }

    /// Slots read lately come first, three in four of the looks at most,
    /// each no sooner than [`SAMPLED_EVERY`] frames after its last look;
    /// the rest go in turns.
    #[test]
    fn slots_read_lately_come_first_and_leave_room_for_the_rest() {
        let mut c = Ring::new();
        for i in 0..100u32 {
            c.done(i, Entry::new((0x1000, 4096), 3, 0, 0));
        }
        let all = |_: u32| true;
        let picks = c.pick(10, 16, 12, &all);
        assert_eq!(picks.iter().filter(|p| p.2).count(), 12);
        assert_eq!(picks.iter().filter(|p| !p.2).count(), 4);
        let mut ids: Vec<u32> = picks.iter().map(|p| p.0).collect();
        ids.sort_unstable();
        ids.dedup();
        assert_eq!(ids.len(), 16);
        // Only slot 50 read lately, looked at in frame 10.
        let mut c = Ring::new();
        for i in 0..100u32 {
            c.done(i, Entry::new((0x1000, 4096), 3, 0, 0));
        }
        let only = |i: u32| i == 50;
        let mut e = c.slots[&50];
        e.last = Some(10);
        c.slots.insert(50, e);
        assert!(!c.pick(10 + SAMPLED_EVERY - 1, 16, 12, &only).iter().any(|p| p.2));
        let picks = c.pick(10 + SAMPLED_EVERY, 16, 12, &only);
        assert_eq!(picks.iter().filter(|p| p.2).map(|p| p.0).collect::<Vec<_>>(), [50]);
        assert_eq!(picks.len(), 16);
    }

    /// A slot of the simulated title ([`World`]).
    #[derive(Clone)]
    struct Slot {
        at: u64,
        kind: Kind,
        mapped: bool,
        /// The fingerprint of its memory now, and the print of each window set.
        print: u64,
        spots: [u64; SPOTS],
        sampled: bool,
        queued: bool,
        /// A swap of it is under way (`VICTORY_TEXTURE_SWAP`).
        swapping: bool,
    }

    /// Title slots, what the hooks were asked, and the rule's put-backs.
    #[derive(Default)]
    struct World {
        slots: std::cell::RefCell<std::collections::HashMap<u32, Slot>>,
        reads: std::cell::RefCell<Vec<(u32, Window)>>,
        again: std::cell::RefCell<Vec<(u32, u64, u64)>>,
    }

    const BIG: u64 = 700_416;

    impl World {
        /// `n` slots of `len` bytes, all called done in frame 0 into `ring`
        /// with the print they have.
        fn new(ring: &Mutex<Ring>, n: u32, len: u64) -> World {
            let w = World::default();
            for i in 0..n {
                let at = 0x1000_0000 + u64::from(i) * 0x10_0000;
                let slot = Slot {
                    at,
                    kind: Kind::Title,
                    mapped: true,
                    print: 0x1001 + 2 * u64::from(i),
                    spots: std::array::from_fn(|s| 0x7_0001 + 2 * s as u64),
                    sampled: false,
                    queued: false,
                    swapping: false,
                };
                ring.lock().unwrap().done(i, Entry::new((at, len), slot.print, 0, 0));
                w.slots.borrow_mut().insert(i, slot);
            }
            w
        }

        fn slot(&self, i: u32) -> std::cell::RefMut<'_, Slot> {
            std::cell::RefMut::map(self.slots.borrow_mut(), |s| s.get_mut(&i).unwrap())
        }

        /// One frame's turn with the rule's caps (`act`: the rule on). The
        /// pass serves what was put back the same frame (out of the queue
        /// again, uploaded; called done anew later is not modelled).
        fn frame(&self, ring: &Mutex<Ring>, frame: u64, act: bool) -> Turn {
            self.frame_with(ring, frame, act, DONE_LOOKS_MAX, DONE_BYTES_MAX)
        }

        fn frame_with(&self, ring: &Mutex<Ring>, frame: u64, act: bool, looks: u64, bytes: u64) -> Turn {
            let queued = |i: u32| (self.slots.borrow().get(&i).is_some_and(|s| s.queued), false);
            let probe = |i: u32, _: &Entry| {
                let slots = self.slots.borrow();
                match slots.get(&i) {
                    Some(s) => Probe { at: Some(s.at), kind: s.kind, mapped: s.mapped },
                    None => Probe { at: None, kind: Kind::Title, mapped: false },
                }
            };
            let sampled = |i: u32| self.slots.borrow().get(&i).is_some_and(|s| s.sampled);
            let swapping = |i: u32| self.slots.borrow().get(&i).is_some_and(|s| s.swapping);
            let mut read = |e: &Entry, w: Window| {
                let i = ((e.at - 0x1000_0000) / 0x10_0000) as u32;
                self.reads.borrow_mut().push((i, w));
                let s = self.slots.borrow()[&i].clone();
                assert!(s.mapped && s.kind == Kind::Title, "slot {i} read");
                match w {
                    Window::Print => (s.print, false),
                    Window::Spot(n) => (s.spots[n] << 32, false),
                }
            };
            let mut again = |i: u32, _: &Entry, print: u64| {
                self.again.borrow_mut().push((i, frame, print));
                true
            };
            let t = turn(ring, frame, act, looks, bytes, Hooks {
                queued: &queued,
                probe: &probe,
                sampled: &sampled,
                read: &mut read,
                again: &mut again,
                swapping: &swapping,
            });
            let put: Vec<u32> = self.again.borrow().iter().filter(|a| a.1 == frame).map(|a| a.0).collect();
            for i in put {
                let mut c = ring.lock().unwrap();
                c.served(i);
                assert_eq!(c.uploaded(i, true, frame), Upload::Again);
            }
            t
        }

        fn found(&self, i: u32) -> Option<u64> {
            self.again.borrow().iter().find(|a| a.0 == i).map(|a| a.1)
        }
    }

    /// A done slot whose source changes is found within a bounded number
    /// of frames: read lately, within two of its looks
    /// ([`SAMPLED_EVERY`] apart, the fingerprint's windows every second
    /// one) and the scan over the ring; not read lately, within two turns
    /// of the whole ring. Its put-back print is one the memory has not.
    #[test]
    fn a_changed_done_slot_is_found_within_bounds() {
        let ring = Mutex::new(Ring::new());
        let n = 10_000u32;
        let w = World::new(&ring, n, BIG);
        w.slot(7777).sampled = true;
        for frame in 0..3000u64 {
            if frame == 100 {
                w.slot(7777).print = 0x5555;
                w.slot(3).print = 0x6667;
            }
            w.frame(&ring, frame, true);
        }
        let scan = u64::from(n).div_ceil(SCAN_MAX as u64);
        let found = w.found(7777).expect("found");
        assert!((100..=100 + 2 * SAMPLED_EVERY + scan + 1).contains(&found), "found at {found}");
        let found = w.found(3).expect("found");
        let round = u64::from(n).div_ceil(DONE_LOOKS_MAX - 1);
        assert!((100..=100 + 2 * round + 1).contains(&found), "found at {found}");
        // Put back with a print the memory does not have, once each.
        let again = w.again.borrow();
        assert_eq!(again.len(), 2);
        assert!(again.iter().all(|&(i, _, p)| p != w.slots.borrow()[&i].print && !is_blank(p) && p != 0));
        assert_eq!(ring.lock().unwrap().len(), n as usize - 2);
    }

    /// A change outside the fingerprint's windows, made after the window
    /// set's first read, is found too: read lately, within two rounds of
    /// the sets.
    #[test]
    fn a_change_outside_the_print_is_found_by_the_window_sets() {
        let ring = Mutex::new(Ring::new());
        let w = World::new(&ring, 50, BIG);
        w.slot(9).sampled = true;
        let mut turns = Turn::default();
        for frame in 0..2000u64 {
            if frame == 500 {
                w.slot(9).spots[3] = 0x9_9991;
            }
            let t = w.frame(&ring, frame, true);
            turns.differs_spot += t.differs_spot;
        }
        let found = w.found(9).expect("found");
        assert!((500..=500 + 2 * SPOTS as u64 * SAMPLED_EVERY + 2 * SAMPLED_EVERY).contains(&found), "{found}");
        assert_eq!(turns.differs_spot, 1);
        assert_eq!(w.again.borrow().len(), 1);
        // A slot of 48 KiB or less is read whole every look.
        let small = Entry::new((0, 48 << 10), 3, 0, 0);
        assert!((0..9).all(|l| window_of(&Entry { looks: l, ..small }) == Window::Print));
        let big = Entry::new((0, BIG), 3, 0, 0);
        let windows: Vec<Window> = (0..6).map(|l| window_of(&Entry { looks: l, ..big })).collect();
        assert_eq!(windows, [
            Window::Print,
            Window::Spot(0),
            Window::Print,
            Window::Spot(1),
            Window::Print,
            Window::Spot(2)
        ]);
    }

    /// A texture a copy on the GPU wrote, or the host's own, is never read
    /// nor put back, whatever its title memory holds now: it leaves the
    /// ring.
    #[test]
    fn a_gpu_filled_or_host_own_slot_is_never_put_back() {
        for act in [true, false] {
            let ring = Mutex::new(Ring::new());
            let w = World::new(&ring, 20, BIG);
            for (i, kind) in [(4u32, Kind::GpuFilled), (5, Kind::HostOwn)] {
                let mut s = w.slot(i);
                (s.kind, s.print, s.sampled) = (kind, 0x4441, true);
            }
            let mut t = Turn::default();
            for frame in 0..500 {
                let n = w.frame(&ring, frame, act);
                (t.gpu_filled, t.host_own) = (t.gpu_filled + n.gpu_filled, t.host_own + n.host_own);
            }
            assert_eq!((t.gpu_filled, t.host_own), (1, 1));
            assert!(w.again.borrow().is_empty());
            assert!(!w.reads.borrow().iter().any(|&(i, _)| i == 4 || i == 5));
            let c = ring.lock().unwrap();
            assert!(!c.slots.contains_key(&4) && !c.slots.contains_key(&5) && c.len() == 18);
            assert!(c.stale.is_empty() && c.requeued.is_empty());
        }
    }

    /// The caps hold with 10,000 slots called done, all read lately, all
    /// changed, or none: never more looks nor bytes a frame, and the
    /// round-robin share is never starved by the slots read lately.
    #[test]
    fn the_caps_hold_with_ten_thousand_done_slots() {
        for (changed, sampled) in [(false, true), (true, true), (false, false), (true, false)] {
            let ring = Mutex::new(Ring::new());
            let w = World::new(&ring, 10_000, BIG);
            for i in 0..10_000 {
                let mut s = w.slot(i);
                s.sampled = sampled;
                if changed {
                    s.print ^= 0x10;
                }
            }
            for frame in 0..300 {
                let before = w.reads.borrow().len();
                let t = w.frame(&ring, frame, true);
                assert!(t.visited <= DONE_LOOKS_MAX);
                assert!(t.looked_sampled + t.looked_round <= DONE_LOOKS_MAX);
                assert!(t.bytes <= DONE_BYTES_MAX, "{} bytes", t.bytes);
                assert!(t.looked_sampled <= DONE_LOOKS_MAX * 3 / 4);
                assert_eq!(t.visited, DONE_LOOKS_MAX);
                assert!(t.looked_round >= DONE_LOOKS_MAX / 4);
                assert!((w.reads.borrow().len() - before) as u64 <= DONE_LOOKS_MAX);
                assert!(t.queued_again <= DONE_LOOKS_MAX);
            }
        }
        // The census's own caps: as many looks as it asks, 48 KiB each.
        let ring = Mutex::new(Ring::new());
        let w = World::new(&ring, 10_000, BIG);
        let t = w.frame_with(&ring, 1, false, 64, 64 * (48 << 10));
        assert_eq!((t.visited, t.bytes), (64, 64 * (48 << 10)));
        // Over the bytes: not read, kept.
        let t = w.frame_with(&ring, 2, false, 16, 100 << 10);
        assert_eq!((t.looked_round, t.over_bytes), (2, 14));
        assert_eq!(ring.lock().unwrap().len(), 10_000);
    }

    /// A slot released between its entry in the ring and the look, or
    /// whose view shows other memory now, is never read and leaves; one
    /// whose memory is not all mapped is not read and stays, read once it
    /// is mapped again.
    #[test]
    fn a_released_or_unmapped_slot_is_not_read() {
        let ring = Mutex::new(Ring::new());
        let w = World::new(&ring, 3, BIG);
        w.slots.borrow_mut().remove(&0);
        w.slot(1).at += 0x1000;
        w.slot(2).mapped = false;
        let t = w.frame(&ring, 1, true);
        assert_eq!((t.view_changed, t.not_mapped, t.looked_round), (2, 1, 0));
        assert!(w.reads.borrow().is_empty());
        assert_eq!(ring.lock().unwrap().slots.keys().copied().collect::<Vec<_>>(), [2]);
        w.slot(2).mapped = true;
        let t = w.frame(&ring, 2, true);
        assert_eq!((t.looked_round, t.same), (1, 1));
        assert_eq!(*w.reads.borrow(), [(2, Window::Print)]);
    }

    /// Without the rule (the census alone) nothing is put back: a slot
    /// found changed leaves the ring and is stale until the pass serves it.
    /// One the queue holds again is left to the pass.
    #[test]
    fn without_the_rule_nothing_is_put_back() {
        let ring = Mutex::new(Ring::new());
        let w = World::new(&ring, 4, BIG);
        w.slot(1).print = 0x3331;
        w.slot(2).queued = true;
        let t = w.frame(&ring, 1, false);
        assert_eq!((t.differs, t.queued_again, t.left_to_pass, t.same), (1, 0, 1, 2));
        assert!(w.again.borrow().is_empty());
        let g = |c: &Ring, s: &dyn Fn(u32) -> bool| {
            let g = c.gauges(s);
            (g.stale, g.stale_sampled, g.waiting)
        };
        assert_eq!(g(&ring.lock().unwrap(), &|i| i == 1), (1, 1, 0));
        assert_eq!(ring.lock().unwrap().len(), 3);
        // Served by the pass (made due by something else): stale until a
        // copy is recorded, or it is called done or left to the tables.
        ring.lock().unwrap().served(1);
        assert_eq!(g(&ring.lock().unwrap(), &|_| true), (1, 1, 0));
        assert_eq!(ring.lock().unwrap().uploaded(1, false, 2), Upload::Other);
        assert_eq!(g(&ring.lock().unwrap(), &|_| true), (1, 1, 0));
        assert_eq!(ring.lock().unwrap().uploaded(1, true, 2), Upload::Other);
        assert_eq!(g(&ring.lock().unwrap(), &|_| true), (0, 0, 0));
        // With the rule: put back, waiting for its upload, not stale.
        let ring = Mutex::new(Ring::new());
        let w = World::new(&ring, 4, BIG);
        w.slot(1).print = 0x3331;
        let queued = |_: u32| (false, false);
        let probe = |i: u32, _: &Entry| Probe { at: Some(w.slots.borrow()[&i].at), kind: Kind::Title, mapped: true };
        let mut read = |e: &Entry, _: Window| {
            let s = w.slots.borrow();
            (s.values().find(|s| s.at == e.at).unwrap().print, false)
        };
        let mut again = |_: u32, _: &Entry, _: u64| true;
        let t = turn(&ring, 1, true, 16, DONE_BYTES_MAX, Hooks {
            queued: &queued,
            probe: &probe,
            sampled: &|_| false,
            read: &mut read,
            again: &mut again,
            swapping: &|_| false,
        });
        assert_eq!(t.queued_again, 1);
        let mut c = ring.lock().unwrap();
        // Waiting for its upload: stale too.
        assert_eq!(g(&c, &|_| true), (1, 1, 1));
        // Called done with no upload since: counted, no longer waited for.
        assert_eq!(c.done(1, Entry::new((0, 1), 3, 9, 9)), (true, true));
        assert_eq!(c.uploaded(1, true, 10), Upload::Other);
        assert_eq!(g(&c, &|_| true), (0, 0, 0));
        // Waited for at most REQUEUED_FRAMES, then stale again.
        c.requeued.insert(7, 100);
        assert_eq!(c.forget_requeued(100 + REQUEUED_FRAMES - 1), (0, 0));
        assert_eq!(c.forget_requeued(100 + REQUEUED_FRAMES), (1, 0));
        assert_eq!(g(&c, &|i| i == 7), (1, 1, 0));
    }

    /// A slot with a swap under way (`VICTORY_TEXTURE_SWAP`: it shows its
    /// old copy) is not read by the ring, however its memory changed, nor
    /// put back; it stays, and the first look after the swap ends finds
    /// the change.
    #[test]
    fn a_slot_with_a_swap_under_way_is_not_looked_at() {
        let ring = Mutex::new(Ring::new());
        let w = World::new(&ring, 4, 4096);
        w.slot(2).swapping = true;
        w.slot(2).print = 0x5555;
        w.slot(2).sampled = true;
        for frame in 1..=40u64 {
            let t = w.frame(&ring, frame, true);
            assert_eq!(t.swapping, 1, "frame {frame}");
            assert_eq!(t.visited, 4);
        }
        assert!(!w.reads.borrow().iter().any(|r| r.0 == 2), "read during its swap");
        assert_eq!(w.found(2), None);
        assert!(ring.lock().unwrap().slots.contains_key(&2));
        assert_eq!(ring.lock().unwrap().slots[&2].looks, 0);
        // The swap ends: the next look finds the change and puts it back.
        w.slot(2).swapping = false;
        let t = w.frame(&ring, 41, true);
        assert_eq!((t.swapping, t.differs, t.queued_again), (0, 1, 1));
        assert_eq!(w.found(2), Some(41));
    }

    /// A slot the pass serves while its look runs (the ring is not held
    /// then) is not put back in the ring by what the look found.
    #[test]
    fn a_slot_served_during_its_look_stays_out() {
        let ring = Mutex::new(Ring::new());
        let w = World::new(&ring, 2, 4096);
        let queued = |i: u32| {
            if i == 0 {
                ring.lock().unwrap().served(0);
            }
            (false, false)
        };
        let probe = |i: u32, _: &Entry| Probe { at: Some(w.slots.borrow()[&i].at), kind: Kind::Title, mapped: true };
        let mut read = |e: &Entry, _: Window| (e.print, false);
        let mut again = |_: u32, _: &Entry, _: u64| true;
        let t = turn(&ring, 1, true, 16, DONE_BYTES_MAX, Hooks {
            queued: &queued,
            probe: &probe,
            sampled: &|_| false,
            read: &mut read,
            again: &mut again,
            swapping: &|_| false,
        });
        assert_eq!(t.same, 2);
        assert_eq!(ring.lock().unwrap().slots.keys().copied().collect::<Vec<_>>(), [1]);
    }

    /// The put-back of a slot found changed is handed the queue's write
    /// the slot was called done as (the pop-out census counts the find
    /// from it, `crate::popout::found_put_back`).
    #[test]
    fn a_put_back_is_told_the_write_the_slot_was_called_done_as() {
        let ring = Mutex::new(Ring::new());
        ring.lock().unwrap().done(3, Entry { write: 41, ..Entry::new((0x1000, 4096), 0x5555, 0, 0) });
        let probe = |_: u32, e: &Entry| Probe { at: Some(e.at), kind: Kind::Title, mapped: true };
        let mut read = |_: &Entry, _: Window| (0x7777, false);
        let mut told = Vec::new();
        let mut again = |i: u32, e: &Entry, _: u64| {
            told.push((i, e.write));
            true
        };
        let t = turn(&ring, 10, true, 16, DONE_BYTES_MAX, Hooks {
            queued: &|_| (false, false),
            probe: &probe,
            sampled: &|_| false,
            read: &mut read,
            again: &mut again,
            swapping: &|_| false,
        });
        assert_eq!((t.differs, t.queued_again), (1, 1));
        assert_eq!(told, [(3, 41)]);
    }

    /// The print a slot is put back with is one no memory gives in
    /// practice and not blank: the pass's look finds it changed and the
    /// slot is uploaded again, as one its own looks found changed. So too
    /// a blank entry's put-back whose memory reads blank again by the
    /// pass's look (the pop-out census's mark of the put-back,
    /// `crate::popout::found_put_back`, is taken by that look).
    #[test]
    fn a_put_back_slot_is_uploaded_by_the_pass() {
        for print in [BLANK, FOUND, 5, 7, 0x1234_5679, u64::MAX] {
            let p = stale_print(print);
            assert!(p != 0 && p % 2 == 1 && !is_blank(p) && p != print);
            let nows: &[(u64, bool)] =
                if is_blank(print) { &[(0x99, false), (0x99, true)] } else { &[(print, false), (print, true)] };
            for &now in nows {
                for (rule, watching) in [(false, false), (false, true), (true, true)] {
                    let step = decide(rule, watching, &SCHEDULE, p, 0, 1000, now, 128);
                    assert!(matches!(step, Step::Changed { found: None }));
                }
            }
        }
    }

    /// The window sets stay inside the memory, are pages apart, miss the
    /// fingerprint's windows, and cover 62 percent of a 700,416-byte texture
    /// with them; their print changes with a byte in a set and not with
    /// one outside every window.
    #[test]
    fn the_window_sets_cover_other_bytes() {
        const W: u64 = 16 << 10;
        for len in [(48 << 10) + 1, 64 << 10, 176_128, 352_256, BIG, 4 << 20, 64 << 20] {
            for s in 0..SPOTS {
                for at in spot_offsets(len, s) {
                    assert!(at + W <= len && at % 0x1000 == 0, "len {len} set {s} at {at}");
                }
            }
        }
        // The bytes read at least once by the fingerprint and the sets.
        let mut read = vec![false; BIG as usize];
        let mut mark = |at: u64| read[at as usize..(at + W) as usize].iter_mut().for_each(|b| *b = true);
        mark(0);
        mark((BIG / 2) & !0xfff);
        mark(BIG - W);
        for s in 0..SPOTS {
            spot_offsets(BIG, s).into_iter().for_each(&mut mark);
        }
        let share = read.iter().filter(|&&b| b).count() as f64 / BIG as f64;
        assert!((0.615..0.625).contains(&share), "{share}");
        let mut memory = vec![0u8; BIG as usize];
        let p = |m: &Vec<u8>, s| spot_print(m.as_ptr() as u64, BIG, s);
        let before = p(&memory, 3);
        assert_ne!(before, 0);
        let inside = spot_offsets(BIG, 3)[1] as usize + 100;
        memory[inside] = 7;
        assert_ne!(p(&memory, 3), before);
        assert_eq!(p(&memory, 4), {
            let zeros = vec![0u8; BIG as usize];
            p(&zeros, 4)
        });
        let outside = (0..BIG as usize).find(|&b| !read[b]).unwrap();
        let mut other = vec![0u8; BIG as usize];
        other[outside] = 9;
        assert!((0..SPOTS).all(|s| p(&other, s) == p(&vec![0u8; BIG as usize], s)));
    }

    /// The fingerprint and its blank test take the same read: blank only
    /// when every byte read is zero, and the print is the fingerprint's.
    #[test]
    fn a_blank_read_is_told_by_the_fingerprint_read() {
        let mut memory = vec![0u8; 200 << 10];
        let (at, len) = (memory.as_ptr() as u64, memory.len() as u64);
        let (print, blank) = crate::texture::fingerprint_and_zeros(at, len);
        assert!(blank);
        assert_eq!(print, crate::texture::fingerprint(at, len));
        assert_ne!(print, BLANK);
        // A byte in the middle window.
        memory[(100 << 10) + 5] = 1;
        let (at, len) = (memory.as_ptr() as u64, memory.len() as u64);
        let (filled, blank) = crate::texture::fingerprint_and_zeros(at, len);
        assert!(!blank);
        assert_ne!(filled, print);
        assert_eq!(filled, crate::texture::fingerprint(at, len));
        // A small texture read whole.
        let small = [0u8, 0, 0, 2];
        assert!(!crate::texture::fingerprint_and_zeros(small.as_ptr() as u64, 4).1);
        assert!(crate::texture::fingerprint_and_zeros(small.as_ptr() as u64, 3).1);
        assert!(crate::texture::only_zeros(&[]));
        assert!(!crate::texture::only_zeros(&[0; 1000].iter().chain(&[1]).copied().collect::<Vec<u8>>()));
        assert_eq!(crate::texture::fingerprint_bytes(4), 4);
        assert_eq!(crate::texture::fingerprint_bytes(1 << 30), 48 << 10);
    }

    /// The classification the pass's probe makes: a GPU-filled texture is
    /// so whatever else holds, a host-own one next; the memory is asked
    /// whether it is mapped only for a view of the same memory whose
    /// texture is the title's (or not known), and all of it must be.
    #[test]
    fn a_slot_is_classified_gpu_filled_first_and_asked_mapped_last() {
        let e = Entry::new((0x4000, 0x3000), 3, 0, 0);
        let asked = std::cell::Cell::new(0);
        let mapped = |at: u64, len: u64| {
            asked.set(asked.get() + 1);
            assert_eq!((at, len), (0x4000, 0x3000));
            len
        };
        let no = |_: usize| false;
        let yes = |_: usize| true;
        let panics = |_: usize| -> bool { panic!("asked") };
        // GPU-filled: asked first, title_fills not asked, memory not asked.
        let p = classify(Some(0x4000), Some(7), &e, &yes, &panics, &mapped);
        assert_eq!((p.kind, p.mapped, asked.get()), (Kind::GpuFilled, false, 0));
        let p = classify(Some(0x4000), Some(7), &e, &no, &no, &mapped);
        assert_eq!((p.kind, p.mapped, asked.get()), (Kind::HostOwn, false, 0));
        let p = classify(Some(0x4000), Some(7), &e, &no, &yes, &mapped);
        assert_eq!((p.kind, p.mapped, asked.get()), (Kind::Title, true, 1));
        // A texture not known (a placed view whose texture was let go): the
        // title's, read as the pass would make it again.
        let p = classify(Some(0x4000), None, &e, &panics, &panics, &mapped);
        assert_eq!((p.kind, p.mapped, asked.get()), (Kind::Title, true, 2));
        // Other memory, or none: not asked.
        let p = classify(Some(0x5000), Some(7), &e, &no, &yes, &mapped);
        assert_eq!((p.at, p.mapped, asked.get()), (Some(0x5000), false, 2));
        let p = classify(None, None, &e, &no, &yes, &mapped);
        assert_eq!((p.at, p.mapped, asked.get()), (None, false, 2));
        // Some of it mapped: not mapped.
        let p = classify(Some(0x4000), Some(7), &e, &no, &yes, &|_, len| len - 1);
        assert!(!p.mapped);
    }

    /// The pass's own mapped question (`crate::texture::mapped_bytes`) as
    /// the probe asks it: memory with a tail reserved and not committed is
    /// not all mapped; once committed it is.
    #[cfg(not(windows))]
    #[test]
    fn the_probe_asks_mapped_as_the_pass_does() {
        const SIZE: usize = 0x4_0000;
        let mapped = |at: u64, len: u64| crate::texture::mapped_bytes(at as *const u8, len as usize);
        let flags = libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE;
        // SAFETY: a private mapping of our own, never read in place.
        let base = unsafe { libc::mmap(std::ptr::null_mut(), SIZE, libc::PROT_NONE, flags, -1, 0) };
        assert_ne!(base, libc::MAP_FAILED);
        // SAFETY: the head of that mapping.
        assert_eq!(unsafe { libc::mprotect(base, SIZE / 2, libc::PROT_READ | libc::PROT_WRITE) }, 0);
        let e = Entry::new((base as u64, SIZE as u64), 3, 0, 0);
        let p = classify(Some(base as u64), Some(7), &e, &|_| false, &|_| true, &mapped);
        assert_eq!((p.kind, p.mapped), (Kind::Title, false));
        // SAFETY: as above, all of it.
        assert_eq!(unsafe { libc::mprotect(base, SIZE, libc::PROT_READ | libc::PROT_WRITE) }, 0);
        let p = classify(Some(base as u64), Some(7), &e, &|_| false, &|_| true, &mapped);
        assert!(p.mapped);
        // SAFETY: our mapping.
        assert_eq!(unsafe { libc::munmap(base, SIZE) }, 0);
    }

    /// A slot the rule put back and got a copy for is checked at its next
    /// look in the ring, once called done anew: same, or changed again;
    /// one whose upload recorded no copy stays stale; one left to the
    /// tables is no longer stale; a second put-back is counted.
    #[test]
    fn a_slot_uploaded_again_is_checked_at_its_next_look() {
        let ring = Mutex::new(Ring::new());
        let w = World::new(&ring, 3, 4096);
        for i in 0..3 {
            w.slot(i).print ^= 0x10;
        }
        let t = w.frame(&ring, 1, true);
        assert_eq!(t.queued_again, 3);
        {
            let c = ring.lock().unwrap();
            assert_eq!(c.verify.len(), 3);
            assert_eq!(c.gauges(&|_| true).stale, 0);
        }
        // Called done anew with the print of the upload; slot 1 changes
        // again before its look.
        for i in 0..3 {
            let s = w.slots.borrow()[&i].clone();
            ring.lock().unwrap().done(i, Entry::new((s.at, 4096), s.print, 600, 2));
        }
        w.slot(1).print ^= 0x20;
        let t = w.frame(&ring, 601, true);
        assert_eq!((t.verified_same, t.verified_differs, t.verified_left), (2, 1, 0));
        assert_eq!((t.queued_again, t.queued_repeat), (1, 1));
        assert!(ring.lock().unwrap().verify.contains_key(&1));
        // Put back, upload reached with no copy: stale, sampled or not.
        let mut c = ring.lock().unwrap();
        c.requeued.insert(9, 700);
        assert_eq!(c.uploaded(9, false, 701), Upload::NoCopy);
        let g = c.gauges(&|i| i == 9);
        assert_eq!((g.stale, g.stale_sampled, g.waiting), (1, 1, 0));
        assert!(!c.verify.contains_key(&9));
        // Left to the tables: neither stale nor waited for.
        c.requeued.insert(10, 700);
        assert!(c.tabled(10));
        assert!(!c.tabled(9));
        assert_eq!(c.gauges(&|_| true).stale, 0);
        // Not looked at within VERIFY_FRAMES: no longer waited for.
        c.verify.insert(11, 1000);
        let before = c.verify.len();
        assert_eq!(c.forget_requeued(1000 + VERIFY_FRAMES).1 as usize, before);
    }

    /// With many slots read lately, a change in one is found within two of
    /// its looks, the looks at slots read lately going round them 12 a
    /// frame: about 2 x max(16, S / 12) frames for S such slots (2,000:
    /// about 334), not 2 x 16.
    #[test]
    fn many_slots_read_lately_share_the_looks() {
        let ring = Mutex::new(Ring::new());
        let n = 2000u32;
        let w = World::new(&ring, n, BIG);
        for i in 0..n {
            w.slot(i).sampled = true;
        }
        let per = (DONE_LOOKS_MAX * 3 / 4) as u32;
        for frame in 0..1000u64 {
            if frame == 100 {
                w.slot(1500).print ^= 0x40;
            }
            w.frame(&ring, frame, true);
        }
        let found = w.found(1500).expect("found");
        // A look in turns just before the scan reaches it puts the scan's
        // off by a round: SAMPLED_EVERY more at most.
        let bound = 2 * (u64::from(n.div_ceil(per)).max(SAMPLED_EVERY) + SAMPLED_EVERY) + 2;
        assert!((100..=100 + bound).contains(&found), "found at {found}, bound {bound}");
    }

    /// A slot left to the pass (the queue holds it again) is not taken
    /// again by the scan for slots read lately in the next
    /// [`SAMPLED_EVERY`] frames.
    #[test]
    fn a_slot_left_to_the_pass_is_not_scanned_again_at_once() {
        let ring = Mutex::new(Ring::new());
        let w = World::new(&ring, 1, 4096);
        {
            let mut s = w.slot(0);
            (s.sampled, s.queued) = (true, true);
        }
        let t = w.frame(&ring, 100, true);
        assert_eq!((t.left_to_pass, t.looked_sampled), (1, 0));
        let picks = ring.lock().unwrap().pick(100 + SAMPLED_EVERY - 1, 16, 12, &|_| true);
        assert!(picks.iter().all(|p| !p.2));
        let picks = ring.lock().unwrap().pick(100 + SAMPLED_EVERY, 16, 12, &|_| true);
        assert!(picks.iter().any(|p| p.2));
    }

    /// The ring is the first claiming heap's: another heap's slots are not
    /// kept nor looked at; until a heap claims it, any heap may look.
    #[test]
    fn the_ring_holds_one_heaps_slots() {
        // Only this test touches the heap the ring holds.
        assert!(ring_heap(0x7_1000, false));
        assert!(ring_heap(0x7_2000, false));
        assert!(ring_heap(0x7_1000, true));
        assert!(ring_heap(0x7_1000, true));
        assert!(ring_heap(0x7_1000, false));
        assert!(!ring_heap(0x7_2000, true));
        assert!(!ring_heap(0x7_2000, false));
    }
}
