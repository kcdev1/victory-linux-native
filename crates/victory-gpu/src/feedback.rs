//! Texture feedback, the host side (`VICTORY_TEXTURE_FEEDBACK=1|2`; off,
//! and nothing here allocated or bound, unless it is set).
//!
//! A program that picks a texture from the view heap at an index it
//! computes tells the host nothing of it: the host learns which of the
//! slots it has not made yet the title's draws read only from the program
//! itself. With the switch the translator makes such a program set that
//! index's bit in root UAV `u<SLOT_SEEN>`
//! (`victory_shader::emit::SLOT_SEEN`, [`SEEN_BITS`] bits, the last a
//! sink for indices past the heap). This module keeps:
//!
//! - the **bits**: one device-local buffer of 256 KiB, bound at every draw
//!   and dispatch whose pipeline has a stage that marks (one root UAV that
//!   all its stages see, `pipeline::host`);
//! - once a frame, in the present's list ([`record`]): the bits copied to
//!   one of [`RING`] read backs and cleared from a buffer of zeros, the
//!   read back tagged with the present's submission;
//! - once that submission has finished ([`poll`]): the set bits read on the
//!   CPU into [`SAMPLED`] (per slot the frame it was last seen read in,
//!   plus one) and the slots of the newest read back into [`RECENT`];
//! - [`STATS`] and a line in the log every five seconds.
//!
//! With the switch alone this is record only. `VICTORY_SEEN_FIRST=1` also
//! serves the slots seen read lately first in the pass over textures
//! picked by index (`descriptor::host::seen_first`; the texture feedback
//! plan, tools/texture-feedback-plan-2026-11-26.md, stage D).
//!
//! The view heap is the title's one (`descriptor::host`), so the stamps
//! are global; a caller ignores indices at or past its heap's slots.

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

use victory_shader::emit::SEEN_BITS;
use windows::Win32::Graphics::Direct3D12::*;

use crate::host::{Host, transition};

/// Bytes of the bits (256 KiB).
const BYTES: u64 = SEEN_BITS as u64 / 8;
/// Read backs in the ring: a present sent ahead finishes a frame or two
/// later, and each frame's copy needs one that is not waiting to be read.
const RING: usize = 3;
/// Slots [`RECENT`] holds at most.
pub(crate) const RECENT_MAX: usize = 65_536;
/// Milliseconds between two lines in the log.
const LOG_MS: u64 = 5_000;

/// One read back of the ring.
struct Entry {
    buffer: ID3D12Resource,
    /// The submission its copy went in ([`crate::host::finished`] reaches
    /// it once the copy has run; 0: it was waited for); `None` while the
    /// entry is free (never used, or read).
    tag: Option<u64>,
    /// The frame (`crate::frame::current`) the copy was recorded in: the
    /// frame its slots are stamped with, and the read's lag.
    frame: u64,
    /// The order the copies were recorded in, so they are read oldest
    /// first.
    seq: u64,
}

struct Feedback {
    bits: ID3D12Resource,
    zeros: ID3D12Resource,
    ring: Vec<Entry>,
    /// The entry [`record`] gave a copy to whose submission [`sent`] has
    /// not tagged yet.
    pending: Option<usize>,
    seq: u64,
}

// SAFETY: D3D12 resources are free-threaded; all access is under the
// mutex.
unsafe impl Send for Feedback {}

static FEEDBACK: Mutex<Option<Feedback>> = Mutex::new(None);

/// The GPU address draws bind as `u<SLOT_SEEN>`: the bits, or with no
/// bits a stand-in of the same size ([`init`]); 0 while there is neither.
static GPU: AtomicU64 = AtomicU64::new(0);

/// Per title view index, the frame (plus one; 0: never) of the newest read
/// back that had its bit set. Made by [`init`] (8 MiB).
static SAMPLED: OnceLock<Box<[AtomicU32]>> = OnceLock::new();

/// The slots set in the newest read back with any bit set, at most
/// [`RECENT_MAX`].
static RECENT: Mutex<Vec<u32>> = Mutex::new(Vec::new());

/// Counters, for the log line and later stages:
/// - 0: read backs read;
/// - 1: copies recorded;
/// - 2: frames whose copy was skipped, every read back still waiting
///   (their bits stay for the next frame's copy: a superset, nothing lost);
/// - 3: bits set over all read backs read (the sink not counted);
/// - 4: slots stamped for the first time;
/// - 5: read backs whose sink bit was set (an index at or past
///   [`SEEN_BITS`] - 1, which the translator clamps to it);
/// - 6: the last read's lag, in frames from its copy;
/// - 7: bits set in the last read back read.
pub(crate) static STATS: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];

/// What the last census of [`RECENT`] against a view heap found
/// ([`census`]): slots counted, of them null (no host view made), due in
/// the heap's texture queue, and waiting there 10 frames or more since
/// they were first due.
static CENSUS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
/// A census is wanted (set with each log line, taken by the next pass over
/// textures picked by index).
static CENSUS_WANTED: AtomicBool = AtomicBool::new(true);

/// Whether `VICTORY_TEXTURE_FEEDBACK` is set to a mode (1 or 2): then a
/// cached translation may mark, and every `u<SLOT_SEEN>` is bound to
/// [`gpu`].
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::descriptor::host::texture_feedback_switch() != 0)
}

/// The frames a slot counts as seen read for after the copy that saw it,
/// where a later stage asks: `VICTORY_SEEN_FRAMES` (8, as
/// `descriptor::host::seen_first` takes it).
pub(crate) fn seen_frames() -> u64 {
    static FRAMES: OnceLock<u64> = OnceLock::new();
    *FRAMES.get_or_init(|| number("VICTORY_SEEN_FRAMES", 8).max(1))
}

/// A number from the environment, or `default`.
fn number(name: &str, default: u64) -> u64 {
    std::env::var(name).ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(default)
}

/// Whether switch `name` is 1 with feedback [`on`]; a line once either way
/// it is set.
fn switch(name: &str, says: &str) -> bool {
    if std::env::var_os(name).is_none_or(|v| v != "1") {
        return false;
    }
    if !on() {
        tracing::warn!("{name}=1 does nothing without VICTORY_TEXTURE_FEEDBACK=1 or 2");
        return false;
    }
    tracing::info!("{says} ({name})");
    true
}

/// Stage E of the texture feedback plan (`VICTORY_SEEN_KEEP=1`, off unless
/// set, and only with feedback [`on`]): a host copy that a slot the
/// shaders were seen reading within these frames shows is not let go for
/// room (`HostHeap::make_room`), however long ago the pass served it.
/// `VICTORY_SEEN_KEEP_FRAMES`, 120 (some 17 s at the title's seven frames
/// a second): a face off screen for a cut or two keeps its copy.
/// The sweep of idle copies (`resource::let_go_idle`) takes only copies no
/// slot shows, which no shader can read by index: it needs nothing.
/// `None`: off.
pub(crate) fn seen_keep() -> Option<u64> {
    static KEEP: OnceLock<Option<u64>> = OnceLock::new();
    *KEEP.get_or_init(|| {
        let frames = number("VICTORY_SEEN_KEEP_FRAMES", 120).max(1);
        switch(
            "VICTORY_SEEN_KEEP",
            &format!("textures picked by index: host copies of slots seen read in the last {frames} frames are kept, not let go for room"),
        )
        .then_some(frames)
    })
}

/// Seen-first sizing (`VICTORY_SEEN_SIZE=1`, off unless set, and only with
/// feedback [`on`]). A slot seen read within [`seen_frames`] that does not
/// fit under the room line is made small at once if it may be
/// (`resource::small_px`); slots not seen read may take only half of what
/// copies made small may put over the line (`draw::small_allowance`), so
/// the other half stays for slots seen read. A slot seen read that fits
/// neither way asks room of its own (`HostHeap::make_room`'s `seen`): of
/// idle copies first, then of copies the pass served lately that no slot
/// seen read within [`seen_keep`]'s frames (or 120) shows, which the room
/// asked by slots not seen read may not take. Its refusals do not count
/// towards the pass's stop at 256 refusals.
pub(crate) fn seen_size() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        switch(
            "VICTORY_SEEN_SIZE",
            "textures picked by index: a slot seen read that does not fit is made small at once, or room is made for it \
             of copies no slot seen read shows",
        )
    })
}

/// Stage F (`VICTORY_SEEN_UPGRADE=1`, off unless set, and only with
/// feedback [`on`]): host copies made small of slots seen read within
/// [`seen_frames`] are made whole again when the card has room for them
/// (`HostHeap::upgrade_small`), at most [`UPGRADE_MOST`] a frame.
pub(crate) fn seen_upgrade() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        switch(
            "VICTORY_SEEN_UPGRADE",
            "textures picked by index: copies made small of slots seen read are made whole when the card has room",
        )
    })
}

/// The most copies made small [`seen_upgrade`] makes whole in a frame.
pub(crate) const UPGRADE_MOST: usize = 4;

/// The frames of [`seen_keep`], or 120 where it is off: which copies count
/// as seen read for the counters and for the room of [`seen_size`].
pub(crate) fn keep_frames() -> u64 {
    seen_keep().unwrap_or(120)
}

/// Counters of what happened to the slots shaders were seen reading, for
/// the log line ([`log`]); the pass mark of the texture feedback plan is
/// [`SEEN_STUCK`] and [`SEEN_LET_GO`] at 0 while a scene plays.
/// Since the last line unless said:
pub(crate) static SEEN: [AtomicU64; 16] = [const { AtomicU64::new(0) }; 16];
/// Frames whose null slots seen read were looked at ([`track_null`]).
pub(crate) const SEEN_FRAMES_LOOKED: usize = 0;
/// Over those frames, the slots of the newest read back that were null.
pub(crate) const SEEN_NULL: usize = 1;
/// Of them, the ones whose texture had memory there to make it from (the
/// others wait for the title to stream theirs in: nothing to show yet).
pub(crate) const SEEN_NULL_THERE: usize = 2;
/// At the last look: slots seen read, null with memory there, for
/// [`STUCK_FRAMES`] frames or more in a row (not since the last line).
pub(crate) const SEEN_STUCK: usize = 3;
/// The longest such run, in frames, of one slot since the last line.
pub(crate) const SEEN_LONGEST: usize = 4;
/// Host copies let go for room that a slot seen read within
/// [`keep_frames`] showed (an eviction while in use).
pub(crate) const SEEN_LET_GO: usize = 5;
/// Copies [`seen_keep`] kept from being let go for room.
pub(crate) const SEEN_KEPT: usize = 6;
/// Slots seen read made small ([`seen_size`]).
pub(crate) const SEEN_SMALL: usize = 7;
/// Slots seen read refused for want of room ([`seen_size`]).
pub(crate) const SEEN_REFUSED: usize = 8;
/// Bytes of room slots seen read asked for ([`seen_size`]).
pub(crate) const SEEN_WANTED: usize = 9;
/// Copies the pass served lately that went for the room of slots seen read
/// ([`seen_size`]).
pub(crate) const SEEN_TIER2: usize = 10;
/// Slots seen read made null because the title unmapped their memory.
pub(crate) const SEEN_GONE: usize = 11;
/// Copies made small made whole ([`seen_upgrade`]).
pub(crate) const SEEN_UPGRADED: usize = 12;
/// Of those tried, ones that could not be made whole (the slots made again
/// from the small copy's views, or left due).
pub(crate) const SEEN_UPGRADE_FAILED: usize = 13;
/// At the last look: slots seen read with memory there that are null at
/// all (not since the last line).
pub(crate) const SEEN_NULL_NOW: usize = 14;
/// Of [`SEEN_LET_GO`], copies let go with [`seen_keep`] on (it should keep
/// none: one seen read between the look and the taking).
pub(crate) const SEEN_LET_GO_KEPT_ON: usize = 15;

/// A slot seen read and null with memory there for this many frames in a
/// row counts as stuck ([`SEEN_STUCK`]): a read back is a frame late, and a
/// slot seen null is served the frame after.
pub(crate) const STUCK_FRAMES: u64 = 3;

/// Per slot seen read and null with memory there, the frame it was first
/// found so in this run of looks.
static NULL_SINCE: Mutex<Option<std::collections::HashMap<u32, u64>>> = Mutex::new(None);

/// Once a frame, from the pass over textures picked by index: `null`
/// holds the slots of the newest read back that are null, each with
/// whether its texture has memory there. Notes the runs of frames each
/// one with memory has been null for.
pub(crate) fn track_null(frame: u64, null: &[(u32, bool)]) {
    let mut guard = NULL_SINCE.lock().unwrap_or_else(|e| e.into_inner());
    let since = guard.get_or_insert_with(Default::default);
    let (stuck, longest) = runs(since, frame, null);
    let there = null.iter().filter(|(_, there)| *there).count() as u64;
    SEEN[SEEN_FRAMES_LOOKED].fetch_add(1, Ordering::Relaxed);
    SEEN[SEEN_NULL].fetch_add(null.len() as u64, Ordering::Relaxed);
    SEEN[SEEN_NULL_THERE].fetch_add(there, Ordering::Relaxed);
    SEEN[SEEN_STUCK].store(stuck, Ordering::Relaxed);
    SEEN[SEEN_NULL_NOW].store(there, Ordering::Relaxed);
    SEEN[SEEN_LONGEST].fetch_max(longest, Ordering::Relaxed);
}

/// [`track_null`]'s runs, pure: `since` becomes the slots of `null` with
/// memory there, each with the frame its run began (kept from before, or
/// `frame`). The slots null for [`STUCK_FRAMES`] or more, and the longest
/// run in frames (1 for a slot first null now).
fn runs(since: &mut std::collections::HashMap<u32, u64>, frame: u64, null: &[(u32, bool)]) -> (u64, u64) {
    let mut next = std::collections::HashMap::with_capacity(null.len());
    let (mut stuck, mut longest) = (0u64, 0u64);
    for &(slot, there) in null {
        if !there {
            continue;
        }
        let began = since.get(&slot).copied().unwrap_or(frame).min(frame);
        let run = frame - began + 1;
        if run >= STUCK_FRAMES {
            stuck += 1;
        }
        longest = longest.max(run);
        next.insert(slot, began);
    }
    *since = next;
    (stuck, longest)
}

/// Makes the bits, the zeros and the read backs (with [`on`] only; once).
/// False if one of them could not be made: the translator is then not to
/// mark (`descriptor::host::probe_view_limit` leaves its mode at 0), and a
/// marking translation the shader cache gives writes to a stand-in buffer
/// of the same size, so `u<SLOT_SEEN>` is never left unbound.
pub(crate) fn init(host: &Host) -> bool {
    if !on() {
        return false;
    }
    let mut guard = FEEDBACK.lock().unwrap_or_else(|e| e.into_inner());
    if guard.is_some() {
        return true;
    }
    let made = (|| {
        let bits = host.uav_buffer(BYTES)?;
        crate::host::name(&bits, || "texture feedback: bits".to_owned());
        let (zeros, data) = host.upload_buffer(BYTES)?;
        crate::host::name(&zeros, || "texture feedback: zeros".to_owned());
        // SAFETY: a fresh mapping of BYTES bytes.
        unsafe { std::ptr::write_bytes(data, 0, BYTES as usize) };
        let mut ring = Vec::with_capacity(RING);
        for n in 0..RING {
            let buffer = host.read_back_buffer(BYTES)?;
            crate::host::name(&buffer, || format!("texture feedback: read back {n}"));
            ring.push(Entry { buffer, tag: None, frame: 0, seq: 0 });
        }
        Some(Feedback { bits, zeros, ring, pending: None, seq: 0 })
    })();
    match made {
        Some(f) => {
            SAMPLED.get_or_init(|| (0..SEEN_BITS).map(|_| AtomicU32::new(0)).collect());
            // SAFETY: a live buffer.
            GPU.store(unsafe { f.bits.GetGPUVirtualAddress() }, Ordering::Release);
            tracing::info!(
                bytes = BYTES,
                read_backs = RING,
                "texture feedback: shaders mark the textures they pick from the view heap in u{}; read once a frame",
                victory_shader::emit::SLOT_SEEN
            );
            *guard = Some(f);
            true
        }
        None => {
            // Kept for the process, as the bits would be.
            static STAND_IN: OnceLock<Option<ID3D12Resource>> = OnceLock::new();
            let stand_in = STAND_IN.get_or_init(|| {
                let b = host.uav_buffer(BYTES)?;
                crate::host::name(&b, || "texture feedback: stand-in for the bits".to_owned());
                Some(b)
            });
            if let Some(b) = stand_in {
                // SAFETY: a live buffer.
                GPU.store(unsafe { b.GetGPUVirtualAddress() }, Ordering::Release);
            }
            tracing::warn!(
                stand_in = stand_in.is_some(),
                "texture feedback: no buffers for the bits; shaders translated now do not mark (cached ones that do write to a stand-in)"
            );
            false
        }
    }
}

/// See [`GPU`].
pub(crate) fn gpu() -> u64 {
    GPU.load(Ordering::Acquire)
}

/// Before the present's list is closed: the bits copied to a free read
/// back and cleared, unless no read back is free. The entry given (for
/// [`sent`]); `None` without feedback.
pub(crate) fn record(list: &ID3D12GraphicsCommandList) -> Option<usize> {
    if !on() {
        return None;
    }
    let mut guard = FEEDBACK.lock().unwrap_or_else(|e| e.into_inner());
    let f = guard.as_mut()?;
    let tags: Vec<Option<u64>> = f.ring.iter().map(|e| e.tag).collect();
    let Some(k) = free_entry(&tags) else {
        STATS[2].fetch_add(1, Ordering::Relaxed);
        return None;
    };
    // The title's lists use the bits in the common state (a buffer is
    // promoted to unordered access implicitly and decays back after each
    // submission); the clear runs after the copy, and the bits are back
    // in the common state before the next submission's draws.
    // SAFETY: an open list; the buffers live as long as the process.
    unsafe {
        list.ResourceBarrier(&[transition(&f.bits, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
        list.CopyBufferRegion(&f.ring[k].buffer, 0, &f.bits, 0, BYTES);
        list.ResourceBarrier(&[transition(
            &f.bits,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
            D3D12_RESOURCE_STATE_COPY_DEST,
        )]);
        list.CopyBufferRegion(&f.bits, 0, &f.zeros, 0, BYTES);
        list.ResourceBarrier(&[transition(&f.bits, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COMMON)]);
    }
    f.seq += 1;
    let e = &mut f.ring[k];
    e.frame = crate::frame::current();
    e.seq = f.seq;
    f.pending = Some(k);
    STATS[1].fetch_add(1, Ordering::Relaxed);
    Some(k)
}

/// The present's list with [`record`]'s copy in entry `entry` went to the
/// card as submission `number` (0: it was waited for).
pub(crate) fn sent(entry: Option<usize>, number: u64) {
    let Some(k) = entry else { return };
    let mut guard = FEEDBACK.lock().unwrap_or_else(|e| e.into_inner());
    let Some(f) = guard.as_mut() else { return };
    if f.pending == Some(k) {
        f.pending = None;
        f.ring[k].tag = Some(number);
    }
}

/// After a present: every read back whose copy has run is read, oldest
/// first, into [`SAMPLED`] and [`RECENT`], and freed; with the log line
/// every [`LOG_MS`].
pub(crate) fn poll() {
    if !on() {
        return;
    }
    let mut guard = FEEDBACK.lock().unwrap_or_else(|e| e.into_inner());
    let Some(f) = guard.as_mut() else { return };
    let Some(sampled) = SAMPLED.get() else { return };
    let finished = crate::host::finished();
    let frame = crate::frame::current();
    let entries: Vec<(Option<u64>, u64)> = f.ring.iter().map(|e| (e.tag, e.seq)).collect();
    for k in readable(&entries, finished) {
        let e = &mut f.ring[k];
        let mut data = std::ptr::null_mut();
        let range = D3D12_RANGE { Begin: 0, End: BYTES as usize };
        // SAFETY: a read back the card has finished copying into.
        if unsafe { e.buffer.Map(0, Some(&range), Some(&mut data)) }.is_err() || data.is_null() {
            e.tag = None;
            continue;
        }
        // SAFETY: a mapping of BYTES bytes, 8-aligned (a resource's
        // mapping is at least 16-aligned).
        let words = unsafe { std::slice::from_raw_parts(data.cast::<u64>(), (BYTES / 8) as usize) };
        let mut recent = Vec::new();
        let stamp = stamp(words, SEEN_BITS - 1, e.frame, sampled, &mut recent);
        // The pop-out census: gaps of the slots read in this copy's frame.
        crate::popout::read_back(e.frame, &recent);
        // SAFETY: as above; nothing was written.
        unsafe { e.buffer.Unmap(0, Some(&D3D12_RANGE { Begin: 0, End: 0 })) };
        e.tag = None;
        STATS[0].fetch_add(1, Ordering::Relaxed);
        STATS[3].fetch_add(stamp.set, Ordering::Relaxed);
        STATS[4].fetch_add(stamp.new, Ordering::Relaxed);
        STATS[5].fetch_add(u64::from(stamp.sink), Ordering::Relaxed);
        STATS[6].store(frame.saturating_sub(e.frame), Ordering::Relaxed);
        STATS[7].store(stamp.set, Ordering::Relaxed);
        if !recent.is_empty() {
            *RECENT.lock().unwrap_or_else(|e| e.into_inner()) = recent;
        }
    }
    drop(guard);
    log(frame);
}

/// What [`stamp`] found in one read back.
#[derive(Debug, Default, PartialEq, Eq)]
struct Stamped {
    /// Bits set, below the count.
    set: u64,
    /// Of them, slots stamped for the first time.
    new: u64,
    /// The sink bit (or any at or past the count) was set.
    sink: bool,
}

/// Stamps `frame + 1` into `sampled` for every bit set in `words` below
/// `count` (the bits at and past it, the sink, are only noted), and lists
/// those slots in `recent` (at most [`RECENT_MAX`]).
fn stamp(words: &[u64], count: u32, frame: u64, sampled: &[AtomicU32], recent: &mut Vec<u32>) -> Stamped {
    let value = (frame + 1).min(u64::from(u32::MAX)) as u32;
    let mut out = Stamped::default();
    for (w, &word) in words.iter().enumerate() {
        let mut bits = word;
        while bits != 0 {
            let i = w as u64 * 64 + u64::from(bits.trailing_zeros());
            bits &= bits - 1;
            if i >= u64::from(count) || i >= sampled.len() as u64 {
                out.sink = true;
                continue;
            }
            out.set += 1;
            if sampled[i as usize].swap(value, Ordering::Relaxed) == 0 {
                out.new += 1;
            }
            if recent.len() < RECENT_MAX {
                recent.push(i as u32);
            }
        }
    }
    out
}

/// The ring entry a copy may go to: one that is free (its last copy read,
/// or none made). A finished copy not read yet is not overwritten: the
/// frame's bits then wait for the next copy instead.
fn free_entry(tags: &[Option<u64>]) -> Option<usize> {
    tags.iter().position(Option::is_none)
}

/// The ring entries (tag, order of recording) whose copy has run by
/// submission `finished`, oldest first.
fn readable(entries: &[(Option<u64>, u64)], finished: u64) -> Vec<usize> {
    let mut ready: Vec<usize> =
        (0..entries.len()).filter(|&k| entries[k].0.is_some_and(|tag| tag <= finished)).collect();
    ready.sort_by_key(|&k| entries[k].1);
    ready
}

/// Whether title view index `slot` was seen read within the last `frames`
/// frames (by the read backs read so far).
pub(crate) fn sampled_within(slot: u32, frames: u64) -> bool {
    let Some(sampled) = SAMPLED.get() else { return false };
    let Some(stamp) = sampled.get(slot as usize) else { return false };
    within(stamp.load(Ordering::Relaxed), crate::frame::current(), frames)
}

/// Whether a stamp of [`SAMPLED`] (the frame of the copy plus one; 0:
/// never) says a read within the last `frames` frames before `frame`: a
/// copy recorded in `frame` itself counts, one `frames` frames before it
/// no longer does.
pub(crate) fn within(stamp: u32, frame: u64, frames: u64) -> bool {
    let stamp = u64::from(stamp);
    stamp != 0 && (frame + 1).saturating_sub(stamp) < frames
}

/// The slots of the newest read back with any bit set ([`RECENT`]).
pub(crate) fn recent() -> Vec<u32> {
    RECENT.lock().unwrap_or_else(|e| e.into_inner()).clone()
}

/// From the pass over textures picked by index, once per log line:
/// `count` gives, for [`recent`]'s slots, how many are null, due and
/// waiting 10 frames or more (`HostHeap::feedback_census`).
pub(crate) fn census(count: impl FnOnce(&[u32]) -> [u64; 3]) {
    if !on() || !CENSUS_WANTED.swap(false, Ordering::Relaxed) {
        return;
    }
    let recent = recent();
    let [null, due, waiting] = count(&recent);
    for (c, v) in CENSUS.iter().zip([recent.len() as u64, null, due, waiting]) {
        c.store(v, Ordering::Relaxed);
    }
}

/// The log line, every [`LOG_MS`].
fn log(frame: u64) {
    static LAST: AtomicU64 = AtomicU64::new(0);
    static READ: AtomicU64 = AtomicU64::new(0);
    static SKIPPED: AtomicU64 = AtomicU64::new(0);
    let now = crate::host::now_ms();
    let last = LAST.load(Ordering::Relaxed);
    if now.saturating_sub(last) < LOG_MS || LAST.compare_exchange(last, now, Ordering::Relaxed, Ordering::Relaxed).is_err() {
        return;
    }
    let s = |k: usize| STATS[k].load(Ordering::Relaxed);
    let c = |k: usize| CENSUS[k].load(Ordering::Relaxed);
    // Slots ever seen read: a stamp is never set back to 0, so the slots
    // stamped for the first time, summed, are the stamps not 0, without a
    // walk of all 2^21 (8 MiB) on the present's thread.
    let ever = s(4);
    let t = victory_shader::emit::texture_feedback_counts();
    tracing::info!(
        frame,
        read = s(0) - READ.swap(s(0), Ordering::Relaxed),
        skipped = s(2) - SKIPPED.swap(s(2), Ordering::Relaxed),
        bits = s(7),
        lag = s(6),
        sink = s(5),
        ever,
        recent = c(0),
        null = c(1),
        due = c(2),
        waiting = c(3),
        marked = t.marked,
        chosen = t.chosen,
        fetched = t.fetched,
        failed = t.failed,
        "texture feedback: read backs read and skipped since the last line, bits in the last read back (its lag in frames), \
         read backs with the sink set, slots ever seen read; of the last read back's slots (counted once since the last line): null, due, \
         due 10 frames or more; reads the translator marked, and left out (chosen by control flow or per lane, fetched, failed)"
    );
    let n = |k: usize| SEEN[k].swap(0, Ordering::Relaxed);
    let looked = n(SEEN_FRAMES_LOOKED).max(1) as f64;
    let (null, there) = (n(SEEN_NULL) as f64 / looked, n(SEEN_NULL_THERE) as f64 / looked);
    let g = |k: usize| SEEN[k].load(Ordering::Relaxed);
    tracing::info!(
        frame,
        null = format_args!("{null:.1}"),
        there = format_args!("{there:.1}"),
        now = g(SEEN_NULL_NOW),
        stuck = g(SEEN_STUCK),
        longest = n(SEEN_LONGEST),
        let_go = n(SEEN_LET_GO),
        let_go_keep_on = n(SEEN_LET_GO_KEPT_ON),
        gone = n(SEEN_GONE),
        kept = n(SEEN_KEPT),
        small = n(SEEN_SMALL),
        refused = n(SEEN_REFUSED),
        wanted_mb = n(SEEN_WANTED) >> 20,
        served_let_go = n(SEEN_TIER2),
        upgraded = n(SEEN_UPGRADED),
        upgrade_failed = n(SEEN_UPGRADE_FAILED),
        keep = ?seen_keep(),
        size = seen_size(),
        upgrade = seen_upgrade(),
        "texture feedback, slots seen read: null a frame (of them with memory there), now null with memory there, of them \
         null {STUCK_FRAMES} frames or more in a row (stuck), the longest such run in frames; since the last line: host copies \
         of slots seen read let go for room (with VICTORY_SEEN_KEEP on), slots seen read made null as the title unmapped their \
         memory, copies kept for being seen read, slots seen read made small, refused, the room they asked for, copies served \
         lately let go for them, copies made small made whole and tries that failed"
    );
    CENSUS_WANTED.store(true, Ordering::Relaxed);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stamps(n: usize) -> Vec<AtomicU32> {
        (0..n).map(|_| AtomicU32::new(0)).collect()
    }

    /// Every bit below the count is stamped with the frame plus one and
    /// listed; bits at and past the count (the sink) are only noted.
    #[test]
    fn stamp_takes_the_bits_below_the_count() {
        let sampled = stamps(256);
        // Bits 0, 5 and 63 of the first word, 64 + 2 and 64 + 63 (the
        // sink with a count of 127) of the second.
        let words = [1 | 1 << 5 | 1 << 63, 1 << 2 | 1 << 63, 0, 0];
        let mut recent = Vec::new();
        let got = stamp(&words, 127, 41, &sampled, &mut recent);
        assert_eq!(got, Stamped { set: 4, new: 4, sink: true });
        assert_eq!(recent, [0, 5, 63, 66]);
        for (i, v) in sampled.iter().enumerate() {
            let want = if recent.contains(&(i as u32)) { 42 } else { 0 };
            assert_eq!(v.load(Ordering::Relaxed), want, "slot {i}");
        }
        // Again a frame later: the same slots, none new, no sink.
        let mut again = Vec::new();
        let got = stamp(&[1, 0, 0, 0], 127, 42, &sampled, &mut again);
        assert_eq!(got, Stamped { set: 1, new: 0, sink: false });
        assert_eq!(again, [0]);
        assert_eq!(sampled[0].load(Ordering::Relaxed), 43);
        assert_eq!(sampled[5].load(Ordering::Relaxed), 42);
        // The slots stamped for the first time, summed over the reads, are
        // the stamps not 0 (the log line's slots ever seen read).
        let ever = sampled.iter().filter(|v| v.load(Ordering::Relaxed) != 0).count() as u64;
        assert_eq!(ever, 4 + got.new);
    }

    /// The real layout: the last of [`SEEN_BITS`] is the sink, the one
    /// before it a slot; words past the stamps' length are not read into
    /// them.
    #[test]
    fn stamp_leaves_the_sink_of_the_bits_out() {
        let sampled = stamps(SEEN_BITS as usize);
        let mut words = vec![0u64; (BYTES / 8) as usize];
        let last = words.len() - 1;
        words[last] = 1 << 63 | 1 << 62;
        let mut recent = Vec::new();
        let got = stamp(&words, SEEN_BITS - 1, 0, &sampled, &mut recent);
        assert_eq!(got, Stamped { set: 1, new: 1, sink: true });
        assert_eq!(recent, [SEEN_BITS - 2]);
        assert_eq!(sampled[SEEN_BITS as usize - 1].load(Ordering::Relaxed), 0);
        // Fewer stamps than bits: the rest counts as the sink.
        let few = stamps(64);
        let got = stamp(&[0, 1], 1000, 0, &few, &mut Vec::new());
        assert_eq!(got, Stamped { set: 0, new: 0, sink: true });
    }

    /// [`RECENT_MAX`] bounds the list, not the stamps.
    #[test]
    fn stamp_bounds_the_recent_list() {
        let n = RECENT_MAX + 640;
        let sampled = stamps(n);
        let words = vec![u64::MAX; n / 64];
        let mut recent = Vec::new();
        let got = stamp(&words, n as u32, 7, &sampled, &mut recent);
        assert_eq!(got.set, n as u64);
        assert_eq!(recent.len(), RECENT_MAX);
        assert!(sampled.iter().all(|v| v.load(Ordering::Relaxed) == 8));
    }

    /// A stamp counts within the window for the frames after its copy, up
    /// to and not including `frames` of them; 0 never does.
    #[test]
    fn a_stamp_is_within_the_frames_after_its_copy() {
        // The copy of frame 100 (stamp 101).
        assert!(within(101, 100, 8));
        assert!(within(101, 107, 8));
        assert!(!within(101, 108, 8));
        assert!(within(101, 100, 1));
        assert!(!within(101, 101, 1));
        assert!(!within(0, 0, 8));
        assert!(!within(0, 5, u64::MAX));
        assert!(!within(101, 100, 0));
    }

    /// A slot seen null with memory there runs from the frame it was first
    /// found so; one without memory, or not null any more, leaves the runs.
    #[test]
    fn null_runs_count_frames_in_a_row() {
        let mut since = std::collections::HashMap::new();
        assert_eq!(runs(&mut since, 10, &[(1, true), (2, false), (3, true)]), (0, 1));
        assert_eq!(since.len(), 2);
        assert_eq!(runs(&mut since, 11, &[(1, true), (3, true)]), (0, 2));
        // Slot 3 made: its run ends; slot 1 null a third frame: stuck.
        assert_eq!(runs(&mut since, 12, &[(1, true), (4, true)]), (1, 3));
        assert_eq!(since.get(&1), Some(&10));
        assert_eq!(since.get(&3), None);
        // Slot 1's memory went: not counted, and its run starts again.
        assert_eq!(runs(&mut since, 13, &[(1, false), (4, true)]), (0, 2));
        assert_eq!(runs(&mut since, 14, &[(1, true)]), (0, 1));
        assert_eq!(runs(&mut since, 15, &[]), (0, 0));
        assert!(since.is_empty());
    }

    /// A copy goes to a free entry only; the entries read are those whose
    /// submission has finished, oldest copy first.
    #[test]
    fn ring_entries_are_given_and_read_by_their_submission() {
        assert_eq!(free_entry(&[None, None, None]), Some(0));
        assert_eq!(free_entry(&[Some(9), None, Some(3)]), Some(1));
        // Finished but not read: not given again.
        assert_eq!(free_entry(&[Some(0), Some(2), Some(5)]), None);
        // Tag 0: waited for, so read at once.
        let entries = [(Some(12), 3), (Some(0), 5), (Some(10), 2)];
        assert_eq!(readable(&entries, 10), [2, 1]);
        assert_eq!(readable(&entries, 12), [2, 0, 1]);
        assert_eq!(readable(&entries, 9), [1]);
        assert!(readable(&[(None, 1), (None, 0)], u64::MAX).is_empty());
    }
}
