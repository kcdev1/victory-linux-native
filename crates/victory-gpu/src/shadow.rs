//! Host copies of title buffers (decision 0007, step 3 and "Copies of title
//! memory"). Title buffers are title memory, which the host GPU cannot
//! read, so a buffer a draw uses gets a persistent host buffer of its size
//! on first use (system memory shaders may also write), and the ranges each
//! submission reads (vertex, index and constant data, buffer views) are
//! brought up to date from title memory before it runs: the 64 KiB pages
//! the title wrote since they were last copied ([`crate::watch`]: write
//! watching, or read-only guards on physical-page views), all of it where
//! neither works. A title GPU address inside the buffer is the same offset
//! in its copy. Ranges shaders write go back to title memory after the
//! submission ([`Shadow::gpu_writes`]).
//!
//! shortcut: only the ranges draws are known to read are brought up to
//! date (vertex and index buffer views, constant buffers in tables, root
//! descriptors, buffer views in tables); buffers read through directly
//! indexed heaps keep what their first use copied.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

use crate::host::{HostList, host};
use crate::watch::PAGE;

/// A title buffer's host copy.
pub(crate) struct Shadow {
    pub(crate) buffer: ID3D12Resource,
    data: *mut u8,
    gpu: u64,
    /// Where the title buffer starts and how long it is.
    start: u64,
    len: u64,
    /// Per page of title memory from `start`'s on: what the copy holds of
    /// it, by the write-watch asking after which it took it ([`Held`]).
    copied: Mutex<Vec<Held>>,
    /// Whether the memory is write-watched: unknown, yes, no.
    watched: AtomicU8,
    /// Ranges shaders of a submission not yet copied back may be writing:
    /// title memory there is older than the copy.
    pending: Mutex<Vec<(usize, usize)>>,
    /// With [`relay`]: how many submissions not yet copied back declared
    /// each range of `pending` ([`Flights`]). Locked inside `pending`'s
    /// lock.
    flights: Mutex<Flights>,
    /// The copy's bytes before the submission ran, for the ranges its
    /// shaders write (`pending`), each at its offset in the copy: what the
    /// GPU wrote differs. Room for the whole copy; only those ranges' bytes
    /// are set (and read).
    before: Mutex<Option<Vec<u8>>>,
    /// With snapshots kept ([`keeps`]): which 64 KiB pieces of the snapshot
    /// hold the copy's bytes as they are now, and whether the snapshot is
    /// counted in [`KEPT_BYTES`].
    kept: Mutex<(Vec<bool>, bool)>,
    /// When the copy was last asked for (`crate::host::moment`): a window
    /// outside buffers nothing asked for in a while, and nothing holds, is
    /// let go ([`let_go_idle`]).
    used: AtomicU64,
    /// The lowest and highest title address asked for in the copy (a
    /// window is 4 MiB whatever was asked: measured for the memory line).
    asked: [AtomicU64; 2],
    /// Asks for the copy that gave no length (root views: they read from
    /// their address to the copy's end, whatever lies there).
    unsized_asks: AtomicU64,
    /// A number no other copy has had. Its address is no name for a copy:
    /// one let go and another made may share it.
    id: u64,
    /// With [`cards`], for a big title buffer: `buffer` is in the card's
    /// own memory, and this is the rest of the copy.
    card: Option<Card>,
    /// A window of title memory outside buffers, not a title buffer's copy.
    window: bool,
    /// The ranges of it lists brought up to date for their shaders (each a
    /// bind of the copy by a command): what the card placement of windows
    /// goes by ([`window_card_for`]).
    binds: AtomicU64,
    /// [`Shadow::binds`] at the last [`window_binds`].
    binds_seen: AtomicU64,
    /// When it was made, for its binds per second.
    made: std::time::Instant,
    /// With `crate::inplace`: not a copy at all. `buffer` is placed in a
    /// heap opened on the title memory itself, so shaders read and write
    /// the title's own bytes and nothing is copied either way. The heap,
    /// and the bytes from the buffer's first byte to `start` (the heap
    /// begins on a 64 KiB line; a title buffer need not).
    place: Option<(windows::Win32::Graphics::Direct3D12::ID3D12Heap, u64)>,
    /// Whether shader writes were ever declared for the copy
    /// ([`Shadow::gpu_writes`], [`Shadow::writing`]): a fill of upload
    /// memory from such a copy in the card's memory may be done on the
    /// card (`crate::host::settle_order`, [`Shadow::fill_eligible`]).
    declared_ever: AtomicBool,
}

/// What a copy in the card's memory ([`cards`]) has beside the buffer
/// shaders see.
struct Card {
    /// The CPU's side, in the PC's memory: what `data` maps. Title memory
    /// is copied into it as into any copy, and what changed in it goes to
    /// the card's side before the next submission.
    staging: ID3D12Resource,
    /// The card side's bytes as they were when the submission's shaders
    /// started, in the card's memory too: made when shader writes are
    /// first declared for the copy, and compared with the card's side, on
    /// the card, after each submission that declares some.
    before: Mutex<Option<ID3D12Resource>>,
    /// Offsets of the copy whose bytes changed on the CPU's side and have
    /// not gone to the card's side yet.
    dirty: Mutex<Vec<(usize, usize)>>,
    /// With [`relay`]: the offsets that went from `dirty` to the card's
    /// side, each with the number of the send that took it
    /// ([`card_dirty`]), kept until a fetch sent after it has been merged.
    /// Locked inside `dirty`'s lock.
    sent: Mutex<Vec<(usize, usize, u64)>>,
    /// The buffers' bytes (the title buffer's, rounded up to 64 KiB).
    size: u64,
}

/// Whether the host copies of big title buffers are in the card's own
/// memory (on by default since run 75 showed it holds: the BVH skinning
/// list went from 50.5 to 4.5 ms on the card; `VICTORY_CARD_BUFFERS=0`
/// keeps every copy in the PC's memory, as before. Read when a copy is
/// made, so it takes a fresh start).
///
/// Every host copy was a buffer in the PC's memory that the card reads
/// and writes over the bus, so that our code can fill it and compare it.
/// The title's shaders read almost all their buffer data from a few big
/// title buffers (in the gameplay frame of run 69, 190-330 MB of distinct
/// ranges of the 174 MB heap per list against 0-13 MB elsewhere), and a
/// skinning dispatch of ONE group of 32 threads took 1.8 ms on the card
/// (run 70): the time of some 170 loads one after the other, not of the
/// arithmetic.
///
/// With the switch, a title buffer of [`card_limits`]' size or more has two
/// sides. Shaders see `Shadow::buffer`, in the card's memory. The CPU's
/// side (`Card::staging`, what `Shadow::data` maps) takes title memory as
/// before, and the ranges that changed in it are copied to the card's side
/// before each submission (`Host::card_before`). What shaders wrote is
/// found on the card: after the submission's lists a compute pass of ours
/// compares each declared range, by 64 KiB piece, with the card side's
/// bytes from before (`Card::before`), and only the pieces that differ are
/// fetched and merged into title memory, byte by byte as
/// [`Shadow::copy_back`] does (`Host::card_back`, [`Shadow::card_merge`]).
/// No snapshot is taken and nothing is compared on the CPU for such a copy.
///
/// What it assumes is what [`keeps`] assumes: shaders write a copy only in
/// ranges declared as written. A write outside them is seen by later
/// shaders, as before, and goes back to the title the next time a declared
/// range holds its piece (before: never).
///
/// Linux: off unless `VICTORY_CARD_BUFFERS` is set to something other than
/// 0. The compare had no shader there until it was emitted as DXIL
/// (`victory_shader::emit::ours`), and they take up to [`card_limits`]'
/// 1,024 MB of the card's memory (512 MB before fxceless c96b4f2b; twice
/// for copies shaders write), memory this route's runs have filled before
/// (the launcher sets the switch, and `crate::vram` takes their bytes, or
/// the room it keeps for them, `crate::vram::reserve`, off the texture
/// cap).
pub(crate) fn cards() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| match std::env::var_os("VICTORY_CARD_BUFFERS") {
        Some(v) => v != "0",
        None => cfg!(windows),
    })
}

/// The smallest title buffer whose copy goes to the card's memory, and the
/// most bytes of such copies (their "before" twins not counted: a copy
/// shaders write takes its size twice), both in bytes:
/// `VICTORY_CARD_BUFFERS_MIN_MB` (1) and `VICTORY_CARD_BUFFERS_MB` (1,024).
/// Run 69's gameplay has ten title buffers of 16 MiB or more, 494 MB, and
/// 1,650 MB of the card's budget free.
fn card_limits() -> (u64, u64) {
    static LIMITS: std::sync::OnceLock<(u64, u64)> = std::sync::OnceLock::new();
    *LIMITS.get_or_init(|| {
        let mb = |name: &str, default: u64| {
            std::env::var(name).ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(default) << 20
        };
        // From 1 MiB up and 1,024 MB in all by default (it was 16 and 512):
        // the shader writes of the smaller buffers are then found by the
        // card's hashes too, and with that the first room's walls were
        // drawn in every run.
        (mb("VICTORY_CARD_BUFFERS_MIN_MB", 1).max(1 << 20), mb("VICTORY_CARD_BUFFERS_MB", 1024))
    })
}

/// Bytes alive of copies' card sides, and of their "before" twins.
static CARD_BYTES: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// The copies in the card's memory.
static CARDED: Mutex<Vec<std::sync::Weak<Shadow>>> = Mutex::new(Vec::new());

/// Since the last frame line: bytes copied to card sides and the ranges
/// they were; pieces compared on the card, pieces fetched and their
/// bytes; the waits for the card the fetches added and their microseconds.
pub(crate) static CARD_STATS: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];

/// Binds ([`Shadow::binds`]) of the windows alive: on the card and not,
/// since the last call (counts taken), and the bytes of the five windows
/// in the PC's memory bound most, with their binds.
pub(crate) fn window_binds() -> (u64, u64, Vec<(u64, u64, u64)>) {
    let map = LOOSE.lock().unwrap_or_else(|e| e.into_inner());
    let (mut on, mut off) = (0, 0);
    let mut cold: Vec<(u64, u64, u64)> = Vec::new();
    for s in map.values() {
        let n = s.binds.load(Ordering::Relaxed);
        let last = s.binds_seen.swap(n, Ordering::Relaxed);
        let since = n.saturating_sub(last);
        if s.card.is_some() {
            on += since;
        } else {
            off += since;
            cold.push((since, s.start, s.len));
        }
    }
    cold.sort_unstable_by(|a, b| b.cmp(a));
    cold.truncate(5);
    (on, off, cold)
}

/// [`CARD_STATS`], taken; then the copies in the card's memory, their
/// bytes and their "before" twins' bytes; then of the bytes, title
/// buffers' and windows'.
pub(crate) fn card_stats() -> [u64; 12] {
    let mut out = [0u64; 12];
    for (i, stat) in CARD_STATS.iter().enumerate() {
        out[i] = stat.swap(0, Ordering::Relaxed);
    }
    out[7] = CARDED.lock().unwrap_or_else(|e| e.into_inner()).iter().filter(|w| w.strong_count() > 0).count() as u64;
    out[10] = CARD_BYTES[0].load(Ordering::Relaxed);
    out[11] = WINDOW_CARD_BYTES.load(Ordering::Relaxed);
    out[8] = out[10] + out[11];
    out[9] = CARD_BYTES[1].load(Ordering::Relaxed);
    out
}

/// The bytes of the hashes kept on the card for a copy of `size` bytes: 16
/// for each 64 KiB piece (a copy that does not start on a piece boundary
/// has one piece more).
pub(crate) fn card_hash_bytes(size: u64) -> u64 {
    (size / PIECE as u64 + 2) * 16
}

/// A buffer of `size` bytes in the card's memory for a title buffer's
/// copy, if the copy is to be there: [`cards`] is on, the size is within
/// [`card_limits`] and below 1 GiB (the compare counts in 32 bits), and the
/// host has what it takes (`Host::card_ready`).
fn card_for(size: u64) -> Option<ID3D12Resource> {
    if !cards() {
        return None;
    }
    let (least, most) = card_limits();
    // Smaller ones are not meant for the card: not counted as refused.
    if size < least {
        return None;
    }
    if size >= 1 << 30 {
        return refuse(REFUSED_BUFFER, Refusal::Size, size);
    }
    let host = host()?;
    if !host.card_ready() {
        return refuse(REFUSED_BUFFER, Refusal::NotReady, size);
    }
    // Only while the card has room (`card_room`). Copies are made when the
    // world loads; the texture queue's own rule (`resource::room`: nine
    // tenths of the budget) counts them, so the card's use stays where it
    // was and the textures' share shrinks by the copies' bytes, at most
    // `card_limits`' second number.
    if !card_room(host, size) {
        return refuse(REFUSED_BUFFER, Refusal::Room, size);
    }
    if CARD_BYTES[0].fetch_add(size, Ordering::Relaxed) + size > most {
        CARD_BYTES[0].fetch_sub(size, Ordering::Relaxed);
        return refuse(REFUSED_BUFFER, Refusal::Limit, size);
    }
    let buffer = host.uav_buffer(size);
    if buffer.is_none() {
        CARD_BYTES[0].fetch_sub(size, Ordering::Relaxed);
        return refuse(REFUSED_BUFFER, Refusal::NotMade, size);
    }
    buffer
}

/// Why a copy did not go to the card's memory ([`CARD_REFUSED`]).
#[derive(Clone, Copy)]
enum Refusal {
    /// No room on the card (`card_room`).
    Room,
    /// Its kind's own limit taken ([`card_limits`], [`window_card_most`]
    /// and [`window_may_take`]).
    Limit,
    /// Too big for the compare (1 GiB or more).
    Size,
    /// The host's work for card copies not made (`Host::card_ready`).
    NotReady,
    /// The buffer on the card not made (`Host::uav_buffer`).
    NotMade,
}

/// [`CARD_REFUSED`]'s rows: title buffers' copies, windows'.
const REFUSED_BUFFER: usize = 0;
const REFUSED_WINDOW: usize = 1;

/// Copies that did not go to the card's memory since the start, for title
/// buffers ([`card_for`]) and windows ([`window_card_for`]): a count for
/// each [`Refusal`], then their bytes.
static CARD_REFUSED: [[AtomicU64; 10]; 2] = [const { [const { AtomicU64::new(0) }; 10] }; 2];

/// Counts a refusal; `None`, for the caller to return.
fn refuse(kind: usize, why: Refusal, size: u64) -> Option<ID3D12Resource> {
    CARD_REFUSED[kind][why as usize].fetch_add(1, Ordering::Relaxed);
    CARD_REFUSED[kind][5 + why as usize].fetch_add(size, Ordering::Relaxed);
    None
}

/// For the line of copies in the card's memory: the refusals since the
/// start ([`CARD_REFUSED`]), title buffers' then windows'.
pub(crate) fn card_refusals() -> String {
    let text = |kind: usize| {
        let r = CARD_REFUSED[kind].each_ref().map(|a| a.load(Ordering::Relaxed));
        refusal_text(&r)
    };
    format!("buffers {}; windows {}", text(REFUSED_BUFFER), text(REFUSED_WINDOW))
}

/// One kind's refusals as text: counts then bytes, by [`Refusal`]. Pure,
/// for testing.
fn refusal_text(r: &[u64; 10]) -> String {
    format!(
        "{} for room ({} MB), {} at their limit ({} MB), {} too big ({} MB), {} with the card not ready, {} not made",
        r[Refusal::Room as usize],
        r[5 + Refusal::Room as usize] >> 20,
        r[Refusal::Limit as usize],
        r[5 + Refusal::Limit as usize] >> 20,
        r[Refusal::Size as usize],
        r[5 + Refusal::Size as usize] >> 20,
        r[Refusal::NotReady as usize],
        r[Refusal::NotMade as usize],
    )
}

/// The most bytes of windows outside buffers whose copies go to the card's
/// memory (`VICTORY_CARD_WINDOWS_MB`; 0, the default, none).
///
/// Windows are two thirds of the PC memory the card shares (run 104: 861
/// windows, 3,552 MB of 5,400), and every draw that takes vertices, indices
/// or constants from the title's own allocator reads them over the bus.
/// Shaders write none of them (run 91: "0.0 MB compared in 0 ranges of
/// windows"), so a window on the card needs only what a card copy has
/// already: the CPU's side takes title memory as before, and what changed
/// in it goes up before each submission. No hashes, no compare, no fetch,
/// unless a shader does declare a write to it one day.
///
/// A window goes to the card while there is room under this number and
/// while the card has room, as title buffers do (`card_for`, `card_room`):
/// with `crate::vram::reserve` in the room kept for copies; without it
/// while a fifth of the card's budget is free, so that once textures have
/// filled the card later windows stay where they are. The CPU's side stays in the PC's
/// memory, so the memory shared with the card does not shrink by this
/// alone; what moves is what shaders read.
fn window_card_most() -> u64 {
    static MOST: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MOST.get_or_init(|| {
        std::env::var("VICTORY_CARD_WINDOWS_MB").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(0) << 20
    })
}

/// Bytes alive of windows' card sides ([`window_card_most`]).
static WINDOW_CARD_BYTES: AtomicU64 = AtomicU64::new(0);

/// The most bytes copies of title memory may take of the card's memory:
/// [`card_limits`]' second number and [`window_card_most`] (their hashes
/// not counted). What `crate::vram::reserve` keeps for them by default.
pub(crate) fn card_most() -> u64 {
    if !cards() {
        return 0;
    }
    card_limits().1 + window_card_most()
}

/// Whether the card has room for a copy of `size` bytes. With
/// `crate::vram::reserve` (Linux, on by default) the copies have room kept
/// for them ahead of textures, and take it while the textures and the
/// copies stay under the cap (`crate::vram::copy_fits`). Without it, as
/// before: with this copy on it, a fifth of the budget the system gives us
/// must still be free. Copies were made when the world loads, before the
/// textures filled the card; since the textures picked by index are
/// uploaded while it loads, they had filled it by then.
fn card_room(host: &crate::host::Host, size: u64) -> bool {
    if let Some(fits) = crate::vram::copy_room(size) {
        return fits;
    }
    !host.video_memory().is_some_and(|[budget, used, ..]| used + size > budget / 10 * 8)
}

/// Bytes alive in the card's memory for copies of title memory there:
/// buffers' and windows' card sides and the buffers' hashes. The texture
/// cap (`crate::vram`) counts them.
pub(crate) fn card_bytes() -> u64 {
    CARD_BYTES[0].load(Ordering::Relaxed) + CARD_BYTES[1].load(Ordering::Relaxed) + WINDOW_CARD_BYTES.load(Ordering::Relaxed)
}

/// The binds per second ([`Shadow::binds`]) of the windows let go so far,
/// by (start, length): what a window made again at the same place had.
static BIND_HISTORY: Mutex<Option<std::collections::HashMap<(u64, u64), u64>>> = Mutex::new(None);

/// Binds per second from which a window made again goes to the card ahead
/// of others (`VICTORY_CARD_HOT_BINDS`, e.g. 30 for several a frame).
/// Zero (the default) lets windows use the full cap in allocation order.
fn hot_binds() -> u64 {
    static HOT: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *HOT.get_or_init(|| {
        std::env::var("VICTORY_CARD_HOT_BINDS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0)
    })
}

/// Whether a window of `bytes` may take card room now, with `used` bytes of
/// windows on the card of `most`: one with no history, or a cold one, only
/// in the first half of the room; a hot one ([`hot_binds`]) in all of it.
/// So the windows made first (at the world's load, whatever they hold) no
/// longer take all the room, and the ones commands bind most get the rest
/// when they are made again. Pure, for testing.
fn window_may_take(rate: Option<u64>, used: u64, bytes: u64, most: u64, hot: u64) -> bool {
    let room = if hot == 0 || rate.is_some_and(|r| r >= hot) { most } else { most / 2 };
    used + bytes <= room
}

/// A buffer in the card's memory for a window of `size` bytes at `start`,
/// if it is to be there ([`window_card_most`], [`window_may_take`]).
fn window_card_for(start: u64, size: u64) -> Option<ID3D12Resource> {
    let most = window_card_most();
    if most == 0 || !cards() {
        return None;
    }
    let hot = hot_binds();
    let rate = if hot == 0 {
        None
    } else {
        BIND_HISTORY
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .and_then(|h| h.get(&(start, size)).copied())
    };
    if !window_may_take(rate, WINDOW_CARD_BYTES.load(Ordering::Relaxed), size, most, hot) {
        return refuse(REFUSED_WINDOW, Refusal::Limit, size);
    }
    let host = host()?;
    if !host.card_ready() {
        return refuse(REFUSED_WINDOW, Refusal::NotReady, size);
    }
    if !card_room(host, size) {
        return refuse(REFUSED_WINDOW, Refusal::Room, size);
    }
    if WINDOW_CARD_BYTES.fetch_add(size, Ordering::Relaxed) + size > most {
        WINDOW_CARD_BYTES.fetch_sub(size, Ordering::Relaxed);
        return refuse(REFUSED_WINDOW, Refusal::Limit, size);
    }
    let buffer = host.uav_buffer(size);
    if buffer.is_none() {
        WINDOW_CARD_BYTES.fetch_sub(size, Ordering::Relaxed);
        return refuse(REFUSED_WINDOW, Refusal::NotMade, size);
    }
    buffer
}

/// The copies in the card's memory whose CPU side changed since they were
/// last asked: each with the changed offsets, in order and joined where
/// they touch. The ranges are taken: the caller copies them to the card's
/// side (`Host::card_before`).
///
/// With [`relay`], `sent_as` is the number of the send that takes them
/// (`crate::host`'s order of the queue): each range is noted with it, in
/// the same lock that took it, so that a merge of pieces fetched before
/// that send knows the card did not hold these bytes yet
/// ([`Shadow::card_merge_relay`]). Notes of sends that every fetch still to
/// be merged came after are dropped.
pub(crate) fn card_dirty(sent_as: u64) -> Vec<(Arc<Shadow>, Vec<(usize, usize)>)> {
    let mut out = Vec::new();
    let mut carded = CARDED.lock().unwrap_or_else(|e| e.into_inner());
    let fetched = RELAY_FETCHED.load(Ordering::Acquire);
    carded.retain(|weak| {
        let Some(shadow) = weak.upgrade() else {
            return false;
        };
        let ranges = shadow
            .card
            .as_ref()
            .map(|c| {
                let mut dirty = c.dirty.lock().unwrap_or_else(|e| e.into_inner());
                let ranges = std::mem::take(&mut *dirty);
                if relay() {
                    let mut sent = c.sent.lock().unwrap_or_else(|e| e.into_inner());
                    sent.retain(|s| s.2 > fetched);
                    sent.extend(ranges.iter().map(|&(a, b)| (a, b, sent_as)));
                }
                ranges
            })
            .unwrap_or_default();
        if !ranges.is_empty() {
            out.push((shadow, joined(ranges)));
        }
        true
    });
    out
}

/// Ranges in order, those that overlap or touch as one.
fn joined(mut ranges: Vec<(usize, usize)>) -> Vec<(usize, usize)> {
    ranges.sort_unstable();
    let mut out: Vec<(usize, usize)> = Vec::with_capacity(ranges.len());
    for (from, to) in ranges {
        match out.last_mut() {
            Some(last) if from <= last.1 => last.1 = last.1.max(to),
            _ => out.push((from, to)),
        }
    }
    out
}

/// Runs of pieces to hash again (`Host::card_before`), those that overlap
/// or touch as one, in order: every piece of `runs` is in the result once
/// and no other piece is. Ranges sent up lie close together (514 a frame
/// for 87 MB in run 102), and each had a pass of its own over its pieces,
/// so a piece that held several ranges was hashed once for each.
pub(crate) fn joined_piece_runs(mut runs: Vec<CardSpan>) -> Vec<CardSpan> {
    runs.sort_unstable_by_key(|r| r.first);
    let mut out: Vec<CardSpan> = Vec::with_capacity(runs.len());
    for run in runs {
        match out.last_mut() {
            Some(last) if run.first <= last.first + last.pieces => {
                last.pieces = last.pieces.max(run.first + run.pieces - last.first);
                last.to = last.to.max(run.to);
            }
            _ => out.push(run),
        }
    }
    out
}

/// A declared range of a copy in the card's memory, as the compare on the
/// card takes it: its offsets in the copy, its first 64 KiB piece (pieces
/// are cut at multiples of 64 KiB of title memory; piece 0 holds offset
/// 0), how many pieces hold it, and where the copy starts in piece 0.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CardSpan {
    pub(crate) from: u32,
    pub(crate) to: u32,
    pub(crate) first: u32,
    pub(crate) pieces: u32,
    pub(crate) skew: u32,
}

/// [`CardSpan`] for offsets `[from, to)` (`from < to`) of a copy of title
/// memory from `start` on.
fn card_span_of(start: usize, from: usize, to: usize) -> CardSpan {
    let pieces = pieces_of(start, from, to);
    CardSpan {
        from: from as u32,
        to: to as u32,
        first: pieces.start as u32,
        pieces: pieces.len() as u32,
        skew: (start % PIECE) as u32,
    }
}

/// The offsets of piece `i` of `span` that lie in the span, for a copy of
/// `len` bytes of title memory from `start` on: what is fetched and merged
/// of a piece the compare found differing.
fn card_piece_of(start: usize, len: usize, span: &CardSpan, i: u32) -> (usize, usize) {
    let (lo, hi) = piece_at(start, len, (span.first + i) as usize);
    (lo.max(span.from as usize), hi.min(span.to as usize))
}

#[cfg(test)]
mod card_tests {
    use super::{CardSpan, PIECE, card_piece_of, card_span_of, joined, joined_piece_runs, overlaps_other};

    /// A card copy's destination is free of aliases if no copy but its
    /// own holds a byte of it; ranges are half open.
    #[test]
    fn another_copy_over_a_destination_is_an_alias() {
        let spans = [(100u64, 200u64, 1u64), (150, 400, 2), (1000, 1100, 3)];
        assert!(overlaps_other(spans.into_iter(), 120, 130, 2), "copy 1 holds it");
        assert!(!overlaps_other(spans.into_iter(), 120, 130, 1), "only its own");
        assert!(!overlaps_other(spans.into_iter(), 200, 400, 2), "copy 1 ends where it starts");
        assert!(overlaps_other(spans.into_iter(), 199, 400, 2));
        assert!(overlaps_other(spans.into_iter(), 200, 400, 1), "copy 2 holds 200..400");
        assert!(!overlaps_other(spans.into_iter(), 400, 1000, 9), "between them");
        assert!(!overlaps_other(spans.into_iter(), 1050, 1060, 3));
        assert!(overlaps_other(spans.into_iter(), 1099, 1101, 9), "a window over it");
        assert!(!overlaps_other(std::iter::empty(), 0, u64::MAX, 1));
    }

    /// Joined runs hold every piece of the runs given, once, and no other.
    #[test]
    fn piece_runs_join_without_losing_or_adding_pieces() {
        let run = |first: u32, pieces: u32| CardSpan {
            from: first * 65536,
            to: (first + pieces) * 65536,
            first,
            pieces,
            skew: 7,
        };
        let runs = vec![run(40, 1), run(3, 2), run(4, 1), run(5, 3), run(40, 1), run(9, 1), run(41, 2), run(100, 1)];
        let mut wanted: Vec<u32> = runs.iter().flat_map(|r| r.first..r.first + r.pieces).collect();
        wanted.sort_unstable();
        wanted.dedup();
        let joined = joined_piece_runs(runs);
        let got: Vec<u32> = joined.iter().flat_map(|r| r.first..r.first + r.pieces).collect();
        assert_eq!(got, wanted);
        assert_eq!(joined.iter().map(|r| (r.first, r.pieces)).collect::<Vec<_>>(), [(3, 5), (9, 1), (40, 3), (100, 1)]);
        assert!(joined.iter().all(|r| r.skew == 7));
        assert!(joined_piece_runs(Vec::new()).is_empty());
    }

    /// The offsets the compare's shader takes for a piece (`CARD_COMPARE`
    /// in host.rs), before it widens them to 16 bytes.
    fn shader_piece(span: &CardSpan, i: u32) -> (u32, u32) {
        let piece = span.first + i;
        let lo = piece * 65536;
        let lo = if lo > span.skew { lo - span.skew } else { 0 };
        let hi = (piece + 1) * 65536 - span.skew;
        (lo.max(span.from), hi.min(span.to))
    }

    /// The pieces of a span cover it without gaps, and the shader's
    /// arithmetic names the same bytes as ours.
    #[test]
    fn the_shader_and_the_merge_cut_the_same_pieces() {
        for start in [0usize, 4096, PIECE - 16, PIECE, 3 * PIECE + 0x1f00, 0xd_b790_df00] {
            let len = 5 * PIECE + 4096;
            for (from, to) in [(0, len), (0, 1), (16, PIECE), (PIECE - 4, PIECE + 4), (2 * PIECE, len), (12345, 4 * PIECE + 7)] {
                let span = card_span_of(start, from, to);
                let mut at = from;
                for i in 0..span.pieces {
                    let (lo, hi) = card_piece_of(start, len, &span, i);
                    assert_eq!(lo, at, "{start:#x} {from} {to} piece {i}");
                    assert!(hi > lo && hi - lo <= PIECE);
                    assert_eq!(shader_piece(&span, i), (lo as u32, hi as u32), "{start:#x} {from} {to} piece {i}");
                    at = hi;
                }
                assert_eq!(at, to, "{start:#x} {from} {to}");
            }
        }
    }

    /// The bytes the merge takes of a piece lie in the slot the gather
    /// copied the piece to (`card_gather_cs` copies the whole piece from
    /// its first byte rounded down to 16), at the offset the host reads.
    #[test]
    fn gathered_pieces_hold_the_bytes_the_merge_takes() {
        let slot = victory_shader::emit::ours::CARD_GATHER_SLOT as usize;
        for start in [0usize, 4096, 4100, PIECE - 16, PIECE - 3, PIECE, 3 * PIECE + 0x1f07, 0xd_b790_df00] {
            let len = 5 * PIECE + 4096;
            for (from, to) in [(0, len), (0, 1), (16, PIECE), (PIECE - 4, PIECE + 4), (2 * PIECE, len), (12345, 4 * PIECE + 7)] {
                let span = card_span_of(start, from, to);
                for i in 0..span.pieces {
                    let (lo, hi) = card_piece_of(start, len, &span, i);
                    let piece = span.first + i;
                    let whole = (piece * 65536).saturating_sub(span.skew) as usize;
                    let at = crate::host::gather_offset(piece, span.skew, lo);
                    assert_eq!(at, lo - (whole & !15), "{start:#x} {from} {to} piece {i}");
                    assert!(at + (hi - lo) <= slot, "{start:#x} {from} {to} piece {i}");
                    // With `VICTORY_CARD_GATHER_LOCAL`, a slot read lies in
                    // the bytes the check list copied.
                    for (rank, copied) in [(0u32, 1u32), (63, 64), (1023, 1024)] {
                        let end = rank as usize * slot + at + (hi - lo);
                        assert!(end as u64 <= crate::host::gather_copy_bytes(copied), "{start:#x} {from} {to} piece {i}");
                    }
                }
            }
        }
    }

    /// The refusals' text: counts and bytes by reason, in the line's order.
    #[test]
    fn refusals_are_told_by_reason() {
        use super::{Refusal, refusal_text};
        let mb = 1u64 << 20;
        let mut r = [0u64; 10];
        r[Refusal::Room as usize] = 3;
        r[5 + Refusal::Room as usize] = 48 * mb;
        r[Refusal::Limit as usize] = 1;
        r[5 + Refusal::Limit as usize] = 2 * mb;
        r[Refusal::NotReady as usize] = 2;
        assert_eq!(
            refusal_text(&r),
            "3 for room (48 MB), 1 at their limit (2 MB), 0 too big (0 MB), 2 with the card not ready, 0 not made"
        );
    }

    /// Windows with no history or a cold one take the first half of the
    /// card room for windows; hot ones all of it.
    #[test]
    fn hot_windows_get_the_second_half_of_the_room() {
        use super::window_may_take;
        let mb = 1u64 << 20;
        assert!(window_may_take(None, 0, 4 * mb, 512 * mb, 30));
        assert!(!window_may_take(None, 254 * mb, 4 * mb, 512 * mb, 30));
        assert!(!window_may_take(Some(29), 254 * mb, 4 * mb, 512 * mb, 30));
        assert!(window_may_take(Some(30), 254 * mb, 4 * mb, 512 * mb, 30));
        assert!(!window_may_take(Some(1000), 510 * mb, 4 * mb, 512 * mb, 30));
        assert!(window_may_take(None, 254 * mb, 4 * mb, 512 * mb, 0));
    }

    /// Changed ranges are joined where they overlap or touch, and only there.
    #[test]
    fn ranges_join_where_they_touch() {
        assert_eq!(joined(vec![(8, 12), (0, 4), (4, 6), (10, 20), (30, 31)]), [(0, 6), (8, 20), (30, 31)]);
        assert!(joined(Vec::new()).is_empty());
    }
}

/// Whether the copy-back of what shaders wrote runs on a thread of its own,
/// beside the submitting thread and outside the submission lock
/// (`VICTORY_RELAY=1` or `2`; off by default; not with kept snapshots,
/// [`keeps`]). `crate::host::relay` says what it does; here it changes
/// what a copy keeps:
///
/// - the ranges shaders may be writing are counted per submission
///   ([`Flights`]): a range two flights declared stays closed to refreshes
///   until both have been copied back;
/// - the merge of what the card wrote never stores into memory the card
///   may be writing ([`merge_piece`]): what it learns goes into title
///   memory and into the copy's reference (the snapshot, or the CPU's side
///   of a copy in the card's memory), under that reference's lock;
/// - what goes up to a copy in the card's memory is numbered
///   ([`card_dirty`]), so that a merge can tell the title's bytes the card
///   had not received from bytes the card wrote.
pub(crate) fn relay() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    // On by default (stage 2, `crate::host::relay_exact`); `VICTORY_RELAY=0`
    // turns it off, `=1` asks for the first stage.
    // The crate's own tests run without it unless they ask: several of
    // them look at title memory right after a submission, which the
    // relay's landing thread may still be writing.
    *ON.get_or_init(|| std::env::var("VICTORY_RELAY").map_or(!cfg!(test), |v| v == "1" || v == "2") && !keeps())
}

/// The submission being prepared (its number among those started): what
/// [`Shadow::writing`] counts a declared range for ([`Flights`]).
static PREPARED: AtomicU64 = AtomicU64::new(0);

/// A submission's preparing begins (`crate::host`, under the submission
/// lock).
pub(crate) fn preparing(number: u64) {
    PREPARED.store(number, Ordering::Relaxed);
}

/// With [`relay`]: the number of the last send of changed ranges to the
/// card (`crate::host`'s order of the queue) that every fetch still to be
/// merged came after. Notes of sends up to it are of no use any more.
static RELAY_FETCHED: AtomicU64 = AtomicU64::new(0);

/// A fetch sent after send `number` is the oldest one that may still be
/// merged ([`RELAY_FETCHED`]).
pub(crate) fn relay_fetched(number: u64) {
    RELAY_FETCHED.fetch_max(number, Ordering::AcqRel);
}

/// [`RELAY_FETCHED`] now: a merge of bytes that hold the sends up to
/// `number` only can tell the later ones apart if `number` is not below it.
pub(crate) fn relay_fetched_now() -> u64 {
    RELAY_FETCHED.load(Ordering::Acquire)
}

/// With [`relay`]: how many submissions that are not copied back yet
/// declared each range shaders may be writing (range, count, the last
/// submission that declared it).
///
/// Without it a range declared by two flights was one entry, and the end
/// of the first flight's copy-back removed it while the second was still
/// writing: the next refresh would have put title bytes over what the
/// second flight's shaders were writing.
#[derive(Default)]
struct Flights(Vec<((usize, usize), u32, u64)>);

impl Flights {
    /// Submission `number` declares `range`: counted once for it, however
    /// often it declares it.
    fn declare(&mut self, range: (usize, usize), number: u64) {
        match self.0.iter_mut().find(|f| f.0 == range) {
            Some(f) => {
                if f.2 != number {
                    f.1 += 1;
                    f.2 = number;
                }
            }
            None => self.0.push((range, 1, number)),
        }
    }

    /// One submission that declared `ranges` (each once) is copied back:
    /// the ranges no other submission still holds.
    fn done(&mut self, ranges: &[(usize, usize)]) -> Vec<(usize, usize)> {
        let mut free = Vec::new();
        for range in ranges {
            match self.0.iter().position(|f| f.0 == *range) {
                Some(at) => {
                    self.0[at].1 = self.0[at].1.saturating_sub(1);
                    if self.0[at].1 == 0 {
                        self.0.swap_remove(at);
                        free.push(*range);
                    }
                }
                // Not counted (declared before anything counted): free.
                None => free.push(*range),
            }
        }
        free
    }
}

/// The relay's merge of a stretch of a copy ([`relay`]). `now` is what the
/// card's memory holds, read once; `held` is the copy's reference for the
/// stretch (its snapshot, or the CPU's side of a copy in the card's
/// memory): what the card's memory held when it was last looked at;
/// `title` is title memory as just read. Every byte the card changed
/// (`now` differs from `held`) goes into `title` and into `held`; every
/// other byte of both stays as it is, so a byte the title wrote and the
/// card did not keeps the title's value. Whether `title` changed.
///
/// Nothing is stored into `now`'s source: the card may be writing it for a
/// later flight at this moment, and a store there, even of the value just
/// read, could undo that write. (The merge of a waited-for submission
/// stores every byte of a differing stretch back into the copy.)
///
/// The loop is `crate::simd`'s (32 bytes at a time where the processor
/// has AVX2).
pub(crate) fn merge_piece(now: &[u8], held: &mut [u8], title: &mut [u8]) -> bool {
    crate::simd::merge_piece(now, held, title)
}

/// As `merge_piece`, with complete GPU stores in the sorted ranges of
/// `owned`. Return the number of title bytes the equality test would miss.
fn merge_known_writes(now: &[u8], held: &mut [u8], title: &mut [u8], at: usize, owned: &[(usize, usize)]) -> (bool, usize) {
    let (mut changed, mut recovered, mut cursor) = (false, 0, 0);
    for &(a, b) in owned {
        let a = a.saturating_sub(at).max(cursor);
        let b = b.saturating_sub(at).min(now.len());
        if a >= b {
            continue;
        }
        changed |= merge_piece(&now[cursor..a], &mut held[cursor..a], &mut title[cursor..a]);
        for ((g, h), t) in now[a..b].iter().zip(&mut held[a..b]).zip(&mut title[a..b]) {
            recovered += usize::from(*t != *g && *h == *g);
            changed |= *t != *g;
            *t = *g;
            *h = *g;
        }
        cursor = b;
    }
    changed |= merge_piece(&now[cursor..], &mut held[cursor..], &mut title[cursor..]);
    (changed, recovered)
}

/// `[from, to)` without the ranges of `skip`, in order.
fn outside(from: usize, to: usize, mut skip: Vec<(usize, usize)>) -> Vec<(usize, usize)> {
    skip.sort_unstable();
    let mut out = Vec::new();
    let mut at = from;
    for (a, b) in skip {
        if b <= at {
            continue;
        }
        if a >= to {
            break;
        }
        if a > at {
            out.push((at, a));
        }
        at = at.max(b);
    }
    if at < to {
        out.push((at, to));
    }
    out
}

/// Keep only the part of each exact GPU write still owned by that write
/// at the snapshot. An intervening CPU upload ends ownership of its bytes.
fn owned_writes(
    writes: impl Iterator<Item = crate::gpu_write::Write>,
    from: usize,
    to: usize,
    fetched_after: u64,
    sent: &[(usize, usize, u64)],
) -> Vec<(usize, usize)> {
    let mut ranges = Vec::new();
    for write in writes {
        let (lo, hi) = (from.max(write.start), to.min(write.end));
        if lo < hi {
            let replaced = sent.iter()
                .filter(|&&(a, b, stamp)| a < hi && lo < b && write.sent_as < stamp && stamp <= fetched_after)
                .map(|&(a, b, _)| (a, b)).collect();
            ranges.extend(outside(lo, hi, replaced));
        }
    }
    ranges.sort_unstable();
    ranges
}

fn relay_merge_ranges(
    from: usize,
    to: usize,
    skip: Vec<(usize, usize)>,
    exact_only: bool,
    owned: &[(usize, usize)],
) -> Vec<(usize, usize)> {
    if exact_only {
        joined(owned.to_vec()).into_iter().flat_map(|(a, b)| outside(a, b, skip.clone())).collect()
    } else {
        outside(from, to, skip)
    }
}

/// Merge eligible spans and return only the spans that need to be committed.
/// The caller must leave gaps untouched in title memory. Its snapshot of
/// those bytes may be older than the CPU writes that own the gaps.
fn merge_relay_spans(
    gpu: &[u8],
    held: &mut [u8],
    title: &mut [u8],
    at: usize,
    ranges: &[(usize, usize)],
    owned: &[(usize, usize)],
) -> (Vec<(usize, usize)>, usize) {
    let mut changed = Vec::new();
    let mut recovered = 0;
    for &(a, b) in ranges {
        let span = a - at..b - at;
        let (wrote, equal) = merge_known_writes(&gpu[span.clone()], &mut held[span.clone()], &mut title[span], a, owned);
        if wrote {
            changed.push((a, b));
        }
        recovered += equal;
    }
    (changed, recovered)
}

#[cfg(test)]
mod relay_tests {
    use super::{Flights, changed_runs, merge_piece, outside};

    /// A range two flights declared is free only when both are done, in
    /// either order; a submission that declares it many times counts once.
    #[test]
    fn a_range_stays_closed_until_every_flight_that_declared_it_is_done() {
        let (a, b) = ((0x1000, 0x2000), (0x1800, 0x3000));
        let mut flights = Flights::default();
        for _ in 0..3 {
            flights.declare(a, 7);
        }
        flights.declare(b, 7);
        flights.declare(a, 8);
        // Flight 7 lands: `a` is still flight 8's, `b` was only flight 7's.
        assert_eq!(flights.done(&[a, b]), vec![b]);
        // Declared again meanwhile by a third.
        flights.declare(a, 9);
        assert_eq!(flights.done(&[a]), vec![]);
        assert_eq!(flights.done(&[a]), vec![a]);
        assert!(flights.0.is_empty());
        // The later flight first: the same.
        flights.declare(a, 1);
        flights.declare(a, 2);
        assert_eq!(flights.done(&[a]), vec![]);
        assert_eq!(flights.done(&[a]), vec![a]);
        // A range never counted is free at once.
        assert_eq!(flights.done(&[b]), vec![b]);
    }

    /// The merge moves exactly the bytes the card changed, into title
    /// memory and into the reference, and stores nothing else.
    #[test]
    fn the_merge_stores_only_what_the_card_changed() {
        let held0: Vec<u8> = (0..200u32).map(|i| (i * 5 + 1) as u8).collect();
        let mut now = held0.clone();
        for at in [0usize, 3, 4, 5, 64, 199] {
            now[at] ^= 0x33;
        }
        // The title wrote other bytes meanwhile, and one the card wrote too.
        let mut title = held0.clone();
        for at in [1usize, 5, 100] {
            title[at] = 0xee;
        }
        let title0 = title.clone();
        let mut held = held0.clone();
        assert!(merge_piece(&now, &mut held, &mut title));
        for at in 0..200 {
            if now[at] != held0[at] {
                assert_eq!((title[at], held[at]), (now[at], now[at]), "the card's byte at {at}");
            } else {
                assert_eq!((title[at], held[at]), (title0[at], held0[at]), "untouched at {at}");
            }
        }
        // Again with nothing new: nothing changes and nothing is reported.
        let (title1, held1) = (title.clone(), held.clone());
        assert!(!merge_piece(&now, &mut held, &mut title));
        assert_eq!((title, held), (title1, held1));
    }

    #[test]
    fn known_writes_recover_equal_gpu_bytes_only_in_the_written_range() {
        let now = [7, 8, 9, 10, 11, 12, 13, 14];
        let mut held = [7, 0, 9, 10, 11, 12, 13, 14];
        let mut title = [0, 0, 0, 0, 0, 0, 0, 3];
        let (changed, recovered) = super::merge_known_writes(&now, &mut held, &mut title, 32, &[(34, 37), (36, 38)]);
        assert!(changed);
        assert_eq!(recovered, 4);
        assert_eq!(title, [0, 8, 9, 10, 11, 12, 0, 3]);
        assert_eq!(held, now);
    }

    #[test]
    fn gpu_ownership_ends_where_a_later_upload_replaced_it() {
        let write = crate::gpu_write::Write { copy: 1, sent_as: 10, start: 20, end: 60 };
        let sent = [(23, 25, 10), (32, 36, 12), (45, 50, 15)];
        assert_eq!(super::owned_writes([write].into_iter(), 22, 56, 14, &sent), vec![(22, 32), (36, 56)]);
        assert_eq!(super::owned_writes([write].into_iter(), 22, 56, 15, &sent), vec![(22, 32), (36, 45), (50, 56)]);
    }

    #[test]
    fn an_unchanged_piece_only_copies_proved_stores_outside_pending_uploads() {
        let owned = [(22, 30), (27, 34), (42, 48)];
        let skip = vec![(29, 32), (45, 52)];
        assert_eq!(super::relay_merge_ranges(20, 60, skip, true, &owned), vec![(22, 29), (32, 34), (42, 45)]);
    }

    #[test]
    fn relay_commit_preserves_a_cpu_write_between_gpu_spans() {
        let gpu = [0, 10, 20, 30, 40, 50];
        let mut held = [0; 6];
        let mut snapshot = [0; 6];
        let ranges = super::relay_merge_ranges(41, 46, vec![(42, 44)], false, &[]);
        let (commits, recovered) = super::merge_relay_spans(&gpu, &mut held, &mut snapshot, 40, &ranges, &[]);
        assert_eq!(commits, [(41, 42), (44, 46)]);
        assert_eq!(recovered, 0);
        assert_eq!(held, [0, 10, 0, 0, 40, 50]);
        let mut live_title = [0, 0, 200, 201, 0, 0];
        for (a, b) in commits {
            live_title[a - 40..b - 40].copy_from_slice(&snapshot[a - 40..b - 40]);
        }
        assert_eq!(live_title, [0, 10, 200, 201, 40, 50]);
    }

    #[test]
    fn ranges_are_cut_out() {
        assert_eq!(outside(10, 50, vec![]), vec![(10, 50)]);
        assert_eq!(outside(10, 50, vec![(0, 10), (50, 60)]), vec![(10, 50)]);
        assert_eq!(outside(10, 50, vec![(30, 35), (0, 12), (34, 40), (48, 99)]), vec![(12, 30), (40, 48)]);
        assert_eq!(outside(10, 50, vec![(0, 99)]), vec![]);
    }

    /// A model of a copy in the PC's memory under the relay: the card
    /// writes `copy` directly; `snap` is the snapshot; `title` is title
    /// memory. Flight A and flight B declare overlapping ranges and both
    /// are in the air; the title's CPU writes in between and its bytes are
    /// put in beside the flights' (`merge_under_writes`: into the copy and
    /// the snapshot); A lands while B is still writing; then B lands.
    #[test]
    fn two_flights_overlapping_ranges_and_a_cpu_write_in_between() {
        const N: usize = 64;
        let base: Vec<u8> = (0..N as u32).map(|i| i as u8).collect();
        let (mut copy, mut title) = (base.clone(), base.clone());
        // A declares [0, 40), B declares [24, 64): each byte's snapshot is
        // taken when the first range that holds it is declared.
        let (a, b) = ((0usize, 40usize), (24usize, 64usize));
        let mut snap = base.clone();
        // The card runs A: writes 4..12 and 30..34.
        for at in (4..12).chain(30..34) {
            copy[at] = 0xa0;
        }
        // The title's CPU writes 8..10 (over A's bytes), 20 and 50, after
        // A's refresh: the next submission's preparing finds them against
        // the snapshot and puts them in, into the copy and the snapshot.
        for at in [8usize, 9, 20, 50] {
            title[at] = 0x77;
        }
        for (at, n) in changed_runs(&title, &snap) {
            copy[at..at + n].copy_from_slice(&title[at..at + n]);
            snap[at..at + n].copy_from_slice(&title[at..at + n]);
        }
        // The card starts B: it has written 32..36 so far, over A's 32..34.
        for at in 32..36 {
            copy[at] = 0xb0;
        }
        // A lands (B still on the card): its range is merged. The copy is
        // read once and not written.
        let seen = copy.clone();
        {
            let mut t = title[a.0..a.1].to_vec();
            assert!(merge_piece(&seen[a.0..a.1], &mut snap[a.0..a.1], &mut t));
            title[a.0..a.1].copy_from_slice(&t);
        }
        assert_eq!(copy, seen, "the merge stores nothing into the copy");
        // A's bytes are in title memory, except where the title wrote
        // after A's shaders did (8, 9: the title's); B's first bytes came
        // along; nothing of B's range beyond A's was touched.
        for at in (4..8).chain(10..12).chain(30..32) {
            assert_eq!(title[at], 0xa0, "A's byte at {at}");
        }
        assert_eq!((title[8], title[9], title[20], title[50]), (0x77, 0x77, 0x77, 0x77));
        for at in 32..36 {
            assert_eq!(title[at], 0xb0, "B's byte so far at {at}");
        }
        // The card finishes B: 36..44.
        for at in 36..44 {
            copy[at] = 0xb1;
        }
        // The title's CPU writes 40 after B's shader did: found against
        // the snapshot at the next preparing, which is before B lands.
        title[40] = 0x55;
        for (at, n) in changed_runs(&title[b.0..b.1], &snap[b.0..b.1]) {
            let at = at + b.0;
            copy[at..at + n].copy_from_slice(&title[at..at + n]);
            snap[at..at + n].copy_from_slice(&title[at..at + n]);
        }
        // B lands.
        let seen = copy.clone();
        {
            let mut t = title[b.0..b.1].to_vec();
            assert!(merge_piece(&seen[b.0..b.1], &mut snap[b.0..b.1], &mut t));
            title[b.0..b.1].copy_from_slice(&t);
        }
        // B's results are there, never replaced by A's older ones.
        for at in 32..36 {
            assert_eq!(title[at], 0xb0);
        }
        for at in (36..40).chain(41..44) {
            assert_eq!(title[at], 0xb1, "B's byte at {at}");
        }
        assert_eq!(title[40], 0x55, "the title wrote it last");
        // In the declared ranges the copy, the snapshot and title memory
        // now agree byte for byte: nothing is left to hand back, and
        // nothing was lost.
        assert_eq!(copy[a.0..b.1], title[a.0..b.1]);
        assert_eq!(snap[a.0..b.1], title[a.0..b.1]);
        // A third merge finds nothing.
        let mut t = title.clone();
        assert!(!merge_piece(&copy, &mut snap, &mut t));
    }

    /// A model of a copy in the card's memory under the relay: `card` is
    /// the card's side, `cpu` the CPU's side, `title` title memory. The
    /// title's changed bytes go into the CPU's side at once and up to the
    /// card with a later send; pieces fetched before that send must not
    /// take the card's older bytes there for something the card wrote.
    #[test]
    fn title_bytes_not_yet_on_the_card_are_not_taken_for_shader_writes() {
        const N: usize = 48;
        let base: Vec<u8> = (0..N as u32).map(|i| (i + 100) as u8).collect();
        let (mut card, mut cpu, mut title) = (base.clone(), base.clone(), base.clone());
        // Flight A's shaders write 10..14 on the card.
        for at in 10..14 {
            card[at] = 0xa0;
        }
        // The title's CPU writes 12 (over A's) and 30; the preparing of
        // the next submission puts both into the CPU's side and notes them
        // to go up (send 5). They are not on the card yet.
        title[12] = 0x77;
        title[30] = 0x78;
        let mut noted = Vec::new();
        for (at, n) in changed_runs(&title, &cpu) {
            cpu[at..at + n].copy_from_slice(&title[at..at + n]);
            noted.push((at, at + n, 5u64));
        }
        // A's pieces are fetched after send 4, before send 5: the fetch
        // holds A's bytes and the card's old bytes at 12 and 30.
        let fetched = card.clone();
        let fetched_after = 4u64;
        // Send 5 goes up behind it.
        for &(a, b, _) in &noted {
            card[a..b].copy_from_slice(&cpu[a..b]);
        }
        // The merge leaves out what went up after the fetch.
        let skip: Vec<(usize, usize)> = noted.iter().filter(|s| s.2 > fetched_after).map(|s| (s.0, s.1)).collect();
        let mut changed = false;
        for (a, b) in outside(0, N, skip) {
            let mut t = title[a..b].to_vec();
            changed |= merge_piece(&fetched[a..b], &mut cpu[a..b], &mut t);
            title[a..b].copy_from_slice(&t);
        }
        assert!(changed);
        // A's bytes arrived; the title's two writes stand, in title memory
        // and on both sides of the copy.
        for at in [10usize, 11, 13] {
            assert_eq!((title[at], cpu[at]), (0xa0, 0xa0));
        }
        assert_eq!((title[12], cpu[12], card[12]), (0x77, 0x77, 0x77));
        assert_eq!((title[30], cpu[30], card[30]), (0x78, 0x78, 0x78));
        assert_eq!(card, cpu);
        assert_eq!(card, title);
        // Without the leaving out, the card's old byte at 30 would have
        // been taken for a shader write and put over the title's.
        let mut wrong_title = title.clone();
        let mut wrong_cpu = cpu.clone();
        merge_piece(&fetched, &mut wrong_cpu, &mut wrong_title);
        assert_eq!(wrong_title[30], base[30]);
    }
}

/// Snapshot memory kept for reuse (already touched, so no page faults).
static POOL: Mutex<Vec<Vec<u8>>> = Mutex::new(Vec::new());

/// An empty buffer with room for `n` bytes, from the pool if it has one
/// of about that size: a small copy's snapshot took the 174 MB buffer kept
/// for the big heap's, which then got another, until eight of them were
/// reserved (1.4 GB in run 24).
fn pooled(n: usize) -> Vec<u8> {
    let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
    let most = n.saturating_mul(4).max(1 << 20);
    let fit = pool
        .iter()
        .enumerate()
        .filter(|(_, v)| v.capacity() >= n && v.capacity() <= most)
        .min_by_key(|(_, v)| v.capacity())
        .map(|(i, _)| i);
    let mut v = match fit {
        Some(i) => pool.swap_remove(i),
        None => Vec::with_capacity(n),
    };
    v.clear();
    v
}

/// Returns a snapshot buffer to the pool: at most 8 kept, the largest, and
/// of those the largest one and the next ones up to `KEPT` bytes in all.
fn give_back(v: Vec<u8>) {
    const KEPT: usize = 512 << 20;
    let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
    pool.push(v);
    pool.sort_by_key(|v| std::cmp::Reverse(v.capacity()));
    pool.truncate(8);
    let (mut seen, mut total) = (0, 0usize);
    pool.retain(|v| {
        seen += 1;
        total = total.saturating_add(v.capacity());
        seen == 1 || total <= KEPT
    });
}

const NOT_WATCHED: u8 = 2;

/// Where `a` and `b` (of one length) first differ (the loop is
/// `crate::simd`'s).
fn first_difference(a: &[u8], b: &[u8]) -> Option<usize> {
    crate::simd::first_difference(a, b)
}

/// Where `a` and `b` (of one length) last differ.
fn last_difference(a: &[u8], b: &[u8]) -> Option<usize> {
    crate::simd::last_difference(a, b)
}

#[cfg(test)]
mod difference_tests {
    use super::{first_difference, last_difference};

    /// The word-wise searches agree with the byte-wise ones they replace.
    #[test]
    fn differences_are_found_as_byte_by_byte() {
        let base: Vec<u8> = (0..61u32).map(|i| (i * 7 + 3) as u8).collect();
        let same = base.clone();
        assert_eq!(first_difference(&base, &same), None);
        assert_eq!(last_difference(&base, &same), None);
        for len in [0usize, 1, 7, 8, 9, 16, 23, 61] {
            for at in 0..len {
                for other in at..len {
                    let (a, mut b) = (&base[..len], base[..len].to_vec());
                    b[at] ^= 0x80;
                    b[other] ^= 0x01;
                    let first = a.iter().zip(&b).position(|(x, y)| x != y);
                    let last = a.iter().zip(&b).rposition(|(x, y)| x != y);
                    assert_eq!(first_difference(a, &b), first, "{len} {at} {other}");
                    assert_eq!(last_difference(a, &b), last, "{len} {at} {other}");
                }
            }
        }
    }
}

/// The unit shader writes are looked for and put back in.
const PIECE: usize = 64 << 10;

/// Copies `len` bytes, on several threads if they are many: a snapshot of
/// the world's big heap is 100-170 MB per submission, 2-4 GB a frame, and
/// one thread copies some 8 GB/s.
///
/// # Safety
/// Both ranges are valid for `len` bytes and do not overlap.
unsafe fn copy_wide(src: *const u8, dst: *mut u8, len: usize) {
    const PER_THREAD: usize = 16 << 20;
    let threads = (len / PER_THREAD).clamp(1, 6);
    if threads == 1 {
        // SAFETY: the caller's.
        unsafe { std::ptr::copy_nonoverlapping(src, dst, len) };
        return;
    }
    let (src, dst, each) = (src as usize, dst as usize, len.div_ceil(threads));
    std::thread::scope(|s| {
        for i in 0..threads {
            let at = (i * each).min(len);
            let n = each.min(len - at);
            s.spawn(move || {
                // SAFETY: a part of the caller's ranges.
                unsafe { std::ptr::copy_nonoverlapping((src + at) as *const u8, (dst + at) as *mut u8, n) };
            });
        }
    });
}

/// Whether the snapshots of a submission's shader-written ranges, and the
/// compare that finds what the shaders wrote, run on several threads
/// across ranges (`VICTORY_WIDE_BACK=1`; off by default).
///
/// Both ran range by range on the submitting thread, a range on several
/// threads only if it was 16 MiB or more. The ranges left on the CPU's side
/// since the big buffers went to the card are small and many: in run 86,
/// 7,024 declared ranges a frame, 375 MB of them compared after the card
/// ran in 563 pieces of work, none of 16 MiB: 51 ms a frame of snapshots
/// and 35 ms of comparing, one thread, bound by one core's memory speed.
///
/// With the switch a submission's snapshots are noted as it is prepared
/// and taken together when its refreshes are done, just before it goes to
/// the card ([`take_snapshots`]), and the compares of everything declared
/// run together after the card ([`find_all`]), both cut into pieces of
/// work of about 1 MiB for a few threads that are kept ([`wide`]). The
/// bytes taken and the bytes compared are the same ones: a range's bytes
/// cannot change between the moment it is declared and the end of the
/// preparing (a declared range is left alone by every refresh, the title's
/// own copies write title memory and not the copy, and the card runs the
/// lists only afterwards).
pub(crate) fn wide_back() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    // On by default; `VICTORY_WIDE_BACK=0` turns it off.
    *ON.get_or_init(|| std::env::var_os("VICTORY_WIDE_BACK").is_none_or(|v| v != "0"))
}

type Job = Box<dyn FnOnce() + Send>;

/// Threads kept for [`wide`]: what they are to do, and the word that there
/// is something.
struct Workers {
    jobs: Mutex<std::collections::VecDeque<Job>>,
    more: std::sync::Condvar,
}

fn workers() -> &'static Workers {
    static WORKERS: std::sync::OnceLock<Workers> = std::sync::OnceLock::new();
    static STARTED: std::sync::Once = std::sync::Once::new();
    let workers = WORKERS.get_or_init(|| Workers {
        jobs: Mutex::new(std::collections::VecDeque::new()),
        more: std::sync::Condvar::new(),
    });
    STARTED.call_once(|| {
        let n = std::thread::available_parallelism().map_or(4, |n| n.get() / 4).clamp(2, 6);
        for i in 0..n {
            let _ = std::thread::Builder::new().name(format!("victory-wide-{i}")).spawn(move || {
                // The merges of card copies' pieces store into title memory.
                crate::host::host_thread();
                let workers = WORKERS.get().expect("made above");
                loop {
                    let job = {
                        let mut jobs = workers.jobs.lock().unwrap_or_else(|e| e.into_inner());
                        loop {
                            if let Some(job) = jobs.pop_front() {
                                break job;
                            }
                            jobs = workers.more.wait(jobs).unwrap_or_else(|e| e.into_inner());
                        }
                    };
                    job();
                }
            });
        }
    });
    workers
}

/// Runs `jobs` on the kept threads and on this one, and returns when all
/// of them are done. The jobs copy and compare memory; they do not panic.
fn wide(jobs: Vec<Job>) {
    if jobs.len() < 2 {
        for job in jobs {
            job();
        }
        return;
    }
    let workers = workers();
    let left = Arc::new((Mutex::new(jobs.len()), std::sync::Condvar::new()));
    {
        let mut queue = workers.jobs.lock().unwrap_or_else(|e| e.into_inner());
        for job in jobs {
            let left = left.clone();
            queue.push_back(Box::new(move || {
                job();
                let mut n = left.0.lock().unwrap_or_else(|e| e.into_inner());
                *n -= 1;
                if *n == 0 {
                    left.1.notify_all();
                }
            }));
        }
    }
    workers.more.notify_all();
    loop {
        let job = workers.jobs.lock().unwrap_or_else(|e| e.into_inner()).pop_front();
        match job {
            Some(job) => job(),
            None => break,
        }
    }
    let mut n = left.0.lock().unwrap_or_else(|e| e.into_inner());
    while *n > 0 {
        n = left.1.wait(n).unwrap_or_else(|e| e.into_inner());
    }
}

/// [`wide`], for the host's own work on host copies (a submission's
/// refreshes, the merge of what shaders wrote to card copies).
pub(crate) fn wide_run(jobs: Vec<Box<dyn FnOnce() + Send>>) {
    wide(jobs);
}

/// About this many bytes to a piece of work for [`wide`].
const WIDE_JOB: usize = 1 << 20;

/// With [`wide_back`]: the snapshots noted while a submission is prepared
/// (from, to, bytes), taken by [`take_snapshots`].
static SNAPS: Mutex<Vec<(usize, usize, usize)>> = Mutex::new(Vec::new());

/// With [`wide_back`], when a submission's refreshes are done and before
/// its lists go to the card: takes the snapshots [`Shadow::writing`] noted.
/// Nothing to do without the switch.
pub(crate) fn take_snapshots() {
    let snaps = std::mem::take(&mut *SNAPS.lock().unwrap_or_else(|e| e.into_inner()));
    if snaps.is_empty() {
        return;
    }
    wide(copy_jobs(snaps));
}

/// `copies` (from, to, bytes) as pieces of work of about [`WIDE_JOB`]
/// bytes each: long ones cut, short ones together.
fn copy_jobs(copies: Vec<(usize, usize, usize)>) -> Vec<Job> {
    let mut jobs: Vec<Job> = Vec::new();
    let mut group: Vec<(usize, usize, usize)> = Vec::new();
    let mut bytes = 0;
    let flush = |group: &mut Vec<(usize, usize, usize)>, jobs: &mut Vec<Job>| {
        let group = std::mem::take(group);
        if !group.is_empty() {
            jobs.push(Box::new(move || {
                for (src, dst, len) in group {
                    // SAFETY: the caller's ranges: a host copy's mapping and
                    // its snapshot, which do not overlap.
                    unsafe { std::ptr::copy_nonoverlapping(src as *const u8, dst as *mut u8, len) };
                }
            }));
        }
    };
    for (src, dst, len) in copies {
        let mut at = 0;
        while at < len {
            let n = (WIDE_JOB - bytes).min(len - at);
            group.push((src + at, dst + at, n));
            at += n;
            bytes += n;
            if bytes >= WIDE_JOB {
                flush(&mut group, &mut jobs);
                bytes = 0;
            }
        }
    }
    flush(&mut group, &mut jobs);
    jobs
}

/// With [`wide_back`]: for each of `work` (a copy not in the card's memory
/// and a range `[address, end)` its shaders may have written, declared and
/// not yet done), the 64 KiB pieces that differ from the snapshot, as
/// [`Shadow::copy_back_with`] takes them; found on several threads.
pub(crate) fn find_all(work: &[(Arc<Shadow>, usize, usize)]) -> Vec<Vec<(usize, usize)>> {
    let scans = work
        .iter()
        .map(|(shadow, address, end)| {
            let (from, to) = shadow.inside(*address, end.saturating_sub(*address));
            // The snapshot's memory stays until the range is done with
            // (`copy_back_done`), which comes after this.
            match shadow.before.lock().unwrap_or_else(|e| e.into_inner()).as_ref() {
                Some(before) => (shadow.data as usize, before.as_ptr() as usize, shadow.start as usize, from, to),
                None => (0, 0, 0, 0, 0),
            }
        })
        .collect();
    find_pieces(scans)
}

/// For each of `scans` (where a copy's bytes are, where its snapshot's
/// are, the title address the copy starts at, offsets from and to): the
/// 64 KiB pieces (cut at multiples of 64 KiB of title memory, as
/// [`Shadow::differing`] cuts them) of `[from, to)` whose bytes differ, as
/// (offset, bytes) in order. On several threads ([`wide`]), in pieces of
/// work of about [`WIDE_JOB`] bytes that hold whole pieces.
fn find_pieces(scans: Vec<(usize, usize, usize, usize, usize)>) -> Vec<Vec<(usize, usize)>> {
    // What a job finds: (which scan, its place among that scan's jobs, the
    // pieces).
    type Found = Vec<(usize, usize, Vec<(usize, usize)>)>;
    // A job's part of a scan: the scan, then which and place.
    type Part = (usize, usize, usize, usize, usize, usize, usize);
    let found: Arc<Mutex<Found>> = Arc::default();
    let mut jobs: Vec<Job> = Vec::new();
    let mut group: Vec<Part> = Vec::new();
    let mut bytes = 0;
    let flush = |group: &mut Vec<Part>, jobs: &mut Vec<Job>| {
        let group = std::mem::take(group);
        if group.is_empty() {
            return;
        }
        let found = found.clone();
        jobs.push(Box::new(move || {
            let mut mine: Found = Vec::with_capacity(group.len());
            for (data, before, start, from, to, which, place) in group {
                let mut pieces = Vec::new();
                let mut at = from;
                while at < to {
                    let n = (PIECE - (start + at) % PIECE).min(to - at);
                    // SAFETY: inside the copy's mapping and its snapshot
                    // (which holds the copy's bytes at the copy's offsets);
                    // nothing writes either while a submission's results
                    // are compared.
                    let (now, old) = unsafe {
                        (
                            std::slice::from_raw_parts((data + at) as *const u8, n),
                            std::slice::from_raw_parts((before + at) as *const u8, n),
                        )
                    };
                    if now != old {
                        pieces.push((at, n));
                    }
                    at += n;
                }
                mine.push((which, place, pieces));
            }
            found.lock().unwrap_or_else(|e| e.into_inner()).extend(mine);
        }));
    };
    let count = scans.len();
    for (which, (data, before, start, from, to)) in scans.into_iter().enumerate() {
        let (mut at, mut place) = (from, 0);
        while at < to {
            // Cut where pieces end, so that every job sees whole pieces.
            let room = (WIDE_JOB - bytes).max(PIECE);
            let mut next = (at + room).min(to);
            if next < to {
                next -= (start + next) % PIECE;
                if next <= at {
                    next = (at + PIECE - (start + at) % PIECE).min(to);
                }
            }
            group.push((data, before, start, at, next, which, place));
            bytes += next - at;
            place += 1;
            at = next;
            if bytes >= WIDE_JOB {
                flush(&mut group, &mut jobs);
                bytes = 0;
            }
        }
    }
    flush(&mut group, &mut jobs);
    wide(jobs);
    let mut found = std::mem::take(&mut *found.lock().unwrap_or_else(|e| e.into_inner()));
    found.sort_unstable_by_key(|f| (f.0, f.1));
    let mut out = vec![Vec::new(); count];
    for (which, _, pieces) in found {
        out[which].extend(pieces);
    }
    out
}

/// Since the last frame-rate line, of the shader-written ranges looked for
/// on the CPU (copies not in the card's memory): bytes snapshotted in
/// windows outside buffers and in title buffers' copies; bytes compared in
/// windows, in buffers' copies, and of those in copies of 1 MiB or more;
/// ranges compared in windows and in buffers' copies.
static BACK_CLASS: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];

/// For the frame-rate line: where the CPU's search for shader writes goes
/// (per frame). A copy of a title buffer can go to the card's memory,
/// where the card does the search (`VICTORY_CARD_BUFFERS_MIN_MB`); a
/// window outside buffers cannot as the code stands.
pub(crate) fn back_line(frames: f64) {
    let c: Vec<f64> = BACK_CLASS.iter().map(|c| c.swap(0, Ordering::Relaxed) as f64 / frames).collect();
    if c.iter().all(|&v| v == 0.0) {
        return;
    }
    let mb = |v: f64| v / (1 << 20) as f64;
    tracing::info!(
        "shader writes looked for on the CPU per frame: {:.1} MB compared in {:.0} ranges of windows outside buffers ({:.1} MB \
         snapshotted), {:.1} MB in {:.0} ranges of title buffers' copies ({:.1} MB snapshotted), of them {:.1} MB in copies \
         of 1 MiB or more (VICTORY_CARD_BUFFERS_MIN_MB=1 would have the card look there)",
        mb(c[2]),
        c[5],
        mb(c[0]),
        mb(c[3]),
        c[6],
        mb(c[1]),
        mb(c[4]),
    );
}

#[cfg(test)]
mod wide_tests {
    use super::{Job, PIECE, WIDE_JOB, copy_jobs, find_pieces, wide};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// Every job runs once, however many there are, and `wide` returns
    /// only when all have.
    #[test]
    fn all_jobs_run_before_wide_returns() {
        for n in [0usize, 1, 2, 7, 300] {
            let ran = Arc::new(AtomicUsize::new(0));
            let jobs: Vec<Job> = (0..n)
                .map(|i| {
                    let ran = ran.clone();
                    Box::new(move || {
                        ran.fetch_add(i + 1, Ordering::Relaxed);
                    }) as Job
                })
                .collect();
            wide(jobs);
            assert_eq!(ran.load(Ordering::Relaxed), n * (n + 1) / 2, "{n} jobs");
        }
    }

    /// Copies cut into jobs copy every byte once: long ones, short ones
    /// and empty ones.
    #[test]
    fn copies_cut_into_jobs_copy_the_same_bytes() {
        let len = 3 * WIDE_JOB + 12345;
        let src: Vec<u8> = (0..len).map(|i| (i * 31 + i / 977) as u8).collect();
        let mut dst = vec![0u8; len];
        let (s, d) = (src.as_ptr() as usize, dst.as_mut_ptr() as usize);
        // Ranges of the buffer, each to the same offsets of the other.
        let cuts = [0, 1, 1, 4096, 70_000, WIDE_JOB + 3, 2 * WIDE_JOB + 3, 2 * WIDE_JOB + 9, len];
        let copies: Vec<(usize, usize, usize)> = cuts.windows(2).map(|w| (s + w[0], d + w[0], w[1] - w[0])).collect();
        let jobs = copy_jobs(copies);
        assert!(jobs.len() >= 3);
        wide(jobs);
        assert!(src == dst);
    }

    /// The pieces found on several threads are the ones a walk piece by
    /// piece finds, for copies that start anywhere in a 64 KiB piece of
    /// title memory and ranges that start and end anywhere.
    #[test]
    fn pieces_found_wide_are_those_found_one_by_one() {
        let len = 5 * WIDE_JOB / 2 + 777;
        let old: Vec<u8> = (0..len).map(|i| (i * 7 + i / 513) as u8).collect();
        let mut now = old.clone();
        // Changes: single bytes at piece edges, a run across two pieces,
        // the last byte, and nothing in between.
        for at in [0usize, 1, PIECE - 1, PIECE, 3 * PIECE + 5, WIDE_JOB - 1, WIDE_JOB, WIDE_JOB + PIECE / 2, 2 * WIDE_JOB + 9, len - 1] {
            now[at] ^= 0x5a;
        }
        for byte in &mut now[9 * PIECE - 40..9 * PIECE + 40] {
            *byte ^= 0x01;
        }
        let (data, before) = (now.as_ptr() as usize, old.as_ptr() as usize);
        let mut scans = Vec::new();
        let mut wanted = Vec::new();
        for start in [0usize, 4096, PIECE - 16, 0xd_b790_df00] {
            for (from, to) in [(0, len), (0, 1), (1, 2), (PIECE - 1, PIECE + 1), (3 * PIECE, 3 * PIECE), (12345, len - 1), (WIDE_JOB - 3, 2 * WIDE_JOB + 10)] {
                scans.push((data, before, start, from, to));
                let mut pieces = Vec::new();
                let mut at = from;
                while at < to {
                    let n = (PIECE - (start + at) % PIECE).min(to - at);
                    if now[at..at + n] != old[at..at + n] {
                        pieces.push((at, n));
                    }
                    at += n;
                }
                wanted.push(pieces);
            }
        }
        // A scan of nothing (a range whose snapshot is gone).
        scans.push((0, 0, 0, 0, 0));
        wanted.push(Vec::new());
        assert_eq!(find_pieces(scans), wanted);
    }
}

/// Since the last frame-rate line, of [`Shadow::merge_under_writes`]: pages
/// compared, changed runs put in, and their bytes.
static MERGED: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// [`MERGED`], taken.
pub(crate) fn merged_stats() -> [u64; 3] {
    [0, 1, 2].map(|i| MERGED[i].swap(0, Ordering::Relaxed))
}

/// Since the last frame line, the times [`Shadow::merge_under_writes`]
/// said the flights must be settled, by why: the memory is not
/// write-watched, the journal could not say, more changed runs than the
/// submission sends, no snapshot (a copy in the PC's memory); and with
/// `crate::host::settle_order`'s stale bit: another copy's flight declared
/// the bytes, the bytes to compare ran out, a difference nothing explains
/// ([`StageWhy::Unexplained`]).
pub(crate) static MERGE_SETTLE: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];
pub(crate) const SETTLE_NOT_WATCHED: usize = 0;
pub(crate) const SETTLE_NO_JOURNAL: usize = 1;
pub(crate) const SETTLE_RUNS_CAP: usize = 2;
pub(crate) const SETTLE_NO_SNAPSHOT: usize = 3;
pub(crate) const SETTLE_OTHER_COPY: usize = 4;
pub(crate) const SETTLE_BUDGET: usize = 5;
pub(crate) const SETTLE_UNEXPLAINED: usize = 6;

/// Counts a settle of [`Shadow::merge_under_writes`] for `why` (a
/// [`MERGE_SETTLE`] place): true, the flights must be settled.
fn settles_for(why: usize) -> bool {
    MERGE_SETTLE[why].fetch_add(1, Ordering::Relaxed);
    true
}

/// Since the last frame line, of the merges by exact compare
/// ([`Shadow::merge_by_compare`]): spans merged, changed runs sent up,
/// readable bytes compared.
pub(crate) static STAGED: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// Since the last frame line, the pieces that had more changed runs than
/// the submission could still send ([`SETTLE_RUNS_CAP`], in
/// `merge_under_writes` and in `stage_exact`): how many, the runs they
/// had, the runs that were left then, and the most runs one of them had.
/// Runs 64-byte apart in a 64 KiB piece are 1,024; 16,384 is every fourth
/// byte: what the cap would have to be, or whether a piece is dense
/// enough that only a masked merge on the card would do.
pub(crate) static RUNS_CAP: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// Notes a piece of `runs` changed runs that did not fit in `left`
/// ([`RUNS_CAP`]).
fn runs_cap_met(runs: usize, left: usize) {
    RUNS_CAP[0].fetch_add(1, Ordering::Relaxed);
    RUNS_CAP[1].fetch_add(runs as u64, Ordering::Relaxed);
    RUNS_CAP[2].fetch_add(left as u64, Ordering::Relaxed);
    RUNS_CAP[3].fetch_max(runs as u64, Ordering::Relaxed);
}

/// A range of title memory a flight in the air declared it may write, and
/// the copy whose range it is (`Shadow::id`): `crate::host`'s line keeps
/// one per declared range of every flight in it.
pub(crate) type Owner = (usize, usize, u64);

/// What [`Shadow::merge_under_writes`] needs to compare where the journal
/// cannot say (`crate::host::settle_order`'s stale bit): the line's owners
/// as the submission found them (more than are in the air: flights only
/// land meanwhile), and the readable bytes of title memory the submission
/// may still compare.
pub(crate) struct Compare<'a> {
    pub(crate) owners: &'a [Owner],
    pub(crate) bytes_left: &'a mut usize,
}

/// Why [`Shadow::stage_exact`] stopped.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum StageWhy {
    /// A piece had more changed runs than were left to send.
    RunsCap,
    /// The bytes to compare would run out (looked at before anything is
    /// compared).
    Budget,
    /// A piece differs where nothing says the title's CPU wrote it since
    /// the copy took it: the journal answered nothing, or says the copy
    /// holds the page as the title last wrote it (a write it missed, as
    /// through another view of the page). Such a difference may be a
    /// write from before a flight in the air that writes the same bytes,
    /// whose bytes must win: it is not sent, the flights are waited for.
    Unexplained,
}

/// Whose flights declared `[from, to)` in `owners`: `None` if no entry
/// touches it, `Some(true)` if every one that does is copy `id`'s,
/// `Some(false)` if another copy's does. Ranges are half open: one that
/// ends where the span starts does not touch it.
pub(crate) fn fill_owned(owners: &[Owner], id: u64, from: usize, to: usize) -> Option<bool> {
    if from >= to {
        return None;
    }
    let mut touched = None;
    for &(a, e, owner) in owners {
        if a < to && from < e {
            if owner != id {
                return Some(false);
            }
            touched = Some(true);
        }
    }
    touched
}

/// One piece of [`Shadow::stage_exact`]: the runs where `title` differs
/// from `held` (the copy's CPU side), put into `held`, if there are at
/// most `most` of them (else `held` is left as it is and the number of
/// runs returned as the error). Pure, for testing.
fn stage_piece(title: &[u8], held: &mut [u8], most: usize) -> Result<Vec<(usize, usize)>, usize> {
    let runs = changed_runs(title, held);
    if runs.len() > most {
        return Err(runs.len());
    }
    for &(r, m) in &runs {
        held[r..r + m].copy_from_slice(&title[r..r + m]);
    }
    Ok(runs)
}

/// What one piece of [`stage_spans`] came to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Piece {
    /// Title memory could not be read: left out, nothing spent.
    Unreadable,
    /// This many changed runs went up.
    Staged(usize),
    /// More changed runs than were left: nothing of the piece went up.
    TooMany,
    /// It differs and nothing explains it ([`StageWhy::Unexplained`]):
    /// nothing of it went up.
    Unexplained,
}

/// [`Shadow::stage_exact`]'s walk: `spans` (readable title memory, in
/// order) cut into 64 KiB pieces of title memory, each given to `piece`
/// with the runs it may send at most, while the budgets last. If the spans
/// hold more bytes than `bytes_left` nothing is compared
/// ([`StageWhy::Budget`]: the caller waits as without the compare, and
/// spends no compare on it first). A piece with more runs than `runs_left`
/// ends it with [`StageWhy::RunsCap`], one that differs where nothing
/// explains it with [`StageWhy::Unexplained`]; the pieces before stay
/// done.
fn stage_spans(
    spans: &[(usize, usize)],
    runs_left: &mut usize,
    bytes_left: &mut usize,
    mut piece: impl FnMut(usize, usize, usize) -> Piece,
) -> Result<(), StageWhy> {
    let total: usize = spans.iter().map(|&(a, b)| b.saturating_sub(a)).sum();
    if total > *bytes_left {
        return Err(StageWhy::Budget);
    }
    for &(a, b) in spans {
        let mut lo = a;
        while lo < b {
            let hi = ((lo / PAGE + 1) * PAGE).min(b);
            match piece(lo, hi, *runs_left) {
                Piece::Unreadable => {}
                Piece::Staged(runs) => {
                    *bytes_left -= hi - lo;
                    *runs_left -= runs;
                }
                Piece::TooMany => return Err(StageWhy::RunsCap),
                Piece::Unexplained => return Err(StageWhy::Unexplained),
            }
            lo = hi;
        }
    }
    Ok(())
}

/// The submission being prepared now (its number among those started),
/// as [`preparing`] was told.
#[cfg(feature = "diagnostics")]
pub(crate) fn prepared_now() -> u64 {
    PREPARED.load(Ordering::Relaxed)
}

/// Whether shaders may be writing some of title memory `[address, address
/// + len)` that the CPU reads for the card (`crate::host_rt`, at a
/// submission, in order with its steps): title memory there may be older
/// than what the card holds when the list runs. Asked of every copy made
/// of title buffers or windows over the range ([`Shadow::writes_pending_over`]).
///
/// shortcut: as [`find`] looks, only the 64 buffers and the 64 windows
/// that begin last below the range's end are asked.
pub(crate) fn shaders_may_write(address: u64, len: u64) -> bool {
    let Some(end) = address.checked_add(len.max(1)) else {
        return true;
    };
    let mut copies: Vec<Arc<Shadow>> = buffers()
        .range(..(end, 0))
        .rev()
        .take(64)
        .filter(|(_, e)| e.end > address)
        .filter_map(|(_, e)| e.shadow.clone())
        .collect();
    copies.extend(
        LOOSE
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .range(..(end, 0))
            .rev()
            .take(64)
            .filter(|&(&(start, len), _)| start + len > address)
            .map(|(_, s)| s.clone()),
    );
    copies.iter().any(|s| s.writes_pending_over(address as usize, end as usize))
}

/// The title memory the card ever wrote on its side, by declaration:
/// ranges shaders were to write ([`Shadow::gpu_writes`], at the record of
/// the dispatch or draw, in place too) and destinations of copies done on
/// the card ([`Shadow::writing`], at a submission), joined, in address
/// order. Kept for the run and for every copy that ever held the memory (a
/// window let go and made again knows nothing of the one before). Only
/// with `VICTORY_HOST_RT` ([`note_card_write`]): empty otherwise.
static CARD_WROTE: std::sync::RwLock<Vec<(usize, usize)>> = std::sync::RwLock::new(Vec::new());

/// The most ranges [`CARD_WROTE`] holds apart; past it they are joined
/// into one (everything between them counts as written from then on).
const CARD_WROTE_MOST: usize = 4096;

/// `ranges` (joined, in address order) with `[from, to)` joined in.
fn join_range(ranges: &mut Vec<(usize, usize)>, from: usize, to: usize) {
    let first = ranges.partition_point(|r| r.1 < from);
    let last = ranges.partition_point(|r| r.0 <= to);
    let joined = match ranges.get(first..last) {
        Some(over) if !over.is_empty() => (from.min(over[0].0), to.max(over[over.len() - 1].1)),
        _ => (from, to),
    };
    ranges.splice(first..last, [joined]);
}

/// Whether `ranges` (joined, in address order) hold all of `[from, to)`.
fn range_held(ranges: &[(usize, usize)], from: usize, to: usize) -> bool {
    let at = ranges.partition_point(|r| r.1 < to);
    ranges.get(at).is_some_and(|r| r.0 <= from)
}

/// Whether `ranges` (joined, in address order) touch `[from, to)`.
fn range_touched(ranges: &[(usize, usize)], from: usize, to: usize) -> bool {
    let at = ranges.partition_point(|r| r.1 <= from);
    ranges.get(at).is_some_and(|r| r.0 < to)
}

/// The card is to write title memory `[address, address + len)` on its
/// side ([`CARD_WROTE`]). Nothing without `VICTORY_HOST_RT`, which alone
/// asks ([`card_ever_wrote`]).
fn note_card_write(address: usize, len: usize) {
    if len == 0 || !crate::host_rt::on() {
        return;
    }
    let (from, to) = (address, address.saturating_add(len));
    // Dispatches declare the same ranges thousands of times.
    if range_held(&CARD_WROTE.read().unwrap_or_else(|e| e.into_inner()), from, to) {
        return;
    }
    let mut ranges = CARD_WROTE.write().unwrap_or_else(|e| e.into_inner());
    join_range(&mut ranges, from, to);
    if ranges.len() > CARD_WROTE_MOST {
        let hull = (ranges[0].0, ranges[ranges.len() - 1].1);
        tracing::warn!(
            ranges = ranges.len(),
            "host rt: more ranges of title memory written on the card than are kept apart; all between them counts as written"
        );
        *ranges = vec![hull];
    }
}

/// Whether the card ever wrote some of title memory `[address, address +
/// len)` on its side, as far as declared ([`CARD_WROTE`]): what the card
/// holds there need not be what title memory holds at any one time (the
/// card's bytes come back after their submission, the title's go up at the
/// next one). `crate::host_rt` asks before it takes title memory's bytes
/// for what a structure was built from.
pub(crate) fn card_ever_wrote(address: u64, len: u64) -> bool {
    let (from, to) = (address as usize, address.saturating_add(len.max(1)) as usize);
    range_touched(&CARD_WROTE.read().unwrap_or_else(|e| e.into_inner()), from, to)
}

#[cfg(test)]
mod card_wrote_tests {
    use super::{join_range, range_held, range_touched};

    #[test]
    fn written_ranges_join_and_answer_by_overlap() {
        let mut r = Vec::new();
        join_range(&mut r, 100, 200);
        join_range(&mut r, 400, 500);
        join_range(&mut r, 10, 20);
        assert_eq!(r, [(10, 20), (100, 200), (400, 500)]);
        // Touching and overlapping ranges become one.
        join_range(&mut r, 200, 250);
        join_range(&mut r, 90, 110);
        assert_eq!(r, [(10, 20), (90, 250), (400, 500)]);
        join_range(&mut r, 15, 450);
        assert_eq!(r, [(10, 500)]);
        join_range(&mut r, 600, 700);
        assert!(range_held(&r, 10, 500) && range_held(&r, 100, 101) && range_held(&r, 600, 700));
        assert!(!range_held(&r, 5, 20) && !range_held(&r, 490, 610) && !range_held(&r, 500, 600));
        assert!(range_touched(&r, 499, 600) && range_touched(&r, 0, 11) && range_touched(&r, 650, 651));
        assert!(!range_touched(&r, 500, 600) && !range_touched(&r, 0, 10) && !range_touched(&r, 700, 800));
        assert!(!range_touched(&[], 0, usize::MAX));
        // Against a slow answer, over made-up ranges.
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = |n: usize| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 16) as usize % n
        };
        let mut joined = Vec::new();
        let mut bytes = vec![false; 512];
        for _ in 0..400 {
            let from = next(500);
            let to = from + 1 + next(12);
            if next(3) == 0 {
                join_range(&mut joined, from, to);
                bytes[from..to].fill(true);
            }
            assert!(joined.windows(2).all(|w| w[0].1 < w[1].0), "{joined:?}");
            assert_eq!(range_touched(&joined, from, to), bytes[from..to].iter().any(|&b| b), "{from}..{to} {joined:?}");
            assert_eq!(range_held(&joined, from, to), bytes[from..to].iter().all(|&b| b), "{from}..{to} {joined:?}");
        }
    }
}

/// The copy of the innermost title buffer holding `[address, address +
/// len)` if that copy is made already: as [`find`] looks, but it makes
/// nothing (no copy of a buffer, no window).
pub(crate) fn existing(address: u64, len: u64) -> Option<Arc<Shadow>> {
    let end = address.checked_add(len.max(1))?;
    let map = buffers();
    let (_, entry) = map.range(..=(address, usize::MAX)).rev().take(64).find(|(_, e)| e.end >= end)?;
    entry.shadow.clone()
}

/// As [`find`] looks, but it makes nothing: the copy of the innermost
/// title buffer holding `[address, address + len)` if that copy is made
/// ([`existing`]), else, outside buffer objects, a window of memory that
/// is there already and holds the range whole. For a diagnostic that
/// must not change what the run holds on the card
/// (`VICTORY_DUMP_AFTER_BUFFERS`' views picked from the heap).
#[cfg(feature = "diagnostics")]
pub(crate) fn made(address: u64, len: u64) -> Option<Arc<Shadow>> {
    let end = address.checked_add(len.max(1))?;
    {
        let map = buffers();
        if let Some((_, entry)) = map.range(..=(address, usize::MAX)).rev().take(64).find(|(_, e)| e.end >= end) {
            return entry.shadow.clone();
        }
    }
    let loose = LOOSE.lock().unwrap_or_else(|e| e.into_inner());
    let there = loose.range(..=(address, u64::MAX)).rev().take(64).map(|(key, _)| *key);
    let key = holder(there, address, end)?;
    loose.get(&key).cloned()
}

/// As [`existing`], only a copy in the card's memory (not a window of
/// memory in place) that holds `[address, address + len)` whole: where a
/// title buffer copy into those bytes may be put in order with that
/// copy's flights (`crate::host::settle_order`, [`Shadow::copy_in_order`]).
pub(crate) fn order_holder(address: usize, len: usize) -> Option<Arc<Shadow>> {
    if len == 0 {
        return None;
    }
    existing(address as u64, len as u64).filter(|s| {
        let (start, end) = (s.start as usize, (s.start + s.len) as usize);
        s.carded() && s.place.is_none() && start <= address && address.checked_add(len).is_some_and(|e| e <= end)
    })
}

/// The host copy a title buffer copy into `[dst, dst + len)` done on the
/// card writes (`crate::host::order_card_copies`): the copy [`existing`]
/// finds, else the one [`find`] finds or makes (then `true`: counted). It
/// must hold the range whole and not be in place (its buffer is a copy
/// of title memory, which the landing merges into title memory).
pub(crate) fn copy_target(dst: usize, len: usize) -> Option<(Arc<Shadow>, bool)> {
    if len == 0 {
        return None;
    }
    let end = dst.checked_add(len)?;
    let (shadow, found) = match existing(dst as u64, len as u64) {
        Some(shadow) => (shadow, false),
        None => (find(dst as u64, len as u64)?, true),
    };
    let (start, stop) = (shadow.start as usize, (shadow.start + shadow.len) as usize);
    (shadow.place.is_none() && start <= dst && end <= stop).then_some((shadow, found))
}

/// Whether no host copy but `d` holds bytes of `[dst, dst + len)`: of
/// the title buffers that start below its end (the 256 nearest, as
/// [`in_place_let_go`] looks) those with a copy, and every window. A
/// card copy's destination with another copy would leave that one's title
/// bytes older than the card's copy until the landing.
pub(crate) fn alias_free(dst: usize, len: usize, d: &Shadow) -> bool {
    let (from, to) = (dst as u64, (dst as u64).saturating_add(len as u64));
    let buffers: Vec<(u64, u64, u64)> = buffers()
        .range(..(to, 0))
        .rev()
        .take(256)
        .filter_map(|(key, e)| e.shadow.as_ref().map(|s| (key.0, e.end, s.id)))
        .collect();
    if overlaps_other(buffers.into_iter(), from, to, d.id) {
        return false;
    }
    let loose = LOOSE.lock().unwrap_or_else(|e| e.into_inner());
    !overlaps_other(loose.iter().map(|(&(start, n), s)| (start, start.saturating_add(n), s.id)), from, to, d.id)
}

/// Another host copy that holds bytes of a card copy's destination
/// ([`alias_holder_copies`]): the title memory it holds `[start, end)` (a title
/// buffer's, or a window's), its number, and whether it is title memory
/// in place, a window, in the card's memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Holder {
    pub(crate) start: u64,
    pub(crate) end: u64,
    pub(crate) id: u64,
    pub(crate) in_place: bool,
    pub(crate) window: bool,
    pub(crate) carded: bool,
}

/// The host copies but `d` that hold bytes of `[dst, dst + len)`, each
/// with what it is, looked for as [`alias_free`] does (with
/// `crate::host`'s aliased bit of `VICTORY_SETTLE_ORDER`, which needs to
/// know what they are, not only that one exists; its holders bit writes a
/// card copy into them besides `d`).
pub(crate) fn alias_holder_copies(dst: usize, len: usize, d: &Shadow) -> Vec<(Holder, Arc<Shadow>)> {
    let (from, to) = (dst as u64, (dst as u64).saturating_add(len as u64));
    let holder = |start: u64, end: u64, s: &Arc<Shadow>| {
        let h = Holder {
            start,
            end,
            id: s.id,
            in_place: s.place.is_some(),
            window: s.window,
            carded: s.card.is_some(),
        };
        (h, s.clone())
    };
    let mut out: Vec<(Holder, Arc<Shadow>)> = buffers()
        .range(..(to, 0))
        .rev()
        .take(256)
        .filter_map(|(key, e)| e.shadow.as_ref().map(|s| holder(key.0, e.end, s)))
        .filter(|(h, _)| h.id != d.id && h.start < to && from < h.end)
        .collect();
    let loose = LOOSE.lock().unwrap_or_else(|e| e.into_inner());
    out.extend(
        loose
            .iter()
            .map(|(&(start, n), s)| holder(start, start.saturating_add(n), s))
            .filter(|(h, _)| h.id != d.id && h.start < to && from < h.end),
    );
    out
}

/// Whether one of `spans` (start, end, copy) that is not copy `id`'s
/// overlaps `[from, to)`. Pure, for testing.
fn overlaps_other(mut spans: impl Iterator<Item = (u64, u64, u64)>, from: u64, to: u64, id: u64) -> bool {
    spans.any(|(a, e, of)| of != id && a < to && from < e)
}

/// With `crate::host`'s check of fills done on the card (diagnostics):
/// the relay's merges into title memory of copies in the card's memory,
/// numbered (number, copy, from, to; title addresses), the latest few
/// thousand.
#[cfg(feature = "diagnostics")]
static RELAY_MERGES: Mutex<std::collections::VecDeque<(u64, u64, usize, usize)>> =
    Mutex::new(std::collections::VecDeque::new());
#[cfg(feature = "diagnostics")]
static MERGE_SEQ: AtomicU64 = AtomicU64::new(0);

/// The number of the last merge noted ([`RELAY_MERGES`]).
#[cfg(feature = "diagnostics")]
pub(crate) fn merge_seq() -> u64 {
    MERGE_SEQ.load(Ordering::Acquire)
}

/// Whether a merge noted after number `seq` put bytes of copy `id` into
/// title memory `[from, to)`.
#[cfg(feature = "diagnostics")]
pub(crate) fn merged_since(seq: u64, id: u64, from: usize, to: usize) -> bool {
    let merges = RELAY_MERGES.lock().unwrap_or_else(|e| e.into_inner());
    merges.iter().any(|&(n, of, a, e)| n > seq && of == id && a < to && from < e)
}

#[cfg(feature = "diagnostics")]
fn note_merge(id: u64, from: usize, to: usize) {
    if !crate::host::settle_check() {
        return;
    }
    let mut merges = RELAY_MERGES.lock().unwrap_or_else(|e| e.into_inner());
    let n = MERGE_SEQ.fetch_add(1, Ordering::AcqRel) + 1;
    if merges.len() >= 8192 {
        merges.drain(..4096);
    }
    merges.push_back((n, id, from, to));
}

/// The runs of bytes where `now` differs from `was` (of one length), as
/// (offset, bytes) in order: every differing byte is in a run and no equal
/// byte is (the loop is `crate::simd`'s).
fn changed_runs(now: &[u8], was: &[u8]) -> Vec<(usize, usize)> {
    crate::simd::changed_runs(now, was)
}

/// Whether the title's changed bytes under flights' shader writes go up
/// to a copy in the card's memory as whole 32-bit words
/// (`VICTORY_UNDER_WRITES_WORDS=1`; off by default), in
/// [`Shadow::merge_under_writes`].
///
/// The cell scene's title rewrites 13,000-16,000 runs in one 64 KiB piece
/// there, about two bytes each: numbers that move a little, of which the
/// low bytes change and the high ones stay. Each run is a copy of its own
/// in the sync list and counts against `VICTORY_UNDER_WRITES_RUNS`.
/// Widened to the words of title memory they lie in, runs of neighbouring
/// numbers touch and are one. The idea and the name are neptune-fps's.
///
/// shortcut: the bytes a run is widened by are the title's as the copy's
/// CPU side holds them (the title did not change them) and go up with the
/// run; a shader's write in the air to one of them is lost. That needs a
/// flight to write the very word the title also wrote, and a word that is
/// half the title's and half a shader's is no value either way.
pub(crate) fn under_writes_words() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_UNDER_WRITES_WORDS").is_some_and(|v| v == "1"))
}

/// `runs` (offset, bytes; in order and not touching, as [`changed_runs`]
/// gives them) of the `n` bytes of title memory from `address` on,
/// widened to the 32-bit words of title memory they lie in, cut to those
/// `n` bytes, and joined where they then touch or overlap.
fn widen_to_words(address: usize, n: usize, runs: Vec<(usize, usize)>) -> Vec<(usize, usize)> {
    let mut out: Vec<(usize, usize)> = Vec::with_capacity(runs.len());
    for (at, bytes) in runs {
        let from = ((address + at) & !3).max(address) - address;
        let to = ((address + at + bytes + 3) & !3).min(address + n) - address;
        match out.last_mut() {
            Some(last) if from <= last.0 + last.1 => last.1 = last.1.max(to - last.0),
            _ => out.push((from, to - from)),
        }
    }
    out
}

#[cfg(test)]
mod merge_tests {
    use super::{changed_runs, widen_to_words};

    /// Runs widened to words hold every byte of the runs given, lie in the
    /// stretch, begin and end on word lines of title memory (or at the
    /// stretch's ends), and do not touch one another.
    #[test]
    fn word_runs_hold_the_runs_and_end_on_word_lines() {
        for address in [0x1000usize, 0x1001, 0x1002, 0x1003] {
            let n = 64;
            let runs = vec![(0, 1), (5, 2), (9, 2), (13, 1), (30, 3), (40, 1), (62, 2)];
            let words = widen_to_words(address, n, runs.clone());
            for &(at, bytes) in &runs {
                assert!(words.iter().any(|&(w, m)| w <= at && at + bytes <= w + m), "{address:#x} {at}");
            }
            for &(w, m) in &words {
                assert!(m > 0 && w + m <= n);
                assert!(w == 0 || (address + w) % 4 == 0, "{address:#x} {w}");
                assert!(w + m == n || (address + w + m) % 4 == 0, "{address:#x} {w} {m}");
            }
            assert!(words.windows(2).all(|w| w[0].0 + w[0].1 < w[1].0), "{address:#x} {words:?}");
        }
        // Neighbouring numbers of which two bytes each changed: one run.
        assert_eq!(widen_to_words(0x2000, 32, vec![(0, 2), (4, 2), (8, 2), (12, 2), (20, 2)]), [(0, 16), (20, 4)]);
        assert!(widen_to_words(0x2000, 32, Vec::new()).is_empty());
    }

    /// The runs hold exactly the bytes that differ: putting them into the
    /// old bytes gives the new ones, and no run holds an equal byte.
    #[test]
    fn changed_runs_are_exactly_the_bytes_that_differ() {
        let was: Vec<u8> = (0..300u32).map(|i| (i * 13 + 5) as u8).collect();
        for changes in [vec![], vec![0], vec![299], vec![7, 8, 9], vec![7, 9], vec![15, 16, 17, 23, 24, 64, 65, 66, 67, 68, 69, 70, 71, 72, 298, 299]] {
            let mut now = was.clone();
            for &at in &changes {
                now[at] ^= 0x41;
            }
            let runs = changed_runs(&now, &was);
            let mut put = was.clone();
            let mut held = Vec::new();
            for &(at, n) in &runs {
                assert!(n > 0);
                put[at..at + n].copy_from_slice(&now[at..at + n]);
                held.extend(at..at + n);
            }
            assert_eq!(put, now, "{changes:?}");
            assert_eq!(held, changes, "{changes:?}");
            // Runs do not touch: two that did would be one.
            assert!(runs.windows(2).all(|w| w[0].0 + w[0].1 < w[1].0), "{changes:?}");
        }
        assert!(changed_runs(&[], &[]).is_empty());
    }
}

#[cfg(test)]
mod order_tests {
    use super::{PAGE, Piece, StageWhy, changed_runs, fill_owned, merge_piece, outside, stage_piece, stage_spans};

    /// A small xorshift, for the models below.
    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }

        fn below(&mut self, n: usize) -> usize {
            (self.next() % n as u64) as usize
        }

        /// A range `[a, b)` of `[0, n)`, not empty.
        fn range(&mut self, n: usize) -> (usize, usize) {
            let a = self.below(n);
            (a, a + 1 + self.below(n - a))
        }
    }

    /// A staged piece takes exactly the bytes where title memory differs,
    /// and with more runs than it may send it takes nothing.
    #[test]
    fn a_staged_piece_takes_exactly_the_changed_bytes() {
        let held0: Vec<u8> = (0..300u32).map(|i| (i * 13 + 5) as u8).collect();
        for changes in [vec![], vec![0], vec![299], vec![7, 8, 9], vec![7, 9], vec![15, 16, 17, 23, 24, 64, 65, 66, 298, 299]] {
            let mut title = held0.clone();
            for &at in &changes {
                title[at] ^= 0x41;
            }
            let mut held = held0.clone();
            let runs = stage_piece(&title, &mut held, usize::MAX).expect("no cap");
            assert_eq!(held, title, "{changes:?}");
            assert_eq!(runs, changed_runs(&title, &held0), "{changes:?}");
            let bytes: Vec<usize> = runs.iter().flat_map(|&(a, n)| a..a + n).collect();
            assert_eq!(bytes, changes, "{changes:?}");
        }
        // Three runs: two may not go, three may.
        let mut title = held0.clone();
        for at in [3usize, 50, 51, 200] {
            title[at] ^= 1;
        }
        let mut held = held0.clone();
        assert_eq!(stage_piece(&title, &mut held, 2), Err(3), "the runs it had");
        assert_eq!(held, held0, "a piece over the cap is left as it was");
        assert_eq!(stage_piece(&title, &mut held, 3).map(|r| r.len()), Ok(3));
        assert_eq!(held, title);
    }

    /// A copy's CPU side and title memory over five pieces (the copy
    /// starting inside one), staged by [`stage_spans`] as `stage_exact`
    /// does: `unreadable` pieces are left out and cost nothing; in
    /// `unexplained` pieces nothing says the CPU wrote (the journal holds
    /// them current), and a difference there ends the walk.
    fn staged(
        title: &[u8],
        held: &mut [u8],
        base: usize,
        (unreadable, unexplained): (&[usize], &[usize]),
        runs_left: &mut usize,
        bytes_left: &mut usize,
    ) -> Result<(), StageWhy> {
        let spans = [(base, base + title.len())];
        stage_spans(&spans, runs_left, bytes_left, |lo, hi, most| {
            if unreadable.contains(&(lo / PAGE)) {
                return Piece::Unreadable;
            }
            let (a, b) = (lo - base, hi - base);
            if unexplained.contains(&(lo / PAGE)) && title[a..b] != held[a..b] {
                return Piece::Unexplained;
            }
            match stage_piece(&title[a..b], &mut held[a..b], most) {
                Ok(runs) => Piece::Staged(runs.len()),
                Err(_) => Piece::TooMany,
            }
        })
    }

    /// The runs cap and an unexplained difference end the walk at a piece
    /// boundary: the pieces before stay done, the piece that did not fit
    /// and those after are left as they were. Spans over the bytes budget
    /// are not walked at all.
    #[test]
    fn runs_cap_and_budget_leave_the_earlier_pieces_applied() {
        let base = 3 * PAGE + 100;
        let len = 4 * PAGE;
        let held0: Vec<u8> = (0..len).map(|i| (i * 7 + 1) as u8).collect();
        let mut title = held0.clone();
        // Piece k (of title memory) gets k + 1 runs of one byte each.
        let first = base / PAGE;
        let mut runs_in = Vec::new();
        for k in 0..5 {
            let lo = ((first + k) * PAGE).max(base) - base;
            let hi = ((first + k + 1) * PAGE).min(base + len) - base;
            for r in 0..=k {
                title[lo + 2 * r + 10] ^= 0x80;
            }
            runs_in.push((lo, hi, k + 1));
        }
        let piece_bytes = |k: usize| runs_in[k].1 - runs_in[k].0;
        // Plenty: all of it.
        let mut held = held0.clone();
        let (mut runs, mut bytes) = (usize::MAX, usize::MAX);
        assert_eq!(staged(&title, &mut held, base, (&[], &[]), &mut runs, &mut bytes), Ok(()));
        assert_eq!(held, title);
        assert_eq!(usize::MAX - runs, 15);
        assert_eq!(usize::MAX - bytes, len);
        // Runs for the first two pieces and two more: the third (three
        // runs) does not fit.
        let mut held = held0.clone();
        let (mut runs, mut bytes) = (1 + 2 + 2, usize::MAX);
        assert_eq!(staged(&title, &mut held, base, (&[], &[]), &mut runs, &mut bytes), Err(StageWhy::RunsCap));
        assert_eq!(runs, 2);
        let cut = runs_in[2].0;
        assert_eq!(held[..cut], title[..cut]);
        assert_eq!(held[cut..], held0[cut..]);
        // Bytes for all but one: nothing is compared, nothing spent.
        let mut held = held0.clone();
        let (mut runs, mut bytes) = (usize::MAX, len - 1);
        assert_eq!(staged(&title, &mut held, base, (&[], &[]), &mut runs, &mut bytes), Err(StageWhy::Budget));
        assert_eq!((runs, bytes), (usize::MAX, len - 1));
        assert_eq!(held, held0);
        // Exactly enough: all of it.
        let mut held = held0.clone();
        let (mut runs, mut bytes) = (usize::MAX, len);
        assert_eq!(staged(&title, &mut held, base, (&[], &[]), &mut runs, &mut bytes), Ok(()));
        assert_eq!(bytes, 0);
        assert_eq!(held, title);
        // A piece that cannot be read is left as it is and costs nothing.
        let mut held = held0.clone();
        let (mut runs, mut bytes) = (usize::MAX, len);
        assert_eq!(staged(&title, &mut held, base, (&[first + 1], &[]), &mut runs, &mut bytes), Ok(()));
        assert_eq!(bytes, piece_bytes(1));
        let (lo, hi) = (runs_in[1].0, runs_in[1].1);
        assert_eq!(held[..lo], title[..lo]);
        assert_eq!(held[lo..hi], held0[lo..hi]);
        assert_eq!(held[hi..], title[hi..]);
        // A difference nothing explains, in the third piece: the first two
        // stay done, it and the rest are left as they were.
        let mut held = held0.clone();
        let (mut runs, mut bytes) = (usize::MAX, usize::MAX);
        assert_eq!(
            staged(&title, &mut held, base, (&[], &[first + 2]), &mut runs, &mut bytes),
            Err(StageWhy::Unexplained)
        );
        assert_eq!(usize::MAX - runs, 1 + 2);
        assert_eq!(held[..cut], title[..cut]);
        assert_eq!(held[cut..], held0[cut..]);
        // Where nothing differs, an unexplained piece costs no wait.
        let mut held = title.clone();
        let (mut runs, mut bytes) = (usize::MAX, usize::MAX);
        assert_eq!(staged(&title, &mut held, base, (&[], &[first + 2]), &mut runs, &mut bytes), Ok(()));
        assert_eq!(runs, usize::MAX);
    }

    /// A title buffer copy into bytes a flight of the copy's own may be
    /// writing (`Shadow::copy_in_order`), with the landing's skip of sent
    /// bytes ([`outside`]) and its merge ([`merge_piece`]): flight 1 is in
    /// the air when the copy is done, its pieces fetched before the copy's
    /// send (number 1) ran; flight 2 is sent after the copy and fetched
    /// after it. All three sides end alike, with what the console has:
    /// flight 2's bytes where it wrote, the copy's in its range, flight
    /// 1's elsewhere. Sending only the bytes that differ from the CPU side
    /// loses the copy's byte where it equals the old one and flight 1 wrote
    /// another (found in some seeds: why every byte goes).
    #[test]
    fn a_copy_in_order_ends_over_earlier_flights_and_under_later_ones() {
        const N: usize = 192;
        let mut lost_by_differences = 0;
        for seed in 1..=500u64 {
            let mut rng = Rng(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1);
            // Few values, so that equal bytes are common.
            let value = |rng: &mut Rng| (rng.next() & 3) as u8;
            let old: Vec<u8> = (0..N).map(|_| value(&mut rng)).collect();
            let (mut title, mut held, mut card) = (old.clone(), old.clone(), old.clone());
            let (mut cpu_runs_title, mut cpu_runs_held, mut cpu_runs_card) = (old.clone(), old.clone(), old.clone());
            let flight = |rng: &mut Rng, card: &mut [u8], also: &mut [u8]| {
                let mut wrote = vec![false; N];
                for _ in 0..rng.below(48) {
                    let at = rng.below(N);
                    let v = value(rng);
                    (card[at], also[at], wrote[at]) = (v, v, true);
                }
                wrote
            };
            let _ = flight(&mut rng, &mut card, &mut cpu_runs_card);
            // The same writes on both models' cards.
            assert_eq!(card, cpu_runs_card);
            let fetched_1 = card.clone();
            // The copy: title memory and the CPU side at its step.
            let (a, b) = rng.range(N);
            let v: Vec<u8> = (a..b).map(|_| value(&mut rng)).collect();
            title[a..b].copy_from_slice(&v);
            held[a..b].copy_from_slice(&v);
            let sent = [(a, b, 1u64)];
            // The other model sends only the bytes that differ.
            let runs = changed_runs(&v, &cpu_runs_held[a..b]);
            cpu_runs_title[a..b].copy_from_slice(&v);
            cpu_runs_held[a..b].copy_from_slice(&v);
            let sent_runs: Vec<(usize, usize, u64)> = runs.iter().map(|&(r, m)| (a + r, a + r + m, 1)).collect();
            // The sync list, behind flight 1 on the queue.
            card[a..b].copy_from_slice(&held[a..b]);
            for &(x, y, _) in &sent_runs {
                cpu_runs_card[x..y].copy_from_slice(&cpu_runs_held[x..y]);
            }
            let wrote_2 = flight(&mut rng, &mut card, &mut cpu_runs_card);
            let fetched_2 = card.clone();
            let fetched_2_runs = cpu_runs_card.clone();
            // The landings, in order: what each fetch ran after.
            let land = |fetched: &[u8], after: u64, sent: &[(usize, usize, u64)], title: &mut [u8], held: &mut [u8]| {
                let skip = sent.iter().filter(|s| s.2 > after).map(|s| (s.0, s.1)).collect();
                for (x, y) in outside(0, N, skip) {
                    merge_piece(&fetched[x..y], &mut held[x..y], &mut title[x..y]);
                }
            };
            land(&fetched_1, 0, &sent, &mut title, &mut held);
            land(&fetched_2, 1, &sent, &mut title, &mut held);
            land(&fetched_1, 0, &sent_runs, &mut cpu_runs_title, &mut cpu_runs_held);
            land(&fetched_2_runs, 1, &sent_runs, &mut cpu_runs_title, &mut cpu_runs_held);
            for i in 0..N {
                assert_eq!((title[i], held[i]), (card[i], card[i]), "seed {seed}: byte {i} on all sides");
                if !wrote_2[i] {
                    let want = if (a..b).contains(&i) { v[i - a] } else { fetched_1[i] };
                    assert_eq!(title[i], want, "seed {seed}: byte {i} (copy {a}..{b})");
                }
            }
            if (a..b).any(|i| !wrote_2[i] && cpu_runs_title[i] != v[i - a]) {
                lost_by_differences += 1;
            }
        }
        assert!(lost_by_differences > 0, "the seeds never show why every byte of the copy goes up");
    }

    /// Whose flights declared a span: nobody's, the copy's own only, or
    /// another copy's too; ranges are half open.
    #[test]
    fn a_span_is_owned_only_if_every_declaration_on_it_is_the_copys() {
        let owners = [(100, 200, 7), (150, 300, 7), (400, 500, 9), (600, 700, 7), (650, 660, 9)];
        assert_eq!(fill_owned(&[], 7, 0, 10), None);
        assert_eq!(fill_owned(&owners, 7, 0, 100), None, "ends where a range starts");
        assert_eq!(fill_owned(&owners, 7, 300, 400), None, "between two ranges");
        assert_eq!(fill_owned(&owners, 7, 120, 130), Some(true));
        assert_eq!(fill_owned(&owners, 7, 120, 250), Some(true), "several own entries");
        assert_eq!(fill_owned(&owners, 7, 199, 201), Some(true));
        assert_eq!(fill_owned(&owners, 7, 420, 430), Some(false), "another copy's");
        assert_eq!(fill_owned(&owners, 9, 420, 430), Some(true));
        assert_eq!(fill_owned(&owners, 7, 250, 450), Some(false), "partly over another copy's");
        assert_eq!(fill_owned(&owners, 7, 600, 650), Some(true), "next to another copy's");
        assert_eq!(fill_owned(&owners, 7, 600, 651), Some(false));
        assert_eq!(fill_owned(&owners, 7, 120, 120), None, "empty");
    }

    /// How the model's copy learns what the title's CPU wrote.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Mode {
        /// Not write-watched: every refresh copies its range whole, and
        /// any difference is the CPU's.
        Whole,
        /// Write-watched, the journal sees every write.
        Journal,
        /// Write-watched, and some pages are written only through another
        /// view of them, which the journal never sees.
        Views,
    }

    /// A flight of the model: its declared range, the tick its range was
    /// refreshed at (its preparing), the tick it landed at.
    struct Flight {
        range: (usize, usize),
        prepared: u64,
        landed: Option<u64>,
    }

    const N: usize = 96;
    /// The model's journal page.
    const P: usize = 8;

    /// A copy in the card's memory with fills done on the card and the
    /// relay landing flights: `card` is the card's side, `cpu` the CPU's
    /// side, `title` title memory. Every event is a tick of `clock`.
    struct Model {
        mode: Mode,
        init: Vec<u8>,
        title: Vec<u8>,
        cpu: Vec<u8>,
        card: Vec<u8>,
        clock: u64,
        /// By page: the tick of the last write the journal saw, and the
        /// tick the copy took the page at (all of them at the start).
        journal: Vec<u64>,
        held: Vec<u64>,
        views: Vec<bool>,
        /// By byte: the CPU's last write (tick, value), the shaders' last
        /// (flight, value).
        cpu_last: Vec<Option<(u64, u8)>>,
        gpu_last: Vec<Option<(usize, u8)>>,
        flights: Vec<Flight>,
        /// In queue order.
        air: std::collections::VecDeque<usize>,
        dirty: Vec<(usize, usize)>,
        sent: Vec<(usize, usize, u64)>,
        order: u64,
        /// The fetch of the oldest flight in the air: the card's side then,
        /// and the sends it ran behind.
        fetch: Option<(Vec<u8>, u64)>,
        /// A destination of title buffer copies done on the card
        /// (`crate::host::order_card_copies`): title memory, the host copy's
        /// reference (CPU side or snapshot), the host copy's buffer (card
        /// side, or the PC copy's bytes); and the copies in the air (their
        /// flight, offset, bytes).
        d_title: Vec<u8>,
        d_held: Vec<u8>,
        d_card: Vec<u8>,
        d_air: Vec<(usize, usize, usize)>,
    }

    impl Model {
        fn new(mode: Mode, rng: &mut Rng) -> Model {
            let init: Vec<u8> = (0..N).map(|i| i as u8).collect();
            Model {
                mode,
                title: init.clone(),
                cpu: init.clone(),
                card: init.clone(),
                init,
                clock: 1,
                journal: vec![0; N / P],
                held: vec![1; N / P],
                views: (0..N / P).map(|_| mode == Mode::Views && rng.below(3) == 0).collect(),
                cpu_last: vec![None; N],
                gpu_last: vec![None; N],
                flights: Vec::new(),
                air: std::collections::VecDeque::new(),
                dirty: Vec::new(),
                sent: Vec::new(),
                order: 0,
                fetch: None,
                d_title: Vec::new(),
                d_held: Vec::new(),
                d_card: Vec::new(),
                d_air: Vec::new(),
            }
        }

        fn tick(&mut self) -> u64 {
            self.clock += 1;
            self.clock
        }

        fn cpu_write(&mut self, at: usize, v: u8) {
            let t = self.tick();
            self.title[at] = v;
            self.cpu_last[at] = Some((t, v));
            if !self.views[at / P] {
                self.journal[at / P] = t;
            }
        }

        /// As a refresh would copy the page: not watched, or written since
        /// the copy took it.
        fn stale(&self, page: usize) -> bool {
            self.mode == Mode::Whole || self.journal[page] > self.held[page]
        }

        fn touches_air(&self, a: usize, b: usize) -> bool {
            self.air.iter().any(|&f| {
                let (fa, fb) = self.flights[f].range;
                fa < b && a < fb
            })
        }

        /// `Shadow::stage_exact` over `[a, b)`: by page, a difference goes
        /// up where it is explained (`stale`), else it ends the stage
        /// (the pages before stay done). A page compared whole is held.
        fn stage(&mut self, a: usize, b: usize) -> Result<(), ()> {
            let now = self.tick();
            for p in a / P..=(b - 1) / P {
                let (lo, hi) = ((p * P).max(a), ((p + 1) * P).min(b));
                if self.title[lo..hi] == self.cpu[lo..hi] {
                    continue;
                }
                if !self.stale(p) {
                    return Err(());
                }
                for (r, m) in stage_piece(&self.title[lo..hi], &mut self.cpu[lo..hi], usize::MAX).expect("no cap") {
                    self.dirty.push((lo + r, lo + r + m));
                }
                if self.mode != Mode::Whole && (lo, hi) == (p * P, (p + 1) * P) {
                    self.held[p] = now;
                }
            }
            Ok(())
        }

        /// A refresh of `[a, b)`: the pages a refresh copies (`stale`) are
        /// taken, by their changed bytes (in a gap that is the same as a
        /// copy; under shader writes it is `merge_under_writes`, with the
        /// compare for memory that is not watched).
        fn refresh(&mut self, a: usize, b: usize) {
            let now = self.tick();
            for p in a / P..=(b - 1) / P {
                let (lo, hi) = ((p * P).max(a), ((p + 1) * P).min(b));
                if !self.stale(p) {
                    continue;
                }
                for (r, m) in changed_runs(&self.title[lo..hi], &self.cpu[lo..hi]) {
                    self.cpu[lo + r..lo + r + m].copy_from_slice(&self.title[lo + r..lo + r + m]);
                    self.dirty.push((lo + r, lo + r + m));
                }
                if (lo, hi) == (p * P, (p + 1) * P) {
                    self.held[p] = now;
                }
            }
        }

        /// The relay fetches the oldest flight's range.
        fn fetch(&mut self) {
            if self.fetch.is_none() && !self.air.is_empty() {
                self.fetch = Some((self.card.clone(), self.order));
            }
        }

        /// The oldest flight lands (fetched now if it was not): what the
        /// card wrote goes into both sides but for what is still to go up
        /// and what went up after the fetch (`card_merge_relay`).
        fn land(&mut self) {
            let Some(&f) = self.air.front() else {
                return;
            };
            let (now, after) = self.fetch.take().unwrap_or_else(|| (self.card.clone(), self.order));
            let (from, to) = self.flights[f].range;
            let skip: Vec<(usize, usize)> =
                self.dirty.iter().copied().chain(self.sent.iter().filter(|s| s.2 > after).map(|s| (s.0, s.1))).collect();
            for (a, b) in outside(from, to, skip) {
                merge_piece(&now[a..b], &mut self.cpu[a..b], &mut self.title[a..b]);
            }
            // Its card copies' destinations, as its declared ranges: the
            // compare finds what the copy wrote, the merge by difference
            // takes it into title memory (nothing else wrote them since:
            // no refresh, no later copy into them while in the air).
            for &(_, x, n) in self.d_air.iter().filter(|c| c.0 == f) {
                merge_piece(&self.d_card[x..x + n], &mut self.d_held[x..x + n], &mut self.d_title[x..x + n]);
                assert_eq!(self.d_title[x..x + n], self.d_card[x..x + n], "a card copy lands whole");
                assert_eq!(self.d_held[x..x + n], self.d_card[x..x + n]);
            }
            self.d_air.retain(|c| c.0 != f);
            self.air.pop_front();
            self.flights[f].landed = Some(self.tick());
        }

        /// The changed ranges go up, numbered (`Host::card_before`).
        fn send(&mut self) {
            self.order += 1;
            for (a, b) in std::mem::take(&mut self.dirty) {
                self.card[a..b].copy_from_slice(&self.cpu[a..b]);
                self.sent.push((a, b, self.order));
            }
        }

        /// What the title may observe of byte `i` now. The CPU's last write
        /// before the preparing of the flight that wrote the byte last is
        /// ordered ahead of it: the shaders' byte. One after that flight
        /// landed (the title waited for it) is ordered after: the CPU's.
        /// One while the flight was in the air races it: either.
        fn may_be(&self, i: usize) -> Vec<u8> {
            match (self.cpu_last[i], self.gpu_last[i]) {
                (None, None) => vec![self.init[i]],
                (Some((_, c)), None) => vec![c],
                (None, Some((_, g))) => vec![g],
                (Some((t, c)), Some((f, g))) => {
                    let flight = &self.flights[f];
                    if t < flight.prepared {
                        vec![g]
                    } else if flight.landed.is_some_and(|l| l < t) {
                        vec![c]
                    } else {
                        vec![c, g]
                    }
                }
            }
        }

        /// A fill of `[a, b)` at its step (`Batch::card_fill`): plain if no
        /// flight in the air declared it; on the card if the stage finds
        /// nothing unexplained; else after the flights that declared it
        /// landed, plain. The bytes it may hold, and the plain bytes (on
        /// the card: read once the submission is on the queue).
        fn fill(&mut self, a: usize, b: usize) -> (Vec<Vec<u8>>, Option<Vec<u8>>) {
            if self.touches_air(a, b) && self.stage(a, b).is_err() {
                while self.touches_air(a, b) {
                    self.land();
                }
            } else if self.touches_air(a, b) {
                return ((a..b).map(|i| self.may_be(i)).collect(), None);
            }
            ((a..b).map(|i| self.may_be(i)).collect(), Some(self.title[a..b].to_vec()))
        }

        /// A submission: its flight's range is refreshed and declared, a
        /// fill is done before or after that, the sends and the fill go to
        /// the queue, then the flight's shaders write in its range.
        fn submit(&mut self, rng: &mut Rng, seed: u64) {
            self.submit_with(rng, seed, None);
        }

        /// [`Model::submit`], with `copy` (source offset, destination
        /// offset, bytes): a title buffer copy done on the card, recorded
        /// right behind the sends and ahead of the flight's shaders.
        fn submit_with(&mut self, rng: &mut Rng, seed: u64, copy: Option<(usize, usize, usize)>) {
            let (da, db) = rng.range(N);
            let (fa, fb) = rng.range(N);
            let fill_first = rng.below(2) == 0;
            let mut fill = fill_first.then(|| self.fill(fa, fb));
            self.refresh(da, db);
            let prepared = self.clock;
            if !fill_first {
                fill = Some(self.fill(fa, fb));
            }
            let (may, plain) = fill.expect("one fill");
            self.send();
            if let Some((a, x, n)) = copy {
                let bytes = self.card[a..a + n].to_vec();
                self.d_card[x..x + n].copy_from_slice(&bytes);
            }
            let got = plain.unwrap_or_else(|| self.card[fa..fb].to_vec());
            for (k, i) in (fa..fb).enumerate() {
                assert!(
                    may[k].contains(&got[k]),
                    "{:?} seed {seed}: fill byte {i} is {:#x}, may be {:x?}",
                    self.mode,
                    got[k],
                    may[k]
                );
            }
            let f = self.flights.len();
            if let Some((_, x, n)) = copy {
                self.d_air.push((f, x, n));
            }
            self.flights.push(Flight { range: (da, db), prepared, landed: None });
            for _ in 0..1 + rng.below(6) {
                let at = da + rng.below(db - da);
                let mut v = 0x80 | (rng.below(0x80) as u8);
                // A shader write of the byte the CPU side holds cannot be
                // told from no write by any landing (nor by the settle it
                // replaces). Where the journal saw the CPU's writes the
                // CPU side holds the title's byte then, and either is
                // right; where it missed one it does not.
                if v == self.cpu[at] {
                    v ^= 1;
                }
                self.card[at] = v;
                self.gpu_last[at] = Some((f, v));
            }
            self.air.push_back(f);
        }
    }

    /// The model in random order: the title's CPU writes; refreshes of
    /// other submissions (a stage that finds something unexplained waits
    /// for the flights and refreshes); submissions; the relay fetching and
    /// landing. At the end every flight lands and the copy is brought up
    /// to date.
    ///
    /// Every fill and, at the end, every byte of title memory holds what
    /// the title may observe ([`Model::may_be`]): a CPU write from before a
    /// flight is prepared never wins over that flight's shader write, also
    /// where the journal never sees the CPU's writes (`Views`). At the end
    /// the three sides agree.
    ///
    /// Not modelled: a page the journal sees some writes of and misses
    /// others (a page written through two views). There a difference on a
    /// page the journal says was written is sent as the CPU's, as
    /// `merge_under_writes` has always done.
    #[test]
    fn fills_on_the_card_and_landings_keep_every_byte_in_order() {
        for mode in [Mode::Whole, Mode::Journal, Mode::Views] {
            for seed in 1..=400u64 {
                let mut rng = Rng(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1);
                let mut m = Model::new(mode, &mut rng);
                let mut value = 0u8;
                for _ in 0..160 {
                    match rng.below(8) {
                        0..=2 => {
                            value = value.wrapping_add(1) & 0x7f;
                            let at = rng.below(N);
                            m.cpu_write(at, value);
                        }
                        3 => {
                            let (a, b) = rng.range(N);
                            if m.stage(a, b).is_err() {
                                while m.touches_air(a, b) {
                                    m.land();
                                }
                                m.refresh(a, b);
                            }
                        }
                        4 | 5 => m.submit(&mut rng, seed),
                        6 => m.fetch(),
                        _ => m.land(),
                    }
                }
                while !m.air.is_empty() {
                    m.land();
                }
                if mode == Mode::Views {
                    // What the journal never saw: a refresh that copies
                    // whole, nothing in the air.
                    m.dirty.push((0, N));
                    let title = m.title.clone();
                    m.cpu.copy_from_slice(&title);
                } else {
                    m.refresh(0, N);
                }
                m.send();
                for i in 0..N {
                    assert_eq!((m.card[i], m.cpu[i]), (m.title[i], m.title[i]), "{mode:?} seed {seed}: byte {i} on all sides");
                    let may = m.may_be(i);
                    assert!(may.contains(&m.title[i]), "{mode:?} seed {seed}: byte {i} is {:#x}, may be {may:x?}", m.title[i]);
                }
            }
        }
    }

    /// Title buffer copies out of the model's copy (in the card's memory,
    /// its flights in the air) into another host copy, done on the card
    /// where they can be (`crate::host::Batch::card_copy`): the source's
    /// changed title bytes are staged, the destination's copy is brought
    /// up to date, the card copies the source's card side behind the
    /// submission's sends and ahead of its shaders, and the flight's
    /// landing merges the destination by difference. A copy whose stage
    /// fails waits for the flights over its source and is done on the
    /// CPU; one whose destination a copy in the air holds waits for that
    /// landing first (its destination is in the line).
    ///
    /// Every byte the copies write ends, in title memory, as one the title
    /// may observe of the source at the copy's step ([`Model::may_be`]):
    /// what every earlier flight wrote, never what a later one did; and
    /// the source keeps every guarantee of the model without copies.
    #[test]
    fn copies_on_the_card_land_what_in_order_execution_gives() {
        const M: usize = 64;
        let mut done = [0usize; 2];
        for mode in [Mode::Whole, Mode::Journal, Mode::Views] {
            for seed in 1..=400u64 {
                let mut rng = Rng(seed.wrapping_mul(0x2545_f491_4f6c_dd1d) | 1);
                let mut m = Model::new(mode, &mut rng);
                let init: Vec<u8> = (0..M).map(|i| 0x40 | (i as u8 & 0x3f)).collect();
                (m.d_title, m.d_held, m.d_card) = (init.clone(), init.clone(), init.clone());
                let mut d_may: Vec<Vec<u8>> = init.iter().map(|&v| vec![v]).collect();
                let mut value = 0u8;
                for _ in 0..160 {
                    match rng.below(9) {
                        0..=2 => {
                            value = value.wrapping_add(1) & 0x7f;
                            let at = rng.below(N);
                            m.cpu_write(at, value);
                        }
                        3 => {
                            let (a, b) = rng.range(N);
                            if m.stage(a, b).is_err() {
                                while m.touches_air(a, b) {
                                    m.land();
                                }
                                m.refresh(a, b);
                            }
                        }
                        4 => m.submit(&mut rng, seed),
                        5 => {
                            let n = 1 + rng.below(12);
                            let (a, x) = (rng.below(N - n + 1), rng.below(M - n + 1));
                            // Into a destination in the air: it waits.
                            while m.d_air.iter().any(|&(_, y, k)| y < x + n && x < y + k) {
                                m.land();
                            }
                            if m.touches_air(a, a + n) && m.stage(a, a + n).is_ok() {
                                let may: Vec<Vec<u8>> = (a..a + n).map(|i| m.may_be(i)).collect();
                                // `Shadow::update` of the destination.
                                let now = m.d_title[x..x + n].to_vec();
                                m.d_held[x..x + n].copy_from_slice(&now);
                                m.d_card[x..x + n].copy_from_slice(&now);
                                m.submit_with(&mut rng, seed, Some((a, x, n)));
                                d_may[x..x + n].clone_from_slice(&may);
                                done[0] += 1;
                            } else {
                                while m.touches_air(a, a + n) {
                                    m.land();
                                }
                                // On the CPU; the destination's sides take
                                // it at their next refresh.
                                for i in 0..n {
                                    let v = m.title[a + i];
                                    (m.d_title[x + i], m.d_held[x + i], m.d_card[x + i]) = (v, v, v);
                                    d_may[x + i] = m.may_be(a + i);
                                }
                                done[1] += 1;
                            }
                        }
                        6 => m.fetch(),
                        _ => m.land(),
                    }
                }
                while !m.air.is_empty() {
                    m.land();
                }
                assert!(m.d_air.is_empty());
                for i in 0..M {
                    assert_eq!((m.d_card[i], m.d_held[i]), (m.d_title[i], m.d_title[i]), "{mode:?} seed {seed}: byte {i}");
                    assert!(
                        d_may[i].contains(&m.d_title[i]),
                        "{mode:?} seed {seed}: destination byte {i} is {:#x}, may be {:x?}",
                        m.d_title[i],
                        d_may[i]
                    );
                }
                if mode == Mode::Views {
                    m.dirty.push((0, N));
                    let title = m.title.clone();
                    m.cpu.copy_from_slice(&title);
                } else {
                    m.refresh(0, N);
                }
                m.send();
                for i in 0..N {
                    assert_eq!((m.card[i], m.cpu[i]), (m.title[i], m.title[i]), "{mode:?} seed {seed}: byte {i} on all sides");
                    let may = m.may_be(i);
                    assert!(may.contains(&m.title[i]), "{mode:?} seed {seed}: byte {i} is {:#x}, may be {may:x?}", m.title[i]);
                }
            }
        }
        assert!(done[0] > 500 && done[1] > 500, "both ways often: {done:?}");
    }
}

/// Host copies alive (also those only a list, a descriptor pass or a
/// snapshot still holds) and the bytes of title memory they copy.
static LIVE: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// What a host copy holds of a page of title memory, by the write-watch
/// asking after which it took it (0: never): the page's part in the buffer
/// (`whole`), or bytes `[lo, hi)` of the page (`part`). Only the whole was
/// kept before: a page only partly in the ranges asked for (the ends of a
/// submission's span of a copy) was copied again at every refresh.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Held {
    whole: u64,
    part: u64,
    lo: u32,
    hi: u32,
}

impl Held {
    /// Whether bytes `[a, b)` of the page are current, the page last written
    /// at asking `write`.
    fn current(&self, write: u64, a: usize, b: usize) -> bool {
        self.whole != 0 && write <= self.whole
            || self.part != 0 && write <= self.part && self.lo as usize <= a && b <= self.hi as usize
    }

    /// Whether page `page` (this) holds what the title wrote at asking
    /// `write` in its part of title memory `[from, to)`.
    fn holds(&self, page: usize, write: u64, from: usize, to: usize) -> bool {
        let at = page * PAGE;
        let (a, b) = (from.max(at), to.min(at + PAGE));
        a >= b || self.current(write, a - at, b - at)
    }

    /// Bytes `[a, b)` are taken at asking `now` (the page's part in the
    /// buffer being `[full_a, full_b)`): a part still current grows by them.
    fn took(&mut self, now: u64, write: u64, (a, b): (usize, usize), (full_a, full_b): (usize, usize)) {
        let (mut a, mut b) = (a, b);
        if self.part != 0 && write <= self.part && a <= self.hi as usize && self.lo as usize <= b {
            (a, b) = (a.min(self.lo as usize), b.max(self.hi as usize));
        }
        if a <= full_a && full_b <= b {
            *self = Held { whole: now, ..Held::default() };
        } else {
            (self.part, self.lo, self.hi) = (now, a as u32, b as u32);
        }
    }
}

/// What pages of a copy hold ([`Shadow::state_text`]): how many, the
/// lowest and highest write-watch asking a page was last taken at (whole
/// or in part), how many only in part, and how many never.
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
fn held_text(pages: &[Held]) -> String {
    let taken: Vec<u64> = pages.iter().map(|h| h.whole.max(h.part)).filter(|&t| t != 0).collect();
    let parts = pages.iter().filter(|h| h.whole == 0 && h.part != 0).count();
    let never = pages.len() - taken.len();
    match (taken.iter().min(), taken.iter().max()) {
        (Some(lo), Some(hi)) => {
            format!("{} pages taken at askings {lo}..{hi}, {parts} in part, {never} never", pages.len())
        }
        _ => format!("{} pages never taken", pages.len()),
    }
}

/// The bytes of `[a, b)` that `ranges` cover (ranges may overlap each
/// other: each byte once).
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
fn overlap_bytes(ranges: impl Iterator<Item = (usize, usize)>, (a, b): (usize, usize)) -> usize {
    let mut cut: Vec<(usize, usize)> = ranges.map(|(x, y)| (x.max(a), y.min(b))).filter(|(x, y)| x < y).collect();
    cut.sort_unstable();
    let (mut total, mut end) = (0, a);
    for (x, y) in cut {
        let x = x.max(end);
        if y > x {
            total += y - x;
            end = y;
        }
    }
    total
}

/// The runs of `[from, to)` (title addresses) to copy at asking `now`, given
/// the pages' last writes (`written`, in page order) and what the copy holds
/// (`held`, from page `base` on), which is marked as taken; `[lo, hi)` is
/// the buffer. Also the bytes found current only through a page's part.
fn stale_runs(
    held: &mut [Held],
    base: usize,
    (lo, hi): (usize, usize),
    (from, to): (usize, usize),
    now: u64,
    written: &[(usize, u64)],
) -> (Vec<(usize, usize)>, usize) {
    let mut writes = written.iter().peekable();
    let (mut runs, mut parts): (Vec<(usize, usize)>, usize) = (Vec::new(), 0);
    if from >= to {
        return (runs, parts);
    }
    for page in from / PAGE..=(to - 1) / PAGE {
        while writes.next_if(|&&(p, _)| p < page).is_some() {}
        let write = match writes.peek() {
            Some(&&(p, w)) if p == page => w,
            _ => 0,
        };
        let at = page * PAGE;
        let (a, b) = (at.max(from), (at + PAGE).min(to));
        let h = &mut held[page - base];
        if h.current(write, a - at, b - at) {
            if !(h.whole != 0 && write <= h.whole) {
                parts += b - a;
            }
            continue;
        }
        // A kept asking can include a later journal entry from rechecking
        // a reopened page or a title copy in the submission.
        h.took(now.max(write), write, (a - at, b - at), (at.max(lo) - at, (at + PAGE).min(hi) - at));
        match runs.last_mut() {
            Some(run) if run.1 == a => run.1 = b,
            _ => runs.push((a, b)),
        }
    }
    (runs, parts)
}

#[cfg(test)]
mod held_tests {
    use super::{Held, PAGE, held_text, overlap_bytes, stale_runs};

    /// `VICTORY_DUMP_AFTER_BUFFERS_TITLE`'s state line: the askings pages
    /// were taken at (whole or in part), the pages held only in part and
    /// those never taken.
    #[test]
    fn state_lines_name_the_askings_pages_were_taken_at() {
        let whole = |n| Held { whole: n, ..Held::default() };
        let part = Held { part: 7, lo: 0, hi: 64, ..Held::default() };
        assert_eq!(held_text(&[whole(5), part, Held::default(), whole(9)]), "4 pages taken at askings 5..9, 1 in part, 1 never");
        assert_eq!(held_text(&[Held::default(); 2]), "2 pages never taken");
        assert_eq!(held_text(&[]), "0 pages never taken");
    }

    /// Bytes covered by in-flight ranges, each byte once.
    #[test]
    fn overlaps_count_each_byte_once() {
        assert_eq!(overlap_bytes([(0, 100), (50, 150), (200, 300)].into_iter(), (40, 250)), 110 + 50);
        assert_eq!(overlap_bytes([(10, 20), (12, 15)].into_iter(), (0, 100)), 10);
        assert_eq!(overlap_bytes([(300, 400)].into_iter(), (0, 100)), 0);
        assert_eq!(overlap_bytes(std::iter::empty(), (0, 100)), 0);
    }

    #[test]
    fn pages_partly_asked_are_not_copied_again() {
        const P: usize = PAGE;
        // A buffer from P / 2 to 3 P: pages 0, 1, 2.
        let (lo, hi) = (P / 2, 3 * P);
        let mut held = vec![Held::default(); 3];
        // Never taken: copied, page 1 held in part.
        let (runs, parts) = stale_runs(&mut held, 0, (lo, hi), (P + 100, P + 200), 1, &[]);
        assert_eq!((runs, parts), (vec![(P + 100, P + 200)], 0));
        // Asked again, unwritten: nothing; inside the part counts as held.
        let (runs, parts) = stale_runs(&mut held, 0, (lo, hi), (P + 120, P + 200), 2, &[]);
        assert_eq!((runs, parts), (vec![], 80));
        assert!(held[1].holds(1, 0, P + 120, P + 200));
        assert!(!held[1].holds(1, 0, P + 50, P + 200));
        // Next to it: copied, and the part grows.
        let (runs, _) = stale_runs(&mut held, 0, (lo, hi), (P + 200, P + 300), 3, &[]);
        assert_eq!(runs, vec![(P + 200, P + 300)]);
        assert_eq!(held[1], Held { whole: 0, part: 3, lo: 100, hi: 300 });
        // Written after: copied again.
        let (runs, _) = stale_runs(&mut held, 0, (lo, hi), (P + 150, P + 250), 5, &[(1, 4)]);
        assert_eq!(runs, vec![(P + 150, P + 250)]);
        assert_eq!(held[1], Held { whole: 0, part: 5, lo: 150, hi: 250 });
        // The first page's part in the buffer whole, the second partly
        // covered by the last part: page 0 whole, page 1 whole by growth.
        let (runs, _) = stale_runs(&mut held, 0, (lo, hi), (lo, P + 150), 6, &[]);
        assert_eq!(runs, vec![(lo, P + 150)]);
        let (runs, _) = stale_runs(&mut held, 0, (lo, hi), (P + 250, 2 * P), 6, &[]);
        assert_eq!(runs, vec![(P + 250, 2 * P)]);
        assert_eq!(held[0].whole, 6);
        assert_eq!(held[1], Held { whole: 6, ..Held::default() });
        // Whole pages: written ones only, runs joined.
        let (runs, _) = stale_runs(&mut held, 0, (lo, hi), (lo, hi), 8, &[(0, 7), (1, 8)]);
        assert_eq!(runs, vec![(lo, hi)]);
        let (runs, _) = stale_runs(&mut held, 0, (lo, hi), (lo, hi), 9, &[(0, 7), (1, 8)]);
        assert_eq!(runs, vec![]);
        // A write the asking itself found (the same number) is taken.
        let (runs, _) = stale_runs(&mut held, 0, (lo, hi), (2 * P, 3 * P), 10, &[(2, 10)]);
        assert_eq!(runs, vec![(2 * P, 3 * P)]);
        let (runs, _) = stale_runs(&mut held, 0, (lo, hi), (2 * P, 3 * P), 11, &[(2, 10)]);
        assert_eq!(runs, vec![]);
    }

    /// With whole pages only (what the copies kept before), the runs are
    /// those the old walk copied: a write the copy took at or after its
    /// asking is no reason, a page never taken is.
    #[test]
    fn whole_pages_are_copied_as_before() {
        const P: usize = PAGE;
        let (lo, hi) = (0, 4 * P);
        let mut held = vec![Held::default(); 4];
        let (runs, _) = stale_runs(&mut held, 0, (lo, hi), (lo, hi), 3, &[(1, 2)]);
        assert_eq!(runs, vec![(lo, hi)]);
        assert!(held.iter().all(|h| *h == Held { whole: 3, ..Held::default() }));
        let (runs, _) = stale_runs(&mut held, 0, (lo, hi), (lo, hi), 5, &[(1, 4), (3, 5)]);
        assert_eq!(runs, vec![(P, 2 * P), (3 * P, 4 * P)]);
        assert_eq!(held[2].whole, 3);
    }

    #[test]
    fn a_rechecked_write_in_a_kept_asking_is_copied_once() {
        let mut held = [Held::default()];
        let range = (0, PAGE);
        let written = [(0, 5)];
        assert_eq!(stale_runs(&mut held, 0, range, range, 3, &written).0, [range]);
        assert_eq!(held[0].whole, 5);
        assert!(stale_runs(&mut held, 0, range, range, 3, &written).0.is_empty());
    }
}

/// For `VICTORY_RETIRE_LAG`'s bound (`crate::host::retire`): what it has in
/// the card's memory.
impl crate::host::CardBytes for Arc<Shadow> {
    fn card_bytes(&self) -> u64 {
        self.card.as_ref().map_or(0, |card| card.size)
    }
}

impl Drop for Shadow {
    fn drop(&mut self) {
        if self.place.is_some() {
            // Never counted with the copies (`Shadow::placed`).
            #[cfg(windows)]
            crate::inplace::gone(self.window, self.len);
            return;
        }
        LIVE[0].fetch_sub(1, Ordering::Relaxed);
        LIVE[1].fetch_sub(self.len, Ordering::Relaxed);
        if crate::host::va_log()
            && let Some((from, to)) = crate::host::buffer_va(&self.buffer)
        {
            let (started, finished) = crate::host::submission_numbers();
            tracing::info!(
                "va: freed {from:#x}..{to:#x} title {:#x}+{:#x} window={} card={} submissions started {started} finished {finished}",
                self.start,
                self.len,
                self.window,
                self.card.is_some()
            );
        }
        if self.window && hot_binds() != 0 {
            let secs = self.made.elapsed().as_secs_f64().max(1.0);
            let rate = (*self.binds.get_mut() as f64 / secs) as u64;
            let mut history = BIND_HISTORY.lock().unwrap_or_else(|e| e.into_inner());
            let history = history.get_or_insert_with(std::collections::HashMap::new);
            if history.len() < 1 << 16 {
                history.insert((self.start, self.len), rate);
            }
        }
        if self.kept.get_mut().unwrap_or_else(|e| e.into_inner()).1 {
            KEPT_BYTES.fetch_sub(self.len, Ordering::Relaxed);
        }
        let window = self.window;
        if let Some(card) = &mut self.card {
            // Counted if this drop waited `VICTORY_RETIRE_LAG`.
            crate::guards::late(card.size);
            if window {
                WINDOW_CARD_BYTES.fetch_sub(card.size, Ordering::Relaxed);
            } else {
                CARD_BYTES[0].fetch_sub(card.size, Ordering::Relaxed);
            }
            if card.before.get_mut().unwrap_or_else(|e| e.into_inner()).is_some() {
                CARD_BYTES[1].fetch_sub(card_hash_bytes(card.size), Ordering::Relaxed);
            }
        }
    }
}

/// Whether a copy's snapshot is kept from one submission to the next and
/// only the pieces that changed in between are taken again
/// (`VICTORY_KEEP_SNAPSHOTS=1`; off by default).
///
/// A snapshot is the copy's bytes before a submission, to find what its
/// shaders wrote. Taken anew for every submission it is 1,050 MB of copying
/// a frame (72-86 ms in gameplay, runs 61 and 62) for buffers of which
/// 100 MB changed. Kept, a piece of it is taken again only after something
/// changed the copy there: a refresh from title memory ([`Shadow::copy`]),
/// shader writes found after a submission, or the bytes put back then
/// ([`Shadow::copy_back`]).
///
/// What it assumes, and why it is not on by default: that nothing else
/// writes a copy. A shader that writes a buffer through a view we did not
/// declare as written (we declare the unordered-access views of shaders
/// that can store) changes the copy unseen; with a fresh snapshot that
/// write is simply never put back, with a kept one it would be taken for a
/// write of a later submission and put back then, over whatever the title
/// wrote there since.
fn keeps() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_KEEP_SNAPSHOTS").is_some_and(|v| v == "1"))
}

/// Bytes of the snapshots kept, and the most that may be.
static KEPT_BYTES: AtomicU64 = AtomicU64::new(0);
/// `VICTORY_KEEP_SNAPSHOTS_MB`, 256 unless set (it was 768: run 80, with
/// kept snapshots beside copies in the card's memory, ran the PC out of
/// memory in 27 s; kept snapshots are the PC's memory, all of it resident).
fn kept_most() -> u64 {
    static MOST: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MOST.get_or_init(|| {
        std::env::var("VICTORY_KEEP_SNAPSHOTS_MB").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(256) << 20
    })
}

/// The 64 KiB pieces, cut at multiples of 64 KiB of title memory, that
/// hold offsets `[from, to)` of a copy of memory from `start` on
/// (`from < to`); piece 0 holds offset 0.
fn pieces_of(start: usize, from: usize, to: usize) -> std::ops::Range<usize> {
    let first = start / PIECE;
    (start + from) / PIECE - first..(start + to - 1) / PIECE - first + 1
}

/// Where thread `i` of `threads` begins to compare offsets `[from, to)` of
/// a copy of memory from `start` on ([`Shadow::differing`]), `to` for
/// `i == threads`: at its even share, moved down to where its 64 KiB piece
/// (of title memory) begins, but not below `from`. When `from` lies in a
/// piece the copy holds only part of (a copy that does not begin at a
/// multiple of 64 KiB), that piece begins before offset 0: the offset is
/// held at 0 and then at `from`. It went below zero there before (a wrap
/// in release builds): the first thread was handed an empty share, and
/// what the card wrote in it never went back to title memory.
fn cut_at(start: usize, from: usize, to: usize, threads: usize, i: usize) -> usize {
    if i == threads {
        return to;
    }
    let at = from + (to - from) / threads * i;
    let into = (start + at) % PIECE;
    #[cfg(feature = "diagnostics")]
    if into > at {
        static BELOW: AtomicU64 = AtomicU64::new(0);
        let n = BELOW.fetch_add(1, Ordering::Relaxed) + 1;
        if n.is_power_of_two() {
            tracing::info!(
                times = n,
                start,
                from,
                "a compare's first cut before the copy's start (held at its start)"
            );
        }
    }
    at.saturating_sub(into).max(from)
}

/// The offsets that piece `piece` holds of a copy of `len` bytes of memory
/// from `start` on.
fn piece_at(start: usize, len: usize, piece: usize) -> (usize, usize) {
    let first = start / PIECE;
    let lo = ((first + piece) * PIECE).saturating_sub(start);
    let hi = ((first + piece + 1) * PIECE - start).min(len);
    (lo, hi)
}

/// Of offsets `[from, to)` of a copy of `len` bytes of memory from `start`
/// on: the parts in pieces that none of `held` (offsets) touches, piece by
/// piece. For `crate::cross_copy`'s mend between a submission's lists:
/// a piece one of the submission's declared ranges holds is compared after
/// its lists and must keep the hash from before them (hashing it again in
/// the middle would hide what earlier lists' shaders wrote in it); only
/// the others are hashed again.
fn parts_in_free_pieces(start: usize, len: usize, from: usize, to: usize, held: &[(usize, usize)]) -> Vec<(usize, usize)> {
    let to = to.min(len);
    if from >= to {
        return Vec::new();
    }
    pieces_of(start, from, to)
        .filter_map(|piece| {
            let (lo, hi) = piece_at(start, len, piece);
            let free = !held.iter().any(|&(a, e)| a < hi && lo < e);
            let (a, b) = (lo.max(from), hi.min(to));
            (free && a < b).then_some((a, b))
        })
        .collect()
}

#[cfg(test)]
mod piece_tests {
    use super::{PIECE, cut_at, parts_in_free_pieces, piece_at, pieces_of};

    /// A copy that begins 0x100 into a piece: its first piece is short.
    #[test]
    fn parts_are_kept_only_in_pieces_no_declared_range_touches() {
        let (start, len) = (5 * PIECE + 0x100, 4 * PIECE);
        let first = PIECE - 0x100;
        // Offsets 0x80..first+0x80: the end of piece 0 and the start of 1.
        let parts = |held: &[(usize, usize)]| parts_in_free_pieces(start, len, 0x80, first + 0x80, held);
        assert_eq!(parts(&[]), [(0x80, first), (first, first + 0x80)]);
        // A declared range anywhere in piece 0 (not meeting the part).
        assert_eq!(parts(&[(0, 0x10)]), [(first, first + 0x80)]);
        // One in piece 1, and one over both; half open at the piece's line.
        assert_eq!(parts(&[(first + PIECE - 1, first + PIECE + 5)]), [(0x80, first)]);
        assert_eq!(parts(&[(first - 1, first + 1)]), vec![]);
        assert_eq!(parts(&[(first + PIECE, first + 2 * PIECE)]), [(0x80, first), (first, first + 0x80)]);
        // Cut to the copy; no bytes.
        assert_eq!(parts_in_free_pieces(start, len, len - 4, len + 100, &[]), [(len - 4, len)]);
        assert_eq!(parts_in_free_pieces(start, len, 0x80, 0x80, &[]), vec![]);
    }

    /// The compare's shares, for copies that begin anywhere in a piece and
    /// ranges that begin anywhere in the copy's first pieces: they follow
    /// one another from `from` to `to` (each byte compared once, none left
    /// out), and each after the first begins where a piece of title memory
    /// does. A range that begins inside the copy's first, partial piece
    /// gave the first share an offset below zero.
    #[test]
    fn compare_shares_cover_ranges_from_unaligned_starts() {
        const MIB: usize = 1 << 20;
        let starts =
            [0, 1, 4096, PIECE / 2, PIECE - 1, PIECE + 77, 5 * PIECE + 12345, (7 << 30) + 0x3000];
        for start in starts {
            for from in [0, 1, 0x1000, PIECE / 2, PIECE - 1, PIECE, 3 * PIECE + 5] {
                for len in [32 * MIB, 32 * MIB + 3, 100 * MIB + PIECE / 3, 129 * MIB] {
                    let to = from + len;
                    let threads = (len / (16 * MIB)).clamp(1, 8);
                    let cuts: Vec<usize> =
                        (0..=threads).map(|i| cut_at(start, from, to, threads, i)).collect();
                    assert_eq!(cuts[0], from, "{start:#x} {from:#x} {len:#x}");
                    assert_eq!(cuts[threads], to, "{start:#x} {from:#x} {len:#x}");
                    for pair in cuts.windows(2) {
                        assert!(pair[0] < pair[1], "{start:#x} {from:#x} {len:#x}: {cuts:x?}");
                    }
                    for &c in &cuts[1..threads] {
                        assert_eq!((start + c) % PIECE, 0, "{start:#x} {from:#x} {len:#x}: {c:#x}");
                    }
                }
            }
        }
    }

    /// The pieces cover a copy without gaps, each cut where the compare
    /// cuts (at multiples of 64 KiB of title memory).
    #[test]
    fn pieces_cover_the_copy_as_the_compare_cuts_it() {
        for start in [0usize, 1, 4096, PIECE - 1, PIECE, PIECE + 77, 5 * PIECE + 12345] {
            for len in [1usize, 100, PIECE - 1, PIECE, PIECE + 1, 3 * PIECE + 500] {
                let count = pieces_of(start, 0, len).end;
                let mut at = 0;
                for piece in 0..count {
                    let (lo, hi) = piece_at(start, len, piece);
                    assert_eq!(lo, at, "{start} {len} {piece}");
                    // As `Shadow::differing` cuts: to the next multiple.
                    let n = (PIECE - (start + at) % PIECE).min(len - at);
                    assert_eq!(hi, at + n, "{start} {len} {piece}");
                    assert_eq!(pieces_of(start, lo, hi), piece..piece + 1);
                    assert_eq!(pieces_of(start, hi - 1, hi), piece..piece + 1);
                    at = hi;
                }
                assert_eq!(at, len, "{start} {len}");
                assert_eq!(pieces_of(start, 0, len), 0..count);
            }
        }
    }
}

/// Copies of windows outside buffers let go since the start, and their
/// bytes.
static LET_GO: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// For the memory line: the windows let go since the start and their
/// bytes, and of the bytes of the windows alive, how many lie between the
/// lowest and the highest address ever asked for in each.
#[cfg(feature = "diagnostics")]
pub(crate) fn windows() -> [u64; 3] {
    let asked: u64 = {
        let loose = LOOSE.lock().unwrap_or_else(|e| e.into_inner());
        loose
            .values()
            .map(|s| {
                let low = s.asked[0].load(Ordering::Relaxed);
                let high = s.asked[1].load(Ordering::Relaxed);
                high.saturating_sub(low)
            })
            .sum()
    };
    [LET_GO[0].load(Ordering::Relaxed), LET_GO[1].load(Ordering::Relaxed), asked]
}

/// For the memory line, of the windows alive: the bytes of their pages
/// ever copied from title memory (the rest of each window is memory the
/// host zeroed and nothing read: what a window made no bigger than what is
/// read would not hold); the windows a descriptor slot shows and their
/// bytes (they stay until the title writes the slot again); the windows a
/// list or a pass over the heap holds and their bytes; the windows asked
/// for without a length (root views, which keep the 4 MiB grid) and their
/// bytes; and the window grid in bytes ([`window`]).
#[cfg(feature = "diagnostics")]
pub(crate) fn window_use() -> [u64; 8] {
    let mut out = [0u64; 8];
    let loose = LOOSE.lock().unwrap_or_else(|e| e.into_inner());
    for s in loose.values() {
        let copied = s.copied.lock().unwrap_or_else(|e| e.into_inner());
        let pages = copied.iter().filter(|h| h.whole != 0 || h.part != 0).count() as u64;
        out[0] += (pages * PAGE as u64).min(s.len);
        if crate::host::references(&s.buffer) > 1 {
            out[1] += 1;
            out[2] += s.len;
        }
        if Arc::strong_count(s) > 1 {
            out[3] += 1;
            out[4] += s.len;
        }
        if s.unsized_asks.load(Ordering::Relaxed) > 0 {
            out[5] += 1;
            out[6] += s.len;
        }
    }
    out[7] = window();
    out
}

/// Lets go of the copies of windows outside buffers that nothing names any
/// more. They were never freed, and the world's streaming keeps asking for
/// new ones: 648 windows (2.8 GB) when the cutscene began, 974 (4.3 GB)
/// eight minutes later (run 24). A window goes when
/// - only the table of windows holds its copy: no list not yet reset reads
///   or writes it, no pass over the heap keeps its range, no submission is
///   comparing it;
/// - only the copy holds its host buffer: no descriptor slot views it (a
///   slot keeps the buffer it views, `HostHeap::kept`), so no draw can read
///   it through a slot made earlier;
/// - nothing asked for it for `IDLE_MS` and `IDLE_FRAMES` frames.
///
/// The next read of that memory makes a new copy and copies the window
/// again. Called before a submission starts, by the thread that submits.
pub(crate) fn let_go_idle() {
    const IDLE_FRAMES: u64 = 4;
    // (`VICTORY_RETIRE_REREGISTERED`; nothing is held without it.)
    if REREGISTERED.load(Ordering::Relaxed) != 0
        && let Some(hold) = reregistered_hold()
    {
        retire_held(hold);
    }
    let gone: Vec<Arc<Shadow>> = {
        // Held from the look to the removal: `loose` hands a copy out
        // under the same lock, so none is handed out in between.
        let mut map = LOOSE.lock().unwrap_or_else(|e| e.into_inner());
        if map.is_empty() {
            return;
        }
        let idle_ms = crate::host::ram_idle_ms(crate::host::available_physical_ram());
        let idle: Vec<(u64, u64)> = map
            .iter()
            .filter(|(_, s)| {
                Arc::strong_count(s) == 1
                    && crate::host::long_ago(s.used.load(Ordering::Relaxed), idle_ms, IDLE_FRAMES)
                    && crate::host::references(&s.buffer) == 1
            })
            .map(|(key, _)| *key)
            .collect();
        idle.into_iter().filter_map(|key| map.remove(&key)).collect()
    };
    if !gone.is_empty() {
        let (went, bytes) = (gone.len(), gone.iter().map(|s| s.len).sum::<u64>());
        crate::host::trail(|| {
            format!("sweep: {went} host copies of windows of title memory let go ({} KiB), held by no list and no slot", bytes >> 10)
        });
    }
    for shadow in gone {
        LET_GO[0].fetch_add(1, Ordering::Relaxed);
        LET_GO[1].fetch_add(shadow.len, Ordering::Relaxed);
        // Nothing runs now and nothing names it: freed at once unless a
        // submission is running after all.
        crate::host::retire(shadow);
    }
}

/// For the memory line: host copies alive and their bytes, of them the
/// windows of memory outside buffers and their bytes, and the snapshot
/// buffers kept for reuse and the bytes they reserve.
#[cfg(feature = "diagnostics")]
pub(crate) fn memory() -> [u64; 6] {
    let (windows, window_bytes) = {
        let loose = LOOSE.lock().unwrap_or_else(|e| e.into_inner());
        // Each copy once: a window may stand under several keys.
        let mut seen = std::collections::HashSet::new();
        let bytes: u64 = loose
            .values()
            .filter(|s| seen.insert(Arc::as_ptr(s) as usize))
            .map(|s| s.len)
            .sum();
        (seen.len() as u64, bytes)
    };
    let (kept, kept_bytes) = {
        let pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
        (pool.len() as u64, pool.iter().map(|v| v.capacity() as u64).sum::<u64>())
    };
    [
        LIVE[0].load(Ordering::Relaxed),
        LIVE[1].load(Ordering::Relaxed),
        windows,
        window_bytes,
        kept,
        kept_bytes,
    ]
}

// SAFETY: D3D12 resources are free-threaded; `data` is a persistent mapping
// written only on the submitting thread.
unsafe impl Send for Shadow {}
// SAFETY: as above.
unsafe impl Sync for Shadow {}

impl Shadow {
    /// The host GPU address of a title address inside the buffer.
    pub(crate) fn gpu(&self, address: u64) -> u64 {
        self.gpu + (address - self.start)
    }

    /// The title memory the copy is of: its start and length.
    pub(crate) fn span(&self) -> (u64, u64) {
        (self.start, self.len)
    }

    /// The offset of a title address in the copy, if it lies in it.
    pub(crate) fn offset_in(&self, address: u64) -> Option<u64> {
        address.checked_sub(self.start).filter(|&at| at < self.len)
    }

    /// Bytes from a title address to the buffer's end.
    pub(crate) fn left(&self, address: u64) -> u64 {
        (self.start + self.len).saturating_sub(address)
    }

    /// `VICTORY_DUMP_AFTER_BUFFERS_TITLE` (`crate::capture::after_title`):
    /// what the copy holds of `[address, address + len)` now (an op that
    /// reads it being recorded; its refresh runs at the submission): the
    /// write-watch askings its pages were last taken at ([`held_text`]),
    /// the bytes of it that shaders of submissions not yet copied back may
    /// be writing (no refresh copies title memory over them, and title
    /// memory there is older than the copy), and for a copy in the card's
    /// memory the bytes changed on the CPU's side not yet sent to the
    /// card's. Pages taken at different askings hold title bytes of
    /// different moments: whether that mixes two generations of one
    /// buffer depends on what the title wrote between.
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    pub(crate) fn state_text(&self, address: u64, len: u64) -> String {
        let (a, b) = self.inside(address as usize, len as usize);
        if a >= b {
            return "no bytes in the copy".into();
        }
        let start = self.start as usize;
        let (first, last) = ((start + a) / PAGE - start / PAGE, (start + b - 1) / PAGE - start / PAGE);
        let held = {
            let copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
            held_text(copied.get(first..=last).unwrap_or(&[]))
        };
        let in_flight = {
            let pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
            overlap_bytes(pending.iter().copied(), (start + a, start + b))
        };
        let behind = self.card.as_ref().map(|card| {
            let dirty = card.dirty.lock().unwrap_or_else(|e| e.into_inner());
            overlap_bytes(dirty.iter().copied(), (a, b))
        });
        let behind = behind.map_or_else(String::new, |n| format!(", card side behind {n} bytes"));
        format!("{held}; shader writes not copied back over {in_flight} bytes{behind}")
    }

    /// Whether the memory behind the copy turned out not to be write-watched:
    /// every refresh then copies its whole range.
    pub(crate) fn unwatched(&self) -> bool {
        self.watched.load(Ordering::Relaxed) == NOT_WATCHED
    }

    /// The copy's own number (see the field).
    pub(crate) fn id(&self) -> u64 {
        self.id
    }

    /// The title buffer's start and bytes (`crate::title_race`'s lines).
    #[cfg(feature = "diagnostics")]
    pub(crate) fn title_span(&self) -> (u64, u64) {
        (self.start, self.len)
    }

    /// The copy's bytes at offset `at` on (the CPU side's, for a copy in the
    /// card's memory), as many as `out` holds and the copy has; the rest of
    /// `out` is left. For the race check (`crate::title_race`), on the
    /// submitting thread.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn cpu_bytes(&self, at: usize, out: &mut [u8]) {
        if self.place.is_some() || at >= self.len as usize {
            return;
        }
        let n = out.len().min(self.len as usize - at);
        // SAFETY: inside the copy's mapping (checked above). Another thread
        // may be writing other bytes of it; each byte read is one it held.
        unsafe { std::ptr::copy_nonoverlapping(self.data.add(at), out.as_mut_ptr(), n) };
    }

    /// Offset of a title address from the buffer's start.
    pub(crate) fn offset(&self, address: u64) -> u64 {
        address - self.start + self.place.as_ref().map_or(0, |place| place.1)
    }

    /// Title memory `[start, start + len)` in place: `placed` is a buffer
    /// over it in a heap opened on it. Shaped as a copy so that everything
    /// that binds, views or keeps a copy works on it unchanged; what
    /// copies does nothing ([`Shadow::update`], [`Shadow::gpu_writes`]).
    #[cfg(windows)]
    fn placed(placed: crate::inplace::Placed, start: u64, len: u64, window: bool) -> Shadow {
        crate::host::name(&placed.buffer, || format!("title memory {start:#x}+{len:#x} in place"));
        let mut shadow = Shadow::new(placed.buffer, start as *mut u8, placed.gpu, start, len);
        // Not a copy: not counted with them, and nothing asks what the
        // title wrote there.
        LIVE[0].fetch_sub(1, Ordering::Relaxed);
        LIVE[1].fetch_sub(len, Ordering::Relaxed);
        *shadow.watched.get_mut() = NOT_WATCHED;
        shadow.window = window;
        shadow.place = Some((placed.heap, placed.bias));
        shadow
    }

    /// Brings `len` bytes at `address` up to date when `list` is submitted,
    /// and keeps the copy alive until the list is reset.
    pub(crate) fn refresh(self: &Arc<Self>, list: &HostList, address: u64, len: u64) {
        if self.window {
            self.binds.fetch_add(1, Ordering::Relaxed);
        }
        let len = len.min(self.start + self.len - address);
        list.defer_refresh(self, address as usize, len as usize);
    }

    fn new(buffer: ID3D12Resource, data: *mut u8, gpu: u64, start: u64, len: u64) -> Shadow {
        let pages = (start + len).div_ceil(PAGE as u64) - start / PAGE as u64;
        LIVE[0].fetch_add(1, Ordering::Relaxed);
        LIVE[1].fetch_add(len, Ordering::Relaxed);
        Shadow {
            buffer,
            data,
            gpu,
            start,
            len,
            copied: Mutex::new(vec![Held::default(); pages as usize]),
            watched: AtomicU8::new(0),
            pending: Mutex::default(),
            flights: Mutex::default(),
            before: Mutex::default(),
            kept: Mutex::default(),
            used: AtomicU64::new(crate::host::moment()),
            asked: [AtomicU64::new(u64::MAX), AtomicU64::new(0)],
            unsized_asks: AtomicU64::new(0),
            id: {
                static NEXT: AtomicU64 = AtomicU64::new(1);
                NEXT.fetch_add(1, Ordering::Relaxed)
            },
            card: None,
            window: false,
            binds: AtomicU64::new(0),
            binds_seen: AtomicU64::new(0),
            made: std::time::Instant::now(),
            place: None,
            declared_ever: AtomicBool::new(false),
        }
    }

    /// `[address, address + len)` cut to the buffer, as offsets in the copy.
    fn inside(&self, address: usize, len: usize) -> (usize, usize) {
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let from = address.clamp(start, end);
        (from - start, (address + len).clamp(from, end) - start)
    }

    /// Shaders of `list` may write `[address, address + len)` of the copy
    /// (unordered access): after the list's submission has run, the range
    /// is copied back into title memory, where the title reads it; until
    /// then no refresh copies title memory over it. Call after the
    /// [`Shadow::refresh`] that gives the shaders the title's data.
    ///
    /// shortcut: what shaders wrote is found by keeping the range's bytes
    /// before the submission (a copy per declared range and submission);
    /// a GPU-side dirty mask would save that if big ranges make it slow.
    pub(crate) fn gpu_writes(self: &Arc<Self>, list: &HostList, address: u64, len: u64) {
        // In place the shaders write title memory itself: no snapshot, no
        // compare, nothing to copy back, and no wait on its account.
        // shortcut: another host copy of the same bytes (a title buffer
        // inside this one with a copy of its own, a texture in it) is not
        // told: the card's writes are not seen by write watching.
        note_card_write(address as usize, len.min(self.left(address)) as usize);
        if self.place.is_some() {
            return;
        }
        self.declared_ever.store(true, Ordering::Relaxed);
        let len = len.min(self.left(address));
        list.defer_gpu_write(self, address as usize, len as usize);
    }

    /// At submission, after the range's refresh: a submitted list's shaders
    /// write this range. Its bytes are kept to tell later what the GPU wrote:
    /// one snapshot per copy and submission, each byte taken once, when the
    /// first range holding it is declared (the world declares overlapping
    /// views of its 174 MB heap dozens of times, from different offsets: a
    /// snapshot grown to cover each was copied whole every time), in reused
    /// memory (fresh snapshots cost ~2.3 million page faults per world
    /// frame).
    pub(crate) fn writing(&self, address: usize, len: usize) {
        note_card_write(address, len);
        if self.place.is_some() {
            return;
        }
        self.declared_ever.store(true, Ordering::Relaxed);
        let range = (address, address + len);
        let mut pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        // With the copy-back on its own thread: counted for this submission
        // (once), whether or not an earlier one still holds the range.
        if relay() {
            self.flights.lock().unwrap_or_else(|e| e.into_inner()).declare(range, PREPARED.load(Ordering::Relaxed));
        }
        // Dispatches declare the same ranges thousands of times.
        if pending.contains(&range) {
            return;
        }
        // In the card's memory: no snapshot. What shaders wrote is found on
        // the card (`Host::card_before` reads the declared ranges from the
        // lists).
        if self.card.is_some() {
            pending.push(range);
            return;
        }
        // The parts no declared range holds yet: their bytes are taken now,
        // just after the range's refresh (a part declared earlier has not
        // been refreshed since, and keeps the bytes taken then).
        let mut parts = vec![self.inside(address, len)];
        for &(a, e) in pending.iter() {
            let (a, e) = self.inside(a, e - a);
            let mut rest = Vec::with_capacity(parts.len() + 1);
            for (from, to) in parts {
                if e <= from || a >= to {
                    rest.push((from, to));
                    continue;
                }
                if from < a {
                    rest.push((from, a));
                }
                if e < to {
                    rest.push((e, to));
                }
            }
            parts = rest;
        }
        pending.push(range);
        let taken: usize = parts.iter().map(|&(from, to)| to.saturating_sub(from)).sum();
        BACK_CLASS[usize::from(!self.window)].fetch_add(taken as u64, Ordering::Relaxed);
        let total = self.len as usize;
        let mut before = self.before.lock().unwrap_or_else(|e| e.into_inner());
        let snapshot = before.get_or_insert_with(|| pooled(total));
        if keeps() {
            // Piece by piece, and only the pieces not known current. A
            // piece the part holds whole is current from now on; of a
            // piece it holds partly only the part's bytes are taken, as
            // without the switch, and it is taken again next time (the
            // rest of it may belong to a range declared earlier, whose
            // bytes stay as they were taken).
            let mut kept = self.kept.lock().unwrap_or_else(|e| e.into_inner());
            if kept.0.is_empty() {
                kept.0 = vec![false; self.pieces(0, total.max(1)).end];
            }
            for (from, to) in parts {
                if from >= to {
                    continue;
                }
                for piece in self.pieces(from, to) {
                    if kept.0[piece] {
                        continue;
                    }
                    let (lo, hi) = self.piece(piece);
                    let whole = from <= lo && hi <= to;
                    let (lo, hi) = (lo.max(from), hi.min(to));
                    // SAFETY: as below; `hi <= total`.
                    unsafe {
                        std::ptr::copy_nonoverlapping(self.data.add(lo), snapshot.as_mut_ptr().add(lo), hi - lo);
                    }
                    kept.0[piece] = whole;
                }
            }
            return;
        }
        if wide_back() {
            // Noted, and taken with the submission's other snapshots when
            // its refreshes are done (`take_snapshots`): the range is
            // declared from here on, so nothing changes its bytes before
            // then. The snapshot's memory stays where it is until the
            // range is done with (`copy_back_done`).
            let mut snaps = SNAPS.lock().unwrap_or_else(|e| e.into_inner());
            let (data, snapshot) = (self.data as usize, snapshot.as_mut_ptr() as usize);
            snaps.extend(parts.into_iter().filter(|&(from, to)| from < to).map(|(from, to)| (data + from, snapshot + from, to - from)));
            return;
        }
        for (from, to) in parts {
            if from < to {
                // SAFETY: the copy's mapping and the snapshot's allocation
                // (`pooled`) both hold `total` bytes, and `to <= total`.
                unsafe {
                    copy_wide(self.data.add(from), snapshot.as_mut_ptr().add(from), to - from);
                }
            }
        }
    }

    /// After the submission ran: copies the bytes its shaders wrote back
    /// into title memory (unmapped pages left alone), and only those: the
    /// title's threads write the same buffers while the GPU runs (its
    /// command memory shares the big GPU heap with what shaders write), and
    /// putting back the copy's older bytes there broke the title's own
    /// records (a fence list read as -1, title+0x4e9b54a). Returns the bytes
    /// written. The range must lie in ranges declared with
    /// [`Shadow::writing`] and not yet done: `Host::execute` passes the
    /// union of a submission's ranges, each byte once, then calls
    /// [`Shadow::copy_back_done`].
    pub(crate) fn copy_back(&self, address: usize, len: usize) -> usize {
        self.copy_back_with(address, len, None)
    }

    /// [`Shadow::copy_back`]; `found`, if given, is the pieces of the range
    /// that differ from the snapshot, found beforehand ([`find_all`]).
    pub(crate) fn copy_back_with(&self, address: usize, len: usize, found: Option<Vec<(usize, usize)>>) -> usize {
        if self.place.is_some() {
            return 0;
        }
        let snapshot = self.before.lock().unwrap_or_else(|e| e.into_inner());
        let mut written = 0;
        let (from, to) = self.inside(address, len);
        let start = self.start as usize;
        self.compared(from, to);
        if let Some(before) = &*snapshot
            && from < to
        {
            // SAFETY: `writing` set the snapshot's bytes of every declared
            // range, at the copy's offsets.
            let before = unsafe { std::slice::from_raw_parts(before.as_ptr().add(from), to - from) };
            // By 64 KiB piece: the copy compared with its bytes before the
            // submission (on several threads: gigabytes a frame, bound by
            // memory speed), title memory read only where the GPU wrote.
            #[cfg(feature = "diagnostics")]
            let scanning = std::time::Instant::now();
            let differing = match found {
                Some(found) => found,
                None => self.differing(from, to, before),
            };
            #[cfg(feature = "diagnostics")]
            let syncing = {
                use crate::copystat::{C, add};
                add(C::BackScanUs, scanning.elapsed().as_micros() as u64);
                add(C::BackDiffer, differing.len() as u64);
                std::time::Instant::now()
            };
            // Where the copy changes (the GPU wrote, and below the title's
            // bytes come in), a kept snapshot is no longer current.
            for &(at, n) in &differing {
                self.changed(at, at + n);
            }
            let mut title = vec![0u8; PIECE];
            for (at, n) in differing {
                // SAFETY: inside the mapping; only the submitting thread
                // writes it.
                let host = unsafe { std::slice::from_raw_parts_mut(self.data.add(at), n) };
                let old = &before[at - from..at - from + n];
                // From the first byte that differs to the last: title
                // memory is read and written there only (a shader that sets
                // a few words of a piece cost a read, a walk and a write of
                // all 64 KiB of it).
                let Some(first) = first_difference(host, old) else {
                    continue;
                };
                let last = last_difference(host, old).unwrap_or(first);
                let (at, n) = (at + first, last + 1 - first);
                let (host, old) = (&mut host[first..=last], &old[first..=last]);
                let title = &mut title[..n];
                #[cfg(feature = "diagnostics")]
                let mut race = crate::title_race::back_begin(start + at, n);
                if !crate::host::read_into((start + at) as *const u8, title) {
                    // The copy keeps what shaders wrote; the next refresh
                    // puts title memory's zeros back.
                    crate::watch::unreadable(start + at, n);
                    continue;
                }
                #[cfg(feature = "diagnostics")]
                crate::title_race::back_keep(&mut race, title);
                // Title memory with the GPU's bytes put in; the copy takes
                // the title's bytes in turn.
                // The GPU's byte where the copy's byte is not what it was
                // before the submission, else the title's
                // (`crate::simd::back_piece`).
                if crate::simd::back_piece(title, host, old) {
                    #[cfg(feature = "diagnostics")]
                    let _ours = {
                        let path = crate::title_race::BackPath::PcSettled;
                        crate::title_race::back_check(race, title, path, (self.id, self.start, self.len));
                        crate::title_race::ours()
                    };
                    crate::host::shaders_wrote(start + at, &title[..n.min(title.len())]);
                    crate::pick_fresh::back_write(self.id, start + at, n);
                    #[cfg(feature = "diagnostics")]
                    crate::geo_lag::back_write(self.id, start + at, n);
                    crate::watch::writing(start + at, n);
                    crate::host::write_mapped((start + at) as *mut u8, title.as_ptr(), n);
                    written += n;
                }
            }
            // Our write shows as a title write at the copy's next refresh,
            // which copies those pages once more (some dozens of MB a
            // frame). Asking about the whole range here, to note them
            // current, cost more: 19-31 askings a frame over 110-174 MB of
            // view memory, each a walk of its guards.
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::BackSyncUs, syncing.elapsed().as_micros() as u64);
        }
        written
    }

    /// Offsets `[from, to)` of the copy are compared with the snapshot: for
    /// the frame line's counts.
    fn compared(&self, from: usize, to: usize) {
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::BackCompared, (to - from) as u64);
        let (bytes, ranges) = if self.window { (2, 5) } else { (3, 6) };
        BACK_CLASS[bytes].fetch_add((to - from) as u64, Ordering::Relaxed);
        BACK_CLASS[ranges].fetch_add(1, Ordering::Relaxed);
        if !self.window && self.len >= 1 << 20 {
            BACK_CLASS[4].fetch_add((to - from) as u64, Ordering::Relaxed);
        }
    }

    /// [`relay`]: the declared range `[address, address + len)` of a copy
    /// in the PC's memory is about to be looked through
    /// (`crate::shadow::find_all`) by the thread that settles: counted as
    /// [`Shadow::copy_back_with`] counts it.
    pub(crate) fn relay_compared(&self, address: usize, len: usize) {
        let (from, to) = self.inside(address, len);
        self.compared(from, to);
    }

    /// [`relay`], for a copy in the PC's memory: offsets `[at, at + n)`
    /// are a 64 KiB piece of a declared range that differed from the
    /// snapshot when it was looked through. What the card wrote there
    /// since the snapshot was last brought up goes into title memory, from
    /// the first to the last such byte, and into the snapshot, so that the
    /// next flight's merge finds only what the card writes from now on.
    /// The copy is read once and never written: a later flight's shaders
    /// may be writing it at this moment. Under the snapshot's lock, which
    /// [`Shadow::merge_under_writes`] holds while it reads title memory
    /// and puts the title's bytes into the copy and the snapshot: the two
    /// never see each other half done. `now` and `title` are scratch
    /// memory. Returns the bytes written to title memory.
    pub(crate) fn relay_merge(&self, at: usize, n: usize, now: &mut Vec<u8>, title: &mut Vec<u8>) -> usize {
        let start = self.start as usize;
        if self.card.is_some() || n == 0 || at + n > self.len as usize {
            return 0;
        }
        let mut snapshot = self.before.lock().unwrap_or_else(|e| e.into_inner());
        let Some(before) = snapshot.as_mut() else {
            return 0;
        };
        now.clear();
        now.reserve(n);
        // SAFETY: inside the copy's mapping (checked above), read into
        // room just reserved; the card may write the mapping meanwhile, and
        // each byte read is one it held at some moment.
        unsafe {
            std::ptr::copy_nonoverlapping(self.data.add(at), now.as_mut_ptr(), n);
            now.set_len(n);
        }
        // SAFETY: the snapshot's allocation holds the copy's length
        // (`writing`), and these offsets are in a range declared and not
        // done with, whose bytes it holds; nothing else touches them
        // without the lock held here.
        let held = unsafe { std::slice::from_raw_parts_mut(before.as_mut_ptr().add(at), n) };
        let Some(first) = first_difference(now, held) else {
            return 0;
        };
        let last = last_difference(now, held).unwrap_or(first);
        let (at, n) = (at + first, last + 1 - first);
        let (now, held) = (&now[first..=last], &mut held[first..=last]);
        title.clear();
        title.resize(n, 0);
        #[cfg(feature = "diagnostics")]
        let mut race = crate::title_race::back_begin(start + at, n);
        // Title memory not there: looked at again when the next flight
        // that declared the range lands (the snapshot stays as it is).
        if !crate::host::read_into((start + at) as *const u8, title) {
            crate::watch::unreadable(start + at, n);
            return 0;
        }
        #[cfg(feature = "diagnostics")]
        crate::title_race::back_keep(&mut race, title);
        if !merge_piece(now, held, title) {
            return 0;
        }
        #[cfg(feature = "diagnostics")]
        let _ours = {
            let path = crate::title_race::BackPath::PcRelay;
            crate::title_race::back_check(race, title, path, (self.id, self.start, self.len));
            crate::title_race::ours()
        };
        crate::host::shaders_wrote(start + at, &title[..n.min(title.len())]);
        crate::pick_fresh::back_write(self.id, start + at, n);
        #[cfg(feature = "diagnostics")]
        crate::geo_lag::back_write(self.id, start + at, n);
        crate::watch::writing(start + at, n);
        crate::host::write_mapped((start + at) as *mut u8, title.as_ptr(), n);
        n
    }

    /// The 64 KiB pieces (cut at multiples of 64 KiB of title memory) of
    /// `[from, to)` of the copy that differ from `before` (the bytes from
    /// `from` on), as (offset, bytes) in order; compared on several threads
    /// when the range is big.
    fn differing(&self, from: usize, to: usize, before: &[u8]) -> Vec<(usize, usize)> {
        let (start, data) = (self.start as usize, self.data as usize);
        let scan = |a: usize, b: usize| -> Vec<(usize, usize)> {
            let mut found = Vec::new();
            let mut at = a;
            while at < b {
                let n = (PIECE - (start + at) % PIECE).min(b - at);
                // SAFETY: inside the mapping, which nothing writes while a
                // submission's results are compared.
                let host = unsafe { std::slice::from_raw_parts((data + at) as *const u8, n) };
                if host != &before[at - from..at - from + n] {
                    found.push((at, n));
                }
                at += n;
            }
            found
        };
        const PER_THREAD: usize = 16 << 20;
        let threads = ((to - from) / PER_THREAD).clamp(1, 8);
        if threads == 1 {
            return scan(from, to);
        }
        // Cut on piece boundaries, so that every thread sees whole pieces.
        let cut = |i: usize| cut_at(start, from, to, threads, i);
        let scan = &scan;
        std::thread::scope(|s| {
            let parts: Vec<_> = (0..threads)
                .map(|i| {
                    let (a, b) = (cut(i), cut(i + 1));
                    s.spawn(move || scan(a, b))
                })
                .collect();
            parts
                .into_iter()
                .flat_map(|part| match part.join() {
                    Ok(found) => found,
                    Err(panic) => std::panic::resume_unwind(panic),
                })
                .collect()
        })
    }

    /// After [`Shadow::copy_back`] of a submission's ranges: every submitted
    /// step that declared one of `ranges` (`(address, end)`, as declared) is
    /// done with it (one submission runs at a time), and the snapshot with
    /// the last range.
    ///
    /// With [`relay`] several submissions may hold a range: `ranges` are
    /// those of one of them (each once), and a range is done with when the
    /// last submission that declared it is ([`Flights`]).
    pub(crate) fn copy_back_done(&self, ranges: &[(usize, usize)]) {
        if self.place.is_some() {
            return;
        }
        let mut pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        if relay() {
            let free = self.flights.lock().unwrap_or_else(|e| e.into_inner()).done(ranges);
            pending.retain(|r| !free.contains(r));
        } else {
            pending.retain(|r| !ranges.contains(r));
        }
        if !pending.is_empty() || self.card.is_some() {
            return;
        }
        if keeps() {
            // Kept for the next submission, if it is worth it (a megabyte
            // or more) and there is room.
            let mut kept = self.kept.lock().unwrap_or_else(|e| e.into_inner());
            if !kept.1 && self.len >= 1 << 20 {
                if KEPT_BYTES.fetch_add(self.len, Ordering::Relaxed) + self.len <= kept_most() {
                    kept.1 = true;
                } else {
                    KEPT_BYTES.fetch_sub(self.len, Ordering::Relaxed);
                }
            }
            if kept.1 {
                return;
            }
            // Given back: nothing of it is current next time. (The lock
            // on the pieces ends here: `copy_back` takes it while it holds
            // the snapshot's.)
            kept.0.clear();
        }
        if let Some(bytes) = self.before.lock().unwrap_or_else(|e| e.into_inner()).take() {
            give_back(bytes);
        }
    }

    /// The 64 KiB pieces (cut at multiples of 64 KiB of title memory, as
    /// [`Shadow::differing`] cuts them) that hold offsets `[from, to)` of
    /// the copy; `from < to`.
    fn pieces(&self, from: usize, to: usize) -> std::ops::Range<usize> {
        pieces_of(self.start as usize, from, to)
    }

    /// The offsets in the copy that piece `piece` holds.
    fn piece(&self, piece: usize) -> (usize, usize) {
        piece_at(self.start as usize, self.len as usize, piece)
    }

    /// The copy's bytes at offsets `[from, to)` change: a kept snapshot is
    /// not current there any more.
    fn changed(&self, from: usize, to: usize) {
        if !keeps() || from >= to {
            return;
        }
        let mut kept = self.kept.lock().unwrap_or_else(|e| e.into_inner());
        if kept.0.is_empty() {
            return;
        }
        for piece in self.pieces(from, to) {
            kept.0[piece] = false;
        }
    }

    /// Whether shaders of a submission not yet copied back may be writing
    /// the copy.
    pub(crate) fn writes_pending(&self) -> bool {
        !self.pending.lock().unwrap_or_else(|e| e.into_inner()).is_empty()
    }

    /// Whether shaders may be writing some of title memory `[from, to)` in
    /// this copy where title memory does not show it yet: a range of it
    /// declared by a submission not yet copied back, or any of it in place
    /// (shaders write title memory itself there, declaring nothing).
    fn writes_pending_over(&self, from: usize, to: usize) -> bool {
        self.place.is_some() || self.pending.lock().unwrap_or_else(|e| e.into_inner()).iter().any(|&(a, e)| a < to && e > from)
    }

    /// Whether [`Shadow::update`] of `[address, address + len)` would leave
    /// title bytes behind: a range shaders may be writing holds a page the
    /// title wrote since the copy last took it. The answer comes from the
    /// write-watch journal alone, as the submission's one asking left it
    /// (`crate::watch::asked`); where the journal cannot say (memory not
    /// write-watched, a range not asked about) it is yes. A page the copy
    /// never took whole counts as written if the title ever wrote it.
    ///
    /// For submissions sent to the card without a wait
    /// (`crate::host::late`): the ranges are those of flights in the air,
    /// which are then settled before this refresh.
    pub(crate) fn stale_under_writes(&self, address: usize, len: usize) -> bool {
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (address.max(start), (address + len).min(end));
        if from >= to {
            return false;
        }
        let busy: Vec<(usize, usize)> = self
            .pending
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .filter(|&&(a, e)| a < to && e > from)
            .map(|&(a, e)| (a.max(from), e.min(to)))
            .collect();
        if busy.is_empty() {
            return false;
        }
        if self.watched.load(Ordering::Relaxed) == NOT_WATCHED {
            return true;
        }
        let base = start / PAGE;
        let copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
        busy.into_iter().any(|(a, e)| match crate::watch::asked(a, e) {
            Some((_, written)) => written.into_iter().any(|(page, write)| {
                page >= base && copied.get(page - base).is_none_or(|h| !h.holds(page, write, a, e))
            }),
            None => true,
        })
    }

    /// Where [`Shadow::stale_under_writes`] says yes: puts the bytes the
    /// title changed into the copy, in the ranges shaders may be writing,
    /// and only those bytes, so that what the shaders write beside them
    /// stays (`crate::host::late_exact`). For each page of such a range
    /// that the title wrote since the copy last took it, title memory as
    /// it is now is compared with what the copy held when the range was
    /// given to the shaders: the copy's CPU side for a copy in the card's
    /// memory (the changed runs go up before the next submission, each a
    /// copy of its own bytes, `runs_left` of them at most), the snapshot
    /// for the others (the changed bytes go into the copy and into the
    /// snapshot, so the compare after the card ran takes them for the
    /// title's and not the shaders').
    ///
    /// Whether the caller must still settle the flights: the journal
    /// cannot say what was written, a snapshot is missing, or `runs_left`
    /// ran out. Pages done before that stay done.
    ///
    /// With `compare` (`crate::host::settle_order`'s stale bit) a copy in
    /// the card's memory whose memory is not write-watched, or a range the
    /// journal cannot say anything of, is compared byte for byte instead
    /// ([`Shadow::stage_exact`]), where only its own flights declared the
    /// bytes ([`fill_owned`]): for the first the differences go up, for
    /// the second only none may be found (a difference there is not known
    /// to be from after the flights, and settles); the reasons that still
    /// settle are counted ([`MERGE_SETTLE`]).
    pub(crate) fn merge_under_writes(
        &self,
        address: usize,
        len: usize,
        runs_left: &mut usize,
        mut compare: Option<Compare<'_>>,
    ) -> bool {
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (address.max(start), (address + len).min(end));
        if from >= to {
            return false;
        }
        let busy: Vec<(usize, usize)> = self
            .pending
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .filter(|&&(a, e)| a < to && e > from)
            .map(|&(a, e)| (a.max(from), e.min(to)))
            .collect();
        if busy.is_empty() {
            return false;
        }
        let card = self.card.is_some();
        if self.watched.load(Ordering::Relaxed) == NOT_WATCHED {
            if card && let Some(c) = compare.as_mut() {
                // All of them or none: a settle after part of them were
                // compared would cost the compare and the wait.
                if busy.iter().map(|&(a, e)| e - a).sum::<usize>() > *c.bytes_left {
                    return settles_for(SETTLE_BUDGET);
                }
                for &(a, e) in &busy {
                    if let Err(why) = self.merge_by_compare(a, e, runs_left, c) {
                        return settles_for(why);
                    }
                }
                return false;
            }
            return settles_for(SETTLE_NOT_WATCHED);
        }
        let base = start / PAGE;
        let mut title = vec![0u8; PAGE];
        for (a, e) in busy {
            // As the refresh itself asks (`update_free`): the journal if
            // the submission's asking covered the range, else the kernel,
            // else the guards. The journal alone said nothing for copies
            // of view memory, which is guarded and not write-watched, and
            // those were all of run 99's cases: the flights were settled
            // 4-5 times a frame for "0 pages looked at".
            let Some((now, written)) = crate::watch::writes(a, e, true) else {
                if card && let Some(c) = compare.as_mut() {
                    match self.merge_by_compare(a, e, runs_left, c) {
                        Ok(()) => continue,
                        Err(why) => return settles_for(why),
                    }
                }
                return settles_for(SETTLE_NO_JOURNAL);
            };
            let stale: Vec<usize> = {
                let copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
                written
                    .into_iter()
                    .filter(|&(page, write)| page >= base && copied.get(page - base).is_none_or(|h| !h.holds(page, write, a, e)))
                    .map(|(page, _)| page)
                    .collect()
            };
            for page in stale {
                let (lo, hi) = ((page * PAGE).max(a), ((page + 1) * PAGE).min(e));
                if lo >= hi {
                    continue;
                }
                let n = hi - lo;
                let title = &mut title[..n];
                // The lock of the copy's reference (the snapshot, or the
                // CPU's side of a copy in the card's memory), from before
                // title memory is read until the title's bytes are in: with
                // the copy-back on its own thread ([`relay`]) that thread
                // puts what the card wrote into title memory and into the
                // reference under the same lock, and a page read before
                // such a merge and compared after it would take the card's
                // bytes for the title's.
                let mut before = self.before.lock().unwrap_or_else(|e| e.into_inner());
                #[cfg(feature = "diagnostics")]
                let race = crate::title_race::refresh_begin(lo, hi);
                // A page that is not there is left as it is, and looked at
                // again next time.
                if !crate::host::read_into(lo as *const u8, title) {
                    continue;
                }
                #[cfg(feature = "diagnostics")]
                crate::geo_lag::trace_copy_bytes("title under writes", self.id, lo, title);
                #[cfg(feature = "diagnostics")]
                if let Some(race) = race {
                    let reader = crate::title_race::Reader::Copy(self.id, self.start, self.len);
                    crate::title_race::refresh_end(race, reader, lo, hi);
                }
                crate::pick_fresh::copied(self.id, lo, hi);
                #[cfg(feature = "diagnostics")]
                crate::geo_lag::copied(self.id, lo, hi);
                MERGED[0].fetch_add(1, Ordering::Relaxed);
                let at = lo - start;
                if self.card.is_some() {
                    // SAFETY: inside the mapping of the copy's CPU side,
                    // which only the submitting thread writes.
                    let held = unsafe { std::slice::from_raw_parts_mut(self.data.add(at), n) };
                    let runs = changed_runs(title, held);
                    // As whole words of title memory, joined where they
                    // touch (`under_writes_words`).
                    let runs = if under_writes_words() { widen_to_words(lo, n, runs) } else { runs };
                    if runs.len() > *runs_left {
                        runs_cap_met(runs.len(), *runs_left);
                        return settles_for(SETTLE_RUNS_CAP);
                    }
                    *runs_left -= runs.len();
                    for &(r, m) in &runs {
                        held[r..r + m].copy_from_slice(&title[r..r + m]);
                        MERGED[2].fetch_add(m as u64, Ordering::Relaxed);
                    }
                    MERGED[1].fetch_add(runs.len() as u64, Ordering::Relaxed);
                    // One taking of the lock for the page's runs: with the
                    // runs cap raised there are hundreds to a page.
                    self.card_changed_runs(at, &runs);
                } else {
                    let Some(snapshot) = before.as_mut() else {
                        return settles_for(SETTLE_NO_SNAPSHOT);
                    };
                    // SAFETY: the snapshot's allocation holds the copy's
                    // bytes at the copy's offsets (`writing`), and these
                    // are in a declared range.
                    let held = unsafe { std::slice::from_raw_parts_mut(snapshot.as_mut_ptr().add(at), n) };
                    for (r, m) in changed_runs(title, held) {
                        // SAFETY: inside the copy's mapping. The card may be
                        // writing the copy beside these bytes; they are
                        // written here and nothing around them.
                        unsafe { std::ptr::copy_nonoverlapping(title.as_ptr().add(r), self.data.add(at + r), m) };
                        held[r..r + m].copy_from_slice(&title[r..r + m]);
                        MERGED[1].fetch_add(1, Ordering::Relaxed);
                        MERGED[2].fetch_add(m as u64, Ordering::Relaxed);
                    }
                }
                drop(before);
                // Taken, if the range holds all of the page that is in the
                // copy; else the rest of it is the refresh's, which notes
                // only whole pages, and the page is looked at again.
                if (page * PAGE).max(start) >= a && ((page + 1) * PAGE).min(end) <= e {
                    let mut copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
                    if let Some(at) = copied.get_mut(page - base) {
                        *at = Held { whole: now, ..Held::default() };
                    }
                }
            }
        }
        false
    }

    /// [`Shadow::merge_under_writes`] by exact compare, for `[a, e)`, a
    /// range of the copy (in the card's memory) its flights may be
    /// writing: the title's changed bytes go up, if no other copy's
    /// flight declared these bytes (its write is not in title memory yet,
    /// and the settle would have brought it). The reason it cannot, as a
    /// [`MERGE_SETTLE`] place.
    fn merge_by_compare(&self, a: usize, e: usize, runs_left: &mut usize, c: &mut Compare<'_>) -> Result<(), usize> {
        if fill_owned(c.owners, self.id, a, e) == Some(false) {
            return Err(SETTLE_OTHER_COPY);
        }
        let (runs, bytes) = (*runs_left, *c.bytes_left);
        let done = self.stage_exact(a, e, runs_left, c.bytes_left, None);
        STAGED[1].fetch_add((runs - *runs_left) as u64, Ordering::Relaxed);
        STAGED[2].fetch_add((bytes - *c.bytes_left) as u64, Ordering::Relaxed);
        match done {
            Ok(()) => {
                STAGED[0].fetch_add(1, Ordering::Relaxed);
                Ok(())
            }
            Err(StageWhy::RunsCap) => Err(SETTLE_RUNS_CAP),
            Err(StageWhy::Budget) => Err(SETTLE_BUDGET),
            Err(StageWhy::Unexplained) => Err(SETTLE_UNEXPLAINED),
        }
    }

    /// For a copy in the card's memory: title memory `[from, to)` (title
    /// addresses, cut to the copy) is compared, byte for byte, with the
    /// copy's CPU side, and every byte that differs goes into the CPU side
    /// and up to the card's side before the next submission's lists
    /// (`crate::host`'s sync list; each run a send numbered as the others,
    /// [`card_dirty`]), and only those bytes: what flights in the air write
    /// on the card beside them stays, and their landing leaves these bytes
    /// alone ([`Shadow::card_merge_relay`]).
    ///
    /// A difference is sent only where it is the title's CPU writing since
    /// the copy took the byte (the relay puts what the card wrote into
    /// both sides, under the lock held here for each piece). That is so
    /// for a copy whose memory is not write-watched (each refresh copies
    /// its range whole), and for a write-watched one on a page the
    /// journal says was written since the copy took it (or that it never
    /// took), as a refresh would copy it. Elsewhere a difference is a
    /// write the journal missed (through another view of the page), which
    /// may be from before a flight that writes the same bytes on the card:
    /// sent, it would put the old CPU byte over the newer shader one. Such
    /// a piece ends it with [`StageWhy::Unexplained`] and the caller waits
    /// for the flights, as without the compare. A page compared whole is
    /// noted held as of the journal's asking, as `merge_under_writes`
    /// does. Title memory that cannot be read is left out (the card keeps
    /// its bytes; nothing is zeroed). By 64 KiB piece of title memory: a
    /// piece with more changed runs than `runs_left` says ends it with
    /// the reason, and spans past `bytes_left` (the readable bytes
    /// compared) are not compared at all; the pieces done before stay
    /// done (a send of exactly the CPU's changed bytes is always right).
    ///
    /// `capture` (the check of `crate::host`, diagnostics): the title's
    /// bytes as compared, `[from, to)` of them (the CPU side's where title
    /// memory could not be read).
    pub(crate) fn stage_exact(
        &self,
        from: usize,
        to: usize,
        runs_left: &mut usize,
        bytes_left: &mut usize,
        mut capture: Option<&mut Vec<u8>>,
    ) -> Result<(), StageWhy> {
        let Some(_card) = &self.card else {
            return Ok(());
        };
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (from.max(start), to.min(end));
        if from >= to {
            return Ok(());
        }
        if let Some(c) = capture.as_mut() {
            c.clear();
            // SAFETY: inside the mapping of the CPU side; a diagnostic
            // read (the relay may write these bytes meanwhile).
            c.extend_from_slice(unsafe { std::slice::from_raw_parts(self.data.add(from - start), to - from) });
        }
        let mut title = vec![0u8; PAGE.min(to - from)];
        let spans = crate::host::readable_spans(from, to);
        // Any difference is the CPU's: the refreshes copy it whole.
        let whole = self.watched.load(Ordering::Relaxed) == NOT_WATCHED;
        // The journal for `[from, to)`, asked at the first difference.
        let mut journal: Option<Option<(u64, Vec<(usize, u64)>)>> = None;
        let base = start / PAGE;
        stage_spans(&spans, runs_left, bytes_left, |lo, hi, most| {
            let n = hi - lo;
            let title = &mut title[..n];
            let page = lo / PAGE;
            loop {
                // As in `merge_under_writes`: the relay's merge holds this
                // lock while it puts what the card wrote into title memory
                // and into the CPU side.
                let side = self.before.lock().unwrap_or_else(|e| e.into_inner());
                #[cfg(feature = "diagnostics")]
                let race = crate::title_race::refresh_begin(lo, hi);
                if !crate::host::read_into(lo as *const u8, title) {
                    return Piece::Unreadable;
                }
                #[cfg(feature = "diagnostics")]
                if let Some(race) = race {
                    let reader = crate::title_race::Reader::Copy(self.id, self.start, self.len);
                    crate::title_race::refresh_end(race, reader, lo, hi);
                }
                crate::pick_fresh::copied(self.id, lo, hi);
                #[cfg(feature = "diagnostics")]
                crate::geo_lag::copied(self.id, lo, hi);
                let at = lo - start;
                // SAFETY: inside the mapping of the copy's CPU side, which
                // only the submitting thread writes, and the relay under
                // the lock held here.
                let held = unsafe { std::slice::from_raw_parts_mut(self.data.add(at), n) };
                // The journal's asking if the page is to be noted held.
                let mut took = None;
                if !whole && *title != *held {
                    let Some(answer) = &journal else {
                        // Not under the lock: the piece is read again.
                        drop(side);
                        journal = Some(crate::watch::writes(from, to, true));
                        continue;
                    };
                    let Some((now, written)) = answer else {
                        return Piece::Unexplained;
                    };
                    let write = written.binary_search_by_key(&page, |&(p, _)| p).map_or(0, |i| written[i].1);
                    let copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
                    if copied.get(page - base).is_some_and(|h| h.holds(page, write, lo, hi)) {
                        return Piece::Unexplained;
                    }
                    took = Some(*now);
                }
                let runs = match stage_piece(title, held, most) {
                    Ok(runs) => runs,
                    Err(runs) => {
                        runs_cap_met(runs, most);
                        return Piece::TooMany;
                    }
                };
                for &(r, m) in &runs {
                    self.card_changed(at + r, at + r + m);
                }
                // All of the page that is in the copy compared: held as
                // of the asking (a write after it is the next asking's).
                if let Some(now) = took
                    && (page * PAGE).max(start) >= lo
                    && ((page + 1) * PAGE).min(end) <= hi
                {
                    let mut copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
                    if let Some(h) = copied.get_mut(page - base) {
                        *h = Held { whole: now, ..Held::default() };
                    }
                }
                drop(side);
                if let Some(c) = capture.as_mut() {
                    c[lo - from..hi - from].copy_from_slice(title);
                }
                return Piece::Staged(runs.len());
            }
        })
    }

    /// Whether a fill of upload memory from `[address, address + len)` may
    /// be done on the card, from this copy (`crate::host::settle_order`):
    /// the copy is in the card's memory and no window of memory in place,
    /// holds the whole range, and shader writes were declared for it at
    /// some time (only such copies' fills wait for flights).
    pub(crate) fn fill_eligible(&self, address: usize, len: usize) -> bool {
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        self.carded()
            && self.place.is_none()
            && len > 0
            && start <= address
            && address.checked_add(len).is_some_and(|e| e <= end)
            && self.declared_ever.load(Ordering::Relaxed)
    }

    /// A title buffer copy of `len` bytes from `src` into `[dst, dst +
    /// len)`, title memory this copy (in the card's memory) holds whole and
    /// that only its own flights in the air may be writing
    /// (`crate::host::settle_order`'s copies bit): done now on the CPU, as
    /// without the switch, and then ALL of its bytes go into the CPU side
    /// and up to the card's side before the next submission's lists, one
    /// send numbered as the others ([`card_dirty`]).
    ///
    /// That puts the copy where the console has it, behind the flights:
    /// the send runs on the queue after them, so on the card the copy's
    /// bytes end over what their shaders wrote, and their landing leaves
    /// the sent bytes alone in title memory and in the CPU side
    /// ([`Shadow::card_merge_relay`]). Every byte goes, not only those
    /// that differ from the CPU side: a byte the copy writes with the value
    /// the CPU side holds may be one a flight wrote another value into on
    /// the card, and the copy's must win (as after a settle and the copy).
    ///
    /// Under the CPU side's lock from before the copy until the send is
    /// noted: the relay's merge of a flight holds it, and one between the
    /// two would put the flight's bytes over the copy's in title memory.
    /// Whether the bytes went up: not if title memory there cannot be read
    /// (the copy left an unmapped destination alone as it always has; the
    /// card keeps its bytes), or `[dst, dst + len)` is not this copy's.
    pub(crate) fn copy_in_order(&self, dst: usize, src: usize, len: usize) -> bool {
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let side = self.before.lock().unwrap_or_else(|e| e.into_inner());
        crate::host::copy_mapped(dst as *mut u8, src as *const u8, len, true);
        if self.card.is_none() || dst < start || dst.checked_add(len).is_none_or(|e| e > end) || len == 0 {
            return false;
        }
        let at = dst - start;
        // SAFETY: inside the mapping of the copy's CPU side (checked
        // above), which only the submitting thread writes, and the relay
        // under the lock held here.
        let held = unsafe { std::slice::from_raw_parts_mut(self.data.add(at), len) };
        if !crate::host::read_into(dst as *const u8, held) {
            return false;
        }
        self.card_changed(at, at + len);
        drop(side);
        true
    }

    /// At submission: copies what changed of `[address, address + len)`
    /// since it was last copied (all of it if the memory is not
    /// write-watched). Returns the bytes copied.
    pub(crate) fn update(&self, address: usize, len: usize) -> usize {
        // In place: the card reads title memory itself.
        if self.place.is_some() {
            return 0;
        }
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (address.max(start), (address + len).min(end));
        if from >= to {
            return 0;
        }
        #[cfg(feature = "diagnostics")]
        crate::geo_lag::trace_copy("refresh", self.id, from, to, self.carded());
        let mut busy: Vec<(usize, usize)> = self
            .pending
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .copied()
            .filter(|&(a, e)| a < to && e > from)
            .collect();
        if !busy.is_empty() {
            // Around ranges shaders are writing: the gaps, each as below
            // (in the world most submissions have such ranges; copying the
            // gaps whole cost ~1 s per frame).
            busy.sort_unstable();
            let (mut at, mut bytes) = (from, 0);
            for (a, e) in busy {
                if a > at {
                    bytes += self.update_free(at, a);
                }
                at = at.max(e);
            }
            if at < to {
                bytes += self.update_free(at, to);
            }
            return bytes;
        }
        self.update_free(from, to)
    }

    /// [`Shadow::update`] of `[from, to)` (inside the buffer) where no
    /// shader writes.
    fn update_free(&self, from: usize, to: usize) -> usize {
        if self.watched.load(Ordering::Relaxed) != NOT_WATCHED {
            if let Some((now, written)) = crate::watch::writes(from, to, true) {
                self.watched.store(1, Ordering::Relaxed);
                // A capture records the range once: what of it the copy
                // already holds is not read again (`crate::replay`).
                #[cfg(feature = "diagnostics")]
                crate::replay::seen(from as u64, to - from);
                let copied = self.copy_stale(from, to, now, &written);
                self.refresh_check(from, to);
                #[cfg(feature = "diagnostics")]
                {
                    use crate::copystat::{C, add};
                    add(C::Checked, (to - from) as u64);
                    add(C::Unchanged, (to - from).saturating_sub(copied) as u64);
                    if crate::stale_probe::active() {
                        self.stale_probe(from, to, copied);
                    }
                }
                return copied;
            }
            self.watched.store(NOT_WATCHED, Ordering::Relaxed);
        }
        #[cfg(feature = "diagnostics")]
        if crate::stale_probe::active() {
            crate::stale_probe::whole(crate::stale_probe::Kind::of(self.card.is_some(), self.window), to - from);
        }
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::WholeBytes, (to - from) as u64);
        #[cfg(feature = "diagnostics")]
        let started = std::time::Instant::now();
        self.copy(from, to);
        #[cfg(feature = "diagnostics")]
        crate::copystat::whole(from, to - from, started.elapsed().as_micros() as u64);
        to - from
    }

    /// Diagnostic (`VICTORY_REFRESH_CHECK=1`; off by default): after a
    /// refresh of `[from, to)` that trusted the write watch or the guards,
    /// the first 256 bytes of every 64 KiB block of it are read from title
    /// memory and compared with the copy. A block that differs on three
    /// refreshes in a row was changed with nothing to tell of it (a write
    /// through another view of its pages, as DirectStorage's page
    /// destinations make) and the card reads old bytes there: said with
    /// the copy and the address. One that differs once is a write of the
    /// title's that arrived between the refresh and the look.
    fn refresh_check(&self, from: usize, to: usize) {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !*ON.get_or_init(|| std::env::var_os("VICTORY_REFRESH_CHECK").is_some_and(|v| v == "1") || crate::host::walls_trace()) {
            return;
        }
        const SAMPLE: usize = 256;
        // Blocks found differing: how many refreshes in a row.
        static DIFFERING: Mutex<Option<std::collections::HashMap<usize, u32>>> = Mutex::new(None);
        static SAID: AtomicU64 = AtomicU64::new(0);
        let start = self.start as usize;
        let mut title = [0u8; SAMPLE];
        let mut at = from;
        while at < to {
            let n = SAMPLE.min(to - at);
            if crate::host::read_into(at as *const u8, &mut title[..n]) {
                // SAFETY: `[from, to)` lies inside the buffer (`update`),
                // so these bytes are inside the copy's mapping.
                let copy = unsafe { std::slice::from_raw_parts(self.data.add(at - start).cast_const(), n) };
                let mut map = DIFFERING.lock().unwrap_or_else(|e| e.into_inner());
                let map = map.get_or_insert_with(Default::default);
                if copy == &title[..n] {
                    map.remove(&at);
                } else {
                    let times = map.entry(at).or_insert(0);
                    *times += 1;
                    if *times == 3 {
                        let said = SAID.fetch_add(1, Ordering::Relaxed) + 1;
                        if said <= 64 || said.is_power_of_two() {
                            tracing::warn!(
                                said,
                                copy = self.id,
                                copy_start = format_args!("{start:#x}"),
                                copy_bytes = self.len,
                                address = format_args!("{at:#x}"),
                                refreshed = format_args!("{from:#x}..{to:#x}"),
                                on_the_card = self.card.is_some(),
                                window = self.window,
                                "a host copy of title memory is stale after its refresh, three times in a row:                                  the memory changed with nothing to tell of it (VICTORY_REFRESH_CHECK=1)"
                            );
                        }
                    }
                }
            }
            // The first bytes of the next 64 KiB block.
            at = (at / PAGE + 1) * PAGE;
        }
    }

    /// The stale copy probe (`crate::stale_probe`, `VICTORY_STALE_PROBE`):
    /// after a refresh of `[from, to)` that trusted the tracking and copied
    /// `copied` bytes, all of it compared with title memory; what differs
    /// is counted and, with the probe's fix, copied again. For a copy in
    /// the card's memory this is its CPU side (what goes up before the next
    /// submission).
    #[cfg(feature = "diagnostics")]
    fn stale_probe(&self, from: usize, to: usize, copied: usize) {
        use crate::stale_probe::{Copy, Kind, fixed, look};
        let c = Copy {
            kind: Kind::of(self.card.is_some(), self.window),
            id: self.id,
            start: self.start as usize,
            len: self.len as usize,
            declared: self.declared_ever.load(Ordering::Relaxed),
        };
        let fixes = {
            // SAFETY: `[from, to)` lies inside the buffer (`update`), so
            // inside the copy's mapping; outside ranges shaders write, which
            // only the submitting thread (this one) refreshes.
            let data = unsafe { std::slice::from_raw_parts(self.data.add(from - self.start as usize).cast_const(), to - from) };
            look(&c, from, data, copied)
        };
        for (a, b) in fixes {
            fixed(c.kind, self.copy(a, b));
        }
    }

    /// Copies the parts of pages of `[from, to)` written after the copy
    /// last took them (`written`: last writes by page, in page order;
    /// `now`: this asking).
    fn copy_stale(&self, from: usize, to: usize, now: u64, written: &[(usize, u64)]) -> usize {
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let mut copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
        let (runs, _parts) = stale_runs(&mut copied, start / PAGE, (start, end), (from, to), now, written);
        drop(copied);
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::PartsHeld, _parts as u64);
        // Cut to the range: next to it shaders may be writing the copy.
        runs.into_iter().map(|(a, b)| self.copy(a, b)).sum()
    }

    /// Copies title memory `[from, to)`, cut to the buffer, into the copy.
    fn copy(&self, from: usize, to: usize) -> usize {
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (from.max(start), to.min(end));
        // SAFETY: inside the mapping (`from` and `to` are within the buffer).
        let at = unsafe { self.data.add(from - start) };
        // Diagnostics: a guarded block written while it is read here is
        // torn in the copy (`crate::title_race`).
        #[cfg(feature = "diagnostics")]
        let race = crate::title_race::refresh_begin(from, to);
        crate::host::copy_mapped(at, from as *const u8, to - from, false);
        #[cfg(feature = "diagnostics")]
        if let Some(race) = race {
            let reader = crate::title_race::Reader::Copy(self.id, self.start, self.len);
            crate::title_race::refresh_end(race, reader, from, to);
        }
        crate::pick_fresh::copied(self.id, from, to);
        #[cfg(feature = "diagnostics")]
        {
            crate::geo_lag::trace_copy("copied", self.id, from, to, self.carded());
            // SAFETY: the upload memory just filled above holds this range.
            let staged = unsafe { std::slice::from_raw_parts(at.cast_const(), to - from) };
            crate::geo_lag::trace_copy_bytes("title refresh", self.id, from, staged);
            crate::geo_lag::copied(self.id, from, to);
        }
        // After the bytes are in: a snapshot taken meanwhile is not current.
        self.changed(from - start, to - start);
        self.card_changed(from - start, to - start);
        to - from
    }

    /// Whether shaders read and write this copy in the card's own memory
    /// ([`cards`]).
    pub(crate) fn carded(&self) -> bool {
        self.card.is_some()
    }

    /// Whether this is a window of memory outside the title's buffers.
    pub(crate) fn window(&self) -> bool {
        self.window
    }

    /// Whether this is title memory in place, no copy (`crate::inplace`).
    pub(crate) fn in_place(&self) -> bool {
        self.place.is_some()
    }

    /// The bytes of title memory `[from, to)` that lie in ranges declared
    /// by submissions not yet copied back, in order and joined: there the
    /// copy (its card side) is still ahead of title memory. For
    /// `crate::cross_copy`, on the submitting thread, which alone declares
    /// ranges; a landing is done with them only once title memory holds
    /// what its flight wrote (`Shadow::copy_back_done` comes last), so a
    /// byte not told here is in title memory, and one told was a flight's
    /// when a merge of the same range just before looked.
    pub(crate) fn pending_within(&self, from: usize, to: usize) -> Vec<(usize, usize)> {
        let pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        crate::cross_copy::within(&pending, from, to)
    }

    /// For `crate::cross_copy`'s count, of a copy in the card's memory
    /// (`None` for another, for no bytes, or where title memory cannot be
    /// read): how many bytes of title memory `[from, to)` are now
    /// otherwise than the copy's CPU side holds them. Under a range its
    /// flights declared that side is title memory as the copy last took
    /// it (and, once a landing has merged them, what its shaders wrote):
    /// a byte that differs was written by the title or by another copy's
    /// landing since, or is one its own landing is putting into title
    /// memory. Under the lock the landing writes both sides under
    /// ([`Shadow::merge_under_writes`]).
    pub(crate) fn title_differs(&self, from: usize, to: usize) -> Option<usize> {
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (from.max(start), to.min(end));
        if from >= to || self.card.is_none() || self.place.is_some() {
            return None;
        }
        let mut title = vec![0u8; to - from];
        let _before = self.before.lock().unwrap_or_else(|e| e.into_inner());
        if !crate::host::read_into(from as *const u8, &mut title) {
            return None;
        }
        // SAFETY: inside the mapping of the copy's CPU side (cut to the
        // copy above), which the submitting thread (this one) and a
        // landing under the lock held here write.
        let held = unsafe { std::slice::from_raw_parts(self.data.add(from - start).cast_const(), to - from) };
        Some(changed_runs(&title, held).iter().map(|r| r.1).sum())
    }

    /// The copy no longer counts as holding the pages of title memory
    /// `[from, to)`: its next refresh of bytes in them takes them from
    /// title memory again (and, for a copy in the card's memory, sends
    /// them up), whether or not the title wrote them since. For
    /// `crate::cross_copy`, whose mend leaves the card's side ahead of the
    /// CPU's there.
    pub(crate) fn forget(&self, from: usize, to: usize) {
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (from.max(start), to.min(end));
        if from >= to || self.place.is_some() {
            return;
        }
        let base = start / PAGE;
        let mut copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
        for page in from / PAGE..=(to - 1) / PAGE {
            if let Some(held) = copied.get_mut(page - base) {
                *held = Held::default();
            }
        }
    }

    /// Of offsets `[from, to)` of the copy: the parts in 64 KiB pieces
    /// that none of `declared` (title addresses) touches
    /// ([`parts_in_free_pieces`]).
    pub(crate) fn parts_outside_declared(&self, from: usize, to: usize, declared: &[(usize, usize)]) -> Vec<(usize, usize)> {
        let held: Vec<(usize, usize)> = declared.iter().map(|&(a, e)| self.inside(a, e.saturating_sub(a))).collect();
        parts_in_free_pieces(self.start as usize, self.len as usize, from, to, &held)
    }

    /// The CPU side's bytes at offsets `[from, to)` changed: they go to the
    /// card's side before the next submission.
    fn card_changed(&self, from: usize, to: usize) {
        let Some(card) = &self.card else {
            return;
        };
        if from >= to {
            return;
        }
        // Diagnostics: the race check's fence reading before the rewrites
        // of the next send (`crate::title_race::taking`).
        #[cfg(feature = "diagnostics")]
        crate::title_race::card_side_changed();
        let mut dirty = card.dirty.lock().unwrap_or_else(|e| e.into_inner());
        match dirty.last_mut() {
            Some(last) if from <= last.1 && to >= last.0 => *last = (last.0.min(from), last.1.max(to)),
            _ => dirty.push((from, to)),
        }
    }

    /// [`Shadow::card_changed`] for `runs` (offset, bytes; in order) of the
    /// stretch at offset `at`, under one taking of the lock.
    fn card_changed_runs(&self, at: usize, runs: &[(usize, usize)]) {
        let Some(card) = &self.card else {
            return;
        };
        #[cfg(feature = "diagnostics")]
        crate::title_race::card_side_changed();
        let mut dirty = card.dirty.lock().unwrap_or_else(|e| e.into_inner());
        for &(r, m) in runs.iter().filter(|r| r.1 > 0) {
            let (from, to) = (at + r, at + r + m);
            match dirty.last_mut() {
                Some(last) if from <= last.1 && to >= last.0 => *last = (last.0.min(from), last.1.max(to)),
                _ => dirty.push((from, to)),
            }
        }
    }

    /// Of a copy in the card's memory: the CPU's side (PC memory), the
    /// card side's bytes from before if made yet, and their size.
    pub(crate) fn card_sides(&self) -> Option<(&ID3D12Resource, Option<ID3D12Resource>, u64)> {
        let card = self.card.as_ref()?;
        let before = card.before.lock().unwrap_or_else(|e| e.into_inner()).clone();
        Some((&card.staging, before, card.size))
    }

    /// Shader writes are declared for a copy in the card's memory: makes
    /// its "before" twin with `make` (bytes to buffer) if it has none.
    /// Whether one was made now: the caller fills it, whole, from the
    /// card's side before the submission's lists run. Without one (no
    /// memory) every piece of a declared range is fetched.
    pub(crate) fn card_make_before(&self, make: impl FnOnce(u64) -> Option<ID3D12Resource>) -> bool {
        let Some(card) = &self.card else {
            return false;
        };
        let mut before = card.before.lock().unwrap_or_else(|e| e.into_inner());
        if before.is_some() {
            return false;
        }
        *before = make(card.size);
        if before.is_some() {
            CARD_BYTES[1].fetch_add(card_hash_bytes(card.size), Ordering::Relaxed);
        }
        before.is_some()
    }

    /// The declared range `[address, end)` as the compare on the card
    /// takes it; `None` if none of it lies in the copy.
    pub(crate) fn card_span(&self, address: usize, end: usize) -> Option<CardSpan> {
        let (from, to) = self.inside(address, end.saturating_sub(address));
        (from < to).then(|| card_span_of(self.start as usize, from, to))
    }

    /// The pieces that hold offsets `[from, to)` of the copy (cut to it),
    /// as the card's hashing takes them.
    pub(crate) fn card_run(&self, from: usize, to: usize) -> CardSpan {
        let to = to.min(self.len as usize);
        card_span_of(self.start as usize, from.min(to.saturating_sub(1)), to)
    }

    /// The offsets of piece `i` of `span` that lie in the span.
    pub(crate) fn card_piece(&self, span: &CardSpan, i: u32) -> (usize, usize) {
        card_piece_of(self.start as usize, self.len as usize, span, i)
    }

    /// The walls trace (`crate::host::walls_trace`): a piece of `fetched`
    /// bytes of this copy came back from the card and `written` of them
    /// went into title memory. Summed per buffer and logged once a frame:
    /// which shader-written buffers the title's CPU could see fresh in
    /// that frame, and how much of each changed.
    pub(crate) fn walls_merged(&self, fetched: usize, written: usize) {
        if !crate::host::walls_trace() {
            return;
        }
        static SEEN: Mutex<(u64, BTreeMap<u64, (u64, u32, u64, u64)>)> = Mutex::new((0, BTreeMap::new()));
        let frame = crate::frame::current();
        let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
        if seen.0 != frame {
            let buffers: Vec<String> = seen
                .1
                .iter()
                .map(|(at, v)| format!("{at:#x}+{:#x}: {} pieces, {} fetched, {} written", v.0, v.1, v.2, v.3))
                .take(32)
                .collect();
            if !buffers.is_empty() {
                tracing::info!(
                    frame = seen.0,
                    count = seen.1.len(),
                    buffers = ?buffers,
                    "walls trace: shader-written card buffers merged into title memory in this frame"
                );
            }
            seen.1.clear();
            seen.0 = frame;
        }
        let entry = seen.1.entry(self.start).or_insert((self.len, 0, 0, 0));
        entry.1 += 1;
        entry.2 += fetched as u64;
        entry.3 += written as u64;
    }

    /// After a submission, for a copy in the card's memory: `gpu` is what
    /// the card's side holds at offset `at` on, in a piece the compare
    /// found differing. The bytes shaders wrote (those that differ from the
    /// CPU's side, which is what the card's side held when they started)
    /// go into title memory, from the first to the last of them, as
    /// [`Shadow::copy_back`] puts them; the CPU's side takes the result and
    /// sends it up before the next submission. `title` is scratch memory.
    /// Returns the bytes written to title memory.
    pub(crate) fn card_merge(&self, at: usize, gpu: &[u8], title: &mut Vec<u8>) -> usize {
        let start = self.start as usize;
        if self.card.is_none() || at + gpu.len() > self.len as usize {
            return 0;
        }
        #[cfg(feature = "diagnostics")]
        crate::geo_lag::trace_copy_bytes("settled fetch", self.id, start + at, gpu);
        // SAFETY: inside the mapping (checked above); only the submitting
        // thread writes it.
        let old = unsafe { std::slice::from_raw_parts_mut(self.data.add(at), gpu.len()) };
        let Some(first) = first_difference(gpu, old) else {
            return 0;
        };
        let last = last_difference(gpu, old).unwrap_or(first);
        let (at, n) = (at + first, last + 1 - first);
        let (gpu, old) = (&gpu[first..=last], &mut old[first..=last]);
        title.clear();
        title.resize(n, 0);
        let mut written = 0;
        #[cfg(feature = "diagnostics")]
        let mut race = crate::title_race::back_begin(start + at, n);
        if crate::host::read_into((start + at) as *const u8, title) {
            #[cfg(feature = "diagnostics")]
            crate::geo_lag::trace_copy_bytes("title before settled merge", self.id, start + at, title);
            #[cfg(feature = "diagnostics")]
            crate::title_race::back_keep(&mut race, title);
            // As in `copy_back`: the card's byte where it is not what it
            // was before the submission, else the title's.
            // (`crate::simd::card_piece`).
            if crate::simd::card_piece(title, gpu, old) {
                #[cfg(feature = "diagnostics")]
                crate::geo_lag::trace_copy_bytes("title after settled merge", self.id, start + at, title);
                #[cfg(feature = "diagnostics")]
                let _ours = {
                    let path = crate::title_race::BackPath::CardSettled;
                    crate::title_race::back_check(race, title, path, (self.id, self.start, self.len));
                    crate::title_race::ours()
                };
                crate::host::shaders_wrote(start + at, &title[..n.min(title.len())]);
                crate::pick_fresh::back_write(self.id, start + at, n);
                #[cfg(feature = "diagnostics")]
                crate::geo_lag::back_write(self.id, start + at, n);
                crate::watch::writing(start + at, n);
                crate::host::write_mapped((start + at) as *mut u8, title.as_ptr(), n);
                written = n;
            }
        } else {
            // Title memory is not mapped there: the copy keeps what the
            // card wrote, as before, until the next refresh.
            old.copy_from_slice(gpu);
            crate::watch::unreadable(start + at, n);
        }
        // The card's side and its "before" take the result.
        self.card_changed(at, at + n);
        written
    }

    /// [`relay`], for a copy in the card's memory: `gpu` is what the
    /// card's side held at offset `at` on when a fetch sent after send
    /// `fetched_after` (`crate::host`'s order of the queue) ran, in a piece
    /// the compare found differing. The bytes that differ from the CPU's
    /// side are what shaders wrote; they go into title memory and into
    /// the CPU's side. Commit only eligible spans that changed. Nothing is sent
    /// up afterwards (the card holds these bytes or newer ones: sending
    /// them up could undo a later flight's write), and the title's other
    /// bytes are left to the refresh.
    ///
    /// Left out: bytes of the CPU's side that hold title bytes the card
    /// had not received when the fetch ran, those still to go up and those
    /// that went up with a later send. There the card's side is the older
    /// one, and taking it for a shader's write would put it over what the
    /// title wrote. Under the CPU side's lock (the snapshot's, which such
    /// a copy has no other use for), as [`Shadow::merge_under_writes`].
    /// `exact_only` is for an unchanged piece fetched for its proved
    /// writes. Value differences alone have no authority in that fetch.
    /// `title` is scratch memory. Returns the bytes written to title memory.
    pub(crate) fn card_merge_relay(
        &self,
        at: usize,
        gpu: &[u8],
        fetched_after: u64,
        title: &mut Vec<u8>,
        writes: &[crate::gpu_write::Write],
        exact_only: bool,
    ) -> usize {
        let start = self.start as usize;
        let Some(card) = &self.card else {
            return 0;
        };
        if gpu.is_empty() || at + gpu.len() > self.len as usize {
            return 0;
        }
        #[cfg(feature = "diagnostics")]
        crate::geo_lag::trace_copy_bytes("relay fetch", self.id, start + at, gpu);
        let _side = self.before.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: inside the mapping (checked above). The offsets are in a
        // range declared and not done with, which no refresh writes; what
        // does write it (the title's bytes put in under shader writes)
        // holds the lock held here.
        let held = unsafe { std::slice::from_raw_parts_mut(self.data.add(at), gpu.len()) };
        #[cfg(feature = "diagnostics")]
        crate::geo_lag::trace_copy_bytes("relay reference", self.id, start + at, held);
        let diff = if exact_only { None } else {
            first_difference(gpu, held).map(|first| (first, last_difference(gpu, held).unwrap_or(first) + 1))
        };
        let floor = relay_fetched_now();
        let mut writes = writes.iter().copied()
            .filter(|w| w.copy == self.id && w.start < at + gpu.len() && at < w.end
                && (floor..=fetched_after).contains(&w.sent_as)).peekable();
        if diff.is_none() && writes.peek().is_none() {
            return 0;
        }
        let (skip, owned) = {
            let dirty = card.dirty.lock().unwrap_or_else(|e| e.into_inner());
            let sent = card.sent.lock().unwrap_or_else(|e| e.into_inner());
            let skip: Vec<_> = dirty
                .iter()
                .copied()
                .chain(sent.iter().filter(|s| s.2 > fetched_after).map(|s| (s.0, s.1)))
                .filter(|&(a, b)| a < at + gpu.len() && b > at)
                .collect();
            (skip, owned_writes(writes, at, at + gpu.len(), fetched_after, &sent))
        };
        let mut bounds = diff;
        for &(lo, hi) in &owned {
            bounds = Some(bounds.map_or((lo - at, hi - at), |(a, b)| (a.min(lo - at), b.max(hi - at))));
        }
        let Some((first, end)) = bounds else { return 0 };
        let (at, n) = (at + first, end - first);
        let (gpu, held) = (&gpu[first..end], &mut held[first..end]);
        title.clear();
        title.resize(n, 0);
        #[cfg(feature = "diagnostics")]
        let mut race = crate::title_race::back_begin(start + at, n);
        let mapped = crate::host::read_into((start + at) as *const u8, title);
        #[cfg(feature = "diagnostics")]
        if mapped {
            crate::title_race::back_keep(&mut race, title);
            crate::geo_lag::trace_copy_bytes("title before relay merge", self.id, start + at, title);
        }
        let ranges = relay_merge_ranges(at, at + n, skip, exact_only, &owned);
        // Unmapped title memory still updates the CPU side.
        let (changed_ranges, recovered) = merge_relay_spans(gpu, held, title, at, &ranges, &owned);
        if !mapped {
            crate::watch::unreadable(start + at, n);
        }
        if !mapped || changed_ranges.is_empty() {
            return 0;
        }
        if recovered != 0 {
            crate::gpu_write::EXACT_STATS[1].fetch_add(recovered as u64, Ordering::Relaxed);
        }
        #[cfg(feature = "diagnostics")]
        {
            crate::geo_lag::trace_exact_merge(self.id, start + at, start + at + n, recovered, owned.len());
            crate::geo_lag::trace_copy_bytes("title after relay merge", self.id, start + at, title);
            crate::geo_lag::trace_relay_remainder(self.id, start + at, gpu, title,
                ranges.iter().map(|&(a, b)| (start + a, start + b)));
        }
        #[cfg(feature = "diagnostics")]
        let _ours = {
            let path = crate::title_race::BackPath::CardRelay;
            crate::title_race::back_check(race, title, path, (self.id, self.start, self.len));
            crate::title_race::ours()
        };
        let commit = |a: usize, b: usize| {
            let address = start + a;
            let src = &title[a - at..b - at];
            let len = b - a;
            crate::host::shaders_wrote(address, src);
            crate::pick_fresh::back_write(self.id, address, len);
            #[cfg(feature = "diagnostics")]
            crate::geo_lag::back_write(self.id, address, len);
            crate::watch::writing(address, len);
            crate::host::write_mapped(address as *mut u8, src.as_ptr(), len);
            #[cfg(feature = "diagnostics")]
            note_merge(self.id, address, address + len);
            len
        };
        changed_ranges.into_iter().map(|(a, b)| commit(a, b)).sum()
    }
}

struct Entry {
    end: u64,
    shadow: Option<Arc<Shadow>>,
}

/// Title buffers by (start address, resource), with their copy once made.
static BUFFERS: Mutex<BTreeMap<(u64, usize), Entry>> = Mutex::new(BTreeMap::new());

fn buffers() -> std::sync::MutexGuard<'static, BTreeMap<(u64, usize), Entry>> {
    BUFFERS.lock().unwrap_or_else(|e| e.into_inner())
}

/// A title buffer exists at `start` (`len` bytes).
///
/// Registered again at the same place and object without being released
/// first, the old entry's copy is dropped by default (lists that hold it
/// keep it alive). With `VICTORY_RETIRE_REREGISTERED` it is retired
/// instead ([`hold_reregistered`]).
pub(crate) fn register(resource: usize, start: u64, len: u64) {
    let before = buffers().insert(
        (start, resource),
        Entry {
            end: start + len,
            shadow: None,
        },
    );
    if let Some(shadow) = before.and_then(|e| e.shadow)
        && let Some(hold) = reregistered_hold()
    {
        hold_reregistered(shadow, hold);
    }
}

/// `VICTORY_RETIRE_REREGISTERED=<seconds>` (off by default): the copy of a
/// title buffer registered again at the same place ([`register`]) is held
/// at least that long and then retired (`crate::host::retire`: dropped once
/// the submissions running by then have finished), not dropped at once;
/// `0` retires it without the hold. After belobug 40b8b9b5 (retired) and
/// 44dcd437 (retired objects kept 8 s at least, which the fork found with
/// Radeon GPU Detective: page faults in destroyed buffers, runs rt2 and
/// rt6). A retirement alone covers only submissions already started: a
/// list recorded and not yet submitted, or a view the title left in a
/// heap, may still name the old copy by address, so the hold covers those.
/// A lead for the intermittent page faults (Xid 31) here, not a proven
/// cause.
/// shortcut: a time, not a count of what still names the copy.
fn reregistered_hold() -> Option<std::time::Duration> {
    static HOLD: std::sync::OnceLock<Option<std::time::Duration>> = std::sync::OnceLock::new();
    *HOLD.get_or_init(|| {
        let set = std::env::var("VICTORY_RETIRE_REREGISTERED").ok()?;
        let hold = parse_hold(&set);
        match hold {
            Some(hold) => tracing::info!(
                seconds = hold.as_secs_f32(),
                "VICTORY_RETIRE_REREGISTERED: a title buffer registered again retires its old copy"
            ),
            None => tracing::warn!(value = %set, "VICTORY_RETIRE_REREGISTERED is not a number of seconds: off"),
        }
        hold
    })
}

/// `VICTORY_RETIRE_REREGISTERED`'s value as a hold: seconds, 0 or more.
fn parse_hold(value: &str) -> Option<std::time::Duration> {
    let seconds = value.trim().parse::<f32>().ok()?;
    (seconds.is_finite() && seconds >= 0.0).then(|| std::time::Duration::from_secs_f32(seconds.min(600.0)))
}

/// Old copies of title buffers registered again, held until their time is
/// up ([`reregistered_hold`]), oldest first.
static HELD: Mutex<std::collections::VecDeque<(std::time::Instant, Arc<Shadow>)>> =
    Mutex::new(std::collections::VecDeque::new());

/// Old copies retired so far ([`reregistered_hold`]).
static REREGISTERED: AtomicU64 = AtomicU64::new(0);

/// Holds `shadow`, the copy of a buffer just registered again, for `hold`,
/// and retires those whose time is up (the hold is the same for all, so
/// they are in order).
fn hold_reregistered(shadow: Arc<Shadow>, hold: std::time::Duration) {
    let n = REREGISTERED.fetch_add(1, Ordering::Relaxed);
    let bytes = shadow.len;
    HELD.lock()
        .unwrap_or_else(|e| e.into_inner())
        .push_back((std::time::Instant::now(), shadow));
    retire_held(hold);
    if n == 0 || n.is_power_of_two() {
        // Also what the hold keeps now, for the card's memory: a run that
        // registers again often holds that many seconds of old copies.
        let (held, held_bytes) = {
            let held = HELD.lock().unwrap_or_else(|e| e.into_inner());
            (held.len(), held.iter().map(|(_, s)| s.len).sum::<u64>())
        };
        tracing::info!(
            retired = n + 1,
            bytes,
            held,
            held_mb = held_bytes >> 20,
            "a title buffer registered again at the same place: its old copy retired (VICTORY_RETIRE_REREGISTERED)"
        );
    }
}

/// Retires the held old copies ([`hold_reregistered`]) whose time is up:
/// at each registration again, and from the sweep ([`let_go_idle`]) while
/// none comes.
fn retire_held(hold: std::time::Duration) {
    let now = std::time::Instant::now();
    let due: Vec<Arc<Shadow>> = {
        let mut held = HELD.lock().unwrap_or_else(|e| e.into_inner());
        let n = held.iter().take_while(|(at, _)| now.duration_since(*at) >= hold).count();
        held.drain(..n).map(|(_, s)| s).collect()
    };
    for shadow in due {
        crate::host::retire(shadow);
    }
}

/// The title released it; lists that still hold its copy keep it alive.
pub(crate) fn unregister(resource: usize, start: u64) {
    buffers().remove(&(start, resource));
}

/// The title buffer holding `address`, as (start, length), without making
/// its copy (diagnostics: which buffer a dropped program's root view names).
#[cfg(feature = "diagnostics")]
pub(crate) fn extent(address: u64) -> Option<(u64, u64)> {
    buffers()
        .range(..=(address, usize::MAX))
        .rev()
        .take(64)
        .find(|(_, e)| e.end > address)
        .map(|(k, e)| (k.0, e.end - k.0))
}

/// Title memory `[at, at + len)` is about to show something else or be
/// given up: what is in place there (`crate::inplace`) is taken out of the
/// tables, so that the next ask makes a copy or opens the memory anew, and
/// goes when no list and no slot holds it any more. Returns how many.
#[cfg(windows)]
pub(crate) fn in_place_let_go(at: u64, len: u64) -> u64 {
    let end = at.saturating_add(len);
    let mut gone: Vec<Arc<Shadow>> = Vec::new();
    {
        let mut map = LOOSE.lock().unwrap_or_else(|e| e.into_inner());
        let keys: Vec<(u64, u64)> = map
            .range((at.saturating_sub(WINDOW), 0)..(end, 0))
            .filter(|(key, shadow)| shadow.place.is_some() && key.0 + key.1 > at)
            .map(|(key, _)| *key)
            .collect();
        gone.extend(keys.into_iter().filter_map(|key| map.remove(&key)));
    }
    {
        // As `lookup` finds a buffer: among the 256 that start below.
        let mut map = buffers();
        for (_, entry) in map.range_mut(..(end, 0)).rev().take(256) {
            if entry.end > at && entry.shadow.as_ref().is_some_and(|s| s.place.is_some()) {
                gone.extend(entry.shadow.take());
            }
        }
    }
    let n = gone.len() as u64;
    for shadow in gone {
        crate::host::retire(shadow);
    }
    n
}

/// For the in-place census (`crate::inplace`): the title buffers (start,
/// bytes, false) and the windows outside buffers that have a copy (start,
/// bytes, true).
#[cfg(windows)]
pub(crate) fn spans() -> Vec<(u64, u64, bool)> {
    let mut spans: Vec<(u64, u64, bool)> = buffers().iter().map(|(key, entry)| (key.0, entry.end - key.0, false)).collect();
    let loose = LOOSE.lock().unwrap_or_else(|e| e.into_inner());
    spans.extend(loose.keys().map(|&(start, len)| (start, len, true)));
    spans
}

/// The copy of the innermost title buffer holding `[address, address +
/// len)`, made on first use. A `len` of 0 or 1 is an ask without a length
/// (a root view: the caller reads on to the copy's end).
pub(crate) fn find(address: u64, len: u64) -> Option<Arc<Shadow>> {
    lookup(address, len, false)
}

/// As [`find`], for an ask that is done with the copy when its list has
/// run (a draw's vertex and index buffers, indirect arguments): outside
/// buffer objects it takes a window that is there already and holds the
/// range ([`holder`]), and makes one of its own only if none does.
///
/// [`find`] names a window by the ask alone, which a descriptor slot needs
/// (the slot shows the window its view found when it was made, and the
/// pass that brings it up to date must find the same one). A draw needs no
/// such thing: it binds the copy it found and brings that copy up to date.
/// Named by the ask alone, every draw's range was a window of its own
/// wherever the windows are cut finer than 4 MiB: draws that bind
/// different ranges of the same memory then each copied their range, and
/// windows nothing asked for again for ten seconds were let go and made
/// (and copied) anew. Run 71, on a 256 KiB grid: 350 MB copied per frame
/// against 120 MB, 7,087 write-watch askings against 2,600, and 5,263
/// windows (4.5 GB) let go in two minutes against 393 in a whole run.
pub(crate) fn find_any(address: u64, len: u64) -> Option<Arc<Shadow>> {
    // With whole windows (the default) there is one window to a cell and
    // nothing to choose: exactly `find`.
    if !fine() {
        return find(address, len);
    }
    lookup(address, len, true)
}

fn lookup(address: u64, len: u64, any: bool) -> Option<Arc<Shadow>> {
    let end = address.checked_add(len.max(1))?;
    let mut map = buffers();
    let key = map
        .range(..=(address, usize::MAX))
        .rev()
        .take(64)
        .find(|(_, e)| e.end >= end)
        .map(|(k, _)| *k);
    let Some(key) = key else {
        drop(map);
        return loose(address, end, len <= 1, any);
    };
    let entry = map.get_mut(&key)?;
    if entry.shadow.is_none() {
        let len = entry.end - key.0;
        // Rounded up so that views ending in the buffer's last 256 bytes fit.
        // Shaders write some buffers (unordered access), so not upload memory.
        let size = len.next_multiple_of(1 << 16);
        // In place, if asked for and the memory can be opened
        // (`crate::inplace::place_for`): the buffer is the title's own
        // memory. Not the big ones `cards` puts in the card's memory: those
        // are read too often to stay in the PC's.
        // shortcut: Windows only (`VICTORY_INPLACE`, off by default):
        // Linux has no `OpenExistingHeapFromAddress` route yet.
        #[cfg(windows)]
        let big = cards() && size >= card_limits().0;
        #[cfg(windows)]
        if !big && let Some(placed) = crate::inplace::place_for(key.0, len, false) {
            entry.shadow = Some(Arc::new(Shadow::placed(placed, key.0, len, false)));
            return entry.shadow.clone();
        }
        let (buffer, data) = host()?.shared_buffer(size)?;
        crate::host::name(&buffer, || format!("title buffer {:#x}+{len:#x}", key.0));
        // A big one, with `cards`: shaders get a buffer in the card's own
        // memory, and the one just made is the CPU's side.
        let (buffer, card) = match card_for(size) {
            Some(on_card) => {
                crate::host::name(&on_card, || format!("title buffer {:#x}+{len:#x} on the card", key.0));
                tracing::info!(
                    start = format_args!("{:#x}", key.0),
                    len,
                    "a buffer's host copy is in the card's memory"
                );
                let card = Card {
                    staging: buffer,
                    before: Mutex::default(),
                    dirty: Mutex::default(),
                    sent: Mutex::default(),
                    size,
                };
                (on_card, Some(card))
            }
            None => (buffer, None),
        };
        // SAFETY: a live buffer.
        let gpu = unsafe { buffer.GetGPUVirtualAddress() };
        if len >= 16 << 20 {
            tracing::info!(
                start = format_args!("{:#x}", key.0),
                len,
                "large buffer copied to the host"
            );
        } else {
            tracing::debug!(
                start = format_args!("{:#x}", key.0),
                len,
                "buffer copied to the host"
            );
        }
        let mut shadow = Shadow::new(buffer, data, gpu, key.0, len);
        shadow.card = card;
        let shadow = Arc::new(shadow);
        if shadow.card.is_some() {
            CARDED.lock().unwrap_or_else(|e| e.into_inner()).push(Arc::downgrade(&shadow));
        }
        entry.shadow = Some(shadow);
    }
    entry.shadow.clone()
}

/// Titles also use memory outside any buffer object as GPU memory (
/// the title's interface vertices, from its own allocator). Such memory
/// gets copies of the aligned windows it touches.
/// A window nothing names any more is let go ([`let_go_idle`]).
/// shortcut: a window is 4 MiB however little of it is read (the memory
/// line says how much was ever asked for, and how much was ever copied);
/// [`window`] cuts the windows of asks that give a length on a finer grid.
const WINDOW: u64 = 4 << 20;

/// The grid the windows of asks with a length are cut on, in bytes: 4 MiB
/// unless `VICTORY_WINDOW_KB` names a smaller power of two (64 at least).
/// A window is the PC's memory, all of it, however little of it is read:
/// 803 windows held 3.3 GB in run 60's gameplay, and all that was ever
/// asked for in them lay within 1.6 GB. On a grid of 1 MiB or 256 KiB a
/// window ends nearer to what is read. An ask without a length keeps the
/// 4 MiB grid whatever is set: a root view reads from its address to its
/// window's end, and mesh streams bound that way reach megabytes.
/// shortcut: the default stays 4 MiB until a run with the memory line's
/// window counts has shown what the finer grids give; the same memory
/// asked for with different ranges then lies in more than one window.
fn window() -> u64 {
    static GRID: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *GRID.get_or_init(|| {
        let kb = std::env::var("VICTORY_WINDOW_KB").ok().and_then(|v| v.trim().parse::<u64>().ok());
        grid(kb)
    })
}

/// The window grid in bytes for a setting in KiB: a power of two from
/// 64 KiB to 4 MiB, 4 MiB for anything else.
fn grid(kb: Option<u64>) -> u64 {
    match kb {
        Some(kb) if kb.is_power_of_two() && (64..=4096).contains(&kb) => kb << 10,
        _ => WINDOW,
    }
}

/// The window (start, bytes) of title memory for an ask of `[address,
/// end)` on a grid of `grid` bytes.
fn window_of(address: u64, end: u64, grid: u64) -> (u64, u64) {
    let start = address & !(grid - 1);
    (start, end.next_multiple_of(grid) - start)
}

/// Whether the window of an ask without a length begins at the ask instead
/// of at the 4 MiB line below it. Such an ask (a root view) reads from its
/// address to the end of its 4 MiB cell; what lies below the lowest
/// address ever asked for in the cell is memory the host zeroed and nothing
/// reads (513 of run 65's 782 windows were asked for that way, 2,052 MB;
/// of all windows' 3,236 MB, 1,988 MB were ever copied). With this on, the
/// window is the cell's tail from the ask's step on ([`TAIL_STEP`]); an ask
/// lower in the cell later makes a longer tail, which every ask from then
/// on takes, and the shorter one goes when nothing holds it any more.
/// shortcut: off unless `VICTORY_WINDOW_TAILS=1`. A longer tail is another
/// host buffer than the shorter one: what was bound to the shorter stays
/// right only because every list brings up to date the copy it bound
/// (`draw.rs` keeps a root view's copy with its slot). It pays only
/// together with `VICTORY_WINDOW_KB` below 4096: on the 4 MiB grid an ask
/// with a length in the same cell makes the whole cell's window, and the
/// tail is that.
fn tails() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WINDOW_TAILS").is_some_and(|v| v == "1"))
}

/// Tails begin on multiples of this. A longer tail is a new host buffer,
/// filled from title memory from its first byte to its last: begun on the
/// 64 KiB page of each ask, a cell whose asks came from the top down made
/// up to 63 of them, one after the other (part of run 71's copies). On
/// this step it is 15 at most, and a tail holds up to 192 KiB it did not
/// need.
const TAIL_STEP: u64 = 256 << 10;

/// The window (start, bytes) a tail ask at `address` makes: from the ask's
/// step ([`TAIL_STEP`]) to the end of its 4 MiB cell.
fn tail_of(address: u64, end: u64) -> (u64, u64) {
    let (cell, len) = window_of(address, end, WINDOW);
    let start = address & !(TAIL_STEP - 1);
    (start, cell + len - start)
}

/// Of `windows` (start, bytes), the one an ask of `[address, end)` that
/// may take any window takes ([`find_any`]): the longest that holds the
/// whole range.
fn holder(windows: impl Iterator<Item = (u64, u64)>, address: u64, end: u64) -> Option<(u64, u64)> {
    windows
        .filter(|&(start, bytes)| start <= address && start + bytes >= end)
        .max_by_key(|&(start, bytes)| (bytes, std::cmp::Reverse(start)))
}

/// Whether windows may be smaller than their 4 MiB cell (a finer grid, or
/// tails): only then is there more than one window to choose from.
fn fine() -> bool {
    tails() || window() < WINDOW
}

/// For the memory line: the bytes of title memory the windows alive lie
/// over (each byte once), beside the windows' own bytes in
/// [`memory`]: the difference is memory that is in more than one window,
/// which is copied once for each.
#[cfg(feature = "diagnostics")]
pub(crate) fn window_cover() -> u64 {
    let loose = LOOSE.lock().unwrap_or_else(|e| e.into_inner());
    cover(loose.keys().copied())
}

/// The bytes `windows` (start, bytes; in order of start) lie over, each
/// byte once.
#[cfg_attr(not(any(test, feature = "diagnostics")), allow(dead_code))]
fn cover(windows: impl Iterator<Item = (u64, u64)>) -> u64 {
    let (mut covered, mut reached) = (0, 0);
    for (start, bytes) in windows {
        let end = start + bytes;
        if end > reached {
            covered += end - start.max(reached);
            reached = end;
        }
    }
    covered
}

/// Of `windows` (start, bytes; in order), the longest tail a tail ask at
/// `address` can take: the first that begins in the ask's cell at or below
/// the ask's page and ends where the cell ends.
fn longest_tail(windows: impl Iterator<Item = (u64, u64)>, address: u64, end: u64) -> Option<(u64, u64)> {
    let (cell, len) = window_of(address, end, WINDOW);
    let step = address & !(TAIL_STEP - 1);
    windows
        .filter(|&(start, bytes)| start >= cell && start <= step && start + bytes == cell + len)
        .min()
}

/// The copy a buffer shader view at `address` (`len` bytes) of elements
/// of `grain` bytes is made on: the host view's first element must be a
/// whole number of elements into the copy. Where the copy [`find`] gives
/// does not lie so (the fork's runs: "buffer view not on an element of
/// its host copy", offset 1158832 of 12-byte elements), a window of the
/// memory around the view that does, as [`loose`]'s are kept and let go:
/// from the first byte of the view's grid cell that is a whole number of
/// grains below the view, to the cell's end. Such views were left null
/// and read zeros. `VICTORY_ELEMENT_WINDOWS=0` leaves them so.
/// shortcut: the window and the copy `find` gives are apart: what shaders
/// write into that copy reaches the window only through title memory,
/// after it is copied back.
pub(crate) fn find_for_view(address: u64, len: u64, grain: u64) -> Option<Arc<Shadow>> {
    let base = find(address, len)?;
    if grain <= 1 || base.offset(address).is_multiple_of(grain) || !element_windows() {
        return Some(base);
    }
    let end = address.checked_add(len.max(1))?;
    let (start, len) = element_window(address, end, grain, window());
    let mut map = LOOSE.lock().unwrap_or_else(|e| e.into_inner());
    window_in(&mut map, start, len, |shadow| {
        shadow.used.store(crate::host::moment(), Ordering::Relaxed);
        shadow.asked[0].fetch_min(address, Ordering::Relaxed);
        shadow.asked[1].fetch_max(end, Ordering::Relaxed);
    })
}

/// The window (start, bytes) for a view of `[address, end)` whose elements
/// of `grain` bytes must lie on its start, on a grid of `grid` bytes.
fn element_window(address: u64, end: u64, grain: u64, grid: u64) -> (u64, u64) {
    let (floor, bytes) = window_of(address, end, grid);
    let start = floor + (address - floor) % grain;
    (start, floor + bytes - start)
}

/// Whether buffer views off their copy's elements get windows of their own
/// ([`find_for_view`]; on unless `VICTORY_ELEMENT_WINDOWS=0`).
fn element_windows() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_ELEMENT_WINDOWS").as_deref() != Ok("0"))
}

/// Copies of title memory outside buffers, by (start, length).
static LOOSE: Mutex<BTreeMap<(u64, u64), Arc<Shadow>>> = Mutex::new(BTreeMap::new());

fn loose(address: u64, end: u64, unsized_ask: bool, any: bool) -> Option<Arc<Shadow>> {
    let mut map = LOOSE.lock().unwrap_or_else(|e| e.into_inner());
    let (start, len) = loose_key(&map, address, end, unsized_ask, any, window(), tails());
    window_in(&mut map, start, len, loose_note(address, end, unsized_ask))
}

/// The window (start, bytes) [`loose`] names for an ask of `[address,
/// end)` among the windows `map` holds, on a grid of `grid` bytes, with
/// tails or not ([`tails`]). Pure over the map's keys, for testing.
fn loose_key<T>(
    map: &BTreeMap<(u64, u64), T>,
    address: u64,
    end: u64,
    unsized_ask: bool,
    any: bool,
    grid: u64,
    tails: bool,
) -> (u64, u64) {
    let (cell, _) = window_of(address, end, WINDOW);
    let named = window_of(address, end, if unsized_ask { WINDOW } else { grid });
    let fine = tails || grid < WINDOW;
    if unsized_ask && tails {
        let there = map.range((cell, 0)..=(address, u64::MAX)).map(|(key, _)| *key);
        longest_tail(there, address, end).unwrap_or_else(|| tail_of(address, end))
    } else if any && fine && !unsized_ask {
        // The windows that begin in the ask's cell at or below the ask (one
        // that begins in a cell below and reaches this far is passed over:
        // the ask then makes its own).
        let there = map.range((cell, 0)..=(address, u64::MAX)).map(|(key, _)| *key);
        holder(there, address, end).unwrap_or(named)
    } else {
        named
    }
}

/// What a window handed out for an ask of `[address, end)` is marked with,
/// under [`LOOSE`]'s lock (see `let_go_idle`).
fn loose_note(address: u64, end: u64, unsized_ask: bool) -> impl Fn(&Shadow) {
    move |shadow: &Shadow| {
        shadow.used.store(crate::host::moment(), Ordering::Relaxed);
        shadow.asked[0].fetch_min(address, Ordering::Relaxed);
        shadow.asked[1].fetch_max(end, Ordering::Relaxed);
        if unsized_ask {
            shadow.unsized_asks.fetch_add(1, Ordering::Relaxed);
        }
    }
}

/// As [`find`], making nothing (`VICTORY_SLOT_NOW`, `crate::slot_now`): the
/// copy `find` would give for `[address, address + len)` if it holds a host
/// buffer already, else `None`. The same copy, not just one that holds the
/// range ([`made`] takes the longest window, which can be another): a slot
/// made on it is the one the heap pass brings up to date. A window handed
/// out is marked asked for as [`loose`] marks it.
pub(crate) fn find_made(address: u64, len: u64) -> Option<Arc<Shadow>> {
    let end = address.checked_add(len.max(1))?;
    {
        let map = buffers();
        if let Some((_, entry)) = map.range(..=(address, usize::MAX)).rev().take(64).find(|(_, e)| e.end >= end) {
            return entry.shadow.clone();
        }
    }
    let unsized_ask = len <= 1;
    let map = LOOSE.lock().unwrap_or_else(|e| e.into_inner());
    let key = loose_key(&map, address, end, unsized_ask, false, window(), tails());
    let shadow = map.get(&key)?;
    loose_note(address, end, unsized_ask)(shadow);
    Some(shadow.clone())
}

/// As [`find_for_view`], making nothing ([`find_made`]).
pub(crate) fn find_for_view_made(address: u64, len: u64, grain: u64) -> Option<Arc<Shadow>> {
    let base = find_made(address, len)?;
    if grain <= 1 || base.offset(address).is_multiple_of(grain) || !element_windows() {
        return Some(base);
    }
    let end = address.checked_add(len.max(1))?;
    let key = element_window(address, end, grain, window());
    let map = LOOSE.lock().unwrap_or_else(|e| e.into_inner());
    let shadow = map.get(&key)?;
    shadow.used.store(crate::host::moment(), Ordering::Relaxed);
    shadow.asked[0].fetch_min(address, Ordering::Relaxed);
    shadow.asked[1].fetch_max(end, Ordering::Relaxed);
    Some(shadow.clone())
}

/// The window `[start, start + len)` of [`LOOSE`], made if it is not
/// there; `note` marks it asked for, under the table's lock.
fn window_in(
    map: &mut BTreeMap<(u64, u64), Arc<Shadow>>,
    start: u64,
    len: u64,
    note: impl Fn(&Shadow),
) -> Option<Arc<Shadow>> {
    if let Some(shadow) = map.get(&(start, len)) {
        note(shadow);
        return Some(shadow.clone());
    }
    // In place, if asked for and the window's memory can be opened: the
    // window is the title's own memory, with nothing to copy.
    #[cfg(windows)]
    if let Some(placed) = crate::inplace::place_for(start, len, true) {
        let shadow = Arc::new(Shadow::placed(placed, start, len, true));
        note(&shadow);
        map.insert((start, len), shadow.clone());
        return Some(shadow);
    }
    let (buffer, data) = host()?.shared_buffer(len)?;
    crate::host::name(&buffer, || format!("title memory {start:#x}+{len:#x}"));
    // With room for windows on the card (`window_card_most`): shaders get a
    // buffer there, and the one just made is the CPU's side.
    let (buffer, card) = match window_card_for(start, len) {
        Some(on_card) => {
            crate::host::name(&on_card, || format!("title memory {start:#x}+{len:#x} on the card"));
            let card = Card {
                staging: buffer,
                before: Mutex::default(),
                dirty: Mutex::default(),
                sent: Mutex::default(),
                size: len,
            };
            (on_card, Some(card))
        }
        None => (buffer, None),
    };
    // SAFETY: a live buffer.
    let gpu = unsafe { buffer.GetGPUVirtualAddress() };
    tracing::debug!(
        start = format_args!("{start:#x}"),
        len,
        "loose memory copied to the host"
    );
    let mut shadow = Shadow::new(buffer, data, gpu, start, len);
    shadow.window = true;
    shadow.card = card;
    let shadow = Arc::new(shadow);
    if shadow.card.is_some() {
        CARDED.lock().unwrap_or_else(|e| e.into_inner()).push(Arc::downgrade(&shadow));
    }
    note(&shadow);
    map.insert((start, len), shadow.clone());
    Some(shadow)
}

#[cfg(test)]
mod window_tests {
    use super::{WINDOW, cover, element_window, grid, holder, longest_tail, loose_key, tail_of, window_of};

    /// `VICTORY_SLOT_NOW`: a lookup of memory that has no host copy gives
    /// none and makes none (no buffer entry, no window put in the map), for
    /// a whole-buffer ask, an unsized one and an element window's.
    #[test]
    fn a_lookup_that_makes_nothing_makes_no_copy() {
        let at = 0x7e5a_0013_f000u64;
        let over = |map: &std::collections::BTreeMap<(u64, u64), std::sync::Arc<super::Shadow>>| {
            map.keys().any(|&(start, len)| start <= at && at < start + len)
        };
        assert!(!over(&super::LOOSE.lock().unwrap_or_else(|e| e.into_inner())));
        assert!(super::find_made(at, 0x2_0000).is_none());
        assert!(super::find_made(at, 1).is_none());
        assert!(super::find_for_view_made(at + 8, 0x1000, 48).is_none());
        assert!(!over(&super::LOOSE.lock().unwrap_or_else(|e| e.into_inner())));
        assert!(!super::buffers().keys().any(|&(start, _)| start <= at && at < start + 0x2_0000));
    }

    /// `VICTORY_SLOT_NOW`: the lookup that makes nothing names the window
    /// `find` names (an ask with a length, `any` false), whatever windows
    /// are there; the longest window holding the ask (`holder`, what
    /// `made` takes) is another one where the windows are cut finer, so a
    /// slot made on it would show a copy the heap pass never refreshes.
    /// The key is only looked up: the map is not changed.
    #[test]
    fn a_lookup_that_makes_nothing_names_the_window_find_would_make() {
        let cell = 0xd_1200_0000u64;
        let fine = 256u64 << 10;
        let mut map: std::collections::BTreeMap<(u64, u64), ()> = std::collections::BTreeMap::new();
        // An ask across a fine grid line, and a longer window holding it.
        let (ask, end) = (cell + 0x13_f000, cell + 0x14_1000);
        map.insert((cell + 0x10_0000, 0x10_0000), ());
        let named = loose_key(&map, ask, end, false, false, fine, false);
        assert_eq!(named, window_of(ask, end, fine));
        assert_eq!(named, (cell + 0x10_0000, 0x8_0000));
        let longest = holder(map.keys().copied(), ask, end);
        assert_eq!(longest, Some((cell + 0x10_0000, 0x10_0000)));
        assert_ne!(Some(named), longest);
        // On the default grid both are the cell's window.
        assert_eq!(loose_key(&map, ask, end, false, false, WINDOW, false), (cell, WINDOW));
        // An unsized ask keeps the 4 MiB grid; with tails, the longest tail
        // there or its own.
        assert_eq!(loose_key(&map, ask, ask + 1, true, false, fine, false), (cell, WINDOW));
        assert_eq!(loose_key(&map, ask, ask + 1, true, false, fine, true), tail_of(ask, ask + 1));
        assert_eq!(tail_of(ask, ask + 1), (cell + 0x10_0000, WINDOW - 0x10_0000));
        map.insert((cell, WINDOW), ());
        assert_eq!(loose_key(&map, ask, ask + 1, true, false, fine, true), (cell, WINDOW));
        // `any` (draws, `find_any`) takes the longest holder on a fine grid;
        // the slot's lookup never asks with it.
        assert_eq!(loose_key(&map, ask, end, false, true, fine, false), (cell, WINDOW));
        assert_eq!(map.len(), 2);
    }

    /// A view's element window starts a whole number of elements below the
    /// view, in the view's cell, and ends where the cell ends.
    #[test]
    fn element_windows_lie_on_the_views_elements() {
        let cell = 0xd_1200_0000u64;
        for (offset, grain) in [(1_158_832u64, 12u64), (7_205_520 % WINDOW, 32), (5, 16), (0x3f_fff0, 48)] {
            let address = cell + offset;
            let end = address + 4 * grain;
            let (start, len) = element_window(address, end, grain, WINDOW);
            assert_eq!((address - start) % grain, 0, "{offset} {grain}");
            assert!(start >= cell && start < cell + grain && start <= address);
            assert_eq!(start + len, window_of(address, end, WINDOW).0 + window_of(address, end, WINDOW).1);
            assert!(start + len >= end);
        }
    }

    /// An ask that may take any window takes the longest that holds all of
    /// it, and none that holds only a part.
    #[test]
    fn an_ask_takes_the_longest_window_that_holds_it() {
        let cell = 0xd_1200_0000u64;
        let (ask, end) = (cell + 0x9_0000, cell + 0xb_0000);
        assert_eq!(holder([].into_iter(), ask, end), None);
        let there = [
            (cell, 0x4_0000),            // ends below the ask
            (cell + 0x8_0000, 0x2_0000), // holds its first half only
            (cell + 0x8_0000, 0x4_0000), // holds it
            (cell + 0x4_0000, 0x10_0000), // holds it, longer
            (cell + 0xa_0000, 0x40_0000), // begins above it
        ];
        assert_eq!(holder(there.into_iter(), ask, end), Some((cell + 0x4_0000, 0x10_0000)));
        // Of two as long, the one that begins lower.
        let two = [(cell + 0x8_0000, 0x8_0000), (cell + 0x4_0000, 0x8_0000)];
        assert_eq!(holder(two.into_iter(), ask, end), Some((cell + 0x4_0000, 0x8_0000)));
    }

    /// What windows lie over counts each byte once.
    #[test]
    fn overlapping_windows_cover_their_memory_once() {
        assert_eq!(cover([].into_iter()), 0);
        let apart = [(0x10_0000u64, 0x4_0000u64), (0x20_0000, 0x4_0000)];
        assert_eq!(cover(apart.into_iter()), 0x8_0000);
        // One inside another, one overlapping its end, one touching.
        let over = [
            (0x10_0000u64, 0x10_0000u64),
            (0x14_0000, 0x4_0000),
            (0x1c_0000, 0x8_0000),
            (0x24_0000, 0x4_0000),
        ];
        assert_eq!(cover(over.into_iter()), 0x18_0000);
    }

    /// A tail runs from the ask's page to the end of its 4 MiB cell, and an
    /// ask takes the longest tail there is that holds it.
    #[test]
    fn tails_run_to_the_cells_end_and_the_longest_is_taken() {
        let cell = 0xd_1200_0000u64;
        let ask = cell + 0x12_3456;
        assert_eq!(tail_of(ask, ask + 1), (cell + 0x10_0000, WINDOW - 0x10_0000));
        // The cell's first page: the whole cell, the window there always was.
        assert_eq!(tail_of(cell + 0xffff, cell + 0x1_0000), (cell, WINDOW));
        let end = cell + WINDOW;
        let tail = |from: u64| (cell + from, WINDOW - from);
        // Nothing there, or only tails that begin above the ask.
        assert_eq!(longest_tail([].into_iter(), ask, ask + 1), None);
        assert_eq!(longest_tail([tail(0x20_0000)].into_iter(), ask, ask + 1), None);
        // The longest of those that hold the ask; windows that do not reach
        // the cell's end (cut on a finer grid for asks with a length) and
        // windows of other cells are not tails.
        let there = [
            (cell - WINDOW, WINDOW),
            (cell, 0x4_0000),
            tail(0x8_0000),
            tail(0x10_0000),
            (cell + 0x10_0000, 0x4_0000),
            tail(0x20_0000),
        ];
        assert_eq!(longest_tail(there.into_iter(), ask, ask + 1), Some(tail(0x8_0000)));
        let (start, bytes) = tail(0x8_0000);
        assert!(start <= ask && start + bytes == end);
        // The whole cell's window is the longest tail of all.
        let with_whole = [(cell, WINDOW), tail(0x8_0000)];
        assert_eq!(longest_tail(with_whole.into_iter(), ask, ask + 1), Some((cell, WINDOW)));
    }

    /// The setting takes powers of two from 64 KiB to 4 MiB; anything else
    /// leaves the grid as it was.
    #[test]
    fn the_grid_is_a_power_of_two_or_the_default() {
        assert_eq!(grid(None), WINDOW);
        assert_eq!(grid(Some(4096)), WINDOW);
        assert_eq!(grid(Some(1024)), 1 << 20);
        assert_eq!(grid(Some(256)), 256 << 10);
        assert_eq!(grid(Some(64)), 64 << 10);
        for bad in [0, 32, 100, 1000, 8192] {
            assert_eq!(grid(Some(bad)), WINDOW, "{bad}");
        }
    }

    /// A window holds its ask and is cut on the grid; on the default grid
    /// it is the window there always was.
    #[test]
    fn windows_hold_their_ask_on_the_grid() {
        let (address, end) = (0xd_1234_5678u64, 0xd_1234_5678u64 + 0x9000);
        assert_eq!(window_of(address, end, WINDOW), (0xd_1200_0000, 4 << 20));
        assert_eq!(window_of(address, end, 1 << 20), (0xd_1230_0000, 1 << 20));
        assert_eq!(window_of(address, end, 256 << 10), (0xd_1234_0000, 256 << 10));
        // An ask across a grid line takes both cells.
        let end = address + 0x4_0000;
        assert_eq!(window_of(address, end, 256 << 10), (0xd_1234_0000, 512 << 10));
        for g in [64u64 << 10, 256 << 10, 1 << 20, WINDOW] {
            let (start, len) = window_of(address, end, g);
            assert!(start <= address && start + len >= end);
            assert!(start % g == 0 && len % g == 0);
        }
    }
}

/// For device-removed reports: the copy of title memory whose host range
/// starts closest below host GPU address `va`, and where `va` is in it.
pub(crate) fn near(va: u64) -> String {
    let mut all: Vec<(u64, u64, u64)> = buffers()
        .values()
        .filter_map(|e| e.shadow.as_deref().map(|s| (s.gpu, s.start, s.len)))
        .collect();
    all.extend(
        LOOSE
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .values()
            .map(|s| (s.gpu, s.start, s.len)),
    );
    let below = all.iter().filter(|c| c.0 <= va).max();
    let above = all.iter().filter(|c| c.0 > va).min();
    let mut text = match below {
        Some(&(gpu, start, len)) => format!(
            "; the nearest title memory copy below it: {start:#x}+{len:#x} at host {gpu:#x}, offset {:#x}",
            va - gpu
        ),
        None => "; no title memory copy below it".into(),
    };
    if let Some(&(gpu, start, len)) = above {
        text.push_str(&format!(
            "; the nearest above: {start:#x}+{len:#x} at host {gpu:#x} ({} copies in all)",
            all.len()
        ));
    }
    text
}

/// Every copy of title memory alive, title buffers' and windows', for a
/// replay capture's start (`crate::replay`).
#[cfg(feature = "diagnostics")]
pub(crate) fn all_copies() -> Vec<Arc<Shadow>> {
    let mut all: Vec<Arc<Shadow>> = buffers().values().filter_map(|e| e.shadow.clone()).collect();
    all.extend(LOOSE.lock().unwrap_or_else(|e| e.into_inner()).values().cloned());
    all
}

#[cfg(feature = "diagnostics")]
impl Shadow {
    /// Its first title address, its bytes, whether it is in the card's
    /// memory, whether it is a window.
    pub(crate) fn describe(&self) -> (u64, u64, bool, bool) {
        (self.start, self.len, self.card.is_some(), self.window)
    }

    /// Whether it is a copy at all (not title memory in place).
    pub(crate) fn is_copy(&self) -> bool {
        self.place.is_none()
    }

    /// The bytes shaders see, where the CPU has them: the copy's mapping;
    /// `None` for a copy in the card's memory (its card side is read back)
    /// and for memory in place.
    pub(crate) fn mapped(&self) -> Option<&[u8]> {
        if self.card.is_some() || self.place.is_some() {
            return None;
        }
        // SAFETY: the copy's mapping, `len` bytes, alive with the copy; the
        // card is idle and the submitting thread is the caller's.
        Some(unsafe { std::slice::from_raw_parts(self.data.cast_const(), self.len as usize) })
    }

    /// For a replay capture's start, `gpu` being what shaders see of the
    /// copy from offset `from` on: the 4 KiB pages of title memory where the copy holds
    /// bytes title memory does not, though the copy is current with all the
    /// title wrote there. Those are bytes only the GPU has: shader writes
    /// outside declared ranges (which never go back, and for a copy in the
    /// card's memory stay on the card until a declared range holds their
    /// piece). Each page with the copy's bytes in it, title memory's around
    /// them, and the hash of the page as title memory has it. Left out: memory not write-watched (its copy is taken whole
    /// at every use), parts the copy does not hold current, ranges shaders
    /// write that are not copied back yet, and of a copy in the card's
    /// memory the bytes its CPU side has not sent up. Also returns the
    /// bytes that differ.
    pub(crate) fn copy_only(&self, from: usize, gpu: &[u8]) -> (Vec<(u64, Vec<u8>, [u8; 32])>, u64) {
        let start = self.start as usize;
        if self.place.is_some() || from + gpu.len() > self.len as usize || gpu.is_empty() {
            return (Vec::new(), 0);
        }
        // The part of title memory `gpu` shows.
        let (lo, end) = (start + from, start + from + gpu.len());
        if self.watched.load(Ordering::Relaxed) != 1 {
            return (Vec::new(), 0);
        }
        let busy: Vec<(usize, usize)> = self.pending.lock().unwrap_or_else(|e| e.into_inner()).clone();
        let unsent: Vec<(usize, usize)> = self
            .card
            .as_ref()
            .map(|c| c.dirty.lock().unwrap_or_else(|e| e.into_inner()).iter().map(|&(a, b)| (start + a, start + b)).collect())
            .unwrap_or_default();
        let Some((_, written)) = crate::watch::writes(lo, end, true) else {
            return (Vec::new(), 0);
        };
        let held = self.copied.lock().unwrap_or_else(|e| e.into_inner()).clone();
        // One question for a whole 64 KiB page, one per 4 KiB page only
        // where it is not all readable.
        let mut big_readable = (usize::MAX, false);
        let mut read = |at: usize, page: &mut [u8]| {
            let big = at / PAGE;
            if big_readable.0 != big {
                big_readable = (big, crate::texture::committed((big * PAGE) as *const u8, PAGE));
            }
            if !big_readable.1 && !crate::texture::committed(at as *const u8, page.len()) {
                return false;
            }
            // SAFETY: committed (readable) title memory, a whole page.
            unsafe { std::ptr::copy_nonoverlapping(at as *const u8, page.as_mut_ptr(), page.len()) };
            true
        };
        gpu_only_pages(
            (lo, end),
            gpu,
            (&held, start / PAGE),
            &written,
            &[&busy[..], &unsent[..]],
            &mut read,
        )
    }
}

/// [`Shadow::copy_only`] of title memory `[lo, end)`, whose copy shows
/// `gpu`: the 4 KiB pages where the copy holds what the title wrote there
/// (`held`, from 64 KiB page `base` on; `written`, the pages' last writes
/// in page order) and still differs, each with the copy's bytes in it and
/// the hash of title memory's page (`read` reads one; false: unreadable),
/// and the bytes that differ. Pages that touch a range of `skip` are left
/// out.
#[cfg(feature = "diagnostics")]
fn gpu_only_pages(
    (lo, end): (usize, usize),
    gpu: &[u8],
    (held, base): (&[Held], usize),
    written: &[(usize, u64)],
    skip: &[&[(usize, usize)]],
    read: &mut dyn FnMut(usize, &mut [u8]) -> bool,
) -> (Vec<(u64, Vec<u8>, [u8; 32])>, u64) {
    const SMALL: usize = 4096;
    let mut out = Vec::new();
    let mut differ = 0u64;
    let mut page = vec![0u8; SMALL];
    // In page order, as the pages below.
    let mut writes = written.iter().peekable();
    for at in (lo / SMALL * SMALL..end).step_by(SMALL) {
        let (a, b) = (at.max(lo), (at + SMALL).min(end));
        let big = a / PAGE;
        while writes.next_if(|&&(p, _)| p < big).is_some() {}
        let write = match writes.peek() {
            Some(&&(p, w)) if p == big => w,
            _ => 0,
        };
        let Some(h) = big.checked_sub(base).and_then(|i| held.get(i)) else { continue };
        let touches = skip.iter().any(|r| r.iter().any(|&(x, y)| x < b && y > a));
        if !h.holds(big, write, a, b) || touches || !read(at, &mut page) {
            continue;
        }
        let ours = &gpu[a - lo..b - lo];
        let n = page[a - at..b - at].iter().zip(ours).filter(|(t, o)| t != o).count();
        if n == 0 {
            continue;
        }
        differ += n as u64;
        let title_hash = *blake3::hash(&page).as_bytes();
        page[a - at..b - at].copy_from_slice(ours);
        out.push((at as u64, page.clone(), title_hash));
    }
    (out, differ)
}

#[cfg(all(test, feature = "diagnostics"))]
mod gpu_only_tests {
    use super::{Held, PAGE, gpu_only_pages};

    /// Only pages the copy holds current, outside ranges to skip and
    /// readable, whose bytes differ, come out, each with the copy's bytes
    /// in title memory's page.
    #[test]
    fn gpu_only_pages_are_current_differing_pages() {
        const SMALL: usize = 4096;
        // A buffer of two 64 KiB pages from 64 KiB + 100 on.
        let (lo, end) = (PAGE + 100, 3 * PAGE);
        let title = |at: usize| (at / 7) as u8;
        let mut gpu: Vec<u8> = (lo..end).map(title).collect();
        // The GPU wrote bytes in the first 4 KiB page (part in the
        // buffer), in a page of the second 64 KiB page, and in a page to be
        // skipped and one title memory cannot read.
        for at in [lo + 10, PAGE + 5 * SMALL + 1, PAGE + 5 * SMALL + 2, 2 * PAGE + 3 * SMALL, 2 * PAGE + 6 * SMALL, 2 * PAGE + 9 * SMALL] {
            gpu[at - lo] ^= 0x5a;
        }
        // The first 64 KiB page held at asking 5, written at 3: current.
        // The second held at 5 but written at 8 (title newer) except where
        // it is held again, in part, at 9.
        let held = [
            Held { whole: 5, ..Held::default() },
            Held { whole: 5, part: 9, lo: 0, hi: (4 * SMALL) as u32 },
        ];
        let written = [(1, 3), (2, 8)];
        let skip = [(2 * PAGE + 6 * SMALL, 2 * PAGE + 6 * SMALL + 1)];
        let mut read = |at: usize, page: &mut [u8]| {
            if at == 2 * PAGE + 9 * SMALL {
                return false;
            }
            for (i, b) in page.iter_mut().enumerate() {
                *b = title(at + i);
            }
            true
        };
        let (pages, differ) = gpu_only_pages((lo, end), &gpu, (&held, 1), &written, &[&skip], &mut read);
        let at: Vec<u64> = pages.iter().map(|p| p.0).collect();
        // Not the second 64 KiB page's 6th and 9th 4 KiB pages (title
        // newer there anyway), its 3rd only because it is held again.
        assert_eq!(at, vec![PAGE as u64, (PAGE + 5 * SMALL) as u64, (2 * PAGE + 3 * SMALL) as u64]);
        assert_eq!(differ, 4);
        for (at, bytes, hash) in &pages {
            let at = *at as usize;
            let page: Vec<u8> = (at..at + SMALL).map(title).collect();
            assert_eq!(*hash, *blake3::hash(&page).as_bytes(), "title memory's hash");
            for (i, &b) in bytes.iter().enumerate() {
                let want = if at + i >= lo { gpu[at + i - lo] } else { title(at + i) };
                assert_eq!(b, want, "byte {i} of page {at:#x}");
            }
        }
    }
}

#[cfg(test)]
mod reregistered_tests {
    use super::parse_hold;
    use std::time::Duration;

    /// `VICTORY_RETIRE_REREGISTERED` takes seconds, 0 or more.
    #[test]
    fn holds_from_the_variable() {
        assert_eq!(parse_hold("8"), Some(Duration::from_secs(8)));
        assert_eq!(parse_hold(" 0.5 "), Some(Duration::from_millis(500)));
        assert_eq!(parse_hold("0"), Some(Duration::ZERO));
        assert_eq!(parse_hold("100000"), Some(Duration::from_secs(600)));
        for bad in ["", "-1", "on", "NaN", "inf"] {
            assert_eq!(parse_hold(bad), None, "{bad}");
        }
    }
}
