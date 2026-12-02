//! Texture contents the title writes itself (decision 0007, "Texture
//! memory"): streamed pages, layout-library copies, movie frames, glyph
//! atlases. Such a texture lives in console memory in its tiled layout;
//! before a submission samples its host copy, the memory is detiled into a
//! staging buffer when its content changed, and the staging buffer is
//! copied into the host texture.
//!
//! "Changed" means a page of the memory was written since the last detiling
//! ([`crate::watch`]), in write-watched memory; in physical-page views,
//! which cannot be watched, a content hash of the whole memory at every
//! submission that samples it.
//!
//! shortcut: a change detiles the whole texture, not the pages written.
//! Only textures read through descriptor tables are brought up to date
//! (directly indexed views are not known per draw); plane 0 is uploaded
//! (every mip and array slice), depth and stencil planes are not.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use windows::Win32::Graphics::Direct3D12::*;

use crate::host::{HostList, host};
use crate::object::This;

macro_rules! once {
    ($($arg:tt)*) => {{
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::warn!($($arg)*));
    }};
}

/// A texture's upload state: the staging buffer laid out as the host
/// texture's subresources, and what was last detiled.
pub(crate) struct Staging {
    buffer: ID3D12Resource,
    /// Its bytes.
    #[cfg(feature = "diagnostics")]
    size: u64,
    data: *mut u8,
    footprints: Vec<D3D12_PLACED_SUBRESOURCE_FOOTPRINT>,
    rows: Vec<u32>,
    layout: victory_formats::texture::Layout,
    /// Mips per array slice.
    mips: u32,
    /// The title's top mips the host copy lacks
    /// (`crate::resource::mip_drop`): host mip `m` is the title's `m +
    /// dropped`.
    dropped: u32,
    /// The staging buffer's bytes (counted in `STAGED` while it lives).
    bytes: u64,
    memory: *const u8,
    /// The bytes of title memory read from `memory`: the layout's size, or
    /// with `VICTORY_TEXTURE_LEVELS` (`crate::levels`) and top mips
    /// dropped only what the mips the copy has take
    /// (`Layout::held_bytes`): what lies past them is other textures'.
    read: usize,
    last: Mutex<Last>,
    /// Whether the staging buffer was detiled since a submitted list last
    /// uploaded it, and whether one has uploaded it at all: a list records
    /// the upload only then. (Every list that sampled a title texture
    /// uploaded all of it again, changed or not: 5,411 subresource copies
    /// of 1,120 textures in one frame of run 18.)
    dirty: std::sync::atomic::AtomicBool,
    uploaded: std::sync::atomic::AtomicBool,
    /// When a list last recorded a use of it (`crate::host::moment`).
    used: std::sync::atomic::AtomicU64,
    /// With the stale copy probe's textures (`crate::stale_probe`): the
    /// hash of the memory last detiled into the staging buffer.
    #[cfg(feature = "diagnostics")]
    probe_tiled: Mutex<Option<u128>>,
}

/// What a texture's staging buffer holds: the hash of the memory detiled
/// (memory not watched), or the write-watch asking it was detiled after.
#[derive(Default)]
struct Last {
    hash: Option<blake3::Hash>,
    asked: u64,
    /// The frame a partly mapped texture was last read in.
    partial: Option<u64>,
    /// Write-watched memory: what each of its blocks held when it was
    /// last detiled ([`Blocks`]).
    blocks: Blocks,
    /// The digest of the memory the staging buffer was last detiled from
    /// (`crate::same`); `None`: not detiled yet, or from bytes not hashed.
    tiled: Option<blake3::Hash>,
    /// The host copy whose last upload, noted as what it holds, reads this
    /// staging buffer ([`note_held`]).
    gave: Option<std::sync::Weak<crate::resource::HostTexture>>,
}

impl Last {
    /// The staging buffer was detiled just now, from memory with `digest`
    /// (`None`: not hashed, or not all of it detiled). A host copy noted as
    /// holding what the buffer held is no longer known to (a submission
    /// that has not run yet reads the new bytes).
    fn detiled(&mut self, digest: Option<blake3::Hash>) {
        self.tiled = digest;
        if let Some(copy) = self.gave.take().and_then(|copy| copy.upgrade()) {
            copy.redetiled();
        }
    }
}

/// Whether a write-watched texture whose written blocks hold the bytes
/// they held at its last detiling is left as it is (`VICTORY_TEXTURE_BLOCKS`;
/// on by default, `=0`: detiled and uploaded again, as before).
///
/// The write watch tells of a whole 64 KiB block (`crate::watch::PAGE`):
/// a write anywhere in it, also to other data that shares the block, or
/// of the same bytes again, counted as a change of the texture, which was
/// detiled whole and uploaded by the next list that sampled it. A replay
/// writes the recorded pages before the calls that read them, opening
/// their blocks, and its memory is all write-watched (in the run, textures
/// in physical-page views are hashed instead): frame 1300 of
/// `main4-1290.vrc` recorded 1,277 subresource copies of 76 textures (one
/// 64x64x32 texture 17 times) against 41 in the live frame, with 81 MB of
/// "textures" and 11.6 ms of the card's time a frame.
/// Exact: only blocks the watch reports are hashed (the others are trusted
/// to be unwritten, as before), and only the texture's own bytes in them.
fn block_hashes() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TEXTURE_BLOCKS").is_none_or(|v| v != "0"))
}

/// Since the start: refreshes of write-watched textures whose written
/// blocks were found as they were (not detiled), and the bytes of blocks
/// hashed to find it.
pub(crate) static SAME_BLOCKS: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// The most refreshes a texture whose written blocks keep changing goes
/// without its blocks hashed ([`Blocks::found`]).
const BLOCKS_BACKOFF_MOST: u32 = 64;

/// What each write-watched block (`crate::watch::PAGE`, by address) of a
/// texture's memory held when the texture was last detiled: a hash of the
/// texture's bytes in it. Kept only while every hash is of the bytes the
/// staging buffer was detiled from; a refresh that detiles in another way
/// forgets them.
///
/// A texture whose written blocks are found changed again and again (a
/// movie frame) has them hashed less often: after the second such finding
/// in a row the hashes are dropped for 2, 6, 14, ... refreshes (fewer than
/// [`BLOCKS_BACKOFF_MOST`]), in which it is detiled as before, and taken
/// again after.
#[derive(Default)]
struct Blocks {
    /// One per block from the texture's first; empty: not known.
    hashes: Vec<u128>,
    /// Refreshes left in which the blocks are not hashed.
    wait: u32,
    /// The last back-off (0: the last look found them as they were).
    backoff: u32,
}

/// What a refresh of a written write-watched texture does ([`Blocks::plan`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Plan {
    /// Hash the written blocks and compare.
    Compare,
    /// Detile, and hash every block of what was detiled.
    Take,
    /// Detile, as before.
    Detile,
}

impl Blocks {
    /// The blocks `[start, start + size)` lies in.
    fn count(start: usize, size: usize) -> usize {
        if size == 0 {
            return 0;
        }
        (start + size - 1) / crate::watch::PAGE - start / crate::watch::PAGE + 1
    }

    /// Of the texture's memory `[start, start + size)`, the offsets
    /// `[from, to)` that lie in block `block` (a block number, by address);
    /// `None` if none do.
    fn span(start: usize, size: usize, block: usize) -> Option<(usize, usize)> {
        let page = crate::watch::PAGE;
        let from = (block * page).max(start);
        let to = ((block + 1) * page).min(start + size);
        (from < to).then(|| (from - start, to - start))
    }

    fn hash(bytes: &[u8]) -> u128 {
        let mut first = [0u8; 16];
        first.copy_from_slice(&blake3::hash(bytes).as_bytes()[..16]);
        u128::from_le_bytes(first)
    }

    fn known(&self, start: usize, size: usize) -> bool {
        !self.hashes.is_empty() && self.hashes.len() == Self::count(start, size)
    }

    fn forget(&mut self) {
        self.hashes.clear();
    }

    /// For a refresh that found the texture written since the last one.
    fn plan(&mut self, start: usize, size: usize) -> Plan {
        if self.wait > 0 {
            self.wait -= 1;
            self.forget();
            return Plan::Detile;
        }
        if self.known(start, size) { Plan::Compare } else { Plan::Take }
    }

    /// Whether the texture's bytes in blocks `written` (block numbers)
    /// hash as they did; `hash_at(from, len)` hashes the texture's bytes
    /// `[from, from + len)` (offsets into its memory) as they are now.
    /// Returns that, and the bytes hashed. Blocks outside the texture are
    /// passed over.
    fn unchanged(
        &self,
        start: usize,
        size: usize,
        written: &[usize],
        mut hash_at: impl FnMut(usize, usize) -> u128,
    ) -> (bool, usize) {
        let first = start / crate::watch::PAGE;
        let mut hashed = 0;
        for &block in written {
            let Some((from, to)) = Self::span(start, size, block) else {
                continue;
            };
            let Some(&was) = self.hashes.get(block - first) else {
                return (false, hashed);
            };
            hashed += to - from;
            if hash_at(from, to - from) != was {
                return (false, hashed);
            }
        }
        (true, hashed)
    }

    /// What [`Blocks::unchanged`] found: `same`, or else that the texture is
    /// detiled now from `tiled` (its whole memory, as read for that) with
    /// blocks `written` changed.
    fn found(&mut self, same: bool, start: usize, tiled: &[u8], written: &[usize]) {
        if same {
            self.backoff = 0;
            return;
        }
        self.backoff = (self.backoff * 2 + 1).min(BLOCKS_BACKOFF_MOST);
        // The first change after a look that found none keeps the hashes
        // (a texture streamed in once); one after another drops them.
        self.wait = self.backoff - 1;
        if self.wait > 0 {
            self.forget();
            return;
        }
        let first = start / crate::watch::PAGE;
        for &block in written {
            if let Some((from, to)) = Self::span(start, tiled.len(), block)
                && let Some(slot) = self.hashes.get_mut(block - first)
            {
                *slot = Self::hash(&tiled[from..to]);
            }
        }
    }

    /// Hashes every block of `tiled` (the texture's whole memory at
    /// `start`, as just detiled).
    fn take(&mut self, start: usize, tiled: &[u8]) {
        let first = start / crate::watch::PAGE;
        self.hashes.clear();
        self.hashes.extend((0..Self::count(start, tiled.len())).map(|k| {
            let (from, to) = Self::span(start, tiled.len(), first + k).unwrap_or((0, 0));
            Self::hash(&tiled[from..to])
        }));
    }
}

// SAFETY: the staging mapping is written only at submission, under
// `last`'s lock; the title memory is only read.
unsafe impl Send for Staging {}
// SAFETY: as above.
unsafe impl Sync for Staging {}

static STAGING: Mutex<Option<HashMap<usize, Arc<Staging>>>> = Mutex::new(None);

/// The buffer a texture the host writes is copied through into the texture
/// of a view the title placed in its memory in another format
/// ([`alias`]): every level of every layer as each of the two formats lays
/// it out for a copy (the same bytes: the texels are as wide), the written
/// texture's layout first.
struct Through {
    buffer: ID3D12Resource,
    parts: Vec<(
        D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
        D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
    )>,
}

/// The most levels times layers [`alias`] copies (a cube of nine levels).
const ALIAS_PARTS: u32 = 54;

// SAFETY: a device-local buffer only lists record copies with.
unsafe impl Send for Through {}
// SAFETY: as above.
unsafe impl Sync for Through {}

/// The copy buffers of [`alias`], by the placed view's texture.
static THROUGH: Mutex<Option<HashMap<usize, Arc<Through>>>> = Mutex::new(None);

/// `VICTORY_ALIAS_SOURCE=1` (off by default): [`alias`] copies from the
/// texture the host wrote the first time the list reads the view after
/// that texture, keyed on the pair, not only at the view's first use in
/// the list. The view's first use is also spent by an upload of it from
/// title memory ([`upload`], the lists' copies and the draws' texture
/// refreshes take the same key), and the copy was then left out: the
/// shader read the title memory's bytes, zero where the card wrote packed
/// R9G9B9E5 light (fxceless 19a45d1, read back there: zeros before,
/// packed light after; as scarlett c45b43e9 and 411a7452 have it, on by
/// default there). Candidate for the flat light and the grey-blue haze
/// (sky, probes and bounced light read as zero). Counted in
/// [`ALIAS_AFTER_UPLOAD`].
/// shortcut: an upload of the view after the copy in the same list still
/// overwrites it until the source is used in another way.
fn alias_source() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("VICTORY_ALIAS_SOURCE").is_some_and(|v| v == "1");
        if on {
            tracing::info!("VICTORY_ALIAS_SOURCE: alias copies keyed on their source in each list");
        }
        on
    })
}

/// Alias copies [`alias_source`] made that the view's first use alone left
/// out.
static ALIAS_AFTER_UPLOAD: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Brings `placed`, the texture of a view the title placed in the memory
/// of `source` in another format (`crate::resource::alias_of`), up to date
/// with what the host wrote to `source`: the texels of every level and
/// layer are copied as they are, through a buffer (the host copies between
/// two formats of one texel width in no other way). Recorded the first time
/// the list reads the view
/// and again whenever the list used `source` in another way since (wrote
/// it, or read it itself). Leaves `placed` in the copy destination state,
/// as [`upload`] does. False if the copy cannot be made: the caller fills
/// the texture from title memory, as before.
pub(crate) fn alias(list: &HostList, placed: This, source: This) -> bool {
    const TARGET_OR_UNORDERED: u32 = 0x4 | 0x8;
    const COPY_DEST: u32 = 0x400;
    const COPY_SOURCE: u32 = 0x800;
    let (Some(to), Some(from)) = (
        crate::resource::host_resource(placed),
        crate::resource::host_resource(source),
    ) else {
        return false;
    };
    let Some(host) = host() else { return false };
    let through = {
        let mut map = THROUGH.lock().unwrap_or_else(|e| e.into_inner());
        let map = map.get_or_insert_with(HashMap::new);
        match map.get(&(placed as usize)) {
            Some(through) => through.clone(),
            None => {
                // SAFETY: live textures.
                let (of_from, of_to) = unsafe { (from.GetDesc(), to.GetDesc()) };
                // Levels times layers (a volume's slices are one part).
                let count = |d: &D3D12_RESOURCE_DESC| {
                    let layers = if d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D {
                        1
                    } else {
                        u32::from(d.DepthOrArraySize)
                    };
                    u32::from(d.MipLevels) * layers
                };
                let parts = count(&of_from);
                if parts == 0 || parts > ALIAS_PARTS || parts != count(&of_to) {
                    return false;
                }
                let mut rows = [(); 2]
                    .map(|()| vec![D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); parts as usize]);
                let mut bytes = [0u64; 2];
                // SAFETY: plain queries; the out pointers are ours and
                // hold `parts` layouts each.
                unsafe {
                    host.device.GetCopyableFootprints(
                        &of_from,
                        0,
                        parts,
                        0,
                        Some(rows[0].as_mut_ptr()),
                        None,
                        None,
                        Some(&mut bytes[0]),
                    );
                    host.device.GetCopyableFootprints(
                        &of_to,
                        0,
                        parts,
                        0,
                        Some(rows[1].as_mut_ptr()),
                        None,
                        None,
                        Some(&mut bytes[1]),
                    );
                }
                let alike = rows[0].iter().zip(&rows[1]).all(|(a, b)| {
                    let (fa, fb) = (a.Footprint, b.Footprint);
                    a.Offset == b.Offset
                        && (fa.Width, fa.Height, fa.Depth, fa.RowPitch)
                            == (fb.Width, fb.Height, fb.Depth, fb.RowPitch)
                });
                if bytes[0] == 0 || bytes[0] != bytes[1] || !alike {
                    return false;
                }
                let Some(buffer) = host.uav_buffer(bytes[0]) else {
                    return false;
                };
                crate::host::name(&buffer, || {
                    format!(
                        "alias copy {}x{} f{} to f{}",
                        of_from.Width, of_from.Height, of_from.Format.0, of_to.Format.0
                    )
                });
                tracing::info!(
                    view = ?placed,
                    texture = ?source,
                    width = of_from.Width,
                    height = of_from.Height,
                    parts,
                    written_as = of_from.Format.0,
                    read_as = of_to.Format.0,
                    "a view placed in the memory of a texture the host writes, in another format: read from that texture by a copy on the host"
                );
                let [of_written, of_read] = rows;
                let through = Arc::new(Through {
                    buffer,
                    parts: of_written.into_iter().zip(of_read).collect(),
                });
                map.insert(placed as usize, through.clone());
                through
            }
        }
    };
    let first = list.first_use(placed as usize);
    // With `VICTORY_ALIAS_SOURCE=1` the first copy from `source` in the list
    // is made even when the view's first use is spent ([`alias_source`]).
    let due = if alias_source() {
        let new_source = list.alias_source_changed(to, from);
        if new_source && !first {
            let n = ALIAS_AFTER_UPLOAD.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if n == 0 || n.is_power_of_two() {
                tracing::info!(
                    view = ?placed,
                    texture = ?source,
                    copies = n + 1,
                    "an alias copy made though the view's first use in the list was spent (VICTORY_ALIAS_SOURCE)"
                );
            }
        }
        new_source
    } else {
        first
    };
    // The source's first use in the list records nothing (its prelude
    // brings it to the state); a use in another way since the last copy
    // shows as a change of state.
    let before = list.transition(source, COPY_SOURCE).map(|(texture, before)| {
        let state = crate::host::legal_state(texture, COPY_SOURCE);
        let barrier = crate::host::transition(
            texture,
            D3D12_RESOURCE_STATES(before as i32),
            D3D12_RESOURCE_STATES(state as i32),
        );
        // SAFETY: an open list and a live texture.
        unsafe { list.list.ResourceBarrier(&[barrier]) };
        before
    });
    if !due && before.is_none() {
        return true;
    }
    crate::list::ensure_state(list, placed, COPY_DEST);
    let part = |texture: &ID3D12Resource, index: usize| D3D12_TEXTURE_COPY_LOCATION {
        // SAFETY: a borrowed pointer the location never releases.
        pResource: unsafe { std::mem::transmute_copy(texture) },
        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            SubresourceIndex: index as u32,
        },
    };
    let rows = |row: &D3D12_PLACED_SUBRESOURCE_FOOTPRINT| D3D12_TEXTURE_COPY_LOCATION {
        // SAFETY: as above.
        pResource: unsafe { std::mem::transmute_copy(&through.buffer) },
        Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            PlacedFootprint: *row,
        },
    };
    let (common, read, written) = (
        D3D12_RESOURCE_STATE_COMMON,
        D3D12_RESOURCE_STATE_COPY_SOURCE,
        D3D12_RESOURCE_STATE_COPY_DEST,
    );
    #[cfg(feature = "diagnostics")]
    list.note_op(|| format!("alias copy of {source:?} into {placed:?}"));
    // SAFETY: an open list and live resources; the buffer is as big as
    // the footprints and rests in the common state between copies.
    unsafe {
        list.list
            .ResourceBarrier(&[crate::host::transition(&through.buffer, common, written)]);
        for (index, (of_written, _)) in through.parts.iter().enumerate() {
            list.list
                .CopyTextureRegion(&rows(of_written), 0, 0, 0, &part(from, index), None);
        }
        list.list
            .ResourceBarrier(&[crate::host::transition(&through.buffer, written, read)]);
        for (index, (_, of_read)) in through.parts.iter().enumerate() {
            list.list
                .CopyTextureRegion(&part(to, index), 0, 0, 0, &rows(of_read), None);
        }
        list.list
            .ResourceBarrier(&[crate::host::transition(&through.buffer, read, common)]);
    }
    list.keep(&through.buffer);
    // The view's host copy holds the source's texels once this list has
    // run, no upload's bytes (`crate::same`): noted at its submission, in
    // the order the lists run. (Only where what copies hold is noted.)
    if crate::same::noting() {
        let placed = placed as usize;
        list.defer_host(move || {
            crate::resource::while_live(placed, || crate::resource::nothing_held(placed as This));
        });
    }
    // A draw that also writes the source (a view of it handled before
    // this one) needs it in that state again; the next read of the alias
    // then copies once more, as it must after a write.
    if let Some(before) = before
        && before & TARGET_OR_UNORDERED != 0
    {
        crate::list::ensure_state(list, source, before);
    }
    true
}

/// Whether a texture refresh that finds the runtime remapping title memory
/// goes on without waiting for it (`VICTORY_TEXTURE_NO_WAIT=1`; off by
/// default).
///
/// A texture whose memory is all mapped is read in place, under a lock
/// the runtime takes alone while it changes a mapping
/// (`crate::watch::title_memory_reading`), so that no page goes away under
/// the read. While the world streams in the runtime remaps all the time,
/// and each of the frame's 150-360 refreshes waited for it: runs 99-101
/// have 4, 15 and 16 frame lines with over 300 ms of "textures", up to
/// 3,708 ms, and on every one of them the wait for this lock is the whole
/// of it (1,345 of 1,381 ms; 3,630 of 3,708; the write-watch askings 3-12
/// ms, the texture's own lock 0).
///
/// With the switch the refresh asks for the lock without waiting. If the
/// runtime has it, the texture is read through the kernel instead, which
/// needs no lock: it fails if a page is not there, and then the texture is
/// left as it is and read at its next refresh, a frame later. A read
/// through the kernel costs about 0.6 ms a megabyte against 0.3 in place.
///
/// What changes for the picture: a texture that arrives while the runtime
/// is remapping may show a frame later. It never shows partly read.
fn no_wait() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TEXTURE_NO_WAIT").is_some_and(|v| v == "1"))
}

/// Since the last frame-rate line, with [`no_wait`]: refreshes that read
/// through the kernel because title memory was being remapped, and those
/// left for the next refresh because a page was not there.
pub(crate) static UNLOCKED: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Since the last frame-rate line, of texture refreshes on every thread, in
/// microseconds: waiting for the texture's own lock (another thread is
/// refreshing the same texture), asking the write watch and the guards,
/// waiting for title memory to hold still (the lock the runtime takes
/// alone while it remaps, `crate::watch::title_memory_reading`), and the
/// refreshes in all.
///
/// While the world streams in, the frame line's "textures" is seconds a
/// frame in some runs and tenths in others for the same megabytes (2,566
/// ms for 110 MB in run 93, 314 ms for 132 MB in run 91; before these
/// counters, runs 81, 83, 85 and 94 each had lines of 1.5-2.9 s), and the
/// submitting thread is not running while it lasts (run 93: 240-310 ms of
/// its own time a frame beside 1,100-1,800 ms of "textures"): it waits.
/// These say for what.
pub(crate) static REFRESH_WAITS: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// `f`'s result, its time added to [`REFRESH_WAITS`]' place `slot`.
fn waited<T>(slot: usize, f: impl FnOnce() -> T) -> T {
    let started = std::time::Instant::now();
    let out = f();
    REFRESH_WAITS[slot].fetch_add(started.elapsed().as_micros() as u64, std::sync::atomic::Ordering::Relaxed);
    out
}

thread_local! {
    /// Room to read a texture's memory into: one buffer per submitting
    /// thread. Each texture kept its own, a second copy in memory of every
    /// write-watched or partly mapped texture ever sampled, for the run.
    static READ: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Calls `f` with `size` bytes of this thread's read buffer (their
/// contents are whatever the last texture left).
fn with_read<R>(size: usize, f: impl FnOnce(&mut [u8]) -> R) -> R {
    READ.with(|read| {
        let mut read = read.borrow_mut();
        if read.len() < size {
            read.resize(size, 0);
        }
        f(&mut read[..size])
    })
}

/// Whether a texture all of whose memory is mapped is read through the
/// kernel's copy instead of in place (`VICTORY_TEXTURE_COPY=1`; off by
/// default). Round 3 of the memory work read every such texture that way
/// to be safe from pages taken away under the read; it cost 0.6 ms per MB
/// against 0.3 in place (90-105 ms a frame while the world streams in, runs
/// 72 and 73, against 20-40), and both runs with it lost the graphics
/// device, for a reason not found. The read in place is safe now for
/// another reason (`crate::watch::title_memory_reading`); this switch is
/// left to tell whether the copy was what lost the device.
fn through_copy() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TEXTURE_COPY").is_some_and(|v| v == "1"))
}

/// Calls `f` with the `size` bytes of title memory at `memory`, read
/// through the kernel into this thread's read buffer; pages that are not
/// there read as zeros. The bytes are those a read in place would see.
fn with_title<R>(memory: *const u8, size: usize, f: impl FnOnce(&[u8]) -> R) -> R {
    with_read(size, |read| {
        crate::host::copy_mapped(read.as_mut_ptr(), memory, size, false);
        f(read)
    })
}

/// Staging buffers alive (also those only a list still holds) and their
/// bytes.
static STAGED: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

impl Drop for Staging {
    fn drop(&mut self) {
        use std::sync::atomic::Ordering::Relaxed;
        STAGED[0].fetch_sub(1, Relaxed);
        STAGED[1].fetch_sub(self.bytes, Relaxed);
    }
}

/// For the memory line: staging buffers alive, their bytes, and how many
/// of them their texture still has (the others wait for a list's reset).
#[cfg(feature = "diagnostics")]
pub(crate) fn memory() -> [u64; 3] {
    use std::sync::atomic::Ordering::Relaxed;
    let kept = STAGING
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .map_or(0, |map| map.len() as u64);
    [STAGED[0].load(Relaxed), STAGED[1].load(Relaxed), kept]
}

/// Staging buffers let go as idle since the start, and their bytes.
static LET_GO: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// For the memory line: staging buffers let go as idle, and their bytes.
#[cfg(feature = "diagnostics")]
pub(crate) fn let_go() -> [u64; 2] {
    use std::sync::atomic::Ordering::Relaxed;
    [LET_GO[0].load(Relaxed), LET_GO[1].load(Relaxed)]
}

/// Lets go of the staging buffers no list recorded a use of for `IDLE_MS`
/// and `IDLE_FRAMES` frames and no list holds: a staging buffer is system memory the size of its
/// texture, kept so that an unchanged texture is not uploaded again, and
/// those of textures no longer sampled were kept for the run (2,246 of
/// them, 2.1 GB, at the end of run 24). The next list that samples such a
/// texture makes a staging buffer anew, detiles and uploads once more.
/// Called before a submission starts, by the thread that submits.
pub(crate) fn let_go_idle() {
    use std::sync::atomic::Ordering::Relaxed;
    const IDLE_FRAMES: u64 = 4;
    let mut map = STAGING.lock().unwrap_or_else(|e| e.into_inner());
    let Some(map) = map.as_mut() else {
        return;
    };
    if map.is_empty() {
        return;
    }
    let idle_ms = crate::host::ram_idle_ms(crate::host::available_physical_ram());
    // A list that recorded an upload or a check holds the staging until it
    // is reset: one only the table holds is named by no list, recorded or
    // running.
    let (mut went, mut bytes) = (0u64, 0u64);
    map.retain(|_, s| {
        let keep = Arc::strong_count(s) > 1
            || !crate::host::long_ago(s.used.load(Relaxed), idle_ms, IDLE_FRAMES);
        if !keep {
            LET_GO[0].fetch_add(1, Relaxed);
            LET_GO[1].fetch_add(s.bytes, Relaxed);
            went += 1;
            bytes += s.bytes;
        }
        keep
    });
    if went > 0 {
        crate::host::trail(|| format!("sweep: {went} staging buffers of textures let go ({} KiB), held by no list", bytes >> 10));
    }
}

/// Textures the host GPU wrote by a copy or resolve: their contents are on
/// the host, not in title memory, which stays as it was.
static HOST_WRITTEN: Mutex<Option<std::collections::HashSet<usize>>> = Mutex::new(None);

/// A host copy or resolve writes `resource`.
pub(crate) fn host_written(resource: This) {
    // Its host copy holds no upload's bytes from now on (`crate::same`;
    // noted again in submission order, [`commit_fill`]).
    crate::resource::nothing_held(resource);
    let new = {
        let mut set = HOST_WRITTEN.lock().unwrap_or_else(|e| e.into_inner());
        set.get_or_insert_with(Default::default).insert(resource as usize)
    };
    // Diagnostics (run 177): where its title memory is, for placed views
    // the title reads that memory through ([`placed_in_host_written`]).
    if new && let Some((at, desc)) = crate::resource::texture_memory(resource) {
        // SAFETY: 56 bytes in the description's layout.
        let words = unsafe { std::ptr::from_ref(&desc).cast::<[u32; 14]>().read_unaligned() };
        let bytes = crate::resource::placed_bytes(&words).unwrap_or(0);
        if !at.is_null() && bytes > 0 {
            HOST_WRITTEN_AT
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .insert(at as u64, (bytes, words[4], words[6], words[7], words[8], resource as usize));
        }
    }
}

/// The title memory of textures the host copied into, by address: bytes
/// and description words 4, 6, 7 and 8 (width, height, layers and levels,
/// format).
static HOST_WRITTEN_AT: Mutex<std::collections::BTreeMap<u64, (u64, u32, u32, u32, u32, usize)>> =
    Mutex::new(std::collections::BTreeMap::new());

/// A texture the title placed at `address` (description words `desc`) was
/// made: says so once if it lies in the memory of a texture the host
/// copied into ([`host_written`]). Its own host copy is filled from title
/// memory, which the copy never reached: the copied texels are on the
/// card in the other texture, where no shader that reads this view finds
/// them.
pub(crate) fn placed_in_host_written(address: u64, desc: &[u32; 14]) {
    let hit = {
        let map = HOST_WRITTEN_AT.lock().unwrap_or_else(|e| e.into_inner());
        map.range(..=address)
            .next_back()
            .filter(|(at, d)| address < **at + d.0)
            .map(|(at, d)| (*at, *d))
    };
    if let Some((at, (bytes, width, height, layers_levels, format, _))) = hit {
        static SAID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        if SAID.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 200 {
            tracing::warn!(
                view_address = format_args!("{address:#x}"),
                view_offset = address - at,
                view_width = desc[4],
                view_height = desc[6],
                view_layers_levels = format_args!("{:#x}", desc[7]),
                view_format = desc[8],
                copied_address = format_args!("{at:#x}"),
                copied_bytes = bytes,
                copied_width = width,
                copied_height = height,
                copied_layers_levels = format_args!("{layers_levels:#x}"),
                copied_format = format,
                "HERO LEAD: a placed texture view lies in the memory of a texture the host copied into: it is filled from title memory, which the copy never reached"
            );
        }
    }
}

/// Whether the host GPU wrote `resource` by a copy or resolve
/// ([`host_written`]): its host copy cannot be made again from title
/// memory.
/// With `VICTORY_GPU_FILLED`: whether it is GPU-filled now (`crate::filled`;
/// a texture the title wrote again since is not).
pub(crate) fn host_wrote(resource: usize) -> bool {
    if crate::filled::on() {
        return crate::filled::contains(resource);
    }
    HOST_WRITTEN
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .is_some_and(|set| set.contains(&resource))
}

/// The title released a resource.
pub(crate) fn forget(resource: usize) {
    let mut map = STAGING.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(map) = map.as_mut() {
        map.remove(&resource);
    }
    let mut set = HOST_WRITTEN.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(set) = set.as_mut() {
        set.remove(&resource);
    }
    crate::filled::forget(resource);
    // Its memory may be given to other textures now (run 177: most of the
    // "HERO LEAD" lines were views in memory a released texture had held).
    HOST_WRITTEN_AT.lock().unwrap_or_else(|e| e.into_inner()).retain(|_, d| d.5 != resource);
    let mut through = THROUGH.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(through) = through.as_mut() {
        through.remove(&resource);
    }
    #[cfg(feature = "diagnostics")]
    if let Some(uploaded) = UPLOADED.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
        uploaded.remove(&resource);
    }
}

/// Whether `resource`'s host copy takes its contents from title memory:
/// a texture the host GPU does not render to or write.
pub(crate) fn title_written(texture: &ID3D12Resource) -> bool {
    const TARGET_DEPTH_UNORDERED: i32 = 0x7;
    // SAFETY: a live resource.
    unsafe { texture.GetDesc() }.Flags.0 & TARGET_DEPTH_UNORDERED == 0
}

/// Records, once per list, the copy of `resource`'s staging buffer into
/// its host copy, and the detiling that refreshes the staging buffer at
/// submission if the memory changed. Leaves the texture in the copy
/// destination state.
/// For a trace (`crate::slot_trace`): the frame in which an upload into
/// each texture's host copy was last recorded.
#[cfg(feature = "diagnostics")]
static UPLOADED: Mutex<Option<HashMap<usize, u64>>> = Mutex::new(None);

/// The frame of the last upload recorded for `resource`, if any.
#[cfg(feature = "diagnostics")]
pub(crate) fn last_upload(resource: This) -> Option<u64> {
    UPLOADED.lock().unwrap_or_else(|e| e.into_inner()).as_ref()?.get(&(resource as usize)).copied()
}

pub(crate) fn upload(list: &HostList, resource: This, texture: &ID3D12Resource) {
    // `VICTORY_TEXTURE_SAME` (`crate::same`): the pass's upload of the bytes
    // the host copy holds is left out.
    if crate::same::on() && crate::same::from_pass() && left_out_as_held(list, resource, texture) {
        return;
    }
    if crate::filled::on() {
        upload_filled(list, resource, texture);
        return;
    }
    let host_written = HOST_WRITTEN
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .is_some_and(|set| set.contains(&(resource as usize)));
    // shortcut: a texture the host copied into keeps the host's contents
    // even if the title later writes its memory too.
    if host_written || !list.first_use(resource as usize) {
        return;
    }
    let Some(staging) = staging(resource, texture) else {
        return;
    };
    use std::sync::atomic::Ordering::Relaxed;
    staging.used.store(crate::host::moment(), Relaxed);
    // The host texture has the staging buffer's contents: only the check
    // at submission is left, and what it finds changed the next list that
    // samples the texture uploads (a frame late where every list of the
    // frame was recorded before that check).
    if staging.uploaded.load(Relaxed) && !staging.dirty.load(Relaxed) {
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::TexSkipped, 1);
        list.defer_texture(staging);
        return;
    }
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(crate::copystat::C::TexUploads, 1);
    #[cfg(feature = "diagnostics")]
    if crate::slot_trace::on() {
        UPLOADED
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get_or_insert_with(HashMap::new)
            .insert(resource as usize, crate::frame::current());
    }
    const COPY_DEST: u32 = 0x400;
    crate::list::ensure_state(list, resource, COPY_DEST);
    // The staging buffer lives as long as `staging`, which the deferred
    // refresh below holds until the list is reset.
    for (i, footprint) in staging.footprints.iter().enumerate() {
        #[cfg(feature = "diagnostics")]
        {
            let f = footprint.Footprint;
            // SAFETY: live resources.
            let (gpu, d) = unsafe { (staging.buffer.GetGPUVirtualAddress(), texture.GetDesc()) };
            let len = u64::from(f.RowPitch) * u64::from(staging.rows[i]) * u64::from(f.Depth);
            list.note_read(
                || {
                    format!(
                        "texture upload {resource:?} ({}x{}x{} f{} mips {}) sub {i} of {} from staging {gpu:#x}+{:#x}: offset {:#x} {}x{}x{} pitch {}",
                        d.Width,
                        d.Height,
                        d.DepthOrArraySize,
                        d.Format.0,
                        d.MipLevels,
                        staging.footprints.len(),
                        staging.size,
                        footprint.Offset,
                        f.Width,
                        f.Height,
                        f.Depth,
                        f.RowPitch
                    )
                },
                (gpu + footprint.Offset, len),
            );
        }
        let to = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: a borrowed pointer the location never releases.
            pResource: unsafe { std::mem::transmute_copy(texture) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                SubresourceIndex: i as u32,
            },
        };
        let from = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: as above.
            pResource: unsafe { std::mem::transmute_copy(&staging.buffer) },
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                PlacedFootprint: *footprint,
            },
        };
        // SAFETY: an open list; both locations name live resources.
        unsafe { list.list.CopyTextureRegion(&to, 0, 0, 0, &from, None) };
    }
    #[cfg(feature = "diagnostics")]
    watch_upload(list, resource, texture);
    // When the list is submitted, its copy takes what the staging buffer
    // holds by then: noted before the check below, which sets `dirty`
    // again if it detiles (the next list then uploads once more).
    {
        let staging = staging.clone();
        list.defer_host(move || {
            staging.uploaded.store(true, Relaxed);
            staging.dirty.store(false, Relaxed);
        });
    }
    note_first_fill(list, resource, texture);
    // What the host copy holds once this list has run (`crate::same`, with
    // its rule or its counts on; neither: nothing is noted and no step
    // added): every subresource from the staging buffer as just brought up
    // to date. (No use of the copy: nothing is made or noted used by this.)
    let noted = if crate::same::noting() {
        crate::resource::made_copy_of(resource, texture).map(|copy| (copy, staging.clone()))
    } else {
        None
    };
    // Once per submission however many of its lists sample the texture.
    list.defer_texture(staging);
    if let Some((copy, staging)) = noted {
        let pass = crate::same::from_pass();
        // `VICTORY_TEXTURE_SAME`: pending from here until the list's steps
        // go (`crate::same::Pending`); the step holds it.
        let pending = crate::same::on().then(|| copy.pending.recorded());
        list.defer_host(move || {
            let _until_the_reset = &pending;
            note_held(&copy, &staging, true, pass);
        });
    }
}

/// Where the upload of title texture `resource` into host texture
/// `texture` reads: the address, the bytes ([`held_bytes`]), and the
/// title's top levels the host texture lacks. `None`: no texture, or none
/// with a console layout.
fn title_read(resource: This, texture: &ID3D12Resource) -> Option<(*const u8, usize, u32)> {
    let (memory, desc) = crate::resource::texture_memory(resource)?;
    let layout = crate::resource::texture_layout(&desc)?.planes[0].layout.clone();
    // SAFETY: a live resource.
    let width = unsafe { texture.GetDesc() }.Width;
    let dropped = crate::resource::dropped_mips(&desc, width);
    Some((memory, held_bytes(&layout, dropped), dropped))
}

/// The bytes of title memory a staging buffer of a texture laid out as
/// `layout` reads for a host copy without the title's top `dropped`
/// levels: the layout's size, or with `VICTORY_TEXTURE_LEVELS`
/// (`crate::levels`) and levels dropped only what the levels the copy has
/// take (`Layout::held_bytes`): what lies past them is other textures'.
fn held_bytes(layout: &victory_formats::texture::Layout, dropped: u32) -> usize {
    (if crate::levels::on() && dropped > 0 { layout.held_bytes(dropped) } else { layout.size }) as usize
}

/// `VICTORY_TEXTURE_SAME` (`crate::same`), inside the pass over textures
/// picked by index: whether the upload of `resource` into `texture` is left
/// out, as the host copy was last filled, all of it, from the bytes title
/// memory holds now. Then nothing is recorded, no staging buffer is made,
/// and the pass is told where the memory is (`crate::same::left_out`).
/// Never for a texture that has a staging buffer (a draw reads it through
/// a table: checked at every submission), one a copy on the card wrote (on
/// this list, or on one submitted: `crate::filled`), a view placed in a
/// texture the host writes ([`alias`]), memory a DirectStorage request is
/// writing, or a host copy an upload recorded on a list not reset yet will
/// write (`crate::same::Pending`: the pass lets its staging buffer go
/// right after recording, so [`is_staged`] does not tell, and what the copy
/// holds is noted only at that list's submission).
fn left_out_as_held(list: &HostList, resource: This, texture: &ID3D12Resource) -> bool {
    use crate::same::{
        LEFT_OUT, LEFT_OUT_BYTES, LOOK_BYTES, LOOK_OTHER, LOOK_PENDING, LOOK_UNREAD, LOOK_US, LOOKS, Look, count,
    };
    let key = resource as usize;
    if is_staged(resource) || list.filled_here(key).is_some() || host_wrote(key) || crate::resource::alias_of(resource).is_some() {
        return false;
    }
    // (A copy on the card recorded on another list and not submitted yet
    // is in neither: its host copy holds nothing known from the moment it
    // was recorded, [`host_written`], which the look below finds.)
    let Some(copy) = crate::resource::made_copy_of(resource, texture) else {
        return false;
    };
    let Some((memory, bytes, dropped)) = title_read(resource, texture) else {
        return false;
    };
    if memory.is_null() || (crate::watch::title_writes_tracked() && crate::watch::being_written(memory as usize, bytes)) {
        return false;
    }
    let found = crate::same::look(copy.holds(), copy.pending.count(), bytes, dropped, || {
        // Pages that are not there read as zeros ([`with_title`]): no
        // digest of them is taken for the memory's. Uploaded as without
        // the rule (the pass then finds it not all there).
        if !committed(memory, bytes) {
            return None;
        }
        let began = std::time::Instant::now();
        let digest = with_title(memory, bytes, blake3::hash);
        count(LOOKS, 1);
        count(LOOK_BYTES, bytes as u64);
        count(LOOK_US, began.elapsed().as_micros() as u64);
        Some(digest)
    });
    // An upload recorded on another thread while the memory was hashed.
    let found = if found == Look::Same && copy.pending.count() != 0 { Look::Pending } else { found };
    match found {
        Look::Same => {
            count(LEFT_OUT, 1);
            count(LEFT_OUT_BYTES, bytes as u64);
            crate::same::left_out(memory as u64, bytes as u64);
            #[cfg(feature = "diagnostics")]
            list.note_op(|| {
                format!("texture upload {resource:?} left out: its host copy holds these {bytes} bytes (VICTORY_TEXTURE_SAME)")
            });
            true
        }
        Look::Other => {
            count(LOOK_OTHER, 1);
            false
        }
        Look::Unread => {
            count(LOOK_UNREAD, 1);
            false
        }
        Look::Pending => {
            count(LOOK_PENDING, 1);
            false
        }
        Look::Unknown => false,
    }
}

/// An upload from `staging` into `copy` goes to the submission being
/// prepared now, after the staging buffer was brought up to date for it;
/// `whole`: of every subresource of the copy. What the copy holds from
/// then on is noted and the upload counted (`crate::same::planned`);
/// `pass`: recorded by the pass over textures picked by index for a
/// texture with no staging buffer kept. Under the staging buffer's lock: a
/// later detiling of it ends what was noted ([`Last::detiled`]).
fn note_held(copy: &Arc<crate::resource::HostTexture>, staging: &Staging, whole: bool, pass: bool) {
    let mut last = staging.last.lock().unwrap_or_else(|e| e.into_inner());
    let staged = last.tiled.map(|digest| crate::same::Given { digest, bytes: staging.read, dropped: staging.dropped });
    let (held, repeat) = crate::same::planned(copy.holds(), whole, staged);
    copy.hold(held);
    last.gave = matches!(held, crate::same::Held::Bytes(_)).then(|| Arc::downgrade(copy));
    crate::same::count_planned(repeat, staging.bytes, pass);
}

/// `VICTORY_TEXTURE_STANDIN`: `list` records an upload into `texture`, the
/// host copy of `resource`: its first fill, and the print of the memory it
/// is made from, are noted when the list is submitted
/// (`crate::resource::HostTexture::note_fill`; the staging buffer is
/// brought up to date with that memory then too).
fn note_first_fill(list: &HostList, resource: This, texture: &ID3D12Resource) {
    use windows::core::Interface;
    // `VICTORY_TEXTURE_SWAP` changes a slot over to a fresh copy once its
    // first fill has run (`crate::swap::decide`).
    if !crate::standin::on() && !crate::swap::on() {
        // The number alone, and only where it is read
        // (`crate::show_after::counting`): otherwise nothing, as before.
        if crate::show_after::counting()
            && let Some(copy) = crate::resource::host_copy_now(resource).filter(|c| c.texture.as_raw() == texture.as_raw())
        {
            list.defer_host(move || copy.note_upload());
        }
        return;
    }
    if let Some(copy) = crate::resource::host_copy_now(resource).filter(|c| c.texture.as_raw() == texture.as_raw()) {
        let span = crate::resource::texture_span(resource);
        let swap = crate::swap::on();
        list.defer_host(move || {
            copy.note_fill(span);
            if swap {
                copy.note_source(span);
            }
        });
    }
}

/// Whether an upload on the filled path (`upload_filled`) of `open` of a
/// texture's `subresources` notes the print of its title memory (`rule`:
/// `VICTORY_STANDIN_COPY=1`): only when all of them come from there. A
/// copy any subresource of which a copy on the card filled holds what no
/// title memory holds: its print would say nothing of it, and a write must
/// not show it by one (nor upload it from title memory: this notes, it
/// uploads nothing). Pure, for testing.
pub(crate) fn filled_print(rule: bool, open: usize, subresources: usize) -> bool {
    rule && open > 0 && open == subresources
}

/// `VICTORY_PED_WATCH`: `list` records an upload into `texture`, the host
/// copy of `resource` (`crate::ped_watch`).
#[cfg(feature = "diagnostics")]
fn watch_upload(list: &HostList, resource: This, texture: &ID3D12Resource) {
    if !crate::ped_watch::on() {
        return;
    }
    use windows::core::Interface;
    if let Some(copy) = crate::resource::host_copy_made(resource).filter(|c| c.texture.as_raw() == texture.as_raw()) {
        list.watch_upload(resource as usize, &copy);
    }
}

/// The host subresources of host texture `texture`: its staging buffer's
/// footprints ([`new_staging`]).
pub(crate) fn subresources(texture: &ID3D12Resource) -> u32 {
    // SAFETY: a live resource.
    let d = unsafe { texture.GetDesc() };
    if d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D {
        u32::from(d.MipLevels)
    } else {
        u32::from(d.MipLevels) * u32::from(d.DepthOrArraySize)
    }
}

/// A texture's title memory as `crate::filled` looks at it: the write
/// watch's answer for it and a hash of its bytes.
/// Where the memory is is found at the first look (most uploads asked for
/// need none).
struct TitleMemory {
    resource: This,
    span: Option<(usize, usize)>,
}

impl TitleMemory {
    fn of(resource: This) -> TitleMemory {
        TitleMemory { resource, span: None }
    }

    /// Address and bytes.
    fn span(&mut self) -> (usize, usize) {
        let resource = self.resource;
        // Plane 0's bytes, as the staging buffer is detiled from (not the
        // size rounded up to the alignment: others' data may follow).
        *self.span.get_or_insert_with(|| {
            crate::resource::texture_memory(resource)
                .and_then(|(at, desc)| {
                    let size = crate::resource::texture_layout(&desc)?.planes[0].layout.size;
                    Some((at as usize, size as usize))
                })
                .unwrap_or((0, 0))
        })
    }
}

impl crate::filled::Memory for TitleMemory {
    fn ask(&mut self) -> Option<(u64, Vec<u64>)> {
        let (at, size) = self.span();
        if at == 0 || size == 0 {
            return None;
        }
        let (now, written) = crate::watch::writes(at, at + size, false)?;
        Some((now, written.into_iter().map(|(_, asked)| asked).collect()))
    }

    fn hash(&mut self) -> u128 {
        let (at, size) = self.span();
        with_title(at as *const u8, size, Blocks::hash)
    }
}

/// `VICTORY_GPU_FILLED`: an upload recorded for a list's prelude
/// ([`upload_filled`]): the texture's host copy (the list holds it), its
/// staging buffer and the subresources to copy, less those GPU-filled
/// when the list is submitted ([`plan_uploads`]).
#[derive(Clone)]
pub(crate) struct PreludeUpload {
    resource: usize,
    pub(crate) copy: Arc<crate::resource::HostTexture>,
    staging: Arc<Staging>,
    subs: crate::filled::Subs,
    /// The frame it was recorded in.
    frame: u64,
    /// Recorded by the pass over textures picked by index for a texture
    /// with no staging buffer kept (`crate::same::in_pass`): for its count.
    pass: bool,
    /// `VICTORY_TEXTURE_SAME`: pending for the host copy from its record
    /// until the list's steps go (`crate::same::Pending`); `None` unset.
    #[allow(dead_code)]
    pending: Option<Arc<crate::same::PendingUpload>>,
}

/// [`upload`] with `VICTORY_GPU_FILLED=1` (`crate::filled`). The copies
/// from the staging buffer are recorded for the list's prelude, made when
/// the list is submitted: those into subresources a copy on the GPU filled
/// by then (on a list submitted before) are left out there. Subresources
/// GPU-filled now (also by a copy recorded on this list before) are not
/// uploaded at all; a texture whose memory the title wrote again since its
/// copy is uploaded as before.
fn upload_filled(list: &HostList, resource: This, texture: &ID3D12Resource) {
    use crate::filled::{SUPPRESSED_AFTER, count};
    use std::sync::atomic::Ordering::Relaxed;
    let key = resource as usize;
    let local = list.filled_here(key);
    let all = subresources(texture);
    let (open, ended) = if local.is_none() && !crate::filled::contains(key) {
        (crate::filled::Subs::all(all), false)
    } else {
        let mut memory = TitleMemory::of(resource);
        let frame = crate::frame::current();
        let (r, left_at) =
            crate::filled::with(|t| (t.record(key, all, local.as_ref(), frame, &mut memory), t.left_at(key)));
        if r.ended {
            count(crate::filled::ENDED, 1);
        }
        // Once per list and texture.
        let left_out = all - r.open.len();
        if left_out > 0 && list.first_filled_ask(key) {
            count(SUPPRESSED_AFTER, u64::from(left_out));
            if let Some(at) = left_at {
                count(crate::filled::ASKED_LEFT, 1);
                #[cfg(feature = "diagnostics")]
                crate::capture::op(std::ptr::from_ref(list) as usize, || {
                    format!(
                        "texture upload {resource:?} asked for and not recorded: {left_out} of {all} subresources GPU-filled, \
                         its upload from title memory LEFT OUT at submission in frame {at}, no upload or copy run since \
                         (VICTORY_GPU_FILLED)"
                    )
                });
                let _ = at;
            }
        }
        (r.open, r.ended)
    };
    if open.is_empty() || !list.first_use(key) {
        return;
    }
    let Some(staging) = staging(resource, texture) else {
        return;
    };
    staging.used.store(crate::host::moment(), Relaxed);
    // Its host copy holds what the copy wrote, not the staging buffer's
    // bytes: uploaded again (detiled anew if the memory changed).
    if ended {
        staging.dirty.store(true, Relaxed);
    }
    if staging.uploaded.load(Relaxed) && !staging.dirty.load(Relaxed) {
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::TexSkipped, 1);
        list.defer_texture(staging);
        return;
    }
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(crate::copystat::C::TexUploads, 1);
    #[cfg(feature = "diagnostics")]
    if crate::slot_trace::on() {
        UPLOADED
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get_or_insert_with(HashMap::new)
            .insert(key, crate::frame::current());
    }
    let copy = crate::resource::host_copy(resource).filter(|c| {
        use windows::core::Interface;
        c.texture.as_raw() == texture.as_raw()
    });
    match copy {
        Some(copy) => {
            #[cfg(feature = "diagnostics")]
            list.note_op(|| {
                format!(
                    "texture upload {resource:?} subs {} of {} recorded for the list's prelude (VICTORY_GPU_FILLED)",
                    open.len(),
                    staging.footprints.len()
                )
            });
            #[cfg(feature = "diagnostics")]
            list.watch_upload(key, &copy);
            // Its first fill; with `VICTORY_STANDIN_COPY=1`, also the print
            // of the memory it is made from when every subresource comes
            // from there ([`filled_print`]), so that a title write of a
            // view of it can show it at once (`crate::resource::copy_shows`).
            // Without one no write ever did: every upload took this path.
            if crate::standin::on() || crate::swap::on() {
                let copy = copy.clone();
                let span = filled_print(crate::standin::copy_rule(), open.len() as usize, staging.footprints.len())
                    .then(|| crate::resource::texture_span(resource))
                    .flatten();
                // `VICTORY_TEXTURE_SWAP`: the print of what it is made from,
                // by the same rule, for that rule alone
                // (`crate::resource::pictures`).
                let source = (crate::swap::on() && filled_print(true, open.len() as usize, staging.footprints.len()))
                    .then(|| crate::resource::texture_span(resource))
                    .flatten();
                let swap = crate::swap::on();
                list.defer_host(move || {
                    copy.note_fill(span);
                    if swap {
                        copy.note_source(source);
                    }
                });
            } else if crate::show_after::counting() {
                // The number alone, where it is read (`crate::show_after`).
                let copy = copy.clone();
                list.defer_host(move || copy.note_upload());
            }
            let pending = crate::same::on().then(|| Arc::new(copy.pending.recorded()));
            list.prelude_upload(PreludeUpload {
                resource: key,
                copy,
                staging: staging.clone(),
                subs: open,
                frame: listing_frame(),
                pass: crate::same::from_pass(),
                pending,
            });
        }
        // Not the texture's host copy now (not expected): here, as before.
        None => {
            const COPY_DEST: u32 = 0x400;
            crate::list::ensure_state(list, resource, COPY_DEST);
            for sub in open.iter() {
                record_sub(&list.list, texture, &staging, sub);
            }
            // Not noted for `VICTORY_PED_WATCH`: it fills no host copy the
            // title's texture has now (a slot that still shows this one is
            // counted as showing another resource).
        }
    }
    {
        let staging = staging.clone();
        list.defer_host(move || {
            staging.uploaded.store(true, Relaxed);
            staging.dirty.store(false, Relaxed);
        });
    }
    list.defer_texture(staging);
}

/// Records on `list` the copy of subresource `sub` of `staging` into
/// `texture` (in the copy destination state).
fn record_sub(list: &ID3D12GraphicsCommandList, texture: &ID3D12Resource, staging: &Staging, sub: u32) {
    let Some(footprint) = staging.footprints.get(sub as usize) else {
        return;
    };
    let to = D3D12_TEXTURE_COPY_LOCATION {
        // SAFETY: a borrowed pointer the location never releases.
        pResource: unsafe { std::mem::transmute_copy(texture) },
        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: sub },
    };
    let from = D3D12_TEXTURE_COPY_LOCATION {
        // SAFETY: as above.
        pResource: unsafe { std::mem::transmute_copy(&staging.buffer) },
        Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: *footprint },
    };
    // SAFETY: an open list; both locations name live resources.
    unsafe { list.CopyTextureRegion(&to, 0, 0, 0, &from, None) };
}

/// `VICTORY_GPU_FILLED`: of a list's prelude uploads, at its submission,
/// those with subresources left to copy, and which: the others were
/// GPU-filled by copies on lists submitted before (counted).
/// `list`: the list whose prelude it is (named in the frame listing).
/// With `VICTORY_GPU_FILLED=2` nothing is left out (counted).
pub(crate) fn plan_uploads(uploads: &[PreludeUpload], list: usize) -> Vec<(PreludeUpload, crate::filled::Subs)> {
    if uploads.is_empty() {
        return Vec::new();
    }
    let late = crate::filled::keep_late();
    let frame = listing_frame();
    let mut told = Vec::new();
    let planned: Vec<(PreludeUpload, crate::filled::Subs)> = crate::filled::with(|t| {
        uploads
            .iter()
            .filter_map(|u| {
                let mut run = t.plan(u.resource, &u.subs);
                let left_out = u.subs.len() - run.len();
                if left_out > 0 && late {
                    crate::filled::count(crate::filled::NOT_LEFT_OUT, u64::from(left_out));
                    run = u.subs.clone();
                } else if left_out > 0 {
                    crate::filled::count(crate::filled::SUPPRESSED_BEFORE, u64::from(left_out));
                    t.left_out(u.resource, frame);
                    told.push((u.clone(), left_out));
                }
                (!run.is_empty()).then(|| (u.clone(), run))
            })
            .collect()
    });
    for (u, left_out) in told {
        tell_left_out(list, &u, left_out, frame);
    }
    // What each host copy holds once this prelude has run (`crate::same`,
    // with its rule or its counts on): the staging buffers are up to date
    // by now (the list's submission-time steps ran before its prelude is
    // made).
    if crate::same::noting() {
        for (u, run) in &planned {
            note_held(&u.copy, &u.staging, run.len() as usize == u.staging.footprints.len(), u.pass);
        }
    }
    planned
}

/// The frame a frame listing files what happens now under
/// (`crate::capture::op`); without diagnostics, the frames begun.
fn listing_frame() -> u64 {
    #[cfg(feature = "diagnostics")]
    return crate::queue::presented() + 1;
    #[cfg(not(feature = "diagnostics"))]
    crate::frame::current()
}

/// `VICTORY_GPU_FILLED`: names an upload left out at submission (as GPU-
/// filled by a copy on a list submitted before it): in the frame listing
/// of a captured frame (on the list whose prelude it was), and in the log
/// the first 64 times. Its texture is GPU-filled until the title's CPU
/// writes it again or releases it, and no upload from title memory runs
/// into those subresources meanwhile (`asked_after_left_out` counts the
/// asks).
fn tell_left_out(list: usize, u: &PreludeUpload, left_out: u32, frame: u64) {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    static TOLD: AtomicU64 = AtomicU64::new(0);
    #[cfg(feature = "diagnostics")]
    let captured = crate::capture::listed(crate::queue::presented() + 1);
    #[cfg(not(feature = "diagnostics"))]
    let captured = false;
    let first = TOLD.load(Relaxed) < 64;
    if !captured && !first {
        return;
    }
    // SAFETY: a live resource (the upload holds the copy).
    let d = unsafe { u.copy.texture.GetDesc() };
    let text = format!(
        "texture upload {:#x} ({}x{} f{} mips {}) LEFT OUT at submission: {left_out} of {} subresources GPU-filled by a copy \
         submitted before; recorded in frame {}, submitted in frame {frame} (VICTORY_GPU_FILLED)",
        u.resource,
        d.Width,
        d.Height,
        d.Format.0,
        d.MipLevels,
        u.subs.len(),
        u.frame
    );
    #[cfg(feature = "diagnostics")]
    if captured {
        crate::capture::op(list, || text.clone());
    }
    let _ = list;
    if first && TOLD.fetch_add(1, Relaxed) < 64 {
        tracing::info!("{text}");
    }
}

/// `VICTORY_UPLOADS_AHEAD=1` (only with `VICTORY_GPU_FILLED=1`, whose
/// uploads are recorded for the lists' preludes): every prelude upload of
/// a submission runs in one prelude ahead of the submission's first list,
/// not just before its own list.
///
/// The index-picked pass writes a slot's host view when it makes the copy,
/// at CPU time, and the upload that fills the copy is recorded for the
/// prelude of the list the pass ran on. The lists of the same submission
/// recorded before that list run first and read the slot already: a copy
/// nothing was uploaded into. Of the 52 submissions that carry such
/// uploads recorded in the same frame listing (gf3, gf4, gf5, gb0, gb1 of
/// 2026-11-27), the 45 with more than one list all run 1 to 25 lists ahead
/// of the pass's list: 4 of 7 in 17 of them (gf5 494 op 2129 with 1980
/// uploads, gb1 528 op 9980 with 3660), 5 to 25 in most 25- to 36-list
/// ones (gf5 498 op 3195: 20 of 25); only the 7 single-list ones have the
/// uploads first.
///
/// Planned against what lists submitted before filled (`crate::filled`):
/// a copy into the texture on a list of the same submission runs after the
/// upload and goes over it. Uploads of one host copy on several lists run
/// once, with the last one's staging buffer (all are detiled by the time
/// the card runs the submission). Adds no wait: the uploads read staging
/// buffers the CPU fills before the submission goes to the card.
///
/// shortcut: lists given to a queue part by part (`crate::list::cut`) run
/// in several submissions; uploads move ahead within the part they are in.
pub(crate) fn uploads_ahead() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let asked = std::env::var_os("VICTORY_UPLOADS_AHEAD").is_some_and(|v| v == "1");
        let on = asked && crate::filled::on();
        if on {
            tracing::info!(
                "uploads from title memory run ahead of the first list of their submission, not just before their own \
                 (VICTORY_UPLOADS_AHEAD=1)"
            );
        } else if asked {
            tracing::warn!("VICTORY_UPLOADS_AHEAD=1 needs VICTORY_GPU_FILLED=1 (prelude uploads): left off");
        }
        on
    })
}

/// Counts for [`ahead_line`], taken at each line: submissions with uploads
/// run ahead, host copies uploaded so, their subresources and bytes, the
/// lists that ran before those uploads until now (summed over the copies),
/// uploads merged with another of the same copy, subresources left out as
/// GPU-filled.
pub(crate) static AHEAD: [std::sync::atomic::AtomicU64; 7] = [const { std::sync::atomic::AtomicU64::new(0) }; 7];

/// Of a submission's prelude uploads, as (place of the list, upload) in
/// submission order, what runs ahead of its first list
/// (`crate::filled::ahead`): an upload and its subresources per host copy.
/// `lists`: the lists of the submission by place (named in the frame
/// listing). With `VICTORY_GPU_FILLED=2` nothing is left out (counted).
pub(crate) fn plan_ahead(
    uploads: &[(usize, PreludeUpload)],
    lists: &[usize],
) -> Vec<(PreludeUpload, crate::filled::Subs)> {
    use std::sync::atomic::Ordering::Relaxed;
    let keys: Vec<(usize, usize, usize, &crate::filled::Subs)> = uploads
        .iter()
        .map(|(place, u)| (Arc::as_ptr(&u.copy) as usize, u.resource, *place, &u.subs))
        .collect();
    let late = crate::filled::keep_late();
    let frame = listing_frame();
    let planned = crate::filled::with(|t| {
        let none = crate::filled::Table::default();
        let planned = crate::filled::ahead(if late { &none } else { t }, &keys);
        if late {
            // What would have been left out.
            let n: u32 = crate::filled::ahead(t, &keys).iter().map(|a| a.left_out).sum();
            crate::filled::count(crate::filled::NOT_LEFT_OUT, u64::from(n));
        }
        for a in planned.iter().filter(|a| a.left_out > 0) {
            t.left_out(uploads[a.last].1.resource, frame);
        }
        planned
    });
    let mut out = Vec::with_capacity(planned.len());
    let (mut subs, mut bytes, mut lists_ahead, mut left_out) = (0u64, 0u64, 0u64, 0u64);
    for a in planned {
        left_out += u64::from(a.left_out);
        if a.left_out > 0 {
            crate::filled::count(crate::filled::SUPPRESSED_BEFORE, u64::from(a.left_out));
            tell_left_out(lists.get(a.first).copied().unwrap_or(0), &uploads[a.last].1, a.left_out, frame);
        }
        if a.run.is_empty() {
            continue;
        }
        let upload = uploads[a.last].1.clone();
        // Planned before its staging buffer is brought up to date: what
        // the copy holds is not noted (`crate::same`; nothing is left out
        // with this switch).
        if crate::same::noting() {
            upload.copy.hold(crate::same::Held::Nothing);
        }
        subs += u64::from(a.run.len());
        bytes += a.run.iter().map(|sub| upload.staging.sub_bytes(sub)).sum::<u64>();
        lists_ahead += a.first as u64;
        out.push((upload, a.run));
    }
    if !out.is_empty() {
        let n = [1, out.len() as u64, subs, bytes, lists_ahead, (uploads.len() - keys_distinct(&keys)) as u64, left_out];
        for (c, n) in AHEAD.iter().zip(n) {
            c.fetch_add(n, Relaxed);
        }
    }
    out
}

/// Host copies among `keys` (copy, ..): uploads of one are merged.
fn keys_distinct(keys: &[(usize, usize, usize, &crate::filled::Subs)]) -> usize {
    let mut copies: Vec<usize> = keys.iter().map(|k| k.0).collect();
    copies.sort_unstable();
    copies.dedup();
    copies.len()
}

/// The line every five seconds, with `VICTORY_UPLOADS_AHEAD=1`.
pub(crate) fn ahead_line() -> Option<String> {
    use std::sync::atomic::Ordering::Relaxed;
    if !uploads_ahead() {
        return None;
    }
    let [submissions, copies, subs, bytes, lists, merged, left_out] = [0, 1, 2, 3, 4, 5, 6].map(|i| AHEAD[i].swap(0, Relaxed));
    Some(format!(
        "uploads ahead (VICTORY_UPLOADS_AHEAD=1) per 5 s: {submissions} submissions, {copies} host copies uploaded ahead of \
         their submission's first list ({subs} subresources, {:.1} MB), moved_ahead_of_lists {lists} (lists that ran before \
         those uploads, summed over the copies), merged {merged} uploads of a copy on two lists, left_out_gpu_filled {left_out} \
         subresources, waits_added 0",
        bytes as f64 / 1048576.0
    ))
}

/// Records a planned prelude upload ([`plan_uploads`]) on `list`, a
/// prelude, with its texture in the copy destination state.
pub(crate) fn record_upload(list: &ID3D12GraphicsCommandList, upload: &PreludeUpload, subs: &crate::filled::Subs) {
    for sub in subs.iter() {
        record_sub(list, &upload.copy.texture, &upload.staging, sub);
    }
}

/// `VICTORY_GPU_FILLED`: a list that copies into subresources `subs` of
/// `resource`, a texture the title fills, is submitted: they are
/// GPU-filled from now on (`crate::filled`). Not if the title released the
/// texture meanwhile (its address may be another's soon).
pub(crate) fn commit_fill(resource: usize, subs: &crate::filled::Subs) {
    crate::resource::while_live(resource, || {
        // The copy runs after every upload submitted before it: the host
        // copy holds no upload's bytes from here on (`crate::same`).
        crate::resource::nothing_held(resource as This);
        let mut memory = TitleMemory::of(resource as This);
        let made = crate::filled::with(|t| t.commit(resource, subs, &mut memory));
        crate::filled::count(crate::filled::COMMITS, 1);
        if made {
            crate::filled::count(crate::filled::MADE, 1);
            // Its slots showing a stand-in show the host copy instead.
            crate::standin::gpu_filled(resource);
        }
    });
}

/// [`host_written`], for a host copy a replay restored from its snapshot
/// (`crate::replay`): with `VICTORY_GPU_FILLED` GPU-filled at once, all of
/// it.
#[cfg(feature = "diagnostics")]
pub(crate) fn host_written_now(resource: This) {
    host_written(resource);
    if crate::filled::on()
        && let Some(texture) = crate::resource::host_made(resource)
        && title_written(texture)
    {
        commit_fill(resource as usize, &crate::filled::Subs::all(subresources(texture)));
    }
}

impl Staging {
    /// The bytes subresource `sub` takes in the staging buffer.
    pub(crate) fn sub_bytes(&self, sub: u32) -> u64 {
        let (Some(f), Some(&rows)) = (self.footprints.get(sub as usize), self.rows.get(sub as usize)) else {
            return 0;
        };
        u64::from(f.Footprint.RowPitch) * u64::from(rows) * u64::from(f.Footprint.Depth)
    }

    /// The title memory the texture is read from: address and bytes.
    pub(crate) fn memory(&self) -> (usize, usize) {
        (self.memory as usize, self.read)
    }

    /// Detiles the texture memory into the staging buffer if it changed
    /// since the last time (and is mapped at all).
    pub(crate) fn refresh(&self) {
        use std::sync::atomic::Ordering::Relaxed;
        let started = std::time::Instant::now();
        let read = self.refresh_now();
        let preparing = &crate::host::PREPARING;
        preparing[2].fetch_add(started.elapsed().as_micros() as u64, Relaxed);
        preparing[3].fetch_add(read as u64, Relaxed);
        if read > 0 && self.read < self.layout.size as usize {
            crate::levels::HELD_READS[0].fetch_add(1, Relaxed);
            crate::levels::HELD_READS[1].fetch_add(self.layout.size - self.read as u64, Relaxed);
        }
        #[cfg(feature = "diagnostics")]
        if crate::stale_probe::textures_active() && crate::stale_probe::texture_first(self as *const Staging as usize) {
            self.stale_probe();
        }
    }

    /// The stale copy probe (`crate::stale_probe`): after a refresh, title
    /// memory detiled compared with the staging buffer. Title memory is
    /// read first and hashed: as last detiled, nothing more is read. Else
    /// each subresource is detiled over a copy of what the staging buffer
    /// holds (its padding stays as it is) and compared; with the probe's
    /// fix a texture that differs is detiled again.
    #[cfg(feature = "diagnostics")]
    fn stale_probe(&self) {
        use crate::stale_probe as probe;
        let (start, size) = self.memory();
        let mut tiled = vec![0u8; size];
        let Some(unreadable) = probe::read_quiet(start, &mut tiled) else {
            probe::texture_skipped();
            return;
        };
        let title = probe::hash(&tiled);
        let copy = *self.probe_tiled.lock().unwrap_or_else(|e| e.into_inner());
        let mut found = probe::Found::default();
        if copy != Some(title) {
            let mut linear = Vec::new();
            for (i, (footprint, &rows)) in self.footprints.iter().zip(&self.rows).enumerate() {
                let (mip, slice) = (i as u32 % self.mips + self.dropped, i as u32 / self.mips);
                let f = footprint.Footprint;
                let pitch = f.RowPitch as usize;
                let offset = footprint.Offset as usize;
                let len = subresource_len(footprint.Offset, pitch, rows, f.Depth, self.bytes);
                // SAFETY: the subresource's part of the mapped staging
                // buffer, as in `detile`.
                let staged = unsafe { std::slice::from_raw_parts(self.data.add(offset).cast_const(), len) };
                linear.clear();
                linear.extend_from_slice(staged);
                if self.layout.detile(&tiled, mip, slice, &mut linear, pitch, pitch * rows as usize).is_ok() {
                    found.add_counts(&probe::differences(offset, &linear, staged));
                }
            }
        }
        let look = probe::TextureLook { start, size, unreadable, title, copy, found };
        if probe::texture(look) {
            // Detiled outside a refresh: from bytes the refresh did not hash
            // (told only where what copies hold is noted, `crate::same`).
            if crate::same::noting() {
                self.last.lock().unwrap_or_else(|e| e.into_inner()).detiled(None);
            }
            let _ = self.detile(&tiled);
        }
    }

    /// Returns the bytes of title memory read.
    fn refresh_now(&self) -> usize {
        let whole = std::time::Instant::now();
        let read = self.refresh_timed();
        REFRESH_WAITS[3].fetch_add(whole.elapsed().as_micros() as u64, std::sync::atomic::Ordering::Relaxed);
        read
    }

    fn refresh_timed(&self) -> usize {
        let size = self.read;
        let start = self.memory as usize;
        let mut last = waited(0, || self.last.lock().unwrap_or_else(|e| e.into_inner()));
        let last = &mut *last;
        if let Some((now, written)) = waited(1, || crate::watch::writes(start, start + size, false)) {
            if last.asked != 0 && written.iter().all(|&(_, w)| w <= last.asked) {
                // Unchanged since the staging buffer took it: a capture
                // records it once (`crate::replay`).
                #[cfg(feature = "diagnostics")]
                crate::replay::seen(start as u64, size);
                return 0;
            }
            let since = last.asked;
            last.asked = now;
            // The blocks written since the last refresh: are the texture's
            // bytes in them what was detiled (`block_hashes`)? From the
            // second detiling on (one detiled once and never written again
            // is never hashed).
            let plan = if block_hashes() && since != 0 {
                last.blocks.plan(start, size)
            } else {
                last.blocks.forget();
                Plan::Detile
            };
            let written: Vec<usize> = if plan == Plan::Compare {
                written.iter().filter(|&&(_, w)| w > since).map(|&(block, _)| block).collect()
            } else {
                Vec::new()
            };
            if plan == Plan::Compare {
                let memory = self.memory as usize;
                let (same, hashed) = last.blocks.unchanged(start, size, &written, |from, len| {
                    with_read(len, |read| {
                        crate::host::copy_mapped(read.as_mut_ptr(), (memory + from) as *const u8, len, false);
                        Blocks::hash(read)
                    })
                });
                if same {
                    use std::sync::atomic::Ordering::Relaxed;
                    last.blocks.found(true, start, &[], &[]);
                    if SAME_BLOCKS[0].fetch_add(1, Relaxed) == 0 {
                        tracing::info!(
                            "a write-watched texture's written blocks hold the bytes it was detiled from: it is left as it is (VICTORY_TEXTURE_BLOCKS=0: detiled and uploaded again)"
                        );
                    }
                    SAME_BLOCKS[1].fetch_add(hashed as u64, Relaxed);
                    #[cfg(feature = "diagnostics")]
                    {
                        crate::copystat::add(crate::copystat::C::TexSame, size as u64);
                        crate::copystat::add(crate::copystat::C::TexSameHashed, hashed as u64);
                        crate::replay::seen(start as u64, size);
                    }
                    return hashed;
                }
            }
            // Read through the copy, which stands unmapped pages: memory of
            // big pools is too slow to ask page by page.
            with_read(size, |read| {
                crate::host::copy_mapped(read.as_mut_ptr(), self.memory, size, false);
                let whole = self.detile(read);
                // `VICTORY_TEXTURE_SAME` (`crate::same`): what the staging
                // buffer holds now, for the host copy it is uploaded into
                // (not hashed whole here without the switch).
                last.detiled((whole && crate::same::on()).then(|| blake3::hash(read)));
                // The hashes are of the bytes just detiled.
                match plan {
                    Plan::Compare => last.blocks.found(false, start, read, &written),
                    Plan::Take => last.blocks.take(start, read),
                    _ => {}
                }
            });
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::TexWatched, size as u64);
            return size;
        }
        // Not write-watched memory (or no more): what was known of its
        // blocks is not of what the paths below detile.
        last.blocks.forget();
        // View memory has no write-watch, and a texture there was hashed
        // whole at every check: 229 MB and 51 ms a frame in a gameplay view
        // where two textures change (run 58). It is guarded now, as buffers
        // in view memory are: a write of the title's to it faults once and
        // is noted, a mapping is announced by the runtime. While neither
        // happened the texture is as it was. What the guard cannot see (a
        // write to the same pages through another view) is still found by
        // the hash, which is taken every eighth frame only, by the
        // texture's address, so the textures take turns.
        // `VICTORY_TEXTURE_GUARD=0` hashes at every check, as before.
        static GUARD: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        // Hashed in its turn although the guard saw no write: a change the
        // hash finds then is one the guard is blind to, shown up to eight
        // frames late (counted, `crate::same::guard_turn`).
        let mut blind = false;
        if *GUARD.get_or_init(|| std::env::var_os("VICTORY_TEXTURE_GUARD").is_none_or(|v| v != "0"))
            && let Some((now, written)) = waited(1, || crate::watch::writes(start, start + size, true))
        {
            const HASH_EVERY: u64 = 8;
            let unwritten = last.asked != 0 && written.iter().all(|&(_, w)| w <= last.asked);
            last.asked = now;
            let turn = crate::frame::current().wrapping_add((start >> 16) as u64).is_multiple_of(HASH_EVERY);
            if unwritten && !turn {
                #[cfg(feature = "diagnostics")]
                crate::replay::seen(start as u64, size);
                return 0;
            }
            blind = unwritten;
        }
        // From here on the texture's memory may be read in place. Held until
        // that read is done: the runtime changes what title memory shows
        // only with this taken alone, so what `committed` finds mapped
        // stays mapped (see `crate::watch::title_memory_reading`; without
        // it a page went between the asking and the read in runs 71 and
        // 74).
        let _mapped = if no_wait() {
            // Not waited for: while the runtime remaps title memory the
            // texture is read through the kernel instead, whole or not at
            // all (`no_wait`).
            let Some(mapped) = crate::watch::title_memory_reading_now() else {
                return self.refresh_unlocked(last, size, blind);
            };
            mapped
        } else {
            waited(2, crate::watch::title_memory_reading)
        };
        if !committed(self.memory, size) {
            // Partly mapped: a streamed texture with only some mips' pages
            // there, the usual state while it streams in. Read through the
            // copy, which stands unmapped pages (zeros), and upload what
            // is there; nothing at all mapped changes nothing.
            // shortcut: read again at most every 30 frames (reading around
            // unmapped pages is slow, and nothing tells us when pages
            // arrive): a mip that streams in shows up to 30 frames late.
            let frame = crate::frame::current();
            if last.partial.is_some_and(|at| frame < at + 30) {
                #[cfg(feature = "diagnostics")]
                crate::replay::seen(start as u64, size);
                return 0;
            }
            last.partial = Some(frame);
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::TexHashed, size as u64);
            let changed = with_read(size, |read| {
                crate::host::copy_mapped(read.as_mut_ptr(), self.memory, size, false);
                let hash = blake3::hash(read);
                if blind {
                    crate::same::guard_turn(last.hash != Some(hash));
                }
                if last.hash == Some(hash) {
                    return false;
                }
                last.hash = Some(hash);
                if read.iter().all(|&b| b == 0) {
                    return false;
                }
                let whole = self.detile(read);
                last.detiled(whole.then_some(hash));
                true
            });
            #[cfg(feature = "diagnostics")]
            if changed {
                crate::copystat::add(crate::copystat::C::TexChanged, size as u64);
            }
            let _ = changed;
            return size;
        }
        if through_copy() {
            return with_title(self.memory, size, |tiled| {
                let hash = blake3::hash(tiled);
                #[cfg(feature = "diagnostics")]
                crate::copystat::add(crate::copystat::C::TexHashed, size as u64);
                if blind {
                    crate::same::guard_turn(last.hash != Some(hash));
                }
                if last.hash == Some(hash) {
                    return size;
                }
                last.hash = Some(hash);
                let whole = self.detile(tiled);
                last.detiled(whole.then_some(hash));
                #[cfg(feature = "diagnostics")]
                crate::copystat::add(crate::copystat::C::TexChanged, size as u64);
                size
            });
        }
        #[cfg(feature = "diagnostics")]
        crate::replay::read(start as u64, size);
        // SAFETY: committed memory of the texture's layout size, and it
        // stays committed while `_mapped` is held.
        let tiled = unsafe { std::slice::from_raw_parts(self.memory, size) };
        let hash = blake3::hash(tiled);
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::TexHashed, size as u64);
        if blind {
            crate::same::guard_turn(last.hash != Some(hash));
        }
        if last.hash == Some(hash) {
            return size;
        }
        last.hash = Some(hash);
        let whole = self.detile(tiled);
        last.detiled(whole.then_some(hash));
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::TexChanged, size as u64);
        size
    }

    /// A refresh while the runtime is remapping title memory ([`no_wait`]):
    /// the texture is read through the kernel, which fails if a page of it
    /// is not there at this moment. Then nothing is taken and the texture
    /// is looked at again at its next refresh (what was learnt about writes
    /// to it is forgotten, so that it is not passed over as unwritten).
    /// Returns the bytes read. `blind`: the guard saw no write (counted,
    /// `crate::same::guard_turn`).
    fn refresh_unlocked(&self, last: &mut Last, size: usize, blind: bool) -> usize {
        use std::sync::atomic::Ordering::Relaxed;
        let read = with_read(size, |read| {
            if !crate::host::read_into(self.memory, read) {
                return false;
            }
            let hash = blake3::hash(read);
            if blind {
                crate::same::guard_turn(last.hash != Some(hash));
            }
            if last.hash != Some(hash) {
                last.hash = Some(hash);
                let whole = self.detile(read);
                last.detiled(whole.then_some(hash));
            }
            true
        });
        if read {
            UNLOCKED[0].fetch_add(1, Relaxed);
            size
        } else {
            UNLOCKED[1].fetch_add(1, Relaxed);
            last.asked = 0;
            0
        }
    }

    /// Detiles `tiled` (the texture's memory) into the staging buffer.
    /// Whether every subresource was detiled.
    fn detile(&self, tiled: &[u8]) -> bool {
        self.dirty.store(true, std::sync::atomic::Ordering::Relaxed);
        #[cfg(feature = "diagnostics")]
        if crate::stale_probe::textures_on() {
            *self.probe_tiled.lock().unwrap_or_else(|e| e.into_inner()) = Some(crate::stale_probe::hash(tiled));
        }
        #[cfg(feature = "diagnostics")]
        if tiled.iter().all(|&b| b == 0) {
            tracing::debug!(
                memory = ?self.memory,
                desc = ?self.layout.desc,
                "a sampled texture's memory is all zero (not streamed yet, or a failed BCPack read)"
            );
        }
        for (i, (footprint, &rows)) in self.footprints.iter().zip(&self.rows).enumerate() {
            let (mip, slice) = (i as u32 % self.mips + self.dropped, i as u32 / self.mips);
            let f = footprint.Footprint;
            let pitch = f.RowPitch as usize;
            let len = subresource_len(footprint.Offset, pitch, rows, f.Depth, self.bytes);
            // SAFETY: the subresource's part of the mapped staging buffer:
            // `subresource_len` keeps it inside `self.bytes` from its offset.
            let linear = unsafe {
                std::slice::from_raw_parts_mut(self.data.add(footprint.Offset as usize), len)
            };
            if let Err(e) =
                self.layout
                    .detile(tiled, mip, slice, linear, pitch, pitch * rows as usize)
            {
                tracing::warn!(?e, mip, slice, "texture not detiled");
                return false;
            }
        }
        true
    }
}

/// Lets go of a title texture's staging buffer (lists that recorded an
/// upload from it hold it until they have run); the next upload makes one
/// anew.
pub(crate) fn unstage(resource: This) {
    let mut map = STAGING.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(map) = map.as_mut() {
        map.remove(&(resource as usize));
    }
}

/// Where a staged title texture's memory is: address and bytes.
pub(crate) fn staged_memory(resource: This) -> Option<(u64, u64)> {
    let map = STAGING.lock().unwrap_or_else(|e| e.into_inner());
    let (at, len) = map.as_ref()?.get(&(resource as usize))?.memory();
    Some((at as u64, len as u64))
}

/// A fingerprint of the title memory `[at, at + len)`, never 0: of all of
/// it up to 48 KiB, else of 16 KiB at its start, its middle and its end
/// (a texture streams in whole mips; the small ones lie first). Read
/// through the kernel, so pages not there count as zeros.
pub(crate) fn fingerprint(at: u64, len: u64) -> u64 {
    print_of(at, len, false).0
}

/// [`fingerprint`], and whether every byte it read is zero: a source that
/// is still blank where the fingerprint looks (`crate::relook`). The same
/// read; the print is the one [`fingerprint`] gives.
pub(crate) fn fingerprint_and_zeros(at: u64, len: u64) -> (u64, bool) {
    print_of(at, len, true)
}

/// The bytes the fingerprint of `[at, at + len)` reads ([`fingerprint`]).
pub(crate) fn fingerprint_bytes(len: u64) -> u64 {
    len.min(FINGERPRINT_WINDOW as u64 * 3)
}

const FINGERPRINT_WINDOW: usize = 16 << 10;

fn print_of(at: u64, len: u64, test_zeros: bool) -> (u64, bool) {
    const WINDOW: usize = FINGERPRINT_WINDOW;
    thread_local! {
        static READ: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
    }
    let len = len as usize;
    let mut hasher = blake3::Hasher::new();
    let mut zeros = test_zeros;
    READ.with(|read| {
        let mut read = read.borrow_mut();
        read.resize(3 * WINDOW, 0);
        let mut take = |from: usize, bytes: usize| {
            read[..bytes].fill(0);
            crate::host::copy_mapped(read.as_mut_ptr(), (at as usize + from) as *const u8, bytes, false);
            hasher.update(&read[..bytes]);
            zeros = zeros && only_zeros(&read[..bytes]);
        };
        if len <= 3 * WINDOW {
            take(0, len);
        } else {
            take(0, WINDOW);
            take((len / 2) & !0xfff, WINDOW);
            take(len - WINDOW, WINDOW);
        }
    });
    let hash = hasher.finalize();
    let mut first = [0u8; 8];
    first.copy_from_slice(&hash.as_bytes()[..8]);
    (u64::from_le_bytes(first) | 1, zeros)
}

/// Whether every byte of `bytes` is zero (by runs of 256 bytes, which the
/// compiler folds wide; it stops at the first run that is not).
pub(crate) fn only_zeros(bytes: &[u8]) -> bool {
    bytes.chunks(256).all(|run| run.iter().fold(0u8, |a, &b| a | b) == 0)
}

/// Whether a title texture has a staging buffer: a list recorded its
/// upload, and the lists that sample it check it at submission.
/// For the frame listing: whether a list has uploaded `resource`'s staging
/// buffer, and whether it was detiled since. None: it has none.
#[cfg(feature = "diagnostics")]
pub(crate) fn staged_state(resource: This) -> Option<(bool, bool)> {
    use std::sync::atomic::Ordering::Relaxed;
    let map = STAGING.lock().unwrap_or_else(|e| e.into_inner());
    let staging = map.as_ref()?.get(&(resource as usize))?;
    Some((staging.uploaded.load(Relaxed), staging.dirty.load(Relaxed)))
}

pub(crate) fn is_staged(resource: This) -> bool {
    let map = STAGING.lock().unwrap_or_else(|e| e.into_inner());
    map.as_ref().is_some_and(|map| map.contains_key(&(resource as usize)))
}

/// The bytes of a title texture's memory, and whether all of it is mapped,
/// if the texture has been staged for upload.
pub(crate) fn staged(resource: This) -> Option<(u64, bool)> {
    let s = {
        let map = STAGING.lock().unwrap_or_else(|e| e.into_inner());
        map.as_ref()?.get(&(resource as usize))?.clone()
    };
    let size = s.read;
    Some((size as u64, committed(s.memory, size)))
}

/// Whether `[at, at + len)` is committed memory (streamed textures may be
/// unmapped until their pages arrive).
#[cfg(not(windows))]
pub(crate) fn committed(at: *const u8, len: usize) -> bool {
    crate::host::readable(at, len)
}

#[cfg(windows)]
pub(crate) fn committed(at: *const u8, len: usize) -> bool {
    if by_query() {
        return committed_by_query(at, len);
    }
    if len == 0 {
        return true;
    }
    let (there, of) = readable(at as usize, len, true);
    there == of
}

/// Whether the two questions above and below are put to `VirtualQuery`, as
/// they were (`VICTORY_COMMITTED_QUERY=1`). `VirtualQuery` answers with the
/// length of the run of pages in the same state, which it finds by walking
/// the page tables to the run's end: 8.8 ms for one question in the title's
/// 1.1 GB block (round 6). The pass over the heap's views asks three or
/// more of them for every texture slot that is due, 3,000 slots a frame
/// when the card has no room (run 75): that pass then ran 208-264 ms, and
/// while it ran the submitting thread's write-watch askings waited behind
/// the walks (run 76: 8-22 askings a frame of 6-21 ms each, 46-172 ms).
#[cfg(windows)]
fn by_query() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_COMMITTED_QUERY").is_some_and(|v| v == "1"))
}

/// Of the kernel's pages that hold `[at, at + len)` (`len > 0`): how many
/// can be read, and how many there are; with `all`, it stops at the first
/// that cannot. One question to the kernel for up to 256 pages at once
/// (`QueryWorkingSetEx`: the state of each page asked about, no walk); a
/// page not in the working set may still be there (never touched, or
/// trimmed), and a one-byte read through the kernel says.
/// A page that is committed and may not be read counts as not there, which
/// is what the callers ask for: they read or write the memory next.
#[cfg(windows)]
fn readable(at: usize, len: usize, all: bool) -> (usize, usize) {
    use windows_sys::Win32::System::ProcessStatus::{K32QueryWorkingSetEx, PSAPI_WORKING_SET_EX_INFORMATION};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    const KERNEL_PAGE: usize = 4096;
    let (first, last) = (at / KERNEL_PAGE, at.saturating_add(len - 1) / KERNEL_PAGE);
    let of = last - first + 1;
    let mut there = 0;
    // SAFETY: plain data.
    let mut info: [PSAPI_WORKING_SET_EX_INFORMATION; 256] = unsafe { std::mem::zeroed() };
    let mut page = first;
    while page <= last {
        let n = (last - page + 1).min(info.len());
        for (i, entry) in info[..n].iter_mut().enumerate() {
            entry.VirtualAddress = ((page + i) * KERNEL_PAGE) as *mut _;
        }
        // SAFETY: `n` entries of the size given; our own process.
        let asked = unsafe {
            K32QueryWorkingSetEx(
                GetCurrentProcess(),
                info.as_mut_ptr().cast(),
                (n * size_of::<PSAPI_WORKING_SET_EX_INFORMATION>()) as u32,
            )
        } != 0;
        for (i, entry) in info[..n].iter().enumerate() {
            // Bit 0 of the answer: the page is in the working set.
            // SAFETY: plain data the query filled in.
            let valid = asked && unsafe { entry.VirtualAttributes.Flags } & 1 != 0;
            let mut byte = [0u8];
            if valid || crate::host::read_into(((page + i) * KERNEL_PAGE) as *const u8, &mut byte) {
                there += 1;
            } else if all {
                return (there, of);
            }
        }
        page += n;
    }
    (there, of)
}

/// Linux: [`readable`] page by page through the kernel
/// (`crate::host::readable`), which needs no page walk either.
#[cfg(not(windows))]
fn by_query() -> bool {
    false
}

#[cfg(not(windows))]
fn readable(at: usize, len: usize, all: bool) -> (usize, usize) {
    const KERNEL_PAGE: usize = 4096;
    let (first, last) = (at / KERNEL_PAGE, at.saturating_add(len - 1) / KERNEL_PAGE);
    let mut there = 0;
    for page in first..=last {
        if crate::host::readable((page * KERNEL_PAGE) as *const u8, 1) {
            there += 1;
        } else if all {
            break;
        }
    }
    (there, last - first + 1)
}

#[cfg(windows)]
fn committed_by_query(at: *const u8, len: usize) -> bool {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEMORY_BASIC_INFORMATION, VirtualQuery};
    let mut p = at as usize;
    let end = p + len;
    while p < end {
        // SAFETY: plain data filled in by the query.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a valid out pointer of the right size.
        let n = unsafe { VirtualQuery(p as *const _, &mut info, size_of_val(&info)) };
        if n == 0 || info.State != MEM_COMMIT {
            return false;
        }
        p = info.BaseAddress as usize + info.RegionSize;
    }
    true
}

/// How many bytes of `[at, at + len)` are committed memory: all of a
/// texture that is there, some of one streaming in (its smaller mips lie
/// at the start of its memory, and their pages are mapped first), none of
/// one not there. With neither the first nor the last page committed the
/// answer is none without a look at the pages between (two queries for the
/// slots whose texture is away, which are asked again and again).
pub(crate) fn mapped_bytes(at: *const u8, len: usize) -> u64 {
    if len == 0 {
        return 0;
    }
    let start = at as usize;
    let end = start.saturating_add(len);
    if !committed(at, 1) && !committed((end - 1) as *const u8, 1) {
        return 0;
    }
    if !by_query() {
        static BY_PAGE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *BY_PAGE.get_or_init(|| std::env::var_os("VICTORY_MAPPED_BY_PAGE").is_some_and(|v| v == "1")) {
            // By page, without the walk: whole pages, cut to the range.
            let (there, _) = readable(start, len, false);
            return (there as u64 * 4096).min(len as u64);
        }
        // By 64 KiB block, one page asked of each: the title's memory is
        // mapped in blocks of that size (the console's page), and the
        // answer is a measure of how much of a texture has arrived, not a
        // promise that every byte can be read (the upload reads through the
        // kernel). By page, a texture half there cost a failed kernel read
        // for each of its missing pages, every frame it stayed due: 1,663
        // textures "uploaded in part" kept the pass over the heap's views at
        // 90-160 ms a frame (run 81). `VICTORY_MAPPED_BY_PAGE=1`: by page.
        const BLOCK: usize = 64 << 10;
        let mut there = 0u64;
        let mut block = start & !(BLOCK - 1);
        while block < end {
            let (lo, hi) = (block.max(start), block.saturating_add(BLOCK).min(end));
            if readable(lo, 1, true).0 == 1 {
                there += (hi - lo) as u64;
            }
            block = block.saturating_add(BLOCK);
        }
        return there;
    }
    #[cfg(not(windows))]
    unreachable!("no page queries on Linux");
    #[cfg(windows)]
    by_query_bytes(start, end)
}

/// [`mapped_bytes`] of `[start, end)` from `VirtualQuery`'s runs.
#[cfg(windows)]
fn by_query_bytes(start: usize, end: usize) -> u64 {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEMORY_BASIC_INFORMATION, VirtualQuery};
    let (mut p, mut there) = (start, 0u64);
    while p < end {
        // SAFETY: plain data filled in by the query.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a valid out pointer of the right size.
        let n = unsafe { VirtualQuery(p as *const _, &mut info, size_of_val(&info)) };
        let next = (info.BaseAddress as usize).saturating_add(info.RegionSize).min(end);
        if n == 0 || next <= p {
            break;
        }
        if info.State == MEM_COMMIT {
            there += (next - p) as u64;
        }
        p = next;
    }
    there
}

/// Bytes of the staging buffer a subresource at `offset` may cover
/// (upstream #1658). `GetCopyableFootprints` leaves out the row pitch's
/// padding on the last row of the last subresource, so `pitch * rows *
/// depth` can run past the buffer's `total` bytes.
fn subresource_len(offset: u64, pitch: usize, rows: u32, depth: u32, total: u64) -> usize {
    let padded = pitch.saturating_mul(rows as usize).saturating_mul(depth as usize);
    let remaining = usize::try_from(total.saturating_sub(offset)).unwrap_or(usize::MAX);
    padded.min(remaining)
}

/// The staging state of a title texture, made on first use.
fn staging(resource: This, texture: &ID3D12Resource) -> Option<Arc<Staging>> {
    let mut map = STAGING.lock().unwrap_or_else(|e| e.into_inner());
    let map = map.get_or_insert_with(HashMap::new);
    if let Some(s) = map.get(&(resource as usize)) {
        return Some(s.clone());
    }
    let s = new_staging(resource, texture)?;
    map.insert(resource as usize, s.clone());
    Some(s)
}

/// A staging buffer for `resource`'s memory laid out for host texture
/// `texture`, kept by nobody ([`staging`] keeps its own).
fn new_staging(resource: This, texture: &ID3D12Resource) -> Option<Arc<Staging>> {
    let (memory, desc) = crate::resource::texture_memory(resource)?;
    let Some(layout) = crate::resource::texture_layout(&desc).map(|t| t.planes[0].layout.clone())
    else {
        once!(
            ?desc,
            "texture contents without a console layout not uploaded"
        );
        return None;
    };
    if layout.desc.swizzle.xor() {
        once!(?desc, "texture contents in an XOR mode not uploaded");
        return None;
    }
    let host = host()?;
    // SAFETY: a live resource.
    let d = unsafe { texture.GetDesc() };
    let count = if d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D {
        u32::from(d.MipLevels)
    } else {
        u32::from(d.MipLevels) * u32::from(d.DepthOrArraySize)
    };
    let mut footprints = vec![D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); count as usize];
    let mut rows = vec![0u32; count as usize];
    let mut total = 0;
    // SAFETY: outputs for `count` subresources.
    unsafe {
        host.device.GetCopyableFootprints(
            &d,
            0,
            count,
            0,
            Some(footprints.as_mut_ptr()),
            Some(rows.as_mut_ptr()),
            None,
            Some(&mut total),
        );
    }
    let (buffer, data) = host.upload_buffer(total)?;
    crate::host::name(&buffer, || {
        format!(
            "staging of {resource:?} {}x{}x{} f{}",
            d.Width, d.Height, d.DepthOrArraySize, d.Format.0
        )
    });
    tracing::debug!(?desc, total, "texture contents uploaded from title memory");
    let dropped = crate::resource::dropped_mips(&desc, d.Width);
    // Only the mips the copy has (`VICTORY_TEXTURE_LEVELS`).
    let read = held_bytes(&layout, dropped);
    STAGED[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    STAGED[1].fetch_add(total, std::sync::atomic::Ordering::Relaxed);
    let s = Arc::new(Staging {
        buffer,
        #[cfg(feature = "diagnostics")]
        size: total,
        data,
        footprints,
        rows,
        layout,
        mips: u32::from(d.MipLevels),
        dropped,
        bytes: total,
        memory,
        read,
        last: Mutex::default(),
        dirty: std::sync::atomic::AtomicBool::new(true),
        uploaded: std::sync::atomic::AtomicBool::new(false),
        used: std::sync::atomic::AtomicU64::new(crate::host::moment()),
        #[cfg(feature = "diagnostics")]
        probe_tiled: Mutex::new(None),
    });
    Some(s)
}

/// Texture feedback's upgrade (`crate::feedback::seen_upgrade`): records
/// on `list` the upload of `resource`'s memory into `texture`, a whole host
/// copy made beside the one the texture has (`crate::resource::whole_copy`),
/// which is in `state` before and after. The memory is detiled into a
/// staging buffer of its own when the list is submitted, as [`upload`]'s
/// is, and the list keeps that buffer until it is reset. False (nothing
/// recorded) for memory with no console layout.
pub(crate) fn upload_whole(
    list: &HostList,
    resource: This,
    texture: &ID3D12Resource,
    state: u32,
) -> bool {
    let Some(staging) = new_staging(resource, texture) else {
        return false;
    };
    let state = D3D12_RESOURCE_STATES(state as i32);
    let dest = D3D12_RESOURCE_STATE_COPY_DEST;
    // SAFETY: an open list; the texture and the staging buffer are live and
    // kept by the caller until the list has run.
    unsafe {
        if state != dest {
            list.list.ResourceBarrier(&[crate::host::transition(texture, state, dest)]);
        }
        for (i, footprint) in staging.footprints.iter().enumerate() {
            let to = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(texture),
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: i as u32 },
            };
            let from = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(&staging.buffer),
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: *footprint },
            };
            list.list.CopyTextureRegion(&to, 0, 0, 0, &from, None);
        }
        if state != dest {
            list.list.ResourceBarrier(&[crate::host::transition(texture, dest, state)]);
        }
    }
    // Detiled at submission, before the list runs (it is dirty).
    list.defer_texture(staging);
    true
}

#[cfg(test)]
mod filled_print_tests {
    use super::filled_print;

    #[test]
    fn a_print_is_noted_only_for_a_copy_all_from_title_memory() {
        // `VICTORY_STANDIN_COPY=1`, every subresource uploaded from title
        // memory: the print says what the copy holds.
        assert!(filled_print(true, 3, 3));
        // The mosaic class: a subresource a copy on the card filled is
        // not in title memory; no print, so no write shows the copy by
        // it, and nothing here uploads it from title memory.
        assert!(!filled_print(true, 2, 3));
        assert!(!filled_print(true, 0, 3));
        // Off: none, as before.
        assert!(!filled_print(false, 3, 3));
    }
}

#[cfg(test)]
mod staging_tests {
    use super::subresource_len;

    #[test]
    fn subresource_len_stays_inside_staging_total() {
        // A 4x4 RGBA8 texture has RowPitch=256, rows=4, last_row=16 -> total=784.
        // Padded size (1024) must be clamped to 784 so from_raw_parts_mut stays in bounds.
        assert_eq!(subresource_len(0, 256, 4, 1, 784), 784);
        assert_eq!(subresource_len(512, 256, 4, 1, 784), 272);
        assert_eq!(subresource_len(0, 256, 4, 1, 2048), 1024);
    }
}

#[cfg(test)]
mod block_tests {
    use super::{BLOCKS_BACKOFF_MOST, Blocks, Plan};
    use crate::watch::PAGE;

    /// Title memory of four blocks with a texture at `START` (not at a
    /// block's start) of `SIZE` bytes, ending inside the last block: other
    /// data shares its first and last blocks.
    const START: usize = 7 * PAGE + 0x3000;
    const SIZE: usize = 2 * PAGE + 0x5000;
    const BASE: usize = 7 * PAGE;

    fn memory() -> Vec<u8> {
        (0..4 * PAGE).map(|i| (i * 31 % 251) as u8).collect()
    }

    fn texture(memory: &[u8]) -> &[u8] {
        &memory[START - BASE..START - BASE + SIZE]
    }

    /// `Blocks::unchanged` over `memory` as it is.
    fn unchanged(blocks: &Blocks, memory: &[u8], written: &[usize]) -> (bool, usize) {
        blocks.unchanged(START, SIZE, written, |from, len| {
            Blocks::hash(&memory[START - BASE + from..START - BASE + from + len])
        })
    }

    #[test]
    fn blocks_and_spans_cover_only_the_texture() {
        assert_eq!(Blocks::count(START, SIZE), 3);
        assert_eq!(Blocks::count(7 * PAGE, PAGE), 1);
        assert_eq!(Blocks::count(7 * PAGE, PAGE + 1), 2);
        assert_eq!(Blocks::count(START, 0), 0);
        assert_eq!(Blocks::span(START, SIZE, 6), None);
        assert_eq!(Blocks::span(START, SIZE, 7), Some((0, PAGE - 0x3000)));
        assert_eq!(Blocks::span(START, SIZE, 8), Some((PAGE - 0x3000, 2 * PAGE - 0x3000)));
        assert_eq!(Blocks::span(START, SIZE, 9), Some((2 * PAGE - 0x3000, SIZE)));
        assert_eq!(Blocks::span(START, SIZE, 10), None);
    }

    #[test]
    fn blocks_are_hashed_from_the_second_detiling_on() {
        let memory = memory();
        let mut blocks = Blocks::default();
        assert_eq!(blocks.plan(START, SIZE), Plan::Take);
        blocks.take(START, texture(&memory));
        assert!(blocks.known(START, SIZE));
        assert_eq!(blocks.plan(START, SIZE), Plan::Compare);
        // Another texture's size: not known.
        assert!(!blocks.known(START, SIZE + PAGE));
    }

    #[test]
    fn written_blocks_with_the_same_bytes_are_unchanged() {
        let mut memory = memory();
        let mut blocks = Blocks::default();
        blocks.take(START, texture(&memory));
        // Rewritten with the same bytes (a replay's recorded page).
        assert_eq!(unchanged(&blocks, &memory, &[7, 8, 9]), (true, SIZE));
        // Data sharing the first and last blocks changed, the texture not.
        memory[0] ^= 0xff;
        memory[START - BASE - 1] ^= 0xff;
        memory[START - BASE + SIZE] ^= 0xff;
        memory[4 * PAGE - 1] ^= 0xff;
        assert_eq!(unchanged(&blocks, &memory, &[7, 9]), (true, (PAGE - 0x3000) + (SIZE - (2 * PAGE - 0x3000))));
        // Blocks outside the texture are passed over.
        assert_eq!(unchanged(&blocks, &memory, &[6, 10]), (true, 0));
    }

    #[test]
    fn a_changed_byte_in_a_written_block_is_a_change() {
        for at in [START - BASE, START - BASE + PAGE, START - BASE + SIZE - 1] {
            let mut memory = memory();
            let mut blocks = Blocks::default();
            blocks.take(START, texture(&memory));
            memory[at] ^= 1;
            let block = (BASE + at) / PAGE;
            assert!(!unchanged(&blocks, &memory, &[block]).0, "byte at {at:#x}");
            assert!(!unchanged(&blocks, &memory, &[7, 8, 9]).0, "byte at {at:#x}");
        }
    }

    #[test]
    fn a_change_rehashes_the_written_blocks_from_what_is_detiled() {
        let mut memory = memory();
        let mut blocks = Blocks::default();
        blocks.take(START, texture(&memory));
        memory[START - BASE + PAGE] ^= 1;
        assert!(!unchanged(&blocks, &memory, &[8]).0);
        // The first change after none keeps the hashes, the written
        // block's now of the bytes detiled.
        blocks.found(false, START, texture(&memory), &[8]);
        assert!(blocks.known(START, SIZE));
        assert_eq!(unchanged(&blocks, &memory, &[7, 8, 9]), (true, SIZE));
        blocks.found(true, START, &[], &[]);
        assert_eq!(blocks.plan(START, SIZE), Plan::Compare);
        // Changed back: a change again.
        memory[START - BASE + PAGE] ^= 1;
        assert!(!unchanged(&blocks, &memory, &[8]).0);
    }

    #[test]
    fn a_texture_that_keeps_changing_is_hashed_less_often() {
        let mut memory = memory();
        let mut blocks = Blocks::default();
        blocks.take(START, texture(&memory));
        let mut plans = Vec::new();
        for i in 0..80 {
            let plan = blocks.plan(START, SIZE);
            plans.push(plan);
            memory[START - BASE + i] ^= 1;
            match plan {
                Plan::Compare => {
                    assert!(!unchanged(&blocks, &memory, &[7]).0);
                    blocks.found(false, START, texture(&memory), &[7]);
                }
                Plan::Take => blocks.take(START, texture(&memory)),
                Plan::Detile => assert!(!blocks.known(START, SIZE)),
            }
        }
        use Plan::{Compare as C, Detile as D, Take as T};
        // Back-offs of 0, 2, 6, ... refreshes without hashes, then taken
        // again and compared.
        assert_eq!(plans[..14], [C, C, D, D, T, C, D, D, D, D, D, D, T, C]);
        let hashed = plans.iter().filter(|p| **p != Plan::Detile).count();
        assert!(hashed < 16, "{hashed} of 80 refreshes hashed");
        assert!(blocks.backoff <= BLOCKS_BACKOFF_MOST);
        // Found the same once: compared at every refresh again.
        let mut blocks = Blocks { backoff: BLOCKS_BACKOFF_MOST, ..Blocks::default() };
        blocks.take(START, texture(&memory));
        assert_eq!(blocks.plan(START, SIZE), Plan::Compare);
        blocks.found(true, START, &[], &[]);
        assert_eq!(blocks.backoff, 0);
        memory[START - BASE] ^= 1;
        blocks.found(false, START, texture(&memory), &[7]);
        assert_eq!(blocks.plan(START, SIZE), Plan::Compare);
    }

    #[test]
    fn hashes_left_from_before_are_never_compared_once_forgotten() {
        let memory = memory();
        let mut blocks = Blocks::default();
        blocks.take(START, texture(&memory));
        blocks.forget();
        assert_eq!(blocks.plan(START, SIZE), Plan::Take);
        assert!(!unchanged(&blocks, &memory, &[7]).0);
    }
}

#[cfg(test)]
mod title_memory_tests {
    use super::with_title;

    /// Reservations as the title makes them: Windows' calls, and on Linux
    /// the same states with `mmap` (reserved is mapped without access).
    #[cfg(windows)]
    mod vm {
        use windows_sys::Win32::System::Memory::*;
        pub(super) unsafe fn reserve(size: usize) -> *mut u8 {
            // SAFETY: a new private reservation.
            unsafe { VirtualAlloc(std::ptr::null(), size, MEM_RESERVE, PAGE_NOACCESS).cast() }
        }
        pub(super) unsafe fn commit(at: *mut u8, len: usize) -> bool {
            // SAFETY: the caller's reservation.
            unsafe { VirtualAlloc(at.cast(), len, MEM_COMMIT, PAGE_READWRITE) == at.cast() }
        }
        pub(super) unsafe fn decommit(at: *mut u8, len: usize) -> bool {
            // SAFETY: as above.
            unsafe { VirtualFree(at.cast(), len, MEM_DECOMMIT) != 0 }
        }
        pub(super) unsafe fn release(base: *mut u8, _: usize) -> bool {
            // SAFETY: as above.
            unsafe { VirtualFree(base.cast(), 0, MEM_RELEASE) != 0 }
        }
    }

    #[cfg(not(windows))]
    mod vm {
        pub(super) unsafe fn reserve(size: usize) -> *mut u8 {
            let flags = libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE;
            // SAFETY: a new private mapping.
            let at = unsafe { libc::mmap(std::ptr::null_mut(), size, libc::PROT_NONE, flags, -1, 0) };
            if at == libc::MAP_FAILED { std::ptr::null_mut() } else { at.cast() }
        }
        pub(super) unsafe fn commit(at: *mut u8, len: usize) -> bool {
            // SAFETY: the caller's mapping.
            unsafe { libc::mprotect(at.cast(), len, libc::PROT_READ | libc::PROT_WRITE) == 0 }
        }
        pub(super) unsafe fn decommit(at: *mut u8, len: usize) -> bool {
            let flags = libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE | libc::MAP_FIXED;
            // SAFETY: the caller's mapping, replaced by a fresh one without
            // access (its bytes are gone, as decommitted pages are).
            unsafe { libc::mmap(at.cast(), len, libc::PROT_NONE, flags, -1, 0) == at.cast() }
        }
        pub(super) unsafe fn release(base: *mut u8, size: usize) -> bool {
            // SAFETY: the caller's mapping.
            unsafe { libc::munmap(base.cast(), size) == 0 }
        }
    }

    /// Title memory whose tail is reserved and not committed reads through
    /// the copy as its bytes and then zeros, without a fault; so does
    /// memory a page of which is taken away between two reads, and the
    /// zeros are zeros whatever the read buffer held before.
    #[test]
    fn an_uncommitted_tail_reads_as_zeros() {
        use vm::*;
        const HEAD: usize = 0xb_0000;
        const SIZE: usize = 0x20_0000;
        // SAFETY: a private reservation of our own; only committed pages
        // are written in place, and nothing else reads them in place.
        unsafe {
            // The read buffer holds something else first.
            let other = vec![0x77u8; SIZE];
            with_title(other.as_ptr(), SIZE, |bytes| assert!(bytes.iter().all(|&b| b == 0x77)));
            let base = reserve(SIZE);
            assert!(!base.is_null());
            assert!(commit(base, HEAD));
            base.write_bytes(0x5a, HEAD);
            with_title(base, SIZE, |bytes| {
                assert!(bytes[..HEAD].iter().all(|&b| b == 0x5a), "what is mapped");
                assert!(bytes[HEAD..].iter().all(|&b| b == 0), "what is not: zeros");
            });
            // The title takes a page in the middle away: zeros from then
            // on, the rest as before.
            assert!(decommit(base.add(0x4_0000), 0x1_0000));
            with_title(base, SIZE, |bytes| {
                assert!(bytes[..0x4_0000].iter().all(|&b| b == 0x5a));
                assert!(bytes[0x4_0000..0x5_0000].iter().all(|&b| b == 0));
                assert!(bytes[0x5_0000..HEAD].iter().all(|&b| b == 0x5a));
                assert!(bytes[HEAD..].iter().all(|&b| b == 0));
            });
            assert!(release(base, SIZE));
        }
    }

    /// The texture both device-loss runs named last (16 texels wide, 4 or 8
    /// high, format 10, layout 0x100, console flags 0x300000; its memory
    /// began 0x300 into a page in run 73 and 0x700 in run 72, and here also
    /// 0xf00, so that a page line runs through it): what the detiling is
    /// given and what it writes are the same read in place and read through
    /// the copy, and the rows it writes end where the staging buffer the
    /// host sizes for it ends (896 bytes for 4 rows of 128 bytes 256 apart,
    /// 1,920 for 8).
    #[test]
    fn the_small_texture_of_runs_72_and_73_detiles_the_same_both_ways() {
        use vm::*;
        for (height, within) in [(4u32, 0x300usize), (8, 0x700), (4, 0xf00), (8, 0xf00)] {
            // The description as the log printed it, word for word.
            let words: [u32; 14] = [3, 0, 0, 0, 16, 0, height, 65537, 10, 1, 0, 256, 3_145_728, 0];
            // SAFETY: fourteen words are a resource description (56 bytes,
            // plain numbers).
            let desc: crate::resource::ResourceDesc = unsafe { std::mem::transmute(words) };
            let layout = crate::resource::texture_layout(&desc)
                .expect("a console layout")
                .planes[0]
                .layout
                .clone();
            let size = layout.size as usize;
            let (row, pitch) = (16 * 8, 256usize);
            assert!(size >= row * height as usize, "the layout holds every texel");
            // Committed pages and a reserved one after them; the texture
            // begins `within` bytes into the first, as the title placed it.
            // SAFETY: our own reservation; the committed part is written
            // and read in place, by this thread alone.
            unsafe {
                let pages = size.div_ceil(4096) + 1;
                let base = reserve((pages + 1) * 4096);
                assert!(!base.is_null());
                assert!(commit(base, pages * 4096));
                for i in 0..pages * 4096 {
                    base.add(i).write((i * 7 + i / 251) as u8);
                }
                let memory = base.add(within);
                let in_place = std::slice::from_raw_parts(memory, size);
                // The bytes: the same in place and through the copy.
                with_title(memory, size, |copied| assert_eq!(copied, in_place));
                // What the detiling writes: the same, and inside the bytes
                // the host's staging buffer for this texture has.
                let staged = (height as usize - 1) * pitch + row;
                assert_eq!(staged, if height == 4 { 896 } else { 1920 });
                let detile = |tiled: &[u8]| {
                    // The slice `Staging::detile` hands over: whole rows.
                    let mut linear = vec![0xeeu8; pitch * height as usize];
                    layout
                        .detile(tiled, 0, 0, &mut linear, pitch, pitch * height as usize)
                        .expect("detiled");
                    linear
                };
                let direct = detile(in_place);
                let through = with_title(memory, size, |copied| detile(copied));
                assert_eq!(direct, through);
                for y in 0..height as usize {
                    assert!(direct[y * pitch..][..row].iter().any(|&b| b != 0xee), "row {y} written");
                    assert!(direct[y * pitch + row..(y + 1) * pitch].iter().all(|&b| b == 0xee), "nothing past row {y}");
                }
                // A buffer of exactly the staged bytes is enough.
                let mut exact = vec![0u8; staged];
                layout
                    .detile(in_place, 0, 0, &mut exact, pitch, pitch * height as usize)
                    .expect("the staging buffer's bytes are enough");
                assert!(release(base, (pages + 1) * 4096));
            }
        }
    }
}
