//! `VICTORY_TEXTURE_STANDIN=1`: a texture a shader picks by index is
//! blurry for a few frames, never black.
//!
//! Every placed texture view the title writes leaves its host slot null
//! until the pass over textures picked by index (`crate::draw`) makes and
//! uploads its host copy: one frame or two in a calm scene, up to 47 at
//! the card's room line (run bf1), and every wall, door, poster or face
//! sampled meanwhile read black. With the switch, at the title's write:
//!
//! - a texture whose host copy has had its first fill queued, its memory
//!   what the last upload was made from ([`head_print`]), shows that copy
//!   at once (`crate::descriptor::host::HostHeap::mirror`);
//! - any other gets a stand-in made here from its smallest levels in title
//!   memory (from the first whose longer side is at most 64, 32, 16 or 8
//!   texels, whichever chain fits [`BUDGET_ONE`]), in a pool made once
//!   ([`POOL_MB`], counted once in the VRAM ledger). Its fill goes on a
//!   list of its own ahead of the lists of the next host submission
//!   ([`flush`]); its descriptor is written once every submission before
//!   that one has finished ([`ready_shows`]): no list reads it before its
//!   fill ran, nor a block of the pool while another texture's bytes are
//!   still there.
//!
//! The pass makes the whole copy (or the small one) as before, beside the
//! stand-in, and the slot changes over to it only after the submission
//! with its upload has run. A slot refused for room keeps its stand-in.
//!
//! What it did and cost is on the line every five seconds ([`line`]).

use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, Weak};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;

/// Whether the rule is on (`VICTORY_TEXTURE_STANDIN=1`; off when unset).
pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TEXTURE_STANDIN").is_some_and(|v| v == "1"))
}

/// The pool's bytes on the card.
const POOL_MB: u64 = 16;
/// The upload ring's bytes (upload memory).
const RING_MB: u64 = 8;
/// A stand-in's chain of one layer takes at most this; of several layers
/// (arrays and cubes, at most [`LAYERS_MAX`]) [`BUDGET_LAYERS`].
const BUDGET_ONE: u64 = 4 << 10;
const BUDGET_LAYERS: u64 = 16 << 10;
/// A texture whose smallest level is larger than every side of [`SIDES`]
/// (one of one level, say) stands in with that level alone up to this.
const WHOLE_MAX: u64 = 16 << 10;
/// The longer side of a stand-in's first level, largest first.
const SIDES: [u64; 4] = [64, 32, 16, 8];
const LAYERS_MAX: u16 = 6;
/// Title memory read for one stand-in at most (a tail in a 64 KiB block
/// takes the block).
const READ_MAX: u64 = 256 << 10;
/// The detiling reads a buffer of the texture's whole layout (kept per
/// thread, only its smallest levels written): none above this.
const LAYOUT_MAX: u64 = 64 << 20;
/// Lists for stand-ins at most (each with its allocator, used again once
/// its submission has run).
const LISTS_MOST: usize = 16;
/// Title memory a texture's print takes at most ([`head_print`]).
const HEAD: u64 = 4 << 10;

/// The print of the start of a texture's title memory at `address` (`len`
/// bytes; at most [`HEAD`] of them read): where its smallest levels lie.
/// Never 0. A stand-in, and a host copy at each upload, keep the print of
/// what they were made from: another texture placed at the same address
/// later (a streaming pool's, of the same description, which finds the
/// same title texture) or memory written since has another print, and the
/// slot is not shown the old bytes.
pub(crate) fn head_print(address: u64, len: u64) -> u64 {
    let began = std::time::Instant::now();
    let print = crate::texture::fingerprint(address, len.clamp(1, HEAD));
    count(PRINTS, 1);
    count(PRINT_US, began.elapsed().as_micros() as u64);
    print
}

/// What the rules need of a title texture's description.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct TitleDesc {
    /// The resource dimension (3: 2D, 4: 3D).
    pub(crate) dimension: u32,
    pub(crate) width: u64,
    pub(crate) height: u32,
    /// Array size (6 for a cube), or depth for 3D.
    pub(crate) layers: u16,
    /// The levels, the full chain resolved.
    pub(crate) mips: u32,
    /// The title's DXGI format.
    pub(crate) format: u32,
    pub(crate) flags: u32,
    pub(crate) samples: u32,
}

/// A stand-in's texture: the host format, its first level's size, layers,
/// levels, and the title level its first level is.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct TailShape {
    pub(crate) format: u32,
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) layers: u16,
    pub(crate) levels: u16,
    pub(crate) first: u32,
}

/// Why a slot got no stand-in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Skip {
    Unmapped = 0,
    BeingWritten,
    GpuFilled,
    HostWritten,
    Tabled,
    Dimension,
    Flags,
    Layers,
    Format,
    Big,
    NoLayout,
    Zero,
    PoolFull,
    RingFull,
    Busy,
    Create,
    Detile,
    NoPool,
    NoTexture,
}

const SKIPS: [&str; 19] = [
    "unmapped",
    "being_written",
    "gpu_filled",
    "host_written",
    "read_through_table",
    "not_2d",
    "target_depth_unordered",
    "layers",
    "format",
    "too_big",
    "no_layout",
    "all_zero",
    "pool_full",
    "ring_full",
    "lists_busy",
    "create_failed",
    "detile_failed",
    "no_pool",
    "no_texture",
];

/// Counters for [`line`], taken at each line unless said.
pub(crate) static COUNTS: [AtomicU64; 39] = [const { AtomicU64::new(0) }; 39];
/// Slots made at the title's write from a host copy whose first fill is
/// queued (or the host's own).
pub(crate) const AT_WRITE_FILLED: usize = 0;
/// Stand-ins asked for at the title's write, and by the pass for a slot
/// seen read and refused.
pub(crate) const AT_WRITE_ASKED: usize = 1;
pub(crate) const IN_PASS_ASKED: usize = 2;
/// Stand-ins made: a block of the pool reused with its texture, a texture
/// made in the pool, one of the texture's own shared; microseconds the
/// making took (on the title's threads).
pub(crate) const REUSED: usize = 3;
pub(crate) const CREATED: usize = 4;
pub(crate) const SHARED: usize = 5;
pub(crate) const MADE_US: usize = 6;
/// Bytes of the card stand-ins made take, and bytes uploaded for them.
pub(crate) const CARD_BYTES: usize = 7;
pub(crate) const UPLOADED_BYTES: usize = 8;
/// Lists flushed ahead of a submission, and microseconds the flushes took.
pub(crate) const FLUSHED: usize = 9;
pub(crate) const FLUSH_US: usize = 10;
/// Shows applied; dropped (the title wrote the slot again, or the pass
/// made it meanwhile); the longest wait from the title's write to a show,
/// in frames.
pub(crate) const SHOWN: usize = 11;
pub(crate) const SHOW_DROPPED: usize = 12;
pub(crate) const SHOW_WAIT_MAX: usize = 13;
/// Slots seen read that showed a stand-in, summed over the frames looked
/// at, and those frames.
pub(crate) const SEEN_SHOWING: usize = 14;
pub(crate) const SEEN_FRAMES: usize = 15;
/// Whole copies the pass made beside a stand-in; slots switched to them;
/// switched to a copy that became GPU-filled; whole copies let go before
/// the switch (the slot waits again).
pub(crate) const DEFERRED: usize = 16;
pub(crate) const SWITCHED: usize = 17;
pub(crate) const FILLED_SWITCHED: usize = 18;
pub(crate) const WHOLE_LOST: usize = 19;
/// Title writes of another view of the texture a stand-in shows (kept).
pub(crate) const KEPT: usize = 20;
/// Stand-ins of slots not seen read let go for the pool's room.
pub(crate) const EVICTED: usize = 21;
/// Must be 0: a slot seen read whose stand-in was refused for the pool's
/// room; a slot whose stand-in was let go for room seen read null within
/// [`EVICT_FRAMES`] frames after; a switch to a whole copy no fill of
/// which has run; a show whose fill was not flushed, or flushed to a
/// submission after the one following those finished.
pub(crate) const POOL_FULL_SEEN: usize = 22;
pub(crate) const EVICTED_SEEN: usize = 23;
pub(crate) const SWITCHED_BEFORE_FINISH: usize = 24;
pub(crate) const SHOWN_WITHOUT_FLUSH: usize = 25;
/// Slots seen read and null, summed over the frames looked at, by kind:
/// placed texture views and others (texture objects).
pub(crate) const NULL_PLACED: usize = 26;
pub(crate) const NULL_OBJECT: usize = 27;
/// Stand-ins dropped because their slot left them (written, made, gone).
pub(crate) const LEFT: usize = 28;
/// Slots waiting for a switch again after 30 frames without one.
pub(crate) const REQUEUED: usize = 29;
/// Title-thread microseconds spent reading and hashing title memory for
/// stand-ins (before the pool's lock).
pub(crate) const READ_US: usize = 30;
/// Bytes of title memory read for stand-ins.
pub(crate) const READ_BYTES: usize = 31;
/// Frames counted for the per-frame figures (frames the pass started).
pub(crate) const FRAMES: usize = 32;
/// Stand-ins shown now (not taken at the line).
pub(crate) const SHOWING_NOW: usize = 33;
/// Due slots the pass left due because their stand-in's show is queued
/// ([`waiting`]).
pub(crate) const WAITED_IN_PASS: usize = 34;
/// Slots the pass served beside their stand-in with no whole copy made
/// (the cap on texture memory refused it): they keep the stand-in until
/// the title writes them again.
pub(crate) const NO_WHOLE: usize = 35;
/// Shows dropped because the texture became GPU-filled (or host-written)
/// since the stand-in was made from title memory.
pub(crate) const SHOW_FILLED: usize = 36;
/// Prints of title memory taken ([`head_print`]: at the title's write of
/// a slot whose texture has a filled copy or shows a stand-in, at each
/// stand-in asked, at each upload's submission), and their microseconds
/// (title threads, the pass's and the submitting one).
pub(crate) const PRINTS: usize = 37;
pub(crate) const PRINT_US: usize = 38;

/// Slots that got no stand-in, by [`Skip`].
static SKIPPED: [AtomicU64; 19] = [const { AtomicU64::new(0) }; 19];

/// Frames from a show to its switch since the last line (at most 4,096).
static SWITCH_FRAMES: Mutex<Vec<u32>> = Mutex::new(Vec::new());

/// Shapes with no stand-in since the last line: (dimension, format,
/// levels, layers) and how many.
static NO_SHAPE: Mutex<Option<HashMap<(u32, u32, u32, u16), u64>>> = Mutex::new(None);

pub(crate) fn count(i: usize, n: u64) {
    COUNTS[i].fetch_add(n, Relaxed);
}

/// A slot got no stand-in for `why`.
pub(crate) fn skipped(why: Skip) {
    SKIPPED[why as usize].fetch_add(1, Relaxed);
}

/// A slot showed a stand-in for `frames` frames before its switch.
pub(crate) fn switched(frames: u64) {
    let mut v = SWITCH_FRAMES.lock().unwrap_or_else(|e| e.into_inner());
    if v.len() < 4096 {
        v.push(frames.min(u64::from(u32::MAX)) as u32);
    }
}

/// Bytes and texels per element side of `format` (`crate::resource::element`).
fn element(format: u32) -> Option<(u64, u64)> {
    crate::resource::element(format)
}

/// Elements of level `level` of `d`, and its bytes.
fn level_bytes(d: &TitleDesc, level: u32) -> Option<u64> {
    let (bytes, block) = element(d.format)?;
    let w = (d.width >> level).max(1).div_ceil(block);
    let h = (u64::from(d.height) >> level).max(1).div_ceil(block);
    Some(w * h * bytes)
}

/// Bytes of levels `from..` of one layer of `d`.
fn chain_bytes(d: &TitleDesc, from: u32) -> Option<u64> {
    (from..d.mips).try_fold(0u64, |sum, level| Some(sum + level_bytes(d, level)?))
}

/// The stand-in texture of title texture `d`: from the first level whose
/// longer side is at most a side of [`SIDES`] (the largest whose chain,
/// times the layers, fits the budget) down to its last level. A texture
/// with no such chain (one of one level, one whose smallest level is
/// larger than all of them): its last level alone, up to [`WHOLE_MAX`]. 2D textures the title fills only (not 3D, not
/// targets, depth or unordered access textures, not multisampled), of at
/// most [`LAYERS_MAX`] layers. A block-compressed first level is whole
/// blocks on both sides. Pure, for testing.
pub(crate) fn tail_shape(d: &TitleDesc) -> Result<TailShape, Skip> {
    const TEXTURE_2D: u32 = 3;
    const TARGET_DEPTH_UNORDERED: u32 = 0x7;
    if d.dimension != TEXTURE_2D {
        return Err(Skip::Dimension);
    }
    if d.flags & TARGET_DEPTH_UNORDERED != 0 || d.samples > 1 {
        return Err(Skip::Flags);
    }
    if d.layers == 0 || d.layers > LAYERS_MAX {
        return Err(Skip::Layers);
    }
    let (_, block) = element(d.format).ok_or(Skip::Format)?;
    if d.mips == 0 || d.width == 0 || d.height == 0 {
        return Err(Skip::Format);
    }
    let layers = u64::from(d.layers);
    let budget = if layers > 1 { BUDGET_LAYERS } else { BUDGET_ONE };
    let size = |level: u32| ((d.width >> level).max(1), (u64::from(d.height) >> level).max(1));
    let whole_blocks = |level: u32| {
        let (w, h) = size(level);
        w % block == 0 && h % block == 0
    };
    let shape = |first: u32| {
        let (w, h) = size(first);
        TailShape {
            format: crate::resource::pc_format(d.format),
            width: w as u32,
            height: h as u32,
            layers: d.layers,
            levels: (d.mips - first) as u16,
            first,
        }
    };
    for side in SIDES {
        let Some(first) = (0..d.mips).find(|&l| {
            let (w, h) = size(l);
            w.max(h) <= side
        }) else {
            continue;
        };
        if !whole_blocks(first) {
            continue;
        }
        if chain_bytes(d, first).ok_or(Skip::Format)? * layers <= budget {
            return Ok(shape(first));
        }
    }
    // A texture of one level, or a chain that stops above the sides: its
    // last level alone, if small.
    let last = d.mips - 1;
    if whole_blocks(last) && level_bytes(d, last).ok_or(Skip::Format)? * layers <= WHOLE_MAX {
        return Ok(shape(last));
    }
    Err(Skip::Big)
}

/// Where the bytes of levels `first..` of a slice end, from the levels'
/// offsets in the slice (`mips`, largest first, as the console layout has
/// them: the smaller ones lie at the start, the tail first): at the start
/// of the next larger level laid out after them, or at the slice's end.
/// Pure, for testing.
pub(crate) fn tail_end(offsets: &[u64], first: usize, slice_size: u64) -> u64 {
    let Some(&at) = offsets.get(first) else {
        return slice_size;
    };
    offsets[..first].iter().copied().filter(|&o| o > at).min().unwrap_or(slice_size).min(slice_size)
}

/// Blocks of the pool in use and given out, with what was made in them
/// (`T`: a placed texture; a number in tests). Pure, for testing.
pub(crate) struct Store<T> {
    used: Vec<bool>,
    /// Stand-ins no slot shows any more, by shape: used again for a stand-in
    /// of the same shape, or let go for the room.
    free: HashMap<TailShape, Vec<Block<T>>>,
    /// Given back while a submission may still read them: with the number
    /// of the last submission started then, and the moment (milliseconds)
    /// their rest is over (0: none, `VICTORY_POOL_REST_MS` unset).
    retired: VecDeque<(u64, u64, TailShape, Block<T>)>,
}

/// A run of blocks and what lies there.
pub(crate) struct Block<T> {
    pub(crate) first: u32,
    pub(crate) n: u32,
    pub(crate) item: T,
}

impl<T> Store<T> {
    pub(crate) fn new(blocks: u32) -> Self {
        Store { used: vec![false; blocks as usize], free: HashMap::new(), retired: VecDeque::new() }
    }

    /// Blocks in use (shown, retired or free to reuse), of all.
    pub(crate) fn used(&self) -> (u32, u32) {
        (self.used.iter().filter(|&&u| u).count() as u32, self.used.len() as u32)
    }

    /// Those retired whose submissions have all finished (`finished`) and
    /// whose rest is over at `now` (milliseconds) can be used again. How
    /// many of them had a rest.
    ///
    /// The rest (`VICTORY_POOL_REST_MS`, `crate::guards`; off unless set):
    /// a piece is not handed to another texture the moment the last
    /// submission known to read it has finished. After foxhound
    /// (crates/victory-gpu/src/pool.rs, `REST`, as of 94c3c5f).
    pub(crate) fn settle(&mut self, finished: u64, now: u64) -> u32 {
        let mut rested = 0;
        while self.retired.front().is_some_and(|r| r.0 <= finished && r.1 <= now) {
            if let Some((_, ripe, shape, block)) = self.retired.pop_front() {
                rested += u32::from(ripe != 0);
                self.free.entry(shape).or_default().push(block);
            }
        }
        rested
    }

    /// The pieces given back that wait on, and their blocks: for their
    /// submissions, or for their rest.
    pub(crate) fn waiting(&self) -> (u32, u32) {
        (self.retired.len() as u32, self.retired.iter().map(|r| r.3.n).sum())
    }

    /// A free stand-in of `shape`, its blocks still taken.
    pub(crate) fn reuse(&mut self, shape: &TailShape) -> Option<Block<T>> {
        let list = self.free.get_mut(shape)?;
        let block = list.pop();
        if list.is_empty() {
            self.free.remove(shape);
        }
        block
    }

    /// `n` blocks in a row starting at a multiple of `align`: the first.
    /// Free stand-ins are let go (their blocks given back) until they fit.
    pub(crate) fn take(&mut self, n: u32, align: u32) -> Option<u32> {
        loop {
            if let Some(first) = self.run(n, align.max(1)) {
                for b in &mut self.used[first as usize..(first + n) as usize] {
                    *b = true;
                }
                return Some(first);
            }
            let shape = *self.free.keys().next()?;
            let block = self.reuse(&shape)?;
            self.release(&block);
        }
    }

    fn run(&self, n: u32, align: u32) -> Option<u32> {
        let total = self.used.len() as u32;
        let mut at = 0;
        while at + n <= total {
            match self.used[at as usize..(at + n) as usize].iter().rposition(|&u| u) {
                Some(taken) => at = (at + taken as u32 + 1).next_multiple_of(align),
                None => return Some(at),
            }
        }
        None
    }

    fn release(&mut self, block: &Block<T>) {
        for b in &mut self.used[block.first as usize..(block.first + block.n) as usize] {
            *b = false;
        }
    }

    /// A block that was never shown (its making failed): free at once.
    pub(crate) fn give_back_now(&mut self, block: Block<T>) {
        self.release(&block);
    }

    /// A stand-in no slot shows any more, given back while submissions up
    /// to `started` may read it, to rest until `ripe` (milliseconds; 0: no
    /// rest).
    pub(crate) fn give_back(&mut self, shape: TailShape, block: Block<T>, started: u64, ripe: u64) {
        self.retired.push_back((started, ripe, shape, block));
    }
}

/// The upload ring: spans taken in order, each tagged with the submission
/// whose stand-in list copies from it (0: the open list's). Pure, for
/// testing.
#[derive(Default)]
pub(crate) struct Ring {
    size: u64,
    spans: VecDeque<(u64, u64, u64)>,
}

impl Ring {
    pub(crate) fn new(size: u64) -> Self {
        Ring { size, spans: VecDeque::new() }
    }

    /// Spans of submissions that have finished are free again.
    pub(crate) fn settle(&mut self, finished: u64) {
        while self.spans.front().is_some_and(|s| s.2 != 0 && s.2 <= finished) {
            self.spans.pop_front();
        }
    }

    /// `len` bytes at a multiple of `align`, for the open list.
    pub(crate) fn take(&mut self, len: u64, align: u64) -> Option<u64> {
        if len == 0 || len > self.size {
            return None;
        }
        let start = match (self.spans.front(), self.spans.back()) {
            (Some(&(front, ..)), Some(&(back_start, back_end, _))) => {
                let head = back_end.next_multiple_of(align);
                if back_start >= front {
                    // Not wrapped: after the newest, or from the start up to
                    // the oldest.
                    if head + len <= self.size {
                        head
                    } else if len <= front {
                        0
                    } else {
                        return None;
                    }
                } else if head + len <= front {
                    head
                } else {
                    return None;
                }
            }
            _ => 0,
        };
        self.spans.push_back((start, start + len, 0));
        Some(start)
    }

    /// The open list's spans belong to submission `number`.
    pub(crate) fn close(&mut self, number: u64) {
        for span in self.spans.iter_mut().rev() {
            if span.2 != 0 {
                break;
            }
            span.2 = number;
        }
    }

    /// Bytes in use.
    pub(crate) fn used(&self) -> u64 {
        self.spans.iter().map(|s| s.1 - s.0).sum()
    }
}

/// A stand-in: its texture in the pool, shared by the slots of one title
/// texture that show it. Its blocks go back to the pool when the last
/// holder lets go, for reuse once the submissions running then have
/// finished.
pub(crate) struct Tail {
    pub(crate) resource: ID3D12Resource,
    pub(crate) shape: TailShape,
    /// The title texture it stands in for (`crate::resource::texture_at`).
    pub(crate) texture: usize,
    /// Where its title memory is, and the print of its start when the
    /// stand-in was made ([`head_print`]).
    pub(crate) address: u64,
    pub(crate) head: u64,
    first: u32,
    blocks: u32,
    /// The submission whose list fills it (0: not flushed yet).
    flushed: AtomicU64,
    /// Its list never ran (it did not close): its blocks go back at once,
    /// not for reuse as a stand-in (its texture is not in the state a
    /// reuse takes it from).
    discard: std::sync::atomic::AtomicBool,
}

/// Tails let go of, for the pool to take back under its own lock (a tail
/// may be dropped with any lock held), and whether they are discarded.
#[allow(clippy::type_complexity)]
static GIVEN: Mutex<Vec<(u64, TailShape, u32, u32, ID3D12Resource, bool)>> = Mutex::new(Vec::new());

impl Drop for Tail {
    fn drop(&mut self) {
        let started = crate::host::started();
        GIVEN.lock().unwrap_or_else(|e| e.into_inner()).push((
            started,
            self.shape,
            self.first,
            self.blocks,
            self.resource.clone(),
            self.discard.load(Relaxed),
        ));
    }
}

impl Tail {
    /// The submission its list went to (0: none yet).
    pub(crate) fn flushed(&self) -> u64 {
        self.flushed.load(Relaxed)
    }
}

/// A stand-in's descriptor to write at slot `handle` once its fill has
/// run ahead of every reader ([`ready_shows`]), if the title's record
/// there is still `key`.
pub(crate) struct Show {
    pub(crate) handle: u64,
    pub(crate) key: u64,
    pub(crate) tail: Arc<Tail>,
    /// The frame the title wrote the slot in.
    pub(crate) frame: u64,
}

/// Per shape: the bytes and alignment the host gives it, and its copy
/// footprints.
struct ShapeInfo {
    size: u64,
    alignment: u64,
    /// The alignment its description asks (4096, or 0: the host's own).
    asked: u64,
    footprints: Vec<D3D12_PLACED_SUBRESOURCE_FOOTPRINT>,
    rows: Vec<u32>,
    total: u64,
}

struct Pool {
    heap: ID3D12Heap,
    block: u64,
    store: Store<ID3D12Resource>,
    _counted: crate::vram::Counted,
}

/// The open list stand-ins are recorded on until the next submission.
struct Open {
    allocator: ID3D12CommandAllocator,
    list: ID3D12GraphicsCommandList,
    /// Stand-ins made on it (to the shader resource state at the flush).
    made: Vec<Arc<Tail>>,
    shows: HashMap<u64, Show>,
    /// An aliasing barrier was recorded (a block of other textures used
    /// for a new one).
    aliased: bool,
}

struct State {
    /// When to ask for the pool again after the ledger refused it, or the
    /// host did not make it.
    retry: Option<std::time::Instant>,
    pool: Option<Pool>,
    ring: Option<(ID3D12Resource, usize, Ring)>,
    lists: Vec<(ID3D12CommandAllocator, ID3D12GraphicsCommandList, u64)>,
    open: Option<Open>,
    by_texture: HashMap<usize, Weak<Tail>>,
    shapes: HashMap<TailShape, Option<Arc<ShapeInfo>>>,
}

// SAFETY: the ring's mapping (an address) and COM objects used under the
// lock only.
unsafe impl Send for State {}

static STATE: std::sync::LazyLock<Mutex<State>> = std::sync::LazyLock::new(|| {
    Mutex::new(State {
        retry: None,
        pool: None,
        ring: None,
        lists: Vec::new(),
        open: None,
        by_texture: HashMap::new(),
        shapes: HashMap::new(),
    })
});

/// Flushed shows, by the submission whose stand-in list fills them.
static PENDING: Mutex<Vec<(Vec<Show>, u64)>> = Mutex::new(Vec::new());

/// Title textures that became GPU-filled (`crate::filled`), with the
/// submission whose copy fills them: their slots show their host copy
/// once that submission has run.
static FILLED_NOW: Mutex<Vec<(usize, u64)>> = Mutex::new(Vec::new());

/// A copy on the card filled title texture `resource` for the first time
/// (at the submission of the copy's list, under its lock: that is the
/// submission started last).
pub(crate) fn gpu_filled(resource: usize) {
    if on() {
        let mut filled = FILLED_NOW.lock().unwrap_or_else(|e| e.into_inner());
        if filled.len() < 65536 {
            filled.push((resource, crate::host::started()));
        }
    }
}

/// Takes [`gpu_filled`]'s textures whose copy's submission has finished
/// (`finished`); the others wait.
pub(crate) fn take_filled(finished: u64) -> Vec<usize> {
    let mut filled = FILLED_NOW.lock().unwrap_or_else(|e| e.into_inner());
    if filled.is_empty() {
        return Vec::new();
    }
    let (ready, rest) = split_ready(std::mem::take(&mut *filled), |n| switch_ready(n, finished));
    *filled = rest;
    ready
}

/// Of `pending` (an item and a submission number), those whose number
/// `ready` takes, and the rest with their numbers. Pure, for testing.
pub(crate) fn split_ready<T>(pending: Vec<(T, u64)>, ready: impl Fn(u64) -> bool) -> (Vec<T>, Vec<(T, u64)>) {
    let (now, rest): (Vec<_>, Vec<_>) = pending.into_iter().partition(|(_, n)| ready(*n));
    (now.into_iter().map(|(t, _)| t).collect(), rest)
}

thread_local! {
    static DEFERRING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Title memory of a texture's smallest levels, at their offsets.
    static READ: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Runs `f` (the pass making a slot) so that a slot showing a stand-in
/// gets its host copy made beside it, its descriptor left as it is
/// (`HostHeap::mirror`).
pub(crate) fn deferring<T>(f: impl FnOnce() -> T) -> T {
    DEFERRING.with(|d| d.set(true));
    let r = f();
    DEFERRING.with(|d| d.set(false));
    r
}

/// Whether [`deferring`] runs on this thread.
pub(crate) fn deferring_now() -> bool {
    DEFERRING.with(std::cell::Cell::get)
}

/// Whether the pool is nine tenths taken (stand-ins of slots not seen read
/// lately go).
pub(crate) fn pool_tight() -> bool {
    let state = STATE.lock().unwrap_or_else(|e| e.into_inner());
    state.pool.as_ref().is_some_and(|p| {
        let (used, all) = p.store.used();
        used * 10 >= all * 9
    })
}

/// The pool and the ring, made at the first stand-in; `false` if they
/// cannot be (asked again in five seconds).
fn ready(state: &mut State) -> bool {
    if state.pool.is_some() && state.ring.is_some() {
        return true;
    }
    if state.retry.is_some_and(|at| std::time::Instant::now() < at) {
        return false;
    }
    // Asked again in five seconds unless made now: the ledger may go under
    // its cap, the host may make them then.
    state.retry = Some(std::time::Instant::now() + std::time::Duration::from_secs(5));
    let Some(host) = crate::host::host() else { return false };
    let bytes = POOL_MB << 20;
    // A block: what a small stand-in takes on this host.
    let probe = texture_desc(
        &TailShape { format: DXGI_FORMAT_BC1_UNORM.0 as u32, width: 64, height: 64, layers: 1, levels: 7, first: 0 },
        4096,
    );
    // SAFETY: plain queries and creations.
    let info = unsafe { host.device.GetResourceAllocationInfo(0, &[probe]) };
    let block = if info.SizeInBytes != u64::MAX && info.Alignment <= 4096 { 4096 } else { 64 << 10 };
    static TOLD: [std::sync::atomic::AtomicBool; 3] = [const { std::sync::atomic::AtomicBool::new(false) }; 3];
    if !crate::vram::admit(bytes, crate::vram::Use::ReadOnly, &"texture stand-ins' pool") {
        if !TOLD[0].swap(true, Relaxed) {
            tracing::warn!("texture stand-ins: no pool yet, the VRAM ledger is at its cap; asked again every 5 s (VICTORY_TEXTURE_STANDIN)");
        }
        return false;
    }
    let desc = D3D12_HEAP_DESC {
        SizeInBytes: bytes,
        Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
        Alignment: 0,
        Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES,
    };
    let mut heap: Option<ID3D12Heap> = None;
    // SAFETY: plain creation.
    let made = unsafe { host.device.CreateHeap(&desc, &mut heap) };
    let Some(heap) = made.ok().and(heap) else {
        if !TOLD[1].swap(true, Relaxed) {
            tracing::warn!("texture stand-ins: the pool's heap was not made; asked again every 5 s (VICTORY_TEXTURE_STANDIN)");
        }
        return false;
    };
    crate::host::name(&heap, || "texture stand-ins' pool".to_owned());
    let Some((ring, data)) = host.upload_buffer(RING_MB << 20) else {
        if !TOLD[2].swap(true, Relaxed) {
            tracing::warn!("texture stand-ins: no upload ring; asked again every 5 s (VICTORY_TEXTURE_STANDIN)");
        }
        return false;
    };
    crate::host::name(&ring, || "texture stand-ins' upload ring".to_owned());
    tracing::info!(
        pool_mb = POOL_MB,
        block,
        probe_size = info.SizeInBytes,
        probe_alignment = info.Alignment,
        ring_mb = RING_MB,
        "texture stand-ins (VICTORY_TEXTURE_STANDIN): pool made, counted in the VRAM ledger; a 64x64 BC1 chain takes \
         probe_size bytes at probe_alignment"
    );
    state.pool = Some(Pool {
        heap,
        block,
        store: Store::new((bytes / block) as u32),
        _counted: crate::vram::Counted::new(bytes, crate::vram::Origin::Committed, crate::vram::Use::ReadOnly, None),
    });
    state.ring = Some((ring, data as usize, Ring::new(RING_MB << 20)));
    state.retry = None;
    true
}

/// The host description of a stand-in of `shape`.
fn texture_desc(shape: &TailShape, alignment: u64) -> D3D12_RESOURCE_DESC {
    D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Alignment: alignment,
        Width: u64::from(shape.width),
        Height: shape.height,
        DepthOrArraySize: shape.layers,
        MipLevels: shape.levels,
        Format: DXGI_FORMAT(shape.format as i32),
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
        Flags: D3D12_RESOURCE_FLAG_NONE,
    }
}

/// What the host gives a stand-in of `shape` in blocks of `block` bytes.
fn shape_info(state: &mut State, shape: &TailShape, block: u64) -> Option<Arc<ShapeInfo>> {
    if let Some(info) = state.shapes.get(shape) {
        return info.clone();
    }
    let host = crate::host::host()?;
    let made = (|| {
        let mut alignment = if block == 4096 { 4096 } else { 0 };
        // SAFETY: plain queries.
        let mut info = unsafe { host.device.GetResourceAllocationInfo(0, &[texture_desc(shape, alignment)]) };
        if alignment != 0 && (info.SizeInBytes == u64::MAX || info.Alignment > alignment) {
            alignment = 0;
            // SAFETY: as above.
            info = unsafe { host.device.GetResourceAllocationInfo(0, &[texture_desc(shape, 0)]) };
        }
        if info.SizeInBytes == u64::MAX || info.SizeInBytes == 0 {
            return None;
        }
        let d = texture_desc(shape, alignment);
        let count = u32::from(shape.levels) * u32::from(shape.layers);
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
        Some(Arc::new(ShapeInfo {
            size: info.SizeInBytes,
            alignment: info.Alignment.max(alignment),
            asked: alignment,
            footprints,
            rows,
            total,
        }))
    })();
    state.shapes.insert(*shape, made.clone());
    made
}

/// Takes back the tails let go of, and the blocks and ring spans of
/// submissions that have finished.
fn settle(state: &mut State) {
    let finished = crate::host::finished();
    let given = std::mem::take(&mut *GIVEN.lock().unwrap_or_else(|e| e.into_inner()));
    // `VICTORY_POOL_REST_MS` (unset: no rest, and the clock is not asked).
    let rest = crate::guards::pool_rest_ms();
    let now = if rest == 0 { 0 } else { crate::host::now_ms() };
    let ripe = if rest == 0 { 0 } else { now + rest };
    if let Some(pool) = state.pool.as_mut() {
        for (started, shape, first, n, item, discard) in given {
            if discard {
                pool.store.give_back_now(Block { first, n, item });
            } else {
                pool.store.give_back(shape, Block { first, n, item }, started, ripe);
            }
        }
        let rested = pool.store.settle(finished, now);
        if rest != 0 {
            crate::guards::rested(rested, pool.store.waiting());
        }
    }
    if let Some((_, _, ring)) = state.ring.as_mut() {
        ring.settle(finished);
    }
}

/// The open list, opened now if none is (an allocator and list whose
/// submission has run, or new ones).
fn open(state: &mut State) -> Result<&mut Open, Skip> {
    if state.open.is_none() {
        let finished = crate::host::finished();
        let (allocator, list) = match state.lists.iter().position(|l| l.2 <= finished) {
            Some(at) => {
                let (allocator, list, _) = state.lists.swap_remove(at);
                (allocator, list)
            }
            None if state.lists.len() < LISTS_MOST => {
                let host = crate::host::host().ok_or(Skip::Busy)?;
                // SAFETY: plain creation.
                let made: windows::core::Result<(ID3D12CommandAllocator, ID3D12GraphicsCommandList)> = unsafe {
                    (|| {
                        let allocator: ID3D12CommandAllocator =
                            host.device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)?;
                        let list: ID3D12GraphicsCommandList =
                            host.device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None)?;
                        list.Close()?;
                        Ok((allocator, list))
                    })()
                };
                made.map_err(|_| Skip::Busy)?
            }
            None => return Err(Skip::Busy),
        };
        // SAFETY: the allocator's lists have run (its submission finished)
        // or never ran.
        let reset = unsafe { allocator.Reset().and_then(|()| list.Reset(&allocator, None)) };
        if reset.is_err() {
            return Err(Skip::Busy);
        }
        state.open = Some(Open { allocator, list, made: Vec::new(), shows: HashMap::new(), aliased: false });
    }
    state.open.as_mut().ok_or(Skip::Busy)
}

/// What [`make`] did.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Made {
    /// A stand-in made now (a block reused with its texture, or a texture
    /// made in the pool).
    New { reused: bool },
    /// The texture's live stand-in, its bytes unchanged.
    Shared,
}

/// A stand-in for the title's view `resource` (resource description
/// words) / `desc` (view words, then address) at slot `handle`, whose
/// record there is `key`: made from title memory and recorded on the open
/// list, its show queued with it. On the title's thread (or the pass's),
/// with no lock of the heap's held.
pub(crate) fn make(resource: &[u32; 14], desc: &[u32; 16], handle: u64, key: u64, frame: u64) -> Result<Made, Skip> {
    let began = std::time::Instant::now();
    let r = make_timed(resource, desc, handle, key, frame);
    count(MADE_US, began.elapsed().as_micros() as u64);
    if let Err(why) = r {
        skipped(why);
    }
    r
}

fn make_timed(resource: &[u32; 14], desc: &[u32; 16], handle: u64, key: u64, frame: u64) -> Result<Made, Skip> {
    let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
    let texture = crate::resource::texture_at(address, resource).ok_or(Skip::NoTexture)? as usize;
    if crate::filled::on() && crate::filled::contains(texture) {
        return Err(Skip::GpuFilled);
    }
    if crate::texture::host_wrote(texture) {
        return Err(Skip::HostWritten);
    }
    let len = crate::resource::placed_bytes(resource).unwrap_or(0) as usize;
    if crate::watch::title_writes_tracked() && crate::watch::being_written(address as usize, len) {
        return Err(Skip::BeingWritten);
    }
    // Before any layout or read of title memory: no pool (the ledger at its
    // cap) asks nothing more, and the texture's live stand-in made from
    // the same memory is shared.
    // shortcut: "the same memory" is the print of its start (where the
    // smallest levels lie), not of all the stand-in's bytes.
    let head = head_print(address, len as u64);
    {
        let mut state = STATE.lock().unwrap_or_else(|e| e.into_inner());
        if !ready(&mut state) {
            return Err(Skip::NoPool);
        }
        settle(&mut state);
        if let Some(tail) = state.by_texture.get(&texture).and_then(Weak::upgrade)
            && tail.address == address
            && tail.head == head
        {
            let open = open(&mut state)?;
            open.shows.insert(handle, Show { handle, key, tail, frame });
            wait_for(handle, key, frame);
            count(SHARED, 1);
            return Ok(Made::Shared);
        }
    }
    let (title, layout) = crate::resource::standin_desc(resource).ok_or(Skip::NoLayout)?;
    if layout.desc.swizzle.xor() {
        return Err(Skip::NoLayout);
    }
    let shape = tail_shape(&title).inspect_err(|_| {
        let mut shapes = NO_SHAPE.lock().unwrap_or_else(|e| e.into_inner());
        let shapes = shapes.get_or_insert_with(HashMap::new);
        if shapes.len() < 4096 {
            *shapes.entry((title.dimension, title.format, title.mips, title.layers)).or_default() += 1;
        }
    })?;
    if layout.slices != u32::from(shape.layers) || layout.mips.len() != title.mips as usize {
        return Err(Skip::NoLayout);
    }
    let offsets: Vec<u64> = layout.mips.iter().map(|m| m.offset).collect();
    let end = tail_end(&offsets, shape.first as usize, layout.slice_size);
    if end * u64::from(shape.layers) > READ_MAX || layout.size > LAYOUT_MAX {
        return Err(Skip::Big);
    }
    let read_began = std::time::Instant::now();
    READ.with(|read| {
        let mut read = read.borrow_mut();
        // The layout's whole size, so that the detiling takes it; only the
        // smallest levels' bytes are read into it (the rest is what it
        // was, and never looked at). Grown as zeroed pages, untouched past
        // what is read.
        if read.len() < layout.size as usize {
            *read = vec![0u8; layout.size as usize];
        }
        let mut zero = true;
        for s in 0..u64::from(shape.layers) {
            let at = address + s * layout.slice_size;
            if crate::texture::mapped_bytes(at as *const u8, end as usize) < end {
                return Err(Skip::Unmapped);
            }
            let to = &mut read[(s * layout.slice_size) as usize..][..end as usize];
            crate::host::copy_mapped(to.as_mut_ptr(), at as *const u8, end as usize, false);
            zero &= to.iter().all(|&b| b == 0);
        }
        count(READ_BYTES, end * u64::from(shape.layers));
        count(READ_US, read_began.elapsed().as_micros() as u64);
        if zero {
            return Err(Skip::Zero);
        }
        let mut state = STATE.lock().unwrap_or_else(|e| e.into_inner());
        if !ready(&mut state) {
            return Err(Skip::NoPool);
        }
        settle(&mut state);
        let block = state.pool.as_ref().map_or(4096, |p| p.block);
        let info = shape_info(&mut state, &shape, block).ok_or(Skip::Create)?;
        let blocks = info.size.div_ceil(block) as u32;
        let align = (info.alignment / block).max(1) as u32;
        let device = &crate::host::host().ok_or(Skip::NoPool)?.device;
        // A block of a stand-in of this shape no slot shows, or a new one.
        let pool = state.pool.as_mut().ok_or(Skip::NoPool)?;
        let (taken, reused) = match pool.store.reuse(&shape) {
            Some(b) => (b, true),
            None => {
                let Some(first) = pool.store.take(blocks, align) else {
                    if crate::guards::pool_rest_ms() != 0 && pool.store.waiting().0 != 0 {
                        crate::guards::rest_full();
                    }
                    return Err(Skip::PoolFull);
                };
                let mut placed: Option<ID3D12Resource> = None;
                // SAFETY: blocks of the pool's heap taken for it alone.
                let made = unsafe {
                    device.CreatePlacedResource(
                        &pool.heap,
                        u64::from(first) * block,
                        &texture_desc(&shape, info.asked),
                        D3D12_RESOURCE_STATE_COPY_DEST,
                        None,
                        &mut placed,
                    )
                };
                match made.ok().and(placed) {
                    Some(item) => (Block { first, n: blocks, item }, false),
                    None => {
                        for b in first..first + blocks {
                            pool.store.used[b as usize] = false;
                        }
                        return Err(Skip::Create);
                    }
                }
            }
        };
        // Not made after all: a block reused goes back as it was (in the
        // shader resource state, its bytes another texture's: no slot shows
        // it); a texture made now (in the copy state) is let go with its
        // blocks.
        let fail = |state: &mut State, taken: Block<ID3D12Resource>, why: Skip| {
            if let Some(pool) = state.pool.as_mut() {
                if reused {
                    // (No rest: nothing was shown it since it was free.)
                    pool.store.give_back(shape, taken, 0, 0);
                } else {
                    pool.store.give_back_now(taken);
                }
            }
            Err(why)
        };
        let Some((ring_buffer, data, ring)) = state.ring.as_mut() else {
            return fail(&mut state, taken, Skip::NoPool);
        };
        let Some(at) = ring.take(info.total, u64::from(D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT)) else {
            return fail(&mut state, taken, Skip::RingFull);
        };
        let ring_buffer = ring_buffer.clone();
        let data = *data;
        // Each level of each layer detiled into the ring.
        let levels = u32::from(shape.levels);
        for (sub, (f, &rows)) in info.footprints.iter().zip(&info.rows).enumerate() {
            let (level, layer) = (sub as u32 % levels, sub as u32 / levels);
            let pitch = f.Footprint.RowPitch as usize;
            let len = pitch * rows as usize;
            // SAFETY: the span the ring gave, inside its mapping.
            let linear = unsafe { std::slice::from_raw_parts_mut((data as *mut u8).add((at + f.Offset) as usize), len) };
            if layout.detile(&read, shape.first + level, layer, linear, pitch, len).is_err() {
                return fail(&mut state, taken, Skip::Detile);
            }
        }
        // Recorded on the open list: to the copy state if it is a stand-in
        // used again (in the shader resource state), the copies.
        let item = taken.item.clone();
        let fresh_over_old = !reused;
        if let Err(why) = open(&mut state) {
            return fail(&mut state, taken, why);
        }
        let Some(open) = state.open.as_mut() else {
            return fail(&mut state, taken, Skip::Busy);
        };
        // SAFETY: an open list; live resources (the tail and the ring are
        // held until its submission has run).
        unsafe {
            if fresh_over_old && !open.aliased {
                open.aliased = true;
                open.list.ResourceBarrier(&[D3D12_RESOURCE_BARRIER {
                    Type: D3D12_RESOURCE_BARRIER_TYPE_ALIASING,
                    Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                    Anonymous: D3D12_RESOURCE_BARRIER_0 {
                        Aliasing: std::mem::ManuallyDrop::new(D3D12_RESOURCE_ALIASING_BARRIER {
                            pResourceBefore: std::mem::ManuallyDrop::new(None),
                            pResourceAfter: std::mem::ManuallyDrop::new(None),
                        }),
                    },
                }]);
            }
            if reused {
                open.list.ResourceBarrier(&[crate::host::transition(
                    &item,
                    D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                )]);
            }
            for (sub, f) in info.footprints.iter().enumerate() {
                let mut f = *f;
                f.Offset += at;
                let to = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(&item),
                    Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: sub as u32 },
                };
                let from = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(&ring_buffer),
                    Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: f },
                };
                open.list.CopyTextureRegion(&to, 0, 0, 0, &from, None);
            }
        }
        let tail = Arc::new(Tail {
            resource: taken.item,
            shape,
            texture,
            address,
            head,
            first: taken.first,
            blocks: taken.n,
            flushed: AtomicU64::new(0),
            discard: std::sync::atomic::AtomicBool::new(false),
        });
        open.made.push(tail.clone());
        open.shows.insert(handle, Show { handle, key, tail: tail.clone(), frame });
        wait_for(handle, key, frame);
        state.by_texture.insert(texture, Arc::downgrade(&tail));
        if state.by_texture.len() > 8192 {
            state.by_texture.retain(|_, t| t.strong_count() > 0);
        }
        count(if reused { REUSED } else { CREATED }, 1);
        count(CARD_BYTES, info.size);
        count(UPLOADED_BYTES, info.total);
        Ok(Made::New { reused })
    })
}

/// At a host submission numbered `number` (under its lock, before its
/// lists are sent): the open list of stand-ins, closed with its stand-ins
/// in the shader resource state, to run ahead of the submission's lists.
/// Its shows wait in [`PENDING`] for [`ready_shows`].
pub(crate) fn flush(number: u64) -> Option<ID3D12CommandList> {
    if !on() {
        return None;
    }
    let began = std::time::Instant::now();
    let (list, made, shows) = {
        let mut state = STATE.lock().unwrap_or_else(|e| e.into_inner());
        let open = state.open.take()?;
        let barriers: Vec<D3D12_RESOURCE_BARRIER> = open
            .made
            .iter()
            .map(|t| {
                crate::host::transition(&t.resource, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE)
            })
            .collect();
        // SAFETY: the open list, recorded under this lock.
        let closed = unsafe {
            if !barriers.is_empty() {
                open.list.ResourceBarrier(&barriers);
            }
            open.list.Close()
        };
        if let Err(e) = closed {
            tracing::warn!(error = %e, "texture stand-ins: the list did not close; its stand-ins are dropped");
            state.lists.push((open.allocator, open.list, number));
            if let Some((_, _, ring)) = state.ring.as_mut() {
                ring.close(number);
            }
            // Never filled: no later making shares them, and their blocks
            // go back at once (a texture made for one is still in the copy
            // state, which a reuse does not take it from).
            for t in &open.made {
                t.discard.store(true, Relaxed);
                if state.by_texture.get(&t.texture).is_some_and(|w| std::ptr::eq(w.as_ptr(), Arc::as_ptr(t))) {
                    state.by_texture.remove(&t.texture);
                }
            }
            drop(state);
            for show in open.shows.values() {
                waited(show.handle, show.key);
            }
            drop(open.shows);
            drop(open.made);
            return None;
        }
        if let Some((_, _, ring)) = state.ring.as_mut() {
            ring.close(number);
        }
        for t in &open.made {
            t.flushed.store(number, Relaxed);
        }
        state.lists.push((open.allocator, open.list.clone(), number));
        (open.list, open.made, open.shows)
    };
    drop(made);
    if !shows.is_empty() {
        PENDING.lock().unwrap_or_else(|e| e.into_inner()).push((shows.into_values().collect(), number));
    }
    count(FLUSHED, 1);
    count(FLUSH_US, began.elapsed().as_micros() as u64);
    windows::core::Interface::cast(&list).ok()
}

/// The shows that may be applied now: those whose fill is in a submission
/// every submission before which has finished (one still running may read
/// the slot, and would read the stand-in before its fill).
pub(crate) fn ready_shows() -> Vec<Show> {
    if !on() {
        return Vec::new();
    }
    let finished = crate::host::finished();
    let mut pending = PENDING.lock().unwrap_or_else(|e| e.into_inner());
    if pending.is_empty() {
        return Vec::new();
    }
    let (ready, rest) = split_ready(std::mem::take(&mut *pending), |n| show_ready(n, finished));
    *pending = rest;
    ready.into_iter().flatten().collect()
}

/// Whether a stand-in filled by a list of submission `number` may be shown
/// with `finished` submissions finished: every submission before that one
/// has (the stand-in's list runs first in its own, ahead of every list
/// that may read the slot then). Pure, for testing.
pub(crate) fn show_ready(number: u64, finished: u64) -> bool {
    number != 0 && number <= finished + 1
}

/// A show was applied (`Ok`) or dropped, in frame `frame`.
pub(crate) fn shown(show: &Show, applied: bool, frame: u64) {
    if applied {
        count(SHOWN, 1);
        COUNTS[SHOWING_NOW].fetch_add(1, Relaxed);
        COUNTS[SHOW_WAIT_MAX].fetch_max(frame.saturating_sub(show.frame), Relaxed);
        // Its fill's submission, against what has finished now (no fewer
        // than when the show was found ready).
        if !show_ready(show.tail.flushed(), crate::host::finished()) {
            count(SHOWN_WITHOUT_FLUSH, 1);
        }
    } else {
        count(SHOW_DROPPED, 1);
    }
}

/// A slot stopped showing a stand-in.
pub(crate) fn left() {
    let _ = COUNTS[SHOWING_NOW].fetch_update(Relaxed, Relaxed, |n| Some(n.saturating_sub(1)));
}

/// The line every five seconds, while the rule is on.
pub(crate) fn line() -> Option<String> {
    if !on() {
        return None;
    }
    let c: Vec<u64> = COUNTS
        .iter()
        .enumerate()
        .map(|(i, c)| if i == SHOWING_NOW { c.load(Relaxed) } else { c.swap(0, Relaxed) })
        .collect();
    let frames = c[FRAMES].max(1) as f64;
    let looked = c[SEEN_FRAMES].max(1) as f64;
    let mut waits = std::mem::take(&mut *SWITCH_FRAMES.lock().unwrap_or_else(|e| e.into_inner()));
    waits.sort_unstable();
    let median = waits.get(waits.len() / 2).copied().unwrap_or(0);
    let longest = waits.last().copied().unwrap_or(0);
    let skips: Vec<String> = SKIPPED
        .iter()
        .zip(SKIPS)
        .filter_map(|(n, name)| {
            let n = n.swap(0, Relaxed);
            (n > 0).then(|| format!("{name} {n}"))
        })
        .collect();
    let shapes = {
        let mut shapes = NO_SHAPE.lock().unwrap_or_else(|e| e.into_inner());
        let mut v: Vec<((u32, u32, u32, u16), u64)> = shapes.take().unwrap_or_default().into_iter().collect();
        v.sort_unstable_by_key(|e| std::cmp::Reverse(e.1));
        v.iter()
            .take(6)
            .map(|((d, f, m, l), n)| format!("dim {d} f{f} mips {m} layers {l}: {n}"))
            .collect::<Vec<_>>()
            .join(", ")
    };
    let (pool_used, pool_all, block, ring_used) = {
        let state = STATE.lock().unwrap_or_else(|e| e.into_inner());
        let (used, all, block) =
            state.pool.as_ref().map_or((0, 0, 0), |p| (p.store.used().0, p.store.used().1, p.block));
        let ring = state.ring.as_ref().map_or(0, |r| r.2.used());
        (used, all, block, ring)
    };
    let mb = |b: u64| b as f64 / f64::from(1 << 20);
    Some(format!(
        "texture stand-ins (VICTORY_TEXTURE_STANDIN) per 5 s: at the title's write {} slots made from a filled host copy, {} \
         stand-ins asked; {} asked by the pass (seen read, refused); made {} (block reused {}, created {}, shared {}), {:.1} us \
         a frame making them ({:.1} reading title memory, {:.2} MB read), {} prints of title memory, {:.1} us a frame, \
         {:.2} MB on the card and {:.2} MB uploaded; {} lists \
         flushed, {:.1} us a frame; shown {}, dropped at the show {} (slot written or made meanwhile; GPU-filled since {}), longest \
         write to show {} frames, left due by the pass for a queued show {}; showing now {}; slots seen read showing one \
         {:.1} a frame; whole copies made beside {}, switched {} (frames from show to switch: median {median}, longest \
         {longest}), switched as GPU-filled {}, whole copy let go before its switch {}, waiting again {}, left on a stand-in \
         with no whole copy (texture cap) {}; kept on a rewrite of the texture's view {}; left their slot {}; evicted {}; \
         must be 0: pool_full_seen {}, evicted_seen {}, switched_before_finish {}, shown_without_flush {}; pool {pool_used} of \
         {pool_all} blocks of {block} bytes, ring {:.2} MB in use; slots seen read and null a frame: placed {:.1}, \
         object {:.1}; not made: [{}]; shapes with none: [{}]",
        c[AT_WRITE_FILLED],
        c[AT_WRITE_ASKED],
        c[IN_PASS_ASKED],
        c[REUSED] + c[CREATED] + c[SHARED],
        c[REUSED],
        c[CREATED],
        c[SHARED],
        c[MADE_US] as f64 / frames,
        c[READ_US] as f64 / frames,
        mb(c[READ_BYTES]),
        c[PRINTS],
        c[PRINT_US] as f64 / frames,
        mb(c[CARD_BYTES]),
        mb(c[UPLOADED_BYTES]),
        c[FLUSHED],
        c[FLUSH_US] as f64 / frames,
        c[SHOWN],
        c[SHOW_DROPPED],
        c[SHOW_FILLED],
        c[SHOW_WAIT_MAX],
        c[WAITED_IN_PASS],
        c[SHOWING_NOW],
        c[SEEN_SHOWING] as f64 / looked,
        c[DEFERRED],
        c[SWITCHED],
        c[FILLED_SWITCHED],
        c[WHOLE_LOST],
        c[REQUEUED],
        c[NO_WHOLE],
        c[KEPT],
        c[LEFT],
        c[EVICTED],
        c[POOL_FULL_SEEN],
        c[EVICTED_SEEN],
        c[SWITCHED_BEFORE_FINISH],
        c[SHOWN_WITHOUT_FLUSH],
        mb(ring_used),
        c[NULL_PLACED] as f64 / looked,
        c[NULL_OBJECT] as f64 / looked,
        skips.join(", "),
        shapes,
    ))
}

/// `VICTORY_STANDIN_COPY=1` (off when unset): uploads on the filled path
/// (`VICTORY_GPU_FILLED`) note the print of the memory they are made from
/// (`crate::texture::filled_print`), so that the title's write of a view
/// of a texture with such a copy shows that copy at once
/// ([`AtWrite::FromCopy`]). Without it that never happened: every upload
/// with `VICTORY_GPU_FILLED=1` noted none, and `copy_shows` needs one (0
/// slots made from a filled host copy at the title's write in every run
/// since the rule). The same idea as the switch of that name on
/// agent/blackface (6fc6f776), there measured only bundled with others.
pub(crate) fn copy_rule() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_STANDIN_COPY").is_some_and(|v| v == "1"))
}

/// Whether the switch of a slot noted at submission `number` may happen
/// with `finished` submissions finished: a number is noted (the list went
/// to a submission) and that submission has run. Pure, for testing.
pub(crate) fn switch_ready(number: u64, finished: u64) -> bool {
    number != 0 && number <= finished
}

/// What a making of a title slot that shows a stand-in does with it
/// (`crate::descriptor::host::HostHeap::mirror`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum OnShown {
    /// The title wrote another view of the stand-in's texture: kept.
    Keep,
    /// The pass ([`deferring`]) makes the host copy beside it; the slot
    /// changes over once that copy's upload has run.
    Beside,
    /// Made from its view as before (a table draw, `make_waiting`, a title
    /// write of another texture): the stand-in goes.
    End,
}

/// [`OnShown`] for a making of a slot showing a stand-in: `same`, the view
/// is of the stand-in's texture; `later` and `for_draw` as in `mirror`.
/// Pure, for testing.
pub(crate) fn on_shown(same: bool, later: bool, for_draw: bool, deferring: bool) -> OnShown {
    if !same {
        OnShown::End
    } else if later && !for_draw {
        OnShown::Keep
    } else if for_draw && deferring {
        OnShown::Beside
    } else {
        OnShown::End
    }
}

/// What the title's write of a slot that shows no stand-in does.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum AtWrite {
    /// Made now from the texture's host copy, whose first fill is queued.
    FromCopy,
    /// Made null as before, and a stand-in asked for.
    Ask,
    /// As without the switch (a draw's making, a view the slot is made
    /// from at once, a view of no placed texture, a slot read through a
    /// table lately: `Tabled`).
    AsBefore,
    Tabled,
}

/// [`AtWrite`] for the title's write (`!for_draw`) of a view that is left
/// null for later (`later`): `placed`, a placed texture view; `filled`,
/// its texture has a host copy whose first fill is queued (or one the
/// title does not fill); `tabled`, the slot was read through a table
/// lately. Asked in that order. Pure, for testing.
pub(crate) fn at_write(
    placed: bool,
    later: bool,
    for_draw: bool,
    filled: impl FnOnce() -> bool,
    tabled: impl FnOnce() -> bool,
) -> AtWrite {
    if !placed || !later || for_draw {
        AtWrite::AsBefore
    } else if filled() {
        AtWrite::FromCopy
    } else if tabled() {
        AtWrite::Tabled
    } else {
        AtWrite::Ask
    }
}

/// Slots whose stand-in's show is queued (made, not yet shown or dropped),
/// by handle: the title's record and the frame of its write. The pass
/// leaves such a slot due ([`waiting`]): made now, its descriptor would
/// name a host copy whose upload runs after lists submitted before it.
static WAITING: Mutex<Option<HashMap<u64, (u64, u64)>>> = Mutex::new(None);

/// A show for `handle` stops being waited for after this many frames.
const WAIT_FRAMES: u64 = 30;

fn wait_for(handle: u64, key: u64, frame: u64) {
    let mut waiting = WAITING.lock().unwrap_or_else(|e| e.into_inner());
    let waiting = waiting.get_or_insert_with(HashMap::new);
    if waiting.len() >= 16384 {
        waiting.retain(|_, w| w.1 + WAIT_FRAMES >= frame);
    }
    waiting.insert(handle, (key, frame));
}

/// The show of record `key` at `handle` was applied or dropped.
pub(crate) fn waited(handle: u64, key: u64) {
    let mut waiting = WAITING.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(w) = waiting.as_mut()
        && w.get(&handle).is_some_and(|w| w.0 == key)
    {
        w.remove(&handle);
    }
}

/// Whether slot `handle` has a stand-in's show queued since at most
/// [`WAIT_FRAMES`] frames before `frame`.
pub(crate) fn waiting(handle: u64, frame: u64) -> bool {
    on() && WAITING
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .and_then(|w| w.get(&handle))
        .is_some_and(|w| w.1 + WAIT_FRAMES >= frame)
}

/// A stand-in not seen read in this many frames may be let go for the
/// pool's room (`crate::descriptor::host::HostHeap::standin_finish`); a
/// slot seen read null this soon after counts against it.
pub(crate) const EVICT_FRAMES: u64 = 120;

/// Slots whose stand-in was let go for the pool's room, by handle: the
/// frame it went in.
static EVICTED_AT: Mutex<Option<HashMap<u64, u64>>> = Mutex::new(None);
static ANY_EVICTED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Slot `handle`'s stand-in was let go for the pool's room in `frame`.
pub(crate) fn evicted(handle: u64, frame: u64) {
    let mut at = EVICTED_AT.lock().unwrap_or_else(|e| e.into_inner());
    let at = at.get_or_insert_with(HashMap::new);
    if at.len() >= 16384 {
        at.retain(|_, f| *f + EVICT_FRAMES >= frame);
    }
    at.insert(handle, frame);
    ANY_EVICTED.store(true, Relaxed);
}

/// The title wrote slot `handle` again: what it reads now is no longer
/// the eviction's doing.
pub(crate) fn rewritten(handle: u64) {
    if !ANY_EVICTED.load(Relaxed) {
        return;
    }
    if let Some(at) = EVICTED_AT.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
        at.remove(&handle);
    }
}

/// Of slots `handles` seen read and null in `frame`, those whose stand-in
/// was let go for room within [`EVICT_FRAMES`] frames before: counted
/// ([`EVICTED_SEEN`], must be 0), once each.
pub(crate) fn seen_null(handles: &[u64], frame: u64) {
    if !ANY_EVICTED.load(Relaxed) || handles.is_empty() {
        return;
    }
    let mut at = EVICTED_AT.lock().unwrap_or_else(|e| e.into_inner());
    let Some(at) = at.as_mut() else { return };
    let n = handles
        .iter()
        .filter(|h| at.remove(h).is_some_and(|f| f + EVICT_FRAMES >= frame))
        .count();
    count(EVICTED_SEEN, n as u64);
}

/// The pass started in `frame`: counted once a frame for the per-frame
/// figures (the pass runs about twice a frame).
pub(crate) fn pass_started(frame: u64) {
    static LAST: AtomicU64 = AtomicU64::new(u64::MAX);
    if LAST.swap(frame, Relaxed) != frame {
        count(FRAMES, 1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const BC1: u32 = 71;
    const BC3: u32 = 77;
    const BC7: u32 = 98;
    const RGBA8: u32 = 28;
    const RGBA16F: u32 = 10;

    fn desc(width: u64, height: u32, mips: u32, format: u32) -> TitleDesc {
        TitleDesc { dimension: 3, width, height, layers: 1, mips, format, flags: 0, samples: 1 }
    }

    fn side(s: &TailShape) -> u32 {
        s.width.max(s.height)
    }

    /// The first level's longer side is the largest of 64, 32, 16 and 8
    /// whose chain fits 4 KiB: 64 for BC1, 32 for BC3 and BC7, 16 for
    /// RGBA8 and RGBA16F; the chain goes down to the last level.
    #[test]
    fn stand_ins_start_at_the_largest_side_whose_chain_fits() {
        for (format, want) in [(BC1, 64), (BC3, 32), (BC7, 32), (RGBA8, 16), (RGBA16F, 16)] {
            let s = tail_shape(&desc(2048, 2048, 12, format)).unwrap();
            assert_eq!(side(&s), want, "format {format}");
            assert_eq!(s.first, 11 - want.ilog2(), "format {format}");
            assert_eq!(u32::from(s.levels), 12 - s.first, "format {format}");
            assert_eq!(s.layers, 1);
        }
        // Not square: 32x16 RGBA8 and its chain fit 4 KiB (2,732 bytes),
        // 64x32 does not.
        let s = tail_shape(&desc(256, 128, 9, RGBA8)).unwrap();
        assert_eq!((s.width, s.height, s.first, s.levels), (32, 16, 3, 6));
    }

    /// A texture of one level stands in whole up to 16 KiB; a larger one
    /// has none.
    #[test]
    fn one_level_textures_stand_in_whole_when_small() {
        let s = tail_shape(&desc(64, 32, 1, RGBA8)).unwrap();
        assert_eq!((s.width, s.height, s.levels, s.first), (64, 32, 1, 0));
        let s = tail_shape(&desc(128, 32, 1, RGBA8)).unwrap();
        assert_eq!((s.width, s.levels), (128, 1));
        assert_eq!(tail_shape(&desc(256, 256, 1, RGBA8)), Err(Skip::Big));
        // A chain that stops above the sides: its last level, if small.
        let s = tail_shape(&desc(1024, 1024, 4, BC1)).unwrap();
        assert_eq!((s.width, s.levels, s.first), (128, 1, 3));
        assert_eq!(tail_shape(&desc(4096, 4096, 3, BC1)), Err(Skip::Big));
    }

    /// Cubes and arrays of up to six layers take up to 16 KiB; more layers,
    /// 3D textures, targets, depth and unordered access textures and
    /// multisampled ones have none.
    #[test]
    fn layers_dimensions_and_flags_decide_too() {
        let mut cube = desc(512, 512, 10, BC1);
        cube.layers = 6;
        let s = tail_shape(&cube).unwrap();
        assert_eq!((side(&s), s.layers), (32, 6));
        let mut many = cube;
        many.layers = 7;
        assert_eq!(tail_shape(&many), Err(Skip::Layers));
        let mut three = desc(64, 64, 7, BC1);
        three.dimension = 4;
        assert_eq!(tail_shape(&three), Err(Skip::Dimension));
        for flags in [1, 2, 4] {
            let mut d = desc(64, 64, 7, BC1);
            d.flags = flags;
            assert_eq!(tail_shape(&d), Err(Skip::Flags), "flags {flags}");
        }
        let mut ms = desc(64, 64, 1, RGBA8);
        ms.samples = 4;
        assert_eq!(tail_shape(&ms), Err(Skip::Flags));
        assert_eq!(tail_shape(&desc(64, 64, 7, 0)), Err(Skip::Format));
    }

    /// Chains that are not powers of two halve rounding down; a
    /// block-compressed first level is whole blocks on both sides.
    #[test]
    fn odd_chains_and_block_sides() {
        let s = tail_shape(&desc(1000, 600, 10, RGBA8)).unwrap();
        // 1000 >> 5 = 31, 600 >> 5 = 18: 31x18 down to 1x1 is 2,912 bytes.
        assert_eq!((s.width, s.height, s.first), (31, 18, 5));
        // 256x8 BC1: no level of at most 64 texels is whole blocks tall.
        assert_eq!(tail_shape(&desc(256, 8, 9, BC1)), Err(Skip::Big));
        // 128x32 BC1: 64x16 from level 1.
        let s = tail_shape(&desc(128, 32, 8, BC1)).unwrap();
        assert_eq!((s.width, s.height, s.first), (64, 16, 1));
    }

    /// The bytes of the smallest levels end where the next larger level
    /// laid out after them starts (or at the slice's end).
    #[test]
    fn the_smallest_levels_end_at_the_next_larger() {
        // Linear: smallest first.
        let offsets = [5376, 1280, 256, 0, 0];
        assert_eq!(tail_end(&offsets, 2, 21760), 1280);
        assert_eq!(tail_end(&offsets, 0, 21760), 21760);
        // A tail: its levels share the tail block's offset.
        let tiled = [0x40000, 0x20000, 0x10000, 0, 0, 0, 0];
        assert_eq!(tail_end(&tiled, 3, 0x80000), 0x10000);
        assert_eq!(tail_end(&tiled, 5, 0x80000), 0x10000);
        assert_eq!(tail_end(&tiled, 2, 0x80000), 0x20000);
        assert_eq!(tail_end(&tiled, 9, 0x80000), 0x80000);
    }

    fn shape(n: u32) -> TailShape {
        TailShape { format: BC1, width: 64 >> n, height: 64 >> n, layers: 1, levels: 7 - n as u16, first: n }
    }

    /// Blocks are taken in runs, given back for reuse by shape once the
    /// submissions that may read them have finished, and free stand-ins
    /// are let go for room, oldest shape first.
    #[test]
    fn the_pool_takes_gives_back_and_reuses_by_shape() {
        let mut store: Store<u32> = Store::new(8);
        let a = store.take(2, 1).unwrap();
        let b = store.take(3, 1).unwrap();
        assert_eq!((a, b), (0, 2));
        assert_eq!(store.used(), (5, 8));
        // Given back while submission 10 may read it: not reused before
        // it has finished.
        store.give_back(shape(0), Block { first: a, n: 2, item: 7 }, 10, 0);
        store.settle(9, 0);
        assert!(store.reuse(&shape(0)).is_none());
        store.settle(10, 0);
        assert!(store.reuse(&shape(1)).is_none());
        let again = store.reuse(&shape(0)).unwrap();
        assert_eq!((again.first, again.n, again.item), (0, 2, 7));
        // Still taken while reused.
        assert_eq!(store.used(), (5, 8));
        store.give_back(shape(0), again, 11, 0);
        assert_eq!(store.settle(11, 0), 0);
        // The last three blocks taken: two more fit only where the free
        // one lies, which is let go.
        assert_eq!(store.take(3, 1), Some(5));
        let c = store.take(2, 1).unwrap();
        assert_eq!(c, 0);
        assert!(store.reuse(&shape(0)).is_none());
        assert_eq!(store.used(), (8, 8));
        assert_eq!(store.take(1, 1), None);
        // An aligned run.
        let mut aligned: Store<u32> = Store::new(16);
        aligned.take(1, 1).unwrap();
        assert_eq!(aligned.take(2, 4), Some(4));
        assert_eq!(aligned.take(20, 1), None);
        // Given back at once (never shown).
        aligned.give_back_now(Block { first: 4, n: 2, item: 0 });
        assert_eq!(aligned.used(), (1, 16));
    }

    /// With a rest (`VICTORY_POOL_REST_MS`) a piece given back is not used
    /// again, for its shape or for its blocks, before the rest is over,
    /// though its submissions have finished; and not before they have,
    /// though it has rested.
    #[test]
    fn a_piece_given_back_rests_before_it_is_used_again() {
        let mut store: Store<u32> = Store::new(4);
        let a = store.take(2, 1).unwrap();
        let b = store.take(2, 1).unwrap();
        // Given back at 1,000 ms with a rest of 2,500 ms, while submission
        // 10 may read it.
        store.give_back(shape(0), Block { first: a, n: 2, item: 7 }, 10, 3500);
        assert_eq!(store.waiting(), (1, 2));
        // Its submission has finished, its rest is not over: it is not
        // reused, and its blocks are not let go for another shape.
        assert_eq!(store.settle(10, 3499), 0);
        assert!(store.reuse(&shape(0)).is_none());
        assert_eq!(store.take(1, 1), None);
        assert_eq!(store.used(), (4, 4));
        // A second one, read by submission 12.
        store.give_back(shape(1), Block { first: b, n: 2, item: 8 }, 12, 3600);
        // Both rests are over, submission 12 has not finished: the first
        // is free, the second waits as it did without a rest.
        assert_eq!(store.settle(11, 4000), 1);
        assert_eq!(store.waiting(), (1, 2));
        assert!(store.reuse(&shape(1)).is_none());
        let again = store.reuse(&shape(0)).unwrap();
        assert_eq!((again.first, again.item), (a, 7));
        assert_eq!(store.settle(12, 4000), 1);
        assert_eq!(store.waiting(), (0, 0));
        assert!(store.reuse(&shape(1)).is_some());
        // No rest (the switch unset): free with the submission, whatever
        // the clock says, and not counted as rested.
        store.give_back(shape(0), again, 13, 0);
        assert_eq!(store.settle(13, 0), 0);
        assert!(store.reuse(&shape(0)).is_some());
    }

    /// The ring takes spans in order, wraps to its start, and frees the
    /// spans of submissions that have finished, never a span of the open
    /// list.
    #[test]
    fn the_ring_wraps_and_frees_by_submission() {
        let mut ring = Ring::new(4096);
        assert_eq!(ring.take(1000, 512), Some(0));
        assert_eq!(ring.take(1000, 512), Some(1024));
        ring.close(5);
        assert_eq!(ring.take(1500, 512), Some(2048));
        // Submission 5 has not finished: nothing is freed.
        ring.settle(4);
        assert_eq!(ring.used(), 3500);
        // Submission 5 has not finished: no room at the start.
        let mut held = Ring::new(4096);
        held.take(3000, 512).unwrap();
        held.close(5);
        held.settle(4);
        assert_eq!(held.take(2000, 512), None);
        held.settle(5);
        assert_eq!(held.take(2000, 512), Some(0));
        // Wrapped: room only up to the oldest span.
        assert_eq!(ring.take(600, 512), None);
        assert_eq!(ring.used(), 3500);
        ring.close(6);
        ring.settle(5);
        assert_eq!(ring.used(), 1500);
        assert_eq!(ring.take(1500, 512), Some(0));
        assert_eq!(ring.take(600, 512), None);
        assert_eq!(ring.take(500, 512), Some(1536));
        assert_eq!(ring.take(0, 512), None);
        assert_eq!(ring.take(5000, 512), None);
    }

    /// A switch is ready only once its list went to a submission and that
    /// submission has finished.
    #[test]
    fn switches_wait_for_their_submission() {
        assert!(!switch_ready(0, 100));
        assert!(!switch_ready(8, 7));
        assert!(switch_ready(8, 8));
        assert!(switch_ready(3, 8));
    }

    /// A stand-in is shown once every submission before the one with its
    /// fill has finished (that one may be running: its stand-in list runs
    /// first), never before its list went to a submission; the others
    /// wait with their numbers, in order.
    #[test]
    fn shows_wait_for_the_submissions_before_their_fill() {
        assert!(!show_ready(0, 100));
        assert!(show_ready(8, 7));
        assert!(!show_ready(9, 7));
        assert!(show_ready(3, 7));
        let pending = vec![("a", 7), ("b", 9), ("c", 8), ("d", 12), ("e", 0)];
        let (now, rest) = split_ready(pending, |n| show_ready(n, 7));
        assert_eq!(now, ["a", "c"]);
        assert_eq!(rest, [("b", 9), ("d", 12), ("e", 0)]);
        // GPU-filled textures switch once their copy's submission finished.
        let (now, rest) = split_ready(vec![(1usize, 5), (2, 6), (3, 0)], |n| switch_ready(n, 5));
        assert_eq!(now, [1]);
        assert_eq!(rest, [(2, 6), (3, 0)]);
    }

    /// A slot seen read null soon after its stand-in was let go for room is
    /// counted once; not after `EVICT_FRAMES`, nor once the title wrote it
    /// again.
    #[test]
    fn slots_read_null_after_their_eviction_are_counted() {
        let before = COUNTS[EVICTED_SEEN].load(Relaxed);
        evicted(0xe000, 100);
        evicted(0xe010, 100);
        evicted(0xe020, 100);
        rewritten(0xe010);
        seen_null(&[0xe000, 0xe010, 0xe030], 220);
        seen_null(&[0xe000], 221);
        seen_null(&[0xe020], 221);
        assert_eq!(COUNTS[EVICTED_SEEN].load(Relaxed) - before, 1);
    }

    /// A slot showing a stand-in keeps it on a title write of another view
    /// of its texture, has the host copy made beside it by the pass, and
    /// loses it to any other making.
    #[test]
    fn a_shown_stand_in_is_kept_served_beside_or_ended() {
        // The title's write: later, not for a draw.
        assert_eq!(on_shown(true, true, false, false), OnShown::Keep);
        assert_eq!(on_shown(false, true, false, false), OnShown::End);
        // The pass.
        assert_eq!(on_shown(true, false, true, true), OnShown::Beside);
        assert_eq!(on_shown(false, false, true, true), OnShown::End);
        // A table draw or `make_waiting`: made whole at once, as before.
        assert_eq!(on_shown(true, false, true, false), OnShown::End);
        // A view made at once at the write (not left for later).
        assert_eq!(on_shown(true, false, false, false), OnShown::End);
    }

    /// The title's write: a filled host copy first, then a slot read
    /// through a table, else a stand-in; draws and views not left for
    /// later as before, the texture not asked about.
    #[test]
    fn the_write_shows_a_filled_copy_or_asks_for_a_stand_in() {
        let no = || -> bool { panic!("not asked") };
        assert_eq!(at_write(true, true, false, || true, no), AtWrite::FromCopy);
        assert_eq!(at_write(true, true, false, || false, || true), AtWrite::Tabled);
        assert_eq!(at_write(true, true, false, || false, || false), AtWrite::Ask);
        assert_eq!(at_write(false, true, false, no, no), AtWrite::AsBefore);
        assert_eq!(at_write(true, false, false, no, no), AtWrite::AsBefore);
        assert_eq!(at_write(true, true, true, no, no), AtWrite::AsBefore);
    }

    /// A queued show is waited for until it is applied or dropped (for its
    /// own record only), or for at most `WAIT_FRAMES` frames.
    #[test]
    fn queued_shows_are_waited_for_a_while() {
        // `waiting` answers only with the switch on; the map itself here.
        let get = |handle: u64, frame: u64| {
            WAITING
                .lock()
                .unwrap()
                .as_ref()
                .and_then(|w| w.get(&handle))
                .is_some_and(|w| w.1 + WAIT_FRAMES >= frame)
        };
        let handle = 0xdead_0000;
        wait_for(handle, 5, 100);
        assert!(get(handle, 100));
        assert!(get(handle, 130));
        assert!(!get(handle, 131));
        // Another record's show leaves it.
        waited(handle, 6);
        assert!(get(handle, 101));
        waited(handle, 5);
        assert!(!get(handle, 101));
    }
}
