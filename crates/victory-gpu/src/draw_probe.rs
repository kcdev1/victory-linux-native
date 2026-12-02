//! Which draw paints what (diagnostics builds; off unless one of the two
//! switches below is set, and only in captured frames: `VICTORY_CAPTURE`
//! with `VICTORY_CAPTURE_FRAMES` or the other ways of naming frames).
//!
//! The frame listings (`frame-<n>-ops.txt`) say what each draw binds, but
//! not what it put on the screen: every G-buffer draw of the title's
//! GPU-driven passes is an indirect call whose group counts the card
//! writes, and whose instances a culling program keeps or drops on the
//! card. An object that shows where it should not (or not where it should)
//! cannot be tied to a draw from them. These two probes do that for any
//! draw of any pass:
//!
//! - `VICTORY_PROBE_SAMPLES=1`: each draw of a captured frame is wrapped in
//!   an occlusion query; its line says how many samples passed the depth
//!   and stencil tests (0: the draw put nothing on the screen: its
//!   instances were culled on the card, it has no groups, or everything it
//!   drew failed the depth or stencil test).
//! - `VICTORY_PROBE_BOX=<x0>,<y0>,<x1>,<y1>[,<rows>][:<slot>]` (texels of
//!   the render target's mip that the view writes, `<rows>` 1 to 32, 8 by
//!   default, `<slot>` the title's render target slot, 0 by default): right
//!   before and right after each draw of a captured frame whose slot
//!   `<slot>` holds a single-sample 2D texture covering the box, `<rows>`
//!   rows evenly spaced in the box are copied to read-back memory (host
//!   memory, not the card's) from the subresource the view writes (its mip,
//!   its first slice and plane: a 2D array view whose draws pick their
//!   slice are read at the first one only). Each draw's line says how many
//!   of the rows' texels it changed, how many it still owns at its list's
//!   last probed draw on that subresource (no later draw changed them, nor
//!   anything between the probed draws), and how many something that is
//!   not a probed draw changed since the previous probed draw of the list
//!   there (`between`: a clear, a copy or resolve, a dispatch, one of our
//!   own passes, or a draw with the texture in another slot). Writes after
//!   the list's last probed draw are not seen.
//!
//! - `VICTORY_PROBE_STATS=1`: each draw of a captured frame is also
//!   wrapped in a pipeline statistics query (beside the occlusion query of
//!   `VICTORY_PROBE_SAMPLES`, which it does not need), so that a draw that
//!   put nothing on the screen says where it was lost: primitives that
//!   reached clipping (`clip <in>`), primitives clipping let through
//!   (`<out>`), pixel shader invocations (`ps`), and a verdict
//!   ([`lost_at`]). vkd3d-proton gives the plain D3D12 statistics (no mesh
//!   or amplification shader invocations: `MeshShaderPipelineStatsSupported`
//!   is FALSE there), from Vulkan's `VK_QUERY_TYPE_PIPELINE_STATISTICS`.
//!   Their results are copied when the list closes ([`list_closing`]),
//!   not after each draw (vkd3d-proton makes the card wait for each such
//!   copy); a draw whose list never closed reads `stats unresolved`.
//!   `drawn-uncounted` (samples passed, the clipper counted nothing) means
//!   the driver does not count that pipeline's primitives: then `no-prims`
//!   of the same pipelines is no evidence.
//!
//! - `VICTORY_PROBE_DRAW=<shader hash>[+<shader hash>...][,s<slot>+<dword>=<bytes>]`
//!   limits these probes to matching draws. The optional binding matches a
//!   buffer view of the given size at a particular descriptor-table entry.
//!   `VICTORY_LIST_FRAMES` can select additional recording frames without
//!   saving those presents. The probe reports the submission and changed
//!   horizontal intervals for each sampled row.
//!
//! - `VICTORY_PROBE_LIST_TARGET=0x<guest address>[,<draws per sample>]` with `VICTORY_PROBE_BOX`
//!   samples the named target at its first draw in each command list and
//!   at the list's close. The optional interval adds samples between draws.
//!   It uses the `mem=` address from the ops listing.
//!   List probes cover the selected recording frames and report the stable
//!   list recording ID. This mode replaces individual draw probes.
//! - `VICTORY_PROBE_POINTS=x,y;x,y` prints the before and after bytes at
//!   points on the rows the box already samples, in either selective mode.
//! - `VICTORY_PROBE_UAV=0x<guest address>` samples a bound 2D texture
//!   before and after compute dispatches that can write it.
//! - `VICTORY_PROBE_SRV=s<slot>+<dword>,...` samples the box and points in
//!   selected 2D texture inputs immediately before each filtered draw.
//!   Coordinates are in each view's most detailed available mip.
//!
//! Once the lists have run (two presents after the frame at the earliest),
//! `frame-<n>-probe.txt` in the capture folder holds one line per probed
//! draw, in the order recorded per list:
//! `op <op> list <list> samples <s> box changed <c> owned <o> of <m> between <b> [<what>]`
//! (with `VICTORY_PROBE_STATS=1`, `stats clip <in> <out> ps <p> <verdict>`
//! before the brackets)
//! (`<op>` the number at the head of the draw's entry in `frame-<n>-ops.txt`,
//! not a line number; `-` where a value was not taken; `box off` for a draw
//! whose slot is not one the box is read from), and the log one line per
//! frame: draws probed, draws that passed samples, draws that changed the
//! box, draws that saw writes between, draws off the box's target, and the
//! five draws that own the most of it. What is left out (no query, no
//! room, a list that never ran) is said in both.
//!
//! The cost is only in captured frames: a query and up to 2 x `<rows>`
//! small copies per draw, with the barriers around them (the frame's
//! render passes are split at each draw).

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;

use crate::host::HostList;
use crate::object::This;

/// A draw's render target slot, by the title's slot index (as the title
/// set the handles): the title resource and its view's description, or
/// `None` for a slot without a host copy.
pub(crate) type Slot = Option<(usize, Option<D3D12_RENDER_TARGET_VIEW_DESC>)>;

/// The box of `VICTORY_PROBE_BOX`, in texels of the render target.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ProbeBox {
    pub x0: u32,
    pub y0: u32,
    pub x1: u32,
    pub y1: u32,
    pub rows: u32,
    pub target: usize,
}

impl ProbeBox {
    /// The rows copied: `rows` lines evenly spaced in the box, each in the
    /// middle of its band.
    pub(crate) fn lines(&self) -> Vec<u32> {
        let h = self.y1 - self.y0;
        let n = self.rows.min(h);
        (0..n).map(|k| self.y0 + ((2 * k + 1) * h) / (2 * n)).collect()
    }
}

/// [`ProbeBox`] from the switch's value; `None` (with the reason) for one
/// that is not of the form, empty, or of more than 4096 texels a row.
pub(crate) fn parse_box(value: &str) -> Result<ProbeBox, &'static str> {
    let value = value.trim();
    let (numbers, target) = match value.split_once(':') {
        Some((n, t)) => (n, t.trim().parse::<usize>().map_err(|_| "the slot is not a number")?),
        None => (value, 0),
    };
    let n: Vec<u32> = numbers
        .split(',')
        .map(|w| w.trim().parse::<u32>())
        .collect::<Result<_, _>>()
        .map_err(|_| "expects <x0>,<y0>,<x1>,<y1>[,<rows>][:<slot>]")?;
    let (x0, y0, x1, y1, rows) = match *n.as_slice() {
        [x0, y0, x1, y1] => (x0, y0, x1, y1, 8),
        [x0, y0, x1, y1, rows] => (x0, y0, x1, y1, rows),
        _ => return Err("expects <x0>,<y0>,<x1>,<y1>[,<rows>][:<slot>]"),
    };
    if x1 <= x0 || y1 <= y0 {
        return Err("the box is empty");
    }
    if x1 - x0 > 4096 {
        return Err("the box is wider than 4096 texels");
    }
    if !(1..=32).contains(&rows) {
        return Err("rows must be 1 to 32");
    }
    Ok(ProbeBox { x0, y0, x1, y1, rows, target })
}

fn probe_box() -> Option<ProbeBox> {
    static BOX: std::sync::OnceLock<Option<ProbeBox>> = std::sync::OnceLock::new();
    *BOX.get_or_init(|| {
        crate::capture::folder()?;
        let value = std::env::var("VICTORY_PROBE_BOX").ok()?;
        match parse_box(&value) {
            Ok(b) => {
                tracing::info!(?b, "VICTORY_PROBE_BOX: sampling these rows on selected recording frames");
                Some(b)
            }
            Err(why) => {
                tracing::warn!(value, "VICTORY_PROBE_BOX not used: {why}");
                None
            }
        }
    })
}

fn points() -> &'static [(u32, u32)] {
    static POINTS: std::sync::OnceLock<Vec<(u32, u32)>> = std::sync::OnceLock::new();
    POINTS.get_or_init(|| {
        let Ok(value) = std::env::var("VICTORY_PROBE_POINTS") else { return Vec::new() };
        let Some(b) = probe_box() else { return Vec::new() };
        let rows = b.lines();
        let parsed: Option<Vec<_>> = value.split(';').map(|pair| {
            let (x, y) = pair.split_once(',')?;
            let (x, y) = (x.trim().parse().ok()?, y.trim().parse().ok()?);
            ((b.x0..b.x1).contains(&x) && rows.contains(&y)).then_some((x, y))
        }).collect();
        if let Some(parsed) = parsed.filter(|p| p.len() <= 32) {
            parsed
        } else {
            tracing::warn!("VICTORY_PROBE_POINTS expects up to 32 x,y pairs separated by semicolons, on sampled rows");
            Vec::new()
        }
    })
}

fn stats_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        crate::capture::folder().is_some() && std::env::var("VICTORY_PROBE_STATS").is_ok_and(|v| v.trim() == "1")
    })
}

fn samples_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        crate::capture::folder().is_some() && std::env::var("VICTORY_PROBE_SAMPLES").is_ok_and(|v| v.trim() == "1")
    })
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) struct DrawFilter {
    pub hashes: Vec<String>,
    pub binding: Option<(u8, u32, u64)>,
}

fn parse_filter(value: &str) -> Option<DrawFilter> {
    let value = value.trim();
    let (hashes, binding) = value.split_once(',').map_or((value, None), |(h, b)| (h, Some(b)));
    let hashes = hashes.split('+').map(str::trim).map(|hash| {
        (!hash.is_empty() && hash.len() <= 16 && hash.bytes().all(|b| b.is_ascii_hexdigit()))
            .then(|| hash.to_ascii_lowercase())
    }).collect::<Option<Vec<_>>>()?;
    let binding = if let Some(binding) = binding {
        let (label, bytes) = binding.trim().strip_prefix('s')?.split_once('=')?;
        let (slot, dword) = label.split_once('+')?;
        let bytes = bytes.parse().ok().filter(|&n| n > 0)?;
        Some((slot.parse().ok()?, dword.parse().ok()?, bytes))
    } else {
        None
    };
    Some(DrawFilter { hashes, binding })
}

pub(crate) fn filter() -> Result<Option<&'static DrawFilter>, ()> {
    static FILTER: std::sync::OnceLock<Result<Option<DrawFilter>, ()>> = std::sync::OnceLock::new();
    match FILTER.get_or_init(|| {
        let Some(value) = std::env::var_os("VICTORY_PROBE_DRAW") else { return Ok(None) };
        let Some(filter) = value.to_str().and_then(parse_filter) else {
            tracing::warn!(?value, "VICTORY_PROBE_DRAW expects hash[+hash...][,s<slot>+<dword>=<bytes>]; probes disabled");
            return Err(());
        };
        tracing::info!(?filter, "VICTORY_PROBE_DRAW: probing only matching draws");
        Ok(Some(filter))
    }) {
        Ok(filter) => Ok(filter.as_ref()),
        Err(()) => Err(()),
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ListTarget {
    address: usize,
    interval: Option<u32>,
}

fn parse_list_target(value: &str) -> Option<ListTarget> {
    let (address, interval) = match value.trim().split_once(',') {
        Some((address, interval)) => (address, Some(interval.trim().parse().ok().filter(|&n| n > 0)?)),
        None => (value.trim(), None),
    };
    let address = usize::from_str_radix(address.trim().strip_prefix("0x")?, 16).ok().filter(|&v| v != 0)?;
    Some(ListTarget { address, interval })
}

pub(crate) fn list_target() -> Result<Option<ListTarget>, ()> {
    static TARGET: std::sync::OnceLock<Result<Option<ListTarget>, ()>> = std::sync::OnceLock::new();
    *TARGET.get_or_init(|| {
        let Some(value) = std::env::var_os("VICTORY_PROBE_LIST_TARGET") else { return Ok(None) };
        let Some(target) = value.to_str().and_then(parse_list_target) else {
            tracing::warn!(?value, "VICTORY_PROBE_LIST_TARGET expects 0x<address>[,<draws per sample>]; probes disabled");
            return Err(());
        };
        if probe_box().is_none() {
            tracing::warn!("VICTORY_PROBE_LIST_TARGET needs VICTORY_PROBE_BOX; probes disabled");
            return Err(());
        }
        tracing::info!(address = format_args!("{:#x}", target.address), interval = ?target.interval, "VICTORY_PROBE_LIST_TARGET: probing command lists");
        Ok(Some(target))
    })
}

pub(crate) fn uav_target() -> Option<usize> {
    static TARGET: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    *TARGET.get_or_init(|| {
        let value = std::env::var("VICTORY_PROBE_UAV").ok()?;
        let address = usize::from_str_radix(value.trim().strip_prefix("0x")?, 16).ok()?;
        (address != 0).then_some(address)
    })
}

pub(crate) fn source_bindings() -> &'static [(u8, u32)] {
    static SOURCES: std::sync::OnceLock<Vec<(u8, u32)>> = std::sync::OnceLock::new();
    SOURCES.get_or_init(|| {
        let Ok(value) = std::env::var("VICTORY_PROBE_SRV") else { return Vec::new() };
        let bindings: Option<Vec<_>> = value.split(',').map(|binding| {
            let (slot, dword) = binding.trim().strip_prefix('s')?.split_once('+')?;
            Some((slot.parse().ok()?, dword.parse().ok()?))
        }).collect();
        match bindings.filter(|bindings| bindings.len() <= 32) {
            Some(mut bindings) if !points().is_empty() => {
                bindings.sort_unstable();
                bindings.dedup();
                bindings
            }
            _ => {
                tracing::warn!("VICTORY_PROBE_SRV expects up to 32 s<slot>+<dword> bindings and needs VICTORY_PROBE_POINTS");
                Vec::new()
            }
        }
    })
}

/// Whether the frame being built is probed.
pub(crate) fn now() -> bool {
    if !samples_on() && !stats_on() && probe_box().is_none() {
        return false;
    }
    let selective = match list_target() {
        Ok(Some(_)) => true,
        Ok(None) => match filter() {
            Ok(filter) => filter.is_some() || uav_target().is_some(),
            Err(()) => return false,
        },
        Err(()) => return false,
    };
    let frame = crate::queue::presented() + 1;
    crate::capture::listed(frame) || selective && crate::capture::ops_requested(frame)
}

/// Queries a frame takes at most.
const QUERIES: u32 = 16384;
/// Bytes of one pipeline statistics result.
const STATS_BYTES: u64 = std::mem::size_of::<D3D12_QUERY_DATA_PIPELINE_STATISTICS>() as u64;
/// Bytes of one read-back buffer of rows; a frame makes them as it needs.
const CHUNK: u64 = 16 << 20;
/// Read-back bytes a frame's rows take at most (host memory, not the
/// card's): about 5,400 draws of 2 x 8 rows of 768 texels of 4 bytes.
const ROW_BYTES: u64 = 256 << 20;
/// Presents after its frame at which a frame whose lists have not all run
/// is written with what ran.
const WAIT: u64 = 8;
/// Key of [`HostList::first_use`] that marks a list's first probe since
/// its reset.
const FIRST_USE: usize = usize::MAX - 0x7a;

/// Where a copied row lies: which of the frame's read-back buffers, and
/// the offset in it.
#[derive(Clone, Copy)]
struct Loc {
    chunk: usize,
    offset: u64,
}

/// One draw's copied rows, before and after it.
struct Rows {
    resource: usize,
    subresource: u32,
    before: Vec<Loc>,
    after: Vec<Loc>,
    /// Bytes of one row (texels times texel size).
    bytes: usize,
    texel: usize,
}

/// A probed draw.
struct Probed {
    list: usize,
    /// The recording of its list (a new one after each reset).
    recording: u64,
    op: Option<u64>,
    why: String,
    submitted: Arc<AtomicU64>,
    query: Option<u32>,
    /// Its pipeline statistics query (`VICTORY_PROBE_STATS`), and whether
    /// its result was resolved when its list closed ([`list_closing`]).
    stats: Option<u32>,
    resolved: bool,
    rows: Option<Rows>,
    sources: Vec<SourceRows>,
    /// Its slot is not one the box is read from.
    off: bool,
}

/// The probes of one frame.
struct Frame {
    frame: u64,
    /// The query results (with a query heap).
    results: Option<ID3D12Resource>,
    heap: Option<ID3D12QueryHeap>,
    queries: u32,
    /// The pipeline statistics queries and their results, and how many
    /// were begun (`VICTORY_PROBE_STATS`).
    stats: Option<(ID3D12QueryHeap, ID3D12Resource)>,
    stats_used: u32,
    /// The rows' read-back buffers, made as they fill, and the bytes used
    /// in the last one.
    chunks: Vec<ID3D12Resource>,
    used: u64,
    draws: Vec<Probed>,
    /// Draws not counted for want of queries.
    no_query: u64,
    /// Draws whose rows were not taken for want of room.
    no_room: u64,
}

impl Frame {
    /// Bytes of the rows taken.
    fn row_bytes(&self) -> u64 {
        match self.chunks.len() {
            0 => 0,
            n => (n as u64 - 1) * CHUNK + self.used,
        }
    }
}

struct Recording {
    id: u64,
    submitted: Arc<AtomicU64>,
}

#[derive(Default)]
struct State {
    frames: Vec<Frame>,
    /// Each list's current recording (renewed at its first probe after a
    /// reset).
    recordings: std::collections::HashMap<usize, Recording>,
    next_recording: u64,
    /// Each list's statistics queries ended and not yet resolved (frame,
    /// query), resolved as it closes ([`list_closing`]).
    unresolved: std::collections::HashMap<usize, Vec<(u64, u32)>>,
}

static STATE: std::sync::LazyLock<std::sync::Mutex<State>> = std::sync::LazyLock::new(Default::default);

/// The rows [`before`] took for a draw, and what from.
struct Taken {
    resource: usize,
    subresource: u32,
    rows: Vec<Loc>,
}

/// What [`before`] took for a draw, for [`after`].
pub(crate) struct Pending {
    frame: u64,
    query: Option<u32>,
    stats: Option<u32>,
    before: Option<Taken>,
    sources: Vec<SourceRows>,
    off: bool,
}

pub(crate) struct Source {
    pub binding: (u8, u32),
    pub resource: usize,
    pub desc: Option<[u32; 10]>,
}

struct SourceRows {
    binding: (u8, u32),
    memory: Option<usize>,
    format: DXGI_FORMAT,
    rows: Vec<Loc>,
    bytes: usize,
    texel: usize,
}

/// The box at a target's first draw, held until the list closes.
pub(crate) struct ListPending {
    frame: u64,
    copy: Arc<crate::resource::HostTexture>,
    width: u32,
    before: Taken,
    /// Zero-based indices of draws to this target within this list.
    sampled: u32,
    draws: u32,
}

fn readback(device: &ID3D12Device, bytes: u64) -> Option<ID3D12Resource> {
    let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: bytes,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        ..Default::default()
    };
    let mut back: Option<ID3D12Resource> = None;
    // SAFETY: plain creation.
    unsafe { device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COPY_DEST, None, &mut back) }
        .ok()?;
    back
}

/// The frame's probes, made at its first probe.
fn frame_of(state: &mut State, frame: u64) -> Option<&mut Frame> {
    if let Some(i) = state.frames.iter().position(|f| f.frame == frame) {
        return Some(&mut state.frames[i]);
    }
    let device = &crate::host::host()?.device;
    let per_draw = list_target().ok().flatten().is_none();
    let (heap, results) = if per_draw && samples_on() {
        let mut heap: Option<ID3D12QueryHeap> = None;
        // SAFETY: plain creation.
        let made = unsafe {
            device.CreateQueryHeap(
                &D3D12_QUERY_HEAP_DESC { Type: D3D12_QUERY_HEAP_TYPE_OCCLUSION, Count: QUERIES, NodeMask: 0 },
                &mut heap,
            )
        };
        let results = readback(device, u64::from(QUERIES) * 8);
        if made.is_err() || heap.is_none() || results.is_none() {
            tracing::info!(frame, "VICTORY_PROBE_SAMPLES: no query heap; samples are not counted in frame {frame}");
            (None, None)
        } else {
            (heap, results)
        }
    } else {
        (None, None)
    };
    let stats = if per_draw && stats_on() {
        let mut heap: Option<ID3D12QueryHeap> = None;
        // SAFETY: plain creation.
        let made = unsafe {
            device.CreateQueryHeap(
                &D3D12_QUERY_HEAP_DESC { Type: D3D12_QUERY_HEAP_TYPE_PIPELINE_STATISTICS, Count: QUERIES, NodeMask: 0 },
                &mut heap,
            )
        };
        match (made, heap, readback(device, u64::from(QUERIES) * STATS_BYTES)) {
            (Ok(()), Some(heap), Some(results)) => Some((heap, results)),
            _ => {
                tracing::info!(frame, "VICTORY_PROBE_STATS: no query heap; statistics are not taken in frame {frame}");
                None
            }
        }
    } else {
        None
    };
    state.frames.push(Frame {
        frame,
        results,
        heap,
        queries: 0,
        stats,
        stats_used: 0,
        chunks: Vec::new(),
        used: 0,
        draws: Vec::new(),
        no_query: 0,
        no_room: 0,
    });
    state.frames.last_mut()
}

/// The list's current recording, renewed at its first probe after a reset;
/// its submission is noted when the list is submitted.
fn recording(state: &mut State, list: &HostList) -> (u64, Arc<AtomicU64>) {
    let key = std::ptr::from_ref(list) as usize;
    if list.first_use(FIRST_USE) || !state.recordings.contains_key(&key) {
        // Queries of a recording that never closed stay unresolved.
        state.unresolved.remove(&key);
        state.next_recording += 1;
        let submitted = Arc::new(AtomicU64::new(0));
        {
            let submitted = submitted.clone();
            list.defer_host(move || {
                let _ = submitted.compare_exchange(0, crate::host::started(), Ordering::AcqRel, Ordering::Acquire);
            });
        }
        state.recordings.insert(key, Recording { id: state.next_recording, submitted });
    }
    let r = &state.recordings[&key];
    (r.id, r.submitted.clone())
}

/// The subresource a render target view writes (`D3D12CalcSubresource` of
/// its mip, first slice and plane) in a texture of `mips` mips and `slices`
/// slices; `None` outside the texture.
pub(crate) fn subresource(mip: u32, slice: u32, plane: u32, mips: u32, slices: u32) -> Option<u32> {
    (mip < mips && slice < slices).then(|| mip + slice * mips + plane * mips * slices)
}

/// The view's mip, first slice and plane: all zero without a description;
/// `None` for a view that is not of a 2D texture or a 2D array.
fn view_place(desc: Option<&D3D12_RENDER_TARGET_VIEW_DESC>) -> Option<(u32, u32, u32)> {
    let Some(d) = desc else {
        return Some((0, 0, 0));
    };
    // SAFETY: the union member the view's dimension names.
    unsafe {
        match d.ViewDimension {
            D3D12_RTV_DIMENSION_TEXTURE2D => Some((d.Anonymous.Texture2D.MipSlice, 0, d.Anonymous.Texture2D.PlaneSlice)),
            D3D12_RTV_DIMENSION_TEXTURE2DARRAY => {
                let a = d.Anonymous.Texture2DArray;
                Some((a.MipSlice, a.FirstArraySlice, a.PlaneSlice))
            }
            _ => None,
        }
    }
}

/// What the box is read from in a draw: the slot's resource, its host
/// texture, the subresource its view writes and that mip's width; `None`
/// for a slot that is absent, has no host copy, is not a single-sample 2D
/// texture, or whose mip does not cover the box.
fn target_of(slots: &[Slot], b: &ProbeBox) -> Option<(usize, &'static ID3D12Resource, u32, u32)> {
    let (resource, desc) = slots.get(b.target).copied().flatten()?;
    let texture = crate::resource::host_resource(resource as This)?;
    // SAFETY: a live resource.
    let d = unsafe { texture.GetDesc() };
    if d.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D || d.SampleDesc.Count > 1 {
        return None;
    }
    let (mip, slice, plane) = view_place(desc.as_ref())?;
    let sub = subresource(mip, slice, plane, u32::from(d.MipLevels.max(1)), u32::from(d.DepthOrArraySize.max(1)))?;
    let width = (d.Width >> mip).max(1);
    let height = (d.Height >> mip).max(1);
    (width >= u64::from(b.x1) && height >= b.y1).then_some((resource, texture, sub, width as u32))
}

/// Room for `bytes` in the frame's read-back buffers (a new one when the
/// last is full): where, or `None` past [`ROW_BYTES`].
fn room(f: &mut Frame, bytes: u64) -> Option<Loc> {
    if bytes > CHUNK {
        return None;
    }
    if f.chunks.is_empty() || f.used + bytes > CHUNK {
        if (f.chunks.len() as u64 + 1) * CHUNK > ROW_BYTES {
            return None;
        }
        let device = &crate::host::host()?.device;
        f.chunks.push(readback(device, CHUNK)?);
        f.used = 0;
    }
    let at = Loc { chunk: f.chunks.len() - 1, offset: f.used };
    f.used += bytes;
    Some(at)
}

/// Copies the box's rows of subresource `sub` (of width `width`) of
/// `texture` into the frame's read-back memory: where each row lies, the
/// bytes of a row and of a texel; `None` without room.
fn copy_rows(
    list: &HostList,
    f: &mut Frame,
    texture: &ID3D12Resource,
    sub: u32,
    width: u32,
    b: &ProbeBox,
    state: D3D12_RESOURCE_STATES,
) -> Option<(Vec<Loc>, usize, usize)> {
    // SAFETY: a live resource.
    let d = unsafe { texture.GetDesc() };
    let device = &crate::host::host()?.device;
    let mut whole = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
    let mut row_bytes = 0u64;
    // SAFETY: plain query.
    unsafe { device.GetCopyableFootprints(&d, sub, 1, 0, Some(&mut whole), None, Some(&mut row_bytes), None) };
    if row_bytes == 0 || !row_bytes.is_multiple_of(u64::from(width)) {
        return None;
    }
    let texel = (row_bytes / u64::from(width)) as usize;
    let bytes = (b.x1 - b.x0) as usize * texel;
    let pitch = (bytes as u64).next_multiple_of(u64::from(D3D12_TEXTURE_DATA_PITCH_ALIGNMENT));
    let step = pitch.next_multiple_of(u64::from(D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT));
    let lines = b.lines();
    let at = room(f, step * lines.len() as u64)?;
    let back = &f.chunks[at.chunk];
    let mut offsets = Vec::with_capacity(lines.len());
    // SAFETY: an open list with the texture in `state`. Only the view's
    // subresource moves for the copy, and the list keeps the read-back buffer.
    unsafe {
        let l = &list.list;
        if state != D3D12_RESOURCE_STATE_COPY_SOURCE {
            l.ResourceBarrier(&[one_transition(texture, sub, state, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
        }
        for (k, &y) in lines.iter().enumerate() {
            let offset = at.offset + k as u64 * step;
            let to = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(back),
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                        Offset: offset,
                        Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                            Format: whole.Footprint.Format,
                            Width: b.x1 - b.x0,
                            Height: 1,
                            Depth: 1,
                            RowPitch: pitch as u32,
                        },
                    },
                },
            };
            let from = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(texture),
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: sub },
            };
            let area = D3D12_BOX { left: b.x0, top: y, front: 0, right: b.x1, bottom: y + 1, back: 1 };
            l.CopyTextureRegion(&to, 0, 0, 0, &from, Some(&area));
            offsets.push(Loc { chunk: at.chunk, offset });
        }
        if state != D3D12_RESOURCE_STATE_COPY_SOURCE {
            l.ResourceBarrier(&[one_transition(texture, sub, D3D12_RESOURCE_STATE_COPY_SOURCE, state)]);
        }
    }
    list.keep(back);
    Some((offsets, bytes, texel))
}

/// The target state before and after a draw (`crate::list::ensure_state`).
fn draw_target_state(texture: &ID3D12Resource) -> D3D12_RESOURCE_STATES {
    D3D12_RESOURCE_STATES(crate::host::legal_state(texture, D3D12_RESOURCE_STATE_RENDER_TARGET.0 as u32) as i32)
}

fn copy_source(list: &HostList, frame: &mut Frame, source: Source, b: &ProbeBox) -> Option<SourceRows> {
    let resource = source.resource as This;
    let copy = crate::resource::host_copy_made(resource)?;
    let state = list.probe_texture_state(&copy)?;
    // SAFETY: a held host texture and a view with its union member selected by its dimension.
    let d = unsafe { copy.texture.GetDesc() };
    if !state.contains(D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE)
        || d.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D
        || d.SampleDesc.Count != 1
        || d.Flags.contains(D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL)
        // The box copies individual texels of a single-plane, unpacked format.
        || !matches!(d.Format.0, 1..=65 | 67 | 85..=93 | 115)
    {
        return None;
    }
    let (mip, slice, plane, format) = match source.desc.as_ref().map(crate::descriptor::host::srv_desc) {
        None => (0, 0, 0, d.Format),
        Some(desc) if desc.ViewDimension == D3D12_SRV_DIMENSION_TEXTURE2D => {
            let view = unsafe { desc.Anonymous.Texture2D };
            (view.MostDetailedMip, 0, view.PlaneSlice, desc.Format)
        }
        Some(desc) if desc.ViewDimension == D3D12_SRV_DIMENSION_TEXTURE2DARRAY => {
            let view = unsafe { desc.Anonymous.Texture2DArray };
            (view.MostDetailedMip, view.FirstArraySlice, view.PlaneSlice, desc.Format)
        }
        _ => return None,
    };
    if plane != 0 {
        return None;
    }
    let mip = mip.saturating_sub(copy.dropped);
    let sub = subresource(mip, slice, plane, u32::from(d.MipLevels), u32::from(d.DepthOrArraySize))?;
    let width = u32::try_from((d.Width >> mip).max(1)).ok()?;
    if width < b.x1 || (d.Height >> mip).max(1) < b.y1 {
        return None;
    }
    let (rows, bytes, texel) = copy_rows(list, frame, &copy.texture, sub, width, b, state)?;
    let memory = crate::resource::texture_memory(resource).map(|(addr, _)| addr.addr());
    Some(SourceRows { binding: source.binding, memory, format, rows, bytes, texel })
}

pub(crate) struct ComputeProbe {
    frame: u64,
    resource: usize,
    copy: Arc<crate::resource::HostTexture>,
    subresource: u32,
    width: u32,
    before: Vec<Loc>,
}

pub(crate) fn compute_before(list: &HostList, resource: usize, desc: Option<&[u32; 10]>) -> Option<ComputeProbe> {
    let b = probe_box()?;
    let copy = crate::resource::host_copy(resource as This)?;
    let state_before = list.probe_texture_state(&copy)?;
    if state_before != D3D12_RESOURCE_STATE_UNORDERED_ACCESS {
        return None;
    }
    // SAFETY: a live resource. The union member below follows the view dimension.
    let d = unsafe { copy.texture.GetDesc() };
    if d.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D || d.DepthOrArraySize != 1 || d.SampleDesc.Count != 1 {
        return None;
    }
    let (mip, plane) = match desc.map(crate::descriptor::host::uav_desc) {
        None => (0, 0),
        Some(d) if d.ViewDimension == D3D12_UAV_DIMENSION_TEXTURE2D => {
            let view = unsafe { d.Anonymous.Texture2D };
            (view.MipSlice, view.PlaneSlice)
        }
        _ => return None,
    };
    let subresource = subresource(mip, 0, plane, u32::from(d.MipLevels.max(1)), 1)?;
    let width = u32::try_from((d.Width >> mip).max(1)).ok()?;
    if width < b.x1 || (d.Height >> mip).max(1) < b.y1 {
        return None;
    }
    let frame = crate::queue::presented() + 1;
    let mut state = STATE.lock().unwrap_or_else(|e| e.into_inner());
    let f = frame_of(&mut state, frame)?;
    let (before, _, _) = copy_rows(list, f, &copy.texture, subresource, width, &b, state_before)?;
    Some(ComputeProbe { frame, resource, copy, subresource, width, before })
}

pub(crate) fn compute_after(list: &HostList, p: ComputeProbe, how: impl FnOnce() -> String) -> Option<()> {
    let b = probe_box()?;
    let key = std::ptr::from_ref(list) as usize;
    let op = crate::capture::last_op(key).filter(|&(frame, _)| frame == p.frame).map(|(_, op)| op);
    let mut state = STATE.lock().unwrap_or_else(|e| e.into_inner());
    let (recording, submitted) = recording(&mut state, list);
    let f = state.frames.iter_mut().find(|f| f.frame == p.frame)?;
    let (after, bytes, texel) = copy_rows(list, f, &p.copy.texture, p.subresource, p.width, &b, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)?;
    let rows = Rows { resource: p.resource, subresource: p.subresource, before: p.before, after, bytes, texel };
    f.draws.push(Probed {
        list: key, recording, op, why: how(), submitted, query: None, stats: None, resolved: false,
        rows: Some(rows), sources: Vec::new(), off: false,
    });
    Some(())
}

pub(crate) fn list_draw(list: &HostList, slots: &[Slot], target: ListTarget) -> Option<()> {
    let b = probe_box()?;
    let (resource, _) = slots.get(b.target).copied().flatten()?;
    if crate::resource::texture_memory(resource as This)?.0.addr() != target.address {
        return None;
    }
    let mut pending = list.draw_probe.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(pending) = pending.as_mut() {
        if resource != pending.before.resource {
            return None;
        }
        if target.interval.is_some_and(|n| pending.draws.is_multiple_of(n))
            && let Some((_, texture, sub, _)) = target_of(slots, &b)
            && sub == pending.before.subresource
        {
            let _ = list_sample(list, pending, &b, draw_target_state(texture));
        }
        pending.draws += 1;
        return Some(());
    }
    let (_, texture, subresource, width) = target_of(slots, &b)?;
    let copy = crate::resource::host_copy(resource as This)?;
    let frame = crate::queue::presented() + 1;
    let mut state = STATE.lock().unwrap_or_else(|e| e.into_inner());
    let f = frame_of(&mut state, frame)?;
    let Some((rows, _, _)) = copy_rows(list, f, texture, subresource, width, &b, draw_target_state(texture)) else {
        f.no_room += 1;
        return None;
    };
    *pending = Some(ListPending { frame, copy, width, before: Taken { resource, subresource, rows }, sampled: 0, draws: 1 });
    Some(())
}

fn finish_list(list: &HostList) -> Option<()> {
    let mut p = list.draw_probe.lock().unwrap_or_else(|e| e.into_inner()).take()?;
    let b = probe_box()?;
    let source_state = list.probe_texture_state(&p.copy)?;
    list_sample(list, &mut p, &b, source_state)
}

fn list_sample(list: &HostList, p: &mut ListPending, b: &ProbeBox, source_state: D3D12_RESOURCE_STATES) -> Option<()> {
    let key = std::ptr::from_ref(list) as usize;
    let mut state = STATE.lock().unwrap_or_else(|e| e.into_inner());
    let (recording, submitted) = recording(&mut state, list);
    let f = state.frames.iter_mut().find(|f| f.frame == p.frame)?;
    let Taken { resource, subresource, .. } = p.before;
    let Some((after, bytes, texel)) = copy_rows(list, f, &p.copy.texture, subresource, p.width, b, source_state) else {
        f.no_room += 1;
        return None;
    };
    let before = std::mem::replace(&mut p.before.rows, after.clone());
    let rows = Some(Rows { resource, subresource, before, after, bytes, texel });
    let start = std::mem::replace(&mut p.sampled, p.draws);
    f.draws.push(Probed {
        list: key,
        recording,
        op: None,
        why: format!("list recording {} target {} {resource:#x} draws {start}..{}", list.recording(), b.target, p.draws),
        submitted,
        query: None,
        stats: None,
        resolved: false,
        rows,
        sources: Vec::new(),
        off: false,
    });
    Some(())
}

/// [`crate::host::transition`] of one subresource.
fn one_transition(
    resource: &ID3D12Resource,
    sub: u32,
    before: D3D12_RESOURCE_STATES,
    after: D3D12_RESOURCE_STATES,
) -> D3D12_RESOURCE_BARRIER {
    let mut barrier = crate::host::transition(resource, before, after);
    // SAFETY: the transition member the barrier was made with.
    unsafe { (*barrier.Anonymous.Transition).Subresource = sub };
    barrier
}

/// Right before a draw of a captured frame (`slots`: its render targets by
/// the title's slot): begins its query and takes the box's rows as they
/// are.
pub(crate) fn before(list: &HostList, slots: &[Slot], inputs: Vec<Source>) -> Option<Pending> {
    let frame = crate::queue::presented() + 1;
    let mut state = STATE.lock().unwrap_or_else(|e| e.into_inner());
    let f = frame_of(&mut state, frame)?;
    // The rows first: the query brackets the draw alone, with no copy in
    // it.
    let (mut before, mut off) = (None, false);
    let mut sources = Vec::new();
    if let Some(b) = probe_box() {
        sources.extend(inputs.into_iter().filter_map(|input| copy_source(list, f, input, &b)));
        match target_of(slots, &b) {
            None => off = true,
            Some((resource, texture, sub, width)) => match copy_rows(list, f, texture, sub, width, &b, draw_target_state(texture)) {
                Some((rows, _, _)) => before = Some(Taken { resource, subresource: sub, rows }),
                None => f.no_room += 1,
            },
        }
    }
    let query = match &f.heap {
        Some(heap) if f.queries < QUERIES => {
            let q = f.queries;
            f.queries += 1;
            // SAFETY: an open list and our query heap; the list keeps it.
            unsafe { list.list.BeginQuery(heap, D3D12_QUERY_TYPE_OCCLUSION, q) };
            list.keep(heap);
            Some(q)
        }
        Some(_) => {
            f.no_query += 1;
            None
        }
        None => None,
    };
    let stats = match &f.stats {
        Some((heap, _)) if f.stats_used < QUERIES => {
            let q = f.stats_used;
            f.stats_used += 1;
            // SAFETY: an open list and our query heap; the list keeps it.
            unsafe { list.list.BeginQuery(heap, D3D12_QUERY_TYPE_PIPELINE_STATISTICS, q) };
            list.keep(heap);
            Some(q)
        }
        Some(_) => {
            f.no_query += 1;
            None
        }
        None => None,
    };
    Some(Pending { frame, query, stats, before, sources, off })
}

/// Right after the draw [`before`] began (`how`: the draw, as its listing
/// line names it): ends its query and takes the box's rows as it left
/// them.
pub(crate) fn after(list: &HostList, pending: Option<Pending>, slots: &[Slot], how: impl FnOnce() -> String) {
    let Some(p) = pending else {
        return;
    };
    let key = std::ptr::from_ref(list) as usize;
    let op = crate::capture::last_op(key).filter(|&(frame, _)| frame == p.frame).map(|(_, op)| op);
    let mut state = STATE.lock().unwrap_or_else(|e| e.into_inner());
    let (recording, submitted) = recording(&mut state, list);
    let Some(f) = state.frames.iter_mut().find(|f| f.frame == p.frame) else {
        return;
    };
    if let (Some(q), Some((heap, _))) = (p.stats, &f.stats) {
        // SAFETY: the query begun on this list right before the draw.
        unsafe { list.list.EndQuery(heap, D3D12_QUERY_TYPE_PIPELINE_STATISTICS, q) };
    }
    if let (Some(q), Some(heap), Some(results)) = (p.query, &f.heap, &f.results) {
        // SAFETY: the query begun on this list right before the draw; the
        // read-back buffer is in the copy-destination state for good.
        unsafe {
            list.list.EndQuery(heap, D3D12_QUERY_TYPE_OCCLUSION, q);
            list.list.ResolveQueryData(heap, D3D12_QUERY_TYPE_OCCLUSION, q, 1, results, u64::from(q) * 8);
        }
        list.keep(results);
    }
    let mut rows = None;
    if let Some(b) = probe_box()
        && let Some(taken) = p.before
        && let Some((resource, texture, sub, width)) = target_of(slots, &b)
        && (resource, sub) == (taken.resource, taken.subresource)
    {
        match copy_rows(list, f, texture, sub, width, &b, draw_target_state(texture)) {
            Some((after, bytes, texel)) => {
                rows = Some(Rows { resource, subresource: sub, before: taken.rows, after, bytes, texel });
            }
            None => f.no_room += 1,
        }
    }
    f.draws.push(Probed {
        list: key,
        recording,
        op,
        why: how(),
        submitted,
        query: p.query,
        stats: p.stats,
        resolved: false,
        rows,
        sources: p.sources,
        off: p.off,
    });
    if let Some(q) = p.stats {
        state.unresolved.entry(key).or_default().push((p.frame, q));
    }
}

/// `VICTORY_PROBE_STATS`: as list `list` is closed, the results of the
/// statistics queries its probed draws ended are copied to their frame's
/// read-back memory, once per run of neighbouring queries.
///
/// Not after each draw: vkd3d-proton does not keep pipeline statistics
/// queries inline as it does occlusion ones, and resolves them with
/// `vkCmdCopyQueryPoolResults` and `VK_QUERY_RESULT_WAIT_BIT`, outside
/// a render pass: after each draw, the card would wait for each probed
/// draw in turn. At the list's end it waits once.
pub(crate) fn list_closing(list: &HostList) {
    if list_target().ok().flatten().is_some() {
        let _ = finish_list(list);
        return;
    }
    if !stats_on() {
        return;
    }
    let key = std::ptr::from_ref(list) as usize;
    let mut state = STATE.lock().unwrap_or_else(|e| e.into_inner());
    let Some(mut ended) = state.unresolved.remove(&key) else {
        return;
    };
    ended.sort_unstable();
    for f in state.frames.iter_mut() {
        let Some((heap, results)) = &f.stats else {
            continue;
        };
        let queries: Vec<u32> = ended.iter().filter(|e| e.0 == f.frame).map(|e| e.1).collect();
        if queries.is_empty() {
            continue;
        }
        for (start, count) in runs(&queries) {
            // SAFETY: an open list; queries this list began and ended; the
            // read-back buffer is in the copy-destination state for good.
            unsafe {
                list.list.ResolveQueryData(
                    heap,
                    D3D12_QUERY_TYPE_PIPELINE_STATISTICS,
                    start,
                    count,
                    results,
                    u64::from(start) * STATS_BYTES,
                );
            }
        }
        list.keep(results);
        for d in f.draws.iter_mut().filter(|d| d.list == key) {
            if d.stats.is_some_and(|q| queries.binary_search(&q).is_ok()) {
                d.resolved = true;
            }
        }
    }
}

/// Sorted query numbers as runs of neighbours (first, count).
fn runs(queries: &[u32]) -> Vec<(u32, u32)> {
    let mut out: Vec<(u32, u32)> = Vec::new();
    for &q in queries {
        match out.last_mut() {
            Some((start, count)) if *start + *count == q => *count += 1,
            Some((start, count)) if q < *start + *count => {}
            _ => out.push((q, 1)),
        }
    }
    out
}

/// What one draw did to the box, from [`own`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Owned {
    pub changed: u32,
    pub owned: u32,
    /// Texels something else changed since the draw before it (`None` for
    /// the first).
    pub between: Option<u32>,
}

/// For draws of one list on one subresource in recorded order, each with
/// the rows right before it and right after it: the texels each changed;
/// those changed between the previous draw's after and its before (by
/// something not probed), which no draw owns from then; and those each
/// still owns at the last draw (no later draw changed them, nor anything
/// between).
pub(crate) fn own(texel: usize, draws: &[(&[u8], &[u8])]) -> Vec<Owned> {
    let mut out = vec![Owned::default(); draws.len()];
    let Some(len) = draws.first().map(|d| d.1.len()) else {
        return out;
    };
    let texel = texel.max(1);
    let texels = len / texel;
    let differs = |a: &[u8], b: &[u8], t: usize| a[t * texel..(t + 1) * texel] != b[t * texel..(t + 1) * texel];
    let mut owner: Vec<Option<usize>> = vec![None; texels];
    for (i, &(before, after)) in draws.iter().enumerate() {
        if before.len() != len || after.len() != len {
            continue;
        }
        if i > 0 {
            let prev = draws[i - 1].1;
            let mut n = 0;
            if prev.len() == len {
                for (t, o) in owner.iter_mut().enumerate() {
                    if differs(prev, before, t) {
                        n += 1;
                        *o = None;
                    }
                }
            }
            out[i].between = Some(n);
        }
        for (t, o) in owner.iter_mut().enumerate() {
            if differs(before, after, t) {
                out[i].changed += 1;
                *o = Some(i);
            }
        }
    }
    for o in owner.into_iter().flatten() {
        out[o].owned += 1;
    }
    out
}

/// At each present: writes the probes of frames whose lists have all run
/// (two presents after their frame at the earliest), or that waited
/// [`WAIT`] presents.
pub(crate) fn presented(frame: u64) {
    if !samples_on() && !stats_on() && probe_box().is_none() {
        return;
    }
    let finished = crate::host::finished();
    let due: Vec<Frame> = {
        let mut state = STATE.lock().unwrap_or_else(|e| e.into_inner());
        let (due, kept): (Vec<Frame>, Vec<Frame>) = std::mem::take(&mut state.frames).into_iter().partition(|f| {
            let ran = f.draws.iter().all(|d| {
                let s = d.submitted.load(Ordering::Acquire);
                s != 0 && s <= finished
            });
            f.frame.saturating_add(2) <= frame && (ran || f.frame.saturating_add(WAIT) <= frame)
        });
        state.frames = kept;
        due
    };
    for f in due {
        write(&f, finished);
    }
}

/// A mapped read-back buffer's first `len` bytes, or `None`.
///
/// SAFETY: the caller unmaps it after the last use of the slice, and only
/// reads what lists that finished wrote.
unsafe fn map(back: &ID3D12Resource, len: u64) -> Option<&[u8]> {
    let mut data = std::ptr::null_mut();
    let range = D3D12_RANGE { Begin: 0, End: len as usize };
    // SAFETY: a read-back buffer of at least `len` bytes.
    unsafe {
        if back.Map(0, Some(&range), Some(&mut data)).is_err() || data.is_null() {
            return None;
        }
        Some(std::slice::from_raw_parts(data.cast::<u8>(), len as usize))
    }
}

fn write(f: &Frame, finished: u64) {
    let ran = |d: &Probed| {
        let s = d.submitted.load(Ordering::Acquire);
        s != 0 && s <= finished
    };
    let last = f.chunks.len().saturating_sub(1);
    // SAFETY: read-back buffers whose lists (those that ran) finished;
    // unmapped below.
    let results = f.results.as_ref().and_then(|r| unsafe { map(r, u64::from(QUERIES) * 8) });
    // SAFETY: as above.
    let stats = f.stats.as_ref().and_then(|(_, r)| unsafe { map(r, u64::from(QUERIES) * STATS_BYTES) });
    let chunks: Vec<Option<&[u8]>> = f
        .chunks
        .iter()
        .enumerate()
        // SAFETY: as above.
        .map(|(i, c)| unsafe { map(c, if i == last { f.used } else { CHUNK }) })
        .collect();
    if (f.results.is_some() && results.is_none())
        || (f.stats.is_some() && stats.is_none())
        || chunks.iter().any(Option::is_none)
    {
        tracing::info!(frame = f.frame, "VICTORY_PROBE: frame {}'s read-back memory did not map; nothing written", f.frame);
    } else {
        lines_of(f, &ran, results, stats, &chunks);
    }
    // SAFETY: the buffers mapped above, each once; the slices are not
    // used after this.
    unsafe {
        if let (Some(r), Some(_)) = (&f.results, results) {
            r.Unmap(0, Some(&D3D12_RANGE { Begin: 0, End: 0 }));
        }
        if let (Some((_, r)), Some(_)) = (&f.stats, stats) {
            r.Unmap(0, Some(&D3D12_RANGE { Begin: 0, End: 0 }));
        }
        for (c, m) in f.chunks.iter().zip(&chunks) {
            if m.is_some() {
                c.Unmap(0, Some(&D3D12_RANGE { Begin: 0, End: 0 }));
            }
        }
    }
}

fn lines_of(
    f: &Frame,
    ran: &dyn Fn(&Probed) -> bool,
    results: Option<&[u8]>,
    stats: Option<&[u8]>,
    chunks: &[Option<&[u8]>],
) {
    let row = |locs: &[Loc], len: usize| -> Vec<u8> {
        let mut v = Vec::with_capacity(locs.len() * len);
        for l in locs {
            let c = chunks[l.chunk].expect("mapped");
            v.extend_from_slice(&c[l.offset as usize..l.offset as usize + len]);
        }
        v
    };
    // The box per draw, by list recording and subresource, in recorded
    // order.
    let mut results_of: Vec<Option<(Owned, u32)>> = vec![None; f.draws.len()];
    let mut groups: std::collections::BTreeMap<(u64, usize, u32), Vec<usize>> = Default::default();
    for (i, d) in f.draws.iter().enumerate() {
        if let Some(r) = &d.rows
            && ran(d)
        {
            groups.entry((d.recording, r.resource, r.subresource)).or_default().push(i);
        }
    }
    for members in groups.values() {
        let taken: Vec<(Vec<u8>, Vec<u8>)> = members
            .iter()
            .map(|&i| {
                let r = f.draws[i].rows.as_ref().expect("grouped by rows");
                (row(&r.before, r.bytes), row(&r.after, r.bytes))
            })
            .collect();
        let texel = f.draws[members[0]].rows.as_ref().map_or(4, |r| r.texel);
        let views: Vec<(&[u8], &[u8])> = taken.iter().map(|(b, a)| (b.as_slice(), a.as_slice())).collect();
        let texels = (taken[0].1.len() / texel.max(1)) as u32;
        for (&i, o) in members.iter().zip(own(texel, &views)) {
            results_of[i] = Some((o, texels));
        }
    }
    let mut lines = Vec::with_capacity(f.draws.len() + 2);
    let off = f.draws.iter().filter(|d| d.off).count();
    lines.push(format!(
        "probe of frame {}: box {:?}, samples {}; {} draws probed, {} off the box's target, {} without a query, {} without room for rows, {} KiB of rows",
        f.frame,
        probe_box(),
        if f.heap.is_some() { "counted" } else { "not counted" },
        f.draws.len(),
        off,
        f.no_query,
        f.no_room,
        f.row_bytes() >> 10
    ));
    let (mut passed, mut changed, mut between, mut not_run) = (0u32, 0u32, 0u32, 0u32);
    let selective = list_target().ok().flatten().is_some() || filter().ok().flatten().is_some() || uav_target().is_some();
    // Draws by where they were lost (`VICTORY_PROBE_STATS`), in
    // [`VERDICTS`]' order.
    let mut lost = [0u32; VERDICTS.len()];
    let mut unresolved = 0u32;
    let mut owners: Vec<(u32, usize)> = Vec::new();
    for (i, d) in f.draws.iter().enumerate() {
        let op = d.op.map_or_else(|| "-".to_owned(), |o| o.to_string());
        if !ran(d) {
            not_run += 1;
            lines.push(format!("op {op} list {:#x} not run by the write [{}]", d.list, d.why));
            continue;
        }
        let counted = match (d.query, results) {
            (Some(q), Some(r)) => {
                let at = q as usize * 8;
                Some(u64::from_le_bytes(r[at..at + 8].try_into().expect("8 bytes")))
            }
            _ => None,
        };
        if counted.is_some_and(|s| s > 0) {
            passed += 1;
        }
        let samples = counted.map_or_else(|| "-".to_owned(), |s| s.to_string());
        let pipeline = match (d.stats, stats) {
            (Some(_), Some(_)) if !d.resolved => {
                unresolved += 1;
                " stats unresolved".to_owned()
            }
            (Some(q), Some(r)) => {
                let at = q as usize * STATS_BYTES as usize;
                let s = Stats::from_bytes(&r[at..at + STATS_BYTES as usize]);
                let verdict = lost_at(counted, s);
                if let Some(i) = VERDICTS.iter().position(|&v| v == verdict) {
                    lost[i] += 1;
                }
                format!(" stats clip {} {} ps {} {verdict}", s.clipped_in, s.clipped_out, s.shaded)
            }
            (None, _) if f.stats.is_some() => " stats -".to_owned(),
            _ => String::new(),
        };
        let boxed = match results_of[i] {
            Some((o, texels)) => {
                if o.changed > 0 {
                    changed += 1;
                }
                if o.between.is_some_and(|b| b > 0) {
                    between += 1;
                }
                if o.owned > 0 {
                    owners.push((o.owned, i));
                }
                let b = o.between.map_or_else(|| "-".to_owned(), |b| b.to_string());
                format!("box changed {} owned {} of {texels} between {b}", o.changed, o.owned)
            }
            None if d.off => "box off".to_owned(),
            None => "box -".to_owned(),
        };
        lines.push(format!("op {op} list {:#x} samples {samples} {boxed}{pipeline} [{}]", d.list, d.why));
        if selective {
            lines.push(format!("    submission {}", d.submitted.load(Ordering::Acquire)));
            if let Some(b) = probe_box() {
                let sampled = b.lines();
                for source in &d.sources {
                    let (slot, dword) = source.binding;
                    let address = source.memory.map_or("-".to_owned(), |address| format!("{address:#x}"));
                    for ((x, y), loc) in points().iter().filter_map(|&(x, y)| {
                        sampled.binary_search(&y).ok().map(|line| ((x, y), source.rows[line]))
                    }) {
                        let bytes = row(&[loc], source.bytes);
                        let start = (x - b.x0) as usize * source.texel;
                        let hex = bytes[start..start + source.texel].iter().map(|byte| format!("{byte:02x}")).collect::<String>();
                        lines.push(format!("    source s{slot}+{dword} {address} f{} point {x},{y}: {hex}", source.format.0));
                    }
                }
            }
            if let (Some(r), Some(b)) = (&d.rows, probe_box()) {
                for ((y, before), after) in b.lines().into_iter().zip(&r.before).zip(&r.after) {
                    let before = row(std::slice::from_ref(before), r.bytes);
                    let after = row(std::slice::from_ref(after), r.bytes);
                    for &(x, _) in points().iter().filter(|&&(_, row)| row == y) {
                        let start = (x - b.x0) as usize * r.texel;
                        let range = start..start + r.texel;
                        let hex = |b: &[u8]| b.iter().map(|byte| format!("{byte:02x}")).collect::<String>();
                        lines.push(format!("    point {x},{y}: {} -> {}", hex(&before[range.clone()]), hex(&after[range])));
                    }
                    let changed: Vec<u32> = before.chunks_exact(r.texel).zip(after.chunks_exact(r.texel))
                        .enumerate().filter(|(_, (a, b))| a != b).map(|(x, _)| b.x0 + x as u32).collect();
                    if !changed.is_empty() {
                        let spans: Vec<String> = runs(&changed).into_iter().map(|(x, n)| format!("{x}..{}", x + n)).collect();
                        lines.push(format!("    changed row {y}: {}", spans.join(", ")));
                    }
                }
            }
        }
    }
    owners.sort_by_key(|o| std::cmp::Reverse(o.0));
    let top: Vec<String> = owners
        .iter()
        .take(5)
        .map(|&(n, i)| {
            let d = &f.draws[i];
            format!("op {} owns {n} [{}]", d.op.map_or_else(|| "-".to_owned(), |o| o.to_string()), d.why)
        })
        .collect();
    tracing::info!(
        frame = f.frame,
        "VICTORY_PROBE: frame {}: {} draws probed, {} passed samples, {} changed the box, {} saw writes between, {} not run, {} off the box's target, {} without a query, {} without room for rows ({} KiB of rows); most of the box: {}",
        f.frame,
        f.draws.len(),
        passed,
        changed,
        between,
        not_run,
        off,
        f.no_query,
        f.no_room,
        f.row_bytes() >> 10,
        top.join("; ")
    );
    if f.stats.is_some() {
        let mut by: Vec<String> = VERDICTS.iter().zip(lost).map(|(v, n)| format!("{v} {n}")).collect();
        by.push(format!("unresolved {unresolved}"));
        tracing::info!(
            frame = f.frame,
            "VICTORY_PROBE_STATS: frame {}: {} draws with statistics of {} probed ({} begun): {}",
            f.frame,
            lost.iter().sum::<u32>(),
            f.draws.len(),
            f.stats_used,
            by.join(", ")
        );
        lines.insert(1, format!("statistics of frame {}: {}", f.frame, by.join(", ")));
    }
    if let Some(folder) = crate::capture::folder() {
        let _ = std::fs::write(folder.join(format!("frame-{}-probe.txt", f.frame)), lines.join("\n") + "\n");
    }
}

/// A draw's pipeline statistics (`VICTORY_PROBE_STATS`): the fields of
/// `D3D12_QUERY_DATA_PIPELINE_STATISTICS` that tell where a draw was lost.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Stats {
    /// `CInvocations`: primitives sent to the clipper (after the mesh or
    /// geometry stages).
    pub clipped_in: u64,
    /// `CPrimitives`: primitives the clipper let through.
    pub clipped_out: u64,
    /// `PSInvocations`.
    pub shaded: u64,
}

impl Stats {
    /// From the result's bytes (eleven 64-bit counts in the order of
    /// `D3D12_QUERY_DATA_PIPELINE_STATISTICS`: `IAVertices`,
    /// `IAPrimitives`, `VSInvocations`, `GSInvocations`, `GSPrimitives`,
    /// `CInvocations`, `CPrimitives`, `PSInvocations`, ...).
    pub(crate) fn from_bytes(b: &[u8]) -> Stats {
        let word = |i: usize| b.get(i * 8..i * 8 + 8).map_or(0, |w| u64::from_le_bytes(w.try_into().expect("8 bytes")));
        Stats { clipped_in: word(5), clipped_out: word(6), shaded: word(7) }
    }
}

/// The verdicts of [`lost_at`], in the order the frame's line counts them.
pub(crate) const VERDICTS: [&str; 7] =
    ["drawn", "drawn-uncounted", "shaded", "no-prims", "clipped", "no-pixels", "late-fail"];

/// Where a draw was lost, from its samples (`None`: not counted) and
/// statistics:
/// - `drawn`: samples passed, and primitives reached clipping;
/// - `drawn-uncounted`: samples passed and the clipper counted no
///   primitive: the driver does not count this draw's primitives (a mesh
///   shader pipeline, `MeshShaderPipelineStatsSupported` FALSE), so a
///   `no-prims` of such pipelines says nothing (the control the reading
///   of a run checks first);
/// - `no-prims`: no primitive reached clipping (no groups ran, the mesh
///   shader emitted none, or it culled them itself);
/// - `clipped`: primitives reached clipping and none came out (all outside
///   the view, or behind the near plane);
/// - `no-pixels`: primitives came out of clipping and no pixel was shaded
///   (culled faces, too small, outside the scissor, or every pixel failed
///   an early depth or stencil test);
/// - `late-fail`: pixels were shaded and no sample passed (the shader
///   discarded them, or a late depth or stencil test failed);
/// - `shaded`: pixels were shaded, samples not counted.
///
/// shortcut: whether a driver counts at the clipper the primitives it
/// rejects whole before clipping (a guard band) is up to it: on one that
/// does not, a draw wholly off screen reads `no-prims`, not `clipped`.
pub(crate) fn lost_at(samples: Option<u64>, s: Stats) -> &'static str {
    match (samples, s) {
        (Some(n), Stats { clipped_in: 0, .. }) if n > 0 => "drawn-uncounted",
        (Some(n), _) if n > 0 => "drawn",
        (_, Stats { clipped_in: 0, .. }) => "no-prims",
        (_, Stats { clipped_out: 0, .. }) => "clipped",
        (_, Stats { shaded: 0, .. }) => "no-pixels",
        (Some(_), _) => "late-fail",
        (None, _) => "shaded",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A result's bytes: eleven counts, the clipper's and the pixel
    /// shader's at 5, 6 and 7.
    #[test]
    fn statistics_are_read_from_their_fields() {
        let mut b = vec![0u8; STATS_BYTES as usize];
        for (i, v) in [(0usize, 99u64), (5, 3), (6, 2), (7, 40), (10, 7)] {
            b[i * 8..i * 8 + 8].copy_from_slice(&v.to_le_bytes());
        }
        assert_eq!(STATS_BYTES, 88);
        assert_eq!(Stats::from_bytes(&b), Stats { clipped_in: 3, clipped_out: 2, shaded: 40 });
        // Too short: the missing counts read 0.
        assert_eq!(Stats::from_bytes(&b[..48]), Stats { clipped_in: 3, clipped_out: 0, shaded: 0 });
    }

    /// Each stage a draw can be lost at, from samples and statistics.
    /// Queries resolved at a list's close go as runs of neighbours.
    #[test]
    fn queries_resolve_in_runs() {
        assert_eq!(runs(&[]), Vec::<(u32, u32)>::new());
        assert_eq!(runs(&[4]), vec![(4, 1)]);
        assert_eq!(runs(&[2, 3, 4, 7, 9, 10]), vec![(2, 3), (7, 1), (9, 2)]);
        // A number twice is resolved once.
        assert_eq!(runs(&[2, 3, 3, 4]), vec![(2, 3)]);
    }

    #[test]
    fn a_draw_is_lost_where_its_counts_stop() {
        let s = |clipped_in, clipped_out, shaded| Stats { clipped_in, clipped_out, shaded };
        assert_eq!(lost_at(Some(1_003), s(61, 40, 900)), "drawn");
        // Drawn, and the clipper counted nothing: the counts are not taken
        // for this pipeline, and are no evidence for its other draws.
        assert_eq!(lost_at(Some(1_003), s(0, 0, 900)), "drawn-uncounted");
        // bp3's draws of the 44,848-byte mesh (shoes) with 0 groups:
        // nothing reaches the clipper.
        assert_eq!(lost_at(Some(0), s(0, 0, 0)), "no-prims");
        // Every triangle outside the view.
        assert_eq!(lost_at(Some(0), s(7_080, 0, 0)), "clipped");
        assert_eq!(lost_at(Some(0), s(7_080, 120, 0)), "no-pixels");
        assert_eq!(lost_at(Some(0), s(7_080, 120, 4_000)), "late-fail");
        assert_eq!(lost_at(None, s(7_080, 120, 4_000)), "shaded");
        assert_eq!(lost_at(None, s(0, 0, 0)), "no-prims");
        for v in ["drawn", "drawn-uncounted", "shaded", "no-prims", "clipped", "no-pixels", "late-fail"] {
            assert!(VERDICTS.contains(&v));
        }
    }

    #[test]
    fn box_parses_with_defaults_and_options() {
        assert_eq!(
            parse_box("200,300,712,520"),
            Ok(ProbeBox { x0: 200, y0: 300, x1: 712, y1: 520, rows: 8, target: 0 })
        );
        assert_eq!(
            parse_box(" 0,0,960,540,16:4 "),
            Ok(ProbeBox { x0: 0, y0: 0, x1: 960, y1: 540, rows: 16, target: 4 })
        );
        assert!(parse_box("10,10,10,20").is_err());
        assert!(parse_box("0,0,5000,10").is_err());
        assert!(parse_box("0,0,10,10,0").is_err());
        assert!(parse_box("0,0,10,10,33").is_err());
        assert!(parse_box("0,0,10").is_err());
        assert!(parse_box("0,0,10,10:x").is_err());
    }

    #[test]
    fn rows_spread_over_the_box() {
        let b = parse_box("0,100,10,180,4").unwrap();
        assert_eq!(b.lines(), vec![110, 130, 150, 170]);
        // Never more rows than the box is high.
        let thin = parse_box("0,7,10,9,8").unwrap();
        assert_eq!(thin.lines(), vec![7, 8]);
    }

    #[test]
    fn a_draw_filter_can_match_one_buffer_view() {
        let filter = parse_filter("80E6426BCCE9CEB7,s1+24=4032").unwrap();
        assert_eq!(filter.hashes, ["80e6426bcce9ceb7"]);
        assert_eq!(filter.binding, Some((1, 24, 4032)));
        assert_eq!(parse_filter("80e6").unwrap().binding, None);
        assert_eq!(parse_filter("2358+3C58").unwrap().hashes, ["2358", "3c58"]);
        assert!(parse_filter("80e6++3c58").is_none());
        assert!(parse_filter("80e6,s1+24=0").is_none());
        assert!(parse_filter("80e6,s1=4032").is_none());
        assert!(parse_filter("not-a-hash").is_none());
    }

    #[test]
    fn a_list_target_allows_an_optional_nonzero_draw_interval() {
        assert_eq!(parse_list_target("0xcf3330000").unwrap().interval, None);
        assert_eq!(parse_list_target("0xcf3330000,64"), Some(ListTarget { address: 0xcf3330000, interval: Some(64) }));
        assert!(parse_list_target("0x0,64").is_none());
        assert!(parse_list_target("0xcf3330000,0").is_none());
    }

    #[test]
    fn ownership_follows_the_last_writer() {
        // Four texels of one byte: draw 0 paints texels 0-1, draw 1 paints
        // 1-2, draw 2 paints nothing, draw 3 repaints texel 0 the same.
        let start = [0u8, 0, 0, 0];
        let a = [5u8, 5, 0, 0];
        let b = [5u8, 6, 6, 0];
        let draws: Vec<(&[u8], &[u8])> = vec![(&start, &a), (&a, &b), (&b, &b), (&b, &b)];
        let o = own(1, &draws);
        assert_eq!(o[0], Owned { changed: 2, owned: 1, between: None });
        assert_eq!(o[1], Owned { changed: 2, owned: 2, between: Some(0) });
        assert_eq!(o[2], Owned { changed: 0, owned: 0, between: Some(0) });
        assert_eq!(o[3], Owned { changed: 0, owned: 0, between: Some(0) });
    }

    #[test]
    fn writes_between_draws_are_charged_to_no_draw() {
        // Draw 0 paints texels 0-2; a clear (not probed) zeroes texels 1-3
        // before draw 1 (two of them change), which paints texel 3. Draw 1
        // changed one texel, saw two changed between, and owns only texel
        // 3; draw 0 keeps texel 0 only.
        let start = [0u8, 0, 0, 0];
        let a = [7u8, 7, 7, 0];
        let cleared = [7u8, 0, 0, 0];
        let b = [7u8, 0, 0, 4];
        let o = own(1, &[(&start, &a), (&cleared, &b)]);
        assert_eq!(o[0], Owned { changed: 3, owned: 1, between: None });
        assert_eq!(o[1], Owned { changed: 1, owned: 1, between: Some(2) });
    }

    #[test]
    fn texels_compare_whole() {
        // Two texels of four bytes; one byte of texel 1 changes.
        let start = [1u8, 2, 3, 4, 1, 2, 3, 4];
        let after = [1u8, 2, 3, 4, 1, 2, 9, 4];
        let o = own(4, &[(&start, &after)]);
        assert_eq!(o[0], Owned { changed: 1, owned: 1, between: None });
        assert!(own(1, &[]).is_empty());
    }

    #[test]
    fn subresources_follow_the_view() {
        // A 2D texture of 4 mips: the view of mip 2 writes subresource 2.
        assert_eq!(subresource(0, 0, 0, 4, 1), Some(0));
        assert_eq!(subresource(2, 0, 0, 4, 1), Some(2));
        // 6 slices of 3 mips: mip 1 of slice 4 is 1 + 4 x 3.
        assert_eq!(subresource(1, 4, 0, 3, 6), Some(13));
        // Plane 1 of a 1-mip, 2-slice texture starts after both slices.
        assert_eq!(subresource(0, 1, 1, 1, 2), Some(3));
        // Outside the texture.
        assert_eq!(subresource(4, 0, 0, 4, 1), None);
        assert_eq!(subresource(0, 6, 0, 3, 6), None);
    }
}
