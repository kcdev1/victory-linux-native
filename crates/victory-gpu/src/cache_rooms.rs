//! Counters for the irradiance cache's room test while nothing is traced
//! (`VICTORY_CACHE_ROOMS=1` with the rule, `count` without it; off by
//! default).
//!
//! Grand Theft Auto VI lights some emissives and lights by the ambient
//! light around them (the light mixer's ambient-adaptive path: the phone's
//! screen in the diner among them), and much else by the irradiance
//! cache, through a room test: a probe counts for an asker only if it is
//! of the asker's room. A probe gets its room from ray hits, and nothing
//! is traced in our layer, so every probe has room 0 and an interior asker
//! finds none: the phone's screen sits at its intensity's floor, 1,000 to
//! 10,000 times too dark (handoff2 'PROBE GRID READ 2026-11-27 22:40').
//! No setting or program of the title's makes rooms without rays
//! (handoff2 'CACHE ROOMS' round 1: the voxel gathers feed no room count,
//! and the counts and rooms come only from the ray-traced resolves).
//!
//! The cure is the translator's (`victory_shader::rooms`): every room test
//! of a cache reader takes a probe of room 0, not inside geometry and not
//! exterior, as the asker's room, found by the code's own idiom (259
//! programs of 2,409 saved: the light mixers, the cache's shades, the
//! primary shade and its verify, the alpha shade, the light mixer's cache
//! sampling, the screen probes' miss pass and the ray-traced resolves; no
//! program is named). The probes' light is left as the title made it (see
//! that module for why it is not held).
//!
//! Here, two counters, on a line every 5 s ([`line`], in all builds):
//! - the census (`victory_shader::emit::ours::cache_census_cs`), after
//!   each dispatch of the cache's spatial filter
//!   (`CS_IrradianceCache_SpatialFilter`, both forms, by the name the
//!   shader container carries): the grid's entries whose probe has no room
//!   (those the rule opens) and those whose probe has a room or is exterior
//!   (0 while nothing is traced: more means the title sets rooms and the
//!   rule's premise does not hold, e.g. with host rays). The grid is found
//!   by what the filter binds: its buffer view of 4-byte elements of the
//!   length the cache's constants give (cascades x R_xy^2 x R_z words: the
//!   2,044-byte constants view's words at 0x730, 0x58c and 0x590, read from
//!   title memory);
//! - the floor count (`victory_shader::emit::ours::mixer_floor_cs`), after
//!   each `LightMixOutputCS_Scene_Lights` dispatch: its two record arrays
//!   as ab619d0b binds them (checked by their sizes), the records read, the
//!   adaptive ones and those at the floor. `LightMixOutputCS_Scene_Emitters`
//!   is not counted (shortcut: its bindings were never captured; the rule
//!   opens its room tests all the same).
//!
//! Anything not found and the pass is not run, counted by why. Both run
//! with `count` too, so a run without the rule has the same line.
//!
//! Not with `VICTORY_HOST_RT_IC=gather` (the translator refuses the rule
//! there: real rooms come from the spliced gather's hits).
//!
//! Frame time: one dispatch of 2,560 groups of 64 threads over the grid's
//! 163,840 words after each of the filter's passes (6 a frame in ph6: 3
//! passes, 2 cache updates), reading 640 KiB each, with no barrier (the
//! grid is the filter's input, whose writer the title's own barrier puts
//! before the filter and so before ours, and ours writes nothing the title
//! reads); and two dispatches of one group (8 and 21 records in ph6) after
//! each light mixer dispatch, after one barrier (they read what it wrote).
//! Recorded on the thread that records the title's list, next to the
//! dispatch it follows; nothing on the submitting thread but the counters'
//! read every 5 s.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;

use crate::host::{HostList, host};
use victory_shader::emit::ours;

/// The cache's spatial filter, by the start of its name (both forms:
/// `CS_IrradianceCache_SpatialFilter_Separable_..._Wrapped` and
/// `CS_IrradianceCache_SpatialFilter_..._Wrapped`).
pub(crate) const FILTER: &[u8] = b"CS_IrradianceCache_SpatialFilter";
/// The light mixer's output pass whose bindings were captured
/// (`deferred_lighting:LightMixOutputCS_Scene_Lights`, ab619d0b).
pub(crate) const MIXER: &[u8] = b"LightMixOutputCS_Scene_Lights";

/// What a program is to this module.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) enum Role {
    #[default]
    None,
    Filter,
    Mixer,
}

/// The role of shader container `bytes`, by the name it carries.
fn role_of(bytes: &[u8]) -> Role {
    let named = |name: &[u8]| bytes.windows(name.len()).any(|w| w == name);
    if named(FILTER) {
        Role::Filter
    } else if named(MIXER) {
        Role::Mixer
    } else {
        Role::None
    }
}

/// The role of shader container `bytes` for this run: none while the mode
/// is off (no container is scanned then).
pub(crate) fn role(bytes: &[u8]) -> Role {
    if mode() == Mode::Off { Role::None } else { role_of(bytes) }
}

/// What `VICTORY_CACHE_ROOMS` asks for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Mode {
    Off,
    /// The counters only.
    Count,
    /// The rule and the counters.
    On,
}

/// `VICTORY_CACHE_ROOMS`'s value: `Err` for an unknown one (off then).
fn parse(value: Option<&str>) -> Result<Mode, String> {
    match value.map(str::trim) {
        Some("count") => Ok(Mode::Count),
        v => victory_shader::rooms::parse(v).map(|on| if on { Mode::On } else { Mode::Off }),
    }
}

/// The mode of this run, decided once (and logged).
pub(crate) fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let value = std::env::var("VICTORY_CACHE_ROOMS").ok();
        let mode = parse(value.as_deref()).unwrap_or_else(|bad| {
            tracing::warn!(value = %bad, "VICTORY_CACHE_ROOMS is 1, on, count, 0 or off: off");
            Mode::Off
        });
        match mode {
            Mode::On if !victory_shader::rooms::on() => {
                tracing::warn!(
                    "VICTORY_CACHE_ROOMS=1 is not taken with VICTORY_HOST_RT_IC=gather (the gather's hits set the rooms): \
                     the counters only"
                );
                Mode::Count
            }
            Mode::On => {
                tracing::info!(
                    "cache rooms: probes with no room take every asker's room test, their light as the title made it \
                     (VICTORY_CACHE_ROOMS=1)"
                );
                if victory_shader::splice::probes_on() {
                    tracing::info!(
                        "cache rooms: with VICTORY_HOST_RT=probes the probe resolves' cache lookups at their hits are \
                         opened too"
                    );
                }
                Mode::On
            }
            Mode::Count => {
                tracing::info!("cache rooms: the counters only (VICTORY_CACHE_ROOMS=count)");
                Mode::Count
            }
            Mode::Off => Mode::Off,
        }
    })
}

/// A title buffer range a pass of ours reads: its host copy, the title
/// address and the bytes.
pub(crate) type Range = (Arc<crate::shadow::Shadow>, u64, u64);

/// Why a pass was not run, by its counter.
const REFUSED: [&str; 5] = [
    "no grid view of the constants' length",
    "the constants not read",
    "a view with no host copy",
    "no pass made",
    "a light mixer's views not as Scene_Lights binds them",
];
static REFUSALS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
pub(crate) const NO_GRID: usize = 0;
pub(crate) const NO_CONSTANTS: usize = 1;
pub(crate) const NO_COPY: usize = 2;
const NO_PASS: usize = 3;
pub(crate) const NOT_MIXER: usize = 4;

/// Counts a pass not run.
pub(crate) fn refused(why: usize) {
    REFUSALS[why].fetch_add(1, Ordering::Relaxed);
}

/// Passes recorded: the census's, the floor count's.
static RECORDED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// The bytes the grid view has by the cache's constants: the words at
/// 0x730 (cascades), 0x58c (cells across) and 0x590 (cells deep) of the
/// 2,044-byte record at `at` in title memory.
pub(crate) fn grid_bytes(at: u64) -> Option<u64> {
    let word = |off: u64| {
        let mut b = [0u8; 4];
        crate::host::read_into((at + off) as *const u8, &mut b).then(|| u32::from_le_bytes(b))
    };
    grid_bytes_of(word(0x730)?, word(0x58c)?, word(0x590)?)
}

/// [`grid_bytes`] from the three words, if they are plausible (1 to 8
/// cascades of at most 128 cells a side).
fn grid_bytes_of(cascades: u32, across: u32, deep: u32) -> Option<u64> {
    ((1..=8).contains(&cascades) && (1..=128).contains(&across) && (1..=128).contains(&deep))
        .then(|| u64::from(cascades) * u64::from(across) * u64::from(across) * u64::from(deep) * 4)
}

/// Words of the counters buffer.
const COUNT_WORDS: usize = ours::ROOM_COUNTS.len();

/// Our passes on the host: root signatures and pipelines by form (made
/// when first needed) and the counters, a CPU-mapped buffer the passes add
/// to.
struct Passes {
    census: [OnceLock<Option<(ID3D12RootSignature, ID3D12PipelineState)>>; 2],
    floor: [OnceLock<Option<(ID3D12RootSignature, ID3D12PipelineState)>>; 8],
    counts: ID3D12Resource,
    counted: usize,
}
// SAFETY: D3D12 objects are free-threaded; the mapped words are only read.
unsafe impl Send for Passes {}
// SAFETY: as above.
unsafe impl Sync for Passes {}

fn passes() -> Option<&'static Passes> {
    static PASSES: OnceLock<Option<Passes>> = OnceLock::new();
    PASSES
        .get_or_init(|| {
            let host = host()?;
            let Some((counts, data)) = host.shared_buffer(256) else {
                tracing::warn!("cache rooms: no counters buffer");
                return None;
            };
            // SAFETY: the buffer's own mapped words, before any pass.
            unsafe { std::ptr::write_bytes(data, 0, 256) };
            Some(Passes {
                census: Default::default(),
                floor: Default::default(),
                counts,
                counted: data as usize,
            })
        })
        .as_ref()
}

/// A root view parameter: SRV or UAV `t<n>`/`u<n>` in the emitter's root
/// view space.
fn root_view(uav: bool, register: u8) -> D3D12_ROOT_PARAMETER1 {
    D3D12_ROOT_PARAMETER1 {
        ParameterType: if uav { D3D12_ROOT_PARAMETER_TYPE_UAV } else { D3D12_ROOT_PARAMETER_TYPE_SRV },
        Anonymous: D3D12_ROOT_PARAMETER1_0 {
            Descriptor: D3D12_ROOT_DESCRIPTOR1 {
                ShaderRegister: register.into(),
                RegisterSpace: victory_shader::emit::ROOT_CBV_SPACE,
                Flags: D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE,
            },
        },
        ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
    }
}

/// A pass's root signature (its constants at `b0` of the user data space,
/// the root views `views` as (UAV, register)) and pipeline of `code`.
#[cfg(not(windows))]
fn make(
    device: &ID3D12Device,
    dwords: u32,
    views: &[(bool, u8)],
    code: &[u8],
    what: &str,
) -> Option<(ID3D12RootSignature, ID3D12PipelineState)> {
    let mut params = vec![D3D12_ROOT_PARAMETER1 {
        ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
        Anonymous: D3D12_ROOT_PARAMETER1_0 {
            Constants: D3D12_ROOT_CONSTANTS {
                ShaderRegister: 0,
                RegisterSpace: victory_shader::emit::USER_DATA_SPACE,
                Num32BitValues: dwords,
            },
        },
        ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
    }];
    params.extend(views.iter().map(|&(uav, register)| root_view(uav, register)));
    let root = crate::host::own_root(device, &params, D3D12_ROOT_SIGNATURE_FLAG_NONE, what)
        .inspect_err(|e| tracing::warn!(what, error = %e, "cache rooms: no root signature"))
        .ok()?;
    // SAFETY: the description points at live data and never releases its
    // pointer.
    let pso = unsafe {
        device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::transmute_copy(&root),
            CS: D3D12_SHADER_BYTECODE {
                pShaderBytecode: code.as_ptr().cast(),
                BytecodeLength: code.len(),
            },
            ..Default::default()
        })
    }
    .inspect_err(|e| tracing::warn!(what, error = %e, "cache rooms: the pass is not made"))
    .ok()?;
    Some((root, pso))
}

/// Windows: not made (no HLSL here; the passes are emitted DXIL).
#[cfg(windows)]
fn make(
    _: &ID3D12Device,
    _: u32,
    _: &[(bool, u8)],
    _: &[u8],
    _: &str,
) -> Option<(ID3D12RootSignature, ID3D12PipelineState)> {
    None
}

/// Whether the host copy of `range` can be a root UAV (else it is read as
/// a root SRV).
fn writable(range: &Range) -> bool {
    // SAFETY: a live buffer.
    unsafe { range.0.buffer.GetDesc() }.Flags.0 & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 != 0
}

fn uav_barrier(list: &ID3D12GraphicsCommandList) {
    let barrier = D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
        ..Default::default()
    };
    // SAFETY: an open list; the barrier names no resource (all of them).
    unsafe { list.ResourceBarrier(&[barrier]) };
}

/// Sets root view `param` to `range` (UAV or SRV as made).
///
/// # Safety
/// An open list whose compute root signature has that parameter.
unsafe fn set_view(l: &ID3D12GraphicsCommandList, param: u32, uav: bool, range: &Range) {
    let at = range.0.gpu(range.1);
    // SAFETY: as the caller says.
    unsafe {
        if uav {
            l.SetComputeRootUnorderedAccessView(param, at);
        } else {
            l.SetComputeRootShaderResourceView(param, at);
        }
    }
}

/// After a dispatch of the cache's spatial filter, in `list`: the census
/// of the grid `grid`. Whether it recorded anything (the list's compute
/// root signature and pipeline are then ours).
pub(crate) fn after_filter(list: &HostList, grid: Range) -> bool {
    if mode() == Mode::Off {
        return false;
    }
    let (Some(host), Some(passes)) = (host(), passes()) else {
        refused(NO_PASS);
        return false;
    };
    let grid_uav = writable(&grid);
    let Some((root, pso)) = passes.census[usize::from(grid_uav)]
        .get_or_init(|| {
            use ours::{CENSUS_COUNTS, CENSUS_GRID};
            let code = ours::cache_census_cs(grid_uav);
            make(&host.device, ours::CENSUS_DWORDS, &[(grid_uav, CENSUS_GRID), (true, CENSUS_COUNTS)], &code, "cache rooms census")
        })
        .as_ref()
    else {
        refused(NO_PASS);
        return false;
    };
    let entries = (grid.2 / 4).min(u64::from(u32::MAX)) as u32;
    if entries == 0 {
        refused(NO_GRID);
        return false;
    }
    if RECORDED[0].fetch_add(1, Ordering::Relaxed) == 0 {
        tracing::info!(entries, grid_uav, "cache rooms: the census's first pass");
    }
    #[cfg(feature = "diagnostics")]
    list.note_op(|| format!("cache rooms census over {} grid words at {:#x}", entries, grid.1));
    list.keep(&grid.0.buffer);
    list.keep(&passes.counts);
    let constants: [u32; ours::CENSUS_DWORDS as usize] = [entries, 0, 0, 0];
    let l = &list.list;
    // No barrier (see the module): the grid is the filter's input, and
    // ours writes only our counters.
    // SAFETY: an open list; a live buffer the list keeps; the root
    // signature, pipeline and counters live as long as the process. The
    // root view lies in its host copy (its range comes from it), and the
    // pass reads no word past the entries it is given.
    unsafe {
        l.SetComputeRootSignature(root);
        l.SetPipelineState(pso);
        l.SetComputeRoot32BitConstants(0, constants.len() as u32, constants.as_ptr().cast(), 0);
        set_view(l, 1, grid_uav, &grid);
        l.SetComputeRootUnorderedAccessView(2, passes.counts.GetGPUVirtualAddress());
        let groups = [entries.div_ceil(ours::CENSUS_GROUP), 1, 1];
        if crate::launches::ours_sent(groups, "cache rooms census") {
            l.Dispatch(groups[0], groups[1], groups[2]);
        }
    }
    true
}

/// The views of one record array of a light mixer dispatch: the count
/// (word `word` of `count`), the records and their outputs.
pub(crate) struct Mixed {
    pub(crate) word: u32,
    pub(crate) count: Range,
    pub(crate) records: Range,
    pub(crate) outputs: Range,
}

/// After a dispatch of a light mixer in `list`: the floor count over its
/// record arrays `arrays`, with the curve's floor `floor`. Whether it
/// recorded anything (as [`after_filter`]).
pub(crate) fn after_mixer(list: &HostList, arrays: &[Mixed], floor: f32) -> bool {
    if mode() == Mode::Off || arrays.is_empty() {
        return false;
    }
    let (Some(host), Some(passes)) = (host(), passes()) else {
        refused(NO_PASS);
        return false;
    };
    let mut recorded = false;
    for a in arrays {
        let form = u8::from(writable(&a.count)) | u8::from(writable(&a.records)) << 1 | u8::from(writable(&a.outputs)) << 2;
        let Some((root, pso)) = passes.floor[usize::from(form)]
            .get_or_init(|| {
                use ours::{FLOOR_COUNT, FLOOR_COUNTS, FLOOR_OUTPUTS, FLOOR_RECORDS};
                let code = ours::mixer_floor_cs(form);
                let views =
                    [(form & 1 != 0, FLOOR_COUNT), (form & 2 != 0, FLOOR_RECORDS), (form & 4 != 0, FLOOR_OUTPUTS), (true, FLOOR_COUNTS)];
                make(&host.device, ours::FLOOR_DWORDS, &views, &code, "cache rooms floor count")
            })
            .as_ref()
        else {
            refused(NO_PASS);
            continue;
        };
        let bytes = |r: &Range| r.2.min(u64::from(u32::MAX)) as u32;
        let constants: [u32; ours::FLOOR_DWORDS as usize] =
            [a.word, bytes(&a.records), bytes(&a.outputs), bytes(&a.count), floor.to_bits(), 0, 0, 0];
        let groups = ours::floor_groups(u64::from(bytes(&a.records)), u64::from(bytes(&a.outputs)));
        if RECORDED[1].fetch_add(1, Ordering::Relaxed) == 0 {
            tracing::info!(form, floor, groups, "cache rooms: the light mixer's floor count's first pass");
        }
        list.keep(&a.count.0.buffer);
        list.keep(&a.records.0.buffer);
        list.keep(&a.outputs.0.buffer);
        list.keep(&passes.counts);
        let l = &list.list;
        // The mixer's writes, before ours (once: ours only read them, and
        // write nothing of the title's; a later writer of them comes after
        // a barrier of the title's, which waits for ours too).
        if !recorded {
            uav_barrier(l);
        }
        // SAFETY: an open list; live buffers the list keeps; the root
        // signature, pipeline and counters live as long as the process; the
        // pass reads no word past the bytes it is given, and the caller
        // checked each holds at least one element.
        unsafe {
            l.SetComputeRootSignature(root);
            l.SetPipelineState(pso);
            l.SetComputeRoot32BitConstants(0, constants.len() as u32, constants.as_ptr().cast(), 0);
            set_view(l, 1, form & 1 != 0, &a.count);
            set_view(l, 2, form & 2 != 0, &a.records);
            set_view(l, 3, form & 4 != 0, &a.outputs);
            l.SetComputeRootUnorderedAccessView(4, passes.counts.GetGPUVirtualAddress());
            if crate::launches::ours_sent([groups, 1, 1], "cache rooms floor count") {
                l.Dispatch(groups, 1, 1);
            }
        }
        recorded = true;
    }
    recorded
}

/// The counters as the last line left them, and its frame.
static LAST: Mutex<Option<([u64; COUNT_WORDS + 2], u64)>> = Mutex::new(None);

/// The counters line, every 5 s while the mode is not off (`None` then).
pub(crate) fn line() -> Option<String> {
    if mode() == Mode::Off {
        return None;
    }
    let passes = passes()?;
    let mut now = [0u64; COUNT_WORDS + 2];
    // SAFETY: the counters' mapped words, which only our passes write (as
    // whole aligned dwords).
    for (n, v) in now.iter_mut().take(COUNT_WORDS).enumerate() {
        *v = u64::from(unsafe { (passes.counted as *const u32).add(n).read_volatile() });
    }
    for n in 0..2 {
        now[COUNT_WORDS + n] = RECORDED[n].load(Ordering::Relaxed);
    }
    let frame = crate::frame::current();
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    let (was, at) = last.unwrap_or(([0; COUNT_WORDS + 2], frame.saturating_sub(1)));
    *last = Some((now, frame));
    drop(last);
    // (The words wrap at 2^32: a difference taken in 32 bits.)
    let delta = |n: usize| {
        if n < COUNT_WORDS { (now[n] as u32).wrapping_sub(was[n] as u32) as u64 } else { now[n] - was[n] }
    };
    let frames = frame.saturating_sub(at).max(1) as f64;
    let per_frame = |n: usize| delta(n) as f64 / frames;
    let census = delta(COUNT_WORDS);
    let per_census = |n: usize| if census == 0 { 0.0 } else { delta(n) as f64 / census as f64 };
    let refusals: Vec<String> = REFUSED
        .iter()
        .zip(&REFUSALS)
        .map(|(why, n)| (why, n.load(Ordering::Relaxed)))
        .filter(|(_, n)| *n > 0)
        .map(|(why, n)| format!("{why}: {n}"))
        .collect();
    Some(format!(
        "cache rooms (VICTORY_CACHE_ROOMS={}): adaptive records at the floor {:.1}/frame of {:.1} adaptive, {:.1} light mixer \
         records read ({:.1} floor counts/frame); grid entries a census pass: {:.1} with no room, {:.1} with a room or \
         exterior ({:.1} census passes/frame); not run since the start: {}",
        match mode() {
            Mode::On => "1",
            _ => "count",
        },
        per_frame(4),
        per_frame(3),
        per_frame(2),
        per_frame(COUNT_WORDS + 1),
        per_census(0),
        per_census(1),
        per_frame(COUNT_WORDS),
        if refusals.is_empty() { "none".to_owned() } else { refusals.join(", ") },
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn modes_from_the_variable() {
        assert_eq!(parse(None), Ok(Mode::Off));
        assert_eq!(parse(Some("0")), Ok(Mode::Off));
        assert_eq!(parse(Some("off")), Ok(Mode::Off));
        assert_eq!(parse(Some("count")), Ok(Mode::Count));
        assert_eq!(parse(Some("1")), Ok(Mode::On));
        assert_eq!(parse(Some("on")), Ok(Mode::On));
        assert!(parse(Some("2")).is_err());
    }

    #[test]
    fn programs_by_their_names() {
        let named = |name: &[u8]| {
            let mut bytes = b"DXBC....indirect_light_probes:".to_vec();
            bytes.extend_from_slice(name);
            role_of(&bytes)
        };
        assert_eq!(named(b"CS_IrradianceCache_SpatialFilter_Separable_4e4e8408_Wrapped\0"), Role::Filter);
        assert_eq!(named(b"CS_IrradianceCache_SpatialFilter_56d70a8d_Wrapped\0"), Role::Filter);
        assert_eq!(named(b"LightMixOutputCS_Scene_Lights_352ecd94_Wrapped\0"), Role::Mixer);
        // The emitters' mixer binds what was never captured: not counted.
        assert_eq!(named(b"LightMixOutputCS_Scene_Emitters_352ecd94_Wrapped\0"), Role::None);
        // Other filters and mixers are not the cache's.
        assert_eq!(named(b"CS_Primary_SpatialFilter_79016aae_Wrapped\0"), Role::None);
        assert_eq!(named(b"LightMixOutputCS_CombinedThrow_ff132898_Wrapped\0"), Role::None);
        assert_eq!(named(b"CS_IrradianceCache_InsideGeometryCheck_84728ffd_Wrapped\0"), Role::None);
    }

    #[test]
    fn the_grid_by_the_cache_constants() {
        // ph6: 5 cascades of 32 x 32 x 32: the 655,360-byte grid view.
        assert_eq!(grid_bytes_of(5, 32, 32), Some(655_360));
        assert_eq!(grid_bytes_of(0, 32, 32), None);
        assert_eq!(grid_bytes_of(5, 0, 32), None);
        assert_eq!(grid_bytes_of(5, 32, 4096), None);
    }

    /// The passes' root signatures and pipelines, in every form (needs a
    /// device: returns at once without one).
    #[test]
    fn the_passes_build() {
        let Some(host) = host() else {
            return;
        };
        use ours::{CENSUS_COUNTS, CENSUS_GRID, FLOOR_COUNT, FLOOR_COUNTS, FLOOR_OUTPUTS, FLOOR_RECORDS};
        for grid_uav in [false, true] {
            let views = [(grid_uav, CENSUS_GRID), (true, CENSUS_COUNTS)];
            assert!(make(&host.device, ours::CENSUS_DWORDS, &views, &ours::cache_census_cs(grid_uav), "test").is_some());
        }
        for form in 0..8u8 {
            let views =
                [(form & 1 != 0, FLOOR_COUNT), (form & 2 != 0, FLOOR_RECORDS), (form & 4 != 0, FLOOR_OUTPUTS), (true, FLOOR_COUNTS)];
            assert!(make(&host.device, ours::FLOOR_DWORDS, &views, &ours::mixer_floor_cs(form), "test").is_some(), "{form}");
        }
    }
}
