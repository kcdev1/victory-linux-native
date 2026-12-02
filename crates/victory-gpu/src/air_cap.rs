//! Caps on two volumes of light that missed rays fill
//! (`VICTORY_AIR_CAP=<factor>`, `VICTORY_VOLUME_CAP=<factor>`; both off
//! unless set).
//!
//! THEY ARE BOUNDS, NOT CURES. Each hides light above a level; neither
//! makes the light right. What is wrong, as far as it is established:
//!
//! - The volume (`VICTORY_VOLUME_CAP`). The title lights its see-through
//!   surfaces and particles from a volume before the eye (32x16 cells, 64
//!   deep, R11G11B10, with a second image of directions) that rays of its
//!   own fill: `indirect_light_probes:CS_GatherAlphaVBuffer[_WithFar]`,
//!   `CS_ShadeAlpha`, `CS_VarianceFilterAlpha`, `CS_SpatialFilterAlpha`
//!   (36f04a4ed0ad1d9b, b80cd30e37e3fa05, 5964b734c70b91eb,
//!   0b922bb75dab88ed in our frame listing l48, frame 1291). The gather is
//!   one of the title's tracers; with the structure builder off it walks
//!   address 0 and every ray misses (`crate::pipeline::leave_out`), so
//!   each cell is shaded as a miss: the sky's light from every direction,
//!   in a room too. mandy (915f7654b, after KyleS98/VIctory-Neo a6e85c6)
//!   saw it as white specks all over a room: dust lit as under the open
//!   sky. In l48 that volume is also read by the particles' light atlas
//!   and by many draws.
//! - The air (`VICTORY_AIR_CAP`). What the air scatters towards the eye is
//!   kept in another volume (80x46 cells in l48, R11G11B10). 32 programs
//!   write it first, each binding the volume above at its table 0, dword
//!   632; `scattering_transmittance_system:
//!   CS_AccumulateLocalLightInscatteringVolume` (b7de1a805fbbac3c) writes
//!   it last, and one program (e10bafd88a7467ad) then sums it along the
//!   view. foxhound (crates/victory-gpu/src/ambient.rs, 4000506) says "the
//!   air of a room is lit by the same probes: without rays they hold the
//!   sky's light indoors too, a brown veil at sunset", and bounds it
//!   after that last program. Its evidence is the picture alone (a milky
//!   haze indoors gone at 1.5); nobody measured what the cells hold.
//!   shortcut: that the air's wrong light is the volume's above is read
//!   from the bindings of one frame, not from the programs' code.
//!
//! The cure is rays that hit (the builder, or host rays for the gather:
//! tools/others-study-2026-12-01/plan-ray-tracing.md, step 6a). Until
//! then, after each dispatch of the two programs named (direct or
//! indirect, found by the name their shader container carries), the
//! image they wrote (the air's at table 1, dword 32; the volume's at
//! table 1, dword 24) goes through one pass of ours
//! (`victory_shader::emit::ours::volume_cap_cs`, emitted DXIL, one thread
//! a texel): a texel whose level (Rec. 709) is above the cap is scaled
//! down to it, hue kept; every other texel is not written.
//!
//! WHAT THE CAP HIDES: everything above it, right or wrong. The cap is
//! `factor` times the level of the constant ambient light
//! (`crate::ambient::constant_level`: `VICTORY_AMBIENT`'s 0.6 times its
//! tint, 0.589). That is a level of this layer's own, the same indoors
//! and out, at noon and at night. foxhound's and mandy's caps follow an
//! estimate of the room's light made from the frame (a slow mean of what
//! visible surfaces send out, and the light gathered at each screen
//! point); this tree has no such estimate (its bounce estimate,
//! `VICTORY_AMBIENT_GI`, is made relative to the same constant). So:
//! - in a room, a missed ray's sky (10 to 30 in a capture of foxhound's,
//!   against 0.01 to 0.1 for the room) is cut, and so is a lamp's shaft,
//!   a fire's glow or the sun through a window where it is brighter than
//!   the cap;
//! - outdoors by day the sky's light in the air and on smoke and glass is
//!   right, of the sky's order, and is cut all the same: darker fog,
//!   smoke and glass. A factor that leaves the outdoors alone leaves most
//!   of a room's haze too.
//!
//! So the switches are first a question to a run (does the haze or do the
//! specks leave with the cap low, and so come from these volumes), and a
//! picture with them is not right for being cleaner.
//!
//! A NaN is not decided: a texel with a NaN channel is left as it is and
//! counted (mandy clears such cells to no light; a NaN is summed along
//! every view ray). An infinite channel counts as the largest value the
//! format holds, so the scaled texel is a number.
//!
//! Counted, on a line every 5 s for each cap that is on ([`lines`]): the
//! texels held a frame of those looked at, how many of them were far
//! over the cap (more than eight times: light of another order, where a
//! shaft trimmed is not), the texels with a NaN, the passes a frame, and
//! since the start the dispatches the pass did not follow, by why.
//!
//! Not while the structure builder runs (the title's rays fill the
//! volumes then). With `VICTORY_HOST_RT=probes` they stay: the gather is
//! not one of the programs given host rays.
//!
//! Frame time: one dispatch of 4x4x4 threads a group over the volume
//! after its program (the volume's 32,768 texels: 512 groups; the air's
//! 80x46 by its depth), between two barriers, one load a texel and a
//! store where it is held. Recorded on the thread that records the
//! title's list. With both unset: one read of the switches per compute
//! container and one compare per dispatch (no program has a role).

use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R11G11B10_FLOAT;

use crate::host::{HostList, host};
use crate::object::This;
use victory_shader::emit::ours;

/// The last program that writes what the air scatters, by the start of
/// its name, and where: root parameter and dword offset in its table.
const AIR: &[u8] = b"CS_AccumulateLocalLightInscatteringVolume";
const AIR_AT: (u8, u32) = (1, 32);
/// The last program that writes the light of see-through surfaces and
/// particles, and where (its dword 16 is the image of directions).
const VOLUME: &[u8] = b"CS_SpatialFilterAlpha";
const VOLUME_AT: (u8, u32) = (1, 24);

/// What a program is to this module.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) enum Role {
    #[default]
    None,
    Air,
    Volume,
}

/// The switch, the name on the line and the place of each role's image.
const ROLES: [(&str, &str, (u8, u32)); 2] =
    [("VICTORY_AIR_CAP", "air cap", AIR_AT), ("VICTORY_VOLUME_CAP", "volume cap", VOLUME_AT)];

impl Role {
    /// Its place in [`ROLES`] and the counters; `None` for no role.
    fn index(self) -> Option<usize> {
        match self {
            Role::None => None,
            Role::Air => Some(0),
            Role::Volume => Some(1),
        }
    }
}

/// The role of shader container `bytes`, by the name it carries.
fn role_of(bytes: &[u8]) -> Role {
    let named = |name: &[u8]| bytes.windows(name.len()).any(|w| w == name);
    if named(AIR) {
        Role::Air
    } else if named(VOLUME) {
        Role::Volume
    } else {
        Role::None
    }
}

/// The role of compute container `bytes` for this run: none unless its
/// cap is on (no container is scanned while both are off).
pub(crate) fn role(stage: &str, bytes: &[u8]) -> Role {
    let on = factors();
    if stage != "compute" || on == [None; 2] {
        return Role::None;
    }
    let role = role_of(bytes);
    if role.index().is_some_and(|n| on[n].is_some()) { role } else { Role::None }
}

/// Where `role`'s program writes its image: root parameter and dword
/// offset in its table.
pub(crate) fn place(role: Role) -> Option<(u8, u32)> {
    role.index().map(|n| ROLES[n].2)
}

/// A cap's factor from its switch's value: `None` for off (unset, empty,
/// `off` or 0), `Err` for a value that is no factor (to be logged; off).
fn parse(value: Option<&str>) -> Result<Option<f32>, String> {
    let Some(value) = value.map(str::trim).filter(|v| !v.is_empty() && !v.eq_ignore_ascii_case("off")) else {
        return Ok(None);
    };
    match value.parse::<f32>() {
        Ok(factor) if factor.is_finite() && factor >= 0.0 => Ok(Some(factor).filter(|f| *f > 0.0)),
        _ => Err(value.to_owned()),
    }
}

/// The factors of this run by role ([`ROLES`]), read once (and logged).
fn factors() -> [Option<f32>; 2] {
    static SET: OnceLock<[Option<f32>; 2]> = OnceLock::new();
    *SET.get_or_init(|| {
        let read = |n: usize| {
            let (switch, name, _) = ROLES[n];
            let value = std::env::var(switch).ok();
            parse(value.as_deref()).unwrap_or_else(|bad| {
                tracing::warn!(switch, value = %bad, "{name}: the value is a factor above 0, 0 or off: off");
                None
            })
        };
        let set = [read(0), read(1)];
        if let Some(factor) = set[0] {
            tracing::info!(
                factor,
                "air cap: what the air scatters is held to this many times the constant ambient light's level, after \
                 the last program that writes it (VICTORY_AIR_CAP); a bound on what missed rays leave, which cuts right \
                 light above it too; texels held are counted every 5 s"
            );
        }
        if let Some(factor) = set[1] {
            tracing::info!(
                factor,
                "volume cap: the light of see-through surfaces and particles is held to this many times the constant \
                 ambient light's level, after the last program that writes it (VICTORY_VOLUME_CAP); a bound on what \
                 missed rays leave, which cuts right light above it too; texels held are counted every 5 s"
            );
        }
        set
    })
}

/// Why a dispatch of a role's program was not followed by the pass, by
/// its counter.
const REFUSED: [&str; 6] = [
    "the structure builder runs",
    "the program writes no image at the dword",
    "no texture view at the dword",
    "no host copy",
    "not a one-level R11G11B10 volume shaders write",
    "no pass made",
];
static REFUSALS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];
pub(crate) const BUILDER: usize = 0;
pub(crate) const NOT_WRITTEN: usize = 1;
pub(crate) const NO_VIEW: usize = 2;
const NO_COPY: usize = 3;
const NOT_VOLUME: usize = 4;
const NO_PASS: usize = 5;

/// Counts a dispatch the pass did not follow; the first of each reason is
/// said.
pub(crate) fn refused(why: usize) {
    if REFUSALS[why].fetch_add(1, Ordering::Relaxed) == 0 {
        tracing::info!(why = REFUSED[why], "air and volume caps: a dispatch not followed (the first for this reason)");
    }
}

/// Views used in turn: more than the passes of every list in flight.
const SLOTS: u32 = 256;

/// Words of the counters a role has.
const COUNTED: usize = ours::VOLUME_CAP_COUNTED.len();

/// The pass on the host: its root signature (the constants, the counters
/// as a root UAV, the volume from the heap by index), its pipeline, a
/// heap of views used in turn and the counters, a CPU-mapped buffer the
/// pass adds to.
struct Pass {
    root: ID3D12RootSignature,
    pipeline: ID3D12PipelineState,
    views: ID3D12DescriptorHeap,
    step: u32,
    next: AtomicU32,
    counts: ID3D12Resource,
    counted: usize,
}
// SAFETY: D3D12 objects are free-threaded; the mapped words are only read.
unsafe impl Send for Pass {}
// SAFETY: as above.
unsafe impl Sync for Pass {}

/// The pass's root signature: its constants at `b0` of the emitter's user
/// data space, the counters as a root UAV at its register; the volume
/// comes from the heap by the index the constants give.
#[cfg(not(windows))]
fn pass_root(device: &ID3D12Device) -> windows::core::Result<ID3D12RootSignature> {
    use victory_shader::emit::{ROOT_CBV_SPACE, USER_DATA_SPACE};
    let params = [
        D3D12_ROOT_PARAMETER1 {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
            Anonymous: D3D12_ROOT_PARAMETER1_0 {
                Constants: D3D12_ROOT_CONSTANTS {
                    ShaderRegister: 0,
                    RegisterSpace: USER_DATA_SPACE,
                    Num32BitValues: ours::VOLUME_CAP_DWORDS,
                },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        },
        D3D12_ROOT_PARAMETER1 {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_UAV,
            Anonymous: D3D12_ROOT_PARAMETER1_0 {
                Descriptor: D3D12_ROOT_DESCRIPTOR1 {
                    ShaderRegister: ours::VOLUME_CAP_COUNTS.into(),
                    RegisterSpace: ROOT_CBV_SPACE,
                    Flags: D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE,
                },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        },
    ];
    crate::host::own_root(device, &params, D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED, "volume cap")
}

/// Windows: not made (its HLSL is in the emitter's comment; the switches
/// then do nothing, and the line says "no pass made").
#[cfg(windows)]
fn pass_root(_: &ID3D12Device) -> windows::core::Result<ID3D12RootSignature> {
    Err(windows::core::Error::from_hresult(windows::Win32::Foundation::E_NOTIMPL))
}

fn make_pass(host: &crate::host::Host) -> windows::core::Result<Pass> {
    let device = &host.device;
    let root = pass_root(device)?;
    let code = ours::volume_cap_cs();
    let kind = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
    let failed = || windows::core::Error::from_hresult(windows::Win32::Foundation::E_FAIL);
    let (counts, data) = host.shared_buffer(256).ok_or_else(failed)?;
    // SAFETY: the buffer's own mapped words, before any pass.
    unsafe { std::ptr::write_bytes(data, 0, 256) };
    // SAFETY: plain creations; the pipeline's description points at live
    // data and never releases its pointer.
    unsafe {
        let pipeline = device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::transmute_copy(&root),
            CS: D3D12_SHADER_BYTECODE {
                pShaderBytecode: code.as_ptr().cast(),
                BytecodeLength: code.len(),
            },
            ..Default::default()
        })?;
        Ok(Pass {
            root,
            pipeline,
            views: device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: kind,
                NumDescriptors: SLOTS,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                NodeMask: 0,
            })?,
            step: device.GetDescriptorHandleIncrementSize(kind),
            next: AtomicU32::new(0),
            counts,
            counted: data as usize,
        })
    }
}

fn pass() -> Option<&'static Pass> {
    static PASS: OnceLock<Option<Pass>> = OnceLock::new();
    PASS.get_or_init(|| {
        make_pass(host()?)
            .inspect_err(|e| tracing::warn!(error = %e, "no volume cap pass (VICTORY_AIR_CAP, VICTORY_VOLUME_CAP)"))
            .ok()
    })
    .as_ref()
}

fn uav_barrier(list: &ID3D12GraphicsCommandList) {
    let barrier = D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
        ..Default::default()
    };
    // SAFETY: an open list; the barrier names no resource (all of them).
    unsafe { list.ResourceBarrier(&[barrier]) };
}

/// Passes recorded and texels they looked at, by role.
static RECORDED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
static TEXELS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// The cap of a role with `factor`: that many times the constant light's
/// level.
fn cap_of(factor: f32) -> f32 {
    factor * crate::ambient::constant_level()
}

/// After a dispatch of `role`'s program in `list`: the cap on `volume`,
/// the image it wrote. Whether it recorded the pass: the list's descriptor
/// heap, compute root signature and pipeline are then ours, and the
/// caller sets the title's again.
pub(crate) fn after(list: &HostList, role: Role, volume: This) -> bool {
    let Some(n) = role.index() else {
        return false;
    };
    let Some(factor) = factors()[n] else {
        return false;
    };
    let Some(host) = host() else {
        return false;
    };
    let Some(texture) = crate::resource::host_resource(volume) else {
        refused(NO_COPY);
        return false;
    };
    // SAFETY: a live resource.
    let d = unsafe { texture.GetDesc() };
    // One level, every slice: the view below covers no more and no less.
    if d.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE3D
        || d.Format != DXGI_FORMAT_R11G11B10_FLOAT
        || d.Flags.0 & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 == 0
        || d.MipLevels != 1
        || d.Width == 0
        || d.Width > u64::from(u32::MAX)
        || d.Height == 0
        || d.DepthOrArraySize == 0
    {
        if REFUSALS[NOT_VOLUME].load(Ordering::Relaxed) == 0 {
            tracing::warn!(
                name = ROLES[n].1,
                dimension = d.Dimension.0,
                format = d.Format.0,
                flags = d.Flags.0,
                width = d.Width,
                height = d.Height,
                depth = d.DepthOrArraySize,
                levels = d.MipLevels,
                "no cap: the image is not a one-level R11G11B10 3D texture shaders write (said once)"
            );
        }
        refused(NOT_VOLUME);
        return false;
    }
    let Some(pass) = pass() else {
        refused(NO_PASS);
        return false;
    };
    let size = [d.Width as u32, d.Height, u32::from(d.DepthOrArraySize)];
    let cap = cap_of(factor);
    if RECORDED[n].fetch_add(1, Ordering::Relaxed) == 0 {
        tracing::info!(
            name = ROLES[n].1,
            factor,
            cap,
            width = size[0],
            height = size[1],
            depth = size[2],
            "air and volume caps: a cap's first pass"
        );
    }
    TEXELS[n].fetch_add(u64::from(size[0]) * u64::from(size[1]) * u64::from(size[2]), Ordering::Relaxed);
    #[cfg(feature = "diagnostics")]
    list.note_op(|| {
        format!("{} {factor} (level {cap}) on {:#x} {}x{}x{}", ROLES[n].1, volume as usize, size[0], size[1], size[2])
    });
    list.keep(texture);
    list.keep(&pass.counts);
    // The pass wants the image in the unordered-access state, which its
    // program left it in.
    const UNORDERED_ACCESS: u32 = 0x8;
    crate::list::ensure_state(list, volume, UNORDERED_ACCESS);
    let slot = pass.next.fetch_add(1, Ordering::Relaxed) % SLOTS;
    let constants: [u32; ours::VOLUME_CAP_DWORDS as usize] =
        [slot, size[0], size[1], size[2], cap.to_bits(), (n * COUNTED) as u32, 0, 0];
    let l = &list.list;
    // The program's writes, before ours.
    uav_barrier(l);
    // SAFETY: an open list; a live texture the list keeps, in the
    // unordered-access state; a view in a slot of our heap that no list in
    // flight still reads (more slots than passes in flight); the heap, the
    // root signature, the pipeline and the counters live as long as the
    // process; the pass reads and writes no texel outside the size it is
    // given, which is the texture's.
    unsafe {
        let view = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: DXGI_FORMAT_R11G11B10_FLOAT,
            ViewDimension: D3D12_UAV_DIMENSION_TEXTURE3D,
            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                Texture3D: D3D12_TEX3D_UAV {
                    MipSlice: 0,
                    FirstWSlice: 0,
                    WSize: size[2],
                },
            },
        };
        let at = D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: pass.views.GetCPUDescriptorHandleForHeapStart().ptr + (slot * pass.step) as usize,
        };
        host.device
            .CreateUnorderedAccessView(texture, None::<&ID3D12Resource>, Some(&view), at);
        l.SetDescriptorHeaps(&[Some(pass.views.clone())]);
        l.SetComputeRootSignature(&pass.root);
        l.SetPipelineState(&pass.pipeline);
        l.SetComputeRoot32BitConstants(0, constants.len() as u32, constants.as_ptr().cast(), 0);
        l.SetComputeRootUnorderedAccessView(u32::from(ours::VOLUME_CAP_COUNTS), pass.counts.GetGPUVirtualAddress());
        let groups = size.map(|s| s.div_ceil(ours::VOLUME_CAP_GROUP));
        if crate::launches::ours_sent(groups, "volume cap") {
            // Among the list's launches, so that a device loss in or right
            // after this pass names it and not the title's dispatch before.
            crate::launches::note(list, crate::launches::Kind::Ours("volume cap"), 0, groups);
            l.Dispatch(groups[0], groups[1], groups[2]);
        }
    }
    // Ours, before whatever reads or writes the image next.
    uav_barrier(l);
    true
}

/// What a line is made of, for one role: the counters' words, then the
/// passes and the texels they looked at.
type Counts = [u64; COUNTED + 2];

/// The counters as the last lines left them, and their frame.
static LAST: Mutex<Option<([Counts; 2], u64)>> = Mutex::new(None);

/// The counters' lines, every 5 s: one for each cap that is on (none
/// while both are off).
pub(crate) fn lines() -> Vec<String> {
    let on = factors();
    if on == [None; 2] {
        return Vec::new();
    }
    // (No pass yet: no dispatch of a role's program was followed, and the
    // words are 0. Asking makes none.)
    let words = |n: usize| -> [u32; COUNTED] {
        if RECORDED[0].load(Ordering::Relaxed) + RECORDED[1].load(Ordering::Relaxed) == 0 {
            return [0; COUNTED];
        }
        let Some(pass) = pass() else {
            return [0; COUNTED];
        };
        // SAFETY: the counters' mapped words, which only our pass writes
        // (as whole aligned dwords).
        std::array::from_fn(|k| unsafe { (pass.counted as *const u32).add(n * COUNTED + k).read_volatile() })
    };
    let now: [Counts; 2] = std::array::from_fn(|n| {
        let words = words(n);
        std::array::from_fn(|k| match k.checked_sub(COUNTED) {
            None => u64::from(words[k]),
            Some(0) => RECORDED[n].load(Ordering::Relaxed),
            Some(_) => TEXELS[n].load(Ordering::Relaxed),
        })
    });
    let frame = crate::frame::current();
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    let (was, at) = last.unwrap_or(([[0; COUNTED + 2]; 2], frame.saturating_sub(1)));
    *last = Some((now, frame));
    drop(last);
    let frames = frame.saturating_sub(at).max(1);
    let refusals: Vec<String> = REFUSED
        .iter()
        .zip(&REFUSALS)
        .map(|(why, n)| (why, n.load(Ordering::Relaxed)))
        .filter(|(_, n)| *n > 0)
        .map(|(why, n)| format!("{why}: {n}"))
        .collect();
    let refusals = if refusals.is_empty() { "none".to_owned() } else { refusals.join(", ") };
    (0..2)
        .filter_map(|n| {
            let factor = on[n]?;
            // (The card's words wrap at 2^32: a difference taken in 32 bits.)
            let delta: Counts = std::array::from_fn(|k| {
                if k < COUNTED {
                    u64::from((now[n][k] as u32).wrapping_sub(was[n][k] as u32))
                } else {
                    now[n][k] - was[n][k]
                }
            });
            Some(text(n, factor, cap_of(factor), delta, frames, &refusals))
        })
        .collect()
}

/// A line's text for role `n`: its counters' change `delta` over `frames`
/// frames.
fn text(n: usize, factor: f32, cap: f32, delta: Counts, frames: u64, refusals: &str) -> String {
    let (switch, name, _) = ROLES[n];
    let per_frame = |k: usize| delta[k] as f64 / frames as f64;
    let texels = delta[COUNTED + 1];
    let share = if texels == 0 { 0.0 } else { 100.0 * delta[0] as f64 / texels as f64 };
    format!(
        "{name} ({switch}={factor}, level {cap:.3}): {:.1} texels held/frame of {:.1} looked at ({share:.2}%), {:.1} of \
         them far over (more than {} times the cap), {:.1} with a NaN left as they were, {:.2} passes/frame: {}; \
         dispatches not followed since the start (both caps): {refusals}",
        per_frame(0),
        per_frame(COUNTED + 1),
        per_frame(1),
        ours::VOLUME_CAP_FAR,
        per_frame(2),
        per_frame(COUNTED),
        match (delta[COUNTED], delta[0]) {
            (0, _) => "NOT engaged, its program was not dispatched or not followed",
            (_, 0) => "engaged, nothing was over the cap",
            _ => "engaged",
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn off_unless_a_factor_is_set() {
        assert_eq!(parse(None), Ok(None));
        assert_eq!(parse(Some("")), Ok(None));
        assert_eq!(parse(Some(" off ")), Ok(None));
        assert_eq!(parse(Some("OFF")), Ok(None));
        assert_eq!(parse(Some("0")), Ok(None));
        assert_eq!(parse(Some("0.0")), Ok(None));
        assert_eq!(parse(Some("1.5")), Ok(Some(1.5)));
        assert_eq!(parse(Some(" 4 ")), Ok(Some(4.0)));
        for bad in ["-1", "inf", "NaN", "on", "1,2", "1.5x"] {
            assert!(parse(Some(bad)).is_err(), "{bad}");
        }
    }

    #[test]
    fn programs_by_their_names() {
        let named = |name: &[u8]| {
            let mut bytes = b"DXBC....".to_vec();
            bytes.extend_from_slice(name);
            role_of(&bytes)
        };
        assert_eq!(
            named(b"scattering_transmittance_system:CS_AccumulateLocalLightInscatteringVolume_7e2f5eef_Wrapped\0"),
            Role::Air
        );
        assert_eq!(named(b"indirect_light_probes:CS_SpatialFilterAlpha_08e7839f_Wrapped\0"), Role::Volume);
        // The programs before them in their chains, the cache's filter and
        // the other programs of the air's system are not theirs.
        for other in [
            &b"indirect_light_probes:CS_VarianceFilterAlpha_b92710bc_Wrapped\0"[..],
            b"indirect_light_probes:CS_ShadeAlpha_68a7b5b7_Wrapped\0",
            b"indirect_light_probes:CS_GatherAlphaVBuffer_WithFar_e491b82f_Wrapped\0",
            b"indirect_light_probes:CS_IrradianceCache_SpatialFilter_56d70a8d_Wrapped\0",
            b"scattering_transmittance_system:CS_ApplyDiffusionInScattering_4d282595_Wrapped\0",
            b"scattering_transmittance_system:CS_IndirectApplyDiffusionInScattering_HeatHaze_c909c675_Wrapped\0",
            b"",
        ] {
            assert_eq!(named(other), Role::None, "{}", String::from_utf8_lossy(other));
        }
    }

    #[test]
    fn each_role_has_its_place_and_its_words() {
        assert_eq!(place(Role::Air), Some((1, 32)));
        assert_eq!(place(Role::Volume), Some((1, 24)));
        assert_eq!(place(Role::None), None);
        assert_eq!((Role::Air.index(), Role::Volume.index(), Role::None.index()), (Some(0), Some(1), None));
        // Both roles' words fit the counters buffer.
        assert!(2 * COUNTED * 4 <= 256);
    }

    #[test]
    fn the_line_says_whether_the_cap_engaged() {
        // 150 frames: one pass a frame over 80x46x64 texels, 1,200 held a
        // frame, 900 of them far over.
        let texels = 80 * 46 * 64 * 150;
        assert_eq!(
            text(0, 1.5, 0.883, [180_000, 135_000, 0, 150, texels], 150, "none"),
            "air cap (VICTORY_AIR_CAP=1.5, level 0.883): 1200.0 texels held/frame of 235520.0 looked at (0.51%), 900.0 \
             of them far over (more than 8 times the cap), 0.0 with a NaN left as they were, 1.00 passes/frame: \
             engaged; dispatches not followed since the start (both caps): none"
        );
        let quiet = text(1, 4.0, 2.355, [0, 0, 30, 150, 32_768 * 150], 150, "none");
        assert!(quiet.starts_with("volume cap (VICTORY_VOLUME_CAP=4, level 2.355): 0.0 texels held/frame of 32768.0"));
        assert!(quiet.contains("0.2 with a NaN left as they were"), "{quiet}");
        assert!(quiet.contains(": engaged, nothing was over the cap; "), "{quiet}");
        let none = text(0, 1.5, 0.883, [0; COUNTED + 2], 150, "the structure builder runs: 300");
        assert!(none.contains(": NOT engaged, its program was not dispatched or not followed; "), "{none}");
        assert!(none.ends_with("(both caps): the structure builder runs: 300"), "{none}");
    }

    /// The pass's root signature and pipeline (needs a device: returns at
    /// once without one).
    #[test]
    fn the_pass_builds() {
        let Some(host) = host() else {
            return;
        };
        assert!(make_pass(host).is_ok());
    }
}
