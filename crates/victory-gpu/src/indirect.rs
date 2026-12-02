//! Indirect execution's arguments, bounded before the GPU reads them. The
//! title's own compute passes write most of them; a pass we drop or
//! translate wrongly leaves whatever the memory held, and a draw of four
//! billion vertices or a dispatch past the host's limits runs until the
//! host resets the display driver. So active records are copied and clamped
//! on the GPU into a device-local scratch buffer, just before execution, by a
//! compute shader of ours (HLSL compiled by the system's compiler, a 5.1
//! shader; its root signature is made beside it), leaving the title's
//! argument and count buffers untouched. On Linux there is no system
//! compiler: `VICTORY_CLAMP_DXBC` names the shader compiled ahead of time
//! (DXBC, e.g. by Wine's `D3DCompile` as `cs_5_1`; derived data, kept
//! outside the repository), else DXC compiles it, as 6.0, if
//! `VICTORY_DXCOMPILER` names one, else the same code is emitted as DXIL
//! (`victory_shader::emit::ours::clamp_cs`, its root views elsewhere: see
//! [`root_signature`]).
//!
//! The source keeps to what Wine's compiler takes as well as Microsoft's:
//! it has no methods on byte address buffers (`Load`, `Store`) and ignores
//! a `RootSignature` attribute. So the buffers are structured buffers of
//! `uint`, which a root descriptor can be, and records are indexed in
//! words: [`validate_layout`] refuses offsets and strides that are not
//! multiples of 4.
//!
//! When a count buffer is given, threads at or past `min(max, count)` return
//! immediately without charging the list's budget or reading uninitialized
//! tail slots. Each list has a budget (2^27 vertex instances or threads,
//! groups counted as 64 threads, mesh groups as 128): active records past it
//! run empty, saturating without 32-bit wraparound so a list of thousands of
//! garbage records cannot run for seconds either. Records of a window
//! clamped ahead of their draws that look unfilled are left empty at no
//! cost ([`bound_ahead`]); with `VICTORY_CLAMP_STRICT=1` so are the records
//! of any list that ask for more than the title draws or dispatches
//! ([`clamp_strict`]). The budget buffer's next words count records cut
//! or left empty, by why (`victory_shader::emit::ours::CLAMP_NOTES`), for
//! the frame line; words after the tally count dispatch and mesh dispatch
//! records with a zero group count beside one that is not
//! (`victory_shader::emit::ours::CLAMP_ZERO_NOTES`), which with
//! [`launch_guard`] (the default) are written wholly empty: no launch
//! with a zero dimension and another not zero reaches the driver.
//!
//! With `VICTORY_MESH_X=1` ([`mesh_x`], off unless set) a mesh dispatch
//! record counts by its first word alone: x groups, x from 1 to 65,535,
//! run as x by 1 by 1 whatever the other two counts hold, as the title's
//! direct mesh dispatches do (a record past 65,535 beside a 0 in y or z
//! runs nothing, as without it). Clamps of their own
//! (`victory_shader::emit::ours::clamp_mesh_x_cs`; with the system's
//! compiler `source_mesh_x`): [`SOURCE`] and a clamp compiled from it
//! ahead of time are what they were.
//!
//! With `VICTORY_DISPATCH_SPLIT=1` ([`dispatch_whole`], off unless set,
//! and only on a host that names 2^20 groups or more as the widest row
//! it runs) a dispatch record of one row, (x, 1, 1) with x from 65,536
//! to 2^20, is written as asked, not cut to 65,535 groups. Nothing is
//! split: the row runs whole. Clamps of their own too
//! (`victory_shader::emit::ours::clamp_wide_cs`; with the system's
//! compiler `source_rules`).
//!
//! shortcut: the bounds (2^24 vertices, 2^26 vertex instances, 65,535
//! groups per dimension and 2^20 per dispatch, one-dimensional mesh
//! dispatches, the budget) cut legitimate work beyond them; raise them if
//! the title needs more.

#[cfg(windows)]
use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
use windows::Win32::Graphics::Direct3D::ID3DBlob;
use windows::Win32::Graphics::Direct3D12::*;
#[cfg(windows)]
use windows::core::s;

use crate::host::{HostList, host, transition};

const SOURCE: &str = r#"
cbuffer Record : register(b0) {
    uint kind;
    uint stride;
    uint records;
    uint args_offset;
    // Bit 0: a count buffer bounds the records. Bit 1: the records are a
    // window clamped ahead of their draws: one that wants for more than can
    // run is left empty and costs nothing. Bit 2: so is a draw record of
    // the window past its first that would need its instances cut. Bit 3:
    // strict, the wants for records ahead hold for any record, and a
    // dispatch or mesh dispatch past 2^22 groups a dimension is left empty,
    // not cut. Bit 4: the tally (what the records charge, by kind, from
    // word 16). Bit 6: the launch guard, a dispatch or mesh dispatch with
    // a zero count beside one that is not is written wholly empty (counted
    // from word 27 either way). Bits 8 to 12: the list's budget's power of
    // two (0: 27). Named has_count before bit 2, flags before bit 3, rules
    // before bit 4, asks before bits 8 to 12 and wants before bit 6: the
    // name tells the sources' DXBC apart.
    uint terms;
    uint count_offset;
};
// Byte offsets and the stride are multiples of 4: indexed in words.
StructuredBuffer<uint> src_args : register(t0);
StructuredBuffer<uint> count_buf : register(t1);
RWStructuredBuffer<uint> dst_args : register(u0);
// The list's work so far (vertex instances, threads): past the budget,
// records run empty.
RWStructuredBuffer<uint> budget : register(u1);
// Groups of one dispatch; more run empty.
static const uint GROUPS = 1u << 20;
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint power = (terms >> 8) & 31u;
    uint BUDGET = 1u << (power == 0u ? 27u : power);
    uint eff_count = records;
    bool ahead = (terms & 2u) != 0;
    bool strict = (terms & 8u) != 0;
    bool whole = (terms & 64u) != 0;
    if ((terms & 1u) != 0) {
        eff_count = min(eff_count, count_buf[count_offset / 4]);
    }
    if (id.x >= eff_count) return;
    uint words = stride / 4;
    uint src_at = args_offset / 4 + id.x * words;
    uint dst_at = id.x * words;
    uint cost;
    uint2 draw_counts = uint2(0, 0);
    uint3 groups = uint3(0, 0, 0);
    // The budget buffer's word that counts why this record was cut or
    // left empty (0: it was not).
    uint note = 0;
    if (kind <= 1) {
        // Draws: vertex or index count, then instances.
        uint2 asked = uint2(src_args[src_at], src_args[src_at + 1]);
        uint most = (1u << 26) / max(min(asked.x, 1u << 24), 1u);
        if ((ahead || strict) && (asked.x > (1u << 24) || asked.y > (1u << 24))) {
            asked = uint2(0, 0);
            note = 3;
        } else if (((ahead && (terms & 4u) != 0 && id.x != 0) || strict) && asked.y > most) {
            // A slot of a pool the title keeps other words in, read as a
            // draw: cut, it would still charge about 2^26.
            asked = uint2(0, 0);
            note = 4;
        } else if (asked.x > (1u << 24) || asked.y > most) {
            note = 5;
        }
        uint count = min(asked.x, 1u << 24);
        uint instances = min(asked.y, (1u << 26) / max(count, 1u));
        cost = count * instances;
        draw_counts = uint2(count, instances);
    } else if (kind == 2) {
        uint3 asked = uint3(src_args[src_at], src_args[src_at + 1], src_args[src_at + 2]);
        uint3 g = min(asked, uint3(65535u, 65535u, 65535u));
        if (asked.x > 65535u || asked.y > 65535u || asked.z > 65535u) {
            note = 6;
        }
        // x * y fits 32 bits; the whole count may not.
        if (g.z != 0 && g.x * g.y > GROUPS / g.z) {
            g = uint3(0, 0, 0);
            note = 7;
        }
        if (strict && max(asked.x, max(asked.y, asked.z)) > (1u << 22)) {
            g = uint3(0, 0, 0);
        }
        // A zero count beside one that is not runs nothing: counted, and
        // with the launch guard written wholly empty.
        if (g.x == 0u && (g.y | g.z) != 0u) {
            note = 27;
        } else if (g.x != 0u && (g.y == 0u || g.z == 0u)) {
            note = 28;
        }
        if (whole && note >= 27u) {
            g = uint3(0, 0, 0);
        }
        cost = g.x * g.y * g.z * 64u;
        groups = g;
    } else {
        // Mesh dispatches: the console's are one-dimensional.
        uint3 g = uint3(src_args[src_at], src_args[src_at + 1], src_args[src_at + 2]);
        // Ahead of its draw, a record over the most a dispatch runs is a
        // slot the title has not filled (the title leaves all
        // ones there): empty, and not counted below either.
        if ((ahead && g.x > 65535u) || (strict && g.x > (1u << 22))) {
            g = uint3(0, 0, 0);
            note = 8;
        } else if (g.x > 65535u || g.y > 1u || g.z > 1u) {
            note = 9;
        }
        // Diagnostics, in the budget buffer's next words: the largest
        // group count a mesh record asked for, and the groups asked in all.
        uint was;
        InterlockedMax(budget[1], g.x, was);
        InterlockedAdd(budget[2], min(g.x, 1u << 24), was);
        g = uint3(min(g.x, 65535u), min(g.y, 1u), min(g.z, 1u));
        if (g.x == 0u && (g.y | g.z) != 0u) {
            note = 29;
        } else if (g.x != 0u && (g.y == 0u || g.z == 0u)) {
            note = 30;
        }
        if (whole && note >= 29u) {
            g = uint3(0, 0, 0);
        }
        cost = g.x * g.y * g.z * 128u;
        groups = g;
    }
    if (note != 0) {
        uint was;
        InterlockedAdd(budget[note], 1u, was);
    }
    bool over = false;
    if (cost > 0) {
        // Saturates at the budget: adding past it could wrap 32 bits.
        uint before;
        InterlockedOr(budget[0], 0, before);
        while (before < BUDGET) {
            uint next = (BUDGET - before <= cost) ? BUDGET : (before + cost);
            uint prev;
            InterlockedCompareExchange(budget[0], before, next, prev);
            if (prev == before) break;
            before = prev;
        }
        over = before >= BUDGET || BUDGET - before < cost;
        if (over) {
            uint was;
            InterlockedAdd(budget[10], 1u, was);
        }
    }
    if (cost > 0 && !over && (terms & 16u) != 0) {
        // The tally: by kind (draws, dispatches, mesh dispatches) the
        // records that charged, the largest charge, the work (at most the
        // budget in all); the largest count and instances a charging draw
        // runs with. Records a spent budget left empty are not tallied.
        uint slot = kind <= 1 ? 0u : (kind == 2 ? 1u : 2u);
        uint was;
        InterlockedAdd(budget[16 + slot], 1u, was);
        InterlockedMax(budget[19 + slot], cost, was);
        InterlockedAdd(budget[22 + slot], cost, was);
        if (kind <= 1) {
            InterlockedMax(budget[25], draw_counts.x, was);
            InterlockedMax(budget[26], draw_counts.y, was);
        }
    }
    uint first;
    if (kind <= 1) {
        if (over) {
            draw_counts = uint2(0, 0);
        }
        dst_args[dst_at] = draw_counts.x;
        dst_args[dst_at + 1] = draw_counts.y;
        first = 2;
    } else {
        if (over) {
            groups = uint3(0, 0, 0);
        }
        dst_args[dst_at] = groups.x;
        dst_args[dst_at + 1] = groups.y;
        dst_args[dst_at + 2] = groups.z;
        first = 3;
    }
    // The rest of the record as it is.
    for (uint k = first; k < words; k++) {
        dst_args[dst_at + k] = src_args[src_at + k];
    }
}
"#;

/// The line of [`SOURCE`] that bounds a mesh record's counts: the rule of
/// [`source_mesh_x`] goes right after it, before the zero dimension's.
#[cfg(any(windows, test))]
const MESH_BOUNDED: &str = "        g = uint3(min(g.x, 65535u), min(g.y, 1u), min(g.z, 1u));\n";

/// The rule [`source_mesh_x`] adds (`VICTORY_MESH_X=1`, [`mesh_x`]), as
/// `victory_shader::emit::ours::clamp_mesh_x_cs` has it (which says what
/// stays as it was, and whose rule it is: revictory's `one_dim`, f165475,
/// and mandy's indirect/batch.rs, 0eab02a8b): `g` is the record's counts
/// bounded (x at most 65,535, and 0 if it was left empty as unfilled; y
/// and z at most 1), `src_args[src_at]` the x the record asks for, `note`
/// 15 the budget buffer's word that counts the records it changed
/// (`CLAMP_MESH_X_AT`). A record that asks for more than 65,535 groups is
/// not the rule's, as in both of them: beside a 0 in y or z it runs
/// nothing, as without the rule, and never the 65,535 groups it is cut to.
#[cfg(any(windows, test))]
const MESH_X_RULE: &str = r#"        // By x alone: x groups run as x by 1 by 1 whatever y and z hold
        // (the title's terrain tessellation writes (n, 0, 0)). A record of
        // 0 groups in x, and one that asks for more than 65,535 (no count
        // of the title's: cut, it would be the largest mesh launch there
        // is), are left to the rule below, as before.
        if (g.x != 0u && src_args[src_at] <= 65535u) {
            if (g.y == 0u || g.z == 0u) {
                note = 15;
            }
            g = uint3(g.x, 1u, 1u);
        }
"#;

/// [`SOURCE`] with [`MESH_X_RULE`], for the system's compiler; none if
/// [`SOURCE`] no longer has the one line the rule follows (a test holds
/// that it has).
#[cfg(any(windows, test))]
fn source_mesh_x() -> Option<String> {
    let mut parts = SOURCE.split(MESH_BOUNDED);
    let (before, after) = (parts.next()?, parts.next()?);
    parts.next().is_none().then(|| [before, MESH_BOUNDED, MESH_X_RULE, after].concat())
}

/// The lines of [`SOURCE`] that note a dispatch record cut to 65,535
/// groups a dimension: the rule of [`source_wide`] goes right after them,
/// before the bound of the groups in all.
#[cfg(any(windows, test))]
const DISPATCH_BOUNDED: &str = "        if (asked.x > 65535u || asked.y > 65535u || asked.z > 65535u) {
            note = 6;
        }
";

/// The rule [`source_wide`] adds (`VICTORY_DISPATCH_SPLIT=1`,
/// [`dispatch_whole`]), as `victory_shader::emit::ours::clamp_wide_cs` has
/// it (which says what stays as it was, and whose rule it is: revictory's
/// and foxhound's `widest`, 1e9d2a8 and 4000506, and mandy's `runs_wide`,
/// 95daf52a0): `asked` is the record's counts, `g` those bounded to 65,535
/// a dimension, GROUPS 2^20 (`CLAMP_WIDE_MOST`). The record is counted in
/// the budget buffer's word 31 (`CLAMP_WIDE_AT`) here, and not through
/// `note`, which the launch guard's test below takes for a zero
/// dimension's from 27 on.
#[cfg(any(windows, test))]
const WIDE_RULE: &str = r#"        // One row past 65,535 groups, to 2^20 (what a dispatch runs in
        // all), is run whole: the host names that many groups a row as
        // what it runs. Counted, in place of the cut's note.
        if (asked.y == 1u && asked.z == 1u && asked.x > 65535u && asked.x <= GROUPS) {
            g = uint3(asked.x, 1u, 1u);
            note = 0;
            uint ran;
            InterlockedAdd(budget[31], 1u, ran);
        }
"#;

/// `source` ([`SOURCE`], or [`source_mesh_x`]'s) with [`WIDE_RULE`], for
/// the system's compiler; none if it has not the lines the rule follows
/// once (a test holds that it has).
#[cfg(any(windows, test))]
fn source_wide(source: &str) -> Option<String> {
    let mut parts = source.split(DISPATCH_BOUNDED);
    let (before, after) = (parts.next()?, parts.next()?);
    parts.next().is_none().then(|| [before, DISPATCH_BOUNDED, WIDE_RULE, after].concat())
}

/// The source the system's compiler is given: [`SOURCE`], with `mesh_x`
/// the mesh records' rule ([`source_mesh_x`]), with `whole` the one-row
/// dispatch records' ([`source_wide`]). None of the rules: none (the
/// caller compiles [`SOURCE`] itself).
#[cfg(any(windows, test))]
fn source_rules(mesh_x: bool, whole: bool) -> Option<String> {
    match (mesh_x, whole) {
        (false, false) => None,
        (true, false) => source_mesh_x(),
        (false, true) => source_wide(SOURCE),
        (true, true) => source_wide(&source_mesh_x()?),
    }
}

struct Clamp {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
    /// With [`clamp_fold`] (Linux), the folded clamp
    /// (`victory_shader::emit::ours::clamp_fold_cs`, emitted DXIL) and its
    /// root signature, for list preludes only; every other clamp runs
    /// `pso`, as without the switch.
    fold: Option<(ID3D12RootSignature, ID3D12PipelineState)>,
}

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Clamp {}
// SAFETY: as above.
unsafe impl Sync for Clamp {}

fn clamp() -> Option<&'static Clamp> {
    static CLAMP: std::sync::OnceLock<Option<Clamp>> = std::sync::OnceLock::new();
    CLAMP
        .get_or_init(|| match make() {
            Ok(c) => Some(c),
            Err(e) => {
                tracing::warn!(error = %e, "no argument clamp: indirect execution dropped");
                None
            }
        })
        .as_ref()
}

fn make() -> windows::core::Result<Clamp> {
    let device = &host().ok_or_else(windows::core::Error::empty)?.device;
    make_for(device)
}

/// Said with a clamp switch on ([`mesh_x`], [`dispatch_whole`]): the
/// switch changes the clamp's program as well as its rule. Without it the
/// launcher's run takes the clamp compiled from [`SOURCE`]
/// (`VICTORY_CLAMP_DXBC`), with it every clamp is an emitted one, so a
/// run with the switch against a run without measures both changes at
/// once. The run to compare with is one without the switch and without a
/// compiled clamp (the launcher's `CLAMP_COMPILE=0`): the emitted clamp
/// without the rule.
#[cfg(not(windows))]
const CONTROL_ARM: &str = "to see the rule alone, compare with a run without the switch that has no compiled clamp either, \
                           the launcher's CLAMP_COMPILE=0, and look for 'no argument clamp' and 'argument clamp: no fold' in both";

fn make_for(device: &ID3D12Device) -> windows::core::Result<Clamp> {
    #[cfg(windows)]
    let (code, emitted) = (compiled()?, false);
    // Linux: the compiled clamp if there is one, else the emitted one.
    #[cfg(not(windows))]
    let (code, emitted) = if dispatch_whole() {
        // As below: a compiled clamp has not the rows' rule either.
        tracing::info!(
            mesh_x = mesh_x(),
            "argument clamp: emitted DXIL with the one-row dispatches' rule (VICTORY_DISPATCH_SPLIT=1: no compiled clamp is taken; {CONTROL_ARM})"
        );
        (victory_shader::emit::ours::clamp_wide_cs(false, false, mesh_x()), true)
    } else if mesh_x() {
        // A compiled clamp (`VICTORY_CLAMP_DXBC`, DXC) is of SOURCE, which
        // has not the rule: the emitted clamp that has it.
        tracing::info!(
            "argument clamp: emitted DXIL with the mesh records' rule (VICTORY_MESH_X=1: no compiled clamp is taken; {CONTROL_ARM})"
        );
        (victory_shader::emit::ours::clamp_mesh_x_cs(false, false), true)
    } else {
        match compiled() {
            Ok(code) => (code, false),
            Err(_) => {
                tracing::info!("argument clamp: emitted DXIL (no compiled clamp)");
                (emitted(), true)
            }
        }
    };
    let root = root_signature(device, emitted)?;
    let pso = pipeline(device, &root, &code)?;
    // Folded preludes (Linux): the emitted fold clamp, made only with the
    // switch, so without it the clamp is the one it was. No fold if it
    // cannot be made: each run then has its own dispatch, as without it.
    #[cfg(not(windows))]
    let fold = clamp_fold()
        .then(|| {
            let root = root_signature(device, true)?;
            let code = if dispatch_whole() {
                victory_shader::emit::ours::clamp_wide_cs(true, clamp_wave(), mesh_x())
            } else if mesh_x() {
                victory_shader::emit::ours::clamp_mesh_x_cs(true, clamp_wave())
            } else if clamp_wave() {
                victory_shader::emit::ours::clamp_fold_wave_cs()
            } else {
                victory_shader::emit::ours::clamp_fold_cs()
            };
            let pso = pipeline(device, &root, &code)?;
            // Said once its pipeline is made: a refused one leaves no fold.
            if clamp_wave() {
                tracing::info!("argument clamp: the folded clamp charges each list's budget once a wave (VICTORY_CLAMP_WAVE=1)");
            }
            windows::core::Result::Ok((root, pso))
        })
        .and_then(|made| made.inspect_err(|e| tracing::warn!(error = %e, "argument clamp: no fold")).ok());
    #[cfg(windows)]
    let fold = None;
    Ok(Clamp { root, pso, fold })
}

/// A compute pipeline of `code` under `root`.
fn pipeline(device: &ID3D12Device, root: &ID3D12RootSignature, code: &[u8]) -> windows::core::Result<ID3D12PipelineState> {
    // SAFETY: plain D3D12 object creation with a valid description.
    unsafe {
        device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::transmute_copy(root),
            CS: D3D12_SHADER_BYTECODE {
                pShaderBytecode: code.as_ptr().cast(),
                BytecodeLength: code.len(),
            },
            ..Default::default()
        })
    }
}

/// Names of [`SOURCE`]'s resources and constants that its DXBC's reflection
/// chunk holds and the earlier sources' do not.
#[cfg(not(windows))]
const SOURCE_NAMES: [&[u8]; 4] = [b"src_args\0", b"count_buf\0", b"dst_args\0", b"terms\0"];

/// Whether DXBC `code` is of this [`SOURCE`]: [`SOURCE_NAMES`] are in its
/// reflection chunk. The clamp's first source clamped its records in place
/// through other bindings (`args`, `budget`): its DXBC would read and write
/// the wrong buffers. The next (`has_count` for the constant now `terms`)
/// ignores bit 2 and never writes the notes' words: a stale clamp would
/// turn the pool rule off and log no cut records. The one after (`flags`)
/// ignores bit 3: strict would do nothing. The next (`rules`) ignores
/// bit 4: the tally would read nothing charged. The next (`asks`) ignores
/// bits 8 to 12: the budget would stay 2^27. The next (`wants`) ignores
/// bit 6 and never counts the records with a zero dimension: the launch
/// guard would do nothing in the lists it clamps. A launcher that compiles
/// another tree's source still hands either in. A change to what SOURCE
/// does renames one of these, so the stale DXBC is refused and the emitted
/// clamp taken.
#[cfg(not(windows))]
fn of_this_source(code: &[u8]) -> bool {
    let has = |name: &[u8]| code.windows(name.len()).any(|w| w == name);
    SOURCE_NAMES.iter().all(|name| has(name))
}

/// The emitted clamp (Linux), made once.
#[cfg(not(windows))]
fn emitted() -> Vec<u8> {
    static CODE: std::sync::OnceLock<Vec<u8>> = std::sync::OnceLock::new();
    CODE.get_or_init(victory_shader::emit::ours::clamp_cs).clone()
}

/// The clamp's bytecode, once: the DXBC `VICTORY_CLAMP_DXBC` names, else
/// (or if that is not of this source) DXIL from DXC if `VICTORY_DXCOMPILER`
/// names one; else none ([`make_for`] then takes the emitted clamp). DXC's
/// LLVM replaces our fault handlers at its first compile (it registers its
/// own once per process), so they are taken back right after; the
/// device's creation compiles it, before any copy guards title memory.
#[cfg(not(windows))]
pub(crate) fn compiled() -> windows::core::Result<Vec<u8>> {
    static CODE: std::sync::OnceLock<Option<Vec<u8>>> = std::sync::OnceLock::new();
    CODE.get_or_init(|| {
        if let Some(path) = std::env::var_os("VICTORY_CLAMP_DXBC") {
            let code = match std::fs::read(&path) {
                Ok(code) if code.starts_with(b"DXBC") && of_this_source(&code) => Some(code),
                Ok(code) if code.starts_with(b"DXBC") => {
                    tracing::warn!(
                        path = %path.to_string_lossy(),
                        "argument clamp: compiled from another source than this build's \
                         (recompile it from indirect.rs's SOURCE)"
                    );
                    None
                }
                Ok(_) => {
                    tracing::warn!(path = %path.to_string_lossy(), "argument clamp: not DXBC");
                    None
                }
                Err(e) => {
                    tracing::warn!(path = %path.to_string_lossy(), error = %e, "argument clamp");
                    None
                }
            };
            if code.is_some() {
                return code;
            }
        }
        // Else DXC, if one is named.
        std::env::var_os("VICTORY_DXCOMPILER")?;
        let dxil = victory_shader::hostlib::compile_hlsl(SOURCE, "main", "cs_6_0");
        victory_loader::linux::signals::reclaim();
        dxil.inspect_err(|e| tracing::warn!("argument clamp: {e}")).ok()
    })
    .clone()
    .ok_or_else(|| windows::core::Error::from_hresult(windows::Win32::Foundation::E_FAIL))
}

/// The clamp's DXBC: of [`SOURCE`], or with [`mesh_x`] or
/// [`dispatch_whole`] of [`source_rules`].
#[cfg(windows)]
fn compiled() -> windows::core::Result<Vec<u8>> {
    let with_rule;
    let source = if mesh_x() || dispatch_whole() {
        with_rule = source_rules(mesh_x(), dispatch_whole()).ok_or_else(windows::core::Error::empty)?;
        with_rule.as_str()
    } else {
        SOURCE
    };
    let mut code: Option<ID3DBlob> = None;
    let mut errors: Option<ID3DBlob> = None;
    // SAFETY: the source and names live through the call; out pointers ours.
    let compiled = unsafe {
        D3DCompile(
            source.as_ptr().cast(),
            source.len(),
            s!("clamp"),
            None,
            None,
            s!("main"),
            s!("cs_5_1"),
            0,
            0,
            &mut code,
            Some(&mut errors),
        )
    };
    if let Err(e) = compiled {
        if let Some(errors) = errors {
            // SAFETY: the blob's own bytes.
            let text = unsafe {
                std::slice::from_raw_parts(errors.GetBufferPointer().cast::<u8>(), errors.GetBufferSize())
            };
            tracing::warn!("argument clamp: {}", String::from_utf8_lossy(text));
        }
        return Err(e);
    }
    let code = code.ok_or_else(windows::core::Error::empty)?;
    // SAFETY: the blob's own bytes.
    Ok(unsafe {
        std::slice::from_raw_parts(code.GetBufferPointer().cast::<u8>(), code.GetBufferSize())
    }
    .to_vec())
}

/// The clamp's root signature: the record constants (b0), the source
/// records (t0) and count (t1), the clamped records (u0) and the budget
/// (u1) as root descriptors. For the `emitted` clamp the same parameters,
/// the views at the registers of their parameter indices in the emitter's
/// root-view space (`victory_shader::emit::ours::CLAMP_SOURCE` and on).
fn root_signature(device: &ID3D12Device, emitted: bool) -> windows::core::Result<ID3D12RootSignature> {
    let space = if emitted { victory_shader::emit::ROOT_CBV_SPACE } else { 0 };
    let view = |kind, register: u32, parameter: u32| D3D12_ROOT_PARAMETER1 {
        ParameterType: kind,
        Anonymous: D3D12_ROOT_PARAMETER1_0 {
            Descriptor: D3D12_ROOT_DESCRIPTOR1 {
                ShaderRegister: if emitted { parameter } else { register },
                RegisterSpace: space,
                Flags: D3D12_ROOT_DESCRIPTOR_FLAG_NONE,
            },
        },
        ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
    };
    let params = [
        D3D12_ROOT_PARAMETER1 {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
            Anonymous: D3D12_ROOT_PARAMETER1_0 {
                Constants: D3D12_ROOT_CONSTANTS {
                    ShaderRegister: 0,
                    RegisterSpace: 0,
                    Num32BitValues: 6,
                },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        },
        view(D3D12_ROOT_PARAMETER_TYPE_SRV, 0, 1),
        view(D3D12_ROOT_PARAMETER_TYPE_SRV, 1, 2),
        view(D3D12_ROOT_PARAMETER_TYPE_UAV, 0, 3),
        view(D3D12_ROOT_PARAMETER_TYPE_UAV, 1, 4),
    ];
    let desc = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
        Version: D3D_ROOT_SIGNATURE_VERSION_1_1,
        Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 {
            Desc_1_1: D3D12_ROOT_SIGNATURE_DESC1 {
                NumParameters: params.len() as u32,
                pParameters: params.as_ptr(),
                NumStaticSamplers: 0,
                pStaticSamplers: std::ptr::null(),
                Flags: D3D12_ROOT_SIGNATURE_FLAG_NONE,
            },
        },
    };
    // SAFETY: the description points at a live array; the blob is read in
    // full before it is released.
    unsafe {
        let mut blob: Option<ID3DBlob> = None;
        let mut error: Option<ID3DBlob> = None;
        #[cfg(windows)]
        let serialized = D3D12SerializeVersionedRootSignature(&desc, &mut blob, Some(&mut error));
        // vkd3d-proton's export (`Option<ID3DBlob>` is a nullable pointer).
        #[cfg(not(windows))]
        let serialized = windows::core::HRESULT(
            victory_shader::hostlib::serialize_versioned_root_signature(
                (&raw const desc).cast(),
                (&raw mut blob).cast(),
                (&raw mut error).cast(),
            )
            .map_err(|e| {
                tracing::warn!("{e}");
                windows::core::Error::from_hresult(windows::Win32::Foundation::E_FAIL)
            })?,
        )
        .ok();
        if let Err(e) = serialized {
            if let Some(error) = error {
                let text = std::slice::from_raw_parts(
                    error.GetBufferPointer().cast::<u8>(),
                    error.GetBufferSize(),
                );
                tracing::warn!(
                    "argument clamp root signature: {}",
                    String::from_utf8_lossy(text)
                );
            }
            return Err(e);
        }
        let blob = blob.ok_or_else(windows::core::Error::empty)?;
        let bytes =
            std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize());
        device.CreateRootSignature(0, bytes)
    }
}

/// Minimum record byte stride for a supported PC indirect argument `kind`.
fn min_stride(kind: u32) -> Option<u32> {
    match kind {
        0 => Some(16),
        1 => Some(20),
        2 | 10 => Some(12),
        _ => None,
    }
}

/// Validates record alignment and returns the scratch byte size `stride * records`.
fn validate_layout(
    (kind, stride, records): (u32, u32, u32),
    src_offset: u64,
    count_offset: Option<u64>,
) -> Option<u64> {
    let min = min_stride(kind)?;
    if stride < min || !stride.is_multiple_of(4) || !src_offset.is_multiple_of(4) {
        return None;
    }
    if count_offset.is_some_and(|off| !off.is_multiple_of(4)) {
        return None;
    }
    let bytes = u64::from(stride).checked_mul(u64::from(records))?;
    (bytes <= u64::from(u32::MAX)).then_some(bytes)
}

/// Records, in `list`, the non-destructive clamp of up to `records` records of
/// `kind` (PC argument numbering) `stride` bytes apart from `src` (and bounded
/// by the 32-bit count in `count` when given) into a device-local scratch
/// buffer, leaving that scratch buffer in `INDIRECT_ARGUMENT` at offset `0`.
/// Replaces the list's compute root signature and pipeline (callers bind
/// theirs after). `None` if the clamp or alignment is not available.
pub(crate) fn bound(
    list: &HostList,
    src: (&ID3D12Resource, u64),
    count: Option<(&ID3D12Resource, u64)>,
    spec: (u32, u32, u32),
) -> Option<ID3D12Resource> {
    let bytes = validate_layout(spec, src.1, count.map(|(_, off)| off))?;
    let (c, budget, dst) = (clamp()?, list.budget()?, list.indirect_scratch(bytes)?);
    record_on(list, c, &dst, budget, src, count, spec, false).then_some(dst)
}

/// [`bound`] for a window of records clamped ahead of the draws that will
/// read them (`crate::draw`'s windows; no count buffer). The records past
/// the ones the title filled are whatever the buffer holds, and each
/// record clamped charges the list's budget when it is clamped: a slot of
/// all ones, clamped to the most a mesh dispatch runs (65,535 groups),
/// charged a sixteenth of the budget, so sixteen of them emptied every
/// draw of the list after them (run 93: "the largest group count asked for
/// 4294967295", 43 to 153 such records a frame). Here a record that asks
/// for more than can run is left empty and charges nothing; a record
/// clamped alone is clamped and charged as before.
///
/// So is a draw record past the window's first that would need its
/// instances cut (more than 2^26 vertex instances in all). The title keeps
/// some indexed draws' records in a pool, other words in the slots between
/// them (vipc's run 28: "asked 0xd39f 0x3b0168"): such a slot passed the
/// test above, was cut to 1,238 instances and charged what that draws,
/// about 2^26, which no draw ever asked of it, and two of them spent the
/// list's budget, so every record clamped after them in the list ran
/// empty. The window's first record is the one a draw reads now, cut and
/// charged as before. `VICTORY_CLAMP_CHARGE=old`: cut and charged as
/// before ([`charge_old`]). The budget buffer counts records cut or left
/// empty by why (`victory_shader::emit::ours::CLAMP_NOTES`), on the frame
/// line.
pub(crate) fn bound_ahead(
    list: &HostList,
    src: (&ID3D12Resource, u64),
    spec: (u32, u32, u32),
) -> Option<ID3D12Resource> {
    let bytes = validate_layout(spec, src.1, None)?;
    let (c, budget, dst) = (clamp()?, list.budget()?, list.indirect_scratch(bytes)?);
    record_on(list, c, &dst, budget, src, None, spec, true).then_some(dst)
}

/// Whether a single indirect record is clamped in its list's prelude
/// (`VICTORY_CLAMP_AHEAD=1`; off by default) while nothing the list has
/// recorded before it may write buffers ([`HostList::clamp_ahead`]).
///
/// Each record clamped in the list is a compute dispatch of ours between
/// two waits for every earlier shader write, with our pipeline set and the
/// title's set again, among the title's draws: 2,370 a frame in the diner
/// (run mzo4), each wait making the card finish all the work before it and
/// ending the render pass on vkd3d-proton. Clamped ahead, the same
/// dispatches stand one after the other in the prelude, between one wait
/// before them and one after, and the list draws from their slots without
/// leaving its pipeline or its render pass.
///
/// What makes it the same: the prelude runs on the card just before its
/// list, after the lists submitted before it, and after everything of the
/// submission's CPU side (refreshes, the title's copies, run before any
/// list goes to the card). So while no command of the list before the
/// record can write buffers (a dispatch, a draw whose shaders store:
/// [`HostList::may_write_buffers`]), what the card holds there when the
/// prelude runs is what it holds when the record is read. This does not
/// rest on the ranges shaders declare they write (undeclared writes are
/// known: `agent/snap`). The clamp is the same pass, so a garbage record is
/// bounded as before; the budget is charged in the prelude, in the order
/// of the draws, before the records clamped in the list.
///
/// Neptune-fps (clankenjoyer/neptune-fps 64327b85, `VICTORY_CLAMP_AHEAD`,
/// `indirect::record_ahead`, `HostList::clamp_ahead`) clamps ahead a record
/// that no range declared written so far overlaps, and not with windows
/// on; re-typed here with the stricter rule, and taking the record before
/// a window would.
pub(crate) fn clamp_ahead() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_CLAMP_AHEAD").as_deref() == Ok("1"))
}

/// Indirect executions since the last frame line by where their records
/// were clamped: ahead in the list's prelude ([`clamp_ahead`]), in a window
/// clamped before (`crate::draw`'s windows), and in the list: after a
/// command of it that may write buffers, for their shape (a count buffer,
/// more than one record, a stride over [`AHEAD_SLOT`], an unaligned
/// offset), else (ahead off, no slot left, the budget in the card).
pub(crate) static READS: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];

/// Records clamped ahead of their list ([`record_ahead`]), a run of them:
/// the host copy they are read from, the first one's byte offset there,
/// their kind, how far apart they are (in the copy and in the slots; the
/// record's stride while the run holds one), how many, and where the run's
/// slots start among the list's ([`AHEAD_BYTES`] to a buffer of them). A
/// record the title reads a step after the run's last, the step it walks
/// by, joins the run: one dispatch of the clamp for the run in the prelude,
/// not one each (in a frame of the cell 469 records ahead were 278 runs, and
/// with [`segment_cuts`] the walks of the culled mesh records go ahead too).
#[derive(Clone)]
pub(crate) struct AheadRun {
    pub(crate) src: ID3D12Resource,
    pub(crate) offset: u64,
    pub(crate) kind: u32,
    pub(crate) step: u32,
    pub(crate) records: u32,
    pub(crate) at: u64,
}

impl AheadRun {
    /// The step from this run's last record to a record of `kind` at
    /// `offset` of `src`, if that record can join the run: the same copy
    /// and kind, after it, the run's own step (or, while it holds one
    /// record, any step from its stride up to [`AHEAD_SLOT`], in words),
    /// and the slot it would take still in the run's buffer.
    pub(crate) fn joins(&self, src: &ID3D12Resource, offset: u64, kind: u32, stride: u32) -> Option<u32> {
        if &self.src != src || self.kind != kind {
            return None;
        }
        run_step((self.offset, self.step, self.records, self.at), offset, kind, stride)
    }
}

/// [`AheadRun::joins`] for a run of the same copy and kind: its first
/// record's offset, step, records and first slot.
fn run_step((first, step, records, at): (u64, u32, u32, u64), offset: u64, kind: u32, stride: u32) -> Option<u32> {
    let last = first + u64::from(records - 1) * u64::from(step);
    let next = offset.checked_sub(last)?;
    let fits = if records == 1 {
        next >= u64::from(step.max(stride)) && next <= AHEAD_SLOT && next.is_multiple_of(4)
    } else {
        next == u64::from(step)
    };
    // The new slot, and the bytes after it the clamp may write, in the
    // run's buffer.
    let slot = at + u64::from(records) * next;
    let same_buffer = slot / AHEAD_BYTES == at / AHEAD_BYTES && slot + AHEAD_SLOT <= (at / AHEAD_BYTES + 1) * AHEAD_BYTES;
    (fits && same_buffer && validate_layout((kind, next as u32, records + 1), first, None).is_some()).then_some(next as u32)
}

/// Bytes of slots a record takes at the most (a record's stride, or a
/// run's step, is at most this; a run's last slot keeps this much free),
/// and the bytes of one buffer of slots.
pub(crate) const AHEAD_SLOT: u64 = 64;
pub(crate) const AHEAD_BYTES: u64 = 64 << 10;

/// Whether a single record of `kind`, `stride` bytes long at `offset` of
/// its host copy, can be clamped ahead.
pub(crate) fn ahead_layout(kind: u32, stride: u32, offset: u64) -> bool {
    u64::from(stride) <= AHEAD_SLOT && clamp().is_some() && validate_layout((kind, stride, 1), offset, None).is_some()
}

/// Records, in a list's prelude `l`, the clamps of the runs of records
/// `runs` into the list's slot buffers `chunks` (which are in `from`),
/// charged to `budget`, and leaves the buffers in `INDIRECT_ARGUMENT` for
/// the list's draws: one dispatch a run, one wait for every earlier shader
/// write before them (the lists before may have written the arguments),
/// one after (the budget's next users). Each record is clamped as one
/// clamped alone is: cut, not left empty, and charged (with
/// `VICTORY_CLAMP_STRICT=1`, the records [`clamp_strict`] names are left
/// empty at no cost, as in any list). With [`clamp_fold`], one dispatch
/// for the runs of one copy into one slot buffer that follow each other
/// ([`fold_groups`]), its records from a table that `table` gives room for
/// (bytes asked: a mapped buffer the card can read, kept until the list is
/// reset), the same pass and the same waits.
pub(crate) fn record_ahead(
    l: &ID3D12GraphicsCommandList,
    budget: u64,
    chunks: &[ID3D12Resource],
    from: D3D12_RESOURCE_STATES,
    runs: &[AheadRun],
    table: &dyn Fn(u64) -> Option<(ID3D12Resource, *mut u8)>,
) {
    let Some(c) = clamp() else { return };
    let used = runs.iter().map(|r| r.at / AHEAD_BYTES + 1).max().unwrap_or(0) as usize;
    let used = used.min(chunks.len());
    if used == 0 || !budget.is_multiple_of(4) {
        return;
    }
    let mut first = vec![uav_barrier()];
    let mut second = vec![uav_barrier()];
    for buffer in &chunks[..used] {
        first.push(transition(buffer, from, D3D12_RESOURCE_STATE_UNORDERED_ACCESS));
        second.push(transition(
            buffer,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
        ));
    }
    let flags = pool_bit(charge_old()) | strict_bit() | tally_bit() | whole_bit() | power_bits();
    // Folded (the fold clamp is made only with `clamp_fold`): the runs the
    // per-run loop below would clamp, in its order.
    let folded = c.fold.as_ref().and_then(|(fold_root, fold_pso)| {
        // SAFETY: live buffers.
        let kept: Vec<(&AheadRun, RunShape)> = runs
            .iter()
            .filter(|run| (run.at / AHEAD_BYTES) < chunks.len() as u64 && unsafe { run.src.GetGPUVirtualAddress() }.is_multiple_of(4))
            .map(|run| (run, RunShape::of(run)))
            .collect();
        let shapes: Vec<RunShape> = kept.iter().map(|(_, shape)| *shape).collect();
        let groups = fold_groups(&shapes);
        let entries = fold_table(&shapes, &groups);
        let bytes = (entries.len() as u64 * 16).max(16);
        let (buffer, data) = table(bytes)?;
        // SAFETY: the table's mapped bytes, at least `bytes` long; the
        // card reads them only when the prelude runs, after this.
        unsafe { std::ptr::copy_nonoverlapping(entries.as_ptr().cast::<u8>(), data, entries.len() * 16) };
        Some((kept, groups, buffer, fold_root, fold_pso))
    });
    let (root, pso) = folded.as_ref().map_or((&c.root, &c.pso), |&(.., root, pso)| (root, pso));
    // SAFETY: an open list; our root signature and pipeline; live source
    // buffers (the list holds them), our slot buffers, the table and the
    // list's budget.
    unsafe {
        l.ResourceBarrier(&first);
        l.SetComputeRootSignature(root);
        l.SetPipelineState(pso);
        l.SetComputeRootUnorderedAccessView(4, budget);
        if let Some((kept, groups, table, ..)) = &folded {
            let table_gpu = table.GetGPUVirtualAddress();
            for group in groups {
                let (run, _) = kept[group.runs.start];
                let Some(buffer) = chunks.get(group.chunk as usize) else { continue };
                let records = (group.entries.end - group.entries.start) as u32;
                let constants = [0, 0, records, 0, flags | victory_shader::emit::ours::CLAMP_FOLD, 0];
                l.SetComputeRoot32BitConstants(0, 6, constants.as_ptr().cast(), 0);
                l.SetComputeRootShaderResourceView(1, run.src.GetGPUVirtualAddress().wrapping_add(group.base));
                l.SetComputeRootShaderResourceView(2, table_gpu + group.entries.start as u64 * 16);
                l.SetComputeRootUnorderedAccessView(3, buffer.GetGPUVirtualAddress());
                if crate::launches::ours_sent([records.div_ceil(64), 1, 1], "folded argument clamp") {
                    l.Dispatch(records.div_ceil(64), 1, 1);
                }
                fold_sized(u64::from(records));
            }
        } else {
            for run in runs {
                let Some(buffer) = chunks.get((run.at / AHEAD_BYTES) as usize) else { continue };
                let (src_base, dst_gpu) = (run.src.GetGPUVirtualAddress(), buffer.GetGPUVirtualAddress() + run.at % AHEAD_BYTES);
                // `HostList::clamp_ahead` took only aligned copies.
                if !src_base.is_multiple_of(4) {
                    continue;
                }
                let (rebase, constants) = run_dispatch(&RunShape::of(run), flags);
                let src_gpu = src_base.wrapping_add(rebase);
                l.SetComputeRoot32BitConstants(0, 6, constants.as_ptr().cast(), 0);
                l.SetComputeRootShaderResourceView(1, src_gpu);
                l.SetComputeRootShaderResourceView(2, src_gpu);
                l.SetComputeRootUnorderedAccessView(3, dst_gpu);
                if crate::launches::ours_sent([run.records.div_ceil(64), 1, 1], "prelude argument clamp") {
                    l.Dispatch(run.records.div_ceil(64), 1, 1);
                }
            }
        }
        l.ResourceBarrier(&second);
    }
    let dispatches = folded.as_ref().map_or(runs.len(), |(_, groups, ..)| groups.len());
    SEGMENTS[1].fetch_add(dispatches as u64, std::sync::atomic::Ordering::Relaxed);
    SEGMENTS[2].fetch_add(runs.len() as u64, std::sync::atomic::Ordering::Relaxed);
}

/// Folded dispatches ([`clamp_fold`]) since the last frame line by the
/// records each clamped, at most [`FOLD_SIZES`] each (the last: more);
/// then the records in all and the waves of 32 lanes they ran in
/// (`victory_shader::emit::ours::CLAMP_WAVE_LANES`). Counted when the
/// prelude is recorded (diagnostics builds).
pub(crate) static FOLDED: [std::sync::atomic::AtomicU64; FOLD_SIZES.len() + 3] =
    [const { std::sync::atomic::AtomicU64::new(0) }; FOLD_SIZES.len() + 3];

/// The bounds of [`FOLDED`]'s sizes.
pub(crate) const FOLD_SIZES: [u64; 8] = [1, 8, 32, 64, 96, 128, 192, 256];

/// What the folded clamp that charges once a wave counted
/// ([`clamp_wave`], `victory_shader::emit::ours::CLAMP_WAVE_AT`), read
/// from the lists' budget words at their next submission: the waves that
/// charged, the records they charged, the records a spent budget left
/// empty among them, and the parts of waves whose lanes did not meet again
/// (`victory_shader::emit::ours::CLAMP_WAVE_WORDS` words).
pub(crate) static WAVE_COUNTS: [std::sync::atomic::AtomicU64; victory_shader::emit::ours::CLAMP_WAVE_WORDS] =
    [const { std::sync::atomic::AtomicU64::new(0) }; victory_shader::emit::ours::CLAMP_WAVE_WORDS];

/// Counts a folded dispatch of `records` in [`FOLDED`].
fn fold_sized(records: u64) {
    if !cfg!(feature = "diagnostics") {
        return;
    }
    use std::sync::atomic::Ordering::Relaxed;
    let size = FOLD_SIZES.iter().position(|&most| records <= most).unwrap_or(FOLD_SIZES.len());
    FOLDED[size].fetch_add(1, Relaxed);
    FOLDED[FOLD_SIZES.len() + 1].fetch_add(records, Relaxed);
    let lanes = u64::from(victory_shader::emit::ours::CLAMP_WAVE_LANES);
    FOLDED[FOLD_SIZES.len() + 2].fetch_add(records.div_ceil(lanes), Relaxed);
}

/// Whether the folded clamp charges each list's budget once a wave of 32
/// lanes, not once a record (`VICTORY_CLAMP_WAVE=1`, with [`clamp_fold`];
/// off by default): `victory_shader::emit::ours::clamp_fold_wave_cs` for
/// the prelude's folded dispatches, which decides for every record as the
/// fold's lanes charging one after the other in lane order do. The budget
/// word is in memory the CPU maps: each record's atomic read and
/// compare-and-swap loop on it crossed the bus, and the lanes of a
/// dispatch fought over it (a fold dispatch took 20.6 us at 72 threads and
/// 155-187 us at 105-111 in the cell, card-bound-cell 2026-11-27 lever 1).
/// Without the switch the fold runs `clamp_fold_cs` as before, word for
/// word.
pub(crate) fn clamp_wave() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| clamp_fold() && std::env::var("VICTORY_CLAMP_WAVE").as_deref() == Ok("1"))
}

/// Whether the records of a list's prelude are clamped by one dispatch for
/// the runs of one host copy into one slot buffer that follow each other,
/// their records read from a table, not one dispatch a run
/// (`VICTORY_CLAMP_FOLD=1`, with [`clamp_ahead`]; off by default; Linux).
///
/// A frame of the cell clamped about 3,700 records ahead in about 1,220
/// prelude dispatches (run p200: about three records a run): a dispatch of
/// two or three threads each, with its root constants and views set
/// again. Folded, a list's records are one dispatch or a few (in frame
/// 1400 of p200 a title list read its records from one to three 4 MiB
/// windows). The same pass clamps each record as before ([`fold_table`]:
/// the same words read and written, the same rules, the place in its run
/// for the rule that asks for it), charged to the same budget, between the
/// same two waits, so what the draws read, the notes and the tally are as
/// before. The records keep their order (the model charges them in it; on
/// the card the threads of the prelude's dispatches charged in no fixed
/// order before either: no wait stands between those dispatches).
/// The table is in a mapped buffer of the list's, written when the prelude
/// is recorded (the list's last run is over then; a second run in the same
/// submission writes the same words).
///
/// The folded dispatches run a program of their own (`victory_shader::
/// emit::ours::clamp_fold_cs`, emitted DXIL, made only with the switch);
/// the in-list clamps, and without the switch every clamp, run the clamp
/// they ran before (`SOURCE`'s DXBC or the emitted `clamp_cs`, unchanged
/// word for word), so a run with the switch differs from one without in
/// the prelude's dispatches alone.
pub(crate) fn clamp_fold() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| clamp_ahead() && std::env::var("VICTORY_CLAMP_FOLD").as_deref() == Ok("1"))
}

/// A run of records ahead ([`AheadRun`]) as the fold sees it: its copy (a
/// key: same copy, same key), its first record's byte offset there, its
/// kind, step and records, and its first slot among the list's.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct RunShape {
    pub(crate) copy: u64,
    pub(crate) offset: u64,
    pub(crate) kind: u32,
    pub(crate) step: u32,
    pub(crate) records: u32,
    pub(crate) at: u64,
}

impl RunShape {
    fn of(run: &AheadRun) -> RunShape {
        use windows::core::Interface;
        RunShape {
            copy: run.src.as_raw() as u64,
            offset: run.offset,
            kind: run.kind,
            step: run.step,
            records: run.records,
            at: run.at,
        }
    }
}

/// A run's dispatch of its own: the bytes added to its copy's address for
/// the source view (0, or the run's offset when its records end past what
/// a 32-bit byte offset reaches), and the clamp's record constants.
fn run_dispatch(run: &RunShape, flags: u32) -> (u64, [u32; 6]) {
    let bytes = u64::from(run.step) * u64::from(run.records);
    match run.offset.checked_add(bytes).filter(|&end| end <= u64::from(u32::MAX)) {
        Some(_) => (0, [run.kind, run.step, run.records, run.offset as u32, flags, 0]),
        None => (run.offset, [run.kind, run.step, run.records, 0, flags, 0]),
    }
}

/// Runs clamped by one folded dispatch ([`clamp_fold`]): their indices in
/// the list's runs, the slot buffer they write (all of them one), the bytes
/// added to their copy's address for the source view, and their records'
/// indices in the table.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct FoldGroup {
    pub(crate) runs: std::ops::Range<usize>,
    pub(crate) chunk: u64,
    pub(crate) base: u64,
    pub(crate) entries: std::ops::Range<usize>,
}

/// The most records one folded dispatch clamps: 65,535 groups of 64.
const FOLD_MOST: u64 = 65535 * 64;

/// The folded dispatches of `runs`, in their order: a run joins the
/// dispatch before it if it reads the same copy, writes the same slot
/// buffer, and its records lie past the dispatch's source view's start
/// within a 32-bit byte offset of it. Runs are never reordered, so the
/// records charge the budget in the order they did a dispatch each.
pub(crate) fn fold_groups(runs: &[RunShape]) -> Vec<FoldGroup> {
    let mut groups: Vec<FoldGroup> = Vec::new();
    let mut copy = 0;
    let mut records = 0;
    for (n, run) in runs.iter().enumerate() {
        let bytes = u64::from(run.step) * u64::from(run.records);
        let chunk = run.at / AHEAD_BYTES;
        let joins = groups.last().is_some_and(|g| {
            copy == run.copy
                && g.chunk == chunk
                && run.offset >= g.base
                && (run.offset - g.base).checked_add(bytes).is_some_and(|end| end <= u64::from(u32::MAX))
                && records + u64::from(run.records) <= FOLD_MOST
        });
        let at = groups.last().map_or(0, |g| g.entries.end);
        let end = at + run.records as usize;
        if joins {
            let g = groups.last_mut().expect("joined a dispatch");
            g.runs.end = n + 1;
            g.entries.end = end;
            records += u64::from(run.records);
        } else {
            let (base, _) = run_dispatch(run, 0);
            groups.push(FoldGroup {
                runs: n..n + 1,
                chunk,
                base,
                entries: at..end,
            });
            copy = run.copy;
            records = u64::from(run.records);
        }
    }
    groups
}

/// The table the folded dispatches of `runs` read ([`fold_groups`]), four
/// words a record in the runs' order (`victory_shader::emit::ours::
/// CLAMP_FOLD`): its first word in its dispatch's source view and its
/// first in its slot buffer, its kind, its words (the run's step) and its
/// place in its run. The words a run's own dispatch read and wrote.
pub(crate) fn fold_table(runs: &[RunShape], groups: &[FoldGroup]) -> Vec<[u32; 4]> {
    use victory_shader::emit::ours::CLAMP_FOLD_LANE_SHIFT;
    let mut entries = Vec::with_capacity(groups.last().map_or(0, |g| g.entries.end));
    for group in groups {
        for run in &runs[group.runs.clone()] {
            let words = run.step / 4;
            let src = ((run.offset - group.base) / 4) as u32;
            let dst = ((run.at % AHEAD_BYTES) / 4) as u32;
            for lane in 0..run.records {
                entries.push([src + lane * words, dst + lane * words, run.kind, words | (lane << CLAMP_FOLD_LANE_SHIFT)]);
            }
        }
    }
    entries
}

/// Whether a title list is cut, at the first indirect record it reads
/// after a command that may write buffers, into a new host list whose
/// prelude clamps that segment's records (`VICTORY_CLAMP_SEGMENT=1`, with
/// [`clamp_ahead`]; off by default), when the segment that began at the
/// same record in an earlier frame read [`SEGMENT_MOST`] records or more.
///
/// After a writer (the title's culling passes) every record is clamped in
/// the list: 1,821 a frame with ahead on (runs caon1/caon2), each a
/// dispatch between two waits. The windows take the walks of the one
/// argument buffer the title fills in place (records 32 bytes apart, read
/// in order: about 130 clamps for 2,400 records in the cell); the records
/// of the per-frame buffers the title draws from next (16 bytes apart,
/// read with jumps) are clamped one each, 570-760 a frame. In a new host
/// list nothing has been recorded that writes buffers, so every record of
/// the segment goes ahead, exactly as at a list's start: the new list's
/// prelude runs after the part before it. Where a segment ends (the next
/// writer) nothing changes. The cut is the one for waits for memory
/// values (`crate::list`): the parts go to the queue in order, the state
/// the title set is set again on the new host list.
/// shortcut: a title list cut into parts that a submission names twice
/// runs once (`crate::list::detach_parts` logs it).
pub(crate) fn segment_cuts() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| clamp_ahead() && std::env::var("VICTORY_CLAMP_SEGMENT").as_deref() == Ok("1"))
}

/// The fewest records a segment read last time for a cut at its start
/// ([`segment_cuts`]): below it, an in-list clamp or two cost less than a
/// host list more.
pub(crate) const SEGMENT_MOST: u32 = 8;

/// Since the last frame line: title lists cut at a segment's start
/// ([`segment_cuts`]), prelude dispatches clamping records ahead (one a
/// run, or with [`clamp_fold`] one for several), and the runs.
pub(crate) static SEGMENTS: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// Segments after a writer by the record they began at: the records they
/// read, and the frame they ended in. Kept [`SEGMENT_FRAMES`] frames.
static LEARNED: std::sync::Mutex<Option<std::collections::HashMap<u64, (u32, u64)>>> = std::sync::Mutex::new(None);

/// Frames a segment's count is kept.
const SEGMENT_FRAMES: u64 = 8;

/// A segment that began at the record at title address `first` read
/// `reads` records.
pub(crate) fn segment_ended(first: u64, reads: u32) {
    let frame = crate::frame::current();
    let mut learned = LEARNED.lock().unwrap_or_else(|e| e.into_inner());
    let map = learned.get_or_insert_with(Default::default);
    if map.len() >= 4096 {
        map.retain(|_, &mut (_, f)| f + SEGMENT_FRAMES >= frame);
    }
    map.insert(first, (reads, frame));
}

/// The records the segment that began at `first` read last time (0 if
/// none was seen in the last [`SEGMENT_FRAMES`] frames).
pub(crate) fn segment_reads(first: u64) -> u32 {
    let frame = crate::frame::current();
    let learned = LEARNED.lock().unwrap_or_else(|e| e.into_inner());
    learned
        .as_ref()
        .and_then(|m| m.get(&first))
        .filter(|&&(_, f)| f + SEGMENT_FRAMES >= frame)
        .map_or(0, |&(n, _)| n)
}

/// Whether the clamp charges window records as before
/// (`VICTORY_CLAMP_CHARGE=old`): a draw record of a window past its first
/// that would need its instances cut is cut and charged what it then
/// draws, about 2^26 for a slot of a pool the title keeps other words in.
/// By default it is left empty and charges nothing ([`bound_ahead`]).
fn charge_old() -> bool {
    static OLD: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *OLD.get_or_init(|| std::env::var("VICTORY_CLAMP_CHARGE").as_deref() == Ok("old"))
}

/// The clamp's flag bit for [`charge_old`]: set unless charging as before.
fn pool_bit(old: bool) -> u32 {
    if old { 0 } else { victory_shader::emit::ours::CLAMP_POOL }
}

/// Whether the clamp leaves empty at no cost, in any list, the records
/// that ask for more than the title draws or dispatches
/// (`VICTORY_CLAMP_STRICT=1`, off by default; see
/// `victory_shader::emit::ours::CLAMP_STRICT`): cut, they charged up to
/// 2^26 each, and a few of them spent a list's budget.
fn clamp_strict() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_CLAMP_STRICT").as_deref() == Ok("1"))
}

/// The clamp's flag bit for [`clamp_strict`].
fn strict_bit() -> u32 {
    if clamp_strict() { victory_shader::emit::ours::CLAMP_STRICT } else { 0 }
}

/// Whether the clamp tallies what each list's records charge, by kind
/// (`victory_shader::emit::ours::CLAMP_TALLY`): in diagnostics builds
/// unless `VICTORY_CLAMP_TALLY=0`, else with `VICTORY_CLAMP_TALLY=1`. The
/// frame line names the fullest list's.
pub(crate) fn clamp_tally() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| match std::env::var("VICTORY_CLAMP_TALLY").as_deref() {
        Ok("1") => true,
        Ok("0") => false,
        _ => cfg!(feature = "diagnostics"),
    })
}

/// The power of two of each list's indirect-work budget
/// (`VICTORY_CLAMP_BUDGET=n`, 27 to 31; else 27): the cap, raised a step
/// at a time on the way to none. Records past the bounds of one draw or
/// dispatch are cut or left empty whatever it is. Only with
/// [`clamp_strict`]: without it a slot of all ones is cut to 2^26 and
/// charged, and a raised budget would let 2^(n-26) of them run a list.
pub(crate) fn budget_power() -> u32 {
    use victory_shader::emit::ours::CLAMP_BUDGET_POWER;
    static POWER: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *POWER.get_or_init(|| {
        let asked = std::env::var("VICTORY_CLAMP_BUDGET").ok().and_then(|v| v.parse().ok());
        let power = raised_power(asked, clamp_strict());
        if power != CLAMP_BUDGET_POWER {
            tracing::info!("indirect budget per list raised to 2^{power} (VICTORY_CLAMP_BUDGET)");
        } else if asked.is_some_and(|n| n != CLAMP_BUDGET_POWER) {
            tracing::warn!(
                "VICTORY_CLAMP_BUDGET={} not taken: 27 to 31, and only with VICTORY_CLAMP_STRICT=1",
                asked.unwrap_or_default()
            );
        }
        power
    })
}

/// [`budget_power`]'s rule: the power asked if it is 27 to 31 and strict
/// is on, else 27.
fn raised_power(asked: Option<u32>, strict: bool) -> u32 {
    use victory_shader::emit::ours::CLAMP_BUDGET_POWER;
    asked
        .filter(|n| strict && (CLAMP_BUDGET_POWER..=31).contains(n))
        .unwrap_or(CLAMP_BUDGET_POWER)
}

/// The clamp's flag bits for [`budget_power`] (none for the default).
fn power_bits() -> u32 {
    use victory_shader::emit::ours::{CLAMP_BUDGET_POWER, CLAMP_BUDGET_SHIFT};
    power_flags(budget_power(), CLAMP_BUDGET_POWER, CLAMP_BUDGET_SHIFT)
}

fn power_flags(power: u32, default: u32, shift: u32) -> u32 {
    if power == default { 0 } else { power << shift }
}

/// The clamp's flag bit for [`clamp_tally`].
fn tally_bit() -> u32 {
    if clamp_tally() { victory_shader::emit::ours::CLAMP_TALLY } else { 0 }
}

/// Whether no launch with a zero group count, and no pipeline whose thread
/// group the API does not allow, reaches the driver (`VICTORY_LAUNCH_GUARD`,
/// on unless 0): the clamp writes a dispatch or mesh dispatch record with a
/// zero count beside one that is not wholly empty
/// (`victory_shader::emit::ours::CLAMP_WHOLE`); the title's direct
/// dispatches and mesh dispatches and ours with a zero count are not sent
/// (`crate::draw::unfit_sent`, `crate::launches::ours_sent`). Each of
/// those runs nothing on the APIs' terms, so off changes only what the
/// driver is handed. A host compute or mesh pipeline whose thread group has
/// a zero dimension or more threads than D3D12 allows is not made
/// (`crate::pipeline::host::shape_unfit`): D3D12 refuses such a program,
/// vkd3d-proton does not look; off makes it, and its launches run as the
/// driver takes them. Direct launches past the group limits are counted
/// and sent as before either way. The counts are kept either way (the frame
/// line's 'launches with a zero or out-of-range group count').
pub(crate) fn launch_guard() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("VICTORY_LAUNCH_GUARD").as_deref() != Ok("0");
        if !on {
            tracing::info!("launches with a zero or out-of-range group count reach the driver (VICTORY_LAUNCH_GUARD=0)");
        }
        on
    })
}

/// Whether an indirect mesh dispatch record counts by its first word alone
/// (`VICTORY_MESH_X=1`, off unless set): a record that asks for x groups,
/// x from 1 to 65,535, runs as x by 1 by 1 whatever its other two counts
/// hold, as the title's direct mesh dispatches do (`crate::draw`'s
/// `dispatch_mesh`).
/// Without it a record (n, 0, 0) runs nothing, and with [`launch_guard`]
/// is written (0, 0, 0): the frame line counts 0.1 to 14.3 a frame of
/// them ('indirect mesh dispatches of 0 groups in y or z and more in
/// another'), and another project found the title's tessellated terrain in
/// them (`victory_shader::emit::ours::clamp_mesh_x_cs`, which names it).
/// That the console reads the first count alone there is inferred, not
/// documented.
///
/// Every clamp is then one that has the rule ([`make_for`]): the emitted
/// ones on Linux (a clamp compiled ahead of time is of [`SOURCE`] and is
/// not taken), `source_mesh_x` with the system's compiler. The guards
/// stay: 65,535 groups at most, unfilled records left empty (ahead, and
/// strict past 2^22), 128 charged a group to the list's budget, and no
/// launch with a zero dimension beside one that is not where
/// [`launch_guard`] is on. A record that asks for more than 65,535 groups
/// beside a 0 in y or z is not the rule's: it runs nothing, as without the
/// switch (the rule runs no record that ran nothing for being past 65,535
/// too: stale words there would be 65,535 groups of meshlets). Dispatch
/// records are clamped as without it. The frame line counts the records it
/// changed (`crate::host`'s `clamp_noted_line`).
pub(crate) fn mesh_x() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("VICTORY_MESH_X").as_deref() == Ok("1");
        if on {
            tracing::info!(
                "indirect mesh records count by x alone: x groups (1 to 65,535) beside a 0 in y or z run as x by 1 by 1, \
                 not written 0x0x0 (VICTORY_MESH_X=1)"
            );
        }
        on
    })
}

/// Whether `VICTORY_DISPATCH_SPLIT=1` asks for indirect dispatch records
/// of one row past 65,535 groups to run whole (off unless set; read once,
/// and said by [`dispatch_rows`] at the host's start, with what the host
/// answers). Named for the cut it lifts: nothing is split
/// ([`dispatch_whole`]), so `VICTORY_DISPATCH_WHOLE=1` asks for the same
/// under the name of what it does ([`rows_asked`]).
fn dispatch_split() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let set = |name: &str| std::env::var(name).ok();
        rows_asked(set("VICTORY_DISPATCH_SPLIT").as_deref(), set("VICTORY_DISPATCH_WHOLE").as_deref())
    })
}

/// [`dispatch_split`] for what the two names of the switch hold: on with
/// either set to 1, off with neither (any other value is not 1). Pure.
fn rows_asked(split: Option<&str>, whole: Option<&str>) -> bool {
    split == Some("1") || whole == Some("1")
}

/// The groups in x the host names as the most a dispatch of one row runs
/// (`D3D12_FEATURE_D3D12_OPTIONS22`'s `Max1DDispatchSize`), set by
/// [`dispatch_rows`]; 0 where it names none.
static ROW_MOST: std::sync::OnceLock<u32> = std::sync::OnceLock::new();

/// `D3D12_FEATURE_D3D12_OPTIONS22` and its data, which the bindings do not
/// have yet: two booleans (shader execution reordering, byte offset
/// views), then the most groups a dispatch and a mesh dispatch of one row
/// run.
const OPTIONS22: D3D12_FEATURE = D3D12_FEATURE(65);

/// The groups in x `device` names as the most a dispatch of one row runs,
/// 0 if it does not say. D3D12 named 65,535 a dimension for every device
/// (`D3D12_CS_DISPATCH_MAX_THREAD_GROUPS_PER_DIMENSION`) until this
/// feature; vkd3d-proton answers with Vulkan's `maxComputeWorkGroupCount[0]`
/// (libs/vkd3d/device.c, `d3d12_device_caps_init_feature_options22`), the
/// bound Vulkan itself puts on the x of a `vkCmdDispatchIndirect` record,
/// which is what an indirect dispatch of ours becomes there.
fn row_most(device: &ID3D12Device) -> u32 {
    let mut data = [0u32; 4];
    // SAFETY: the feature's data is these 16 bytes, written by the call.
    let answered = unsafe { device.CheckFeatureSupport(OPTIONS22, (&raw mut data).cast(), size_of_val(&data) as u32) };
    if answered.is_ok() { data[2] } else { 0 }
}

/// Whether a host that names `named` groups as its widest row
/// ([`row_most`]) runs the rows the switch lets through: every one of
/// them, to `CLAMP_WIDE_MOST`, so no row is ever asked of a host past
/// what it names. Pure.
fn rows_whole(asked: bool, named: u32) -> bool {
    asked && named >= victory_shader::emit::ours::CLAMP_WIDE_MOST
}

/// Asks the host's `device`, once, for the widest row it runs, and says
/// it: called at the host's start, before any clamp is made. With
/// `VICTORY_DISPATCH_SPLIT=1` also says whether [`dispatch_whole`] is
/// then on.
pub(crate) fn dispatch_rows(device: &ID3D12Device) {
    let named = *ROW_MOST.get_or_init(|| row_most(device));
    tracing::info!(groups = named, "host dispatch rows: the most groups in x it names (0: it names none, 65535 is D3D12's)");
    if !dispatch_split() {
        return;
    }
    if rows_whole(true, named) {
        tracing::info!(
            "indirect dispatches of one row past 65535 groups, to 2^20, run whole: the host names {named} groups as the \
             most of a row (VICTORY_DISPATCH_SPLIT=1, or VICTORY_DISPATCH_WHOLE=1; nothing is split)"
        );
    } else {
        tracing::warn!(
            "indirect dispatches stay cut at 65535 groups a dimension: the host names {named} groups as the most of a \
             row, under 2^20 (VICTORY_DISPATCH_SPLIT=1 does nothing here)"
        );
    }
}

/// Whether an indirect dispatch record of one row past 65,535 groups runs
/// whole (`VICTORY_DISPATCH_SPLIT=1`, off unless set, and only on a host
/// that names 2^20 groups or more as the widest row it runs,
/// [`dispatch_rows`]): a record (x, 1, 1) with x from 65,536 to 2^20 is
/// written as asked. Without it the record is cut to (65535, 1, 1) and
/// counted ('dispatches past 65535 a dimension, cut'): the title's tile
/// lists are such records, one group a tile of the picture, under 65,535
/// on Series S and 67,440 and more at Series X's 2560x1440, where the
/// last tiles of a cut list (the lowest of the picture) got no final
/// gather (`victory_shader::emit::ours::clamp_wide_cs`, which names who
/// found it).
///
/// Exact for any program: no dispatch is split and no program is told an
/// offset; the host runs the row as the console does, each group once
/// under its own number, and only a host that names such a row as one it
/// runs is given one. Every clamp is then one that has the rule
/// ([`make_for`]): the emitted ones on Linux (a clamp compiled ahead of
/// time is of [`SOURCE`] and is not taken), [`source_rules`] with the
/// system's compiler. The guards stay: a dispatch of 2^20 groups in all at
/// most (what a record of several rows could always ask for), a record
/// past that cut to 65,535 as before and strict, past 2^22, left empty as
/// before, the launch guard's rule, 64 charged a group to the list's
/// budget (a whole row charges what it runs, so a list spends its budget
/// sooner: the frame line's 'records a spent budget left empty' and 'the
/// most one list charged' say if it does). Draw and mesh records are
/// clamped as without it. The frame line counts the rows run whole
/// (`crate::host`'s `clamp_noted_line`).
pub(crate) fn dispatch_whole() -> bool {
    rows_whole(dispatch_split(), ROW_MOST.get().copied().unwrap_or(0))
}

/// The budget buffer's words the host zeroes and reads back: those every
/// clamp writes, and with [`dispatch_whole`] the word its clamps count
/// the rows run whole in (`CLAMP_WIDE_AT`, the next).
pub(crate) fn budget_words() -> usize {
    use victory_shader::emit::ours::{CLAMP_ALL_WORDS, CLAMP_WIDE_AT};
    if dispatch_whole() { CLAMP_WIDE_AT + 1 } else { CLAMP_ALL_WORDS }
}

/// The clamp's flag bit for [`launch_guard`].
fn whole_bit() -> u32 {
    if launch_guard() { victory_shader::emit::ours::CLAMP_WHOLE } else { 0 }
}

/// [`record_clamp_as`] in a host list of ours: the scratch buffer an
/// execution left in `INDIRECT_ARGUMENT` ([`done`]) is moved on from there.
#[allow(clippy::too_many_arguments)]
fn record_on(
    list: &HostList,
    c: &Clamp,
    dst: &ID3D12Resource,
    budget: u64,
    src: (&ID3D12Resource, u64),
    count: Option<(&ID3D12Resource, u64)>,
    spec: (u32, u32, u32),
    ahead: bool,
) -> bool {
    // Another buffer left there (the list's scratch grew since) is not used
    // again in this list; it decays to the common state when the list ends.
    let left = list.take_indirect_left().filter(|b| b == dst);
    let (wait_before, wait_after) = waits(waits_needed(), list.writes_waited_for());
    #[cfg(feature = "diagnostics")]
    {
        use crate::copystat::{C, add};
        add(C::ClampWaitsBeforeLeftOut, u64::from(!wait_before));
        add(C::ClampWaitsAfterLeftOut, u64::from(!wait_after));
    }
    let around = Around {
        from_indirect: left.is_some(),
        wait_before,
        wait_after,
        narrow: narrow(),
    };
    let recorded = record_clamp_as(c, &list.list, dst, budget, src, count, spec, ahead, around);
    if recorded && spec.2 > 0 {
        crate::launches::note(list, crate::launches::Kind::Ours("argument clamp"), 0, [spec.2.div_ceil(64), 1, 1]);
    }
    if !recorded && let Some(b) = left {
        list.leave_indirect(&b);
    }
    // Its wait (when the experiment leaves it in) stands before every
    // earlier write; the clamp itself writes only the scratch buffer and
    // the budget, which no title shader reads.
    if recorded && wait_before && clamp_waits_recorded() {
        list.waited_for_writes();
    }
    recorded
}

/// What [`record_clamp_as`] records around the clamp's pass.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Around {
    /// The scratch buffer is in `INDIRECT_ARGUMENT` (an execution read it
    /// and [`done`] left it there), not `COMMON`.
    from_indirect: bool,
    /// A wait for every earlier shader write before the pass: the title's
    /// passes that wrote the arguments and the count.
    wait_before: bool,
    /// The same after it.
    wait_after: bool,
    /// The scratch buffer's moves between the clamp and the execution as
    /// enhanced buffer barriers of their own stages ([`narrow`]).
    narrow: bool,
}

impl Around {
    /// Both waits, legacy moves: as the clamp was always recorded.
    #[cfg_attr(not(all(test, windows)), allow(dead_code))]
    fn waiting(from_indirect: bool) -> Around {
        Around {
            from_indirect,
            wait_before: true,
            wait_after: true,
            narrow: false,
        }
    }
}

/// Which of its two waits for every earlier shader write the clamp
/// records: `(before, after)`. With `needed` (the default), the one before
/// only if the list may have written buffers since it last waited so
/// (`waited`: [`HostList::writes_waited_for`]), and none after; else both,
/// as before.
///
/// Both are exact to leave out then. The wait before is the same barrier
/// as the list's last one (a UAV barrier on no resource), with no command
/// between them that writes what the clamp or the execution reads. After
/// the pass, the clamp has written only the scratch buffer, whose move to
/// `INDIRECT_ARGUMENT` orders those writes before the execution reads them
/// (and the move back before the next clamp writes again), and the budget,
/// which only later clamps change, each with atomic operations, and which
/// the CPU reads after the list has run. What the pass read (the title's
/// arguments) a later pass of the title may write only after a barrier of
/// its own (the arguments leave `INDIRECT_ARGUMENT`), a wait for every
/// earlier shader write here, ours included; on vkd3d-proton the move to
/// `INDIRECT_ARGUMENT` orders the pass before all later commands besides
/// (its second scope is the indirect stage, every command's first). They
/// cost: every wait makes the card finish all the shader work before it
/// (on vkd3d-proton a UAV barrier is a memory barrier from and to every
/// shader stage), and a frame of gameplay had about 2,480 clamps between
/// two such waits each (live run updH, 705 title waits besides).
fn waits(needed: bool, waited: bool) -> (bool, bool) {
    if needed { (!waited, false) } else { (true, true) }
}

/// Whether the clamp records only the waits it needs ([`waits`];
/// `VICTORY_CLAMP_WAITS=1`). Off by default: both waits, as before.
///
/// shortcut: on, a replay of snap10-1290.vrc frame 1291 on the main line
/// with the replay snapshots (be18f049) hung the card (host fence stopped
/// one short, exit 4); the same replay with it off ran through. Some list
/// work reaches the card without `State::bind` marking that it may write
/// buffers (the replay's restores or mirrored slots are the first
/// suspects), so the wait before a clamp is not always the same barrier
/// again. Saved about 7 ms of GPU a frame (main4-1290.vrc).
fn waits_needed() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_CLAMP_WAITS").is_some_and(|v| v == "1"))
}

/// Whether the clamp's waits are recorded at all (diagnostics:
/// `VICTORY_BARRIER_TEST=indirect` leaves them out).
fn clamp_waits_recorded() -> bool {
    #[cfg(feature = "diagnostics")]
    return crate::copystat::barrier_test() & 2 == 0;
    #[cfg(not(feature = "diagnostics"))]
    true
}

/// Whether the scratch buffer's moves around the clamp are enhanced buffer
/// barriers that name their stages (`VICTORY_CLAMP_SYNC=1`; off by
/// default): from the execution's read of the arguments to the clamp's
/// writes, and from those writes to the next execution's read. The legacy
/// move out of `UNORDERED_ACCESS` names no stage: vkd3d-proton waits for
/// every shader stage before it, so the card finished the draws before the
/// clamp too, not only the clamp. A buffer barrier on vkd3d-proton is a
/// memory barrier between the stages it names (`EXECUTE_INDIRECT`: the
/// indirect read and compute; `COMPUTE_SHADING`), so draws in flight
/// before it may go on. The move from `COMMON` at the list's first clamp
/// stays a legacy one (it orders whatever lists before used the buffer).
/// Off by default: whether the card keeps drawing across it, and that
/// nothing else relied on the wider wait, needs a run on the card.
fn narrow() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_CLAMP_SYNC").as_deref() == Ok("1"))
}

/// An enhanced barrier on all of `buffer`: its writes or reads in `from`
/// (stages, accesses) before its uses in `to` after.
fn buffer_barrier(
    buffer: &ID3D12Resource,
    from: (D3D12_BARRIER_SYNC, D3D12_BARRIER_ACCESS),
    to: (D3D12_BARRIER_SYNC, D3D12_BARRIER_ACCESS),
) -> D3D12_BUFFER_BARRIER {
    D3D12_BUFFER_BARRIER {
        SyncBefore: from.0,
        SyncAfter: to.0,
        AccessBefore: from.1,
        AccessAfter: to.1,
        // SAFETY: a borrowed pointer, never released through the barrier.
        pResource: unsafe { std::mem::transmute_copy(buffer) },
        Offset: 0,
        Size: u64::MAX,
    }
}

/// Records `barriers` as one enhanced group; false if the list has no
/// enhanced barriers (the caller records the legacy move instead).
fn record_buffer_barriers(l: &ID3D12GraphicsCommandList, barriers: &[D3D12_BUFFER_BARRIER]) -> bool {
    use windows::core::Interface;
    let Ok(l7) = l.cast::<ID3D12GraphicsCommandList7>() else {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::warn!("VICTORY_CLAMP_SYNC=1: the host list has no enhanced barriers; legacy moves"));
        return false;
    };
    let group = D3D12_BARRIER_GROUP {
        Type: D3D12_BARRIER_TYPE_BUFFER,
        NumBarriers: barriers.len() as u32,
        Anonymous: D3D12_BARRIER_GROUP_0 {
            pBufferBarriers: barriers.as_ptr(),
        },
    };
    // SAFETY: an open list; the barriers name live buffers and outlive the call.
    unsafe { l7.Barrier(&[group]) };
    true
}

#[cfg_attr(not(all(test, windows)), allow(dead_code))]
fn record_clamp(
    c: &Clamp,
    l: &ID3D12GraphicsCommandList,
    dst: &ID3D12Resource,
    budget: u64,
    src: (&ID3D12Resource, u64),
    count: Option<(&ID3D12Resource, u64)>,
    spec: (u32, u32, u32),
) -> bool {
    record_clamp_as(c, l, dst, budget, src, count, spec, false, Around::waiting(false))
}

/// [`record_clamp`]; `ahead`: the records are a window clamped ahead of
/// their draws ([`bound_ahead`]); `around`: what is recorded around the
/// pass ([`Around`]).
#[allow(clippy::too_many_arguments)]
fn record_clamp_as(
    c: &Clamp,
    l: &ID3D12GraphicsCommandList,
    dst: &ID3D12Resource,
    budget: u64,
    (src, src_offset): (&ID3D12Resource, u64),
    count: Option<(&ID3D12Resource, u64)>,
    (kind, stride, records): (u32, u32, u32),
    ahead: bool,
    around: Around,
) -> bool {
    let Some(bytes) = validate_layout(
        (kind, stride, records),
        src_offset,
        count.map(|(_, off)| off),
    ) else {
        return false;
    };
    // SAFETY: live D3D12 buffer resources.
    let (src_base, dst_gpu) = unsafe { (src.GetGPUVirtualAddress(), dst.GetGPUVirtualAddress()) };
    if !src_base.is_multiple_of(4) || !dst_gpu.is_multiple_of(4) || !budget.is_multiple_of(4) {
        return false;
    }
    let (src_gpu, args_offset) = match src_offset
        .checked_add(bytes)
        .filter(|&end| end <= u64::from(u32::MAX))
    {
        Some(_) => (src_base, src_offset as u32),
        None => {
            let Some(rebased) = src_base.checked_add(src_offset) else {
                return false;
            };
            (rebased, 0)
        }
    };
    let (count_gpu, has_count, count_offset) = match count {
        Some((buf, off)) => {
            // SAFETY: a live D3D12 buffer resource.
            let base = unsafe { buf.GetGPUVirtualAddress() };
            if !base.is_multiple_of(4) {
                return false;
            }
            match off.checked_add(4).filter(|&end| end <= u64::from(u32::MAX)) {
                Some(_) => (base, 1u32, off as u32),
                None => {
                    let Some(rebased) = base.checked_add(off) else {
                        return false;
                    };
                    (rebased, 1u32, 0u32)
                }
            }
        }
        None => (src_gpu, 0u32, 0u32),
    };
    let flags = has_count
        | (u32::from(ahead) << 1)
        | pool_bit(charge_old())
        | strict_bit()
        | tally_bit()
        | whole_bit()
        | power_bits();
    let constants = [kind, stride, records, args_offset, flags, count_offset];
    // SAFETY: an open list; our root signature and pipeline; live source,
    // count, scratch destination, and budget buffers. `src` and `count` stay
    // in `COMMON` / `GENERIC_READ` via implicit buffer promotion while `dst`
    // transitions `COMMON -> UNORDERED_ACCESS -> INDIRECT_ARGUMENT`.
    // Diagnostics: counted; `VICTORY_BARRIER_TEST=indirect` leaves the two
    // waits for every earlier shader write out (the state changes stay).
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(crate::copystat::C::IndirectBounded, 1);
    let waits = clamp_waits_recorded();
    let Around {
        from_indirect,
        wait_before,
        wait_after,
        narrow,
    } = around;
    // The transition from the read of the execution before (if it left
    // the buffer in its state) also orders this clamp's writes after it.
    let before = if from_indirect {
        D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT
    } else {
        D3D12_RESOURCE_STATE_COMMON
    };
    let first = [
        uav_barrier(),
        transition(dst, before, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
    ];
    let second = [
        uav_barrier(),
        transition(
            dst,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
        ),
    ];
    let (wait_before, wait_after) = (waits && wait_before, waits && wait_after);
    // Narrow moves: the execution's read before the clamp's writes, those
    // writes before the next execution's read ([`narrow`]).
    let read = (D3D12_BARRIER_SYNC_EXECUTE_INDIRECT, D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT);
    let written = (D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS);
    unsafe {
        // Earlier shader writes (the title's argument and count passes) first.
        if narrow && from_indirect {
            if wait_before {
                l.ResourceBarrier(&first[..1]);
            }
            if !record_buffer_barriers(l, &[buffer_barrier(dst, read, written)]) {
                l.ResourceBarrier(&first[1..]);
            }
        } else {
            l.ResourceBarrier(&first[usize::from(!wait_before)..]);
        }
        if records > 0 {
            l.SetComputeRootSignature(&c.root);
            l.SetPipelineState(&c.pso);
            l.SetComputeRoot32BitConstants(0, 6, constants.as_ptr().cast(), 0);
            l.SetComputeRootShaderResourceView(1, src_gpu);
            l.SetComputeRootShaderResourceView(2, count_gpu);
            l.SetComputeRootUnorderedAccessView(3, dst_gpu);
            l.SetComputeRootUnorderedAccessView(4, budget);
            l.Dispatch(records.div_ceil(64), 1, 1);
        }
        if narrow {
            if wait_after {
                l.ResourceBarrier(&second[..1]);
            }
            if !record_buffer_barriers(l, &[buffer_barrier(dst, written, read)]) {
                l.ResourceBarrier(&second[1..]);
            }
        } else {
            l.ResourceBarrier(&second[usize::from(!wait_after)..]);
        }
    }
    #[cfg(feature = "diagnostics")]
    if narrow {
        crate::copystat::add(crate::copystat::C::ClampNarrowMoves, 1 + u64::from(from_indirect));
    }
    true
}

/// After indirect execution (or if preparation failed after [`bound`]):
/// the scratch buffer stays in `INDIRECT_ARGUMENT` and the next clamp moves
/// it on from there ([`record_on`]); at the end of the list it decays to the
/// common state, as buffers do.
///
/// It went back to the common state after every execution: a barrier per
/// indirect draw, and on vkd3d-proton every `ResourceBarrier` ends the
/// render pass, so each of the frame's ~5,000 indirect mesh draws (of
/// next to nothing, most of them) ran in a render pass of its own, even
/// the ones a window of records (`VICTORY_INDIRECT_WINDOW`) leaves without
/// a clamp. `VICTORY_INDIRECT_LEAVE=0`: the barrier after each execution,
/// as before.
pub(crate) fn done(list: &HostList, scratch: &ID3D12Resource) {
    if leave() {
        list.leave_indirect(scratch);
    } else {
        done_on(&list.list, scratch);
    }
}

/// Whether [`done`] leaves the scratch buffer in `INDIRECT_ARGUMENT`
/// (unless `VICTORY_INDIRECT_LEAVE=0`).
fn leave() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_INDIRECT_LEAVE").is_none_or(|v| v != "0"))
}

fn done_on(list: &ID3D12GraphicsCommandList, scratch: &ID3D12Resource) {
    // SAFETY: an open list and a live scratch buffer in INDIRECT_ARGUMENT.
    unsafe {
        list.ResourceBarrier(&[transition(
            scratch,
            D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
            D3D12_RESOURCE_STATE_COMMON,
        )])
    };
}

fn uav_barrier() -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                pResource: std::mem::ManuallyDrop::new(None),
            }),
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The clamp compiles with the system's compiler (Linux: DXBC, DXC or
    /// emitted) and the host takes it.
    #[test]
    fn argument_clamp_builds() {
        if super::host().is_none() {
            return; // no host GPU here
        }
        // Linux: whether the clamp comes without DXC.
        #[cfg(not(windows))]
        let precompiled = std::env::var_os("VICTORY_CLAMP_DXBC").is_some()
            || std::env::var_os("VICTORY_DXCOMPILER").is_none();
        #[cfg(not(windows))]
        let handler = || {
            victory_loader::linux::signals::install();
            // SAFETY: a query into a zeroed action of ours.
            unsafe {
                let mut action: libc::sigaction = std::mem::zeroed();
                libc::sigaction(libc::SIGSEGV, std::ptr::null(), &mut action);
                action.sa_sigaction
            }
        };
        #[cfg(not(windows))]
        let ours = handler();
        assert!(super::clamp().is_some());
        // DXC's LLVM took the fault handler at its first compile; ours is back.
        #[cfg(not(windows))]
        if !precompiled {
            assert_eq!(handler(), ours);
        }
    }

    /// DXBC of the clamp's earlier sources (in-place, `args`; then before
    /// the pool rule, `has_count`; then before strict, `flags`; then before
    /// the tally, `rules`; then before the budget's power, `asks`) is
    /// refused; this source's names are
    /// taken. The strings are those of the reflection chunks vkd3d-shader
    /// (Wine's D3DCompile) wrote for the launcher.
    #[cfg(not(windows))]
    #[test]
    fn only_this_sources_dxbc_is_taken() {
        let first = b"DXBC....RDEF....args\0budget\0Record\0kind\0uint\0stride\0records\0unused\0";
        assert!(!of_this_source(first));
        let before_pool = b"DXBC....RDEF....src_args\0count_buf\0dst_args\0budget\0Record\0\
            kind\0uint\0stride\0records\0args_offset\0has_count\0count_offset\0";
        assert!(!of_this_source(before_pool));
        let before_strict = b"DXBC....RDEF....src_args\0count_buf\0dst_args\0budget\0Record\0\
            kind\0uint\0stride\0records\0args_offset\0flags\0count_offset\0";
        assert!(!of_this_source(before_strict));
        let before_tally = b"DXBC....RDEF....src_args\0count_buf\0dst_args\0budget\0Record\0\
            kind\0uint\0stride\0records\0args_offset\0rules\0count_offset\0";
        assert!(!of_this_source(before_tally));
        let before_power = b"DXBC....RDEF....src_args\0count_buf\0dst_args\0budget\0Record\0\
            kind\0uint\0stride\0records\0args_offset\0asks\0count_offset\0";
        assert!(!of_this_source(before_power));
        let before_guard = b"DXBC....RDEF....src_args\0count_buf\0dst_args\0budget\0Record\0\
            kind\0uint\0stride\0records\0args_offset\0wants\0count_offset\0";
        assert!(!of_this_source(before_guard));
        let new = b"DXBC....RDEF....src_args\0count_buf\0dst_args\0budget\0Record\0\
            kind\0uint\0stride\0records\0args_offset\0terms\0count_offset\0";
        assert!(of_this_source(new));
        // Each name is one SOURCE declares.
        for name in SOURCE_NAMES {
            let name = std::str::from_utf8(&name[..name.len() - 1]).unwrap();
            assert!(
                SOURCE.contains(&format!(" {name};")) || SOURCE.contains(&format!(" {name} :")),
                "{name}"
            );
        }
        // The launcher cuts the source out between these two lines.
        assert!(SOURCE.ends_with("}\n"));
        assert!(!SOURCE.contains("Load(") && !SOURCE.contains(".Store"));
    }

    /// The emitted clamp's root views are at the registers
    /// [`root_signature`] gives them: their parameter indices.
    #[cfg(not(windows))]
    #[test]
    fn the_emitted_clamps_views_are_where_its_root_signature_puts_them() {
        use victory_shader::emit::ours::*;
        assert_eq!([CLAMP_SOURCE, CLAMP_COUNT, CLAMP_DEST, CLAMP_BUDGET], [1, 2, 3, 4]);
        assert_eq!(CLAMP_RECORD_DWORDS, 6);
        assert!(emitted().starts_with(b"DXBC"));
    }

    #[test]
    fn ahead_runs_join_walks_at_one_step() {
        // A mesh record (12 bytes) alone: the next one 32 bytes on joins.
        assert_eq!(run_step((0x100, 12, 1, 0), 0x120, 10, 12), Some(32));
        // Then only that step.
        assert_eq!(run_step((0x100, 32, 2, 0), 0x140, 10, 12), Some(32));
        assert_eq!(run_step((0x100, 32, 2, 0), 0x150, 10, 12), None);
        // Not before the last record, not overlapping it, not far.
        assert_eq!(run_step((0x100, 12, 1, 0), 0x100, 10, 12), None);
        assert_eq!(run_step((0x100, 12, 1, 0), 0x108, 10, 12), None);
        assert_eq!(run_step((0x100, 12, 1, 0), 0x100 + 68, 10, 12), None);
        // Steps of whole words only.
        assert_eq!(run_step((0x100, 12, 1, 0), 0x10e, 10, 12), None);
        // An indexed draw's record is 20 bytes: a 16-byte step would cut it.
        assert_eq!(run_step((0x100, 20, 1, 0), 0x110, 1, 20), None);
        assert_eq!(run_step((0x100, 20, 1, 0), 0x114, 1, 20), Some(20));
        // Not past the run's slot buffer.
        let near_end = AHEAD_BYTES - 2 * 32;
        assert_eq!(run_step((0x100, 32, 1, near_end), 0x120, 10, 12), None);
        assert_eq!(run_step((0x100, 32, 1, near_end - 32), 0x120, 10, 12), Some(32));
    }

    #[test]
    fn segments_are_learned_by_their_first_record() {
        let first = 0x7fff_0000_1000;
        assert_eq!(segment_reads(first), 0);
        segment_ended(first, 3);
        assert_eq!(segment_reads(first), 3);
        segment_ended(first, 40);
        assert!(segment_reads(first) >= SEGMENT_MOST);
    }

    #[test]
    fn rejects_unaligned_or_undersized_layouts() {
        assert_eq!(validate_layout((0, 16, 4), 0, None), Some(64));
        assert_eq!(validate_layout((1, 20, 4), 64, Some(128)), Some(80));
        assert_eq!(validate_layout((2, 12, 0), 0, Some(0)), Some(0));
        assert_eq!(validate_layout((10, 16, 2), 8, None), Some(32));
        // Undersized strides for each kind.
        assert_eq!(validate_layout((0, 12, 1), 0, None), None);
        assert_eq!(validate_layout((1, 16, 1), 0, None), None);
        assert_eq!(validate_layout((2, 8, 1), 0, None), None);
        assert_eq!(validate_layout((10, 8, 1), 0, None), None);
        // Unknown kind.
        assert_eq!(validate_layout((3, 16, 1), 0, None), None);
        // Unaligned stride, source offset, or count offset.
        assert_eq!(validate_layout((0, 18, 1), 0, None), None);
        assert_eq!(validate_layout((0, 16, 1), 2, None), None);
        assert_eq!(validate_layout((0, 16, 1), 0, Some(6)), None);
        // Total byte size exceeding 32-bit ByteAddressBuffer indexing.
        assert_eq!(validate_layout((1, 20, u32::MAX), 0, None), None);
    }

    /// The clamp's arithmetic on one record, as [`SOURCE`] has it (and
    /// `victory_shader::emit::ours::clamp_cs`): the words it writes before
    /// the budget's say, what it charges, and the budget buffer's word that
    /// counts why it was cut or left empty (0: neither).
    fn record(kind: u32, asked: [u32; 3], flags: u32, id: u32) -> ([u32; 3], u32, usize) {
        record_as(kind, asked, flags, id, false)
    }

    /// [`record`], or with `mesh_x` the arithmetic of the clamps with the
    /// mesh records' rule ([`source_mesh_x`],
    /// `victory_shader::emit::ours::clamp_mesh_x_cs`; `VICTORY_MESH_X=1`).
    fn record_as(kind: u32, asked: [u32; 3], flags: u32, id: u32, mesh_x: bool) -> ([u32; 3], u32, usize) {
        record_with(kind, asked, flags, id, mesh_x, false)
    }

    /// [`record_as`], or with `whole` the arithmetic of the clamps with
    /// the one-row dispatch records' rule too ([`source_wide`],
    /// `victory_shader::emit::ours::clamp_wide_cs`;
    /// `VICTORY_DISPATCH_SPLIT=1` on a host that runs such rows).
    fn record_with(kind: u32, asked: [u32; 3], flags: u32, id: u32, mesh_x: bool, whole: bool) -> ([u32; 3], u32, usize) {
        let ahead = flags & 2 != 0;
        let strict = flags & CLAMP_STRICT != 0;
        let mut note = 0;
        match kind {
            0 | 1 => {
                let mut asked = asked;
                let most = (1u32 << 26) / asked[0].min(1 << 24).max(1);
                if (ahead || strict) && (asked[0] > 1 << 24 || asked[1] > 1 << 24) {
                    asked = [0, 0, asked[2]];
                    note = 3;
                } else if ((ahead && flags & 4 != 0 && id != 0) || strict) && asked[1] > most {
                    asked = [0, 0, asked[2]];
                    note = 4;
                } else if asked[0] > 1 << 24 || asked[1] > most {
                    note = 5;
                }
                let count = asked[0].min(1 << 24);
                let instances = asked[1].min((1 << 26) / count.max(1));
                ([count, instances, asked[2]], count * instances, note)
            }
            2 => {
                let mut g = asked.map(|a| a.min(65535));
                if asked.iter().any(|&a| a > 65535) {
                    note = 6;
                }
                // Counted in its own word, and not through `note`, which
                // the zero dimension's rule below reads ([`WIDE_RULE`]).
                let row = whole && asked[1] == 1 && asked[2] == 1 && asked[0] > 65535 && asked[0] <= 1 << 20;
                if row {
                    g = [asked[0], 1, 1];
                    note = 0;
                }
                if g[2] != 0 && g[0] * g[1] > (1 << 20) / g[2] {
                    g = [0; 3];
                    note = 7;
                }
                if strict && asked.iter().any(|&a| a > 1 << 22) {
                    g = [0; 3];
                }
                let (g, note) = zero_dimension(g, note, flags, 27);
                (g, g[0] * g[1] * g[2] * 64, if row { victory_shader::emit::ours::CLAMP_WIDE_AT } else { note })
            }
            _ => {
                let mut g = asked;
                if (ahead && g[0] > 65535) || (strict && g[0] > 1 << 22) {
                    g = [0; 3];
                    note = 8;
                } else if g[0] > 65535 || g[1] > 1 || g[2] > 1 {
                    note = 9;
                }
                let mut g = [g[0].min(65535), g[1].min(1), g[2].min(1)];
                if mesh_x && g[0] != 0 && asked[0] <= 65535 {
                    if g[1] == 0 || g[2] == 0 {
                        note = victory_shader::emit::ours::CLAMP_MESH_X_AT;
                    }
                    g = [g[0], 1, 1];
                }
                let (g, note) = zero_dimension(g, note, flags, 29);
                (g, g[0] * g[1] * g[2] * 128, note)
            }
        }
    }

    /// [`record`]'s rule for bounded group counts `g` with a zero beside a
    /// count that is not: noted in word `at` (0 in x) or `at + 1` (0 in y
    /// or z) in place of `note`, and with the launch guard's bit written
    /// (0, 0, 0).
    fn zero_dimension(g: [u32; 3], note: usize, flags: u32, at: usize) -> ([u32; 3], usize) {
        let note = if g[0] == 0 && (g[1] | g[2]) != 0 {
            at
        } else if g[0] != 0 && (g[1] == 0 || g[2] == 0) {
            at + 1
        } else {
            note
        };
        let whole = flags & victory_shader::emit::ours::CLAMP_WHOLE != 0;
        (if whole && note >= at { [0; 3] } else { g }, note)
    }

    /// One pass of the clamp over `records` (lanes in order) against the
    /// list's budget `words`: the words written for each record.
    fn pass(words: &mut [u32; CLAMP_ALL_WORDS], kind: u32, records: &[[u32; 3]], flags: u32) -> Vec<[u32; 3]> {
        pass_as(words, kind, records, flags, false)
    }

    /// [`pass`], each record as [`record_as`] clamps it.
    fn pass_as(words: &mut [u32; CLAMP_ALL_WORDS], kind: u32, records: &[[u32; 3]], flags: u32, mesh_x: bool) -> Vec<[u32; 3]> {
        pass_with(words, kind, records, flags, mesh_x, false)
    }

    /// [`pass`], each record as [`record_with`] clamps it; `words` has the
    /// word of the rows run whole too when `whole`.
    fn pass_with(words: &mut [u32], kind: u32, records: &[[u32; 3]], flags: u32, mesh_x: bool, whole: bool) -> Vec<[u32; 3]> {
        let power = (flags >> 8) & 31;
        let budget: u32 = 1 << if power == 0 { 27 } else { power };
        let mut out = Vec::new();
        for (id, &asked) in records.iter().enumerate() {
            let (mut words_out, cost, note) = record_with(kind, asked, flags, id as u32, mesh_x, whole);
            if note != 0 {
                words[note] += 1;
            }
            if cost > 0 {
                let before = words[0];
                if before < budget {
                    words[0] = if budget - before <= cost { budget } else { before + cost };
                }
                if before >= budget || budget - before < cost {
                    words[CLAMP_WORDS - 1] += 1;
                    words_out[0] = 0;
                    words_out[1] = 0;
                    if kind > 1 {
                        words_out[2] = 0;
                    }
                }
            }
            out.push(words_out);
        }
        out
    }

    use victory_shader::emit::ours::{CLAMP_NOTES, CLAMP_POOL, CLAMP_STRICT, CLAMP_WHOLE, CLAMP_WORDS};

    /// The budget's power in the flags: none is 2^27; 2^28 lets twice the
    /// work through, and the records after it run.
    #[test]
    fn a_raised_budget_lets_more_work_run() {
        use victory_shader::emit::ours::{CLAMP_BUDGET_POWER, CLAMP_BUDGET_SHIFT};
        assert_eq!(power_flags(27, CLAMP_BUDGET_POWER, CLAMP_BUDGET_SHIFT), 0);
        assert_eq!(power_flags(28, CLAMP_BUDGET_POWER, CLAMP_BUDGET_SHIFT), 28 << 8);
        assert_eq!(power_flags(31, CLAMP_BUDGET_POWER, CLAMP_BUDGET_SHIFT), 31 << 8);
        // Nine draws of 4,091 vertices and instances (stw1's largest),
        // then a small one.
        let mut list = vec![[4091, 4091, 0]; 9];
        list.push([600, 1, 0]);
        for (flags, ran, spent) in [(0, 8, 2), (28 << 8, 10, 0), (31 << 8, 10, 0)] {
            let mut words = [0; CLAMP_ALL_WORDS];
            let out = pass(&mut words, 1, &list, flags);
            assert_eq!(out.iter().filter(|r| r[0] != 0).count(), ran, "flags {flags}");
            assert_eq!(words[CLAMP_WORDS - 1], spent, "flags {flags}");
        }
        // Taken only with strict, and only 27 to 31.
        assert_eq!(raised_power(Some(28), true), 28);
        assert_eq!(raised_power(Some(31), true), 31);
        assert_eq!(raised_power(Some(28), false), 27);
        assert_eq!(raised_power(Some(32), true), 27);
        assert_eq!(raised_power(Some(26), true), 27);
        assert_eq!(raised_power(None, true), 27);
        // The power's bits sit clear of the others the host sets.
        assert_eq!((31 << CLAMP_BUDGET_SHIFT) & (1 | 2 | CLAMP_POOL | CLAMP_STRICT | 16), 0);
    }

    /// Strict: the records ahead's rules hold for a record of any list,
    /// read now or with a count, and a dispatch past 65,535 a dimension is
    /// left empty; nothing a draw or dispatch can ask for within the
    /// bounds changes.
    #[test]
    fn strict_leaves_impossible_records_empty_in_any_list() {
        for flags in [0, 1, 2, CLAMP_POOL, 1 | CLAMP_POOL] {
            let f = flags | CLAMP_STRICT;
            for id in [0, 1, 63] {
                // Draws past 2^24 vertices or instances, or needing an
                // instance cut: empty, no cost (the title's third word kept).
                assert_eq!(record(1, [(1 << 24) + 1, 1, 7], f, id), ([0, 0, 7], 0, 3));
                assert_eq!(record(0, [1, (1 << 24) + 1, 7], f, id), ([0, 0, 7], 0, 3));
                assert_eq!(record(1, [0xd39f, 0x3b0168, 7], f, id), ([0, 0, 7], 0, 4));
                assert_eq!(record(0, [4096, 16385, 0], f, id), ([0, 0, 0], 0, 4));
                // Within the bounds: as asked.
                assert_eq!(record(0, [4096, 16384, 0], f, id), ([4096, 16384, 0], 1 << 26, 0));
                assert_eq!(record(1, [36, 1, 9], f, id), ([36, 1, 9], 36, 0));
                // Dispatches: past 2^22 a dimension empty, note 6; past
                // 65,535 cut as before (the title's tile lists ask 67,440);
                // too many groups as before.
                assert_eq!(record(2, [1 << 22, 1, 1], f, id), ([65535, 1, 1], 65535 * 64, 6));
                assert_eq!(record(2, [67440, 1, 1], f, id), ([65535, 1, 1], 65535 * 64, 6));
                assert_eq!(record(2, [(1 << 22) + 1, 1, 1], f, id), ([0; 3], 0, 6));
                assert_eq!(record(2, [1, 1, u32::MAX], f, id), ([0; 3], 0, 6));
                assert_eq!(record(2, [70000, 70000, 1], f, id), ([0; 3], 0, 7));
                assert_eq!(record(2, [2048, 1024, 1], f, id), ([0; 3], 0, 7));
                assert_eq!(record(2, [65535, 16, 1], f, id), ([65535, 16, 1], 65535 * 16 * 64, 0));
                // Mesh dispatches: past 2^22 empty (ahead: past 65,535);
                // past 65,535 and taller ones cut as before.
                assert_eq!(record(10, [u32::MAX; 3], f, id), ([0; 3], 0, 8));
                assert_eq!(record(10, [(1 << 22) + 1, 1, 1], f, id), ([0; 3], 0, 8));
                let at = if flags & 2 != 0 { ([0; 3], 0, 8) } else { ([65535, 1, 1], 65535 * 128, 9) };
                assert_eq!(record(10, [65536, 1, 1], f, id), at);
                assert_eq!(record(10, [65535, 1, 1], f, id), ([65535, 1, 1], 65535 * 128, 0));
                assert_eq!(record(10, [40, 2, 1], f, id), ([40, 1, 1], 40 * 128, 9));
            }
        }
        // Two impossible draws no longer spend the list's budget: the
        // records after them run.
        let list = [[0xd39f, 0x3b0168, 0], [0xd39f, 0x3b0168, 0], [0xd39f, 0x3b0168, 0], [600, 1, 0]];
        for (flags, last, spent) in [(0, [0, 0, 0], 2), (CLAMP_STRICT, [600, 1, 0], 0)] {
            let mut words = [0; CLAMP_ALL_WORDS];
            let out = pass(&mut words, 1, &list, flags);
            assert_eq!((out[3], words[CLAMP_WORDS - 1]), (last, spent), "flags {flags}");
        }
    }

    /// The pool slot vipc logged ("asked 0xd39f 0x3b0168"), read ahead in a
    /// window: cut to 1,238 instances and charged about 2^26 before; now
    /// left empty at no cost. Two of them left 68,428 of the list's 2^27,
    /// the third took the rest, and every record clamped after them in the
    /// list ran empty.
    #[test]
    fn a_pool_slot_read_ahead_no_longer_spends_the_budget() {
        let slot = [0xd39f, 0x3b0168, 0];
        let ahead = 2;
        let (old, new) = (ahead | pool_bit(true), ahead | pool_bit(false));
        assert_eq!(record(1, slot, old, 1), ([0xd39f, 1238, 0], 0xd39f * 1238, 5));
        assert!(0xd39f * 1238 > (1 << 26) - 0xd39f);
        assert_eq!(record(1, slot, new, 1), ([0, 0, 0], 0, 4));
        // A window: a draw, three pool slots, a draw; then a draw clamped
        // alone, and the next window.
        let window = [[3000, 4, 7], slot, slot, slot, [600, 1, 9]];
        for (flags, emptied) in [(old, 5), (new, 0)] {
            let mut words = [0; CLAMP_ALL_WORDS];
            let drawn = pass(&mut words, 1, &window, flags);
            let alone = pass(&mut words, 1, &[[36, 1, 0]], 0);
            let next = pass(&mut words, 1, &[[3000, 4, 0], [600, 1, 0]], flags);
            assert_eq!(drawn[0], [3000, 4, 7]);
            assert_eq!(words[CLAMP_WORDS - 1], emptied, "flags {flags}");
            if flags == new {
                assert_eq!(drawn[1..], [[0, 0, 0], [0, 0, 0], [0, 0, 0], [600, 1, 9]]);
                assert_eq!((alone[0], next), ([36, 1, 0], vec![[3000, 4, 0], [600, 1, 0]]));
                assert_eq!(words[0], 2 * (12000 + 600) + 36);
                assert_eq!(words[3..CLAMP_WORDS - 1], [0, 3, 0, 0, 0, 0, 0]);
            } else {
                assert_eq!(drawn[1..3], [[0xd39f, 1238, 0], [0xd39f, 1238, 0]]);
                assert_eq!(drawn[3..], [[0, 0, 0], [0, 0, 9]]);
                assert_eq!((alone[0], next), ([0, 0, 0], vec![[0, 0, 0], [0, 0, 0]]));
                assert_eq!(words[0], 1 << 27);
                assert_eq!(words[3..CLAMP_WORDS - 1], [0, 0, 3, 0, 0, 0, 0]);
            }
        }
    }

    /// The window's first record is the one a draw reads now: cut and
    /// charged as before, as is a record clamped alone or with a count.
    #[test]
    fn the_records_a_draw_reads_now_are_cut_as_before() {
        let big = [0xd39f, 0x3b0168, 0];
        let cut = ([0xd39f, 1238, 0], 0xd39f * 1238, 5);
        assert_eq!(record(1, big, 2 | CLAMP_POOL, 0), cut);
        for id in [0, 1, 63] {
            assert_eq!(record(1, big, CLAMP_POOL, id), cut);
            assert_eq!(record(0, big, 1 | CLAMP_POOL, id), cut);
        }
        // Ahead, a count past 2^24 is unfilled whatever the switch says.
        for flags in [2, 2 | CLAMP_POOL] {
            assert_eq!(record(1, [1, (1 << 24) + 1, 0], flags, 0), ([0, 0, 0], 0, 3));
        }
        // Nothing to cut: as asked, ahead or not.
        for (flags, id) in [(2 | CLAMP_POOL, 5), (0, 0)] {
            assert_eq!(record(0, [4096, 16384, 0], flags, id), ([4096, 16384, 0], 1 << 26, 0));
            assert_eq!(record(0, [0, 1 << 24, 0], flags, id), ([0, 1 << 24, 0], 0, 0));
        }
        // One instance past the most: cut, or ahead past the first, empty.
        assert_eq!(record(0, [4096, 16385, 0], 2 | CLAMP_POOL, 5), ([0, 0, 0], 0, 4));
        assert_eq!(record(0, [4096, 16385, 0], 2, 5), ([4096, 16384, 0], 1 << 26, 5));
    }

    /// Dispatches and mesh dispatches are noted by why, cut or left empty
    /// as before.
    #[test]
    fn dispatches_are_noted_by_why() {
        assert_eq!(record(2, [70000, 1, 1], 0, 0), ([65535, 1, 1], 65535 * 64, 6));
        assert_eq!(record(2, [2048, 1024, 1], 0, 0), ([0; 3], 0, 7));
        assert_eq!(record(2, [70000, 70000, 1], 0, 0), ([0; 3], 0, 7));
        assert_eq!(record(2, [64, 64, 64], 0, 0), ([64, 64, 64], 64 * 64 * 64 * 64, 0));
        assert_eq!(record(10, [u32::MAX; 3], 2 | CLAMP_POOL, 3), ([0; 3], 0, 8));
        assert_eq!(record(10, [u32::MAX, 1, 1], 0, 0), ([65535, 1, 1], 65535 * 128, 9));
        assert_eq!(record(10, [40, 2, 1], 0, 0), ([40, 1, 1], 40 * 128, 9));
        assert_eq!(record(10, [40, 1, 1], 2 | CLAMP_POOL, 3), ([40, 1, 1], 40 * 128, 0));
    }

    /// A dispatch or mesh dispatch record whose bounded counts hold a zero
    /// beside a count that is not runs nothing: counted by kind and
    /// dimension from `CLAMP_ZERO_AT` in place of a cut, and with the
    /// launch guard's bit written (0, 0, 0), as the emitted clamp does
    /// (`victory_shader::emit::ours`' test of it); all zero or none, as
    /// before.
    #[test]
    fn a_zero_dimension_beside_another_is_written_wholly_empty() {
        use victory_shader::emit::ours::{CLAMP_ALL_WORDS, CLAMP_ZERO_AT};
        for whole in [0, CLAMP_WHOLE] {
            let w = |asked: [u32; 3]| if whole != 0 { [0; 3] } else { asked };
            assert_eq!(record(2, [5, 0, 3], whole, 0), (w([5, 0, 3]), 0, CLAMP_ZERO_AT + 1));
            assert_eq!(record(2, [0, 4, 1], whole, 0), (w([0, 4, 1]), 0, CLAMP_ZERO_AT));
            assert_eq!(record(2, [70000, 0, 1], whole, 0), (w([65535, 0, 1]), 0, CLAMP_ZERO_AT + 1));
            assert_eq!(record(2, [0, 0, 0], whole, 0), ([0; 3], 0, 0));
            assert_eq!(record(2, [7, 2, 1], whole, 0), ([7, 2, 1], 7 * 2 * 64, 0));
            assert_eq!(record(10, [40, 0, 1], whole, 0), (w([40, 0, 1]), 0, CLAMP_ZERO_AT + 3));
            assert_eq!(record(10, [0, 1, 1], whole, 0), (w([0, 1, 1]), 0, CLAMP_ZERO_AT + 2));
            assert_eq!(record(10, [0, 5, 0], whole, 0), (w([0, 1, 0]), 0, CLAMP_ZERO_AT + 2));
            assert_eq!(record(10, [40, 2, 1], whole, 0), ([40, 1, 1], 40 * 128, 9));
            // Ahead and unfilled: empty as before, noted as before.
            assert_eq!(record(10, [u32::MAX, 0, 1], whole | 2, 0), ([0; 3], 0, 8));
        }
        // In a list: they cost nothing, the records after them run.
        let mut words = [0; CLAMP_ALL_WORDS];
        let out = pass(&mut words, 2, &[[5, 0, 3], [0, 4, 1], [2, 2, 2]], CLAMP_WHOLE);
        assert_eq!(out, [[0; 3], [0; 3], [2, 2, 2]]);
        assert_eq!(words[CLAMP_ZERO_AT..], [1, 1, 0, 0]);
        assert_eq!(words[0], 8 * 64);
    }

    /// `VICTORY_MESH_X=1`: a mesh record counts by its first word alone.
    /// (n, 0, 0), which without it runs nothing and the launch guard
    /// writes (0, 0, 0), runs as (n, 1, 1) and charges n groups; so does
    /// (n, 0, 5); (n, 1, 1) is what it was; (0, 0, 0) stays empty; x is
    /// still cut to 65,535 where y and z are 1; a record that asks for
    /// more than 65,535 beside a 0 in y or z ((70000, 0, 0), (2^22, 0, 0))
    /// runs nothing, as without the rule, and never 65,535 groups; a
    /// record ahead of its draw past 65,535 or, strict, past 2^22 is still
    /// left empty at no cost, a record of 0 groups in x is still counted
    /// and, with the launch guard's bit, written wholly empty. Strict on
    /// and off, the guard's bit set or not: with the guard no record
    /// leaves with a 0 beside a count that is not 0, as before.
    #[test]
    fn mesh_records_count_by_x_alone() {
        use victory_shader::emit::ours::{CLAMP_MESH_X_AT, CLAMP_ZERO_AT};
        let at = CLAMP_MESH_X_AT;
        let x = |kind, asked, flags| record_as(kind, asked, flags, 0, true);
        for strict in [0, CLAMP_STRICT] {
            for whole in [0, CLAMP_WHOLE] {
                for pool in [0, CLAMP_POOL] {
                    let f = strict | whole | pool;
                    let said = format!("flags {f:#x}");
                    assert_eq!(x(10, [0, 0, 0], f), ([0; 3], 0, 0), "{said}");
                    assert_eq!(x(10, [40, 0, 0], f), ([40, 1, 1], 40 * 128, at), "{said}");
                    assert_eq!(x(10, [40, 1, 1], f), ([40, 1, 1], 40 * 128, 0), "{said}");
                    assert_eq!(x(10, [40, 0, 5], f), ([40, 1, 1], 40 * 128, at), "{said}");
                    assert_eq!(x(10, [40, 5, 0], f), ([40, 1, 1], 40 * 128, at), "{said}");
                    assert_eq!(x(10, [40, 1, 0], f), ([40, 1, 1], 40 * 128, at), "{said}");
                    assert_eq!(x(10, [40, 2, 1], f), ([40, 1, 1], 40 * 128, 9), "{said}");
                    assert_eq!(x(10, [70000, 1, 1], f), ([65535, 1, 1], 65535 * 128, 9), "{said}");
                    assert_eq!(x(10, [65535, 0, 0], f), ([65535, 1, 1], 65535 * 128, at), "{said}");
                    // Past 65,535 beside a 0 in y or z: nothing runs, at no
                    // cost, counted as the zero dimension it is (and never
                    // the 65,535 groups its x is cut to).
                    let w = |kept: [u32; 3]| if whole != 0 { [0; 3] } else { kept };
                    let past = CLAMP_ZERO_AT + 3;
                    assert_eq!(x(10, [70000, 0, 0], f), (w([65535, 0, 0]), 0, past), "{said}");
                    assert_eq!(x(10, [65536, 0, 3], f), (w([65535, 0, 1]), 0, past), "{said}");
                    assert_eq!(x(10, [65536, 1, 0], f), (w([65535, 1, 0]), 0, past), "{said}");
                    assert_eq!(x(10, [1 << 22, 0, 0], f), (w([65535, 0, 0]), 0, past), "{said}");
                    // Past 2^22: strict leaves it empty as unfilled.
                    let far = if strict != 0 { ([0; 3], 0, 8) } else { (w([65535, 0, 0]), 0, past) };
                    assert_eq!(x(10, [(1 << 22) + 1, 0, 0], f), far, "{said}");
                    assert_eq!(x(10, [u32::MAX, 0, 0], f), far, "{said}");
                    // Ahead of its draw: past 65,535 an unfilled slot, as before.
                    assert_eq!(x(10, [70000, 0, 0], f | 2), ([0; 3], 0, 8), "{said}");
                    assert_eq!(x(10, [u32::MAX; 3], f | 2), ([0; 3], 0, 8), "{said}");
                    assert_eq!(x(10, [40, 0, 0], f | 2), ([40, 1, 1], 40 * 128, at), "{said}");
                    // 0 groups in x: as before.
                    assert_eq!(x(10, [0, 1, 1], f), (w([0, 1, 1]), 0, CLAMP_ZERO_AT + 2), "{said}");
                    assert_eq!(x(10, [0, 5, 0], f), (w([0, 1, 0]), 0, CLAMP_ZERO_AT + 2), "{said}");
                    // What each was without the rule: the same but where x
                    // is from 1 to 65,535 beside a 0 in y or z.
                    for asked in [
                        [0, 0, 0],
                        [40, 1, 1],
                        [40, 2, 1],
                        [70000, 1, 1],
                        [0, 1, 1],
                        [0, 5, 0],
                        [u32::MAX; 3],
                        [70000, 0, 0],
                        [65536, 0, 3],
                        [65536, 1, 0],
                        [1 << 22, 0, 0],
                        [(1 << 22) + 1, 0, 0],
                        [u32::MAX, 0, 0],
                    ] {
                        for ahead in [0, 2] {
                            assert_eq!(x(10, asked, f | ahead), record(10, asked, f | ahead, 0), "{said} {asked:?}");
                        }
                    }
                    for (asked, kept) in [([40, 0, 0], [40, 0, 0]), ([40, 0, 5], [40, 0, 1]), ([70000, 0, 0], [65535, 0, 0])] {
                        assert_eq!(record(10, asked, f, 0), (w(kept), 0, CLAMP_ZERO_AT + 3), "{said} {asked:?}");
                    }
                    // Never a 0 beside a count that is not 0 with the guard;
                    // and nothing runs that asked for more than 65,535
                    // beside a 0.
                    for asked in [[40, 0, 0], [40, 0, 5], [0, 5, 0], [70000, 0, 0], [0, 0, 9], [3, 1, 0], [65536, 0, 0], [1 << 22, 5, 0]] {
                        for ahead in [0, 2] {
                            let (g, cost, _) = x(10, asked, f | ahead);
                            assert!(whole == 0 || g == [0; 3] || g.iter().all(|&n| n != 0), "{said} {asked:?}");
                            assert!(asked[0] <= 65535 || (cost == 0 && g[0] * g[1] * g[2] == 0), "{said} {asked:?}");
                            assert!(g[0] == 0 || g[1..] == [1, 1] || (asked[0] > 65535 && whole == 0), "{said} {asked:?}");
                        }
                    }
                }
            }
        }
        // In a list, strict with the launcher's budget (2^28): the terrain's
        // records run and charge their groups, and the word counts them;
        // the record past 65,535 beside a 0 runs nothing and charges
        // nothing, in the zero dimension's word as without the rule.
        let list = [[40, 0, 0], [12, 1, 1], [70000, 0, 0], [0, 0, 0], [9, 0, 5]];
        let flags = CLAMP_STRICT | CLAMP_WHOLE | (28 << 8);
        let mut words = [0; CLAMP_ALL_WORDS];
        let out = pass_as(&mut words, 10, &list, flags, true);
        assert_eq!(out, [[40, 1, 1], [12, 1, 1], [0; 3], [0; 3], [9, 1, 1]]);
        assert_eq!(words[0], (40 + 12 + 9) * 128);
        assert_eq!((words[at], words[CLAMP_ZERO_AT + 3], words[9]), (2, 1, 0));
        let mut words = [0; CLAMP_ALL_WORDS];
        let out = pass(&mut words, 10, &list, flags);
        assert_eq!(out, [[0; 3], [12, 1, 1], [0; 3], [0; 3], [0; 3]]);
        assert_eq!((words[0], words[at], words[CLAMP_ZERO_AT + 3]), (12 * 128, 0, 3));
        // The budget still holds: records of 65,535 groups (2^23 less 128
        // each) past a budget of 2^27 run empty and are counted so.
        let many = vec![[65535, 0, 0]; 20];
        let mut words = [0; CLAMP_ALL_WORDS];
        let out = pass_as(&mut words, 10, &many, CLAMP_WHOLE, true);
        assert_eq!(out.iter().filter(|g| **g == [65535, 1, 1]).count(), 16);
        assert_eq!(out.iter().filter(|g| **g == [0; 3]).count(), 4);
        assert_eq!((words[0], words[CLAMP_WORDS - 1], words[at]), (1 << 27, 4, 20));
    }

    /// `VICTORY_MESH_X=1` leaves draw and dispatch records as they were:
    /// every record, flag and place in a window clamps to the same words,
    /// charge and note with the rule and without it, a dispatch with a
    /// zero dimension among them (the launch guard still writes it wholly
    /// empty: the rule is the mesh records' alone).
    #[test]
    fn x_alone_leaves_draw_and_dispatch_records_as_they_were() {
        const WORDS: [u32; 12] = [0, 1, 2, 5, 600, 65535, 65536, 70000, 1 << 22, (1 << 22) + 1, 1 << 26, u32::MAX];
        let mut compared = 0;
        for kind in [0, 1, 2] {
            for flags in 0..128u32 {
                // Every bit the host sets but the fold's (32).
                if flags & CLAMP_FOLD != 0 {
                    continue;
                }
                for power in [0, 28 << 8] {
                    for id in [0, 1, 63] {
                        for a in WORDS {
                            for b in WORDS {
                                for c in [0, 1, 5, u32::MAX] {
                                    let (asked, f) = ([a, b, c], flags | power);
                                    assert_eq!(record_as(kind, asked, f, id, true), record(kind, asked, f, id), "kind {kind} {asked:?} flags {f:#x}");
                                    compared += 1;
                                }
                            }
                        }
                    }
                }
            }
        }
        assert!(compared > 100_000);
        for whole in [0, CLAMP_WHOLE] {
            let w = |kept: [u32; 3]| if whole != 0 { [0; 3] } else { kept };
            assert_eq!(record_as(2, [5, 0, 0], whole, 0, true), (w([5, 0, 0]), 0, 28));
            assert_eq!(record_as(2, [5, 0, 3], whole, 0, true), (w([5, 0, 3]), 0, 28));
            assert_eq!(record_as(2, [5, 1, 1], whole, 0, true), ([5, 1, 1], 5 * 64, 0));
        }
        // A list of dispatches: the same slots and the same budget words.
        let list = [[5, 0, 0], [7, 2, 1], [70000, 1, 1], [0, 4, 1], [64, 64, 64]];
        let (mut with, mut without) = ([0; CLAMP_ALL_WORDS], [0; CLAMP_ALL_WORDS]);
        assert_eq!(pass_as(&mut with, 2, &list, CLAMP_WHOLE, true), pass(&mut without, 2, &list, CLAMP_WHOLE));
        assert_eq!(with, without);
        assert_eq!(with[victory_shader::emit::ours::CLAMP_MESH_X_AT], 0);
    }

    /// The switch's clamps are programs of their own: [`SOURCE`], which
    /// the launcher compiles ahead of time (`VICTORY_CLAMP_DXBC`), has
    /// nothing of the rule, so that clamp is the one it was;
    /// [`source_mesh_x`] is [`SOURCE`] with [`MESH_X_RULE`] after the line
    /// that bounds a mesh record's counts and before the zero dimension's
    /// rule, noting in the word the emitted clamps note in, which no other
    /// rule of the source writes and the launch guard's test does not take
    /// for a zero dimension's.
    #[test]
    fn the_x_alone_source_is_the_source_with_the_rule() {
        use victory_shader::emit::ours::{CLAMP_MESH_X_AT, CLAMP_MESH_X_NOTE, CLAMP_TALLY_AT, CLAMP_WAVE_AT, CLAMP_WAVE_WORDS, CLAMP_ZERO_AT};
        assert_eq!(SOURCE.matches(MESH_BOUNDED).count(), 1);
        assert!(!SOURCE.contains("By x alone") && !SOURCE.contains("g = uint3(g.x, 1u, 1u);"));
        assert!(!SOURCE.contains(&format!("budget[{CLAMP_MESH_X_AT}]")) && !SOURCE.contains(&format!("note = {CLAMP_MESH_X_AT};")));
        let with = source_mesh_x().expect("the source has the line the rule follows");
        assert_eq!(with.len(), SOURCE.len() + MESH_X_RULE.len());
        assert_eq!(with.replacen(MESH_X_RULE, "", 1), SOURCE);
        assert!(with.contains(&[MESH_BOUNDED, MESH_X_RULE, "        if (g.x == 0u && (g.y | g.z) != 0u) {\n            note = 29;"].concat()));
        assert!(MESH_X_RULE.contains(&format!("note = {CLAMP_MESH_X_AT};")));
        // By the x the record asks for, not the one cut to 65,535: the
        // source reads it nowhere else after the bound.
        assert!(MESH_X_RULE.contains("if (g.x != 0u && src_args[src_at] <= 65535u) {") && MESH_X_RULE.contains("if (g.y == 0u || g.z == 0u) {"));
        assert!(SOURCE.contains("uint3 g = uint3(src_args[src_at], src_args[src_at + 1], src_args[src_at + 2]);"));
        assert!(MESH_X_RULE.contains("g = uint3(g.x, 1u, 1u);"));
        // What the system's compiler and the launcher's take.
        assert!(with.ends_with("}\n") && !MESH_X_RULE.contains("Load(") && !MESH_X_RULE.contains(".Store"));
        // The word: its own, below the zero dimension's (`note >= 29u`).
        assert_eq!(CLAMP_MESH_X_AT, CLAMP_WAVE_AT + CLAMP_WAVE_WORDS);
        assert!(CLAMP_MESH_X_AT < CLAMP_TALLY_AT && CLAMP_MESH_X_AT < CLAMP_ZERO_AT && !(3..CLAMP_WORDS).contains(&CLAMP_MESH_X_AT));
        assert!(CLAMP_MESH_X_NOTE.contains("x by 1 by 1"));
        // The emitted ones are others than today's, which are what they were.
        #[cfg(not(windows))]
        {
            use victory_shader::emit::ours::{clamp_cs, clamp_fold_cs, clamp_fold_wave_cs, clamp_mesh_x_cs};
            assert_eq!(emitted(), clamp_cs());
            assert_ne!(clamp_mesh_x_cs(false, false), clamp_cs());
            assert_ne!(clamp_mesh_x_cs(true, false), clamp_fold_cs());
            assert_ne!(clamp_mesh_x_cs(true, true), clamp_fold_wave_cs());
            assert!(clamp_mesh_x_cs(false, false).starts_with(b"DXBC"));
        }
    }

    /// `VICTORY_DISPATCH_SPLIT=1` on a host that runs such rows: a
    /// dispatch record of one row of 65,536 to 2^20 groups is written as
    /// asked and charged 64 a group (67,440, the title's tile list at
    /// 2560x1440, loses its last 1,905 groups without the rule). Past
    /// 2^20 the row is cut to 65,535 as before and strict, past 2^22,
    /// left empty as before; a record with another count than 1 in y or
    /// z, or a zero count, is clamped as before; so is every draw and
    /// mesh record. Strict on and off, ahead or not, the launch guard's
    /// bit set or not, with the mesh records' rule and without.
    #[test]
    fn one_row_dispatches_run_whole() {
        use victory_shader::emit::ours::{CLAMP_ALL_WORDS, CLAMP_WIDE_AT, CLAMP_WIDE_MOST};
        const MOST: u32 = CLAMP_WIDE_MOST;
        let at = CLAMP_WIDE_AT;
        for mesh_x in [false, true] {
            let x = |kind, asked, flags| record_with(kind, asked, flags, 0, mesh_x, true);
            let was = |kind, asked, flags| record_as(kind, asked, flags, 0, mesh_x);
            for strict in [0, CLAMP_STRICT] {
                for whole in [0, CLAMP_WHOLE] {
                    for ahead in [0, 2, 2 | CLAMP_POOL] {
                        let f = strict | whole | ahead;
                        let said = format!("mesh_x {mesh_x} flags {f:#x}");
                        for n in [65536, 67440, 86544, 115_200, MOST] {
                            assert_eq!(x(2, [n, 1, 1], f), ([n, 1, 1], n * 64, at), "{said}");
                            assert_eq!(was(2, [n, 1, 1], f), ([65535, 1, 1], 65535 * 64, 6), "{said}");
                        }
                        // Past what a dispatch runs in all: as before.
                        assert_eq!(x(2, [MOST + 1, 1, 1], f), ([65535, 1, 1], 65535 * 64, 6), "{said}");
                        assert_eq!(x(2, [1 << 22, 1, 1], f), ([65535, 1, 1], 65535 * 64, 6), "{said}");
                        let far = if strict != 0 { ([0; 3], 0, 6) } else { ([65535, 1, 1], 65535 * 64, 6) };
                        assert_eq!(x(2, [(1 << 22) + 1, 1, 1], f), far, "{said}");
                        assert_eq!(x(2, [u32::MAX, 1, 1], f), far, "{said}");
                        // Not one row: as before.
                        assert_eq!(x(2, [70000, 2, 1], f), ([65535, 2, 1], 65535 * 2 * 64, 6), "{said}");
                        assert_eq!(x(2, [70000, 1, 2], f), ([65535, 1, 2], 65535 * 2 * 64, 6), "{said}");
                        assert_eq!(x(2, [70000, 16, 1], f), ([65535, 16, 1], 65535 * 16 * 64, 6), "{said}");
                        assert_eq!(x(2, [70000, 17, 1], f), ([0; 3], 0, 7), "{said}");
                        assert_eq!(x(2, [1, 70000, 1], f), ([1, 65535, 1], 65535 * 64, 6), "{said}");
                        let w = |kept: [u32; 3]| if whole != 0 { [0; 3] } else { kept };
                        assert_eq!(x(2, [70000, 0, 1], f), (w([65535, 0, 1]), 0, 28), "{said}");
                        assert_eq!(x(2, [70000, 1, 0], f), (w([65535, 1, 0]), 0, 28), "{said}");
                        assert_eq!(x(2, [0, 1, 1], f), (w([0, 1, 1]), 0, 27), "{said}");
                        // Up to 65,535 nothing was cut, and nothing changes.
                        assert_eq!(x(2, [65535, 1, 1], f), ([65535, 1, 1], 65535 * 64, 0), "{said}");
                        assert_eq!(x(2, [0, 0, 0], f), ([0; 3], 0, 0), "{said}");
                    }
                }
            }
            // Every record that is not such a row, of every kind, flag and
            // place in a window: the same words, charge and note as the
            // clamp without the rule; every such row: as asked, whatever
            // the flags.
            const WORDS: [u32; 14] =
                [0, 1, 2, 5, 600, 65535, 65536, 67440, 1 << 20, (1 << 20) + 1, 1 << 22, (1 << 22) + 1, 1 << 26, u32::MAX];
            let (mut same, mut rows) = (0, 0);
            for kind in [0, 1, 2, 10] {
                for flags in 0..128u32 {
                    // Every bit the host sets but the fold's (32).
                    if flags & CLAMP_FOLD != 0 {
                        continue;
                    }
                    for power in [0, 28 << 8] {
                        for id in [0, 63] {
                            for a in WORDS {
                                for b in WORDS {
                                    for c in [0, 1, 5, u32::MAX] {
                                        let (asked, f) = ([a, b, c], flags | power);
                                        let got = record_with(kind, asked, f, id, mesh_x, true);
                                        if kind == 2 && b == 1 && c == 1 && a > 65535 && a <= MOST {
                                            assert_eq!(got, ([a, 1, 1], a * 64, at), "{asked:?} flags {f:#x}");
                                            rows += 1;
                                        } else {
                                            assert_eq!(got, record_as(kind, asked, f, id, mesh_x), "kind {kind} {asked:?} flags {f:#x}");
                                            same += 1;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            assert!(same > 100_000 && rows > 500, "{same} {rows}");
            // In a list, strict with the launcher's budget (2^28): the tile
            // lists run whole and charge what they run; the word counts
            // them, and nothing is counted as cut.
            let list = [[67440, 1, 1], [47760, 1, 1], [86544, 1, 1], [0, 0, 0], [9, 2, 1]];
            let flags = CLAMP_STRICT | CLAMP_WHOLE | (28 << 8);
            let mut words = [0; CLAMP_ALL_WORDS + 1];
            let out = pass_with(&mut words, 2, &list, flags, mesh_x, true);
            assert_eq!(out, [[67440, 1, 1], [47760, 1, 1], [86544, 1, 1], [0; 3], [9, 2, 1]]);
            assert_eq!(words[0], (67440 + 47760 + 86544 + 18) * 64);
            assert_eq!((words[at], words[6], words[CLAMP_WORDS - 1]), (2, 0, 0));
            let mut words = [0; CLAMP_ALL_WORDS + 1];
            let out = pass_with(&mut words, 2, &list, flags, mesh_x, false);
            assert_eq!(out, [[65535, 1, 1], [47760, 1, 1], [65535, 1, 1], [0; 3], [9, 2, 1]]);
            assert_eq!((words[0], words[at], words[6]), ((65535 + 47760 + 65535 + 18) * 64, 0, 2));
            // The budget still holds: rows of 2^20 groups charge 2^26
            // each, so a budget of 2^27 runs two and leaves the rest
            // empty, counted so.
            let mut words = [0; CLAMP_ALL_WORDS + 1];
            let out = pass_with(&mut words, 2, &[[MOST, 1, 1]; 20], CLAMP_WHOLE, mesh_x, true);
            assert_eq!(out.iter().filter(|g| **g == [MOST, 1, 1]).count(), 2);
            assert_eq!(out.iter().filter(|g| **g == [0; 3]).count(), 18);
            assert_eq!((words[0], words[CLAMP_WORDS - 1], words[at]), (1 << 27, 18, 20));
            // No more work than a dispatch could always ask for: a row's
            // charge is at most that of 65,535 by 16 groups, plus one row
            // of 16 groups.
            const { assert!(MOST * 64 <= 1 << 26 && MOST - 65535 * 16 == 16) };
        }
    }

    /// The switch does nothing where the host does not name rows of 2^20
    /// groups: with it unset no host's answer turns the rule on, and with
    /// it set only an answer of 2^20 or more does (0: the host names
    /// none; 65,535: D3D12's own bound, and an older Vulkan driver's).
    /// The host then zeroes and reads back one word more of the budget
    /// buffer, the rows', and no more than the buffer has.
    #[test]
    fn rows_run_whole_only_where_the_host_names_them() {
        use victory_shader::emit::ours::{CLAMP_ALL_WORDS, CLAMP_WIDE_AT, CLAMP_WIDE_MOST};
        for named in [0, 1, 65535, 65536, 262_144, CLAMP_WIDE_MOST - 1, CLAMP_WIDE_MOST, 0x7FFF_FFFF, u32::MAX] {
            assert!(!rows_whole(false, named), "{named}");
            assert_eq!(rows_whole(true, named), named >= 1 << 20, "{named}");
        }
        assert_eq!((CLAMP_WIDE_AT, CLAMP_WIDE_MOST), (CLAMP_ALL_WORDS, 1 << 20));
        const { assert!((CLAMP_WIDE_AT + 1) * 4 <= 256) };
        assert_eq!(OPTIONS22, D3D12_FEATURE(65));
        // Either name of the switch, set to 1.
        assert!(!rows_asked(None, None) && !rows_asked(Some("0"), Some("")) && !rows_asked(Some("yes"), None));
        assert!(rows_asked(Some("1"), None) && rows_asked(None, Some("1")) && rows_asked(Some("0"), Some("1")));
        // No host has named a row in the tests' process: off whatever the
        // variable holds, and the words are those every clamp writes.
        if ROW_MOST.get().is_none() {
            assert!(!dispatch_whole());
            assert_eq!(budget_words(), CLAMP_ALL_WORDS);
        } else {
            assert_eq!(dispatch_whole(), rows_whole(dispatch_split(), *ROW_MOST.get().unwrap()));
        }
    }

    /// The switch's clamps are programs of their own: [`SOURCE`], which
    /// the launcher compiles ahead of time (`VICTORY_CLAMP_DXBC`), has
    /// nothing of the rule, so that clamp is the one it was;
    /// [`source_wide`] is its source with [`WIDE_RULE`] after the lines
    /// that note a dispatch cut to 65,535 a dimension and before the
    /// bound of the groups in all, counting in the word the emitted
    /// clamps note in and leaving `note` 0, so the launch guard's test
    /// (`note >= 27u`) does not take the row for a zero dimension's.
    #[test]
    fn the_wide_source_is_the_source_with_the_rule() {
        use victory_shader::emit::ours::{CLAMP_WIDE_AT, CLAMP_WIDE_MOST, CLAMP_ZERO_AT};
        assert_eq!(SOURCE.matches(DISPATCH_BOUNDED).count(), 1);
        assert!(!SOURCE.contains("One row past") && !SOURCE.contains("g = uint3(asked.x, 1u, 1u);"));
        assert!(!SOURCE.contains(&format!("budget[{CLAMP_WIDE_AT}]")));
        assert!(source_rules(false, false).is_none());
        assert_eq!(source_rules(true, false), source_mesh_x());
        let with = source_rules(false, true).expect("the source has the lines the rule follows");
        assert_eq!(with.len(), SOURCE.len() + WIDE_RULE.len());
        assert_eq!(with.replacen(WIDE_RULE, "", 1), SOURCE);
        assert!(with.contains(&[DISPATCH_BOUNDED, WIDE_RULE, "        // x * y fits 32 bits; the whole count may not.\n"].concat()));
        // With the mesh records' rule too: both, each where it goes.
        let both = source_rules(true, true).expect("both rules");
        assert_eq!(both.len(), SOURCE.len() + WIDE_RULE.len() + MESH_X_RULE.len());
        assert_eq!(both.replacen(WIDE_RULE, "", 1), source_mesh_x().unwrap());
        assert_eq!(both.replacen(MESH_X_RULE, "", 1), with);
        // The rule: one row, past 65,535, to the clamp's GROUPS.
        assert!(WIDE_RULE.contains("if (asked.y == 1u && asked.z == 1u && asked.x > 65535u && asked.x <= GROUPS) {"));
        assert!(SOURCE.contains("static const uint GROUPS = 1u << 20;") && CLAMP_WIDE_MOST == 1 << 20);
        assert!(WIDE_RULE.contains("g = uint3(asked.x, 1u, 1u);") && WIDE_RULE.contains("note = 0;"));
        assert!(WIDE_RULE.contains(&format!("InterlockedAdd(budget[{CLAMP_WIDE_AT}], 1u, ran);")));
        assert!(CLAMP_WIDE_AT >= CLAMP_ZERO_AT && !WIDE_RULE.contains(&format!("note = {CLAMP_WIDE_AT};")));
        // What the system's compiler and the launcher's take.
        assert!(with.ends_with("}\n") && !WIDE_RULE.contains("Load(") && !WIDE_RULE.contains(".Store"));
        // The emitted ones are others than today's, which are what they were.
        #[cfg(not(windows))]
        {
            use victory_shader::emit::ours::{clamp_cs, clamp_fold_cs, clamp_fold_wave_cs, clamp_mesh_x_cs, clamp_wide_cs};
            assert_eq!(emitted(), clamp_cs());
            assert_ne!(clamp_wide_cs(false, false, false), clamp_cs());
            assert_ne!(clamp_wide_cs(true, false, false), clamp_fold_cs());
            assert_ne!(clamp_wide_cs(true, true, false), clamp_fold_wave_cs());
            assert_ne!(clamp_wide_cs(false, false, true), clamp_mesh_x_cs(false, false));
            assert!(clamp_wide_cs(false, false, false).starts_with(b"DXBC"));
        }
    }

    /// [`SOURCE`] has the rules [`record`] models, each with the word the
    /// notes name, and the bit the host sets.
    #[test]
    fn the_source_notes_what_the_model_notes() {
        assert_eq!((CLAMP_NOTES.len(), CLAMP_WORDS), (8, 11));
        assert_eq!(pool_bit(false), CLAMP_POOL);
        assert_eq!(pool_bit(true), 0);
        for note in 3..CLAMP_WORDS - 1 {
            assert!(SOURCE.contains(&format!("note = {note};")), "note {note}");
        }
        assert!(SOURCE.contains("(terms & 4u) != 0 && id.x != 0) || strict) && asked.y > most"));
        assert!(SOURCE.contains(&format!("bool strict = (terms & {CLAMP_STRICT}u) != 0;")));
        assert!(SOURCE.contains(&format!("bool whole = (terms & {CLAMP_WHOLE}u) != 0;")));
        assert!(SOURCE.contains("uint power = (terms >> 8) & 31u;"));
        assert!(SOURCE.contains("uint BUDGET = 1u << (power == 0u ? 27u : power);"));
        // The tally's words, as the emitted clamp has them.
        use victory_shader::emit::ours::{CLAMP_ALL_WORDS, CLAMP_TALLY, CLAMP_TALLY_AT};
        assert!(SOURCE.contains(&format!("if (cost > 0 && !over && (terms & {CLAMP_TALLY}u) != 0) {{")));
        for (word, n) in [("16 + slot", 0), ("19 + slot", 3), ("22 + slot", 6), ("25", 9), ("26", 10)] {
            assert!(SOURCE.contains(&format!("budget[{word}]")), "{word}");
            let first: usize = word.split(' ').next().unwrap().parse().unwrap();
            assert_eq!(first, CLAMP_TALLY_AT + n);
        }
        assert!(CLAMP_ALL_WORDS * 4 <= 256 && CLAMP_ALL_WORDS == 31);
        // The words of the records with a zero dimension, as the emitted
        // clamp has them: dispatches from 27, mesh dispatches from 29.
        use victory_shader::emit::ours::CLAMP_ZERO_AT;
        assert_eq!(CLAMP_ZERO_AT, 27);
        for note in CLAMP_ZERO_AT..CLAMP_ALL_WORDS {
            assert!(SOURCE.contains(&format!("note = {note};")), "note {note}");
        }
        assert!(SOURCE.contains("if (whole && note >= 27u) {") && SOURCE.contains("if (whole && note >= 29u) {"));
        assert!(SOURCE.contains("if ((ahead && g.x > 65535u) || (strict && g.x > (1u << 22))) {"));
        assert!(SOURCE.contains("if (strict && max(asked.x, max(asked.y, asked.z)) > (1u << 22)) {"));
        assert!(SOURCE.contains("uint most = (1u << 26) / max(min(asked.x, 1u << 24), 1u);"));
        assert!(SOURCE.contains("InterlockedAdd(budget[note], 1u, was);"));
        assert!(SOURCE.contains(&format!("InterlockedAdd(budget[{}], 1u, was);", CLAMP_WORDS - 1)));
    }

    use victory_shader::emit::ours::{CLAMP_ALL_WORDS, CLAMP_FOLD, CLAMP_FOLD_DWORDS, CLAMP_FOLD_LANE_SHIFT, CLAMP_TALLY};

    /// The fold's table is laid out as the emitted fold clamp reads it
    /// (`victory_shader::emit::ours::clamp_fold_cs`), its bit clear of the
    /// others the host sets; [`SOURCE`], which the launcher compiles for
    /// every clamp but the folded ones, has no fold, so its DXBC is the
    /// one it was.
    #[test]
    fn the_fold_is_a_clamp_of_its_own() {
        assert_eq!((CLAMP_FOLD, CLAMP_FOLD_DWORDS, CLAMP_FOLD_LANE_SHIFT), (32, 4, 8));
        let others = 1 | 2 | CLAMP_POOL | CLAMP_STRICT | CLAMP_TALLY | (31 << 8);
        assert_eq!(CLAMP_FOLD & others, 0);
        assert!(!SOURCE.contains("32u") && !SOURCE.contains("lane") && SOURCE.contains("uint terms;"));
        // A record's fourth word: its words below the shift, its place above.
        let runs = [RunShape { copy: 1, offset: 0, kind: 0, step: 20, records: 300, at: 0 }];
        let table = fold_table(&runs, &fold_groups(&runs));
        assert_eq!(table[299][3] & ((1 << CLAMP_FOLD_LANE_SHIFT) - 1), 5);
        assert_eq!(table[299][3] >> CLAMP_FOLD_LANE_SHIFT, 299);
    }

    /// Memory for the clamp's model: the words of a host copy by copy and
    /// word, a mix of what the title leaves there (small counts, zeros,
    /// slots of all ones, words past each bound) by a hash of where.
    fn memory(copy: u64, word: u64) -> u32 {
        const KEPT: [u32; 20] = [
            0, 1, 2, 3, 7, 36, 64, 600, 4091, 65535, 65536, 67440, 0xd39f, 0x3b0168, 1 << 20, 1 << 22, (1 << 22) + 1,
            1 << 24, (1 << 24) + 1, u32::MAX,
        ];
        let mut h = (copy.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ word).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        h ^= h >> 31;
        h = h.wrapping_mul(0x94D0_49BB_1331_11EB);
        h ^= h >> 29;
        match h % 8 {
            0..=3 => KEPT[(h >> 8) as usize % KEPT.len()],
            4..=6 => ((h >> 8) % 5000) as u32,
            _ => (h >> 32) as u32,
        }
    }

    /// A list's slot buffers and budget words as the clamp leaves them.
    #[derive(Debug, PartialEq)]
    struct Card {
        chunks: Vec<Vec<u32>>,
        budget: [u32; CLAMP_ALL_WORDS],
    }

    impl Card {
        fn new(spent: u32) -> Card {
            let words = (AHEAD_BYTES / 4) as usize;
            let chunks = (0..16u32).map(|c| (0..words as u32).map(|w| 0xA5A5_0000 ^ (c << 20) ^ w).collect()).collect();
            let mut budget = [0; CLAMP_ALL_WORDS];
            budget[0] = spent;
            Card { chunks, budget }
        }
    }

    /// What one thread of the clamp read and bounded, before it charges:
    /// the record's kind, words, first source and slot words, the words it
    /// writes if it runs, its cost, its note word, and its mesh groups asked
    /// (0 when left empty).
    struct Read {
        kind: u32,
        words: u32,
        src_at: u32,
        dst_at: u32,
        out: [u32; 3],
        cost: u32,
        note: usize,
        mesh: Option<u32>,
    }

    /// The reading part of [`lane`]: none for a thread past the records.
    fn lane_read(src: &dyn Fn(u32) -> u32, count: &dyn Fn(u32) -> u32, c: [u32; 6], id: u32) -> Option<Read> {
        let [kind, stride, records, args_offset, flags, count_offset] = c;
        let mut runs = records;
        if flags & 1 != 0 {
            runs = runs.min(count(count_offset / 4));
        }
        if id >= runs {
            return None;
        }
        let (mut kind_of, mut words) = (kind, stride / 4);
        let (mut src_at, mut dst_at, mut place) = (args_offset / 4 + id * words, id * words, id);
        if flags & CLAMP_FOLD != 0 {
            let entry = count_offset / 4 + id * CLAMP_FOLD_DWORDS;
            src_at = count(entry);
            dst_at = count(entry + 1);
            kind_of = count(entry + 2);
            words = count(entry + 3) & ((1 << CLAMP_FOLD_LANE_SHIFT) - 1);
            place = count(entry + 3) >> CLAMP_FOLD_LANE_SHIFT;
        }
        let asked = [src(src_at), src(src_at + 1), src(src_at + 2)];
        let (out, cost, note) = record(kind_of, asked, flags, place);
        let mesh = (kind_of > 2).then_some(if note == 8 { 0 } else { asked[0] });
        Some(Read { kind: kind_of, words, src_at, dst_at, out, cost, note, mesh })
    }

    /// The budget of the clamp's flags.
    fn budget_of(flags: u32) -> u32 {
        let power = (flags >> 8) & 31;
        1 << if power == 0 { 27 } else { power }
    }

    /// The part of [`lane`] after the charge: the notes, the tally if the
    /// record charged, its words in its slots (empty if `over`).
    fn lane_write(card: &mut Card, src: &dyn Fn(u32) -> u32, (chunk, dst_from): (usize, u32), flags: u32, r: &Read, over: bool) {
        let b = &mut card.budget;
        if let Some(x) = r.mesh {
            b[1] = b[1].max(x);
            b[2] = b[2].wrapping_add(x.min(1 << 24));
        }
        if r.note != 0 {
            b[r.note] += 1;
        }
        if over {
            b[CLAMP_WORDS - 1] += 1;
        }
        let slot = if r.kind <= 1 { 0 } else if r.kind == 2 { 1 } else { 2 };
        if r.cost > 0 && !over && flags & CLAMP_TALLY != 0 {
            b[16 + slot] += 1;
            b[19 + slot] = b[19 + slot].max(r.cost);
            b[22 + slot] = b[22 + slot].wrapping_add(r.cost);
            if r.kind <= 1 {
                b[25] = b[25].max(r.out[0]);
                b[26] = b[26].max(r.out[1]);
            }
        }
        let first = if r.kind <= 1 { 2 } else { 3 };
        let dst = &mut card.chunks[chunk];
        for (n, &w) in r.out[..first as usize].iter().enumerate() {
            dst[(dst_from + r.dst_at) as usize + n] = if over { 0 } else { w };
        }
        for k in first..r.words {
            dst[(dst_from + r.dst_at + k) as usize] = src(r.src_at + k);
        }
    }

    /// One thread of the clamp (`victory_shader::emit::ours::clamp_fold_cs`;
    /// without [`CLAMP_FOLD`], [`SOURCE`] and `clamp_cs`) over memory, on [`record`]'s arithmetic: `src` and `count` read the
    /// words of the two source views, `dst` the slot buffer `chunk` from
    /// word `dst_from`; the budget's words in all, the tally's too.
    fn lane(card: &mut Card, src: &dyn Fn(u32) -> u32, count: &dyn Fn(u32) -> u32, to: (usize, u32), c: [u32; 6], id: u32) {
        let Some(r) = lane_read(src, count, c, id) else { return };
        let most = budget_of(c[4]);
        let mut over = false;
        if r.cost > 0 {
            let b = &mut card.budget;
            let before = b[0];
            if before < most {
                b[0] = if most - before <= r.cost { most } else { before + r.cost };
            }
            over = before >= most || most - before < r.cost;
        }
        lane_write(card, src, to, c[4], &r, over);
    }

    /// One wave of the clamp that charges once a wave
    /// (`victory_shader::emit::ours::clamp_fold_wave_cs`), threads `ids`
    /// (those past the records do not run, as inactive lanes): the wave's
    /// sum charged once, saturating at the budget as one record's charge
    /// did; a lane's record fits if its sum up to it (lane order) is at
    /// most what the budget had left. Returns whether the wave charged
    /// (one read and compare-and-swap loop).
    fn wave_of(card: &mut Card, src: &dyn Fn(u32) -> u32, count: &dyn Fn(u32) -> u32, to: (usize, u32), c: [u32; 6], ids: std::ops::Range<u32>) -> bool {
        use victory_shader::emit::ours::CLAMP_WAVE_LANES;
        assert!(ids.len() <= CLAMP_WAVE_LANES as usize);
        let lanes: Vec<Read> = ids.filter_map(|id| lane_read(src, count, c, id)).collect();
        let full = budget_of(c[4]);
        // At most 2^26 a record, 32 lanes: the sums fit 32 bits.
        let total = lanes.iter().try_fold(0u32, |sum, r| sum.checked_add(r.cost)).expect("a wave's sum fits 32 bits");
        let before = card.budget[0];
        if total != 0 && before < full {
            card.budget[0] = if full - before <= total { full } else { before + total };
        }
        let mut upto = 0u32;
        for r in &lanes {
            upto += r.cost;
            let over = r.cost != 0 && (before >= full || full - before < upto);
            lane_write(card, src, to, c[4], r, over);
        }
        total != 0
    }

    /// The prelude's clamps as they were: a dispatch a run, its threads in
    /// order ([`run_dispatch`]: the source and count views at the run's
    /// copy, rebased past 4 GiB; the slot view at the run's first slot).
    fn clamped_a_run_each(runs: &[RunShape], flags: u32, spent: u32) -> Card {
        let mut card = Card::new(spent);
        for run in runs {
            let (rebase, c) = run_dispatch(run, flags);
            let view = |w: u32| memory(run.copy, rebase / 4 + u64::from(w));
            let to = ((run.at / AHEAD_BYTES) as usize, ((run.at % AHEAD_BYTES) / 4) as u32);
            for id in 0..run.records.div_ceil(64) * 64 {
                lane(&mut card, &view, &view, to, c, id);
            }
        }
        card
    }

    /// The same runs folded ([`fold_groups`], [`fold_table`]): a dispatch
    /// a group, the source view at its copy and base, the count view at
    /// its records in the table, the slot view at its slot buffer.
    fn clamped_folded(runs: &[RunShape], flags: u32, spent: u32) -> (Card, usize) {
        let (card, groups, _) = clamped_folded_by(runs, flags, spent, None);
        (card, groups)
    }

    /// [`clamped_folded`] with the waves of 32 threads of each dispatch in
    /// the order `waves` gives for a dispatch of so many waves (the card
    /// runs them in no fixed order), each charging once ([`wave_of`]) or,
    /// with `.1` false, its threads one after the other in lane order
    /// ([`lane`]). Also how many waves charged.
    #[allow(clippy::type_complexity)]
    fn clamped_folded_by(runs: &[RunShape], flags: u32, spent: u32, waves: Option<(&dyn Fn(u32) -> Vec<u32>, bool)>) -> (Card, usize, u32) {
        let groups = fold_groups(runs);
        let table: Vec<u32> = fold_table(runs, &groups).concat();
        let mut card = Card::new(spent);
        let mut charged = 0;
        for group in &groups {
            let copy = runs[group.runs.start].copy;
            assert!(runs[group.runs.clone()].iter().all(|r| r.copy == copy && r.at / AHEAD_BYTES == group.chunk));
            let view = |w: u32| memory(copy, group.base / 4 + u64::from(w));
            let from = group.entries.start * CLAMP_FOLD_DWORDS as usize;
            let entries = |w: u32| table[from + w as usize];
            let records = (group.entries.end - group.entries.start) as u32;
            let c = [0, 0, records, 0, flags | CLAMP_FOLD, 0];
            let to = (group.chunk as usize, 0);
            let lanes = victory_shader::emit::ours::CLAMP_WAVE_LANES;
            let (order, once) = match waves {
                Some((order, once)) => (order(records.div_ceil(64) * 64 / lanes), once),
                None => ((0..records.div_ceil(64) * 64 / lanes).collect(), false),
            };
            for w in order {
                let ids = w * lanes..(w + 1) * lanes;
                if once {
                    charged += u32::from(wave_of(&mut card, &view, &entries, to, c, ids));
                } else {
                    for id in ids {
                        lane(&mut card, &view, &entries, to, c, id);
                    }
                }
            }
        }
        (card, groups.len(), charged)
    }

    /// A list's runs as `HostList::clamp_ahead` makes them from the records
    /// it is handed (copy, offset, kind, stride), in order.
    fn runs_of(records: &[(u64, u64, u32, u32)]) -> Vec<RunShape> {
        let mut runs: Vec<RunShape> = Vec::new();
        for &(copy, offset, kind, stride) in records {
            let joined = runs.last().filter(|r| r.copy == copy && r.kind == kind).and_then(|r| {
                Some((run_step((r.offset, r.step, r.records, r.at), offset, kind, stride)?, r.at, r.records))
            });
            match joined {
                Some((step, ..)) => {
                    let run = runs.last_mut().unwrap();
                    run.step = step;
                    run.records += 1;
                }
                None => {
                    let end = runs.last().map_or(0, |r| r.at + u64::from(r.records - 1) * u64::from(r.step) + AHEAD_SLOT);
                    let end = end.next_multiple_of(16);
                    let at = if end % AHEAD_BYTES + AHEAD_SLOT > AHEAD_BYTES { end.next_multiple_of(AHEAD_BYTES) } else { end };
                    if at / AHEAD_BYTES >= 16 {
                        continue;
                    }
                    runs.push(RunShape { copy, offset, kind, step: stride, records: 1, at });
                }
            }
        }
        runs
    }

    /// A small generator (xorshift), so the cases are the same each run.
    struct Dice(u64);

    impl Dice {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }

        fn below(&mut self, n: u64) -> u64 {
            self.next() % n
        }
    }

    /// The records a list hands ahead: walks of one copy at one step (the
    /// culled mesh records), jumps, other copies and kinds, some past 4 GiB
    /// of their copy.
    fn handed(dice: &mut Dice, count: usize) -> Vec<(u64, u64, u32, u32)> {
        const KINDS: [(u32, u32); 4] = [(0, 16), (1, 20), (2, 12), (10, 12)];
        let mut out = Vec::new();
        let (mut copy, mut offset, mut kind, mut stride, mut step) = (1, 0x1000, 10, 12, 32);
        for _ in 0..count {
            match dice.below(10) {
                // Another copy now and then (a list reads one to three).
                0 if dice.below(4) == 0 => copy = 1 + dice.below(3),
                1 => {
                    (kind, stride) = KINDS[dice.below(4) as usize];
                    stride += 4 * dice.below(3) as u32;
                }
                2 => offset = 4 * dice.below(1 << 16),
                3 => offset = [0xFFFF_F000, 0x1_4000_0000, 0xFFFF_FFC0][dice.below(3) as usize],
                4 => step = 4 * (dice.below(16) as u32 + 1),
                _ => {}
            }
            out.push((copy, offset, kind, stride));
            offset += u64::from(step.max(stride));
        }
        out
    }

    /// Folded, the prelude's records come out of the clamp as they did a
    /// dispatch a run: the same words in every slot buffer, the same
    /// budget, notes and tally, over cases of every kind, flag and budget
    /// left; and in fewer dispatches.
    #[test]
    fn folded_preludes_clamp_as_a_dispatch_a_run_did() {
        let mut dice = Dice(0x5EED_F01D);
        let (mut runs_in_all, mut dispatches) = (0, 0);
        for case in 0..400 {
            let count = 1 + dice.below(if case % 10 == 0 { 3000 } else { 60 }) as usize;
            let records = handed(&mut dice, count);
            let runs = runs_of(&records);
            let mut flags = 0;
            for bit in [2, CLAMP_POOL, CLAMP_STRICT, CLAMP_TALLY] {
                if dice.below(2) == 0 {
                    flags |= bit;
                }
            }
            let power = [0, 0, 28, 31][dice.below(4) as usize];
            flags |= power << 8;
            let most: u32 = 1 << if power == 0 { 27 } else { power };
            let spent = [0, 0, most / 2, most - (1 << 20), most - 5000, most][dice.below(6) as usize];
            let before = clamped_a_run_each(&runs, flags, spent);
            let (after, groups) = clamped_folded(&runs, flags, spent);
            assert_eq!(before.budget, after.budget, "case {case} flags {flags:#x} runs {runs:?}");
            assert!(before.chunks == after.chunks, "case {case}: slot words differ");
            assert!(groups <= runs.len());
            runs_in_all += runs.len();
            dispatches += groups;
        }
        assert!(dispatches * 2 < runs_in_all, "{dispatches} dispatches for {runs_in_all} runs");
    }

    /// Charged once a wave (`VICTORY_CLAMP_WAVE=1`, [`wave_of`]), a folded
    /// prelude's records come out of the clamp as lanes charging one after
    /// the other in lane order made them: the same budget, notes, tally and
    /// slot words, over cases like [`folded_preludes_clamp_as_a_dispatch_a_run_did`]'s
    /// (records of every kind with words past every bound and of all ones,
    /// budgets of 2^27, 2^28 and 2^31 spent to every degree, the last wave
    /// of a dispatch with lanes past its records or none running). A record
    /// over the budget is still left empty. With the waves of a dispatch in
    /// another order, as lanes in that order of waves.
    #[test]
    fn waves_charge_as_their_lanes_one_after_the_other() {
        let mut dice = Dice(0x0A5E_C1A3);
        let (mut emptied, mut ran, mut charged) = (0, 0, 0);
        let forward = |n: u32| (0..n).collect::<Vec<u32>>();
        let backward = |n: u32| (0..n).rev().collect::<Vec<u32>>();
        let odd_first = |n: u32| (0..n).filter(|w| w % 2 == 1).chain((0..n).filter(|w| w % 2 == 0)).collect::<Vec<u32>>();
        let orders: [&dyn Fn(u32) -> Vec<u32>; 3] = [&forward, &backward, &odd_first];
        for case in 0..400 {
            let count = 1 + dice.below(if case % 10 == 0 { 3000 } else { 90 }) as usize;
            let records = handed(&mut dice, count);
            let runs = runs_of(&records);
            let mut flags = 0;
            for bit in [2, CLAMP_POOL, CLAMP_STRICT, CLAMP_TALLY] {
                if dice.below(2) == 0 {
                    flags |= bit;
                }
            }
            let power = [0, 0, 28, 31][dice.below(4) as usize];
            flags |= power << 8;
            let most = budget_of(flags);
            let spent = [0, 0, most / 2, most - (1 << 26), most - (1 << 20), most - 5000, most - 1, most][dice.below(8) as usize];
            let (serial, _) = clamped_folded(&runs, flags, spent);
            for (n, order) in orders.into_iter().enumerate() {
                let (lanes, ..) = clamped_folded_by(&runs, flags, spent, Some((order, false)));
                let (waved, _, waves) = clamped_folded_by(&runs, flags, spent, Some((order, true)));
                assert_eq!(waved, lanes, "case {case} order {n} flags {flags:#x} spent {spent}");
                if n == 0 {
                    assert_eq!(lanes, serial);
                }
                charged += waves;
            }
            emptied += serial.budget[CLAMP_WORDS - 1];
            ran += serial.budget[16] + serial.budget[17] + serial.budget[18];
        }
        assert!(emptied > 1000 && ran > 1000 && charged > 1000, "{emptied} {ran} {charged}");
    }

    /// No record charges more than 2^26, whatever its words (all of the
    /// clamp's bounds and u32 extremes) and flags: the sum of a wave of 32
    /// fits 32 bits ([`wave_of`]).
    #[test]
    fn a_record_charges_at_most_2_to_the_26() {
        const WORDS: [u32; 16] = [
            0, 1, 2, 4, 64, 65535, 65536, 1 << 20, (1 << 20) + 1, 1 << 22, (1 << 22) + 1, 1 << 24, (1 << 24) + 1, 1 << 26, 0x8000_0000, u32::MAX,
        ];
        let mut most = 0;
        for kind in [0, 1, 2, 10] {
            for flags in [0, 2, 2 | CLAMP_POOL, CLAMP_STRICT, 2 | CLAMP_POOL | CLAMP_STRICT] {
                for (x, y, z) in WORDS.iter().flat_map(|&x| WORDS.iter().flat_map(move |&y| WORDS.iter().map(move |&z| (x, y, z)))) {
                    for place in [0, 1] {
                        let (_, cost, _) = record(kind, [x, y, z], flags, place);
                        most = most.max(cost);
                    }
                }
            }
        }
        assert_eq!(most, 1 << 26);
        assert!(u64::from(most) * u64::from(victory_shader::emit::ours::CLAMP_WAVE_LANES) <= u64::from(u32::MAX));
    }

    /// The model's own lists, ahead in a prelude: the pool slots, a spent
    /// budget, strict records of each kind, a raised budget. Folded, the
    /// same words and budget.
    #[test]
    fn the_models_lists_fold_alike() {
        let walk = |copy: u64, from: u64, kind: u32, stride: u32, step: u64, n: u64| {
            (0..n).map(move |k| (copy, from + k * step, kind, stride)).collect::<Vec<_>>()
        };
        let lists = [
            walk(1, 0x40, 1, 20, 20, 9),
            [walk(1, 0x100, 10, 12, 32, 40), walk(2, 0x80, 10, 12, 16, 7), walk(1, 0x2000, 0, 16, 16, 5)].concat(),
            [walk(3, 0, 2, 12, 12, 70), walk(3, 0x1000, 2, 12, 64, 70)].concat(),
            [walk(1, 0xFFFF_FF00, 10, 12, 32, 12), walk(1, 0x10, 10, 12, 32, 3)].concat(),
            walk(2, 0x7000, 0, 32, 32, 2100),
        ];
        for list in &lists {
            let runs = runs_of(list);
            for flags in [CLAMP_POOL, CLAMP_POOL | CLAMP_STRICT | CLAMP_TALLY, CLAMP_STRICT | (28 << 8), 2 | CLAMP_POOL | CLAMP_TALLY] {
                for spent in [0, (1 << 27) - 100_000, 1 << 27] {
                    let before = clamped_a_run_each(&runs, flags, spent);
                    let (after, _) = clamped_folded(&runs, flags, spent);
                    assert_eq!(before, after, "flags {flags:#x} spent {spent}");
                }
            }
        }
        // Each run walks its slots at its step; a run of 2,100 records 32
        // bytes apart fills a slot buffer and goes on in the next.
        let runs = runs_of(&lists[4]);
        assert!(runs.len() >= 2 && runs.iter().all(|r| r.at % AHEAD_BYTES + u64::from(r.records - 1) * u64::from(r.step) + AHEAD_SLOT <= AHEAD_BYTES));
    }

    /// A folded dispatch takes the runs that follow each other of one copy
    /// and one slot buffer, never two copies' or past a 32-bit offset of
    /// its view, and keeps their order.
    #[test]
    fn fold_groups_follow_the_runs() {
        let run = |copy, offset, records, at| RunShape { copy, offset, kind: 10, step: 32, records, at };
        let runs = [
            run(1, 0x100, 3, 0),
            run(1, 0x400, 2, 0x80),
            run(2, 0x100, 1, 0xc0),
            run(1, 0x800, 4, 0x100),
            run(1, 0xFFFF_FFF0, 1, 0x200),
            run(1, 0x1_0000_0000, 2, 0x240),
            run(1, 0x900, 1, AHEAD_BYTES),
        ];
        let groups = fold_groups(&runs);
        let spans: Vec<_> = groups.iter().map(|g| (g.runs.clone(), g.chunk, g.base, g.entries.clone())).collect();
        assert_eq!(
            spans,
            [
                (0..2, 0, 0, 0..5),
                (2..3, 0, 0, 5..6),
                (3..4, 0, 0, 6..10),
                (4..6, 0, 0xFFFF_FFF0, 10..13),
                (6..7, 1, 0, 13..14),
            ]
        );
        let table = fold_table(&runs, &groups);
        assert_eq!(table[0], [0x40, 0, 10, 8]);
        assert_eq!(table[2], [0x40 + 16, 16, 10, 8 | (2 << CLAMP_FOLD_LANE_SHIFT)]);
        assert_eq!(table[3], [0x100, 0x20, 10, 8]);
        // Past 4 GiB: from the view rebased at the first such run.
        assert_eq!(table[10], [0, 0x80, 10, 8]);
        assert_eq!(table[11], [4, 0x90, 10, 8]);
        assert_eq!(table[13], [0x240, 0, 10, 8]);
    }
}

/// Runs the clamp on the software adapter (Windows: WARP).
#[cfg(all(test, windows))]
mod warp_tests {
    use super::*;
    use windows::Win32::Foundation::HANDLE;
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
    use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
    use windows::Win32::Graphics::Dxgi::*;
    use windows::Win32::System::Threading::{CreateEventW, INFINITE, WaitForSingleObject};
    use windows::core::Interface;

    const WORKER_CS: &str = r#"
#define RS "UAV(u0)"
RWByteAddressBuffer hits : register(u0);
[RootSignature(RS)]
[numthreads(1, 1, 1)]
void main() {
    uint prev;
    hits.InterlockedAdd(0, 1, prev);
}
"#;

    struct WarpHarness {
        device: ID3D12Device,
        queue: ID3D12CommandQueue,
        allocator: ID3D12CommandAllocator,
        list: ID3D12GraphicsCommandList,
        fence: ID3D12Fence,
        submitted: u64,
        event: HANDLE,
        clamp: Clamp,
        worker: Clamp,
    }

    impl WarpHarness {
        fn new() -> Option<Self> {
            // SAFETY: plain DXGI WARP query and D3D12 test harness setup.
            unsafe {
                let factory: IDXGIFactory4 =
                    CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).ok()?;
                let adapter: IDXGIAdapter = factory.EnumWarpAdapter().ok()?;
                let desc = adapter.cast::<IDXGIAdapter1>().ok()?.GetDesc1().ok()?;
                if desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 == 0 {
                    return None;
                }
                let mut device: Option<ID3D12Device> = None;
                D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut device).ok()?;
                let device = device?;
                let queue: ID3D12CommandQueue = device
                    .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                        Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                        ..Default::default()
                    })
                    .ok()?;
                let allocator: ID3D12CommandAllocator = device
                    .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
                    .ok()?;
                let list: ID3D12GraphicsCommandList = device
                    .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None)
                    .ok()?;
                let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).ok()?;
                let event = CreateEventW(None, false, false, None).ok()?;
                let clamp = make_for(&device).expect("clamp shader must compile on WARP");
                let worker = compile_cs(&device, WORKER_CS).expect("worker shader must compile");
                Some(Self {
                    device,
                    queue,
                    allocator,
                    list,
                    fence,
                    submitted: 0,
                    event,
                    clamp,
                    worker,
                })
            }
        }

        /// CPU-mapped L0 write-back buffer matching `Shadow`'s heap type.
        fn shared_buffer(&self, size: u64) -> (ID3D12Resource, *mut u8, u64) {
            let heap = D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_CUSTOM,
                CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
                MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
                ..Default::default()
            };
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: size.max(4),
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                ..Default::default()
            };
            let mut buffer: Option<ID3D12Resource> = None;
            let mut data = std::ptr::null_mut();
            // SAFETY: plain buffer creation and persistent CPU mapping.
            unsafe {
                self.device
                    .CreateCommittedResource(
                        &heap,
                        D3D12_HEAP_FLAG_NONE,
                        &desc,
                        D3D12_RESOURCE_STATE_COMMON,
                        None,
                        &mut buffer,
                    )
                    .unwrap();
                let buffer = buffer.unwrap();
                buffer.Map(0, None, Some(&mut data)).unwrap();
                let gpu = buffer.GetGPUVirtualAddress();
                (buffer, data.cast(), gpu)
            }
        }

        /// Device-local `DEFAULT`-heap UAV scratch buffer.
        fn default_uav(&self, size: u64) -> ID3D12Resource {
            let heap = D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_DEFAULT,
                ..Default::default()
            };
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: size.max(64 << 10),
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                ..Default::default()
            };
            let mut buffer: Option<ID3D12Resource> = None;
            // SAFETY: plain device-local buffer creation.
            unsafe {
                self.device
                    .CreateCommittedResource(
                        &heap,
                        D3D12_HEAP_FLAG_NONE,
                        &desc,
                        D3D12_RESOURCE_STATE_COMMON,
                        None,
                        &mut buffer,
                    )
                    .unwrap();
            }
            buffer.unwrap()
        }

        fn signature(&self, kind: u32, stride: u32) -> ID3D12CommandSignature {
            let arg = D3D12_INDIRECT_ARGUMENT_DESC {
                Type: D3D12_INDIRECT_ARGUMENT_TYPE(kind as i32),
                ..Default::default()
            };
            let desc = D3D12_COMMAND_SIGNATURE_DESC {
                ByteStride: stride,
                NumArgumentDescs: 1,
                pArgumentDescs: &arg,
                NodeMask: 0,
            };
            let mut sig: Option<ID3D12CommandSignature> = None;
            // SAFETY: valid single-argument command signature description.
            unsafe {
                self.device
                    .CreateCommandSignature(&desc, None::<&ID3D12RootSignature>, &mut sig)
                    .unwrap();
            }
            sig.unwrap()
        }

        fn submit_and_wait(&mut self) {
            self.submitted += 1;
            // SAFETY: closing, executing, waiting on fence, and resetting our list.
            unsafe {
                self.list.Close().unwrap();
                let cmd: ID3D12CommandList = self.list.cast().unwrap();
                self.queue.ExecuteCommandLists(&[Some(cmd)]);
                self.queue.Signal(&self.fence, self.submitted).unwrap();
                self.fence
                    .SetEventOnCompletion(self.submitted, self.event)
                    .unwrap();
                WaitForSingleObject(self.event, INFINITE);
                self.allocator.Reset().unwrap();
                self.list.Reset(&self.allocator, None).unwrap();
            }
        }
    }

    fn compile_cs(device: &ID3D12Device, source: &str) -> windows::core::Result<Clamp> {
        let mut code: Option<ID3DBlob> = None;
        // SAFETY: source and entry names outlive `D3DCompile`.
        unsafe {
            D3DCompile(
                source.as_ptr().cast(),
                source.len(),
                s!("worker"),
                None,
                None,
                s!("main"),
                s!("cs_5_1"),
                0,
                0,
                &mut code,
                None,
            )?;
            let code = code.unwrap();
            let bytes = std::slice::from_raw_parts(
                code.GetBufferPointer().cast::<u8>(),
                code.GetBufferSize(),
            );
            let root: ID3D12RootSignature = device.CreateRootSignature(0, bytes)?;
            let pso = device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE {
                    pShaderBytecode: bytes.as_ptr().cast(),
                    BytecodeLength: bytes.len(),
                },
                ..Default::default()
            })?;
            Ok(Clamp { root, pso })
        }
    }

    /// The compare of copies in the card's memory (`crate::host`), on the
    /// software adapter. Told 1 it flags the pieces whose bytes are not
    /// what was hashed last and leaves the hashes: a piece a shader changed
    /// and a later one changed back then looks untouched, which is right
    /// only if the piece was fetched after both. Told 2 (submissions sent
    /// ahead with the relay, whose pieces are fetched flight by flight) it
    /// stores the hash it made: each compare flags what changed since the
    /// compare before it, also a change back.
    #[test]
    fn warp_card_compare_stores_the_hash_it_made_when_told() {
        let Some(mut warp) = WarpHarness::new() else {
            return;
        };
        let compare = compile_cs(&warp.device, crate::host::CARD_COMPARE).expect("the card compare must compile on WARP");
        const PIECE: usize = 64 << 10;
        const PIECES: u32 = 3;
        let size = PIECE * PIECES as usize;
        let (_now, now_ptr, now_gpu) = warp.shared_buffer(size as u64);
        let (_hashes, _, hashes_gpu) = warp.shared_buffer(16 * u64::from(PIECES));
        let (_differs, differs_ptr, differs_gpu) = warp.shared_buffer(64);
        let content: Vec<u8> = (0..size).map(|i| (i * 31 + i / 251) as u8).collect();
        // SAFETY: the mapping holds `size` bytes.
        unsafe { std::ptr::copy_nonoverlapping(content.as_ptr(), now_ptr, size) };
        // One pass over the three pieces; what it left in `differs` (7s
        // where it stored nothing).
        let run = |warp: &mut WarpHarness, mode: u32| -> [u32; 3] {
            // SAFETY: our open list, live buffers, the compare's own root
            // signature; the mappings hold what is read and written.
            unsafe {
                for piece in 0..PIECES as usize {
                    differs_ptr.cast::<u32>().add(piece).write_volatile(7);
                }
                warp.list.SetComputeRootSignature(&compare.root);
                warp.list.SetPipelineState(&compare.pso);
                let constants = [0u32, 0, size as u32, PIECES, 0, mode];
                warp.list.SetComputeRoot32BitConstants(0, 6, constants.as_ptr().cast(), 0);
                warp.list.SetComputeRootShaderResourceView(1, now_gpu);
                warp.list.SetComputeRootUnorderedAccessView(2, hashes_gpu);
                warp.list.SetComputeRootUnorderedAccessView(3, differs_gpu);
                warp.list.Dispatch(PIECES.div_ceil(64), 1, 1);
            }
            warp.submit_and_wait();
            // SAFETY: as above.
            [0, 1, 2].map(|piece| unsafe { differs_ptr.cast::<u32>().add(piece).read_volatile() })
        };
        let at = PIECE + 1234;
        // SAFETY (each): inside the mapping.
        let set = |value: u8| unsafe { now_ptr.add(at).write_volatile(value) };
        // 0: the hashes are stored, nothing is flagged.
        assert_eq!(run(&mut warp, 0), [7, 7, 7]);
        assert_eq!(run(&mut warp, 1), [0, 0, 0]);
        // A change in the second piece: flagged, and with 1 flagged again
        // (the hash stays the old one).
        set(content[at] ^ 0x40);
        assert_eq!(run(&mut warp, 1), [0, 1, 0]);
        assert_eq!(run(&mut warp, 1), [0, 1, 0]);
        // Changed back: with 1 the piece looks untouched.
        set(content[at]);
        assert_eq!(run(&mut warp, 1), [0, 0, 0]);
        // With 2 the change is flagged once, and the hash is the new one.
        set(content[at] ^ 0x40);
        assert_eq!(run(&mut warp, 2), [0, 1, 0]);
        assert_eq!(run(&mut warp, 2), [0, 0, 0]);
        // Changed back: flagged, where 1 saw nothing.
        set(content[at]);
        assert_eq!(run(&mut warp, 2), [0, 1, 0]);
        assert_eq!(run(&mut warp, 2), [0, 0, 0]);
    }

    /// The clamp compiles with the system's compiler and the host takes it.
    /// WARP D3D12 execution test proving:
    /// (a) `countBuffer` with a small count (`3`) and `4,093` garbage tail slots
    ///     (`max = 4096`) does NOT blow `BUDGET` or zero valid dispatches in
    ///     this or subsequent `ExecuteIndirect` calls in the same list,
    /// (b) `src_args` (and `count_buf`) are NOT mutated in-place, and
    /// (c) full `stride` bytes (`stride = 24` > `12`) are copied for active
    ///     records into `dst_args` at offset `0`.
    #[test]
    fn warp_count_buffer_ignores_garbage_tail_and_preserves_source() {
        let Some(mut warp) = WarpHarness::new() else {
            return;
        };
        const KIND_DISPATCH: u32 = 2;
        const STRIDE: u32 = 24; // 6 dwords: 3 dispatch group counts + 3 extra payload dwords
        const MAX: u32 = 4096;
        const ARGS_OFFSET: usize = 64; // non-zero offset with sentinel prefix
        const COUNT_OFFSET_1: usize = 128;
        const COUNT_OFFSET_2: usize = 192;

        let src_bytes = ARGS_OFFSET + (STRIDE as usize) * (MAX as usize) + 64;
        let (src_buf, src_ptr, _) = warp.shared_buffer(src_bytes as u64);
        let (count_buf, count_ptr, _) = warp.shared_buffer(512);
        let (_budget_buf, budget_ptr, budget_gpu) = warp.shared_buffer(256);
        let (_hits_buf, hits_ptr, hits_gpu) = warp.shared_buffer(256);
        let (readback_buf, readback_ptr, _) = warp.shared_buffer((STRIDE * 8) as u64);
        let dst_buf = warp.default_uav(u64::from(STRIDE) * u64::from(MAX));
        let sig = warp.signature(KIND_DISPATCH, STRIDE);

        // Fill the entire source buffer with non-zero sentinel bytes, then
        // populate 3 valid records at `ARGS_OFFSET` and 4,093 huge garbage
        // records in `3..MAX` that would exhaust `BUDGET` ~2,000x over if read.
        let mut initial_src = vec![0xA5u8; src_bytes];
        let write_record = |buf: &mut [u8], idx: usize, words: [u32; 6]| {
            let base = ARGS_OFFSET + idx * (STRIDE as usize);
            for (w, val) in words.into_iter().enumerate() {
                buf[base + w * 4..base + (w + 1) * 4].copy_from_slice(&val.to_le_bytes());
            }
        };
        write_record(
            &mut initial_src,
            0,
            [3, 2, 1, 0x1111_2222, 0x3333_4444, 0x5555_6666],
        );
        write_record(
            &mut initial_src,
            1,
            [5, 1, 1, 0x7777_8888, 0x9999_AAAA, 0xBBBB_CCCC],
        );
        // Record 2 exceeds 65,535 in X -> clamped to (65535, 1, 1).
        write_record(
            &mut initial_src,
            2,
            [100_000, 1, 1, 0xDDDD_EEEE, 0xFFFF_0001, 0x0123_4567],
        );
        for slot in 3..MAX as usize {
            // Each garbage slot would clamp to 65535 * 16 * 1 = 1,048,560 groups
            // (`cost = 67,107,840 ~= BUDGET / 2`), exhausting `BUDGET` immediately!
            write_record(
                &mut initial_src,
                slot,
                [0xFFFF_FFFF, 16, 1, 0xDEAD_BEEF, 0xBAD0_C0DE, slot as u32],
            );
        }

        // Second indirect call's source records (at offset 0 of a second buffer,
        // or later in `count_buf`): put 2 active records + garbage tail in a
        // second range to run back-to-back in the SAME command list.
        let mut initial_count = vec![0x5Au8; 512];
        initial_count[COUNT_OFFSET_1..COUNT_OFFSET_1 + 4].copy_from_slice(&3u32.to_le_bytes());
        initial_count[COUNT_OFFSET_2..COUNT_OFFSET_2 + 4].copy_from_slice(&2u32.to_le_bytes());

        // SAFETY: buffers are mapped with exact capacities above.
        unsafe {
            std::ptr::copy_nonoverlapping(initial_src.as_ptr(), src_ptr, src_bytes);
            std::ptr::copy_nonoverlapping(initial_count.as_ptr(), count_ptr, 512);
            (budget_ptr as *mut u32).write_volatile(0);
            (hits_ptr as *mut u32).write_volatile(0);
            std::ptr::write_bytes(readback_ptr, 0, (STRIDE * 8) as usize);
        }

        // Record Call #1 (`eff_count = 3` out of `MAX = 4096`), copy the first
        // 5 records of `dst_buf` out for inspection, then record Call #2
        // (`eff_count = 2` out of `MAX = 4096`) reusing `dst_buf` in the same list!
        assert!(record_clamp(
            &warp.clamp,
            &warp.list,
            &dst_buf,
            budget_gpu,
            (&src_buf, ARGS_OFFSET as u64),
            Some((&count_buf, COUNT_OFFSET_1 as u64)),
            (KIND_DISPATCH, STRIDE, MAX),
        ));
        // SAFETY: open command list, valid worker PSO/root and buffers.
        unsafe {
            warp.list.SetComputeRootSignature(&warp.worker.root);
            warp.list.SetPipelineState(&warp.worker.pso);
            warp.list.SetComputeRootUnorderedAccessView(0, hits_gpu);
            warp.list.ExecuteIndirect(
                &sig,
                MAX,
                &dst_buf,
                0,
                Some(&count_buf),
                COUNT_OFFSET_1 as u64,
            );
        }
        done_on(&warp.list, &dst_buf);

        // Snapshot `dst_buf` after Call #1 (from `COMMON`, copy 5 * STRIDE bytes,
        // then return `dst_buf` to `COMMON` before Call #2).
        // SAFETY: open command list; `dst_buf` returned to `COMMON` by `done_on`.
        unsafe {
            warp.list.ResourceBarrier(&[transition(
                &dst_buf,
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            )]);
            warp.list
                .CopyBufferRegion(&readback_buf, 0, &dst_buf, 0, u64::from(STRIDE * 5));
            warp.list.ResourceBarrier(&[transition(
                &dst_buf,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
                D3D12_RESOURCE_STATE_COMMON,
            )]);
        }

        // Call #2 in the SAME command list (`eff_count = 2` -> records 0 and 1:
        // 6 + 5 = 11 groups). Would run empty if Call #1's tail blew `BUDGET`!
        assert!(record_clamp(
            &warp.clamp,
            &warp.list,
            &dst_buf,
            budget_gpu,
            (&src_buf, ARGS_OFFSET as u64),
            Some((&count_buf, COUNT_OFFSET_2 as u64)),
            (KIND_DISPATCH, STRIDE, MAX),
        ));
        // SAFETY: open command list, valid worker PSO/root and buffers.
        unsafe {
            warp.list.SetComputeRootSignature(&warp.worker.root);
            warp.list.SetPipelineState(&warp.worker.pso);
            warp.list.SetComputeRootUnorderedAccessView(0, hits_gpu);
            warp.list.ExecuteIndirect(
                &sig,
                MAX,
                &dst_buf,
                0,
                Some(&count_buf),
                COUNT_OFFSET_2 as u64,
            );
        }
        done_on(&warp.list, &dst_buf);

        warp.submit_and_wait();

        // SAFETY: GPU execution finished; read mapped host results.
        let (hits, spent, after_src, after_count, clamped_words) = unsafe {
            let hits = (hits_ptr as *const u32).read_volatile();
            let spent = (budget_ptr as *const u32).read_volatile();
            let after_src = std::slice::from_raw_parts(src_ptr.cast_const(), src_bytes).to_vec();
            let after_count = std::slice::from_raw_parts(count_ptr.cast_const(), 512).to_vec();
            let words = std::slice::from_raw_parts(
                readback_ptr.cast::<u32>().cast_const(),
                (STRIDE as usize / 4) * 5,
            )
            .to_vec();
            (hits, spent, after_src, after_count, words)
        };

        // Call #1: (3*2*1) + (5*1*1) + (65535*1*1) = 65,546 groups.
        // Call #2: (3*2*1) + (5*1*1) = 11 groups.
        let expected_groups = (6 + 5 + 65_535) + (6 + 5);
        assert_eq!(
            hits, expected_groups,
            "valid indirect dispatches must all execute"
        );
        assert_eq!(
            spent,
            expected_groups * 64,
            "budget must reflect only active records below countBuffer"
        );
        assert_eq!(
            after_src, initial_src,
            "src_args must never be mutated in-place"
        );
        assert_eq!(
            after_count, initial_count,
            "count_buf must never be mutated"
        );

        // Check `dst_args` records 0..3: clamped group counts + preserved extra stride words.
        assert_eq!(
            &clamped_words[0..6],
            &[3, 2, 1, 0x1111_2222, 0x3333_4444, 0x5555_6666]
        );
        assert_eq!(
            &clamped_words[6..12],
            &[5, 1, 1, 0x7777_8888, 0x9999_AAAA, 0xBBBB_CCCC]
        );
        assert_eq!(
            &clamped_words[12..18],
            &[65_535, 1, 1, 0xDDDD_EEEE, 0xFFFF_0001, 0x0123_4567]
        );
        // Inactive slot 3 was never copied from `src_args`.
        assert_ne!(clamped_words[21], 0xDEAD_BEEF);
    }

    /// WARP D3D12 test proving `BUDGET` saturates without 32-bit unsigned
    /// wraparound across >64 huge indexed-draw records (`count = None`), while
    /// preserving `StartIndexLocation`, `BaseVertexLocation`,
    /// `StartInstanceLocation`, and custom stride padding, and leaving
    /// `src_args` untouched.
    /// A window of mesh records clamped ahead: the filled ones come out as
    /// they are and are charged, the slots of all ones come out empty and
    /// charge nothing; clamped as single records the same slots are clamped
    /// to the most and spend the budget.
    #[test]
    fn warp_window_leaves_unfilled_slots_empty_and_uncharged() {
        let Some(mut warp) = WarpHarness::new() else {
            return;
        };
        const KIND_MESH: u32 = 10;
        const STRIDE: u32 = 32;
        const RECORDS: u32 = 16;
        let filled = [5u32, 0, 519];
        let total = (STRIDE * RECORDS) as usize;
        let mut src = vec![0xffu8; total];
        for (i, groups) in filled.into_iter().enumerate() {
            let words = [groups, 1, 1, 0xAB00 + i as u32];
            for (w, word) in words.into_iter().enumerate() {
                let at = i * STRIDE as usize + w * 4;
                src[at..at + 4].copy_from_slice(&word.to_le_bytes());
            }
        }
        for ahead in [true, false] {
            let (src_buf, src_ptr, _) = warp.shared_buffer(total as u64);
            let (_budget_buf, budget_ptr, budget_gpu) = warp.shared_buffer(256);
            let (readback_buf, readback_ptr, _) = warp.shared_buffer(total as u64);
            let dst_buf = warp.default_uav(total as u64);
            // SAFETY: mapped buffers of these sizes.
            unsafe {
                std::ptr::copy_nonoverlapping(src.as_ptr(), src_ptr, total);
                std::ptr::write_bytes(budget_ptr, 0, 256);
                std::ptr::write_bytes(readback_ptr, 0, total);
            }
            assert!(record_clamp_as(
                &warp.clamp,
                &warp.list,
                &dst_buf,
                budget_gpu,
                (&src_buf, 0),
                None,
                (KIND_MESH, STRIDE, RECORDS),
                ahead,
                Around::waiting(false),
            ));
            done_on(&warp.list, &dst_buf);
            // SAFETY: an open list; the scratch buffer is copied for the check.
            unsafe {
                warp.list.ResourceBarrier(&[transition(
                    &dst_buf,
                    D3D12_RESOURCE_STATE_COMMON,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                )]);
                warp.list.CopyBufferRegion(&readback_buf, 0, &dst_buf, 0, total as u64);
                warp.list.ResourceBarrier(&[transition(
                    &dst_buf,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                    D3D12_RESOURCE_STATE_COMMON,
                )]);
            }
            warp.submit_and_wait();
            // SAFETY: the work is done; mapped buffers.
            let (spent, largest, out) = unsafe {
                (
                    (budget_ptr as *const u32).read_volatile(),
                    (budget_ptr as *const u32).add(1).read_volatile(),
                    std::slice::from_raw_parts(readback_ptr.cast::<u32>().cast_const(), total / 4).to_vec(),
                )
            };
            for (i, groups) in filled.into_iter().enumerate() {
                let rec = &out[i * 8..i * 8 + 4];
                assert_eq!(rec, [groups, u32::from(groups > 0).max(1).min(1), 1, 0xAB00 + i as u32], "filled record {i}, ahead {ahead}");
            }
            let charged_filled = (5 + 519) * 128;
            if ahead {
                for i in filled.len()..RECORDS as usize {
                    assert_eq!(out[i * 8..i * 8 + 3], [0, 0, 0], "unfilled slot {i} must come out empty");
                    assert_eq!(out[i * 8 + 3], u32::MAX, "the words after the record are copied as they are");
                }
                assert_eq!(spent, charged_filled, "unfilled slots charge nothing");
                assert_eq!(largest, 519, "and are not counted as asked for");
            } else {
                // Thirteen slots at 65,535 groups: sixteen would be all of it.
                assert_eq!(spent, charged_filled + 13 * 65535 * 128, "clamped one by one, each slot is charged the most");
                assert_eq!(largest, u32::MAX);
            }
        }
    }

    #[test]
    fn warp_budget_saturates_without_wraparound_and_preserves_draw_fields() {
        let Some(mut warp) = WarpHarness::new() else {
            return;
        };
        const KIND_INDEXED: u32 = 1;
        const STRIDE: u32 = 24; // 5 indexed-draw words + 1 trailing custom word
        const RECORDS: u32 = 128; // 2 waves of 64: old InterlockedAdd wrapped 2^32 at 64!
        // The budget the clamp runs with here (`VICTORY_CLAMP_BUDGET`).
        let budget_cap: u32 = 1 << budget_power();

        let total_bytes = (STRIDE * RECORDS) as usize;
        let (src_buf, src_ptr, _) = warp.shared_buffer(total_bytes as u64);
        let (_budget_buf, budget_ptr, budget_gpu) = warp.shared_buffer(256);
        let (readback_buf, readback_ptr, _) = warp.shared_buffer(total_bytes as u64);
        let dst_buf = warp.default_uav(total_bytes as u64);

        let mut initial_src = vec![0u8; total_bytes];
        for i in 0..RECORDS as usize {
            let words: [u32; 6] = [
                u32::MAX,                    // IndexCount -> clamps to 1 << 24
                u32::MAX,                    // InstanceCount -> clamps to 4 (cost = 1 << 26)
                1000 + i as u32,             // StartIndexLocation
                (-200i32 + i as i32) as u32, // BaseVertexLocation
                5000 + i as u32,             // StartInstanceLocation
                0xCAFE_0000 | (i as u32),    // Extra stride word
            ];
            let base = i * (STRIDE as usize);
            for (w, val) in words.into_iter().enumerate() {
                initial_src[base + w * 4..base + (w + 1) * 4].copy_from_slice(&val.to_le_bytes());
            }
        }

        // SAFETY: mapped buffers have sufficient capacity.
        unsafe {
            std::ptr::copy_nonoverlapping(initial_src.as_ptr(), src_ptr, total_bytes);
            (budget_ptr as *mut u32).write_volatile(0);
            std::ptr::write_bytes(readback_ptr, 0, total_bytes);
        }

        assert!(record_clamp(
            &warp.clamp,
            &warp.list,
            &dst_buf,
            budget_gpu,
            (&src_buf, 0),
            None,
            (KIND_INDEXED, STRIDE, RECORDS),
        ));
        done_on(&warp.list, &dst_buf);

        // SAFETY: open command list; copy clamped scratch buffer for verification.
        unsafe {
            warp.list.ResourceBarrier(&[transition(
                &dst_buf,
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            )]);
            warp.list
                .CopyBufferRegion(&readback_buf, 0, &dst_buf, 0, total_bytes as u64);
            warp.list.ResourceBarrier(&[transition(
                &dst_buf,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
                D3D12_RESOURCE_STATE_COMMON,
            )]);
        }
        warp.submit_and_wait();

        // SAFETY: GPU work completed.
        let (spent, after_src, out_words) = unsafe {
            let spent = (budget_ptr as *const u32).read_volatile();
            let after_src = std::slice::from_raw_parts(src_ptr.cast_const(), total_bytes).to_vec();
            let out_words = std::slice::from_raw_parts(
                readback_ptr.cast::<u32>().cast_const(),
                total_bytes / 4,
            )
            .to_vec();
            (spent, after_src, out_words)
        };

        assert_eq!(
            spent, budget_cap,
            "budget must saturate at BUDGET without wrapping"
        );
        assert_eq!(after_src, initial_src, "src_args must remain untouched");

        let mut kept = 0usize;
        let mut zeroed = 0usize;
        for i in 0..RECORDS as usize {
            let rec = &out_words[i * 6..(i + 1) * 6];
            if rec[0] == (1 << 24) && rec[1] == 4 {
                kept += 1;
            } else {
                assert_eq!((rec[0], rec[1]), (0, 0), "excess draw must be zeroed");
                zeroed += 1;
            }
            assert_eq!(rec[2], 1000 + i as u32);
            assert_eq!(rec[3], (-200i32 + i as i32) as u32);
            assert_eq!(rec[4], 5000 + i as u32);
            assert_eq!(rec[5], 0xCAFE_0000 | (i as u32));
        }
        // Each record charges 2^26: as many run as the budget holds.
        let fits = 1usize << (budget_power() - 26);
        assert_eq!((kept, zeroed), (fits, (RECORDS as usize) - fits));
    }

    /// Exercises `HostList::indirect_scratch`, `bound`, `done`, `Host::execute`,
    /// and `HostList::reset` end-to-end on the host device.
    #[test]
    fn host_list_reuses_and_grows_scratch_across_submissions() {
        let Some(host) = super::host() else {
            return;
        };
        let Ok(list) = host.new_list() else {
            return;
        };
        let Some((src_buf, src_ptr)) = host.shared_buffer(256 << 10) else {
            return;
        };
        let Some((count_buf, count_ptr)) = host.shared_buffer(256) else {
            return;
        };
        // SAFETY: mapped host buffers.
        unsafe {
            std::ptr::write_bytes(src_ptr, 0x7F, 256 << 10);
            (count_ptr as *mut u32).write_volatile(2);
        }

        // First two calls fit inside the initial 64 KiB scratch buffer and
        // must reuse the exact same `ID3D12Resource`.
        let b1 = bound(&list, (&src_buf, 0), Some((&count_buf, 0)), (0, 16, 64)).unwrap();
        done(&list, &b1);
        let b2 = bound(&list, (&src_buf, 64), Some((&count_buf, 0)), (1, 20, 128)).unwrap();
        done(&list, &b2);
        assert_eq!(
            b1.as_raw(),
            b2.as_raw(),
            "scratch buffer within capacity must be reused"
        );

        // A call needing >64 KiB grows the scratch buffer mid-list while keeping
        // `b1` alive until reset.
        let b3 = bound(&list, (&src_buf, 0), Some((&count_buf, 0)), (1, 20, 5000)).unwrap();
        done(&list, &b3);
        assert_ne!(
            b3.as_raw(),
            b1.as_raw(),
            "larger request must grow scratch buffer"
        );

        list.close();
        host.execute(&[&list]);
        list.reset();

        // After reset, requests up to the grown high-water mark reuse `b3` with
        // zero new allocations.
        let b4 = bound(&list, (&src_buf, 0), Some((&count_buf, 0)), (1, 20, 4096)).unwrap();
        done(&list, &b4);
        assert_eq!(
            b4.as_raw(),
            b3.as_raw(),
            "grown scratch buffer must persist across reset"
        );
        list.close();
        host.execute(&[&list]);
        list.reset();
    }
}

/// What one small draw costs this card, bare and with one thing changed
/// between every two draws: a measurement, not a check (it asserts only
/// that the card answered). The timing run of the lit scene (run 187) has
/// some 11,000 small commands a frame at 5 to 16 microseconds each, and no
/// log says whether that is what we put around a command or what the card
/// takes for one. Each variant here is 10,000 one-triangle draws into a
/// 2560x1440 target, timed on the card by one pair of timestamps around
/// the whole batch (not one per command, which would time the stamps).
///
/// Run by name, no game needed:
/// `cargo test -p victory-gpu --release -- --ignored bare_command_cost --nocapture`
///
/// shortcut: Windows only, as `warp_tests`: it makes its own device with
/// `D3D12CreateDevice` and waits on Win32 events, which the Linux route
/// has neither of (its device comes from `hostlib`).
#[cfg(all(test, windows))]
mod bare_cost {
    use windows::Win32::Foundation::{HANDLE, RECT};
    use windows::Win32::Graphics::Direct3D::{D3D_FEATURE_LEVEL_12_0, D3D_PRIMITIVE_TOPOLOGY};
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::*;
    use windows::Win32::Graphics::Dxgi::*;
    use windows::Win32::System::Threading::{CreateEventW, INFINITE, WaitForSingleObject};
    use windows::core::{Interface, s};

    use crate::host::{compile, transition};

    /// Draws in a batch.
    const DRAWS: u32 = 10_000;
    const WIDTH: u32 = 2560;
    const HEIGHT: u32 = 1440;

    /// One small triangle in the middle of the target (about 180 pixels),
    /// and two pixel programs that read one texel of a texture through a
    /// table, so that the view heap set is in use.
    const DRAW: &str = r#"
#define RS "DescriptorTable(SRV(t0))"
Texture2D<float4> image : register(t0);
[RootSignature(RS)]
float4 corner(uint i : SV_VertexID) : SV_Position {
    float2 p = float2((i << 1) & 2, i & 2);
    return float4(p * 0.02 - 0.01, 0.5, 1.0);
}
[RootSignature(RS)]
float4 first(float4 at : SV_Position) : SV_Target {
    return image.Load(int3(0, 0, 0));
}
[RootSignature(RS)]
float4 second(float4 at : SV_Position) : SV_Target {
    return 1.0 - image.Load(int3(0, 0, 0));
}
"#;

    /// A compute pass of next to nothing, as our clamp of an indirect
    /// record is: one group of one thread that writes one word.
    const WORK: &str = r#"
#define RS "UAV(u0)"
RWByteAddressBuffer words : register(u0);
[RootSignature(RS)]
[numthreads(1, 1, 1)]
void work() {
    words.Store(0, words.Load(0) + 1);
}
"#;

    /// What changes between every two draws of a batch.
    #[derive(Clone, Copy, PartialEq)]
    enum Between {
        /// Nothing.
        Nothing,
        /// The pipeline: two alternate.
        Pipeline,
        /// A second texture goes from target to shader read and back.
        BarrierPair,
        /// The depth texture bound for testing goes from write to read or
        /// back.
        DepthMove,
        /// The pair of descriptor heaps: two pairs alternate.
        Heaps,
        /// The colour target: two alternate.
        Targets,
        /// A compute pass of ours of one group, and the pipeline back.
        Compute,
        /// The same between two waits for every earlier shader write, as
        /// the clamp records them.
        ComputeWithWaits,
    }

    struct Rig {
        queue: ID3D12CommandQueue,
        allocator: ID3D12CommandAllocator,
        list: ID3D12GraphicsCommandList,
        fence: ID3D12Fence,
        submitted: u64,
        event: HANDLE,
        root: ID3D12RootSignature,
        pipelines: [ID3D12PipelineState; 2],
        work_root: ID3D12RootSignature,
        work: ID3D12PipelineState,
        words: ID3D12Resource,
        other: ID3D12Resource,
        depth: ID3D12Resource,
        /// Kept alive: the views below name them.
        _kept: Vec<ID3D12Resource>,
        _target_heaps: [ID3D12DescriptorHeap; 2],
        heap_pairs: [[Option<ID3D12DescriptorHeap>; 2]; 2],
        tables: [D3D12_GPU_DESCRIPTOR_HANDLE; 2],
        targets: [D3D12_CPU_DESCRIPTOR_HANDLE; 2],
        depth_written: D3D12_CPU_DESCRIPTOR_HANDLE,
        depth_tested: D3D12_CPU_DESCRIPTOR_HANDLE,
        stamps: ID3D12QueryHeap,
        back: ID3D12Resource,
        card: String,
    }

    fn texture(
        device: &ID3D12Device,
        (width, height): (u32, u32),
        format: DXGI_FORMAT,
        flags: D3D12_RESOURCE_FLAGS,
        state: D3D12_RESOURCE_STATES,
    ) -> ID3D12Resource {
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_DEFAULT,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: u64::from(width),
            Height: height,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: format,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Flags: flags,
            ..Default::default()
        };
        let mut out: Option<ID3D12Resource> = None;
        // SAFETY: plain texture creation.
        unsafe {
            device
                .CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, state, None, &mut out)
                .unwrap();
        }
        out.unwrap()
    }

    fn buffer(
        device: &ID3D12Device,
        size: u64,
        kind: D3D12_HEAP_TYPE,
        flags: D3D12_RESOURCE_FLAGS,
        state: D3D12_RESOURCE_STATES,
    ) -> ID3D12Resource {
        let heap = D3D12_HEAP_PROPERTIES {
            Type: kind,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: flags,
            ..Default::default()
        };
        let mut out: Option<ID3D12Resource> = None;
        // SAFETY: plain buffer creation.
        unsafe {
            device
                .CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, state, None, &mut out)
                .unwrap();
        }
        out.unwrap()
    }

    fn heap(device: &ID3D12Device, kind: D3D12_DESCRIPTOR_HEAP_TYPE, count: u32, visible: bool) -> ID3D12DescriptorHeap {
        let flags = if visible {
            D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE
        } else {
            D3D12_DESCRIPTOR_HEAP_FLAG_NONE
        };
        // SAFETY: plain heap creation.
        unsafe {
            device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: kind,
                    NumDescriptors: count,
                    Flags: flags,
                    NodeMask: 0,
                })
                .unwrap()
        }
    }

    fn pipeline(device: &ID3D12Device, root: &ID3D12RootSignature, vs: &[u8], ps: &[u8]) -> ID3D12PipelineState {
        let code = |bytes: &[u8]| D3D12_SHADER_BYTECODE {
            pShaderBytecode: bytes.as_ptr().cast(),
            BytecodeLength: bytes.len(),
        };
        let mut blend = D3D12_BLEND_DESC::default();
        blend.RenderTarget[0].RenderTargetWriteMask = 0xf;
        let mut formats = [DXGI_FORMAT(0); 8];
        formats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
        // SAFETY: the description points at live data and never releases
        // its pointer to the root signature.
        unsafe {
            let desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(root),
                VS: code(vs),
                PS: code(ps),
                BlendState: blend,
                SampleMask: u32::MAX,
                RasterizerState: D3D12_RASTERIZER_DESC {
                    FillMode: D3D12_FILL_MODE_SOLID,
                    CullMode: D3D12_CULL_MODE_NONE,
                    DepthClipEnable: true.into(),
                    ..Default::default()
                },
                // Depth is tested and never written, so the texture may be
                // in the write state or in the read state under one view.
                DepthStencilState: D3D12_DEPTH_STENCIL_DESC {
                    DepthEnable: true.into(),
                    DepthWriteMask: D3D12_DEPTH_WRITE_MASK_ZERO,
                    DepthFunc: D3D12_COMPARISON_FUNC_LESS_EQUAL,
                    ..Default::default()
                },
                PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
                NumRenderTargets: 1,
                RTVFormats: formats,
                DSVFormat: DXGI_FORMAT_D32_FLOAT,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                ..Default::default()
            };
            device.CreateGraphicsPipelineState(&desc).unwrap()
        }
    }

    impl Rig {
        /// The default adapter, as the layer takes it; `None` without one
        /// or on a software adapter.
        fn new() -> Option<Self> {
            let vs = compile(DRAW, s!("corner"), s!("vs_5_1")).ok()?;
            let ps = [
                compile(DRAW, s!("first"), s!("ps_5_1")).ok()?,
                compile(DRAW, s!("second"), s!("ps_5_1")).ok()?,
            ];
            let cs = compile(WORK, s!("work"), s!("cs_5_1")).ok()?;
            // SAFETY: plain object creation on a device of our own; the
            // views are made in heaps that live as long as the rig.
            unsafe {
                let mut device: Option<ID3D12Device> = None;
                D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut device).ok()?;
                let device = device?;
                let desc = CreateDXGIFactory2::<IDXGIFactory4>(DXGI_CREATE_FACTORY_FLAGS(0))
                    .and_then(|factory| factory.EnumAdapterByLuid::<IDXGIAdapter3>(device.GetAdapterLuid()))
                    .ok()?
                    .cast::<IDXGIAdapter1>()
                    .ok()?
                    .GetDesc1()
                    .ok()?;
                if desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 != 0 {
                    return None;
                }
                let card = String::from_utf16_lossy(&desc.Description)
                    .trim_end_matches('\0')
                    .to_owned();
                let queue: ID3D12CommandQueue = device
                    .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                        Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                        ..Default::default()
                    })
                    .ok()?;
                let allocator: ID3D12CommandAllocator =
                    device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).ok()?;
                let list: ID3D12GraphicsCommandList = device
                    .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None)
                    .ok()?;
                let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).ok()?;
                let event = CreateEventW(None, false, false, None).ok()?;

                let root: ID3D12RootSignature = device.CreateRootSignature(0, &vs[..]).ok()?;
                let pipelines = [
                    pipeline(&device, &root, &vs, &ps[0]),
                    pipeline(&device, &root, &vs, &ps[1]),
                ];
                let work_root: ID3D12RootSignature = device.CreateRootSignature(0, &cs[..]).ok()?;
                let work: ID3D12PipelineState = device
                    .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                        pRootSignature: std::mem::transmute_copy(&work_root),
                        CS: D3D12_SHADER_BYTECODE {
                            pShaderBytecode: cs.as_ptr().cast(),
                            BytecodeLength: cs.len(),
                        },
                        ..Default::default()
                    })
                    .ok()?;

                let size = (WIDTH, HEIGHT);
                let colour = |state| texture(&device, size, DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, state);
                let target = [
                    colour(D3D12_RESOURCE_STATE_RENDER_TARGET),
                    colour(D3D12_RESOURCE_STATE_RENDER_TARGET),
                ];
                let other = colour(D3D12_RESOURCE_STATE_RENDER_TARGET);
                let depth = texture(
                    &device,
                    size,
                    DXGI_FORMAT_D32_FLOAT,
                    D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
                    D3D12_RESOURCE_STATE_DEPTH_WRITE,
                );
                let image = texture(
                    &device,
                    (4, 4),
                    DXGI_FORMAT_R8G8B8A8_UNORM,
                    D3D12_RESOURCE_FLAG_NONE,
                    D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
                );
                let words = buffer(
                    &device,
                    64 << 10,
                    D3D12_HEAP_TYPE_DEFAULT,
                    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                );
                let back = buffer(
                    &device,
                    16,
                    D3D12_HEAP_TYPE_READBACK,
                    D3D12_RESOURCE_FLAG_NONE,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                );
                let mut stamps: Option<ID3D12QueryHeap> = None;
                device
                    .CreateQueryHeap(
                        &D3D12_QUERY_HEAP_DESC {
                            Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP,
                            Count: 2,
                            NodeMask: 0,
                        },
                        &mut stamps,
                    )
                    .ok()?;
                let stamps = stamps?;

                // Target and depth views.
                let rtvs = heap(&device, D3D12_DESCRIPTOR_HEAP_TYPE_RTV, 2, false);
                let rtv_step = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV) as usize;
                let mut targets = [rtvs.GetCPUDescriptorHandleForHeapStart(); 2];
                targets[1].ptr += rtv_step;
                device.CreateRenderTargetView(&target[0], None, targets[0]);
                device.CreateRenderTargetView(&target[1], None, targets[1]);
                let dsvs = heap(&device, D3D12_DESCRIPTOR_HEAP_TYPE_DSV, 2, false);
                let dsv_step = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_DSV) as usize;
                let depth_written = dsvs.GetCPUDescriptorHandleForHeapStart();
                let mut depth_tested = depth_written;
                depth_tested.ptr += dsv_step;
                device.CreateDepthStencilView(&depth, None, depth_written);
                let tested = D3D12_DEPTH_STENCIL_VIEW_DESC {
                    Format: DXGI_FORMAT_D32_FLOAT,
                    ViewDimension: D3D12_DSV_DIMENSION_TEXTURE2D,
                    Flags: D3D12_DSV_FLAG_READ_ONLY_DEPTH,
                    ..Default::default()
                };
                device.CreateDepthStencilView(&depth, Some(&tested), depth_tested);

                // Two pairs of shader-visible heaps: views (one view of the
                // small texture each) and samplers (none used).
                let view_heaps = [
                    heap(&device, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 1, true),
                    heap(&device, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 1, true),
                ];
                let sampler_heaps = [
                    heap(&device, D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER, 1, true),
                    heap(&device, D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER, 1, true),
                ];
                for views in &view_heaps {
                    device.CreateShaderResourceView(&image, None, views.GetCPUDescriptorHandleForHeapStart());
                }
                let tables = [
                    view_heaps[0].GetGPUDescriptorHandleForHeapStart(),
                    view_heaps[1].GetGPUDescriptorHandleForHeapStart(),
                ];
                let heap_pairs = [
                    [Some(view_heaps[0].clone()), Some(sampler_heaps[0].clone())],
                    [Some(view_heaps[1].clone()), Some(sampler_heaps[1].clone())],
                ];

                // The first list: both targets and the depth texture cleared.
                list.ClearRenderTargetView(targets[0], &[0.0; 4], None);
                list.ClearRenderTargetView(targets[1], &[0.0; 4], None);
                list.ClearDepthStencilView(depth_written, D3D12_CLEAR_FLAG_DEPTH, 1.0, 0, None);
                let [first_target, second_target] = target;
                let mut rig = Rig {
                    queue,
                    allocator,
                    list,
                    fence,
                    submitted: 0,
                    event,
                    root,
                    pipelines,
                    work_root,
                    work,
                    words,
                    other,
                    depth,
                    _kept: vec![first_target, second_target, image],
                    _target_heaps: [rtvs, dsvs],
                    heap_pairs,
                    tables,
                    targets,
                    depth_written,
                    depth_tested,
                    stamps,
                    back,
                    card,
                };
                rig.finish();
                Some(rig)
            }
        }

        /// Closes the open list, runs it, waits for the card and opens the
        /// list again.
        fn finish(&mut self) {
            self.submitted += 1;
            // SAFETY: our list, queue and fence; the allocator is reset
            // only after the card finished everything recorded from it.
            unsafe {
                self.list.Close().unwrap();
                let run: ID3D12CommandList = self.list.cast().unwrap();
                self.queue.ExecuteCommandLists(&[Some(run)]);
                self.queue.Signal(&self.fence, self.submitted).unwrap();
                self.fence.SetEventOnCompletion(self.submitted, self.event).unwrap();
                WaitForSingleObject(self.event, INFINITE);
                self.allocator.Reset().unwrap();
                self.list.Reset(&self.allocator, None).unwrap();
            }
        }

        /// What every list starts with: a new list has nothing set.
        fn begin(&self) {
            let l = &self.list;
            // SAFETY: an open list and live objects and views.
            unsafe {
                l.SetDescriptorHeaps(&self.heap_pairs[0]);
                l.SetGraphicsRootSignature(&self.root);
                l.SetPipelineState(&self.pipelines[0]);
                l.SetGraphicsRootDescriptorTable(0, self.tables[0]);
                l.OMSetRenderTargets(1, Some(&self.targets[0]), false, Some(&self.depth_tested));
                l.RSSetViewports(&[D3D12_VIEWPORT {
                    TopLeftX: 0.0,
                    TopLeftY: 0.0,
                    Width: WIDTH as f32,
                    Height: HEIGHT as f32,
                    MinDepth: 0.0,
                    MaxDepth: 1.0,
                }]);
                l.RSSetScissorRects(&[RECT {
                    left: 0,
                    top: 0,
                    right: WIDTH as i32,
                    bottom: HEIGHT as i32,
                }]);
                // A triangle list.
                l.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY(4));
            }
        }

        /// One batch of [`DRAWS`] draws in `lists` lists run one by one,
        /// with `between` recorded before every draw: the microseconds a
        /// draw took on the card, and the milliseconds recording took.
        fn batch(&mut self, between: Between, lists: u32) -> (f64, f64) {
            let (target, read, written, tested) = (
                D3D12_RESOURCE_STATE_RENDER_TARGET,
                D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
                D3D12_RESOURCE_STATE_DEPTH_WRITE,
                D3D12_RESOURCE_STATE_DEPTH_READ,
            );
            let started = std::time::Instant::now();
            let mut drawn = 0u32;
            for part in 0..lists {
                let l = &self.list;
                // SAFETY: an open list; our query heap; live objects.
                unsafe {
                    if part == 0 {
                        l.EndQuery(&self.stamps, D3D12_QUERY_TYPE_TIMESTAMP, 0);
                    }
                }
                self.begin();
                // SAFETY: an open list with everything set; live objects.
                // Every state moved is moved back within the batch (the
                // draws of a list are an even number).
                unsafe {
                    for _ in 0..DRAWS / lists {
                        let odd = (drawn % 2) as usize;
                        match between {
                            Between::Nothing => {}
                            Between::Pipeline => l.SetPipelineState(&self.pipelines[odd]),
                            Between::BarrierPair => {
                                l.ResourceBarrier(&[transition(&self.other, target, read)]);
                                l.ResourceBarrier(&[transition(&self.other, read, target)]);
                            }
                            Between::DepthMove => {
                                let (from, to) = if odd == 0 { (written, tested) } else { (tested, written) };
                                l.ResourceBarrier(&[transition(&self.depth, from, to)]);
                            }
                            Between::Heaps => {
                                l.SetDescriptorHeaps(&self.heap_pairs[odd]);
                                l.SetGraphicsRootDescriptorTable(0, self.tables[odd]);
                            }
                            Between::Targets => {
                                l.OMSetRenderTargets(1, Some(&self.targets[odd]), false, Some(&self.depth_tested));
                            }
                            Between::Compute | Between::ComputeWithWaits => {
                                let waits = between == Between::ComputeWithWaits;
                                if waits {
                                    l.ResourceBarrier(&[super::uav_barrier()]);
                                }
                                l.SetComputeRootSignature(&self.work_root);
                                l.SetPipelineState(&self.work);
                                l.SetComputeRootUnorderedAccessView(0, self.words.GetGPUVirtualAddress());
                                l.Dispatch(1, 1, 1);
                                if waits {
                                    l.ResourceBarrier(&[super::uav_barrier()]);
                                }
                                l.SetPipelineState(&self.pipelines[0]);
                            }
                        }
                        l.DrawInstanced(3, 1, 0, 0);
                        drawn += 1;
                    }
                    if part + 1 < lists {
                        // The next list of the batch: this one is sent on
                        // its own and the list is opened again at once
                        // (the allocator is not reset before the card is
                        // done with all of them).
                        l.Close().unwrap();
                        let run: ID3D12CommandList = l.cast().unwrap();
                        self.queue.ExecuteCommandLists(&[Some(run)]);
                        l.Reset(&self.allocator, None).unwrap();
                    } else {
                        l.EndQuery(&self.stamps, D3D12_QUERY_TYPE_TIMESTAMP, 1);
                        l.ResolveQueryData(&self.stamps, D3D12_QUERY_TYPE_TIMESTAMP, 0, 2, &self.back, 0);
                    }
                }
            }
            let recording = started.elapsed().as_secs_f64() * 1e3;
            self.finish();
            let mut data = std::ptr::null_mut();
            let range = D3D12_RANGE { Begin: 0, End: 16 };
            // SAFETY: a read-back buffer the finished list resolved two
            // timestamps into.
            let ticks = unsafe {
                self.back.Map(0, Some(&range), Some(&mut data)).unwrap();
                let stamps = std::slice::from_raw_parts(data.cast::<u64>(), 2).to_vec();
                self.back.Unmap(0, None);
                stamps[1].saturating_sub(stamps[0])
            };
            // SAFETY: a plain query of our queue.
            let frequency = unsafe { self.queue.GetTimestampFrequency() }.unwrap_or(1).max(1);
            (ticks as f64 * 1e6 / frequency as f64 / f64::from(drawn.max(1)), recording)
        }
    }

    #[test]
    #[ignore = "a measurement on the card: run it by name with --ignored --nocapture"]
    fn bare_command_cost() {
        let Some(mut rig) = Rig::new() else {
            eprintln!("no hardware adapter, or our shaders did not compile; skipped");
            return;
        };
        eprintln!("bare command cost on {}: {DRAWS} one-triangle draws into {WIDTH}x{HEIGHT}, three batches each", rig.card);
        // The first batch pays for whatever the driver does at first use.
        rig.batch(Between::Nothing, 1);
        let variants = [
            ("(a) nothing changes between draws", Between::Nothing, 1),
            ("(b) another pipeline every draw", Between::Pipeline, 1),
            ("(c) a barrier pair on a second texture every draw", Between::BarrierPair, 1),
            ("(d) the tested depth texture moved between write and read every draw", Between::DepthMove, 1),
            ("(e) another pair of descriptor heaps every draw", Between::Heaps, 1),
            ("(f) another colour target every draw", Between::Targets, 1),
            ("(g) nothing changes, in 100 lists run one by one", Between::Nothing, 100),
            ("(h) a compute pass of ours of one group before every draw", Between::Compute, 1),
            ("(i) the same pass between two waits for earlier shader writes", Between::ComputeWithWaits, 1),
        ];
        let mut least = Vec::new();
        for (name, between, lists) in variants {
            let mut runs: Vec<(f64, f64)> = (0..3).map(|_| rig.batch(between, lists)).collect();
            runs.sort_by(|a, b| a.0.total_cmp(&b.0));
            eprintln!(
                "{name}: {:.2} microseconds a draw on the card (the three: {:.2}, {:.2}, {:.2}); recording took {:.1} ms",
                runs[0].0, runs[0].0, runs[1].0, runs[2].0, runs[0].1
            );
            least.push(runs[0].0);
        }
        assert!(least.iter().all(|us| us.is_finite() && *us > 0.0), "the card gave no time for a batch");
    }
}

#[cfg(test)]
mod wait_tests {
    use super::*;

    /// Only the waits it needs: before the pass only if the list may have
    /// written since it last waited, never after it; switched off, both.
    #[test]
    fn the_clamp_waits_only_when_the_list_may_have_written() {
        assert_eq!(waits(true, false), (true, false));
        assert_eq!(waits(true, true), (false, false));
        assert_eq!(waits(false, false), (true, true));
        assert_eq!(waits(false, true), (true, true));
        assert_eq!(
            Around::waiting(true),
            Around {
                from_indirect: true,
                wait_before: true,
                wait_after: true,
                narrow: false
            }
        );
    }
}
