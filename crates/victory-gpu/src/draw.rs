//! Draws on the host GPU (decision 0007, step 3). A list keeps the state
//! the title sets for its draws (pipeline, descriptor heaps, root
//! arguments, vertex and index buffers, targets); each draw then brings the
//! host list up to date: the host pipeline and our root signature, the
//! user data the translated shaders read, the host copies of the buffers
//! and descriptors they read, and the states of the textures involved.
//! State the host keeps across draws (viewports, scissors, blend factor,
//! stencil reference, topology, targets) is set on the host list as the
//! title sets it.

use std::sync::atomic::{AtomicU64, Ordering};

use victory_shader::resource::RootIndexedView;
use victory_shader::{ResourceType, RootType, UsedResource};

use crate::descriptor::View;
use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;
use windows::core::Interface;

use crate::host::HostList;
use crate::object::This;
use crate::pipeline::host::HostPipeline;

/// A root argument as the title set it.
#[derive(Debug, Clone, Default)]
enum Root {
    #[default]
    None,
    /// A descriptor table's first descriptor (an address in a heap).
    Table(u64),
    Constants(Vec<u32>),
    /// A root view's GPU address.
    View(u64),
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct VertexView {
    address: u64,
    size: u32,
    stride: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct IndexView {
    address: u64,
    size: u32,
    format: u32,
}

/// Host states of a depth target, and of a texture shaders read.
const DEPTH_WRITE: u32 = 0x10;
const DEPTH_READ: u32 = 0x20;
const SHADER_RESOURCE: u32 = 0x40 | 0x80;

thread_local! {
    /// While a draw is prepared (`State::bind`, then its targets' states):
    /// the depth target the draw only tests (0: none, or one it writes),
    /// and whether a view its shaders read is of that same texture.
    static TESTED_DEPTH: std::cell::Cell<(usize, bool)> =
        const { std::cell::Cell::new((0, false)) };
    /// While a stage's tables are walked (`State::tables`): whether that
    /// stage's shader can store to buffers (`Translated::stores`).
    static STORES: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
    /// While `State::early_textures` runs the texture pass: the
    /// milliseconds and the bytes that run may take, in place of the
    /// pass's own per frame.
    static PASS_BUDGET: std::cell::Cell<Option<(u64, u64)>> = const { std::cell::Cell::new(None) };
}

/// The milliseconds of every frame the pass that uploads textures picked
/// by index takes before a shader that picks by index has asked for it
/// (`VICTORY_EARLY_TEXTURES_MS`, 12; 0: never, as before), and the
/// milliseconds it may take just before a draw of the title's decoration
/// bake (`VICTORY_BAKE_TEXTURES_MS`, 1500; 0: nothing special).
///
/// The pass ran only from the first world frame on, where it met some
/// 24,000 slots at once and needed 60-80 frames for them. The title bakes
/// its characters' skin and decorations into textures of its own while it
/// loads, 159-1,165 frames before that (runs 156-174), with a pixel shader
/// that picks its sources by index: whatever was not on the card then was
/// baked as nothing, once, for the run. On the console a texture is there
/// when its bytes are.
fn early_budgets() -> (u64, u64) {
    static MS: std::sync::OnceLock<(u64, u64)> = std::sync::OnceLock::new();
    *MS.get_or_init(|| {
        let ms = |name: &str, default: u64| {
            std::env::var(name).ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(default)
        };
        (ms("VICTORY_EARLY_TEXTURES_MS", 12), ms("VICTORY_BAKE_TEXTURES_MS", 1500))
    })
}

/// The pixel shaders of the title's decoration bake (the title:
/// `PS_BakeDecorations_*`), by the first 16 hex digits of their hash as the
/// frame listings print it. They draw into a 256x256 corner of 2048x2048
/// targets and name no texture in a table.
const BAKE_PIXEL_SHADERS: [&str; 4] =
    ["c0a7fe77b1862e10", "0d1575a396dfe513", "b7cfd8dda91ebb6b", "280967ad158cee0b"];

/// Whether the pixel programs that the console runs only for samples that
/// passed the depth test, and that write memory, get the host's depth test
/// before their memory writes (`victory_shader::emit::USER_DEPTH_VIEW`):
/// `VICTORY_UAV_DEPTH_GUARD`. The rule is the translation's
/// (`DEPTH_BEFORE_SHADER`, no depth export, stores or atomics), so it acts
/// on the whole class: the window glass's prepasses, the other alpha,
/// ped, decal, particle and weathering prepasses, deferred emissives. What
/// each draw of such a program got is counted ([`DEPTH_GUARD_DRAWS`], the
/// 5 s line "memory writes of pixel programs behind the depth test").
/// Host-only: the translation is the same either way (with the words 0 it
/// reads nothing and writes as before), so the switch is no part of the
/// shader cache's key.
///
/// Off when unset. Until 2026-11-27 the default gave the test to one
/// program, the window prepass 8ba01719b71d1d35, but it never acted: the
/// view of the depth target it read was made without a description, and
/// the scene depth, which the title makes typeless itself, had no format
/// to take, so the view came out null and every sample read depth 0 and
/// passed ([`crate::descriptor::host::depth_read_words`]). Every run with
/// the guard "on", `all` included, drew as with it off. So the first runs
/// with a working test are still to come: telling the host to test early
/// instead (ForceEarlyDepthStencil) lost every sample of the prepass on
/// NVIDIA, and if the prepass's velocity and depth writes all vanish with
/// the switch on, the depths the test compares are the cause.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DepthGuard {
    /// Unset or `0`: none.
    Off,
    /// `1` (or `all`, as before): every program the translation gave the
    /// test, but those whose lanes take values from outside their quad
    /// (`victory_shader::emit::USER_DEPTH_FAIL_WAVE`): their failing lanes
    /// still run here and the console's do not, so an append's slots or a
    /// wave's single atomic can land in the wrong places, worse than the
    /// writes behind nearer geometry the test is for.
    On,
}

/// Why [`DepthGuard::refusal`] leaves a program out by the switch alone.
const DEPTH_GUARD_SWITCH: &str = "VICTORY_UAV_DEPTH_GUARD is off";
/// Why [`DepthGuard::refusal`] leaves out a program whose lanes take values
/// from outside their quad.
const DEPTH_GUARD_WAVE: &str = "its lanes take values from outside their quad, which failing lanes would join";
/// Why the test is left out where the host could not make the view of the
/// depth target the program reads.
const DEPTH_GUARD_NO_VIEW: &str = "the host could not make a readable view of the depth target";
/// Why the test is left out on a depth target of unorm depth (D24, D16):
/// the program compares the float `SV_Position.z` with the dequantised
/// depth, within [`victory_shader`]'s tie of a few float steps, and the
/// hardware compares after quantising z, so where the stored value rounded
/// past z a GREATER_EQUAL the hardware passes would fail here and drop the
/// writes.
// shortcut: compared in the target's precision, these could take the
// test too (a translation change: quantise z by the bits the host word
// would carry).
const DEPTH_GUARD_UNORM: &str =
    "the depth target is unorm, which the program's float test would split at ties";
/// Why the test is left out with no host copy of the depth target.
const DEPTH_GUARD_NO_TEXTURE: &str = "no host depth texture";
/// Why the test is left out with no view heap for its view.
const DEPTH_GUARD_NO_HEAP: &str = "no view heap";
/// Why the test is left out with no dynamic slot for its view.
const DEPTH_GUARD_NO_SLOT: &str = "no free dynamic view slot";
/// Why the test is left out with no depth target bound.
const DEPTH_GUARD_NO_TARGET: &str = "no depth target";
/// Why the test is left out where the program reads no view of the
/// depth target it is tested against.
const DEPTH_GUARD_NOT_READ: &str = "the program reads no view of its depth target";
/// Why [`depth_view_refusal`] refuses a depth target.
const DEPTH_GUARD_NOT_2D: &str = "the depth target is not a single 2D texture";
/// See [`DEPTH_GUARD_NOT_2D`].
const DEPTH_GUARD_SAMPLES: &str = "the depth target has several samples per pixel";
/// See [`DEPTH_GUARD_NOT_2D`].
const DEPTH_GUARD_VIEW_NOT_2D: &str = "the depth view is not a 2D view";
/// See [`DEPTH_GUARD_NOT_2D`].
const DEPTH_GUARD_NOT_MIP_0: &str = "the depth view is not of mip 0, slice 0";

impl DepthGuard {
    /// The switch's value as set (none: unset). Anything else counts as
    /// unset.
    fn parse(value: Option<&str>) -> DepthGuard {
        match value.map(str::trim) {
            Some(v) if v == "1" || v.eq_ignore_ascii_case("all") || v.eq_ignore_ascii_case("on") => DepthGuard::On,
            _ => DepthGuard::Off,
        }
    }

    fn current() -> DepthGuard {
        static ON: std::sync::OnceLock<DepthGuard> = std::sync::OnceLock::new();
        *ON.get_or_init(|| {
            let value = std::env::var("VICTORY_UAV_DEPTH_GUARD").ok();
            let guard = DepthGuard::parse(value.as_deref());
            if guard == DepthGuard::Off && let Some(v) = value.filter(|v| v.trim() != "0") {
                tracing::warn!(value = v, "VICTORY_UAV_DEPTH_GUARD is 0 or 1 (all, on): taken as 0");
            }
            guard
        })
    }

    /// Why a program does not get the test by the switch and its own code,
    /// or none if it does. `wave`: its lanes take values from outside their
    /// quad (it reads `USER_DEPTH_FAIL_WAVE`).
    fn refusal(self, wave: bool) -> Option<&'static str> {
        match self {
            DepthGuard::Off => Some(DEPTH_GUARD_SWITCH),
            DepthGuard::On if wave => Some(DEPTH_GUARD_WAVE),
            DepthGuard::On => None,
        }
    }
}

/// What a draw of a pixel program the console runs only for samples that
/// passed the depth test, and that writes memory, got: an index into
/// [`DEPTH_GUARD_DRAWS`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GuardOutcome {
    /// The depth test before its memory writes.
    Guarded = 0,
    /// None: no readable view of the depth target, or no slot for it.
    NoView = 1,
    /// None: its lanes take values from outside their quad.
    Wave = 2,
    /// None: the depth view is bound writable (whether or not the pipeline
    /// writes depth through it), so it cannot be read in the same draw.
    Writable = 3,
    /// None: the pipeline writes depth, tests stencil or biases depth,
    /// which a test of the program's own cannot repeat.
    State = 4,
    /// None needed: the pipeline's depth test is off or passes every pixel,
    /// or there is no depth target.
    TestOff = 5,
    /// None: anything else (the program reads no view of its depth target,
    /// a view of another mip or slice, several samples).
    Other = 6,
    /// None: the switch is off.
    SwitchOff = 7,
    /// None: the depth target is unorm ([`DEPTH_GUARD_UNORM`]).
    Unorm = 8,
}

/// Since the last 5 s line: draws of such programs by [`GuardOutcome`],
/// counted once a draw is prepared (none that its preparation dropped).
pub(crate) static DEPTH_GUARD_DRAWS: [AtomicU64; 9] = [const { AtomicU64::new(0) }; 9];
/// Since the start: such programs that got the test, and that were left out
/// for a reason other than the switch, each once.
pub(crate) static DEPTH_GUARD_PROGRAMS: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];

impl GuardOutcome {
    /// The outcome a reason for leaving the test out stands for (each
    /// reason is a constant at its source, so a reworded one keeps its
    /// outcome).
    fn of(reason: &str) -> GuardOutcome {
        use crate::pipeline::host::{GUARD_BIAS, GUARD_STENCIL, GUARD_TEST_OFF, GUARD_WRITES_DEPTH};
        match reason {
            DEPTH_GUARD_SWITCH => GuardOutcome::SwitchOff,
            DEPTH_GUARD_WAVE => GuardOutcome::Wave,
            DEPTH_GUARD_NO_VIEW | DEPTH_GUARD_NO_TEXTURE | DEPTH_GUARD_NO_HEAP | DEPTH_GUARD_NO_SLOT => {
                GuardOutcome::NoView
            }
            DEPTH_GUARD_UNORM => GuardOutcome::Unorm,
            DEPTH_VIEW_WRITABLE => GuardOutcome::Writable,
            GUARD_WRITES_DEPTH | GUARD_STENCIL | GUARD_BIAS => GuardOutcome::State,
            GUARD_TEST_OFF | DEPTH_PASSES_ALL | DEPTH_GUARD_NO_TARGET => GuardOutcome::TestOff,
            _ => GuardOutcome::Other,
        }
    }
}

/// Why the depth test is left out where the bound depth view is writable.
const DEPTH_VIEW_WRITABLE: &str = "the depth view is not read-only";
/// Why the depth test is left out where the pipeline's passes every pixel.
const DEPTH_PASSES_ALL: &str = "the pipeline's depth test passes every pixel";

/// The 5 s line's part on such programs ([`DEPTH_GUARD_DRAWS`]), per frame
/// over `frames`; the counts start again.
pub(crate) fn depth_guard_line(frames: f64) -> String {
    let n: Vec<f64> = DEPTH_GUARD_DRAWS.iter().map(|c| c.swap(0, Ordering::Relaxed) as f64 / frames).collect();
    format!(
        "memory writes of pixel programs behind the depth test (VICTORY_UAV_DEPTH_GUARD {}): {:.1} draws/frame, \
         {:.1} given the test, left out: {:.1} no readable depth view, {:.1} unorm depth, {:.1} lanes across \
         quads, {:.1} writable depth view, {:.1} depth write/stencil/bias, {:.1} other, {:.1} switch off; {:.1} \
         with the depth test off; programs since the start: {} given the test, {} left out",
        if DepthGuard::current() == DepthGuard::On { "on" } else { "off" },
        n.iter().sum::<f64>(),
        n[GuardOutcome::Guarded as usize],
        n[GuardOutcome::NoView as usize],
        n[GuardOutcome::Unorm as usize],
        n[GuardOutcome::Wave as usize],
        n[GuardOutcome::Writable as usize],
        n[GuardOutcome::State as usize],
        n[GuardOutcome::Other as usize],
        n[GuardOutcome::SwitchOff as usize],
        n[GuardOutcome::TestOff as usize],
        DEPTH_GUARD_PROGRAMS[0].load(Ordering::Relaxed),
        DEPTH_GUARD_PROGRAMS[1].load(Ordering::Relaxed),
    )
}

/// The outcomes of a depth test with D3D12 comparison function `func`
/// (1 NEVER to 8 ALWAYS) that fail, as `USER_DEPTH_FAIL` names them: bit 0
/// the pixel's depth less than the target's, bit 1 equal, bit 2 greater.
/// The functions after NEVER pass exactly the outcomes of `func - 1` in
/// those bits (LESS 1, EQUAL 2, LESS_EQUAL 3, GREATER 4, NOT_EQUAL 5,
/// GREATER_EQUAL 6, ALWAYS 7). ALWAYS fails nothing: 0, the test off.
fn depth_fail_mask(func: u32) -> u32 {
    7 & !func.wrapping_sub(1)
}

/// Why a depth view and its host texture `d` cannot be read for the
/// depth test before a pixel program's memory writes (a single 2D view of
/// mip 0, one sample per pixel: what the program loads at its pixel), or
/// none if they can.
fn depth_view_refusal(
    view: Option<&D3D12_DEPTH_STENCIL_VIEW_DESC>,
    d: &D3D12_RESOURCE_DESC,
) -> Option<&'static str> {
    if d.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D || d.DepthOrArraySize != 1 {
        return Some(DEPTH_GUARD_NOT_2D);
    }
    if d.SampleDesc.Count != 1 {
        return Some(DEPTH_GUARD_SAMPLES);
    }
    let Some(v) = view else {
        return None;
    };
    // SAFETY: the union member the dimension names.
    let first = unsafe {
        match v.ViewDimension {
            D3D12_DSV_DIMENSION_TEXTURE2D => (v.Anonymous.Texture2D.MipSlice, 0),
            D3D12_DSV_DIMENSION_TEXTURE2DARRAY => {
                let a = v.Anonymous.Texture2DArray;
                (a.MipSlice, a.FirstArraySlice)
            }
            _ => return Some(DEPTH_GUARD_VIEW_NOT_2D),
        }
    };
    (first != (0, 0)).then_some(DEPTH_GUARD_NOT_MIP_0)
}

/// The title's words of the view the depth test before memory writes reads
/// of a depth target whose host copy has format `host`
/// ([`crate::descriptor::host::depth_read_words`]: mip 0 of the depth plane
/// in its readable format), or why there is none: only float depth (D32,
/// D32S8 and their typeless families) is compared as the hardware does
/// ([`DEPTH_GUARD_UNORM`]).
fn guard_read_words(host: u32) -> Result<[u32; 10], &'static str> {
    let words = crate::descriptor::host::depth_read_words(host).ok_or(DEPTH_GUARD_NO_VIEW)?;
    // R32_FLOAT_X8X24_TYPELESS, R32_FLOAT.
    if matches!(words[0], 21 | 41) { Ok(words) } else { Err(DEPTH_GUARD_UNORM) }
}

/// Logs once per depth texture (the first 32) the view the depth test
/// before memory writes made of it, or that the host could not make it:
/// the guard's own sign in the log that its test reads real depth.
fn depth_guard_view_made(texture: usize, host: u32, words: &[u32; 10], made: bool) {
    static SEEN: std::sync::Mutex<Vec<usize>> = std::sync::Mutex::new(Vec::new());
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if seen.len() < 32 && !seen.contains(&texture) {
        seen.push(texture);
        let texture = format_args!("{texture:#x}");
        if made {
            tracing::info!(
                texture,
                host_format = host,
                view = ?words,
                "view of a depth target for the depth test before memory writes (logged once)"
            );
        } else {
            tracing::warn!(
                texture,
                host_format = host,
                view = ?words,
                "the host could not make the view of a depth target for the depth test before \
                 memory writes: no test on it (logged once)"
            );
        }
    }
}

/// For a draw of a pixel program whose memory writes do not get the depth
/// test: what it is counted as ([`DEPTH_GUARD_DRAWS`], once the draw is
/// prepared), and why, logged once per program and reason: at info level,
/// or debug where the switch alone leaves it out.
fn depth_guard_off(hash: &str, reason: &'static str) -> GuardOutcome {
    let outcome = GuardOutcome::of(reason);
    // By program, the reasons logged (looked up without a copy of the
    // hash: this runs for every such draw).
    type Seen = std::sync::Mutex<std::collections::HashMap<String, Vec<&'static str>>>;
    static SEEN: std::sync::OnceLock<Seen> = std::sync::OnceLock::new();
    let mut seen = SEEN.get_or_init(Default::default).lock().unwrap_or_else(|e| e.into_inner());
    if seen.get(hash).is_some_and(|r| r.contains(&reason)) {
        return outcome;
    }
    // A program is left out once, whatever its reasons.
    let left_out = |o: GuardOutcome| !matches!(o, GuardOutcome::SwitchOff | GuardOutcome::TestOff);
    let reasons = seen.entry(hash.to_owned()).or_default();
    if left_out(outcome) && !reasons.iter().any(|r| left_out(GuardOutcome::of(r))) {
        DEPTH_GUARD_PROGRAMS[1].fetch_add(1, Ordering::Relaxed);
    }
    reasons.push(reason);
    if outcome == GuardOutcome::SwitchOff {
        tracing::debug!(shader = hash, "no depth test before the memory writes: {reason} (logged once)");
    } else {
        tracing::info!(shader = hash, "no depth test before the memory writes: {reason} (logged once)");
    }
    outcome
}

/// Since the start: early runs of the texture pass, and those of them
/// made for a bake draw.
pub(crate) static EARLY_TEXTURE_PASSES: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];

/// Whether a buffer range a shader names through an unordered access view
/// is given to shaders as written (snapshot before the submission, compare
/// and write back after) only if that shader's code can store to buffers.
/// The title binds buffers its shaders only read through such views, and
/// every range declared costs a snapshot and a compare of its bytes: 3.97
/// GB a frame in 31 submissions, 0.49 s of snapshots and 0.28 s of
/// comparing (run 28). On by default; `VICTORY_WRITE_SKIP=0` declares
/// every such range, as before.
fn write_skip() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WRITE_SKIP").is_none_or(|v| v != "0"))
}

/// A run of indirect records clamped in one pass ([`windows`]): the host
/// copy they came from (its number), their kind and stride, the offset of
/// the first in that copy, how many, and the list's scratch buffer that
/// holds them clamped, record `i` at `i * step`.
#[derive(Clone)]
struct Window {
    copy: u64,
    kind: u32,
    stride: u32,
    /// How far apart the records are in the copy, and in the scratch
    /// buffer: what the title walks them by ([`windows`]).
    step: u32,
    base: u64,
    records: u32,
    scratch: ID3D12Resource,
}

/// The most records clamped in one pass ([`windows`]).
const WINDOW_MOST: u64 = 64;

/// Where the record at `offset` of the host copy is in a window of
/// `records` records `step` bytes apart from `base` (its offset in the
/// scratch buffer), if it is one of them.
fn in_window((base, step, records): (u64, u32, u32), offset: u64) -> Option<u64> {
    let at = offset.checked_sub(base)?;
    (at % u64::from(step) == 0 && at / u64::from(step) < u64::from(records)).then_some(at)
}

/// The step and the count of the records to clamp for a record at
/// `offset` that no window holds, and whether it was a jump: `last` is the
/// window before it (base, step, records) if one of the same copy, kind
/// and stride may still be read, `(stride, max)` the record's own, `left`
/// the bytes of the copy from `offset` on.
///
/// A record a short step after the last window's last one (the same step
/// as that window's, if it had one): the title walks the buffer, so the
/// ones that step apart after it are clamped with it, 16, then twice as
/// many each time, [`WINDOW_MOST`] at most, never past the copy. With
/// `jumps` ([`window_jumps`]), a record a whole number of that window's
/// steps away from it, before or after it, opens a window as large at the
/// same step. Else the record is clamped alone.
fn next_window(
    last: Option<(u64, u32, u32)>,
    offset: u64,
    (stride, max): (u32, u32),
    left: u64,
    jumps: bool,
) -> ((u32, u32), bool) {
    let Some((base, step, records)) = last else {
        return ((stride, max), false);
    };
    let end = base + u64::from(records - 1) * u64::from(step);
    let walked = offset.saturating_sub(end);
    let walks = walked >= u64::from(stride)
        && walked <= 256
        && walked % 4 == 0
        && (records == 1 || walked == u64::from(step));
    if walks {
        let fit = (left / walked).min(WINDOW_MOST) as u32;
        let more = if records == 1 { 16 } else { records * 2 };
        return ((walked as u32, more.min(fit).max(1)), false);
    }
    if jumps && records > 1 && offset.abs_diff(base) % u64::from(step) == 0 {
        let fit = (left / u64::from(step)).min(WINDOW_MOST) as u32;
        return ((step, records.min(fit).max(1)), true);
    }
    ((stride, max), false)
}

/// Whether a record the window does not hold, a whole number of its steps
/// away from it, opens a window of the same step and size there
/// (`VICTORY_WINDOW_JUMPS=1`, with `VICTORY_INDIRECT_WINDOW=1`; off by
/// default). The title's mesh records in a frame of the prison interior
/// (run fcap3, frame 1300) are not all walked: of 5,065 indirect records,
/// 2,446 were clamped, 963 of them dispatches (never in a window), and
/// 1,100 records that jumped more than 256 bytes ahead of the window or
/// went back before it, each clamped alone and the next one in a window
/// of 16 again. Simulated on that frame's listing of commands, jumps
/// clamp 2,241 (8% fewer passes, each between draws). Off by default: what a window
/// clamps ahead charges the list's budget when it is clamped
/// ([`crate::indirect::bound_ahead`]), and more windows clamp more slots
/// the title did not fill.
fn window_jumps() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_WINDOW_JUMPS").as_deref() == Ok("1"))
}

/// Whether indirect draws that read record after record of one argument
/// buffer are clamped a window at a time (`VICTORY_INDIRECT_WINDOW=1`; off
/// by default).
///
/// The title issues its mesh draws one record per call, each from the next
/// slot of the same argument buffer: 3,460 a frame in gameplay, and before
/// each our clamp ran as a compute dispatch of its own between two waits,
/// so the card went from drawing to compute and back for every record. In
/// the timing run of the lit scene (run 79) a shadow draw of next to
/// nothing cost 14-16 microseconds, 4,126 records a frame.
///
/// With the switch, when a draw asks for a record a short step after the
/// one drawn before, the clamp takes that record and the ones that step
/// apart after it (16, then twice as many each time, [`WINDOW_MOST`] at
/// most, never past the buffer) into
/// the list's scratch buffer in one pass, and the draws that follow read
/// their record there with no pass of ours, until one of these: a compute
/// dispatch, an indirect call with a count buffer or more than one record,
/// a draw (direct or indirect) whose shaders can store to buffers, a record
/// outside the window, another host list.
///
/// The step is the one the title is seen to take, not the stride its
/// command signature names: it draws one record a call, for which the
/// stride means nothing, and the title names 12 bytes (the three
/// words of a mesh dispatch) for records it keeps 32 bytes apart (2,173 of
/// a frame's 3,349 mesh records in run 87's listed frame; 283 are 16
/// apart, which ends a window). Walked by the named stride the window
/// never opened: run 87, with the switch, still clamped 5,068 records a
/// frame one at a time.
///
/// What it costs the guard against garbage records: nothing against a
/// hang (every record is bounded as before and charged to the list's
/// budget as before), but the budget is charged when a window is clamped,
/// so also for records of the window's tail that are never drawn. Those
/// hold garbage in this title (slots of all ones: run 93 spent lists'
/// budgets on them and emptied the draws after), so in a window a record
/// that asks for more than can run is left empty and charges nothing
/// (`crate::indirect::bound_ahead`); a tail record that looks real is
/// charged what it asks, a few thousand of 2^27. And arguments the title's CPU side changes are seen as
/// before, at the next submission.
fn windows() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_INDIRECT_WINDOW").is_some_and(|v| v == "1"))
}

/// What one title list has set, and what its host list was last given.
#[derive(Default)]
pub(crate) struct State {
    pipeline: usize,
    /// View heap, sampler heap.
    heaps: [usize; 2],
    graphics: Vec<Root>,
    compute: Vec<Root>,
    /// The title's graphics and compute root signatures
    /// ([`State::set_root_signature`]).
    title_roots: [usize; 2],
    vertex: [VertexView; 32],
    index: IndexView,
    /// Bound render target and depth resources, for their host states.
    targets: Vec<usize>,
    /// The bound render targets by the title's slot, with their views
    /// (diagnostics: `crate::draw_probe`; [`State::targets`] leaves out
    /// slots without a host copy).
    #[cfg(feature = "diagnostics")]
    probe_slots: Vec<crate::draw_probe::Slot>,
    /// Upload mappings of dynamic pre-skin constants, by title heap and
    /// host descriptor byte offset. Reused tables use the same mapping.
    preskin_constants: std::collections::HashMap<(u64, u32), usize>,
    preskin_bound: Option<usize>,
    depth: usize,
    /// The host state the bound depth view needs ([`depth_state`]).
    depth_state: u32,
    /// The bound depth view's description (none: all of mip 0).
    depth_desc: Option<D3D12_DEPTH_STENCIL_VIEW_DESC>,
    /// The draw being bound: what its pixel program reads as
    /// `victory_shader::emit::USER_DEPTH_VIEW` and `USER_DEPTH_FAIL`
    /// ([`State::depth_guard_words`]; 0, 0: no depth test before its memory
    /// writes).
    depth_guard: (u32, u32),
    /// What the draw being bound got, if its pixel program is one the
    /// console runs only for samples that passed the depth test and that
    /// writes memory: counted once the draw is prepared
    /// ([`DEPTH_GUARD_DRAWS`]).
    depth_guard_outcome: Option<GuardOutcome>,
    /// The dispatch being bound, if its program is the spliced probe
    /// tracer: per top level `k` the host's, looked up once
    /// (`crate::host_rt_probes::bind`), both its root SRV `t<SLOT_TLAS + k>`
    /// and what it reads as `victory_shader::emit::USER_HOST_TLAS + k`
    /// (1 with one); looked up only by [`State::host_word`], so the frame
    /// listing shows what the dispatch got.
    host_tlas: [Option<u64>; victory_shader::emit::HOST_TLAS_VIEWS as usize],
    /// Whether a view of it named a structure and was given none
    /// (diagnostics: `crate::host_rt_light`).
    #[cfg(feature = "diagnostics")]
    host_tlas_short: bool,
    /// The title's primitive topology (the host's may differ).
    topology: u32,
    /// What the title set that goes straight onto the host list, kept for
    /// the host list that continues this one after a cut ([`State::replay`]):
    /// whether a topology was set, the render target and depth handles, the
    /// viewports, the scissors, the blend factor and the stencil reference.
    topology_set: bool,
    target_handles: Vec<u64>,
    depth_handle: u64,
    targets_set: bool,
    viewports: Vec<D3D12_VIEWPORT>,
    scissors: Vec<RECT>,
    blend: Option<[f32; 4]>,
    stencil: Option<u32>,
    depth_bounds: Option<[f32; 2]>,
    /// The indirect records clamped last, if later draws may still read
    /// them ([`windows`]).
    window: Option<Window>,
    /// The segment of indirect records read since the last command that
    /// may write buffers, if one was read: the title address of its first
    /// record, and how many it read (`crate::indirect::segment_cuts`).
    segment: Option<(u64, u32)>,
    /// What the host list has: pipeline, root signature, heaps.
    host_pipeline: usize,
    /// Graphics, compute.
    host_roots: [usize; 2],
    host_heaps: [usize; 2],
    /// Tables made afresh in this list: (table, slot count, contents) → first
    /// dynamic slot.
    fresh_tables: std::collections::HashMap<(u64, u32, u64), u32>,
    /// The tables of the last bind made afresh: title table, first dynamic
    /// slot, slot count (diagnostics: the slot a view of them is read
    /// through, [`State::card_copy`]).
    #[cfg(feature = "diagnostics")]
    bound_fresh: Vec<(u64, u32, u32)>,
    /// The dynamic slots the list holds: title heap, first, count; given
    /// back when the list has run, is reset or released.
    dynamic: Vec<(usize, u32, u32)>,
    /// Root SRVs bound as one-view tables in this list: (title heap, title
    /// address; 0 for none) → dynamic slot, and the host copy the slot
    /// shows: later draws of the list bring that one up to date, whatever
    /// copy the address would find by then (`shadow.rs` `tails`).
    root_srv_slots: std::collections::HashMap<(usize, u64), RootSlot>,
    /// Root UAVs bound as one-view tables in this list, likewise.
    root_uav_slots: std::collections::HashMap<(usize, u64), RootSlot>,
    /// Views of depth targets made in this list for the depth test before
    /// memory writes ([`State::depth_guard_words`]): (title heap, host texture)
    /// → dynamic slot (none: the host could not make the view).
    depth_guard_slots: std::collections::HashMap<(usize, usize), Option<u32>>,
    /// The list ran and its dynamic slots were given back.
    tables_gone: bool,
}

impl Drop for State {
    fn drop(&mut self) {
        for &(heap, first, n) in &self.dynamic {
            crate::descriptor::release_dynamic(heap, first, n);
        }
    }
}

impl State {
    /// The list's submission has run (submissions are waited for): the
    /// dynamic slots its tables were made in are given back, not kept
    /// until the title resets the list. A frame of the opening cutscene
    /// asks for 12,500 tables; held until the resets they ran the 131,072
    /// slots out, and up to 4,900 draws a frame went without their tables.
    /// shortcut: a list the title runs a second time without a reset then
    /// reads slots others may have taken (logged once).
    pub(crate) fn tables_done(&mut self) {
        if self.tables_gone && self.dynamic.is_empty() {
            return;
        }
        if self.tables_gone {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| tracing::warn!("a list ran again after its descriptor tables were given back"));
        }
        for (heap, first, n) in self.dynamic.drain(..) {
            crate::descriptor::release_dynamic(heap, first, n);
        }
        self.fresh_tables.clear();
        self.preskin_constants.clear();
        self.preskin_bound = None;
        self.root_srv_slots.clear();
        self.root_uav_slots.clear();
        self.depth_guard_slots.clear();
        self.tables_gone = true;
    }
}

/// An experiment on the title's scissor rectangles (`VICTORY_SCISSOR_TEST=full`):
/// they are all widened to the whole target. The title's room at
/// the start of the prologue lost its walls in five runs of seven, and in
/// those runs the player's body and the world outside were cut by one
/// rectangle around the window (run 85, frame 2046): one run with this on
/// says whether the walls are drawn and cut away by such a rectangle, or
/// not drawn at all. Off by default: a rectangle the title sets is part of
/// its picture.
fn scissor_test() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_SCISSOR_TEST").as_deref() == Ok("full"))
}

/// `VICTORY_ROOT_INVALIDATE=1`: a root signature change clears the root
/// arguments of the old one ([`State::set_root_signature`]).
fn root_invalidate() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_ROOT_INVALIDATE").as_deref() == Ok("1"))
}

/// An experiment on mesh draws (`VICTORY_MESH_TEST`): 1 for `skip` (none
/// is issued), 2 for `scissor` (each runs its shaders but rasterises one
/// pixel), 0 otherwise. It tells a card hung by a mesh shader from one hung
/// by what the shader's triangles cover.
fn mesh_test() -> u8 {
    static ON: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *ON.get_or_init(|| match std::env::var("VICTORY_MESH_TEST").as_deref() {
        Ok("skip") => 1,
        Ok("scissor") => 2,
        _ => 0,
    })
}

/// `VICTORY_MESH_TEST=keep:<hex digits>[:<hex digits>]`: only the mesh
/// draws whose mesh shader's hash ends in one of the first digits (and
/// whose digit before it is one of the second, if given) are issued: a
/// search for the shaders that stop the card.
fn mesh_kept(pipeline: usize) -> bool {
    static KEEP: std::sync::OnceLock<Option<(String, String)>> = std::sync::OnceLock::new();
    let Some((last, before)) = KEEP.get_or_init(|| {
        let value = std::env::var("VICTORY_MESH_TEST").ok()?;
        let mut parts = value.strip_prefix("keep:")?.split(':');
        Some((parts.next()?.to_owned(), parts.next().unwrap_or("").to_owned()))
    }) else {
        return true;
    };
    let Some(p) = crate::pipeline::host_pipeline(pipeline as This) else {
        return true;
    };
    let Some(at) = p.name.find("mesh ") else {
        return true;
    };
    let hash = p.name[at + 5..].as_bytes();
    if hash.len() < 16 {
        return true;
    }
    last.as_bytes().contains(&hash[15]) && (before.is_empty() || before.as_bytes().contains(&hash[14]))
}

/// Draws recorded on the host GPU since the last frame line.
static DRAWN: AtomicU64 = AtomicU64::new(0);

/// Draws run on the host so far.
pub(crate) fn drawn() -> u64 {
    DRAWN.load(Ordering::Relaxed)
}

/// The draws traced since the last present (diagnostics builds, with
/// debug logging for this module): logged when the frame comes out black.
#[cfg(feature = "diagnostics")]
static FRAME: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());

/// The draws traced since the last call.
#[cfg(feature = "diagnostics")]
pub(crate) fn take_frame() -> Vec<String> {
    std::mem::take(&mut *FRAME.lock().unwrap_or_else(|e| e.into_inner()))
}

/// Draws, mesh dispatches and dispatches recorded but not run on the host
/// (no host pipeline) since the last call.
pub(crate) fn take_dropped() -> u64 {
    DROPPED.swap(0, Ordering::Relaxed)
}

/// The title's direct dispatches and mesh dispatches with a zero or
/// out-of-range group count as sent (a mesh dispatch as x by 1 by 1), by
/// kind, as [`unfit`] says. D3D12 runs no group for a zero count: with
/// `crate::indirect::launch_guard` (the default) such a launch is not sent
/// to the driver, which runs the same nothing. Out of range (past 65,535
/// groups a dimension, and for a mesh dispatch past 2^22 groups in all:
/// D3D12's `D3D12_CS_DISPATCH_MAX_THREAD_GROUPS_PER_DIMENSION`,
/// `D3D12_MS_DISPATCH_MAX_THREAD_GROUPS_PER_GRID`) is only counted and sent
/// as before: vkd3d-proton passes such a dispatch on purpose (native
/// drivers run it), and dropping it would drop work.
pub(crate) const UNFIT_NOTES: [&str; 4] = [
    "direct dispatches with a zero group count",
    "direct dispatches past 65535 groups a dimension",
    "direct mesh dispatches with a zero group count",
    "direct mesh dispatches past 65535 groups a dimension or 2^22 in all",
];

static UNFIT: [AtomicU64; UNFIT_NOTES.len()] = [const { AtomicU64::new(0) }; UNFIT_NOTES.len()];

/// [`UNFIT_NOTES`]' counts since the last call.
pub(crate) fn take_unfit() -> [u64; UNFIT_NOTES.len()] {
    UNFIT.each_ref().map(|n| n.swap(0, Ordering::Relaxed))
}

/// Which of [`UNFIT_NOTES`] a direct launch of `groups` is (a mesh
/// dispatch or a dispatch), none if the driver may be handed it.
pub(crate) fn unfit(groups: [u32; 3], mesh: bool) -> Option<usize> {
    let base = if mesh { 2 } else { 0 };
    if groups.contains(&0) {
        return Some(base);
    }
    let all: u64 = groups.iter().map(|&g| u64::from(g)).product();
    if groups.iter().any(|&g| g > 65535) || (mesh && all > 1 << 22) {
        return Some(base + 1);
    }
    None
}

/// Whether a direct launch [`unfit`] for `why` goes to the driver with the
/// launch guard on or off: only one with a zero count is held back, and
/// only with the guard.
pub(crate) fn unfit_sent(why: Option<usize>, guard: bool) -> bool {
    match why {
        Some(0 | 2) => !guard,
        _ => true,
    }
}

/// Whether a direct launch of `groups` (as sent) goes to the driver:
/// counted if it is [`unfit`], then as [`unfit_sent`] says.
fn launch_sent(groups: [u32; 3], mesh: bool) -> bool {
    let why = unfit(groups, mesh);
    if let Some(why) = why {
        UNFIT[why].fetch_add(1, Ordering::Relaxed);
    }
    unfit_sent(why, crate::indirect::launch_guard())
}

/// A root SRV's dynamic slot in a list, and the host copy it shows.
type RootSlot = (u32, Option<std::sync::Arc<crate::shadow::Shadow>>);

/// Buffer views of the heap whose slot showed another host buffer than
/// the copy the pass brought up to date for them, since the start
/// (diagnostics; for the memory line). It stays 0 while the pass and the
/// slots agree; with `VICTORY_VIEW_EXTENT=0` it counts the views that were
/// read stale.
#[cfg(feature = "diagnostics")]
pub(crate) static HEAP_VIEWS_ELSEWHERE: AtomicU64 = AtomicU64::new(0);
/// Passes over the view heap's buffer views for shaders that pick them by
/// index ([`State::heap_buffers`]), and the microseconds they took.
pub(crate) static HEAP_BUFFER_PASSES: AtomicU64 = AtomicU64::new(0);
pub(crate) static HEAP_BUFFER_MICROS: AtomicU64 = AtomicU64::new(0);

/// Whether the pass over a view heap's buffer views for shaders that pick
/// them by index ([`State::heap_buffers`]) keeps its state with the host
/// heap ([`HeapScope`]), and a list asks for it once per heap (keyed by
/// the heap's table of strides, [`heap_list_key`]) rather than once.
/// `VICTORY_HEAP_SCOPE=0` puts back one state for the whole process: one
/// pass a frame for whichever heap asked first (a second view heap bound
/// in the frame got none), one ask per list (a list that bound a second
/// heap neither brought that heap's buffers up to date nor held its
/// table), and the kept ranges by the host heap's address (a heap made
/// where a freed one was took the freed one's ranges until its next full
/// look, up to 15 passes later). On by default.
pub(crate) fn heap_scope() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_HEAP_SCOPE").as_deref() != Ok("0"))
}

/// The key under which a list asks for the pass over the view heap whose
/// table of strides is at GPU address `table`: odd, so apart from the
/// resources lists key by their (aligned) addresses. The list holds the
/// table from its first ask on ([`HostList::keep`]), so no other heap's
/// table takes that address while the key is in the list.
fn heap_list_key(table: u64) -> usize {
    table as usize | 1
}

/// Which list takes the slots made at the title's write
/// ([`drain_at_once`]).
#[derive(Clone, Copy, PartialEq, Eq)]
enum Drain {
    /// The frame's pass list: its spans cover them.
    Pass,
    /// Another list, at its first ask for the heap.
    First,
    /// A list at a later picking draw (it asked for the heap before).
    Later,
}

/// `VICTORY_SLOT_NOW` (`crate::slot_now`): `list` takes `host`'s title
/// slots made at the title's write since a list last took them. The pass
/// list leaves them to the pass: every slot written before the pass's take
/// of the heap's changed slots is among them (`HostHeap::note_buffer` runs
/// before the slot is put), so its spans hold their ranges; another list
/// brings each range up to date when it is submitted, on the copy the slot
/// shows (`crate::descriptor::host::buffer_copy`, as the pass finds it). A
/// slot written or made again since is the writer's or the pass's. At the
/// list's step its taken slots stop waiting (`crate::slot_now::submitted`).
/// shortcut: with `VICTORY_UNWATCHED_FRAMES` above 1 the pass skips a copy
/// that is not write-watched in some frames, and a range taken by the pass
/// list on one is then seen at a later pass.
fn drain_at_once(list: &HostList, heap: &crate::descriptor::Heap, host: &crate::descriptor::host::HostHeap, how: Drain) {
    use crate::slot_now::*;
    let pending = host.at_once();
    let slots = pending.take();
    if slots.is_empty() && how == Drain::Later {
        return;
    }
    let started = std::time::Instant::now();
    let mut taken = slots.len() as u64;
    if how == Drain::Pass {
        count(COVERED, taken);
    } else {
        let (mut ranges, mut bytes, mut gone, mut elsewhere, mut unwatched, mut unwatched_bytes) = (0, 0, 0, 0, 0, 0);
        #[cfg(feature = "diagnostics")]
        let (mut unlooked, mut unlooked_blocks) = (0, 0);
        for index in slots {
            let view = heap.handle(index).and_then(|handle| host.made_view(index, handle));
            let Some((shadow, address, len)) = view.as_ref().and_then(crate::descriptor::host::buffer_copy) else {
                gone += 1;
                continue;
            };
            if host.shows(index, &shadow.buffer) == Some(false) {
                elsewhere += 1;
            }
            // Copied whole each time (`Shadow::unwatched`).
            if shadow.unwatched() {
                unwatched += 1;
                unwatched_bytes += len;
            }
            // Diagnostics (`VICTORY_GEO_CHECK`): blocks the check's looks
            // do not follow.
            #[cfg(feature = "diagnostics")]
            if let Some(n) = crate::geo_lag::outside_pass(std::ptr::from_ref(host) as usize, address, address + len)
                && n > 0
            {
                unlooked += 1;
                unlooked_blocks += n;
            }
            shadow.refresh(list, address, len);
            ranges += 1;
            bytes += len;
        }
        pending.gone(gone);
        taken -= gone;
        count(DRAINED, ranges);
        if how == Drain::Later {
            count(DRAINED_LATER, ranges);
        }
        count(DRAINED_BYTES, bytes);
        count(DRAIN_GONE, gone);
        count(DRAIN_ELSEWHERE, elsewhere);
        count(DRAIN_UNWATCHED, unwatched);
        count(DRAIN_UNWATCHED_BYTES, unwatched_bytes);
        #[cfg(feature = "diagnostics")]
        {
            count(DRAIN_UNLOOKED, unlooked);
            count(DRAIN_UNLOOKED_BLOCKS, unlooked_blocks);
        }
    }
    // A later draw's take adds no list to the count.
    if how != Drain::Later || taken > 0 {
        let step = Step::new(pending.clone(), taken, how != Drain::Later, how == Drain::Pass);
        list.defer_host(move || step.run());
    }
    count(DRAIN_NS, started.elapsed().as_nanos() as u64);
}

/// Whether the pass whose last frame is kept in `last` runs in `frame`:
/// the first ask of each frame does.
fn claim_frame(last: &AtomicU64, frame: u64) -> bool {
    last.swap(frame, Ordering::Relaxed) != frame
}

/// Whether the copy numbered `id`, which is not write-watched, is
/// refreshed whole in `frame`: once every `every` frames
/// (`VICTORY_UNWATCHED_FRAMES`). `whole` holds each such copy's frame of
/// its last refresh.
fn unwatched_due(whole: &mut std::collections::HashMap<u64, u64>, id: u64, frame: u64, every: u64) -> bool {
    match whole.get(&id) {
        Some(&last) if frame < last.saturating_add(every) => false,
        _ => {
            whole.insert(id, frame);
            true
        }
    }
}

/// What the pass over a view heap's buffer views keeps from pass to pass
/// ([`State::heap_buffers`]). `T` is the host copy (generic for the tests).
pub(crate) struct BufferSweep<T = std::sync::Arc<crate::shadow::Shadow>> {
    /// Passes made: the first and every 16th look at all slots.
    passes: u64,
    /// By title slot: the host copy its buffer view reads, and the range.
    ranges: std::collections::HashMap<u32, (T, u64, u64)>,
    /// Copies that are not write-watched, by number: the frame of their
    /// last refresh by this heap's pass ([`unwatched_due`]).
    whole: std::collections::HashMap<u64, u64>,
}

impl<T> Default for BufferSweep<T> {
    fn default() -> Self {
        BufferSweep { passes: 0, ranges: Default::default(), whole: Default::default() }
    }
}

impl<T> BufferSweep<T> {
    /// The slots this pass looks at: on the first pass and every 16th all
    /// of them (`all`), with the kept ranges cleared, because a view of a
    /// released resource goes stale without a write; otherwise the ones
    /// written since the last pass (`changed`).
    fn slots(&mut self, changed: Vec<u32>, all: impl FnOnce() -> Vec<u32>) -> Vec<u32> {
        let slots = if self.passes.is_multiple_of(16) {
            self.ranges.clear();
            all()
        } else {
            changed
        };
        self.passes += 1;
        slots
    }

    /// Forgets the unwatched copies no longer kept from a refresh at
    /// `frame` or later ([`unwatched_due`] would refresh them anyway).
    fn forget_due(&mut self, frame: u64, every: u64) {
        self.whole.retain(|_, last| frame < last.saturating_add(every));
    }
}

/// The pass's state for one host view heap, held by it
/// ([`crate::descriptor::host::HostHeap`]) while [`heap_scope`] is on: a
/// heap made where a freed one was starts afresh, and every view heap
/// asked for in a frame gets its own pass.
pub(crate) struct HeapScope {
    /// The frame of the heap's last pass (`u64::MAX`: none yet).
    frame: AtomicU64,
    sweep: std::sync::Mutex<BufferSweep>,
}

impl Default for HeapScope {
    fn default() -> Self {
        HeapScope { frame: AtomicU64::new(u64::MAX), sweep: Default::default() }
    }
}

/// Distinct keys seen per frame (diagnostics): how many view heaps lists
/// bind in one frame, and how many shaders that pick buffers by index ask
/// the pass for.
#[cfg(any(test, feature = "diagnostics"))]
pub(crate) struct PerFrame {
    frame: u64,
    keys: Vec<usize>,
    /// Over the frames closed since the last [`PerFrame::take`]: how many
    /// noted a key, the keys summed, and the most in one frame.
    closed: [u64; 3],
}

#[cfg(any(test, feature = "diagnostics"))]
impl PerFrame {
    pub(crate) const fn new() -> Self {
        PerFrame { frame: 0, keys: Vec::new(), closed: [0; 3] }
    }

    /// Notes `key` in `frame`, and returns how many distinct keys that
    /// frame has noted so far. A later frame closes the one before; a key
    /// noted late for an earlier frame counts in the current one.
    pub(crate) fn note(&mut self, frame: u64, key: usize) -> usize {
        if frame > self.frame {
            self.close();
            self.frame = frame;
        }
        if !self.keys.contains(&key) {
            self.keys.push(key);
        }
        self.keys.len()
    }

    fn close(&mut self) {
        let n = self.keys.len() as u64;
        if n > 0 {
            self.closed[0] += 1;
            self.closed[1] += n;
            self.closed[2] = self.closed[2].max(n);
        }
        self.keys.clear();
    }

    /// The closed frames' counts since the last call: frames, keys summed,
    /// most in one frame.
    pub(crate) fn take(&mut self) -> [u64; 3] {
        std::mem::take(&mut self.closed)
    }
}

/// Distinct non-sampler view heaps per frame (diagnostics): `[0]` set on
/// lists (`SetDescriptorHeaps`), `[1]` asked for the pass over their
/// buffer views ([`State::heap_buffers`]).
#[cfg(feature = "diagnostics")]
pub(crate) static VIEW_HEAPS: [std::sync::Mutex<PerFrame>; 2] =
    [const { std::sync::Mutex::new(PerFrame::new()) }; 2];

/// Notes view heap `key` in list `which` of [`VIEW_HEAPS`]; the first frame
/// with more than one is logged once.
#[cfg(feature = "diagnostics")]
fn note_view_heap(which: usize, key: usize) {
    let frame = crate::frame::current();
    let n = VIEW_HEAPS[which].lock().unwrap_or_else(|e| e.into_inner()).note(frame, key);
    static LOGGED: [std::sync::atomic::AtomicBool; 2] = [const { std::sync::atomic::AtomicBool::new(false) }; 2];
    if n > 1 && !LOGGED[which].swap(true, Ordering::Relaxed) {
        tracing::info!(
            frame,
            heaps = n,
            scoped = heap_scope(),
            "more than one view heap {} in a frame (with VICTORY_HEAP_SCOPE on each gets its own pass over its buffer views)",
            if which == 0 { "set on lists" } else { "asked for by shaders that pick buffers by index" }
        );
    }
}

/// The line on view heaps per frame since the last (diagnostics), if any
/// were noted.
#[cfg(feature = "diagnostics")]
pub(crate) fn view_heaps_line() -> Option<String> {
    let [set, asked] =
        [0, 1].map(|i| VIEW_HEAPS[i].lock().unwrap_or_else(|e| e.into_inner()).take());
    if set[0] == 0 && asked[0] == 0 {
        return None;
    }
    let mean = |c: [u64; 3]| c[1] as f64 / c[0].max(1) as f64;
    Some(format!(
        "view heaps per frame since the last such line: {:.2} set on lists (at most {}, over {} frames), {:.2} asked \
         for by shaders that pick buffers by index (at most {}, over {} frames); VICTORY_HEAP_SCOPE {}",
        mean(set),
        set[2],
        set[0],
        mean(asked),
        asked[2],
        asked[0],
        if heap_scope() { "on" } else { "off" }
    ))
}
/// Textures brought up to date for shaders that pick them by index
/// ([`State::heap_textures`]), the bytes of their memory, and the slots
/// still waiting.
pub(crate) static HEAP_TEXTURES: AtomicU64 = AtomicU64::new(0);
pub(crate) static HEAP_TEXTURE_BYTES: AtomicU64 = AtomicU64::new(0);
pub(crate) static HEAP_TEXTURES_WAITING: AtomicU64 = AtomicU64::new(0);
/// Passes that made no texture because the card had no room
/// (`crate::resource::room`), for the memory line.
pub(crate) static HEAP_TEXTURES_FULL: AtomicU64 = AtomicU64::new(0);
/// Slots a replay's pass left null: their placed texture has no snapshot
/// and no recorded page (`replay::placed_wanted`).
#[cfg(feature = "diagnostics")]
pub(crate) static HEAP_TEXTURES_UNWANTED: AtomicU64 = AtomicU64::new(0);
/// Looks of a replay's pass at slots whose texture the cap on texture
/// memory refused a host copy, kept due (`replay::keep_refused`).
#[cfg(feature = "diagnostics")]
pub(crate) static HEAP_TEXTURES_CAPPED: AtomicU64 = AtomicU64::new(0);

/// Whether the pass found a slot's texture refused at the cap: the title
/// fills it (its contents come from title memory) and it has no host copy
/// after the pass asked for one. Any other texture without a title fill
/// is the host's own (a target, depth or unordered access texture).
#[cfg(feature = "diagnostics")]
fn refused_at_cap(has_host_copy: bool, title_fills: bool) -> bool {
    !has_host_copy && title_fills
}

/// Frames after a whole upload of a texture picked by index at which its
/// memory is looked at again, each counted from the look before.
pub(crate) const RECHECK_FRAMES: [u64; 5] = [4, 12, 40, 120, 400];

/// Looks at uploaded textures picked by index that found the memory as it
/// was, and that found it changed (uploaded again), since the start.
pub(crate) static HEAP_TEXTURES_RECHECKED: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];

/// Uploads of textures already on the card made while it had no room for
/// new ones, since the start.
pub(crate) static HEAP_TEXTURES_REUPLOADED_FULL: AtomicU64 = AtomicU64::new(0);
/// Textures picked by index made small for want of room
/// (`crate::resource::small_px`).
pub(crate) static HEAP_TEXTURES_SMALL: AtomicU64 = AtomicU64::new(0);

/// Whether the pass over textures picked by index would bring `view` up
/// to date: a texture the title placed in memory, or a texture object the
/// title fills (one the host renders to or writes holds the host's own
/// contents, and the pass only takes its slot out of the queue). For the
/// null slots seen read that are put in the queue
/// (`HostHeap::texture_slots_seen`), so that none is put in only to be
/// taken out again every frame.
fn uploads(view: &View) -> bool {
    let uploads = match view {
        &View::Shader(object, _) => {
            crate::descriptor::host::is_texture_view(view) && crate::resource::title_fills(object as This)
        }
        _ => crate::descriptor::host::is_texture_view(view),
    };
    // Nor a texture a replay holds nothing of, which the pass leaves null
    // and takes out (`crate::replay::placed_wanted`, `object_wanted`): put
    // in again at every frame, the first of the newest read back's slots
    // took the frame's share (`SEEN_QUEUED_MAX`) every frame, and the null
    // slots past them were never put in, in the replays stage D is
    // measured with.
    #[cfg(feature = "diagnostics")]
    let uploads = uploads
        && match view {
            View::Placed(false, resource, desc) => {
                let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
                let len = crate::resource::placed_bytes(resource).unwrap_or(1);
                crate::replay::placed_wanted(address, resource, len)
            }
            &View::Shader(object, _) => crate::replay::object_wanted(object as This),
            _ => true,
        };
    uploads
}

/// The bytes a new host copy of the texture of title slot `index` of
/// `heap` would take on the card, about (its title memory's; at least 1):
/// what making room for it asks (`crate::room`). `None`: it has a host
/// copy alive (another slot shows it, say), and uploading it takes no more.
fn due_bytes(heap: &crate::descriptor::Heap, index: u32) -> Option<u64> {
    let (texture, bytes) = match heap.handle(index).and_then(crate::descriptor::view) {
        Some(View::Placed(_, resource, desc)) => {
            let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
            (crate::resource::placed_known(address, &resource), crate::resource::placed_bytes(&resource))
        }
        Some(View::Shader(object, _)) => (Some(object as This), crate::resource::texture_bytes(object as This)),
        _ => (None, None),
    };
    if texture.and_then(crate::resource::copy_state).is_some_and(|(state, ..)| state == 2) {
        return None;
    }
    Some(bytes.unwrap_or(0).max(1))
}

/// The bytes the texture slot `index` of `heap` shows would take made
/// small (`crate::resource::small_px`); `None` if it may not be made so
/// or already has a host copy.
fn small_due_bytes(heap: &crate::descriptor::Heap, index: u32) -> Option<u64> {
    match heap.handle(index).and_then(crate::descriptor::view) {
        Some(View::Placed(_, resource, desc)) => {
            let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
            match crate::resource::placed_known(address, &resource) {
                Some(texture) => crate::resource::small_bytes_object(texture),
                None => crate::resource::small_bytes_placed(&resource),
            }
        }
        Some(View::Shader(object, _)) => crate::resource::small_bytes_object(object as This),
        _ => None,
    }
}

/// `VICTORY_TEXTURE_SMALL_MB`: how far over the room line copies made
/// small may take the card, in MiB (256 unless set). Within the budget
/// the line is a share of (90 percent of 5.7 GB on Series S: 575 MB
/// above it), so the card's cap is never passed.
fn small_allowance() -> u64 {
    static MB: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MB.get_or_init(|| {
        std::env::var("VICTORY_TEXTURE_SMALL_MB").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(256)
    }) << 20
}

/// Whether a copy made small of `bytes` fits in what is `left` under the
/// room line and then the `extra` over it it may take; if so they are
/// taken, from `left` first.
/// Whether only refusals of slots that could have been made small count
/// towards the pass's stop at 256 refusals
/// (`VICTORY_TEXTURE_REFUSED_BREAK=small`; off unless set): tiny textures
/// and others that cannot be made small (most refusals around the diner
/// cutscene, 8-137 KB each) then do not end a pass before it reaches a
/// face that could be.
fn refused_break_small() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TEXTURE_REFUSED_BREAK").is_some_and(|v| v == "small"))
}

/// `keep` bytes of `extra` are left for others: a slot not seen read may
/// not take the half of it slots seen read have
/// (`crate::feedback::seen_size`).
fn fits_small_keeping(left: &mut u64, extra: &mut u64, bytes: u64, keep: u64) -> bool {
    if bytes > left.saturating_add(extra.saturating_sub(keep)) {
        return false;
    }
    let under = bytes.min(*left);
    *left -= under;
    *extra -= bytes - under;
    true
}

/// Texture feedback's upgrade (`crate::feedback::seen_upgrade`): of the
/// slots of the newest read back seen read within
/// `crate::feedback::seen_frames`, the title textures whose host copy is
/// made small and may be made whole (`crate::resource::small_copy`; a
/// placed texture only with all its memory mapped), none already under
/// way, as many as fit in `left` (taken from it), at most
/// `crate::feedback::UPGRADE_MOST`: each with its small copy's host texture.
fn upgrades(heap: &crate::descriptor::Heap, left: &mut u64) -> Vec<(This, usize)> {
    let frames = crate::feedback::seen_frames();
    let mut chosen: Vec<(This, usize)> = Vec::new();
    for index in crate::feedback::recent() {
        if chosen.len() >= crate::feedback::UPGRADE_MOST || *left == 0 {
            break;
        }
        if !crate::feedback::sampled_within(index, frames) {
            continue;
        }
        let texture = match heap.handle(index).and_then(crate::descriptor::view) {
            Some(View::Placed(false, resource, desc)) => {
                let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
                let len = crate::resource::placed_bytes(&resource).unwrap_or(u64::MAX);
                if crate::texture::mapped_bytes(address as *const u8, len as usize) < len {
                    continue;
                }
                crate::resource::placed_known(address, &resource)
            }
            Some(View::Shader(object, _)) => Some(object as This),
            _ => None,
        };
        let Some(texture) = texture else { continue };
        if chosen.iter().any(|&(t, _)| t == texture) || crate::descriptor::host::HostHeap::upgrading(texture) {
            continue;
        }
        let Some((small, bytes)) = crate::resource::small_copy(texture) else { continue };
        if crate::room::fits(left, bytes) {
            chosen.push((texture, small));
        }
    }
    chosen
}

/// Blank sources (`crate::relook`), at the first pass of a frame: the
/// looks at slots called done (`VICTORY_TEXTURE_DONE_LOOKS`, the census
/// `VICTORY_TEXTURE_STALE_CENSUS`; unless `full`, the pass's bytes spent
/// already), and every 128 frames the queue's blank slots for the line.
/// Returns the bytes the looks read, which the pass counts as its own.
fn relook_frame(
    heap: &crate::descriptor::Heap,
    host: &crate::descriptor::host::HostHeap,
    frame: u64,
    full: bool,
) -> u64 {
    static FRAME: AtomicU64 = AtomicU64::new(u64::MAX);
    // The ring holds one host heap's slots (slot numbers are per heap): the
    // first pass of a frame over that heap looks.
    if !crate::relook::ring_heap(std::ptr::from_ref(host) as usize, false)
        || FRAME.swap(frame, Ordering::Relaxed) == frame
    {
        return 0;
    }
    // What slot `index`'s view shows now (a replay capture is not told of
    // the ring's views): where its memory starts, whose contents its
    // texture holds, and whether the memory it was uploaded from is all
    // mapped, asked as the pass asks before it reads (`mapped_bytes`).
    #[cfg(feature = "diagnostics")]
    let view = crate::descriptor::view_quiet;
    #[cfg(not(feature = "diagnostics"))]
    let view = crate::descriptor::view;
    let probe = |index: u32, e: &crate::relook::Entry| {
        let (at, texture) = match heap.handle(index).and_then(view) {
            Some(View::Placed(false, resource, desc)) => {
                let at = u64::from(desc[10]) | u64::from(desc[11]) << 32;
                (Some(at), crate::resource::placed_known(at, &resource).map(|t| t as usize))
            }
            Some(View::Shader(object, _)) => {
                let at = crate::resource::texture_span(object as This).map(|(at, _)| at as u64);
                (at, Some(object))
            }
            _ => (None, None),
        };
        // A copy on the GPU wrote it (`VICTORY_GPU_FILLED`: GPU-filled
        // now), or the host renders to it: never brought up to date from
        // title memory by the looks.
        crate::relook::classify(
            at,
            texture,
            e,
            &crate::texture::host_wrote,
            &|t| crate::resource::title_fills(t as This),
            &|at, len| crate::texture::mapped_bytes(at as *const u8, len as usize),
        )
    };
    let mut read = |e: &crate::relook::Entry, window: crate::relook::Window| match window {
        crate::relook::Window::Print => crate::texture::fingerprint_and_zeros(e.at, e.len),
        crate::relook::Window::Spot(spot) => (crate::relook::spot_print(e.at, e.len, spot), false),
    };
    // A find put back in the queue is one more find of the slot's for the
    // pop-out census's live class (`crate::popout::found_put_back`): a
    // change of the write it was called done as, not a title write.
    let mut again = |index: u32, e: &crate::relook::Entry, print: u64| {
        let write = host.texture_slot_again(index, frame, (e.at, e.len), print, e.uploaded);
        if let Some(write) = write
            && crate::popout::on()
        {
            let object = matches!(heap.handle(index).and_then(view), Some(View::Shader(..)));
            crate::popout::found_put_back(index, e.write, write, frame, object);
        }
        write.is_some()
    };
    let sampled = |index: u32| crate::feedback::sampled_within(index, crate::relook::SAMPLED_FRAMES);
    // `VICTORY_TEXTURE_SWAP`: a slot keeping its old copy is not read.
    let swapping = |index: u32| host.swap_pending(index);
    let bytes = if full {
        0
    } else {
        crate::relook::census_turn(frame, crate::relook::Hooks {
            queued: &|index| host.texture_slot_queued(index, frame),
            probe: &probe,
            sampled: &sampled,
            read: &mut read,
            again: &mut again,
            swapping: &swapping,
        })
    };
    static GAUGED: AtomicU64 = AtomicU64::new(0);
    if frame >= GAUGED.load(Ordering::Relaxed) {
        GAUGED.store(frame + 128, Ordering::Relaxed);
        let (now, past) = host.texture_slots_printed(crate::relook::BLANK, RECHECK_FRAMES.len() as u8);
        crate::relook::gauge(now, past);
    }
    bytes
}

/// Texture feedback's pass mark, once a frame (with
/// `VICTORY_TEXTURE_FEEDBACK` only): the slots of the newest read back
/// that are null, each with whether its texture has memory there to make
/// it from (a placed texture with any of its memory mapped; a texture
/// object), for `crate::feedback::track_null`.
fn seen_null(heap: &crate::descriptor::Heap, host: &crate::descriptor::host::HostHeap, frame: u64) {
    static FRAME: AtomicU64 = AtomicU64::new(u64::MAX);
    if !crate::feedback::on() || FRAME.swap(frame, Ordering::Relaxed) == frame {
        return;
    }
    let recent = crate::feedback::recent();
    // `VICTORY_TEXTURE_STANDIN`: slots showing a stand-in are not null;
    // they and the null ones by kind are counted for its line.
    let standin = crate::standin::on();
    let (mut placed, mut object) = (0, 0);
    let mut handles = Vec::new();
    let null: Vec<(u32, bool)> = host
        .null_among(&recent)
        .into_iter()
        .map(|index| {
            let handle = heap.handle(index);
            if standin && let Some(handle) = handle {
                handles.push(handle);
            }
            let there = match handle.and_then(crate::descriptor::view) {
                Some(View::Placed(false, resource, desc)) => {
                    placed += 1;
                    let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
                    let len = crate::resource::placed_bytes(&resource).unwrap_or(1);
                    crate::texture::mapped_bytes(address as *const u8, len as usize) > 0
                }
                Some(view) => {
                    object += 1;
                    uploads(&view)
                }
                None => false,
            };
            (index, there)
        })
        .collect();
    if standin {
        use crate::standin::{NULL_OBJECT, NULL_PLACED, SEEN_FRAMES, SEEN_SHOWING, count};
        count(SEEN_FRAMES, 1);
        count(SEEN_SHOWING, host.standins_among(&recent));
        count(NULL_PLACED, placed);
        count(NULL_OBJECT, object);
        crate::standin::seen_null(&handles, frame);
    }
    crate::feedback::track_null(frame, &null);
}

/// Whether a texture that has its host copy is still brought up to date
/// while the card has no room for new ones (`VICTORY_REUPLOAD_WHEN_FULL=0`:
/// no).
fn reupload_when_full() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_REUPLOAD_WHEN_FULL").is_none_or(|v| v != "0"))
}

/// Whether textures picked by index are looked at again after their upload
/// (`VICTORY_HEAP_RECHECK=0`: no).
fn heap_recheck() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_HEAP_RECHECK").is_none_or(|v| v != "0"))
}
/// Times a placed texture's slot was passed over because its memory is not
/// mapped.
pub(crate) static HEAP_TEXTURES_AWAY: AtomicU64 = AtomicU64::new(0);
/// Slots the pass found up to date already: their texture is uploaded by
/// the draws that read it through a table (it has a staging buffer).
pub(crate) static HEAP_TEXTURES_TABLED: AtomicU64 = AtomicU64::new(0);
/// The queue of textures picked by index at the last pass
/// (`TextureQueue::census`): slots in it, due, waiting for their memory,
/// uploaded in part, and the frames the oldest due one has waited.
/// Then the due ones by class (`crate::descriptor::host::DUE_CLASSES`), and
/// the frames the oldest due fresh one has waited since it was first due.
pub(crate) static HEAP_TEXTURES_QUEUE: [AtomicU64; 11] = [const { AtomicU64::new(0) }; 11];
/// Since the last five-second line, of the passes over textures picked by
/// index ([`HEAP_PASS_PASSES`] and on): passes; passes that refused slots
/// for want of room on the card, the slots refused, and passes that
/// stopped at 256 refusals; passes that stopped at their bytes or time
/// with due slots left; then by class (`DUE_CLASSES` each) slots handed
/// out, uploaded and refused; then first uploads by the frames since the
/// slot was first due (`crate::descriptor::host::wait_class`).
pub(crate) static HEAP_PASS: [AtomicU64; HEAP_PASS_WAITS + 4] = [const { AtomicU64::new(0) }; HEAP_PASS_WAITS + 4];
pub(crate) const HEAP_PASS_PASSES: usize = 0;
pub(crate) const HEAP_PASS_REFUSING: usize = 1;
pub(crate) const HEAP_PASS_REFUSED: usize = 2;
pub(crate) const HEAP_PASS_BROKE: usize = 3;
pub(crate) const HEAP_PASS_STOPPED: usize = 4;
pub(crate) const HEAP_PASS_SERVED: usize = 5;
pub(crate) const HEAP_PASS_UPLOADED: usize = HEAP_PASS_SERVED + crate::descriptor::host::DUE_CLASSES;
pub(crate) const HEAP_PASS_REFUSED_BY: usize = HEAP_PASS_UPLOADED + crate::descriptor::host::DUE_CLASSES;
pub(crate) const HEAP_PASS_WAITS: usize = HEAP_PASS_REFUSED_BY + crate::descriptor::host::DUE_CLASSES;
/// Since the last five-second line, with `VICTORY_TEXTURE_SAME`
/// (`crate::same`): slots served whose upload was left out as the bytes the
/// host copy holds. Not among the uploaded ([`HEAP_PASS_UPLOADED`],
/// [`HEAP_TEXTURES`]).
pub(crate) static HEAP_PASS_LEFT_OUT: AtomicU64 = AtomicU64::new(0);
/// Since the last five-second line, the slots of those handed out
/// ([`HEAP_PASS_SERVED`]) that were served ahead of their turn
/// (`VICTORY_TEXTURE_FIRST`, `crate::descriptor::host::TextureQueue`): they
/// count in their class as well.
pub(crate) static HEAP_PASS_FIRST: AtomicU64 = AtomicU64::new(0);
/// Since the last five-second line, texture feedback's slots served first
/// (`VICTORY_SEEN_FIRST`, `crate::descriptor::host::seen_first`): of the
/// slots handed out ahead of their turn ([`HEAP_PASS_FIRST`]) those the
/// shaders were seen reading; null slots seen read that were put in the
/// queue (`HostHeap::texture_slots_seen`); and of the first, those refused
/// all the same for want of room on the card.
pub(crate) static HEAP_PASS_SEEN: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
/// Since the start: looks at a slot uploaded in part that found no more of
/// its memory mapped; uploads of textures not all mapped; and of those,
/// the ones whose first page was not there (asked by the first page alone,
/// as before, they counted as not there at all).
pub(crate) static HEAP_TEXTURES_PARTLY: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
static DROPPED: AtomicU64 = AtomicU64::new(0);

/// Marks the last traced draw as not run on the host.
#[cfg(feature = "diagnostics")]
fn dropped(pipeline: usize) {
    crate::pipeline::note_drop(pipeline as This);
    if let Some(last) = FRAME.lock().unwrap_or_else(|e| e.into_inner()).last_mut() {
        last.push_str(" DROPPED");
    }
}

/// Dispatches run on the host so far.
static DISPATCHED: AtomicU64 = AtomicU64::new(0);

pub(crate) fn dispatched() -> u64 {
    DISPATCHED.load(Ordering::Relaxed)
}

/// The host address of a root view: its buffer's host copy, or for a
/// constant buffer not 256-byte aligned there (the console needs 16) a
/// copy in upload memory.
/// shortcut: a root view has no size; constant buffers are taken as 64 KiB
/// (cut at their buffer's end), other views as all that is left of their
/// buffer. (They were taken as 1 MiB: 1,452 of the 2,021 mesh vertex
/// streams of a cutscene frame reach further, and what lay past the first
/// megabyte was never brought up to date - meshes without bodies, exploded
/// triangles. `VICTORY_ROOT_VIEW_MB` sets a limit again.)
fn root_view(list: &HostList, address: u64, srv: bool) -> Option<u64> {
    static LIMIT: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    let limit = *LIMIT.get_or_init(|| {
        std::env::var("VICTORY_ROOT_VIEW_MB")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .map_or(u64::MAX, |mb| mb << 20)
    });
    let shadow = crate::shadow::find(address, 1)?;
    let len = shadow
        .left(address)
        .min(if srv { limit } else { 1 << 16 });
    let gpu = shadow.gpu(address);
    if srv || gpu % 256 == 0 {
        shadow.refresh(list, address, len);
        return Some(gpu);
    }
    // On the card, in order with flights that write the copy
    // (`crate::host::settle_order`).
    if crate::host::order_fills() && shadow.fill_eligible(address as usize, len as usize) {
        let (gpu, to, buffer, offset) = list.ordered_scratch(len)?;
        list.defer_card_fill(to, buffer, offset, &shadow, address as usize, len as usize);
        return Some(gpu);
    }
    // Where a card copy may write it, in memory the card can copy into
    // (`crate::host::copy_fill_wanted`).
    if crate::host::copy_fill_wanted(address, len) {
        if let Some((gpu, _)) = list.copy_filled(address as usize, len as usize) {
            return Some(gpu);
        }
        let (gpu, to, buffer, offset) = list.ordered_scratch(len)?;
        list.defer_copy_fill(gpu, to, buffer, offset, address as usize, len as usize, crate::host::FILL_ROOT);
        return Some(gpu);
    }
    let (gpu, to) = list.scratch(len)?;
    list.defer_fill(to, address as *const u8, len as usize, crate::host::FILL_ROOT);
    Some(gpu)
}

/// The bytes a root SRV at `address` reaches in its host buffer (what
/// [`root_view`] binds; 0 if it binds nothing).
fn root_srv_len(address: u64) -> u32 {
    crate::shadow::find(address, 1).map_or(0, |s| s.left(address).min(u64::from(u32::MAX)) as u32)
}

macro_rules! once {
    ($($arg:tt)*) => {{
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::warn!($($arg)*));
    }};
}

fn set(roots: &mut Vec<Root>, slot: u32, root: Root) {
    let slot = slot as usize;
    if roots.len() <= slot {
        roots.resize(slot + 1, Root::None);
    }
    roots[slot] = root;
}

impl State {
    pub(crate) fn reset(&mut self, pipeline: This) {
        self.end_segment();
        *self = State::default();
        self.pipeline = pipeline as usize;
    }

    /// The title's topology; console-only ones become host lists (see
    /// [`crate::primitive`]).
    pub(crate) fn set_topology(&mut self, list: &HostList, topology: u32) {
        self.topology = topology;
        self.topology_set = true;
        let host = match topology {
            RECTANGLES => 4,
            TRIANGLE_FAN | LINE_LOOP | QUADS | QUAD_STRIP => {
                once!(topology, "console topology drawn as a triangle list");
                4
            }
            t => t,
        };
        // SAFETY: an open list.
        unsafe {
            list.list
                .IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY(host as i32))
        };
    }

    pub(crate) fn set_pipeline(&mut self, pipeline: This) {
        self.pipeline = pipeline as usize;
    }

    pub(crate) fn set_heaps(&mut self, heaps: &[This]) {
        self.heaps = [0; 2];
        for &h in heaps {
            if !h.is_null() {
                let samplers = crate::descriptor::heap(h).samplers();
                self.heaps[usize::from(samplers)] = h as usize;
                #[cfg(feature = "diagnostics")]
                if !samplers {
                    note_view_heap(0, h as usize);
                }
            }
        }
    }

    fn roots(&mut self, compute: bool) -> &mut Vec<Root> {
        if compute {
            &mut self.compute
        } else {
            &mut self.graphics
        }
    }

    /// The title sets a root signature. With `VICTORY_ROOT_INVALIDATE=1`
    /// another one than before clears the root arguments set for the old
    /// one, as host D3D12 leaves them undefined (PR #1448).
    /// shortcut: off by default. The console keeps root arguments in user
    /// data that a signature change may well leave in place, and a title
    /// that counts on that would lose arguments it set once; the fork's
    /// line rendered lit without this.
    pub(crate) fn set_root_signature(&mut self, compute: bool, signature: This) {
        self.root_signature(compute, signature, root_invalidate());
    }

    fn root_signature(&mut self, compute: bool, signature: This, invalidate: bool) {
        let slot = &mut self.title_roots[usize::from(compute)];
        let signature = signature as usize;
        if *slot != signature {
            *slot = signature;
            if invalidate {
                self.roots(compute).clear();
            }
        }
    }

    pub(crate) fn set_table(&mut self, compute: bool, slot: u32, handle: u64) {
        set(self.roots(compute), slot, Root::Table(handle));
    }

    pub(crate) fn set_view(&mut self, compute: bool, slot: u32, address: u64) {
        set(self.roots(compute), slot, Root::View(address));
    }

    pub(crate) fn set_constants(&mut self, compute: bool, slot: u32, values: &[u32], offset: u32) {
        let roots = self.roots(compute);
        let s = slot as usize;
        if !matches!(roots.get(s), Some(Root::Constants(_))) {
            set(roots, slot, Root::Constants(Vec::new()));
        }
        if let Root::Constants(c) = &mut roots[s] {
            let end = offset as usize + values.len();
            if c.len() < end {
                c.resize(end, 0);
            }
            c[offset as usize..end].copy_from_slice(values);
        }
    }

    pub(crate) fn set_vertex_buffers(&mut self, start: u32, views: &[VertexView]) {
        for (i, v) in views.iter().enumerate() {
            if let Some(slot) = self.vertex.get_mut(start as usize + i) {
                *slot = *v;
            }
        }
    }

    pub(crate) fn clear_vertex_buffers(&mut self, start: u32, count: u32) {
        for slot in self.vertex.iter_mut().skip(start as usize).take(count as usize) {
            *slot = VertexView::default();
        }
    }

    pub(crate) fn set_index_buffer(&mut self, view: Option<&IndexView>) {
        self.index = view.copied().unwrap_or_default();
    }

    /// Render targets and depth, set on the host list at once.
    pub(crate) fn set_targets(&mut self, list: &HostList, handles: &[u64], depth: u64) {
        let Some(host) = crate::host::host() else {
            return;
        };
        self.target_handles.clear();
        self.target_handles.extend_from_slice(handles);
        self.depth_handle = depth;
        self.targets_set = true;
        self.targets.clear();
        #[cfg(feature = "diagnostics")]
        self.probe_slots.clear();
        let mut rtvs = Vec::new();
        for &h in handles {
            #[cfg(feature = "diagnostics")]
            self.probe_slots.push(
                crate::descriptor::rtv_record(h)
                    .filter(|r| crate::resource::host_resource(r.resource).is_some())
                    .map(|r| (r.resource as usize, r.desc())),
            );
            let Some(record) = crate::descriptor::rtv_record(h) else {
                once!(
                    handle = format_args!("{h:#x}"),
                    "render target without a recorded view"
                );
                continue;
            };
            let Some(texture) = crate::resource::host_resource(record.resource) else {
                // A typed null view (or a target without a host copy) still
                // takes its slot: left out, the next live target would move
                // into it and the pixel shader's outputs reach the wrong
                // targets.
                // shortcut: a view without a description or a format has no
                // null view to stand for it and is left out, as before.
                let null = record
                    .desc()
                    .filter(|d| d.Format.0 != 0 && d.ViewDimension.0 != 0);
                if let Some(desc) = null {
                    rtvs.push(host.rtv(None, Some(&desc)));
                }
                continue;
            };
            self.targets.push(record.resource as usize);
            #[cfg(feature = "diagnostics")]
            crate::capture::note_target(record.resource);
            rtvs.push(host.rtv(Some(texture), record.desc().as_ref()));
        }
        self.depth = 0;
        self.depth_state = DEPTH_WRITE;
        self.depth_desc = None;
        let dsv = crate::descriptor::dsv_record(depth).and_then(|record| {
            let texture = crate::resource::host_resource(record.resource)?;
            self.depth = record.resource as usize;
            self.depth_desc = record.depth_desc();
            self.depth_state = depth_state(texture, self.depth_desc.as_ref());
            if crate::resource::depth_and_unordered(record.resource) {
                crate::resource::DEPTH_UNORDERED[1].fetch_add(1, Ordering::Relaxed);
            }
            #[cfg(feature = "diagnostics")]
            crate::capture::note_target(record.resource);
            Some(host.dsv(texture, record.depth_desc().as_ref()))
        });
        // SAFETY: an open list; the views were just made.
        unsafe {
            list.list.OMSetRenderTargets(
                rtvs.len() as u32,
                (!rtvs.is_empty()).then_some(rtvs.as_ptr()),
                false,
                dsv.as_ref().map(std::ptr::from_ref),
            )
        };
    }

    /// Viewports, scissors, the blend factor and the stencil reference: set
    /// on the host list at once, and kept for [`State::replay`].
    pub(crate) fn set_viewports(&mut self, list: &HostList, viewports: &[D3D12_VIEWPORT]) {
        self.viewports.clear();
        self.viewports.extend_from_slice(viewports);
        crate::draw::viewports(list, viewports);
    }

    pub(crate) fn set_scissors(&mut self, list: &HostList, rects: &[RECT]) {
        self.scissors.clear();
        self.scissors.extend_from_slice(rects);
        if scissor_test() {
            // The experiment: every rectangle the title sets is widened to
            // the largest target there is, so nothing is cut by one. What
            // the listing shows (`op_text`) stays the title's own.
            let full = RECT {
                left: 0,
                top: 0,
                right: 16384,
                bottom: 16384,
            };
            crate::draw::scissors(list, &vec![full; rects.len()]);
            return;
        }
        crate::draw::scissors(list, rects);
    }

    pub(crate) fn set_blend_factor(&mut self, list: &HostList, factor: Option<&[f32; 4]>) {
        self.blend = factor.copied();
        crate::draw::blend_factor(list, factor);
    }

    pub(crate) fn set_stencil_ref(&mut self, list: &HostList, reference: u32) {
        self.stencil = Some(reference);
        crate::draw::stencil_ref(list, reference);
    }

    pub(crate) fn set_depth_bounds(&mut self, list: &HostList, min: f32, max: f32) {
        self.depth_bounds = Some([min, max]);
        crate::draw::depth_bounds(list, min, max);
    }

    /// A pass of ours set the host list's compute root signature and
    /// pipeline (`crate::list::ours_compute_set`; the heaps are the
    /// title's still): the next dispatch sets the title's.
    pub(crate) fn ours_compute_set(&mut self) {
        self.host_roots[1] = 0;
        self.host_pipeline = 0;
    }

    /// `list` is a new host list that continues the title's list (it was
    /// cut at a wait for a memory value, `crate::list::cut`): a new host
    /// list has nothing set, so what the title set so far is set again.
    /// The pipeline, the root signatures and the heaps are set by the next
    /// draw or dispatch (`bind`, which is told here that the host list has
    /// none); root arguments, vertex and index buffers are set by every
    /// draw anyway. The dynamic descriptor slots and the tables made in
    /// them stay: the parts before the cut have not run yet, and they are
    /// given back when the title's list is reset.
    /// shortcut: the render target views are made again from the handles'
    /// descriptors as they are now, not as they were when the title set
    /// the targets (a descriptor rewritten in between names another view).
    pub(crate) fn replay(&mut self, list: &HostList) {
        self.host_pipeline = 0;
        self.host_roots = [0; 2];
        self.host_heaps = [0; 2];
        if self.topology_set {
            self.set_topology(list, self.topology);
        }
        if self.targets_set {
            let handles = std::mem::take(&mut self.target_handles);
            self.set_targets(list, &handles, self.depth_handle);
        }
        if !self.viewports.is_empty() {
            crate::draw::viewports(list, &self.viewports);
        }
        if !self.scissors.is_empty() {
            let rects = std::mem::take(&mut self.scissors);
            self.set_scissors(list, &rects);
        }
        if let Some(factor) = self.blend {
            crate::draw::blend_factor(list, Some(&factor));
        }
        if let Some(reference) = self.stencil {
            crate::draw::stencil_ref(list, reference);
        }
        if let Some([min, max]) = self.depth_bounds {
            crate::draw::depth_bounds(list, min, max);
        }
    }

    /// The user-data value of a root argument, as translated shaders read
    /// it: a table's byte offset in its heap, a constant's value.
    fn user_value(&self, compute: bool, slot: u8, root: RootType, dword: u32) -> u32 {
        match (self.roots_ref(compute).get(usize::from(slot)), root) {
            (Some(Root::Table(handle)), RootType::Table) => match self.heap_of(*handle) {
                Some(heap) => (handle - heap.start) as u32,
                None => {
                    once!(
                        handle = format_args!("{handle:#x}"),
                        "descriptor table outside the bound heaps"
                    );
                    0
                }
            },
            (Some(Root::Constants(c)), RootType::Constants) => {
                c.get(dword as usize).copied().unwrap_or(0)
            }
            // A root SRV's length: the translation reads nothing past it.
            // Bound as a one-view table (the default,
            // `crate::pipeline::host::bounded_root_srvs`), the view's own
            // bounds do that, so the length is left open.
            // shortcut: bound directly, a raw view that begins early
            // (`USER_VIEW_BIAS`) reads 0 in the bias's last bytes.
            (Some(Root::View(address)), RootType::Descriptor) => {
                if crate::pipeline::host::bounded_root_srvs() {
                    u32::MAX
                } else {
                    root_srv_len(*address)
                }
            }
            (_, RootType::Descriptor) => 0,
            // The host's own ([`Self::host_word`]): no root argument.
            (_, RootType::Other(_)) => 0,
            _ => {
                once!(
                    slot,
                    ?root,
                    "a shader reads a root argument the title did not set"
                );
                0
            }
        }
    }

    /// A user-data dword the host computes for a translated shader
    /// (`victory_shader::emit::USER_MEMORY_BASE`, `USER_VIEW_ADDRESS`,
    /// `USER_VIEW_BIAS`, `USER_DEPTH_VIEW`, `USER_DEPTH_FAIL`,
    /// `USER_HOST_TLAS`).
    fn host_word(
        &self,
        compute: bool,
        kind: u32,
        slot: u8,
        dword: u32,
        memory: Option<&crate::memory::Ready>,
    ) -> u32 {
        use victory_shader::emit::{
            HOST_TLAS_VIEWS, USER_DEPTH_FAIL, USER_DEPTH_FAIL_WAVE, USER_DEPTH_VIEW, USER_HOST_TLAS,
            USER_MEMORY_BASE, USER_VIEW_ADDRESS, USER_VIEW_BIAS,
        };
        if kind == USER_MEMORY_BASE {
            return memory.map_or(0, |m| m.base);
        }
        // Made when the draw was bound ([`State::depth_guard_words`]): looked up
        // only, so the frame listing shows what the draw got.
        if kind == USER_DEPTH_VIEW {
            return self.depth_guard.0;
        }
        if kind == USER_DEPTH_FAIL || kind == USER_DEPTH_FAIL_WAVE {
            return self.depth_guard.1;
        }
        if kind == USER_VIEW_BIAS {
            // The view begins on 16 bytes of the copy the address finds
            // (`root_uav`, `root_srv_table`).
            // shortcut: found again here, not taken from the list's slot.
            return match self.roots_ref(compute).get(usize::from(slot)) {
                Some(&Root::View(address)) => crate::shadow::find(address, 1).map_or(0, |s| {
                    // SAFETY: a live buffer.
                    let base = unsafe { s.buffer.GetGPUVirtualAddress() };
                    ((s.gpu(address) - base) & 15) as u32
                }),
                _ => 0,
            };
        }
        if (USER_HOST_TLAS..USER_HOST_TLAS + u32::from(HOST_TLAS_VIEWS)).contains(&kind) {
            // Whether the host binds a top level for that title view: the
            // answer its root SRV got ([`State::host_tlas`]), never a
            // lookup of its own.
            return u32::from(self.host_tlas[(kind - USER_HOST_TLAS) as usize].is_some());
        }
        if kind != USER_VIEW_ADDRESS && kind != USER_VIEW_ADDRESS + 1 {
            once!(kind, "a shader reads a host value this build does not know");
            return 0;
        }
        // The title address of the buffer view at that dword of the table.
        let address = match self.roots_ref(compute).get(usize::from(slot)) {
            Some(&Root::Table(table)) => crate::descriptor::view(table + u64::from(dword) * 4)
                .and_then(|view| crate::descriptor::host::buffer_range(&view))
                .map_or(0, |range| range.0),
            _ => 0,
        };
        if address == 0 {
            once!(slot, dword, "a shader takes the address of a buffer view that is not there: it reads 0");
        }
        if kind == USER_VIEW_ADDRESS {
            address as u32
        } else {
            (address >> 32) as u32
        }
    }

    /// The title view at dword `dword` of the descriptor table bound at
    /// root parameter `slot`.
    fn table_view(&self, compute: bool, slot: u8, dword: u32) -> Option<View> {
        match self.roots_ref(compute).get(usize::from(slot)) {
            Some(&Root::Table(table)) => crate::descriptor::view(table + u64::from(dword) * 4),
            _ => None,
        }
    }

    /// For a shader that reads title memory by address
    /// ([`crate::memory`]): its directory, fault notes and view slots,
    /// with the pages of the root views the list has set made ready.
    fn memory_ready(&self, list: &HostList, compute: bool, writes: bool) -> Option<crate::memory::Ready> {
        let heap = match self.heaps[0] {
            0 => None,
            h => crate::descriptor::heap(h as This).host(),
        }?;
        let (mut addresses, mut constants) = (Vec::new(), Vec::new());
        for root in self.roots_ref(compute) {
            match root {
                Root::View(address) => addresses.push(*address),
                Root::Constants(values) => constants.extend_from_slice(values),
                _ => {}
            }
        }
        crate::memory::ready(list, heap, &addresses, &constants, writes)
    }

    /// The bound heap holding `handle`.
    fn heap_of(&self, handle: u64) -> Option<&'static crate::descriptor::Heap> {
        self.heaps
            .iter()
            .filter(|&&h| h != 0)
            .map(|&h| crate::descriptor::heap(h as This))
            .find(|h| h.index(handle).is_some())
    }

    /// Brings the host list up to date for a draw; false if the draw cannot
    /// run on the host.
    fn prepare(&mut self, list: &HostList, indexed: bool) -> bool {
        self.prepare_for(list, indexed, false)
    }

    /// As [`State::prepare`], for draws (`mesh` false) or mesh dispatches.
    /// A depth plane the draw uses before the pass that gives it its twin's
    /// contents is given them first with `VICTORY_PLANE_NOW=1`, and the
    /// draw prepared again ([`State::planes_due`]).
    fn prepare_for(&mut self, list: &HostList, indexed: bool, mesh: bool) -> bool {
        let mut done = self.prepare_for_once(list, indexed, mesh);
        if done && self.planes_due(list) {
            done = self.prepare_for_once(list, indexed, mesh);
        }
        // Counted once per draw, and only a draw that is recorded.
        if done && let Some(outcome) = self.depth_guard_outcome.take() {
            DEPTH_GUARD_DRAWS[outcome as usize].fetch_add(1, Ordering::Relaxed);
        }
        done
    }

    /// After a draw's or dispatch's preparation: whether it uses a depth
    /// plane before the pass that gives the plane its twin's contents. The
    /// first 30 are logged with the pipeline's shaders. With
    /// `VICTORY_PLANE_NOW=1` the passes are recorded now and the title's
    /// state set on the list again: true then, and the caller prepares or
    /// binds anew. Otherwise the passes wait for the list's close, as
    /// before.
    pub(crate) fn planes_due(&mut self, list: &HostList) -> bool {
        if !list.has_plane_late() {
            return false;
        }
        static SAID: AtomicU64 = AtomicU64::new(0);
        if SAID.fetch_add(1, Ordering::Relaxed) < 30 {
            let planes = list.plane_late_formats();
            tracing::warn!(
                shaders = %crate::pipeline::hashes(self.pipeline as This),
                ?planes,
                now = crate::host::plane_now(),
                "a depth plane used before the pass that gives it its twin's contents (VICTORY_PLANE_NOW=1: the pass is recorded before this use)"
            );
        }
        if !crate::host::plane_now() {
            list.forget_plane_late();
            return false;
        }
        let n = list.planes_now();
        crate::resource::PLANES_NOW.fetch_add(n as u64, Ordering::Relaxed);
        self.replay(list);
        true
    }

    fn prepare_for_once(&mut self, list: &HostList, indexed: bool, mesh: bool) -> bool {
        #[cfg(feature = "diagnostics")]
        if crate::pipeline::is_skipped(self.pipeline as This) {
            return false;
        }
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return false;
        };
        if p.compute || p.mesh != mesh {
            once!(mesh, "a draw or mesh dispatch with another kind of pipeline");
            return false;
        }
        if p.rects && self.topology != RECTANGLES {
            // Its geometry stage would turn each triangle into a rectangle.
            once!("a rectangle pipeline drawn with another topology");
        }
        if !self.bind(list, p, false) {
            return false;
        }
        crate::cube_arrays::drawn(p, false);
        // With `VICTORY_AMBIENT_SKY`: the sky dome the ambient light follows.
        if crate::ambient::sky().is_some()
            && p.stages.iter().any(|s| s.shader.draws_sky)
            && let Some(&dome) = self.targets.first()
        {
            crate::ambient::sky_drawn(dome as This);
        }
        let l = &list.list;
        // Vertex buffers the input layout reads.
        let mut views = [D3D12_VERTEX_BUFFER_VIEW::default(); 32];
        let mut count = 0;
        for (slot, (view, &v)) in views.iter_mut().zip(&self.vertex).enumerate() {
            if p.slots & 1 << slot == 0 {
                continue;
            }
            count = slot + 1;
            if v.address == 0 || v.size == 0 {
                continue;
            }
            let Some(shadow) = crate::shadow::find_any(v.address, u64::from(v.size)) else {
                continue;
            };
            shadow.refresh(list, v.address, u64::from(v.size));
            *view = D3D12_VERTEX_BUFFER_VIEW {
                BufferLocation: shadow.gpu(v.address),
                SizeInBytes: v.size,
                StrideInBytes: v.stride,
            };
        }
        // SAFETY: an open list; the views name live host buffers.
        unsafe {
            if count > 0 {
                l.IASetVertexBuffers(0, Some(&views[..count]));
            }
        }
        if indexed {
            let v = self.index;
            let Some(shadow) = crate::shadow::find_any(v.address, u64::from(v.size)) else {
                return false;
            };
            shadow.refresh(list, v.address, u64::from(v.size));
            let view = D3D12_INDEX_BUFFER_VIEW {
                BufferLocation: shadow.gpu(v.address),
                SizeInBytes: v.size,
                Format: DXGI_FORMAT(v.format as i32),
            };
            // SAFETY: an open list; the view names a live host buffer.
            unsafe { l.IASetIndexBuffer(Some(&view)) };
        }
        const RENDER_TARGET: u32 = 0x4;
        for &t in &self.targets {
            crate::list::ensure_state(list, t as This, RENDER_TARGET);
        }
        if self.depth != 0 {
            // A depth texture shaders also write: what they wrote, first.
            list.twin_use(self.depth as This, false, true);
            // A view that writes neither plane keeps the texture readable:
            // the depth read state, together with the shader read states
            // if this draw's shaders read the same texture (the write state
            // put it out of the state those views need, and a move to it
            // and back for every such draw).
            let state = if self.depth_state == DEPTH_READ {
                let (tested, read) = TESTED_DEPTH.get();
                if read && tested == self.depth {
                    DEPTH_READ | SHADER_RESOURCE
                } else {
                    DEPTH_READ
                }
            } else {
                DEPTH_WRITE
            };
            crate::list::ensure_state(list, self.depth as This, state);
        }
        true
    }

    /// A descriptor a shader reads through a table: its host slot made if
    /// it changed, constant data copied, textures made readable.
    /// Sets the host list's descriptor heaps when the host heaps they
    /// resolve to differ from the ones set last. By host object, not by
    /// title heap: a title heap released and another made at its address
    /// is another host heap (the list keeps the old one alive, so a draw
    /// would read the freed heap's views). True if they were set.
    fn sync_heaps(
        &mut self,
        list: &HostList,
        resolved: [Option<&ID3D12DescriptorHeap>; 2],
    ) -> bool {
        let wanted = resolved.map(|h| h.map_or(0, |h| h.as_raw() as usize));
        if self.host_heaps == wanted {
            return false;
        }
        // Cloned only here: a draw's check above takes no references.
        let heaps: Vec<Option<ID3D12DescriptorHeap>> =
            resolved.into_iter().flatten().map(|h| Some(h.clone())).collect();
        heaps.iter().flatten().for_each(|h| list.keep(h));
        // SAFETY: an open list and shader-visible heaps.
        unsafe { list.list.SetDescriptorHeaps(&heaps) };
        self.host_heaps = wanted;
        self.host_roots = [0; 2];
        true
    }

    /// What draws and dispatches share: heaps, our root signature, the
    /// pipeline, and per stage the user data, root views and the
    /// descriptors its tables hold.
    /// False if the draw or dispatch must not run: a root SRV it reads
    /// could not be given a view.
    pub(crate) fn bind(&mut self, list: &HostList, p: &HostPipeline, compute: bool) -> bool {
        crate::host::ending_guard(victory_loader::ending::Site::Bind);
        let l = &list.list;
        // What it writes, the indirect clamp after it waits for.
        if compute || p.stages.iter().any(|stage| stage.translated().stores) {
            list.may_write_buffers();
            self.end_segment();
        }
        // Textures picked by index, before anything asks for them.
        self.early_textures(list, p, compute);
        if crate::host::walls_trace() {
            self.walls_census(p, compute);
        }
        // Heaps first: a root signature with directly indexed heaps must be
        // set after them.
        let resolved = self.heaps.map(|h| {
            (h != 0)
                .then(|| crate::descriptor::heap(h as This).host())
                .flatten()
                .map(|host| &host.heap)
        });
        self.sync_heaps(list, resolved);
        // The depth target a draw only tests, for the views of it that the
        // draw's shaders read (`readable`).
        let tested = if !compute && self.depth_state == DEPTH_READ {
            self.depth
        } else {
            0
        };
        TESTED_DEPTH.set((tested, false));
        self.depth_guard = (0, 0);
        self.depth_guard_outcome = None;
        let root = p.root.as_raw() as usize;
        if self.host_roots[usize::from(compute)] != root {
            // SAFETY: an open list and a live root signature.
            unsafe {
                if compute {
                    l.SetComputeRootSignature(&p.root);
                } else {
                    l.SetGraphicsRootSignature(&p.root);
                }
            }
            self.host_roots[usize::from(compute)] = root;
        }
        // By host object: a title pipeline released and another made at its
        // address is another host pipeline (the list keeps the old one).
        if self.host_pipeline != p.pso.as_raw() as usize {
            // SAFETY: an open list and a live pipeline.
            unsafe { l.SetPipelineState(&p.pso) };
            self.host_pipeline = p.pso.as_raw() as usize;
            list.used_pipeline(&p.name);
            // The title may release the pipeline before it submits the list.
            list.keep(&p.pso);
            list.keep(&p.root);
        }
        for stage in &p.stages {
            let t = stage.translated();
            STORES.set(t.stores);
            // Whether this stage's own tables read the tested depth target
            // (for its depth test before memory writes); what the draw's
            // preparation sees stays whether any stage's do.
            let (tested, before) = TESTED_DEPTH.get();
            TESTED_DEPTH.set((tested, false));
            let made = self.tables(list, &t.used, &t.host.root_indexed_views, compute);
            if compute {
                self.preskin_bound = None;
                if crate::preskin::enabled() && stage.shader.hash == crate::preskin::SHADER
                    && let Some(&Root::Table(table)) = self.roots_ref(true).get(1)
                    && let Some(heap) = self.heap_of(table)
                    && let Some(&(_, offset)) = made.iter().find(|&&(slot, offset)| slot == 1 && offset != u32::MAX)
                {
                    self.preskin_bound = self.preskin_constants.get(&(heap.start, offset + crate::preskin::PARAM_DWORD * 4)).copied();
                }
            }
            let reads_depth = TESTED_DEPTH.get().1;
            TESTED_DEPTH.set((tested, before || reads_depth));
            STORES.set(true);
            if made.iter().any(|m| m.1 == u32::MAX) {
                once!("a draw whose descriptor table found no free slots is dropped");
                return false;
            }
            let reads =
                |kind: u32| t.host.user_data.iter().any(|u| u.root == RootType::Other(kind));
            if reads(victory_shader::emit::USER_DEPTH_VIEW) {
                let wave = reads(victory_shader::emit::USER_DEPTH_FAIL_WAVE);
                self.depth_guard = self.depth_guard_words(p, &stage.shader.hash, reads_depth, wave);
            }
            // What the shader stores through root views and raw addresses is
            // copied back into title memory afterwards.
            let writes = (t.stores || !write_skip())
                && !crate::pipeline::builder_quarantined(self.pipeline as This);
            // Title memory by address: what the shader finds it by. Its
            // copies are declared written only by a shader whose code can
            // store by address: every numbered copy is declared (4 MiB
            // windows mostly), and each declared byte is snapshotted and
            // compared on the CPU after the list has run. The spliced
            // reflection tracer reads the hit's vertices so and stores
            // only through its views: declaring them cost about 2.8 GB
            // compared a frame in the diner (run rl95, frames 560-730).
            // With `VICTORY_HOST_RT` unset every copy is declared as
            // before.
            let address_writes = writes && (t.address_stores || !write_skip() || !crate::host_rt::on());
            let memory = if t.host.root_srvs.contains(&victory_shader::emit::SLOT_MEMORY) {
                let Some(ready) = self.memory_ready(list, compute, address_writes) else {
                    once!("a shader that reads title memory by address without a view heap to hold its views: the draw is dropped");
                    return false;
                };
                Some(ready)
            } else {
                None
            };
            // The probe tracer spliced (`crate::host_rt_probes`): each top
            // level the program binds looked up once, before its user-data
            // dword and its root SRV are set from that one answer.
            let tlas_views = victory_shader::emit::SLOT_TLAS
                ..victory_shader::emit::SLOT_TLAS + victory_shader::emit::HOST_TLAS_VIEWS;
            self.host_tlas = Default::default();
            #[cfg(feature = "diagnostics")]
            {
                self.host_tlas_short = false;
            }
            for &(slot, _) in stage.root_srvs.iter().filter(|s| tlas_views.contains(&s.0)) {
                let k = slot - victory_shader::emit::SLOT_TLAS;
                let code = victory_shader::emit::USER_HOST_TLAS + u32::from(k);
                let view = t
                    .host
                    .user_data
                    .iter()
                    .find(|u| u.root == RootType::Other(code))
                    .and_then(|u| self.table_view(compute, u.slot, u.dword));
                self.host_tlas[usize::from(k)] =
                    crate::host_rt_probes::bind(usize::from(k), view.as_ref(), |title, stretch| {
                        crate::host_rt_probes::probe_tlas(title, list, stretch, usize::from(k))
                    });
                #[cfg(feature = "diagnostics")]
                if self.host_tlas[usize::from(k)].is_none()
                    && view.as_ref().and_then(crate::host_rt_probes::title_tlas).is_some()
                {
                    self.host_tlas_short = true;
                }
            }
            if let Some((param, dwords)) = stage.user_data {
                let mut values = vec![0u32; dwords as usize];
                for u in &t.host.user_data {
                    if let RootType::Other(kind) = u.root {
                        values[u.index as usize] =
                            self.host_word(compute, kind, u.slot, u.dword, memory.as_ref());
                        continue;
                    }
                    let fresh = made
                        .iter()
                        .find(|m| m.0 == u.slot && u.root == RootType::Table);
                    values[u.index as usize] = match fresh {
                        Some(&(_, offset)) => offset,
                        None => self.user_value(compute, u.slot, u.root, u.dword),
                    };
                }
                // SAFETY: an open list; `values` covers the parameter.
                unsafe {
                    if compute {
                        l.SetComputeRoot32BitConstants(param, dwords, values.as_ptr().cast(), 0);
                    } else {
                        l.SetGraphicsRoot32BitConstants(param, dwords, values.as_ptr().cast(), 0);
                    }
                }
            }
            let first_view = t.host.root_srvs.iter().filter(|s| tlas_views.contains(s)).min();
            match first_view.and_then(|&s| victory_shader::splice::view_program(s - victory_shader::emit::SLOT_TLAS)) {
                Some(p) if std::ptr::eq(p, &victory_shader::splice::PROBES_PROGRAM) => {
                    // (the budget's view: in the table of the first top level's)
                    crate::host_rt_probes::dispatched(|| {
                        let first = RootType::Other(victory_shader::emit::USER_HOST_TLAS);
                        let u = t.host.user_data.iter().find(|u| u.root == first)?;
                        self.table_view(compute, u.slot, crate::host_rt_probes::BUDGET_VIEW_DWORD)
                    });
                }
                // The irradiance cache's gather and its shadow trace
                // (`VICTORY_HOST_RT_IC`).
                Some(p) if std::ptr::eq(p, &victory_shader::splice::IC_GATHER_PROGRAM) => {
                    crate::host_rt_probes::gather_dispatched()
                }
                // The other gathers (`VICTORY_HOST_RT_GATHERS`).
                Some(p) if std::ptr::eq(p, &victory_shader::splice::PRIMARY_GATHER_PROGRAM) => {
                    crate::host_rt_probes::primary_gather_dispatched()
                }
                Some(p) if std::ptr::eq(p, &victory_shader::splice::ALPHA_GATHER_PROGRAM) => {
                    crate::host_rt_probes::alpha_gather_dispatched()
                }
                // The reflections' sun shadow trace (`VICTORY_HOST_RT_REFLECT`).
                Some(p) if std::ptr::eq(p, &victory_shader::splice::REFLECT_SHADOWS_PROGRAM) => {
                    crate::host_rt_probes::reflect_shadow_dispatched()
                }
                // The lamp shadow tracer and the laser
                // (`VICTORY_HOST_RT_LAMPS`).
                Some(p) if victory_shader::splice::lamps::ours(p) => crate::host_rt_probes::lamps::dispatched(p),
                // The sun family's other walks (`VICTORY_HOST_RT_WALKS`).
                Some(p) if victory_shader::splice::walks::owns(p) => crate::host_rt_probes::walks::dispatched(p),
                // The distant sun shadow trace (`VICTORY_HOST_RT_SUN`).
                Some(p) if victory_shader::splice::sun::owns(p) => crate::host_rt_probes::sun_dispatched(),
                // The reflections' ray tracer (`VICTORY_HOST_RT_REFLECT=rays-lane`).
                Some(p) if std::ptr::eq(p, &victory_shader::splice::reflect::RAYS_PROGRAM) => {
                    // (its pass, which picks the half: `s13`, the root
                    // constants' first dword)
                    let pass = t
                        .host
                        .user_data
                        .iter()
                        .find(|u| u.root == RootType::Constants && u.index == victory_shader::splice::reflect::HALF_USER_DATA)
                        .map(|u| self.user_value(compute, u.slot, u.root, u.dword));
                    crate::host_rt_probes::reflect_rays_dispatched(pass)
                }
                Some(_) => crate::host_rt_probes::shadow_dispatched(),
                None => {}
            }
            // Ours (`crate::pipeline::host::ours`) are root descriptors in
            // the root signature, the title's views one-view tables where
            // `crate::pipeline::host::tabled` says: the same answers made
            // the root signature.
            use crate::pipeline::host::{Ours, ViewKind};
            let feedback = crate::feedback::on();
            let bounded = crate::pipeline::host::bounded_root_srvs();
            for (views, kind) in [(&stage.root_cbvs, ViewKind::Cbv), (&stage.root_srvs, ViewKind::Srv)] {
                let srv = kind == ViewKind::Srv;
                for &(slot, param) in views {
                    let ours = crate::pipeline::host::ours(slot, kind, feedback);
                    if let Some(Ours::Tlas(k)) = ours {
                        // Ours: the host top level looked up above for the
                        // title view the user-data dword of its kind names;
                        // without one a live address the shader does not
                        // trace (that dword is 0, from the same answer).
                        let gpu = self.host_tlas[usize::from(k)]
                            .or_else(|| list.scratch(16).map(|(gpu, _)| gpu));
                        if let Some(gpu) = gpu {
                            // SAFETY: an open list; the structure (or the
                            // scratch) lives as long as the list.
                            unsafe {
                                if compute {
                                    l.SetComputeRootShaderResourceView(param, gpu);
                                } else {
                                    l.SetGraphicsRootShaderResourceView(param, gpu);
                                }
                            }
                        }
                        continue;
                    }
                    if let Some(Ours::Georecord(k)) = ours {
                        // Ours: the geometry record of the host top level
                        // bound for its view, or of a stand-in filled at the
                        // submission its stand-in record, filled there too
                        // (`crate::host_rt::georecord_for`); none (a top level
                        // with no record, no room for a stand-in record)
                        // reads as no record: zeros, as many as the stand-in
                        // reads of a record that is none (its header and the
                        // first entries' places).
                        let gpu = crate::host_rt::georecord_for(self.host_tlas[usize::from(k)], list).or_else(|| {
                            list.scratch(256).map(|(gpu, data)| {
                                // SAFETY: 256 bytes of the list's upload memory.
                                unsafe { std::ptr::write_bytes(data, 0, 256) };
                                gpu
                            })
                        });
                        if let Some(gpu) = gpu {
                            // SAFETY: an open list; the record (or the
                            // scratch) lives as long as the list: the list
                            // holds the top level, which holds its record.
                            unsafe {
                                if compute {
                                    l.SetComputeRootShaderResourceView(param, gpu);
                                } else {
                                    l.SetGraphicsRootShaderResourceView(param, gpu);
                                }
                            }
                        }
                        continue;
                    }
                    if ours == Some(Ours::Memory) {
                        // Ours: the directory of title memory by address.
                        if let Some(m) = &memory {
                            // SAFETY: an open list; the directory lives as
                            // long as the process and the list holds it.
                            unsafe {
                                if compute {
                                    l.SetComputeRootShaderResourceView(param, m.directory);
                                } else {
                                    l.SetGraphicsRootShaderResourceView(param, m.directory);
                                }
                            }
                        }
                        continue;
                    }
                    if ours == Some(Ours::Strides) {
                        // Ours, not the title's: the shader picks buffers
                        // from the view heap by an index it computes.
                        match self.heap_buffers(list, p) {
                            // SAFETY: an open list; the table lives as long
                            // as the heap the list holds.
                            Some(gpu) => unsafe {
                                if compute {
                                    l.SetComputeRootShaderResourceView(param, gpu);
                                } else {
                                    l.SetGraphicsRootShaderResourceView(param, gpu);
                                }
                            },
                            None => once!("a shader picks buffers from a view heap that is not set"),
                        }
                        continue;
                    }
                    if ours == Some(Ours::ViewKinds) {
                        // Ours: the same table, read for the format kind of
                        // the views of 16-bit typed accesses
                        // (`VICTORY_D16_VIEW_KIND=1`), without the pass over
                        // the heap's buffer views.
                        match self.heap_kinds(list) {
                            // SAFETY: an open list; the table lives as long
                            // as the heap the list holds.
                            Some(gpu) => unsafe {
                                if compute {
                                    l.SetComputeRootShaderResourceView(param, gpu);
                                } else {
                                    l.SetGraphicsRootShaderResourceView(param, gpu);
                                }
                            },
                            None => once!("a shader reads view kinds from a view heap that is not set"),
                        }
                        continue;
                    }
                    debug_assert!(ours.is_none(), "{ours:?} of t{slot} is not bound");
                    let tabled = crate::pipeline::host::tabled(slot, kind, bounded, feedback);
                    let Some(&Root::View(address)) = self.roots_ref(compute).get(usize::from(slot))
                    else {
                        once!(slot, "a shader reads a root view the title did not set");
                        // A table left unset is undefined: a null view.
                        if tabled && !self.root_srv_table(list, None, param, compute, false) {
                            return false;
                        }
                        // Bound directly, it still gets a live address (its
                        // length is 0, so nothing is read).
                        if srv && !tabled && let Some((gpu, _)) = list.scratch(16) {
                            // SAFETY: an open list; scratch lives as long as
                            // the list.
                            unsafe {
                                if compute {
                                    l.SetComputeRootShaderResourceView(param, gpu);
                                } else {
                                    l.SetGraphicsRootShaderResourceView(param, gpu);
                                }
                            }
                        }
                        continue;
                    };
                    // The shader adds the bytes a raw view begins early by.
                    let biased = srv
                        && t.host.user_data.iter().any(|u| {
                            u.slot == slot
                                && u.root == RootType::Other(victory_shader::emit::USER_VIEW_BIAS)
                        });
                    if tabled {
                        if !self.root_srv_table(list, Some(address), param, compute, biased) {
                            return false;
                        }
                        continue;
                    }
                    // A root SRV with no host memory behind it still gets a
                    // live address (its length is 0, so nothing is read).
                    let gpu = match root_view(list, address, srv) {
                        Some(gpu) => Some(gpu),
                        None if srv => list.scratch(16).map(|(gpu, _)| gpu),
                        None => None,
                    };
                    let Some(mut gpu) = gpu else {
                        continue;
                    };
                    if biased {
                        gpu -= u64::from(self.host_word(
                            compute,
                            victory_shader::emit::USER_VIEW_BIAS,
                            slot,
                            0,
                            None,
                        ));
                    }
                    // SAFETY: an open list; the address is in live memory.
                    unsafe {
                        match (compute, srv) {
                            (false, false) => l.SetGraphicsRootConstantBufferView(param, gpu),
                            (false, true) => l.SetGraphicsRootShaderResourceView(param, gpu),
                            (true, false) => l.SetComputeRootConstantBufferView(param, gpu),
                            (true, true) => l.SetComputeRootShaderResourceView(param, gpu),
                        }
                    }
                }
            }
            for &(slot, param) in &stage.root_uavs {
                let ours = crate::pipeline::host::ours(slot, ViewKind::Uav, feedback);
                if ours == Some(Ours::Seen) {
                    // Ours: the bits of the textures shaders pick from the
                    // view heap (`crate::feedback`; one parameter all
                    // stages share, set again per stage). Never left
                    // unbound: without the bits it is a stand-in.
                    let gpu = crate::feedback::gpu();
                    if gpu == 0 {
                        once!("a shader marks the textures it reads and the host has no buffer for the marks: the draw is dropped");
                        return false;
                    }
                    // With `VICTORY_FEEDBACK_MESH`: counted for its 5 s line.
                    crate::feedback_mesh::bound(stage.shader.stage);
                    // SAFETY: an open list; the buffer lives as long as the
                    // process.
                    unsafe {
                        if compute {
                            l.SetComputeRootUnorderedAccessView(param, gpu);
                        } else {
                            l.SetGraphicsRootUnorderedAccessView(param, gpu);
                        }
                    }
                    continue;
                }
                if ours == Some(Ours::Hits) {
                    // Ours (diagnostics): the spliced probe tracer's
                    // committed hits (`crate::host_rt_probes::hits`), copied
                    // back on this list first when a copy is due.
                    let Some(gpu) = crate::host_rt_probes::hits::gpu(list) else {
                        once!("the spliced probe tracer counts its hits and the host has no buffer for them: the dispatch is dropped");
                        return false;
                    };
                    // SAFETY: an open list; the buffer lives as long as the
                    // process.
                    unsafe {
                        if compute {
                            l.SetComputeRootUnorderedAccessView(param, gpu);
                        } else {
                            l.SetGraphicsRootUnorderedAccessView(param, gpu);
                        }
                    }
                    continue;
                }
                if ours == Some(Ours::Faults) {
                    // Ours: where shaders note the pages they found empty.
                    if let Some(m) = &memory {
                        // SAFETY: an open list; the buffer lives as long as
                        // the process and the list holds it.
                        unsafe {
                            if compute {
                                l.SetComputeRootUnorderedAccessView(param, m.faults);
                            } else {
                                l.SetGraphicsRootUnorderedAccessView(param, m.faults);
                            }
                        }
                    }
                    continue;
                }
                let address = match self.roots_ref(compute).get(usize::from(slot)) {
                    Some(&Root::View(address)) => Some(address),
                    _ => {
                        once!(slot, "a shader writes through a root view the title did not set");
                        None
                    }
                };
                debug_assert!(ours.is_none(), "{ours:?} of u{slot} is not bound");
                let table = crate::pipeline::host::tabled(slot, ViewKind::Uav, bounded, feedback);
                if !self.root_uav(list, address, param, compute, writes, table) {
                    return false;
                }
            }
        }
        // Depth textures it writes through unordered access: their colour
        // twins hold what they lack from here on.
        list.twins_written();
        #[cfg(feature = "diagnostics")]
        if let Some(hash) = crate::slot_trace::traced(p.stages.iter().map(|s| s.shader.hash.as_str())) {
            let heap = self
                .heaps
                .iter()
                .filter(|&&h| h != 0)
                .map(|&h| crate::descriptor::heap(h as This))
                .find(|h| !h.samplers());
            crate::slot_trace::draw(&hash, || self.op_text("traced".to_owned(), compute), heap);
        }
        true
    }

    /// Binds a root UAV: a raw unordered access view of the title buffer's
    /// host copy from `address` on, as a one-view table (a null view
    /// without an address, without a host copy shaders can write, or at an
    /// address not on 16 bytes), or as a root descriptor with
    /// `VICTORY_ROOT_SRV_DIRECT=1` (the dispatch is dropped then if there
    /// is nothing to bind). With `writes`, what the shader stored is copied
    /// back into title memory when the list has run. False if the draw
    /// must be dropped.
    /// shortcut: a root view has no size: the view, the refresh and the
    /// copy back cover all that is left of the title's buffer
    /// (`VICTORY_ROOT_UAV_MB` sets a limit for all three).
    fn root_uav(
        &mut self,
        list: &HostList,
        address: Option<u64>,
        param: u32,
        compute: bool,
        writes: bool,
        table: bool,
    ) -> bool {
        const UNORDERED: i32 = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0;
        static LIMIT: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
        let limit = *LIMIT.get_or_init(|| {
            std::env::var("VICTORY_ROOT_UAV_MB")
                .ok()
                .and_then(|v| v.parse::<u64>().ok())
                .map_or(u64::MAX, |mb| mb << 20)
        });
        let find = |a: u64| {
            let s = crate::shadow::find(a, 1)?;
            // SAFETY: a live buffer.
            let flags = unsafe { s.buffer.GetDesc() }.Flags;
            if flags.0 & UNORDERED == 0 {
                once!("a root UAV of a buffer whose host copy shaders cannot write");
                return None;
            }
            Some(s)
        };
        let ready = |a: u64, s: &std::sync::Arc<crate::shadow::Shadow>| {
            let len = s.left(a).min(limit);
            s.refresh(list, a, len);
            if writes {
                s.gpu_writes(list, a, len);
            }
        };
        if !table {
            let Some((a, s)) = address.and_then(|a| Some((a, find(a)?))) else {
                once!("a root UAV with nothing to bind: the draw is dropped");
                return false;
            };
            ready(a, &s);
            // From the 16 bytes below: the shader adds the rest.
            // SAFETY: a live buffer.
            let base = unsafe { s.buffer.GetGPUVirtualAddress() };
            let gpu = base + ((s.gpu(a) - base) & !15);
            // SAFETY: an open list; the address is in a live buffer.
            unsafe {
                if compute {
                    list.list.SetComputeRootUnorderedAccessView(param, gpu);
                } else {
                    list.list.SetGraphicsRootUnorderedAccessView(param, gpu);
                }
            }
            return true;
        }
        let heap = match self.heaps[0] {
            0 => None,
            h => Some(crate::descriptor::heap(h as This)),
        };
        let Some((heap, host)) = heap.and_then(|h| Some((h, h.host()?))) else {
            once!("a root UAV without a bound view heap: the draw is dropped");
            return false;
        };
        let key = (std::ptr::from_ref(heap) as usize, address.unwrap_or(0));
        let (index, shadow) = match self.root_uav_slots.get(&key) {
            Some((index, shadow)) => (*index, address.zip(shadow.clone())),
            None => {
                let shadow = address.and_then(|a| find(a).map(|s| (a, s)));
                let Some(index) = host.dynamic(1) else {
                    return false;
                };
                self.dynamic.push((key.0, index, 1));
                if let Some((a, s)) = &shadow {
                    // SAFETY: a live buffer.
                    let base = unsafe { s.buffer.GetGPUVirtualAddress() };
                    let offset = s.gpu(*a) - base;
                    // Raw views start on 16 bytes: from the 16 bytes
                    // below, and the shader adds the rest to its offsets
                    // (`victory_shader::emit::USER_VIEW_BIAS`). (An address
                    // not on 16 bytes got a null view at first: the
                    // builder's counters are at such addresses.)
                    let bias = offset & 15;
                    host.raw_uav_at(index, &s.buffer, offset - bias, s.left(*a).min(limit) + bias);
                }
                if shadow.is_none() {
                    host.null_raw_uav_at(index);
                }
                self.root_uav_slots
                    .insert(key, (index, shadow.as_ref().map(|(_, s)| s.clone())));
                (index, shadow)
            }
        };
        if let Some((a, s)) = &shadow {
            ready(*a, s);
        }
        let handle = host.gpu_handle(index);
        // SAFETY: an open list; the slot is in the bound view heap.
        unsafe {
            if compute {
                list.list.SetComputeRootDescriptorTable(param, handle);
            } else {
                list.list.SetGraphicsRootDescriptorTable(param, handle);
            }
        }
        true
    }

    /// For a pixel program the console runs only for samples that passed
    /// the depth test (its translation reads
    /// `victory_shader::emit::USER_DEPTH_VIEW`): the view index of the
    /// bound depth target and the outcomes of the draw's depth test that
    /// fail, which the program tests before its memory writes; 0, 0 (the
    /// test off) unless the pipeline's test is a plain depth test
    /// ([`HostPipeline::guard_func`]), the depth view is read-only and its
    /// program reads that same texture through a view of its own
    /// (`reads_depth`, so it is already in the read states its view needs:
    /// the title's own sign that the target is the scene's depth and not
    /// written here), the view is one the program can read at its pixel
    /// ([`depth_view_refusal`]) of float depth ([`guard_read_words`]), the
    /// switch allows it ([`DepthGuard`]; `wave`: its lanes take values from
    /// outside their quad) and the host makes the view. What the draw got
    /// is kept for its count ([`State::depth_guard_outcome`]); why not is
    /// logged once per program and reason.
    fn depth_guard_words(
        &mut self,
        p: &HostPipeline,
        hash: &str,
        reads_depth: bool,
        wave: bool,
    ) -> (u32, u32) {
        match self.depth_guard_view(p, reads_depth, wave) {
            Ok(words) => {
                self.depth_guard_outcome = Some(GuardOutcome::Guarded);
                type Seen = std::sync::Mutex<std::collections::HashSet<String>>;
                static SEEN: std::sync::OnceLock<Seen> = std::sync::OnceLock::new();
                let mut seen = SEEN.get_or_init(Default::default).lock().unwrap_or_else(|e| e.into_inner());
                if !seen.contains(hash) {
                    seen.insert(hash.to_owned());
                    DEPTH_GUARD_PROGRAMS[0].fetch_add(1, Ordering::Relaxed);
                    tracing::info!(
                        shader = hash,
                        view = format_args!("{:#x}", words.0),
                        fail = words.1,
                        wave,
                        "depth test before the memory writes (logged once)"
                    );
                }
                words
            }
            Err(reason) => {
                self.depth_guard_outcome = Some(depth_guard_off(hash, reason));
                (0, 0)
            }
        }
    }

    /// See [`State::depth_guard_words`]: the view index and the failing
    /// outcomes, or why there are none. What the draw itself rules out
    /// comes first, the switch after it, so with the switch off its count
    /// still shows what the draws would get.
    fn depth_guard_view(
        &mut self,
        p: &HostPipeline,
        reads_depth: bool,
        wave: bool,
    ) -> Result<(u32, u32), &'static str> {
        let fail = depth_fail_mask(p.guard_func?);
        if fail == 0 {
            return Err(DEPTH_PASSES_ALL);
        }
        if self.depth == 0 {
            return Err(DEPTH_GUARD_NO_TARGET);
        }
        if self.depth_state != DEPTH_READ {
            return Err(DEPTH_VIEW_WRITABLE);
        }
        if !reads_depth {
            return Err(DEPTH_GUARD_NOT_READ);
        }
        let texture =
            crate::resource::host_resource(self.depth as This).ok_or(DEPTH_GUARD_NO_TEXTURE)?;
        // SAFETY: a live texture.
        let d = unsafe { texture.GetDesc() };
        if let Some(why) = depth_view_refusal(self.depth_desc.as_ref(), &d) {
            return Err(why);
        }
        let words = guard_read_words(d.Format.0 as u32)?;
        if let Some(reason) = DepthGuard::current().refusal(wave) {
            return Err(reason);
        }
        let heap = match self.heaps[0] {
            0 => None,
            h => Some(crate::descriptor::heap(h as This)),
        };
        let (heap, host) = heap.and_then(|h| Some((h, h.host()?))).ok_or(DEPTH_GUARD_NO_HEAP)?;
        let key = (std::ptr::from_ref(heap) as usize, texture.as_raw() as usize);
        let slot = match self.depth_guard_slots.get(&key) {
            Some(&slot) => slot,
            None => {
                let slot = host.dynamic(1).ok_or(DEPTH_GUARD_NO_SLOT)?;
                self.dynamic.push((key.0, slot, 1));
                // Mip 0 of the depth plane in its readable format, spelled
                // out from the host copy's format: a view without a
                // description came out null for a target the title made
                // typeless (the scene depth), and the test then passed
                // every sample (`depth_read_words`). Not made: no test,
                // and the slot is kept as such for the list.
                let made = host.make_at(slot, &View::Shader(self.depth, Some(words)));
                depth_guard_view_made(self.depth, d.Format.0 as u32, &words, made);
                let slot = made.then_some(slot);
                self.depth_guard_slots.insert(key, slot);
                slot
            }
        };
        let slot = slot.ok_or(DEPTH_GUARD_NO_VIEW)?;
        Ok((host.shader_index(slot), fail))
    }

    /// Binds a root SRV as a one-view table
    /// ([`crate::pipeline::host::bounded_root_srvs`]): a raw view of the
    /// title buffer's host copy from `address` to the copy's end, or a null
    /// view (no address, no host copy, or an address not on 16 bytes). One
    /// dynamic slot per address per list, given back with the list's
    /// others. False if no slot could be had or no view heap is bound.
    fn root_srv_table(
        &mut self,
        list: &HostList,
        address: Option<u64>,
        param: u32,
        compute: bool,
        biased: bool,
    ) -> bool {
        let heap = match self.heaps[0] {
            0 => None,
            h => Some(crate::descriptor::heap(h as This)),
        };
        let Some((heap, host)) = heap.and_then(|h| Some((h, h.host()?))) else {
            once!("a root SRV without a bound view heap: the draw is dropped");
            return false;
        };
        // A view that begins early is another view than one that does not
        // (title addresses stay below bit 63).
        let key = (
            std::ptr::from_ref(heap) as usize,
            address.unwrap_or(0) | u64::from(biased) << 63,
        );
        let (index, shadow) = match self.root_srv_slots.get(&key) {
            Some((index, shadow)) => (*index, address.zip(shadow.clone())),
            None => {
                let shadow = address.and_then(|a| crate::shadow::find(a, 1).map(|s| (a, s)));
                let Some(index) = host.dynamic(1) else {
                    return false;
                };
                self.dynamic.push((key.0, index, 1));
                self.root_srv_slots
                    .insert(key, (index, shadow.as_ref().map(|(_, s)| s.clone())));
                match &shadow {
                    Some((a, s)) => {
                        // SAFETY: a live buffer.
                        let base = unsafe { s.buffer.GetGPUVirtualAddress() };
                        let offset = s.gpu(*a) - base;
                        if biased {
                            // From the 16 bytes below; the shader adds the
                            // rest (`victory_shader::emit::USER_VIEW_BIAS`).
                            let bias = offset & 15;
                            host.raw_at(index, &s.buffer, offset - bias, s.left(*a) + bias);
                        } else if offset.is_multiple_of(16) {
                            host.raw_at(index, &s.buffer, offset, s.left(*a));
                        } else {
                            // Raw views start on 16 bytes; one from the
                            // aligned start would shift every read.
                            once!(
                                address = format_args!("{a:#x}"),
                                "a root SRV not on 16 bytes reads zeros"
                            );
                            host.null_raw_at(index);
                        }
                    }
                    None => host.null_raw_at(index),
                }
                (index, shadow)
            }
        };
        // As for root descriptors (`root_view`): all that is left of the
        // buffer is brought up to date. The first 1 MiB only left what lay
        // past it stale (most mesh vertex streams reach further).
        if let Some((a, s)) = &shadow {
            s.refresh(list, *a, s.left(*a));
        }
        let handle = host.gpu_handle(index);
        // SAFETY: an open list; the slot is in the bound view heap.
        unsafe {
            if compute {
                list.list.SetComputeRootDescriptorTable(param, handle);
            } else {
                list.list.SetGraphicsRootDescriptorTable(param, handle);
            }
        }
        true
    }

    /// For a shader that reads the format kind of views of the view heap
    /// (`victory_shader::emit::SLOT_VIEW_KINDS`): the GPU address of the
    /// heap's table of element strides, which holds the kinds beside them,
    /// held by `list`.
    /// shortcut: the table is written when the title's slot is mirrored
    /// and read when the list runs, as for the strides: a slot written
    /// again in between is read with its new kind. A table's dynamic slots
    /// have their kinds past the title's (`HostHeap::make_at`), written
    /// when the table is made.
    fn heap_kinds(&self, list: &HostList) -> Option<u64> {
        let heap = self
            .heaps
            .iter()
            .filter(|&&h| h != 0)
            .map(|&h| crate::descriptor::heap(h as This))
            .find(|h| !h.samplers())?;
        let host = heap.host()?;
        let gpu = host.strides_gpu()?;
        // The list may outlive the title's heap object, which owns the
        // table. (A key apart from the buffer pass's, `heap_list_key`.)
        if list.first_use(gpu as usize | 3)
            && let Some(buffer) = host.strides_buffer()
        {
            list.keep(buffer);
        }
        Some(gpu)
    }

    /// For a shader that picks buffers from the view heap by an index it
    /// computes (SM 6.6 dynamic resources): the GPU address of the heap's
    /// table of element strides, with every buffer view of the heap given
    /// its host slot and its memory brought up to date when `list` is
    /// submitted. Tables tell us which views a draw reads; nothing tells
    /// us which of the heap's a computed index names, so all of them are
    /// made ready, once per list and heap (the pass itself once per frame
    /// and heap, [`HeapScope`]).
    /// shortcut: the buffers are read, not written: what such a shader
    /// writes through a picked unordered access view stays in the host
    /// copy. A list refreshes them where it first runs such a shader;
    /// title writes recorded later in the same list are not seen.
    fn heap_buffers(&self, list: &HostList, _p: &HostPipeline) -> Option<u64> {
        let heap = self
            .heaps
            .iter()
            .filter(|&&h| h != 0)
            .map(|&h| crate::descriptor::heap(h as This))
            .find(|h| !h.samplers())?;
        let host = heap.host()?;
        let gpu = host.strides_gpu()?;
        #[cfg(feature = "diagnostics")]
        note_view_heap(1, std::ptr::from_ref(host) as usize);
        let scoped = heap_scope();
        // `VICTORY_SLOT_NOW` (`crate::slot_now`): slots the title wrote that
        // were made at the write are taken by the next list asking for the
        // heap, at its first ask or a later draw ([`drain_at_once`]).
        let slot_now = crate::slot_now::on();
        if slot_now {
            host.at_once().picked();
        }
        // Once per list and heap, as textures are once per list and
        // texture. (`VICTORY_HEAP_SCOPE=0`: once per list.)
        const ONCE: usize = usize::MAX - 0x5e;
        if !list.first_use(if scoped { heap_list_key(gpu) } else { ONCE }) {
            if slot_now && host.at_once().queued() {
                drain_at_once(list, heap, host, Drain::Later);
            }
            return Some(gpu);
        }
        // The list may outlive the title's heap object, which owns the table.
        if let Some(buffer) = host.strides_buffer() {
            list.keep(buffer);
        }
        // The pass itself once per frame and heap: per list it ran up to 51
        // times a frame over 81,000 views and 4,100 host copies, 18 s of
        // every frame (2026-11-24, run 11).
        // shortcut: what the title writes into such buffers between lists
        // of one frame is seen a frame late.
        static FRAME: AtomicU64 = AtomicU64::new(u64::MAX);
        let frame = crate::frame::current();
        // Diagnostics (`VICTORY_GEO_CHECK`): the heap's key and the list's
        // programs, for its look at submission (`crate::geo_lag`).
        #[cfg(feature = "diagnostics")]
        let geo = crate::geo_lag::on().then(|| {
            let programs: Vec<&str> = _p.stages.iter().map(|s| s.shader.hash.as_str()).collect();
            (std::ptr::from_ref(host) as usize, programs.join("/"), host.geo.clone(), crate::queue::presented() + 1)
        });
        // `VICTORY_PICK_FRESH` (`crate::pick_fresh`, counting only): the
        // heap, for the look after this list's submission's steps.
        let fresh = crate::pick_fresh::on().then(|| std::ptr::from_ref(host) as usize);
        let claimed = claim_frame(if scoped { &host.buffer_scope.frame } else { &FRAME }, frame);
        if slot_now {
            drain_at_once(list, heap, host, if claimed { Drain::Pass } else { Drain::First });
        }
        if !claimed {
            #[cfg(feature = "diagnostics")]
            if let Some((key, programs, notes, listed)) = geo {
                list.defer_host(move || crate::geo_lag::picked(key, frame, listed, &programs, &notes));
            }
            if let Some(key) = fresh {
                list.defer_host(move || crate::pick_fresh::picked(key, frame));
            }
            return Some(gpu);
        }
        let started = std::time::Instant::now();
        // Per host heap: the host copy and range each slot's buffer view
        // reads, kept from pass to pass. Only the slots written since the
        // last pass are looked at again (83,000 slots a pass otherwise, 0.1 s
        // at best); all of them every 16 passes, because a view of a
        // released resource goes stale without a write, and a slot written
        // before its memory had a host copy is only made then. Held by the
        // host heap; with `VICTORY_HEAP_SCOPE=0` by its address, so that a
        // heap made where a freed one was finds the freed one's.
        static RANGES: std::sync::Mutex<Option<std::collections::HashMap<usize, BufferSweep>>> =
            std::sync::Mutex::new(None);
        let (looked, views, copies, bytes, spans) = {
            let mut own;
            let mut shared;
            let sweep: &mut BufferSweep = if scoped {
                own = host.buffer_scope.sweep.lock().unwrap_or_else(|e| e.into_inner());
                &mut own
            } else {
                shared = RANGES.lock().unwrap_or_else(|e| e.into_inner());
                shared.get_or_insert_with(Default::default).entry(std::ptr::from_ref(host) as usize).or_default()
            };
            let slots = sweep.slots(host.buffer_changes(), || host.buffer_slots());
            let ranges = &mut sweep.ranges;
            // Whether the device was there before the pass: a view that removes
            // it is named below.
            static GONE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
            let alive = !GONE.load(Ordering::Relaxed) && crate::descriptor::host::device_removed().is_none();
            for (n, &index) in slots.iter().enumerate() {
                ranges.remove(&index);
                let Some(handle) = heap.handle(index) else {
                    continue;
                };
                let Some(view) = host.mirror(index, handle, true) else {
                    continue;
                };
                // Every 64 views while the device lives (a cheap query).
                if alive
                    && n % 64 == 63
                    && let Some(why) = crate::descriptor::host::device_removed()
                {
                    GONE.store(true, Ordering::Relaxed);
                    let last: Vec<String> = slots[n - 63..=n]
                        .iter()
                        .filter_map(|&i| crate::descriptor::view(heap.handle(i)?).map(|v| format!("{i}: {v:?}")))
                        .map(|s| s.chars().take(200).collect())
                        .collect();
                    tracing::error!(why, slot = index, "the host device went while buffer views of the heap were made; one of: {last:#?}");
                    crate::host::log_removal_context();
                    // The run ends here (`crate::host::fail`), not after
                    // more calls into the lost device.
                    crate::host::fail(format_args!("the host device went while buffer views of the heap were made"));
                }
                // The copy the slot shows (`buffer_copy`), not the one the
                // view's range alone would find; a slot that shows another
                // is counted, and made again on it with
                // `VICTORY_SLOT_FOLLOW=1` (`crate::bound_slots`).
                let kind = view_kind(&view).unwrap_or(ResourceType::Srv);
                let (copy, _elsewhere) = bound_copy(host, index, Some(handle), &view, crate::bound_slots::PATH_HEAP_PASS, kind);
                let Some((shadow, address, len)) = copy else {
                    continue;
                };
                #[cfg(feature = "diagnostics")]
                if _elsewhere {
                    HEAP_VIEWS_ELSEWHERE.fetch_add(1, Ordering::Relaxed);
                }
                ranges.insert(index, (shadow, address, address + len));
            }
            let views = ranges.len() as u32;
            // Per host copy, the span its picked views cover.
            let mut spans: std::collections::HashMap<usize, (std::sync::Arc<crate::shadow::Shadow>, u64, u64)> =
                std::collections::HashMap::new();
            for (shadow, from, to) in ranges.values() {
                let key = std::sync::Arc::as_ptr(shadow) as usize;
                let span = spans.entry(key).or_insert_with(|| (shadow.clone(), *from, *to));
                span.1 = span.1.min(*from);
                span.2 = span.2.max(*to);
            }
            let bytes: u64 = spans.values().map(|s| s.2 - s.1).sum();
            let copies = spans.len();
            // Memory that is not write-watched is copied whole by every refresh.
            // It was once refreshed only every 120 frames (unmapped pages read
            // one by one cost 14 GB a frame in run 11, before they were
            // remembered): streamed geometry then drew from stale buffers, and
            // the garbage ended runs (the card stopped answering 14-90 frames
            // into the opening cutscene; with every frame it ran on). The pass
            // costs some 30 ms a frame this way.
            // `VICTORY_UNWATCHED_FRAMES` sets the interval (1: every frame).
            static EVERY: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
            let every = *EVERY.get_or_init(|| {
                std::env::var("VICTORY_UNWATCHED_FRAMES")
                    .ok()
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(1)
            });
            // By the copy's number: a copy made where one let go was
            // (`shadow::let_go_idle`) has never been refreshed. Per heap (each
            // heap's lists get their own refresh), or with
            // `VICTORY_HEAP_SCOPE=0` one for the process.
            static WHOLE: std::sync::Mutex<Option<std::collections::HashMap<u64, u64>>> = std::sync::Mutex::new(None);
            let mut legacy;
            let whole = if scoped {
                &mut sweep.whole
            } else {
                legacy = WHOLE.lock().unwrap_or_else(|e| e.into_inner());
                legacy.get_or_insert_with(Default::default)
            };
            spans.retain(|_, (shadow, ..)| !shadow.unwatched() || unwatched_due(whole, shadow.id(), frame, every));
            if scoped {
                sweep.forget_due(frame, every);
            }
            (slots.len(), views, copies, bytes, spans)
        };
        for (shadow, from, to) in spans.values() {
            shadow.refresh(list, *from, to - from);
        }
        // Diagnostics (`VICTORY_GEO_CHECK`): at this list's step in its
        // submission, after the asking, the guards of the spans refreshed
        // here are taken; the lists picking from the heap are looked at
        // after their submission's steps (`crate::geo_lag`).
        #[cfg(feature = "diagnostics")]
        if let Some((key, programs, notes, listed)) = geo {
            let plan = crate::geo_lag::plan(key, || spans.values().map(|(shadow, from, to)| (shadow.id(), *from, *to)));
            list.defer_host(move || {
                crate::geo_lag::pass_copied(key, frame, listed, &plan);
                crate::geo_lag::picked(key, frame, listed, &programs, &notes);
            });
        }
        if let Some(key) = fresh {
            let plan = crate::pick_fresh::plan(spans.values().map(|(shadow, from, to)| (shadow.id(), *from, *to, !shadow.unwatched())));
            list.defer_host(move || {
                crate::pick_fresh::publish(key, frame, &plan);
                crate::pick_fresh::picked(key, frame);
            });
        }
        self.heap_textures(list, heap, host);
        HEAP_BUFFER_PASSES.fetch_add(1, Ordering::Relaxed);
        HEAP_BUFFER_MICROS.fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
        static LOGGED: AtomicU64 = AtomicU64::new(0);
        // The first pass and every growth of the set by half.
        let seen = LOGGED.load(Ordering::Relaxed);
        if u64::from(views) > seen + seen / 2 {
            LOGGED.store(u64::from(views), Ordering::Relaxed);
            tracing::info!(
                slots = looked,
                views,
                copies,
                mb = bytes >> 20,
                ms = started.elapsed().as_millis(),
                "buffer views of the heap made ready for shaders that pick them by index"
            );
        }
        Some(gpu)
    }

    /// Runs the pass that uploads textures picked by index
    /// ([`State::heap_textures`]) where nothing has asked for it yet
    /// ([`early_budgets`]): once a frame for a few milliseconds, at the
    /// frame's first draw with a view heap set, and with a larger budget
    /// of its own before every draw whose pixel shader is one of the
    /// title's bake programs. The uploads are recorded into `list` ahead
    /// of the draw being bound, as the world's pass records them.
    fn early_textures(&self, list: &HostList, p: &HostPipeline, compute: bool) {
        let (early_ms, bake_ms) = early_budgets();
        if compute || (early_ms == 0 && bake_ms == 0) {
            return;
        }
        let bake = bake_ms > 0
            && p.stages.iter().any(|s| BAKE_PIXEL_SHADERS.contains(&s.shader.hash.as_str()));
        static FRAME: AtomicU64 = AtomicU64::new(u64::MAX);
        // The milliseconds this frame's bake draws have taken so far: a
        // frame has several, and together they get `bake_ms`.
        static BAKED_MS: AtomicU64 = AtomicU64::new(0);
        let frame = crate::frame::current();
        let first = FRAME.swap(frame, Ordering::Relaxed) != frame;
        if first {
            BAKED_MS.store(0, Ordering::Relaxed);
        }
        let left = bake_ms.saturating_sub(BAKED_MS.load(Ordering::Relaxed));
        let budget = if bake && left > 0 {
            // What a bake may read must be there now: up to 2 GiB.
            (left, 2 << 30)
        } else if first && early_ms > 0 {
            (early_ms, 64 << 20)
        } else {
            return;
        };
        let Some(heap) = self
            .heaps
            .iter()
            .filter(|&&h| h != 0)
            .map(|&h| crate::descriptor::heap(h as This))
            .find(|h| !h.samplers())
        else {
            return;
        };
        let Some(host) = heap.host() else {
            return;
        };
        let bake = bake && left > 0;
        let n = EARLY_TEXTURE_PASSES[usize::from(bake)].fetch_add(1, Ordering::Relaxed) + 1;
        if bake && n.is_power_of_two() {
            let [slots, due, ..] = HEAP_TEXTURES_QUEUE.each_ref().map(|c| c.load(Ordering::Relaxed));
            tracing::info!(
                frame,
                bakes = n,
                queued_at_the_last_pass = slots,
                due_at_the_last_pass = due,
                uploaded_so_far = HEAP_TEXTURES.load(Ordering::Relaxed),
                "a draw of the title's decoration bake: textures picked by index are uploaded first (VICTORY_BAKE_TEXTURES_MS=0: not)"
            );
        }
        let began = std::time::Instant::now();
        PASS_BUDGET.set(Some(budget));
        self.heap_textures(list, heap, host);
        PASS_BUDGET.set(None);
        if bake {
            BAKED_MS.fetch_add(began.elapsed().as_millis() as u64, Ordering::Relaxed);
        }
    }

    /// The queue's side of the card accounting line
    /// (`crate::resource::card_accounting`, which says what the line
    /// holds): the slots that are due, by what their texture has on the
    /// card. Off unless `VICTORY_CARD_ACCOUNTING=1`; then at the first pass
    /// that finds the card without room, and every five seconds after it.
    /// Nothing is made, uploaded or counted as used here. For 18,000 due
    /// slots: 18,000 looks at a title slot and at the texture it views, a
    /// lock each, some milliseconds of the thread that records the frame.
    fn card_accounting(
        heap: &crate::descriptor::Heap,
        host: &crate::descriptor::host::HostHeap,
        frame: u64,
        room: bool,
    ) {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !*ON.get_or_init(|| std::env::var_os("VICTORY_CARD_ACCOUNTING").is_some_and(|v| v == "1")) {
            return;
        }
        // When the next line is due (0: none yet, the card has had room).
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let now = crate::host::now_ms().max(1);
        let next = NEXT.load(Ordering::Relaxed);
        let due_now = if next == 0 { !room } else { now >= next };
        if !due_now || NEXT.compare_exchange(next, now + 5000, Ordering::Relaxed, Ordering::Relaxed).is_err() {
            return;
        }
        // Due slots; of them uploaded before; of them viewing nothing the
        // title fills; and the textures (each once) whose host copy is
        // alive, with their bytes on the card.
        let mut due = [0u64; 5];
        // Textures (each once) that never had a host copy, and ones whose
        // host copy was let go: where their memory is, and its bytes.
        let (mut never, mut gone) = (Vec::new(), Vec::new());
        let mut seen = std::collections::BTreeSet::new();
        for (index, uploaded) in host.texture_slots_all_due(frame) {
            due[0] += 1;
            due[1] += u64::from(uploaded);
            let state = match heap.handle(index).and_then(crate::descriptor::view) {
                Some(View::Placed(false, resource, desc)) if resource[0] != 1 => {
                    let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
                    match crate::resource::placed_known(address, &resource) {
                        Some(texture) => crate::resource::copy_state(texture),
                        // No title texture was made for it: the pass never
                        // got as far as making one.
                        None => Some((0, crate::resource::placed_bytes(&resource).unwrap_or(0), address)),
                    }
                }
                Some(View::Shader(object, _)) if crate::resource::title_fills(object as This) => {
                    crate::resource::copy_state(object as This)
                }
                _ => None,
            };
            let Some((state, bytes, memory)) = state else {
                due[2] += 1;
                continue;
            };
            if !seen.insert(memory) {
                continue;
            }
            match state {
                2 => {
                    due[3] += 1;
                    due[4] += bytes;
                }
                1 => gone.push((memory, bytes)),
                _ => never.push((memory, bytes)),
            }
        }
        crate::resource::card_accounting(room, due, never, gone);
    }

    /// The texture side of [`State::heap_buffers`]: textures the title fills
    /// itself (streamed pages, layout-library copies) whose views sit in the
    /// view heap are created (placed textures have no host texture until
    /// something reads them) and uploaded, as a table read would do, for
    /// shaders that pick them by a computed index. Within a budget of bytes
    /// per frame and in all; the rest waits for later lists and frames.
    /// The most recently written slots first (`TextureQueue::due`); slots
    /// draws read through tables are not in the queue.
    /// shortcut: uploaded once, and again only when the title rewrites the
    /// slot. A placed texture not all mapped yet is uploaded with what is
    /// there and looked at again (1, 2, 4, ... frames later, at most about
    /// a second): uploaded again when more of it is mapped. Pages mapped
    /// in place of others, and contents changed with no descriptor write,
    /// are missed (hook the page-mapping events for those).
    /// `VICTORY_HEAP_TEXTURES=0` turns it off.
    fn heap_textures(
        &self,
        list: &HostList,
        heap: &crate::descriptor::Heap,
        host: &crate::descriptor::host::HostHeap,
    ) {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !*ON.get_or_init(|| std::env::var_os("VICTORY_HEAP_TEXTURES").is_none_or(|v| v != "0")) {
            // `VICTORY_SHOW_AFTER` (`crate::show_after`) holds slots at
            // makings the pass has no part in too (a texture object's
            // waiting slots, a draw's table of dynamic slots), and only
            // here are they shown once their upload has run, or given up:
            // so also with the pass off, or they would stay held for good.
            if crate::show_after::on() {
                host.show_after_finish(crate::frame::current());
            }
            return;
        }
        /// Bytes of texture memory staged per frame.
        // `VICTORY_TEXTURE_STAGE_MB` raises it: a backlog of tens of thousands of
        // textures (a scene's first minutes) then drains in fewer frames.
        static PER_FRAME_MB: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
        let per_frame: u64 = *PER_FRAME_MB.get_or_init(|| {
            std::env::var("VICTORY_TEXTURE_STAGE_MB").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(192)
        }) << 20;
        static FRAME: AtomicU64 = AtomicU64::new(u64::MAX);
        static SPENT: AtomicU64 = AtomicU64::new(0);
        let frame = crate::frame::current();
        if FRAME.swap(frame, Ordering::Relaxed) != frame {
            SPENT.store(0, Ordering::Relaxed);
        }
        // `VICTORY_TEXTURE_STANDIN` (`crate::standin`): stand-ins whose fill
        // has run are shown, slots whose whole copy's upload has run switch
        // to it; slots seen read that the pass refuses get one (at most
        // `STANDINS_IN_PASS` a pass).
        let standin = crate::standin::on();
        const STANDINS_IN_PASS: usize = 64;
        let mut standins_asked = 0;
        if standin {
            host.standin_finish(frame);
        }
        // `VICTORY_TEXTURE_SWAP` (`crate::swap`): slots that kept their old
        // copy change over to the new one once its upload has run.
        let swap = crate::swap::on();
        if swap {
            host.swap_finish(frame);
        }
        // `VICTORY_SHOW_AFTER` (`crate::show_after`): slots held back until
        // their copy's first upload has run are made from their views.
        if crate::show_after::on() {
            host.show_after_finish(frame);
        }
        // No more of them are made while the card has no room
        // (`resource::room_balance`): by what is alive now, not by what was
        // ever staged (4 GB in all, after which later textures stayed empty
        // for the run). The ones nothing names any more are let go, which
        // makes room again: so the slots are still looked at (the pass
        // returned here, and a slot whose texture had been streamed out
        // kept its host copy for as long as the card was full).
        // With room made for due slots (`crate::room`), what is under the
        // line is handed out slot by slot, and what does not fit is asked
        // of idle host copies after the pass.
        let balance = crate::resource::room_balance();
        let mut left = balance.left;
        let room = left > 0;
        let make_room = crate::room::on();
        // The bytes the slots refused for want of room would take, and of
        // them those of slots read lately (`crate::room::lately`).
        let mut wanted = 0u64;
        let mut read_wanted = 0u64;
        if !room {
            HEAP_TEXTURES_FULL.fetch_add(1, Ordering::Relaxed);
            once!("textures picked by index: the card has no room for more; they wait");
        }
        let mut refused = 0;
        // What copies made small may take over the line (`small_allowance`),
        // less what the card is over it by already.
        let mut extra = small_allowance().saturating_sub(balance.over);
        // Slots whose texture's memory the runtime mapped, unmapped or
        // wrote since the last pass are due again.
        host.texture_slots_remapped(frame);
        // Null slots the shaders were seen reading lately, and that the
        // queue does not hold, are put in it (`VICTORY_SEEN_FIRST`), at
        // most `SEEN_QUEUED_MAX` a frame: they are served first below.
        if let Some((frames, _)) = crate::descriptor::host::seen_first() {
            static SEEN_FRAME: AtomicU64 = AtomicU64::new(u64::MAX);
            static SEEN_LEFT: AtomicU64 = AtomicU64::new(0);
            if SEEN_FRAME.swap(frame, Ordering::Relaxed) != frame {
                SEEN_LEFT.store(crate::descriptor::host::SEEN_QUEUED_MAX as u64, Ordering::Relaxed);
            }
            let left = SEEN_LEFT.load(Ordering::Relaxed);
            if left > 0 {
                let wanted = |index: u32| {
                    crate::feedback::sampled_within(index, frames)
                        && heap.handle(index).and_then(crate::descriptor::view).is_some_and(|view| uploads(&view))
                };
                let n = host.texture_slots_seen(&crate::feedback::recent(), frame, left as usize, &wanted) as u64;
                let _ = SEEN_LEFT.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |l| Some(l.saturating_sub(n)));
                HEAP_PASS_SEEN[1].fetch_add(n, Ordering::Relaxed);
            }
        }
        // What stays null of the slots the shaders were seen reading.
        seen_null(heap, host, frame);
        // Seen-first sizing (`crate::feedback::seen_size`): the room slots
        // seen read ask, and the part of what copies made small may put
        // over the line that slots not seen read leave them.
        let size = crate::feedback::seen_size();
        let seen_frames = crate::feedback::seen_frames();
        let mut seen_wanted = 0u64;
        let keep_small = if size { small_allowance() / 2 } else { 0 };
        let mut unseen_refused = 0;
        // Copies made without top mips whose memory is all there now.
        let mut whole_now: Vec<(This, usize, u64)> = Vec::new();
        // Refusals of slots that could be made small, for the stop
        // (`VICTORY_TEXTURE_REFUSED_BREAK=small`).
        let mut shrinkable_refused = 0;
        // A replay makes every due slot ready in its first pass: the run's
        // were made ready over the frames before the capture, the replay's
        // all wait at once (snap10: over 11,000 placed textures with
        // snapshots alone), and 4,096 a pass left most of
        // the heap's textures null in the frames replayed.
        // `VICTORY_REPLAY_HEAP_BUDGET=1` keeps the run's budgets.
        #[cfg(feature = "diagnostics")]
        let unbounded = crate::replay::replaying()
            && std::env::var_os("VICTORY_REPLAY_HEAP_BUDGET").is_none_or(|v| v != "1");
        #[cfg(not(feature = "diagnostics"))]
        let unbounded = false;
        let (due, census, ahead, seen_ahead) =
            host.texture_slots_due(frame, if unbounded { usize::MAX } else { 4096 });
        // The due slots by age and by whether they were read lately, once in
        // `AGES_FRAMES` frames (`crate::room::lately`): a walk of the whole
        // queue, tens of thousands of slots after a cut.
        {
            const AGES_FRAMES: u64 = 30;
            static AGES_FRAME: AtomicU64 = AtomicU64::new(u64::MAX);
            let last = AGES_FRAME.load(Ordering::Relaxed);
            if frame.abs_diff(last) >= AGES_FRAMES
                && AGES_FRAME.compare_exchange(last, frame, Ordering::Relaxed, Ordering::Relaxed).is_ok()
            {
                for (count, now) in crate::room::lately::DUE_AGES.iter().zip(host.texture_due_ages(frame)) {
                    count.store(now, Ordering::Relaxed);
                }
            }
        }
        // Texture feedback: what the slots shaders were last seen reading
        // are here, for its log line.
        crate::feedback::census(|slots| host.feedback_census(slots, frame));
        HEAP_TEXTURES_WAITING.store(census[0], Ordering::Relaxed);
        for (count, now) in HEAP_TEXTURES_QUEUE.iter().zip(census) {
            count.store(now, Ordering::Relaxed);
        }
        // Where the card's memory is, and what the due slots would need
        // (`VICTORY_CARD_ACCOUNTING=1`; a line when the card first has no
        // room, and every five seconds after it).
        Self::card_accounting(heap, host, frame, room);
        // The frames in about four seconds, between 16 and 256: how long a
        // slot with nothing to upload waits at most for its next look. In
        // frames alone it was 120: four minutes at the opening cutscene's
        // half a frame per second, while the title streams by the clock.
        // (About a second before the runtime told of the memory it maps:
        // the looks are now only for what that does not tell.)
        static PASSED: AtomicU64 = AtomicU64::new(0);
        let now = crate::host::now_ms();
        let took = now.saturating_sub(PASSED.swap(now, Ordering::Relaxed)).max(1);
        let most = (4000 / took).clamp(16, 256);
        // What a table entry of a texture a shader samples says.
        let sampled = UsedResource {
            kind: ResourceType::Srv,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 8,
            user_data: 0,
            slot: 0,
        };
        // Also within a time per pass: the pass runs on a thread that
        // records the frame, and making and staging 192 MB of textures took
        // 1.6-2.2 s of each of the world's first twenty frames (run 20).
        // The rest waits for the next frames, as it does past the bytes.
        static SPAN_MS: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
        let span = std::time::Duration::from_millis(*SPAN_MS.get_or_init(|| {
            std::env::var("VICTORY_TEXTURE_STAGE_MS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(250)
        }));
        // A backlog (a scene's first minutes: 22,000 slots due, 2-3 minutes of black
        // surfaces at 192 MB a frame) gets three times the bytes and the time until it
        // drains; `VICTORY_TEXTURE_CATCHUP=0` keeps the plain budget.
        static CATCHUP: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let catchup = *CATCHUP.get_or_init(|| std::env::var_os("VICTORY_TEXTURE_CATCHUP").is_none_or(|v| v != "0"));
        let (per_frame, span) = if catchup && due.len() >= 1024 { (per_frame * 3, span * 3) } else { (per_frame, span) };
        // A run made early (`State::early_textures`) has a budget of its
        // own: its bytes on top of what the frame has spent so far.
        // (Not `most`: that is the longest wait between looks, used below.)
        let (span, bytes_at_most) = match PASS_BUDGET.get() {
            Some((ms, bytes)) => {
                (std::time::Duration::from_millis(ms), SPENT.load(Ordering::Relaxed).saturating_add(bytes))
            }
            None => (span, per_frame),
        };
        let began = std::time::Instant::now();
        let pass = |i: usize| HEAP_PASS[i].fetch_add(1, Ordering::Relaxed);
        pass(HEAP_PASS_PASSES);
        // Blank sources (`crate::relook`): told apart while watched, looked
        // at until filled with the rule; the census's looks of the frame,
        // and the queue's blank slots every 128 frames.
        let (watching, relook) = (crate::relook::watching(), crate::relook::on());
        if watching {
            // The looks at slots called done take of the pass's bytes and
            // time, and none once those are spent.
            let full = !unbounded && SPENT.load(Ordering::Relaxed) >= bytes_at_most;
            SPENT.fetch_add(relook_frame(heap, host, frame, full), Ordering::Relaxed);
        }
        // The slots refused for want of room, and whether each was read
        // lately, counted after the pass (`crate::room::lately::refused`).
        let mut refused_slots: Vec<(u32, bool)> = Vec::new();
        for (n, (index, write, class)) in due.into_iter().enumerate() {
            if !unbounded && (SPENT.load(Ordering::Relaxed) >= bytes_at_most || began.elapsed() > span) {
                pass(HEAP_PASS_STOPPED);
                break;
            }
            // A look of the rule's own at a blank source (`crate::relook`)
            // over the frame's caps: put off, and neither served nor noted
            // as served.
            let checked = host.texture_slot_checked(index);
            if let Some((at, len, print, looks, uploaded)) = checked
                && let Some(due) = crate::relook::put_off_before(
                    relook,
                    &RECHECK_FRAMES,
                    print,
                    looks,
                    len,
                    frame,
                    index,
                    &mut |bytes| crate::relook::take(frame, bytes),
                )
            {
                host.texture_slot_relook(index, write, due, (at, len), print, looks, uploaded);
                continue;
            }
            pass(HEAP_PASS_SERVED + class);
            if n < ahead {
                HEAP_PASS_FIRST.fetch_add(1, Ordering::Relaxed);
            }
            // Served first because the shaders were seen reading it.
            let seen = seen_ahead.get(n).copied().unwrap_or(false);
            if seen {
                HEAP_PASS_SEEN[0].fetch_add(1, Ordering::Relaxed);
            }
            // A placed texture whose memory is not mapped (not streamed in
            // yet, or streamed out again: the heap keeps tens of thousands
            // of such views) gets no host texture; looked at again soon (a
            // title writes a texture's view before its pages are mapped,
            // and the pass runs early in a frame). One of which some is
            // mapped (a texture streaming in: its smaller mips lie at the
            // start of its memory and arrive first) is uploaded with what
            // is there, and again when more is. (It was uploaded again
            // every 120 frames, changed or not; and asked by its first
            // page alone, one whose first page is the one missing counted
            // as not there.)
            // A slot uploaded whole is looked at again a few times
            // (`RECHECK_FRAMES`): the title writes a texture's view, and
            // may fill the texture's memory itself only afterwards, with
            // no descriptor write and nothing from the runtime to tell of
            // it. The host copy then kept what the memory held at the
            // first look for the rest of the run. The look reads 48 KiB;
            // only a changed texture is uploaded again.
            // `VICTORY_HEAP_RECHECK=0`: uploaded once, as before.
            // A slot whose source read blank at the upload has those looks
            // too, and past them is looked at for as long as it stays so
            // (`crate::relook`, `VICTORY_TEXTURE_RELOOK=1`), within a cap a
            // frame.
            if watching {
                crate::relook::census_served(std::ptr::from_ref(host) as usize, index);
            }
            if let Some((at, len, print, looks, uploaded)) = checked {
                let now = if watching {
                    crate::texture::fingerprint_and_zeros(at, len)
                } else {
                    (crate::texture::fingerprint(at, len), false)
                };
                let age = frame.saturating_sub(uploaded);
                use crate::relook::Step;
                match crate::relook::decide(relook, watching, &RECHECK_FRAMES, print, looks, frame, now, most) {
                    Step::Again { due, looks, served, still_blank } => {
                        if let Some(past) = still_blank {
                            crate::relook::still_blank(past);
                        }
                        HEAP_TEXTURES_RECHECKED[0].fetch_add(1, Ordering::Relaxed);
                        // Where the schedule would have called it done, the
                        // pass no longer serves it as far as room goes.
                        if served {
                            host.texture_slot_recheck(index, write, due, (at, len), print, looks, uploaded);
                        } else {
                            host.texture_slot_relook(index, write, due, (at, len), print, looks, uploaded);
                        }
                        continue;
                    }
                    Step::Done { blank } => {
                        HEAP_TEXTURES_RECHECKED[0].fetch_add(1, Ordering::Relaxed);
                        if blank {
                            crate::relook::still_blank(false);
                            crate::relook::count(crate::relook::DONE_BLANK, 1);
                        }
                        crate::relook::census_done(
                            std::ptr::from_ref(host) as usize,
                            index,
                            (at, len),
                            print,
                            frame,
                            uploaded,
                            write,
                        );
                        host.texture_slot_done(index, write, None);
                        continue;
                    }
                    // Found filled: counted once; the upload below may wait.
                    Step::Changed { found: Some((found, past)) } => {
                        crate::relook::found_filled(age, past);
                        host.texture_slot_reprint(index, write, found);
                    }
                    Step::Changed { found: None } => {}
                }
                let n = HEAP_TEXTURES_RECHECKED[1].fetch_add(1, Ordering::Relaxed);
                // The pop-out census's live class (`crate::popout`).
                if crate::popout::on() {
                    let object = matches!(heap.handle(index).and_then(crate::descriptor::view), Some(View::Shader(..)));
                    crate::popout::found_changed(index, write, frame, object);
                }
                if n < 200 || n.is_multiple_of(1000) {
                    // The first level the slot's view shows; `bytes` is the
                    // span the fingerprint read (with
                    // `VICTORY_TEXTURE_LEVELS` the held levels' only).
                    let first_level = match heap.handle(index).and_then(crate::descriptor::view) {
                        Some(View::Placed(false, _, desc)) => crate::levels::view_first(&desc[..10]),
                        _ => 0,
                    };
                    tracing::warn!(
                        slot = index,
                        address = format_args!("{at:#x}"),
                        bytes = len,
                        frames_after_upload = frame.saturating_sub(uploaded),
                        looks,
                        changed = n + 1,
                        first_level,
                        "a texture picked by index changed after its upload with nothing to tell of it: uploaded again"
                    );
                }
            }
            let mut partly = None;
            // Top mips of a placed texture whose memory is not mapped yet
            // (`crate::resource::partial_mips`).
            let mut without = 0;
            if let Some(View::Placed(false, resource, desc)) = heap.handle(index).and_then(crate::descriptor::view) {
                let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
                // With `VICTORY_TEXTURE_LEVELS` only the levels the copy
                // is made from: what lies past them is other textures'
                // (`crate::levels`).
                let len = if crate::levels::on() {
                    crate::resource::placed_held_bytes(address, &resource, crate::levels::view_first(&desc[..10]))
                } else {
                    crate::resource::placed_bytes(&resource)
                }
                .unwrap_or(1);
                // A replay leaves a texture it holds nothing of null.
                #[cfg(feature = "diagnostics")]
                if resource[0] != 1 && !crate::replay::placed_wanted(address, &resource, len) {
                    HEAP_TEXTURES_UNWANTED.fetch_add(1, Ordering::Relaxed);
                    host.texture_slot_done(index, write, None);
                    continue;
                }
                // A DirectStorage request still writing it: half-written
                // blocks would show as noise; looked at next frame, and due
                // again when the write ends (`VICTORY_TEXTURE_WRITE_WAIT`).
                if crate::watch::title_writes_tracked() && crate::watch::being_written(address as usize, len as usize) {
                    crate::watch::WRITES[2].fetch_add(1, Ordering::Relaxed);
                    host.texture_slot_later(index, write, frame, 1);
                    continue;
                }
                let mapped = crate::texture::mapped_bytes(address as *const u8, len as usize);
                if mapped == 0 {
                    HEAP_TEXTURES_AWAY.fetch_add(1, Ordering::Relaxed);
                    // Streamed out: what the slot showed is let go (with
                    // `VICTORY_TEXTURE_AWAY_MS` only once it is still away
                    // that long after: `crate::same`).
                    host.texture_slot_away(index);
                    host.texture_slot_later(index, write, frame, most);
                    continue;
                }
                // `VICTORY_TEXTURE_AWAY_MS`: there (again); a slot kept
                // while it was away no longer waits to be made null.
                if crate::same::away_ms() != 0 {
                    host.texture_slot_back(index);
                }
                if mapped < len {
                    if mapped <= host.texture_slot_mapped(index) {
                        HEAP_TEXTURES_PARTLY[0].fetch_add(1, Ordering::Relaxed);
                        host.texture_slot_later(index, write, frame, most);
                        continue;
                    }
                    if !crate::texture::committed(address as *const u8, 1) {
                        HEAP_TEXTURES_PARTLY[2].fetch_add(1, Ordering::Relaxed);
                    }
                    partly = Some(mapped);
                    if crate::resource::partial_mips() {
                        without = crate::resource::unmapped_top_mips(address, &resource);
                    }
                }
            }
            // A texture object the host renders to or writes holds the
            // host's own contents: nothing to bring up to date, and this
            // pass is no use of it (its host copy is made when something
            // uses it, and its slots then: `descriptor::make_waiting`).
            if let Some(View::Shader(object, _)) = heap.handle(index).and_then(crate::descriptor::view)
                && crate::resource::buffer_bytes(object as This).is_none()
                && !crate::resource::title_fills(object as This)
            {
                host.texture_slot_done(index, write, None);
                continue;
            }
            // A texture object the title fills, its memory still being written
            // (as for placed textures above).
            if crate::watch::title_writes_tracked()
                && let Some(View::Shader(object, _)) = heap.handle(index).and_then(crate::descriptor::view)
                && let Some((at, len)) = crate::resource::texture_span(object as This)
                && crate::watch::being_written(at, len)
            {
                crate::watch::WRITES[2].fetch_add(1, Ordering::Relaxed);
                host.texture_slot_later(index, write, frame, 1);
                continue;
            }
            // `VICTORY_TEXTURE_STANDIN`: a slot whose stand-in is about to be
            // shown is served next frame, beside it. Made now, it would name
            // a host copy whose upload runs after lists submitted before
            // this one: black for them, and its stand-in dropped.
            if standin
                && let Some(handle) = heap.handle(index)
                && crate::standin::waiting(handle, frame)
            {
                crate::standin::count(crate::standin::WAITED_IN_PASS, 1);
                host.texture_slot_later(index, write, frame, 1);
                continue;
            }
            // From here on a host texture is made: not without room. The
            // slot stays due.
            // Not so a slot already made from this very view: its host
            // texture exists, and uploading it again takes none of the
            // card's memory. It was refused all the same, so a texture the
            // title filled after its first upload kept its empty host copy
            // from the moment the card reached the line, which is the first
            // world frame in eight launches of nine: the same slots were
            // found changed again at every pass and never uploaded (run
            // 179: 33,000 such findings), and the main character's face
            // had its colour only in the launches that entered the world
            // under the line. `VICTORY_REUPLOAD_WHEN_FULL=0`: refused, as
            // before.
            // Made room for (`crate::room`): within the bytes under the line,
            // slot by slot; a texture with a host copy alive takes none.
            let bytes = if make_room { due_bytes(heap, index) } else { None };
            let fits = if make_room { bytes.is_none_or(|bytes| crate::room::fits(&mut left, bytes)) } else { room };
            // No room for all of it: made small, as PC engines stream
            // (`crate::resource::small_px`), if that fits; else it waits.
            let mut small = false;
            // Seen read lately, for the sizing (`crate::feedback::seen_size`).
            let seen_slot = size && (seen || crate::feedback::sampled_within(index, seen_frames));
            // The same with feedback on, sizing or not, for the counts.
            let read_lately = crate::room::lately::read(index, seen);
            if !fits {
                let has_its_texture = reupload_when_full()
                    && heap.handle(index).is_some_and(|handle| host.texture_slot_made_from(index, handle));
                // A slot not seen read leaves slots seen read their half.
                let keep = if seen_slot { 0 } else { keep_small };
                let small_bytes = small_due_bytes(heap, index);
                let shrinkable = small_bytes.is_some() && (!size || !seen_slot);
                small = !has_its_texture
                    && small_bytes.is_some_and(|bytes| fits_small_keeping(&mut left, &mut extra, bytes, keep));
                if !has_its_texture && !small {
                    // Room is made for it after the pass: a slot let go for
                    // room too (`DUE_LET_GO`), or one let go for a fresh
                    // texture would stay null for as long as nothing new
                    // came; what goes for it was neither asked for nor
                    // served within `crate::room::idle`, as it was not.
                    if make_room {
                        wanted = wanted.saturating_add(bytes.unwrap_or(0));
                        if seen_slot {
                            seen_wanted = seen_wanted.saturating_add(bytes.unwrap_or(0));
                        }
                        if read_lately {
                            read_wanted = read_wanted.saturating_add(bytes.unwrap_or(0));
                        }
                    }
                    refused_slots.push((index, read_lately));
                    refused += 1;
                    if refused == 1 {
                        pass(HEAP_PASS_REFUSING);
                    }
                    pass(HEAP_PASS_REFUSED);
                    pass(HEAP_PASS_REFUSED_BY + class);
                    if seen {
                        HEAP_PASS_SEEN[2].fetch_add(1, Ordering::Relaxed);
                    }
                    if seen_slot {
                        crate::feedback::SEEN[crate::feedback::SEEN_REFUSED].fetch_add(1, Ordering::Relaxed);
                    } else {
                        unseen_refused += 1;
                    }
                    // Blurry, not black, while it waits for room.
                    if standin
                        && standins_asked < STANDINS_IN_PASS
                        && (seen || crate::feedback::sampled_within(index, seen_frames))
                        && let Some(handle) = heap.handle(index)
                        && host.standin_from_pass(index, handle)
                    {
                        standins_asked += 1;
                    }
                    // With the sizing, slots seen read do not count towards
                    // the stop; with `VICTORY_TEXTURE_REFUSED_BREAK=small`
                    // only slots that could have been made small do.
                    if shrinkable {
                        shrinkable_refused += 1;
                    }
                    let counted = if refused_break_small() {
                        shrinkable_refused
                    } else if size {
                        unseen_refused
                    } else {
                        refused
                    };
                    if counted > 256 {
                        pass(HEAP_PASS_BROKE);
                        break;
                    }
                    continue;
                }
                if small && seen_slot {
                    crate::feedback::SEEN[crate::feedback::SEEN_SMALL].fetch_add(1, Ordering::Relaxed);
                }
                if small {
                    let n = HEAP_TEXTURES_SMALL.fetch_add(1, Ordering::Relaxed) + 1;
                    if n == 1 || n.is_multiple_of(2000) {
                        let [made, bytes] = &crate::resource::SMALL_MADE;
                        tracing::info!(
                            so_far = n,
                            made = made.load(Ordering::Relaxed),
                            mb = bytes.load(Ordering::Relaxed) >> 20,
                            slot = index,
                            "a texture picked by index the card has no room for is made small"
                        );
                    }
                }
                // Made small: no copy brought up to date, and no line (a count
                // of 0 is a multiple of 500: every copy made small logged one).
                let n = if small { 0 } else { HEAP_TEXTURES_REUPLOADED_FULL.fetch_add(1, Ordering::Relaxed) + 1 };
                if n == 1 || (n > 0 && n.is_multiple_of(500)) {
                    tracing::info!(
                        so_far = n,
                        slot = index,
                        "a texture already on the card is brought up to date although the card has no room for new ones"
                    );
                }
            }
            // A replay leaves a texture object the title fills null when it
            // holds nothing of it (no snapshot, no recorded page) and it
            // has no host copy: the run had none when the snapshots were
            // taken, and one made now is zeros that take the VRAM
            // snapshots need.
            #[cfg(feature = "diagnostics")]
            if let Some(View::Shader(object, _)) = heap.handle(index).and_then(crate::descriptor::view)
                && !crate::replay::object_wanted(object as This)
            {
                HEAP_TEXTURES_UNWANTED.fetch_add(1, Ordering::Relaxed);
                host.texture_slot_done(index, write, None);
                continue;
            }
            let view = heap.handle(index).and_then(|handle| {
                let make = || {
                    crate::resource::making_without(without, || {
                        if small {
                            crate::resource::making_small(|| host.mirror(index, handle, true))
                        } else {
                            host.mirror(index, handle, true)
                        }
                    })
                };
                // A slot showing a stand-in keeps it until this upload has run.
                if standin { crate::standin::deferring(make) } else { make() }
            });
            // Made small, or none: it may not be made so after all (a
            // texture made for the view just now), and waits as refused.
            if small && !view.as_ref().is_some_and(|view| {
                let placed = crate::descriptor::host::placed_texture(view);
                match placed.as_ref().unwrap_or(view) {
                    &View::Shader(resource, _) => crate::resource::host_resource(resource as This).is_some(),
                    _ => false,
                }
            }) {
                refused += 1;
                refused_slots.push((index, read_lately));
                pass(HEAP_PASS_REFUSED);
                pass(HEAP_PASS_REFUSED_BY + class);
                if seen {
                    HEAP_PASS_SEEN[2].fetch_add(1, Ordering::Relaxed);
                }
                if seen_slot {
                    use crate::feedback::{SEEN, SEEN_REFUSED, SEEN_SMALL};
                    SEEN[SEEN_REFUSED].fetch_add(1, Ordering::Relaxed);
                    let _ = SEEN[SEEN_SMALL].fetch_update(Ordering::Relaxed, Ordering::Relaxed, |n| Some(n.saturating_sub(1)));
                } else {
                    unseen_refused += 1;
                }
                continue;
            }
            let placed = view.as_ref().and_then(crate::descriptor::host::placed_texture);
            let resource = match placed.as_ref().or(view.as_ref()) {
                Some(&View::Shader(resource, _)) => resource as This,
                _ => {
                    host.texture_slot_done(index, write, None);
                    continue;
                }
            };
            let host_copy = crate::resource::host_resource(resource);
            let title_fills = host_copy.is_some_and(crate::texture::title_written);
            if !title_fills {
                // A texture the title fills without a host copy: the cap on
                // texture memory refused one just now (`mirror` asked). In
                // a replay the slot stays due and is not marked made (see
                // `crate::replay::keep_refused`).
                #[cfg(feature = "diagnostics")]
                if refused_at_cap(host_copy.is_some(), crate::resource::title_fills(resource))
                    && crate::replay::keep_refused()
                {
                    HEAP_TEXTURES_CAPPED.fetch_add(1, Ordering::Relaxed);
                    host.texture_slot_gone(index);
                    host.texture_slot_later(index, write, frame, most);
                    continue;
                }
                // a render target, a depth or unordered access texture: the host's own
                // `VICTORY_TEXTURE_STANDIN`: one served beside its stand-in
                // with no host copy (refused at the cap) keeps the stand-in.
                if standin && host.standins_among(&[index]) > 0 {
                    crate::standin::count(crate::standin::NO_WHOLE, 1);
                }
                host.texture_slot_done(index, write, None);
                continue;
            }
            // A texture that has a staging buffer now is one draws read
            // through a table: they upload it, and check it at every
            // submission that samples it.
            let tabled = crate::texture::is_staged(resource);
            // `VICTORY_TEXTURE_SAME` (`crate::same`): the upload of a
            // texture with no staging buffer is left out when its host copy
            // holds the bytes its memory has now; `same` is that memory
            // then. (The switch unset: never, and the upload is only marked
            // as the pass's for the count of such repeats.)
            let mut same = None;
            if let Some(view) = &view {
                ((), same) = crate::same::in_pass(!tabled, || readable(list, sampled.kind, view));
            }
            // A texture view the host refuses removes the device: name it.
            static GONE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
            if !GONE.load(Ordering::Relaxed)
                && let Some(why) = crate::descriptor::host::device_removed()
            {
                GONE.store(true, Ordering::Relaxed);
                let text: String = format!("{view:?}").chars().take(300).collect();
                tracing::error!(why, slot = index, "the host device went while textures picked by index were made ready; last: {text}");
                crate::host::log_removal_context();
                // The run ends here (`crate::host::fail`): run xr's
                // recording thread went on into SetDescriptorHeaps and
                // faulted in the driver.
                crate::host::fail(format_args!("the host device went while textures picked by index were made ready"));
            }
            let (bytes, whole) = match same {
                // Nothing staged: asked of the memory itself, as `staged` asks.
                Some((at, len)) => (0, crate::texture::committed(at as *const u8, len as usize)),
                None => crate::texture::staged(resource).unwrap_or((0, true)),
            };
            // Not all of it there: looked at again next frame, and from
            // then on as a slot with nothing new (a placed texture: until
            // more of it is mapped; a texture object at an address the
            // title mapped: again in 120 frames, as before).
            let again = match partly {
                Some(mapped) => Some((frame + 1, mapped)),
                None => (!whole).then_some((frame + 120, 0)),
            };
            if again.is_some() {
                HEAP_TEXTURES_PARTLY[1].fetch_add(1, Ordering::Relaxed);
            }
            if tabled {
                // Nothing was staged here, so nothing is counted or spent,
                // and the staging buffer stays: taking it away made the
                // next draw that reads the texture through a table stage,
                // detile and upload all of it once more.
                HEAP_TEXTURES_TABLED.fetch_add(1, Ordering::Relaxed);
                if watching {
                    crate::relook::tabled(std::ptr::from_ref(host) as usize, index);
                }
                // Its upload is on `list` (`readable`) or on one submitted
                // before it: a slot showing a stand-in switches once this
                // list's submission has run.
                if standin {
                    host.standin_switch(list, index);
                }
                if swap {
                    host.swap_switch(list, index);
                }
                host.texture_slot_done(index, write, again);
                continue;
            }
            // Uploaded: the list holds the staging buffer until it has run;
            // a table read, or the next look at a texture not all mapped
            // yet, makes it anew. (Kept for those until now: every partly
            // streamed texture of the heap held a staging buffer of its full
            // size for good.)
            let memory = if again.is_none() && heap_recheck() {
                // An upload left out (`crate::same`) has the same looks after.
                same.or_else(|| crate::texture::staged_memory(resource))
            } else {
                None
            };
            crate::texture::unstage(resource);
            // All its memory there now, its copy made without some: made
            // whole after the pass (`crate::resource::partial_mips`).
            if crate::resource::partial_mips()
                && partly.is_none()
                && whole_now.len() < 64
                && let Some((small, bytes)) = crate::resource::partial_copy(resource)
                && !whole_now.iter().any(|&(t, ..)| t == resource)
            {
                whole_now.push((resource, small, bytes));
            }
            SPENT.fetch_add(bytes, Ordering::Relaxed);
            HEAP_TEXTURE_BYTES.fetch_add(bytes, Ordering::Relaxed);
            if same.is_some() {
                // `VICTORY_TEXTURE_SAME`: nothing was uploaded; counted
                // apart, so that the uploads of a run with the switch are
                // those that ran.
                HEAP_PASS_LEFT_OUT.fetch_add(1, Ordering::Relaxed);
            } else {
                HEAP_TEXTURES.fetch_add(1, Ordering::Relaxed);
                pass(HEAP_PASS_UPLOADED + class);
            }
            // One the looks at slots called done put back (`crate::relook`):
            // a copy was recorded when the upload made a staging buffer
            // (`bytes`; none when `crate::texture::upload` found the texture
            // host-written, used on the list already, or all GPU-filled).
            // (An upload left out as the bytes the copy holds, `crate::same`,
            // is as good as a copy recorded: the copy is not stale.)
            if watching {
                crate::relook::uploaded(std::ptr::from_ref(host) as usize, index, bytes > 0 || same.is_some(), frame);
            }
            // The slot showed a stand-in, which switches to this copy.
            let over_standin = watching && standin && host.standins_among(&[index]) > 0;
            if standin {
                host.standin_switch(list, index);
            }
            if swap {
                host.swap_switch(list, index);
            }
            if let Some(frames) = host.texture_slot_uploaded(index, write, frame) {
                pass(HEAP_PASS_WAITS + crate::descriptor::host::wait_class(frames));
                crate::room::lately::uploaded(frames, read_lately);
            }
            match memory {
                // Whole and uploaded: looked at again (see above). A source
                // blank where the fingerprint reads keeps the blank print
                // while watched (`crate::relook`).
                Some((at, len)) => {
                    let (print, blank) = if watching {
                        crate::texture::fingerprint_and_zeros(at, len)
                    } else {
                        (crate::texture::fingerprint(at, len), false)
                    };
                    if blank {
                        use crate::relook::{BLANK_OBJECT, BLANK_OVER_STANDIN, BLANK_PLACED, count};
                        let placed = matches!(heap.handle(index).and_then(crate::descriptor::view), Some(View::Placed(..)));
                        count(if placed { BLANK_PLACED } else { BLANK_OBJECT }, 1);
                        if over_standin {
                            count(BLANK_OVER_STANDIN, 1);
                        }
                    }
                    // Its first look at the schedule's frame, rule or not.
                    let print = crate::relook::upload_print(print, blank);
                    host.texture_slot_recheck(index, write, frame + RECHECK_FRAMES[0], (at, len), print, 0, frame);
                }
                None => host.texture_slot_done(index, write, again),
            }
        }
        crate::room::lately::refused(frame, &refused_slots);
        // Copies made small of slots seen read made whole with what is
        // left under the line (`crate::feedback::seen_upgrade`), once a
        // frame; and the upgrades whose upload has run put in place.
        // Copies made without top mips not mapped then are made whole once
        // all their memory is (`crate::resource::partial_mips`), within the
        // room under the line and the small allowance's: a copy made so is
        // no use of room but of memory that was not there.
        if crate::feedback::seen_upgrade() || crate::resource::partial_mips() || crate::levels::on() {
            host.upgrade_finish(frame);
            let mut chosen: Vec<(This, usize)> = Vec::new();
            for (texture, small, bytes) in whole_now {
                if chosen.len() >= 16 {
                    break;
                }
                if crate::descriptor::host::HostHeap::upgrading(texture) {
                    continue;
                }
                if fits_small_keeping(&mut left, &mut extra, bytes, 0) {
                    chosen.push((texture, small));
                }
            }
            static UPGRADE_FRAME: AtomicU64 = AtomicU64::new(u64::MAX);
            if crate::feedback::seen_upgrade() && left > 0 && UPGRADE_FRAME.swap(frame, Ordering::Relaxed) != frame {
                for c in upgrades(heap, &mut left) {
                    if !chosen.contains(&c) {
                        chosen.push(c);
                    }
                }
            }
            host.upgrade_start(list, &chosen, frame, false);
            // `VICTORY_TEXTURE_LEVELS`: copies the rule cut above the level
            // a view shows now grow, at most 16 a pass. Not within the room
            // under the line: only copies the rule alone cut grow
            // (`crate::resource::held_copy`), to what a copy made now takes
            // without the rule at most, and the cap still refuses it
            // (`crate::vram`); one refused waits for the next pass.
            if crate::levels::on() {
                use crate::levels::{GROWN, GROWN_AGAIN, GROWN_FAILED, GROWN_STARTED};
                let room = crate::descriptor::host::HostHeap::upgrade_room().min(16);
                let mut again = Vec::new();
                let mut grow: Vec<(This, usize)> = Vec::new();
                for texture in crate::levels::take_grow(room) {
                    let texture = texture as This;
                    // Still queued (its mark stays): looked at once that
                    // one is in place.
                    if crate::descriptor::host::HostHeap::upgrading(texture) {
                        again.push(texture as usize);
                        continue;
                    }
                    // Out of the queue: a view that asks from now on puts
                    // it back. Only a texture not released since it was
                    // queued (the queue holds no reference).
                    let mut copy = None;
                    crate::resource::while_live(texture as usize, || {
                        crate::resource::growth_taken(texture);
                        copy = crate::resource::held_copy(texture);
                    });
                    if let Some((small, _)) = copy
                        && !chosen.iter().any(|&(t, _)| t == texture)
                    {
                        grow.push((texture, small));
                    }
                }
                host.upgrade_start(list, &grow, frame, true);
                for &(texture, _) in &grow {
                    if crate::descriptor::host::HostHeap::upgrading(texture) {
                        GROWN[GROWN_STARTED].fetch_add(1, Ordering::Relaxed);
                    } else {
                        GROWN[GROWN_FAILED].fetch_add(1, Ordering::Relaxed);
                        let mut back = false;
                        crate::resource::while_live(texture as usize, || back = crate::resource::growth_back(texture));
                        if back {
                            again.push(texture as usize);
                        }
                    }
                }
                GROWN[GROWN_AGAIN].fetch_add(again.len() as u64, Ordering::Relaxed);
                crate::levels::grow_again(&again);
            }
        }
        // Room for the slots refused, from idle host copies (`crate::room`):
        // what they want, at most what a pass may stage, and a share of
        // what the card is over the line by of the same size at most; once
        // a frame. It shows in the card's use once the copies are freed,
        // after the submissions running now.
        if make_room && wanted > 0 {
            use crate::room::{MADE, MADE_WANTED};
            MADE[MADE_WANTED].fetch_add(wanted, Ordering::Relaxed);
            if crate::room::once_in(frame) {
                crate::room::lately::room_asked(wanted, read_wanted.min(wanted));
                let wanted = wanted.min(per_frame);
                if seen_wanted > 0 {
                    crate::feedback::SEEN[crate::feedback::SEEN_WANTED].fetch_add(seen_wanted, Ordering::Relaxed);
                }
                host.make_room(balance, wanted, wanted, frame, seen_wanted.min(wanted), read_wanted.min(wanted));
            }
        }
    }

    /// For the frame listing, after a dropped dispatch's line: its group
    /// counts and the compute root arguments it was recorded with (root
    /// constants as hex dwords, root views with the title buffer they
    /// point into). A program that does not translate has no bindings to
    /// list; these say which memory it would have read and written (the
    /// ray-tracing structure builder passes its buffers this way).
    #[cfg(feature = "diagnostics")]
    fn list_dropped_roots(&self, groups: [u32; 3]) {
        crate::capture::op(0, || {
            use std::fmt::Write;
            let [x, y, z] = groups;
            let mut text = format!("  its roots ({x}x{y}x{z}):");
            for (slot, root) in self.compute.iter().enumerate() {
                match root {
                    Root::None => {}
                    Root::Table(a) => {
                        let _ = write!(text, " {slot}=table {a:#x}");
                    }
                    Root::Constants(v) => {
                        let _ = write!(text, " {slot}=constants {:x?}", &v[..v.len().min(48)]);
                    }
                    Root::View(a) => {
                        let _ = write!(text, " {slot}=view {a:#x}");
                        match crate::shadow::extent(*a) {
                            Some((start, len)) => {
                                let _ = write!(text, " in buffer {start:#x}+{len:#x}");
                            }
                            None => text.push_str(" in no buffer"),
                        }
                    }
                }
            }
            text
        });
    }

    /// Runs a dispatch on the host.
    pub(crate) fn dispatch(&mut self, list: &HostList, x: u32, y: u32, z: u32) {
        // It may write the arguments a window holds clamped.
        self.window = None;
        #[cfg(feature = "diagnostics")]
        if crate::pipeline::is_skipped(self.pipeline as This) {
            DROPPED.fetch_add(1, Ordering::Relaxed);
            crate::pipeline::note_drop(self.pipeline as This);
            return;
        }
        if crate::pipeline::probe_rays_left_out(self.pipeline as This) {
            #[cfg(feature = "diagnostics")]
            crate::pipeline::note_why("the screen probes' rays, left out without rays".to_owned());
            return;
        }
        // A pass that only serves ray tracing, with no builder
        // (`VICTORY_RT_LEAVE_OUT`).
        if let Some(group) = crate::pipeline::rt_left_out(self.pipeline as This) {
            crate::pipeline::note_rt_left_out(group);
            #[cfg(feature = "diagnostics")]
            self.light_noted(list, false, None);
            return;
        }
        // The ray-tracing structure builder's stages run all or none.
        if crate::pipeline::is_builder(self.pipeline as This) && !crate::pipeline::builder_runs() {
            DROPPED.fetch_add(1, Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            {
                crate::pipeline::note_why("a stage of the ray-tracing structure builder, which is off".to_owned());
                self.list_dropped_roots([x, y, z]);
            }
            return;
        }
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            once!(
                pipeline = format_args!("{:#x}", self.pipeline),
                "a dispatch without a host pipeline dropped"
            );
            DROPPED.fetch_add(1, Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            {
                crate::pipeline::note_drop(self.pipeline as This);
                self.list_dropped_roots([x, y, z]);
            }
            return;
        };
        if !p.compute {
            once!("a dispatch with a graphics pipeline");
            return;
        }
        if !self.bind(list, p, true) || (self.planes_due(list) && !self.bind(list, p, true)) {
            DROPPED.fetch_add(1, Ordering::Relaxed);
            // A stage of the structure builder that cannot be bound is a
            // dropped stage: the others stop too.
            if crate::pipeline::is_builder(self.pipeline as This) {
                crate::pipeline::builder_off("one of its dispatches could not be bound");
            }
            return;
        }
        #[cfg(feature = "diagnostics")]
        {
            let stand_in = p.stages.first().is_some_and(|s| s.translated().stand_in);
            if stand_in {
                // (`crate::pipeline::glass_prefilter`)
                static ONCE: std::sync::Once = std::sync::Once::new();
                ONCE.call_once(|| {
                    tracing::info!(groups = format_args!("{x}x{y}x{z}"), "window glass prefilter: its stand-in ran (first dispatch)")
                });
            }
            let kind = if stand_in { "dispatch (stand-in)" } else { "dispatch" };
            self.shader_drawn(true);
            list.note_op(|| self.op_text(format!("{kind} {x}x{y}x{z}"), true));
            self.dump_sources(true);
        }
        #[cfg(feature = "diagnostics")]
        self.light_before(list);
        // A zero count runs nothing: not sent with the launch guard; one
        // out of range is sent as before (counted either way).
        if launch_sent([x, y, z], false) {
            #[cfg(feature = "diagnostics")]
            let probe = self.probe_compute(list, p);
            #[cfg(feature = "diagnostics")]
            if x == 168 && crate::preskin::enabled() && p.stages.iter().any(|s| s.shader.hash == crate::preskin::SHADER) {
                tracing::debug!(target: "victory_gpu::preskin", mapped_constants = self.preskin_bound.is_some(), "preskin copy-back: tracked dispatch");
            }
            if let Some(constants) = self.preskin_bound {
                let pool = |dword| self.table_view(true, 0, dword).as_ref().and_then(crate::descriptor::host::buffer_copy);
                list.defer_preskin(crate::preskin::Dispatch {
                    constants,
                    groups: [x, y, z],
                    pools: [pool(192), pool(200)],
                });
            }
            crate::launches::note(list, crate::launches::Kind::Dispatch, self.pipeline, [x, y, z]);
            // SAFETY: an open list with everything set.
            unsafe { list.list.Dispatch(x, y, z) };
            #[cfg(feature = "diagnostics")]
            if let Some(probe) = probe {
                crate::draw_probe::compute_after(list, probe, || format!("dispatch {x}x{y}x{z} {}", p.name));
            }
            DISPATCHED.fetch_add(1, Ordering::Relaxed);
            crate::cube_arrays::drawn(p, true);
            crate::glass_ssr::dispatched(p);
        }
        #[cfg(feature = "diagnostics")]
        {
            self.light_noted(list, true, None);
            self.buffers_after(list, true, &format!("dispatch {x}x{y}x{z}"), Vec::new());
        }
        if self.cache_rooms(list, p) {
            // Our compute root signature and pipeline are set (the heaps
            // are the title's still): the next dispatch sets the title's.
            self.host_roots[1] = 0;
            self.host_pipeline = 0;
        }
        if self.ambient(list, p) {
            // Our descriptor heap is set: the next draw or dispatch sets
            // the title's again, and its root signature after them.
            self.host_heaps = [0; 2];
            self.host_roots = [0; 2];
        }
        if self.air_cap(list, p) {
            // As after a pass of the ambient light's.
            self.host_heaps = [0; 2];
            self.host_roots = [0; 2];
        }
    }

    #[cfg(feature = "diagnostics")]
    fn probe_compute(&self, list: &HostList, pipeline: &HostPipeline) -> Option<crate::draw_probe::ComputeProbe> {
        use crate::draw_probe;
        let address = draw_probe::uav_target()?;
        if !draw_probe::now() {
            return None;
        }
        for stage in &pipeline.stages {
            if draw_probe::filter().ok()?.is_some_and(|filter| {
                !filter.hashes.iter().any(|hash| stage.shader.hash.starts_with(hash))
            }) {
                continue;
            }
            for view in stage.translated().used.iter().filter(|u| u.root == RootType::Table && u.kind == ResourceType::Uav) {
                if let Some(View::Unordered(resource, _, desc)) = self.table_view(true, view.slot, view.table_offset_dwords)
                    && crate::resource::texture_memory(resource as This).is_some_and(|(memory, _)| memory.addr() == address)
                {
                    return draw_probe::compute_before(list, resource, desc.as_ref());
                }
            }
        }
        None
    }

    /// The buffer views a dispatch's program reads or writes through its
    /// tables, as (unordered access, view, the element's bytes: the
    /// view's own, else the program's stride for it, if any).
    fn table_buffers(&self, p: &HostPipeline) -> Vec<(bool, View, Option<u64>)> {
        let mut out = Vec::new();
        for stage in &p.stages {
            for u in &stage.translated().used {
                let uav = match u.kind {
                    ResourceType::Srv => false,
                    ResourceType::Uav => true,
                    _ => continue,
                };
                if !matches!(u.root, RootType::Table) {
                    continue;
                }
                if let Some(v) = self.table_view(true, u.slot, u.table_offset_dwords) {
                    let element = crate::descriptor::host::buffer_element(&v)
                        .filter(|&e| e > 4)
                        .or_else(|| (u.stride > 4).then_some(u64::from(u.stride)))
                        .or_else(|| crate::descriptor::host::buffer_element(&v));
                    out.push((uav, v, element));
                }
            }
        }
        out
    }

    /// After a dispatch of `p`: with `VICTORY_CACHE_ROOMS`, the grid's
    /// census after the cache's spatial filter and the floor count after
    /// the light mixer (`crate::cache_rooms`), their views found by what
    /// the program binds. Whether it recorded anything (the list's compute
    /// root signature and pipeline are then ours).
    fn cache_rooms(&self, list: &HostList, p: &HostPipeline) -> bool {
        use crate::cache_rooms::{self as rooms, Mode, Role};
        let Some(stage) = p.stages.first() else {
            return false;
        };
        let role = stage.shader.cache_role;
        if role == Role::None || rooms::mode() == Mode::Off {
            return false;
        }
        // A replay's commands from before its frames: their tables no
        // longer hold the views they were recorded with.
        #[cfg(feature = "diagnostics")]
        if crate::replay::earlier_commands() {
            return false;
        }
        let copy = |v: &View| crate::descriptor::host::buffer_copy(v);
        match role {
            Role::Filter => {
                if crate::pipeline::builder_running() {
                    return false;
                }
                // The cache's constants: a 2,044-byte record; the grid: a
                // view of the constants' length that the program only reads
                // (of 4-byte elements where the view says).
                let views = self.table_buffers(p);
                let range = |v: &View| crate::descriptor::host::buffer_range(v);
                let Some(want) = views
                    .iter()
                    .filter(|(_, _, e)| *e == Some(2044))
                    .find_map(|(_, v, _)| range(v).and_then(|(at, _)| rooms::grid_bytes(at)))
                else {
                    rooms::refused(rooms::NO_CONSTANTS);
                    return false;
                };
                let Some((_, grid, _)) = views
                    .iter()
                    .find(|(uav, v, e)| !*uav && e.is_none_or(|e| e == 4) && range(v).is_some_and(|r| r.1 == want))
                else {
                    rooms::refused(rooms::NO_GRID);
                    return false;
                };
                let Some(grid) = copy(grid) else {
                    rooms::refused(rooms::NO_COPY);
                    return false;
                };
                rooms::after_filter(list, grid)
            }
            Role::Mixer => {
                // Its table 1 as `LightMixOutputCS_Scene_Lights` (ab619d0b)
                // has it: the counts at dword 24, the records at 16 and 32,
                // their outputs at 48 and 40, the curve at 72.
                const TABLE: u8 = 1;
                let at = |dword: u32| self.table_view(true, TABLE, dword);
                let floor = match at(72) {
                    Some(View::Constant(cb, size)) if size >= 12 => {
                        let mut b = [0u8; 4];
                        crate::host::read_into((cb + 8) as *const u8, &mut b).then(|| f32::from_le_bytes(b))
                    }
                    _ => None,
                };
                let sized = |dword: u32, least: u64| at(dword).and_then(|v| copy(&v)).filter(|r| r.2 >= least);
                let (Some(floor), Some(count)) = (floor.filter(|f| *f > 0.0 && *f < 1.0), sized(24, 8)) else {
                    rooms::refused(rooms::NOT_MIXER);
                    return false;
                };
                let record = u64::from(victory_shader::emit::ours::MIXER_RECORD);
                let output = u64::from(victory_shader::emit::ours::MIXER_OUTPUT);
                let arrays: Vec<rooms::Mixed> = [(0, 16, 48), (1, 32, 40)]
                    .into_iter()
                    .filter_map(|(word, records, outputs)| {
                        Some(rooms::Mixed {
                            word,
                            count: count.clone(),
                            records: sized(records, record)?,
                            outputs: sized(outputs, output)?,
                        })
                    })
                    .collect();
                if arrays.is_empty() {
                    rooms::refused(rooms::NOT_MIXER);
                    return false;
                }
                rooms::after_mixer(list, &arrays, floor)
            }
            _ => false,
        }
    }

    /// After a dispatch of `p`, direct or indirect: the ambient light
    /// (`crate::ambient`), if `p` is the program that resolves the screen
    /// probes' light (or one `VICTORY_AMBIENT_ALSO` names), and with
    /// `VICTORY_AMBIENT_REFLECT` the reflections held to it after their
    /// last pass; with `VICTORY_AMBIENT_GI`, after the program that keeps
    /// the frame's colour, that image for the next frames' estimate (no
    /// command). Whether it recorded anything (the list's descriptor heap
    /// is then ours; after a pass of ours also its compute root signature
    /// and pipeline, which this sets to be set again).
    fn ambient(&mut self, list: &HostList, p: &HostPipeline) -> bool {
        let Some(stage) = p.stages.first() else {
            return false;
        };
        let resolve = stage.shader.resolves_light;
        let reflect = stage.shader.ends_reflections.filter(|_| crate::ambient::reflect().is_some());
        let bounce = stage.shader.keeps_bounce;
        if !resolve && !bounce && reflect.is_none() && !crate::ambient::follows_others() {
            return false;
        }
        let targets = crate::ambient::targets(resolve, &stage.shader.hash);
        if targets.is_empty() && reflect.is_none() && !bounce {
            return false;
        }
        // The title's rays make the light then.
        if crate::pipeline::builder_running() {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| tracing::info!("no ambient light: the ray-tracing structure builder runs"));
            return false;
        }
        // Or the spliced probe tracer's, in a picture whose light is its
        // own: decided once per picture from what it was given in the
        // pictures before, and only if this picture's own spliced
        // dispatches were given a top level for every view
        // (`VICTORY_HOST_RT=probes`, `crate::host_rt_probes::Light`).
        let light_aside = crate::host_rt::on() && crate::host_rt_probes::stand_in_aside();
        if light_aside {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| {
                tracing::info!(
                    "no ambient light in pictures whose light is the spliced probe tracer's (the first such; \
                     host rt probes lines count them)"
                )
            });
            // The reflections' hold has its own word, their own ray
            // tracer's (`crate::host_rt_probes::reflect_stand_in_aside`):
            // the probe tracer's light says nothing of what reflection
            // rays find.
            if reflect.is_none() {
                return false;
            }
        }
        // A replay's commands from before its frames: their tables no
        // longer hold the views they were recorded with, so the view at the
        // dword is some later pass's (or none), and a clear could hit
        // another image. The frames' own dispatches are set.
        #[cfg(feature = "diagnostics")]
        if crate::replay::earlier_commands() {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| {
                tracing::info!(
                    shader = %stage.shader.hash,
                    "no ambient light for a dispatch the replay plays from before its frames (its tables are not as recorded)"
                );
            });
            return false;
        }
        const SLOT: u8 = crate::ambient::LIGHT.0;
        let table = match self.compute.get(usize::from(SLOT)) {
            Some(Root::Table(table)) => *table,
            _ => {
                once!(shader = %stage.shader.hash, "no ambient light: the program has no table 1");
                return false;
            }
        };
        // The image at `offset` of table 1, if the program writes one there.
        let image = |offset: u32| {
            let used = stage.translated().used.iter().any(|u| {
                u.kind == ResourceType::Uav
                    && u.root == RootType::Table
                    && (u.slot, u.table_offset_dwords) == (SLOT, offset)
            });
            if !used {
                once!(shader = %stage.shader.hash, offset, "no ambient light: the program writes no image at that dword of table 1 (logged once)");
                return None;
            }
            let found = crate::descriptor::view(table + u64::from(offset) * 4);
            // A view the title placed in memory: the texture made for it.
            let view = match &found {
                Some(v @ View::Placed(..)) => crate::descriptor::host::placed_texture(v),
                v => v.clone(),
            };
            match view {
                Some(View::Unordered(light, ..)) if light != 0 => Some(light as This),
                _ => {
                    once!(
                        shader = %stage.shader.hash,
                        offset,
                        view = crate::ambient::kind_of(found.as_ref()),
                        "no ambient light: the image at that dword of table 1 is not a texture view (logged once)"
                    );
                    None
                }
            }
        };
        if bounce
            && !light_aside
            && let Some(history) = image(crate::ambient::BOUNCE_AT.1)
        {
            crate::ambient::bounce_kept(history);
        }
        let mut recorded = false;
        let mut passed = false;
        for (offset, level) in targets {
            // (the light is the spliced probe tracer's: only the
            // reflections' hold below is still asked)
            if light_aside {
                break;
            }
            if let Some(light) = image(offset) {
                let (any, pass) = if resolve {
                    crate::ambient::fill_light(list, light, offset, level)
                } else {
                    (crate::ambient::fill(list, light, offset, level), false)
                };
                recorded |= any;
                passed |= pass;
            }
        }
        // Held unless the picture's reflections are the spliced reflection
        // tracer's own (`VICTORY_HOST_RT_REFLECT`; none is spliced yet, so
        // the hold stays in every picture).
        if let Some(offset) = reflect
            && !(crate::host_rt::on() && crate::host_rt_probes::reflect_stand_in_aside())
            && let Some(reflections) = image(offset)
        {
            passed |= crate::ambient::hold(list, reflections);
        }
        if passed {
            self.host_pipeline = 0;
        }
        recorded | passed
    }

    /// After a dispatch of `p`, direct or indirect: with `VICTORY_AIR_CAP`
    /// or `VICTORY_VOLUME_CAP`, the cap on the volume of light `p` wrote
    /// for the last time in the frame (`crate::air_cap`), found at its
    /// dword of the program's table. Whether it recorded the pass (the
    /// list's descriptor heap is then ours, and its compute root signature
    /// and pipeline, which this sets to be set again).
    fn air_cap(&mut self, list: &HostList, p: &HostPipeline) -> bool {
        use crate::air_cap::{self as cap};
        let Some(stage) = p.stages.first() else {
            return false;
        };
        let role = stage.shader.volume_role;
        let Some((slot, offset)) = cap::place(role) else {
            return false;
        };
        // The title's rays fill the volumes then.
        if crate::pipeline::builder_running() {
            cap::refused(cap::BUILDER);
            return false;
        }
        // A replay's commands from before its frames: their tables no
        // longer hold the views they were recorded with.
        #[cfg(feature = "diagnostics")]
        if crate::replay::earlier_commands() {
            return false;
        }
        let written = stage.translated().used.iter().any(|u| {
            u.kind == ResourceType::Uav && u.root == RootType::Table && (u.slot, u.table_offset_dwords) == (slot, offset)
        });
        if !written {
            cap::refused(cap::NOT_WRITTEN);
            return false;
        }
        // A view the title placed in memory: the texture made for it.
        let view = match self.table_view(true, slot, offset) {
            Some(v @ View::Placed(..)) => crate::descriptor::host::placed_texture(&v),
            v => v,
        };
        let volume = match view {
            Some(View::Unordered(volume, ..)) if volume != 0 => volume as This,
            _ => {
                cap::refused(cap::NO_VIEW);
                return false;
            }
        };
        if !cap::after(list, role, volume) {
            return false;
        }
        self.host_pipeline = 0;
        true
    }

    #[cfg(feature = "diagnostics")]
    fn probe_before(&self, list: &HostList) -> Option<crate::draw_probe::Pending> {
        use crate::draw_probe;
        if !draw_probe::now() {
            return None;
        }
        if let Some(target) = draw_probe::list_target().ok()? {
            let _ = draw_probe::list_draw(list, &self.probe_slots, target);
            return None;
        }
        let mut sources = Vec::new();
        if let Some(filter) = draw_probe::filter().ok()? {
            let pipeline = crate::pipeline::host_pipeline(self.pipeline as This)?;
            if !pipeline.stages.iter().any(|s| filter.hashes.iter().any(|h| s.shader.hash.starts_with(h))) {
                return None;
            }
            if let Some((slot, dword, bytes)) = filter.binding {
                let view = self.table_view(false, slot, dword)?;
                let (_, len) = crate::descriptor::host::buffer_range(&view)?;
                if len != bytes {
                    return None;
                }
            }
            let bindings = draw_probe::source_bindings();
            for &(slot, dword) in bindings {
                if !pipeline.stages.iter().any(|stage| {
                    stage.translated().used.iter().any(|u| {
                        u.root == RootType::Table && u.kind == ResourceType::Srv
                            && (u.slot, u.table_offset_dwords) == (slot, dword)
                    })
                }) {
                    continue;
                }
                let Some(view) = self.table_view(false, slot, dword) else { continue };
                let Some(resource) = source_texture(&view) else { continue };
                let desc = match view {
                    View::Shader(_, desc) => desc,
                    View::Placed(false, _, words) => words[..10].try_into().ok(),
                    _ => continue,
                };
                sources.push(draw_probe::Source { binding: (slot, dword), resource: resource as usize, desc });
            }
        } else if draw_probe::uav_target().is_some() {
            return None;
        }
        draw_probe::before(list, &self.probe_slots, sources)
    }

    /// A draw as `crate::draw_probe` names it: as its listing line begins,
    /// with its first render target, to find that line by.
    #[cfg(feature = "diagnostics")]
    fn probe_text(&self, kind: &str) -> String {
        match crate::pipeline::host_pipeline(self.pipeline as This) {
            Some(p) => format!("{kind} {} target0 {:#x}", p.name, self.targets.first().copied().unwrap_or(0)),
            None => kind.to_owned(),
        }
    }

    /// What a draw or dispatch runs, for the device-removed report
    /// (diagnostics): the pipeline, then per stage the user data it gets
    /// (with the view at that heap index, if one is), the host addresses
    /// of its root views and the views its tables name.
    #[cfg(feature = "diagnostics")]
    fn op_text(&self, kind: String, compute: bool) -> String {
        use std::fmt::Write;
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return kind;
        };
        let mut text = format!("{kind} {}", p.name);
        // What it draws into (a dispatch writes through its views below),
        // with the target's title memory (`mem=<address>+<bytes>`): a view
        // placed in that memory, of another size or format, reads it too.
        if !compute {
            let described = |t: usize| {
                crate::resource::host_made(t as This).map(|r| {
                    // SAFETY: a live resource.
                    let d = unsafe { r.GetDesc() };
                    let memory = target_memory(t as This)
                        .map_or_else(|| "none".to_owned(), |(at, bytes)| format!("{at:#x}+{bytes:#x}"));
                    format!("{t:#x} {}x{} f{} mem={memory}", d.Width, d.Height, d.Format.0)
                })
            };
            let targets: Vec<String> = self.targets.iter().filter_map(|&t| described(t)).collect();
            let _ = write!(text, " targets {targets:?} depth {:?} state [{}]", described(self.depth), p.state);
            // The title's depth view flags (1 read-only depth, 2 read-only
            // stencil) and the host state they give it ([`depth_state`]:
            // 0x20 read, 0x10 write), for the depth test before memory
            // writes, which needs a read-only view.
            if self.depth != 0 {
                let flags = self.depth_desc.map_or(0, |d| d.Flags.0);
                let _ = write!(text, " dsv-flags {flags:#x} depth-state {:#x}", self.depth_state);
            }
            // The title's scissor and viewport at this draw (the first of
            // each): the title draws what it sees through a
            // portal (a window, from inside a room) under the portal's
            // rectangle, and the listing did not say which draws those are.
            if let Some(r) = self.scissors.first() {
                let _ = write!(text, " scissor [{} {} {} {}]", r.left, r.top, r.right, r.bottom);
            }
            if let Some(v) = self.viewports.first() {
                let _ = write!(
                    text,
                    " viewport [{} {} {} {} depth {}..{}]",
                    v.TopLeftX, v.TopLeftY, v.Width, v.Height, v.MinDepth, v.MaxDepth
                );
            }
        }
        let views = (self.heaps[0] != 0)
            .then(|| crate::descriptor::heap(self.heaps[0] as This).host())
            .flatten();
        for stage in &p.stages {
            let t = stage.translated();
            let _ = write!(text, " | {}:", stage.shader.hash);
            for u in &t.host.user_data {
                let v = match u.root {
                    RootType::Other(kind) => self.host_word(compute, kind, u.slot, u.dword, None),
                    _ => self.user_value(compute, u.slot, u.root, u.dword),
                };
                let _ = write!(text, " u{}={v:#x}", u.index);
                // The depth test before memory writes: the shader index of
                // a view of the depth target, and the outcomes that fail
                // (0: the test off). Neither is a title heap slot.
                let depth_word = match u.root {
                    RootType::Other(victory_shader::emit::USER_DEPTH_VIEW) => Some("depth view"),
                    RootType::Other(victory_shader::emit::USER_DEPTH_FAIL) => Some("depth fail"),
                    RootType::Other(victory_shader::emit::USER_DEPTH_FAIL_WAVE) => {
                        Some("depth fail (wave)")
                    }
                    _ => None,
                };
                if let Some(word) = depth_word {
                    let _ = write!(text, " ({word})");
                    continue;
                }
                let index = if u.root == RootType::Table { v / 32 } else { v };
                if let Some(slot) = views.and_then(|h| h.describe_slot(index)) {
                    let _ = write!(text, " [heap {index}: {slot}]");
                }
            }
            for &(slot, _) in stage.root_cbvs.iter().chain(&stage.root_srvs).chain(&stage.root_uavs) {
                if let Some(Root::View(address)) = self.roots_ref(compute).get(usize::from(slot)) {
                    let host = crate::shadow::find(*address, 1)
                        .map(|s| (s.gpu(*address), s.left(*address)));
                    let _ = write!(text, " root{slot}={address:#x} host {host:#x?}");
                }
            }
        }
        let _ = write!(text, " tables {:?}", self.reads(compute));
        // Dispatches too: what a compute pass reads and writes (the
        // emissive palette that `LightMixOutputCS` fills, say) is words of
        // its table like a draw's.
        if !list_slots().is_empty() {
            if !compute {
                self.note_listed();
            }
            text.push_str(&self.slots_text(compute));
        }
        text
    }

    /// `VICTORY_LIST_SLOTS`: this draw's view heap and render targets, for
    /// the census of the slots that name a captured frame's targets
    /// ([`target_slots`]).
    #[cfg(feature = "diagnostics")]
    fn note_listed(&self) {
        let frame = crate::queue::presented() + 1;
        if !crate::capture::listed(frame) {
            return;
        }
        let heap = self.heaps.iter().copied().find(|&h| h != 0 && !crate::descriptor::heap(h as This).samplers());
        let mut map = LISTED.lock().unwrap_or_else(|e| e.into_inner());
        let listed = map.entry(frame).or_default();
        if let Some(h) = heap
            && !listed.heaps.contains(&h)
        {
            listed.heaps.push(h);
        }
        for &t in &self.targets {
            if t != 0 && !listed.targets.contains(&t) {
                listed.targets.push(t);
            }
        }
    }

    /// For the frame listing, after a draw or dispatch (`compute`, whose
    /// roots it reads) whose shader `VICTORY_LIST_SLOTS` names: the heap slots it will pick textures from by index, and what
    /// the title and the host hold there (one `~slot` line each), with the
    /// words they were read from (`~raw` lines, to decode offline what is
    /// not decoded here).
    ///
    /// Every stage the list names is scanned (a `~scan` line names them),
    /// each binding once: a prefix list such as `0,1,...,f` names the
    /// vertex or mesh stage of every draw, and the pixel stage, which picks
    /// the textures, must not be left out for it.
    ///
    /// Where the slots are, for the title's character shaders
    /// (`PS_DeferredPedTexturedNC`, from their native code): in the
    /// buffers and constants of the draw's own table (every word of the
    /// first 2048 bytes of those of 2048 bytes or less, and of the first
    /// 512 bytes of larger ones, that names a texture view gets a line); in
    /// its root constants (every word) and the first 512 bytes of its root
    /// constant buffers; in the material record, at the byte offset the
    /// draw's constants (table 1, dword 56) hold at 0x1c, of the buffer at
    /// table 0, dword 160; and in the record at the byte offset the second
    /// root constant holds of the buffer at table 0, dword 688 (of each
    /// record its first 256 bytes). A word that is a small number by
    /// chance and names a texture gets a line too.
    #[cfg(feature = "diagnostics")]
    fn slots_text(&self, compute: bool) -> String {
        use std::fmt::Write;
        const MATERIALS: u32 = 160;
        const GLOBAL: u32 = 688;
        const DRAW_CONSTANTS: u32 = 56;
        let wanted = list_slots();
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return String::new();
        };
        let stages: Vec<_> =
            p.stages.iter().filter(|s| wanted.iter().any(|w| s.shader.hash.starts_with(w.as_str()))).collect();
        if stages.is_empty() {
            return String::new();
        }
        let Some(heap) = self
            .heaps
            .iter()
            .filter(|&&h| h != 0)
            .map(|&h| crate::descriptor::heap(h as This))
            .find(|h| !h.samplers())
        else {
            return String::new();
        };
        let mut text = String::from("\n    ~scan stages");
        for s in &stages {
            let _ = write!(text, " {}", s.shader.hash);
        }
        // What the named stages read, each binding once.
        let mut used: Vec<&UsedResource> = Vec::new();
        for s in &stages {
            for u in &s.translated().used {
                let seen = |v: &&UsedResource| {
                    v.root == u.root && v.slot == u.slot && v.table_offset_dwords == u.table_offset_dwords
                };
                if !used.iter().any(seen) {
                    used.push(u);
                }
            }
        }
        let entry = |slot: u8, dwords: u32| -> Option<View> {
            let Some(Root::Table(table)) = self.roots_ref(compute).get(usize::from(slot)) else {
                return None;
            };
            crate::descriptor::view(table + u64::from(dwords) * 4)
        };
        let mut material = None;
        for u in used.iter().filter(|u| u.root == RootType::Table && u.kind != ResourceType::Sampler) {
            let label = format!("s{}+{}", u.slot, u.table_offset_dwords);
            let Some(view) = entry(u.slot, u.table_offset_dwords) else {
                let _ = write!(text, "\n    ~table {label} no view");
                continue;
            };
            let range = match &view {
                View::Constant(address, size) => Some((*address, u64::from(*size))),
                other => crate::descriptor::host::buffer_range(other),
            };
            match range {
                // A small buffer or constants: its words.
                Some((address, len)) if len <= 2048 => {
                    Self::slot_words(&mut text, heap, &label, address, len as usize);
                    if u.slot == 1 && u.table_offset_dwords == DRAW_CONSTANTS && len >= 0x20 {
                        let mut word = [0u8; 4];
                        if crate::host::read_into((address + 0x1c) as *const u8, &mut word) {
                            material = Some(u32::from_le_bytes(word));
                        }
                    }
                }
                // A larger one: its first 512 bytes (the `~raw` line gives
                // the buffer's own size).
                Some((address, len)) => {
                    let mut words = vec![0u8; 512];
                    if crate::host::read_into(address as *const u8, &mut words) {
                        let words: Vec<u32> =
                            words.chunks_exact(4).map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]])).collect();
                        Self::slot_values(&mut text, heap, &label, address, len, &words);
                    } else {
                        let _ = write!(text, "\n    ~raw {label} at {address:#x} bytes {len}: unreadable");
                    }
                }
                // A texture read through the table: the title slot it sits in.
                None => {
                    let Some(Root::Table(table)) = self.roots_ref(compute).get(usize::from(u.slot)) else {
                        continue;
                    };
                    match heap.index(table + u64::from(u.table_offset_dwords) * 4) {
                        Some(index) => text.push_str(&Self::slot_line(heap, &format!("table:{label}"), 0, index)),
                        None => {
                            let _ = write!(text, "\n    ~table {label} title=[{}]", view_state(Some(&view)));
                        }
                    }
                }
            }
        }
        // Root constants: every word.
        for u in used.iter().filter(|u| u.root == RootType::Constants) {
            if let Some(Root::Constants(words)) = self.roots_ref(compute).get(usize::from(u.slot)) {
                let len = words.len() as u64 * 4;
                Self::slot_values(&mut text, heap, &format!("root{}", u.slot), 0, len, words);
            }
        }
        // Root constant buffers: their first 512 bytes.
        let mut cbvs: Vec<u8> = Vec::new();
        for s in &stages {
            for &(slot, _) in &s.root_cbvs {
                if cbvs.contains(&slot) {
                    continue;
                }
                cbvs.push(slot);
                if let Some(Root::View(address)) = self.roots_ref(compute).get(usize::from(slot)) {
                    Self::slot_words(&mut text, heap, &format!("rootcbv{slot}"), *address, 512);
                }
            }
        }
        let uses = |slot: u8, dwords: u32| {
            used.iter().any(|u| u.root == RootType::Table && u.slot == slot && u.table_offset_dwords == dwords)
        };
        if let Some(at) = material
            && uses(0, MATERIALS)
            && let Some((base, len)) = entry(0, MATERIALS).as_ref().and_then(crate::descriptor::host::buffer_range)
        {
            let at = u64::from(at);
            let _ = write!(text, "\n    ~material record at {at:#x} of the buffer at {base:#x} bytes {len}");
            // Records: their first 256 bytes (64 before; in the phone
            // frames of run ph2 a G record of c9443dc523f51e29 held slots
            // to +0x2c, and what follows +0x40 was never printed).
            if at + 64 <= len {
                Self::slot_words(&mut text, heap, "M", base + at, (len - at).min(256) as usize);
            }
            if at + 1936 + 512 <= len {
                Self::slot_words(&mut text, heap, "M+1936", base + at + 1936, 512);
            }
        }
        if uses(0, GLOBAL)
            && let Some(slot) = used.iter().find(|u| u.root == RootType::Constants).map(|u| u.slot)
            && let Some(Root::Constants(words)) = self.roots_ref(compute).get(usize::from(slot))
            && let Some(&at) = words.get(1)
            && let Some((base, len)) = entry(0, GLOBAL).as_ref().and_then(crate::descriptor::host::buffer_range)
        {
            let at = u64::from(at);
            let _ = write!(text, "\n    ~root constants {words:08x?}: record at {at:#x} of the buffer at {base:#x} bytes {len}");
            if at + 64 <= len {
                Self::slot_words(&mut text, heap, "G", base + at, (len - at).min(256) as usize);
            }
        }
        text
    }

    /// Up to 2048 bytes of title memory at `address` as hex words (a `~raw`
    /// line), and a `~slot` line for every word of them that names a
    /// texture view in `heap` ([`State::slot_values`]).
    #[cfg(feature = "diagnostics")]
    fn slot_words(text: &mut String, heap: &crate::descriptor::Heap, label: &str, address: u64, len: usize) {
        use std::fmt::Write;
        let mut bytes = vec![0u8; len.min(2048) & !3];
        if bytes.is_empty() || !crate::host::read_into(address as *const u8, &mut bytes) {
            let _ = write!(text, "\n    ~raw {label} at {address:#x} bytes {len}: unreadable");
            return;
        }
        let words: Vec<u32> =
            bytes.chunks_exact(4).map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]])).collect();
        Self::slot_values(text, heap, label, address, len as u64, &words);
    }

    /// `words` (read at `address`, of `len` bytes there; root constants:
    /// address 0) as a `~raw` line, and a `~slot` line for every word that
    /// names a texture view in `heap`.
    #[cfg(feature = "diagnostics")]
    fn slot_values(
        text: &mut String,
        heap: &crate::descriptor::Heap,
        label: &str,
        address: u64,
        len: u64,
        words: &[u32],
    ) {
        use std::fmt::Write;
        let _ = write!(text, "\n    ~raw {label} at {address:#x} bytes {len}:");
        for w in words {
            let _ = write!(text, " {w:08x}");
        }
        for (i, &index) in words.iter().enumerate() {
            let names = index != 0
                && heap
                    .handle(index)
                    .and_then(crate::descriptor::view)
                    .as_ref()
                    .is_some_and(crate::descriptor::host::is_texture_view);
            if names {
                text.push_str(&Self::slot_line(heap, label, i * 4, index));
            }
        }
    }

    /// `VICTORY_CAPTURE_SHADER_FRAMES` (`crate::capture::shader_drawn`): a
    /// draw or dispatch with the shader `VICTORY_CAPTURE_SHADER` names makes
    /// its frame captured from here on. Before its own line is listed. A
    /// draw passes its first viewport (`VICTORY_CAPTURE_SHADER_SIZE`); a
    /// dispatch (`compute`) none. Also counts the op for
    /// `VICTORY_LOOP_CAPS` (`crate::loop_caps::drawn`).
    #[cfg(feature = "diagnostics")]
    fn shader_drawn(&self, compute: bool) {
        crate::loop_caps::drawn(self.pipeline as This);
        if crate::capture::wanted_shaders().is_empty() {
            return;
        }
        if crate::pipeline::host_pipeline(self.pipeline as This)
            .is_some_and(|p| p.stages.iter().any(|s| crate::capture::wanted_shader(&s.shader.hash)))
        {
            let viewport = self.viewports.first().filter(|_| !compute).map(|v| (v.Width as u32, v.Height as u32));
            crate::capture::shader_drawn(crate::queue::presented() + 1, viewport);
        }
    }

    /// `VICTORY_DUMP_SOURCES` (`crate::capture::source_shader`): for a draw
    /// or dispatch of a captured frame with a shader it names, one log line
    /// per constant buffer that shader reads through its table or a root
    /// view (its words), and for the word at byte 0x20 of each (where
    /// `PS_BakeDecorations` keeps the heap slot of the texture it bakes
    /// from) and every other word that names a texture view of the heap,
    /// the slot's line ([`State::slot_line`]: the title's view with its
    /// texture's size, format, levels, host copy, staging and memory, the
    /// host slot, the queue of textures picked by index) and the view's
    /// words. Those textures, and the ones its table holds, are dumped once
    /// a captured frame, every mip, at the frame's end (`crate::capture::note_source`); its
    /// render and depth targets and the textures it stores to are dumped as
    /// targets after them (`crate::capture::note_written`). Called after the
    /// draw's preparation, so slots the draw makes are made.
    #[cfg(feature = "diagnostics")]
    fn dump_sources(&self, compute: bool) {
        if !crate::capture::sources_now() {
            return;
        }
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return;
        };
        let heap = self
            .heaps
            .iter()
            .filter(|&&h| h != 0)
            .map(|&h| crate::descriptor::heap(h as This))
            .find(|h| !h.samplers());
        let roots = self.roots_ref(compute);
        let mut written = Vec::new();
        for stage in p.stages.iter().filter(|s| crate::capture::source_shader(&s.shader.hash)) {
            let hash = &stage.shader.hash;
            let t = stage.translated();
            // What it stores to, dumped after what it samples (noted below).
            for u in t.used.iter().filter(|u| u.root == RootType::Table && u.kind == ResourceType::Uav) {
                if let Some(Root::Table(table)) = roots.get(usize::from(u.slot))
                    && let Some(View::Unordered(r, _, _)) =
                        crate::descriptor::view(table + u64::from(u.table_offset_dwords) * 4)
                {
                    written.push(r);
                }
            }
            if !compute {
                written.extend(self.targets.iter().copied());
                written.push(self.depth);
            }
            for u in t.used.iter().filter(|u| u.root == RootType::Table && u.kind != ResourceType::Sampler) {
                let label = format!("{} s{}+{}", p.name, u.slot, u.table_offset_dwords);
                let Some(Root::Table(table)) = roots.get(usize::from(u.slot)) else {
                    continue;
                };
                let view = crate::descriptor::view(table + u64::from(u.table_offset_dwords) * 4);
                match &view {
                    Some(View::Constant(address, size)) => {
                        Self::source_words(heap, hash, &label, *address, *size as usize);
                    }
                    Some(v) if crate::descriptor::host::is_texture_view(v) => {
                        let text: String = format!("{v:?}").chars().take(300).collect();
                        tracing::info!(
                            "VICTORY_DUMP_SOURCES: shader {hash} {label}: a texture of its table: title=[{}] view {text}",
                            view_state(view.as_ref())
                        );
                        match source_texture(v) {
                            Some(r) => crate::capture::note_source(r, &format!("{hash} {label} (table)")),
                            None => tracing::info!("VICTORY_DUMP_SOURCES: shader {hash} {label}: no resource for that view yet"),
                        }
                    }
                    _ => {}
                }
            }
            for &(slot, _) in &stage.root_cbvs {
                if let Some(Root::View(address)) = roots.get(usize::from(slot)) {
                    Self::source_words(heap, hash, &format!("{} root{slot}", p.name), *address, 256);
                }
            }
            for u in t.used.iter().filter(|u| u.root == RootType::Constants) {
                if let Some(Root::Constants(words)) = roots.get(usize::from(u.slot)) {
                    let text: Vec<String> = words.iter().take(64).map(|w| format!("{w:08x}")).collect();
                    tracing::info!("VICTORY_DUMP_SOURCES: shader {hash} {} root{} constants: {}", p.name, u.slot, text.join(" "));
                }
            }
        }
        for r in written {
            crate::capture::note_written(r as This);
        }
    }

    /// For [`State::dump_sources`]: up to 512 bytes of constants at title
    /// address `address` as words, and the slot line of the word at byte
    /// 0x20 and of every word that names a texture view of `heap`; those
    /// textures are noted for the frame's dump.
    #[cfg(feature = "diagnostics")]
    fn source_words(heap: Option<&crate::descriptor::Heap>, hash: &str, label: &str, address: u64, len: usize) {
        let mut bytes = vec![0u8; len.min(512) & !3];
        if bytes.is_empty() || !crate::host::read_into(address as *const u8, &mut bytes) {
            tracing::info!("VICTORY_DUMP_SOURCES: shader {hash} {label}: constants at {address:#x} ({len} bytes) unreadable");
            return;
        }
        let words: Vec<u32> = bytes.chunks_exact(4).map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]])).collect();
        let text: Vec<String> = words.iter().map(|w| format!("{w:08x}")).collect();
        tracing::info!(
            "VICTORY_DUMP_SOURCES: shader {hash} {label}: constants at {address:#x} ({len} bytes): {}",
            text.join(" ")
        );
        let Some(heap) = heap else {
            tracing::info!("VICTORY_DUMP_SOURCES: shader {hash} {label}: no view heap bound");
            return;
        };
        for (i, &index) in words.iter().enumerate() {
            let at = i * 4;
            let view = heap.handle(index).and_then(crate::descriptor::view);
            let texture = view.as_ref().is_some_and(crate::descriptor::host::is_texture_view);
            if at != 0x20 && !(index != 0 && texture) {
                continue;
            }
            let line = Self::slot_line(heap, &format!("{hash} {label}"), at, index);
            let words: String = match &view {
                Some(v) => format!("{v:?}").chars().take(300).collect(),
                None => "no view (index past the heap, or an empty slot)".into(),
            };
            tracing::info!("VICTORY_DUMP_SOURCES: {} texture_view={texture} view {words}", line.trim());
            if let Some(v) = view.as_ref().filter(|_| texture) {
                match source_texture(v) {
                    Some(r) => crate::capture::note_source(r, &format!("{hash} {label} +{at:#x} slot {index}")),
                    None => tracing::info!(
                        "VICTORY_DUMP_SOURCES: shader {hash} {label} +{at:#x} slot {index}: no resource for that view yet (a placed texture never made)"
                    ),
                }
            }
        }
    }

    /// One `~slot` line: where the slot number was read (`from`, byte
    /// `at`), what the title's heap holds in slot `index` with the state
    /// of that texture ([`view_state`]), what the host slot was made from,
    /// and what the queue of textures picked by index knows of it.
    #[cfg(feature = "diagnostics")]
    fn slot_line(heap: &crate::descriptor::Heap, from: &str, at: usize, index: u32) -> String {
        let title = heap.handle(index).and_then(crate::descriptor::view);
        let host: String = heap
            .host()
            .and_then(|h| h.describe_slot(index))
            .unwrap_or_else(|| "none".into())
            .chars()
            .take(90)
            .collect();
        let queue = match heap.host() {
            Some(h) => h.texture_slot_state(index, crate::frame::current()),
            None => "no host heap".into(),
        };
        format!(
            "\n    ~slot from={from}+{at:#x} slot={index} title=[{}] host=[{host}] queue=[{queue}]",
            view_state(title.as_ref())
        )
    }

    /// `VICTORY_DUMP_AFTER` (`crate::capture::snapshot`): right after a draw
    /// of a captured frame with a stage it names (`how`: the kind of draw),
    /// a copy of each of its render targets the switch names (all when it
    /// names none), and a line in the frame's listing that names it.
    #[cfg(feature = "diagnostics")]
    fn snapshot_after(&self, list: &HostList, how: &str) {
        self.snapshot_uavs_after(list, how);
        if !crate::capture::after_now() {
            return;
        }
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return;
        };
        let Some((stage, wanted)) = p
            .stages
            .iter()
            .find_map(|s| crate::capture::after_shader(&s.shader.hash).map(|w| (s, w)))
        else {
            return;
        };
        // The list as the listing names it (`HostList::note_op`).
        let why = format!("{how} {} ({}) in list {:#x}", p.name, stage.shader.hash, std::ptr::from_ref(list) as usize);
        for (i, &t) in self.targets.iter().enumerate() {
            if !wanted.is_empty() && !wanted.contains(&i) {
                continue;
            }
            if let Some(line) = crate::capture::snapshot(list, t as This, &format!("{why}, target {i}")) {
                list.note_op(|| format!("{line} (target {i})"));
            }
        }
    }

    /// `VICTORY_DUMP_AFTER_UAVS` (`crate::capture::snapshot_uav`): right
    /// after a draw (`how`: its kind) of a captured frame, or of the frame
    /// a sighting dumps the targets of, with a stage the switch names, a
    /// copy of each texture that stage binds for unordered access through
    /// its tables (those whose label the switch gives, all when it gives
    /// none; each texture once a draw), and a line in the frame's listing
    /// that names it: what a pass that writes its targets in place left
    /// in them. A view of a buffer, or of a texture with no host copy
    /// made, is passed over.
    #[cfg(feature = "diagnostics")]
    fn snapshot_uavs_after(&self, list: &HostList, how: &str) {
        if !crate::capture::after_uavs_now() {
            return;
        }
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return;
        };
        let mut taken: Vec<usize> = Vec::new();
        for stage in &p.stages {
            let Some(wanted) = crate::capture::after_uavs_shader(&stage.shader.hash) else {
                continue;
            };
            // The list as the listing names it (`HostList::note_op`).
            let why =
                format!("{how} {} ({}) in list {:#x}", p.name, stage.shader.hash, std::ptr::from_ref(list) as usize);
            for u in &stage.translated().used {
                if u.kind != ResourceType::Uav || u.root != RootType::Table {
                    continue;
                }
                let label = format!("s{}+{}", u.slot, u.table_offset_dwords);
                if !wanted.is_empty() && !wanted.contains(&label) {
                    continue;
                }
                let Some(Root::Table(table)) = self.roots_ref(false).get(usize::from(u.slot)) else {
                    continue;
                };
                let Some(View::Unordered(resource, ..)) =
                    crate::descriptor::view(table + u64::from(u.table_offset_dwords) * 4)
                else {
                    continue;
                };
                if taken.contains(&resource) || crate::resource::host_copy_made(resource as This).is_none() {
                    continue;
                }
                taken.push(resource);
                if let Some(line) = crate::capture::snapshot_uav(list, resource as This, &format!("{why}, uav {label}")) {
                    list.note_op(|| format!("{line} (uav {label})"));
                }
            }
        }
    }

    /// `VICTORY_DUMP_AFTER_BUFFERS` (`crate::capture::snapshot_buffers`):
    /// right after a draw or dispatch (`compute`, whose roots it reads) of
    /// a captured frame with a stage it names (`how`: the kind of op), a
    /// copy of the card's bytes of every buffer those stages bind (each
    /// binding once, labelled as `VICTORY_LIST_SLOTS` labels it), and a
    /// line in the frame's listing that names it. Each is copied from the
    /// host copy its binding is on: a table's buffer view from the copy its
    /// slot shows (`buffer_copy`), constants and root views from the copy
    /// their address finds, as they are bound.
    ///
    /// shortcut: a root constant buffer not on 256 bytes is bound from a
    /// fill of its own (`root_view`), not from the copy shown; it holds
    /// what title memory held at the submission.
    #[cfg(feature = "diagnostics")]
    fn buffers_after(&self, list: &HostList, compute: bool, how: &str, args: Vec<crate::capture::Binding>) {
        use crate::capture::{Binding, Snap};
        let (buffers, order) = (crate::capture::after_buffers_now(), crate::capture::after_order_now());
        if !buffers && !order {
            return;
        }
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return;
        };
        let named: Vec<_> = p
            .stages
            .iter()
            .filter(|s| buffers && crate::capture::after_buffers_shader(&s.shader.hash))
            .collect();
        // A dispatch of no named program may still write the argument
        // records of a named program's indirect draws (the title's GPU
        // cull passes): its bindings are looked at, and it is snapshotted
        // if one of its unordered access views covers such records.
        let feeder = named.is_empty() && buffers && compute;
        let stages: Vec<_> = if feeder { p.stages.iter().collect() } else { named };
        let order_only = || {
            // `VICTORY_DUMP_AFTER_ORDER`: the op's place on the card only.
            let named: Vec<_> = p
                .stages
                .iter()
                .filter(|s| order && crate::capture::after_order_shader(&s.shader.hash))
                .map(|s| s.shader.hash.as_str())
                .collect();
            if !named.is_empty() {
                let names = named.join(" ");
                let why = format!("{how} {} ({names}) in list {:#x}", p.name, std::ptr::from_ref(list) as usize);
                crate::capture::snapshot_buffers(list, &[], &names, &why, Snap::Order);
            }
        };
        if stages.is_empty() || (feeder && !self.writes_named_records(&stages)) {
            order_only();
            return;
        }
        // An indirect op's argument records (`args`): what the title's cull
        // passes left for it and what the clamp made of them, beside what
        // its programs read.
        let mut bindings: Vec<Binding> = args;
        for s in &stages {
            for u in &s.translated().used {
                if u.root != RootType::Table || u.kind == ResourceType::Sampler {
                    continue;
                }
                let label = format!("s{}+{}", u.slot, u.table_offset_dwords);
                if bindings.iter().any(|b| b.label == label) {
                    continue;
                }
                let Some(Root::Table(table)) = self.roots_ref(compute).get(usize::from(u.slot)) else {
                    continue;
                };
                let Some(view) = crate::descriptor::view(table + u64::from(u.table_offset_dwords) * 4) else {
                    continue;
                };
                // A constant buffer of a table is filled into scratch memory
                // at submission (`bind`): the op does not read its copy.
                let filled = matches!(view, View::Constant(..));
                // A texture, or a null view.
                let Some((copy, address, len)) = buffer_of(&view, true) else {
                    continue;
                };
                bindings.push(Binding { label, address, len, copy, filled, scratch: None, card_only: false, picked: None });
            }
            let roots = [("rootcbv", &s.root_cbvs), ("rootsrv", &s.root_srvs), ("rootuav", &s.root_uavs)];
            for (kind, slots) in roots {
                for &(slot, _) in slots.iter() {
                    let label = format!("{kind}{slot}");
                    if bindings.iter().any(|b| b.label == label) {
                        continue;
                    }
                    if let Some(&Root::View(address)) = self.roots_ref(compute).get(usize::from(slot)) {
                        let copy = crate::shadow::find(address, 1);
                        bindings.push(Binding {
                            label,
                            address,
                            len: 0,
                            copy,
                            filled: false,
                            scratch: None,
                            card_only: false,
                            picked: None,
                        });
                    }
                }
            }
        }
        // Buffers its programs may pick from the view heap by an index
        // they read from a root constant (SM 6.6 dynamic resources: the
        // cull passes' instance records and matrices): every root
        // constant word that names a buffer view of the heap.
        for (label, index) in picked_words(self.roots_ref(compute)) {
            if bindings.iter().any(|b| b.picked == Some(index)) {
                continue;
            }
            let Some(view) = self.heap_view(index) else {
                continue;
            };
            // Only a copy made already: the word may be no index at all.
            let Some((copy, address, len)) = buffer_of(&view, false) else {
                continue;
            };
            if copy.is_none() {
                static SAID: std::sync::Mutex<Vec<u32>> = std::sync::Mutex::new(Vec::new());
                let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
                if said.len() < 32 && !said.contains(&index) {
                    said.push(index);
                    tracing::info!(
                        index,
                        "VICTORY_DUMP_AFTER_BUFFERS: root constant word {index} names a buffer view of the heap ({address:#x}+{len:#x}) with no host copy: not snapshotted, nothing is made for it [{}]",
                        p.name
                    );
                }
                continue;
            }
            bindings.push(Binding {
                label,
                address,
                len,
                copy,
                filled: false,
                scratch: None,
                card_only: false,
                picked: Some(index),
            });
        }
        let names = stages.iter().map(|s| s.shader.hash.as_str()).collect::<Vec<_>>().join(" ");
        let list_key = std::ptr::from_ref(list) as usize;
        let (names, why, kind) = if feeder {
            let why = format!("{how} {} (feeds {names}) in list {list_key:#x}", p.name);
            (format!("feeds {names}"), why, Snap::Feeder)
        } else {
            let why = format!("{how} {} ({names}) in list {list_key:#x}", p.name);
            (names, why, Snap::Named)
        };
        if let Some(line) = crate::capture::snapshot_buffers(list, &bindings, &names, &why, kind) {
            list.note_op(|| line);
        }
    }

    /// Whether a dispatch's programs (`stages`) bind an unordered access
    /// view, in a table or at the root, over argument records of a named
    /// program's indirect draws (`crate::capture::feeds_named`). Looks up
    /// views and existing copies only: it makes nothing.
    #[cfg(feature = "diagnostics")]
    fn writes_named_records(&self, stages: &[&crate::pipeline::host::Stage]) -> bool {
        let roots = self.roots_ref(true);
        stages.iter().any(|s| {
            let tables = s.translated().used.iter().filter(|u| u.root == RootType::Table && u.kind == ResourceType::Uav);
            let in_tables = tables.into_iter().any(|u| {
                let Some(Root::Table(table)) = roots.get(usize::from(u.slot)) else {
                    return false;
                };
                crate::descriptor::view(table + u64::from(u.table_offset_dwords) * 4)
                    .and_then(|v| crate::descriptor::host::buffer_range(&v))
                    .is_some_and(|(address, len)| crate::capture::feeds_named(address, len))
            });
            in_tables
                || s.root_uavs.iter().any(|&(slot, _)| match roots.get(usize::from(slot)) {
                    Some(&Root::View(address)) => {
                        // A root view reads to its buffer's end.
                        let len = crate::shadow::existing(address, 1).map_or(1, |c| c.left(address).max(1));
                        crate::capture::feeds_named(address, len)
                    }
                    _ => false,
                })
        })
    }

    /// The view at `index` of the title's view heap bound for the op.
    #[cfg(feature = "diagnostics")]
    fn heap_view(&self, index: u32) -> Option<View> {
        let heap = self
            .heaps
            .iter()
            .filter(|&&h| h != 0)
            .map(|&h| crate::descriptor::heap(h as This))
            .find(|h| !h.samplers())?;
        crate::descriptor::view(heap.handle(index)?)
    }

    /// `VICTORY_DUMP_AFTER_BUFFERS`: an indirect draw of a named program
    /// notes its argument records, in any frame, so that the dispatches of
    /// a later captured frame that write them are found
    /// (`crate::capture::feeds_named`).
    #[cfg(feature = "diagnostics")]
    fn note_fed(&self, arguments: u64, len: u64) {
        if !crate::capture::after_buffers_named() {
            return;
        }
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return;
        };
        if p.stages.iter().any(|s| crate::capture::after_buffers_shader(&s.shader.hash)) {
            crate::capture::note_fed(arguments, len);
        }
    }

    /// `VICTORY_DUMP_PED_ALBEDO` (`crate::capture::ped_shader`): for a draw
    /// of a captured frame with a pixel shader it names (the first
    /// `crate::capture::PED_DRAWS` of the frame; `how`: the kind of draw),
    /// the words the shader picks its textures by, read from title memory
    /// as its code reads them, and one line per texture they name (the
    /// slot's line, [`State::slot_line`], with the host copy's size and
    /// the mips it was made without, and whether the host heap has the
    /// slot at all); those textures are dumped once a frame, every mip
    /// (`crate::capture::note_ped`).
    ///
    /// From the disassembly of the title's ped G-buffer shaders
    /// (`PS_DeferredPedTexturedNC`; `shader-info --disasm` of the
    /// containers `VICTORY_DUMP_MATCH` writes):
    /// - 94d281151ca58b4f and its `_Packed` twin 62f761fb777fc811: a
    ///   material record. Its byte offset is dword 7 (byte 0x1c) of the
    ///   constant buffer at dword 56 of the table in user data 9 (`s1+56`;
    ///   `s_load_dwordx4 [s9], 0xe0`, `s_buffer_load_dword s19, 0x1c`); the
    ///   record lies in the raw buffer at dword 160 of the table in user
    ///   data 8 (`s0+160`, t262, 4,915,200 bytes; `[s8], 0x280`). Its
    ///   words are heap indices (`<< 5`, `s_load_dwordx8` from the heap in
    ///   user data 15): +0 an id map (sampled when bit `(n + 1) & 31` of
    ///   the record's word at +0xe10 is set, n the word at byte 0x18 of
    ///   the buffer `s1+8`; its red times 63, at most 7, is the layer k,
    ///   else k = 0), +4 two channels at uv 0 (decoded as a normal,
    ///   `* 2 - 1`), +8 three channels at uv 0, +12 four channels at uv 0
    ///   (which of the two is the base colour is not traced; both are
    ///   dumped); for layer k, +1936+16k (red and blue, at the layer's uv)
    ///   and +1940+16k, and +2064+16k to +2076+16k (four textures, when
    ///   bit 0 of +0xe10 is set). Also the instance texture: the word at byte
    ///   u14+8 of the raw buffer at dword 688 of table 0 (`s0+688`;
    ///   `[s8], 0xac0`; u14: the second root constant, user data 14),
    ///   whose alpha takes from the albedo's weight.
    /// - 398971d1222d8f95 and 7fe75645c406cac6 (`_b1a27fc2`): no record;
    ///   the words at bytes u14+0 to u14+44 of the `s0+688` buffer are the
    ///   heap indices (398971d1222d8f95: three channels at +20, two at
    ///   +32; 7fe75645c406cac6: three at +8 and +24, four at +16).
    ///
    /// Which applies is read from the shader's resources (a constant
    /// buffer at `s1+56` and a buffer at `s0+160`: a record), not its hash.
    #[cfg(feature = "diagnostics")]
    fn dump_ped_albedo(&self, list: &HostList, how: &str) {
        self.watch_ped_slots(list);
        if !crate::capture::ped_now() {
            return;
        }
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return;
        };
        let Some(stage) = p.stages.iter().find(|s| crate::capture::ped_shader(&s.shader.hash)) else {
            return;
        };
        let Some((frame, draw)) = crate::capture::ped_draw() else {
            return;
        };
        let hash = &stage.shader.hash;
        let t = stage.translated();
        let roots = self.roots_ref(false);
        let head = format!("VICTORY_DUMP_PED_ALBEDO: frame {frame} draw {draw} shader {hash}");
        // The view at dword `dwords` of the table in user data `user_data`.
        let table_view = |kind: ResourceType, user_data: u8, dwords: u32| -> Option<View> {
            let u = t.used.iter().find(|u| {
                u.root == RootType::Table && u.kind == kind && u.user_data == user_data && u.table_offset_dwords == dwords
            })?;
            let Some(Root::Table(table)) = roots.get(usize::from(u.slot)) else {
                return None;
            };
            crate::descriptor::view(table + u64::from(dwords) * 4)
        };
        // u14: the root constant in user data 14.
        let u14 = t
            .used
            .iter()
            .find(|u| u.root == RootType::Constants && u.user_data <= 14)
            .and_then(|u| match roots.get(usize::from(u.slot)) {
                Some(Root::Constants(words)) => words.get(usize::from(14 - u.user_data)).copied(),
                _ => None,
            });
        let heap = self
            .heaps
            .iter()
            .filter(|&&h| h != 0)
            .map(|&h| crate::descriptor::heap(h as This))
            .find(|h| !h.samplers());
        let viewport = self.viewports.first().map(|v| (v.Width as u32, v.Height as u32));
        let slots = heap.and_then(|h| h.host()).map_or_else(|| "no host heap".to_owned(), |h| h.slots_text());
        tracing::info!(
            "{head}: {how} in list {:#x}, viewport {viewport:?}, u14 {}; {slots}",
            list.list.as_raw() as usize,
            u14.map_or_else(|| "not bound".to_owned(), |v| format!("{v:#x}"))
        );
        let Some(heap) = heap else {
            tracing::info!("{head}: no view heap bound");
            return;
        };
        // The textures to log, as (what, word read, heap index).
        let mut named: Vec<(String, String, u32)> = Vec::new();
        let instances = table_view(ResourceType::Srv, 8, 688);
        let record = table_view(ResourceType::Cbv, 9, 56).zip(table_view(ResourceType::Srv, 8, 160));
        match &record {
            Some((View::Constant(address, size), buffer)) => {
                let mut word = [0u8; 4];
                let offset = (*size >= 32 && crate::host::read_into((address + 0x1c) as *const u8, &mut word))
                    .then(|| u32::from_le_bytes(word));
                let Some(offset) = offset else {
                    tracing::info!("{head}: record offset: constants s1+56 at {address:#x} ({size} bytes) unreadable");
                    return;
                };
                let range = crate::descriptor::host::buffer_range(buffer);
                let at = |o: u32| ped_word(buffer, u64::from(offset) + u64::from(o));
                let text = |o: u32| at(o).map_or_else(|e| e, |w| format!("{w:#x}"));
                let layers: Vec<String> = (0..8u32)
                    .map(|k| {
                        let o = 16 * k;
                        format!(
                            "k{k}: +1936 {} +1940 {} +2064.. [{} {} {} {}]",
                            text(1936 + o),
                            text(1940 + o),
                            text(2064 + o),
                            text(2068 + o),
                            text(2072 + o),
                            text(2076 + o)
                        )
                    })
                    .collect();
                tracing::info!(
                    "{head}: record offset {offset:#x} (dword 7 of constants s1+56 at {address:#x}, {size} bytes); material buffer s0+160 {}; +0 {} +4 {} +8 {} +12 {} +16 {}, mask +0xe10 {}; layers {}",
                    range.map_or_else(|| "with no title range".to_owned(), |(a, l)| format!("at {a:#x}+{l:#x}")),
                    text(0),
                    text(4),
                    text(8),
                    text(12),
                    text(16),
                    text(0xe10),
                    layers.join("; ")
                );
                for (o, what) in [
                    (0, "+0 id map (if the mask bit is set)"),
                    (4, "+4 two channels, uv 0"),
                    (8, "+8 three channels, uv 0"),
                    (12, "+12 four channels, uv 0"),
                ] {
                    if let Ok(w) = at(o) {
                        named.push((what.to_owned(), format!("record {offset:#x}+{o}"), w));
                    }
                }
                for k in 0..crate::capture::ped_layers() as u32 {
                    for (o, what) in [
                        (1936, "(red and blue, layer uv)"),
                        (1940, "(layer uv)"),
                        (2064, "(if mask bit 0)"),
                        (2068, "(if mask bit 0)"),
                        (2072, "(if mask bit 0)"),
                        (2076, "(if mask bit 0)"),
                    ] {
                        let o = o + 16 * k;
                        if let Ok(w) = at(o) {
                            named.push((format!("layer {k} +{o} {what}"), format!("record {offset:#x}+{o}"), w));
                        }
                    }
                }
                // The instance texture whose alpha the albedo's weight loses.
                if let (Some(buffer), Some(u14)) = (&instances, u14) {
                    match ped_word(buffer, u64::from(u14) + 8) {
                        Ok(w) => named.push(("instance +8 (alpha)".to_owned(), format!("s0+688 {u14:#x}+8"), w)),
                        Err(e) => tracing::info!("{head}: instance word s0+688 {u14:#x}+8: {e}"),
                    }
                }
            }
            Some((other, _)) => {
                let text: String = format!("{other:?}").chars().take(120).collect();
                tracing::info!("{head}: s1+56 is no constant buffer view: {text}");
            }
            None => {
                // No record: the instance words alone.
                match (&instances, u14) {
                    (Some(buffer), Some(u14)) => {
                        let words: Vec<Result<u32, String>> =
                            (0..12u32).map(|i| ped_word(buffer, u64::from(u14) + u64::from(4 * i))).collect();
                        let text: Vec<String> =
                            words.iter().map(|w| w.as_ref().map_or_else(|e| e.clone(), |w| format!("{w:#x}"))).collect();
                        tracing::info!(
                            "{head}: no material record (no constants s1+56 or buffer s0+160); instance words s0+688 {} at {u14:#x}+0..+44: {}",
                            crate::descriptor::host::buffer_range(buffer)
                                .map_or_else(|| "with no title range".to_owned(), |(a, l)| format!("at {a:#x}+{l:#x}")),
                            text.join(" ")
                        );
                        for (i, w) in words.into_iter().enumerate() {
                            // The words that name texture views (the others are
                            // values; the shaders' indices sit among them).
                            if let Ok(w) = w
                                && w != 0
                                && heap
                                    .handle(w)
                                    .and_then(crate::descriptor::view)
                                    .as_ref()
                                    .is_some_and(crate::descriptor::host::is_texture_view)
                            {
                                named.push((format!("instance +{}", 4 * i), format!("s0+688 {u14:#x}+{}", 4 * i), w));
                            }
                        }
                    }
                    (None, _) => tracing::info!("{head}: no material record and no buffer s0+688"),
                    (_, None) => tracing::info!("{head}: no material record and no root constant u14"),
                }
            }
        }
        for (what, from, index) in named {
            Self::ped_texture(heap, &head, draw, &what, &from, index);
        }
    }

    /// `VICTORY_PED_WATCH` (`crate::ped_watch`): for a draw with a watched
    /// shader, the heap slots it picks its base textures from, read as
    /// [`State::dump_ped_albedo`] reads them (a material record: +4, +8
    /// and +12; no record: the instance words that name texture views),
    /// noted on the list with what the host slot holds now. Every frame,
    /// not only captured ones.
    #[cfg(feature = "diagnostics")]
    fn watch_ped_slots(&self, list: &HostList) {
        if !crate::ped_watch::on() {
            return;
        }
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return;
        };
        let Some(stage) = p.stages.iter().find(|s| crate::ped_watch::watched(&s.shader.hash)) else {
            return;
        };
        let Some(heap_at) = self
            .heaps
            .iter()
            .copied()
            .filter(|&h| h != 0)
            .find(|&h| !crate::descriptor::heap(h as This).samplers())
        else {
            return;
        };
        let heap = crate::descriptor::heap(heap_at as This);
        let Some(host) = heap.host() else {
            return;
        };
        let t = stage.translated();
        let roots = self.roots_ref(false);
        let table_view = |kind: ResourceType, user_data: u8, dwords: u32| -> Option<View> {
            let u = t.used.iter().find(|u| {
                u.root == RootType::Table && u.kind == kind && u.user_data == user_data && u.table_offset_dwords == dwords
            })?;
            let Some(Root::Table(table)) = roots.get(usize::from(u.slot)) else {
                return None;
            };
            crate::descriptor::view_quiet(table + u64::from(dwords) * 4)
        };
        let mut words: Vec<(u32, u32)> = Vec::new();
        match table_view(ResourceType::Cbv, 9, 56).zip(table_view(ResourceType::Srv, 8, 160)) {
            Some((View::Constant(address, size), buffer)) => {
                let mut word = [0u8; 4];
                if size >= 32 && crate::host::read_into((address + 0x1c) as *const u8, &mut word) {
                    let offset = u64::from(u32::from_le_bytes(word));
                    for o in [4u32, 8, 12] {
                        if let Ok(w) = ped_word(&buffer, offset + u64::from(o)) {
                            words.push((o, w));
                        }
                    }
                }
            }
            Some(_) => {}
            None => {
                let u14 = t
                    .used
                    .iter()
                    .find(|u| u.root == RootType::Constants && u.user_data <= 14)
                    .and_then(|u| match roots.get(usize::from(u.slot)) {
                        Some(Root::Constants(words)) => words.get(usize::from(14 - u.user_data)).copied(),
                        _ => None,
                    });
                if let (Some(buffer), Some(u14)) = (table_view(ResourceType::Srv, 8, 688), u14) {
                    for i in 0..12u32 {
                        if let Ok(w) = ped_word(&buffer, u64::from(u14) + u64::from(4 * i))
                            && w != 0
                            && heap
                                .handle(w)
                                .and_then(crate::descriptor::view_quiet)
                                .as_ref()
                                .is_some_and(crate::descriptor::host::is_texture_view)
                        {
                            words.push((4 * i, w));
                        }
                    }
                }
            }
        }
        use crate::ped_watch::{DRAWS, NOT_TEXTURE, NOTED, NULL_RECORDED, PAST_HEAP, count};
        count(DRAWS, 1);
        let frame = crate::queue::presented() + 1;
        for (word, index) in words {
            if index == 0 {
                continue;
            }
            if index >= host.count() {
                count(PAST_HEAP, 1);
                continue;
            }
            // A record word that names a view of something else is not a
            // texture the shader samples (one that names no view is noted:
            // its slot reads null).
            let title = heap.handle(index).and_then(crate::descriptor::view_quiet);
            if title.as_ref().is_some_and(|v| !crate::descriptor::host::is_texture_view(v)) {
                count(NOT_TEXTURE, 1);
                continue;
            }
            let key = host.made_key(index);
            count(NOTED, 1);
            if key == 0 {
                count(NULL_RECORDED, 1);
            }
            list.watch_ped_slot(crate::ped_watch::Noted { heap: heap_at, index, word, key, frame });
        }
    }

    /// One texture [`State::dump_ped_albedo`] found: its slot's line, the
    /// host copy, whether the host heap has the slot, the dump's step.
    #[cfg(feature = "diagnostics")]
    fn ped_texture(heap: &crate::descriptor::Heap, head: &str, draw: u32, what: &str, from: &str, index: u32) {
        let past = match heap.host().and_then(|h| h.past_title_text(index)) {
            Some(text) => format!(" {text};"),
            None => String::new(),
        };
        let view = heap.handle(index).and_then(crate::descriptor::view);
        let title = if heap.handle(index).is_none() { " PAST the title's heap: no descriptor;" } else { "" };
        let texture = view.as_ref().filter(|v| crate::descriptor::host::is_texture_view(v)).and_then(source_texture);
        let copy = match texture.map(|r| (r, crate::resource::host_copy_made(r))) {
            None if view.as_ref().is_some_and(crate::descriptor::host::is_texture_view) => {
                "texture never made (a placed view without a resource)".to_owned()
            }
            None => "not a texture view".to_owned(),
            Some((r, None)) => format!("texture {r:?}, no host copy"),
            Some((r, Some(copy))) => {
                // SAFETY: a live resource.
                let d = unsafe { copy.texture.GetDesc() };
                let step = crate::capture::note_ped(r, &format!("d{draw} {from} slot {index}"));
                format!(
                    "texture {r:?}, host copy {}x{} f{} mips {} without the title's top {} (host mip 0 is title mip {}); dump step {}",
                    d.Width,
                    d.Height,
                    d.Format.0,
                    d.MipLevels,
                    copy.dropped,
                    copy.dropped,
                    step.map_or_else(|| "none".to_owned(), |s| format!("{s:02}"))
                )
            }
        };
        let line = Self::slot_line(heap, &format!("{from} ({what})"), 0, index);
        tracing::info!("{head}: {what} slot {index}:{past}{title} {copy}; {}", line.trim());
    }

    /// A mesh draw under `VICTORY_MESH_TEST=scissor` rasterises one pixel:
    /// the scissors before it (`on`), the title's after it.
    fn mesh_scissor(&self, list: &HostList, on: bool) {
        if mesh_test() != 2 {
            return;
        }
        if on {
            let one = RECT { left: 0, top: 0, right: 1, bottom: 1 };
            crate::draw::scissors(list, &vec![one; self.scissors.len().max(1)]);
        } else if !self.scissors.is_empty() {
            crate::draw::scissors(list, &self.scissors);
        }
    }

    /// A direct draw ends the window of clamped records ([`windows`]) only
    /// if its shaders can store to buffers (they may write the arguments):
    /// the title's shadow passes put direct mesh draws between their runs
    /// of indirect ones, and each of them started the window again.
    fn draw_ends_window(&mut self) {
        if self.window.is_some()
            && crate::pipeline::host_pipeline(self.pipeline as This)
                .is_none_or(|p| p.stages.iter().any(|stage| stage.translated().stores))
        {
            self.window = None;
        }
    }

    /// Runs a mesh dispatch of `groups` on the host, as `x` by 1 by 1 (the
    /// title's mesh programs are one-dimensional; a y or z other than 1 is
    /// warned of once, `list.rs`); with the launch guard one of 0 groups in
    /// x is not sent ([`unfit_sent`]).
    pub(crate) fn dispatch_mesh(&mut self, list: &HostList, groups: [u32; 3]) {
        let x = groups[0];
        self.draw_ends_window();
        #[cfg(feature = "diagnostics")]
        self.trace("mesh", x, 0);
        let ran = mesh_test() != 1
            && mesh_kept(self.pipeline)
            && self.prepare_for(list, false, true)
            && match list.list.cast::<ID3D12GraphicsCommandList6>() {
                Ok(l6) => {
                    #[cfg(feature = "diagnostics")]
                    {
                        self.shader_drawn(false);
                        list.note_op(|| self.op_text(format!("mesh {x}"), false));
                        self.dump_sources(false);
                        self.dump_ped_albedo(list, &format!("mesh {x}"));
                    }
                    self.mesh_scissor(list, true);
                    // Judged as sent: x by 1 by 1, as before, whatever y and z.
                    if launch_sent([x, 1, 1], true) {
                        crate::launches::note(list, crate::launches::Kind::Mesh, self.pipeline, [x, 1, 1]);
                        #[cfg(feature = "diagnostics")]
                        let probe = self.probe_before(list);
                        // SAFETY: an open list with everything set.
                        unsafe { l6.DispatchMesh(x, 1, 1) };
                        #[cfg(feature = "diagnostics")]
                        crate::draw_probe::after(list, probe, &self.probe_slots, || self.probe_text(&format!("mesh {x}")));
                    }
                    self.mesh_scissor(list, false);
                    #[cfg(feature = "diagnostics")]
                    {
                        self.snapshot_after(list, &format!("mesh {x}"));
                        self.buffers_after(list, false, &format!("mesh {x}"), Vec::new());
                    }
                    DRAWN.fetch_add(1, Ordering::Relaxed);
                    true
                }
                Err(_) => false,
            };
        if !ran {
            DROPPED.fetch_add(1, Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            dropped(self.pipeline);
        }
    }

    /// The walls trace (`crate::host::walls_trace`): one log line per
    /// frame with the draws of its main pass (four or more colour targets)
    /// by scissor rectangle, and how often each of the title's culling
    /// programs was dispatched. The title clips what it draws
    /// through a window or door to that opening's rectangle while it holds
    /// the camera to be in a room (run 182, frame 1529: 1,386 draws under
    /// `531 0 1789 1337`); in a launch without the room's walls the same
    /// shot has no such rectangle (run 187, frame 1414). The line shows
    /// the frame in which that changes.
    fn walls_census(&self, p: &HostPipeline, compute: bool) {
        const CULL: [(&str, &str); 9] = [
            ("55679a0547649d0b", "tree"),
            ("89d08e561897d4e5", "tree_imposter"),
            ("9209777e8face9dd", "grass"),
            ("17af15c4015cb4b6", "prop"),
            ("fdd56d97a806bcca", "prop_nocull"),
            ("42f717f1b4d18e94", "simple"),
            ("1c4b3c0547e3e6fa", "slod"),
            ("9146291b38ea9ce1", "meshlet_args"),
            ("42683eebec081520", "depth_pyramid_cpu_occlusion"),
        ];
        type Census = (u64, std::collections::BTreeMap<[i32; 4], u32>, [u32; 9]);
        static CENSUS: std::sync::Mutex<Census> =
            std::sync::Mutex::new((u64::MAX, std::collections::BTreeMap::new(), [0; 9]));
        let frame = crate::frame::current();
        let mut census = CENSUS.lock().unwrap_or_else(|e| e.into_inner());
        if census.0 != frame {
            let draws: u32 = census.1.values().sum();
            if draws > 0 {
                let mut rects: Vec<([i32; 4], u32)> = census.1.iter().map(|(r, n)| (*r, *n)).collect();
                rects.sort_unstable_by(|a, b| b.1.cmp(&a.1));
                let scissors: Vec<String> = rects
                    .iter()
                    .take(5)
                    .map(|(r, n)| format!("{} {} {} {} x{n}", r[0], r[1], r[2], r[3]))
                    .collect();
                let counts = census.2;
                let culling: Vec<String> = CULL
                    .iter()
                    .zip(counts)
                    .filter(|(_, n)| *n > 0)
                    .map(|(c, n)| format!("{}={n}", c.1))
                    .collect();
                tracing::info!(
                    frame = census.0,
                    main_pass_draws = draws,
                    rectangles = rects.len(),
                    scissors = ?scissors,
                    culling = ?culling,
                    "walls trace: the frame's main pass by scissor rectangle, and its culling dispatches"
                );
            }
            census.0 = frame;
            census.1.clear();
            census.2 = [0; 9];
        }
        if compute {
            for (i, c) in CULL.iter().enumerate() {
                if p.stages.iter().any(|s| s.shader.hash.as_str() == c.0) {
                    census.2[i] += 1;
                }
            }
        } else if self.targets.iter().filter(|&&t| t != 0).count() >= 4 {
            let r = self.scissors.first().map_or([0; 4], |r| [r.left, r.top, r.right, r.bottom]);
            *census.1.entry(r).or_insert(0) += 1;
        }
    }

    fn roots_ref(&self, compute: bool) -> &Vec<Root> {
        if compute {
            &self.compute
        } else {
            &self.graphics
        }
    }

    fn table_entry(&self, list: &HostList, u: &UsedResource, compute: bool) {
        let Some(Root::Table(table)) = self.roots_ref(compute).get(usize::from(u.slot)) else {
            return;
        };
        let handle = table + u64::from(u.table_offset_dwords) * 4;
        let Some(heap) = self.heap_of(handle) else {
            return;
        };
        let (Some(host), Some(index)) = (heap.host(), heap.index(handle)) else {
            return;
        };
        // The draw reads this very slot: made at once, its upload on the
        // draw's own list (`crate::show_after::in_place`).
        if let Some(view) = crate::show_after::in_place(|| host.mirror(index, handle, true)) {
            readable_bound(list, host, index, handle, u.kind, &view, crate::bound_slots::PATH_TABLE);
            // Up to date by this draw: not the texture pass's to make.
            if crate::descriptor::host::is_texture_view(&view) {
                host.texture_slot_tabled(index, true);
            }
        }
    }

    /// A view the shader reads from the bound view heap itself
    /// (`ResourceDescriptorHeap[]` at an offset the console's metadata
    /// gives), with `VICTORY_HEAP_ENTRIES=1`: brought up to date and moved
    /// to the state it is read in per draw, as a table's are (after PR
    /// #1544). Views a shader indexes at run time are not known per draw
    /// (the heap passes, `heap_textures` and `heap_buffers`, see to those).
    /// shortcut: off by default, these too are left to the heap passes,
    /// which bring a slot up to date within a frame's budget and again only
    /// when it is written: a texture whose memory changes without a slot
    /// write is read stale. On, such textures are uploaded at the draw,
    /// outside the passes' budget.
    fn heap_entry(&self, list: &HostList, u: &UsedResource) {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if self.heaps[0] == 0
            || !*ON.get_or_init(|| std::env::var("VICTORY_HEAP_ENTRIES").as_deref() == Ok("1"))
        {
            return;
        }
        let heap = crate::descriptor::heap(self.heaps[0] as This);
        let handle = heap.start + u64::from(u.table_offset_dwords) * 4;
        let (Some(host), Some(index)) = (heap.host(), heap.index(handle)) else {
            return;
        };
        // As a table's entry: read in place by this draw.
        if let Some(view) = crate::show_after::in_place(|| host.mirror(index, handle, true)) {
            readable_bound(list, host, index, handle, u.kind, &view, crate::bound_slots::PATH_HEAP_ENTRY);
            if crate::descriptor::host::is_texture_view(&view) {
                host.texture_slot_tabled(index, true);
            }
        }
    }

    /// The descriptors a shader reads through tables. Tables holding a
    /// constant buffer are made afresh for the draw in dynamic slots, with
    /// the constant data copied to upload memory when the list is
    /// submitted: the host wants constant buffers 256-byte aligned, the
    /// console only 16. Returns those tables' new byte offsets by root
    /// parameter; the other tables' slots are made from the title's.
    ///
    /// Within a list, the same table holding the same descriptors is made
    /// once: its constant data is copied at submission either way, and the
    /// big tables the world binds would otherwise take hundreds of slots per
    /// draw, wrapping the dynamic slots onto lists not yet submitted.
    pub(crate) fn tables(
        &mut self,
        list: &HostList,
        used: &[UsedResource],
        indexed: &[RootIndexedView],
        compute: bool,
    ) -> Vec<(u8, u32)> {
        let tables = |u: &&UsedResource| u.root == RootType::Table;
        #[cfg(feature = "diagnostics")]
        self.bound_fresh.clear();
        let mut fresh: Vec<u8> = used
            .iter()
            .filter(tables)
            .filter(|u| u.kind == ResourceType::Cbv)
            .map(|u| u.slot)
            .collect();
        // Tables reaching past a host heap smaller than the title's (the
        // host's limit, 1,000,000 views on NVIDIA) are made afresh too: the
        // title's slots there have no host slot of their own.
        for u in used.iter().filter(tables) {
            if fresh.contains(&u.slot) {
                continue;
            }
            let Some(&Root::Table(table)) = self.roots_ref(compute).get(usize::from(u.slot)) else {
                continue;
            };
            let end = table + u64::from(u.table_offset_dwords) * 4;
            let Some(heap) = self.heap_of(table) else {
                continue;
            };
            let (Some(host), Some(index)) = (heap.host(), heap.index(end)) else {
                continue;
            };
            if index >= host.count() {
                fresh.push(u.slot);
            }
        }
        fresh.sort_unstable();
        fresh.dedup();
        for u in used.iter().filter(tables) {
            if !fresh.contains(&u.slot) {
                self.table_entry(list, u, compute);
            }
        }
        for u in used.iter().filter(|u| u.root == RootType::ResourceHeap) {
            self.heap_entry(list, u);
        }
        let mut made = Vec::new();
        for slot in fresh {
            let Some(&Root::Table(table)) = self.roots_ref(compute).get(usize::from(slot)) else {
                continue;
            };
            let entries: Vec<&UsedResource> = used
                .iter()
                .filter(tables)
                .filter(|u| u.slot == slot)
                .collect();
            let Some(heap) = self.heap_of(table) else {
                continue;
            };
            if heap.samplers() || (table - heap.start) % 32 != 0 {
                continue;
            }
            let Some(host) = heap.host() else {
                continue;
            };
            let mut selected: Vec<u32> = indexed
                .iter()
                .filter(|index| index.table_slot == slot)
                .map(|index| {
                    let constant = self.user_value(
                        compute,
                        index.constant_slot,
                        RootType::Constants,
                        index.constant_dword,
                    );
                    // The shader adds i32 byte offsets and shifts by 5.
                    index.byte_offset.wrapping_add(constant << index.shift) / 32
                })
                .collect();
            selected.sort_unstable();
            selected.dedup();
            let n = entries
                .iter()
                .map(|u| u.table_offset_dwords / 8)
                .chain(selected.last().copied())
                .max()
                .unwrap_or(0)
                + 1;
            let last = table.checked_add(u64::from(n - 1) * 32);
            if n > crate::descriptor::host::DYNAMIC
                || last.and_then(|handle| heap.index(handle)).is_none()
            {
                once!(slot, n, "fresh descriptor table exceeds the available span");
                continue;
            }
            // The table and what its entries hold (record words).
            let key = {
                use std::hash::{Hash, Hasher};
                let mut h = std::collections::hash_map::DefaultHasher::new();
                #[cfg(feature = "diagnostics")]
                crate::replay::read(table, n as usize * 32);
                for k in 0..n {
                    let at = table + u64::from(k) * 32;
                    // SAFETY: a descriptor slot in title memory.
                    unsafe { (at as *const [u32; 3]).read_unaligned() }.hash(&mut h);
                }
                (table, n, h.finish())
            };
            // Made afresh earlier in the list: bound again, if each of its
            // buffer views' slots still shows the copy its range is on
            // (`crate::bound_slots`); with `VICTORY_SLOT_FOLLOW=1` a table
            // one of whose slots does not is made afresh again.
            let mut again = None;
            if let Some(&first) = self.fresh_tables.get(&key) {
                // Checked only for the census or the switch: otherwise
                // brought up to date at once, as before (no list kept).
                let check = cfg!(feature = "diagnostics") || crate::bound_slots::follow();
                let mut reads: Vec<(ResourceType, View, Option<ViewCopy>)> = Vec::new();
                let mut elsewhere = false;
                let mut read = |k: u32, kind: ResourceType, view: View| {
                    if !check {
                        readable(list, kind, &view);
                    } else if crate::descriptor::host::buffer_range(&view).is_some() {
                        let (copy, apart) =
                            bound_copy(host, first + k, None, &view, crate::bound_slots::PATH_REUSED, kind);
                        elsewhere |= apart;
                        reads.push((kind, view, copy));
                    } else {
                        let placed = crate::descriptor::host::placed_texture(&view);
                        let view = placed.unwrap_or(view);
                        let copy = crate::descriptor::host::buffer_copy(&view);
                        reads.push((kind, view, copy));
                    }
                };
                for u in entries.iter().filter(|u| u.kind != ResourceType::Cbv) {
                    let handle = table + u64::from(u.table_offset_dwords) * 4;
                    if let Some(view) = crate::descriptor::view(handle) {
                        read(u.table_offset_dwords / 8, u.kind, view);
                    }
                }
                for &k in &selected {
                    if entries.iter().any(|u| u.table_offset_dwords / 8 == k) {
                        continue;
                    }
                    let handle = table + u64::from(k) * 32;
                    if let Some(view) = crate::descriptor::view(handle)
                        && let Some(kind) = view_kind(&view)
                    {
                        read(k, kind, view);
                    }
                }
                // Made afresh in new dynamic slots; with none free, bound
                // again as it is (a draw is not dropped for it).
                if elsewhere && crate::bound_slots::follow() {
                    again = host.dynamic(n);
                    crate::bound_slots::reuse_dropped(again.is_some());
                }
                if again.is_none() {
                    for (kind, view, copy) in reads {
                        readable_on(list, kind, &view, copy);
                    }
                    #[cfg(feature = "diagnostics")]
                    self.bound_fresh.push((table, first, n));
                    made.push((slot, host.shader_index(first) * 32));
                    continue;
                }
                self.fresh_tables.remove(&key);
            }
            let Some(first) = again.or_else(|| host.dynamic(n)) else {
                // No room: the draw must not run with the title's own
                // offsets (slots never made for it); `bind` drops it.
                made.push((slot, u32::MAX));
                continue;
            };
            self.fresh_tables.insert(key, first);
            #[cfg(feature = "diagnostics")]
            self.bound_fresh.push((table, first, n));
            self.dynamic
                .push((std::ptr::from_ref(heap) as usize, first, n));
            // The title's own slots of this table: what the draw reads of
            // them it brings up to date here, in the dynamic slots.
            let title_first = heap.index(table).filter(|first| first + n <= host.count());
            // The whole range: a shader may index past the entries its
            // used-resource list names (descriptor arrays).
            for k in 0..n {
                let index = first + k;
                let used = entries.iter().find(|u| u.table_offset_dwords / 8 == k);
                match crate::descriptor::view(table + u64::from(k) * 32) {
                    Some(View::Constant(address, size)) if address != 0 => {
                        let mut note_preskin = |to: usize| {
                            if compute && slot == 1 && k * 8 == crate::preskin::PARAM_DWORD
                                && size >= crate::preskin::PARAM_BYTES && crate::preskin::enabled()
                            {
                                self.preskin_constants.insert((heap.start, host.shader_index(index) * 32), to);
                            }
                        };
                        // On the card, in order with flights that write
                        // the copy (`crate::host::settle_order`).
                        let card = crate::host::order_fills()
                            .then(|| crate::shadow::existing(address, u64::from(size)))
                            .flatten()
                            .filter(|s| s.fill_eligible(address as usize, size as usize));
                        if let Some(shadow) = card {
                            let Some((gpu, to, buffer, offset)) = list.ordered_scratch(u64::from(size)) else {
                                host.make_null(index);
                                continue;
                            };
                            list.defer_card_fill(to, buffer, offset, &shadow, address as usize, size as usize);
                            note_preskin(to as usize);
                            host.constant_at(index, gpu, size);
                            continue;
                        }
                        // Where a card copy may write it, in memory the card
                        // can copy into (`crate::host::copy_fill_wanted`).
                        if crate::host::copy_fill_wanted(address, u64::from(size)) {
                            // The same bytes filled before in the list
                            // (`HostList::copy_filled`).
                            if let Some((gpu, to)) = list.copy_filled(address as usize, size as usize) {
                                note_preskin(to);
                                host.constant_at(index, gpu, size);
                                continue;
                            }
                            let Some((gpu, to, buffer, offset)) = list.ordered_scratch(u64::from(size)) else {
                                host.make_null(index);
                                continue;
                            };
                            list.defer_copy_fill(
                                gpu,
                                to,
                                buffer,
                                offset,
                                address as usize,
                                size as usize,
                                crate::host::FILL_TABLE,
                            );
                            note_preskin(to as usize);
                            host.constant_at(index, gpu, size);
                            continue;
                        }
                        let Some((gpu, to)) = list.scratch(u64::from(size)) else {
                            host.make_null(index);
                            continue;
                        };
                        list.defer_fill(to, address as *const u8, size as usize, crate::host::FILL_TABLE);
                        note_preskin(to as usize);
                        host.constant_at(index, gpu, size);
                    }
                    Some(view) => {
                        host.make_at(index, &view);
                        let kind = used.map(|u| u.kind).or_else(|| {
                            selected.binary_search(&k).ok().and_then(|_| view_kind(&view))
                        });
                        if let Some(kind) = kind {
                            readable(list, kind, &view);
                        }
                        // The title's slot is a table's: out of the queue
                        // of textures picked by index if the draw read it
                        // (its texture is up to date now), and made in
                        // place as the texture pass would have made it,
                        // for a shader that picks it by index all the same.
                        if let Some(title) = title_first
                            && crate::descriptor::host::is_texture_view(&view)
                        {
                            host.texture_slot_tabled(title + k, kind.is_some());
                            if kind.is_some() {
                                host.mirror(title + k, table + u64::from(k) * 32, true);
                                // `VICTORY_TEXTURE_SWAP`: a stand-in or an
                                // old copy the slot keeps changes over once
                                // this list, which uploads the texture
                                // (`readable` above), has run.
                                if crate::swap::on() {
                                    host.standin_switch(list, title + k);
                                    host.swap_switch(list, title + k);
                                }
                            }
                        }
                    }
                    None => {
                        host.make_null(index);
                        if used.is_some() {
                            once!(slot, "a table entry without a view");
                        }
                    }
                }
            }
            made.push((slot, host.shader_index(first) * 32));
        }
        made
    }

    /// The first draws, at debug level: what they bind and read
    /// (diagnostics builds).
    #[cfg(feature = "diagnostics")]
    fn trace(&self, kind: &str, count: u32, first: u32) {
        static TRACED: AtomicU64 = AtomicU64::new(0);
        if !tracing::enabled!(tracing::Level::DEBUG) {
            return;
        }
        let listed = crate::capture::listed(crate::queue::presented() + 1);
        let logged = listed || TRACED.fetch_add(1, Ordering::Relaxed) < 64;
        let targets: Vec<String> = self
            .targets
            .iter()
            .filter_map(|&t| crate::resource::host_made(t as This))
            .map(|t| {
                // SAFETY: a live resource.
                let d = unsafe { t.GetDesc() };
                format!("{}x{} f{}", d.Width, d.Height, d.Format.0)
            })
            .collect();
        let v = self.vertex[0];
        let line = format!(
            "{kind} {count} from {first} topology {} pipeline {:#x} targets {targets:?} vb {:#x}+{} stride {} reads {:?}",
            self.topology,
            self.pipeline,
            v.address,
            v.size,
            v.stride,
            self.reads(false)
        );
        if logged {
            tracing::debug!("draw {line}");
        }
        let mut frame = FRAME.lock().unwrap_or_else(|e| e.into_inner());
        if frame.len() < 256 {
            frame.push(line);
        }
    }

    /// The probes' light tally (`crate::host_rt_light`): a dispatch of a
    /// tracer that ran, or of a resolve, `ran` or left out, with its
    /// single indirect record at `record` if it is one; recorded in
    /// `list`, where the tally may have the card copy a view's bytes right
    /// after the dispatch ([`State::card_copy`]).
    #[cfg(feature = "diagnostics")]
    fn light_noted(&self, list: &HostList, ran: bool, record: Option<u64>) {
        use crate::host_rt_light::{self as tally, Role};
        let Some(role) = crate::pipeline::light_role(self.pipeline as This) else {
            return;
        };
        let mut take = |want: (u64, u64)| self.card_copy(list, want);
        // A buffer view's range (a constant buffer's too).
        let range_in = |slot: u8, dword: u32| {
            self.table_view(true, slot, dword).and_then(|v| match v {
                View::Constant(at, size) => Some((at, u64::from(size))),
                v => crate::descriptor::host::buffer_range(&v),
            })
        };
        let range = |dword: u32| range_in(tally::TABLE_SLOT, dword);
        match role {
            Role::Tracer { hash, spliced } => {
                if !ran {
                    return;
                }
                let writes: Vec<_> = self.light_views().into_iter().filter(|v| v.0).map(|v| v.1).collect();
                let mut views = tally::TracerViews::default();
                if spliced && hash == victory_shader::splice::PROBES {
                    views.distance = range(tally::TRACER_DISTANCE_DWORD);
                    views.bins = range(tally::TRACER_BINS_DWORD);
                    views.records = range(tally::TRACER_RECORDS_DWORD);
                    views.constants = range(tally::TRACER_CONSTANTS_DWORD);
                    views.requests = range(tally::TRACER_REQUESTS_DWORD);
                }
                if hash == victory_shader::splice::IC_SHADOW {
                    // The cells' view and its format (an unordered buffer
                    // view's first dword).
                    let view = self.table_view(true, tally::TABLE_SLOT, tally::SHADOW_CELLS_DWORD);
                    let format = match &view {
                        Some(View::Unordered(_, _, Some(desc))) => Some(desc[0]),
                        Some(View::Placed(true, _, desc)) => Some(desc[0]),
                        _ => None,
                    };
                    let cells = view.as_ref().and_then(crate::descriptor::host::buffer_range);
                    views.cells = cells.zip(format).map(|((at, len), f)| (at, len, f));
                }
                if hash == victory_shader::splice::IC_GATHER {
                    // Its copy of the IC constants, against the resolves'
                    // (`crate::host_rt_lookup`).
                    views.ic_constants = crate::host_rt_lookup::constants_view(&self.light_buffers());
                }
                tally::traced(hash, spliced, spliced && self.host_tlas_short, &writes, &views, &mut take);
            }
            Role::Resolve => {
                let reads: Vec<_> = if ran {
                    self.light_views().into_iter().filter(|v| !v.0).map(|v| v.1).collect()
                } else {
                    Vec::new()
                };
                // Its own layout (the resolves' tables differ: the views
                // are told apart from what they are, not where they sit).
                let materials = range_in(tally::MATERIAL_SLOT, tally::RESOLVE_MATERIALS_DWORD);
                let mut atlas = || self.atlas_copy(list);
                let key = std::ptr::from_ref(list) as usize;
                let mut hold = |want: (u64, u64), picture: u64| {
                    if let Some((_, view)) = self.table_buffer(want)
                        && let Some((copy, address, len)) = crate::descriptor::host::buffer_copy(&view)
                    {
                        tally::hold_light(key, picture, want, copy, address, len);
                    }
                };
                tally::resolved(&self.light_buffers(), materials, ran, record, &reads, &mut take, &mut atlas, &mut hold);
            }
        }
    }

    /// For the light tally: before a dispatch about to be recorded in
    /// `list`, a probe resolve's light copied on the card
    /// (`crate::host_rt_light::before_resolve`).
    #[cfg(feature = "diagnostics")]
    fn light_before(&self, list: &HostList) {
        use crate::host_rt_light::{self as tally, Role};
        if !matches!(crate::pipeline::light_role(self.pipeline as This), Some(Role::Resolve)) {
            return;
        }
        let mut take = |want: (u64, u64)| self.card_copy(list, want);
        tally::before_resolve(&self.light_buffers(), &mut take);
    }

    /// For the light tally: the probe resolves' distance atlas
    /// (`crate::host_rt_light::ATLAS_DWORD`) copied on the card in `list`
    /// right after the dispatch just recorded, if it is the texture it is.
    #[cfg(feature = "diagnostics")]
    fn atlas_copy(
        &self,
        list: &HostList,
    ) -> Option<(Box<dyn crate::host_rt_lookup::Card>, crate::host_rt_lookup::AtlasShape)> {
        use crate::host_rt_light as tally;
        let view = self.table_view(true, tally::ATLAS_SLOT, tally::ATLAS_DWORD)?;
        let view = crate::descriptor::host::placed_texture(&view).unwrap_or(view);
        let View::Shader(resource, _) = view else {
            return None;
        };
        let texture = crate::resource::host_resource(resource as This)?;
        // SAFETY: a live resource.
        if unsafe { texture.GetDesc() }.Format.0 != tally::ATLAS_FORMAT {
            return None;
        }
        let (card, (width, height, pitch, _)) = crate::capture::card_texture_copy(list, resource as This, SHADER_RESOURCE)?;
        Some((Box::new(card), crate::host_rt_lookup::AtlasShape { width, height, pitch }))
    }

    /// The buffer view of the dispatch's tables whose range is `want`: its
    /// title descriptor and view (diagnostics).
    #[cfg(feature = "diagnostics")]
    fn table_buffer(&self, want: (u64, u64)) -> Option<(u64, View)> {
        let p = crate::pipeline::host_pipeline(self.pipeline as This)?;
        p.stages.iter().flat_map(|s| s.translated().used.iter()).find_map(|u| {
            if !matches!(u.root, RootType::Table) || !matches!(u.kind, ResourceType::Srv | ResourceType::Uav) {
                return None;
            }
            let Some(&Root::Table(table)) = self.roots_ref(true).get(usize::from(u.slot)) else {
                return None;
            };
            let handle = table + u64::from(u.table_offset_dwords) * 4;
            let v = crate::descriptor::view(handle)?;
            (crate::descriptor::host::buffer_range(&v) == Some(want)).then_some((handle, v))
        })
    }

    /// For the light tally (`crate::host_rt_light`): a copy, made on the
    /// card in `list` right after the dispatch just recorded, of the bytes
    /// of the buffer view of its tables whose range is `want`, from the
    /// host copy that view is looked up on now
    /// (`crate::descriptor::host::buffer_copy`): what the card held there
    /// as the dispatch ran, whenever title memory gets it back. Whether the
    /// view's slot shows that copy is told with it: a slot made on a copy
    /// since replaced (a buffer registered again at its place,
    /// `crate::shadow::register`) still shows the old one, which this copy
    /// does not read.
    #[cfg(feature = "diagnostics")]
    fn card_copy(&self, list: &HostList, want: (u64, u64)) -> Option<Box<dyn crate::host_rt_lookup::Card>> {
        let (handle, view) = self.table_buffer(want)?;
        let (copy, address, len) = crate::descriptor::host::buffer_copy(&view)?;
        let mut card = crate::capture::card_copy(list, &copy, address, len)?;
        let ours = windows::core::Interface::as_raw(&copy.buffer) as usize;
        card.on_slot_copy = self
            .heap_of(handle)
            .and_then(|heap| heap.host().and_then(|h| h.shown(self.bound_index(heap, handle)?)))
            .map(|shown| shown == ours);
        Some(Box::new(card))
    }

    /// The host slot the last bind reads title descriptor `handle` through:
    /// a dynamic one of a table made afresh for it (or earlier in the list
    /// and bound again), else the title slot's own (diagnostics).
    #[cfg(feature = "diagnostics")]
    fn bound_index(&self, heap: &crate::descriptor::Heap, handle: u64) -> Option<u32> {
        let fresh = self.bound_fresh.iter().find_map(|&(table, first, n)| {
            let k = handle.checked_sub(table)? / 32;
            (k < u64::from(n)).then(|| first + k as u32)
        });
        fresh.or_else(|| heap.index(handle))
    }

    /// The buffer views a dispatch's program reads through its tables:
    /// where each sits, whether it is unordered access, what it names and
    /// its element's bytes (diagnostics: `crate::host_rt_light`).
    #[cfg(feature = "diagnostics")]
    fn light_buffers(&self) -> Vec<crate::host_rt_light::Seen> {
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return Vec::new();
        };
        let mut out = Vec::new();
        for stage in &p.stages {
            let t = stage.translated();
            for u in &t.used {
                let uav = match u.kind {
                    ResourceType::Srv => false,
                    ResourceType::Uav => true,
                    _ => continue,
                };
                if !matches!(u.root, RootType::Table) {
                    continue;
                }
                let Some(v) = self.table_view(true, u.slot, u.table_offset_dwords) else { continue };
                let Some(range) = crate::descriptor::host::buffer_range(&v) else { continue };
                let element = crate::descriptor::host::buffer_element(&v).unwrap_or(0);
                out.push(crate::host_rt_light::Seen { slot: u.slot, dword: u.table_offset_dwords, uav, range, element });
            }
        }
        out
    }

    /// The views a dispatch's program reads through its tables and root
    /// views: whether each is unordered access, and what it names
    /// (diagnostics: `crate::host_rt_light`).
    #[cfg(feature = "diagnostics")]
    fn light_views(&self) -> Vec<(bool, crate::host_rt_light::Key)> {
        use crate::host_rt_light::Key;
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return Vec::new();
        };
        let key = |v: &View| match crate::descriptor::host::buffer_range(v) {
            Some((at, len)) if len > 0 => Some(Key::Range(at, len)),
            Some(_) => None,
            None => match v {
                View::Shader(r, _) | View::Unordered(r, ..) if *r != 0 => Some(Key::Resource(*r)),
                View::Placed(_, _, d) => Some(Key::Placed(u64::from(d[10]) | u64::from(d[11]) << 32)),
                _ => None,
            },
        };
        let mut out = Vec::new();
        for stage in &p.stages {
            let t = stage.translated();
            for u in &t.used {
                let uav = match u.kind {
                    ResourceType::Srv => false,
                    ResourceType::Uav => true,
                    _ => continue,
                };
                let named = match (u.root, self.roots_ref(true).get(usize::from(u.slot))) {
                    (RootType::Table, Some(Root::Table(table))) => {
                        crate::descriptor::view(table + u64::from(u.table_offset_dwords) * 4).as_ref().and_then(key)
                    }
                    // A root view: from its address (its length is not known).
                    (RootType::Descriptor, Some(Root::View(at))) if *at != 0 => Some(Key::Range(*at, 1)),
                    _ => None,
                };
                if let Some(k) = named {
                    out.push((uav, k));
                }
            }
        }
        out
    }

    /// What a draw's shaders read, one line per used resource (diagnostics
    /// builds).
    #[cfg(feature = "diagnostics")]
    fn reads(&self, compute: bool) -> Vec<String> {
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return vec!["no host pipeline".into()];
        };
        let mut out = Vec::new();
        for stage in &p.stages {
            let t = stage.translated();
            for u in &t.used {
                let what = match (u.root, self.roots_ref(compute).get(usize::from(u.slot))) {
                    (RootType::Table, Some(Root::Table(table))) => {
                        let handle = table + u64::from(u.table_offset_dwords) * 4;
                        describe(crate::descriptor::view(handle).as_ref())
                    }
                    (root, _) => format!("{root:?}"),
                };
                out.push(format!(
                    "{} {:?} s{}+{}: {what}",
                    stage.shader.hash, u.kind, u.slot, u.table_offset_dwords
                ));
            }
        }
        out
    }

    pub(crate) fn draw(
        &mut self,
        list: &HostList,
        vertices: u32,
        instances: u32,
        first: u32,
        first_instance: u32,
    ) {
        self.draw_ends_window();
        #[cfg(feature = "diagnostics")]
        self.trace("draw", vertices, first);
        let ready = self.prepare(list, false);
        // A pipeline with the rectangle geometry stage draws the title's
        // vertices as they are; any other gets its rectangles expanded.
        let rects = self.topology == RECTANGLES && !self.completes_rects();
        let ran = ready && (!rects || self.rectangles(list, vertices, first));
        if ran {
            // Rectangles were expanded into their own vertex buffers.
            let (count, from) = if rects {
                (vertices / 3 * 6, 0)
            } else {
                (vertices, first)
            };
            #[cfg(feature = "diagnostics")]
            {
                self.shader_drawn(false);
                list.note_op(|| self.op_text(format!("draw {count}x{instances}"), false));
                self.dump_sources(false);
                self.dump_ped_albedo(list, &format!("draw {count}x{instances}"));
            }
            #[cfg(feature = "diagnostics")]
            let probe = self.probe_before(list);
            // SAFETY: an open list with everything set.
            unsafe {
                list.list
                    .DrawInstanced(count, instances, from, first_instance)
            };
            #[cfg(feature = "diagnostics")]
            {
                crate::draw_probe::after(list, probe, &self.probe_slots, || self.probe_text(&format!("draw {count}x{instances}")));
                self.snapshot_after(list, &format!("draw {count}x{instances}"));
                self.buffers_after(list, false, &format!("draw {count}x{instances}"), Vec::new());
            }
            DRAWN.fetch_add(1, Ordering::Relaxed);
        }
        if !ran {
            DROPPED.fetch_add(1, Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            dropped(self.pipeline);
        }
    }

    /// Whether the bound pipeline completes rectangles itself, in the
    /// geometry stage rectangle pipelines get (`HostPipeline::rects`).
    fn completes_rects(&self) -> bool {
        crate::pipeline::host_pipeline(self.pipeline as This).is_some_and(|p| p.rects)
    }

    /// Binds vertex buffers holding the rectangles of vertices `first..first
    /// + count` as triangles, made when the list is submitted.
    fn rectangles(&self, list: &HostList, count: u32, first: u32) -> bool {
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return false;
        };
        let rects = u64::from(count / 3);
        for slot in 0..32 {
            let elements: Vec<(u32, u32)> = p
                .inputs
                .iter()
                .filter(|e| e.slot == slot && !e.per_instance)
                .map(|e| (e.offset, e.format))
                .collect();
            if elements.is_empty() {
                continue;
            }
            let v = self.vertex[slot as usize];
            let stride = u64::from(v.stride);
            let from = v.address + u64::from(first) * stride;
            if v.address == 0
                || stride == 0
                || u64::from(first + count) * stride > u64::from(v.size)
                || crate::shadow::find(from, rects * 3 * stride).is_none()
            {
                once!(slot, "rectangle vertices outside their buffer");
                return false;
            }
            let Some((gpu, to)) = list.scratch(rects * 6 * stride) else {
                return false;
            };
            let (from, to, stride) = (from as usize, to as usize, stride as usize);
            let n = rects as usize;
            list.defer_host(move || {
                // The vertices are read in place, at submission: no change
                // of mapping under the read (see
                // `crate::watch::title_memory_reading`).
                let _mapped = crate::watch::title_memory_reading();
                #[cfg(feature = "diagnostics")]
                crate::replay::read(from as u64, n * 3 * stride);
                // SAFETY: the vertices lie in a title buffer (checked when
                // recorded) and the scratch memory is the list's.
                let (src, dst) = unsafe {
                    (
                        std::slice::from_raw_parts(from as *const u8, n * 3 * stride),
                        std::slice::from_raw_parts_mut(to as *mut u8, n * 6 * stride),
                    )
                };
                crate::primitive::expand_rects(src, dst, stride, &elements);
            });
            let view = D3D12_VERTEX_BUFFER_VIEW {
                BufferLocation: gpu,
                SizeInBytes: (rects * 6 * stride as u64) as u32,
                StrideInBytes: v.stride,
            };
            // SAFETY: an open list; the view names live scratch memory.
            unsafe { list.list.IASetVertexBuffers(slot, Some(&[view])) };
        }
        true
    }

    pub(crate) fn draw_indexed(
        &mut self,
        list: &HostList,
        indices: u32,
        instances: u32,
        first: u32,
        base: i32,
        first_instance: u32,
    ) {
        self.draw_ends_window();
        #[cfg(feature = "diagnostics")]
        self.trace("indexed", indices, first);
        // Indexed rectangles are drawn by the rectangle geometry stage
        // alone (nothing expands them on the CPU).
        let lost = self.topology == RECTANGLES && !self.completes_rects();
        if lost {
            once!("indexed rectangles not drawn");
        }
        let ran = !lost && self.prepare(list, true);
        if ran {
            #[cfg(feature = "diagnostics")]
            {
                self.shader_drawn(false);
                list.note_op(|| self.op_text(format!("indexed {indices}x{instances}"), false));
                self.dump_sources(false);
                self.dump_ped_albedo(list, &format!("indexed {indices}x{instances}"));
            }
            #[cfg(feature = "diagnostics")]
            let probe = self.probe_before(list);
            // SAFETY: an open list with everything set.
            unsafe {
                list.list
                    .DrawIndexedInstanced(indices, instances, first, base, first_instance)
            };
            #[cfg(feature = "diagnostics")]
            {
                crate::draw_probe::after(list, probe, &self.probe_slots, || self.probe_text(&format!("indexed {indices}x{instances}")));
                self.snapshot_after(list, &format!("indexed {indices}x{instances}"));
                self.buffers_after(list, false, &format!("indexed {indices}x{instances}"), Vec::new());
            }
            DRAWN.fetch_add(1, Ordering::Relaxed);
        }
        if !ran {
            DROPPED.fetch_add(1, Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            dropped(self.pipeline);
        }
    }
}

impl State {
    /// The segment of records read since the last writer ends: its count
    /// is learned (`crate::indirect::segment_cuts`).
    fn end_segment(&mut self) {
        if let Some((first, reads)) = self.segment.take() {
            crate::indirect::segment_ended(first, reads);
        }
    }

    /// Whether the title list should be cut into a new host list before
    /// the indirect execution of `kind` (PC numbering) that reads one
    /// record `stride` bytes long at title address `arguments` (`count`:
    /// the title's count, if any): it is the first record read since a
    /// command of the host list that may write buffers, and the segment
    /// that began there last time read [`crate::indirect::SEGMENT_MOST`]
    /// records or more (`crate::indirect::segment_cuts`). If so the
    /// segment begins here: the new host list has no writer to begin it.
    pub(crate) fn wants_cut(&mut self, list: &HostList, (kind, stride, max): (u32, u32, u32), arguments: u64, count: Option<u64>) -> bool {
        const DISPATCH: u32 = 2;
        let cut = crate::indirect::segment_cuts()
            && crate::queue::cuts()
            && self.segment.is_none()
            && kind != DISPATCH
            && max == 1
            && count.is_none()
            && u64::from(stride) <= crate::indirect::AHEAD_SLOT
            && list.buffers_written()
            && crate::indirect::segment_reads(arguments) >= crate::indirect::SEGMENT_MOST;
        if cut {
            self.segment = Some((arguments, 0));
        }
        cut
    }

    /// Indirect execution of a one-argument signature of `kind` (PC
    /// numbering: 0 draw, 1 indexed draw, 2 dispatch, 10 mesh dispatch) with
    /// records `stride` bytes apart at title address `arguments`, and the
    /// record count at `count` if the title gives one: the GPU reads them
    /// from the buffer's host copy, where earlier dispatches may have
    /// written them. False if it cannot run on the host.
    pub(crate) fn execute_indirect(
        &mut self,
        list: &HostList,
        (kind, stride, max): (u32, u32, u32),
        arguments: u64,
        count: Option<u64>,
    ) -> bool {
        // Skip before the argument clamp can mutate the indirect buffer.
        #[cfg(feature = "diagnostics")]
        if crate::pipeline::is_skipped(self.pipeline as This) {
            crate::pipeline::note_drop(self.pipeline as This);
            return false;
        }
        if crate::pipeline::is_builder(self.pipeline as This) && !crate::pipeline::builder_runs() {
            return false;
        }
        if crate::pipeline::probe_rays_left_out(self.pipeline as This) {
            #[cfg(feature = "diagnostics")]
            crate::pipeline::note_why("the screen probes' rays, left out without rays".to_owned());
            return false;
        }
        // A pass that only serves ray tracing, with no builder
        // (`VICTORY_RT_LEAVE_OUT`): left out before its record is clamped.
        // Done, not dropped: the frame line counts it on its own.
        if let Some(group) = crate::pipeline::rt_left_out(self.pipeline as This) {
            crate::pipeline::note_rt_left_out(group);
            #[cfg(feature = "diagnostics")]
            if kind == 2 && max == 1 && count.is_none() {
                self.light_noted(list, false, Some(arguments));
            }
            return true;
        }
        const DRAW: u32 = 0;
        const INDEXED: u32 = 1;
        const DISPATCH: u32 = 2;
        const MESH: u32 = 10;
        #[cfg(feature = "diagnostics")]
        let why = |what: &str| crate::pipeline::note_why(format!("indirect kind {kind}: {what}"));
        #[cfg(not(feature = "diagnostics"))]
        let why = |_: &str| {};
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            #[cfg(feature = "diagnostics")]
            crate::pipeline::note_drop(self.pipeline as This);
            return false;
        };
        // Indirect rectangles (the title's tiled lighting, 256
        // indirect draws a frame, makes their corners from the vertex
        // number) are completed by the pipeline's geometry stage: the
        // arguments stay the title's, three vertices a rectangle. They
        // cannot be expanded on the CPU, which does not know their count.
        // shortcut: in a pipeline without that stage, a rectangle with no
        // per-vertex inputs is drawn as its first triangle (three vertices,
        // half of it), and one with vertex buffers is not drawn.
        let made_rects = !p.rects
            && kind == DRAW
            && self.topology == RECTANGLES
            && !p.inputs.iter().any(|e| !e.per_instance);
        if made_rects {
            once!("indirect rectangles without vertex inputs drawn as their first triangle");
        }
        let matches_kind = match kind {
            DRAW | INDEXED => {
                (self.topology != RECTANGLES || made_rects || p.rects) && !p.compute && !p.mesh
            }
            MESH => !p.compute && p.mesh,
            DISPATCH => p.compute,
            _ => false,
        };
        if !matches_kind {
            why(&format!(
                "pipeline mismatch (compute {}, mesh {}, topology {})",
                p.compute, p.mesh, self.topology
            ));
            return false;
        }
        let len = u64::from(stride) * u64::from(max.max(1));
        let Some(args) = crate::shadow::find_any(arguments, len) else {
            why("arguments outside title buffers");
            return false;
        };
        let counter = match count {
            Some(at) => match crate::shadow::find_any(at, 4) {
                Some(s) => Some((s, at)),
                None => {
                    why("count outside title buffers");
                    return false;
                }
            },
            None => None,
        };
        let Some(signature) = matches!(kind, DRAW | INDEXED | DISPATCH | MESH)
            .then(|| host_signature(kind, stride))
            .flatten()
        else {
            why("no host signature");
            return false;
        };
        if kind == MESH && (mesh_test() == 1 || !mesh_kept(self.pipeline)) {
            why("mesh draws are switched off (VICTORY_MESH_TEST=skip)");
            return false;
        }
        // A window of records clamped in one pass (`windows`): for single
        // records without a count buffer, drawn by shaders that store to no
        // buffer. Anything else ends the window: it uses the scratch buffer
        // or may write the arguments.
        const WINDOW_USE: usize = usize::MAX - 0x77;
        let offset = args.offset(arguments);
        // A single record that nothing recorded before it in the list may
        // have written: clamped in the list's prelude, and read from its
        // slot there (`crate::indirect::clamp_ahead`).
        let shaped = max == 1 && count.is_none() && crate::indirect::ahead_layout(kind, stride, offset);
        // The segment since the last writer: begun at its first record
        // (after a writer of this host list, or of the part before a cut),
        // counted on.
        if shaped && kind != DISPATCH {
            match &mut self.segment {
                Some((_, reads)) => *reads += 1,
                None if list.buffers_written() => self.segment = Some((arguments, 1)),
                None => {}
            }
        }
        let ahead = if crate::indirect::clamp_ahead() && shaped && !list.buffers_written() {
            args.refresh(list, arguments, len);
            list.clamp_ahead(&args.buffer, offset, kind, stride)
        } else {
            None
        };
        let from_ahead = ahead.is_some();
        let windowed = windows()
            && kind != DISPATCH
            && max == 1
            && count.is_none()
            && !p.stages.iter().any(|stage| stage.translated().stores);
        // Another host list (a new one after a cut, or this one after its
        // reset) has another scratch buffer, or this one's with old bytes.
        if !windowed || list.first_use(WINDOW_USE) {
            self.window = None;
        }
        let same = |w: &Window| w.copy == args.id() && w.kind == kind && w.stride == stride;
        let hit = self
            .window
            .as_ref()
            .filter(|w| same(w))
            .and_then(|w| Some((w.scratch.clone(), in_window((w.base, w.step, w.records), offset)?)));
        let read = |at: usize| crate::indirect::READS[at].fetch_add(1, Ordering::Relaxed);
        if from_ahead {
            read(0);
        } else if hit.is_some() {
            read(1);
        } else if !shaped {
            read(3);
        } else if list.buffers_written() {
            read(2);
        } else {
            read(4);
        }
        let (bounded, at) = match ahead.or(hit) {
            Some(hit) => hit,
            None => {
                let last = self
                    .window
                    .as_ref()
                    .filter(|w| windowed && same(w))
                    .map(|w| (w.base, w.step, w.records));
                let ((step, records), jumped) =
                    next_window(last, offset, (stride, max), args.left(arguments), window_jumps());
                #[cfg(feature = "diagnostics")]
                if jumped {
                    crate::copystat::add(crate::copystat::C::WindowJumps, 1);
                }
                #[cfg(not(feature = "diagnostics"))]
                let _ = jumped;
                args.refresh(list, arguments, len.max(u64::from(step) * u64::from(records)));
                if let Some((s, at)) = &counter {
                    s.refresh(list, *at, 4);
                }
                // Bounded first: the clamp binds a compute pipeline of its
                // own and copies clamped active records into a scratch
                // buffer at offset 0.
                let count_arg = counter.as_ref().map(|(s, at)| (&s.buffer, s.offset(*at)));
                // The clamp's time on the card, apart from the commands
                // around it (timing runs only): its first two words are
                // what the report sums it under.
                #[cfg(feature = "diagnostics")]
                list.note_timed(|| {
                    let how = if windowed && records > 1 {
                        "ahead"
                    } else if count_arg.is_some() {
                        "counted"
                    } else {
                        "one"
                    };
                    format!("clamp {how} kind {kind} step {step} records {records} at {arguments:#x}")
                });
                // More than the record asked for: a window clamped ahead,
                // whose unfilled slots must not spend the list's budget.
                let bounded = if windowed && records > 1 {
                    crate::indirect::bound_ahead(list, (&args.buffer, offset), (kind, step, records))
                } else {
                    crate::indirect::bound(list, (&args.buffer, offset), count_arg, (kind, step, records))
                };
                let Some(bounded) = bounded else {
                    self.window = None;
                    why("not bounded (no clamp, or arguments not 4-byte aligned)");
                    return false;
                };
                self.host_pipeline = 0;
                self.host_roots[1] = 0;
                self.window = windowed.then(|| Window {
                    copy: args.id(),
                    kind,
                    stride,
                    step,
                    base: offset,
                    records,
                    scratch: bounded.clone(),
                });
                (bounded, 0)
            }
        };
        let ran = match kind {
            DRAW | INDEXED => self.prepare(list, kind == INDEXED),
            MESH => self.prepare_for(list, false, true),
            DISPATCH => self.bind(list, p, true) && (!self.planes_due(list) || self.bind(list, p, true)),
            _ => false,
        };
        if !ran {
            // (A slot clamped ahead is not the list's scratch buffer.)
            if !from_ahead {
                crate::indirect::done(list, &bounded);
            }
            why("prepare failed");
            return false;
        }
        #[cfg(feature = "diagnostics")]
        {
            // As a direct draw or dispatch does: the capture trigger and the
            // loop census before the op's line, its sources after it
            // (`indirect_dumps`). The deferred lighting draws only by
            // ExecuteIndirect: without this VICTORY_DUMP_SOURCES on it
            // dumped nothing (run lt110, 2026-12-02).
            let compute = indirect_dumps(kind).compute;
            self.shader_drawn(compute);
            list.note_op(|| self.op_text(format!("indirect kind {kind} max {max} at {arguments:#x}"), compute));
            // (Root constants a signature sets per record are not seen
            // here: the ones bound before are read, by this line and by
            // the sources' words.)
            self.dump_sources(compute);
            if kind != DISPATCH {
                self.dump_ped_albedo(list, &format!("indirect kind {kind} max {max}"));
            }
        }
        if kind == MESH {
            self.mesh_scissor(list, true);
        }
        #[cfg(feature = "diagnostics")]
        if kind == DISPATCH {
            self.light_before(list);
        }
        crate::launches::note(list, crate::launches::Kind::Indirect(kind, max), self.pipeline, [0; 3]);
        #[cfg(feature = "diagnostics")]
        let probe = if kind != DISPATCH { self.probe_before(list) } else { None };
        #[cfg(feature = "diagnostics")]
        let compute_probe = if kind == DISPATCH { self.probe_compute(list, p) } else { None };
        // SAFETY: an open list with everything set; the scratch buffer and
        // host copies are kept alive by the list, and the signature is cached.
        unsafe {
            list.list.ExecuteIndirect(
                &signature,
                max,
                &bounded,
                at,
                counter.as_ref().map(|(s, _)| &s.buffer),
                counter.as_ref().map_or(0, |(s, at)| s.offset(*at)),
            )
        };
        #[cfg(feature = "diagnostics")]
        crate::draw_probe::after(list, probe, &self.probe_slots, || {
            self.probe_text(&format!("indirect kind {kind} max {max} at {arguments:#x}"))
        });
        #[cfg(feature = "diagnostics")]
        if let Some(probe) = compute_probe {
            let _ = crate::draw_probe::compute_after(list, probe, || {
                format!("indirect dispatch max {max} at {arguments:#x} {}", p.name)
            });
        }
        if kind == MESH {
            self.mesh_scissor(list, false);
        }
        #[cfg(feature = "diagnostics")]
        {
            let how = format!("indirect kind {kind} max {max} at {arguments:#x}");
            if indirect_dumps(kind).targets {
                self.snapshot_after(list, &how);
                self.note_fed(arguments, u64::from(stride) * u64::from(max.max(1)));
            }
            // The op's records: in the title's buffer (its host copy, which
            // the clamp read), and as the clamp left them in its scratch
            // buffer, which the execution read (a record a rule or the
            // list's spent budget emptied is non-zero in the first and 0 in
            // the second). Both are written on the card. Made only for a
            // captured frame's snapshots.
            let records = if crate::capture::after_buffers_now() {
                let len = u64::from(stride) * u64::from(max.max(1));
                let record = |label: &str, copy, scratch| crate::capture::Binding {
                    label: label.to_owned(),
                    address: arguments,
                    len,
                    copy,
                    filled: false,
                    scratch,
                    card_only: true,
                    picked: None,
                };
                vec![record("args", Some(args.clone()), None), record("clamped", None, Some((bounded.clone(), at)))]
            } else {
                Vec::new()
            };
            self.buffers_after(list, kind == DISPATCH, &how, records);
        }
        if !from_ahead {
            crate::indirect::done(list, &bounded);
        }
        if kind == DISPATCH {
            DISPATCHED.fetch_add(1, Ordering::Relaxed);
            crate::cube_arrays::drawn(p, true);
            crate::glass_ssr::dispatched(p);
            #[cfg(feature = "diagnostics")]
            self.light_noted(list, true, (max == 1 && count.is_none()).then_some(arguments));
            if self.cache_rooms(list, p) {
                // As after a direct dispatch.
                self.host_roots[1] = 0;
                self.host_pipeline = 0;
            }
            if self.ambient(list, p) {
                // As after a direct dispatch.
                self.host_heaps = [0; 2];
                self.host_roots = [0; 2];
            }
            if self.air_cap(list, p) {
                // As after a direct dispatch.
                self.host_heaps = [0; 2];
                self.host_roots = [0; 2];
            }
        } else {
            DRAWN.fetch_add(1, Ordering::Relaxed);
        }
        true
    }
}

/// The host command signature for one argument of `kind` with records
/// `stride` bytes apart (no root arguments, so no root signature), made
/// once.
fn host_signature(kind: u32, stride: u32) -> Option<ID3D12CommandSignature> {
    static MADE: std::sync::Mutex<Vec<((u32, u32), ID3D12CommandSignature)>> =
        std::sync::Mutex::new(Vec::new());
    let mut made = MADE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((_, s)) = made.iter().find(|(k, _)| *k == (kind, stride)) {
        return Some(s.clone());
    }
    let argument = D3D12_INDIRECT_ARGUMENT_DESC {
        Type: D3D12_INDIRECT_ARGUMENT_TYPE(kind as i32),
        ..Default::default()
    };
    let desc = D3D12_COMMAND_SIGNATURE_DESC {
        ByteStride: stride,
        NumArgumentDescs: 1,
        pArgumentDescs: &argument,
        NodeMask: 0,
    };
    let mut signature: Option<ID3D12CommandSignature> = None;
    // SAFETY: a description of one argument; no root arguments.
    let result = unsafe {
        crate::host::host()?.device.CreateCommandSignature(
            &desc,
            None::<&ID3D12RootSignature>,
            &mut signature,
        )
    };
    if let Err(e) = result {
        once!(error = %e, kind, stride, "host command signature refused");
        return None;
    }
    let signature = signature?;
    made.push(((kind, stride), signature.clone()));
    Some(signature)
}

/// `VICTORY_DUMP_AFTER_BUFFERS`: the host copy, title address and bytes
/// of a buffer view (a constant view: its copy if one holds it); `None`
/// for a texture or a null view. With `make` false the copy is only one
/// made already (`crate::shadow::made`): for views the op may not read
/// (picked from the heap by a root constant word that may be a count),
/// whose copy, if made here, would be a new buffer on the card.
#[cfg(feature = "diagnostics")]
fn buffer_of(view: &View, make: bool) -> Option<(Option<std::sync::Arc<crate::shadow::Shadow>>, u64, u64)> {
    match view {
        View::Constant(0, _) => None,
        &View::Constant(address, size) => {
            let len = u64::from(size);
            let copy = if make { crate::shadow::find(address, len) } else { crate::shadow::made(address, len) };
            Some((copy, address, len))
        }
        other => crate::descriptor::host::buffer_range(other).map(|(address, len)| {
            let copy = if make {
                crate::descriptor::host::buffer_copy(other)
            } else {
                crate::descriptor::host::made_buffer_copy(other)
            };
            (copy.map(|c| c.0), address, len)
        }),
    }
}

/// Root constant words an op's programs may pick views of the heap by
/// (SM 6.6 dynamic resources: `ResourceDescriptorHeap[index]` with the
/// index a root constant), each with its label (`rc<slot>.<word>`,
/// `crate::capture::PICKED`): every nonzero word, each value once, the
/// first 16 words of a parameter and 16 in all. Which word a program
/// uses as an index is not known here; a word that names no buffer view
/// of the heap is dropped by the caller.
/// shortcut: index 0 is left out (most root constants are 0); so is an
/// index the program computes from a word (masked, shifted or added to).
#[cfg(feature = "diagnostics")]
fn picked_words(roots: &[Root]) -> Vec<(String, u32)> {
    let mut out: Vec<(String, u32)> = Vec::new();
    for (slot, root) in roots.iter().enumerate() {
        let Root::Constants(words) = root else {
            continue;
        };
        for (k, &word) in words.iter().take(16).enumerate() {
            if out.len() >= 16 {
                return out;
            }
            if word != 0 && !out.iter().any(|&(_, w)| w == word) {
                out.push((format!("{}{slot}.{k}", crate::capture::PICKED), word));
            }
        }
    }
    out
}

/// Gets what a shader reads or writes through a view ready: buffer data
/// copied, textures moved to the state they need.
fn view_kind(view: &View) -> Option<ResourceType> {
    match view {
        View::Shader(..) | View::Placed(false, ..) => Some(ResourceType::Srv),
        View::Unordered(..) | View::Placed(true, ..) => Some(ResourceType::Uav),
        _ => None,
    }
}

/// The host state a depth view needs of its texture: the read state if the
/// view writes no plane the format has (the title's read-only flags), else
/// the write state.
/// shortcut: whole textures have one state, so a view that writes one of
/// two planes counts as writing.
fn depth_state(texture: &ID3D12Resource, desc: Option<&D3D12_DEPTH_STENCIL_VIEW_DESC>) -> u32 {
    // D16_UNORM and D32_FLOAT: depth formats without a stencil plane.
    const ONE_PLANE: [i32; 2] = [55, 40];
    let Some(desc) = desc else {
        return DEPTH_WRITE;
    };
    let format = if desc.Format.0 == 0 {
        // SAFETY: a live texture; a view without a format has its own.
        unsafe { texture.GetDesc() }.Format.0
    } else {
        desc.Format.0
    };
    let mut needed = D3D12_DSV_FLAG_READ_ONLY_DEPTH.0;
    if !ONE_PLANE.contains(&format) {
        needed |= D3D12_DSV_FLAG_READ_ONLY_STENCIL.0;
    }
    if desc.Flags.0 & needed == needed {
        DEPTH_READ
    } else {
        DEPTH_WRITE
    }
}

/// A host copy of title memory, and the range (address, bytes) a view
/// reads there.
type ViewCopy = (std::sync::Arc<crate::shadow::Shadow>, u64, u64);

/// The host copy bound buffer view `view` of slot `index` of `host` is
/// brought up to date on (`crate::descriptor::host::buffer_copy`), for a
/// slot made before the bind (`path`, `crate::bound_slots`), and whether
/// the slot showed another copy. Counted in diagnostics builds; with
/// `VICTORY_SLOT_FOLLOW=1` a title slot (`handle` its title descriptor)
/// that shows another copy is made again on it, from the record the title
/// has there now if the slot was made from it (a reused table's dynamic
/// slot, `handle` none, is left to the caller).
fn bound_copy(
    host: &crate::descriptor::host::HostHeap,
    index: u32,
    handle: Option<u64>,
    view: &View,
    path: usize,
    kind: ResourceType,
) -> (Option<ViewCopy>, bool) {
    use crate::bound_slots as census;
    let Some(copy) = crate::descriptor::host::buffer_copy(view) else {
        return (None, false);
    };
    let follow = census::follow();
    if !cfg!(feature = "diagnostics") && !follow {
        return (Some(copy), false);
    }
    match host.shows(index, &copy.0.buffer) {
        Some(true) => census::same(path),
        None => census::nothing(path),
        Some(false) => {
            let by_range = crate::descriptor::host::copy_by_range(view);
            let extent = crate::descriptor::host::buffer_extent(view);
            let why = census::cause(copy.0.span(), extent, by_range);
            census::elsewhere(path, kind == ResourceType::Uav, why, extent);
            if follow
                && !by_range
                && let Some(handle) = handle
            {
                census::remade(host.remake_buffer(index, handle, &copy.0.buffer));
            }
            return (Some(copy), true);
        }
    }
    (Some(copy), false)
}

/// [`readable`] for a view read through title slot `index` (title
/// descriptor `handle`), made before the bind (`crate::bound_slots`): a
/// buffer view's copy checked against the slot ([`bound_copy`]).
fn readable_bound(
    list: &HostList,
    host: &crate::descriptor::host::HostHeap,
    index: u32,
    handle: u64,
    kind: ResourceType,
    view: &View,
    path: usize,
) {
    if crate::descriptor::host::buffer_range(view).is_none() {
        readable(list, kind, view);
        return;
    }
    let (copy, _) = bound_copy(host, index, Some(handle), view, path, kind);
    readable_on(list, kind, view, copy);
}

fn readable(list: &HostList, kind: ResourceType, view: &View) {
    let placed = crate::descriptor::host::placed_texture(view);
    let view = placed.as_ref().unwrap_or(view);
    readable_on(list, kind, view, crate::descriptor::host::buffer_copy(view));
}

/// [`readable`] of a view (a placed texture's as the texture's), `copy`
/// the host copy it is on if a buffer view's.
fn readable_on(list: &HostList, kind: ResourceType, view: &View, copy: Option<ViewCopy>) {
    const UNORDERED_ACCESS: u32 = 0x8;
    // Buffer views read title memory: their range is copied at submission;
    // what shaders write through unordered access goes back to it after.
    if let Some((shadow, address, len)) = copy {
        shadow.refresh(list, address, len);
        if kind == ResourceType::Uav {
            // A shader that cannot store to buffers leaves the range as
            // the title has it: nothing to find afterwards.
            if STORES.get() || !write_skip() {
                shadow.gpu_writes(list, address, len);
            } else {
                #[cfg(feature = "diagnostics")]
                {
                    crate::copystat::add(crate::copystat::C::GpuWritesLeftOut, 1);
                    crate::copystat::add(crate::copystat::C::GpuWritesLeftOutBytes, len);
                }
            }
        }
    }
    match (view, kind) {
        (View::Shader(resource, _), ResourceType::Srv) => {
            // A view the title placed, in another format, in the memory of
            // a texture the host writes: that texture's texels, copied on
            // the host (title memory does not have them). The source is
            // held while the copy is recorded (the list holds it after).
            let aliased = crate::resource::alias_of(*resource as This)
                .is_some_and(|source| crate::texture::alias(list, *resource as This, source.this()));
            if !aliased
                && let Some(t) = crate::resource::host_resource(*resource as This)
                && crate::texture::title_written(t)
            {
                crate::texture::upload(list, *resource as This, t);
            }
            // A depth texture shaders also write: what they wrote, first.
            list.twin_use(*resource as This, false, false);
            // The depth target the draw only tests is read in both ways at
            // once: both read states, which its preparation asks for too.
            let (tested, _) = TESTED_DEPTH.get();
            let state = if tested != 0 && tested == *resource {
                TESTED_DEPTH.set((tested, true));
                DEPTH_READ | SHADER_RESOURCE
            } else {
                SHADER_RESOURCE
            };
            crate::list::ensure_state(list, *resource as This, state);
            #[cfg(feature = "diagnostics")]
            if let Some(t) = crate::resource::host_resource(*resource as This) {
                // SAFETY: a live resource.
                let d = unsafe { t.GetDesc() };
                if d.Flags.0 & 7 == 0 {
                    tracing::debug!(
                        resource = format_args!("{resource:#x}"),
                        ?d,
                        "a shader reads a texture the title fills"
                    );
                }
            }
        }
        (View::Unordered(resource, _, _), ResourceType::Uav) => {
            #[cfg(feature = "diagnostics")]
            crate::capture::note_target(*resource as This);
            // Unordered access to a depth texture is its colour twin's.
            if !list.twin_use(*resource as This, true, true) {
                crate::list::ensure_state(list, *resource as This, UNORDERED_ACCESS);
            }
        }
        _ => {}
    }
}

/// The shaders whose draws get their slots listed
/// ([`State::slots_text`]): `VICTORY_LIST_SLOTS`, hash prefixes separated
/// by commas, of any stage. None by default. Also turns on the census of
/// the slots that name a frame's render targets ([`target_slots`]).
#[cfg(feature = "diagnostics")]
fn list_slots() -> &'static [String] {
    static LIST: std::sync::OnceLock<Vec<String>> = std::sync::OnceLock::new();
    LIST.get_or_init(|| {
        std::env::var("VICTORY_LIST_SLOTS")
            .unwrap_or_default()
            .split(',')
            .map(|s| s.trim().to_ascii_lowercase())
            .filter(|s| !s.is_empty())
            .collect()
    })
}

/// What draws listed in a captured frame bound, for the census of the
/// slots that name its render targets ([`target_slots`]), by frame.
#[cfg(feature = "diagnostics")]
#[derive(Default)]
struct Listed {
    /// View heaps.
    heaps: Vec<usize>,
    /// Render targets.
    targets: Vec<usize>,
    /// Texture copies: destination, source.
    copies: Vec<(usize, usize)>,
}

#[cfg(feature = "diagnostics")]
static LISTED: std::sync::Mutex<std::collections::BTreeMap<u64, Listed>> =
    std::sync::Mutex::new(std::collections::BTreeMap::new());

/// The census's lines a frame at most (each target's count of slots is
/// logged whole).
#[cfg(feature = "diagnostics")]
const CENSUS_LINES: usize = 400;

/// A title texture's memory: its address and bytes.
#[cfg(feature = "diagnostics")]
fn target_memory(this: This) -> Option<(u64, u64)> {
    let (at, desc) = crate::resource::texture_memory(this)?;
    // SAFETY: 56 bytes in the description's layout.
    let words = unsafe { std::ptr::from_ref(&desc).cast::<[u32; 14]>().read_unaligned() };
    Some((at as u64, crate::resource::placed_bytes(&words).unwrap_or(0)))
}

/// A texture noted in a captured frame ([`State::note_listed`]) and a
/// texture a copy there made from one (transitively): the copies whose
/// destination is not a target, with their source, in the order found.
#[cfg(any(test, feature = "diagnostics"))]
fn copied_targets(targets: &[usize], copies: &[(usize, usize)]) -> Vec<(usize, usize)> {
    let mut found: Vec<(usize, usize)> = Vec::new();
    loop {
        let known = |r: usize| targets.contains(&r) || found.iter().any(|&(d, _)| d == r);
        let Some(&next) = copies.iter().find(|&&(dst, src)| known(src) && !known(dst)) else {
            return found;
        };
        found.push(next);
    }
}

/// Which noted texture a slot names: the first of `spans` (texture,
/// address, bytes) that is its texture object, else the first whose memory
/// overlaps the slot texture's (`memory`: address, bytes); and how.
#[cfg(any(test, feature = "diagnostics"))]
fn census_match(
    spans: &[(usize, u64, u64)],
    object: Option<usize>,
    memory: Option<(u64, u64)>,
) -> Option<(usize, &'static str)> {
    if let Some(o) = object
        && let Some(i) = spans.iter().position(|s| s.0 == o)
    {
        return Some((i, "object"));
    }
    let (at, bytes) = memory.filter(|m| m.1 > 0)?;
    spans
        .iter()
        .position(|&(_, s, n)| n > 0 && at < s.saturating_add(n) && s < at.saturating_add(bytes))
        .map(|i| (i, "memory"))
}

/// `VICTORY_LIST_SLOTS` (any value): at the present of a captured frame,
/// every slot of the view heaps its listed draws bound whose texture is
/// one of the frame's render targets (or a texture copied from one there):
/// the same texture object, or a texture whose title memory overlaps the
/// target's (a placed view of another size or format). Log lines
/// `target slots:` (`CENSUS_LINES` at most, and per target the count of
/// slots), each with the title's view, the host slot (made from the view
/// the slot holds now, from another record, null, or past the host heap's
/// title slots) and what the host holds there. The heap as it is at the
/// present: a slot the title rewrites each frame may hold the next frame's
/// view already. Finds the slot a shader picks a target by, whatever words
/// hold the index (the `~slot` lines see only the words they scan).
#[cfg(feature = "diagnostics")]
pub(crate) fn target_slots(frame: u64) {
    if list_slots().is_empty() {
        return;
    }
    let listed = {
        let mut map = LISTED.lock().unwrap_or_else(|e| e.into_inner());
        let later = map.split_off(&(frame + 1));
        std::mem::replace(&mut *map, later).remove(&frame)
    };
    let Some(listed) = listed else {
        return;
    };
    let started = std::time::Instant::now();
    let describe = |t: usize| match crate::resource::host_made(t as This) {
        Some(r) => {
            // SAFETY: a live resource.
            let d = unsafe { r.GetDesc() };
            format!("{t:#x} {}x{} f{} levels={}", d.Width, d.Height, d.Format.0, d.MipLevels)
        }
        None => format!("{t:#x} (no host copy)"),
    };
    let mut spans: Vec<(usize, u64, u64)> = Vec::new();
    let mut names: Vec<String> = Vec::new();
    for &t in &listed.targets {
        let (at, bytes) = target_memory(t as This).unwrap_or((0, 0));
        spans.push((t, at, bytes));
        names.push(format!("target {}", describe(t)));
    }
    for (dst, src) in copied_targets(&listed.targets, &listed.copies) {
        let (at, bytes) = target_memory(dst as This).unwrap_or((0, 0));
        spans.push((dst, at, bytes));
        names.push(format!("texture {} copied from {src:#x}", describe(dst)));
    }
    let mut counts = vec![(0u32, 0u32); spans.len()];
    let mut lines = 0;
    for &h in &listed.heaps {
        let heap = crate::descriptor::heap(h as This);
        let host = heap.host();
        for index in 0..heap.count() {
            let Some(handle) = heap.handle(index) else { break };
            let Some(view) = crate::descriptor::view_quiet(handle) else { continue };
            let (object, memory) = match &view {
                View::Shader(r, _) | View::Unordered(r, _, _) => (Some(*r), target_memory(*r as This)),
                View::Placed(_, r, d) if r[0] != 1 => {
                    let address = u64::from(d[10]) | u64::from(d[11]) << 32;
                    (None, Some((address, crate::resource::placed_bytes(r).unwrap_or(0))))
                }
                _ => continue,
            };
            let Some((i, how)) = census_match(&spans, object, memory) else { continue };
            if how == "object" {
                counts[i].0 += 1;
            } else {
                counts[i].1 += 1;
            }
            if lines >= CENSUS_LINES {
                continue;
            }
            lines += 1;
            let made = match host {
                None => "no host heap".to_owned(),
                Some(hh) => match hh.past_title_text(index) {
                    Some(past) => past,
                    None => {
                        let (key, _) = hh.trace_slot(index);
                        let (record, _) = crate::descriptor::trace_record(handle, 0);
                        let state = match key {
                            0 => "null",
                            k if k == record => "made from this view",
                            _ => "made from another record",
                        };
                        let shows: String = hh.describe_slot(index).unwrap_or_default().chars().take(160).collect();
                        format!("{state}: {shows}")
                    }
                },
            };
            tracing::info!(
                frame,
                heap = format_args!("{h:#x}"),
                "target slots: slot {index} names {} by {how}: title=[{}] host=[{made}]",
                names[i],
                view_state(Some(&view))
            );
        }
    }
    for (i, name) in names.iter().enumerate() {
        let (memory_at, bytes) = (spans[i].1, spans[i].2);
        tracing::info!(
            frame,
            by_object = counts[i].0,
            by_memory = counts[i].1,
            "target slots: {name} mem={memory_at:#x}+{bytes:#x}"
        );
    }
    tracing::info!(
        frame,
        heaps = listed.heaps.len(),
        targets = spans.len(),
        lines,
        ms = started.elapsed().as_millis(),
        "target slots: census done"
    );
}

/// `VICTORY_LIST_SLOTS`: a copy into texture `dst` from texture `src` in a
/// captured frame, for the census ([`target_slots`]).
#[cfg(feature = "diagnostics")]
pub(crate) fn note_listed_copy(dst: This, src: This) {
    let frame = crate::queue::presented() + 1;
    if list_slots().is_empty() || dst.is_null() || src.is_null() || !crate::capture::listed(frame) {
        return;
    }
    let mut map = LISTED.lock().unwrap_or_else(|e| e.into_inner());
    let copies = &mut map.entry(frame).or_default().copies;
    let copy = (dst as usize, src as usize);
    if !copies.contains(&copy) {
        copies.push(copy);
    }
}

/// A fingerprint of the 4 KiB of title memory at `at` (FNV-1a, 64 bits; of
/// 4 KiB of zeros it is always the same value, which `slots.py` knows), or
/// "unreadable".
#[cfg(feature = "diagnostics")]
fn print_4k(at: u64) -> String {
    let mut bytes = [0u8; 4096];
    if at == 0 || !crate::host::read_into(at as *const u8, &mut bytes) {
        return "unreadable".into();
    }
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    for b in bytes {
        hash = (hash ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3);
    }
    format!("{hash:016x}")
}

/// The `bytes` of title memory at `at`: how many are mapped, and the
/// fingerprints of the first and the last 4 KiB (a texture's smallest
/// levels lie first, its largest last).
#[cfg(feature = "diagnostics")]
fn memory_state(at: u64, bytes: u64) -> String {
    let mapped = crate::texture::mapped_bytes(at as *const u8, bytes as usize);
    let last = at + bytes.saturating_sub(4096);
    format!("memory={at:#x} mapped={mapped}/{bytes} first4k={} last4k={}", print_4k(at), print_4k(last))
}

/// Title texture `this` for the frame listing: its size, whether it has a
/// host copy (not made here), its staging buffer's state, whether the host
/// copied into it, and its memory ([`memory_state`]).
#[cfg(feature = "diagnostics")]
fn texture_state(this: This) -> String {
    let Some((at, desc)) = crate::resource::texture_memory(this) else {
        return "not a texture".into();
    };
    // SAFETY: 56 bytes in the description's layout.
    let words = unsafe { std::ptr::from_ref(&desc).cast::<[u32; 14]>().read_unaligned() };
    let bytes = crate::resource::placed_bytes(&words).unwrap_or(0);
    let staged = match crate::texture::staged_state(this) {
        Some((uploaded, dirty)) => format!("staged=yes uploaded={uploaded} dirty={dirty}"),
        None => "staged=no".into(),
    };
    format!(
        "{}x{} f{} levels={} host_copy={} {staged} host_written={} title_fills={} {}",
        u64::from(words[4]) | u64::from(words[5]) << 32,
        words[6],
        words[8],
        words[7] >> 16,
        crate::resource::host_made(this).is_some(),
        crate::texture::host_wrote(this as usize),
        crate::resource::title_fills(this),
        memory_state(at as u64, bytes)
    )
}

/// A view of the title's heap for the frame listing: a texture with its
/// state ([`texture_state`]; a placed one that has no resource yet with
/// its memory alone), anything else in a few words.
#[cfg(feature = "diagnostics")]
fn view_state(view: Option<&View>) -> String {
    match view {
        None => "no view".into(),
        Some(View::Placed(false, r, d)) if r[0] != 1 => {
            let address = u64::from(d[10]) | u64::from(d[11]) << 32;
            let state = match crate::resource::texture_at_made(address, r) {
                Some(this) => texture_state(this),
                None => format!(
                    "{}x{} f{} levels={} resource=none {}",
                    u64::from(r[4]) | u64::from(r[5]) << 32,
                    r[6],
                    r[8],
                    r[7] >> 16,
                    memory_state(address, crate::resource::placed_bytes(r).unwrap_or(0))
                ),
            };
            format!("placed texture view_format={} {state}", d[0])
        }
        Some(View::Shader(r, d)) if crate::resource::texture_memory(*r as This).is_some() => {
            format!(
                "texture object {r:#x} view_format={} {}",
                d.as_ref().map_or(0, |d| d[0]),
                texture_state(*r as This)
            )
        }
        Some(v) => format!("{v:?}").chars().take(80).collect(),
    }
}

/// For `VICTORY_DUMP_PED_ALBEDO`: the word at byte `offset` of what buffer
/// view `view` reads, from title memory, or why there is none.
#[cfg(feature = "diagnostics")]
fn ped_word(view: &View, offset: u64) -> Result<u32, String> {
    let Some((address, len)) = crate::descriptor::host::buffer_range(view) else {
        return Err("(no buffer view)".into());
    };
    if offset.saturating_add(4) > len {
        return Err(format!("(+{offset:#x} past the view's {len:#x} bytes)"));
    }
    let mut word = [0u8; 4];
    if !crate::host::read_into((address + offset) as *const u8, &mut word) {
        return Err(format!("(unreadable at {:#x})", address + offset));
    }
    Ok(u32::from_le_bytes(word))
}

/// The title texture a texture view reads, if it exists (a placed view's
/// resource is never made here).
#[cfg(feature = "diagnostics")]
fn source_texture(view: &View) -> Option<This> {
    match view {
        View::Placed(false, r, d) if r[0] != 1 => {
            crate::resource::texture_at_made(u64::from(d[10]) | u64::from(d[11]) << 32, r)
        }
        View::Shader(r, _) => Some(*r as This),
        _ => None,
    }
}

/// A view in a few words (diagnostics builds).
#[cfg(feature = "diagnostics")]
fn describe(view: Option<&View>) -> String {
    let texture = |r: This| {
        crate::resource::host_made(r).map(|t| {
            // SAFETY: a live resource.
            let d = unsafe { t.GetDesc() };
            format!("{}x{} f{} flags {:#x} of {r:?}", d.Width, d.Height, d.Format.0, d.Flags.0)
        })
    };
    match view {
        None => "no view".into(),
        Some(v @ View::Shader(r, _)) => texture(*r as This)
            .unwrap_or_else(|| format!("buffer {:?}", crate::descriptor::host::buffer_range(v))),
        Some(v @ View::Unordered(r, ..)) => match texture(*r as This) {
            Some(t) => format!("uav texture {t}"),
            None => format!(
                "uav resource {r:#x} buffer {:?}",
                crate::descriptor::host::buffer_range(v)
            ),
        },
        Some(View::Placed(u, r, d)) => format!(
            "placed uav={u} dim {} {}x{} f{} layout {:#x} at {:#x}",
            r[0],
            u64::from(r[4]) | u64::from(r[5]) << 32,
            r[6],
            r[8],
            r[11],
            u64::from(d[10]) | u64::from(d[11]) << 32
        ),
        // The first four values, as a colour rectangle's constants are.
        Some(View::Constant(address, size))
            if *size >= 16 && crate::texture::committed(*address as *const u8, 16) =>
        {
            // SAFETY: 16 committed bytes of title memory.
            let v = unsafe { (*address as *const [f32; 4]).read_unaligned() };
            format!("Constant({address:#x}, {size}) {v:?}")
        }
        Some(v) => format!("{v:?}").chars().take(60).collect(),
    }
}

/// The console's own primitive topologies.
const TRIANGLE_FAN: u32 = 6;
const RECTANGLES: u32 = 17;
const LINE_LOOP: u32 = 18;
const QUADS: u32 = 19;
const QUAD_STRIP: u32 = 20;

/// Fixed-function state, straight onto the host list.
pub(crate) fn viewports(list: &HostList, viewports: &[D3D12_VIEWPORT]) {
    // SAFETY: an open list.
    unsafe { list.list.RSSetViewports(viewports) };
}

pub(crate) fn scissors(list: &HostList, rects: &[RECT]) {
    // SAFETY: an open list.
    unsafe { list.list.RSSetScissorRects(rects) };
}

pub(crate) fn blend_factor(list: &HostList, factor: Option<&[f32; 4]>) {
    // SAFETY: an open list.
    unsafe { list.list.OMSetBlendFactor(factor) };
}

pub(crate) fn stencil_ref(list: &HostList, reference: u32) {
    #[cfg(feature = "diagnostics")]
    crate::capture::op(std::ptr::from_ref(list) as usize, || format!("STENCIL REF {reference:#x}"));
    // SAFETY: an open list.
    unsafe { list.list.OMSetStencilRef(reference) };
}

pub(crate) fn depth_bounds(list: &HostList, min: f32, max: f32) {
    #[cfg(feature = "diagnostics")]
    crate::capture::op(std::ptr::from_ref(list) as usize, || {
        format!("DEPTH BOUNDS {min}..{max}")
    });
    if crate::host::host().is_some_and(|h| h.depth_bounds())
        && let Ok(l1) = list.list.cast::<ID3D12GraphicsCommandList1>()
    {
        // SAFETY: an open list on a device that supports depth bounds.
        unsafe { l1.OMSetDepthBounds(min, max) };
    }
}

/// What the capture switches do for an ExecuteIndirect op of `kind` (0
/// draw, 1 indexed draw, 2 dispatch, 10 mesh draw; `State::indirect`): as
/// for the same op made directly. A dispatch reads the compute roots and
/// has no render targets for `VICTORY_DUMP_AFTER`; every kind runs the
/// capture trigger and `VICTORY_DUMP_SOURCES`.
#[cfg(any(feature = "diagnostics", test))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct IndirectDumps {
    /// The op's roots are the compute ones.
    compute: bool,
    /// Its render targets are snapshotted (`VICTORY_DUMP_AFTER`).
    targets: bool,
}

#[cfg(any(feature = "diagnostics", test))]
fn indirect_dumps(kind: u32) -> IndirectDumps {
    let compute = kind == 2;
    IndirectDumps { compute, targets: !compute }
}

#[cfg(test)]
mod indirect_dump_tests {
    use super::{IndirectDumps, indirect_dumps};

    /// The deferred lighting draws by ExecuteIndirect (kind 0); the probe
    /// passes dispatch by it (kind 2); meshes draw by it (kind 10).
    #[test]
    fn indirect_ops_dump_as_direct_ones() {
        for kind in [0, 1, 10] {
            assert_eq!(indirect_dumps(kind), IndirectDumps { compute: false, targets: true }, "kind {kind}");
        }
        assert_eq!(indirect_dumps(2), IndirectDumps { compute: true, targets: false });
    }
}

#[cfg(test)]
mod heap_tests {
    use super::*;

    #[test]
    fn a_new_host_heap_at_the_same_title_address_is_set_again() {
        let Some(host) = crate::host::host() else {
            return; // no host GPU here
        };
        let list = host.new_list().expect("open host list");
        let make_heap = || -> ID3D12DescriptorHeap {
            let desc = D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                NumDescriptors: 4,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                NodeMask: 0,
            };
            // SAFETY: a valid description on a live device.
            unsafe { host.device.CreateDescriptorHeap(&desc) }.expect("descriptor heap")
        };
        let (first, second) = (make_heap(), make_heap());
        let mut state = State::default();
        // The same title heap for both.
        state.heaps = [0x1000, 0];
        state.host_roots = [0xaaaa, 0xbbbb];
        assert!(state.sync_heaps(&list, [Some(&first), None]));
        assert_eq!(state.host_heaps, [first.as_raw() as usize, 0]);
        assert_eq!(state.host_roots, [0, 0]);
        // The same host heap again changes nothing.
        state.host_roots = [0x1111, 0x2222];
        assert!(!state.sync_heaps(&list, [Some(&first), None]));
        assert_eq!(state.host_roots, [0x1111, 0x2222]);
        // Another host heap behind the same title heap is set.
        assert!(state.sync_heaps(&list, [Some(&second), None]));
        assert_eq!(state.host_heaps, [second.as_raw() as usize, 0]);
        assert_eq!(state.host_roots, [0, 0]);
    }

    #[cfg(feature = "diagnostics")]
    #[test]
    fn copies_made_small_take_room_under_the_line_first() {
        let (mut left, mut extra) = (100, 50);
        assert!(fits_small_keeping(&mut left, &mut extra, 80, 0));
        assert_eq!((left, extra), (20, 50));
        assert!(fits_small_keeping(&mut left, &mut extra, 60, 0));
        assert_eq!((left, extra), (0, 10));
        assert!(!fits_small_keeping(&mut left, &mut extra, 11, 0));
        assert_eq!((left, extra), (0, 10));
    }

    /// A slot not seen read leaves the part of the extra kept for slots
    /// seen read; those may take it all.
    #[test]
    fn slots_not_seen_read_leave_the_kept_extra() {
        let (mut left, mut extra) = (10, 100);
        assert!(!fits_small_keeping(&mut left, &mut extra, 70, 50));
        assert_eq!((left, extra), (10, 100));
        assert!(fits_small_keeping(&mut left, &mut extra, 60, 50));
        assert_eq!((left, extra), (0, 50));
        assert!(!fits_small_keeping(&mut left, &mut extra, 1, 50));
        assert!(fits_small_keeping(&mut left, &mut extra, 50, 0));
        assert_eq!((left, extra), (0, 0));
        // More kept than there is: nothing over the line.
        let (mut left, mut extra) = (5, 10);
        assert!(fits_small_keeping(&mut left, &mut extra, 5, 99));
        assert!(!fits_small_keeping(&mut left, &mut extra, 1, 99));
    }

    #[test]
    #[cfg(feature = "diagnostics")]
    fn only_a_texture_the_title_fills_without_a_copy_was_refused() {
        // No host copy of a texture the title fills: the cap refused it.
        assert!(refused_at_cap(false, true));
        // A host copy, or a texture the host writes: not a refusal.
        assert!(!refused_at_cap(true, true));
        assert!(!refused_at_cap(false, false));
        assert!(!refused_at_cap(true, false));
    }

    #[cfg(feature = "diagnostics")]
    #[test]
    fn outside_a_replay_refused_slots_are_done_as_before() {
        assert!(!crate::replay::replaying());
        assert!(!crate::replay::keep_refused());
    }
}

#[cfg(test)]
mod heap_scope_tests {
    use super::*;

    /// Each heap's pass runs once a frame; with one gate for the process
    /// (`VICTORY_HEAP_SCOPE=0`) the second heap of a frame got none.
    #[test]
    fn every_heap_gets_its_pass_once_a_frame() {
        let (first, second) = (HeapScope::default(), HeapScope::default());
        assert!(claim_frame(&first.frame, 5));
        assert!(claim_frame(&second.frame, 5));
        assert!(!claim_frame(&first.frame, 5));
        assert!(!claim_frame(&second.frame, 5));
        assert!(claim_frame(&first.frame, 6));
        // One gate for both heaps.
        let shared = AtomicU64::new(u64::MAX);
        assert!(claim_frame(&shared, 5));
        assert!(!claim_frame(&shared, 5));
    }

    /// A list asks once per heap's table; with the one key per list the
    /// second heap a list bound was not asked for.
    #[test]
    fn a_list_asks_once_per_heap() {
        let (a, b) = (0x7f00_0001_0000_u64, 0x7f00_0002_0000_u64);
        assert_eq!(heap_list_key(a), heap_list_key(a));
        assert_ne!(heap_list_key(a), heap_list_key(b));
        // Odd: never a texture's or resource's (aligned) address.
        assert_eq!(heap_list_key(a) & 1, 1);
        assert_eq!(heap_list_key(b) & 1, 1);
        // As `HostList::first_use` keeps them.
        let mut used = std::collections::HashSet::new();
        assert!(used.insert(heap_list_key(a)));
        assert!(used.insert(heap_list_key(b)));
        assert!(!used.insert(heap_list_key(a)));
        let once = usize::MAX - 0x5e;
        let mut used = std::collections::HashSet::new();
        assert!(used.insert(once));
        assert!(!used.insert(once));
    }

    /// The first pass and every 16th look at all slots and drop the kept
    /// ranges; the others only at the slots written since.
    #[test]
    fn all_slots_on_the_first_and_every_sixteenth_pass() {
        let mut sweep = BufferSweep::<u32>::default();
        assert_eq!(sweep.slots(vec![9], || vec![1, 2, 3]), vec![1, 2, 3]);
        sweep.ranges.insert(1, (7, 0x1000, 0x2000));
        for _ in 1..16 {
            assert_eq!(sweep.slots(vec![9], || unreachable!()), vec![9]);
        }
        assert_eq!(sweep.ranges.len(), 1);
        assert_eq!(sweep.slots(vec![9], || vec![4]), vec![4]);
        assert!(sweep.ranges.is_empty());
    }

    /// A heap made where a freed one was starts afresh with its own state;
    /// kept by address (`VICTORY_HEAP_SCOPE=0`) it took the freed heap's
    /// ranges and passes, and saw them until its next full look.
    #[test]
    fn a_heap_at_a_freed_address_finds_no_stale_ranges() {
        let pass = |sweep: &mut BufferSweep<u32>, changed: Vec<u32>, all: Vec<u32>| {
            for slot in sweep.slots(changed, || all) {
                sweep.ranges.insert(slot, (slot, 0x1000 * u64::from(slot), 0x1000 * u64::from(slot) + 0x100));
            }
        };
        let at = 0x5555_0000_usize;
        let mut by_address: std::collections::HashMap<usize, BufferSweep<u32>> = Default::default();
        // The freed heap had buffer views in slots 1 and 2.
        pass(by_address.entry(at).or_default(), vec![], vec![1, 2]);
        // The new heap has written only slot 3.
        pass(by_address.entry(at).or_default(), vec![3], vec![3]);
        let mut stale: Vec<u32> = by_address[&at].ranges.keys().copied().collect();
        stale.sort_unstable();
        assert_eq!(stale, [1, 2, 3]);
        // Held by the heap: the new one's own state.
        let mut own = BufferSweep::<u32>::default();
        pass(&mut own, vec![3], vec![3]);
        assert_eq!(own.ranges.keys().copied().collect::<Vec<_>>(), [3]);
    }

    /// An unwatched copy is refreshed once every `every` frames per heap:
    /// two heaps reading it in one frame both refresh it, where one map
    /// for the process let only the first heap's list do so.
    #[test]
    fn unwatched_copies_are_refreshed_per_heap() {
        let (mut a, mut b) = (BufferSweep::<u32>::default(), BufferSweep::<u32>::default());
        assert!(unwatched_due(&mut a.whole, 7, 10, 1));
        assert!(unwatched_due(&mut b.whole, 7, 10, 1));
        assert!(!unwatched_due(&mut a.whole, 7, 10, 1));
        assert!(unwatched_due(&mut a.whole, 7, 11, 1));
        let mut shared = std::collections::HashMap::new();
        assert!(unwatched_due(&mut shared, 7, 10, 1));
        assert!(!unwatched_due(&mut shared, 7, 10, 1));
        // Every third frame.
        let mut c = BufferSweep::<u32>::default();
        assert!(unwatched_due(&mut c.whole, 8, 20, 3));
        assert!(!unwatched_due(&mut c.whole, 8, 22, 3));
        assert!(unwatched_due(&mut c.whole, 8, 23, 3));
        // Forgotten once due again; kept while it would still be skipped.
        c.forget_due(25, 3);
        assert!(c.whole.contains_key(&8));
        c.forget_due(26, 3);
        assert!(c.whole.is_empty());
        // No overflow for a huge interval.
        assert!(unwatched_due(&mut c.whole, 9, 5, u64::MAX));
        assert!(!unwatched_due(&mut c.whole, 9, 6, u64::MAX));
    }

    /// Distinct keys per frame: repeats count once, a later frame closes
    /// the one before, a late key for an earlier frame counts in the
    /// current one, and frames with no key are not counted.
    #[test]
    fn distinct_heaps_per_frame() {
        let mut seen = PerFrame::new();
        assert_eq!(seen.note(3, 0xa0), 1);
        assert_eq!(seen.note(3, 0xa0), 1);
        assert_eq!(seen.note(3, 0xb0), 2);
        assert_eq!(seen.note(4, 0xa0), 1);
        assert_eq!(seen.note(3, 0xc0), 2);
        assert_eq!(seen.take(), [1, 2, 2]);
        assert_eq!(seen.take(), [0, 0, 0]);
        assert_eq!(seen.note(9, 0xa0), 1);
        assert_eq!(seen.take(), [1, 2, 2]);
    }
}

#[cfg(test)]
mod root_tests {
    use super::*;

    #[test]
    fn another_root_signature_clears_only_its_own_arguments() {
        let mut state = State::default();
        let first = std::ptr::without_provenance(1);
        let second = std::ptr::without_provenance(2);
        state.root_signature(false, first, true);
        state.root_signature(true, first, true);
        state.set_table(false, 0, 0x1000);
        state.set_view(false, 1, 0x2000);
        state.set_constants(false, 2, &[42], 0);
        state.set_constants(true, 0, &[7], 0);
        // The same signature again keeps them.
        state.root_signature(false, first, true);
        assert!(matches!(&state.graphics[..], [
            Root::Table(0x1000), Root::View(0x2000), Root::Constants(values)
        ] if values == &[42]));
        // Off (the default), another one keeps them too.
        state.root_signature(false, second, false);
        assert_eq!(state.graphics.len(), 3);
        state.root_signature(false, first, true);
        assert!(state.graphics.is_empty());
        assert!(matches!(&state.compute[..], [Root::Constants(values)] if values == &[7]));
        state.root_signature(true, std::ptr::null(), true);
        assert!(state.compute.is_empty());
    }
}

#[cfg(test)]
mod window_tests {
    use super::*;

    /// A record is in a window only on its step from the base, before its
    /// end; its place in the scratch buffer is its distance from the base.
    #[test]
    fn a_window_holds_the_records_on_its_step() {
        let w = (0x100, 32, 16);
        assert_eq!(in_window(w, 0x100), Some(0));
        assert_eq!(in_window(w, 0x100 + 32 * 15), Some(32 * 15));
        assert_eq!(in_window(w, 0x100 + 32 * 16), None);
        assert_eq!(in_window(w, 0x100 + 16), None);
        assert_eq!(in_window(w, 0xe0), None);
    }

    /// The walk as it was: a short step after the window's last record
    /// grows the window (16, twice as many, 64 at most, never past the
    /// copy); another step or a long one clamps the record alone.
    #[test]
    fn a_walk_grows_the_window() {
        const MESH: (u32, u32) = (12, 1);
        let left = 1 << 20;
        // No window: alone.
        assert_eq!(next_window(None, 0x40, MESH, left, false), ((12, 1), false));
        // One record, the next 32 bytes on: 16 at that step.
        assert_eq!(next_window(Some((0x40, 12, 1)), 0x60, MESH, left, false), ((32, 16), false));
        // Sixteen, the next one: 32, then 64, then 64.
        let end = 0x40 + 32 * 15;
        assert_eq!(next_window(Some((0x40, 32, 16)), end + 32, MESH, left, false), ((32, 32), false));
        assert_eq!(next_window(Some((0x40, 32, 64)), 0x40 + 32 * 64, MESH, left, false), ((32, 64), false));
        // Never past the copy.
        assert_eq!(next_window(Some((0x40, 32, 16)), end + 32, MESH, 32 * 5 + 4, false), ((32, 5), false));
        assert_eq!(next_window(Some((0x40, 32, 16)), end + 32, MESH, 12, false), ((32, 1), false));
        // Another step than the window's, a step under the stride, over
        // 256 bytes or not of whole words: alone.
        assert_eq!(next_window(Some((0x40, 32, 16)), end + 16, MESH, left, false), ((12, 1), false));
        assert_eq!(next_window(Some((0x40, 12, 1)), 0x48, MESH, left, false), ((12, 1), false));
        assert_eq!(next_window(Some((0x40, 12, 1)), 0x40 + 260, MESH, left, false), ((12, 1), false));
        assert_eq!(next_window(Some((0x40, 12, 1)), 0x40 + 14, MESH, left, false), ((12, 1), false));
        // Back before the window: alone.
        assert_eq!(next_window(Some((0x400, 32, 16)), 0x200, MESH, left, false), ((12, 1), false));
    }

    /// With jumps, a record a whole number of the window's steps away
    /// (ahead past 256 bytes, or back before it) opens a window as large
    /// at the same step; off the step, or from a window of one record, it
    /// is clamped alone as before.
    #[test]
    fn a_jump_along_the_step_opens_a_window_as_large() {
        const MESH: (u32, u32) = (12, 1);
        let left = 1 << 20;
        let w = Some((0x1000, 32, 16));
        assert_eq!(next_window(w, 0x1000 + 32 * 40, MESH, left, true), ((32, 16), true));
        assert_eq!(next_window(w, 0x1000 - 32 * 7, MESH, left, true), ((32, 16), true));
        assert_eq!(next_window(w, 0x1000 + 32 * 40, MESH, 32 * 3, true), ((32, 3), true));
        // Off the step.
        assert_eq!(next_window(w, 0x1000 + 32 * 40 + 16, MESH, left, true), ((12, 1), false));
        // A window of one record has no step of the title's yet.
        assert_eq!(next_window(Some((0x1000, 12, 1)), 0x1000 + 12 * 40, MESH, left, true), ((12, 1), false));
        // A walk is still a walk.
        assert_eq!(next_window(w, 0x1000 + 32 * 16, MESH, left, true), ((32, 32), false));
        // Switched off: alone.
        assert_eq!(next_window(w, 0x1000 + 32 * 40, MESH, left, false), ((12, 1), false));
    }
}

#[cfg(test)]
mod depth_guard_tests {
    use super::*;

    /// Each comparison function fails the outcomes it does not pass (bit 0
    /// less, 1 equal, 2 greater); the window glass's prepass tests
    /// GREATER_EQUAL (the title's depth is reversed), which fails only a
    /// pixel whose depth is less than the target's: one behind it.
    #[test]
    fn each_depth_function_fails_the_outcomes_it_does_not_pass() {
        let funcs = [
            (D3D12_COMPARISON_FUNC_NEVER, 0b111),
            (D3D12_COMPARISON_FUNC_LESS, 0b110),
            (D3D12_COMPARISON_FUNC_EQUAL, 0b101),
            (D3D12_COMPARISON_FUNC_LESS_EQUAL, 0b100),
            (D3D12_COMPARISON_FUNC_GREATER, 0b011),
            (D3D12_COMPARISON_FUNC_NOT_EQUAL, 0b010),
            (D3D12_COMPARISON_FUNC_GREATER_EQUAL, 0b001),
            (D3D12_COMPARISON_FUNC_ALWAYS, 0),
        ];
        for (func, fail) in funcs {
            assert_eq!(depth_fail_mask(func.0 as u32), fail, "{func:?}");
        }
    }

    /// `VICTORY_UAV_DEPTH_GUARD`: unset or 0 off, 1 (`all`, `on`) every
    /// program the translation gave the test, by no list of programs;
    /// anything else as unset. On leaves out the programs whose lanes take
    /// values from outside their quad.
    #[test]
    fn the_switch_picks_the_class_not_programs() {
        for (value, on) in [
            (None, false),
            (Some("0"), false),
            (Some("1"), true),
            (Some(" 1 "), true),
            (Some("all"), true),
            (Some("ALL"), true),
            (Some("on"), true),
            (Some("lots"), false),
        ] {
            let g = DepthGuard::parse(value);
            assert_eq!(g.refusal(false).is_none(), on, "{value:?}");
            let wave = if on { DEPTH_GUARD_WAVE } else { DEPTH_GUARD_SWITCH };
            assert_eq!(g.refusal(true), Some(wave), "{value:?}");
        }
    }

    /// Every reason the test is left out for is counted under the outcome
    /// it stands for, the pipeline's own reasons
    /// ([`HostPipeline::guard_func`]) and the view's
    /// ([`depth_view_refusal`]) too.
    #[test]
    fn each_reason_is_counted_as_its_outcome() {
        use crate::pipeline::host::{
            GUARD_BIAS, GUARD_COMPUTE, GUARD_FUNC, GUARD_STENCIL, GUARD_TEST_OFF, GUARD_WRITES_DEPTH,
        };
        use GuardOutcome::*;
        for (reason, outcome) in [
            (DEPTH_GUARD_SWITCH, SwitchOff),
            (DEPTH_GUARD_WAVE, Wave),
            (DEPTH_GUARD_NO_VIEW, NoView),
            (DEPTH_GUARD_NO_TEXTURE, NoView),
            (DEPTH_GUARD_NO_HEAP, NoView),
            (DEPTH_GUARD_NO_SLOT, NoView),
            (DEPTH_GUARD_UNORM, Unorm),
            (DEPTH_VIEW_WRITABLE, Writable),
            (GUARD_WRITES_DEPTH, State),
            (GUARD_STENCIL, State),
            (GUARD_BIAS, State),
            (GUARD_TEST_OFF, TestOff),
            (DEPTH_PASSES_ALL, TestOff),
            (DEPTH_GUARD_NO_TARGET, TestOff),
            (DEPTH_GUARD_NOT_READ, Other),
            (DEPTH_GUARD_NOT_2D, Other),
            (DEPTH_GUARD_SAMPLES, Other),
            (DEPTH_GUARD_VIEW_NOT_2D, Other),
            (DEPTH_GUARD_NOT_MIP_0, Other),
            (GUARD_FUNC, Other),
            (GUARD_COMPUTE, Other),
        ] {
            assert_eq!(GuardOutcome::of(reason), outcome, "{reason}");
        }
    }

    /// The test reads a depth target in its depth plane's readable format,
    /// spelled out (a view without a description of the typeless scene
    /// depth came out null and passed every sample), and only float depth:
    /// unorm depth is left out as such, other formats as no readable view.
    #[test]
    fn the_test_reads_float_depth_through_words_of_its_own() {
        for (host, read) in [(19, 21), (20, 21), (39, 41), (40, 41)] {
            let words = guard_read_words(host).expect("float depth");
            assert_eq!((words[0], words[1], words[4], words[5], words[6]), (read, 4, 0, 1, 0), "{host}");
        }
        for host in [44, 45, 53, 55] {
            assert_eq!(guard_read_words(host), Err(DEPTH_GUARD_UNORM), "{host}");
        }
        for host in [0, 2, 21, 28, 41] {
            assert_eq!(guard_read_words(host), Err(DEPTH_GUARD_NO_VIEW), "{host}");
        }
    }

    /// The 5 s part gives draws per frame by outcome and starts again.
    #[test]
    fn the_counter_line_is_per_frame_and_starts_again() {
        for c in &DEPTH_GUARD_DRAWS {
            c.store(0, Ordering::Relaxed);
        }
        DEPTH_GUARD_DRAWS[GuardOutcome::Guarded as usize].store(40, Ordering::Relaxed);
        DEPTH_GUARD_DRAWS[GuardOutcome::Wave as usize].store(10, Ordering::Relaxed);
        DEPTH_GUARD_DRAWS[GuardOutcome::TestOff as usize].store(2, Ordering::Relaxed);
        DEPTH_GUARD_DRAWS[GuardOutcome::Unorm as usize].store(4, Ordering::Relaxed);
        let line = depth_guard_line(2.0);
        assert!(line.contains("28.0 draws/frame, 20.0 given the test"), "{line}");
        assert!(line.contains("2.0 unorm depth, 5.0 lanes across quads"), "{line}");
        assert!(line.contains("1.0 with the depth test off"), "{line}");
        assert!(depth_guard_line(1.0).contains("0.0 draws/frame"));
    }

    fn texture(array: u16, samples: u32) -> D3D12_RESOURCE_DESC {
        D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 2560,
            Height: 1440,
            DepthOrArraySize: array,
            MipLevels: 1,
            Format: DXGI_FORMAT(19),
            SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: samples, Quality: 0 },
            ..Default::default()
        }
    }

    fn view(dimension: D3D12_DSV_DIMENSION, mip: u32, slice: u32) -> D3D12_DEPTH_STENCIL_VIEW_DESC {
        let mut v = D3D12_DEPTH_STENCIL_VIEW_DESC {
            Format: DXGI_FORMAT(20),
            ViewDimension: dimension,
            Flags: D3D12_DSV_FLAG_READ_ONLY_DEPTH | D3D12_DSV_FLAG_READ_ONLY_STENCIL,
            ..Default::default()
        };
        if dimension == D3D12_DSV_DIMENSION_TEXTURE2DARRAY {
            v.Anonymous.Texture2DArray = D3D12_TEX2D_ARRAY_DSV { MipSlice: mip, FirstArraySlice: slice, ArraySize: 1 };
        } else {
            v.Anonymous.Texture2D = D3D12_TEX2D_DSV { MipSlice: mip };
        }
        v
    }

    /// The program loads the depth at its pixel from mip 0 of a 2D
    /// texture of one sample: views of anything else leave the test off.
    #[test]
    fn only_mip_0_of_a_single_sample_2d_target() {
        let one = texture(1, 1);
        let d2 = D3D12_DSV_DIMENSION_TEXTURE2D;
        let array = D3D12_DSV_DIMENSION_TEXTURE2DARRAY;
        assert_eq!(depth_view_refusal(None, &one), None);
        assert_eq!(depth_view_refusal(Some(&view(d2, 0, 0)), &one), None);
        assert_eq!(depth_view_refusal(Some(&view(array, 0, 0)), &one), None);
        assert!(depth_view_refusal(Some(&view(d2, 1, 0)), &one).is_some());
        assert!(depth_view_refusal(Some(&view(array, 0, 1)), &one).is_some());
        assert!(depth_view_refusal(Some(&view(D3D12_DSV_DIMENSION_TEXTURE2DMS, 0, 0)), &one).is_some());
        assert!(depth_view_refusal(None, &texture(2, 1)).is_some());
        assert!(depth_view_refusal(None, &texture(1, 4)).is_some());
    }
}

#[cfg(all(test, feature = "diagnostics"))]
mod ped_tests {
    use crate::descriptor::View;

    /// `VICTORY_DUMP_PED_ALBEDO` reads a material word at a byte offset
    /// from where the raw view begins (its first element), and nothing past
    /// the view's end.
    #[test]
    fn ped_words_are_read_from_where_the_raw_view_begins() {
        let data: Vec<u32> = (0..16).map(|i| 0x100 + i).collect();
        let address = data.as_ptr() as u64;
        // A raw buffer view of memory: two dwords in, eight long.
        let mut desc = [0u32; 16];
        desc[1] = 1;
        desc[4] = 2;
        desc[6] = 8;
        desc[8] = 1;
        desc[10] = address as u32;
        desc[11] = (address >> 32) as u32;
        let mut resource = [0u32; 14];
        resource[0] = 1;
        resource[4] = 64;
        let view = View::Placed(false, resource, desc);
        assert_eq!(super::ped_word(&view, 0), Ok(0x102));
        assert_eq!(super::ped_word(&view, 28), Ok(0x109));
        assert!(super::ped_word(&view, 30).is_err());
        assert!(super::ped_word(&view, 32).is_err());
        assert!(super::ped_word(&View::Constant(address, 64), 0).is_err());
    }
}

#[cfg(test)]
mod census_tests {
    use super::*;

    #[test]
    fn copies_of_targets_are_followed() {
        // 1 is a target; 2 is copied from it, 3 from 2; 5 from 4 (no target).
        let copies = [(3, 2), (2, 1), (5, 4)];
        assert_eq!(copied_targets(&[1], &copies), vec![(2, 1), (3, 2)]);
        // A copy into a target is no new texture.
        assert_eq!(copied_targets(&[1, 2], &[(2, 1)]), vec![]);
    }

    #[test]
    fn slots_match_by_object_then_memory() {
        let spans = [(10, 0x1000, 0x100), (20, 0x4000, 0x1000), (30, 0, 0)];
        // The object itself, whatever its memory.
        assert_eq!(census_match(&spans, Some(20), None), Some((1, "object")));
        assert_eq!(census_match(&spans, Some(30), Some((0x9000, 0x10))), Some((2, "object")));
        // A view placed inside a target's memory, or over its start.
        assert_eq!(census_match(&spans, None, Some((0x4800, 0x10))), Some((1, "memory")));
        assert_eq!(census_match(&spans, Some(99), Some((0xf00, 0x101))), Some((0, "memory")));
        // Next to it, or of no bytes: none.
        assert_eq!(census_match(&spans, None, Some((0x1100, 0x100))), None);
        assert_eq!(census_match(&spans, None, Some((0x4800, 0))), None);
        // A target of no known memory matches only as the object.
        assert_eq!(census_match(&spans, None, Some((0, 0x10))), None);
    }
}

#[cfg(all(test, feature = "diagnostics"))]
mod picked_tests {
    use super::*;

    /// `VICTORY_DUMP_AFTER_BUFFERS`: the root constant words a program may
    /// pick heap views by. The cull pass 9f017d90 (bp3 file 645 op 1695)
    /// has root constants [0x20, 0x11, 0x26db, 0x26da]: heap 17 is the
    /// title's instance buffer, 9947 and 9946 the skinning pools.
    #[test]
    fn root_constant_words_are_heap_index_candidates() {
        let roots = vec![
            Root::Table(0x1000),
            Root::None,
            Root::Constants(vec![0x20, 0x11, 0x26db, 0x26da]),
            Root::View(0x2000),
        ];
        let picked = picked_words(&roots);
        assert_eq!(
            picked,
            vec![
                ("rc2.0".to_owned(), 0x20),
                ("rc2.1".to_owned(), 0x11),
                ("rc2.2".to_owned(), 0x26db),
                ("rc2.3".to_owned(), 0x26da),
            ]
        );
    }

    /// Zero words are left out, a value is taken once (by its first word),
    /// and no more than 16 words in all.
    #[test]
    fn picked_words_skip_zero_repeat_and_stop_at_sixteen() {
        let roots = vec![Root::Constants(vec![0, 5, 5, 0, 7]), Root::Constants(vec![7, 9])];
        assert_eq!(
            picked_words(&roots),
            vec![("rc0.1".to_owned(), 5), ("rc0.4".to_owned(), 7), ("rc1.1".to_owned(), 9)]
        );
        let many = vec![Root::Constants((1..=40).collect())];
        let picked = picked_words(&many);
        assert_eq!(picked.len(), 16);
        assert_eq!(picked.last(), Some(&("rc0.15".to_owned(), 16)));
        assert!(picked_words(&[Root::None, Root::View(4)]).is_empty());
    }
}

#[cfg(test)]
mod launch_tests {
    use super::unfit;

    /// A direct launch with a zero count, or past 65,535 groups a
    /// dimension (a mesh dispatch also past 2^22 in all), is unfit, by
    /// kind; any other is sent.
    #[test]
    fn zero_and_out_of_range_launches_are_unfit() {
        assert_eq!(unfit([1, 1, 1], false), None);
        assert_eq!(unfit([2590, 800, 30], false), None);
        assert_eq!(unfit([65535, 65535, 65535], false), None);
        assert_eq!(unfit([0, 1, 1], false), Some(0));
        assert_eq!(unfit([4, 0, 1], false), Some(0));
        assert_eq!(unfit([4, 1, 0], false), Some(0));
        assert_eq!(unfit([65536, 1, 1], false), Some(1));
        assert_eq!(unfit([1, 1, u32::MAX], false), Some(1));
        // Mesh dispatches: the title's are x by 1 by 1.
        assert_eq!(unfit([39, 1, 1], true), None);
        assert_eq!(unfit([0, 1, 1], true), Some(2));
        assert_eq!(unfit([39, 0, 1], true), Some(2));
        assert_eq!(unfit([65536, 1, 1], true), Some(3));
        assert_eq!(unfit([65535, 64, 1], true), None);
        assert_eq!(unfit([65535, 65, 1], true), Some(3));
        // A zero is a zero whatever else is out of range.
        assert_eq!(unfit([u32::MAX, 0, u32::MAX], true), Some(2));
    }

    /// With the launch guard only a zero count is held back; one out of
    /// range is sent as it was before the guard; without it all are sent.
    #[test]
    fn only_a_zero_count_is_held_back() {
        use super::unfit_sent;
        for mesh in [false, true] {
            for (groups, guarded) in [([1, 1, 1], true), ([0, 1, 1], false), ([7, 0, 3], false), ([65536, 1, 1], true), ([70000, 70000, 1], true)] {
                let why = unfit(groups, mesh);
                assert_eq!(unfit_sent(why, true), guarded, "{groups:?} mesh {mesh}");
                assert!(unfit_sent(why, false), "{groups:?} mesh {mesh}");
            }
        }
    }
}
