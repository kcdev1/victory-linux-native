//! Xbox Series shaders to host shaders.
//!
//! An Xbox Series shader is a standard DXBC container ([`dxbc`]). Its `DXIL`
//! part ([`dxil`]) may carry Xbox additions around the LLVM bitcode: an
//! `XDAT` table before it indexing blobs after it, among them `xbop`
//! (compiler options) and the zlib-compressed GFX10 code. The bitcode may use
//! console-only intrinsics, so the GFX10 code is translated in general.

// The `windows` crate's D3D12 bindings, generated for Linux.
#[cfg(all(not(windows), any(test, feature = "host")))]
extern crate victory_windows as windows;

pub mod bvh;
pub mod cube_arrays;
pub mod dxbc;
pub mod dxil;
pub mod emit;
pub mod feedback_mesh;
pub mod georecord;
pub mod gfx10;
#[cfg(unix)]
pub mod hostlib;
pub mod io;
pub mod ir;
pub mod nan_exact;
pub mod native;
pub mod picked;
pub mod resource;
pub mod rooms;
pub mod spill;
pub mod splice;
pub mod structure;

pub use dxbc::{Container, FourCC, Part};
pub use dxil::{DxilProgram, ShaderKind, XboxExtras};
pub use native::{
    HwStage, NativeProgram, ResourceType, RootParam, RootType, UsedResource, native_programs,
};

/// Fingerprint of the translator source, build settings, and dependencies.
pub const TRANSLATOR_BUILD: &str = env!("VICTORY_TRANSLATOR_BUILD");

/// The translator's output version, set by hand: raise it with a change
/// that alters what the translator emits for a container. Only the shader
/// cache's `VICTORY_SHADER_CACHE_KEY=output` mode keys on it (in place of
/// [`TRANSLATOR_BUILD`], so a rebuild that emits the same bytes keeps its
/// entries); there each entry also names the builds known to emit it, and
/// `victory translate --fill-cache` translates again the entries the
/// current build has not checked; one whose output changed under the same
/// version fails the fill (`--accept-changed-output` replaces it). An
/// output only a run with a switch in the key emits (a spliced program's,
/// `VICTORY_HOST_RT=probes`) is keyed instead by a record of its own under
/// that switch in the cache's key (`victory-gpu`'s `shader_cache`: the
/// reflection tracer's "reflect rays whole" and geometry record layout),
/// which gives every entry of such a run another key and leaves the rest.
///
/// 2: pixel programs the console runs only for samples that passed the
/// depth test take the host's depth test before their memory writes
/// (`USER_DEPTH_VIEW`, `USER_DEPTH_FAIL`).
/// 3: that test counts a depth within a few steps of the target's as
/// equal too, and programs whose lanes take values from outside their
/// quad read `USER_DEPTH_FAIL_WAVE` for it.
/// 4: a descriptor is traced only for the lanes that run its access (the
/// instruction's guard as well as the block's reach; codex/wave-guard).
/// 5: wave64 programs `VICTORY_WAVE32_ALLOW` lists get their own forms on
/// 32-lane hosts (by default `sr_tracing:CS_Tiling_Generate_Opaque` runs in
/// waves of 32).
/// 6: a listed program's branches are not taken wave-wide inside a loop left
/// on a value its two host waves may hold differently (`VICTORY_WAVE_LATCH`).
/// 7: `shader_binning_utils:CS_GenerateShaderBinOffsets` (8dd8d739047fe557) is on the
/// default `VICTORY_WAVE32_ALLOW` list: with the switch unset it is emitted in its exact
/// wave-wide form, not the per-half-wave sums (`emit::WAVE32_ALLOW_DEFAULT`).
/// 8: a loop whose trip count the code fixes (a counter SGPR from a constant,
/// stepped by constants, compared with a constant at its back edge) runs its
/// whole count past the stage's iteration cap, up to 65,535 trips, if it is
/// not nested (`emit::trips`; `PS_IntegrateEnvBRDF` a467d848ace5810d took 512
/// of its 1,024 samples).
/// 9: `GpuParticleUpdate:CS_Visibility` (369cbe906ea72764) and
/// `vfx_triangleClip:CS_CollectTriangles_Meshlets` (6b82bc7d22016cb5) are on the default
/// `VICTORY_WAVE32_ALLOW` list, emitted for waves of 32 (an RTX 3080 refused them): a listed
/// program's lane region whose LDS stays with one host wave (one thread, or atomics and reads
/// of other dwords: `emit::lower::lds_private_region`) and the allocation idiom on an LDS
/// counter (`ds_add_rtn_u32`). No other program's default output changes.
pub const TRANSLATOR_VERSION: u32 = 9;

#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum ShaderError {
    #[error("not a DXBC container")]
    NotDxbc,
    #[error("malformed shader: {0}")]
    Malformed(&'static str),
    #[error("GFX10 code at {offset:#x}: {reason}")]
    Isa { offset: usize, reason: &'static str },
    /// Valid code the translator cannot handle yet: an opcode name or a construct.
    #[error("GFX10 code at {offset:#x}: {what} is not supported")]
    Unsupported { offset: usize, what: &'static str },
}
