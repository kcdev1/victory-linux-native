//! The host ray tracing splice (`VICTORY_HOST_RT=probes`, off by default;
//! step 2 of the host DXR pilot, tools/host-dxr-feasibility-2026-11-27.md
//! section 5, decoded in tools/host-rt-checks-2026-11-27.md section 2).
//!
//! One program only: the screen-probe tracer `f22a76fcb967ee59`
//! (`indirect_diffuse_lighting:CS_ScreenProbes_TraceRays_RayBinning_BVH_
//! Mixed_ShaderBinning_WithFar`). Its four traversal regions, each the
//! console compiler's inline `RayQuery` template (a short stack in LDS,
//! node tests, the candidate code, the loads through the saved hit node
//! after the loop), give way to stand-ins ([`crate::ir::Hosted`]) that the
//! lowering turns into DXR 1.1 ray queries against host top levels
//! (`emit/hosted.rs`). Everything else of the program is translated as
//! without the switch.
//!
//! | region | offsets | queries | top level |
//! |---|---|---|---|
//! | U1 | `[0x7bc, 0x147c)` | L1 | t356 |
//! | U2 | `[0x1620, 0x2ef0)` | L2, the sphere step, L3 for L2's misses | t355, then t356 |
//! | U3 | `[0x2f38, 0x3818)` | L4 | t357 |
//! | U4 | `[0x3940, 0x4220)` | L5 | t357 |
//!
//! The binding, for the host (`victory-gpu`'s `host_rt_probes`): the
//! program reads the top level for title view `k` (0 t356, 1 t355, 2
//! t357, by their order in [`TLAS_REGISTERS`]) as the root SRV
//! `t<SLOT_TLAS + k>` in `ROOT_CBV_SPACE`, and traces it only when the
//! user-data dword of kind `USER_HOST_TLAS + k` (the title view: root
//! parameter `slot`, table dword `dword`) is not 0. A 0 there (the host
//! has no structure for the title's) makes every query of that view a
//! miss.
//!
//! With `VICTORY_HOST_RT_IC=shadow` as well (off by default; only with
//! `VICTORY_HOST_RT=probes`): the irradiance cache's shadow trace
//! `f607780aa8e502d0` (`indirect_light_probes:CS_IrradianceCache_
//! ShadowTrace_WithFar`), its two traversal regions the same way
//! ([`shadow_regions`]). One cell of the cache a lane: from the cell's
//! point `p` (v45, v2, v4) toward the light, `d = 0 - L` (`L` the dwordx4
//! at 0x110 of the constants at table dword 8), every triangle opaque, the
//! first hit taken (the loop leaves at the first accepted triangle: v29 =
//! 0 at 0xa00, 0x1200), instance mask 0x40 (`inst+48 >> 30 & 1`, 0x7d0,
//! 0xfc8), procedural nodes (type 7) skipped:
//!
//! | region | offsets | query | top level |
//! |---|---|---|---|
//! | S1 | `[0x37c, 0xb38)` | from `p` to TMax `cb3[0x44]` (s22), no culling (0x9c0: `* 0`) | t355 (table dword 32) |
//! | S2 | `[0xb68, 0x1340)` | S1's misses with TMax `s22 - s` > 0 (v46), from `p + s d`, front faces culled (0x1148: `* -1`) | t356 (table dword 24) |
//!
//! (`s`, v8: the step out of the sphere of radius `0.7 cb[0x7c8]` round
//! the origin, 0 outside it: 0x310-0x348.)
//!
//! A hit leaves v7 not 0 (the title's triangle node pointer; here 1), a
//! miss 0; the title's code after S2 (0x134c-0x1374) stores 0 (in shadow)
//! or 0.5 (lit) in all four channels of the cell's texel of u52.
//!
//! With `VICTORY_HOST_RT_IC=gather` as well (off by default; only with
//! `VICTORY_HOST_RT=probes`; `shadow,gather` for both): the irradiance
//! cache's gather `b58eb3ca6ee46427` (`indirect_light_probes:
//! CS_IrradianceCache_GatherVBuffer`), 64 rays a scheduled cell (an 8x8
//! octahedral tile of the 1280x2560 atlas), its eight traversal loops in
//! six regions ([`gather_regions`]). The console compiler placed each
//! loop's setup (the LDS stack, the root node through the top level's
//! address) apart from it and the setups of different loops side by side,
//! so a region here is `[entry, exit)` less the code of others between its
//! parts (`holes`, [`Region::contains`]): the stand-in goes after its kept
//! material loads, an `s_branch` from the entry to them and one after it to
//! the exit (`crate::ir::Hosted`). Every loop multiplies the instance's cull
//! sign by 0 (no culling) and takes a triangle opaque by its geometry's and
//! instance's flags (ray flags none); L1-L6 and L8 test instance mask 0x58
//! (`inst+48 & 0x58000000`), L7 any bit (`inst+48 > 0xffffff`). The
//! origin is not offset; TMin 0.
//!
//! | region | parts | loops | top level |
//! |---|---|---|---|
//! | G1, first trace with `s60 >= 0` | `[0x7c0, 0x89c)` `[0xd78, 0x1b24)` | L1 | t355 |
//! | G2, first trace outside the sphere | `[0xa24, 0xaf0)` `[0x1b30, 0x27b4)` | L2 | t356 |
//! | G58, first trace inside it | `[0xc2c, 0xd10)` `[0x4568, 0x5170)` `[0x84e8, 0x9198)` | L5, the sphere step, L8 for L5's misses | t355, then t356 |
//! | G3, second trace (from `p + 0.9 TMax d`) outside the sphere | `[0x29a4, 0x36ec)` | L3 | t356 |
//! | G46, second trace inside it | `[0x3890, 0x4568)` `[0x5170, 0x5e24)` | L4, the sphere step, L6 for L4's misses | t355, then t356 |
//! | G7, far field | `[0x6f90, 0x77d0)` | L7 | t357 |
//!
//! The candidate code (`f = t340[m]` dword 0, `m` the instance's
//! contribution plus the geometry): L1, L4, L5 track the nearest 0x1000
//! surface (`t1`), 0x800 surface and its id + 1, 0x3c000 surface without
//! 0x20000 and its record `m | prim << 15 | 0x4000`, and for the others
//! (`f1` = dword 1) the nearest 0x200 surface and its id, and `tB`, the
//! nearest that is not front-facing nor 0x100 nor `f1 & 4` nor 0x200; they
//! commit a front face or 0x100 surface that is not 0x200. L2 and L3 track
//! only the 0x3c000 distance, the 0x200 surface and `tB`; L6 and L8 keep
//! L4's and L5's `t1`, 0x800, 0x3c000 distance and `tB`. L7 tracks the
//! nearest front face and commits back faces (and opaque triangles). The
//! title's code after each region (its hit record, the request of a cell at
//! the hit, the far field's test of the hit) is translated as before.
//!
//! The splice is checked against the program before it is made: the
//! instructions named at the region edges, node tests and material loads
//! are where the decode says; nothing outside a region branches into it;
//! the title views are the table entries named; and every register whose
//! value a region leaves for the code after it, in a lane that ran the
//! region ([`escaping`], by the lane conditions of structurisation), is
//! one the stand-in writes or its EXEC copy. Anything else refuses the
//! program.

use crate::ShaderError;
use crate::gfx10;
use crate::ir::{Hosted, Program, Reg, Value};
use crate::native::{NativeProgram, RootType};
use crate::structure::{Bool, Bools, LaneExit, Structured};
use std::collections::{HashMap, HashSet};

/// The program spliced: the first 16 hex digits of its container's BLAKE3
/// (the hash a run's log names it by).
pub const PROBES: &str = "f22a76fcb967ee59";
/// The irradiance cache's shadow trace, spliced with
/// `VICTORY_HOST_RT_IC=shadow` ([`ic_shadow_on`]).
pub const IC_SHADOW: &str = "f607780aa8e502d0";
/// The irradiance cache's gather, spliced with `VICTORY_HOST_RT_IC=gather`
/// ([`ic_gather_on`]).
pub const IC_GATHER: &str = "b58eb3ca6ee46427";

/// A spliced program: its hash, its title top levels (register and first
/// dword in table slot 1, in the order of the host views `first_view`,
/// `first_view + 1` ...: the root SRVs `t<SLOT_TLAS + k>` and user-data
/// kinds `USER_HOST_TLAS + k`), its node tests (all inside its regions),
/// instructions the splice relies on outside them, and its regions.
#[derive(Debug)]
pub struct Spliced {
    pub hash: &'static str,
    pub tlas: &'static [(u32, u32)],
    pub first_view: u8,
    node_tests: &'static [usize],
    named: &'static [(usize, &'static str)],
    /// The first SGPR of the material table's descriptor its kept loads
    /// read (`buffer_load_dword ... s[rsrc:rsrc+3], 0 idxen`).
    rsrc: u8,
    regions: fn() -> Vec<Region>,
}

/// The probe tracer: views 0-2 (t356, t355, t357).
pub static PROBES_PROGRAM: Spliced = Spliced {
    hash: PROBES,
    tlas: &[
        (TLAS_REGISTERS[0], TLAS_DWORDS[0]),
        (TLAS_REGISTERS[1], TLAS_DWORDS[1]),
        (TLAS_REGISTERS[2], TLAS_DWORDS[2]),
    ],
    first_view: 0,
    node_tests: &[0xb1c, 0x1994, 0x2544, 0x329c, 0x3ca4],
    named: &[],
    rsrc: 16,
    regions: probe_regions_vec,
};

/// The irradiance cache's shadow trace: views 3 (t356, S2) and 4 (t355,
/// S1).
pub static IC_SHADOW_PROGRAM: Spliced = Spliced {
    hash: IC_SHADOW,
    tlas: &[(356, 24), (355, 32)],
    first_view: 3,
    node_tests: &[0x688, 0xe80],
    // The light (S1's direction), S1's TMax, S2's TMax and the light again
    // (S2's direction), loaded before the regions.
    named: &[
        (0x36c, "s_buffer_load_dwordx4"),
        (0x374, "s_buffer_load_dword"),
        (0xb3c, "v_sub_f32"),
        (0xb60, "s_buffer_load_dwordx4"),
    ],
    rsrc: 0,
    regions: shadow_regions,
};

/// The irradiance cache's gather: views 5 (t356, table dword 16), 6 (t355,
/// 32) and 7 (t357, 48).
pub static IC_GATHER_PROGRAM: Spliced = Spliced {
    hash: IC_GATHER,
    tlas: &[(356, 16), (355, 32), (357, 48)],
    first_view: 5,
    node_tests: &[0xfe8, 0x1da0, 0x2cd0, 0x3bc8, 0x47c8, 0x53d0, 0x72b8, 0x8748],
    // The second trace's origin (0x27e8-0x27f8: `p + 0.9 TMax d`) and its
    // squared distance from the sphere's centre (0x280c-0x2834), the first
    // trace's (0x8d0-0x8e4), and the sphere's radius (0x644).
    named: &[
        (0x27e8, "v_fma_f32"),
        (0x27f0, "v_fma_f32"),
        (0x27f8, "v_fma_f32"),
        (0x2834, "v_fmac_f32"),
        (0x8e4, "v_fmac_f32"),
        (0x644, "s_buffer_load_dword"),
    ],
    rsrc: 44,
    regions: gather_regions,
};

/// Every program the splice knows.
pub static PROGRAMS: [&Spliced; 3] = [&PROBES_PROGRAM, &IC_SHADOW_PROGRAM, &IC_GATHER_PROGRAM];

/// The views (`k` of `t<SLOT_TLAS + k>`) every spliced program uses.
pub const VIEWS: u8 = 8;

/// Whether `s` is spliced in this process: the probe tracer with
/// [`probes_on`], the shadow trace with [`ic_shadow_on`], the gather with
/// [`ic_gather_on`].
pub fn on(s: &Spliced) -> bool {
    if std::ptr::eq(s, &IC_SHADOW_PROGRAM) {
        ic_shadow_on()
    } else if std::ptr::eq(s, &IC_GATHER_PROGRAM) {
        ic_gather_on()
    } else {
        probes_on()
    }
}

/// The spliced program of hash `hash` (the 16 hex digits as a number), if
/// it is spliced in this process.
pub fn spliced(hash: u64) -> Option<&'static Spliced> {
    PROGRAMS.iter().copied().find(|s| u64::from_str_radix(s.hash, 16).ok() == Some(hash) && on(s))
}

/// The spliced program of hash `hash` (as a run's log names it), if it is
/// spliced in this process (for the host).
pub fn spliced_named(hash: &str) -> Option<&'static Spliced> {
    PROGRAMS.iter().copied().find(|s| s.hash == hash && on(s))
}

/// The program whose views hold view `k`.
pub fn view_program(k: u8) -> Option<&'static Spliced> {
    PROGRAMS
        .iter()
        .copied()
        .find(|s| (s.first_view..s.first_view + s.tlas.len() as u8).contains(&k))
}

/// The program region `id` is of.
pub fn program_of(id: u8) -> Option<&'static Spliced> {
    PROGRAMS.iter().copied().find(|s| (s.regions)().iter().any(|r| r.query as u8 == id))
}

/// The title registers of the top levels the program traces, in the order
/// of the host's root SRVs `t<SLOT_TLAS + k>`: t356 (near and main: L1,
/// L3), t355 (near field: L2), t357 (far field: L4, L5).
pub const TLAS_REGISTERS: [u32; 3] = [356, 355, 357];
/// Their descriptors' dwords in the table (bytes 0x20, 0x60, 0xc0), as
/// the decode found them (`s[28:29] + 0x20` and so on).
const TLAS_DWORDS: [u32; 3] = [8, 24, 48];

/// `VICTORY_HOST_RT=probes`: the probe tracer is spliced. Any other value
/// (unset, or the structures' own `1`, `on`, `structures`) leaves every
/// program as it was. Part of the shader cache key.
pub fn probes_on() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_PROBES.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_HOST_RT").is_ok_and(|v| v.trim() == "probes"))
}

/// Whether the spliced program counts its committed hits and its rays
/// (diagnostics builds of the translator only, `feature =
/// "diagnostics"`): each lane whose query commits a triangle hit, begins
/// a walk on a top level given, or reaches the query adds 1 to its dword
/// of the root UAV `u<SLOT_HITS>` in `ROOT_CBV_SPACE` (by count and view
/// `k`, as for the top levels: `emit::HITS_COUNTS`), which the host
/// copies back every few frames to count them (`victory-gpu`'s
/// `host_rt_probes`). A proof that rays hit something and how many were
/// traced, nothing the title reads. Off with [`probes_on`] off, so
/// without `VICTORY_HOST_RT=probes` and in release builds every program is
/// as before; the shader cache key holds it ([`HITS_COUNTED`]).
pub fn hits_on() -> bool {
    HITS_COUNTED && probes_on()
}

/// Whether this translator build counts the spliced program's hits when
/// it splices it ([`hits_on`]).
pub const HITS_COUNTED: bool = cfg!(feature = "diagnostics");

/// `VICTORY_HOST_RT_IC`, a comma-separated list: with `shadow` in it (and
/// [`probes_on`]) the irradiance cache's shadow trace is spliced too
/// ([`IC_SHADOW_PROGRAM`]). Off by default, so that its effect is read
/// apart from the probe tracer's. Part of the shader cache key.
pub fn ic_shadow_on() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_IC_SHADOW.get() {
        return on && probes_on();
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    probes_on() && *ON.get_or_init(|| ic_names(std::env::var("VICTORY_HOST_RT_IC").ok().as_deref(), "shadow"))
}

/// `VICTORY_HOST_RT_IC` with `gather` in it (and [`probes_on`]): the
/// irradiance cache's gather is spliced too ([`IC_GATHER_PROGRAM`]). Off by
/// default; part of the shader cache key.
pub fn ic_gather_on() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_IC_GATHER.get() {
        return on && probes_on();
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    probes_on() && *ON.get_or_init(|| ic_names(std::env::var("VICTORY_HOST_RT_IC").ok().as_deref(), "gather"))
}

/// Whether the list `value` names `name` (case aside).
pub fn ic_names(value: Option<&str>, name: &str) -> bool {
    value.unwrap_or("").split(',').any(|e| e.trim().eq_ignore_ascii_case(name))
}

#[cfg(test)]
thread_local! {
    pub(crate) static TEST_PROBES: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    pub(crate) static TEST_IC_SHADOW: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    pub(crate) static TEST_IC_GATHER: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// What a region's stand-in computes (`emit/hosted.rs`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Query {
    /// L1 on t356 from `p + 1e-4 d`, its candidate code and post-block 1.
    Near = 1,
    /// L2 on t355 from `p + 1e-4 d`; for its misses the sphere step and L3
    /// on t356; post-block 2.
    Field = 2,
    /// L4 on t357 from `p`, the closest back face.
    Far = 3,
    /// L5, the same as L4 for the lanes left after it.
    FarAgain = 4,
    /// The shadow trace's S1: on t355 from `p` toward the light, any hit.
    ShadowField = 5,
    /// The shadow trace's S2: on t356 from the sphere's exit, front faces
    /// culled, any hit.
    ShadowMain = 6,
    /// The gather's G1: L1 on t355 from the cell's point.
    GatherField = 7,
    /// G2: L2 on t356 from the cell's point.
    GatherMain = 8,
    /// G58: L5 on t355 from the cell's point; for its misses the sphere
    /// step and L8 on t356.
    GatherPair = 9,
    /// G3: L3 on t356 from the second trace's origin.
    GatherMainOn = 10,
    /// G46: L4 on t355 from the second trace's origin; for its misses the
    /// sphere step and L6 on t356.
    GatherPairOn = 11,
    /// G7: L7 on t357 from the cell's point, the nearest back face.
    GatherFar = 12,
}

impl Query {
    /// The gather's regions with the post-block of L1-L6 and L8.
    pub fn gathers_near(self) -> bool {
        matches!(self, Query::GatherField | Query::GatherMain | Query::GatherPair | Query::GatherMainOn | Query::GatherPairOn)
    }
}

/// A value the stand-in writes to a VGPR (the live-outs the decode maps).
/// "Miss" values are the title's for a lane whose query committed nothing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Out {
    /// The id of the nearest 0x200 surface, low 10 bits, if it is not past
    /// the hit (`t9 <= t`), else 31.
    Id9,
    /// `CommittedGeometryIndex` (miss -1).
    Geometry,
    /// `CommittedInstanceIndex` (miss -1); the title's `inst+0x70 & 0xffff`,
    /// read as DXR's instance index (inferred, unknown U1).
    InstanceIndex,
    /// `CommittedInstanceContributionToHitGroupIndex + CommittedGeometryIndex`
    /// (miss -1).
    HitGroup,
    /// `CommittedPrimitiveIndex` (miss -1); the triangle node's field, read
    /// as DXR's (inferred, unknown U2, as is the geometry index).
    Primitive,
    /// `(1e-4 + s) + CommittedRayT`, s the sphere step of an L3 hit, else 0
    /// (miss -1.0).
    BiasedT,
    /// `CommittedTriangleFrontFace` as 1 or 0 (miss 0).
    FrontFace,
    /// `CommittedTriangleBarycentrics` (miss 0).
    BaryX,
    BaryY,
    /// 1 on a hit, else 0.
    Hit,
    /// 1 for a hit L3 committed, else 0.
    FromL3,
    /// L2's translucent record if its surface is before L2's hit
    /// (`tT < t`), else 0.
    Translucent,
    /// On a hit, the id + 1 of the nearest 0x800 surface if it is not past
    /// the hit (`t8 <= t`), else 0 (miss 0).
    Id8,
    /// 1 if a 0x1000 surface is not past the hit (`t1 <= t`), else 0.
    Surface,
    /// 1 on a hit, else 0 (the title tests it against 0).
    Status,
    /// `CommittedRayT` (miss: the query's TMax, 10000).
    T,
    /// The nearest front face before the hit (none: 10000).
    FrontT,
    /// 0: the console's node-visit budget flag, never raised here.
    Zero,
    /// The gather's post-blocks (`splice::gather_regions`), with `s` the
    /// hit's surface past the nearest back surface `tB` (`t > 1e-4 + tB`)
    /// and `+ step` only after a pair (the sphere step of a second query's
    /// hit, 0 for the first's): on a hit `(s ? min(t, tB) : t) + step`, on
    /// a miss `tB + step` if `tB < 10000`, else -1.0.
    GatherT,
    /// On a hit 0x3ff with `s`, else the geometry index; on a miss 0x3ff if
    /// `tB < 10000`, else -1.
    GatherGeometry,
    /// On a hit without `s` the instance index, else -1.
    GatherIndex,
    /// On a hit without `s` the primitive index, else -1.
    GatherPrimitive,
    /// On a hit without `s` the id + 1 of the nearest 0x800 surface if it
    /// is not past the hit, else 0.
    GatherId8,
    /// On a hit without `s` 1 for a front face, else 0.
    GatherFront,
    /// -1 on a miss with no back surface (`tB >= 10000`), else 0 (the
    /// title then traces again from further on, or the far field).
    MissFlag,
}

/// One region and its stand-in.
#[derive(Debug, Clone)]
pub struct Region {
    pub query: Query,
    pub entry: usize,
    pub exit: usize,
    /// The code of others inside `[entry, exit)` (`[from, to)` each, in
    /// order): the region is the rest ([`Region::contains`]).
    pub holes: &'static [(usize, usize)],
    /// The material table loads (`buffer_load_dword vN, vM, s[16:19], 0
    /// idxen`; the gather's dword 0, then dword 1 `offset:4`, through
    /// `s[44:47]`) of the candidate code, kept for the lowering to run
    /// inside the query's loop.
    pub materials: &'static [usize],
    /// The VGPRs the stand-in reads (the ray), and the SGPRs.
    pub vectors: &'static [u8],
    pub scalars: &'static [u8],
    pub outs: &'static [(u8, Out)],
    /// The SGPR the code after the exit restores EXEC from, which the
    /// region saved on its entry.
    pub exec_copy: Option<u8>,
}

/// The ray's VGPRs every region reads: origin `p` (v10, v12, v13), unit
/// direction `d` (v7, v8, v9), TMax (v28; not by L4 and L5, whose TMax is
/// 10000).
pub const ORIGIN: [u8; 3] = [10, 12, 13];
pub const DIRECTION: [u8; 3] = [7, 8, 9];
pub const TMAX: u8 = 28;
/// U2's sphere radius (`cb 0x7c8`, an SGPR).
pub const RADIUS: u8 = 34;
/// The VGPRs U1 and U2 read (origin, direction, TMax), and U3 and U4.
const NEAR_READS: &[u8] = &[ORIGIN[0], ORIGIN[1], ORIGIN[2], DIRECTION[0], DIRECTION[1], DIRECTION[2], TMAX];
const FAR_READS: &[u8] = &[ORIGIN[0], ORIGIN[1], ORIGIN[2], DIRECTION[0], DIRECTION[1], DIRECTION[2]];

/// The shadow trace's registers: the cell's point (v45, v2, v4), S1's
/// light (s0-s2, `0 - L` its direction) and TMax (s22), S2's step out of
/// the sphere (v8), TMax (v46 = s22 - v8, 0xb3c) and light (s4-s6).
pub const SHADOW_POINT: [u8; 3] = [45, 2, 4];
pub const SHADOW_LIGHT: [u8; 3] = [0, 1, 2];
pub const SHADOW_TMAX: u8 = 22;
pub const SHADOW_STEP: u8 = 8;
pub const SHADOW_MAIN_TMAX: u8 = 46;
pub const SHADOW_MAIN_LIGHT: [u8; 3] = [4, 5, 6];
/// The shadow trace's hit (v7: not 0 for a hit).
pub const SHADOW_HIT: u8 = 7;

/// The gather's registers: the cell's point `p` (v9, v8, v10: x, y, z),
/// the ray's direction (v7, v6, v5), the first trace's TMax (v19: the
/// cell's distance x 1.1, 0x638-0x668), `|p|^2` (v30, 0x8d0-0x8e4); the
/// second trace's origin `p + 0.9 TMax d` (v29, v30, v20, 0x27e8-0x27f8),
/// its TMax (v18) and `|p'|^2` (v36, 0x280c-0x2834); the sphere's radius
/// (s24, `cb 0x7c8`).
pub const GATHER_POINT: [u8; 3] = [9, 8, 10];
pub const GATHER_DIRECTION: [u8; 3] = [7, 6, 5];
pub const GATHER_TMAX: u8 = 19;
pub const GATHER_REACH: u8 = 30;
pub const GATHER_AGAIN_POINT: [u8; 3] = [29, 30, 20];
pub const GATHER_AGAIN_TMAX: u8 = 18;
pub const GATHER_AGAIN_REACH: u8 = 36;
pub const GATHER_RADIUS: u8 = 24;
const GATHER_READS: &[u8] = &[9, 8, 10, 7, 6, 5, 19];
const GATHER_PAIR_READS: &[u8] = &[9, 8, 10, 7, 6, 5, 19, 30];
const GATHER_AGAIN_READS: &[u8] = &[29, 30, 20, 7, 6, 5, 18];
const GATHER_PAIR_AGAIN_READS: &[u8] = &[29, 30, 20, 7, 6, 5, 18, 36];
const GATHER_FAR_READS: &[u8] = &[9, 8, 10, 7, 6, 5];

/// The six regions of the irradiance cache's gather (see the module
/// notes), each with the VGPRs its post-block leaves (0x1860-0x1b24,
/// 0x2510-0x27b4, 0x8ec8-0x9198, 0x3440-0x36ec, 0x5b50-0x5e24; L7's
/// trackers at 0x77d0).
pub fn gather_regions() -> Vec<Region> {
    use Out::*;
    vec![
        Region {
            query: Query::GatherField,
            entry: 0x7c0,
            exit: 0x1b24,
            holes: &[(0x89c, 0xd78)],
            materials: &[0x1464, 0x14bc],
            vectors: GATHER_READS,
            scalars: &[],
            outs: &[
                (11, Id9),
                (15, Surface),
                (16, GatherId8),
                (17, Translucent),
                (20, MissFlag),
                (21, GatherT),
                (22, GatherGeometry),
                (24, GatherPrimitive),
                (25, GatherIndex),
                (26, BaryY),
                (27, GatherFront),
                (28, BaryX),
                (31, HitGroup),
            ],
            // (0x1b24 restores EXEC from s21, saved at 0x740)
            exec_copy: None,
        },
        Region {
            query: Query::GatherMain,
            entry: 0xa24,
            exit: 0x27b4,
            holes: &[(0xaf0, 0x1b30)],
            materials: &[0x2220, 0x227c],
            vectors: GATHER_READS,
            scalars: &[],
            outs: &[
                (11, Id9),
                (20, MissFlag),
                (21, GatherT),
                (22, GatherGeometry),
                (23, Hit),
                (24, GatherPrimitive),
                (25, GatherIndex),
                (26, BaryY),
                (27, GatherFront),
                (28, BaryX),
                (31, HitGroup),
            ],
            // (0x27b4 restores EXEC from s21, saved at 0x9ac)
            exec_copy: None,
        },
        Region {
            query: Query::GatherPair,
            entry: 0xc2c,
            exit: 0x9198,
            holes: &[(0xd10, 0x4568), (0x5170, 0x84e8)],
            materials: &[0x4c44, 0x4c9c],
            vectors: GATHER_PAIR_READS,
            scalars: &[GATHER_RADIUS],
            outs: &[
                (11, Id9),
                (15, Surface),
                (16, GatherId8),
                (17, Translucent),
                (20, MissFlag),
                (21, GatherT),
                (22, GatherGeometry),
                (23, FromL3),
                (24, GatherPrimitive),
                (25, GatherIndex),
                (26, BaryY),
                (27, GatherFront),
                (28, BaryX),
                (31, HitGroup),
            ],
            // (0x9198 restores EXEC from s25, saved at 0xba8)
            exec_copy: None,
        },
        Region {
            query: Query::GatherMainOn,
            entry: 0x29a4,
            exit: 0x36ec,
            holes: &[],
            materials: &[0x3150, 0x31ac],
            vectors: GATHER_AGAIN_READS,
            scalars: &[],
            outs: &[
                (21, GatherT),
                (22, GatherGeometry),
                (23, Hit),
                (24, GatherPrimitive),
                (25, GatherIndex),
                (26, BaryY),
                (27, GatherFront),
                (28, BaryX),
                (31, HitGroup),
                (33, MissFlag),
                (34, Id9),
            ],
            // (0x36ec restores EXEC from s26, saved at 0x287c)
            exec_copy: None,
        },
        Region {
            query: Query::GatherPairOn,
            entry: 0x3890,
            exit: 0x5e24,
            holes: &[(0x4568, 0x5170)],
            materials: &[0x4044, 0x409c],
            vectors: GATHER_PAIR_AGAIN_READS,
            scalars: &[GATHER_RADIUS],
            outs: &[
                (21, GatherT),
                (22, GatherGeometry),
                (23, FromL3),
                (24, GatherPrimitive),
                (25, GatherIndex),
                (26, BaryY),
                (27, GatherFront),
                (28, BaryX),
                (31, HitGroup),
                (32, Surface),
                (33, MissFlag),
                (34, Id9),
                (35, Translucent),
                (37, GatherId8),
            ],
            // (0x5e24 restores EXEC from s23, saved at 0x27e4)
            exec_copy: None,
        },
        Region {
            query: Query::GatherFar,
            entry: 0x6f90,
            exit: 0x77d0,
            holes: &[],
            materials: &[],
            vectors: GATHER_FAR_READS,
            scalars: &[],
            outs: &[(29, Status), (18, T), (19, FrontT), (48, Zero)],
            // 0x77d0 restores EXEC from s21, saved at 0x700c.
            exec_copy: Some(21),
        },
    ]
}

/// The four regions of the probe tracer.
pub fn probe_regions() -> [Region; 4] {
    use Out::*;
    [
        Region {
            query: Query::Near,
            entry: 0x7bc,
            exit: 0x147c,
            holes: &[],
            materials: &[0xf98],
            vectors: NEAR_READS,
            scalars: &[],
            outs: &[
                (15, Id9),
                (18, Geometry),
                (19, InstanceIndex),
                (39, HitGroup),
                (22, Primitive),
                (23, BiasedT),
                (24, FrontFace),
                (25, BaryX),
                (20, BaryY),
                (26, Hit),
                (21, Hit),
            ],
            exec_copy: None,
        },
        Region {
            query: Query::Field,
            entry: 0x1620,
            exit: 0x2ef0,
            holes: &[],
            materials: &[0x1e14],
            vectors: NEAR_READS,
            scalars: &[RADIUS],
            outs: &[
                (15, Id9),
                (17, Translucent),
                (18, Geometry),
                (19, InstanceIndex),
                (39, HitGroup),
                (22, Primitive),
                (23, BiasedT),
                (24, FrontFace),
                (25, BaryX),
                (20, BaryY),
                (26, Hit),
                (21, FromL3),
                (27, Id8),
                (29, Surface),
            ],
            exec_copy: None,
        },
        Region {
            query: Query::Far,
            entry: 0x2f38,
            exit: 0x3818,
            holes: &[],
            materials: &[],
            vectors: FAR_READS,
            scalars: &[],
            outs: &[(31, Status), (16, T), (28, FrontT), (49, Zero)],
            // 0x3818 restores EXEC from s23, saved at 0x2fd0.
            exec_copy: Some(23),
        },
        Region {
            query: Query::FarAgain,
            entry: 0x3940,
            exit: 0x4220,
            holes: &[],
            materials: &[],
            vectors: FAR_READS,
            scalars: &[],
            outs: &[(33, Status), (28, T), (30, FrontT), (51, Zero)],
            // 0x4220 restores EXEC from s17, saved at 0x39d8.
            exec_copy: Some(17),
        },
    ]
}

fn probe_regions_vec() -> Vec<Region> {
    probe_regions().to_vec()
}

/// The two regions of the irradiance cache's shadow trace (see the
/// module notes).
pub fn shadow_regions() -> Vec<Region> {
    use Out::*;
    vec![
        Region {
            query: Query::ShadowField,
            entry: 0x37c,
            exit: 0xb38,
            holes: &[],
            materials: &[],
            vectors: &SHADOW_POINT,
            scalars: &[SHADOW_LIGHT[0], SHADOW_LIGHT[1], SHADOW_LIGHT[2], SHADOW_TMAX],
            outs: &[(SHADOW_HIT, Hit)],
            // 0xb38 restores EXEC from s7, saved at 0x414.
            exec_copy: Some(7),
        },
        Region {
            query: Query::ShadowMain,
            entry: 0xb68,
            exit: 0x1340,
            holes: &[],
            materials: &[],
            vectors: &[SHADOW_POINT[0], SHADOW_POINT[1], SHADOW_POINT[2], SHADOW_STEP, SHADOW_MAIN_TMAX],
            scalars: &SHADOW_MAIN_LIGHT,
            outs: &[(SHADOW_HIT, Hit)],
            // 0x1340 restores EXEC from s22, saved at 0xb50 (before it).
            exec_copy: None,
        },
    ]
}

impl Region {
    /// Whether the instruction at `offset` is the region's: in `[entry,
    /// exit)` and in none of its holes.
    pub fn contains(&self, offset: usize) -> bool {
        (self.entry..self.exit).contains(&offset) && !self.holes.iter().any(|h| (h.0..h.1).contains(&offset))
    }

    /// The registers the stand-in reads: the ray, and the scalars.
    fn reads(&self) -> Vec<Reg> {
        let mut r: Vec<Reg> = self.vectors.iter().map(|&v| Reg::V(v)).collect();
        r.extend(self.scalars.iter().map(|&s| Reg::S(s)));
        r
    }

    fn hosted(&self) -> Hosted {
        let mut writes: Vec<Reg> = Vec::new();
        for &(v, _) in self.outs {
            if !writes.contains(&Reg::V(v)) {
                writes.push(Reg::V(v));
            }
        }
        Hosted {
            id: self.query as u8,
            entry: self.entry,
            exit: self.exit,
            holes: self.holes.to_vec(),
            kept: self.materials.to_vec(),
            reads: self.reads(),
            writes,
            exec_copies: self.exec_copy.into_iter().collect(),
        }
    }
}

/// The region of a stand-in's id.
pub fn region(id: u8) -> Option<Region> {
    PROGRAMS.iter().flat_map(|s| (s.regions)()).find(|r| r.query as u8 == id)
}

/// The title views of the probe tracer's [`TLAS_REGISTERS`]
/// ([`views`]).
pub fn tlas_views(native: &NativeProgram) -> Option<[(u8, u32); 3]> {
    let v = views(native, &PROBES_PROGRAM)?;
    Some([v[0], v[1], v[2]])
}

/// The title views of the top levels `s` traces: each one's root
/// parameter slot and dword in its table, from the program's layout, in
/// the order of `s.tlas`; `None` unless each is a table entry at the
/// dword the decode found.
pub fn views(native: &NativeProgram, s: &Spliced) -> Option<Vec<(u8, u32)>> {
    let mut out = Vec::with_capacity(s.tlas.len());
    for &(register, dword) in s.tlas {
        let rp = native
            .layout
            .iter()
            .find(|e| e.root == RootType::Table && e.base_register == register)?;
        if rp.table_offset_dwords != dword {
            return None;
        }
        out.push((rp.slot, rp.table_offset_dwords));
    }
    Some(out)
}

fn refuse(offset: usize, what: &'static str) -> ShaderError {
    ShaderError::Unsupported { offset, what }
}

/// The spliced program `s` with its regions replaced by their
/// stand-ins, after the checks of the module notes. `p` is the program as
/// built without them (`spill::build`).
pub fn build(native: &NativeProgram, p: &Program, s: &Spliced) -> Result<Program, ShaderError> {
    let regions = (s.regions)();
    fingerprint(native, s, &regions)?;
    if views(native, s).is_none() {
        return Err(refuse(0, "host ray tracing splice: the top levels are not the table entries decoded"));
    }
    let st = crate::structure::structure(p)?;
    for r in &regions {
        leaves(p, &st, r)?;
    }
    let hosted: Vec<Hosted> = regions.iter().map(Region::hosted).collect();
    crate::spill::build_hosted(native, &hosted)
}

/// The instructions the decode names, where it names them.
fn fingerprint(native: &NativeProgram, s: &Spliced, regions: &[Region]) -> Result<(), ShaderError> {
    let list = gfx10::decode(&native.patched_code())?;
    let name_at = |o: usize| {
        list.binary_search_by_key(&o, |i| i.offset)
            .ok()
            .and_then(|n| list[n].name())
    };
    let wrong = |o| refuse(o, "host ray tracing splice: the program is not the one decoded");
    // The exits restore EXEC; the node tests and the material loads.
    for r in regions {
        if name_at(r.exit) != Some("s_mov_b32") {
            return Err(wrong(r.exit));
        }
    }
    for &o in s.node_tests {
        if name_at(o) != Some("image_bvh64_intersect_ray") {
            return Err(wrong(o));
        }
    }
    for &(o, name) in s.named {
        if name_at(o) != Some(name) {
            return Err(wrong(o));
        }
    }
    // The material loads: dword 0 first, then dword 1 (offset 4), through
    // the program's material table.
    for r in regions {
        for (k, &o) in r.materials.iter().enumerate() {
            let n = list.binary_search_by_key(&o, |i| i.offset).map_err(|_| wrong(o))?;
            let inst = &list[n];
            let material = match inst.fields(false) {
                gfx10::Fields::Buffer {
                    rsrc: gfx10::Operand::Scalar { code, .. },
                    idxen: true,
                    offen: false,
                    offset,
                    ..
                } => code == s.rsrc && usize::from(offset) == 4 * k,
                _ => false,
            };
            if inst.name() != Some("buffer_load_dword") || !material || !r.contains(o) {
                return Err(wrong(o));
            }
        }
    }
    // No node test is left outside the regions.
    for inst in &list {
        let inside = regions.iter().any(|r| r.contains(inst.offset));
        if !inside && inst.name().is_some_and(|n| n.starts_with("image_bvh")) {
            return Err(wrong(inst.offset));
        }
    }
    Ok(())
}

/// Whether an instruction at `offset` is inside `r`.
fn inside(r: &Region, offset: usize) -> bool {
    r.contains(offset)
}

/// The lane condition under which instruction `i` of block `b` runs: its
/// block's reach and its guard (`structure`).
fn runs(st: &Structured, bools: &mut Bools, b: usize, i: usize) -> Bool {
    match st.guards[b][i] {
        Some(g) => bools.and(st.reach[b], g),
        None => st.reach[b],
    }
}

fn scalar(inst: &crate::ir::Inst) -> bool {
    matches!(inst.fields, gfx10::Fields::Sop { .. } | gfx10::Fields::Sopp { .. } | gfx10::Fields::Smem { .. })
}

/// The lanes that run region `r`: those of its first vector instruction,
/// with no EXEC write before it in the region.
fn region_lanes(p: &Program, st: &Structured, bools: &mut Bools, r: &Region) -> Option<Bool> {
    let mut sites: Vec<(usize, usize, usize)> = Vec::new();
    for (b, block) in p.blocks.iter().enumerate() {
        for (i, inst) in block.insts.iter().enumerate() {
            if inside(r, inst.machine.offset) {
                sites.push((inst.machine.offset, b, i));
            }
        }
    }
    sites.sort();
    for (_, b, i) in sites {
        let inst = &p.blocks[b].insts[i];
        if !scalar(inst) {
            return Some(runs(st, bools, b, i));
        }
        if inst.writes.iter().any(|w| w.0 == Reg::S(crate::ir::EXEC)) {
            return None;
        }
    }
    None
}

/// The registers whose value from inside region `r` the code after it
/// reads, for a lane that ran the region ([`escaping_at`]).
pub fn escaping(p: &Program, st: &Structured, r: &Region) -> Result<Vec<Reg>, &'static str> {
    escaping_at(p, st, r).map(|v| v.into_iter().map(|e| e.0).collect())
}

/// The registers whose value from inside region `r` the code after it
/// reads, in `p` as built without the splice (`st` its structure), for a
/// lane that ran the region, each with the offset of a read.
///
/// A value defined inside (an instruction's write, a join of a block
/// inside) holds the region's value in the region's lanes; a join outside
/// holds it where one of its incoming values does; a VGPR write outside
/// keeps it in the lanes it leaves alone. A register escapes where an
/// instruction outside reads such a value as an operand in a lane where
/// it holds the region's (a scalar instruction: in any). Lane conditions
/// are structurisation's (`Bools`); one too large to decide counts as one
/// that may hold. `Err` where the region's lanes are not known or the
/// conditions grew too large.
pub fn escaping_at(p: &Program, st: &Structured, r: &Region) -> Result<Vec<(Reg, usize)>, &'static str> {
    let all = program_of(r.query as u8).map_or_else(Vec::new, |s| (s.regions)());
    let others: Vec<Region> = all.into_iter().filter(|o| o.entry != r.entry).collect();
    // An instruction inside another region reads only what that region's
    // stand-in reads (the rest of it goes with the splice).
    let reads_after_splice = |offset: usize, reg: Reg| match others.iter().find(|o| inside(o, offset)) {
        Some(o) => o.reads().contains(&reg),
        None => true,
    };
    let mut bools = st.bools.clone();
    // The lanes that go from block `q` to block `b`.
    let edge = |bools: &mut Bools, q: usize, b: usize| match st.exits[q] {
        LaneExit::Branch { when, taken, not_taken } if taken != not_taken => {
            let w = if taken == b { when } else { bools.not(when) };
            bools.and(st.reach[q], w)
        }
        _ => st.reach[q],
    };
    let lanes = region_lanes(p, st, &mut bools, r).ok_or("the lanes of a hosted region")?;
    let phis_inside = |offset: usize| offset != r.entry && inside(r, offset);
    // Value -> the lanes where it holds the region's value.
    let mut held: HashMap<Value, Bool> = HashMap::new();
    for b in &p.blocks {
        if phis_inside(b.offset) {
            held.extend(b.phis.iter().map(|f| (f.value, lanes)));
        }
        for i in b.insts.iter().filter(|i| inside(r, i.machine.offset)) {
            held.extend(i.writes.iter().map(|w| (w.1, lanes)));
        }
    }
    let mut from: HashMap<Value, (usize, Value)> = HashMap::new();
    // The lanes of the instruction outside that wrote each value it holds
    // the region's in: a read under the same condition sees none of them
    // (`Bools::meet` alone can give up on such a pair as too large).
    let mut written_in: HashMap<Value, Bool> = HashMap::new();
    let mut add = |held: &mut HashMap<Value, Bool>, bools: &mut Bools, v: Value, c: Bool, why: (usize, Value)| -> bool {
        if c == Bool::FALSE {
            return false;
        }
        let was = held.get(&v).copied().unwrap_or(Bool::FALSE);
        let now = bools.or(was, c);
        if now == was {
            return false;
        }
        held.insert(v, now);
        from.entry(v).or_insert(why);
        true
    };
    for _round in 0..64 {
        let mut grew = false;
        for (b, block) in p.blocks.iter().enumerate() {
            if !phis_inside(block.offset) {
                for f in &block.phis {
                    for (a, &q) in f.args.iter().zip(&block.preds) {
                        if let Some(&c) = held.get(a) {
                            let e = edge(&mut bools, q, b);
                            let c = bools.and(c, e);
                            grew |= add(&mut held, &mut bools, f.value, c, (block.offset, *a));
                        }
                    }
                }
            }
            for (i, inst) in block.insts.iter().enumerate() {
                if inside(r, inst.machine.offset) {
                    continue;
                }
                for &(reg, v) in &inst.writes {
                    if !matches!(reg, Reg::V(_)) {
                        continue;
                    }
                    let Some(old) = inst.read(reg) else { continue };
                    let Some(&c) = held.get(&old) else { continue };
                    let run = runs(st, &mut bools, b, i);
                    written_in.insert(v, run);
                    let left = bools.not(run);
                    let c = bools.and(c, left);
                    grew |= add(&mut held, &mut bools, v, c, (inst.machine.offset, old));
                }
            }
        }
        if bools.overflowed() {
            return Err("lane conditions too large for a hosted region's check");
        }
        if !grew {
            let mut out: Vec<(Reg, usize)> = Vec::new();
            for (b, block) in p.blocks.iter().enumerate() {
                for (i, inst) in block.insts.iter().enumerate() {
                    if inside(r, inst.machine.offset) {
                        continue;
                    }
                    let operands = crate::ir::operand_reads(p, inst);
                    for &(reg, v) in &inst.reads {
                        let Some(&c) = held.get(&v) else { continue };
                        if !operands.contains(&reg)
                            || out.iter().any(|o| o.0 == reg)
                            || !reads_after_splice(inst.machine.offset, reg)
                        {
                            continue;
                        }
                        let run = runs(st, &mut bools, b, i);
                        if !scalar(inst) && written_in.get(&v) == Some(&run) {
                            continue;
                        }
                        if scalar(inst) || bools.meet(&[(c, true), (run, true)]) {
                            out.push((reg, inst.machine.offset));
                            // (diagnostics: the way the value came, joins and writes)
                            let why = std::env::var_os("VICTORY_SPLICE_WHY").is_some();
                            if cfg!(any(test, feature = "diagnostics")) && why {
                                let mut chain = vec![format!("{reg:?} read at {:#x}", inst.machine.offset)];
                                let mut at = v;
                                while let Some(&(o, prev)) = from.get(&at) {
                                    chain.push(format!("{o:#x}"));
                                    at = prev;
                                    if chain.len() > 40 {
                                        break;
                                    }
                                }
                                eprintln!("SPLICE-WHY {:#x}: {}", r.entry, chain.join(" <- "));
                            }
                        }
                    }
                }
            }
            if bools.overflowed() {
                return Err("lane conditions too large for a hosted region's check");
            }
            out.sort();
            return Ok(out);
        }
    }
    Err("lane conditions that do not settle in a hosted region's check")
}

/// Every register `r` leaves a value in for the code after it
/// ([`escaping`]) is one its stand-in writes or its EXEC copy, and the
/// stand-in writes no register the region does not.
fn leaves(p: &Program, st: &Structured, r: &Region) -> Result<(), ShaderError> {
    let written = written(r);
    let left = escaping(p, st, r).map_err(|what| refuse(r.entry, what))?;
    for reg in left {
        if !(written.contains(&reg) || r.exec_copy.is_some_and(|s| reg == Reg::S(s))) {
            return Err(refuse(r.entry, "host ray tracing splice: a region leaves a value it does not write"));
        }
    }
    let region_writes: HashSet<Reg> = p
        .blocks
        .iter()
        .flat_map(|b| &b.insts)
        .filter(|i| inside(r, i.machine.offset))
        .flat_map(|i| i.writes.iter().map(|w| w.0))
        .collect();
    if written.iter().chain(r.exec_copy.map(Reg::S).as_ref()).any(|reg| !region_writes.contains(reg)) {
        return Err(refuse(r.entry, "host ray tracing splice: a stand-in writes a register its region does not"));
    }
    Ok(())
}

/// The registers a hosted region's stand-in is given by the decode, for
/// tests and the report: the region's outputs.
pub fn written(r: &Region) -> Vec<Reg> {
    r.hosted().writes
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `VICTORY_HOST_RT_IC` is a list: `shadow` anywhere in it, in any case.
    #[test]
    fn the_ic_switch_is_a_list() {
        assert!(ic_names(Some("shadow"), "shadow"));
        assert!(ic_names(Some(" gather , Shadow"), "shadow"));
        assert!(!ic_names(Some("shadows"), "shadow"));
        assert!(!ic_names(Some(""), "shadow"));
        assert!(!ic_names(None, "shadow"));
    }

    /// The shadow trace is spliced only with the probe tracer's switch as
    /// well; the probe tracer with its own alone.
    #[test]
    fn the_shadow_trace_needs_both_switches() {
        let hash = |s: &str| u64::from_str_radix(s, 16).unwrap();
        let was = (TEST_PROBES.get(), TEST_IC_SHADOW.get());
        for (probes, shadow) in [(false, false), (true, false), (false, true), (true, true)] {
            TEST_PROBES.set(Some(probes));
            TEST_IC_SHADOW.set(Some(shadow));
            assert_eq!(spliced(hash(PROBES)).is_some(), probes);
            assert_eq!(spliced(hash(IC_SHADOW)).is_some(), probes && shadow);
            assert_eq!(spliced_named(IC_SHADOW).is_some(), probes && shadow);
            assert!(spliced(hash("b58eb3ca6ee46427")).is_none());
        }
        TEST_PROBES.set(was.0);
        TEST_IC_SHADOW.set(was.1);
    }

    /// Region ids are one program's each, views are the programs' in
    /// turn and fit the host's, and every region's stand-in writes what
    /// the decode gives it.
    #[test]
    fn regions_and_views_are_each_programs_own() {
        let mut ids = Vec::new();
        let mut next = 0u8;
        for s in PROGRAMS {
            assert_eq!(s.first_view, next, "{}", s.hash);
            next += s.tlas.len() as u8;
            for r in (s.regions)() {
                assert!(!ids.contains(&(r.query as u8)));
                ids.push(r.query as u8);
                assert!(std::ptr::eq(program_of(r.query as u8).unwrap(), s));
                assert_eq!(region(r.query as u8).unwrap().entry, r.entry);
                assert!(!written(&r).is_empty());
            }
        }
        assert_eq!(next, VIEWS);
        assert!(view_program(VIEWS).is_none());
        assert!(std::ptr::eq(view_program(2).unwrap(), &PROBES_PROGRAM));
        assert!(std::ptr::eq(view_program(3).unwrap(), &IC_SHADOW_PROGRAM));
        assert!(std::ptr::eq(view_program(4).unwrap(), &IC_SHADOW_PROGRAM));
        let shadow = shadow_regions();
        assert_eq!(written(&shadow[0]), [Reg::V(SHADOW_HIT)]);
        let regs = |v: &[u8], s: &[u8]| -> Vec<Reg> {
            v.iter().map(|&r| Reg::V(r)).chain(s.iter().map(|&r| Reg::S(r))).collect()
        };
        assert_eq!(shadow[0].hosted().reads, regs(&[45, 2, 4], &[0, 1, 2, 22]));
        assert_eq!(shadow[1].hosted().reads, regs(&[45, 2, 4, 8, 46], &[4, 5, 6]));
    }

    /// The probe tracer's stand-ins read what they read before the
    /// regions were given their reads one by one.
    #[test]
    fn the_probe_tracers_reads_are_as_before() {
        let ray: Vec<Reg> = ORIGIN.iter().chain(&DIRECTION).map(|&v| Reg::V(v)).collect();
        for r in probe_regions() {
            let mut want = ray.clone();
            if matches!(r.query, Query::Near | Query::Field) {
                want.push(Reg::V(TMAX));
            }
            want.extend(r.scalars.iter().map(|&s| Reg::S(s)));
            assert_eq!(r.hosted().reads, want, "{:?}", r.query);
        }
    }
}
