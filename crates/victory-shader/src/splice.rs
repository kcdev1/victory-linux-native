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
//! With `VICTORY_HOST_RT_REFLECT=shadows` as well (off by default; only
//! with `VICTORY_HOST_RT=probes`): the reflections' sun shadow trace
//! `0873f80dd84a3c5c` (`sr_tracing:CS_RaytraceShadows_Mixed`), its three
//! traversal regions ([`reflect_shadow_regions`]). One reflection ray a
//! lane: from the point `p` (v4, v5, v6) its ray reached (the pixel's
//! position plus the ray's direction times the distance in its record,
//! 0x3fc-0x454) toward the sun, `d = 0 - L` (v9, v10, v11; `L` the dwordx4
//! at 0x110 of the buffer at table dword 0, 0x604-0x620), TMin 0.01 times
//! that distance (v7, 0x5e4; a triangle nearer is left: 0xc80, 0x14d0,
//! 0x1c10), TMax the root constant's dword 2 as a float (v8, 0x5ec). The
//! loops are the irradiance cache shadow trace's template, instruction for
//! instruction but for the instance mask, the cull sign and TMin: every
//! triangle opaque (no flag or material is read), the first one accepted
//! ends the walk (v33, v29 = 0: 0xca0, 0x14f0, 0x1c30), procedural nodes
//! skipped:
//!
//! | region | offsets | query | top level |
//! |---|---|---|---|
//! | RS1, root constant dword 3 not 0 | `[0x62c, 0xde0)` | no culling (0xbe8: `* 0`), instance mask 0x80 (`inst+48 >> 31`, 0xa78) | t354 (table dword 32) |
//! | RS2, root constant dword 3 is 0 | `[0xe90, 0x1630)` | back faces culled (0x1438: `* 1`), instance mask 0x40 (0x12c8) | t355 (table dword 8) |
//! | RS3, RS1's misses outside the near field (v14 not -1) | `[0xe00, 0xe90)` `[0x1658, 0x1d70)` | as RS2 (0x1b78, 0x19f8) | t355 |
//!
//! A hit leaves v15 (RS1) or v14 (RS2, RS3) not 0 (the title's triangle
//! node pointer; here 1), a miss 0; the title's code after them
//! (0x1d74-0x1e24) tests only that and sets bit 15 of the ray's record in
//! u40 for a ray whose point the sun does not reach. (credit: the template
//! reading is the one of this file's shadow trace; mandy's docs/bvh.md and
//! ReVIctory's docs/fork-ray-tracing.md name the family's passes.)
//!
//! The reflections' ray tracer itself, `6d7fe7745ab9c6d8`
//! (`sr_tracing:CS_RaytraceVBuffer_RayBinning_ShaderBinning_Mixed_WithFar`,
//! [`REFLECT_RAYS`]), is spliced whole with `VICTORY_HOST_RT_REFLECT=
//! rays-lane` (off by default; only with `VICTORY_HOST_RT=probes`): its
//! seven loops, views 19-21 ([`reflect::RAYS_PROGRAM`], the notes of
//! [`reflect`]; loops 3, 4 and 6's template B alpha test as kept code
//! too). Before
//! that it was NOT spliced, nor is its twin `41d9434155880e8a`
//! ([`REFLECT_RAYS_TWIN`]: the same family, two near loops of the same
//! template, 0xd9c and 0x255c, and a third, 0x4f8c), for two reasons; the
//! second holds whatever is done about the first.
//!
//! First, six of its seven loops (node tests 0xdf4, 0x278c, 0x3a84,
//! 0x5324, 0x6504, 0x7c34) run an alpha test inside the loop for a
//! candidate whose instance has bit 23 of its id (0x13c4): the triangle's
//! three indices through the meshlet index buffer and its texture
//! coordinates through the vertex buffer, both views picked from the heap
//! by the material's record (`t339[m]` dwords 3, 4; the per-lane descriptor
//! loops 0x1500-0x1744), a sample of the material's texture (dword 13) at a
//! level from the ray's cone (0x1a30) and `alpha >= 0.1`, with a budget of
//! rejections per ray (v26 against v19, 0x1398; a rejection of a kind-3
//! surface adds the whole budget, 0x1a4c) past which candidates are taken
//! untested. That is the test of loops 1, 2 and 5 (0xdf4, 0x278c, 0x6504:
//! `v_cmpx_lt_u32 exec, v26|v34, v19` before it, `0.1 <= alpha` after the
//! sample 0x1a30, 0x3500, 0x7150); loops 3, 4 and 6 (0x3a84, 0x5324,
//! 0x7c34) run another: no lane leaves at the budget (`v_cmp_ge_u32 vcc,
//! v34, v19`, 0x3f48, kept as a mask), the bound is `t339[m]` dword 21
//! (offset 84, 0x3f88) and not 0.1 (`v_cmp_ge_f32` 0x4558, 0x5e18,
//! 0x8720), and a rejection adds 1 to v34 (`v_add_co_ci_u32 .., 0, v34,
//! vcc`). `emit/reflect_alpha_tests.rs` runs loop 1's test of the title's code on
//! 32 lanes against its reference written out, in both forms (each lane's
//! own views; the console's three values for the wave), bit for bit; the
//! forms agree wherever the condition below holds. Unlike the distant sun
//! trace's (`sun`), whose kept alpha test
//! is straight-line code, this one has EXEC-masked branches (the geometry
//! lookup 0x1474-0x14e0, the three coordinate formats 0x17c4-0x18a0) and
//! ten descriptor loops (`s_andn2_wrexec_b32` back edges) inside it,
//! which the kept-instruction runner refuses. And three values are the
//! wave's, not the lane's (`emit/splice_reflect_tests.rs`, "reads values
//! for the wave", checks them in all six): the vertex buffer's
//! view (`t339[m]` dword 4 times 32) is read once for the wave with no
//! loop (0x1768, `v_readfirstlane_b32`: every active lane reads the
//! coordinates through the first lane's buffer, header at offset 12
//! included); and two of the four loops over the texture's descriptor
//! (`t339[m]` dword 13 times 32, `s_load_dwordx8`) write a scalar in each
//! turn that the code after the loop reads, so every lane takes the LAST
//! turn's: `s_bfe_u32` of the descriptor's dword 2 bits 14-29 (its height
//! less 1, 0x195c; `+ 1` at 0x1974) and of its dword 3 bits 12-15 (its
//! base level, 0x1994), both in the level clamp `min(w, h) >> base` of
//! the sample's level (0x19ac-0x19f8; the width, 0x191c, is the lane's
//! own). Which lanes meet an alpha-tested candidate together is the
//! console's walk's, so no host walk can be the console's unless those
//! values cannot differ between lanes. The exact condition, which a host
//! can check per dispatch: every material an alpha-tested candidate can
//! have (`m` = instance contribution low 14 bits + geometry index, for
//! every instance of views 19-21 whose ID has bit 23) has the same
//! `t339[m]` dword 4, and the image descriptors its dword 13 names in the
//! view heap have the same dword 2 bits 14-29 and dword 3 bits 12-15. A
//! dispatch where that fails must keep the title's own path. (The twin
//! reads more for the wave: the meshlet header's place, 0x1620, from the
//! first lane's index view, and the vertex header's fields, 0x186c-0x18ac:
//! it also needs every such material on one index buffer view.)
//!
//! Second, after the near loops four post-blocks (0x1dc8, 0x4968, 0x7554,
//! 0x8bb4; the twin's 0x1f0c, 0x35c8) form the hit's geometric normal from
//! the hit triangle's node: its slot byte (node dword 15, the table
//! `0x43312210`), its three vertices (`global_load_dwordx3` at node + 12
//! times the slot), the bottom level's dword at +60 (per-axis exponent
//! scale, bits 24-29 an orientation from the program's constants,
//! `s_getpc_b64` + 0xb55c), then the instance node's matrix (+0, +16, +32)
//! and the face's sign. A DXR 1.1 ray query gives no triangle's vertices
//! (position fetch is not in DXIL nor reachable through dxil-spirv). With
//! `VICTORY_HOST_RT_GEORECORD=1` the host now keeps a geometry record per
//! top level (`crate::georecord`), bound as `t<SLOT_GEORECORD + j>` beside
//! views 19-21, and `emit/hosted_normal.rs` is the stand-in of these four
//! blocks (and the twin's two) through it: the title's arithmetic, checked
//! bit for bit against each block's own instructions run on numbers
//! (`emit/hosted_normal_tests.rs`). Exact where the console's bottom level
//! is not turned (its +60 word's bits 24-29 are 0; the record gives 0: no
//! console bottom level exists to read the word from), and its scales are
//! powers of two that leave its coordinates exact. The first reason is
//! answered for template A in the per-lane form (`VICTORY_HOST_RT_REFLECT=
//! rays-lane`, not spliced yet): [`reflect`] keeps the test of loops 1, 2
//! and 5 as the title's instructions, which the lowering runs per
//! candidate (`emit/hosted_reflect.rs`: predication for the masked
//! branches, each lane's own descriptors, the node reads given from the
//! candidate, the budget carried), checked on numbers against
//! `title_alpha`'s per-lane form in all three (`emit/reflect_alpha_tests.rs`).
//! The far field's loop (0xa5a4, no alpha test) alone would light rays the
//! near loops still miss, so it is left too.
//! (`emit/splice_reflect_tests.rs` checks these facts on the containers.)
//!
//! Loops 1, 2, 5 and the far loop are decoded (regions, rays, candidates,
//! post-blocks) in the notes of [`reflect`]. What loop 1's candidate code
//! keeps beyond the committed hit, read from its instructions
//! (0x1264-0x1ac0): with `m` = the instance's word at +52 (low 24 bits) plus the
//! geometry index and `f = t339[m]` dword 0, a triangle the ray meets at
//! `t` (v52) is
//! - `f & 0x1000` or `f & 0x800`: passed (v64 = 0);
//! - `f & 0x3c000`: passed, v36 = `t` where `t < v36` (the nearest such
//!   surface; the test of 0x20000 at 0x1334 narrows EXEC with nothing
//!   under it before 0x1338 puts it back);
//! - else bit 9 of `f`: passed, and where `t < v34` v34 = `t`, v40 = the
//!   instance's +48 word `& 0x3ff` (its ID's low 10 bits);
//! - else taken (v64 = -1), through the alpha test first where v28 is -1
//!   (0x1374-0x1384).
//!
//! A taken candidate (0x1a8c-0x1ac0) becomes the committed hit: v22 = `t`
//! (the walk's TMax from then on), v29, v30 = its barycentrics (v60, v61),
//! v31 = v62 (0x11a4-0x11ac: 0xfe or 0xff by the sign of the hit's
//! denominator, xor bit 1 of the instance's flags, the +52 word's top
//! byte: the face it was met from), v32 = the triangle
//! node's pointer (v25), v37 = the instance node's (v35). The ray's budget
//! of alpha rejections is v26. A splice of loop 1 thus carries v22, v26,
//! v29-v32, v34, v36, v37 and v40 across candidates (v32 and v37 as the
//! post-blocks read them: through the geometry record, `crate::georecord`).
//!
//! The triangle node's primitive field the alpha test reads (+52 + 4 slot,
//! 0x14d8) is an index into a table of per-triangle records in the
//! material's index view (`t339[m]` dword 3): the record at `((h0 << 4) &
//! 0x1ffff0 | 12) + 4 prim` (h0 the view's first dword, 0x1538-0x1578)
//! names the triangle's meshlet and its three corners. The host's
//! `CandidatePrimitiveIndex` is the triangle's place in the build's input
//! (`georecord`: the geometry's index buffer, in order); the two agree only
//! if the console's builder numbers triangles in input order and the
//! material's record table follows the same order. Nothing in this program
//! says so; it is not checked offline.
//!
//! The splice is checked against the program before it is made: the
//! instructions named at the region edges, node tests and material loads
//! are where the decode says; nothing outside a region branches into it;
//! the title views are the table entries named; and every register whose
//! value a region leaves for the code after it, in a lane that ran the
//! region ([`escaping`], by the lane conditions of structurisation), is
//! one the stand-in writes or its EXEC copy. Anything else refuses the
//! program.
//!
//! The other gathers (`VICTORY_HOST_RT_GATHERS`, a list as
//! `VICTORY_HOST_RT_IC` is; off by default; only with
//! `VICTORY_HOST_RT=probes`): see [`PRIMARY_GATHER_PROGRAM`] (`primary`)
//! and [`ALPHA_GATHER_PROGRAM`] (`alpha`) at the end of this file.
//!
//! With `VICTORY_HOST_RT_LAMPS=shadows` or `laser` as well (off by default;
//! only with `VICTORY_HOST_RT=probes`): the lamp shadow tracer
//! `559d9f0184e15fe3` and the laser's `32ed072b9f845048`, whose walk is a
//! wave's and not the template ([`lamps`]).
//!
//! With `VICTORY_HOST_RT_WALKS=upsample`, `leak` or `leakup` as well (off
//! by default; only with `VICTORY_HOST_RT=probes`): the distant sun
//! family's temporal upsample trace `17829ac71aab4e8d`, its leak plug trace
//! `e8c962358d862e3f` and leak plug upsample trace `afeea48bbb9913ad`,
//! whose walks are the sun trace's kind, and the leak plugs' far walks
//! ([`walks`]).

pub mod lamps;
pub mod walks;
/// The particle collision tracer: not spliced; why, and its walk.
pub mod particles;

use crate::ShaderError;
use crate::gfx10;
use crate::ir::{Hosted, Program, Reg, Value};
use crate::native::{NativeProgram, RootType};
use crate::structure::{Bool, Bools, LaneExit, Structured};
use std::collections::{HashMap, HashSet};

/// The distant sun shadow tracers (`VICTORY_HOST_RT_SUN`): their walks,
/// their regions and their checks.
#[path = "splice_sun.rs"]
pub mod sun;

/// The reflection tracer's in-loop alpha test as kept code: what a
/// stand-in runs of it per candidate (`VICTORY_HOST_RT_REFLECT=rays-lane`).
#[path = "splice_reflect.rs"]
pub mod reflect;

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

/// The reflections' sun shadow trace, spliced with
/// `VICTORY_HOST_RT_REFLECT=shadows` ([`reflect_shadows_on`]).
pub const REFLECT_SHADOWS: &str = "0873f80dd84a3c5c";
/// The reflections' ray tracer: spliced whole with `rays-lane`
/// ([`reflect::RAYS_PROGRAM`]); the host's reflection stand-in steps aside
/// only for this program spliced whole ([`reflect::WHOLE`]).
pub const REFLECT_RAYS: &str = "6d7fe7745ab9c6d8";
/// Its twin (`sr_tracing:CS_RaytraceVBuffer_RayBinning_ShaderBinning_Mixed`,
/// without `_WithFar` in the archive's name; three loops): not spliced, for
/// the same reasons.
pub const REFLECT_RAYS_TWIN: &str = "41d9434155880e8a";

/// The reflections' sun shadow trace: views 13 (t355, RS2 and RS3) and 14
/// (t354, RS1).
pub static REFLECT_SHADOWS_PROGRAM: Spliced = Spliced {
    hash: REFLECT_SHADOWS,
    tlas: &[(355, 8), (354, 32)],
    first_view: 13,
    node_tests: &[0x930, 0x1180, 0x18b0],
    // TMin, TMax and the direction, computed before the regions.
    named: &[
        (0x5e4, "v_mul_legacy_f32"),
        (0x5ec, "v_cvt_f32_u32"),
        (0x610, "v_sub_f32"),
        (0x618, "v_sub_f32"),
        (0x620, "v_sub_f32"),
    ],
    rsrc: 0,
    regions: reflect_shadow_regions,
};

/// Every program the splice knows.
pub static PROGRAMS: [&Spliced; 13] = [
    &PROBES_PROGRAM,
    &IC_SHADOW_PROGRAM,
    &IC_GATHER_PROGRAM,
    &PRIMARY_GATHER_PROGRAM,
    &ALPHA_GATHER_PROGRAM,
    &REFLECT_SHADOWS_PROGRAM,
    // (`VICTORY_HOST_RT_LAMPS`: views 15 and 16, `lamps::FIRST_VIEW`)
    &lamps::LAMP_SHADOWS_PROGRAM,
    &lamps::LASER_PROGRAM,
    // (`VICTORY_HOST_RT_SUN`: views 17 and 18)
    &sun::TRACE_PROGRAM,
    // (`VICTORY_HOST_RT_REFLECT=rays-lane`: views 19-21, `REFLECT_VIEWS`)
    &reflect::RAYS_PROGRAM,
    // (`VICTORY_HOST_RT_WALKS`: views 24 and 25, `walks::VIEWS`)
    &walks::UPSAMPLE_PROGRAM,
    // (views 26-28)
    &walks::LEAK_PROGRAM,
    // (views 29-31)
    &walks::LEAK_UPSAMPLE_PROGRAM,
];

/// The views (`k` of `t<SLOT_TLAS + k>`) every spliced program uses.
pub const VIEWS: u8 = walks::VIEWS.1;

/// Views kept for programs spliced on other branches (the particles'
/// 22-23), whose merge fills them; the reflections' tracer's 19-21
/// ([`REFLECT_VIEWS`]) are its own ([`reflect::RAYS_PROGRAM`]).
pub const VIEWS_ELSEWHERE: std::ops::Range<u8> = 19..24;

/// The reflection tracer's views (of [`VIEWS_ELSEWHERE`]), which its
/// geometry records are bound beside (`emit::shader::SLOT_GEORECORD`).
pub const REFLECT_VIEWS: std::ops::Range<u8> = 19..22;
const _: () = assert!(REFLECT_VIEWS.start >= VIEWS_ELSEWHERE.start && REFLECT_VIEWS.end <= VIEWS_ELSEWHERE.end);

/// Whether `s` is spliced in this process: the probe tracer with
/// [`probes_on`], the shadow trace with [`ic_shadow_on`], the gather with
/// [`ic_gather_on`].
pub fn on(s: &Spliced) -> bool {
    if std::ptr::eq(s, &IC_SHADOW_PROGRAM) {
        ic_shadow_on()
    } else if std::ptr::eq(s, &IC_GATHER_PROGRAM) {
        ic_gather_on()
    } else if std::ptr::eq(s, &PRIMARY_GATHER_PROGRAM) {
        primary_gather_on()
    } else if std::ptr::eq(s, &ALPHA_GATHER_PROGRAM) {
        alpha_gather_on()
    } else if std::ptr::eq(s, &REFLECT_SHADOWS_PROGRAM) {
        reflect_shadows_on()
    } else if lamps::ours(s) {
        lamps::on(s)
    } else if sun::owns(s) {
        sun::on(s)
    } else if walks::owns(s) {
        walks::on(s)
    } else if std::ptr::eq(s, &reflect::RAYS_PROGRAM) {
        reflect::rays_on()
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

/// `VICTORY_HOST_RT_REFLECT`, a comma-separated list as
/// `VICTORY_HOST_RT_IC` is: with `shadows` in it (and [`probes_on`]) the
/// reflections' sun shadow trace is spliced too
/// ([`REFLECT_SHADOWS_PROGRAM`]). Off by default; part of the shader cache
/// key.
pub fn reflect_shadows_on() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_REFLECT_SHADOWS.get() {
        return on && probes_on();
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    probes_on() && *ON.get_or_init(|| ic_names(std::env::var("VICTORY_HOST_RT_REFLECT").ok().as_deref(), REFLECT_SHADOWS_NAME))
}

/// `VICTORY_HOST_RT_REFLECT`'s entry for the sun shadow trace.
pub const REFLECT_SHADOWS_NAME: &str = "shadows";

#[cfg(test)]
thread_local! {
    pub(crate) static TEST_REFLECT_SHADOWS: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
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
    pub(crate) static TEST_PRIMARY_GATHER: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    pub(crate) static TEST_ALPHA_GATHER: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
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
    /// The primary gather's regions ([`primary_gather_regions`]), each the
    /// irradiance cache gather's of the same name ([`Query::as_gather`]).
    /// (Numbered from 40 on, apart from the other families'.)
    PrimaryField = 40,
    PrimaryMain = 41,
    PrimaryPair = 42,
    PrimaryMainOn = 43,
    PrimaryPairOn = 44,
    PrimaryFar = 45,
    /// The alpha gather's regions ([`alpha_gather_regions`]): A1 and A2
    /// each the irradiance cache gather's G2 and G58 ([`Query::as_gather`])
    /// with instance mask 0x48, A4 the ray up of its own. (Numbered from 50
    /// on.)
    AlphaMain = 50,
    AlphaPair = 51,
    AlphaUp = 52,
    /// The reflections' sun shadow trace's RS1: on t354 from the ray's
    /// point toward the sun, any hit. (Numbered from 60 on, apart from the
    /// gathers'.)
    ReflectShadowField = 60,
    /// RS2: on t355, back faces culled, any hit.
    ReflectShadowMain = 61,
    /// RS3: as RS2, for RS1's misses.
    ReflectShadowMainOn = 62,
    /// The lamp shadow tracer's walk ([`lamps`]): on t353 toward the lamp,
    /// any hit. (Ids from 70 on: the other families' are below.)
    LampShadow = 70,
    /// The laser's walk ([`lamps`]): on t354 along the laser, the nearest
    /// hit.
    Laser = 71,
    /// The distant sun trace's walk A (`sun::TRACE_WALKS`): on t355, any
    /// hit, and whether its surface moves.
    SunNear = 13,
    /// Its walk B, for A's misses: on t356, any hit and its distance.
    SunMain = 14,
    /// Its walk C: as A, for the second sample.
    SunNearAgain = 15,
    /// Its walk D: as B, for C's misses.
    SunMainAgain = 16,
    /// The sun family's temporal upsample trace's walk U1 (`walks`): as
    /// the sun trace's A. (Ids from 100 on: the other families' are below.)
    SunUpNear = 100,
    /// Its walk U2, for U1's misses: as the sun trace's B.
    SunUpMain = 101,
    /// The sun family's leak plug trace's far walk L0 (`walks`): on t357,
    /// opaque triangles only, any hit within 20.
    LeakFar = 102,
    /// Its walks L1-L4: as the sun trace's A, B, C, D.
    LeakNear = 103,
    LeakMain = 104,
    LeakNearAgain = 105,
    LeakMainAgain = 106,
    /// The sun family's leak plug upsample trace's far walk F0 and its walks
    /// F1, F2 (`walks`): as the leak plug's L0 and the upsample's U1, U2.
    LeakUpFar = 107,
    LeakUpNear = 108,
    LeakUpMain = 109,
    /// The reflection tracer's loop 1 (`reflect`, `VICTORY_HOST_RT_REFLECT=
    /// rays-lane`): on t355 for a ray from outside the sphere, its
    /// candidate code (alpha test kept) and its post-blocks. (Ids from 80
    /// on: the other families' are apart.)
    ReflectNear = 80,
    /// Its loops 2 and 5: loop 2 on t354 for a ray from inside the sphere;
    /// for its misses the sphere step and loop 5 on t355; the post-blocks.
    ReflectPair = 81,
    /// Its far loop (0xa5a4) on t356.
    ReflectFar = 82,
    /// Its second half's loop 3 (0x3a84, template B): on t355 for a ray
    /// from outside the sphere, its candidate code and post-blocks.
    ReflectNear2 = 83,
    /// Its second half's loops 4 and 6 (0x5324, 0x7c34, template B): loop
    /// 4 on t354 from inside the sphere; for its misses the sphere step and
    /// loop 6 on t355; the post-blocks.
    ReflectPair2 = 84,
}

impl Query {
    /// The regions of the reflections' sun shadow trace.
    pub fn reflect_shadows(self) -> bool {
        matches!(self, Query::ReflectShadowField | Query::ReflectShadowMain | Query::ReflectShadowMainOn)
    }

    /// The gather's regions with the post-block of L1-L6 and L8.
    pub fn gathers_near(self) -> bool {
        matches!(self, Query::GatherField | Query::GatherMain | Query::GatherPair | Query::GatherMainOn | Query::GatherPairOn)
    }

    /// For a region of a gather (the irradiance cache's or one with the
    /// same traversal template: [`PRIMARY_GATHER_PROGRAM`]), the irradiance
    /// cache gather's region whose loops, candidate code and post-block it
    /// has (itself for its own); `None` for any other region.
    pub fn as_gather(self) -> Option<Query> {
        Some(match self {
            Query::GatherField | Query::PrimaryField => Query::GatherField,
            Query::GatherMain | Query::PrimaryMain | Query::AlphaMain => Query::GatherMain,
            Query::GatherPair | Query::PrimaryPair | Query::AlphaPair => Query::GatherPair,
            Query::GatherMainOn | Query::PrimaryMainOn => Query::GatherMainOn,
            Query::GatherPairOn | Query::PrimaryPairOn => Query::GatherPairOn,
            Query::GatherFar | Query::PrimaryFar => Query::GatherFar,
            _ => return None,
        })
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
    /// The alpha gather's ([`alpha_gather_regions`]): 1 on a hit or a miss
    /// with a back surface (`10000 > tB`), else 0.
    Found,
    /// The alpha gather's: [`Out::GatherId8`] shifted left by 10 and
    /// masked with 0x1fc00 (0x2c4c-0x2c68).
    GatherId8Packed,
    /// The distant sun trace (`sun`): -1 on a hit, else 0.
    SunHit,
    /// 1 on a hit whose surface moves (`sun::Post`), else 0.
    SunMoving,
    /// On a hit `CommittedRayT`, on a miss the ray's TMax as it was.
    SunT,
    /// The reflection tracer's (`reflect`): on a hit `step + (0 + t)` (the
    /// sphere step of a second query's hit, none for a first's), on a miss
    /// -1.0.
    ReflectT,
    /// The hit's geometric normal in world space, the face's sign in
    /// (`emit/hosted_normal.rs`; 0 on a miss or where the geometry record
    /// does not serve the hit).
    NormalX,
    NormalY,
    NormalZ,
    /// The far loop's (0xaab8-0xab44): on a hit 1 where `(s2 + d > tF &&
    /// d - s2 < t) || (t < tF && t >= d - s3)` (`d` v36, `s2`, `s3`
    /// `cb[0x2d0]`, `tF` the nearest front face), else 0; 0 on a miss.
    FarFlag,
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

/// The reflections' sun shadow trace's registers: the point its ray
/// reached (v4, v5, v6), the direction toward the sun (v9, v10, v11),
/// TMin (v7) and TMax (v8; RS1 walks with its copy v18, 0x668).
pub const REFLECT_SHADOW_POINT: [u8; 3] = [4, 5, 6];
pub const REFLECT_SHADOW_DIRECTION: [u8; 3] = [9, 10, 11];
pub const REFLECT_SHADOW_TMIN: u8 = 7;
pub const REFLECT_SHADOW_TMAX: u8 = 8;
/// Its hit (not 0 for a hit): RS1's (v15), RS2's and RS3's (v14).
pub const REFLECT_SHADOW_FIELD_HIT: u8 = 15;
pub const REFLECT_SHADOW_HIT: u8 = 14;
const REFLECT_SHADOW_READS: &[u8] = &[4, 5, 6, 9, 10, 11, 7, 8];

/// The three regions of the reflections' sun shadow trace (see the module
/// notes). RS3's setup (0xe00-0xe8c, ending in a jump to its loop) lies
/// before RS2 and RS2's own code after its exit (0x1630-0x1654): its hole.
pub fn reflect_shadow_regions() -> Vec<Region> {
    use Out::*;
    vec![
        Region {
            query: Query::ReflectShadowField,
            entry: 0x62c,
            exit: 0xde0,
            holes: &[],
            materials: &[],
            vectors: REFLECT_SHADOW_READS,
            scalars: &[],
            outs: &[(REFLECT_SHADOW_FIELD_HIT, Hit)],
            // 0xde0 restores EXEC from s9, saved at 0x6ac.
            exec_copy: Some(9),
        },
        Region {
            query: Query::ReflectShadowMain,
            entry: 0xe90,
            exit: 0x1630,
            holes: &[],
            materials: &[],
            vectors: REFLECT_SHADOW_READS,
            scalars: &[],
            outs: &[(REFLECT_SHADOW_HIT, Hit)],
            // 0x1630 restores EXEC from s5, saved at 0xf10.
            exec_copy: Some(5),
        },
        Region {
            query: Query::ReflectShadowMainOn,
            entry: 0xe00,
            exit: 0x1d70,
            holes: &[(0xe90, 0x1658)],
            materials: &[],
            vectors: REFLECT_SHADOW_READS,
            scalars: &[],
            outs: &[(REFLECT_SHADOW_HIT, Hit)],
            // 0x1d70 restores EXEC from s5, saved at 0xe70.
            exec_copy: Some(5),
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

    pub(crate) fn hosted(&self) -> Hosted {
        let mut writes: Vec<Reg> = Vec::new();
        for &(v, _) in self.outs {
            if !writes.contains(&Reg::V(v)) {
                writes.push(Reg::V(v));
            }
        }
        // (and the ray's set-up a region of `lamps` keeps: none for the others)
        let mut kept = self.materials.to_vec();
        kept.extend_from_slice(lamps::kept(self.query));
        Hosted {
            id: self.query as u8,
            entry: self.entry,
            exit: self.exit,
            holes: self.holes.to_vec(),
            kept,
            reads: self.reads(),
            writes,
            exec_copies: self.exec_copy.into_iter().collect(),
            narrow: None,
            dead: Vec::new(),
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
    if sun::owns(s) {
        return sun::build(native, p, s);
    }
    if walks::owns(s) {
        return walks::build(native, p, s);
    }
    if std::ptr::eq(s, &reflect::RAYS_PROGRAM) {
        return reflect::build(native, p, s);
    }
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
    // (`lamps`: the exits test the hit, the node tests are the 32-bit form,
    // and what a region keeps of its ray's set-up is where the decode says.)
    let (exit, node_test) = match lamps::exit_name(s) {
        Some(exit) => (exit, lamps::NODE_TEST),
        None => ("s_mov_b32", "image_bvh64_intersect_ray"),
    };
    for r in regions {
        if name_at(r.exit) != Some(exit) {
            return Err(wrong(r.exit));
        }
        for (&o, &name) in lamps::kept(r.query).iter().zip(lamps::kept_names(r.query)) {
            if name_at(o) != Some(name) || !r.contains(o) {
                return Err(wrong(o));
            }
        }
    }
    for &o in s.node_tests {
        if name_at(o) != Some(node_test) {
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
/// that may hold (for a register the stand-in does not write, the
/// conditions' conjunction is built and decides exactly). `Err` where the
/// region's lanes are not known or the conditions grew too large.
pub fn escaping_at(p: &Program, st: &Structured, r: &Region) -> Result<Vec<(Reg, usize)>, &'static str> {
    escaping_at_except(p, st, r, &[])
}

/// [`escaping_at`] with the instructions at `dead` left out: code only
/// the region's own branches reach (a loop's back edge target before its
/// head), which the splice leaves unreachable.
pub fn escaping_at_except(p: &Program, st: &Structured, r: &Region, dead: &[usize]) -> Result<Vec<(Reg, usize)>, &'static str> {
    // (an instruction at `dead` reads nothing and changes nothing)
    let gone = |r: &Region, offset: usize| inside(r, offset) || dead.contains(&offset);
    let all = program_of(r.query as u8).map_or_else(Vec::new, |s| (s.regions)());
    let others: Vec<Region> = all.into_iter().filter(|o| o.entry != r.entry).collect();
    // An instruction inside another region reads only what that region's
    // stand-in reads (the rest of it goes with the splice).
    let reads_after_splice = |offset: usize, reg: Reg| match others.iter().find(|o| inside(o, offset)) {
        Some(o) => o.reads().contains(&reg),
        None => true,
    };
    let mut bools = st.bools.clone();
    // The registers the stand-in writes, and its EXEC copy.
    let mut accounted = written(r);
    accounted.extend(r.exec_copy.map(Reg::S));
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
                if gone(r, inst.machine.offset) {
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
                    if gone(r, inst.machine.offset) {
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
                            // `meet` is a search with a budget, and says yes
                            // where it gives up. For a register the stand-in
                            // does not write, where that yes refuses the
                            // program, the conjunction of the two conditions
                            // decides: the diagrams are canonical, so no lane
                            // satisfies both exactly when it is the constant
                            // false (past the node limit nothing is decided:
                            // the overflow below refuses). The primary
                            // gather's code after its far field (waterfall
                            // loops over the hit's vertex streams, 80-130
                            // atoms a condition) needs it.
                            if !scalar(inst)
                                && !accounted.contains(&reg)
                                && bools.and(c, run) == Bool::FALSE
                                && !bools.overflowed()
                            {
                                continue;
                            }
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
            // (`lamps`: a walk that restores EXEC itself before every way
            // out leaves the entry's, as its stand-in does)
            let own = matches!(r.query, Query::LampShadow | Query::Laser);
            if own && reg == Reg::S(crate::ir::EXEC) && lamps::exec_kept(p, r) {
                continue;
            }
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

// The other gathers (tools/others-study-2026-12-01/plan-ray-tracing.md step
// 6a), `VICTORY_HOST_RT_GATHERS`: everything of theirs from here to the
// tests.

/// The primary gather, spliced with `VICTORY_HOST_RT_GATHERS=primary`
/// ([`primary_gather_on`]).
pub const PRIMARY_GATHER: &str = "3592426e3e9142d8";

/// The primary gather `3592426e3e9142d8` (`indirect_light_probes:
/// CS_Primary_GatherVBuffer_WithFar`, the count pass of the 'Primary' bins):
/// views 8 (t356, table dword 16), 9 (t355, 32) and 10 (t357, 48).
///
/// Its trace is the irradiance cache gather's, instruction for instruction:
/// the console compiler inlined the same function into both. Of
/// `b58eb3ca6ee46427` the 4,422 instructions of `[0x628, 0x5e24)`, the 627
/// of `[0x84e8, 0x9198)` (L8 and the pair's post-block) and the 404 of
/// `[0x6f90, 0x77d0)` (L7) pair one to one with this program's `[0x70c,
/// 0x5f04)`, `[0x8d20, 0x99d0)` and `[0x7724, 0x7f68)`: the same mnemonics
/// and literals (the instance masks, the material flags, 1e-4, 10000, 0.9,
/// 1.1), branches to paired targets, registers renamed, and here and there
/// neighbours in another order (the scheduler's). So the eight loops, their
/// candidate code and their post-blocks are [`gather_regions`]'s, and only
/// these differ:
///
/// | | `b58eb3ca6ee46427` | here |
/// |---|---|---|
/// | the point `p` (x, y, z) | v9, v8, v10 | v7, v8, v9 |
/// | the direction | v7, v6, v5 | v5, v6, v4 |
/// | the first trace's TMax, `\|p\|^2` | v19, v30 | v18, v29 |
/// | the second trace's origin | v29, v30, v20 | v19, v28, v29 |
/// | its TMax, `\|p'\|^2` | v18, v36 | v17, v35 |
/// | the sphere's radius (`cb 0x7c8`) | s24 | s14 |
/// | the material table's descriptor | `s[44:47]` | `s[52:55]` |
/// | the outs | vN | vN-1, but v27 as it is, v28 as v26, G1's and G58's v15 as v11 |
/// | L7's outs (status, t, front t, budget flag), EXEC copy | v29, v18, v19, v48, s21 | v19, v14, v17, v46, s13 |
///
/// What comes before the trace (which ray each lane takes: a probe of the
/// primary set, not a cache cell) and after it (the records it writes) is
/// its own and is translated as without the switch.
pub static PRIMARY_GATHER_PROGRAM: Spliced = Spliced {
    hash: PRIMARY_GATHER,
    tlas: &[(356, 16), (355, 32), (357, 48)],
    first_view: 8,
    node_tests: &[0x10c8, 0x1e80, 0x2db0, 0x3ca8, 0x48a8, 0x54b0, 0x7a50, 0x8f80],
    // As the irradiance cache gather's: the second trace's origin
    // (0x28c8-0x28d8) and its squared distance from the sphere's centre
    // (0x28ec-0x2914), the first trace's (0x9b4-0x9c8), the radius (0x728).
    named: &[
        (0x28c8, "v_fma_f32"),
        (0x28d0, "v_fma_f32"),
        (0x28d8, "v_fma_f32"),
        (0x2914, "v_fmac_f32"),
        (0x9c8, "v_fmac_f32"),
        (0x728, "s_buffer_load_dword"),
    ],
    rsrc: 52,
    regions: primary_gather_regions,
};

/// `VICTORY_HOST_RT_GATHERS`, a comma-separated list as
/// `VICTORY_HOST_RT_IC` is: with `primary` in it (and [`probes_on`]) the
/// primary gather is spliced ([`PRIMARY_GATHER_PROGRAM`]). Off by default;
/// part of the shader cache key ([`gathers_key`]).
pub fn primary_gather_on() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_PRIMARY_GATHER.get() {
        return on && probes_on();
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    probes_on() && *ON.get_or_init(|| ic_names(std::env::var(GATHERS_SWITCH).ok().as_deref(), "primary"))
}

/// The other gathers' switch.
pub const GATHERS_SWITCH: &str = "VICTORY_HOST_RT_GATHERS";

/// The switch's entries that change a translation, each with the program
/// it splices, in the order the shader cache key holds them.
pub const GATHERS: [(&str, &str); 2] = [("primary", PRIMARY_GATHER), ("alpha", ALPHA_GATHER)];

/// What the shader cache key holds of [`GATHERS_SWITCH`] set to `value`:
/// one named record per program it splices (`primary=3592426e3e9142d8`),
/// in [`GATHERS`]' order, under the switch's name; `None` when it names
/// none (the key is then the one without the switch).
pub fn gathers_key(value: &str) -> Option<Vec<u8>> {
    let named: Vec<String> = GATHERS
        .iter()
        .filter(|(name, _)| ic_names(Some(value), name))
        .map(|(name, program)| format!("{name}={program}"))
        .collect();
    (!named.is_empty()).then(|| format!("{GATHERS_SWITCH}:{}", named.join(",")).into_bytes())
}

/// The registers a gather's stand-ins read: the ray of the first trace
/// (`point` x, y, z, `direction`, `t_max`, and for a pair `reach`, the
/// title's `|p|^2`), of the second (`again_*`), and the SGPR of the
/// sphere's radius; and the instance mask its loops but the far field's
/// test (`inst+48 & mask << 24`).
#[derive(Debug)]
pub struct GatherRegisters {
    pub point: [u8; 3],
    pub direction: [u8; 3],
    pub t_max: u8,
    pub reach: u8,
    pub again_point: [u8; 3],
    pub again_t_max: u8,
    pub again_reach: u8,
    pub radius: u8,
    pub mask: u32,
}

/// The irradiance cache gather's ([`GATHER_POINT`] ...).
pub static IC_GATHER_REGISTERS: GatherRegisters = GatherRegisters {
    point: GATHER_POINT,
    direction: GATHER_DIRECTION,
    t_max: GATHER_TMAX,
    reach: GATHER_REACH,
    again_point: GATHER_AGAIN_POINT,
    again_t_max: GATHER_AGAIN_TMAX,
    again_reach: GATHER_AGAIN_REACH,
    radius: GATHER_RADIUS,
    mask: 0x58,
};

/// The primary gather's (the table at [`PRIMARY_GATHER_PROGRAM`]): `p` at
/// 0x940-0x948, the direction at 0x934-0x93c, TMax at 0x74c, `|p|^2` at
/// 0x9b4-0x9c8; the second trace's origin at 0x28c8-0x28d8, its TMax at
/// 0x28e0, `|p'|^2` at 0x28ec-0x2914; the radius at 0x728.
pub static PRIMARY_GATHER_REGISTERS: GatherRegisters = GatherRegisters {
    point: [7, 8, 9],
    direction: [5, 6, 4],
    t_max: 18,
    reach: 29,
    again_point: [19, 28, 29],
    again_t_max: 17,
    again_reach: 35,
    radius: PRIMARY_RADIUS,
    mask: 0x58,
};

/// The registers the stand-in of gather region `q` reads its ray from.
pub fn gather_registers(q: Query) -> Option<&'static GatherRegisters> {
    match q {
        Query::GatherField
        | Query::GatherMain
        | Query::GatherPair
        | Query::GatherMainOn
        | Query::GatherPairOn
        | Query::GatherFar => Some(&IC_GATHER_REGISTERS),
        Query::PrimaryField
        | Query::PrimaryMain
        | Query::PrimaryPair
        | Query::PrimaryMainOn
        | Query::PrimaryPairOn
        | Query::PrimaryFar => Some(&PRIMARY_GATHER_REGISTERS),
        Query::AlphaMain | Query::AlphaPair => Some(&ALPHA_GATHER_REGISTERS),
        _ => None,
    }
}

const PRIMARY_RADIUS: u8 = 14;
const PRIMARY_READS: &[u8] = &[7, 8, 9, 5, 6, 4, 18];
const PRIMARY_PAIR_READS: &[u8] = &[7, 8, 9, 5, 6, 4, 18, 29];
const PRIMARY_AGAIN_READS: &[u8] = &[19, 28, 29, 5, 6, 4, 17];
const PRIMARY_PAIR_AGAIN_READS: &[u8] = &[19, 28, 29, 5, 6, 4, 17, 35];
const PRIMARY_FAR_READS: &[u8] = &[7, 8, 9, 5, 6, 4];

/// The six regions of the primary gather, each [`gather_regions`]' of the
/// same order (the table at [`PRIMARY_GATHER_PROGRAM`]; post-blocks at
/// 0x1940-0x1c04, 0x25f0-0x2894, 0x9700-0x99d0, 0x3520-0x37cc,
/// 0x5c30-0x5f04; L7's trackers at 0x7f68):
///
/// | region | parts | loops | top level |
/// |---|---|---|---|
/// | G1 | `[0x8a4, 0x980)` `[0xe58, 0x1c04)` | L1 | t355 |
/// | G2 | `[0xb08, 0xbd4)` `[0x1c10, 0x2894)` | L2 | t356 |
/// | G58 | `[0xd10, 0xdf4)` `[0x4648, 0x5250)` `[0x8d20, 0x99d0)` | L5, the sphere step, L8 | t355, then t356 |
/// | G3 | `[0x2a84, 0x37cc)` | L3 | t356 |
/// | G46 | `[0x3970, 0x4648)` `[0x5250, 0x5f04)` | L4, the sphere step, L6 | t355, then t356 |
/// | G7 | `[0x7724, 0x7f68)` | L7 | t357 |
pub fn primary_gather_regions() -> Vec<Region> {
    use Out::*;
    vec![
        Region {
            query: Query::PrimaryField,
            entry: 0x8a4,
            exit: 0x1c04,
            holes: &[(0x980, 0xe58)],
            materials: &[0x1544, 0x159c],
            vectors: PRIMARY_READS,
            scalars: &[],
            outs: &[
                (10, Id9),
                (11, Surface),
                (15, GatherId8),
                (16, Translucent),
                (19, MissFlag),
                (20, GatherT),
                (21, GatherGeometry),
                (23, GatherPrimitive),
                (24, GatherIndex),
                (25, BaryY),
                (27, GatherFront),
                (26, BaryX),
                (30, HitGroup),
            ],
            // (0x1c04 restores EXEC from s15, saved before the region)
            exec_copy: None,
        },
        Region {
            query: Query::PrimaryMain,
            entry: 0xb08,
            exit: 0x2894,
            holes: &[(0xbd4, 0x1c10)],
            materials: &[0x2300, 0x235c],
            vectors: PRIMARY_READS,
            scalars: &[],
            outs: &[
                (10, Id9),
                (19, MissFlag),
                (20, GatherT),
                (21, GatherGeometry),
                (22, Hit),
                (23, GatherPrimitive),
                (24, GatherIndex),
                (25, BaryY),
                (27, GatherFront),
                (26, BaryX),
                (30, HitGroup),
            ],
            exec_copy: None,
        },
        Region {
            query: Query::PrimaryPair,
            entry: 0xd10,
            exit: 0x99d0,
            holes: &[(0xdf4, 0x4648), (0x5250, 0x8d20)],
            materials: &[0x4d24, 0x4d7c],
            vectors: PRIMARY_PAIR_READS,
            scalars: &[PRIMARY_RADIUS],
            outs: &[
                (10, Id9),
                (11, Surface),
                (15, GatherId8),
                (16, Translucent),
                (19, MissFlag),
                (20, GatherT),
                (21, GatherGeometry),
                (22, FromL3),
                (23, GatherPrimitive),
                (24, GatherIndex),
                (25, BaryY),
                (27, GatherFront),
                (26, BaryX),
                (30, HitGroup),
            ],
            exec_copy: None,
        },
        Region {
            query: Query::PrimaryMainOn,
            entry: 0x2a84,
            exit: 0x37cc,
            holes: &[],
            materials: &[0x3230, 0x328c],
            vectors: PRIMARY_AGAIN_READS,
            scalars: &[],
            outs: &[
                (20, GatherT),
                (21, GatherGeometry),
                (22, Hit),
                (23, GatherPrimitive),
                (24, GatherIndex),
                (25, BaryY),
                (27, GatherFront),
                (26, BaryX),
                (30, HitGroup),
                (32, MissFlag),
                (33, Id9),
            ],
            exec_copy: None,
        },
        Region {
            query: Query::PrimaryPairOn,
            entry: 0x3970,
            exit: 0x5f04,
            holes: &[(0x4648, 0x5250)],
            materials: &[0x4124, 0x417c],
            vectors: PRIMARY_PAIR_AGAIN_READS,
            scalars: &[PRIMARY_RADIUS],
            outs: &[
                (20, GatherT),
                (21, GatherGeometry),
                (22, FromL3),
                (23, GatherPrimitive),
                (24, GatherIndex),
                (25, BaryY),
                (27, GatherFront),
                (26, BaryX),
                (30, HitGroup),
                (31, Surface),
                (32, MissFlag),
                (33, Id9),
                (34, Translucent),
                (36, GatherId8),
            ],
            exec_copy: None,
        },
        Region {
            query: Query::PrimaryFar,
            entry: 0x7724,
            exit: 0x7f68,
            holes: &[],
            materials: &[],
            vectors: PRIMARY_FAR_READS,
            scalars: &[],
            outs: &[(19, Status), (14, T), (17, FrontT), (46, Zero)],
            // 0x7f68 restores EXEC from s13, saved at 0x7798.
            exec_copy: Some(13),
        },
    ]
}

/// The alpha gather, spliced with `VICTORY_HOST_RT_GATHERS=alpha`
/// ([`alpha_gather_on`]).
pub const ALPHA_GATHER: &str = "36f04a4ed0ad1d9b";

/// The alpha gather `36f04a4ed0ad1d9b` (`indirect_light_probes:
/// CS_GatherAlphaVBuffer_WithFar`, the count pass of the 'Alpha' bins):
/// views 11 (t356, table dword 8) and 12 (t355, 24). It traces no far
/// field.
///
/// A probe outside the sphere (`|p| > |radius|`, 0x2dc) takes A1, one
/// inside A2; then every probe A4:
///
/// - A1 (L1, 0x510-0xeec) on t356 is the irradiance cache gather's L2
///   (`[0x1b30, 0x2510)`), A2 (L2, the sphere step, L3: 0x1410-0x1ee4,
///   0x1f1c-0x1f68, 0x2018-0x29dc) on t355 then t356 its L5, step and L8
///   (`[0x4568, 0x5040)`, `[0x84e8, 0x8eb0)`): instruction for instruction
///   as many of each (registers aside) with the instance mask 0x48 for
///   0x58; their post-blocks are G2's and G58's up to their last lines,
///   which leave no barycentrics copy (they stay in v5, v6), no flag to
///   trace again but [`Out::Found`], and A2 its 0x800 surface's id packed
///   ([`Out::GatherId8Packed`]).
/// - A4 (L4, 0x3a50-0x4344) on t355 from the probe straight up (direction
///   0, 0, 1, TMax A1's, v4), instance mask 0x58, back faces culled (the
///   instance's cull sign times 1, 0x3f58): the candidate code commits a
///   plain surface (no 0x1000, 0x800 or 0x3c000 bit) that is not 0x200,
///   and keeps the nearest 0x200 one's instance id (0x40fc-0x4190); the
///   post-block gives that id if it is not past the hit, else 31
///   (0x434c-0x4350): the room above the probe.
///
/// | | `b58eb3ca6ee46427` | here |
/// |---|---|---|
/// | the point `p` (x, y, z) | v9, v8, v10 | v2, v1, v3 |
/// | the direction | v7, v6, v5 | v13, v14, v12 |
/// | TMax, `\|p\|^2` | v19, v30 | v4, v27 |
/// | the sphere's radius (`cb 0x7c8`) | s24 | s19 |
/// | the material table's descriptor | `s[44:47]` | `s[24:27]` |
pub static ALPHA_GATHER_PROGRAM: Spliced = Spliced {
    hash: ALPHA_GATHER,
    tlas: &[(356, 8), (355, 24)],
    first_view: 11,
    node_tests: &[0x780, 0x1670, 0x2278, 0x3cb8],
    // `|p|^2` (0x27c), TMax (0x2cc), the radius (0x144).
    named: &[(0x27c, "v_fmac_f32"), (0x2cc, "v_cndmask_b32"), (0x144, "s_buffer_load_dword")],
    rsrc: 24,
    regions: alpha_gather_regions,
};

/// `VICTORY_HOST_RT_GATHERS` with `alpha` in it (and [`probes_on`]): the
/// alpha gather is spliced ([`ALPHA_GATHER_PROGRAM`]). Off by default;
/// part of the shader cache key ([`gathers_key`]).
pub fn alpha_gather_on() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_ALPHA_GATHER.get() {
        return on && probes_on();
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    probes_on() && *ON.get_or_init(|| ic_names(std::env::var(GATHERS_SWITCH).ok().as_deref(), "alpha"))
}

/// The alpha gather's (the table at [`ALPHA_GATHER_PROGRAM`]; it traces
/// no second ray, so `again_*` are the first's): `p` and the direction at
/// 0x4c0-0x4d4, TMax at 0x2cc, `|p|^2` at 0x27c, the radius at 0x144.
pub static ALPHA_GATHER_REGISTERS: GatherRegisters = GatherRegisters {
    point: ALPHA_POINT,
    direction: [13, 14, 12],
    t_max: ALPHA_TMAX,
    reach: 27,
    again_point: ALPHA_POINT,
    again_t_max: ALPHA_TMAX,
    again_reach: 27,
    radius: ALPHA_RADIUS,
    mask: 0x48,
};

/// The alpha gather's probe (x, y, z), A1's TMax (A4's too), the sphere's
/// radius.
pub const ALPHA_POINT: [u8; 3] = [2, 1, 3];
pub const ALPHA_TMAX: u8 = 4;
const ALPHA_RADIUS: u8 = 19;
const ALPHA_READS: &[u8] = &[2, 1, 3, 13, 14, 12, 4];
const ALPHA_PAIR_READS: &[u8] = &[2, 1, 3, 13, 14, 12, 4, 27];
const ALPHA_UP_READS: &[u8] = &[2, 1, 3, 4];

/// The three regions of the alpha gather ([`ALPHA_GATHER_PROGRAM`]):
///
/// | region | span | loops | top level |
/// |---|---|---|---|
/// | A1 | `[0x440, 0x1184)` | L1 | t356 |
/// | A2 | `[0x1328, 0x2cc4)` | L2, the sphere step, L3 | t355, then t356 |
/// | A4 | `[0x3994, 0x4354)` | L4 | t355 |
///
/// Each exit restores EXEC from a copy made before the region (s17 at
/// 0x318, s16 before 0x2dc, s12 at 0x3908).
pub fn alpha_gather_regions() -> Vec<Region> {
    use Out::*;
    vec![
        Region {
            query: Query::AlphaMain,
            entry: 0x440,
            exit: 0x1184,
            holes: &[],
            materials: &[0xc00, 0xc5c],
            vectors: ALPHA_READS,
            scalars: &[],
            outs: &[
                (5, BaryY),
                (6, BaryX),
                (10, Id9),
                (11, GatherT),
                (15, GatherGeometry),
                (16, Hit),
                (17, GatherIndex),
                (19, GatherPrimitive),
                (20, GatherFront),
                (21, Found),
                (23, HitGroup),
            ],
            exec_copy: None,
        },
        Region {
            query: Query::AlphaPair,
            entry: 0x1328,
            exit: 0x2cc4,
            holes: &[],
            materials: &[0x1aec, 0x1b44],
            vectors: ALPHA_PAIR_READS,
            scalars: &[ALPHA_RADIUS],
            outs: &[
                (5, BaryY),
                (6, BaryX),
                (10, Id9),
                (11, GatherT),
                (15, GatherGeometry),
                (16, FromL3),
                (17, GatherIndex),
                (18, Surface),
                (19, GatherPrimitive),
                (20, GatherFront),
                (21, Found),
                (22, GatherId8Packed),
                (23, HitGroup),
                (26, Translucent),
            ],
            exec_copy: None,
        },
        Region {
            query: Query::AlphaUp,
            entry: 0x3994,
            exit: 0x4354,
            holes: &[],
            materials: &[0x40f0],
            vectors: ALPHA_UP_READS,
            scalars: &[],
            outs: &[(7, Id9)],
            exec_copy: None,
        },
    ]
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

    /// The reflections' ray tracer is spliced only with `rays-lane` in
    /// `VICTORY_HOST_RT_REFLECT` and the probe tracer's switch; its regions'
    /// stand-ins are known only then.
    #[test]
    fn the_reflections_ray_tracer_needs_both_switches() {
        let hash = |s: &str| u64::from_str_radix(s, 16).unwrap();
        let was = (TEST_PROBES.get(), reflect::TEST_RAYS.get());
        for (probes, rays) in [(false, false), (true, false), (false, true), (true, true)] {
            TEST_PROBES.set(Some(probes));
            reflect::TEST_RAYS.set(Some(rays));
            assert_eq!(spliced(hash(REFLECT_RAYS)).is_some(), probes && rays);
            assert_eq!(spliced_named(REFLECT_RAYS).is_some(), probes && rays);
            for r in reflect::rays_regions() {
                assert_eq!(reflect::rays_of(r.query as u8).is_some(), probes && rays);
            }
            assert!(spliced(hash(REFLECT_RAYS_TWIN)).is_none());
        }
        TEST_PROBES.set(was.0);
        reflect::TEST_RAYS.set(was.1);
        assert!(ic_names(Some("shadows, Rays-Lane"), reflect::RAYS_LANE_NAME));
        assert!(!ic_names(Some("rays"), reflect::RAYS_LANE_NAME));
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
            // (the views kept for other branches' programs: the reflection
            // tracer's are this one's)
            if VIEWS_ELSEWHERE.contains(&next) && s.first_view != next {
                next = VIEWS_ELSEWHERE.end;
            }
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

    /// The reflections' sun shadow trace is spliced only with its own
    /// switch and the probe tracer's; its switch changes no other program,
    /// and the reflections' ray tracer is spliced by none.
    #[test]
    fn the_reflections_shadow_trace_needs_both_switches() {
        let hash = |s: &str| u64::from_str_radix(s, 16).unwrap();
        let was = (TEST_PROBES.get(), TEST_REFLECT_SHADOWS.get(), TEST_IC_SHADOW.get(), TEST_IC_GATHER.get());
        TEST_IC_SHADOW.set(Some(false));
        TEST_IC_GATHER.set(Some(false));
        for (probes, shadows) in [(false, false), (true, false), (false, true), (true, true)] {
            TEST_PROBES.set(Some(probes));
            TEST_REFLECT_SHADOWS.set(Some(shadows));
            assert_eq!(spliced(hash(REFLECT_SHADOWS)).is_some(), probes && shadows);
            assert_eq!(spliced_named(REFLECT_SHADOWS).is_some(), probes && shadows);
            assert_eq!(spliced(hash(PROBES)).is_some(), probes);
            assert!(spliced(hash(IC_SHADOW)).is_none() && spliced(hash(IC_GATHER)).is_none());
            assert!(spliced(hash(REFLECT_RAYS)).is_none() && spliced_named(REFLECT_RAYS).is_none());
        }
        TEST_PROBES.set(was.0);
        TEST_REFLECT_SHADOWS.set(was.1);
        TEST_IC_SHADOW.set(was.2);
        TEST_IC_GATHER.set(was.3);
        assert!(ic_names(Some("Shadows"), REFLECT_SHADOWS_NAME));
        assert!(!ic_names(Some("shadow"), REFLECT_SHADOWS_NAME));
    }

    /// Its regions are its own (views 13 and 14, after the alpha
    /// gather's), each reads the ray (point, direction, TMin, TMax) and
    /// writes the hit alone, and the third lies round the second.
    #[test]
    fn the_reflections_shadow_regions_read_the_ray_and_write_the_hit() {
        let s = &REFLECT_SHADOWS_PROGRAM;
        assert_eq!((s.first_view, s.tlas), (13, &[(355, 8), (354, 32)][..]));
        assert!(std::ptr::eq(view_program(13).unwrap(), s) && std::ptr::eq(view_program(14).unwrap(), s));
        let regions = reflect_shadow_regions();
        let ray: Vec<Reg> = [4, 5, 6, 9, 10, 11, 7, 8].iter().map(|&v| Reg::V(v)).collect();
        for (r, hit) in regions.iter().zip([15, 14, 14]) {
            assert!(r.query.reflect_shadows());
            assert!(std::ptr::eq(program_of(r.query as u8).unwrap(), s));
            assert_eq!(r.hosted().reads, ray, "{:?}", r.query);
            assert_eq!(written(r), [Reg::V(hit)], "{:?}", r.query);
            assert!(r.materials.is_empty() && r.exec_copy.is_some());
        }
        // Every node test is in one region, and one region only.
        for &o in s.node_tests {
            assert_eq!(regions.iter().filter(|r| r.contains(o)).count(), 1, "{o:#x}");
        }
        let (main, on) = (&regions[1], &regions[2]);
        assert!(on.entry < main.entry && main.exit < on.exit);
        assert!(!on.contains(main.entry) && !on.contains(main.exit) && on.contains(0x1658));
        assert!(!Query::ShadowField.reflect_shadows() && !Query::GatherFar.reflect_shadows());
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
