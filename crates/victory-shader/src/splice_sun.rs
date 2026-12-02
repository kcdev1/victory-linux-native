//! The distant sun shadow tracers' splice (`VICTORY_HOST_RT_SUN`, off by
//! default; only with `VICTORY_HOST_RT=probes`): plan step 6d of
//! tools/others-study-2026-12-01/plan-ray-tracing.md.
//!
//! The family (`rtdirectionalshadows`, one indirect dispatch each a frame):
//!
//! | switch entry | program | walks | top levels |
//! |---|---|---|---|
//! | `trace` | `a1b20bc47e3c9597` `CS_RTDistantShadowTrace32_Tiled` | 4 | t355, t356 |
//! | `upsample` | `17829ac71aab4e8d` `CS_RTDistantShadowTraceTemporalUpsample4X32_Tiled` | 2 | t355, t356 |
//! | - | `e8c962358d862e3f` `CS_RTDistantShadowTraceLeakPlug32_Tiled` | 5 | t355, t356, t357 |
//! | - | `afeea48bbb9913ad` `CS_RTDistantShadowTraceLeakPlugTemporalUpsample4X32_Tiled` | 3 | t355, t356, t357 |
//!
//! Only `trace` is spliced here ([`TRACE_PROGRAM`]); the others are named
//! so that their hashes and what they need are in one place (see "not
//! spliced" below).
//!
//! These are not the console compiler's `RayQuery` template the first
//! three splices replace. They are wave32 programs with a walk written by
//! hand over the 32-bit node test (`image_bvh_intersect_ray`): one wave is
//! a tile of pixels whose rays share the sun's direction, the top level is
//! walked ONCE for the wave (a stack of `(node, lanes)` pairs in LDS,
//! `ds_write2_b32`; a child is pushed when any lane's ray meets its box,
//! the children ordered by how many lanes do), and at each instance every
//! lane that met its box walks the bottom level by itself (a short stack
//! at LDS `+1024`, the stackless restart through parent pointers). A
//! lane's result is that of a walk of its own: it tests exactly the nodes
//! whose parents its ray met.
//!
//! One walk, as read in `a1b20bc47e3c9597` (offsets of its first, "A"):
//! - the ray: origin a lane's own (`P - 4096 d` plus a bias along the
//!   normal), direction `d` the wave's (`cb[8]`, `cb[0x18]`, `cb[0x28]` of
//!   the constants at table 1 dword 96: v14, v15, v16), `t` accepted in
//!   `[TMin, TMax)` (0x12c0, 0x12c8);
//! - instances by mask `0xA0` (`inst+48 & 0xa0000000`, 0xb5c), back faces
//!   culled as the instance's flags say (the cull sign times 1, 0xfcc);
//! - a triangle is opaque by its geometry's flag and its instance's force
//!   bits (0x1304-0x1310), and then taken; one that is not opaque runs the
//!   candidate code (0x1318-0x1520), with `m` the instance's contribution
//!   (low 14 bits) plus the geometry's index:
//!   - `t340[m]` dword 1 bit 5 clear: taken if `t340[m]` dword 0 `& 7` is 3,
//!     else passed through;
//!   - bit 5 set (alpha tested): the hit point `p = o + t d` in world
//!     space is projected to texture coordinates by a 2x4 matrix,
//!     `uv = M (p, 1)`, and the triangle is taken if the texture's second
//!     channel there (`image_sample_lz`, level 0, the sampler built from
//!     the words 0x92, 0xc00000, 0x18500000, 0) is not below `t340[m]`
//!     dword 21 (a float). With `id` the instance's `InstanceID`:
//!     `r = t347[(id >> 10 & 0x1fff) * 68]`, the texture is the view heap's
//!     entry `r` dword 12, and `M = t351[(r dword 15 >> 16) + (id & 0x3ff)]`
//!     (32 bytes). No vertex data, index buffer or barycentrics are read:
//!     the instance's ID, its contribution, the geometry's index and `t`
//!     are all it takes from the structure, and a host ray query has each
//!     (`CandidateInstanceID`, `CandidateInstanceContributionToHitGroupIndex`,
//!     `CandidateGeometryIndex`, `CandidateTriangleRayT`);
//! - the FIRST triangle taken ends the lane's walk (0x1528: v47 = 0 leaves
//!   the loop; 0x1674: the lane leaves the wave's set): any hit, not the
//!   nearest.
//!
//! What a walk leaves:
//!
//! | walk | region | top level | leaves |
//! |---|---|---|---|
//! | A | `[0x8b4, 0x18d8)` | t355 | v23 = -1 for a hit; v22 = 1 for a hit on a moving surface (`t340[m']` dword 2 is the frame's stamp `cb[0x710]` and the length of the vector packed in dword 22 is above v21; `m'` = contribution + geometry, low 14 bits) |
//! | B, A's misses | `[0x1960, 0x27a8)` | t356 | v25 not 0 for a hit (the title's triangle node; here 1), v21 = the hit's `t` (the title's code after it fades the shadow by the hit point's distance) |
//! | C | `[0x2cc4, 0x3ce8)` | t355 | as A: v24, v23 |
//! | D, C's misses | `[0x3d6c, 0x4bb8)` | t356 | as B: v26, v22 |
//!
//! The stand-in (`emit/hosted_sun.rs`) is one ray query a lane
//! (`ACCEPT_FIRST_HIT_AND_END_SEARCH`, back faces culled, mask 0xA0). The
//! candidate code and A's and C's test of the hit's surface are NOT
//! written again by hand: their instructions are kept ([`Walk::alpha`],
//! [`Post::slice`]) and the lowering runs them as it runs any other, inside
//! the query's loop, with the values the console's code read through node
//! pointers given from the candidate ([`From`]). Two of them the console
//! reads once for the wave (`v_readfirstlane_b32`: every lane is at the
//! same instance there); here each lane has its own candidate, so they are
//! left out and the lane's own value goes on, and the texture is picked
//! from the view heap with a per-lane index.
//!
//! What cannot be the console's, here or on any structure our layer
//! builds: WHICH triangle is the first one taken when a ray has several.
//! The console's is the first in its own structure's order; a host query
//! ends at the first in the driver's. B's and D's `t` and A's and C's
//! moving-surface bit are that triangle's, so for a ray with several
//! occluders the shadow's fade (B, D) and the bit (A, C) may differ from
//! the console's; whether the ray is shadowed does not. The console's
//! node-visit budget (v26 `> 0xfffe`: the lane stops) and its top-level
//! stack's limit (0x100 entries: children dropped) are not reproduced, as
//! in the first three splices; a query stops after
//! `hosted::MOST_CANDIDATES` candidates. The console takes `TMin <= t <
//! TMax`; a ray query's bounds at exactly `TMin` or `TMax` are the
//! driver's.
//!
//! The splice is checked before it is made, beyond the first three's
//! checks: each region's bytes are the code decoded ([`Walk::code`]); EXEC
//! where a region leaves it is EXEC as it was entered, on every path
//! (`exec_kept`: B and D leave it with no copy, A's and C's copy is of it);
//! and every kept instruction reads what it read on the console: a
//! register no instruction of its region writes, one an earlier kept
//! instruction of its run writes, or one its walk gives (`inputs`).
//!
//! Not spliced, and why:
//! - `upsample` (17829ac7): the same two kinds of walk on t355 and t356,
//!   but its lanes that trace are those of a lane mask held in an SGPR
//!   (one pixel of each 2x2 block) and its regions were not decoded and
//!   checked; it needs a walk table and regions of its own.
//! - the two `LeakPlug` programs (e8c96235, afeea48b): a third kind of walk,
//!   on t357 (the far field: table dword 40, loaded at 0x7d0 and 0x830),
//!   not decoded.
//!
//! The far field (t357, for those two only: `trace` and `upsample` load no
//! descriptor at table dword 40). In run u0 (2026-12-01, Series S, the
//! diner) every top level built at the probe tracer's t357 held the 2
//! instances the title's build names (78 instances in 39 builds, each
//! given a host bottom level, none masked, none naming nothing), of 12 to
//! 134 triangles a build in all as the title's own geometry descs count
//! them, instance mask 0x40, translations within 66 units of the origin;
//! the near view held 345,000 triangles and the field 3.1 million. Our
//! far top level holds what the title's build asks for: its far rays
//! commit 206 hits of 398,462 because there is next to nothing there,
//! not because the build or refit code drops it.

use super::{Out, Query, Region, Spliced};
use crate::ShaderError;
use crate::gfx10;
use crate::ir::{Hosted, Inst, Program, Reg, Value};
use crate::native::NativeProgram;
use std::collections::{HashMap, HashSet};

/// `CS_RTDistantShadowTrace32_Tiled`, spliced with `trace` in
/// `VICTORY_HOST_RT_SUN` ([`trace_on`]).
pub const TRACE: &str = "a1b20bc47e3c9597";
/// `CS_RTDistantShadowTraceTemporalUpsample4X32_Tiled`: not spliced.
pub const UPSAMPLE: &str = "17829ac71aab4e8d";
/// `CS_RTDistantShadowTraceLeakPlug32_Tiled`: not spliced.
pub const LEAK: &str = "e8c962358d862e3f";
/// `CS_RTDistantShadowTraceLeakPlugTemporalUpsample4X32_Tiled`: not spliced.
pub const LEAK_UPSAMPLE: &str = "afeea48bbb9913ad";

/// The switch's entries that change a translation, in the order the shader
/// cache key holds them.
pub const TRANSLATED: [&str; 1] = ["trace"];

/// The sun's direction, the wave's (v14, v15, v16: `cb[8]`, `cb[0x18]`,
/// `cb[0x28]`, moved there at 0x514-0x5ac and again at 0x294c-0x2954).
pub const DIRECTION: [u8; 3] = [14, 15, 16];
/// The far end of every ray: 4096 (the literal at 0x8c8, 0x2cd8).
pub const REACH: u32 = 0x4580_0000;
/// The instance mask every walk tests (`inst+48 & 0xa0000000`).
pub const MASK: u32 = 0xa0;

/// `trace`: views 17 (t356, table dword 8: walks B, D) and 18 (t355, table
/// dword 24: walks A, C).
pub static TRACE_PROGRAM: Spliced = Spliced {
    hash: TRACE,
    tlas: &[(356, 8), (355, 24)],
    first_view: 17,
    node_tests: &[0x96c, 0x1050, 0x1a04, 0x20e8, 0x2d7c, 0x3460, 0x3e14, 0x44f8],
    named: &[],
    rsrc: 68,
    regions: trace_regions,
};

/// `VICTORY_HOST_RT_SUN`, a comma-separated list: with `trace` in it (and
/// [`super::probes_on`]) `a1b20bc47e3c9597` is spliced. Off by default;
/// part of the shader cache key.
pub fn trace_on() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_TRACE.get() {
        return on && super::probes_on();
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    super::probes_on()
        && *ON.get_or_init(|| super::ic_names(std::env::var("VICTORY_HOST_RT_SUN").ok().as_deref(), "trace"))
}

#[cfg(test)]
thread_local! {
    pub(crate) static TEST_TRACE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Whether `s` is one of this family's.
pub fn owns(s: &Spliced) -> bool {
    std::ptr::eq(s, &TRACE_PROGRAM)
}

/// Whether `s`, one of this family's, is spliced in this process.
pub fn on(s: &Spliced) -> bool {
    std::ptr::eq(s, &TRACE_PROGRAM) && trace_on()
}

/// Where a value a kept instruction reads comes from, in place of what
/// the console's code read through a node pointer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum From {
    /// The candidate's distance (`CandidateTriangleRayT`).
    T,
    /// The candidate code's `m`: its instance's contribution, low 14 bits,
    /// plus its geometry's index.
    M,
    /// The candidate's instance's `InstanceID` (the low 24 bits of the
    /// dword at `inst+48`; the code uses bits 0-22).
    Id,
    /// The committed hit's contribution plus its geometry's index (the
    /// code takes its low 14 bits itself).
    Group,
    /// What the kept instruction at the offset wrote to the register: a
    /// value the console's code handed on through a first-lane read.
    Of(usize, Reg),
}

/// Kept instructions the stand-in runs: those of `[from, to]` (offsets of
/// its first and last) but `skip`, and those of `before` (constants the
/// region sets before its walk's loop and the slice reads, as a sampler's
/// words), in order, each reading `patches`' values (`(offset, register,
/// source)`) in place of its register's.
#[derive(Debug)]
pub struct Slice {
    pub from: usize,
    pub to: usize,
    pub skip: &'static [usize],
    pub before: &'static [usize],
    pub patches: &'static [(usize, Reg, From)],
}

impl Slice {
    pub fn holds(&self, offset: usize) -> bool {
        ((self.from..=self.to).contains(&offset) && !self.skip.contains(&offset)) || self.before.contains(&offset)
    }
}

/// The test of the hit's surface after walks A and C.
#[derive(Debug)]
pub struct Post {
    pub slice: Slice,
    /// The frame's stamp (`cb[0x710]`): the load and its SGPR.
    pub stamp: (usize, u8),
    /// `t340[m']` dword 2: the load and its VGPR.
    pub seen: (usize, u8),
    /// -1 where the packed vector is longer than the bound: the
    /// instruction and its VGPR.
    pub moving: (usize, u8),
}

/// One walk and what its stand-in needs of the decode.
#[derive(Debug)]
pub struct Walk {
    pub query: Query,
    /// Which of its program's top levels it walks (an index into
    /// [`Spliced::tlas`]).
    pub top: u8,
    /// The ray's origin and direction (VGPRs: x, y, z).
    pub origin: [u8; 3],
    pub direction: [u8; 3],
    /// TMin (a VGPR), and TMax (a VGPR; `None`: [`REACH`] less TMin, which
    /// the region computes itself).
    pub t_min: u8,
    pub t_max: Option<u8>,
    /// The loads of `t340[m]` dword 1 and dword 0 (their index register
    /// reads `m`).
    pub flags: [usize; 2],
    /// The alpha test, and where it leaves -1 for a triangle taken.
    pub alpha: Slice,
    pub taken: (usize, u8),
    pub post: Option<Post>,
    /// The first 16 hex digits of the BLAKE3 of the region's bytes: the
    /// code decoded.
    pub code: &'static str,
}

const fn v(r: u8) -> Reg {
    Reg::V(r)
}

const fn s(r: u8) -> Reg {
    Reg::S(r)
}

/// The four walks of `trace` (see the module notes).
pub static TRACE_WALKS: [Walk; 4] = [
    Walk {
        query: Query::SunNear,
        top: 1,
        origin: [12, 17, 18],
        direction: DIRECTION,
        t_min: 22,
        t_max: None,
        flags: [0x13d4, 0x13fc],
        alpha: Slice {
            from: 0x142c,
            to: 0x1514,
            // the instance's ID through its node, and the two first-lane reads
            skip: &[0x144c, 0x1474, 0x14a8],
            before: &[],
            patches: &[
                (0x142c, v(45), From::T),
                (0x1458, v(43), From::M),
                (0x1464, v(46), From::Id),
                (0x1480, s(24), From::Of(0x146c, v(46))),
                (0x14ac, s(24), From::Of(0x14a4, v(47))),
            ],
        },
        taken: (0x1514, 43),
        post: Some(Post {
            slice: Slice {
                from: 0x17e0,
                to: 0x18bc,
                // EXEC kept in s0, narrowed to the stamp's lanes, the branch over them
                skip: &[0x17ec, 0x1804, 0x1808],
                before: &[],
                patches: &[(0x17f0, v(22), From::Group)],
            },
            stamp: (0x17e0, 2),
            seen: (0x17f8, 24),
            moving: (0x18bc, 23),
        }),
        code: "0352af52c3acc8a9",
    },
    Walk {
        query: Query::SunMain,
        top: 0,
        origin: [12, 17, 18],
        direction: DIRECTION,
        t_min: 20,
        t_max: Some(21),
        flags: [0x246c, 0x2494],
        alpha: Slice {
            from: 0x24c4,
            to: 0x25ac,
            skip: &[0x24e4, 0x250c, 0x2540],
            before: &[],
            patches: &[
                (0x24c4, v(44), From::T),
                (0x24f0, v(42), From::M),
                (0x24fc, v(45), From::Id),
                (0x2518, s(24), From::Of(0x2504, v(45))),
                (0x2544, s(24), From::Of(0x253c, v(46))),
            ],
        },
        taken: (0x25ac, 42),
        post: None,
        code: "a5db5b883caea7ff",
    },
    Walk {
        query: Query::SunNearAgain,
        top: 1,
        origin: [17, 18, 19],
        direction: DIRECTION,
        t_min: 23,
        t_max: None,
        flags: [0x37e4, 0x380c],
        alpha: Slice {
            from: 0x383c,
            to: 0x3924,
            skip: &[0x385c, 0x3884, 0x38b8],
            before: &[],
            patches: &[
                (0x383c, v(46), From::T),
                (0x3868, v(44), From::M),
                (0x3874, v(47), From::Id),
                (0x3890, s(32), From::Of(0x387c, v(47))),
                (0x38bc, s(32), From::Of(0x38b4, v(48))),
            ],
        },
        taken: (0x3924, 44),
        post: Some(Post {
            slice: Slice {
                from: 0x3bf0,
                to: 0x3ccc,
                skip: &[0x3bfc, 0x3c14, 0x3c18],
                before: &[],
                patches: &[(0x3c00, v(23), From::Group)],
            },
            stamp: (0x3bf0, 2),
            seen: (0x3c08, 25),
            moving: (0x3ccc, 24),
        }),
        code: "7c7339231485772e",
    },
    Walk {
        query: Query::SunMainAgain,
        top: 0,
        origin: [17, 18, 19],
        direction: DIRECTION,
        t_min: 21,
        t_max: Some(22),
        flags: [0x487c, 0x48a4],
        alpha: Slice {
            from: 0x48d4,
            to: 0x49bc,
            skip: &[0x48f4, 0x491c, 0x4950],
            before: &[],
            patches: &[
                (0x48d4, v(45), From::T),
                (0x4900, v(43), From::M),
                (0x490c, v(46), From::Id),
                (0x4928, s(32), From::Of(0x4914, v(46))),
                (0x4954, s(32), From::Of(0x494c, v(47))),
            ],
        },
        taken: (0x49bc, 43),
        post: None,
        code: "d6ffe8b847941634",
    },
];

/// The regions of `trace`: each reads its ray (origin, the sun's
/// direction, TMin and where it has one TMax) and writes what its walk
/// leaves (see the module notes).
pub fn trace_regions() -> Vec<Region> {
    use Out::*;
    vec![
        Region {
            query: Query::SunNear,
            entry: 0x8b4,
            exit: 0x18d8,
            holes: &[],
            materials: &[],
            vectors: &[12, 17, 18, 14, 15, 16, 22],
            scalars: &[],
            outs: &[(23, SunHit), (22, SunMoving)],
            // 0x18d8 restores EXEC from s1, saved at 0x1728.
            exec_copy: Some(1),
        },
        Region {
            query: Query::SunMain,
            entry: 0x1960,
            exit: 0x27a8,
            holes: &[],
            materials: &[],
            vectors: &[12, 17, 18, 14, 15, 16, 20, 21],
            scalars: &[],
            outs: &[(25, Hit), (21, SunT)],
            // (0x27f8 restores EXEC from s63, saved at 0x18f8)
            exec_copy: None,
        },
        Region {
            query: Query::SunNearAgain,
            entry: 0x2cc4,
            exit: 0x3ce8,
            holes: &[],
            materials: &[],
            vectors: &[17, 18, 19, 14, 15, 16, 23],
            scalars: &[],
            outs: &[(24, SunHit), (23, SunMoving)],
            // 0x3ce8 restores EXEC from s1, saved at 0x3b38.
            exec_copy: Some(1),
        },
        Region {
            query: Query::SunMainAgain,
            entry: 0x3d6c,
            exit: 0x4bb8,
            holes: &[],
            materials: &[],
            vectors: &[17, 18, 19, 14, 15, 16, 21, 22],
            scalars: &[],
            outs: &[(26, Hit), (22, SunT)],
            // (0x4bf0 restores EXEC from s23, saved at 0x3d08)
            exec_copy: None,
        },
    ]
}

/// The walk of a region of this family's, or of a program whose walks are
/// this family's kind (`super::walks`).
pub fn walk(query: Query) -> Option<&'static Walk> {
    TRACE_WALKS.iter().chain(super::walks::WALKS.iter().copied().flatten()).find(|w| w.query == query)
}

/// Whether the stand-in of a walk spliced in this process runs the kept
/// instruction at `offset` (of any program: cheap where nothing is
/// spliced).
pub fn kept_anywhere(offset: usize) -> bool {
    (trace_on() && TRACE_WALKS.iter().any(|w| w.runs(offset))) || super::walks::kept_anywhere(offset)
}

/// Whether `query` is one of this family's.
pub fn is(query: Query) -> bool {
    walk(query).is_some()
}

impl Walk {
    /// Whether the stand-in runs the kept instruction at `offset`.
    pub fn runs(&self, offset: usize) -> bool {
        self.flags.contains(&offset)
            || self.alpha.holds(offset)
            || self.post.as_ref().is_some_and(|p| p.slice.holds(offset))
    }
}

/// The first 16 hex digits of the BLAKE3 of `code[from..to]`.
pub fn code_hash(code: &[u8], from: usize, to: usize) -> Option<String> {
    Some(blake3::hash(code.get(from..to)?).to_hex()[..16].to_owned())
}

fn refuse(offset: usize, what: &'static str) -> ShaderError {
    ShaderError::Unsupported { offset, what }
}

/// The kept instructions of region `r` in `list`: its walk's, in order.
/// Refused where one of them is a branch, writes EXEC, tests a node or
/// reads memory by address: the stand-in runs them one after the other.
pub(super) fn kept(list: &[gfx10::Instruction], r: &Region) -> Result<Vec<usize>, ShaderError> {
    let w = walk(r.query).ok_or(refuse(r.entry, "host ray tracing splice: a sun region with no walk"))?;
    let mut out = Vec::new();
    for inst in list.iter().filter(|i| r.contains(i.offset) && w.runs(i.offset)) {
        let name = inst.name().unwrap_or("");
        let flow = name.starts_with("s_cbranch") || name == "s_branch" || name.contains("saveexec");
        let bad = flow
            || name.starts_with("v_cmpx")
            || name.starts_with("image_bvh")
            || name.starts_with("global_")
            || name.starts_with("flat_")
            || name.starts_with("ds_")
            || name == "v_readfirstlane_b32";
        if bad {
            return Err(refuse(inst.offset, "host ray tracing splice: an instruction a sun walk cannot keep"));
        }
        out.push(inst.offset);
    }
    // Every instruction the table names is one kept.
    let named = w.flags.iter().chain([&w.alpha.from, &w.alpha.to, &w.taken.0]);
    let post = w.post.iter().flat_map(|p| [p.slice.from, p.slice.to, p.stamp.0, p.seen.0, p.moving.0]);
    let patched = w.alpha.patches.iter().chain(w.post.iter().flat_map(|p| p.slice.patches));
    let mut sources = Vec::new();
    for p in patched.clone() {
        if let From::Of(o, _) = p.2 {
            sources.push(o);
        }
    }
    for o in named.copied().chain(post).chain(patched.map(|p| p.0)).chain(sources) {
        if !out.contains(&o) {
            return Err(refuse(o, "host ray tracing splice: a sun walk names an instruction it does not keep"));
        }
    }
    Ok(out)
}

/// The checks of [`super::fingerprint`] for this family: each region's
/// bytes are the code decoded, the node tests are the 32-bit ones at the
/// offsets decoded, all inside the regions.
pub(super) fn fingerprint(native: &NativeProgram, s: &Spliced, regions: &[Region]) -> Result<(), ShaderError> {
    let code = native.patched_code();
    let list = gfx10::decode(&code)?;
    let wrong = |o| refuse(o, "host ray tracing splice: the program is not the one decoded");
    for r in regions {
        let w = walk(r.query).ok_or(wrong(r.entry))?;
        if code_hash(&code, r.entry, r.exit).as_deref() != Some(w.code) {
            return Err(wrong(r.entry));
        }
    }
    let tests: Vec<usize> = list
        .iter()
        .filter(|i| i.name().is_some_and(|n| n.starts_with("image_bvh")))
        .map(|i| i.offset)
        .collect();
    if tests != s.node_tests {
        return Err(wrong(tests.first().copied().unwrap_or(0)));
    }
    for &o in &tests {
        let name = list.binary_search_by_key(&o, |i| i.offset).ok().and_then(|n| list[n].name());
        if name != Some("image_bvh_intersect_ray") || !regions.iter().any(|r| r.contains(o)) {
            return Err(wrong(o));
        }
    }
    Ok(())
}

/// The instructions of `p` inside region `r`, in code order (one copy of
/// each: a loop's copies hold the same instruction).
fn region_insts<'p>(p: &'p Program, r: &Region) -> Vec<&'p Inst> {
    let mut out: Vec<&Inst> = p.blocks.iter().flat_map(|b| &b.insts).filter(|i| r.contains(i.machine.offset)).collect();
    out.sort_by_key(|i| i.machine.offset);
    out.dedup_by_key(|i| i.machine.offset);
    out
}

/// Whether EXEC where region `r` leaves it is EXEC as the region was
/// entered with, on every path: the value the exit instruction reads
/// from EXEC (no EXEC copy) or from its copy is the entry's, through
/// copies (`s_mov_b32`), the old EXEC an `s_*_saveexec_b32` saves, and
/// joins of such values (the largest set that holds; a join outside the
/// region, at the exit, of such values too). The stand-in leaves EXEC as
/// it was, and the copy the splice makes after it is of that EXEC.
fn exec_kept(p: &Program, r: &Region) -> bool {
    let exec = Reg::S(crate::ir::EXEC);
    let at = |o: usize| p.blocks.iter().flat_map(|b| &b.insts).filter(move |i| i.machine.offset == o);
    let entry: Vec<Value> = at(r.entry).filter_map(|i| i.read(exec)).collect();
    let [entry] = entry[..] else { return false };
    // Value -> how it is made: `None` the entry's, else the values it is
    // the same as when they all are.
    let mut made: HashMap<Value, Vec<Value>> = HashMap::new();
    for b in p.blocks.iter().filter(|b| r.contains(b.offset) && b.offset != r.entry) {
        for f in &b.phis {
            made.insert(f.value, f.args.clone());
        }
    }
    for i in p.blocks.iter().flat_map(|b| &b.insts).filter(|i| r.contains(i.machine.offset)) {
        let name = i.name();
        if name == "s_mov_b32" && i.reads.len() == 1 {
            for w in &i.writes {
                made.insert(w.1, vec![i.reads[0].1]);
            }
        } else if name.ends_with("saveexec_b32") && let Some(old) = i.read(exec) {
            for w in i.writes.iter().filter(|w| w.0 != exec) {
                made.insert(w.1, vec![old]);
            }
        }
    }
    let mut same: HashSet<Value> = made.keys().copied().collect();
    same.insert(entry);
    loop {
        let gone: Vec<Value> =
            made.iter().filter(|(v, from)| same.contains(v) && from.iter().any(|f| !same.contains(f))).map(|e| *e.0).collect();
        if gone.is_empty() {
            break;
        }
        for v in gone {
            same.remove(&v);
        }
    }
    let read = Reg::S(r.exec_copy.unwrap_or(crate::ir::EXEC));
    let mut exits = p.blocks.iter().flat_map(|b| &b.insts).filter(|i| i.machine.offset == r.exit).peekable();
    if exits.peek().is_none() {
        return false;
    }
    exits.all(|i| {
        let Some(v) = i.read(read) else { return false };
        if same.contains(&v) {
            return true;
        }
        // a join at the exit of the region's paths
        p.blocks
            .iter()
            .filter(|b| b.offset == r.exit)
            .flat_map(|b| &b.phis)
            .find(|f| f.value == v)
            .is_some_and(|f| f.args.iter().all(|a| same.contains(a)))
    })
}

/// [`super::leaves`] for this family: also EXEC, where the region leaves
/// it as it was entered ([`exec_kept`]).
pub(super) fn leaves(p: &Program, st: &crate::structure::Structured, r: &Region) -> Result<(), ShaderError> {
    if !exec_kept(p, r) {
        return Err(refuse(r.entry, "host ray tracing splice: a sun region does not leave EXEC as it entered"));
    }
    let written = super::written(r);
    let left = super::escaping(p, st, r).map_err(|what| refuse(r.entry, what))?;
    for reg in left {
        let ok = written.contains(&reg) || r.exec_copy.is_some_and(|s| reg == Reg::S(s)) || reg == Reg::S(crate::ir::EXEC);
        if !ok {
            return Err(refuse(r.entry, "host ray tracing splice: a region leaves a value it does not write"));
        }
    }
    let region_writes: HashSet<Reg> = region_insts(p, r).iter().flat_map(|i| i.writes.iter().map(|w| w.0)).collect();
    if written.iter().chain(r.exec_copy.map(Reg::S).as_ref()).any(|reg| !region_writes.contains(reg)) {
        return Err(refuse(r.entry, "host ray tracing splice: a stand-in writes a register its region does not"));
    }
    Ok(())
}

/// What each kept instruction of region `r` reads is what it read on the
/// console: a register no instruction of the region writes (its value on
/// entry, the stand-in's), one a kept instruction before it in the same
/// run writes, or one its walk gives in its place (`patches`; and the
/// same register read again after, until a kept instruction writes it).
/// EXEC is the stand-in's own. The runs: each flag load alone, the alpha
/// test, the test of the hit's surface.
pub(super) fn inputs(p: &Program, r: &Region) -> Result<(), ShaderError> {
    let w = walk(r.query).ok_or(refuse(r.entry, "host ray tracing splice: a sun region with no walk"))?;
    let insts = region_insts(p, r);
    let writes: HashSet<Reg> = insts.iter().flat_map(|i| i.writes.iter().map(|w| w.0)).collect();
    let alpha: &dyn Fn(usize) -> bool = &|o| w.alpha.holds(o);
    let post: &dyn Fn(usize) -> bool = &|o| w.post.as_ref().is_some_and(|p| p.slice.holds(o));
    let mut runs: Vec<(&dyn Fn(usize) -> bool, &[(usize, Reg, From)])> = vec![(alpha, w.alpha.patches)];
    if let Some(p) = &w.post {
        runs.push((post, p.slice.patches));
    }
    for &load in &w.flags {
        let inst = insts.iter().find(|i| i.machine.offset == load).ok_or(refuse(load, "host ray tracing splice: a flag load"))?;
        // `buffer_load_dword v<dst>, v<m>, s[rsrc:rsrc+3], 0 idxen`: `m` is given.
        let gfx10::Fields::Buffer { addr: gfx10::Operand::Vector { reg: m, .. }, .. } = inst.fields else {
            return Err(refuse(load, "host ray tracing splice: a flag load"));
        };
        for reg in crate::ir::operand_reads(p, inst) {
            if reg != Reg::V(m) && reg != Reg::S(crate::ir::EXEC) && writes.contains(&reg) {
                return Err(refuse(load, "host ray tracing splice: a sun flag load reads what its walk changes"));
            }
        }
    }
    for (holds, patches) in runs {
        let mut ours: HashSet<Reg> = HashSet::new();
        for inst in insts.iter().filter(|i| holds(i.machine.offset)) {
            let o = inst.machine.offset;
            ours.extend(patches.iter().filter(|p| p.0 == o).map(|p| p.1));
            for reg in crate::ir::operand_reads(p, inst) {
                if reg != Reg::S(crate::ir::EXEC) && !ours.contains(&reg) && writes.contains(&reg) {
                    return Err(refuse(o, "host ray tracing splice: a kept instruction reads what its walk changes"));
                }
            }
            ours.extend(inst.writes.iter().map(|w| w.0));
        }
    }
    Ok(())
}

/// [`super::build`] for this family: the same checks, and each region's
/// stand-in with its walk's kept instructions before it.
pub(super) fn build(native: &NativeProgram, p: &Program, s: &Spliced) -> Result<Program, ShaderError> {
    let regions = (s.regions)();
    fingerprint(native, s, &regions)?;
    if super::views(native, s).is_none() {
        return Err(refuse(0, "host ray tracing splice: the top levels are not the table entries decoded"));
    }
    let st = crate::structure::structure(p)?;
    for r in &regions {
        leaves(p, &st, r)?;
        inputs(p, r)?;
    }
    let list = gfx10::decode(&native.patched_code())?;
    let mut hosted: Vec<Hosted> = Vec::with_capacity(regions.len());
    for r in &regions {
        hosted.push(Hosted { kept: kept(&list, r)?, ..r.hosted() });
    }
    crate::spill::build_hosted(native, &hosted)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `VICTORY_HOST_RT_SUN` is a list like `VICTORY_HOST_RT_IC`, and the
    /// program is spliced only with the probe tracer's switch as well.
    #[test]
    fn the_sun_trace_needs_both_switches() {
        let hash = |s: &str| u64::from_str_radix(s, 16).unwrap();
        let was = (super::super::TEST_PROBES.get(), TEST_TRACE.get());
        for (probes, trace) in [(false, false), (true, false), (false, true), (true, true)] {
            super::super::TEST_PROBES.set(Some(probes));
            TEST_TRACE.set(Some(trace));
            assert_eq!(super::super::spliced(hash(TRACE)).is_some(), probes && trace);
            assert_eq!(super::super::spliced_named(TRACE).is_some(), probes && trace);
            for other in [UPSAMPLE, LEAK, LEAK_UPSAMPLE] {
                assert!(super::super::spliced(hash(other)).is_none());
            }
        }
        super::super::TEST_PROBES.set(was.0);
        TEST_TRACE.set(was.1);
        assert!(super::super::ic_names(Some("Trace , x"), TRANSLATED[0]));
    }

    /// Each walk is its region's, patches what it keeps, and a region
    /// reads its ray: origin, the sun's direction, TMin and TMax.
    #[test]
    fn walks_and_regions_agree() {
        let regions = trace_regions();
        assert_eq!(regions.len(), TRACE_WALKS.len());
        for (r, w) in regions.iter().zip(&TRACE_WALKS) {
            assert_eq!(r.query, w.query);
            assert!(std::ptr::eq(super::super::program_of(r.query as u8).unwrap(), &TRACE_PROGRAM));
            assert_eq!(w.direction, DIRECTION);
            let mut reads: Vec<u8> = w.origin.to_vec();
            reads.extend(w.direction);
            reads.push(w.t_min);
            reads.extend(w.t_max);
            assert_eq!(r.vectors, reads, "{:?}", r.query);
            assert!(usize::from(w.top) < TRACE_PROGRAM.tlas.len());
            for o in w.flags.iter().chain([&w.alpha.from, &w.alpha.to, &w.taken.0]) {
                assert!(r.contains(*o) && w.runs(*o), "{o:#x}");
            }
            for p in w.alpha.patches {
                assert!(w.alpha.holds(p.0), "{:#x}", p.0);
            }
            for &k in w.alpha.skip {
                assert!((w.alpha.from..=w.alpha.to).contains(&k) && !w.runs(k));
            }
            assert_eq!(w.post.is_some(), r.exec_copy.is_some());
        }
    }
}
