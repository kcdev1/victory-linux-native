//! The distant sun family's other walks (`VICTORY_HOST_RT_WALKS`, off by
//! default; only with `VICTORY_HOST_RT=probes`): the programs
//! `super::sun` names but does not splice, each behind an entry of its own.
//!
//! | entry | program | walks | top levels |
//! |---|---|---|---|
//! | `upsample` | `17829ac71aab4e8d` `CS_RTDistantShadowTraceTemporalUpsample4X32_Tiled` | 2 | t355, t356 |
//! | `leak` | `e8c962358d862e3f` `CS_RTDistantShadowTraceLeakPlug32_Tiled` | 1 far, 4 | t357, then t355, t356 |
//! | `leakup` | `afeea48bbb9913ad` `CS_RTDistantShadowTraceLeakPlugTemporalUpsample4X32_Tiled` | 1 far, 2 | t357, then t355, t356 |
//!
//! Their walks are of the kind `super::sun` decodes for `a1b20bc47e3c9597`
//! (`trace`): a wave32 walk by hand over the 32-bit node test, the top level
//! walked once for the wave and each lane's bottom levels by itself, mask
//! 0xA0, back faces culled as the instance says, a triangle opaque by its
//! geometry's flag and its instance's force bits, the title's alpha test
//! for the others, and the first triangle taken ending the lane's walk. The
//! stand-ins, the checks and the lowering are that family's
//! (`emit/hosted_sun.rs`); only the tables differ, and they are read from
//! each program's own code.
//!
//! `upsample` (17829ac7), read against `trace`'s walks A and B:
//!
//! | walk | region | top level | as `trace`'s | leaves |
//! |---|---|---|---|---|
//! | U1 | `[0x900, 0x199c)` | t355 (table dword 24, 0x7ec) | A | v27 = -1 for a hit; v25 = 1 for a hit on a moving surface |
//! | U2, U1's misses | `[0x1a3c, 0x28f0)` | t356 (table dword 8, 0x19c4) | B | v28 not 0 for a hit (here 1), v26 = the hit's `t` (a miss: TMax as it was) |
//!
//! - The ray: origin v19, v20, v21 (`P` plus a bias along the normal, less
//!   4096 `d`: 0x8a8-0x8dc), direction v17, v18, v22 (`cb[s10]`, `cb[s14]`,
//!   `cb[s18]`, moved there at 0x5a8, 0x4fc, 0x628; the alpha test's hit
//!   point reads the same three SGPRs), TMin v25 (U1) and v24 (U2), TMax
//!   4096 less TMin (U1: 0x91c, inside the region) and v26 (U2: 0x1a18,
//!   before it); `t` taken in `[TMin, TMax)` (0x1380, 0x24a8).
//! - The lanes that walk: `s29` (U1, 0x908) and `s30` (U2, 0x1a44) are
//!   EXEC and `s78` where the top level's root node is not empty; `s78` is
//!   EXEC as the program was entered (0x2c), so with EXEC inside it they
//!   are EXEC, as in `trace` (the "lane mask held in a scalar register"
//!   of the sun notes is the launched lanes).
//! - Mask 0xA0 (0xbc4, 0x1cec); the cull sign times 1 (0x1084, 0x21ac);
//!   opaque by `inst flags >> 4 & 3` and the geometry's bit (0x13c4,
//!   0x24e8); the first triangle taken ends the walk (0x15e0, 0x2708).
//! - The candidate code: `t340[m]` dword 1 (0x1494, 0x25bc) and dword 0
//!   (0x14bc, 0x25e4) through `s[52:55]`, and the alpha test as `trace`'s
//!   but scheduled otherwise: here it loads the descriptors of `t347` and
//!   `t351` itself (`s_load_dwordx4` from the table at `s[4:5]`, 0x14ec,
//!   0x14f4), and the sampler's words 0x92, 0xc00000 and 0 are set once
//!   before the loop (0x92c, 0x938, 0x940 and 0x1a5c, 0x1a60, 0x1a68; no
//!   other instruction of the region writes s60, s61 or s63), so these are
//!   kept too ([`super::sun::Slice::before`]).
//! - U1's test of the hit's surface (0x1898-0x1980) is A's, with the
//!   frame's stamp loaded through a descriptor it loads itself (0x1898).
//!
//! `leak` (e8c96235): first a far walk L0 on t357 (see [`LEAK_FAR`]: no
//! candidate code, opaque triangles only, mask 0x10, no culling, any hit
//! within 20), then four walks that are `trace`'s A, B, C, D instruction
//! for instruction but for registers and offsets (L1 `[0x1680, 0x2698)`,
//! L2 `[0x2720, 0x3560)`, L3 `[0x3a80, 0x4a90)`, L4 `[0x4b14, 0x5950)`;
//! L3's and L4's alpha tests are scheduled otherwise, their sampler's words
//! set inside them). Its far structure holds what the title builds there
//! (the 2 instances of each build, `super::sun`'s notes), so L0 is spliced
//! as it is.
//!
//! `leakup` (afeea48b): `leak`'s far walk then `upsample`'s two, each
//! scheduled otherwise (see [`LEAKUP_FAR`], [`LEAK_UPSAMPLE_WALKS`]).
//!
//! What is not the console's is what `trace`'s splice says (see
//! `super::sun`): with several occluders on one ray, U2's distance and U1's
//! moving bit may be another triangle's; the node-visit budget and the top
//! level stack's limit are not reproduced; a query stops after
//! `hosted::MOST_CANDIDATES` candidates.

use super::sun::{From, Post, Slice, Walk};
use super::{Out, Query, Region, Spliced};
use crate::ShaderError;
use crate::gfx10;
use crate::ir::{Hosted, Program, Reg};
use crate::native::NativeProgram;

/// The family's switch.
pub const SWITCH: &str = "VICTORY_HOST_RT_WALKS";

/// `CS_RTDistantShadowTraceTemporalUpsample4X32_Tiled`, spliced with
/// `upsample`.
pub const UPSAMPLE: &str = super::sun::UPSAMPLE;

/// The switch's entries that change a translation, each with the record
/// the shader cache key holds for it (the program's own, with its hash),
/// in the key's order.
pub const TRANSLATED: [(&str, &str); 3] = [
    ("upsample", "host rt walks upsample 17829ac71aab4e8d"),
    ("leak", "host rt walks leak e8c962358d862e3f"),
    ("leakup", "host rt walks leakup afeea48bbb9913ad"),
];

/// `CS_RTDistantShadowTraceLeakPlugTemporalUpsample4X32_Tiled`, spliced with
/// `leakup`.
pub const LEAK_UPSAMPLE: &str = super::sun::LEAK_UPSAMPLE;

/// `CS_RTDistantShadowTraceLeakPlug32_Tiled`, spliced with `leak`.
pub const LEAK: &str = super::sun::LEAK;

/// `upsample`: views 24 (t356, table dword 8: walk U2) and 25 (t355, table
/// dword 24: walk U1).
pub static UPSAMPLE_PROGRAM: Spliced = Spliced {
    hash: UPSAMPLE,
    tlas: &[(356, 8), (355, 24)],
    first_view: 24,
    node_tests: &[0x9d4, 0x1110, 0x1afc, 0x2238],
    named: &[],
    rsrc: 52,
    regions: upsample_regions,
};

/// The views (`k` of `t<SLOT_TLAS + k>`) of this family: the first, and
/// one past the last.
pub const VIEWS: (u8, u8) = (24, 32);

/// `leak`: views 26 (t357, table dword 40: walk L0), 27 (t356, table dword
/// 8: walks L2, L4) and 28 (t355, table dword 24: walks L1, L3).
pub static LEAK_PROGRAM: Spliced = Spliced {
    hash: LEAK,
    tlas: &[(357, 40), (356, 8), (355, 24)],
    first_view: 26,
    node_tests: &[0x978, 0x1060, 0x1728, 0x1e10, 0x27b8, 0x2ea0, 0x3b28, 0x4208, 0x4ba8, 0x5290],
    named: &[],
    rsrc: 68,
    regions: leak_regions,
};

/// `leakup`: views 29 (t357, table dword 40: walk F0), 30 (t356, table
/// dword 8: walk F2) and 31 (t355, table dword 24: walk F1).
pub static LEAK_UPSAMPLE_PROGRAM: Spliced = Spliced {
    hash: LEAK_UPSAMPLE,
    tlas: &[(357, 40), (356, 8), (355, 24)],
    first_view: 29,
    node_tests: &[0x9e4, 0x1118, 0x17e0, 0x1f18, 0x28e0, 0x3018],
    named: &[],
    rsrc: 56,
    regions: leak_upsample_regions,
};

/// A far walk (`leak`'s L0): no candidate code, nothing kept. Opaque
/// triangles only (the geometry's flag and the instance's force bits give
/// 1; any other triangle is passed by untested), none culled (the cull
/// sign times 0), instance mask [`Far::mask`], `0 <= t < TMax` with TMax a
/// constant, and the first triangle taken ends the walk.
#[derive(Debug)]
pub struct Far {
    pub query: Query,
    /// Which of its program's top levels it walks.
    pub top: u8,
    /// The ray's origin (VGPRs) and direction (the wave's: SGPRs, or a
    /// VGPR every lane holds alike).
    pub origin: [u8; 3],
    pub direction: [Reg; 3],
    /// TMax, a float's bits.
    pub t_max: u32,
    pub mask: u32,
    /// The first 16 hex digits of the BLAKE3 of the region's bytes.
    pub code: &'static str,
}

/// `leak`'s far walk L0 (`[0x8f4, 0x14f8)`, t357 at table dword 40, 0x7d0):
/// from `p` less a bias along the normal (v17, v26, v29, 0x8dc-0x8ec)
/// along the wave's direction (`s46`, `s45`, `s74`: 0x948-0x95c) to 20.0
/// (0x8f8), instance mask 0x10 (`inst+48 >> 28 & 1`, 0xb6c), no culling
/// (0xfdc), only triangles whose force bits and geometry flag give 1
/// (0x1298-0x12e4: any other is passed by, procedural ones too), taken in
/// `0 <= t < 20` (0x130c, 0x1318), the first one taken ending the walk
/// (0x1320, 0x1438). It leaves v31 not 0 for a hit (the title's triangle
/// node, 0x1328; here 1) and v32 the nodes visited (0x918; the code after
/// it shadows a ray past 0xfffe as well, 0x151c: here 0, as the other
/// splices leave the budget out). The region ends at 0x14f8, where the
/// walk's skip branch (0x82c, the top level empty) lands; the console's
/// walk goes on to 0x1500 past `v32 = v31` there, which after the stand-in
/// leaves v32 at 1 for a hit, 0 for a miss: under the budget either way.
pub static LEAK_FAR: Far = Far {
    query: Query::LeakFar,
    top: 0,
    origin: [17, 26, 29],
    direction: [s(46), s(45), s(74)],
    t_max: 0x41a0_0000,
    mask: 0x10,
    code: "15e70e59981eaeab",
};

/// `leakup`'s far walk F0 (`[0x944, 0x15b4)`, t357 at table dword 40,
/// 0x830): `leak`'s L0 scheduled otherwise. From v24, v30, v32 (0x928-
/// 0x93c) along the wave's direction (`s61`, v63 = `-s14`, `s60`:
/// 0x9b8-0x9c4, 0x50c) to 20.0 (0x94c), mask 0x10 (0xbdc), no culling
/// (0x108c), opaque triangles only (0x1350-0x139c), `0 <= t < 20` (0x13c4,
/// 0x13d0), the first taken ending the walk (0x13d8). It leaves v33 not 0
/// for a hit (0x13e0) and v35 the nodes visited (0x15d4); its region ends
/// at 0x15b4 (`v35 = v33`, where the skip branch at 0x8a4 lands) as L0's.
pub static LEAKUP_FAR: Far = Far {
    query: Query::LeakUpFar,
    top: 0,
    origin: [24, 30, 32],
    direction: [s(61), v(63), s(60)],
    t_max: 0x41a0_0000,
    mask: 0x10,
    code: "2f44383d6cef1921",
};

/// Every far walk of this family's.
pub static FARS: [&Far; 2] = [&LEAK_FAR, &LEAKUP_FAR];

/// The far walk of a region of this family's.
pub fn far(query: Query) -> Option<&'static Far> {
    FARS.iter().copied().find(|f| f.query == query)
}

const fn v(r: u8) -> Reg {
    Reg::V(r)
}

const fn s(r: u8) -> Reg {
    Reg::S(r)
}

/// The two walks of `upsample` (see the module notes).
pub static UPSAMPLE_WALKS: [Walk; 2] = [
    Walk {
        query: Query::SunUpNear,
        top: 1,
        origin: [19, 20, 21],
        direction: [17, 18, 22],
        t_min: 25,
        t_max: None,
        flags: [0x1494, 0x14bc],
        alpha: Slice {
            from: 0x14ec,
            to: 0x15d0,
            // the instance's ID through its node, and the two first-lane reads
            skip: &[0x150c, 0x1528, 0x1560],
            // the sampler's words 0x92, 0xc00000 and 0 (s60, s61, s63)
            before: &[0x92c, 0x938, 0x940],
            patches: &[
                (0x14fc, v(48), From::T),
                (0x1518, v(49), From::Id),
                (0x1534, s(36), From::Of(0x1518, v(50))),
                (0x156c, s(37), From::Of(0x155c, v(49))),
                (0x15b4, v(46), From::M),
            ],
        },
        taken: (0x15d0, 46),
        post: Some(Post {
            slice: Slice {
                from: 0x1898,
                to: 0x1980,
                // EXEC kept in s0, narrowed to the stamp's lanes, the branch over them
                skip: &[0x18c0, 0x18c8, 0x18cc],
                before: &[],
                patches: &[(0x18a4, v(25), From::Group)],
            },
            stamp: (0x18b8, 1),
            seen: (0x18ac, 28),
            moving: (0x1980, 27),
        }),
        code: "0b2bb8eb64710e77",
    },
    Walk {
        query: Query::SunUpMain,
        top: 0,
        origin: [19, 20, 21],
        direction: [17, 18, 22],
        t_min: 24,
        t_max: Some(26),
        flags: [0x25bc, 0x25e4],
        alpha: Slice {
            from: 0x2614,
            to: 0x26f8,
            skip: &[0x2634, 0x2650, 0x2688],
            before: &[0x1a5c, 0x1a60, 0x1a68],
            patches: &[
                (0x2624, v(47), From::T),
                (0x2640, v(48), From::Id),
                (0x265c, s(36), From::Of(0x2640, v(49))),
                (0x2694, s(37), From::Of(0x2684, v(48))),
                (0x26dc, v(45), From::M),
            ],
        },
        taken: (0x26f8, 45),
        post: None,
        code: "6a49379efb150698",
    },
];

/// The regions of `upsample`: each reads its ray and writes what its walk
/// leaves (see the module notes).
pub fn upsample_regions() -> Vec<Region> {
    use Out::*;
    vec![
        Region {
            query: Query::SunUpNear,
            entry: 0x900,
            exit: 0x199c,
            holes: &[],
            materials: &[],
            vectors: &[19, 20, 21, 17, 18, 22, 25],
            scalars: &[],
            outs: &[(27, SunHit), (25, SunMoving)],
            // 0x199c restores EXEC from s8, saved at 0x17e0.
            exec_copy: Some(8),
        },
        Region {
            query: Query::SunUpMain,
            entry: 0x1a3c,
            exit: 0x28f0,
            holes: &[],
            materials: &[],
            vectors: &[19, 20, 21, 17, 18, 22, 24, 26],
            scalars: &[],
            outs: &[(28, Hit), (26, SunT)],
            // (0x2940 restores EXEC from s15, saved at 0x19bc)
            exec_copy: None,
        },
    ]
}

/// The four walks of `leak` of the sun trace's kind, each its walk's
/// instruction for instruction (offsets and registers aside) but for L3's
/// and L4's alpha tests, scheduled otherwise (see the module notes).
pub static LEAK_WALKS: [Walk; 4] = [
    Walk {
        query: Query::LeakNear,
        top: 2,
        origin: [18, 19, 20],
        direction: [14, 15, 16],
        t_min: 24,
        t_max: None,
        flags: [0x2194, 0x21bc],
        alpha: Slice {
            from: 0x21ec,
            to: 0x22d4,
            skip: &[0x220c, 0x2234, 0x2268],
            before: &[],
            patches: &[
                (0x21ec, v(50), From::T),
                (0x2218, v(48), From::M),
                (0x2224, v(51), From::Id),
                (0x2240, s(24), From::Of(0x222c, v(51))),
                (0x226c, s(24), From::Of(0x2264, v(52))),
            ],
        },
        taken: (0x22d4, 48),
        post: Some(Post {
            slice: Slice {
                from: 0x25a0,
                to: 0x267c,
                skip: &[0x25ac, 0x25c4, 0x25c8],
                before: &[],
                patches: &[(0x25b0, v(24), From::Group)],
            },
            stamp: (0x25a0, 2),
            seen: (0x25b8, 26),
            moving: (0x267c, 25),
        }),
        code: "4cc58dcdd0d27b47",
    },
    Walk {
        query: Query::LeakMain,
        top: 1,
        origin: [18, 19, 20],
        direction: [14, 15, 16],
        t_min: 23,
        t_max: Some(21),
        flags: [0x3224, 0x324c],
        alpha: Slice {
            from: 0x327c,
            to: 0x3364,
            skip: &[0x329c, 0x32c4, 0x32f8],
            before: &[],
            patches: &[
                (0x327c, v(49), From::T),
                (0x32a8, v(47), From::M),
                (0x32b4, v(50), From::Id),
                (0x32d0, s(24), From::Of(0x32bc, v(50))),
                (0x32fc, s(24), From::Of(0x32f4, v(51))),
            ],
        },
        taken: (0x3364, 47),
        post: None,
        code: "73190a7f41e69813",
    },
    Walk {
        query: Query::LeakNearAgain,
        top: 2,
        origin: [17, 18, 19],
        direction: [14, 15, 16],
        t_min: 23,
        t_max: None,
        flags: [0x458c, 0x45b4],
        alpha: Slice {
            from: 0x45e4,
            to: 0x46cc,
            skip: &[0x4600, 0x4624, 0x4660],
            before: &[],
            patches: &[
                (0x45e4, v(49), From::T),
                (0x4608, v(47), From::M),
                (0x4614, v(50), From::Id),
                (0x4630, s(32), From::Of(0x461c, v(50))),
                (0x4664, s(32), From::Of(0x465c, v(51))),
            ],
        },
        taken: (0x46cc, 47),
        post: Some(Post {
            slice: Slice {
                from: 0x4998,
                to: 0x4a74,
                skip: &[0x49a4, 0x49bc, 0x49c0],
                before: &[],
                patches: &[(0x49a8, v(23), From::Group)],
            },
            stamp: (0x4998, 3),
            seen: (0x49b0, 25),
            moving: (0x4a74, 24),
        }),
        code: "4a63d3e162bdcdef",
    },
    Walk {
        query: Query::LeakMainAgain,
        top: 1,
        origin: [17, 18, 19],
        direction: [14, 15, 16],
        t_min: 21,
        t_max: Some(22),
        flags: [0x5614, 0x563c],
        alpha: Slice {
            from: 0x566c,
            to: 0x5754,
            skip: &[0x5688, 0x56ac, 0x56e8],
            before: &[],
            patches: &[
                (0x566c, v(48), From::T),
                (0x5690, v(46), From::M),
                (0x569c, v(49), From::Id),
                (0x56b8, s(32), From::Of(0x56a4, v(49))),
                (0x56ec, s(32), From::Of(0x56e4, v(50))),
            ],
        },
        taken: (0x5754, 46),
        post: None,
        code: "c4fa6a3e14ba3cc8",
    },
];

/// The regions of `leak`: L0 (see [`LEAK_FAR`]), then L1-L4 as the sun
/// trace's A-D.
pub fn leak_regions() -> Vec<Region> {
    use Out::*;
    vec![
        Region {
            query: Query::LeakFar,
            entry: 0x8f4,
            exit: 0x14f8,
            holes: &[],
            materials: &[],
            vectors: &[17, 26, 29],
            scalars: &[46, 45, 74],
            outs: &[(31, Hit), (32, Zero)],
            exec_copy: None,
        },
        Region {
            query: Query::LeakNear,
            entry: 0x1680,
            exit: 0x2698,
            holes: &[],
            materials: &[],
            vectors: &[18, 19, 20, 14, 15, 16, 24],
            scalars: &[],
            outs: &[(25, SunHit), (24, SunMoving)],
            // 0x2698 restores EXEC from s1, saved at 0x24e8.
            exec_copy: Some(1),
        },
        Region {
            query: Query::LeakMain,
            entry: 0x2720,
            exit: 0x3560,
            holes: &[],
            materials: &[],
            vectors: &[18, 19, 20, 14, 15, 16, 23, 21],
            scalars: &[],
            outs: &[(29, Hit), (21, SunT)],
            exec_copy: None,
        },
        Region {
            query: Query::LeakNearAgain,
            entry: 0x3a80,
            exit: 0x4a90,
            holes: &[],
            materials: &[],
            vectors: &[17, 18, 19, 14, 15, 16, 23],
            scalars: &[],
            outs: &[(24, SunHit), (23, SunMoving)],
            // 0x4a90 restores EXEC from s2, saved at 0x48e0.
            exec_copy: Some(2),
        },
        Region {
            query: Query::LeakMainAgain,
            entry: 0x4b14,
            exit: 0x5950,
            holes: &[],
            materials: &[],
            vectors: &[17, 18, 19, 14, 15, 16, 21, 22],
            scalars: &[],
            outs: &[(28, Hit), (22, SunT)],
            exec_copy: None,
        },
    ]
}

/// The two walks of `leakup` of the sun trace's kind: `upsample`'s U1 and
/// U2 scheduled otherwise (the alpha test the same instructions, the
/// sampler's words set before each loop: 0x176c-0x1784, 0x285c-0x2880).
pub static LEAK_UPSAMPLE_WALKS: [Walk; 2] = [
    Walk {
        query: Query::LeakUpNear,
        top: 2,
        origin: [21, 22, 23],
        direction: [18, 19, 20],
        t_min: 28,
        t_max: None,
        flags: [0x229c, 0x22c4],
        alpha: Slice {
            from: 0x22f4,
            to: 0x23d0,
            skip: &[0x230c, 0x2328, 0x2360],
            before: &[0x176c, 0x1774, 0x177c, 0x1784],
            patches: &[
                (0x2304, v(54), From::T),
                (0x2318, v(55), From::Id),
                (0x2334, s(36), From::Of(0x2318, v(56))),
                (0x236c, s(37), From::Of(0x235c, v(55))),
                (0x23b4, v(52), From::M),
            ],
        },
        taken: (0x23d0, 52),
        post: Some(Post {
            slice: Slice {
                from: 0x2698,
                to: 0x2774,
                skip: &[0x26a4, 0x26bc, 0x26c0],
                before: &[],
                patches: &[(0x26a8, v(28), From::Group)],
            },
            stamp: (0x2698, 3),
            seen: (0x26b0, 30),
            moving: (0x2774, 29),
        }),
        code: "6e8db65a2ff9fbc4",
    },
    Walk {
        query: Query::LeakUpMain,
        top: 1,
        origin: [21, 22, 23],
        direction: [18, 19, 20],
        t_min: 27,
        t_max: Some(25),
        flags: [0x339c, 0x33c4],
        alpha: Slice {
            from: 0x33f4,
            to: 0x34d0,
            skip: &[0x340c, 0x3428, 0x3460],
            before: &[0x285c, 0x2870, 0x2878, 0x2880],
            patches: &[
                (0x3404, v(53), From::T),
                (0x3418, v(54), From::Id),
                (0x3434, s(36), From::Of(0x3418, v(55))),
                (0x346c, s(37), From::Of(0x345c, v(54))),
                (0x34b4, v(51), From::M),
            ],
        },
        taken: (0x34d0, 51),
        post: None,
        code: "9c5b5a91db04f287",
    },
];

/// The regions of `leakup`: F0 (see [`LEAKUP_FAR`]), then F1 and F2 as
/// `upsample`'s U1 and U2.
pub fn leak_upsample_regions() -> Vec<Region> {
    use Out::*;
    vec![
        Region {
            query: Query::LeakUpFar,
            entry: 0x944,
            exit: 0x15b4,
            holes: &[],
            materials: &[],
            vectors: &[24, 30, 32, 63],
            scalars: &[61, 60],
            outs: &[(33, Hit), (35, Zero)],
            exec_copy: None,
        },
        Region {
            query: Query::LeakUpNear,
            entry: 0x1720,
            exit: 0x2790,
            holes: &[],
            materials: &[],
            vectors: &[21, 22, 23, 18, 19, 20, 28],
            scalars: &[],
            outs: &[(29, SunHit), (28, SunMoving)],
            // 0x2790 restores EXEC from s2, saved at 0x25e0.
            exec_copy: Some(2),
        },
        Region {
            query: Query::LeakUpMain,
            entry: 0x2830,
            exit: 0x36c8,
            holes: &[],
            materials: &[],
            vectors: &[21, 22, 23, 18, 19, 20, 27, 25],
            scalars: &[],
            outs: &[(30, Hit), (25, SunT)],
            exec_copy: None,
        },
    ]
}

/// Every walk table of this family's, for `super::sun::walk`.
pub static WALKS: [&[Walk]; 3] = [&UPSAMPLE_WALKS, &LEAK_WALKS, &LEAK_UPSAMPLE_WALKS];

/// Every program of this family's, with its entry and its walks of the sun
/// trace's kind.
static OURS: [(&Spliced, &str, &[Walk]); 3] = [
    (&UPSAMPLE_PROGRAM, "upsample", &UPSAMPLE_WALKS),
    (&LEAK_PROGRAM, "leak", &LEAK_WALKS),
    (&LEAK_UPSAMPLE_PROGRAM, "leakup", &LEAK_UPSAMPLE_WALKS),
];

/// The first 16 hex digits of the BLAKE3 of region `r`'s bytes as its walk
/// decoded them.
fn decoded(r: &Region) -> Option<&'static str> {
    super::sun::walk(r.query).map(|w| w.code).or_else(|| far(r.query).map(|f| f.code))
}

fn refuse(offset: usize, what: &'static str) -> ShaderError {
    ShaderError::Unsupported { offset, what }
}

/// [`super::build`] for this family: the sun trace's checks (`super::sun`)
/// for every region, but those of the kind's walk alone for its walks
/// (what they keep reads what it read on the console), and each region's
/// stand-in with what its walk keeps before it (a far walk keeps nothing).
pub(super) fn build(native: &NativeProgram, p: &Program, s: &Spliced) -> Result<Program, ShaderError> {
    let regions = (s.regions)();
    // Each region's bytes are the code decoded; the node tests are the
    // 32-bit ones at the offsets decoded, all inside the regions.
    let code = native.patched_code();
    let list = gfx10::decode(&code)?;
    let wrong = |o| refuse(o, "host ray tracing splice: the program is not the one decoded");
    for r in &regions {
        let want = decoded(r).ok_or(wrong(r.entry))?;
        if super::sun::code_hash(&code, r.entry, r.exit).as_deref() != Some(want) {
            return Err(wrong(r.entry));
        }
    }
    let tests: Vec<usize> =
        list.iter().filter(|i| i.name().is_some_and(|n| n.starts_with("image_bvh"))).map(|i| i.offset).collect();
    if tests != s.node_tests {
        return Err(wrong(tests.first().copied().unwrap_or(0)));
    }
    for &o in &tests {
        let name = list.binary_search_by_key(&o, |i| i.offset).ok().and_then(|n| list[n].name());
        if name != Some("image_bvh_intersect_ray") || !regions.iter().any(|r| r.contains(o)) {
            return Err(wrong(o));
        }
    }
    if super::views(native, s).is_none() {
        return Err(refuse(0, "host ray tracing splice: the top levels are not the table entries decoded"));
    }
    let st = crate::structure::structure(p)?;
    for r in &regions {
        super::sun::leaves(p, &st, r)?;
        if super::sun::walk(r.query).is_some() {
            super::sun::inputs(p, r)?;
        }
    }
    let mut hosted: Vec<Hosted> = Vec::with_capacity(regions.len());
    for r in &regions {
        let kept = if super::sun::walk(r.query).is_some() { super::sun::kept(&list, r)? } else { Vec::new() };
        hosted.push(Hosted { kept, ..r.hosted() });
    }
    crate::spill::build_hosted(native, &hosted)
}

/// The regions of `s`, one of this family's (for its tests elsewhere).
pub fn regions(s: &Spliced) -> Vec<Region> {
    (s.regions)()
}

/// Whether `s` is one of this family's.
pub fn owns(s: &Spliced) -> bool {
    OURS.iter().any(|o| std::ptr::eq(o.0, s))
}

/// Whether `s`, one of this family's, is spliced in this process.
pub fn on(s: &Spliced) -> bool {
    OURS.iter().any(|o| std::ptr::eq(o.0, s) && entry_on(o.1))
}

/// `VICTORY_HOST_RT_WALKS` with `upsample` in it (and `super::probes_on`):
/// [`UPSAMPLE_PROGRAM`] is spliced. Off by default; the shader cache key
/// holds a record of its own for it.
pub fn upsample_on() -> bool {
    entry_on("upsample")
}

/// `VICTORY_HOST_RT_WALKS` with `leak` in it (and `super::probes_on`):
/// [`LEAK_PROGRAM`] is spliced. Off by default; the shader cache key holds
/// a record of its own for it.
pub fn leak_on() -> bool {
    entry_on("leak")
}

/// `VICTORY_HOST_RT_WALKS` with `leakup` in it (and `super::probes_on`):
/// [`LEAK_UPSAMPLE_PROGRAM`] is spliced. Off by default; the shader cache
/// key holds a record of its own for it.
pub fn leakup_on() -> bool {
    entry_on("leakup")
}

/// Whether entry `name` of the switch is on (with `super::probes_on`).
pub fn entry_on(name: &str) -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_WALKS.get() {
        return on.split(',').any(|n| n == name) && super::probes_on();
    }
    static VALUE: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
    super::probes_on() && names(VALUE.get_or_init(|| std::env::var(SWITCH).ok()).as_deref(), name)
}

/// Whether a stand-in of this family's spliced in this process runs the
/// kept instruction at `offset`.
pub fn kept_anywhere(offset: usize) -> bool {
    OURS.iter().any(|o| entry_on(o.1) && o.2.iter().any(|w| w.runs(offset)))
}

/// Whether the list `value` names `name` (case aside), as
/// `super::ic_names`.
pub fn names(value: Option<&str>, name: &str) -> bool {
    super::ic_names(value, name)
}

#[cfg(test)]
thread_local! {
    /// The switch's entries in tests (comma-separated, exact).
    pub(crate) static TEST_WALKS: std::cell::Cell<Option<&'static str>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Each entry splices its program only, and only with the probe
    /// tracer's switch as well; the sun trace's own switch splices none of
    /// them.
    #[test]
    fn each_entry_needs_its_own_switch_and_probes() {
        let hash = |s: &str| u64::from_str_radix(s, 16).unwrap();
        let was = (super::super::TEST_PROBES.get(), TEST_WALKS.get(), super::super::sun::TEST_TRACE.get());
        super::super::sun::TEST_TRACE.set(Some(true));
        for probes in [false, true] {
            super::super::TEST_PROBES.set(Some(probes));
            for (entry, _) in TRANSLATED {
                TEST_WALKS.set(None);
                for (s, name, _) in OURS {
                    assert!(super::super::spliced(hash(s.hash)).is_none(), "{name}");
                }
                TEST_WALKS.set(Some(entry));
                for (s, name, _) in OURS {
                    assert_eq!(super::super::spliced(hash(s.hash)).is_some(), probes && name == entry, "{name}");
                    assert_eq!(super::super::spliced_named(s.hash).is_some(), probes && name == entry, "{name}");
                }
            }
        }
        super::super::TEST_PROBES.set(was.0);
        TEST_WALKS.set(was.1);
        super::super::sun::TEST_TRACE.set(was.2);
        assert!(names(Some(" Upsample , x"), "upsample"));
        assert!(!names(Some("upsampled"), "upsample"));
        for (entry, record) in TRANSLATED {
            let (s, ..) = OURS.iter().find(|o| o.1 == entry).unwrap();
            assert!(record.ends_with(s.hash), "{record}");
        }
    }

    /// Each walk is its region's, patches what it keeps, reads its ray,
    /// and its views are the family's own, past every other family's.
    #[test]
    fn walks_and_regions_agree() {
        for (s, _, walks) in OURS {
            let regions = (s.regions)();
            assert!(s.first_view >= VIEWS.0 && s.first_view + s.tlas.len() as u8 <= VIEWS.1);
            let fars: Vec<&Region> = regions.iter().filter(|r| far(r.query).is_some()).collect();
            for r in &fars {
                let f = far(r.query).unwrap();
                assert!(std::ptr::eq(super::super::program_of(r.query as u8).unwrap(), s));
                let mut vectors = f.origin.to_vec();
                let mut scalars = Vec::new();
                for d in f.direction {
                    match d {
                        Reg::V(x) => vectors.push(x),
                        Reg::S(x) => scalars.push(x),
                        other => panic!("{other:?}"),
                    }
                }
                assert_eq!((r.vectors, r.scalars), (&vectors[..], &scalars[..]));
                assert!(usize::from(f.top) < s.tlas.len() && r.exec_copy.is_none());
            }
            let regions: Vec<&Region> = regions.iter().filter(|r| far(r.query).is_none()).collect();
            assert_eq!(regions.len(), walks.len());
            for (r, w) in regions.iter().zip(walks.iter()) {
                assert_eq!(r.query, w.query);
                assert!(std::ptr::eq(super::super::program_of(r.query as u8).unwrap(), s));
                assert!(std::ptr::eq(super::super::sun::walk(r.query).unwrap(), w));
                let mut reads: Vec<u8> = w.origin.to_vec();
                reads.extend(w.direction);
                reads.push(w.t_min);
                reads.extend(w.t_max);
                assert_eq!(r.vectors, reads, "{:?}", r.query);
                assert!(usize::from(w.top) < s.tlas.len());
                for o in w.flags.iter().chain([&w.alpha.from, &w.alpha.to, &w.taken.0]) {
                    assert!(r.contains(*o) && w.runs(*o), "{o:#x}");
                }
                for p in w.alpha.patches.iter().chain(w.post.iter().flat_map(|p| p.slice.patches)) {
                    assert!(w.runs(p.0), "{:#x}", p.0);
                }
                for &k in w.alpha.skip {
                    assert!((w.alpha.from..=w.alpha.to).contains(&k) && !w.runs(k));
                }
                for &k in w.alpha.before {
                    assert!(r.contains(k) && k < w.alpha.from && w.runs(k), "{k:#x}");
                }
                assert_eq!(w.post.is_some(), r.exec_copy.is_some());
            }
        }
    }
}
