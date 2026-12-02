//! The reflection tracer's in-loop alpha test as kept code
//! (`6d7fe7745ab9c6d8`, [`super::REFLECT_RAYS`]; `VICTORY_HOST_RT_REFLECT=
//! rays-lane`, the per-lane form, spliced whole: [`RAYS_PROGRAM`]): what of the title's instructions a
//! stand-in runs per candidate, inside a host ray query's loop, and what it
//! gives them in place of what the console read through node pointers.
//!
//! The test of loops 1, 2 and 5 (template A: the budget `v_cmpx_lt_u32
//! exec, budget, v19`, accepted when `0.1 <= alpha`) has EXEC-masked
//! branches and waterfall loops over per-lane descriptors inside it. Run
//! for one lane at a time those are predication: [`plan`] keeps every
//! instruction but
//! - the branches (`s_cbranch_*`, `s_branch`): the lowering puts each kept
//!   vector instruction under the lane condition the structurisation found
//!   for it (EXEC as the kept `v_cmpx_*`, `s_and_saveexec_b32` and
//!   `s_mov_b32 exec_lo, s` set it), so a lane that the console's branch
//!   would have skipped keeps its old values;
//! - each waterfall loop's control (`v_readfirstlane_b32 s, v`, the
//!   `v_cmpx_eq_u32 exec_lo, s, v` of the same `s` and `v`, the
//!   `s_andn2_wrexec_b32` back edge): the loop runs once, the descriptor
//!   load reading the lane's own `v` in place of `s` ([`From::Of`]), so
//!   each ray loads through its OWN descriptors. The single first-lane read
//!   at 0x1768 (the vertex view: no loop) is the same, and so are the two
//!   loops whose scalar (the texture's height less 1, its base level) the
//!   code after them reads: here they are the lane's own. That is where
//!   this form differs from the console's, which takes those three values
//!   from one lane of its group (see the module notes of `splice`);
//! - the code that reads the instance node and the triangle node through
//!   their addresses ([`Alpha::skips`]): the instance's word at +48 (its
//!   ID, bit 23 the alpha test), the bottom level's address at +60, the
//!   triangle node's geometry field (+48, `>> 8`) and its primitive field
//!   (+52 + 4 slot). The stand-in gives their values from the candidate
//!   ([`From::Id`], [`From::Geometry`], [`From::Primitive`]); the two
//!   blocks that read the triangle node run under `s16` (the lanes whose
//!   node pointers are not 0), always so for a host candidate, and go
//!   whole.
//!
//! The rejection budget (`v26`/`v34` against `v19`) is the ray's: the
//! stand-in carries it from one candidate to the next ([`From::Budget`]);
//! the test's `v64` on entry is -1 (the candidate code before it lets only
//! such a candidate in, 0x1374-0x1384).
//!
//! # The loops spliced: regions, rays, candidates, outputs
//!
//! The program has two halves by a uniform test (0x640-0x674: `s12` is
//! EXEC where `s13 == 2`, 0x2dc-0x304), each a near loop and a near pair,
//! and the far loop after both; `s13` is `s6` on entry (0x44), the root
//! constants' first dword (user data 6, the 4 dwords of `b500`): the
//! pass, 0, 1 or 2, which picks the constant rows the prologue reads
//! (0x0/0x10/0x20, 0x30/0x40/0x50 of `cb[s[32:35]]`, 0xd4-0x150), the
//! instance mask (0xc5 where it is 2, else 0xd5: 0x430) and the half: 2
//! the first (loops 1, 2, 5), any other the second (loops 3, 4, 6). A
//! dispatch is all one half ([`HALF_USER_DATA`]; the code after the
//! halves tests `s13` again, 0x9044). In each half the lanes whose point is
//! outside the sphere of radius `|s53|` (`cb 0x7c8`; `|p| > |s53|`,
//! 0x66c) take one near loop, the others a loop on the near field and,
//! for its misses, the sphere step and a loop on the main structure:
//!
//! | loop | node test | half | lanes | top level | template |
//! |---|---|---|---|---|---|
//! | 1 | 0xdf4 | first | outside | t355 (table dword 8) | A |
//! | 2 | 0x278c | first | inside | t354 (dword 32) | A |
//! | 5 | 0x6504 | first | 2's misses | t355 | A |
//! | 3 | 0x3a84 | second | outside | t355 | B |
//! | 4 | 0x5324 | second | inside | t354 | B |
//! | 6 | 0x7c34 | second | 4's misses | t355 | B |
//! | far | 0xa5a4 | after both | `v27 == 0` and more (0xa250-0xa26c) | t356 (dword 56) | none |
//!
//! Spliced here ([`RAYS_PROGRAM`], [`rays_regions`], [`RAYS`]): loop 1,
//! loops 2 and 5 as one region, and the far loop; the second half's loop
//! 3, and loops 4 and 6 as one region ([`second_half_regions`]). The
//! whole program ([`WHOLE`]).
//!
//! | region | parts | exit | reads | leaves |
//! |---|---|---|---|---|
//! | `ReflectNear` | `[0xb88, 0x2254)`: from loop 1's head; its setup (0x808-0x8f4, the alpha test's sampler words in it) stays, and the back edge's target 0xb80-0xb84 goes ([`Rays::dead`]) | 0x2254 restores EXEC from s27 (0x6bc) | the ray (v24, v23, v21; v0, v7, v9; TMax v22), v28, the trackers as the setup started them (v26, v34, v40, v36), s52 | v21, v23-v27, v34-v36, v40, v41, v45-v47 |
//! | `ReflectPair` | `[0x2530, 0x3810)` `[0x62a0, 0x79bc)`: from loop 2's head (its setup 0x2428-0x2520 stays, 0x2528-0x252c goes); the hole holds loops 3, 4, their post-blocks and loop 6's setup | 0x79bc, EXEC the hits' (0x79b8 restored it from s3, saved at 0x78f8 under the hits' EXEC): the stand-in narrows it ([`Rays::narrow`]) | the ray (v25, v24, v23; TMax v39), s55 (the lanes not alpha tested), the trackers (v34, v27, v30, v31, v36, v22, v40, v45), s52, s53 | the same and v22, v28, v29, v42, v43, v48 |
//! | `ReflectFar` | `[0xa274, 0xab4c)` | 0xab4c restores EXEC from s16 (0xa24c) | v8, v10, v11, the direction, v36 | v16 |
//! | `ReflectNear2` | `[0x3818, 0x4df0)` (in the pair's hole): from loop 3's head; its setup (0xa88-0xb7c) stays, the back edge's target 0x3810-0x3814 goes | 0x4df0 restores EXEC from s27 (0x93c) | the ray (v24, v23, v21; v0, v7, v9; TMax v22), s15 (the lanes not alpha tested: `v28 != -1`, 0xadc-0xb44; v28 is 0 after), the trackers (v34, v27, v38, v36), s52 | as `ReflectNear` |
//! | `ReflectPair2` | `[0x50c8, 0x62a0)` `[0x79d0, 0x9010)`: from loop 4's head (its setup 0x4fc4-0x50b8 stays, 0x50c0-0x50c4 goes); the hole holds loop 5, the first pair's post-blocks and its exit's way out (0x79bc-0x79c8); loop 6's back edge targets the second part's start | 0x9010, EXEC the hits' (0x900c restored it from s3), narrowed as the first pair's | the ray (v25, v24, v23; TMax v38), s55, the trackers (v34, v31, v30, v35, v22, v39, v43), s52, s53 | as `ReflectPair`, v44 for v48 |
//!
//! (`emit/splice_rays_tests.rs` checks that each region leaves exactly
//! these, by the lane conditions of structurisation.)
//!
//! The rays. Loops 1, 2: from `o` = `(0 * d) + (0 + p)` per axis (v39 +
//! v37, v31 + v32, v30 + v33: 0x4dc-0x4f4, 0x60c-0x618; loop 1 keeps it
//! in v24, v23, v21, loop 2 in v25, v24, v23), `d` (v0, v7, v9), TMin 0
//! (`t < 0` is left: 0x113c), TMax 10000 (v22, v39) and from then on the
//! committed hit's `t`. Loop 5, for loop 2's misses (`v33 == 0`, 0x36fc):
//! the step `s = sqrt((o.d)^2 - (|o|^2 - R^2)) - o.d` (0x3718-0x3744, y x
//! z order, multiplies rounded; 0 where `!(R > 0)`), from `o + s d`
//! (`v_mac_f32`, 0x37a0-0x37b0) to `10000 - s`, only where that is above
//! 0 (0x3760). The far loop: from `p` (v8, v10, v11) along `d` to 10000.
//! The instance mask is `s52` (0xc5 or 0xd5, the first lane's: 0x46c);
//! the far loop's any bit (`inst+48 > 0xffffff`, 0xa6e4). Loops 1, 2, 5
//! cull back faces as the instance's flags say (its cull sign times 1:
//! 0x10a8, 0x2a40, 0x67b8), the far loop nothing (times 0, 0xa850); every
//! loop takes a triangle opaque by its geometry's and instance's flags
//! (0x118c), so a ray query with no flag but `CULL_BACK_FACING` for the
//! near loops and none for the far one.
//!
//! The candidates (a triangle not opaque; `m` = the instance's word at
//! +52, low 24 bits, plus the geometry index; `f = t339[m]` dword 0
//! through the kept load). Loop 1 (0x1264-0x1384), the trackers v34 (`t9`,
//! 10000), v40 (`id9`, 31), v36 (`tT`, 10000):
//! - `f & 0x1000` or `f & 0x800`: passed;
//! - `f & 0x3c000`: passed, `tT = t` where `t < tT`;
//! - bit 9: passed, `t9 = t`, `id9` = the instance's ID `& 0x3ff` where
//!   `t < t9`;
//! - else taken, through the alpha test first where v28 is -1.
//!
//! Loop 2 (0x2bfc-0x2e44) is the probe tracer's L2 (`emit/hosted.rs`
//! `hosted_field`) with the alpha test: trackers v27 (`t1`, 10000: `f &
//! 0x1000`, `v_min_f32`), v30, v31 (`t8`, `id8 + 1`: `f & 0x800`), v36,
//! v22 (`tT` and the record `m | prim << 15 | 0x4000`, bit 31 or-ed in for
//! any `f & 0x20000` surface met: `f & 0x3c000`), v40, v45 (`t9`, `id9`:
//! bit 9); taken as loop 1's. Loop 5 (0x6974-0x6a94) keeps loop 2's `t1`,
//! `t8`, `id8`, `tT` (its setup does not reset them) and tracks no `t9`:
//! taken where none of 0x1000, 0x800, 0x3c000, 0x200, alpha as loop 1.
//! The rejection budget (v26; v34 in loops 2 and 5, carried from 2 to 5)
//! and the alpha test are [`LOOP1_ALPHA`] and [`LOOP5_ALPHA`]'s. A taken
//! triangle is committed (`t` the new TMax; the barycentrics, the face
//! byte 0xfe/0xff, the triangle and instance nodes kept: 0x1a8c-0x1ac0,
//! 0x355c-0x3590, 0x71ac-0x71e0). The far loop (0xa8a8-0xa978) commits
//! a back face (and an opaque triangle) and keeps the nearest front face
//! `tF` (v13, `v_min_f32`): the gather's L7.
//!
//! The post-blocks, for a hit (a miss's value in brackets), `t` the
//! committed distance (a miss: TMax), written by the stand-in from the
//! committed hit (and the trackers):
//! - v21 `id9` if `t9 <= t`, else 31 (every lane, 0x1c18, 0x36f8);
//! - v23 the geometry index, v24 it plus the contribution (24 bits), v25
//!   the instance index (the top level's +0x70 table, `& 0xffff`), v35 the
//!   primitive (-1 each);
//! - v36 `0 + t` (loop 1), `s + (0 + t)` (the pair, `s` the step of a
//!   loop 5 hit, else 0) (-1.0);
//! - v34 1 for a front face (face byte 0xfe) (0); v27, v40 1 (0) (the
//!   pair: v27 = v48, 1 for a loop 5 hit);
//! - v41, v26 the barycentrics x, y (0) (the pair through v28, v29,
//!   0x79bc);
//! - v45, v46, v47 the world normal z, y, x: the normal block (0x1dc8,
//!   0x7554: [`crate::emit`]'s `hosted_normal`) through the instance's
//!   rows, times -1 for a back face (0);
//! - the pair also v22 the record if `tT < t2` (loop 2's `t`), else 0;
//!   v42 `id8 + 1` if `t8 <= t` (0); v43 1 if `t1 <= t`, else 0.
//! - the far loop: v16 (`Out::FarFlag`).
//!
//! The second half (template B). Its rays are the first half's: loop 3's
//! loop 1's (0xab0-0xac8, TMax v22 = 10000), loop 4's loop 2's
//! (0x4fe4-0x5004, TMax v38), loop 6's for loop 4's misses (`v33 == 0`,
//! 0x6190) loop 5's: the same sphere step (0x61ac-0x61d8, `0` where
//! `!(R > 0)`), from `o + s d` (0x6230-0x6240) to `10000 - s` (v40) where
//! that is above 0 (0x61f4); the same culling, mask and opaque flags. The
//! candidates: `m` = the contribution's low 14 bits (not 24) plus the
//! geometry index (0x3e90, 0x5730, 0x8040), `f = t339[m]` dword 0 through
//! the kept load (0x3efc, 0x579c, 0x80ac), the classes tested in another
//! order, the first that holds:
//! - loop 3 (0x3f08-0x462c; trackers v34 the budget, v27 `t9` and v38
//!   `id9` (10000, 31), v36 `tT`): `f & 0x200` `t9`, `id9` = the ID `&
//!   0x3ff` where `t < t9`; `f & 0x800` passed; `f & 0x3c000` `tT = t`
//!   where `t < tT`; else taken through the alpha test (template B:
//!   [`LOOP3_ALPHA`], where the lane's test is on and its budget left);
//!   no 0x1000 class;
//! - loop 4 (0x57a8-0x5fec; v34, v31 `t8` and v30 `id8 + 1` (10000, 0),
//!   v35 `tT`, v22 the record, v39 `t9` and v43 `id9`): `f & 0x200` `t9`,
//!   `id9`; `f & 0x800` `t8`, `id8 + 1`; `f & 0x3c000` the record as loop
//!   2's (`m | prim << 15 | 0x4000` where nearer and `f & 0x20000` clear,
//!   else bit 31 or-ed in) and `tT`; else taken ([`LOOP4_ALPHA`]); no
//!   `t1` (its post-block compares 10000: 0x89ac);
//! - loop 6 (0x80b8-0x87fc; loop 4's v34, v31, v30, v35, which its setup
//!   does not reset): `f & 0x200` passed; `f & 0x800` `t8`, `id8 + 1`; `f &
//!   0x3c000` `tT` (no record); else taken through loop 4's test run from
//!   loop 6's origin (its own, [`LOOP6_ALPHA`], is the same in another
//!   schedule; loop 4's sampler's last word `s31` is 0 at 0x50a4, before
//!   the region, as loop 6's `s27` at 0x6284).
//!
//! A taken triangle is committed: loop 3 into v22 (`t`), v28, v29 (the
//! barycentrics), v30 (the face byte), v31, v33 (triangle and instance
//! nodes); loops 4 and 6 into v38 and v40 (`t`), v28, v29, v32, v33, v37.
//! The post-blocks are the first half's, the same instructions with these
//! registers (loop 3's 0x47a0-0x4df0 are loop 1's 0x1c00-0x2254; the
//! pair's 0x6160-0x61e0 and 0x8970-0x9020 loops 2 and 5's), each with its
//! own copy of the normal's table (`s_getpc_b64` 0x4bdc + 0x77c0, 0x8dfc +
//! 0x2ca0), and the same outputs: loop 3's as loop 1's; the pair's as
//! the first pair's with `t1` 10000 (`Out::Surface` is `10000 <= t`), its
//! loop 6 flag in v44 (and v27 for a hit) where the first pair has v48.
//!
//! The stand-ins (`emit/hosted_reflect.rs`) are the probe tracer's query
//! (`emit/hosted.rs`, one DXR 1.1 ray query a lane, the title's mask
//! `s52`) with the candidate code above and the alpha test run per
//! candidate through its kept instructions ([`Rays::alpha`]: loop 1's for
//! loop 1, loop 2's for loops 2 and 5, from each loop's origin; the
//! material through the kept load [`Rays::material`]), the trackers carried
//! from candidate to candidate and from loop 2 to loop 5, and the
//! post-blocks written from the committed hit (the normal through the
//! geometry record of the top level hit, `emit/hosted_normal.rs`). The
//! splice ([`build`]) checks beyond the regions' bytes and what they leave:
//! the node tests of loops 3, 4 and 6 outside every region; each kept
//! instruction reads a value given in its place, one an earlier kept one
//! makes, or a register no other instruction of its region changes before
//! the end of its loop (the pair's loop 5 changes only `s31`'s twin, set to
//! the same 0); the EXEC save is the region's own.
//!
//! Where the stand-in cannot be the console's: the console's node-visit
//! budget (`s67`, every loop; a lane past it leaves its walk with v33 or
//! v52 -1 and takes the post-blocks as for a hit) is never reached here;
//! and a far lane that tested a triangle node but committed none leaves
//! that node's pointer in v16 on the console (its flag set), 0 here.

use crate::ShaderError;
use crate::gfx10;
use crate::ir::{Program, Reg, Value};
use crate::native::NativeProgram;
use std::collections::{HashMap, HashSet};

/// The user-data dword (`s6`, copied to `s13` at 0x44: the root
/// constants' first) whose value picks the half a dispatch runs
/// ([`FIRST_HALF`] the first, loops 1, 2 and 5; any other the second,
/// loops 3, 4 and 6).
pub const HALF_USER_DATA: u32 = 6;
pub const FIRST_HALF: u32 = 2;

/// `VICTORY_HOST_RT_REFLECT`'s entry for the reflection tracer in the
/// per-lane form.
pub const RAYS_LANE_NAME: &str = "rays-lane";

/// Where a value a kept instruction of the alpha test reads comes from, in
/// place of what the console's code read through a node pointer or held
/// for the ray.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum From {
    /// The ray's rejections so far (`v26`, `v34`), carried across
    /// candidates.
    Budget,
    /// The instance's `InstanceID` (the console's word at `inst+48`: its
    /// low 24 bits; the test reads bit 23).
    Id,
    /// `CandidateGeometryIndex` (what the left-out block leaves: the
    /// triangle node's dword 12 shifted down by 8).
    Geometry,
    /// The triangle node's primitive field (`CandidatePrimitiveIndex`).
    Primitive,
    /// `CandidateInstanceContributionToHitGroupIndex` (the console's word
    /// at `inst+52`; the code takes its low 14 bits).
    Contribution,
    /// `CandidateTriangleRayT`.
    T,
    /// `CandidateTriangleBarycentrics` x, y.
    BaryX,
    BaryY,
    /// -1 (the test's `v64` on entry).
    MinusOne,
    /// The ray's origin, x, y, z (the setup of the loop wrote it before
    /// the loop: in a region its stand-in gives it).
    OriginX,
    OriginY,
    OriginZ,
    /// Template B: the material's index `m` (the candidate code before the
    /// test made it: `CandidateGeometryIndex` plus the contribution's low
    /// 14 bits).
    Index,
    /// What the kept instruction at the offset wrote to the register: the
    /// lane's own value a first-lane read would have handed on.
    Of(usize, Reg),
}

impl From {
    /// Whether the value is the register's as the test is entered (the
    /// ray's and the candidate's: every kept instruction that reads the
    /// register's value on entry reads it), else what left-out code wrote
    /// in the lanes that run the one instruction it is given to (that
    /// instruction alone reads it; the others read the register as it was).
    pub fn on_entry(self) -> bool {
        matches!(
            self,
            From::Budget
                | From::Contribution
                | From::T
                | From::BaryX
                | From::BaryY
                | From::MinusOne
                | From::OriginX
                | From::OriginY
                | From::OriginZ
                | From::Index
        )
    }
}

/// One template A alpha test: its kept range and what the plan cannot
/// find by itself.
#[derive(Debug)]
pub struct Alpha {
    /// The first instruction (`v_mov_b32 vN, -1`) and the last kept (the
    /// `v_cndmask_b32` that leaves -1 for an accepted candidate, 0 not).
    pub from: usize,
    pub to: usize,
    /// Ranges (first and last offset) of the code that reads through node
    /// pointers: left out ([`From::Id`] and the rest stand in).
    pub skips: &'static [(usize, usize)],
    /// The values given, by the instruction that reads them first.
    pub patches: &'static [(usize, Reg, From)],
    /// Where the test leaves -1 (accepted) or 0: the instruction and its
    /// VGPR.
    pub taken: (usize, u8),
    /// Where the budget is left: the last instruction that writes it, and
    /// its VGPR.
    pub budget: (usize, u8),
    /// The ray's budget (`v19`).
    pub bound: u8,
    /// Template B: the kept instruction that reads the lanes whose alpha
    /// test is off (`s_or_b32 s, vcc, s15|s55`), and that SGPR. A stand-in
    /// runs the test only where it is on, so the mask is empty there; the
    /// lowering reads it as the program has it (its lane conditions are
    /// the title's), the tests' probe gives it empty.
    pub off: Option<(usize, u8)>,
}

const fn v(r: u8) -> Reg {
    Reg::V(r)
}

/// Loop 1's (0x1390-0x1a78): the one `emit/reflect_alpha_tests.rs`
/// transcribes (`title_alpha`).
pub static LOOP1_ALPHA: Alpha = Alpha {
    from: 0x1390,
    to: 0x1a78,
    skips: &[
        // the instance's +48 through its address (v69, v73)
        (0x13a0, 0x13a4),
        (0x13b0, 0x13b0),
        // s16's lanes: +60, then the triangle node's geometry field
        (0x13e4, 0x1440),
        // s16's lanes: +60, then the triangle node's primitive field
        (0x1474, 0x14e0),
    ],
    patches: &[
        (0x1398, v(26), From::Budget),
        (0x13a8, v(64), From::MinusOne),
        (0x13c4, v(65), From::Id),
        (0x13d8, v(63), From::Contribution),
        (0x1444, v(64), From::Geometry),
        (0x14e4, v(60), From::BaryX),
        (0x14f8, v(61), From::BaryY),
        (0x1550, v(76), From::Primitive),
        (0x18fc, v(52), From::T),
        // the origin (v24, v23, v21: 0x82c, 0x828, 0x83c)
        (0x18ac, v(23), From::OriginY),
        (0x18c4, v(24), From::OriginX),
        (0x18d4, v(21), From::OriginZ),
    ],
    taken: (0x1a78, 65),
    budget: (0x1a68, 26),
    bound: 19,
    off: None,
};

/// Loop 2's (0x2e50-0x3548): loop 1's, its registers and schedule apart
/// (the budget in v34; the cone's direction in v24, v25, v23).
pub static LOOP2_ALPHA: Alpha = Alpha {
    from: 0x2e50,
    to: 0x3548,
    skips: &[(0x2e60, 0x2e64), (0x2e70, 0x2e70), (0x2ea4, 0x2f00), (0x2f34, 0x2fa0)],
    patches: &[
        (0x2e58, v(34), From::Budget),
        (0x2e68, v(70), From::MinusOne),
        (0x2e7c, v(69), From::Id),
        (0x2e98, v(68), From::Contribution),
        (0x2f04, v(69), From::Geometry),
        (0x2fa4, v(65), From::BaryX),
        (0x2fb8, v(66), From::BaryY),
        (0x3010, v(81), From::Primitive),
        (0x33bc, v(57), From::T),
        // the origin (v25, v24, v23: 0x2444, 0x2468, 0x2450)
        (0x336c, v(24), From::OriginY),
        (0x3384, v(25), From::OriginX),
        (0x3394, v(23), From::OriginZ),
    ],
    taken: (0x3548, 69),
    budget: (0x3538, 34),
    bound: 19,
    off: None,
};

/// Loop 5's (0x6aa0-0x7198): the same (the budget in v34; the cone's
/// direction in v24, v25, v23).
pub static LOOP5_ALPHA: Alpha = Alpha {
    from: 0x6aa0,
    to: 0x7198,
    skips: &[(0x6ab0, 0x6ab4), (0x6ac0, 0x6ac0), (0x6af4, 0x6b50), (0x6b84, 0x6bf0)],
    patches: &[
        (0x6aa8, v(34), From::Budget),
        (0x6ab8, v(67), From::MinusOne),
        (0x6ad4, v(68), From::Id),
        (0x6ae8, v(66), From::Contribution),
        (0x6b54, v(67), From::Geometry),
        (0x6bf4, v(63), From::BaryX),
        (0x6c08, v(64), From::BaryY),
        (0x6c60, v(79), From::Primitive),
        (0x700c, v(55), From::T),
        // the origin (v25, v24, v23 after the sphere step: 0x37a0-0x37b0)
        (0x6fbc, v(24), From::OriginY),
        (0x6fd4, v(25), From::OriginX),
        (0x6fe4, v(23), From::OriginZ),
    ],
    taken: (0x7198, 68),
    budget: (0x7188, 34),
    bound: 19,
    off: None,
};

/// Loop 3's (0x3f48-0x4568), template B (see the notes of `splice`): the
/// budget compare a mask with the lanes whose test is off (`s15`), the
/// material `m` made before it (v63), the triangle node's primitive field
/// read under `s16` (0x3f94-0x4000), the bound `t339[m]` dword 21, a
/// rejection adding 1 (`emit/reflect_alpha_tests.rs`, `title_alpha_b`).
pub static LOOP3_ALPHA: Alpha = Alpha {
    from: 0x3f48,
    to: 0x4568,
    skips: &[(0x3f94, 0x4000)],
    patches: &[
        (0x3f48, v(34), From::Budget),
        (0x3f68, v(63), From::Index),
        (0x4004, v(59), From::BaryX),
        (0x4018, v(60), From::BaryY),
        (0x4070, v(75), From::Primitive),
        (0x441c, v(51), From::T),
        // the origin (v24, v23, v21: 0xab0-0xac0, as loop 1's)
        (0x43cc, v(23), From::OriginY),
        (0x43e4, v(24), From::OriginX),
        (0x43f4, v(21), From::OriginZ),
    ],
    taken: (0x455c, 64),
    budget: (0x4568, 62),
    bound: 19,
    off: Some((0x3f54, 15)),
};

/// Loop 4's (0x57e8-0x5e28): loop 3's in another schedule (`s55`, `m` in
/// v70, the primitive field under `s69`; the origin in v25, v24, v23).
pub static LOOP4_ALPHA: Alpha = Alpha {
    from: 0x57e8,
    to: 0x5e28,
    skips: &[(0x5834, 0x58a8)],
    patches: &[
        (0x57e8, v(34), From::Budget),
        (0x5808, v(70), From::Index),
        (0x58ac, v(64), From::BaryX),
        (0x58c0, v(65), From::BaryY),
        (0x5918, v(81), From::Primitive),
        (0x5cc4, v(56), From::T),
        (0x5c74, v(24), From::OriginY),
        (0x5c8c, v(25), From::OriginX),
        (0x5c9c, v(23), From::OriginZ),
    ],
    taken: (0x5e1c, 71),
    budget: (0x5e28, 73),
    bound: 19,
    off: Some((0x57f4, 55)),
};

/// Loop 6's (0x80f8-0x8730): the same (`m` in v66; its sampler's words
/// set inside it).
pub static LOOP6_ALPHA: Alpha = Alpha {
    from: 0x80f8,
    to: 0x8730,
    skips: &[(0x8144, 0x81b0)],
    patches: &[
        (0x80f8, v(34), From::Budget),
        (0x8118, v(66), From::Index),
        (0x81b4, v(62), From::BaryX),
        (0x81c8, v(63), From::BaryY),
        (0x8220, v(78), From::Primitive),
        (0x85cc, v(54), From::T),
        (0x857c, v(24), From::OriginY),
        (0x8594, v(25), From::OriginX),
        (0x85a4, v(23), From::OriginZ),
    ],
    taken: (0x8724, 67),
    budget: (0x8730, 65),
    bound: 19,
    off: Some((0x8104, 55)),
};

/// What a stand-in runs of an alpha test: the kept instructions in order
/// and every value given ([`Alpha::patches`] and the first-lane reads'
/// [`From::Of`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Plan {
    pub kept: Vec<usize>,
    pub patches: Vec<(usize, Reg, From)>,
}

fn refuse(offset: usize, what: &'static str) -> ShaderError {
    ShaderError::Unsupported { offset, what }
}

/// `sN` or `vN` as a register.
fn reg(t: &str) -> Option<Reg> {
    let t = t.split(' ').next()?;
    let (kind, n) = t.split_at(1);
    let n: u8 = n.parse().ok()?;
    match kind {
        "s" => Some(Reg::S(n)),
        "v" => Some(Reg::V(n)),
        _ => None,
    }
}

/// The registers operand `t` names (`vN`, `sN`, `v[a:b]`, `s[a:b]`).
fn regs(t: &str) -> Vec<Reg> {
    let t = t.split(' ').next().unwrap_or("");
    if let Some(r) = reg(t) {
        return vec![r];
    }
    let Some(inner) = t.get(1..).and_then(|i| i.strip_prefix('[')).and_then(|i| i.strip_suffix(']')) else {
        return Vec::new();
    };
    let Some((a, b)) = inner.split_once(':') else { return Vec::new() };
    let (Ok(a), Ok(b)) = (a.parse::<u8>(), b.parse::<u8>()) else { return Vec::new() };
    (a..=b).map(|n| if t.starts_with('s') { Reg::S(n) } else { Reg::V(n) }).collect()
}

/// The instruction's name and operands, by its text.
fn parts(inst: &gfx10::Instruction) -> (String, Vec<String>) {
    let text = inst.text(false);
    let (name, rest) = text.split_once(' ').unwrap_or((&text, ""));
    let ops = if rest.is_empty() { Vec::new() } else { rest.split(", ").map(str::to_owned).collect() };
    (name.to_owned(), ops)
}

/// The plan of `a` in the decoded program `list` (see the module notes):
/// refused where a first-lane read's VGPR has no kept writer before it in
/// the test, or its SGPR no descriptor load that reads it before another
/// instruction writes it, or a named offset is no instruction kept.
pub fn plan(list: &[gfx10::Instruction], a: &Alpha) -> Result<Plan, ShaderError> {
    let inside: Vec<&gfx10::Instruction> = list.iter().filter(|i| (a.from..=a.to).contains(&i.offset)).collect();
    let skipped = |o: usize| a.skips.iter().any(|&(f, t)| (f..=t).contains(&o));
    let mut kept: Vec<usize> = Vec::new();
    let mut patches: Vec<(usize, Reg, From)> = a.patches.to_vec();
    // The first-lane read whose SGPR the next descriptor load reads: the
    // SGPR, and where the lane's own value is.
    let mut first: Option<(Reg, usize, Reg)> = None;
    for inst in &inside {
        let o = inst.offset;
        if skipped(o) {
            continue;
        }
        let (name, ops) = parts(inst);
        if name.starts_with("s_cbranch") || name == "s_branch" || name == "s_andn2_wrexec_b32" {
            continue;
        }
        if name == "v_readfirstlane_b32" {
            let (Some(s), Some(vr)) = (ops.first().and_then(|t| reg(t)), ops.get(1).and_then(|t| reg(t))) else {
                return Err(refuse(o, "host ray tracing splice: a first-lane read of the alpha test"));
            };
            // The kept instruction that wrote the lane's own value last.
            let writer = kept
                .iter()
                .rev()
                .find(|&&k| {
                    let at = inside.iter().find(|i| i.offset == k).expect("kept inside");
                    parts(at).1.first().is_some_and(|d| regs(d).contains(&vr))
                })
                .copied()
                .ok_or(refuse(o, "host ray tracing splice: a first-lane read of a value the alpha test did not make"))?;
            if first.is_some() {
                return Err(refuse(o, "host ray tracing splice: a first-lane read before the last one's load"));
            }
            first = Some((s, writer, vr));
            continue;
        }
        if let Some((s, _, vr)) = first
            && name == "v_cmpx_eq_u32"
            && ops.get(1).and_then(|t| reg(t)) == Some(s)
            && ops.get(2).and_then(|t| reg(t)) == Some(vr)
        {
            continue;
        }
        if let Some((s, writer, vr)) = first {
            let sources = ops.iter().skip(1).flat_map(|t| regs(t));
            let reads = sources.clone().any(|r| r == s);
            if reads {
                if !name.starts_with("s_load_dword") {
                    return Err(refuse(o, "host ray tracing splice: a first-lane value read by other than a descriptor load"));
                }
                patches.push((o, s, From::Of(writer, vr)));
                first = None;
            } else if ops.first().is_some_and(|d| regs(d).contains(&s)) {
                return Err(refuse(o, "host ray tracing splice: a first-lane value written before it is read"));
            }
        }
        kept.push(o);
    }
    if first.is_some() {
        return Err(refuse(a.to, "host ray tracing splice: a first-lane value nothing reads"));
    }
    for o in a.patches.iter().map(|p| p.0).chain([a.from, a.to, a.taken.0, a.budget.0]) {
        if !kept.contains(&o) {
            return Err(refuse(o, "host ray tracing splice: an alpha test names an instruction it does not keep"));
        }
    }
    Ok(Plan { kept, patches })
}

/// The alpha test a stand-in of query id `id` runs, if any: a test
/// probe's, or a region's of [`RAYS_PROGRAM`] while it is spliced.
pub fn alpha_of(id: u8) -> Option<&'static Alpha> {
    #[cfg(test)]
    if let Some(&(_, a)) = PROBES.iter().find(|p| p.0 == id) {
        return Some(a);
    }
    rays_of(id).and_then(|r| r.alpha)
}

/// The decode of the region of stand-in id `id`, if it is one of
/// [`RAYS_PROGRAM`]'s and the program is spliced in this process.
pub fn rays_of(id: u8) -> Option<&'static Rays> {
    let r = RAYS.iter().find(|r| r.query as u8 == id)?;
    rays_on().then_some(r)
}

/// Whether any stand-in of this family runs the kept instruction at
/// `offset` in this process (cheap where nothing is spliced).
pub fn kept_anywhere(offset: usize) -> bool {
    #[cfg(test)]
    if PROBES.iter().any(|p| (p.1.from..=p.1.to).contains(&offset)) {
        return true;
    }
    rays_on() && RAYS.iter().any(|r| r.keeps(offset))
}

impl Rays {
    /// Whether the stand-in runs the kept instruction at `offset` (its
    /// material load, its alpha test's range, the others).
    pub fn keeps(&self, offset: usize) -> bool {
        self.material.is_some_and(|m| m.0 == offset)
            || self.alpha.is_some_and(|a| (a.from..=a.to).contains(&offset))
            || self.extra.contains(&offset)
    }
}

/// Tests only: the ids of stand-ins in place of one alpha test alone
/// (inside the console's own walk), which run the kept test twice on
/// given numbers (`emit/reflect_alpha_tests.rs`): loops 1, 2 and 5
/// (template A), 3, 4 and 6 (template B).
#[cfg(test)]
pub const PROBES: [(u8, &Alpha); 6] = [
    (89, &LOOP1_ALPHA),
    (90, &LOOP2_ALPHA),
    (91, &LOOP5_ALPHA),
    (92, &LOOP3_ALPHA),
    (93, &LOOP4_ALPHA),
    (94, &LOOP6_ALPHA),
];

/// The reflection tracer spliced in the per-lane form: views 19 (t355,
/// table dword 8: loops 1, 3, 5 and 6), 20 (t354, dword 32: loops 2 and
/// 4) and 21 (t356, dword 56: the far loop). Its own build ([`build`]);
/// every node test is in a region.
pub static RAYS_PROGRAM: super::Spliced = super::Spliced {
    hash: super::REFLECT_RAYS,
    tlas: &[(355, 8), (354, 32), (356, 56)],
    first_view: 19,
    node_tests: &NODE_TESTS,
    named: &[],
    rsrc: 40,
    regions: rays_regions,
};

/// Whether the whole program is spliced: yes, both halves (loops 1, 2 and
/// 5 of template A, loops 3, 4 and 6 of template B) and the far loop. The
/// host's reflection stand-in steps aside only for a program spliced
/// whole (`victory-gpu`'s `reflect_stand_in_aside`).
pub const WHOLE: bool = true;

/// The node tests of all seven loops: inside the regions.
pub const NODE_TESTS: [usize; 7] = [0xdf4, 0x278c, 0x3a84, 0x5324, 0x6504, 0x7c34, 0xa5a4];

/// `VICTORY_HOST_RT_REFLECT` with `rays-lane` in it (and
/// [`super::probes_on`]): the reflection tracer is spliced. Off by
/// default; part of the shader cache key.
pub fn rays_on() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_RAYS.get() {
        return on && super::probes_on();
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    super::probes_on()
        && *ON.get_or_init(|| super::ic_names(std::env::var("VICTORY_HOST_RT_REFLECT").ok().as_deref(), RAYS_LANE_NAME))
}

#[cfg(test)]
thread_local! {
    pub(crate) static TEST_RAYS: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// What a region's stand-in needs of the decode (see the module notes).
#[derive(Debug)]
pub struct Rays {
    pub query: super::Query,
    /// The ray's origin (x, y, z) and TMax as the setup before the region
    /// left them (none for the far loop: its own [`FAR_ORIGIN`], 10000).
    pub origin: [u8; 3],
    pub t_max: u8,
    /// The trackers' VGPRs as the setup started them, in the stand-in's
    /// order (loop 1: the budget, `t9`, `id9`, `tT`; the pair: the budget,
    /// `t1`, `t8`, `id8`, `tT`, the record, `t9`, `id9`).
    pub trackers: &'static [u8],
    /// Where the alpha test runs: v28 is -1, or the lanes not in an SGPR
    /// mask (loop 2's setup turned v28 into `s55`, 0x248c-0x24fc).
    pub alpha_on: AlphaOn,
    /// The alpha test its candidates run (loop 2's run through loop 5's
    /// kept code: [`RaysPair`]).
    pub alpha: Option<&'static Alpha>,
    /// The kept material load (`buffer_load_dword vR, vI, s[40:43], 0
    /// idxen`: `t339[m]` dword 0): its offset, index VGPR and result VGPR.
    pub material: Option<(usize, u8, u8)>,
    /// Other kept instructions (the far loop's `s_buffer_load_dwordx2
    /// s[2:3]`, `cb[0x2d0]`).
    pub extra: &'static [usize],
    /// The normal block's table: its `s_getpc_b64` and that one's literal
    /// (`s_add_u32` after it): the table is at the getpc's next offset
    /// plus the literal.
    pub table: Option<(usize, u32)>,
    /// The end of the loop whose kept code runs (loop 1's, loop 2's): no
    /// other region instruction before it writes a register the kept code
    /// reads on entry and nothing gives.
    pub post: usize,
    /// The pair: the start of its post-blocks, and the registers loop 5's
    /// setup and loop change (from `post` on) that the kept code reads,
    /// each with the offset of loop 5's own setting of the same value: loop
    /// 2's sampler's last word `s31` (0x250c, before the region) is 0, loop
    /// 5's `s27` (0x37f4) too, so loop 5's candidates run loop 2's test as
    /// loop 5's own.
    pub second: Option<(usize, &'static [(u8, usize)])>,
    /// `(s, v)`: EXEC where the region leaves is the lanes of its entry
    /// whose `v` the stand-in left not 0, its entry's EXEC saved in `s`
    /// (`ir::Hosted::narrow`; an SGPR the region writes and nothing reads
    /// after it, which no kept instruction touches).
    pub narrow: Option<(u8, u8)>,
    /// The instructions before the region's entry that only its own loop's
    /// back edge reaches (the instruction before them jumps elsewhere): the
    /// splice leaves them unreachable.
    pub dead: &'static [usize],
    /// The first 16 hex digits of the BLAKE3 of the region's bytes
    /// (`[entry, exit)`, holes included).
    pub code: &'static str,
}

/// Where a region's candidates run the alpha test ([`Rays::alpha_on`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AlphaOn {
    /// Where this VGPR is -1.
    MinusOne(u8),
    /// Where the lane is not in this SGPR mask.
    NotIn(u8),
}

/// The ray as the setup of loops 1 and 2 forms it (0x828-0x83c,
/// 0x2444-0x2468): each axis `(0 * d) + (0 + p)`, these VGPR pairs; the
/// direction (v0, v7, v9); `v28` -1 where the alpha test runs (0x5b4).
pub const ORIGIN_TERMS: [(u8, u8); 3] = [(39, 37), (31, 32), (30, 33)];
pub const DIRECTION: [u8; 3] = [0, 7, 9];
pub const ALPHA_ON: u8 = 28;
/// The instance mask (`s52`, the first lane's 0xc5 or 0xd5: 0x46c; each
/// node test `inst+48 & s52 << 24`) and the sphere's radius (`s53`, `cb
/// 0x7c8`).
pub const MASK: u8 = 52;
pub const RADIUS: u8 = 53;
/// The far loop's ray: the point (v8, v10, v11), the direction, and the
/// distance its flag is tested against (v36, the near loops' result).
pub const FAR_ORIGIN: [u8; 3] = [8, 10, 11];
pub const FAR_REACH: u8 = 36;
/// The far loop's kept constant load (`cb[0x2d0]`, `s[2:3]`).
pub const FAR_BOUNDS: usize = 0xaaf0;

/// The three regions' decode, in the order of [`rays_regions`].
pub static RAYS: [Rays; 5] = [
    Rays {
        query: super::Query::ReflectNear,
        origin: [24, 23, 21],
        t_max: 22,
        trackers: &[26, 34, 40, 36],
        alpha_on: AlphaOn::MinusOne(ALPHA_ON),
        alpha: Some(&LOOP1_ALPHA),
        material: Some((0x126c, 64, 65)),
        extra: &[],
        table: Some((0x2040, 0xb55c)),
        post: 0x1c00,
        second: None,
        narrow: None,
        dead: &[0xb80, 0xb84],
        code: "44a750ee832548e5",
    },
    Rays {
        query: super::Query::ReflectPair,
        origin: [25, 24, 23],
        t_max: 39,
        trackers: &[34, 27, 30, 31, 36, 22, 40, 45],
        alpha_on: AlphaOn::NotIn(55),
        // (loop 5's candidates run loop 2's kept test, from loop 5's origin:
        // the same template, its sampler's last word set before the region)
        alpha: Some(&LOOP2_ALPHA),
        material: Some((0x2c04, 70, 69)),
        extra: &[],
        table: Some((0x77a8, 0x54f4)),
        post: 0x36d0,
        second: Some((0x7320, &[(31, 0x37f4)])),
        narrow: Some((58, 40)),
        dead: &[0x2528, 0x252c],
        code: "c7bb387ca4bd8c67",
    },
    Rays {
        query: super::Query::ReflectFar,
        origin: FAR_ORIGIN,
        t_max: 0,
        trackers: &[],
        alpha_on: AlphaOn::MinusOne(ALPHA_ON),
        alpha: None,
        material: None,
        extra: &[FAR_BOUNDS],
        table: None,
        post: 0xaab8,
        second: None,
        narrow: None,
        dead: &[],
        code: "1346db4fe4a30326",
    },
    Rays {
        query: super::Query::ReflectNear2,
        origin: [24, 23, 21],
        t_max: 22,
        trackers: &[34, 27, 38, 36],
        alpha_on: AlphaOn::NotIn(15),
        alpha: Some(&LOOP3_ALPHA),
        material: Some((0x3efc, 63, 62)),
        extra: &[],
        table: Some((0x4bdc, 0x77c0)),
        post: 0x47a0,
        second: None,
        narrow: None,
        dead: &[0x3810, 0x3814],
        code: "08f90395ea8ed16a",
    },
    Rays {
        query: super::Query::ReflectPair2,
        origin: [25, 24, 23],
        t_max: 38,
        trackers: &[34, 31, 30, 35, 22, 39, 43],
        alpha_on: AlphaOn::NotIn(55),
        alpha: Some(&LOOP4_ALPHA),
        material: Some((0x579c, 70, 68)),
        extra: &[],
        table: Some((0x8dfc, 0x2ca0)),
        post: 0x6160,
        second: Some((0x8970, &[(31, 0x6284)])),
        narrow: Some((58, 40)),
        dead: &[0x50c0, 0x50c4],
        code: "6da56e83f0286ca0",
    },
];

/// The decode of a region of [`RAYS_PROGRAM`].
pub fn rays(query: super::Query) -> Option<&'static Rays> {
    RAYS.iter().find(|r| r.query == query)
}

/// The regions of the reflection tracer: its loops 1, 2 and 5 and its far
/// loop, then the second half's ([`second_half_regions`]; see the module
/// notes).
pub fn rays_regions() -> Vec<super::Region> {
    let mut regions = first_half_regions();
    regions.extend(second_half_regions());
    regions
}

/// The regions of loops 1, 2 and 5 and the far loop.
pub fn first_half_regions() -> Vec<super::Region> {
    use super::Out::*;
    use super::{Query, Region};
    vec![
        Region {
            query: Query::ReflectNear,
            // (from the loop's head: its setup, 0x808-0x8f4, is the title's,
            // the alpha test's sampler words in it)
            entry: 0xb88,
            exit: 0x2254,
            holes: &[],
            materials: &[],
            // the origin, the direction, TMax, v28, the trackers
            vectors: &[24, 23, 21, 0, 7, 9, 22, ALPHA_ON, 26, 34, 40, 36],
            scalars: &[MASK],
            outs: &[
                (21, Id9),
                (23, Geometry),
                (24, HitGroup),
                (25, InstanceIndex),
                (26, BaryY),
                (27, Hit),
                (34, FrontFace),
                (35, Primitive),
                (36, ReflectT),
                (40, Hit),
                (41, BaryX),
                (45, NormalZ),
                (46, NormalY),
                (47, NormalX),
            ],
            // (0x2254 restores EXEC from s27, saved at 0x6bc)
            exec_copy: None,
        },
        Region {
            query: Query::ReflectPair,
            // (from loop 2's head: its setup, 0x2428-0x2520, is the title's)
            entry: 0x2530,
            exit: 0x79bc,
            holes: &[(0x3810, 0x62a0)],
            materials: &[],
            // the origin, the direction, TMax, the trackers
            vectors: &[25, 24, 23, 0, 7, 9, 39, 34, 27, 30, 31, 36, 22, 40, 45],
            scalars: &[MASK, RADIUS, 55],
            outs: &[
                (21, Id9),
                (22, Translucent),
                (23, Geometry),
                (24, HitGroup),
                (25, InstanceIndex),
                (26, BaryY),
                (27, FromL3),
                (28, BaryX),
                (29, BaryY),
                (34, FrontFace),
                (35, Primitive),
                (36, ReflectT),
                (40, Hit),
                (41, BaryX),
                (42, Id8),
                (43, Surface),
                (45, NormalZ),
                (46, NormalY),
                (47, NormalX),
                (48, FromL3),
            ],
            // (EXEC where it leaves: the hits', `Rays::narrow`; 0x79b8
            // restored it from s3, saved at 0x78f8)
            exec_copy: None,
        },
        Region {
            query: Query::ReflectFar,
            entry: 0xa274,
            exit: 0xab4c,
            holes: &[],
            materials: &[],
            vectors: &[FAR_ORIGIN[0], FAR_ORIGIN[1], FAR_ORIGIN[2], 0, 7, 9, FAR_REACH],
            scalars: &[],
            outs: &[(16, FarFlag)],
            // (0xab4c restores EXEC from s16, saved at 0xa24c)
            exec_copy: None,
        },
    ]
}

/// The second half's regions (loop 3, loops 4 and 6), decoded as the first
/// half's (see the module notes).
pub fn second_half_regions() -> Vec<super::Region> {
    use super::Out::*;
    use super::{Query, Region};
    vec![
        Region {
            query: Query::ReflectNear2,
            entry: 0x3818,
            exit: 0x4df0,
            holes: &[],
            materials: &[],
            vectors: &[24, 23, 21, 0, 7, 9, 22, 34, 27, 38, 36],
            scalars: &[MASK, 15],
            outs: &[
                (21, Id9),
                (23, Geometry),
                (24, HitGroup),
                (25, InstanceIndex),
                (26, BaryY),
                (27, Hit),
                (34, FrontFace),
                (35, Primitive),
                (36, ReflectT),
                (40, Hit),
                (41, BaryX),
                (45, NormalZ),
                (46, NormalY),
                (47, NormalX),
            ],
            exec_copy: None,
        },
        Region {
            query: Query::ReflectPair2,
            entry: 0x50c8,
            exit: 0x9010,
            holes: &[(0x62a0, 0x79d0)],
            materials: &[],
            vectors: &[25, 24, 23, 0, 7, 9, 38, 34, 31, 30, 35, 22, 39, 43],
            scalars: &[MASK, RADIUS, 55],
            outs: &[
                (21, Id9),
                (22, Translucent),
                (23, Geometry),
                (24, HitGroup),
                (25, InstanceIndex),
                (26, BaryY),
                (27, FromL3),
                (28, BaryX),
                (29, BaryY),
                (34, FrontFace),
                (35, Primitive),
                (36, ReflectT),
                (40, Hit),
                (41, BaryX),
                (42, Id8),
                (43, Surface),
                (44, FromL3),
                (45, NormalZ),
                (46, NormalY),
                (47, NormalX),
            ],
            exec_copy: None,
        },
    ]
}

fn wrong(offset: usize) -> ShaderError {
    refuse(offset, "host ray tracing splice: the reflection tracer is not the one decoded")
}

/// The kept instructions of region `d` in `list`: its material load, its
/// alpha test's plan, the others, in order.
pub fn kept(list: &[gfx10::Instruction], d: &Rays) -> Result<Vec<usize>, ShaderError> {
    let mut out: Vec<usize> = d.material.iter().map(|m| m.0).chain(d.extra.iter().copied()).collect();
    if let Some(a) = d.alpha {
        out.extend(plan(list, a)?.kept);
    }
    out.sort_unstable();
    out.dedup();
    Ok(out)
}

/// [`super::build`] for [`RAYS_PROGRAM`]: the checks (the regions' bytes,
/// the node tests inside them and the others outside, the instructions
/// named, the views, what each region leaves, what its kept instructions
/// read), then the program with each region's stand-in after its kept
/// instructions.
pub(super) fn build(native: &NativeProgram, p: &Program, s: &super::Spliced) -> Result<Program, ShaderError> {
    let code = native.patched_code();
    let list = gfx10::decode(&code)?;
    let regions = (s.regions)();
    let name_at = |o: usize| list.binary_search_by_key(&o, |i| i.offset).ok().map(|n| &list[n]);
    let named = |o: usize, name: &str| name_at(o).and_then(|i| i.name()) == Some(name);
    for r in &regions {
        let d = rays(r.query).ok_or(wrong(r.entry))?;
        if super::sun::code_hash(&code, r.entry, r.exit).as_deref() != Some(d.code) {
            return Err(wrong(r.entry));
        }
        if let Some((m, index, result)) = d.material {
            let ok = match name_at(m).map(|i| (i.name(), i.fields(false))) {
                Some((
                    Some("buffer_load_dword"),
                    gfx10::Fields::Buffer {
                        rsrc: gfx10::Operand::Scalar { code, .. },
                        addr: gfx10::Operand::Vector { reg: a, .. },
                        data: Some(gfx10::Operand::Vector { reg: v, .. }),
                        idxen: true,
                        offen: false,
                        offset: 0,
                        ..
                    },
                )) => code == s.rsrc && a == index && v == result,
                _ => false,
            };
            if !ok || !r.contains(m) {
                return Err(wrong(m));
            }
        }
        if let Some((at, literal)) = d.table {
            let next = name_at(at + 4);
            if !named(at, "s_getpc_b64") || next.and_then(|i| i.name()) != Some("s_add_u32") || next.is_some_and(|i| !i.words.contains(&literal)) {
                return Err(wrong(at));
            }
        }
        for &o in d.extra {
            if !named(o, "s_buffer_load_dwordx2") || !r.contains(o) {
                return Err(wrong(o));
            }
        }
    }
    let tests: Vec<usize> = list
        .iter()
        .filter(|i| i.name().is_some_and(|n| n.starts_with("image_bvh")))
        .map(|i| i.offset)
        .collect();
    for &o in &tests {
        let inside = regions.iter().any(|r| r.contains(o));
        if inside != s.node_tests.contains(&o) || !named(o, "image_bvh64_intersect_ray") {
            return Err(wrong(o));
        }
    }
    if s.node_tests.iter().any(|o| !tests.contains(o)) {
        return Err(wrong(0));
    }
    if super::views(native, s).is_none() {
        return Err(refuse(0, "host ray tracing splice: the top levels are not the table entries decoded"));
    }
    let st = crate::structure::structure(p)?;
    // Where each value of `p` is made: an instruction's offset, a join's
    // block's.
    let mut made: HashMap<Value, usize> = HashMap::new();
    for b in &p.blocks {
        for f in &b.phis {
            made.insert(f.value, b.offset);
        }
        for i in &b.insts {
            for w in &i.writes {
                made.insert(w.1, i.machine.offset);
            }
        }
    }
    let mut hosted = Vec::with_capacity(regions.len());
    for r in &regions {
        let d = rays(r.query).ok_or(wrong(r.entry))?;
        // What it leaves: what its stand-in writes, and EXEC where it
        // narrows it.
        // The dead instructions: the one before them jumps elsewhere, and
        // only the region branches to them.
        if let Some(&first) = d.dead.first() {
            let n = list.binary_search_by_key(&first, |i| i.offset).map_err(|_| wrong(first))?;
            if n == 0 || list[n - 1].name() != Some("s_branch") || d.dead.iter().any(|&o| o >= r.entry) {
                return Err(wrong(first));
            }
            for (k, inst) in list.iter().enumerate() {
                let flow = gfx10::control(inst, code.len(), |o| list[..k].iter().rev().find(|i| i.offset < o))?;
                if let gfx10::Flow::Jump(t) | gfx10::Flow::Branch(t) = flow
                    && d.dead.contains(&t)
                    && !r.contains(inst.offset)
                {
                    return Err(wrong(inst.offset));
                }
            }
        }
        let left: Vec<Reg> = super::escaping_at_except(p, &st, r, d.dead)
            .map_err(|what| refuse(r.entry, what))?
            .into_iter()
            .map(|e| e.0)
            .collect();
        let written = super::written(r);
        for reg in &left {
            let narrowed = d.narrow.is_some() && *reg == Reg::S(crate::ir::EXEC);
            if !written.contains(reg) && !narrowed {
                return Err(refuse(r.entry, "host ray tracing splice: a region leaves a value it does not write"));
            }
        }
        let region_writes: HashSet<Reg> = p
            .blocks
            .iter()
            .flat_map(|b| &b.insts)
            .filter(|i| r.contains(i.machine.offset))
            .flat_map(|i| i.writes.iter().map(|w| w.0))
            .collect();
        if written.iter().any(|reg| !region_writes.contains(reg)) {
            return Err(refuse(r.entry, "host ray tracing splice: a stand-in writes a register its region does not"));
        }
        let keep = kept(&list, d)?;
        // What each kept instruction reads is what it read on the console:
        // a value given in its place, one an earlier kept instruction makes,
        // or a register no other instruction of the region writes before its
        // post-blocks (its value on entry).
        let plan_patches = match d.alpha {
            Some(a) => plan(&list, a)?.patches,
            None => Vec::new(),
        };
        let mut given_values: HashSet<Value> = HashSet::new();
        let insts: Vec<&crate::ir::Inst> = {
            let mut v: Vec<&crate::ir::Inst> = p.blocks.iter().flat_map(|b| &b.insts).filter(|i| keep.contains(&i.machine.offset)).collect();
            v.sort_by_key(|i| i.machine.offset);
            v
        };
        for i in &insts {
            let o = i.machine.offset;
            for &(reg, value) in &i.reads {
                let patched = plan_patches.iter().any(|p| p.0 == o && p.1 == reg);
                // (the material load's index is given: `m`)
                let index = d.material.is_some_and(|(m, index, _)| m == o && reg == Reg::V(index));
                if patched || index {
                    given_values.insert(value);
                }
            }
        }
        let changed: HashSet<Reg> = p
            .blocks
            .iter()
            .flat_map(|b| &b.insts)
            .filter(|i| r.contains(i.machine.offset) && i.machine.offset < d.post && !keep.contains(&i.machine.offset))
            .flat_map(|i| i.writes.iter().map(|w| w.0))
            .collect();
        // (the pair's loop 5: only what it sets alike for itself)
        let (rest, same) = d.second.unwrap_or((d.post, &[]));
        let changed_later: HashSet<Reg> = p
            .blocks
            .iter()
            .flat_map(|b| &b.insts)
            .filter(|i| r.contains(i.machine.offset) && (d.post..rest).contains(&i.machine.offset))
            .flat_map(|i| i.writes.iter().map(|w| w.0))
            .collect();
        for &(sgpr, at) in same {
            // `s_mov_b32 s<loop 5's>, 0` there, and the value read is the
            // one `s_mov_b32 s<sgpr>, 0` made before the region.
            let zero = name_at(at).is_some_and(|i| i.name() == Some("s_mov_b32") && i.text(false).ends_with(", 0"));
            if !zero || !r.contains(at) {
                return Err(wrong(at));
            }
            let _ = sgpr;
        }
        for i in &insts {
            let o = i.machine.offset;
            for reg in crate::ir::operand_reads(p, i) {
                if matches!(reg, Reg::S(e) if e == crate::ir::EXEC || e == crate::ir::EXEC + 1) {
                    continue;
                }
                let Some(value) = i.read(reg) else { continue };
                let from_kept = made.get(&value).is_some_and(|m| keep.contains(m));
                if given_values.contains(&value) || from_kept {
                    continue;
                }
                if changed.contains(&reg) {
                    return Err(refuse(o, "host ray tracing splice: a kept instruction reads what its region changes"));
                }
                if changed_later.contains(&reg) {
                    // (one set alike for loop 5, made by `s_mov_b32 s, 0` before the region)
                    let alike = same.iter().any(|&(sgpr, _)| reg == Reg::S(sgpr))
                        && made.get(&value).and_then(|&m| name_at(m)).is_some_and(|m| {
                            m.name() == Some("s_mov_b32") && m.text(false).ends_with(", 0") && m.offset < r.entry
                        });
                    if !alike {
                        return Err(refuse(o, "host ray tracing splice: a kept instruction reads what loop 5 changes"));
                    }
                }
            }
            if let Some((save, _)) = d.narrow
                && (i.reads.iter().chain(&i.writes).any(|r| r.0 == Reg::S(save)))
            {
                return Err(refuse(o, "host ray tracing splice: a kept instruction touches the EXEC save"));
            }
        }
        if let Some((save, _)) = d.narrow
            && (left.contains(&Reg::S(save)) || !region_writes.contains(&Reg::S(save)))
        {
            return Err(refuse(r.entry, "host ray tracing splice: the EXEC save is not the region's own"));
        }
        let mut h = super::Region::hosted(r);
        h.kept = keep;
        h.narrow = d.narrow;
        h.dead = d.dead.to_vec();
        hosted.push(h);
    }
    crate::spill::build_hosted(native, &hosted)
}
