//! The lamp shadow tracer and the laser (`VICTORY_HOST_RT_LAMPS`, a
//! comma-separated list of `shadows` and `laser`; off by default; only with
//! `VICTORY_HOST_RT=probes`): the two title tracers whose walk is not the
//! inline `RayQuery` template of the others (plan-ray-tracing.md step 6c;
//! the 32-bit node test, `image_bvh_intersect_ray`).
//!
//! Their walk is a wave's: the top level is walked once for the whole wave
//! in scalar code (the node in an SGPR, the lanes still in it as a mask;
//! each box node's children ordered by how many lanes hit them, the
//! `s_bcnt1_i32_b32` runs; a stack of node and lane mask pairs in LDS,
//! `ds_write2_b32`), and at an instance node the lanes that hit it walk
//! its bottom level each on its own (a short stack in LDS past byte 1024,
//! the triangle test, the stackless step through the structure's bytes).
//! What a lane gets from it does not depend on the other lanes or on the
//! order: for each ray the triangles of instances whose mask has a bit of
//! the program's, facing the ray as its instance's flags say (the cull
//! sign times 1: back faces culled, as the probe tracer's L1-L3), with `0
//! <= t < TMax`; no triangle's or instance's opacity flag is read, no
//! material is looked up and no texture is sampled in either walk (every
//! triangle opaque), and procedural nodes (type 7) are skipped. So each
//! region is one host ray query a lane, as the template's regions are.
//!
//! Lamp shadows, `559d9f0184e15fe3` (`shadowmask:
//! CS_TraceShadowRays_Checkerboard`), one region `[0x1404, 0x20b8)`:
//!
//! | what | where |
//! |---|---|
//! | top level | t353, table dword 24 of slot 1 (`s[80:81] + 0x60`, 0x13d8) |
//! | origin | v11, v14, v13 (biased along the normal, 0x11e0-0x1250) |
//! | direction | v18, v19, v53 (toward the lamp; not unit) |
//! | TMax | v15 (0x13f8; 0 or less for a lane decided before the walk: nothing is hit) |
//! | instance mask | 0xc0 (`inst+48 > 0x3fffffff`, 0x16f0-0x16f8) |
//! | the hit | the FIRST triangle taken ends the lane's walk (v47 = 0 at 0x1eb8 leaves the loop at 0x1fc8, and the lane leaves the wave's mask at 0x2000): any hit |
//!
//! It leaves v17 (the hit's triangle node, tested against 0 at 0x20c8; here
//! 1), v15 (the hit's distance, the ray's TMax on a miss) and v24 (the
//! node visits, tested against 0xfffe at 0x20d0; here 0). The title's code
//! after it stores the lane's visibility (v27: 0 in shadow, 1 lit) and
//! gives the tile the least penumbra width of its lanes from the distances
//! (v32, 0x2160-0x220c).
//! shortcut: the distance of a ray with several occluders is that of the
//! first one the walk meets, on the console by its structure's order and
//! here by the driver's (`ACCEPT_FIRST_HIT_AND_END_SEARCH`): the same kind
//! of value, not always the same occluder. The visibility is exact.
//!
//! The laser, `32ed072b9f845048` (`deferred_tiled:
//! CS_LaserLightShadowRaytracing`), one region `[0xb0, 0xcc8)` with its
//! ray's set-up kept inside it ([`kept`]: the title computes TMax and the
//! unit direction after it has read the top level's root node):
//!
//! | what | where |
//! |---|---|
//! | top level | t354, table dword 8 of slot 1 (`s[12:13] + 0x20`, 0x74) |
//! | origin | v1, v2, v3 (0xa8) |
//! | direction | v6, v9, v11 (unit: 0x110-0x150, kept) |
//! | TMax | v4 (an f16, 0xe4, kept) |
//! | instance mask | 0xd5 (`inst+48 & 0xd5000000`, 0x3bc) |
//! | the hit | the nearest (`t < v4` narrows v4, 0xaf8-0xb04; the walk goes on) |
//!
//! It leaves v7 (the hit's triangle node, tested against 0 at 0xcc8; here
//! 1), v4 (the nearest distance, TMax on a miss) and v14 (the node visits;
//! here 0). The title's code after it stores `t + 0.04`, or the greatest
//! float on a miss, for the laser of the lane.
//!
//! No lamp shadow ray in a run (runs v2 and v3 of 2026-12-01: 33 to 39
//! dispatches a line, `rays_asked=0`): a ray is counted as asked where the
//! stand-in begins, before its test of TMax and of the top level, so no
//! lane reached the walk; the stand-in runs for exactly the lanes that
//! run the title's instruction before it (0x1400), and the code before is
//! the title's, word for word. The title goes around the walk for a whole
//! wave only by three branches: no lane on the screen (0xd40), the wave's
//! lamp without bit 28 in the third dword of its record at `cb[s94 + 16]`
//! (0xd98-0xdbc), and no lane left once those facing away are decided
//! (0x1264-0x1284) (`emit::splice_tests::lamps`, "runs where the walk
//! did").
//!
//! Its dispatch is indirect, one group a tile: the group reads its tile
//! record (8 bytes) from u49 (table dword 56, 0x38) by its group id (0xa0),
//! and the group count is u31 dword 5, which `CS_SetShadowMaskIndirectArgs`
//! (495c6013) copies into dword 0 of u51 (table dword 8, 0xec-0x104) when
//! its root constant (s6, b500) is not 0. `CS_GenerateShadowMasks_
//! Checkerboard_NoHair` (5cf00dc3) adds a tile there (dword 5 at 0x7bd8,
//! the record at 0x7c1c) for a lit wave whose lamp has no bit 0 in dword
//! `+0x8c` of its record (0x7224), or has bit 28 in `+24` (0x7258) and its
//! line to the wave's points passes through one of the boxes in t380
//! (table dword 8, 24 bytes each, `b5 + 0x60` of them and at most 256:
//! 0x1214, 0x1400, the loop 0x7580-0x7710). The title binds t380 only
//! while it has such boxes (1 to 32 in the runs saved by 2026-12-02) and
//! a null view otherwise (1942 of those runs' 2372 classifier
//! dispatches), so a frame without them traces no lamp shadow: a count of
//! 0 there is the title's. Counter dword 4 (0x7a80, the variance
//! test at 0x7914) is the other list (u48, 12 bytes): 495c6013 writes it,
//! divided by 1 or 2 as `b5 + 0x88`'s low bits say, into u50 (table dword
//! 16, 0x24-0xe0), the indirect record of `0ea6fac38d096770`, not of this
//! tracer (`emit::splice_tests::lamps`, "group count").
//!
//! shortcut (both, as the template's regions): the console's node-visit
//! budget (0xfffe visits, counted for the whole wave at the top level) is
//! never reached here.
//!
//! Alpha: neither walk handles it, so none is lost. Inside the lamp shadow
//! region the only reads are of the structures (the root node 0x143c, the
//! nodes 0x157c, the instance 0x1730 and 0x1788-0x1790, the bottom level's
//! header 0x1760-0x1768 and 0x1f60-0x1f68, a leaf's pair bit 0x1c74, a
//! parent pointer 0x1fa8) and the two node tests; the laser's likewise
//! (apart from its kept set-up). No image is sampled and no material or
//! vertex is read, so a cut-out surface (leaves, fences) shadows as a
//! solid one on the console too (`emit::splice_tests::lamps`, "reads no
//! texture or material").
//!
//! Not spliced (the census of 2026-12-01, `tools/others-study-2026-12-01/
//! wave-census/report-census-run.md`):
//! - `GpuParticleCollision:CS_CollisionRaytraced` `caf96a3229145fa6`: a
//!   template walk (the 64-bit node test, 0x2630) whose candidate code is
//!   an alpha test: for a triangle whose material record (dword 0) has no
//!   0x3c000 bit it reads through buffer descriptors picked per lane (the
//!   waterfall at 0x2b78-0x2ba4 and those after it) and samples the alpha
//!   channel of a texture picked per lane (`image_sample_l` dmask 0x8 at
//!   0x3070), kept only if at least the record's dword 21 (0x2ae4,
//!   0x3090). A host query would need that code run as the candidate's
//!   body with the candidate's instance, geometry, primitive and
//!   barycentrics, which the splice cannot do (its bodies are flag tests
//!   rebuilt by hand); and the code after the walk reads the hit's node
//!   words (0x326c-0x3434) and material record (0x347c-0x354c), which
//!   the hit record would have to give as the console's nodes hold them.
//! - `shadowmask:CS_TraceShadowRays_{Eighth,Quarter,Half,Full,
//!   FullAdaptive}` (`96ccb14ef981fd85`, `0e64f14fae060d04`,
//!   `002e93a6cc2aa355`, `07c93bfb77fecebb`, `dbdbf36298727135`): this
//!   walk's form, twice: first, where the light names one, on its own
//!   structure (an index in its record, `s_bfe_u32 s56` at 0x1510 in
//!   `96ccb14e`, into the bindless table `s[6:7]`, 0x1de8), then on t353. The first descriptor is read
//!   at a dynamic offset and used only as an address, which the translator
//!   refuses ("a descriptor read only as data"), so none of them
//!   translates; a splice would also need a host top level per such
//!   heap entry. None is among the tracers the title creates
//!   (`victory_gpu` `pipeline::leave_out::TRACERS`).
//! - `CS_TraceShadowRays_Fullres` `4e816e1ef600ddcf`: a template walk (the
//!   64-bit node test, 0x1700), translated in the approximate 32-lane form;
//!   not among the tracers the title creates either.
//! - `CS_GenerateShadowMasks_Raytraced` `12b0005a30bc18a9` has no node
//!   test, so no walk to splice; it is translated in the approximate
//!   32-lane form (the census' trial gives it the wave-wide form with
//!   `VICTORY_WAVE32_ALLOW`, with branches inside loops).

use super::{Out, Query, Region, Spliced};
use crate::ir::{EXEC, Program, Reg, Value};
use std::collections::{HashMap, HashSet};

/// The lamp shadow tracer, spliced with `VICTORY_HOST_RT_LAMPS=shadows`
/// ([`shadows_on`]).
pub const LAMP_SHADOWS: &str = "559d9f0184e15fe3";
/// The laser's tracer, spliced with `VICTORY_HOST_RT_LAMPS=laser`
/// ([`laser_on`]).
pub const LASER: &str = "32ed072b9f845048";

/// The first view of this family (after the reflections' sun shadow
/// trace's, `super::REFLECT_SHADOWS_PROGRAM`): the lamp shadow
/// tracer's t353, then the laser's t354.
pub const FIRST_VIEW: u8 = 15;
/// The views of this family.
pub const VIEWS: u8 = 2;

/// The lamp shadow tracer: view [`FIRST_VIEW`] (t353, table dword 24).
pub static LAMP_SHADOWS_PROGRAM: Spliced = Spliced {
    hash: LAMP_SHADOWS,
    tlas: &[(353, 24)],
    first_view: FIRST_VIEW,
    node_tests: &[0x1500, 0x1c28],
    // The top level's view (before the region), TMax, and the code after
    // the region: the hit's test and the visibility.
    named: &[
        (0x13d8, "s_load_dwordx4"),
        (0x13f8, "v_mad_f32"),
        (0x1400, "v_mov_b32"),
        (0x20c8, "v_cmp_ne_u32"),
        (0x20d0, "v_cmp_lt_u32"),
        (0x20f0, "v_cndmask_b32"),
    ],
    rsrc: 0,
    regions: shadow_regions,
};

/// The laser's tracer: view `FIRST_VIEW + 1` (t354, table dword 8).
pub static LASER_PROGRAM: Spliced = Spliced {
    hash: LASER,
    tlas: &[(354, 8)],
    first_view: FIRST_VIEW + 1,
    node_tests: &[0x1c8, 0x880],
    // The top level's view and the ray's load (before the region), and
    // the code after the region: the hit's test and the distance stored.
    named: &[
        (0x74, "s_load_dwordx4"),
        (0xa8, "buffer_load_dwordx4"),
        (0xccc, "v_cmp_lt_u32"),
        (0xcd8, "v_add_f32"),
        (0xcf8, "buffer_store_dword"),
    ],
    rsrc: 0,
    regions: laser_regions,
};

/// The node test of this family's programs (the 32-bit form), and the
/// instruction at each of their regions' exits (the hit's test; the
/// template's regions end where EXEC is restored).
pub(super) const NODE_TEST: &str = "image_bvh_intersect_ray";
pub(super) fn exit_name(s: &Spliced) -> Option<&'static str> {
    if std::ptr::eq(s, &LAMP_SHADOWS_PROGRAM) {
        Some("v_and_b32")
    } else if std::ptr::eq(s, &LASER_PROGRAM) {
        Some("v_cmp_ne_u32")
    } else {
        None
    }
}

/// Whether `s` is one of this family's programs.
pub fn ours(s: &Spliced) -> bool {
    exit_name(s).is_some()
}

/// Whether `s`, one of this family's, is spliced in this process.
pub(super) fn on(s: &Spliced) -> bool {
    if std::ptr::eq(s, &LAMP_SHADOWS_PROGRAM) { shadows_on() } else { laser_on() }
}

/// `VICTORY_HOST_RT_LAMPS` with `shadows` in it (and `super::probes_on`):
/// the lamp shadow tracer is spliced ([`LAMP_SHADOWS_PROGRAM`]). Off by
/// default; the shader cache key holds a record of its own for it.
pub fn shadows_on() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_SHADOWS.get() {
        return on && super::probes_on();
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    super::probes_on() && *ON.get_or_init(|| names(std::env::var(SWITCH).ok().as_deref(), "shadows"))
}

/// `VICTORY_HOST_RT_LAMPS` with `laser` in it (and `super::probes_on`): the
/// laser's tracer is spliced ([`LASER_PROGRAM`]). Off by default; the
/// shader cache key holds a record of its own for it.
pub fn laser_on() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_LASER.get() {
        return on && super::probes_on();
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    super::probes_on() && *ON.get_or_init(|| names(std::env::var(SWITCH).ok().as_deref(), "laser"))
}

/// The family's switch.
pub const SWITCH: &str = "VICTORY_HOST_RT_LAMPS";

/// The switch's entries that change a translation, each with the record
/// the shader cache key holds for it (the program's own, with its hash),
/// in the key's order.
pub const TRANSLATED: [(&str, &str); 2] = [
    ("shadows", "host rt lamp shadows 559d9f0184e15fe3"),
    ("laser", "host rt laser 32ed072b9f845048"),
];

/// Whether the list `value` names `name` (case aside), as
/// `super::ic_names`.
pub fn names(value: Option<&str>, name: &str) -> bool {
    super::ic_names(value, name)
}

#[cfg(test)]
thread_local! {
    pub(crate) static TEST_SHADOWS: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    pub(crate) static TEST_LASER: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// The lamp shadow tracer's registers: the ray's origin (v11, v14, v13),
/// direction (v18, v19, v53) and TMax (v15); the hit (v17), its distance
/// (v15) and the node visits (v24).
pub const SHADOW_ORIGIN: [u8; 3] = [11, 14, 13];
pub const SHADOW_DIRECTION: [u8; 3] = [18, 19, 53];
pub const SHADOW_TMAX: u8 = 15;
pub const SHADOW_HIT: u8 = 17;
pub const SHADOW_VISITS: u8 = 24;

/// The laser's registers: the ray's origin (v1, v2, v3), unit direction
/// (v6, v9, v11) and TMax (v4); the hit (v7), its distance (v4) and the
/// node visits (v14).
pub const LASER_ORIGIN: [u8; 3] = [1, 2, 3];
pub const LASER_DIRECTION: [u8; 3] = [6, 9, 11];
pub const LASER_TMAX: u8 = 4;
pub const LASER_HIT: u8 = 7;
pub const LASER_VISITS: u8 = 14;

/// The lamp shadow tracer's region (see the module notes).
pub fn shadow_regions() -> Vec<Region> {
    vec![Region {
        query: Query::LampShadow,
        entry: 0x1404,
        exit: 0x20b8,
        holes: &[],
        materials: &[],
        vectors: &[11, 14, 13, 18, 19, 53, SHADOW_TMAX],
        scalars: &[],
        outs: &[(SHADOW_HIT, Out::Hit), (SHADOW_TMAX, Out::T), (SHADOW_VISITS, Out::Zero)],
        // (0x212c restores EXEC from s36, saved at 0xd.. before the region)
        exec_copy: None,
    }]
}

/// The laser's region (see the module notes).
pub fn laser_regions() -> Vec<Region> {
    vec![Region {
        query: Query::Laser,
        entry: 0xb0,
        exit: 0xcc8,
        holes: &[],
        materials: &[],
        vectors: &[1, 2, 3, 6, 9, 11, LASER_TMAX],
        scalars: &[],
        outs: &[(LASER_HIT, Out::Hit), (LASER_TMAX, Out::T), (LASER_VISITS, Out::Zero)],
        // (0xcec restores EXEC from s28, saved at 0x3c before the region)
        exec_copy: None,
    }]
}

/// The instructions a region of this family keeps as they are, before its
/// stand-in, apart from material loads (it has none): the ray's set-up
/// that the title's code computes inside the region. The laser's: TMax as
/// a float (0xe4), the direction's load (0xf0), its squared length
/// (0x110-0x12c), the reciprocal root (0x13c) and the unit direction
/// (0x140-0x150). They run for every lane of the region (the title skips
/// them where the top level is empty; they only load and compute).
pub fn kept(query: Query) -> &'static [usize] {
    match query {
        Query::Laser => &[0xe4, 0xf0, 0x110, 0x118, 0x12c, 0x13c, 0x140, 0x148, 0x150],
        _ => &[],
    }
}

/// The instruction at each of [`kept`]'s offsets, for the fingerprint.
pub fn kept_names(query: Query) -> &'static [&'static str] {
    match query {
        Query::Laser => &[
            "v_cvt_f32_f16",
            "buffer_load_dwordx2",
            "v_fma_mix_f32",
            "v_fma_mix_f32",
            "v_fma_mix_f32",
            "v_rsq_f32",
            "v_fma_mix_f32",
            "v_fma_mix_f32",
            "v_fma_mix_f32",
        ],
        _ => &[],
    }
}

/// Whether region `r` of `p` (as built without the splice) leaves EXEC as
/// it found it: the template's regions are entered under a saved mask that
/// the code at their exit restores (`Region::exec_copy`); this family's
/// walks narrow EXEC and restore it themselves before every way out, so
/// the code after one reads an EXEC value the region wrote. That value
/// must be the entry's, which the stand-in leaves alone.
///
/// Proved by the values alone: `x` is the EXEC value that reaches the
/// entry; every EXEC value an instruction outside the region reads, or
/// that a join outside it takes, is followed back through the joins and,
/// inside the region, through plain copies (`s_mov_b32` of a register, the
/// saved mask of an `s_*_saveexec_b32`), and each way back must end at
/// `x`. Anything else written inside (a narrowed mask) on a way back, an
/// entry in more than one copy of its block, or no EXEC value found at the
/// entry: `false`.
pub fn exec_kept(p: &Program, r: &Region) -> bool {
    use crate::gfx10::{Fields, Operand};
    let exec = Reg::S(EXEC);
    let inside_block = |b: &crate::ir::Block| b.offset != r.entry && r.contains(b.offset);
    // The EXEC value at the entry: the last one written before it in its
    // block, else the block's join, else the first one read from it on.
    let mut entries = Vec::new();
    for b in &p.blocks {
        let Some(n) = b.insts.iter().position(|i| i.machine.offset == r.entry) else { continue };
        let before = b.insts[..n].iter().rev().find_map(|i| i.write(exec));
        let joined = b.phis.iter().find(|f| f.reg == exec).map(|f| f.value);
        let after = || {
            let first = b.insts[n..].iter().find(|i| i.read(exec).is_some() || i.write(exec).is_some())?;
            first.read(exec)
        };
        entries.push(before.or(joined).or_else(after));
    }
    let [Some(x)] = entries[..] else { return false };
    // Where each value is made: a join (its block), or an instruction.
    enum Made<'a> {
        Join(&'a crate::ir::Block, &'a crate::ir::Phi),
        By(&'a crate::ir::Inst, Reg),
    }
    let mut made: HashMap<Value, Made> = HashMap::new();
    for b in &p.blocks {
        for f in &b.phis {
            made.insert(f.value, Made::Join(b, f));
        }
        for i in &b.insts {
            for &(reg, v) in &i.writes {
                made.insert(v, Made::By(i, reg));
            }
        }
    }
    // What `v` copies, if the instruction inside the region that made it
    // only copied a register.
    let copied = |i: &crate::ir::Inst, reg: Reg| -> Option<Value> {
        let Fields::Sop { dst: Some(Operand::Scalar { code: dst, .. }), ref src, .. } = i.fields else { return None };
        if reg != Reg::S(dst) {
            return None;
        }
        let name = i.name();
        if name == "s_mov_b32" {
            let [Operand::Scalar { code, .. }] = src[..] else { return None };
            return i.read(Reg::S(code));
        }
        // (the destination of a saveexec is the mask before it)
        (name.ends_with("_saveexec_b32") && dst != EXEC).then(|| i.read(exec)).flatten()
    };
    // Every way back from `v` ends at `x`.
    let mut seen: HashSet<Value> = HashSet::new();
    let mut is_x = |v: Value| -> bool {
        let mut todo = vec![v];
        while let Some(v) = todo.pop() {
            if v == x || !seen.insert(v) {
                continue;
            }
            match made.get(&v) {
                Some(Made::Join(b, f)) if inside_block(b) => todo.extend(&f.args),
                Some(&Made::By(i, reg)) if r.contains(i.machine.offset) => match copied(i, reg) {
                    Some(from) => todo.push(from),
                    None => return false,
                },
                // Made outside the region and not the entry's.
                _ => return false,
            }
        }
        true
    };
    // The values the region hands to the code outside it: EXEC as an
    // instruction outside reads it, or as a join outside takes it, where
    // the value was made inside.
    let from_inside = |v: Value| match made.get(&v) {
        Some(Made::Join(b, _)) => inside_block(b),
        Some(Made::By(i, _)) => r.contains(i.machine.offset),
        None => false,
    };
    for b in &p.blocks {
        if !inside_block(b) {
            for f in b.phis.iter().filter(|f| f.reg == exec) {
                for &a in f.args.iter().filter(|&&a| from_inside(a)) {
                    if !is_x(a) {
                        return false;
                    }
                }
            }
        }
        for i in b.insts.iter().filter(|i| !r.contains(i.machine.offset)) {
            if let Some(v) = i.read(exec)
                && from_inside(v)
                && !is_x(v)
            {
                return false;
            }
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::splice::{PROGRAMS, TEST_PROBES, VIEWS as ALL_VIEWS, spliced, spliced_named, view_program};

    /// The family's switch is a list, as `VICTORY_HOST_RT_IC`.
    #[test]
    fn the_lamps_switch_is_a_list() {
        assert!(names(Some("shadows"), "shadows"));
        assert!(names(Some(" laser , Shadows"), "shadows"));
        assert!(names(Some("shadows,laser"), "laser"));
        assert!(!names(Some("shadow"), "shadows"));
        assert!(!names(Some("lasers"), "laser"));
        assert!(!names(None, "laser"));
    }

    /// Each of the two is spliced only with its own entry and the probe
    /// tracer's switch; neither entry splices the other's program.
    #[test]
    fn each_program_needs_its_entry_and_the_probes_switch() {
        let hash = |s: &str| u64::from_str_radix(s, 16).unwrap();
        let was = (TEST_PROBES.get(), TEST_SHADOWS.get(), TEST_LASER.get());
        for probes in [false, true] {
            for shadows in [false, true] {
                for laser in [false, true] {
                    TEST_PROBES.set(Some(probes));
                    TEST_SHADOWS.set(Some(shadows));
                    TEST_LASER.set(Some(laser));
                    assert_eq!(spliced(hash(LAMP_SHADOWS)).is_some(), probes && shadows);
                    assert_eq!(spliced_named(LAMP_SHADOWS).is_some(), probes && shadows);
                    assert_eq!(spliced(hash(LASER)).is_some(), probes && laser);
                    assert_eq!(spliced_named(LASER).is_some(), probes && laser);
                }
            }
        }
        TEST_PROBES.set(was.0);
        TEST_SHADOWS.set(was.1);
        TEST_LASER.set(was.2);
    }

    /// The family's views are its own, after the others', one a program;
    /// its regions keep only instructions inside them, each named.
    #[test]
    fn the_familys_views_and_regions_are_its_own() {
        assert!(std::ptr::eq(view_program(FIRST_VIEW).unwrap(), &LAMP_SHADOWS_PROGRAM));
        assert!(std::ptr::eq(view_program(FIRST_VIEW + 1).unwrap(), &LASER_PROGRAM));
        assert!(FIRST_VIEW + VIEWS <= ALL_VIEWS);
        assert_eq!(PROGRAMS.iter().filter(|s| ours(s)).count(), usize::from(VIEWS));
        for r in shadow_regions().into_iter().chain(laser_regions()) {
            let (kept, names) = (kept(r.query), kept_names(r.query));
            assert_eq!(kept.len(), names.len());
            assert!(kept.windows(2).all(|w| w[0] < w[1]));
            assert!(kept.iter().all(|&o| r.contains(o) && o + 8 <= r.exit - 8), "{:?}", r.query);
            assert!(r.materials.is_empty() && r.exec_copy.is_none());
        }
        assert_eq!(kept(Query::Near), &[] as &[usize]);
        assert_eq!(TRANSLATED.map(|t| t.0), ["shadows", "laser"]);
        assert!(TRANSLATED[0].1.ends_with(LAMP_SHADOWS) && TRANSLATED[1].1.ends_with(LASER));
    }
}
