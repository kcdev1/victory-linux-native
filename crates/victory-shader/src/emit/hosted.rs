//! A hosted region's stand-in (`crate::splice`, `VICTORY_HOST_RT=probes`)
//! as DXR 1.1 inline ray queries against the host's top levels.
//!
//! Each query is the console template's loop as DXR has it:
//!
//! ```text
//! if (the host has the top level && the ray is one to trace) {
//!     RayQuery q; q.TraceRayInline(tlas, flags, mask, ray);
//!     while (q.Proceed())
//!         if (q.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE) {
//!             the title's candidate code (its trackers, its material lookup);
//!             if (it commits) q.CommitNonOpaqueTriangleHit();
//!             if (++n == MOST_CANDIDATES) q.Abort();
//!         }
//!     the committed hit (Committed*) or a miss
//! } else a miss
//! ```
//!
//! then the title's own post-loop code (the compares of its trackers with
//! the hit, the hit's ids) written from `Committed*` instead of the loads
//! through the hit node, into the VGPRs the decode maps
//! (tools/host-rt-checks-2026-11-27.md sections 2b, 2c, 2e). The float
//! operations are the title's, in its order: its fused multiply-adds as
//! `FMad`, its legacy multiplies as such, its minimum as the hardware's.
//!
//! The candidate code's material lookup (`t340[m]`, `m` the instance's
//! hit group contribution plus the geometry index) is the region's own
//! `buffer_load_dword ... idxen`, kept by the splice and lowered here, in
//! the loop, at the candidate's `m`: its descriptor is traced and bound as
//! for any other load of the program.
//!
//! Readings the decode left open (tools/host-rt-checks-2026-11-27.md,
//! unknowns), taken here as the best supported, each with what shows a
//! mismatch in the first run:
//! - U1: the instance index the title reads at `inst+0x70 & 0xffff` is
//!   DXR's `InstanceIndex` (the resolve indexes the 64-byte instance descs
//!   with it): written from `CommittedInstanceIndex`. A host top level
//!   whose instances are not 1:1 with the title's descs breaks it; on
//!   screen, hit materials from the wrong instance.
//! - U2: the triangle node's primitive and geometry fields are DXR's
//!   `PrimitiveIndex` and `GeometryIndex`: written from `Committed*`. On
//!   screen, wrong surfaces of the right instance.
//! - The barycentrics: the console's I and J weigh the input triangle's
//!   second and third vertices (`crate::bvh`), DXR's x and y the same.
//! - U3: no node-visit budget (`host_rt_probes` logs the console's).
//! - L2's translucent record: the code ORs bit 31 in for a 0x20000
//!   surface whether or not it is the nearest so far (0x1ec0-0x1ed8; the
//!   checks note has it only for the nearest), so the bit depends on the
//!   order candidates come in, on the console too.
//!
//! The irradiance cache's gather (`splice::gather_regions`,
//! `VICTORY_HOST_RT_IC=gather`): the same loop with ray flags none (no
//! culling; opacity as the geometry's and instance's flags say), instance
//! mask 0x58 (L7: 0xff), from the cell's point with TMin 0, and the
//! candidate code of each loop's kind ([`Body`]) reading `t340[m]` dwords 0
//! and 1 through the region's two kept loads. Its post-blocks are written
//! from `Committed*` as the title's compute them (0x1860-0x1b24 and the
//! others: [`gather_post`]): the hit past the nearest back surface
//! (`t > 1e-4 + tB`) becomes that surface (geometry 0x3ff, no ids), a miss
//! with a back surface the same at its distance, a miss without one the
//! flag the title traces again on. A pair's second query (L6, L8) runs for
//! the first's misses from the exit of the sphere (`|p|^2` the title's),
//! keeps the first's trackers, and its distance is given past the step.
//! shortcut: the console's node-visit budget (`s64 > 0xfffe`, every loop)
//! is never reached here, so no hit is replaced by the back surface for
//! it.
//!
//! shortcut: a ray with a NaN or infinite component, a zero direction or
//! TMin past TMax is not traced (a miss); the console would walk it.
//! shortcut: a query is aborted after [`MOST_CANDIDATES`] candidates (its
//! committed hit is then the nearest so far); the console's own budget
//! (`cb 0x1c0 + 0x78`, unknown U3) is not reproduced: here no ray runs out
//! of node visits, so none takes the far-field fallback for it.

use super::{Bin, Cast, Fields, Inst, Lower, Operand, Reg, Term, V, Val, Why, pred};
use crate::emit::bitcode::{Attr, Ty};
use crate::emit::ray_query::{
    CANDIDATE_NON_OPAQUE_TRIANGLE, COMMITTED_TRIANGLE_HIT, RAY_FLAG_ACCEPT_FIRST_HIT, RAY_FLAG_CULL_BACK_FACING,
    RAY_FLAG_CULL_FRONT_FACING, RAY_FLAG_FORCE_NON_OPAQUE, RAY_FLAG_FORCE_OPAQUE, State,
};
use crate::emit::shader::{HITS_VIEWS, SLOT_HITS, SLOT_TLAS, USER_HOST_TLAS, flags};
use crate::native::RootType;
use crate::splice::{REFLECT_SHADOW_DIRECTION, REFLECT_SHADOW_POINT, REFLECT_SHADOW_TMAX, REFLECT_SHADOW_TMIN};
use crate::splice::{
    self, DIRECTION, ORIGIN, Out, Query, RADIUS, SHADOW_LIGHT, SHADOW_MAIN_LIGHT, SHADOW_MAIN_TMAX, SHADOW_POINT,
    SHADOW_STEP, SHADOW_TMAX, TMAX,
};

/// The lamp shadow tracer's and the laser's stand-ins (`splice::lamps`,
/// `VICTORY_HOST_RT_LAMPS`).
#[path = "hosted_lamps.rs"]
pub(in crate::emit) mod lamps;

/// Candidates one query takes at most before it is aborted.
pub(crate) const MOST_CANDIDATES: u32 = 4096;

/// The title's ray offset (the literal of `v_fmac_f32` at 0x7fc, 0x1644)
/// and hit bias (0x1458, 0x2ebc): 1e-4.
const OFFSET: u32 = 0x38d1_b717;
/// The title's far TMax and the trackers' start: 10000.0.
const FAR: u32 = 0x461c_4000;
const MINUS_ONE: u32 = 0xbf80_0000;

/// L1-L3: back faces culled (as the instance flags say), the instance
/// mask 0xDA (0xc5c, 0x1ad4, 0x2684). Procedural candidates are skipped
/// in the loop rather than by `SKIP_PROCEDURAL_PRIMITIVES`, which needs a
/// device feature.
const NEAR_FLAGS: u32 = RAY_FLAG_CULL_BACK_FACING;
const NEAR_MASK: u32 = 0xda;
/// L4, L5: every triangle not opaque, no culling, any mask bit (0x357c,
/// 0x3f88, 0x3404).
const FAR_FLAGS: u32 = RAY_FLAG_FORCE_NON_OPAQUE;
const FAR_MASK: u32 = 0xff;
/// The irradiance cache's shadow trace (`splice::shadow_regions`): every
/// triangle opaque (no flag or material is read in its loops), the first
/// hit ends the walk (v29 = 0 leaves the loop, 0xa00, 0x1200), the
/// instance mask 0x40 (`inst+48 >> 30 & 1`, 0x7d0, 0xfc8); S1 culls
/// nothing (the instance's cull sign times 0, 0x9c0), S2 front faces (times
/// -1, 0x1148; times 1 is the probe tracer's back-face cull).
const SHADOW_FLAGS: u32 = RAY_FLAG_FORCE_OPAQUE | RAY_FLAG_ACCEPT_FIRST_HIT;
const SHADOW_MAIN_FLAGS: u32 = SHADOW_FLAGS | RAY_FLAG_CULL_FRONT_FACING;
const SHADOW_MASK: u32 = 0x40;

/// The reflections' sun shadow trace (`splice::reflect_shadow_regions`):
/// RS1 as the shadow trace's S1 ([`SHADOW_FLAGS`]: no culling, the
/// instance's cull sign times 0 at 0xbe8) with the instance mask 0x80
/// (`inst+48 >> 31`, 0xa78); RS2 and RS3 cull back faces (times 1, 0x1438,
/// 0x1b78: the probe tracer's cull) with the mask 0x40 (0x12c8, 0x19f8).
const REFLECT_SHADOW_MAIN_FLAGS: u32 = SHADOW_FLAGS | RAY_FLAG_CULL_BACK_FACING;
const REFLECT_SHADOW_FIELD_MASK: u32 = 0x80;
const REFLECT_SHADOW_MAIN_MASK: u32 = 0x40;

/// The material flags the candidate code tests (`f = t340[m]`, dword 0).
const SURFACE: u32 = 0x1000;
const MARKED_800: u32 = 0x800;
const TRANSLUCENT: u32 = 0x3c000;
const TRANSLUCENT_ALT: u32 = 0x20000;
const MARKED_200: u32 = 0x200;
/// The gather's (`splice::gather_regions`): `f & 0x100` takes a back face
/// as a front one, `t340[m]` dword 1 bit 2 keeps a surface from the back
/// tracker.
const MARKED_100: u32 = 0x100;
const SECOND_4: u32 = 4;
/// The gather's ray flags: none (the instance's cull sign times 0 in every
/// loop; triangles opaque by their geometry's and instance's flags); the
/// instance mask of L1-L6 and L8 (`inst+48 & 0x58000000`, 0x112c: the
/// program's, `splice::GatherRegisters::mask`) and of L7 (any bit:
/// `inst+48 > 0xffffff`, 0x73fc).
const GATHER_FLAGS: u32 = 0;
const GATHER_FAR_MASK: u32 = 0xff;
/// The alpha gather's A4 (`splice::alpha_gather_regions`): back faces
/// culled (the instance's cull sign times 1, 0x3f58), instance mask 0x58
/// (0x3e04), straight up.
const UP_FLAGS: u32 = RAY_FLAG_CULL_BACK_FACING;
const UP_MASK: u32 = 0x58;
/// The gather's record of its nearest translucent surface: `m | prim << 15
/// | 0x4000` (0x1628-0x1630).
const RECORD_BIT: u32 = 0x4000;
/// The alpha gather's packing of its 0x800 surface's id (0x2c58).
const ALPHA_ID8_BITS: u32 = 0x1fc00;
/// 1.0.
const ONE: u32 = 0x3f80_0000;
/// The id the gather's post-blocks give a hit past its back surface
/// (0x1984).
const INSIDE_GEOMETRY: u32 = 0x3ff;

/// The gather's candidate code (`splice` notes): L1, L4, L5 (`Near`:
/// trackers t1, t8, id8, tT, rec, t9, id9, tB), L2, L3 (`Main`: tT, t9,
/// id9, tB), L6, L8 (`Second`: t1, t8, id8, tT, tB, from the first query's).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Body {
    Near,
    Main,
    Second,
}

/// The gather's live-ins for a region ([`Lower::gather_inputs`]).
struct GatherIn {
    point: [V; 3],
    direction: [V; 3],
    t_max: V,
    /// `|p|^2` and the sphere's radius, for a pair.
    reach: Option<(V, V)>,
    /// The instance mask of its loops (`splice::GatherRegisters::mask`).
    mask: u32,
}

thread_local! {
    /// While a stand-in's queries are made: views whose counts go to
    /// another counted view (`emit::shader::HITS_VIEWS`: the reflection
    /// tracer's second half, `hosted_reflect.rs`).
    pub(super) static COUNT_AS: std::cell::Cell<Option<[(u8, u8); 2]>> = const { std::cell::Cell::new(None) };
}

/// One ray of a query.
pub(super) struct Ray {
    /// The top level: `k` of `t<SLOT_TLAS + k>` (`splice::TLAS_REGISTERS`).
    pub(super) view: u8,
    pub(super) flags: u32,
    pub(super) mask: u32,
    /// The instance mask as a value of the program (an i32), in place of
    /// `mask` (`splice::reflect`: the title's `s52`).
    pub(super) mask_value: Option<V>,
    pub(super) origin: [V; 3],
    pub(super) t_min: V,
    pub(super) direction: [V; 3],
    pub(super) t_max: V,
}

/// The candidate triangle, as the candidate code reads it.
pub(super) struct Candidate {
    pub(super) t: V,
    pub(super) front: V,
    pub(super) id: V,
    /// Its instance's contribution plus its geometry's index (the title's
    /// `m`).
    pub(super) hit_group: V,
    pub(super) primitive: V,
    /// Each of the two (`splice::reflect`'s alpha test reads them apart).
    pub(super) contribution: V,
    pub(super) geometry: V,
    /// The query (its candidate's barycentrics are read where they are
    /// needed: `Shader::ray_query_candidate_barycentrics`).
    pub(super) query: V,
}

/// The shadow trace's live-ins ([`Lower::shadow_inputs`]).
struct ShadowIn {
    point: [V; 3],
    light: [V; 3],
    t_max: V,
    step: Option<V>,
}

/// What a query committed: its values where `hit`, else the miss's (t the
/// ray's TMax, the rest 0 or false). `T`: a value of the program, or in
/// tests one lane's ([`PostOps`]).
pub(in crate::emit) struct Committed<T = V> {
    pub(in crate::emit) hit: T,
    pub(in crate::emit) t: T,
    pub(in crate::emit) bary: [T; 2],
    pub(in crate::emit) front: T,
    pub(in crate::emit) index: T,
    pub(in crate::emit) geometry: T,
    pub(in crate::emit) primitive: T,
    pub(in crate::emit) hit_group: T,
}

/// The operations the gather's post-blocks are written in
/// ([`gather_field_post`], [`gather_first_outs`], [`gather_post`]): the
/// program's, in [`Lower`]'s current block, and in tests one lane's on the
/// CPU, so that a test of the record the title packs from them runs the
/// stand-in's own post-block.
pub(in crate::emit) trait PostOps {
    type V: Copy;
    /// An f32 constant, by its bits.
    fn float(&mut self, bits: u32) -> Self::V;
    fn int(&mut self, x: u32) -> Self::V;
    fn truth(&mut self, b: bool) -> Self::V;
    fn fadd(&mut self, a: Self::V, b: Self::V) -> Self::V;
    /// The ordered compare `p` (`pred::OGT`, `OLT`, `OLE`) of two f32s.
    fn fcmp(&mut self, p: u8, a: Self::V, b: Self::V) -> Self::V;
    /// The hardware's minimum ([`Lower::max_min`]).
    fn fmin(&mut self, a: Self::V, b: Self::V) -> Self::V;
    fn select(&mut self, c: Self::V, t: Self::V, f: Self::V) -> Self::V;
    /// Of two i1s.
    fn and(&mut self, a: Self::V, b: Self::V) -> Self::V;
    fn xor(&mut self, a: Self::V, b: Self::V) -> Self::V;
    /// An i1 as an i32 0 or 1.
    fn zext(&mut self, b: Self::V) -> Self::V;
    /// An f32's bits as an i32.
    fn bits(&mut self, f: Self::V) -> Self::V;
}

impl PostOps for Lower<'_> {
    type V = V;
    fn float(&mut self, bits: u32) -> V {
        self.s.m.f32(bits)
    }
    fn int(&mut self, x: u32) -> V {
        self.s.m.i32(x)
    }
    fn truth(&mut self, b: bool) -> V {
        self.s.m.bool(b)
    }
    fn fadd(&mut self, a: V, b: V) -> V {
        self.s.m.bin(self.cur, Bin::Add, a, b)
    }
    fn fcmp(&mut self, p: u8, a: V, b: V) -> V {
        self.s.m.cmp(self.cur, p, a, b)
    }
    fn fmin(&mut self, a: V, b: V) -> V {
        self.max_min(false, a, b)
    }
    fn select(&mut self, c: V, t: V, f: V) -> V {
        self.s.m.select(self.cur, c, t, f)
    }
    fn and(&mut self, a: V, b: V) -> V {
        self.s.m.bin(self.cur, Bin::And, a, b)
    }
    fn xor(&mut self, a: V, b: V) -> V {
        self.s.m.bin(self.cur, Bin::Xor, a, b)
    }
    fn zext(&mut self, b: V) -> V {
        let i32t = self.s.t.i32;
        self.s.m.cast(self.cur, Cast::ZExt, b, i32t)
    }
    fn bits(&mut self, f: V) -> V {
        self.as_int(f)
    }
}

/// The post-block of the gather's G1 (L1, 0x1860-0x1b24): from its
/// committed hit `hit` and its trackers `tr` (t1, t8, id8, tT, its record,
/// t9, id9, tB) the translucent record and id9 ([`gather_first_outs`]),
/// whether a 0x1000 surface is not past the hit, and the rest
/// ([`gather_post`]).
pub(in crate::emit) fn gather_field_post<O: PostOps>(
    o: &mut O,
    hit: &Committed<O::V>,
    tr: &[O::V],
) -> Vec<(Out, O::V)> {
    let mut outs = gather_first_outs(o, hit, tr);
    let surface = o.fcmp(pred::OLE, tr[0], hit.t);
    let surface = o.zext(surface);
    outs.push((Out::Surface, surface));
    outs.extend(gather_post(o, hit, tr[7], Some((tr[1], tr[2])), None));
    outs
}

/// After L1, L4, L5 with its own t (0x1864-0x18a0): the translucent
/// record if its surface is before the hit (`tT < t`), the 0x200
/// surface's id if it is not past it, else 31.
pub(in crate::emit) fn gather_first_outs<O: PostOps>(
    o: &mut O,
    hit: &Committed<O::V>,
    tr: &[O::V],
) -> Vec<(Out, O::V)> {
    let (izero, id_none) = (o.int(0), o.int(31));
    let before_t = o.fcmp(pred::OLT, tr[3], hit.t);
    let translucent = o.select(before_t, tr[4], izero);
    let before9 = o.fcmp(pred::OLE, tr[5], hit.t);
    let id9 = o.select(before9, tr[6], id_none);
    vec![(Out::Translucent, translucent), (Out::Id9, id9)]
}

/// The gather's post-block common to L1-L6 and L8 (the miss values and
/// the rest in `splice::Out`'s notes): `hit` the committed (or merged)
/// hit, `t_b` the back tracker, `id8` its tracker `(t8, id8)` where the
/// region leaves its id, `step` after a pair.
pub(in crate::emit) fn gather_post<O: PostOps>(
    o: &mut O,
    hit: &Committed<O::V>,
    t_b: O::V,
    id8: Option<(O::V, O::V)>,
    step: Option<O::V>,
) -> Vec<(Out, O::V)> {
    let (none, izero, yes) = (o.int(u32::MAX), o.int(0), o.truth(true));
    // s1: past the back surface (0x18c4, 0x18fc); budget: never here
    let offset = o.float(OFFSET);
    let bias = o.fadd(offset, t_b);
    let beyond = o.fcmp(pred::OGT, hit.t, bias);
    let least = o.fmin(hit.t, t_b);
    let t_hit = o.select(beyond, least, hit.t);
    let t_hit = match step {
        Some(s) => o.fadd(t_hit, s),
        None => t_hit,
    };
    let far = o.float(FAR);
    let has_b = o.fcmp(pred::OGT, far, t_b);
    let t_miss = match step {
        Some(s) => o.fadd(s, t_b),
        None => t_b,
    };
    let minus_one = o.float(MINUS_ONE);
    let t_miss = o.select(has_b, t_miss, minus_one);
    let t = o.select(hit.hit, t_hit, t_miss);
    let t = o.bits(t);
    let inside = o.int(INSIDE_GEOMETRY);
    let geometry_hit = o.select(beyond, inside, hit.geometry);
    let geometry_miss = o.select(has_b, inside, none);
    let geometry = o.select(hit.hit, geometry_hit, geometry_miss);
    let not_beyond = o.xor(beyond, yes);
    let plain = o.and(hit.hit, not_beyond);
    let index = o.select(plain, hit.index, none);
    let primitive = o.select(plain, hit.primitive, none);
    let front = o.zext(hit.front);
    let front = o.select(plain, front, izero);
    let bx = o.bits(hit.bary[0]);
    let by = o.bits(hit.bary[1]);
    let bx = o.select(hit.hit, bx, izero);
    let by = o.select(hit.hit, by, izero);
    let no_b = o.fcmp(pred::OLE, far, t_b);
    let flag = o.select(no_b, none, izero);
    let flag = o.select(hit.hit, izero, flag);
    let hit_group = o.select(hit.hit, hit.hit_group, none);
    let status = o.zext(hit.hit);
    let mut outs = vec![
        (Out::GatherT, t),
        (Out::GatherGeometry, geometry),
        (Out::GatherIndex, index),
        (Out::GatherPrimitive, primitive),
        (Out::GatherFront, front),
        (Out::BaryX, bx),
        (Out::BaryY, by),
        (Out::MissFlag, flag),
        (Out::HitGroup, hit_group),
        (Out::Hit, status),
    ];
    if let Some((t8, id8)) = id8 {
        let before8 = o.fcmp(pred::OLE, t8, hit.t);
        let id8 = o.select(before8, id8, izero);
        outs.push((Out::GatherId8, o.select(plain, id8, izero)));
    }
    outs
}

impl<'a> Lower<'a> {
    /// Whether the instruction at `i` of block `b` is one a hosted region
    /// kept for its stand-in (its material load, which `ir::build_hosted`
    /// leaves just before the stand-in): the stand-in runs it.
    pub(super) fn kept_by_hosted(&self, b: usize, i: usize) -> bool {
        let insts = &self.x.p.blocks[b].insts;
        let offset = insts[i].machine.offset;
        // The stand-in after the region's kept loads (at most two), in
        // the same block.
        for next in insts.iter().skip(i + 1).take(2) {
            if let Some(id) = next.machine.hosted_region() {
                return splice::region(id).is_some_and(|r| r.materials.contains(&offset));
            }
            if next.name() != "buffer_load_dword" {
                return false;
            }
        }
        false
    }

    /// The stand-in at `i` of block `b`.
    pub(super) fn hosted(&mut self, inst: &Inst, b: usize, i: usize) -> Result<(), Why> {
        let id = inst.machine.hosted_region().ok_or("a hosted region")?;
        let region = splice::region(id).ok_or("a stand-in for no region")?;
        let program = splice::program_of(id).ok_or("a stand-in for no program")?;
        // The reflections' sun shadow trace (`VICTORY_HOST_RT_REFLECT`).
        if region.query.reflect_shadows() {
            return self.hosted_reflect_shadow(inst, b, i, &region, program);
        }
        let views = splice::views(self.x.native, program).ok_or("the top levels' views")?;
        // The kept material loads, just before the stand-in in order.
        let n = region.materials.len();
        let insts = &self.x.p.blocks[b].insts;
        if i < n || (0..n).any(|k| insts[i - n + k].machine.offset != region.materials[k]) {
            return Err("the material loads a hosted region keeps");
        }
        let material = (n > 0).then(|| i - n);
        let guard = self.guard(b, i)?;
        let float = |l: &mut Self, reg: Reg| -> Result<V, Why> {
            let v = inst.read(reg).ok_or("an unread operand")?;
            l.float_of(v)
        };
        let shadow = matches!(region.query, Query::ShadowField | Query::ShadowMain);
        // (a gather's region of another program is lowered as the
        // irradiance cache gather's region it has the template of, from its
        // own registers: `splice::gather_registers`)
        let kind = region.query.as_gather();
        let gather = kind.is_some();
        // (the alpha gather's A4 reads its own ray: `alpha_up`)
        let up = region.query == Query::AlphaUp;
        // (`splice::lamps`: its own live-ins, read below)
        let lamp = matches!(region.query, Query::LampShadow | Query::Laser);
        let (mut ray, mut t_max, mut radius) = (None, None, None);
        if !shadow && !gather && !up && !lamp {
            let p = [float(self, Reg::V(ORIGIN[0]))?, float(self, Reg::V(ORIGIN[1]))?, float(self, Reg::V(ORIGIN[2]))?];
            let d = [
                float(self, Reg::V(DIRECTION[0]))?,
                float(self, Reg::V(DIRECTION[1]))?,
                float(self, Reg::V(DIRECTION[2]))?,
            ];
            ray = Some((p, d));
            if matches!(region.query, Query::Near | Query::Field) {
                t_max = Some(float(self, Reg::V(TMAX))?);
            }
            if region.query == Query::Field {
                radius = Some(float(self, Reg::S(RADIUS))?);
            }
        }
        // Whether the host binds a top level for each view (user data the
        // host computes, loaded in the entry block): views `first_view`
        // on, in the order of the program's top levels.
        let mut present = Vec::with_capacity(views.len());
        for (k, &(slot, dword)) in views.iter().enumerate() {
            let kind = USER_HOST_TLAS + u32::from(program.first_view) + k as u32;
            let word = self.host_word(RootType::Other(kind), slot, dword);
            let zero = self.s.m.i32(0);
            present.push(self.s.m.cmp(self.cur, pred::NE, word, zero));
        }
        // The shadow trace's and the gather's live-ins, read before the
        // guard opens.
        let shadow_in = if shadow { Some(self.shadow_inputs(inst, region.query)?) } else { None };
        let gather_in = if gather { Some(self.gather_inputs(inst, region.query)?) } else { None };
        let up_in = if up {
            let p = [
                float(self, Reg::V(splice::ALPHA_POINT[0]))?,
                float(self, Reg::V(splice::ALPHA_POINT[1]))?,
                float(self, Reg::V(splice::ALPHA_POINT[2]))?,
            ];
            Some((p, float(self, Reg::V(splice::ALPHA_TMAX))?))
        } else {
            None
        };
        let lamps_in = if lamp { Some(self.lamps_inputs(inst, region.query)?) } else { None };
        let gate = self.begin_guarded(guard);
        let site = (b, material);
        let probe_ray = || ray.ok_or("the probe tracer's ray");
        let outs = match kind.unwrap_or(region.query) {
            Query::Near => {
                let (p, d) = probe_ray()?;
                self.hosted_near(site, p, d, t_max.ok_or("TMax")?, present[0])?
            }
            Query::Field => {
                let (p, d) = probe_ray()?;
                let (t_max, radius) = (t_max.ok_or("TMax")?, radius.ok_or("the radius")?);
                self.hosted_field(site, p, d, t_max, radius, [present[0], present[1]])?
            }
            Query::Far | Query::FarAgain => {
                let (p, d) = probe_ray()?;
                self.hosted_far(p, d, present[2])?
            }
            Query::ShadowField | Query::ShadowMain => {
                // (views: t356 the program's first, t355 its second)
                let main = region.query == Query::ShadowMain;
                let k = if main { 0 } else { 1 };
                let input = shadow_in.ok_or("the shadow trace's inputs")?;
                self.hosted_shadow(main, &input, program.first_view + k, present[usize::from(k)])?
            }
            Query::GatherFar => {
                let input = gather_in.ok_or("the gather's inputs")?;
                self.gather_far(&input, program.first_view + 2, present[2])?
            }
            Query::AlphaUp => {
                // (views: t356 the program's first, t355 its second)
                let (p, t_max) = up_in.ok_or("the ray up's inputs")?;
                self.alpha_up(site, p, t_max, program.first_view + 1, present[1])?
            }
            Query::LampShadow | Query::Laser => {
                let input = lamps_in.ok_or("the lamp tracers' inputs")?;
                self.hosted_lamps(region.query, &input, program.first_view, present[0])?
            }
            q => {
                // (views: t356 the program's first, t355 its second)
                let input = gather_in.ok_or("the gather's inputs")?;
                let first = i.checked_sub(2).ok_or("the gather's material loads")?;
                let sites = (b, [first, first + 1]);
                let (main, field) = (program.first_view, program.first_view + 1);
                let given = [present[0], present[1]];
                let found = matches!(region.query, Query::AlphaMain | Query::AlphaPair);
                self.hosted_gather(q, sites, &input, [main, field], given, found)?
            }
        };
        let mut values = Vec::with_capacity(region.outs.len());
        for &(reg, out) in region.outs {
            let v = outs
                .iter()
                .find(|o| o.0 == out)
                .map(|o| o.1)
                .ok_or("a hosted region's output")?;
            values.push((reg, v));
        }
        let zero = self.s.m.i32(0);
        let inside: Vec<(V, V)> = values.iter().map(|&(_, v)| (v, zero)).collect();
        let merged = self.end_guarded(gate, &inside);
        for (&(reg, _), v) in values.iter().zip(merged) {
            self.write(inst, Reg::V(reg), v, guard);
        }
        Ok(())
    }

    /// U1: L1 on t356 from `p + 1e-4 d` to TMax, its candidate code
    /// (0xfa4-0x1098) and post-block 1 (0x1210-0x1478).
    fn hosted_near(
        &mut self,
        site: (usize, Option<usize>),
        p: [V; 3],
        d: [V; 3],
        t_max: V,
        present: V,
    ) -> Result<Vec<(Out, V)>, Why> {
        let origin = self.offset_origin(p, d);
        let zero = self.s.m.f32(0);
        let ray = Ray {
            view: 0,
            flags: NEAR_FLAGS,
            mask: NEAR_MASK,
            mask_value: None,
            origin,
            t_min: zero,
            direction: d,
            t_max,
        };
        let (far, id_none) = (self.s.m.f32(FAR), self.s.m.i32(31));
        // trackers: t9, id9
        let (hit, trackers) = self.host_query(&ray, present, &[far, id_none], &mut |l, c, tr| {
            let f = l.material(site, c.hit_group)?;
            let ignored = l.flag(f, SURFACE | MARKED_800);
            let translucent = l.flag(f, TRANSLUCENT);
            let marked = l.flag(f, MARKED_200);
            let cur = l.cur;
            let plain = l.none_of(&[ignored, translucent]);
            let nearer = l.s.m.cmp(cur, pred::OLT, c.t, tr[0]);
            let note = l.s.m.bin(cur, Bin::And, plain, marked);
            let note = l.s.m.bin(cur, Bin::And, note, nearer);
            let id = l.low_bits(c.id, 0x3ff);
            let t9 = l.s.m.select(cur, note, c.t, tr[0]);
            let id9 = l.s.m.select(cur, note, id, tr[1]);
            let commit = l.none_of(&[ignored, translucent, marked]);
            Ok((vec![t9, id9], commit))
        })?;
        let c = self.cur;
        // v15: the 0x200 surface's id if it is not past the hit (t9 <= t).
        let before = self.s.m.cmp(c, pred::OLE, trackers[0], hit.t);
        let id9 = self.s.m.select(c, before, trackers[1], id_none);
        let mut outs = vec![(Out::Id9, id9)];
        outs.extend(self.hit_outs(&hit, None)?);
        Ok(outs)
    }

    /// U2: L2 on t355 from `p + 1e-4 d` to TMax and its candidate code
    /// (0x1e20-0x2034); for its misses the sphere step (0x21e8-0x2240)
    /// and L3 on t356 (candidate code 0x29d0-0x2ac4) from the sphere's
    /// exit; post-block 2 (0x2c5c-0x2eec).
    fn hosted_field(
        &mut self,
        site: (usize, Option<usize>),
        p: [V; 3],
        d: [V; 3],
        t_max: V,
        radius: V,
        present: [V; 2],
    ) -> Result<Vec<(Out, V)>, Why> {
        let q = self.offset_origin(p, d);
        let fzero = self.s.m.f32(0);
        let ray = Ray {
            view: 1,
            flags: NEAR_FLAGS,
            mask: NEAR_MASK,
            mask_value: None,
            origin: q,
            t_min: fzero,
            direction: d,
            t_max,
        };
        let (far, id_none, izero) = (self.s.m.f32(FAR), self.s.m.i32(31), self.s.m.i32(0));
        // trackers: t9, id9, t1, t8, id8, tT, rec
        let start = [far, id_none, far, far, izero, far, izero];
        let (hit2, tr) = self.host_query(&ray, present[1], &start, &mut |l, c, tr| {
            let f = l.material(site, c.hit_group)?;
            let surface = l.flag(f, SURFACE);
            let marked8 = l.flag(f, MARKED_800);
            let translucent = l.flag(f, TRANSLUCENT);
            let marked2 = l.flag(f, MARKED_200);
            let cur = l.cur;
            let only8 = l.only(marked8, &[surface]);
            let only_t = l.only(translucent, &[surface, marked8]);
            let only2 = l.only(marked2, &[surface, marked8, translucent]);
            let commit = l.none_of(&[surface, marked8, translucent, marked2]);
            // f & 0x1000: t1 = min(t1, t)
            let least = l.max_min(false, tr[2], c.t);
            let t1 = l.s.m.select(cur, surface, least, tr[2]);
            // f & 0x800: the nearest, its id + 1
            let (t8, id8) = l.nearest_id(c, only8, tr[3], tr[4], true);
            // f & 0x3c000: the nearest translucent surface and its record
            let nearer = l.s.m.cmp(cur, pred::OLT, c.t, tr[5]);
            let alt = l.s.m.i32(TRANSLUCENT_ALT);
            let alt = l.s.m.bin(cur, Bin::And, f, alt);
            let k14 = l.s.m.i32(14);
            let high = l.s.m.bin(cur, Bin::Shl, alt, k14);
            let rec_or = l.s.m.bin(cur, Bin::Or, tr[6], high);
            let sign = l.s.m.i32(0x8000_0000);
            let kept = l.s.m.bin(cur, Bin::And, tr[6], sign);
            let record = l.s.m.bin(cur, Bin::Or, kept, c.hit_group);
            let k4000 = l.s.m.i32(0x4000);
            let record = l.s.m.bin(cur, Bin::Or, record, k4000);
            let k15 = l.s.m.i32(15);
            let prim = l.s.m.bin(cur, Bin::Shl, c.primitive, k15);
            let prim = l.low_bits(prim, 0x7fff_8000);
            let record = l.s.m.bin(cur, Bin::Or, record, prim);
            let alt_clear = l.s.m.cmp(cur, pred::EQ, alt, izero);
            let fresh = l.s.m.bin(cur, Bin::And, nearer, alt_clear);
            let rec_t = l.s.m.select(cur, fresh, record, rec_or);
            let rec = l.s.m.select(cur, only_t, rec_t, tr[6]);
            let take_t = l.s.m.bin(cur, Bin::And, only_t, nearer);
            let t_t = l.s.m.select(cur, take_t, c.t, tr[5]);
            // f & 0x200: the nearest, its id
            let (t9, id9) = l.nearest_id(c, only2, tr[0], tr[1], false);
            Ok((vec![t9, id9, t1, t8, id8, t_t, rec], commit))
        })?;
        let c = self.cur;
        // After L2 (0x21b4-0x21d8), with L2's t: the translucent record if
        // its surface is before the hit, the 0x200 surface's id.
        let t2 = hit2.t;
        let before_t = self.s.m.cmp(c, pred::OLT, tr[5], t2);
        let translucent = self.s.m.select(c, before_t, tr[6], izero);
        let before9 = self.s.m.cmp(c, pred::OLE, tr[0], t2);
        let id9 = self.s.m.select(c, before9, tr[1], id_none);
        // The sphere step for L2's misses: from q, to the exit of the
        // sphere of the radius (none for a radius <= 0).
        let qq = self.legacy_mul(q[1], q[1]);
        let qd = self.legacy_mul(q[1], d[1]);
        let qq = self.fmad(q[0], q[0], qq);
        let qd = self.fmad(q[0], d[0], qd);
        let qq = self.fmad(q[2], q[2], qq);
        let qd = self.fmad(q[2], d[2], qd);
        let c = self.cur;
        let negative_zero = self.s.m.f32(0x8000_0000);
        let minus_qq = self.s.m.bin(c, Bin::Sub, negative_zero, qq);
        let w = self.fmad(radius, radius, minus_qq);
        let w = self.fmad(qd, qd, w);
        let root = self.unary(24, w);
        let c = self.cur;
        let step = self.s.m.bin(c, Bin::Sub, root, qd);
        let none = self.s.m.cmp(c, pred::OLE, radius, fzero);
        let step = self.s.m.select(c, none, fzero, step);
        let left = self.s.m.bin(c, Bin::Sub, t_max, step);
        let ahead = self.s.m.cmp(c, pred::OLT, fzero, left);
        let yes = self.s.m.bool(true);
        let missed = self.s.m.bin(c, Bin::Xor, hit2.hit, yes);
        let run3 = self.s.m.bin(c, Bin::And, missed, ahead);
        let mut from = [fzero; 3];
        for k in 0..3 {
            from[k] = self.fmad(step, d[k], q[k]);
        }
        let ray3 = Ray {
            view: 0,
            flags: NEAR_FLAGS,
            mask: NEAR_MASK,
            mask_value: None,
            origin: from,
            t_min: fzero,
            direction: d,
            t_max: left,
        };
        let c = self.cur;
        let gate3 = self.s.m.bin(c, Bin::And, present[0], run3);
        // trackers: t1, t8, id8, tT (L3 keeps L2's, from its own origin)
        let (hit3, tr3) = self.host_query(&ray3, gate3, &[tr[2], tr[3], tr[4], tr[5]], &mut |l, c, tr| {
            let f = l.material(site, c.hit_group)?;
            let surface = l.flag(f, SURFACE);
            let marked8 = l.flag(f, MARKED_800);
            let translucent = l.flag(f, TRANSLUCENT);
            let marked2 = l.flag(f, MARKED_200);
            let cur = l.cur;
            let only8 = l.only(marked8, &[surface]);
            let only_t = l.only(translucent, &[surface, marked8]);
            let commit = l.none_of(&[surface, marked8, translucent, marked2]);
            let least = l.max_min(false, tr[0], c.t);
            let t1 = l.s.m.select(cur, surface, least, tr[0]);
            let (t8, id8) = l.nearest_id(c, only8, tr[1], tr[2], true);
            let nearer = l.s.m.cmp(cur, pred::OLT, c.t, tr[3]);
            let take_t = l.s.m.bin(cur, Bin::And, only_t, nearer);
            let t_t = l.s.m.select(cur, take_t, c.t, tr[3]);
            Ok((vec![t1, t8, id8, t_t], commit))
        })?;
        // Post-block 2: the hit of L2, else of L3 where it ran.
        let c = self.cur;
        let hit = self.s.m.bin(c, Bin::Or, hit2.hit, hit3.hit);
        let pick = |l: &mut Self, a: V, b: V| l.s.m.select(l.cur, hit2.hit, a, b);
        let t3 = self.s.m.select(c, run3, hit3.t, t2);
        let t = pick(self, t2, t3);
        let merged = Committed {
            hit,
            t,
            bary: [pick(self, hit2.bary[0], hit3.bary[0]), pick(self, hit2.bary[1], hit3.bary[1])],
            front: pick(self, hit2.front, hit3.front),
            index: pick(self, hit2.index, hit3.index),
            geometry: pick(self, hit2.geometry, hit3.geometry),
            primitive: pick(self, hit2.primitive, hit3.primitive),
            hit_group: pick(self, hit2.hit_group, hit3.hit_group),
        };
        // v38: 0 for L2's hits, the step for its misses.
        let step = pick(self, fzero, step);
        let c = self.cur;
        let surface = self.s.m.cmp(c, pred::OLE, tr3[0], t);
        let i32t = self.s.t.i32;
        let surface = self.s.m.cast(c, Cast::ZExt, surface, i32t);
        let before8 = self.s.m.cmp(c, pred::OLE, tr3[1], t);
        let id8 = self.s.m.select(c, before8, tr3[2], izero);
        let id8 = self.s.m.select(c, hit, id8, izero);
        let from_l3 = self.s.m.bin(c, Bin::Xor, hit2.hit, yes);
        let from_l3 = self.s.m.bin(c, Bin::And, hit, from_l3);
        let from_l3 = self.s.m.cast(c, Cast::ZExt, from_l3, i32t);
        let mut outs = vec![
            (Out::Id9, id9),
            (Out::Translucent, translucent),
            (Out::Id8, id8),
            (Out::Surface, surface),
            (Out::FromL3, from_l3),
        ];
        outs.extend(self.hit_outs(&merged, Some(step))?);
        Ok(outs)
    }

    /// U3, U4: L4 or L5 on t357 from `p` to 10000, the nearest back face
    /// (candidate code 0x3650-0x36c4, 0x4058-0x40cc).
    fn hosted_far(&mut self, p: [V; 3], d: [V; 3], present: V) -> Result<Vec<(Out, V)>, Why> {
        let (zero, far) = (self.s.m.f32(0), self.s.m.f32(FAR));
        let ray = Ray {
            view: 2,
            flags: FAR_FLAGS,
            mask: FAR_MASK,
            mask_value: None,
            origin: p,
            t_min: zero,
            direction: d,
            t_max: far,
        };
        // tracker: tF
        let (hit, tr) = self.host_query(&ray, present, &[far], &mut |l, c, tr| {
            let least = l.max_min(false, tr[0], c.t);
            let cur = l.cur;
            let t_f = l.s.m.select(cur, c.front, least, tr[0]);
            let yes = l.s.m.bool(true);
            let commit = l.s.m.bin(cur, Bin::Xor, c.front, yes);
            Ok((vec![t_f], commit))
        })?;
        let c = self.cur;
        let i32t = self.s.t.i32;
        let status = self.s.m.cast(c, Cast::ZExt, hit.hit, i32t);
        let t = self.as_int(hit.t);
        let t_f = self.as_int(tr[0]);
        let zero = self.s.m.i32(0);
        Ok(vec![(Out::Status, status), (Out::T, t), (Out::FrontT, t_f), (Out::Zero, zero)])
    }

    /// The shadow trace's live-ins for region `query`: the cell's point,
    /// the light, TMax and (S2) the step out of the sphere, as floats.
    fn shadow_inputs(&mut self, inst: &Inst, query: Query) -> Result<ShadowIn, Why> {
        let float = |l: &mut Self, reg: Reg| -> Result<V, Why> {
            let v = inst.read(reg).ok_or("an unread operand")?;
            l.float_of(v)
        };
        let main = query == Query::ShadowMain;
        let lights = if main { SHADOW_MAIN_LIGHT } else { SHADOW_LIGHT };
        let zero = self.s.m.f32(0);
        let (mut point, mut light) = ([zero; 3], [zero; 3]);
        for a in 0..3 {
            point[a] = float(self, Reg::V(SHADOW_POINT[a]))?;
            light[a] = float(self, Reg::S(lights[a]))?;
        }
        let t_max = float(self, if main { Reg::V(SHADOW_MAIN_TMAX) } else { Reg::S(SHADOW_TMAX) })?;
        let step = if main { Some(float(self, Reg::V(SHADOW_STEP))?) } else { None };
        Ok(ShadowIn { point, light, t_max, step })
    }

    /// The shadow trace's S1 (`main` false: on t355 from the cell's point
    /// `p`, TMax `cb3[0x44]`, no culling; 0x37c-0xb38) or S2 (`main`: on
    /// t356 from `p + s d`, the title's `v_fmac_f32 v45, -s4, v8`, TMax
    /// v46, front faces culled; 0xb68-0x1340), toward the light: `d = 0 -
    /// L` (the title's `v_sub_f32 v12, 0, s0`). Every triangle opaque, the
    /// first hit taken. v7: 1 for a hit (the title's triangle node pointer,
    /// tested against 0 after it), 0 for a miss.
    fn hosted_shadow(&mut self, main: bool, input: &ShadowIn, view: u8, present: V) -> Result<Vec<(Out, V)>, Why> {
        let c = self.cur;
        let fzero = self.s.m.f32(0);
        let negative_zero = self.s.m.f32(0x8000_0000);
        let mut d = [fzero; 3];
        let mut origin = input.point;
        for a in 0..3 {
            d[a] = self.s.m.bin(c, Bin::Sub, fzero, input.light[a]);
        }
        if let Some(step) = input.step {
            for a in 0..3 {
                let c = self.cur;
                let minus = self.s.m.bin(c, Bin::Sub, negative_zero, input.light[a]);
                origin[a] = self.fmad(minus, step, input.point[a]);
            }
        }
        let ray = Ray {
            view,
            flags: if main { SHADOW_MAIN_FLAGS } else { SHADOW_FLAGS },
            mask: SHADOW_MASK,
            mask_value: None,
            origin,
            t_min: fzero,
            direction: d,
            t_max: input.t_max,
        };
        // No candidate reaches the body (every triangle is opaque); one
        // that did would be taken, as the title takes every triangle.
        let (hit, _) = self.host_query(&ray, present, &[], &mut |l, _, _| Ok((Vec::new(), l.s.m.bool(true))))?;
        let i32t = self.s.t.i32;
        let hit = self.s.m.cast(self.cur, Cast::ZExt, hit.hit, i32t);
        Ok(vec![(Out::Hit, hit)])
    }

    /// The reflections' sun shadow trace's stand-in at `i` of block `b`
    /// (`splice::reflect_shadow_regions`, `VICTORY_HOST_RT_REFLECT=shadows`):
    /// RS1 on t354 (the program's second view), no culling, instance mask
    /// 0x80; RS2 and RS3 on t355 (its first), back faces culled, mask 0x40.
    /// From the point the reflection ray reached toward the sun, TMin and
    /// TMax the title's (v7, v8); every triangle opaque, the first hit
    /// taken (the irradiance cache shadow trace's template: its notes at
    /// [`SHADOW_FLAGS`]). The hit register: 1 for a hit (the title's
    /// triangle node pointer, tested against 0 after the region), 0 for a
    /// miss.
    /// shortcut: the title takes a triangle at exactly TMin (`t < TMin`
    /// leaves it, 0xc80) and none at exactly TMax; a ray query takes
    /// neither end.
    fn hosted_reflect_shadow(
        &mut self,
        inst: &Inst,
        b: usize,
        i: usize,
        region: &splice::Region,
        program: &splice::Spliced,
    ) -> Result<(), Why> {
        let views = splice::views(self.x.native, program).ok_or("the top levels' views")?;
        let guard = self.guard(b, i)?;
        let float = |l: &mut Self, reg: u8| -> Result<V, Why> {
            let v = inst.read(Reg::V(reg)).ok_or("an unread operand")?;
            l.float_of(v)
        };
        let zero = self.s.m.f32(0);
        let (mut origin, mut direction) = ([zero; 3], [zero; 3]);
        for a in 0..3 {
            origin[a] = float(self, REFLECT_SHADOW_POINT[a])?;
            direction[a] = float(self, REFLECT_SHADOW_DIRECTION[a])?;
        }
        let t_min = float(self, REFLECT_SHADOW_TMIN)?;
        let t_max = float(self, REFLECT_SHADOW_TMAX)?;
        // (views: t355 the program's first, t354 its second)
        let field = region.query == Query::ReflectShadowField;
        let k = usize::from(field);
        let &(slot, dword) = views.get(k).ok_or("the top levels' views")?;
        let view = program.first_view + k as u8;
        let word = self.host_word(RootType::Other(USER_HOST_TLAS + u32::from(view)), slot, dword);
        let izero = self.s.m.i32(0);
        let present = self.s.m.cmp(self.cur, pred::NE, word, izero);
        let gate = self.begin_guarded(guard);
        let (flags, mask) = if field {
            (SHADOW_FLAGS, REFLECT_SHADOW_FIELD_MASK)
        } else {
            (REFLECT_SHADOW_MAIN_FLAGS, REFLECT_SHADOW_MAIN_MASK)
        };
        let ray = Ray { view, flags, mask, mask_value: None, origin, t_min, direction, t_max };
        // No candidate reaches the body (every triangle is opaque); one
        // that did would be taken, as the title takes every triangle.
        let (hit, _) = self.host_query(&ray, present, &[], &mut |l, _, _| Ok((Vec::new(), l.s.m.bool(true))))?;
        let i32t = self.s.t.i32;
        let hit = self.s.m.cast(self.cur, Cast::ZExt, hit.hit, i32t);
        let &[(reg, Out::Hit)] = region.outs else {
            return Err("a hosted region's output");
        };
        let merged = self.end_guarded(gate, &[(hit, izero)]);
        self.write(inst, Reg::V(reg), merged[0], guard);
        Ok(())
    }

    /// The gather's live-ins for region `query` (`splice::GATHER_POINT`
    /// ...): the ray, its TMax and for a pair `|p|^2` and the radius, as
    /// floats.
    fn gather_inputs(&mut self, inst: &Inst, query: Query) -> Result<GatherIn, Why> {
        let float = |l: &mut Self, reg: Reg| -> Result<V, Why> {
            let v = inst.read(reg).ok_or("an unread operand")?;
            l.float_of(v)
        };
        // (`query` may be another gather's region: its registers, the
        // irradiance cache gather's kind)
        let regs = splice::gather_registers(query).ok_or("a gather's registers")?;
        let query = query.as_gather().ok_or("a gather region")?;
        let again = matches!(query, Query::GatherMainOn | Query::GatherPairOn);
        let (points, t_max, reach) = if again {
            (regs.again_point, regs.again_t_max, regs.again_reach)
        } else {
            (regs.point, regs.t_max, regs.reach)
        };
        let zero = self.s.m.f32(0);
        let (mut point, mut direction) = ([zero; 3], [zero; 3]);
        for a in 0..3 {
            point[a] = float(self, Reg::V(points[a]))?;
            direction[a] = float(self, Reg::V(regs.direction[a]))?;
        }
        let t_max = if query == Query::GatherFar { self.s.m.f32(FAR) } else { float(self, Reg::V(t_max))? };
        let reach = if matches!(query, Query::GatherPair | Query::GatherPairOn) {
            Some((float(self, Reg::V(reach))?, float(self, Reg::S(regs.radius))?))
        } else {
            None
        };
        Ok(GatherIn { point, direction, t_max, reach, mask: regs.mask })
    }

    /// The gather's regions but the far field's (`splice::gather_regions`):
    /// G1 (L1 on t355), G2 and G3 (L2, L3 on t356), G58 and G46 (L5, L4 on
    /// t355, then for their misses the sphere step and L8, L6 on t356), each
    /// with its post-block. `views` and `given`: t356's and t355's.
    /// With `found` (the alpha gather's A1 and A2) also [`Out::Found`] and
    /// [`Out::GatherId8Packed`] ([`Lower::alpha_outs`]).
    fn hosted_gather(
        &mut self,
        query: Query,
        sites: (usize, [usize; 2]),
        input: &GatherIn,
        views: [u8; 2],
        given: [V; 2],
        found: bool,
    ) -> Result<Vec<(Out, V)>, Why> {
        let (far, izero, id_none) = (self.s.m.f32(FAR), self.s.m.i32(0), self.s.m.i32(31));
        let (p, d) = (input.point, input.direction);
        let i32t = self.s.t.i32;
        match query {
            Query::GatherMain | Query::GatherMainOn => {
                // L2, L3: tT, t9, id9, tB from 10000, 31 (0xa5c-0xac0, 0x29c8-0x2a30)
                let start = [far, far, id_none, far];
                let (hit, tr) = self.gather_query(sites, views[0], Body::Main, input.mask, p, d, input.t_max, given[0], &start)?;
                let c = self.cur;
                let before9 = self.s.m.cmp(c, pred::OLE, tr[1], hit.t);
                let id9 = self.s.m.select(c, before9, tr[2], id_none);
                let mut outs = vec![(Out::Id9, id9)];
                outs.extend(gather_post(self, &hit, tr[3], None, None));
                if found {
                    self.alpha_outs(&mut outs, hit.hit, tr[3]);
                }
                Ok(outs)
            }
            Query::GatherField => {
                // L1: t1, t8, id8, tT, rec, t9, id9, tB (0x7f8-0x86c)
                let start = [far, far, izero, far, izero, far, id_none, far];
                let (hit, tr) = self.gather_query(sites, views[1], Body::Near, input.mask, p, d, input.t_max, given[1], &start)?;
                Ok(gather_field_post(self, &hit, &tr))
            }
            Query::GatherPair | Query::GatherPairOn => {
                let (q, r) = input.reach.ok_or("a pair's sphere")?;
                let start = [far, far, izero, far, izero, far, id_none, far];
                let (hit1, tr) = self.gather_query(sites, views[1], Body::Near, input.mask, p, d, input.t_max, given[1], &start)?;
                // After L5 (0x5040-0x506c) or L4 (0x4440-0x446c), with its t:
                // the translucent record, the 0x200 surface's id.
                let first = gather_first_outs(self, &hit1, &tr);
                // The sphere step for its misses (0x5074-0x50b0, 0x4474-0x44ac):
                // from p, to the exit of the sphere of the radius (none for a
                // radius <= 0), `|p|^2` the title's.
                let qd = self.legacy_mul(p[1], d[1]);
                let qd = self.fmad(p[0], d[0], qd);
                let qd = self.fmad(p[2], d[2], qd);
                let c = self.cur;
                let negative_zero = self.s.m.f32(0x8000_0000);
                let minus_qq = self.s.m.bin(c, Bin::Sub, negative_zero, q);
                let w = self.fmad(r, r, minus_qq);
                let w = self.fmad(qd, qd, w);
                let root = self.unary(24, w);
                let c = self.cur;
                let fzero = self.s.m.f32(0);
                let step = self.s.m.bin(c, Bin::Sub, root, qd);
                let none = self.s.m.cmp(c, pred::OLE, r, fzero);
                let step = self.s.m.select(c, none, fzero, step);
                let left = self.s.m.bin(c, Bin::Sub, input.t_max, step);
                let ahead = self.s.m.cmp(c, pred::OLT, fzero, left);
                let yes = self.s.m.bool(true);
                let missed = self.s.m.bin(c, Bin::Xor, hit1.hit, yes);
                let run2 = self.s.m.bin(c, Bin::And, missed, ahead);
                let mut from = [fzero; 3];
                for k in 0..3 {
                    from[k] = self.fmad(step, d[k], p[k]);
                }
                let c = self.cur;
                let gate2 = self.s.m.bin(c, Bin::And, given[0], run2);
                // L8, L6: t1, t8, id8, tT, tB carried from the first
                let carried = [tr[0], tr[1], tr[2], tr[3], tr[7]];
                let (hit2, tr2) = self.gather_query(sites, views[0], Body::Second, input.mask, from, d, left, gate2, &carried)?;
                // The merged post-block (0x8ec8-0x9198, 0x5b50-0x5e24): the
                // first query's hit, else the second's where it ran.
                let c = self.cur;
                let hit = self.s.m.bin(c, Bin::Or, hit1.hit, hit2.hit);
                let pick = |l: &mut Self, a: V, b: V| l.s.m.select(l.cur, hit1.hit, a, b);
                let t2 = self.s.m.select(c, run2, hit2.t, hit1.t);
                let t = pick(self, hit1.t, t2);
                let merged = Committed {
                    hit,
                    t,
                    bary: [pick(self, hit1.bary[0], hit2.bary[0]), pick(self, hit1.bary[1], hit2.bary[1])],
                    front: pick(self, hit1.front, hit2.front),
                    index: pick(self, hit1.index, hit2.index),
                    geometry: pick(self, hit1.geometry, hit2.geometry),
                    primitive: pick(self, hit1.primitive, hit2.primitive),
                    hit_group: pick(self, hit1.hit_group, hit2.hit_group),
                };
                // v32, v38: 0 for the first query's hits, the step else.
                let step = pick(self, fzero, step);
                let c = self.cur;
                let surface = self.s.m.cmp(c, pred::OLE, tr2[0], t);
                let surface = self.s.m.cast(c, Cast::ZExt, surface, i32t);
                let from_second = self.s.m.bin(c, Bin::Xor, hit1.hit, yes);
                let from_second = self.s.m.bin(c, Bin::And, hit, from_second);
                let from_second = self.s.m.cast(c, Cast::ZExt, from_second, i32t);
                let mut outs = first;
                outs.push((Out::Surface, surface));
                outs.push((Out::FromL3, from_second));
                outs.extend(gather_post(self, &merged, tr2[4], Some((tr2[1], tr2[2])), Some(step)));
                if found {
                    self.alpha_outs(&mut outs, merged.hit, tr2[4]);
                }
                Ok(outs)
            }
            _ => Err("a gather region"),
        }
    }

    /// The alpha gather's last lines of A1's and A2's post-blocks
    /// (0x1134-0x1170, 0x2c44-0x2ca4): [`Out::Found`], 1 on a hit and on a
    /// miss `10000 > tB` (`hit` the committed hit, `t_b` the back tracker);
    /// where `outs` has [`Out::GatherId8`], [`Out::GatherId8Packed`], its
    /// value `<< 10 & 0x1fc00` (0 where it is 0).
    fn alpha_outs(&mut self, outs: &mut Vec<(Out, V)>, hit: V, t_b: V) {
        let c = self.cur;
        let i32t = self.s.t.i32;
        let far = self.s.m.f32(FAR);
        let has_b = self.s.m.cmp(c, pred::OGT, far, t_b);
        let found = self.s.m.bin(c, Bin::Or, hit, has_b);
        let found = self.s.m.cast(c, Cast::ZExt, found, i32t);
        outs.push((Out::Found, found));
        if let Some(&(_, id8)) = outs.iter().find(|o| o.0 == Out::GatherId8) {
            let (k10, bits) = (self.s.m.i32(10), self.s.m.i32(ALPHA_ID8_BITS));
            let packed = self.s.m.bin(c, Bin::Shl, id8, k10);
            let packed = self.s.m.bin(c, Bin::And, packed, bits);
            outs.push((Out::GatherId8Packed, packed));
        }
    }

    /// The alpha gather's A4 (`splice::alpha_gather_regions`): L4 on t355
    /// from the probe `p` straight up to A1's TMax, back faces culled,
    /// instance mask 0x58; its candidate code (0x40f0-0x41f0, `site` its
    /// one kept load of `t340[m]` dword 0) commits a plain surface (none of
    /// 0x1000, 0x800, 0x3c000) that is not 0x200 and keeps the nearest
    /// 0x200 one's id (t9, id9 from 10000, 31); its post-block (0x434c)
    /// that id if it is not past the hit (`t9 <= t`), else 31. (Its
    /// tracker of the nearest 0x3c000 surface, v24, is read by nothing
    /// after the region.)
    fn alpha_up(
        &mut self,
        site: (usize, Option<usize>),
        p: [V; 3],
        t_max: V,
        view: u8,
        present: V,
    ) -> Result<Vec<(Out, V)>, Why> {
        let (zero, one, far, id_none) = (self.s.m.f32(0), self.s.m.f32(ONE), self.s.m.f32(FAR), self.s.m.i32(31));
        let up = [zero, zero, one];
        let ray = Ray { view, flags: UP_FLAGS, mask: UP_MASK, mask_value: None, origin: p, t_min: zero, direction: up, t_max };
        let (hit, tr) = self.host_query(&ray, present, &[far, id_none], &mut |l, c, tr| {
            let f = l.material(site, c.hit_group)?;
            let surface = l.flag(f, SURFACE);
            let marked8 = l.flag(f, MARKED_800);
            let translucent = l.flag(f, TRANSLUCENT);
            let marked2 = l.flag(f, MARKED_200);
            let plain = l.none_of(&[surface, marked8, translucent]);
            let cur = l.cur;
            let yes = l.s.m.bool(true);
            let not2 = l.s.m.bin(cur, Bin::Xor, marked2, yes);
            let commit = l.s.m.bin(cur, Bin::And, plain, not2);
            let when = l.s.m.bin(cur, Bin::And, plain, marked2);
            let (t9, id9) = l.nearest_id(c, when, tr[0], tr[1], false);
            Ok((vec![t9, id9], commit))
        })?;
        let c = self.cur;
        let before9 = self.s.m.cmp(c, pred::OLE, tr[0], hit.t);
        let id9 = self.s.m.select(c, before9, tr[1], id_none);
        Ok(vec![(Out::Id9, id9)])
    }

    /// One of the gather's queries on view `view` (`sites`: its kept loads
    /// of `t340[m]` dwords 0 and 1), its candidate code `body` (see
    /// [`Body`] for the trackers, `start` their values).
    #[allow(clippy::too_many_arguments)]
    fn gather_query(
        &mut self,
        sites: (usize, [usize; 2]),
        view: u8,
        body: Body,
        mask: u32,
        origin: [V; 3],
        direction: [V; 3],
        t_max: V,
        present: V,
        start: &[V],
    ) -> Result<(Committed, Vec<V>), Why> {
        let t_min = self.s.m.f32(0);
        let ray = Ray { view, flags: GATHER_FLAGS, mask, mask_value: None, origin, t_min, direction, t_max };
        let (b, [s0, s1]) = sites;
        self.host_query(&ray, present, start, &mut |l, c, tr| {
            let f = l.material((b, Some(s0)), c.hit_group)?;
            let f1 = l.material((b, Some(s1)), c.hit_group)?;
            let surface = l.flag(f, SURFACE);
            let marked8 = l.flag(f, MARKED_800);
            let translucent = l.flag(f, TRANSLUCENT);
            let marked1 = l.flag(f, MARKED_100);
            let marked2 = l.flag(f, MARKED_200);
            let second4 = l.flag(f1, SECOND_4);
            let only8 = l.only(marked8, &[surface]);
            let only_t = l.only(translucent, &[surface, marked8]);
            let plain = l.none_of(&[surface, marked8, translucent]);
            let cur = l.cur;
            // The others (0x14bc-0x1574): the back tracker tB, a front face
            // or 0x100 surface committed unless 0x200.
            let frontish = l.s.m.bin(cur, Bin::Or, c.front, marked1);
            let kept_off = l.s.m.bin(cur, Bin::Or, second4, marked2);
            let kept_off = l.s.m.bin(cur, Bin::Or, frontish, kept_off);
            let far = l.s.m.f32(FAR);
            let x = l.s.m.select(cur, kept_off, far, c.t);
            let pos_b = start.len() - 1;
            let least_b = l.max_min(false, tr[pos_b], x);
            let cur = l.cur;
            let t_b = l.s.m.select(cur, plain, least_b, tr[pos_b]);
            let yes = l.s.m.bool(true);
            let not2 = l.s.m.bin(cur, Bin::Xor, marked2, yes);
            let commit = l.s.m.bin(cur, Bin::And, plain, frontish);
            let commit = l.s.m.bin(cur, Bin::And, commit, not2);
            // f & 0x3c000 without 0x20000: the nearest (0x1588-0x15a8)
            let pos_t = if body == Body::Main { 0 } else { 3 };
            let nearer_t = l.s.m.cmp(cur, pred::OLT, c.t, tr[pos_t]);
            let alt = l.s.m.i32(TRANSLUCENT_ALT);
            let alt = l.s.m.bin(cur, Bin::And, f, alt);
            let izero = l.s.m.i32(0);
            let alt_clear = l.s.m.cmp(cur, pred::EQ, alt, izero);
            let take_t = l.s.m.bin(cur, Bin::And, only_t, nearer_t);
            let take_t = l.s.m.bin(cur, Bin::And, take_t, alt_clear);
            let t_t = l.s.m.select(cur, take_t, c.t, tr[pos_t]);
            let mut next = tr.to_vec();
            next[pos_t] = t_t;
            next[pos_b] = t_b;
            if body != Body::Main {
                // f & 0x1000: t1 = min(t1, t) (0x16e0); f & 0x800: the
                // nearest, its id + 1 (0x166c-0x169c)
                let least = l.max_min(false, tr[0], c.t);
                let cur = l.cur;
                next[0] = l.s.m.select(cur, surface, least, tr[0]);
                let (t8, id8) = l.nearest_id(c, only8, tr[1], tr[2], true);
                next[1] = t8;
                next[2] = id8;
            }
            if body == Body::Near {
                // its record `m | prim << 15 | 0x4000` (0x15c0-0x1630)
                let cur = l.cur;
                let k15 = l.s.m.i32(15);
                let prim = l.s.m.bin(cur, Bin::Shl, c.primitive, k15);
                let record = l.s.m.bin(cur, Bin::Or, c.hit_group, prim);
                let bit = l.s.m.i32(RECORD_BIT);
                let record = l.s.m.bin(cur, Bin::Or, record, bit);
                next[4] = l.s.m.select(cur, take_t, record, tr[4]);
            }
            if body != Body::Second {
                // the others' nearest 0x200 surface and its id (0x1524-0x1558)
                let (t9, id9) = if body == Body::Main { (1, 2) } else { (5, 6) };
                let cur = l.cur;
                let when = l.s.m.bin(cur, Bin::And, plain, marked2);
                let (t, id) = l.nearest_id(c, when, tr[t9], tr[id9], false);
                next[t9] = t;
                next[id9] = id;
            }
            Ok((next, commit))
        })
    }

    /// The gather's G7: L7 on t357 from the cell's point to 10000, every
    /// triangle as its flags say, the nearest front face of those not
    /// opaque tracked and their back faces committed (0x7630-0x768c).
    fn gather_far(&mut self, input: &GatherIn, view: u8, present: V) -> Result<Vec<(Out, V)>, Why> {
        let zero = self.s.m.f32(0);
        let far = self.s.m.f32(FAR);
        let ray = Ray {
            view,
            flags: GATHER_FLAGS,
            mask: GATHER_FAR_MASK,
            mask_value: None,
            origin: input.point,
            t_min: zero,
            direction: input.direction,
            t_max: input.t_max,
        };
        // tracker: tF
        let (hit, tr) = self.host_query(&ray, present, &[far], &mut |l, c, tr| {
            let least = l.max_min(false, tr[0], c.t);
            let cur = l.cur;
            let t_f = l.s.m.select(cur, c.front, least, tr[0]);
            let yes = l.s.m.bool(true);
            let commit = l.s.m.bin(cur, Bin::Xor, c.front, yes);
            Ok((vec![t_f], commit))
        })?;
        let c = self.cur;
        let i32t = self.s.t.i32;
        let status = self.s.m.cast(c, Cast::ZExt, hit.hit, i32t);
        let t = self.as_int(hit.t);
        let t_f = self.as_int(tr[0]);
        let zero = self.s.m.i32(0);
        Ok(vec![(Out::Status, status), (Out::T, t), (Out::FrontT, t_f), (Out::Zero, zero)])
    }

    /// The outputs of a hit common to post-blocks 1 and 2 (miss values in
    /// brackets): geometry, instance index, hit group, primitive (-1),
    /// `(1e-4 + step) + t` (-1.0), front face (0), barycentrics (0), hit.
    fn hit_outs(&mut self, h: &Committed, step: Option<V>) -> Result<Vec<(Out, V)>, Why> {
        let c = self.cur;
        let i32t = self.s.t.i32;
        let (none, izero) = (self.s.m.i32(u32::MAX), self.s.m.i32(0));
        let bias = self.s.m.f32(OFFSET);
        let bias = match step {
            Some(s) => self.s.m.bin(c, Bin::Add, bias, s),
            None => bias,
        };
        let biased = self.s.m.bin(c, Bin::Add, bias, h.t);
        let biased = self.as_int(biased);
        let minus_one = self.s.m.i32(MINUS_ONE);
        let front = self.s.m.cast(c, Cast::ZExt, h.front, i32t);
        let hit = self.s.m.cast(c, Cast::ZExt, h.hit, i32t);
        let bx = self.as_int(h.bary[0]);
        let by = self.as_int(h.bary[1]);
        let on_hit = |l: &mut Self, v: V, miss: V| l.s.m.select(c, h.hit, v, miss);
        Ok(vec![
            (Out::Geometry, on_hit(self, h.geometry, none)),
            (Out::InstanceIndex, on_hit(self, h.index, none)),
            (Out::HitGroup, on_hit(self, h.hit_group, none)),
            (Out::Primitive, on_hit(self, h.primitive, none)),
            (Out::BiasedT, on_hit(self, biased, minus_one)),
            (Out::FrontFace, on_hit(self, front, izero)),
            (Out::BaryX, on_hit(self, bx, izero)),
            (Out::BaryY, on_hit(self, by, izero)),
            (Out::Hit, hit),
        ])
    }

    /// `p + 1e-4 d`, as the title's `v_fmac_f32` (0x7fc-0x814, 0x1644).
    fn offset_origin(&mut self, p: [V; 3], d: [V; 3]) -> [V; 3] {
        let k = self.s.m.f32(OFFSET);
        [0, 1, 2].map(|a| self.fmad(k, d[a], p[a]))
    }

    /// Whether `f` has any of the bits `bits` (i1).
    pub(super) fn flag(&mut self, f: V, bits: u32) -> V {
        let c = self.cur;
        let (b, zero) = (self.s.m.i32(bits), self.s.m.i32(0));
        let x = self.s.m.bin(c, Bin::And, f, b);
        self.s.m.cmp(c, pred::NE, x, zero)
    }

    pub(super) fn low_bits(&mut self, x: V, mask: u32) -> V {
        let m = self.s.m.i32(mask);
        self.s.m.bin(self.cur, Bin::And, x, m)
    }

    /// None of `flags` (i1s).
    pub(super) fn none_of(&mut self, flags: &[V]) -> V {
        let c = self.cur;
        let mut any = self.s.m.bool(false);
        for &f in flags {
            any = self.s.m.bin(c, Bin::Or, any, f);
        }
        let yes = self.s.m.bool(true);
        self.s.m.bin(c, Bin::Xor, any, yes)
    }

    /// `flag` and none of `before` (the title's nested tests).
    pub(super) fn only(&mut self, flag: V, before: &[V]) -> V {
        let none = self.none_of(before);
        self.s.m.bin(self.cur, Bin::And, none, flag)
    }

    /// Where `when` and the candidate is nearer than `t`: its distance and
    /// its instance's id (low 10 bits; plus 1 with `plus_one`), else `t`
    /// and `id`.
    pub(super) fn nearest_id(&mut self, c: &Candidate, when: V, t: V, id: V, plus_one: bool) -> (V, V) {
        let cur = self.cur;
        let nearer = self.s.m.cmp(cur, pred::OLT, c.t, t);
        let take = self.s.m.bin(cur, Bin::And, when, nearer);
        let mut own = self.low_bits(c.id, 0x3ff);
        if plus_one {
            let one = self.s.m.i32(1);
            own = self.s.m.bin(cur, Bin::Add, own, one);
        }
        (self.s.m.select(cur, take, c.t, t), self.s.m.select(cur, take, own, id))
    }

    /// `t340[m]`, dword 0: the region's kept material load (`site`: its
    /// block and index) lowered here with `m` for its index register. Its
    /// own result register keeps, after the region, the value it had
    /// before (the code after the region does not read it in the lanes
    /// that run the region: `splice::escaping`).
    pub(super) fn material(&mut self, site: (usize, Option<usize>), m: V) -> Result<V, Why> {
        let (b, Some(i)) = site else {
            return Err("a material load");
        };
        let inst: &'a Inst = &self.x.p.blocks[b].insts[i];
        let Fields::Buffer {
            data: Some(Operand::Vector { reg: dst, .. }),
            addr: Operand::Vector { reg: index, .. },
            ..
        } = inst.fields
        else {
            return Err("a material load");
        };
        let index = inst.read(Reg::V(index)).ok_or("a material load's index")?;
        let result = inst.write(Reg::V(dst)).ok_or("a material load's result")?;
        let before = self.i32_of(index)?;
        let saved = self.vals.insert(index, Val::I32(m));
        let r = self.buffer(inst, b, i);
        match saved {
            Some(v) => self.vals.insert(index, v),
            None => self.vals.remove(&index),
        };
        r?;
        let f = match self.vals.get(&result) {
            Some(&Val::I32(f)) => f,
            _ => return Err("a material load's result"),
        };
        self.vals.insert(result, Val::I32(before));
        Ok(f)
    }

    /// Whether `ray` is traced: the host has its top level (`present`),
    /// its floats are finite, its direction is not zero, TMin <= TMax.
    pub(super) fn traceable(&mut self, ray: &Ray, present: V) -> V {
        let c = self.cur;
        let (magnitude, infinity) = (self.s.m.i32(0x7fff_ffff), self.s.m.i32(0x7f80_0000));
        let mut ok = present;
        let mut length = self.s.m.i32(0);
        for (k, &x) in ray.origin.iter().chain(&ray.direction).enumerate() {
            let bits = self.as_int(x);
            let bits = self.s.m.bin(c, Bin::And, bits, magnitude);
            let finite = self.s.m.cmp(c, pred::IULT, bits, infinity);
            ok = self.s.m.bin(c, Bin::And, ok, finite);
            if k >= 3 {
                length = self.s.m.bin(c, Bin::Or, length, bits);
            }
        }
        let zero = self.s.m.i32(0);
        let moves = self.s.m.cmp(c, pred::NE, length, zero);
        let ok = self.s.m.bin(c, Bin::And, ok, moves);
        let ordered = self.s.m.cmp(c, pred::OLE, ray.t_min, ray.t_max);
        self.s.m.bin(c, Bin::And, ok, ordered)
    }

    /// Diagnostics (`splice::hits_on`): count `what` (0 a committed hit, 1
    /// a ray traced, 2 a ray asked, 3 and 4 a ray traced that met a
    /// candidate facing front, back: `HITS_COUNTS`) of the top level `view`
    /// counted in block `at`, an atomic add of 1 ([`Lower::count_by`]: of
    /// `by`) to dword `32 * (what * HITS_VIEWS + view) + (lane & 31)` of
    /// `u<SLOT_HITS>`, `view` counted as [`COUNT_AS`] says while it says
    /// so. Its result is not used.
    pub(super) fn count_hit(&mut self, at: usize, view: u8, what: u8) {
        let one = self.s.m.i32(1);
        self.count_by(at, view, what, one);
    }

    /// [`Lower::count_hit`] adding `by` (an i32).
    pub(super) fn count_by(&mut self, at: usize, view: u8, what: u8, by: V) {
        let i32t = self.s.t.i32;
        self.s.flags |= flags::WAVE_OPS;
        let lane = self.s.op(at, "waveGetLaneIndex", Attr::ReadOnly, i32t, 111, &[]);
        let k31 = self.s.m.i32(31);
        let spread = self.s.m.bin(at, Bin::And, lane, k31);
        let view = COUNT_AS.get().iter().flatten().find(|c| c.0 == view).map_or(view, |c| c.1);
        let first = self.s.m.i32(32 * (u32::from(what) * u32::from(HITS_VIEWS) + u32::from(view)));
        let dword = self.s.m.bin(at, Bin::Add, spread, first);
        let k2 = self.s.m.i32(2);
        let byte = self.s.m.bin(at, Bin::Shl, dword, k2);
        let h = self.s.root_uav_handle(SLOT_HITS);
        let (iu, add) = (self.s.m.undef(i32t), self.s.m.i32(0));
        self.s.op(at, "atomicBinOp.i32", Attr::NoUnwind, i32t, 78, &[h, add, byte, iu, iu, by]);
    }

    /// One query (see the module notes): `body` is the candidate code,
    /// given the candidate and the trackers' values; it gives their new
    /// values and whether to commit (i1), and may leave `self.cur` at
    /// another block. Returns the committed hit and the trackers after the
    /// walk (their start where nothing was traced). Leaves `self.cur` at
    /// the join after it.
    #[allow(clippy::type_complexity)]
    pub(super) fn host_query(
        &mut self,
        ray: &Ray,
        present: V,
        trackers: &[V],
        body: &mut dyn FnMut(&mut Self, &Candidate, &[V]) -> Result<(Vec<V>, V), Why>,
    ) -> Result<(Committed, Vec<V>), Why> {
        let (i32t, f32t, i1t) = (self.s.t.i32, self.s.t.f32, self.s.t.i1);
        // Diagnostics: two trackers of our own after the body's, 1 once a
        // candidate faced front (back), counted when the walk is done.
        let faces = splice::hits_on();
        let n = trackers.len();
        let izero = self.s.m.i32(0);
        let mut own = trackers.to_vec();
        if faces {
            own.extend([izero, izero]);
        }
        let trackers = &own[..];
        let traced_ok = self.traceable(ray, present);
        let start = self.cur;
        let [traced, head, walk, candidate, latch, abort, back, done, hit_b, miss_b, skip, join] =
            std::array::from_fn(|_| self.s.m.new_block());
        if splice::hits_on() {
            self.count_hit(start, ray.view, 2);
        }
        self.s.m.terminate(start, Term::CondBr(traced_ok, traced, skip));

        // The walk begun.
        let tlas = self.s.root_rtas_handle(SLOT_TLAS + ray.view);
        let q = self.s.ray_query(traced, ray.flags);
        let flags = self.s.m.i32(ray.flags);
        let mask = match ray.mask_value {
            Some(m) => m,
            None => self.s.m.i32(ray.mask),
        };
        self.s.trace_ray_inline(traced, q, tlas, flags, mask, ray.origin, ray.t_min, ray.direction, ray.t_max);
        if splice::hits_on() {
            self.count_hit(traced, ray.view, 1);
        }
        self.s.m.terminate(traced, Term::Br(head));

        // Each step.
        let tracked: Vec<V> = trackers.iter().map(|&t| {
            let ty = self.s.m.type_of(t);
            self.s.m.phi(head, ty)
        }).collect();
        let count = self.s.m.phi(head, i32t);
        let more = self.s.ray_query_proceed(head, q);
        self.s.m.terminate(head, Term::CondBr(more, walk, done));
        let kind = self.s.ray_query_state(walk, q, State::CandidateType);
        let triangle = self.s.m.i32(CANDIDATE_NON_OPAQUE_TRIANGLE);
        let triangle = self.s.m.cmp(walk, pred::EQ, kind, triangle);
        self.s.m.terminate(walk, Term::CondBr(triangle, candidate, latch));

        // A triangle that is not opaque: the title's candidate code.
        let read = |l: &mut Self, s: State| l.s.ray_query_state(candidate, q, s);
        let t = read(self, State::CandidateRayT);
        let front = read(self, State::CandidateFrontFace);
        let id = read(self, State::CandidateInstanceId);
        let contribution = read(self, State::CandidateContribution);
        let geometry = read(self, State::CandidateGeometryIndex);
        let primitive = read(self, State::CandidatePrimitiveIndex);
        let hit_group = self.s.m.bin(candidate, Bin::Add, contribution, geometry);
        let cand = Candidate { t, front, id, hit_group, primitive, contribution, geometry, query: q };
        let mut seen = Vec::new();
        if faces {
            let yes = self.s.m.bool(true);
            let back = self.s.m.bin(candidate, Bin::Xor, front, yes);
            for (k, face) in [front, back].into_iter().enumerate() {
                let face = self.s.m.cast(candidate, Cast::ZExt, face, i32t);
                seen.push(self.s.m.bin(candidate, Bin::Or, tracked[n + k], face));
            }
        }
        self.cur = candidate;
        let (mut next, commit) = body(self, &cand, &tracked[..n])?;
        if next.len() != n {
            return Err("a hosted query's trackers");
        }
        next.extend(seen);
        let decided = self.cur;
        let commit_b = self.s.m.new_block();
        self.s.m.terminate(decided, Term::CondBr(commit, commit_b, latch));
        self.s.ray_query_commit_triangle(commit_b, q);
        self.s.m.terminate(commit_b, Term::Br(latch));

        // The next step, or the abort past the last candidate taken.
        let stepped: Vec<V> = (0..trackers.len())
            .map(|k| {
                let ty = self.s.m.type_of(trackers[k]);
                let phi = self.s.m.phi(latch, ty);
                self.s.m.set_phi(phi, vec![(tracked[k], walk), (next[k], decided), (next[k], commit_b)]);
                phi
            })
            .collect();
        let one = self.s.m.i32(1);
        let counted = self.s.m.bin(latch, Bin::Add, count, one);
        let most = self.s.m.i32(MOST_CANDIDATES);
        let capped = self.s.m.cmp(latch, pred::IUGE, counted, most);
        self.s.m.terminate(latch, Term::CondBr(capped, abort, back));
        self.s.ray_query_abort(abort, q);
        self.s.m.terminate(abort, Term::Br(back));
        self.s.m.terminate(back, Term::Br(head));
        for k in 0..trackers.len() {
            self.s.m.set_phi(tracked[k], vec![(trackers[k], traced), (stepped[k], back)]);
        }
        let zero = self.s.m.i32(0);
        self.s.m.set_phi(count, vec![(zero, traced), (counted, back)]);

        if faces {
            self.count_by(done, ray.view, 3, tracked[n]);
            self.count_by(done, ray.view, 4, tracked[n + 1]);
        }

        // The committed hit.
        let status = self.s.ray_query_state(done, q, State::CommittedStatus);
        let triangle_hit = self.s.m.i32(COMMITTED_TRIANGLE_HIT);
        let was_hit = self.s.m.cmp(done, pred::EQ, status, triangle_hit);
        self.s.m.terminate(done, Term::CondBr(was_hit, hit_b, miss_b));
        let read = |l: &mut Self, s: State| l.s.ray_query_state(hit_b, q, s);
        let ht = read(self, State::CommittedRayT);
        let hfront = read(self, State::CommittedFrontFace);
        let hindex = read(self, State::CommittedInstanceIndex);
        let hgeometry = read(self, State::CommittedGeometryIndex);
        let hprimitive = read(self, State::CommittedPrimitiveIndex);
        let hcontribution = read(self, State::CommittedContribution);
        let hbary = self.s.ray_query_barycentrics(hit_b, q);
        let hgroup = self.s.m.bin(hit_b, Bin::Add, hcontribution, hgeometry);
        if splice::hits_on() {
            self.count_hit(hit_b, ray.view, 0);
        }
        self.s.m.terminate(hit_b, Term::Br(join));
        self.s.m.terminate(miss_b, Term::Br(join));
        self.s.m.terminate(skip, Term::Br(join));

        // The join: the hit's values, a miss's from the other two ways.
        let (yes, no, fzero) = (self.s.m.bool(true), self.s.m.bool(false), self.s.m.f32(0));
        let join_phi = |l: &mut Self, ty: Ty, on_hit: V, miss: V| {
            let phi = l.s.m.phi(join, ty);
            l.s.m.set_phi(phi, vec![(on_hit, hit_b), (miss, miss_b), (miss, skip)]);
            phi
        };
        let hit = join_phi(self, i1t, yes, no);
        let t = join_phi(self, f32t, ht, ray.t_max);
        let bary = [join_phi(self, f32t, hbary[0], fzero), join_phi(self, f32t, hbary[1], fzero)];
        let front = join_phi(self, i1t, hfront, no);
        let index = join_phi(self, i32t, hindex, zero);
        let geometry = join_phi(self, i32t, hgeometry, zero);
        let primitive = join_phi(self, i32t, hprimitive, zero);
        let hit_group = join_phi(self, i32t, hgroup, zero);
        let after: Vec<V> = (0..n)
            .map(|k| {
                let ty = self.s.m.type_of(trackers[k]);
                let phi = self.s.m.phi(join, ty);
                self.s.m.set_phi(phi, vec![(tracked[k], hit_b), (tracked[k], miss_b), (trackers[k], skip)]);
                phi
            })
            .collect();
        self.cur = join;
        Ok((Committed { hit, t, bary, front, index, geometry, primitive, hit_group }, after))
    }
}
