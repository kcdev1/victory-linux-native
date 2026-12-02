//! The stand-ins of the distant sun shadow tracers' walks
//! (`crate::splice::sun`, `VICTORY_HOST_RT_SUN`): one DXR 1.1 ray query a
//! lane in place of the wave's walk.
//!
//! ```text
//! if (the host has the top level && the ray is one to trace) {
//!     RayQuery<CULL_BACK_FACING | ACCEPT_FIRST_HIT_AND_END_SEARCH> q;
//!     q.TraceRayInline(tlas, flags, 0xA0, o, TMin, d, TMax);
//!     while (q.Proceed())
//!         if (q.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE) {
//!             m = (contribution & 0x3fff) + geometry;
//!             f1 = t340[m] dword 1;                 // kept load
//!             if (f1 & 32) taken = the alpha test;  // kept instructions
//!             else taken = (t340[m] dword 0 & 7) == 3;
//!             if (taken) q.CommitNonOpaqueTriangleHit();
//!             if (++n == MOST_CANDIDATES) q.Abort();
//!         }
//!     the committed hit or a miss
//! } else a miss
//! ```
//!
//! The alpha test and the test of the hit's surface after walks A and C
//! are the title's own instructions, kept by the splice and run here by
//! the lowering as it runs any instruction ([`Lower::inst`]), in the block
//! the query is at, with the values `splice::sun::From` names given in
//! place of the registers the console filled through node pointers: so
//! their float operations, their order and their loads are the title's by
//! construction. The texture of the alpha test is the view heap's at an
//! index each lane computes ([`Lower::sun_keeps`] makes its handle one of
//! a per-lane index and its texture feedback mark each lane's).
//!
//! The ray is read as the region is entered ([`Lower::sun_entry`]): the
//! kept instructions before the stand-in write some of its registers (A's
//! TMin, v22, is also its test's scratch). What each kept instruction
//! wrote is given, once the stand-in is done, its register's value on
//! entry: the lanes that did not run the region read that one after it,
//! as on the console, and those that did read none of them
//! (`splice::escaping`); the stand-in's outputs likewise keep their value
//! on entry in the lanes it does not run in.
//!
//! shortcut: as in `hosted.rs`, a ray with a NaN or infinite component or
//! TMin past TMax is not traced, and a query is aborted after
//! `hosted::MOST_CANDIDATES` candidates.

use super::hosted::MOST_CANDIDATES;
use super::{Bin, Cast, Inst, Lower, Reg, Stop, Tag, Term, V, Val, Why, pred, unsupported};
use crate::emit::bitcode::Attr;
use crate::emit::ray_query::{
    CANDIDATE_NON_OPAQUE_TRIANGLE, COMMITTED_TRIANGLE_HIT, RAY_FLAG_ACCEPT_FIRST_HIT, RAY_FLAG_CULL_BACK_FACING, State,
};
use crate::emit::shader::{HITS_VIEWS, SLOT_HITS, SLOT_TLAS, USER_HOST_TLAS, flags};
use crate::ir::Value;
use crate::native::RootType;
use crate::splice::sun::{self, From, Slice, Walk};
use crate::splice::{self, Out, Region};

thread_local! {
    /// While a stand-in runs its kept instructions: they are lowered.
    static RUNNING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Every triangle not opaque is a candidate; back faces culled as the
/// instance's flags say (the cull sign times 1); the first hit committed
/// ends the walk.
const FLAGS: u32 = RAY_FLAG_CULL_BACK_FACING | RAY_FLAG_ACCEPT_FIRST_HIT;
/// `t340[m]` dword 1: the surface is alpha tested.
const ALPHA_TESTED: u32 = 32;
/// `t340[m]` dword 0, low 3 bits: the kind that casts this shadow.
const CASTER: u32 = 3;

/// What a candidate (or the committed hit) gives the kept instructions.
#[derive(Clone, Copy)]
struct Given {
    t: V,
    m: V,
    id: V,
    group: V,
}

impl<'a> Lower<'a> {
    /// The sun walk whose stand-in follows instruction `i` of block `b`
    /// and runs it, if any.
    fn sun_walk_of(&self, b: usize, i: usize) -> Option<&'static Walk> {
        let insts = &self.x.p.blocks[b].insts;
        let offset = insts[i].machine.offset;
        // (cheap for every other program and instruction: no scan of the
        // block unless the switch is on and a walk keeps that offset)
        if !sun::kept_anywhere(offset) {
            return None;
        }
        let id = insts.iter().skip(i + 1).find_map(|n| n.machine.hosted_region())?;
        let region = splice::region(id)?;
        let walk = sun::walk(region.query)?;
        (region.contains(offset) && walk.runs(offset)).then_some(walk)
    }

    /// Whether a sun walk's stand-in runs the instruction at `i` of block
    /// `b` (a load so kept reads each lane's own entry).
    pub(super) fn sun_keeps(&self, b: usize, i: usize) -> bool {
        self.sun_walk_of(b, i).is_some()
    }

    /// Whether the instruction at `i` of block `b` is left to a sun walk's
    /// stand-in now (not while the stand-in itself runs it).
    pub(super) fn kept_by_sun(&self, b: usize, i: usize) -> bool {
        !RUNNING.get() && self.sun_keeps(b, i)
    }

    /// The stand-in at `i` of block `b`, if it is a sun walk's.
    pub(super) fn hosted_sun(&mut self, inst: &'a Inst, b: usize, i: usize) -> Option<Result<(), Stop>> {
        let id = inst.machine.hosted_region()?;
        let region = splice::region(id)?;
        let walk = sun::walk(region.query)?;
        let was = RUNNING.replace(true);
        let r = self.sun_stand_in(inst, b, i, &region, walk);
        RUNNING.set(was);
        self.sun_settle(b, i, walk, &|o| walk.runs(o));
        Some(r)
    }

    /// The value register `reg` held where the region of `walk` (its
    /// stand-in at `end` of block `b`) was entered: what the first of its
    /// kept instructions that reads or writes it read there (a VGPR write
    /// reads the lanes it leaves alone), else what the stand-in reads;
    /// `None` where the first one writes it without reading it.
    fn sun_entry(&self, b: usize, end: usize, walk: &Walk, reg: Reg) -> Option<Value> {
        let insts = &self.x.p.blocks[b].insts;
        let kept = insts[..end].iter().filter(|n| walk.runs(n.machine.offset));
        for n in kept {
            if let Some(v) = n.read(reg) {
                return Some(v);
            }
            if n.write(reg).is_some() {
                return None;
            }
        }
        insts[end].read(reg)
    }

    /// The values the kept instructions `of` (block `b`, before `end`)
    /// wrote, replaced by ones that hold everywhere (see the module
    /// notes): its register's value where the region was entered
    /// ([`Self::sun_entry`]), else 0. The lanes that did not run the
    /// region read that one after it, as on the console; those that did
    /// read none of these (`splice::escaping`; a scalar write read after
    /// the region refuses the splice).
    fn sun_settle(&mut self, b: usize, end: usize, walk: &Walk, of: &dyn Fn(usize) -> bool) {
        let insts = &self.x.p.blocks[b].insts;
        let (zero, no) = (self.s.m.i32(0), self.s.m.bool(false));
        for inst in insts[..end].iter().filter(|n| of(n.machine.offset)) {
            for &(reg, value) in &inst.writes {
                let entry = self.sun_entry(b, end, walk, reg).and_then(|e| self.vals.get(&e).copied());
                let settled = match (entry, self.vals.get(&value)) {
                    (Some(e @ (Val::I32(_) | Val::Bit(_))), _) => e,
                    (_, Some(Val::Bit(_))) => Val::Bit(no),
                    _ => Val::I32(zero),
                };
                self.vals.insert(value, settled);
                self.floats.remove(&value);
            }
        }
    }

    fn sun_stand_in(
        &mut self,
        inst: &'a Inst,
        b: usize,
        i: usize,
        region: &Region,
        walk: &'static Walk,
    ) -> Result<(), Stop> {
        let offset = inst.machine.offset;
        let fail = |why: Why| unsupported(offset, why);
        let program = splice::program_of(region.query as u8).ok_or(fail("a stand-in for no program"))?;
        let views = splice::views(self.x.native, program).ok_or(fail("the top levels' views"))?;
        let (slot, dword) = *views.get(usize::from(walk.top)).ok_or(fail("a sun walk's top level"))?;
        let view = program.first_view + walk.top;
        let guard = self.guard(b, i).map_err(fail)?;
        // (the ray as the region is entered: kept instructions before the
        // stand-in write some of its registers)
        let float = |l: &mut Self, reg: u8| -> Result<V, Stop> {
            let v = l.sun_entry(b, i, walk, Reg::V(reg)).ok_or(fail("an unread operand"))?;
            l.float_of(v).map_err(fail)
        };
        let origin = [float(self, walk.origin[0])?, float(self, walk.origin[1])?, float(self, walk.origin[2])?];
        let direction =
            [float(self, walk.direction[0])?, float(self, walk.direction[1])?, float(self, walk.direction[2])?];
        let t_min = float(self, walk.t_min)?;
        let t_max = match walk.t_max {
            Some(reg) => float(self, reg)?,
            // v_sub_f32 TMax, 4096.0, TMin (0x8c8, 0x2cd8)
            None => {
                let reach = self.s.m.f32(sun::REACH);
                self.s.m.bin(self.cur, Bin::Sub, reach, t_min)
            }
        };
        let kind = USER_HOST_TLAS + u32::from(view);
        let word = self.host_word(RootType::Other(kind), slot, dword);
        let zero = self.s.m.i32(0);
        let present = self.s.m.cmp(self.cur, pred::NE, word, zero);
        let gate = self.begin_guarded(guard);
        let (hit, t, group) = self.sun_query(b, i, walk, view, present, origin, direction, t_min, t_max)?;
        // (what the loop's kept instructions wrote does not reach the join)
        self.sun_settle(b, i, walk, &|o| walk.flags.contains(&o) || walk.alpha.holds(o));
        let (i32t, izero) = (self.s.t.i32, self.s.m.i32(0));
        let mut outs: Vec<(Out, V)> = Vec::new();
        if let Some(post) = &walk.post {
            // The hit's surface: `t340[m']` dword 2 against the frame's
            // stamp, and the length of its packed vector against the bound.
            let given = Given { t: izero, m: izero, id: izero, group };
            self.sun_slice(b, i, &post.slice, &given)?;
            let stamp = self.sun_wrote(b, i, post.stamp.0, Reg::S(post.stamp.1)).map_err(fail)?;
            let seen = self.sun_wrote(b, i, post.seen.0, Reg::V(post.seen.1)).map_err(fail)?;
            let moving = self.sun_wrote(b, i, post.moving.0, Reg::V(post.moving.1)).map_err(fail)?;
            let c = self.cur;
            let stamped = self.s.m.cmp(c, pred::EQ, stamp, seen);
            let minus_one = self.s.m.i32(u32::MAX);
            let long = self.s.m.cmp(c, pred::EQ, moving, minus_one);
            let moves = self.s.m.bin(c, Bin::And, stamped, long);
            let moves = self.s.m.bin(c, Bin::And, moves, hit);
            let moves = self.s.m.cast(c, Cast::ZExt, moves, i32t);
            outs.push((Out::SunMoving, moves));
            outs.push((Out::SunHit, self.s.m.select(c, hit, minus_one, izero)));
        } else {
            let c = self.cur;
            outs.push((Out::Hit, self.s.m.cast(c, Cast::ZExt, hit, i32t)));
            outs.push((Out::SunT, self.as_int(t)));
        }
        let mut values = Vec::with_capacity(region.outs.len());
        for &(reg, out) in region.outs {
            let v = outs.iter().find(|o| o.0 == out).map(|o| o.1).ok_or(fail("a hosted region's output"))?;
            values.push((reg, v));
        }
        let inside: Vec<(V, V)> = values.iter().map(|&(_, v)| (v, izero)).collect();
        let merged = self.end_guarded(gate, &inside);
        // The lanes that do not run the region keep the register's value
        // from its entry (not what a kept instruction wrote).
        for (&(reg, _), v) in values.iter().zip(merged) {
            let Some(new) = inst.write(Reg::V(reg)) else { continue };
            let x = match guard {
                Some(g) => {
                    let old = self.sun_entry(b, i, walk, Reg::V(reg)).ok_or(fail("an output's value on entry"))?;
                    let old = self.i32_of(old).map_err(fail)?;
                    let x = self.s.m.select(self.cur, g, v, old);
                    self.s.m.tag(x, Tag::Guard);
                    x
                }
                None => v,
            };
            self.vals.insert(new, Val::I32(x));
            self.floats.remove(&new);
        }
        Ok(())
    }

    /// The index in block `b` (before `end`) of the instruction at `offset`.
    fn sun_at(&self, b: usize, end: usize, offset: usize) -> Result<usize, Why> {
        self.x.p.blocks[b].insts[..end]
            .iter()
            .position(|n| n.machine.offset == offset)
            .ok_or("an instruction a sun walk keeps")
    }

    /// What the kept instruction at `offset` wrote to `reg`, as it stands.
    fn sun_wrote(&mut self, b: usize, end: usize, offset: usize, reg: Reg) -> Result<V, Why> {
        let k = self.sun_at(b, end, offset)?;
        let value = self.x.p.blocks[b].insts[k].write(reg).ok_or("a register a kept instruction writes")?;
        self.i32_of(value)
    }

    /// Runs the kept instructions of `slice` (block `b`, before `end`) in
    /// order, in the current block on, each patched register reading its
    /// given value from its instruction on.
    fn sun_slice(&mut self, b: usize, end: usize, slice: &Slice, given: &Given) -> Result<(), Stop> {
        self.sun_run(b, end, &|o| slice.holds(o), slice.patches, given)
    }

    /// [`Self::sun_slice`] of the kept instructions `holds`.
    fn sun_run(
        &mut self,
        b: usize,
        end: usize,
        holds: &dyn Fn(usize) -> bool,
        patches: &[(usize, Reg, From)],
        given: &Given,
    ) -> Result<(), Stop> {
        let mut saved: Vec<(Value, Option<Val>, Option<V>)> = Vec::new();
        let mut result = Ok(());
        for j in 0..end {
            let kept: &'a Inst = &self.x.p.blocks[b].insts[j];
            let offset = kept.machine.offset;
            if !holds(offset) {
                continue;
            }
            let fail = |why: Why| unsupported(offset, why);
            for &(_, reg, from) in patches.iter().filter(|p| p.0 == offset) {
                let x = match from {
                    From::T => Ok(given.t),
                    From::M => Ok(given.m),
                    From::Id => Ok(given.id),
                    From::Group => Ok(given.group),
                    From::Of(o, r) => self.sun_wrote(b, end, o, r),
                };
                let key = kept.read(reg).ok_or("a register a kept instruction is given");
                match (x, key) {
                    (Ok(x), Ok(key)) => {
                        saved.push((key, self.vals.insert(key, Val::I32(x)), self.floats.remove(&key)));
                    }
                    (Err(why), _) | (_, Err(why)) => result = Err(fail(why)),
                }
            }
            if result.is_ok() {
                result = self.inst(b, j);
            }
            if result.is_err() {
                break;
            }
        }
        for (key, val, float) in saved.into_iter().rev() {
            match val {
                Some(v) => self.vals.insert(key, v),
                None => self.vals.remove(&key),
            };
            match float {
                Some(f) => self.floats.insert(key, f),
                None => self.floats.remove(&key),
            };
        }
        result
    }

    /// Diagnostics (`splice::hits_on`): adds `by` to the count `what` of
    /// the top level `view` in block `at` (as `hosted.rs`' `count_by`: 0 a
    /// committed hit, 1 a ray traced, 2 a ray asked, 3 and 4 a ray traced
    /// that met a candidate facing front, back).
    fn sun_count(&mut self, at: usize, view: u8, what: u8, by: V) {
        let i32t = self.s.t.i32;
        self.s.flags |= flags::WAVE_OPS;
        let lane = self.s.op(at, "waveGetLaneIndex", Attr::ReadOnly, i32t, 111, &[]);
        let k31 = self.s.m.i32(31);
        let spread = self.s.m.bin(at, Bin::And, lane, k31);
        let first = self.s.m.i32(32 * (u32::from(what) * u32::from(HITS_VIEWS) + u32::from(view)));
        let dword = self.s.m.bin(at, Bin::Add, spread, first);
        let k2 = self.s.m.i32(2);
        let byte = self.s.m.bin(at, Bin::Shl, dword, k2);
        let h = self.s.root_uav_handle(SLOT_HITS);
        let (iu, add) = (self.s.m.undef(i32t), self.s.m.i32(0));
        self.s.op(at, "atomicBinOp.i32", Attr::NoUnwind, i32t, 78, &[h, add, byte, iu, iu, by]);
    }

    /// One lane's query of `walk` on view `view` (see the module notes):
    /// whether it committed a hit (i1), the hit's distance (a miss: TMax)
    /// and its instance's contribution plus its geometry's index (a miss:
    /// 0). Leaves `self.cur` at the join after it.
    #[allow(clippy::too_many_arguments)]
    fn sun_query(
        &mut self,
        b: usize,
        end: usize,
        walk: &'static Walk,
        view: u8,
        present: V,
        origin: [V; 3],
        direction: [V; 3],
        t_min: V,
        t_max: V,
    ) -> Result<(V, V, V), Stop> {
        let offset = self.x.p.blocks[b].insts[end].machine.offset;
        let fail = |why: Why| unsupported(offset, why);
        let (i32t, f32t, i1t) = (self.s.t.i32, self.s.t.f32, self.s.t.i1);
        let counted = splice::hits_on();
        // Whether the ray is one to trace: finite, moving, TMin <= TMax.
        let c = self.cur;
        let (magnitude, infinity) = (self.s.m.i32(0x7fff_ffff), self.s.m.i32(0x7f80_0000));
        let (mut ok, mut length) = (present, self.s.m.i32(0));
        for (k, &x) in origin.iter().chain(&direction).enumerate() {
            let bits = self.as_int(x);
            let bits = self.s.m.bin(c, Bin::And, bits, magnitude);
            let finite = self.s.m.cmp(c, pred::IULT, bits, infinity);
            ok = self.s.m.bin(c, Bin::And, ok, finite);
            if k >= 3 {
                length = self.s.m.bin(c, Bin::Or, length, bits);
            }
        }
        let izero = self.s.m.i32(0);
        let moves = self.s.m.cmp(c, pred::NE, length, izero);
        let ok = self.s.m.bin(c, Bin::And, ok, moves);
        let ordered = self.s.m.cmp(c, pred::OLE, t_min, t_max);
        let ok = self.s.m.bin(c, Bin::And, ok, ordered);
        let start = self.cur;
        let [traced, head, step, candidate, latch, abort, back, done, hit_b, miss_b, skip, join] =
            std::array::from_fn(|_| self.s.m.new_block());
        let one = self.s.m.i32(1);
        if counted {
            self.sun_count(start, view, 2, one);
        }
        self.s.m.terminate(start, Term::CondBr(ok, traced, skip));

        // The walk begun.
        let tlas = self.s.root_rtas_handle(SLOT_TLAS + view);
        let q = self.s.ray_query(traced, FLAGS);
        let (ray_flags, mask) = (self.s.m.i32(FLAGS), self.s.m.i32(sun::MASK));
        self.s.trace_ray_inline(traced, q, tlas, ray_flags, mask, origin, t_min, direction, t_max);
        if counted {
            self.sun_count(traced, view, 1, one);
        }
        self.s.m.terminate(traced, Term::Br(head));

        // Each step: the candidates so far, and (diagnostics) whether one
        // faced front, back.
        let count = self.s.m.phi(head, i32t);
        let faces = [self.s.m.phi(head, i32t), self.s.m.phi(head, i32t)];
        let more = self.s.ray_query_proceed(head, q);
        self.s.m.terminate(head, Term::CondBr(more, step, done));
        let kind = self.s.ray_query_state(step, q, State::CandidateType);
        let triangle = self.s.m.i32(CANDIDATE_NON_OPAQUE_TRIANGLE);
        let triangle = self.s.m.cmp(step, pred::EQ, kind, triangle);
        self.s.m.terminate(step, Term::CondBr(triangle, candidate, latch));

        // A triangle that is not opaque: the title's candidate code.
        let read = |l: &mut Self, s: State| l.s.ray_query_state(candidate, q, s);
        let t = read(self, State::CandidateRayT);
        let front = read(self, State::CandidateFrontFace);
        let id = read(self, State::CandidateInstanceId);
        let contribution = read(self, State::CandidateContribution);
        let geometry = read(self, State::CandidateGeometryIndex);
        // v_and_b32 m, 0x3fff, contribution; v_add_nc_u32 m, geometry, m (0x135c, 0x13cc)
        let low = self.s.m.i32(0x3fff);
        let m = self.s.m.bin(candidate, Bin::And, contribution, low);
        let m = self.s.m.bin(candidate, Bin::Add, geometry, m);
        let yes = self.s.m.bool(true);
        let back_face = self.s.m.bin(candidate, Bin::Xor, front, yes);
        let seen: Vec<V> = [front, back_face]
            .into_iter()
            .zip(faces)
            .map(|(face, was)| {
                let face = self.s.m.cast(candidate, Cast::ZExt, face, i32t);
                self.s.m.bin(candidate, Bin::Or, was, face)
            })
            .collect();
        self.cur = candidate;
        let t_bits = self.as_int(t);
        let given = Given { t: t_bits, m, id, group: izero };
        // `t340[m]` dword 1 and dword 0: the two kept loads at `m`.
        let mut flags_read = [izero; 2];
        for (k, &load) in walk.flags.iter().enumerate() {
            let at = self.sun_at(b, end, load).map_err(fail)?;
            let kept: &'a Inst = &self.x.p.blocks[b].insts[at];
            let crate::gfx10::Fields::Buffer {
                data: Some(crate::gfx10::Operand::Vector { reg: dst, .. }),
                addr: crate::gfx10::Operand::Vector { reg: index, .. },
                ..
            } = kept.fields
            else {
                return Err(fail("a material load"));
            };
            self.sun_run(b, end, &|o| o == load, &[(load, Reg::V(index), From::M)], &given)?;
            flags_read[k] = self.sun_wrote(b, end, load, Reg::V(dst)).map_err(fail)?;
        }
        let c = self.cur;
        let bit = self.s.m.i32(ALPHA_TESTED);
        let tested = self.s.m.bin(c, Bin::And, flags_read[0], bit);
        let tested = self.s.m.cmp(c, pred::NE, tested, izero);
        let (seven, caster) = (self.s.m.i32(7), self.s.m.i32(CASTER));
        let kind0 = self.s.m.bin(c, Bin::And, flags_read[1], seven);
        let plain = self.s.m.cmp(c, pred::EQ, kind0, caster);
        let [alpha_b, decided] = std::array::from_fn(|_| self.s.m.new_block());
        let before = self.cur;
        self.s.m.terminate(before, Term::CondBr(tested, alpha_b, decided));
        // The alpha test: the kept instructions, with this candidate's values.
        self.cur = alpha_b;
        self.sun_slice(b, end, &walk.alpha, &given)?;
        let passed = self.sun_wrote(b, end, walk.taken.0, Reg::V(walk.taken.1)).map_err(fail)?;
        let minus_one = self.s.m.i32(u32::MAX);
        let passed = self.s.m.cmp(self.cur, pred::EQ, passed, minus_one);
        let after = self.cur;
        self.s.m.terminate(after, Term::Br(decided));
        let commit = self.s.m.phi(decided, i1t);
        self.s.m.set_phi(commit, vec![(plain, before), (passed, after)]);
        let commit_b = self.s.m.new_block();
        self.s.m.terminate(decided, Term::CondBr(commit, commit_b, latch));
        self.s.ray_query_commit_triangle(commit_b, q);
        self.s.m.terminate(commit_b, Term::Br(latch));

        // The next step, or the abort past the last candidate taken.
        let stepped: Vec<V> = (0..2)
            .map(|k| {
                let phi = self.s.m.phi(latch, i32t);
                self.s.m.set_phi(phi, vec![(faces[k], step), (seen[k], decided), (seen[k], commit_b)]);
                phi
            })
            .collect();
        let next = self.s.m.bin(latch, Bin::Add, count, one);
        let most = self.s.m.i32(MOST_CANDIDATES);
        let capped = self.s.m.cmp(latch, pred::IUGE, next, most);
        self.s.m.terminate(latch, Term::CondBr(capped, abort, back));
        self.s.ray_query_abort(abort, q);
        self.s.m.terminate(abort, Term::Br(back));
        self.s.m.terminate(back, Term::Br(head));
        self.s.m.set_phi(count, vec![(izero, traced), (next, back)]);
        for k in 0..2 {
            self.s.m.set_phi(faces[k], vec![(izero, traced), (stepped[k], back)]);
        }
        if counted {
            self.sun_count(done, view, 3, faces[0]);
            self.sun_count(done, view, 4, faces[1]);
        }

        // The committed hit.
        let status = self.s.ray_query_state(done, q, State::CommittedStatus);
        let triangle_hit = self.s.m.i32(COMMITTED_TRIANGLE_HIT);
        let was_hit = self.s.m.cmp(done, pred::EQ, status, triangle_hit);
        self.s.m.terminate(done, Term::CondBr(was_hit, hit_b, miss_b));
        let ht = self.s.ray_query_state(hit_b, q, State::CommittedRayT);
        let hcontribution = self.s.ray_query_state(hit_b, q, State::CommittedContribution);
        let hgeometry = self.s.ray_query_state(hit_b, q, State::CommittedGeometryIndex);
        let hgroup = self.s.m.bin(hit_b, Bin::Add, hgeometry, hcontribution);
        if counted {
            self.sun_count(hit_b, view, 0, one);
        }
        self.s.m.terminate(hit_b, Term::Br(join));
        self.s.m.terminate(miss_b, Term::Br(join));
        self.s.m.terminate(skip, Term::Br(join));
        let no = self.s.m.bool(false);
        let hit = self.s.m.phi(join, i1t);
        self.s.m.set_phi(hit, vec![(yes, hit_b), (no, miss_b), (no, skip)]);
        let t = self.s.m.phi(join, f32t);
        self.s.m.set_phi(t, vec![(ht, hit_b), (t_max, miss_b), (t_max, skip)]);
        let group = self.s.m.phi(join, i32t);
        self.s.m.set_phi(group, vec![(hgroup, hit_b), (izero, miss_b), (izero, skip)]);
        self.cur = join;
        Ok((hit, t, group))
    }
}
