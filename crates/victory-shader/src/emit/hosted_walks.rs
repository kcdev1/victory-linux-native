//! The stand-ins of the sun family's far walks (`crate::splice::walks`,
//! `VICTORY_HOST_RT_WALKS`): one DXR 1.1 ray query a lane in place of the
//! wave's walk.
//!
//! ```text
//! if (the host has the top level && the ray is one to trace) {
//!     RayQuery<CULL_NON_OPAQUE | ACCEPT_FIRST_HIT_AND_END_SEARCH> q;
//!     q.TraceRayInline(tlas, flags, mask, o, 0, d, TMax);
//!     while (q.Proceed()) {}   // (no triangle is a candidate)
//!     hit = q.CommittedStatus() == COMMITTED_TRIANGLE_HIT;
//! } else hit = false
//! ```
//!
//! The console's far walk takes a triangle only where its geometry's flag
//! and its instance's force bits make it opaque, passes by every other
//! without a test, culls none, and ends at the first it takes: so a host
//! query that culls the triangles that are not opaque and ends at its
//! first hit takes a triangle exactly where the console's would (which one,
//! where several are met, is the driver's: only hit or miss is read).
//!
//! shortcut: as in `hosted.rs`, a ray with a NaN or infinite component is
//! not traced.

use super::{Bin, Cast, Inst, Lower, Reg, Stop, Tag, Term, V, Why, pred, unsupported};
use crate::emit::bitcode::Attr;
use crate::emit::ray_query::{COMMITTED_TRIANGLE_HIT, RAY_FLAG_ACCEPT_FIRST_HIT, State};
use crate::emit::shader::{HITS_VIEWS, SLOT_HITS, SLOT_TLAS, USER_HOST_TLAS, flags};
use crate::native::RootType;
use crate::splice::walks::{self, Far};
use crate::splice::{self, Out, Region};

/// `RAY_FLAG_CULL_NON_OPAQUE`.
const RAY_FLAG_CULL_NON_OPAQUE: u32 = 0x80;
/// Only opaque triangles, none culled by facing, the first hit ends the
/// walk.
const FLAGS: u32 = RAY_FLAG_CULL_NON_OPAQUE | RAY_FLAG_ACCEPT_FIRST_HIT;

impl<'a> Lower<'a> {
    /// The stand-in at `i` of block `b`, if it is a far walk's.
    pub(super) fn hosted_far_walk(&mut self, inst: &'a Inst, b: usize, i: usize) -> Option<Result<(), Stop>> {
        let id = inst.machine.hosted_region()?;
        let region = splice::region(id)?;
        let far = walks::far(region.query)?;
        Some(self.far_stand_in(inst, b, i, &region, far))
    }

    fn far_stand_in(&mut self, inst: &'a Inst, b: usize, i: usize, region: &Region, far: &Far) -> Result<(), Stop> {
        let offset = inst.machine.offset;
        let fail = |why: Why| unsupported(offset, why);
        let program = splice::program_of(region.query as u8).ok_or(fail("a stand-in for no program"))?;
        let views = splice::views(self.x.native, program).ok_or(fail("the top levels' views"))?;
        let (slot, dword) = *views.get(usize::from(far.top)).ok_or(fail("a far walk's top level"))?;
        let view = program.first_view + far.top;
        let guard = self.guard(b, i).map_err(fail)?;
        let float = |l: &mut Self, reg: Reg| -> Result<V, Stop> {
            let v = inst.read(reg).ok_or(fail("an unread operand"))?;
            l.float_of(v).map_err(fail)
        };
        let mut origin = [self.s.m.i32(0); 3];
        let mut direction = [self.s.m.i32(0); 3];
        for k in 0..3 {
            origin[k] = float(self, Reg::V(far.origin[k]))?;
            direction[k] = float(self, far.direction[k])?;
        }
        let kind = USER_HOST_TLAS + u32::from(view);
        let word = self.host_word(RootType::Other(kind), slot, dword);
        let zero = self.s.m.i32(0);
        let present = self.s.m.cmp(self.cur, pred::NE, word, zero);
        let gate = self.begin_guarded(guard);
        let hit = self.far_query(far, view, present, origin, direction);
        let c = self.cur;
        let (i32t, izero) = (self.s.t.i32, self.s.m.i32(0));
        let mut values = Vec::with_capacity(region.outs.len());
        for &(reg, out) in region.outs {
            let v = match out {
                Out::Hit => self.s.m.cast(c, Cast::ZExt, hit, i32t),
                Out::Zero => izero,
                _ => return Err(fail("a far walk's output")),
            };
            values.push((reg, v));
        }
        let inside: Vec<(V, V)> = values.iter().map(|&(_, v)| (v, izero)).collect();
        let merged = self.end_guarded(gate, &inside);
        // The lanes that do not run the region keep the register's value
        // from its entry.
        for (&(reg, _), v) in values.iter().zip(merged) {
            let Some(new) = inst.write(Reg::V(reg)) else { continue };
            let x = match guard {
                Some(g) => {
                    let old = inst.read(Reg::V(reg)).map(|o| self.i32_of(o));
                    let old = match old {
                        Some(Ok(o)) => o,
                        // (the validator refuses reads of undef)
                        _ => izero,
                    };
                    let x = self.s.m.select(self.cur, g, v, old);
                    self.s.m.tag(x, Tag::Guard);
                    x
                }
                None => v,
            };
            self.vals.insert(new, super::Val::I32(x));
            self.floats.remove(&new);
        }
        Ok(())
    }

    /// Diagnostics (`splice::hits_on`): adds `by` to the count `what` of
    /// view `view` in block `at`, as the sun walks' counts (0 a committed
    /// hit, 1 a ray traced, 2 a ray asked).
    fn far_count(&mut self, at: usize, view: u8, what: u8, by: V) {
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

    /// One lane's query of `far` on view `view`: whether it committed a hit
    /// (i1). Leaves `self.cur` at the join after it.
    fn far_query(&mut self, far: &Far, view: u8, present: V, origin: [V; 3], direction: [V; 3]) -> V {
        let i1t = self.s.t.i1;
        let counted = splice::hits_on();
        // Whether the ray is one to trace: finite and moving.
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
        let start = self.cur;
        let [traced, head, step, done, hit_b, miss_b, skip, join] = std::array::from_fn(|_| self.s.m.new_block());
        let one = self.s.m.i32(1);
        if counted {
            self.far_count(start, view, 2, one);
        }
        self.s.m.terminate(start, Term::CondBr(ok, traced, skip));

        // The walk: no triangle is a candidate (those not opaque are
        // culled), so each step only goes on.
        let tlas = self.s.root_rtas_handle(SLOT_TLAS + view);
        let q = self.s.ray_query(traced, FLAGS);
        let (ray_flags, mask) = (self.s.m.i32(FLAGS), self.s.m.i32(far.mask));
        let (t_min, t_max) = (self.s.m.f32(0), self.s.m.f32(far.t_max));
        self.s.trace_ray_inline(traced, q, tlas, ray_flags, mask, origin, t_min, direction, t_max);
        if counted {
            self.far_count(traced, view, 1, one);
        }
        self.s.m.terminate(traced, Term::Br(head));
        let more = self.s.ray_query_proceed(head, q);
        self.s.m.terminate(head, Term::CondBr(more, step, done));
        self.s.m.terminate(step, Term::Br(head));

        let status = self.s.ray_query_state(done, q, State::CommittedStatus);
        let triangle_hit = self.s.m.i32(COMMITTED_TRIANGLE_HIT);
        let was_hit = self.s.m.cmp(done, pred::EQ, status, triangle_hit);
        self.s.m.terminate(done, Term::CondBr(was_hit, hit_b, miss_b));
        if counted {
            self.far_count(hit_b, view, 0, one);
        }
        self.s.m.terminate(hit_b, Term::Br(join));
        self.s.m.terminate(miss_b, Term::Br(join));
        self.s.m.terminate(skip, Term::Br(join));
        let (yes, no) = (self.s.m.bool(true), self.s.m.bool(false));
        let hit = self.s.m.phi(join, i1t);
        self.s.m.set_phi(hit, vec![(yes, hit_b), (no, miss_b), (no, skip)]);
        self.cur = join;
        hit
    }
}
