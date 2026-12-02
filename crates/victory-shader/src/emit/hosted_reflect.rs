//! The reflection tracer's in-loop alpha test run per candidate
//! (`crate::splice::reflect`, `VICTORY_HOST_RT_REFLECT=rays-lane`): the
//! title's own instructions, kept by the splice, run by the lowering for
//! one lane at a time with the values a host candidate gives.
//!
//! [`Lower::reflect_alpha`] runs the kept instructions of an
//! [`Alpha`] in order, as the lowering runs any (`Lower::inst`): each vector
//! instruction under the lane condition the structurisation found for it
//! (predication: the branches are left out), each descriptor load at the
//! lane's own index (`Lower::reflect_keeps` makes its handle a per-lane
//! one). Two kinds of value are given ([`From::on_entry`]): the ray's and
//! the candidate's, which the registers hold as the test is entered (the
//! budget carried from the candidate before, the candidate's distance,
//! barycentrics and contribution), and those of left-out code, each to the
//! one instruction that read it, in the lanes that run it (the others keep
//! the register as it was); a first-lane read's SGPR holds the lane's own
//! value from its descriptor load to the end of the run (the lowering
//! reads the load's operands again where the descriptor is used).
//!
//! A load, sample or descriptor load whose lane condition is not always
//! met runs inside a branch on it (its results joined with the old values
//! after): with no branch left, a lane would otherwise read through an
//! index the console's lane never reached (a scalar descriptor load takes
//! the condition of the kept vector instruction before it; no kept
//! instruction between them writes EXEC but to put back a copy of it made
//! after that one).


// The stand-ins of the regions of `splice::reflect::RAYS_PROGRAM` (the
// notes of `splice::reflect`): [`Lower::rays_stand_in`] reads the ray and
// the trackers as the region is entered, runs the queries
// (`hosted::host_query`) with the candidate code ([`Lower::rays_loop1`],
// [`Lower::rays_loop2`]: the material through the kept load, the classes,
// the trackers, the alpha test through [`Lower::reflect_alpha`] in a branch
// of its own) and writes the post-blocks' values from the committed hit;
// what the kept instructions wrote is given back its value on entry
// ([`Lower::rays_settle`]).

use super::hosted::{COUNT_AS, Committed, Ray};
use super::hosted_normal::Hit;
use super::{Bin, Cast, Inst, Lower, Reg, Stop, Term, V, Val, Why, pred, unsupported};
use crate::emit::ray_query::RAY_FLAG_CULL_BACK_FACING;
use crate::emit::shader::{REFLECT_SECOND_MAIN, USER_HOST_TLAS};
use crate::gfx10::Fields;
use crate::ir::{EXEC, Value};
use crate::native::RootType;
use crate::splice::reflect::{self, Alpha, From, Plan, Rays};
use crate::splice::{self, Out, Query};

thread_local! {
    /// While a stand-in runs its kept instructions: they are lowered.
    static RUNNING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// What a candidate gives an alpha test ([`From`]): each an i32.
#[derive(Clone, Copy)]
pub(super) struct Candidate {
    pub budget: V,
    pub id: V,
    pub geometry: V,
    pub primitive: V,
    pub contribution: V,
    pub t: V,
    pub bary: [V; 2],
    /// The ray's origin (f32 bits).
    pub origin: [V; 3],
    /// Template B: the material's index `m`.
    pub index: V,
}

/// What an alpha test leaves: -1 accepted or 0 (i32), and the budget.
pub(super) struct Left {
    pub taken: V,
    pub budget: V,
}

impl<'a> Lower<'a> {
    /// The alpha test whose stand-in follows instruction `i` of block `b`
    /// and runs it, if any.
    fn reflect_alpha_at(&self, b: usize, i: usize) -> Option<&'static Alpha> {
        let insts = &self.x.p.blocks[b].insts;
        let offset = insts[i].machine.offset;
        if !reflect::kept_anywhere(offset) {
            return None;
        }
        let id = insts.iter().skip(i + 1).find_map(|n| n.machine.hosted_region())?;
        let a = reflect::alpha_of(id)?;
        (a.from..=a.to).contains(&offset).then_some(a)
    }

    /// Whether an alpha test's stand-in runs the instruction at `i` of
    /// block `b` (a descriptor load so kept reads each lane's own entry).
    pub(super) fn reflect_keeps(&self, b: usize, i: usize) -> bool {
        self.reflect_alpha_at(b, i).is_some() || self.rays_keeps(b, i)
    }

    /// Whether a region's stand-in of `splice::reflect::RAYS_PROGRAM` after
    /// instruction `i` of block `b` runs it (its material load, its far
    /// constants).
    fn rays_keeps(&self, b: usize, i: usize) -> bool {
        let insts = &self.x.p.blocks[b].insts;
        let offset = insts[i].machine.offset;
        if !reflect::kept_anywhere(offset) {
            return false;
        }
        let Some(id) = insts.iter().skip(i + 1).find_map(|n| n.machine.hosted_region()) else { return false };
        reflect::rays_of(id).is_some_and(|r| r.keeps(offset))
    }

    /// Whether the instruction at `i` of block `b` is left to an alpha
    /// test's stand-in now (not while the stand-in runs it).
    pub(super) fn kept_by_reflect(&self, b: usize, i: usize) -> bool {
        !RUNNING.get() && self.reflect_keeps(b, i)
    }

    /// The stand-in at `i` of block `b`, if it is the reflection tracer's.
    pub(super) fn hosted_reflect(&mut self, inst: &'a Inst, b: usize, i: usize) -> Option<Result<(), Stop>> {
        let id = inst.machine.hosted_region()?;
        #[cfg(test)]
        if reflect::PROBES.iter().any(|p| p.0 == id) {
            let was = RUNNING.replace(true);
            let r = self.reflect_probe(inst, b, i);
            RUNNING.set(was);
            return Some(r);
        }
        if let Some(d) = reflect::rays_of(id) {
            let was = RUNNING.replace(true);
            let r = self.rays_stand_in(inst, b, i, d);
            RUNNING.set(was);
            return Some(r);
        }
        None
    }

    /// The plan of `a` in this program.
    fn reflect_plan(&self, a: &Alpha, offset: usize) -> Result<Plan, Stop> {
        let list = crate::gfx10::decode(&self.x.native.patched_code()).map_err(Stop::Fail)?;
        reflect::plan(&list, a).map_err(|e| match e {
            crate::ShaderError::Unsupported { offset, what } => unsupported(offset, what),
            other => {
                let _ = offset;
                Stop::Fail(other)
            }
        })
    }

    /// The index in block `b` (before `end`) of the instruction at `offset`.
    fn reflect_at(&self, b: usize, end: usize, offset: usize) -> Result<usize, Why> {
        self.x.p.blocks[b].insts[..end]
            .iter()
            .position(|n| n.machine.offset == offset)
            .ok_or("an instruction an alpha test keeps")
    }

    /// What the kept instruction at `offset` wrote to `reg`, as it stands.
    fn reflect_wrote(&mut self, b: usize, end: usize, offset: usize, reg: Reg) -> Result<V, Why> {
        let k = self.reflect_at(b, end, offset)?;
        let value = self.x.p.blocks[b].insts[k].write(reg).ok_or("a register a kept instruction writes")?;
        self.i32_of(value)
    }

    /// Whether `value` is written by an instruction of block `b` before
    /// `end` that `plan` keeps.
    fn reflect_made(&self, b: usize, end: usize, plan: &Plan, value: Value) -> bool {
        self.x.p.blocks[b].insts[..end]
            .iter()
            .filter(|n| plan.kept.contains(&n.machine.offset))
            .any(|n| n.writes.iter().any(|w| w.1 == value))
    }

    /// Runs the alpha test `a` (its kept instructions in block `b`, before
    /// `end`, by `plan`) for the candidate `c`, from the current block on
    /// (see the module notes).
    pub(super) fn reflect_alpha(&mut self, b: usize, end: usize, a: &Alpha, plan: &Plan, c: &Candidate) -> Result<Left, Stop> {
        let at = self.x.p.blocks[b].insts[end].machine.offset;
        let fail = |why: Why| unsupported(at, why);
        let given = |from: From| -> Option<V> {
            Some(match from {
                From::Budget => c.budget,
                From::Id => c.id,
                From::Geometry => c.geometry,
                From::Primitive => c.primitive,
                From::Contribution => c.contribution,
                From::T => c.t,
                From::BaryX => c.bary[0],
                From::BaryY => c.bary[1],
                From::OriginX => c.origin[0],
                From::OriginY => c.origin[1],
                From::OriginZ => c.origin[2],
                From::Index => c.index,
                From::MinusOne | From::Of(..) => return None,
            })
        };
        // A block of its own: what the lowering keeps by block (the lane
        // conditions made of the compares, the handles) is this run's.
        let fresh = self.s.m.new_block();
        self.s.m.terminate(self.cur, super::Term::Br(fresh));
        self.cur = fresh;
        // The values the registers hold as the test is entered.
        let mut saved: Vec<(Value, Option<Val>, Option<V>)> = Vec::new();
        let mut result = Ok(());
        for &(o, reg, from) in plan.patches.iter().filter(|p| p.2.on_entry()) {
            let k = self.reflect_at(b, end, o).map_err(fail)?;
            let key = self.x.p.blocks[b].insts[k].read(reg).ok_or(fail("a register a kept instruction is given"))?;
            if self.reflect_made(b, end, plan, key) {
                return Err(unsupported(o, "an alpha test given on entry a value it makes"));
            }
            let x = match from {
                From::MinusOne => self.s.m.i32(u32::MAX),
                f => given(f).ok_or(fail("a value on entry"))?,
            };
            saved.push((key, self.vals.insert(key, Val::I32(x)), self.floats.remove(&key)));
        }
        for j in 0..end {
            let kept: &'a Inst = &self.x.p.blocks[b].insts[j];
            let offset = kept.machine.offset;
            if !plan.kept.contains(&offset) {
                continue;
            }
            // The values of left-out code, for this instruction alone.
            let mut local: Vec<(Value, Option<Val>, Option<V>)> = Vec::new();
            for &(_, reg, from) in plan.patches.iter().filter(|p| p.0 == offset && !p.2.on_entry()) {
                let r = (|| -> Result<(), Why> {
                    let key = kept.read(reg).ok_or("a register a kept instruction is given")?;
                    let x = match from {
                        From::Of(o, r) => self.reflect_wrote(b, end, o, r)?,
                        f => given(f).ok_or("a value of left-out code")?,
                    };
                    let x = match (reg, self.guard(b, j)?) {
                        (Reg::V(_), Some(g)) => {
                            let old = self.i32_of(key)?;
                            self.s.m.select(self.cur, g, x, old)
                        }
                        _ => x,
                    };
                    let entry = (key, self.vals.insert(key, Val::I32(x)), self.floats.remove(&key));
                    // (a descriptor load's lane value is read again where its
                    // descriptor is used: until the run ends)
                    match from {
                        From::Of(..) => saved.push(entry),
                        _ => local.push(entry),
                    }
                    Ok(())
                })();
                if let Err(why) = r {
                    result = Err(unsupported(offset, why));
                }
            }
            if result.is_ok() {
                result = self.reflect_inst(b, j, plan);
            }
            restore(self, local);
            if result.is_err() {
                break;
            }
        }
        restore(self, saved);
        result?;
        let taken = self.reflect_wrote(b, end, a.taken.0, Reg::V(a.taken.1)).map_err(fail)?;
        let budget = self.reflect_wrote(b, end, a.budget.0, Reg::V(a.budget.1)).map_err(fail)?;
        Ok(Left { taken, budget })
    }

    /// The kept instruction `j` of block `b`: a load, sample or descriptor
    /// load under a lane condition inside a branch on it.
    fn reflect_inst(&mut self, b: usize, j: usize, plan: &Plan) -> Result<(), Stop> {
        let inst: &'a Inst = &self.x.p.blocks[b].insts[j];
        let offset = inst.machine.offset;
        let fail = |why: Why| unsupported(offset, why);
        let guard = match inst.fields {
            Fields::Buffer { .. } | Fields::Image { .. } => self.guard(b, j).map_err(fail)?,
            Fields::Smem { .. } => self.reflect_scalar_guard(b, j, plan).map_err(fail)?,
            _ => None,
        };
        let Some(g) = guard else {
            return self.inst(b, j);
        };
        // The old values, in the block before the branch.
        let mut olds: Vec<(Value, V)> = Vec::new();
        for &(reg, value) in &inst.writes {
            if matches!(reg, Reg::S(s) if s == EXEC || s == EXEC + 1) {
                continue;
            }
            let old = match inst.read(reg).map(|o| self.i32_of(o)) {
                Some(Ok(o)) => o,
                _ => self.s.m.i32(0),
            };
            olds.push((value, old));
        }
        let gate = self.begin_guarded(Some(g));
        self.inst(b, j)?;
        let mut pairs: Vec<(V, V)> = Vec::new();
        let mut joined: Vec<Value> = Vec::new();
        for &(value, old) in &olds {
            if let Some(Val::I32(x)) = self.vals.get(&value) {
                pairs.push((*x, old));
                joined.push(value);
            } else if let Some(Val::Bit(_)) = self.vals.get(&value) {
                return Err(fail("a lane mask a load writes"));
            }
        }
        let merged = self.end_guarded(gate, &pairs);
        for (value, x) in joined.into_iter().zip(merged) {
            self.vals.insert(value, Val::I32(x));
            self.floats.remove(&value);
        }
        Ok(())
    }

    /// The lane condition of the scalar instruction `j` of block `b`: that
    /// of the kept vector instruction before it, with no kept instruction
    /// writing EXEC between them.
    fn reflect_scalar_guard(&mut self, b: usize, j: usize, plan: &Plan) -> Result<Option<V>, Why> {
        let insts = &self.x.p.blocks[b].insts;
        for k in (0..j).rev() {
            let n = &insts[k];
            if !plan.kept.contains(&n.machine.offset) {
                continue;
            }
            if n.writes.iter().any(|w| matches!(w.0, Reg::S(s) if s == EXEC)) && !Self::reflect_same_exec(insts, k, plan) {
                return Err("a descriptor load after an EXEC write with no vector instruction between");
            }
            if matches!(n.fields, Fields::Valu(_) | Fields::Buffer { .. } | Fields::Image { .. }) {
                return self.guard(b, k);
            }
        }
        Err("a descriptor load before any vector instruction of its alpha test")
    }

    /// Whether the kept instruction `k` (of `insts`) writes EXEC as it was:
    /// `s_mov_b32 exec_lo, sX` of a kept copy `s_mov_b32 sX, exec_lo` with
    /// no kept instruction writing EXEC or `sX` between them (a waterfall
    /// loop's restore, its loop left out).
    fn reflect_same_exec(insts: &[Inst], k: usize, plan: &Plan) -> bool {
        let n = &insts[k];
        let exec = |r: Reg| matches!(r, Reg::S(s) if s == EXEC);
        let [(from, _)] = n.reads[..] else { return false };
        if n.name() != "s_mov_b32" || exec(from) || !n.writes.iter().all(|w| exec(w.0)) {
            return false;
        }
        for m in insts[..k].iter().rev().filter(|m| plan.kept.contains(&m.machine.offset)) {
            if m.writes.iter().any(|w| w.0 == from) {
                return m.name() == "s_mov_b32" && m.reads.len() == 1 && exec(m.reads[0].0);
            }
            if m.writes.iter().any(|w| exec(w.0)) {
                return false;
            }
        }
        false
    }

    /// Tests only: a stand-in of [`reflect::PROBES`] in place of an alpha
    /// test: the kept test run twice on numbers the test gives
    /// through `dx.op.probe` (the second with the budget the first left),
    /// then `dx.op.sink` of what each left (`emit/reflect_alpha_tests.rs`).
    /// The VGPRs the test reads as it is entered are given as
    /// `probe(0x100 + n)` for `vN`; the candidates' values as `probe(k)`,
    /// `k` the candidate (1, 2) times 16 plus the field: 1 the id, 2 the
    /// geometry, 3 the primitive, 4 the contribution, 5 t, 6 and 7 the
    /// barycentrics, 8 the material's index (template B); the first's
    /// budget `probe(0x10)`. A template B test's mask of the lanes whose
    /// test is off is given empty (the lane conditions it is made of set
    /// so), as a stand-in runs the test only where it is on.
    #[cfg(test)]
    fn reflect_probe(&mut self, inst: &'a Inst, b: usize, i: usize) -> Result<(), Stop> {
        let id = inst.machine.hosted_region().expect("a stand-in");
        let a = reflect::alpha_of(id).expect("the probe's test");
        let plan = self.reflect_plan(a, inst.machine.offset)?;
        let (i32t, void) = (self.s.t.i32, self.s.t.void);
        let one = self.s.m.func_ty(i32t, vec![i32t]);
        self.s.m.ptr(one);
        let probe = self.s.m.function("dx.op.probe", one, None, false);
        let sink_ty = self.s.m.func_ty(void, vec![i32t, i32t, i32t, i32t]);
        self.s.m.ptr(sink_ty);
        let sink = self.s.m.function("dx.op.sink", sink_ty, None, false);
        PROBE_START.set(Some(self.cur));
        let input = |l: &mut Self, k: u32| {
            let k = l.s.m.i32(k);
            l.s.m.call(l.cur, probe, vec![k])
        };
        // The VGPRs read on entry that nothing gives.
        let mut saved: Vec<(Value, Option<Val>, Option<V>)> = Vec::new();
        let entry: Vec<(usize, Reg, Value)> = plan
            .kept
            .iter()
            .filter_map(|&o| self.x.p.blocks[b].insts[..i].iter().find(|n| n.machine.offset == o))
            .flat_map(|n| n.reads.iter().map(move |r| (n.machine.offset, r.0, r.1)))
            .collect();
        for (o, reg, value) in entry {
            let Reg::V(n) = reg else { continue };
            let given = plan.patches.iter().any(|p| p.0 == o && p.1 == reg);
            if given || self.reflect_made(b, i, &plan, value) || saved.iter().any(|s| s.0 == value) {
                continue;
            }
            let x = input(self, 0x100 + u32::from(n));
            saved.push((value, self.vals.insert(value, Val::I32(x)), self.floats.remove(&value)));
        }
        // (the origin: the VGPRs its patches name, as read on entry)
        let origin_regs: Vec<u32> = [From::OriginX, From::OriginY, From::OriginZ]
            .iter()
            .map(|f| match plan.patches.iter().find(|p| p.2 == *f).map(|p| p.1) {
                Some(Reg::V(n)) => u32::from(n),
                _ => 0,
            })
            .collect();
        let candidate = |l: &mut Self, k: u32, budget: V| {
            let origin = [0, 1, 2].map(|a| input(l, 0x100 + origin_regs[a]));
            let geometry = input(l, 16 * k + 2);
            Candidate {
                budget,
                id: input(l, 16 * k + 1),
                geometry,
                primitive: input(l, 16 * k + 3),
                contribution: input(l, 16 * k + 4),
                t: input(l, 16 * k + 5),
                bary: [input(l, 16 * k + 6), input(l, 16 * k + 7)],
                origin,
                index: input(l, 16 * k + 8),
            }
        };
        // The lane runs the stand-in: the lane conditions made before it
        // are some that let a lane reach its block (in the program they are
        // wherever it runs; here they would be values off the probe's way),
        // one way through what holds there.
        let lane_bits = self.lane_bits.clone();
        let mask_phis = self.mask_phis.clone();
        let mut at = self.x.st.reach[b];
        while let Some((atom, lo, hi)) = self.x.st.bools.node(at) {
            let take = hi != crate::structure::Bool::FALSE;
            let x = self.s.m.bool(take);
            match atom {
                crate::structure::Atom::Lane(v) => {
                    self.lane_bits.insert(v, x);
                }
                crate::structure::Atom::Phi(v) => {
                    self.mask_phis.insert(v, x);
                }
                crate::structure::Atom::Uniform(v) => {
                    saved.push((v, self.vals.insert(v, Val::Bit(x)), self.floats.remove(&v)));
                }
                other => panic!("the probe's block is reached under {other:?}"),
            }
            at = if take { hi } else { lo };
        }
        // (template B: the mask of the lanes whose test is off, empty)
        if let Some((o, sgpr)) = a.off {
            let k = self.reflect_at(b, i, o).map_err(|why| unsupported(o, why))?;
            let v = self.x.p.blocks[b].insts[k].read(Reg::S(sgpr)).ok_or(unsupported(o, "the alpha test's mask"))?;
            let &m = self.x.st.masks.get(&v).ok_or(unsupported(o, "the alpha test's mask is not tracked"))?;
            let mut at = m;
            while let Some((atom, lo, hi)) = self.x.st.bools.node(at) {
                let take = lo == crate::structure::Bool::TRUE;
                let x = self.s.m.bool(take);
                match atom {
                    crate::structure::Atom::Lane(v) => {
                        self.lane_bits.insert(v, x);
                    }
                    crate::structure::Atom::Phi(v) => {
                        self.mask_phis.insert(v, x);
                    }
                    crate::structure::Atom::Uniform(v) => {
                        saved.push((v, self.vals.insert(v, Val::Bit(x)), self.floats.remove(&v)));
                    }
                    other => panic!("the alpha test's mask is made of {other:?}"),
                }
                at = if take { hi } else { lo };
            }
            assert!(at == crate::structure::Bool::FALSE, "the alpha test's mask is not empty");
        }
        let budget = input(self, 0x10);
        let first = candidate(self, 1, budget);
        let left1 = self.reflect_alpha(b, i, a, &plan, &first)?;
        let second = candidate(self, 2, left1.budget);
        let left2 = self.reflect_alpha(b, i, a, &plan, &second)?;
        self.s.m.call(self.cur, sink, vec![left1.taken, left1.budget, left2.taken, left2.budget]);
        restore(self, saved);
        self.lane_bits = lane_bits;
        self.mask_phis = mask_phis;
        // (the code after it reads what the console's test left: the second's)
        for &(reg, new) in &inst.writes {
            let x = if reg == Reg::V(a.budget.1) { left2.budget } else { left2.taken };
            self.vals.insert(new, Val::I32(x));
            self.floats.remove(&new);
        }
        Ok(())
    }
}

#[cfg(test)]
thread_local! {
    /// Tests only: the block the last probe stand-in began in.
    pub(crate) static PROBE_START: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
    /// Tests only (`emit/splice_rays_tests.rs`): a region's stand-in reads
    /// its live-ins and whether its top levels are there through
    /// `dx.op.probe` (see [`RaysProbe`]), runs for every lane, and gives
    /// its outputs, in its region's order, to `dx.op.sink`; the block each
    /// began in, by region id.
    pub(crate) static RAYS_NUMBERS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    pub(crate) static RAYS_STARTS: std::cell::RefCell<Vec<(u8, usize)>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Tests only: what `dx.op.probe(k)` gives a region's stand-in in
/// [`RAYS_NUMBERS`]: `k` 0-2 the origin, 3-5 the direction, 6 TMax, 7 -1
/// where the alpha test runs, 8 the mask, 9 the radius, 10 the far loop's
/// reach, 16 + n the n-th tracker, 32 + k whether view `first + k` is there.
#[cfg(test)]
pub(crate) struct RaysProbe;

#[cfg(test)]
impl RaysProbe {
    pub(crate) const ORIGIN: u32 = 0;
    pub(crate) const DIRECTION: u32 = 3;
    pub(crate) const T_MAX: u32 = 6;
    pub(crate) const ALPHA_ON: u32 = 7;
    pub(crate) const MASK: u32 = 8;
    pub(crate) const RADIUS: u32 = 9;
    pub(crate) const REACH: u32 = 10;
    pub(crate) const TRACKERS: u32 = 16;
    pub(crate) const PRESENT: u32 = 32;
    /// The sink's operands (outputs past a region's are 0).
    pub(crate) const SINK: usize = 24;
}

/// Puts back values a run gave registers in place of their own.
fn restore(l: &mut Lower, saved: Vec<(Value, Option<Val>, Option<V>)>) {
    for (key, val, float) in saved.into_iter().rev() {
        match val {
            Some(v) => l.vals.insert(key, v),
            None => l.vals.remove(&key),
        };
        match float {
            Some(f) => l.floats.insert(key, f),
            None => l.floats.remove(&key),
        };
    }
}

/// The trackers a region's stand-in keeps as i32 (the budgets, ids and the
/// record; the distances are f32), by their place in [`Rays::trackers`].
fn tracker_ints(query: Query) -> &'static [usize] {
    match query {
        Query::ReflectNear | Query::ReflectNear2 => &[0, 2],
        Query::ReflectPair2 => &[0, 2, 4, 6],
        _ => &[0, 3, 5, 7],
    }
}

/// The second pair's trackers in the first pair's layout: its `t1`, which
/// the title does not have, 10000 and never changed (its post-block
/// compares 10000 where the first pair's compares `t1`: 0x89ac).
fn pair_trackers(l: &mut Lower, query: Query, trackers: &mut Vec<V>) {
    if query == Query::ReflectPair2 {
        let far = l.s.m.f32(FAR);
        trackers.insert(1, far);
    }
}

/// The title's start of every distance tracker and its far TMax: 10000.0.
const FAR: u32 = 0x461c_4000;
const MINUS_ONE_F: u32 = 0xbf80_0000;
/// The material flags the candidate code tests (`f = t339[m]` dword 0).
const SURFACE: u32 = 0x1000;
const MARKED_800: u32 = 0x800;
const TRANSLUCENT: u32 = 0x3c000;
const TRANSLUCENT_ALT: u32 = 0x20000;
const MARKED_200: u32 = 0x200;
/// The id the post-blocks give where no 0x200 surface is before the hit.
const ID_NONE: u32 = 31;

/// The ray of a near query as its region gives it.
struct NearIn {
    origin: [V; 3],
    direction: [V; 3],
    /// v28 is -1: the alpha test runs (an i1).
    alpha_on: V,
    /// The instance mask (`s52`, an i32).
    mask: V,
    /// The sphere's radius (`s53`, f32), the pair's.
    radius: Option<V>,
    /// TMax as the setup left it (10000).
    t_max: V,
    /// The trackers as the setup started them ([`Rays::trackers`]: f32 or
    /// i32 as the stand-in keeps each).
    trackers: Vec<V>,
}

/// What a near query's candidate code needs of the stand-in: its block and
/// index, the kept material load's index in the block, the alpha test and
/// its plan.
#[derive(Clone, Copy)]
struct Site<'p> {
    b: usize,
    end: usize,
    material: usize,
    alpha: &'static Alpha,
    plan: &'p Plan,
}

impl<'a> Lower<'a> {
    /// The index in block `b` (before `end`) of the kept instruction at
    /// `offset`.
    fn rays_at(&self, b: usize, end: usize, offset: usize) -> Result<usize, Why> {
        self.x.p.blocks[b].insts[..end]
            .iter()
            .position(|n| n.machine.offset == offset)
            .ok_or("an instruction a reflection region keeps")
    }

    /// The value register `reg` held where the region was entered: what the
    /// first kept instruction before `end` (block `b`) that reads or writes
    /// it read there (a VGPR write reads the lanes it leaves alone), else
    /// what the stand-in reads; `None` where the first one writes it
    /// without reading it.
    fn rays_entry(&self, b: usize, end: usize, d: &Rays, reg: Reg) -> Option<Value> {
        let insts = &self.x.p.blocks[b].insts;
        for n in insts[..end].iter().filter(|n| d.keeps(n.machine.offset)) {
            if let Some(v) = n.read(reg) {
                return Some(v);
            }
            if n.write(reg).is_some() {
                return None;
            }
        }
        insts[end].read(reg)
    }

    /// The values the kept instructions (block `b`, before `end`) wrote,
    /// replaced by their registers' values where the region was entered
    /// (else 0): the stand-in's own outputs merge with these in the lanes
    /// it does not run in, and no other is read after the region
    /// (`splice::escaping`).
    fn rays_settle(&mut self, b: usize, end: usize, d: &Rays) {
        let insts = &self.x.p.blocks[b].insts;
        let (zero, no) = (self.s.m.i32(0), self.s.m.bool(false));
        for inst in insts[..end].iter().filter(|n| d.keeps(n.machine.offset)) {
            for &(reg, value) in &inst.writes {
                let entry = self.rays_entry(b, end, d, reg).and_then(|e| self.vals.get(&e).copied());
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

    /// A float the region reads as it is entered.
    fn rays_float(&mut self, b: usize, end: usize, d: &Rays, reg: Reg) -> Result<V, Why> {
        let v = self.rays_entry(b, end, d, reg).ok_or("an unread operand")?;
        self.float_of(v)
    }

    /// An i32 the region reads as it is entered.
    fn rays_int(&mut self, b: usize, end: usize, d: &Rays, reg: Reg) -> Result<V, Why> {
        let v = self.rays_entry(b, end, d, reg).ok_or("an unread operand")?;
        self.i32_of(v)
    }

    /// The stand-in of a region of `splice::reflect::RAYS_PROGRAM` at `i`
    /// of block `b` (see the notes of `splice::reflect`).
    fn rays_stand_in(&mut self, inst: &'a Inst, b: usize, i: usize, d: &'static Rays) -> Result<(), Stop> {
        let offset = inst.machine.offset;
        let fail = |why: Why| unsupported(offset, why);
        let program = &reflect::RAYS_PROGRAM;
        let region = splice::region(d.query as u8).ok_or(fail("a stand-in for no region"))?;
        let views = splice::views(self.x.native, program).ok_or(fail("the top levels' views"))?;
        // The region's lanes: those of its first kept instruction (the kept
        // code after it narrows EXEC for its own branches).
        let insts = &self.x.p.blocks[b].insts;
        let first = insts[..i].iter().position(|n| d.keeps(n.machine.offset)).unwrap_or(i);
        #[cfg(test)]
        if RAYS_NUMBERS.get() {
            return self.rays_numbers(inst, b, i, d, &region);
        }
        let guard = self.guard(b, first).map_err(fail)?;
        let mut present = Vec::with_capacity(views.len());
        for (k, &(slot, dword)) in views.iter().enumerate() {
            let kind = USER_HOST_TLAS + u32::from(program.first_view) + k as u32;
            let word = self.host_word(RootType::Other(kind), slot, dword);
            let zero = self.s.m.i32(0);
            present.push(self.s.m.cmp(self.cur, pred::NE, word, zero));
        }
        // The live-ins, read before the guard opens.
        let near = if d.query == Query::ReflectFar {
            None
        } else {
            let f = |l: &mut Self, r: u8| l.rays_float(b, i, d, Reg::V(r));
            let origin = [f(self, d.origin[0]).map_err(fail)?, f(self, d.origin[1]).map_err(fail)?, f(self, d.origin[2]).map_err(fail)?];
            let direction = [f(self, reflect::DIRECTION[0]).map_err(fail)?, f(self, reflect::DIRECTION[1]).map_err(fail)?, f(self, reflect::DIRECTION[2]).map_err(fail)?];
            let t_max = f(self, d.t_max).map_err(fail)?;
            let alpha_on = match d.alpha_on {
                reflect::AlphaOn::MinusOne(r) => {
                    let flag = self.rays_int(b, i, d, Reg::V(r)).map_err(fail)?;
                    let minus_one = self.s.m.i32(u32::MAX);
                    self.s.m.cmp(self.cur, pred::EQ, flag, minus_one)
                }
                reflect::AlphaOn::NotIn(sgpr) => {
                    let v = self.rays_entry(b, i, d, Reg::S(sgpr)).ok_or(fail("the alpha test's mask"))?;
                    let &m = self.x.st.masks.get(&v).ok_or(fail("the alpha test's mask is not tracked"))?;
                    let c = self.cur;
                    let bit = self.boolean(m, c).map_err(fail)?;
                    let yes = self.s.m.bool(true);
                    self.s.m.bin(self.cur, Bin::Xor, bit, yes)
                }
            };
            let mask = self.rays_int(b, i, d, Reg::S(reflect::MASK)).map_err(fail)?;
            let byte = self.s.m.i32(0xff);
            let mask = self.s.m.bin(self.cur, Bin::And, mask, byte);
            let radius = match d.query {
                Query::ReflectPair | Query::ReflectPair2 => Some(self.rays_float(b, i, d, Reg::S(reflect::RADIUS)).map_err(fail)?),
                _ => None,
            };
            // (the budgets and ids as i32, the distances as f32)
            let ints = tracker_ints(d.query);
            let mut trackers = Vec::with_capacity(d.trackers.len());
            for (k, &r) in d.trackers.iter().enumerate() {
                trackers.push(if ints.contains(&k) {
                    self.rays_int(b, i, d, Reg::V(r)).map_err(fail)?
                } else {
                    f(self, r).map_err(fail)?
                });
            }
            pair_trackers(self, d.query, &mut trackers);
            Some(NearIn { origin, direction, alpha_on, mask, radius, t_max, trackers })
        };
        let far = if d.query == Query::ReflectFar {
            let f = |l: &mut Self, r: u8| l.rays_float(b, i, d, Reg::V(r));
            let p = [f(self, reflect::FAR_ORIGIN[0]).map_err(fail)?, f(self, reflect::FAR_ORIGIN[1]).map_err(fail)?, f(self, reflect::FAR_ORIGIN[2]).map_err(fail)?];
            let dir = [f(self, reflect::DIRECTION[0]).map_err(fail)?, f(self, reflect::DIRECTION[1]).map_err(fail)?, f(self, reflect::DIRECTION[2]).map_err(fail)?];
            let reach = f(self, reflect::FAR_REACH).map_err(fail)?;
            Some((p, dir, reach))
        } else {
            None
        };
        let plan = match d.alpha {
            Some(a) => Some(self.reflect_plan(a, offset)?),
            None => None,
        };
        let gate = self.begin_guarded(guard);
        let first_view = program.first_view;
        let outs = match (d.query, near, far) {
            (Query::ReflectNear | Query::ReflectPair | Query::ReflectNear2 | Query::ReflectPair2, Some(input), _) => {
                let (m, _, _) = d.material.ok_or(fail("a near region's material load"))?;
                let site = Site {
                    b,
                    end: i,
                    material: self.rays_at(b, i, m).map_err(fail)?,
                    alpha: d.alpha.ok_or(fail("a near region's alpha test"))?,
                    plan: plan.as_ref().ok_or(fail("a near region's alpha test"))?,
                };
                let (table_at, literal) = d.table.ok_or(fail("a near region's normal table"))?;
                let table = (table_at as u32 + 4).wrapping_add(literal);
                self.rays_halves(d.query, site, &input, first_view, [present[0], present[1]], table)?
            }
            (Query::ReflectFar, _, Some((p, dir, reach))) => {
                let at = self.rays_at(b, i, reflect::FAR_BOUNDS).map_err(fail)?;
                self.rays_far(b, at, p, dir, reach, first_view + 2, present[2])?
            }
            _ => return Err(fail("a reflection region's live-ins")),
        };
        let mut values = Vec::with_capacity(region.outs.len());
        for &(reg, out) in region.outs {
            let v = outs.iter().find(|o| o.0 == out).map(|o| o.1).ok_or(fail("a hosted region's output"))?;
            values.push((reg, v));
        }
        let zero = self.s.m.i32(0);
        let inside: Vec<(V, V)> = values.iter().map(|&(_, v)| (v, zero)).collect();
        let merged = self.end_guarded(gate, &inside);
        // (what the kept instructions wrote does not reach past the region)
        self.rays_settle(b, i, d);
        for (&(reg, _), v) in values.iter().zip(merged) {
            self.write(inst, Reg::V(reg), v, guard);
        }
        Ok(())
    }

    /// Tests only: [`Self::rays_stand_in`] in [`RAYS_NUMBERS`] (its notes).
    #[cfg(test)]
    fn rays_numbers(&mut self, inst: &'a Inst, b: usize, i: usize, d: &'static Rays, region: &splice::Region) -> Result<(), Stop> {
        let offset = inst.machine.offset;
        let fail = |why: Why| unsupported(offset, why);
        RAYS_STARTS.with_borrow_mut(|v| v.push((d.query as u8, self.cur)));
        let i32t = self.s.t.i32;
        let one = self.s.m.func_ty(i32t, vec![i32t]);
        self.s.m.ptr(one);
        let probe = self.s.m.function("dx.op.probe", one, None, false);
        let input = |l: &mut Self, k: u32| {
            let k = l.s.m.i32(k);
            l.s.m.call(l.cur, probe, vec![k])
        };
        let float = |l: &mut Self, k: u32| {
            let x = input(l, k);
            l.as_float(x)
        };
        let first_view = reflect::RAYS_PROGRAM.first_view;
        let zero = self.s.m.i32(0);
        let present: Vec<V> = (0..3)
            .map(|k| {
                let x = input(self, RaysProbe::PRESENT + k);
                self.s.m.cmp(self.cur, pred::NE, x, zero)
            })
            .collect();
        let origin = [0, 1, 2].map(|k| float(self, RaysProbe::ORIGIN + k));
        let direction = [0, 1, 2].map(|k| float(self, RaysProbe::DIRECTION + k));
        let outs = if d.query == Query::ReflectFar {
            let reach = float(self, RaysProbe::REACH);
            let at = self.rays_at(b, i, reflect::FAR_BOUNDS).map_err(fail)?;
            self.rays_far(b, at, origin, direction, reach, first_view + 2, present[2])?
        } else {
            let t_max = float(self, RaysProbe::T_MAX);
            let flag = input(self, RaysProbe::ALPHA_ON);
            let minus_one = self.s.m.i32(u32::MAX);
            let alpha_on = self.s.m.cmp(self.cur, pred::EQ, flag, minus_one);
            let mask = input(self, RaysProbe::MASK);
            let radius = Some(float(self, RaysProbe::RADIUS));
            let ints = tracker_ints(d.query);
            let mut trackers: Vec<V> = (0..d.trackers.len())
                .map(|k| if ints.contains(&k) { input(self, RaysProbe::TRACKERS + k as u32) } else { float(self, RaysProbe::TRACKERS + k as u32) })
                .collect();
            pair_trackers(self, d.query, &mut trackers);
            let input = NearIn { origin, direction, alpha_on, mask, radius, t_max, trackers };
            let plan = self.reflect_plan(d.alpha.ok_or(fail("an alpha test"))?, offset)?;
            let (m, _, _) = d.material.ok_or(fail("a material load"))?;
            let site = Site { b, end: i, material: self.rays_at(b, i, m).map_err(fail)?, alpha: d.alpha.ok_or(fail("an alpha test"))?, plan: &plan };
            let (table_at, literal) = d.table.ok_or(fail("a normal table"))?;
            let table = (table_at as u32 + 4).wrapping_add(literal);
            self.rays_halves(d.query, site, &input, first_view, [present[0], present[1]], table)?
        };
        let mut values = vec![zero; RaysProbe::SINK];
        for (k, &(_, out)) in region.outs.iter().enumerate() {
            values[k] = outs.iter().find(|o| o.0 == out).map(|o| o.1).ok_or(fail("a hosted region's output"))?;
        }
        let void = self.s.t.void;
        let sink_ty = self.s.m.func_ty(void, vec![i32t; RaysProbe::SINK]);
        self.s.m.ptr(sink_ty);
        let sink = self.s.m.function("dx.op.sink", sink_ty, None, false);
        self.s.m.call(self.cur, sink, values);
        self.rays_settle(b, i, d);
        for &(reg, value) in &inst.writes {
            if let Reg::V(_) = reg {
                self.vals.insert(value, Val::I32(zero));
                self.floats.remove(&value);
            }
        }
        Ok(())
    }

    /// The candidate code's material, `t339[m]` dword 0: the kept load
    /// run at `m`.
    fn rays_material(&mut self, site: Site, m: V) -> Result<V, Stop> {
        let at = self.x.p.blocks[site.b].insts[site.material].machine.offset;
        self.material((site.b, Some(site.material)), m).map_err(|why| unsupported(at, why))
    }

    /// The alpha test for candidate `c` where `run` (an i1), else `taken`
    /// as it is and the budget as it was: the kept test run in a branch of
    /// its own. Returns whether the candidate is taken (i1) and the budget.
    fn rays_alpha(
        &mut self,
        site: Site,
        c: &super::hosted::Candidate,
        budget: V,
        origin: [V; 3],
        m: V,
        run: V,
        taken: V,
    ) -> Result<(V, V), Stop> {
        let (i32t, i1t) = (self.s.t.i32, self.s.t.i1);
        let [tested, joined] = std::array::from_fn(|_| self.s.m.new_block());
        let before = self.cur;
        self.s.m.terminate(before, Term::CondBr(run, tested, joined));
        self.cur = tested;
        let bary = self.s.ray_query_candidate_barycentrics(tested, c.query);
        let bary = bary.map(|x| self.as_int(x));
        let t = self.as_int(c.t);
        let origin = origin.map(|x| self.as_int(x));
        let given = Candidate {
            budget,
            id: c.id,
            geometry: c.geometry,
            primitive: c.primitive,
            contribution: c.contribution,
            t,
            bary,
            origin,
            index: m,
        };
        let left = self.reflect_alpha(site.b, site.end, site.alpha, site.plan, &given)?;
        let minus_one = self.s.m.i32(u32::MAX);
        let passed = self.s.m.cmp(self.cur, pred::EQ, left.taken, minus_one);
        let after = self.cur;
        self.s.m.terminate(after, Term::Br(joined));
        self.cur = joined;
        let took = self.s.m.phi(joined, i1t);
        self.s.m.set_phi(took, vec![(taken, before), (passed, after)]);
        let spent = self.s.m.phi(joined, i32t);
        self.s.m.set_phi(spent, vec![(budget, before), (left.budget, after)]);
        Ok((took, spent))
    }

    /// A near region's queries and post-blocks: loop 1 or loop 3 (the
    /// second half's, `b`: template B), the first pair or the second; the
    /// second half's counted as their own views ([`REFLECT_SECOND_MAIN`]).
    fn rays_halves(&mut self, query: Query, site: Site, input: &NearIn, first: u8, present: [V; 2], table: u32) -> Result<Vec<(Out, V)>, Stop> {
        let b = matches!(query, Query::ReflectNear2 | Query::ReflectPair2);
        if b {
            COUNT_AS.set(Some([(first, REFLECT_SECOND_MAIN), (first + 1, REFLECT_SECOND_MAIN + 1)]));
        }
        let r = match query {
            Query::ReflectNear | Query::ReflectNear2 => self.rays_near(site, input, first, present[0], table, b),
            _ => self.rays_pair(site, input, first, present, table, b),
        };
        COUNT_AS.set(None);
        r
    }

    /// `m`: the contribution's low 24 bits (template B: 14) plus the
    /// geometry index (`v_add_nc_u32 m, geometry, contribution & 0xffffff`;
    /// `& 0x3fff`: 0x3e90, 0x5730, 0x8040).
    fn rays_m(&mut self, c: &super::hosted::Candidate, b: bool) -> V {
        let low = self.s.m.i32(if b { 0x3fff } else { 0x00ff_ffff });
        let contribution = self.s.m.bin(self.cur, Bin::And, c.contribution, low);
        self.s.m.bin(self.cur, Bin::Add, c.geometry, contribution)
    }

    /// A near ray of view `view` (back faces culled, the title's mask).
    fn rays_ray(&mut self, view: u8, input: &NearIn, origin: [V; 3], t_max: V) -> Ray {
        let zero = self.s.m.f32(0);
        Ray {
            view,
            flags: RAY_FLAG_CULL_BACK_FACING,
            mask: 0,
            mask_value: Some(input.mask),
            origin,
            t_min: zero,
            direction: input.direction,
            t_max,
        }
    }

    /// Loop 1 on t355 (view `first`) and its post-blocks.
    fn rays_near(&mut self, site: Site, input: &NearIn, first: u8, present: V, table: u32, b: bool) -> Result<Vec<(Out, V)>, Stop> {
        let at = self.x.p.blocks[site.b].insts[site.end].machine.offset;
        let fail = |why: Why| unsupported(at, why);
        let ray = self.rays_ray(first, input, input.origin, input.t_max);
        let id_none = self.s.m.i32(ID_NONE);
        // trackers: the budget, t9, id9, tT
        let start = input.trackers.clone();
        let mut failed: Option<Stop> = None;
        let (hit, tr) = self
            .host_query(&ray, present, &start, &mut |l, c, tr| {
                let r = if b { l.rays_loop3(site, input, c, tr) } else { l.rays_loop1(site, input, c, tr) };
                r.map_err(|e| {
                    failed = Some(e);
                    "a reflection candidate"
                })
            })
            .map_err(|why| failed.take().unwrap_or(fail(why)))?;
        let c = self.cur;
        let before = self.s.m.cmp(c, pred::OLE, tr[1], hit.t);
        let id9 = self.s.m.select(c, before, tr[2], id_none);
        let fzero = self.s.m.f32(0);
        let mut outs = vec![(Out::Id9, id9)];
        outs.extend(self.rays_hit_outs(&hit, fzero, first, None, table)?);
        Ok(outs)
    }

    /// Loop 1's candidate code: the classes, the trackers, the alpha test.
    fn rays_loop1(&mut self, site: Site, input: &NearIn, c: &super::hosted::Candidate, tr: &[V]) -> Result<(Vec<V>, V), Stop> {
        let m = self.rays_m(c, false);
        let f = self.rays_material(site, m)?;
        let surface = self.flag(f, SURFACE);
        let marked8 = self.flag(f, MARKED_800);
        let translucent = self.flag(f, TRANSLUCENT);
        let marked2 = self.flag(f, MARKED_200);
        let only_t = self.only(translucent, &[surface, marked8]);
        let only2 = self.only(marked2, &[surface, marked8, translucent]);
        let taken = self.none_of(&[surface, marked8, translucent, marked2]);
        let cur = self.cur;
        let nearer = self.s.m.cmp(cur, pred::OLT, c.t, tr[3]);
        let take_t = self.s.m.bin(cur, Bin::And, only_t, nearer);
        let t_t = self.s.m.select(cur, take_t, c.t, tr[3]);
        let (t9, id9) = self.nearest_id(c, only2, tr[1], tr[2], false);
        let run = self.s.m.bin(self.cur, Bin::And, taken, input.alpha_on);
        let (taken, budget) = self.rays_alpha(site, c, tr[0], input.origin, m, run, taken)?;
        Ok((vec![budget, t9, id9, t_t], taken))
    }

    /// Loops 2 and 5 (the probe tracer's L2 and L3 with the alpha test):
    /// loop 2 on t354 (view `first + 1`), for its misses the sphere step and
    /// loop 5 on t355 (view `first`), and the post-blocks.
    fn rays_pair(&mut self, site: Site, input: &NearIn, first: u8, present: [V; 2], table: u32, b: bool) -> Result<Vec<(Out, V)>, Stop> {
        let at = self.x.p.blocks[site.b].insts[site.end].machine.offset;
        let fail = |why: Why| unsupported(at, why);
        let far = self.s.m.f32(FAR);
        let (izero, id_none, fzero) = (self.s.m.i32(0), self.s.m.i32(ID_NONE), self.s.m.f32(0));
        let q = input.origin;
        let d = input.direction;
        let ray2 = self.rays_ray(first + 1, input, q, input.t_max);
        // trackers: the budget, t1, t8, id8, tT, rec, t9, id9
        let start = input.trackers.clone();
        let mut failed: Option<Stop> = None;
        let (hit2, tr) = self
            .host_query(&ray2, present[1], &start, &mut |l, c, tr| {
                let r = if b { l.rays_loop46(site, input, q, c, tr, true) } else { l.rays_loop2(site, input, q, c, tr, true) };
                r.map_err(|e| {
                    failed = Some(e);
                    "a reflection candidate"
                })
            })
            .map_err(|why| failed.take().unwrap_or(fail(why)))?;
        let c = self.cur;
        // After loop 2 (0x36d4-0x36f8), with its `t`.
        let t2 = hit2.t;
        let before_t = self.s.m.cmp(c, pred::OLT, tr[4], t2);
        let translucent = self.s.m.select(c, before_t, tr[5], izero);
        let before9 = self.s.m.cmp(c, pred::OLE, tr[6], t2);
        let id9 = self.s.m.select(c, before9, tr[7], id_none);
        // The sphere step (0x3704-0x3744): y, x, z, multiplies rounded.
        let qq = self.s.m.bin(c, Bin::Mul, q[1], q[1]);
        let qd = self.s.m.bin(c, Bin::Mul, q[1], d[1]);
        let qq = self.rays_mac(qq, q[0], q[0]);
        let qd = self.rays_mac(qd, q[0], d[0]);
        let qq = self.rays_mac(qq, q[2], q[2]);
        let qd = self.rays_mac(qd, q[2], d[2]);
        let radius = input.radius.ok_or(fail("the sphere's radius"))?;
        let c = self.cur;
        // v_mac_f32 qq, s53, -s53 (the sign flipped)
        let sign = self.s.m.i32(0x8000_0000);
        let flipped = self.as_int(radius);
        let flipped = self.s.m.bin(c, Bin::Xor, flipped, sign);
        let minus_r = self.as_float(flipped);
        let w = self.rays_mac(qq, radius, minus_r);
        // v_mad_f32 w, qd, qd, -w
        let qd2 = self.s.m.bin(self.cur, Bin::Mul, qd, qd);
        let w = self.s.m.bin(self.cur, Bin::Sub, qd2, w);
        let root = self.unary(24, w);
        let c = self.cur;
        let step = self.s.m.bin(c, Bin::Sub, root, qd);
        // v_cmp_ngt_f32 s3, s53, 0: no step where !(R > 0)
        let positive = self.s.m.cmp(c, pred::OGT, radius, fzero);
        let step = self.s.m.select(c, positive, step, fzero);
        let left = self.s.m.bin(c, Bin::Sub, far, step);
        let ahead = self.s.m.cmp(c, pred::OLT, fzero, left);
        let yes = self.s.m.bool(true);
        let missed = self.s.m.bin(c, Bin::Xor, hit2.hit, yes);
        let run5 = self.s.m.bin(c, Bin::And, missed, ahead);
        // o + s d (v_mac_f32: 0x37a0-0x37b0)
        let mut from = [fzero; 3];
        for k in 0..3 {
            from[k] = self.rays_mac(q[k], d[k], step);
        }
        let ray5 = self.rays_ray(first, input, from, left);
        let c = self.cur;
        let gate5 = self.s.m.bin(c, Bin::And, present[0], run5);
        // trackers: the budget, t1, t8, id8, tT (loop 5 keeps loop 2's)
        let carried = [tr[0], tr[1], tr[2], tr[3], tr[4]];
        let (hit5, tr5) = self
            .host_query(&ray5, gate5, &carried, &mut |l, c, tr| {
                let r = if b { l.rays_loop46(site, input, from, c, tr, false) } else { l.rays_loop2(site, input, from, c, tr, false) };
                r.map_err(|e| {
                    failed = Some(e);
                    "a reflection candidate"
                })
            })
            .map_err(|why| failed.take().unwrap_or(fail(why)))?;
        // The post-blocks (0x7340-0x79b8): loop 2's hit, else loop 5's.
        let c = self.cur;
        let hit = self.s.m.bin(c, Bin::Or, hit2.hit, hit5.hit);
        let pick = |l: &mut Self, a: V, b: V| l.s.m.select(l.cur, hit2.hit, a, b);
        let t5 = self.s.m.select(c, run5, hit5.t, t2);
        let t = pick(self, t2, t5);
        let merged = Committed {
            hit,
            t,
            bary: [pick(self, hit2.bary[0], hit5.bary[0]), pick(self, hit2.bary[1], hit5.bary[1])],
            front: pick(self, hit2.front, hit5.front),
            index: pick(self, hit2.index, hit5.index),
            geometry: pick(self, hit2.geometry, hit5.geometry),
            primitive: pick(self, hit2.primitive, hit5.primitive),
            hit_group: pick(self, hit2.hit_group, hit5.hit_group),
        };
        // v44: 0 for loop 2's hits, the step for its misses.
        let step = pick(self, fzero, step);
        let c = self.cur;
        let i32t = self.s.t.i32;
        let surface = self.s.m.cmp(c, pred::OLE, tr5[1], t);
        let surface = self.s.m.cast(c, Cast::ZExt, surface, i32t);
        let before8 = self.s.m.cmp(c, pred::OLE, tr5[2], t);
        let id8 = self.s.m.select(c, before8, tr5[3], izero);
        let id8 = self.s.m.select(c, hit, id8, izero);
        let from5 = self.s.m.bin(c, Bin::Xor, hit2.hit, yes);
        let from5 = self.s.m.bin(c, Bin::And, hit, from5);
        let from5 = self.s.m.cast(c, Cast::ZExt, from5, i32t);
        let mut outs = vec![
            (Out::Id9, id9),
            (Out::Translucent, translucent),
            (Out::Id8, id8),
            (Out::Surface, surface),
            (Out::FromL3, from5),
        ];
        // (loop 2's hit's normal through t354's record, loop 5's through
        // t355's)
        let from5_hit = self.s.m.bin(self.cur, Bin::Xor, hit2.hit, yes);
        outs.extend(self.rays_hit_outs(&merged, step, first + 1, Some((first, from5_hit)), table)?);
        Ok(outs)
    }

    /// Loop 2's candidate code (`main`), or loop 5's (no `t9`, `id9`, no
    /// record): the classes, the trackers, the alpha test from `origin`.
    fn rays_loop2(
        &mut self,
        site: Site,
        input: &NearIn,
        origin: [V; 3],
        c: &super::hosted::Candidate,
        tr: &[V],
        main: bool,
    ) -> Result<(Vec<V>, V), Stop> {
        let m = self.rays_m(c, false);
        let f = self.rays_material(site, m)?;
        let surface = self.flag(f, SURFACE);
        let marked8 = self.flag(f, MARKED_800);
        let translucent = self.flag(f, TRANSLUCENT);
        let marked2 = self.flag(f, MARKED_200);
        let only8 = self.only(marked8, &[surface]);
        let only_t = self.only(translucent, &[surface, marked8]);
        let taken = self.none_of(&[surface, marked8, translucent, marked2]);
        // f & 0x1000: t1 = min(t1, t)
        let least = self.max_min(false, tr[1], c.t);
        let cur = self.cur;
        let t1 = self.s.m.select(cur, surface, least, tr[1]);
        // f & 0x800: the nearest, its id + 1
        let (t8, id8) = self.nearest_id(c, only8, tr[2], tr[3], true);
        let cur = self.cur;
        let nearer = self.s.m.cmp(cur, pred::OLT, c.t, tr[4]);
        let take_t = self.s.m.bin(cur, Bin::And, only_t, nearer);
        let t_t = self.s.m.select(cur, take_t, c.t, tr[4]);
        let mut next = vec![tr[0], t1, t8, id8, t_t];
        if main {
            // f & 0x3c000: the record (0x2cb8-0x2d80)
            let izero = self.s.m.i32(0);
            let alt = self.s.m.i32(TRANSLUCENT_ALT);
            let alt = self.s.m.bin(cur, Bin::And, f, alt);
            let k14 = self.s.m.i32(14);
            let high = self.s.m.bin(cur, Bin::Shl, alt, k14);
            let rec_or = self.s.m.bin(cur, Bin::Or, tr[5], high);
            let sign = self.s.m.i32(0x8000_0000);
            let kept = self.s.m.bin(cur, Bin::And, tr[5], sign);
            let record = self.s.m.bin(cur, Bin::Or, kept, m);
            let k4000 = self.s.m.i32(0x4000);
            let record = self.s.m.bin(cur, Bin::Or, record, k4000);
            let k15 = self.s.m.i32(15);
            let prim = self.s.m.bin(cur, Bin::Shl, c.primitive, k15);
            let prim = self.low_bits(prim, 0x7fff_8000);
            let record = self.s.m.bin(cur, Bin::Or, record, prim);
            let alt_clear = self.s.m.cmp(cur, pred::EQ, alt, izero);
            let fresh = self.s.m.bin(cur, Bin::And, nearer, alt_clear);
            let rec_t = self.s.m.select(cur, fresh, record, rec_or);
            let rec = self.s.m.select(cur, only_t, rec_t, tr[5]);
            // bit 9: the nearest, its id
            let only2 = self.only(marked2, &[surface, marked8, translucent]);
            let (t9, id9) = self.nearest_id(c, only2, tr[6], tr[7], false);
            next.extend([rec, t9, id9]);
        }
        let run = self.s.m.bin(self.cur, Bin::And, taken, input.alpha_on);
        let (taken, budget) = self.rays_alpha(site, c, tr[0], origin, m, run, taken)?;
        next[0] = budget;
        Ok((next, taken))
    }

    /// Loop 3's candidate code (template B, the module notes of
    /// `splice::reflect`): trackers the budget, `t9`, `id9`, `tT`; 0x200
    /// first, then 0x800 passed, 0x3c000 `tT`, else taken through the
    /// alpha test.
    fn rays_loop3(&mut self, site: Site, input: &NearIn, c: &super::hosted::Candidate, tr: &[V]) -> Result<(Vec<V>, V), Stop> {
        let m = self.rays_m(c, true);
        let f = self.rays_material(site, m)?;
        let marked2 = self.flag(f, MARKED_200);
        let marked8 = self.flag(f, MARKED_800);
        let translucent = self.flag(f, TRANSLUCENT);
        let only_t = self.only(translucent, &[marked2, marked8]);
        let taken = self.none_of(&[marked2, marked8, translucent]);
        let cur = self.cur;
        let nearer = self.s.m.cmp(cur, pred::OLT, c.t, tr[3]);
        let take_t = self.s.m.bin(cur, Bin::And, only_t, nearer);
        let t_t = self.s.m.select(cur, take_t, c.t, tr[3]);
        let (t9, id9) = self.nearest_id(c, marked2, tr[1], tr[2], false);
        let run = self.s.m.bin(self.cur, Bin::And, taken, input.alpha_on);
        let (taken, budget) = self.rays_alpha(site, c, tr[0], input.origin, m, run, taken)?;
        Ok((vec![budget, t9, id9, t_t], taken))
    }

    /// Loop 4's candidate code (`main`), or loop 6's (template B): the
    /// first pair's tracker layout (the budget, `t1` never changed: the
    /// title has none, `t8`, `id8`, `tT`, and for loop 4 the record, `t9`,
    /// `id9`); 0x200 first (loop 4: `t9`, `id9`; loop 6: passed), then
    /// 0x800 `t8`, `id8 + 1`, 0x3c000 `tT` (loop 4: and the record), else
    /// taken through the alpha test from `origin`.
    fn rays_loop46(
        &mut self,
        site: Site,
        input: &NearIn,
        origin: [V; 3],
        c: &super::hosted::Candidate,
        tr: &[V],
        main: bool,
    ) -> Result<(Vec<V>, V), Stop> {
        let m = self.rays_m(c, true);
        let f = self.rays_material(site, m)?;
        let marked2 = self.flag(f, MARKED_200);
        let marked8 = self.flag(f, MARKED_800);
        let translucent = self.flag(f, TRANSLUCENT);
        let only8 = self.only(marked8, &[marked2]);
        let only_t = self.only(translucent, &[marked2, marked8]);
        let taken = self.none_of(&[marked2, marked8, translucent]);
        let (t8, id8) = self.nearest_id(c, only8, tr[2], tr[3], true);
        let cur = self.cur;
        let nearer = self.s.m.cmp(cur, pred::OLT, c.t, tr[4]);
        let take_t = self.s.m.bin(cur, Bin::And, only_t, nearer);
        let t_t = self.s.m.select(cur, take_t, c.t, tr[4]);
        let mut next = vec![tr[0], tr[1], t8, id8, t_t];
        if main {
            // f & 0x3c000: the record (0x5e48-0x5f14), as loop 2's
            let izero = self.s.m.i32(0);
            let alt = self.s.m.i32(TRANSLUCENT_ALT);
            let alt = self.s.m.bin(cur, Bin::And, f, alt);
            let k14 = self.s.m.i32(14);
            let high = self.s.m.bin(cur, Bin::Shl, alt, k14);
            let rec_or = self.s.m.bin(cur, Bin::Or, tr[5], high);
            let sign = self.s.m.i32(0x8000_0000);
            let kept = self.s.m.bin(cur, Bin::And, tr[5], sign);
            let record = self.s.m.bin(cur, Bin::Or, kept, m);
            let k4000 = self.s.m.i32(0x4000);
            let record = self.s.m.bin(cur, Bin::Or, record, k4000);
            let k15 = self.s.m.i32(15);
            let prim = self.s.m.bin(cur, Bin::Shl, c.primitive, k15);
            let prim = self.low_bits(prim, 0x7fff_8000);
            let record = self.s.m.bin(cur, Bin::Or, record, prim);
            let alt_clear = self.s.m.cmp(cur, pred::EQ, alt, izero);
            let fresh = self.s.m.bin(cur, Bin::And, nearer, alt_clear);
            let rec_t = self.s.m.select(cur, fresh, record, rec_or);
            let rec = self.s.m.select(cur, only_t, rec_t, tr[5]);
            // bit 9 first: the nearest, its id
            let (t9, id9) = self.nearest_id(c, marked2, tr[6], tr[7], false);
            next.extend([rec, t9, id9]);
        }
        let run = self.s.m.bin(self.cur, Bin::And, taken, input.alpha_on);
        let (taken, budget) = self.rays_alpha(site, c, tr[0], origin, m, run, taken)?;
        next[0] = budget;
        Ok((next, taken))
    }

    /// The far loop on t356 (view `view`) from `p` (the gather's L7: the
    /// nearest front face kept, a back face committed) and its post-block:
    /// the flag against `reach` (v36) and `cb[0x2d0]` (the kept load at
    /// `at` of block `b`).
    #[allow(clippy::too_many_arguments)]
    fn rays_far(&mut self, b: usize, at: usize, p: [V; 3], d: [V; 3], reach: V, view: u8, present: V) -> Result<Vec<(Out, V)>, Stop> {
        let offset = self.x.p.blocks[b].insts[at].machine.offset;
        let fail = |why: Why| unsupported(offset, why);
        let (zero, far) = (self.s.m.f32(0), self.s.m.f32(FAR));
        let ray = Ray {
            view,
            flags: 0,
            mask: 0xff,
            mask_value: None,
            origin: p,
            t_min: zero,
            direction: d,
            t_max: far,
        };
        // tracker: tF
        let (hit, tr) = self
            .host_query(&ray, present, &[far], &mut |l, c, tr| {
                let least = l.max_min(false, tr[0], c.t);
                let cur = l.cur;
                let t_f = l.s.m.select(cur, c.front, least, tr[0]);
                let yes = l.s.m.bool(true);
                let commit = l.s.m.bin(cur, Bin::Xor, c.front, yes);
                Ok((vec![t_f], commit))
            })
            .map_err(fail)?;
        // `s_buffer_load_dwordx2 s[2:3], s[32:35], 0x2d0`, kept.
        self.inst(b, at)?;
        let load: &'a Inst = &self.x.p.blocks[b].insts[at];
        let bound = |l: &mut Self, r: u8| -> Result<V, Stop> {
            let v = load.write(Reg::S(r)).ok_or(fail("the far loop's bounds"))?;
            l.float_of(v).map_err(fail)
        };
        let (s2, s3) = (bound(self, 2)?, bound(self, 3)?);
        let c = self.cur;
        let (t, t_f) = (hit.t, tr[0]);
        // 0xaafc-0xab18: v0 = s2 + d, v7 = d - s2; (v0 > tF) && (v7 < t)
        let up = self.s.m.bin(c, Bin::Add, s2, reach);
        let down = self.s.m.bin(c, Bin::Sub, reach, s2);
        let a1 = self.s.m.cmp(c, pred::OGT, up, t_f);
        let a2 = self.s.m.cmp(c, pred::OLT, down, t);
        let around = self.s.m.bin(c, Bin::And, a1, a2);
        // 0xab20-0xab34: (t < tF) && (t >= d - s3)
        let low = self.s.m.bin(c, Bin::Sub, reach, s3);
        let b1 = self.s.m.cmp(c, pred::OLT, t, t_f);
        let b2 = self.s.m.cmp(c, pred::OGE, t, low);
        let beyond = self.s.m.bin(c, Bin::And, b1, b2);
        let set = self.s.m.bin(c, Bin::Or, around, beyond);
        let set = self.s.m.bin(c, Bin::And, set, hit.hit);
        let i32t = self.s.t.i32;
        let flag = self.s.m.cast(c, Cast::ZExt, set, i32t);
        Ok(vec![(Out::FarFlag, flag)])
    }

    /// `v_mac_f32 d, a, b`: `d + a * b`, the multiply rounded.
    fn rays_mac(&mut self, d: V, a: V, b: V) -> V {
        let p = self.s.m.bin(self.cur, Bin::Mul, a, b);
        self.s.m.bin(self.cur, Bin::Add, d, p)
    }

    /// The outputs of a near hit (a miss's in brackets): geometry, hit
    /// group, instance index, primitive (-1), `step + (0 + t)` (-1.0),
    /// front face (0), barycentrics (0), hit (0), the world normal through
    /// the record of view `view`, or of `other.0` where `other.1` (0).
    fn rays_hit_outs(&mut self, h: &Committed, step: V, view: u8, other: Option<(u8, V)>, table: u32) -> Result<Vec<(Out, V)>, Stop> {
        let c = self.cur;
        let i32t = self.s.t.i32;
        let (none, izero, fzero) = (self.s.m.i32(u32::MAX), self.s.m.i32(0), self.s.m.f32(0));
        let t0 = self.s.m.bin(c, Bin::Add, fzero, h.t);
        let t = self.s.m.bin(c, Bin::Add, step, t0);
        let t = self.as_int(t);
        let minus_one = self.s.m.i32(MINUS_ONE_F);
        let front = self.s.m.cast(c, Cast::ZExt, h.front, i32t);
        let hit = self.s.m.cast(c, Cast::ZExt, h.hit, i32t);
        let bx = self.as_int(h.bary[0]);
        let by = self.as_int(h.bary[1]);
        let on_hit = |l: &mut Self, v: V, miss: V| l.s.m.select(l.cur, h.hit, v, miss);
        let mut outs = vec![
            (Out::Geometry, on_hit(self, h.geometry, none)),
            (Out::InstanceIndex, on_hit(self, h.index, none)),
            (Out::HitGroup, on_hit(self, h.hit_group, none)),
            (Out::Primitive, on_hit(self, h.primitive, none)),
            (Out::ReflectT, on_hit(self, t, minus_one)),
            (Out::FrontFace, on_hit(self, front, izero)),
            (Out::BaryX, on_hit(self, bx, izero)),
            (Out::BaryY, on_hit(self, by, izero)),
            (Out::Hit, hit),
        ];
        let fail = |why: Why| unsupported(0, why);
        let given = Hit { instance: h.index, geometry: h.geometry, primitive: h.primitive, front: h.front };
        let (mut served, mut n) = self.reflect_normal(view, table, given).map_err(fail)?;
        if let Some((view, when)) = other {
            let (served1, n1) = self.reflect_normal(view, table, given).map_err(fail)?;
            let c = self.cur;
            served = self.s.m.select(c, when, served1, served);
            n = [0, 1, 2].map(|k| self.s.m.select(c, when, n1[k], n[k]));
        }
        let c = self.cur;
        let shown = self.s.m.bin(c, Bin::And, h.hit, served);
        for (out, x) in [(Out::NormalX, n[0]), (Out::NormalY, n[1]), (Out::NormalZ, n[2])] {
            let x = self.as_int(x);
            let x = self.s.m.select(c, shown, x, izero);
            outs.push((out, x));
        }
        Ok(outs)
    }
}
