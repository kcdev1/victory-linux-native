//! Loops whose trip count the code fixes: a counter SGPR set to a constant
//! before the loop, stepped by constants inside it (alone or through other
//! SGPRs that copy it), and compared with a constant where the loop
//! branches back. The lowering caps every loop's iterations per stage
//! (`lower::LOOP_LIMIT`); a loop of this shape runs its whole count
//! instead, as on the console, up to [`TRIP_CEILING`].
//!
//! The console's `PS_IntegrateEnvBRDF` (a467d848ace5810d) is three such
//! loops of 256, 256 and 512 trips (1024 samples, unrolled by 4, 4 and 2);
//! cut at the pixel cap of 128 they took half or a quarter of the samples
//! the average divides by, and the lighting table they fill came out at
//! about half.
//!
//! The proof is over the IR's values, so it holds whatever registers the
//! code reuses: a value derived from the header's phi by constant steps is
//! that phi plus a constant wherever it is computed in the loop's body. Any
//! shape it does not prove keeps the cap.
//!
//! Only a loop that is not nested is let run its count: no other loop
//! inside it and none around it. Nested, the limits multiply, and a loop
//! of known count around (or inside) one the data drives would let a lane
//! run past the product of the stages' caps that keeps a host GPU from
//! hanging; such a loop keeps the cap.

use std::collections::{HashMap, HashSet};

use crate::gfx10::{Fields, Operand};
use crate::ir::{Program, Reg, Value, VCC};

/// One more than the most iterations a loop of known count is let run per
/// entry: a count of `TRIP_CEILING` or more keeps the stage's cap.
pub(super) const TRIP_CEILING: u32 = 1 << 16;

/// A loop of known count, by its header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Trips {
    /// The one block that branches back to the header.
    pub latch: usize,
    /// Trips per entry (the header runs this often, the back edge one time
    /// less); below [`TRIP_CEILING`].
    pub count: u32,
}

#[derive(Clone, Copy)]
enum Def {
    Inst(usize, usize),
    Phi(usize, usize),
}

/// The loops of `p` whose trip count the code fixes, by header block.
pub(super) fn known_trips(p: &Program) -> HashMap<usize, Trips> {
    let order = crate::ir::reverse_postorder(&p.blocks);
    let mut index = vec![usize::MAX; p.blocks.len()];
    for (n, &b) in order.iter().enumerate() {
        index[b] = n;
    }
    let mut defs = HashMap::new();
    for (b, block) in p.blocks.iter().enumerate() {
        for (i, phi) in block.phis.iter().enumerate() {
            defs.insert(phi.value, Def::Phi(b, i));
        }
        for (i, inst) in block.insts.iter().enumerate() {
            for &(_, v) in &inst.writes {
                defs.insert(v, Def::Inst(b, i));
            }
        }
    }
    let a = Analysis { p, index, defs };
    // Every loop's blocks (by header, over all its back edges), to leave
    // out nested loops.
    let mut loops: Vec<(usize, HashSet<usize>)> = Vec::new();
    for &h in &order {
        let mut body = HashSet::new();
        for &q in &p.blocks[h].preds {
            if a.reached(q) && a.index[h] <= a.index[q] {
                body.extend(a.body(h, q));
            }
        }
        if !body.is_empty() {
            loops.push((h, body));
        }
    }
    let nested = |h: usize| {
        let Some((_, mine)) = loops.iter().find(|(x, _)| *x == h) else { return true };
        loops
            .iter()
            .any(|(other, theirs)| *other != h && (mine.contains(other) || theirs.contains(&h)))
    };
    let mut out = HashMap::new();
    for &h in &order {
        if let Some(t) = a.trips(h)
            && !nested(h)
        {
            out.insert(h, t);
        }
    }
    out
}

struct Analysis<'a> {
    p: &'a Program,
    /// Position in reverse postorder (unreachable: `usize::MAX`).
    index: Vec<usize>,
    defs: HashMap<Value, Def>,
}

/// An SGPR operand's register code: s0-s105 only (no VCC, M0, EXEC).
fn sgpr(op: &Operand) -> Option<u8> {
    match *op {
        Operand::Scalar { code, dwords: 1 } if code < VCC => Some(code),
        _ => None,
    }
}

/// A constant operand's 32 bits: an inline constant or a literal.
fn constant(op: &Operand) -> Option<u32> {
    match *op {
        Operand::Const(c) => crate::resource::inline(c),
        Operand::Literal(x) => Some(x),
        _ => None,
    }
}

fn sext16(imm: Option<u16>) -> Option<u32> {
    Some(i32::from(imm? as i16) as u32)
}

/// `a <op> b` as `s_cmp_<op>_<ty>` sets SCC.
fn holds(op: &str, signed: bool, a: u32, b: u32) -> Option<bool> {
    let (sa, sb) = (a as i32, b as i32);
    Some(match op {
        "eq" => a == b,
        "lg" => a != b,
        "gt" if signed => sa > sb,
        "ge" if signed => sa >= sb,
        "lt" if signed => sa < sb,
        "le" if signed => sa <= sb,
        "gt" => a > b,
        "ge" => a >= b,
        "lt" => a < b,
        "le" => a <= b,
        _ => return None,
    })
}

/// The compare the same with its operands swapped.
fn swapped(op: &'static str) -> &'static str {
    match op {
        "gt" => "lt",
        "ge" => "le",
        "lt" => "gt",
        "le" => "ge",
        o => o,
    }
}

impl Analysis<'_> {
    fn reached(&self, b: usize) -> bool {
        self.index[b] != usize::MAX
    }

    fn trips(&self, h: usize) -> Option<Trips> {
        let blocks = &self.p.blocks;
        let preds = &blocks[h].preds;
        let back: Vec<usize> = preds
            .iter()
            .copied()
            .filter(|&q| self.reached(q) && self.index[h] <= self.index[q])
            .collect();
        // One back edge (a latch branching back on both sides is two).
        let [latch] = back[..] else { return None };
        let crate::ir::Exit::Branch { taken, not_taken } = blocks[latch].exit else {
            return None;
        };
        if (taken == h) == (not_taken == h) {
            return None;
        }
        let branch = blocks[latch].insts.last()?;
        let on_one = match branch.name() {
            "s_cbranch_scc1" => true,
            "s_cbranch_scc0" => false,
            _ => return None,
        };
        // The loop goes on while SCC is `more`.
        let more = on_one == (taken == h);
        let body = self.body(h, latch);
        let scc = branch.read(Reg::Scc)?;
        let (op, signed, counter, bound) = self.compare(scc)?;
        let (phi, offset) = self.offset(counter, h, &body, &mut HashSet::new())?;
        let Def::Phi(ph, pi) = self.defs[&phi] else { return None };
        debug_assert_eq!(ph, h);
        let header_phi = &blocks[h].phis[pi];
        if !matches!(header_phi.reg, Reg::S(c) if c < VCC) {
            return None;
        }
        let at = preds.iter().position(|&q| q == latch)?;
        let (again, step) = self.offset(header_phi.args[at], h, &body, &mut HashSet::new())?;
        if again != phi || step == 0 {
            return None;
        }
        let mut start = None;
        for (&q, &arg) in preds.iter().zip(&header_phi.args) {
            if q == latch || !self.reached(q) {
                continue;
            }
            let k = self.constant_value(arg, &mut HashSet::new())?;
            if start.is_some_and(|s| s != k) {
                return None;
            }
            start = Some(k);
        }
        let start = start?;
        // Trip `n` (from 0) compares start + n * step + offset.
        let mut counter = start;
        for n in 0..TRIP_CEILING - 1 {
            if holds(op, signed, counter.wrapping_add(offset), bound)? != more {
                return Some(Trips { latch, count: n + 1 });
            }
            counter = counter.wrapping_add(step);
        }
        None
    }

    /// The loop's blocks: those reaching `latch` without passing `h`, and `h`.
    fn body(&self, h: usize, latch: usize) -> HashSet<usize> {
        let mut body = HashSet::from([h]);
        let mut work = vec![latch];
        while let Some(b) = work.pop() {
            if body.insert(b) {
                work.extend(self.p.blocks[b].preds.iter().copied().filter(|&q| self.reached(q)));
            }
        }
        body
    }

    /// The compare that set `scc`: its operation, whether signed, the SGPR
    /// value it reads and the constant it compares that with (on the right).
    fn compare(&self, scc: Value) -> Option<(&'static str, bool, Value, u32)> {
        let Def::Inst(b, i) = *self.defs.get(&scc)? else { return None };
        let inst = &self.p.blocks[b].insts[i];
        let Fields::Sop { src, imm, .. } = &inst.fields else { return None };
        let name = inst.name();
        let (rest, k) = if let Some(rest) = name.strip_prefix("s_cmpk_") {
            (rest, true)
        } else {
            (name.strip_prefix("s_cmp_")?, false)
        };
        let (op, ty) = rest.split_once('_')?;
        let signed = match ty {
            "i32" => true,
            "u32" => false,
            _ => return None,
        };
        let (op, code, bound) = if k {
            // SOPK: an i32 compare's immediate sign-extends, a u32's not.
            let bound = if signed { sext16(*imm)? } else { u32::from((*imm)?) };
            (op, sgpr(src.first()?)?, bound)
        } else {
            match src[..] {
                [ref a, ref b] => match (sgpr(a), constant(b), constant(a), sgpr(b)) {
                    (Some(c), Some(k), ..) => (op, c, k),
                    (.., Some(k), Some(c)) => (swapped(op), c, k),
                    _ => return None,
                },
                _ => return None,
            }
        };
        Some((op, signed, inst.read(Reg::S(code))?, bound))
    }

    /// `v` as a phi of header `h` plus a constant (wrapping), when every
    /// definition between them is in `body` and is a copy or a constant
    /// step of one SGPR; a join inside the body must give the same on
    /// every side.
    fn offset(
        &self,
        v: Value,
        h: usize,
        body: &HashSet<usize>,
        seen: &mut HashSet<Value>,
    ) -> Option<(Value, u32)> {
        if !seen.insert(v) {
            return None;
        }
        match *self.defs.get(&v)? {
            Def::Phi(b, _) if b == h => Some((v, 0)),
            Def::Phi(b, i) => {
                if !body.contains(&b) {
                    return None;
                }
                let block = &self.p.blocks[b];
                let mut same = None;
                for (&q, &arg) in block.preds.iter().zip(&block.phis[i].args) {
                    if !self.reached(q) {
                        continue;
                    }
                    let o = self.offset(arg, h, body, &mut seen.clone())?;
                    if same.is_some_and(|s| s != o) {
                        return None;
                    }
                    same = Some(o);
                }
                same
            }
            Def::Inst(b, i) => {
                if !body.contains(&b) {
                    return None;
                }
                let inst = &self.p.blocks[b].insts[i];
                let Fields::Sop { dst, src, imm } = &inst.fields else { return None };
                let dst = sgpr(dst.as_ref()?)?;
                if inst.write(Reg::S(dst)) != Some(v) {
                    return None;
                }
                let from = |code: u8| inst.read(Reg::S(code));
                let (from, step) = match (inst.name(), &src[..]) {
                    ("s_mov_b32", [a]) => (from(sgpr(a)?)?, 0),
                    ("s_addk_i32", []) => (from(dst)?, sext16(*imm)?),
                    ("s_add_i32" | "s_add_u32", [a, b]) => match (sgpr(a), constant(b), constant(a), sgpr(b)) {
                        (Some(c), Some(k), ..) | (.., Some(k), Some(c)) => (from(c)?, k),
                        _ => return None,
                    },
                    ("s_sub_i32" | "s_sub_u32", [a, b]) => (from(sgpr(a)?)?, constant(b)?.wrapping_neg()),
                    _ => return None,
                };
                let (phi, o) = self.offset(from, h, body, seen)?;
                Some((phi, o.wrapping_add(step)))
            }
        }
    }

    /// `v` as a constant the code moved into an SGPR (through copies, and
    /// joins that give the same on every side).
    fn constant_value(&self, v: Value, seen: &mut HashSet<Value>) -> Option<u32> {
        if !seen.insert(v) {
            return None;
        }
        match *self.defs.get(&v)? {
            Def::Phi(b, i) => {
                let block = &self.p.blocks[b];
                let mut same = None;
                for (&q, &arg) in block.preds.iter().zip(&block.phis[i].args) {
                    if !self.reached(q) {
                        continue;
                    }
                    let k = self.constant_value(arg, &mut seen.clone())?;
                    if same.is_some_and(|s| s != k) {
                        return None;
                    }
                    same = Some(k);
                }
                same
            }
            Def::Inst(b, i) => {
                let inst = &self.p.blocks[b].insts[i];
                let Fields::Sop { dst, src, imm } = &inst.fields else { return None };
                let dst = sgpr(dst.as_ref()?)?;
                if inst.write(Reg::S(dst)) != Some(v) {
                    return None;
                }
                match (inst.name(), &src[..]) {
                    ("s_movk_i32", []) => sext16(*imm),
                    ("s_mov_b32", [a]) => match sgpr(a) {
                        Some(c) => self.constant_value(inst.read(Reg::S(c))?, seen),
                        None => constant(a),
                    },
                    _ => None,
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{TRIP_CEILING, Trips, known_trips};

    const S_ENDPGM: u32 = 0xBF81_0000;

    /// SOP2 `op sdst, src0, src1` (operand codes: 0-105 SGPRs, 128-208
    /// inline integers).
    const fn sop2(op: u32, sdst: u32, src0: u32, src1: u32) -> u32 {
        0x8000_0000 | op << 23 | sdst << 16 | src1 << 8 | src0
    }
    const fn s_add_i32(d: u32, a: u32, b: u32) -> u32 {
        sop2(0x02, d, a, b)
    }
    /// SOP1 `s_mov_b32 sdst, src0`.
    const fn s_mov_b32(d: u32, s: u32) -> u32 {
        0xBE80_0300 | d << 16 | s
    }
    /// SOPK `op sdst, simm16`.
    const fn sopk(op: u32, d: u32, imm: u16) -> u32 {
        0xB000_0000 | op << 23 | d << 16 | imm as u32
    }
    const fn s_cmpk_eq_i32(s: u32, imm: u16) -> u32 {
        sopk(0x03, s, imm)
    }
    /// SOPP `s_cbranch_scc0`/`scc1` to the word at `to` from the one at `at`.
    const fn cbranch(scc1: bool, at: usize, to: usize) -> u32 {
        let off = (to as i32 - at as i32 - 1) as u16;
        0xBF80_0000 | (if scc1 { 0x05 } else { 0x04 }) << 16 | off as u32
    }

    fn trips(words: &[u32]) -> Vec<Trips> {
        let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let p = crate::ir::build(&code, false, 8).unwrap();
        let mut t: Vec<_> = known_trips(&p).into_values().collect();
        t.sort_by_key(|t| t.latch);
        t
    }

    /// The envbrdf shape: s2 from 0, four steps of 1, out at 0x400.
    fn unrolled(steps: usize) -> Vec<u32> {
        let mut w = vec![s_mov_b32(2, 128)];
        w.extend(std::iter::repeat_n(s_add_i32(2, 2, 129), steps));
        w.push(s_cmpk_eq_i32(2, 0x400));
        let at = w.len();
        w.push(cbranch(false, at, 1));
        w.push(S_ENDPGM);
        w
    }

    #[test]
    fn a_counted_loop_unrolled_by_four_makes_256_trips() {
        let t = trips(&unrolled(4));
        assert_eq!(t.len(), 1, "{t:?}");
        assert_eq!(t[0].count, 256);
        assert_eq!(trips(&unrolled(2))[0].count, 512);
        assert_eq!(trips(&unrolled(1))[0].count, 1024);
    }

    /// The second loop's shape: s1 counts through s0, and s0 is also a
    /// temporary (`s_brev_b32 s0, s1`) before it is recomputed from s1.
    #[test]
    fn a_counter_copied_through_another_sgpr_is_followed() {
        let brev = 0xBE80_0B01; // s_brev_b32 s0, s1
        let w = [
            s_mov_b32(1, 128),
            brev,
            s_add_i32(0, 1, 129),
            s_add_i32(0, 0, 129),
            s_add_i32(0, 0, 129),
            s_add_i32(1, 0, 129),
            s_cmpk_eq_i32(1, 0x400),
            cbranch(false, 7, 1),
            S_ENDPGM,
        ];
        assert_eq!(trips(&w)[0].count, 256);
        // s0 still holds the reversed bits when s1 is set from it: no
        // count.
        let w = [
            s_mov_b32(1, 128),
            s_add_i32(0, 1, 129),
            brev,
            s_add_i32(1, 0, 129),
            s_cmpk_eq_i32(1, 0x400),
            cbranch(false, 5, 1),
            S_ENDPGM,
        ];
        assert!(trips(&w).is_empty());
    }

    /// Nested loops keep the cap, whichever of them has the known count:
    /// their limits would multiply. Two loops one after the other (the
    /// envbrdf shader's three) each run their count.
    #[test]
    fn nested_loops_keep_the_cap_and_loops_in_sequence_do_not() {
        let cmp_s2_s3 = 0xBF06_0302; // s_cmp_eq_u32 s2, s3 (s3 an input)
        // A known outer count (s4: 1,024) around a loop the data ends.
        let w = [
            s_mov_b32(4, 128),
            s_mov_b32(2, 128),
            s_add_i32(2, 2, 129),
            cmp_s2_s3,
            cbranch(false, 4, 2),
            s_add_i32(4, 4, 129),
            s_cmpk_eq_i32(4, 0x400),
            cbranch(false, 7, 1),
            S_ENDPGM,
        ];
        assert!(trips(&w).is_empty(), "{:?}", trips(&w));
        // A known inner count (s2: 1,024) inside a loop the data steps.
        let w = [
            s_mov_b32(4, 128),
            s_mov_b32(2, 128),
            s_add_i32(2, 2, 129),
            s_cmpk_eq_i32(2, 0x400),
            cbranch(false, 4, 2),
            s_add_i32(4, 4, 3),
            s_cmpk_eq_i32(4, 0x400),
            cbranch(false, 7, 1),
            S_ENDPGM,
        ];
        assert!(trips(&w).is_empty(), "{:?}", trips(&w));
        // Two loops in sequence: 256 and 512 trips.
        let w = [
            s_mov_b32(2, 128),
            s_add_i32(2, 2, 129),
            s_add_i32(2, 2, 129),
            s_add_i32(2, 2, 129),
            s_add_i32(2, 2, 129),
            s_cmpk_eq_i32(2, 0x400),
            cbranch(false, 6, 1),
            s_mov_b32(5, 128),
            s_add_i32(5, 5, 129),
            s_add_i32(5, 5, 129),
            s_cmpk_eq_i32(5, 0x400),
            cbranch(false, 11, 8),
            S_ENDPGM,
        ];
        let counts: Vec<u32> = trips(&w).iter().map(|t| t.count).collect();
        assert_eq!(counts, [256, 512]);
    }

    /// A count read from data, a step read from data, a start read from
    /// data, or a count past the ceiling: no known count.
    #[test]
    fn counts_that_depend_on_data_are_not_known() {
        // s_cmp_eq_u32 s2, s3 (s3 an input).
        let w = [
            s_mov_b32(2, 128),
            s_add_i32(2, 2, 129),
            0xBF06_0302,
            cbranch(false, 3, 1),
            S_ENDPGM,
        ];
        assert!(trips(&w).is_empty());
        // s_add_i32 s2, s2, s3.
        let w = [
            s_mov_b32(2, 128),
            s_add_i32(2, 2, 3),
            s_cmpk_eq_i32(2, 0x400),
            cbranch(false, 3, 1),
            S_ENDPGM,
        ];
        assert!(trips(&w).is_empty());
        // s_mov_b32 s2, s3.
        let w = [
            s_mov_b32(2, 3),
            s_add_i32(2, 2, 129),
            s_cmpk_eq_i32(2, 0x400),
            cbranch(false, 3, 1),
            S_ENDPGM,
        ];
        assert!(trips(&w).is_empty());
        // Out at 0x8000 (sign-extended: -32768) by steps of 1: four
        // billion trips round.
        let w = [
            s_mov_b32(2, 128),
            s_add_i32(2, 2, 129),
            s_cmpk_eq_i32(2, 0x8000),
            cbranch(false, 3, 1),
            S_ENDPGM,
        ];
        assert!(trips(&w).is_empty());
    }

    /// `s_cbranch_scc1` on "below": goes on while s2 < 100 (signed),
    /// stepping by 3 from -2: trips at -2, 1, ... 97, then 100 leaves.
    #[test]
    fn a_less_than_loop_counts_its_trips() {
        let s_cmp_lt_i32 = 0xBF04_0000 | 0xFF << 8 | 2; // s_cmp_lt_i32 s2, 100 (literal)
        let w = [
            s_mov_b32(2, 194), // -2
            s_add_i32(2, 2, 131),
            s_cmp_lt_i32,
            100,
            cbranch(true, 4, 1),
            S_ENDPGM,
        ];
        // Compared after the step: -2 + 3n + 3 < 100 holds for n up to 32.
        assert_eq!(trips(&w)[0].count, 34);
        assert!(trips(&w)[0].count < TRIP_CEILING);
    }
}
