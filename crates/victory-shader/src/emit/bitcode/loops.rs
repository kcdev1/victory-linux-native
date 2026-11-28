//! The loop shape the host's DXIL to SPIR-V translation takes: every loop
//! header entered back by one edge, from a block that goes back to no other
//! header.
//!
//! dxil-spirv (vkd3d-proton) records one back edge per block and one per
//! header (`CFGStructurizer::visit`: "only support one back edge. DXIL
//! seems to obey this", an assertion compiled out of release builds). A
//! second back edge stays among the forward edges, so its forward graph has
//! a cycle, and `LoopMergeTracer::trace_from_parent` recurses round it
//! without end: the stack overflow that ended the first run of this
//! translator on Linux, on a pipeline worker, in InstanceCulling's
//! `CS_Prop_BatchNoCull` (fdd56d97a806bcca), whose header had two latches.
//! DXC's output always has one latch per loop (LLVM's loop simplification);
//! ours gets one here: the back edges of such a header go to a new block
//! that alone branches back, its phis taking the values the latches gave.
//!
//! A control flow that is not reducible (a cycle entered other than through
//! a block that dominates it) has no such fix; it is counted, and the
//! caller refuses the shader.

use super::{Module, Op, Term, V, successors};

/// What [`Module::single_latches`] found and did.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Latches {
    /// Loop headers given a latch of their own.
    pub(crate) made: u32,
    /// Back edges to blocks that do not dominate their source.
    pub(crate) irreducible: u32,
}

impl Module {
    /// The successors of each block, by its terminator.
    fn succ_lists(&self) -> Vec<Vec<usize>> {
        self.blocks
            .iter()
            .map(|b| {
                let mut s: Vec<usize> = successors(b.term).iter().copied().collect();
                s.dedup();
                s
            })
            .collect()
    }

    /// Back edges `(from, to)` of a depth-first walk from the entry that
    /// takes successors in terminator order (as dxil-spirv's does), and the
    /// blocks it reached.
    fn back_edges(&self, succ: &[Vec<usize>]) -> (Vec<(usize, usize)>, Vec<bool>) {
        let n = self.blocks.len();
        let mut state = vec![0u8; n]; // 0 new, 1 on the stack, 2 done
        let mut back = Vec::new();
        if n == 0 {
            return (back, Vec::new());
        }
        // Iterative: (block, next successor to look at).
        let mut stack = vec![(0usize, 0usize)];
        state[0] = 1;
        while let Some(&mut (b, ref mut next)) = stack.last_mut() {
            if let Some(&s) = succ[b].get(*next) {
                *next += 1;
                match state[s] {
                    0 => {
                        state[s] = 1;
                        stack.push((s, 0));
                    }
                    1 => back.push((b, s)),
                    _ => {}
                }
            } else {
                state[b] = 2;
                stack.pop();
            }
        }
        (back, state.iter().map(|&s| s != 0).collect())
    }

    /// Immediate dominators of the reached blocks (Cooper, Harvey and
    /// Kennedy), `usize::MAX` for the others; the entry is its own.
    fn dominators(succ: &[Vec<usize>], reached: &[bool]) -> Vec<usize> {
        let n = succ.len();
        // Reverse post order, iteratively.
        let mut order = Vec::with_capacity(n);
        let mut seen = vec![false; n];
        let mut stack = vec![(0usize, 0usize)];
        seen[0] = true;
        while let Some(&mut (b, ref mut next)) = stack.last_mut() {
            if let Some(&s) = succ[b].get(*next) {
                *next += 1;
                if !seen[s] {
                    seen[s] = true;
                    stack.push((s, 0));
                }
            } else {
                order.push(b);
                stack.pop();
            }
        }
        order.reverse();
        let mut rank = vec![usize::MAX; n];
        for (i, &b) in order.iter().enumerate() {
            rank[b] = i;
        }
        let mut preds = vec![Vec::new(); n];
        for (b, s) in succ.iter().enumerate() {
            if reached[b] {
                for &t in s {
                    preds[t].push(b);
                }
            }
        }
        let mut idom = vec![usize::MAX; n];
        idom[0] = 0;
        let mut changed = true;
        while changed {
            changed = false;
            for &b in &order[1..] {
                let mut new = usize::MAX;
                for &p in &preds[b] {
                    if idom[p] == usize::MAX {
                        continue;
                    }
                    new = if new == usize::MAX {
                        p
                    } else {
                        let (mut x, mut y) = (p, new);
                        while x != y {
                            while rank[x] > rank[y] {
                                x = idom[x];
                            }
                            while rank[y] > rank[x] {
                                y = idom[y];
                            }
                        }
                        x
                    };
                }
                if new != idom[b] {
                    idom[b] = new;
                    changed = true;
                }
            }
        }
        idom
    }

    /// Gives every loop header with more than one back edge, or with one
    /// from a block that has another, a latch of its own (see the module's
    /// notes); counts back edges that make the flow irreducible.
    pub(crate) fn single_latches(&mut self) -> Latches {
        let mut found = Latches::default();
        let succ = self.succ_lists();
        let (back, reached) = self.back_edges(&succ);
        if back.is_empty() {
            return found;
        }
        let idom = Self::dominators(&succ, &reached);
        let dominates = |a: usize, mut b: usize| loop {
            if a == b {
                return true;
            }
            if b == 0 || idom[b] == usize::MAX {
                return false;
            }
            b = idom[b];
        };
        found.irreducible = back.iter().filter(|&&(from, to)| !dominates(to, from)).count() as u32;
        let mut back_out = vec![0u32; self.blocks.len()];
        for &(from, _) in &back {
            back_out[from] += 1;
        }
        let mut headers: Vec<usize> = back.iter().map(|&(_, to)| to).collect();
        headers.sort_unstable();
        headers.dedup();
        for header in headers {
            let latches: Vec<usize> = back.iter().filter(|e| e.1 == header).map(|e| e.0).collect();
            if latches.len() == 1 && back_out[latches[0]] == 1 {
                continue;
            }
            let latch = self.new_block();
            // The header's phis: what the latches gave goes through phis of
            // the new block.
            let phis = self.blocks[header].phis.clone();
            for phi in phis {
                let ty = self.insts[phi as usize].ty;
                let Op::Phi(incoming) = &self.insts[phi as usize].op else {
                    continue;
                };
                let (through, kept): (Vec<_>, Vec<_>) =
                    incoming.iter().copied().partition(|(_, from)| latches.contains(from));
                let merged = self.phi(latch, ty);
                self.set_phi(merged, through);
                let mut kept = kept;
                kept.push((merged, latch));
                self.set_phi(V::Inst(phi), kept);
            }
            for &from in &latches {
                let retarget = |t: usize| if t == header { latch } else { t };
                self.blocks[from].term = match self.blocks[from].term {
                    Some(Term::Br(t)) => Some(Term::Br(retarget(t))),
                    Some(Term::CondBr(c, t, f)) => Some(Term::CondBr(c, retarget(t), retarget(f))),
                    other => other,
                };
            }
            self.terminate(latch, Term::Br(header));
            found.made += 1;
        }
        found
    }

    /// Debugging: each block's successors and back edges, a line each.
    pub(crate) fn cfg_text(&self) -> String {
        let succ = self.succ_lists();
        let (back, reached) = self.back_edges(&succ);
        let mut out = String::new();
        for (b, s) in succ.iter().enumerate() {
            let backs: Vec<usize> = back.iter().filter(|e| e.0 == b).map(|e| e.1).collect();
            out.push_str(&format!("{b}{} -> {s:?} back {backs:?}\n", if reached[b] { "" } else { " (unreached)" }));
        }
        out
    }

    /// For tests: whether every reached loop header has one back edge,
    /// from a block with no other.
    #[cfg(test)]
    pub(crate) fn latches_single(&self) -> bool {
        let succ = self.succ_lists();
        let (back, _) = self.back_edges(&succ);
        let mut into = std::collections::HashMap::new();
        let mut out = std::collections::HashMap::new();
        for &(from, to) in &back {
            *into.entry(to).or_insert(0) += 1;
            *out.entry(from).or_insert(0) += 1;
        }
        into.values().all(|&n| n == 1) && out.values().all(|&n| n == 1)
    }
}

#[cfg(test)]
mod tests {
    use super::super::{Bin, pred};
    use super::*;

    /// A loop whose header has two latches (a `continue` from the middle
    /// and the end of the body) gets one; the header's phi takes the
    /// latch's, which takes the two values.
    #[test]
    fn two_latches_become_one() {
        let mut m = Module::default();
        let i32t = m.int(32);
        let (entry, header, mid, end, exit) =
            (m.new_block(), m.new_block(), m.new_block(), m.new_block(), m.new_block());
        let zero = m.i32(0);
        let one = m.i32(1);
        m.terminate(entry, Term::Br(header));
        let x = m.phi(header, i32t);
        let a = m.bin(header, Bin::Add, x, one);
        let c = m.cmp(header, pred::IULT, a, one);
        m.terminate(header, Term::CondBr(c, mid, exit));
        let b = m.bin(mid, Bin::Add, a, one);
        let c2 = m.cmp(mid, pred::EQ, b, zero);
        // `continue` from the middle, else on to the end, which also goes back.
        m.terminate(mid, Term::CondBr(c2, header, end));
        m.terminate(end, Term::Br(header));
        m.terminate(exit, Term::Ret);
        m.set_phi(x, vec![(zero, entry), (b, mid), (a, end)]);
        assert!(!m.latches_single());
        let found = m.single_latches();
        assert_eq!(found, Latches { made: 1, irreducible: 0 });
        assert!(m.latches_single());
        let latch = m.blocks.len() - 1;
        assert!(matches!(m.blocks[latch].term, Some(Term::Br(h)) if h == header));
        let V::Inst(xi) = x else { unreachable!() };
        let Op::Phi(incoming) = &m.insts[xi as usize].op else { unreachable!() };
        assert_eq!(incoming.len(), 2);
        assert!(incoming.contains(&(zero, entry)));
        let &(merged, from) = incoming.iter().find(|e| e.1 == latch).unwrap();
        assert_eq!(from, latch);
        let V::Inst(mi) = merged else { unreachable!() };
        let Op::Phi(through) = &m.insts[mi as usize].op else { unreachable!() };
        assert_eq!(through, &vec![(b, mid), (a, end)]);
        // Again: nothing left to do.
        assert_eq!(m.single_latches(), Latches::default());
    }

    /// A block that goes back to two headers (an inner loop's end that also
    /// continues the outer one) goes back to each through a latch.
    #[test]
    fn a_block_back_to_two_headers_goes_through_latches() {
        let mut m = Module::default();
        let (entry, outer, inner, tail, exit) =
            (m.new_block(), m.new_block(), m.new_block(), m.new_block(), m.new_block());
        let t = m.bool(true);
        m.terminate(entry, Term::Br(outer));
        m.terminate(outer, Term::Br(inner));
        m.terminate(inner, Term::Br(tail));
        m.terminate(tail, Term::CondBr(t, inner, outer));
        m.terminate(exit, Term::Ret);
        assert!(!m.latches_single());
        let found = m.single_latches();
        assert_eq!(found.irreducible, 0);
        assert!(m.latches_single());
    }

    /// A cycle entered at two blocks is irreducible: counted, not changed.
    #[test]
    fn an_irreducible_cycle_is_counted() {
        let mut m = Module::default();
        let (entry, a, b) = (m.new_block(), m.new_block(), m.new_block());
        let t = m.bool(true);
        m.terminate(entry, Term::CondBr(t, a, b));
        m.terminate(a, Term::Br(b));
        m.terminate(b, Term::Br(a));
        assert_eq!(m.single_latches().irreducible, 1);
    }
}
