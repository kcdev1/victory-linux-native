//! Tests only: `main` of a module run by one wave of lanes, so a program
//! of ours that uses wave operations can be checked against its CPU model.
//!
//! Each lane runs on its own up to its next wave operation (or its end);
//! then every lane still running must be at that same operation, which is
//! done for them together, and they go on. So a wave operation reached by
//! only some of the running lanes (one in a branch the others skipped) is
//! a panic: the programs this checks keep them where every running lane
//! is. Lanes run one after the other in lane order between wave
//! operations, so what a lane does alone in a branch (an atomic loop) is
//! done before the others go on. A caller that runs several waves can
//! interleave them a step at a time ([`Wave::step`]).
//!
//! A wave made [`Wave::apart`] is one whose lanes never meet again: lanes
//! that took a branch otherwise are parts of their own from there on, each
//! doing its wave operations alone, with a first lane of its own (what a
//! program must stay safe under where a driver does not bring them back
//! together).

use super::{Bin, Cast, Const, Module, Op, Term, TypeDef, V, pred};

/// A value: an integer, masked to its width, or the fields of a struct.
pub(crate) type Val = Vec<u64>;

/// What the lanes' `dx.op` calls do, except the wave operations, handle
/// creation and annotation, which [`Wave`] does itself.
pub(crate) trait Calls {
    /// The call `dx.op.<name>` of lane `lane`, its arguments with the
    /// opcode first: its result's fields (none for `void`).
    fn call(&mut self, lane: usize, name: &str, args: &[Val]) -> Val;
}

struct Lane {
    vals: Vec<Option<Val>>,
    block: usize,
    from: usize,
    /// The next instruction of the block's body; at a wave operation
    /// while the lane waits for the others.
    at: usize,
    /// Whether the block's joins were taken.
    entered: bool,
    /// The way it took at each branch ([`Wave::apart`] only).
    path: Vec<bool>,
    done: bool,
    steps: usize,
}

/// One wave of `lanes` lanes running `main` of a module.
pub(crate) struct Wave {
    lanes: Vec<Lane>,
    apart: bool,
}

fn mask(bits: u32) -> u64 {
    if bits >= 64 { u64::MAX } else { (1 << bits) - 1 }
}

impl Wave {
    pub(crate) fn new(m: &Module, lanes: usize) -> Wave {
        let lanes = (0..lanes)
            .map(|_| Lane {
                vals: vec![None; m.insts.len()],
                block: 0,
                from: usize::MAX,
                at: 0,
                entered: false,
                path: Vec::new(),
                done: false,
                steps: 0,
            })
            .collect();
        Wave { lanes, apart: false }
    }

    /// [`Wave::new`], its lanes never meeting again once they took a
    /// branch otherwise: each part does its wave operations alone.
    pub(crate) fn apart(m: &Module, lanes: usize) -> Wave {
        Wave { apart: true, ..Wave::new(m, lanes) }
    }

    /// Runs the wave to its end.
    pub(crate) fn run(&mut self, m: &Module, calls: &mut dyn Calls) {
        while !self.step(m, calls) {}
    }

    /// Runs each lane still running up to its next wave operation or its
    /// end, then that operation for all of them (for each part apart):
    /// whether the wave ended.
    pub(crate) fn step(&mut self, m: &Module, calls: &mut dyn Calls) -> bool {
        for n in 0..self.lanes.len() {
            run_lane(m, &mut self.lanes[n], n, self.apart, calls);
        }
        let live: Vec<usize> = (0..self.lanes.len()).filter(|&n| !self.lanes[n].done).collect();
        if live.is_empty() {
            return true;
        }
        let mut parts: Vec<Vec<usize>> = Vec::new();
        for n in live {
            match parts.iter_mut().find(|p| self.lanes[p[0]].path == self.lanes[n].path) {
                Some(part) => part.push(n),
                None => parts.push(vec![n]),
            }
        }
        for part in parts {
            self.together(m, &part);
        }
        false
    }

    /// The wave operation the lanes `live` (running, in lane order) are at,
    /// for them together.
    fn together(&mut self, m: &Module, live: &[usize]) {
        let first = live[0];
        let inst = |l: &Lane| m.blocks[l.block].body[l.at];
        let at = inst(&self.lanes[first]);
        for &n in live {
            assert_eq!(inst(&self.lanes[n]), at, "lane {n} is at another wave operation than lane {first}: one only some lanes reach");
        }
        let Op::Call(f, args) = &m.insts[at as usize].op else { unreachable!() };
        let name = m.funcs[*f as usize].name.strip_prefix("dx.op.").expect("a dx.op");
        let arg = |l: &Lane, k: usize| eval(m, l, args[k])[0];
        let values: Vec<u64> = if args.len() > 1 { live.iter().map(|&n| arg(&self.lanes[n], 1)).collect() } else { Vec::new() };
        let unsigned = |op_at: usize| -> (u64, bool) {
            let l = &self.lanes[first];
            (arg(l, op_at), arg(l, op_at + 1) & 0xff == 1)
        };
        let fold = |op: u64, unsigned: bool, xs: &[u64]| -> u64 {
            let s = |x: u64| x as u32 as i32;
            xs.iter().copied().reduce(|a, b| match (op, unsigned) {
                (0, _) => a.wrapping_add(b),
                (1, _) => a.wrapping_mul(b),
                (2, true) => a.min(b),
                (3, true) => a.max(b),
                (2, false) => s(a).min(s(b)) as u32 as u64,
                (3, false) => s(a).max(s(b)) as u32 as u64,
                _ => panic!("wave operation kind {op}"),
            })
            .unwrap_or(if op == 1 { 1 } else { 0 })
                & 0xffff_ffff
        };
        let results: Vec<u64> = match name {
            "waveIsFirstLane" => live.iter().map(|&n| u64::from(n == first)).collect(),
            "waveReadLaneFirst.i32" => vec![values[0]; live.len()],
            "waveActiveOp.i32" => {
                let (op, u) = unsigned(2);
                vec![fold(op, u, &values); live.len()]
            }
            "wavePrefixOp.i32" => {
                let (op, u) = unsigned(2);
                assert!(op <= 1, "a prefix of a sum or a product");
                (0..live.len()).map(|k| fold(op, u, &values[..k])).collect()
            }
            other => panic!("wave operation {other}"),
        };
        for (&n, r) in live.iter().zip(results) {
            let l = &mut self.lanes[n];
            l.vals[at as usize] = Some(vec![r]);
            l.at += 1;
        }
    }
}

fn int_bits(m: &Module, ty: super::Ty) -> Option<u32> {
    match m.types[ty.0 as usize] {
        TypeDef::Int(bits) => Some(bits),
        _ => None,
    }
}

fn constant(m: &Module, c: u32) -> Val {
    let (ty, value) = &m.consts[c as usize];
    match value {
        Const::Int(x) => vec![*x as u64 & mask(int_bits(m, *ty).expect("an integer"))],
        Const::Float(bits) => vec![u64::from(*bits)],
        Const::Undef => vec![0],
        Const::Aggregate(fields) => fields.iter().flat_map(|&f| constant(m, f)).collect(),
    }
}

fn eval(m: &Module, l: &Lane, v: V) -> Val {
    match v {
        V::Inst(i) => l.vals[i as usize].clone().unwrap_or_else(|| panic!("instruction {i} used before it ran")),
        V::Const(c) => constant(m, c),
        _ => panic!("a global or function as a value"),
    }
}

/// Whether `dx.op.<name>` is a wave operation [`Wave::step`] does.
fn across(name: &str) -> bool {
    name.starts_with("wave") && name != "waveGetLaneIndex"
}

fn run_lane(m: &Module, l: &mut Lane, lane: usize, apart: bool, calls: &mut dyn Calls) {
    while !l.done {
        let blk = &m.blocks[l.block];
        if !l.entered {
            let joined: Vec<(u32, Val)> = blk
                .phis
                .iter()
                .map(|&p| {
                    let Op::Phi(incoming) = &m.insts[p as usize].op else { panic!("a join") };
                    let v = incoming.iter().find(|x| x.1 == l.from).unwrap_or_else(|| panic!("no value for the edge from {}", l.from));
                    (p, eval(m, l, v.0))
                })
                .collect();
            for (p, x) in joined {
                l.vals[p as usize] = Some(x);
            }
            l.entered = true;
            l.at = 0;
        }
        while l.at < blk.body.len() {
            let i = blk.body[l.at];
            let inst = &m.insts[i as usize];
            l.steps += 1;
            assert!(l.steps < 1_000_000, "lane {lane} still running");
            let bits = int_bits(m, inst.ty);
            let r: Val = match &inst.op {
                Op::Bin(op, x, y) => {
                    let bits = bits.expect("integer arithmetic");
                    let (x, y) = (eval(m, l, *x)[0], eval(m, l, *y)[0]);
                    let r = match op {
                        Bin::Add => x.wrapping_add(y),
                        Bin::Sub => x.wrapping_sub(y),
                        Bin::Mul => x.wrapping_mul(y),
                        Bin::UDiv => {
                            assert_ne!(y, 0, "a division by zero");
                            x / y
                        }
                        Bin::URem => {
                            assert_ne!(y, 0, "a division by zero");
                            x % y
                        }
                        Bin::And => x & y,
                        Bin::Or => x | y,
                        Bin::Xor => x ^ y,
                        Bin::Shl | Bin::LShr => {
                            assert!(y < u64::from(bits), "a shift by {y} of {bits} bits");
                            if *op == Bin::Shl { x << y } else { x >> y }
                        }
                        _ => panic!("{op:?}"),
                    };
                    vec![r & mask(bits)]
                }
                Op::Cmp(p, x, y) => {
                    let (x, y) = (eval(m, l, *x)[0], eval(m, l, *y)[0]);
                    let holds = match *p {
                        pred::EQ => x == y,
                        pred::NE => x != y,
                        pred::IUGT => x > y,
                        pred::IUGE => x >= y,
                        pred::IULT => x < y,
                        pred::IULE => x <= y,
                        p => panic!("predicate {p}"),
                    };
                    vec![u64::from(holds)]
                }
                Op::Select(c, t, f) => {
                    if eval(m, l, *c)[0] != 0 {
                        eval(m, l, *t)
                    } else {
                        eval(m, l, *f)
                    }
                }
                Op::Cast(op, x) => {
                    let x = eval(m, l, *x)[0];
                    match op {
                        Cast::ZExt | Cast::Bitcast => vec![x],
                        Cast::Trunc => vec![x & mask(bits.expect("an integer"))],
                        _ => panic!("{op:?}"),
                    }
                }
                Op::Extract(agg, k) => vec![eval(m, l, *agg)[*k as usize]],
                Op::Call(f, args) => {
                    let name = m.funcs[*f as usize].name.strip_prefix("dx.op.").expect("a dx.op");
                    if across(name) {
                        // Waits here for the other lanes (`Wave::step`).
                        return;
                    }
                    let a: Vec<Val> = args.iter().map(|&v| eval(m, l, v)).collect();
                    match name {
                        // The binding's fields, as the handle.
                        "createHandleFromBinding" => a[1].clone(),
                        "annotateHandle" => a[1].clone(),
                        "waveGetLaneIndex" => vec![lane as u64],
                        _ => calls.call(lane, name, &a),
                    }
                }
                op => panic!("{op:?}"),
            };
            l.vals[i as usize] = Some(r);
            l.at += 1;
        }
        l.from = l.block;
        l.entered = false;
        match blk.term.expect("a terminator") {
            Term::Ret => l.done = true,
            Term::Br(t) => l.block = t,
            Term::CondBr(c, t, f) => {
                let taken = eval(m, l, c)[0] != 0;
                if apart && t != f {
                    l.path.push(taken);
                }
                l.block = if taken { t } else { f };
            }
        }
    }
}
