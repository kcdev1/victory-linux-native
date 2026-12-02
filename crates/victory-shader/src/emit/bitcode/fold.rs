//! Tests only: what a module's calls and stores are given, with every
//! operand that is a constant expression worked out, so that a test can
//! run on numbers what a lowering wrote for a program whose inputs are
//! literals (no device, no driver).
//!
//! One pass over the instructions in the order they were made (an operand
//! is always made before its user; a join is not followed): integer and
//! f32 arithmetic, casts, compares (every float predicate by IEEE 754, on
//! the host CPU's f32), selects, and the `dx.op` calls a few float
//! operations go through (`unary.f32`, `binary.f32`, `tertiary.f32`,
//! `legacyF16ToF32`). Anything else, and anything made of it, has no
//! value (`None`).
// shortcut: FMad as a multiply and an add (a driver may fuse it), FMax and
// FMin as the CPU's (the number of a number and a NaN), no f64, no vectors.

use super::{Bin, Cast, Const, Module, Op, Term, Ty, TypeDef, V, pred};

/// What one call or store was given.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Given {
    /// A call's `dx.op` name without the prefix (as `Lowered::ops` has
    /// it); `store` for a store through a pointer.
    pub name: String,
    /// A call's operands, the opcode first; a store's value alone. The
    /// bits of each that is a constant expression.
    pub args: Vec<Option<u64>>,
}

impl Given {
    /// Operand `k` as an f32, if it has a value.
    pub fn f32(&self, k: usize) -> Option<f32> {
        self.args.get(k).copied().flatten().map(|x| f32::from_bits(x as u32))
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Int(u32),
    Float,
    Other,
}

fn kind(m: &Module, ty: Ty) -> Kind {
    match m.types[ty.0 as usize] {
        TypeDef::Int(bits) => Kind::Int(bits),
        TypeDef::Float => Kind::Float,
        _ => Kind::Other,
    }
}

fn mask(bits: u32) -> u64 {
    if bits >= 64 { u64::MAX } else { (1 << bits) - 1 }
}

/// `x` of `bits` bits as a signed number.
fn signed(x: u64, bits: u32) -> i64 {
    let shift = 64 - bits.clamp(1, 64);
    ((x << shift) as i64) >> shift
}

/// An f16's bits as the f32 of the same value (a NaN keeps its payload).
pub(crate) fn half_to_f32(h: u16) -> f32 {
    let (sign, e, m) = (u32::from(h >> 15) << 31, u32::from(h >> 10 & 0x1F), u32::from(h & 0x3FF));
    match e {
        // Zero or a denormal: m x 2^-24, exact in an f32.
        0 => f32::from_bits(sign | (m as f32 * f32::from_bits(0x3380_0000)).to_bits()),
        31 => f32::from_bits(sign | 0x7F80_0000 | m << 13),
        _ => f32::from_bits(sign | (e + 112) << 23 | m << 13),
    }
}

fn float_compare(p: u8, a: f32, b: f32) -> Option<bool> {
    let unordered = a.is_nan() || b.is_nan();
    Some(match p {
        pred::FALSE => false,
        pred::OEQ => a == b,
        pred::OGT => a > b,
        pred::OGE => a >= b,
        pred::OLT => a < b,
        pred::OLE => a <= b,
        pred::ONE => a < b || a > b,
        pred::ORD => !unordered,
        pred::UNO => unordered,
        pred::UEQ => unordered || a == b,
        pred::UGT => unordered || a > b,
        pred::UGE => unordered || a >= b,
        pred::ULT => unordered || a < b,
        pred::ULE => unordered || a <= b,
        pred::UNE => unordered || a != b,
        pred::TRUE => true,
        _ => return None,
    })
}

fn int_compare(p: u8, a: u64, b: u64, bits: u32) -> Option<bool> {
    let (sa, sb) = (signed(a, bits), signed(b, bits));
    Some(match p {
        pred::EQ => a == b,
        pred::NE => a != b,
        pred::IUGT => a > b,
        pred::IUGE => a >= b,
        pred::IULT => a < b,
        pred::IULE => a <= b,
        pred::SGT => sa > sb,
        pred::SGE => sa >= sb,
        pred::SLT => sa < sb,
        pred::SLE => sa <= sb,
        _ => return None,
    })
}

fn float_op(name: &str, args: &[Option<u64>]) -> Option<u64> {
    let opcode = (*args.first()?)?;
    let f = |k: usize| args.get(k).copied().flatten().map(|x| f32::from_bits(x as u32));
    let r = match (name, opcode) {
        ("unary.f32", 6) => f(1)?.abs(),
        // (`Exp`, `Log`: base 2, the host CPU's)
        ("unary.f32", 21) => f(1)?.exp2(),
        ("unary.f32", 23) => f(1)?.log2(),
        ("unary.f32", 22) => {
            let x = f(1)?;
            x - x.floor()
        }
        ("unary.f32", 24) => f(1)?.sqrt(),
        // (`Rsqrt`: the correctly rounded reciprocal of the correctly
        // rounded root; a driver's is approximate)
        ("unary.f32", 25) => 1.0 / f(1)?.sqrt(),
        ("unary.f32", 26) => f(1)?.round_ties_even(),
        ("unary.f32", 27) => f(1)?.floor(),
        ("unary.f32", 28) => f(1)?.ceil(),
        ("unary.f32", 29) => f(1)?.trunc(),
        ("binary.f32", 35) => f(1)?.max(f(2)?),
        ("binary.f32", 36) => f(1)?.min(f(2)?),
        ("tertiary.f32", 46) => f(1)? * f(2)? + f(3)?,
        ("tertiary.f32", 47) => f(1)?.mul_add(f(2)?, f(3)?),
        ("legacyF16ToF32", 131) => half_to_f32((*args.get(1)?)? as u16),
        _ => return None,
    };
    Some(u64::from(r.to_bits()))
}

/// Every call and store of `m`, in the order they were made, with what
/// each was given.
pub(crate) fn given(m: &Module) -> Vec<Given> {
    given_with(m, &mut |_, _| None)
}

/// [`given`], a call that is no float operation given the value `call`
/// gives for its name (without `dx.op.`) and operands (a test's own
/// functions: loads from memory the test holds).
pub(crate) fn given_with(m: &Module, call: &mut dyn FnMut(&str, &[Option<u64>]) -> Option<u64>) -> Vec<Given> {
    let mut vals: Vec<Option<u64>> = Vec::with_capacity(m.insts.len());
    let mut out = Vec::new();
    for inst in &m.insts {
        let r = {
            let value = |v: V| value_of(m, &vals, v);
            one(m, inst, &value, call, &mut out)
        };
        vals.push(r);
    }
    out
}

/// The value of `v` given the instructions' `vals`.
fn value_of(m: &Module, vals: &[Option<u64>], v: V) -> Option<u64> {
    match v {
        V::Inst(i) => vals.get(i as usize).copied().flatten(),
        V::Const(c) => {
            let (ty, c) = &m.consts[c as usize];
            match (c, kind(m, *ty)) {
                (Const::Int(x), Kind::Int(bits)) => Some(*x as u64 & mask(bits)),
                (Const::Float(bits), _) => Some(u64::from(*bits)),
                _ => None,
            }
        }
        _ => None,
    }
}

/// Tests only: `m` run on numbers from block `start` along the way its
/// branches take, each join taking the value of the edge it came by
/// ([`given_with`] follows no join), up to a return: what every call and
/// store on the way was given, in order. A call that is no float operation
/// gets its result's fields from `call` (a value of one field: one), which
/// `extractvalue` reads; anything else, and anything made of it, has no
/// value. A branch on no value is a panic. It stops at the first call of
/// `stop`.
pub(crate) fn run_from(m: &Module, start: usize, stop: &str, call: &mut dyn FnMut(&str, &[Option<u64>]) -> Option<Vec<u64>>) -> Vec<Given> {
    let mut vals: Vec<Option<u64>> = vec![None; m.insts.len()];
    let mut fields: std::collections::HashMap<u32, Vec<u64>> = std::collections::HashMap::new();
    let mut out = Vec::new();
    let (mut block, mut from) = (start, usize::MAX);
    for _ in 0..1_000_000 {
        let blk = &m.blocks[block];
        let joined: Vec<(u32, Option<u64>)> = blk
            .phis
            .iter()
            .map(|&p| {
                let Op::Phi(incoming) = &m.insts[p as usize].op else { panic!("a join") };
                let v = incoming.iter().find(|x| x.1 == from).unwrap_or_else(|| panic!("no value for the edge from {from} to {block}"));
                (p, value_of(m, &vals, v.0))
            })
            .collect();
        for (p, x) in joined {
            vals[p as usize] = x;
        }
        for &i in &blk.body {
            let inst = &m.insts[i as usize];
            let r = match &inst.op {
                Op::Extract(agg, k) => match agg {
                    V::Inst(a) => fields.get(a).and_then(|f| f.get(*k as usize)).copied(),
                    _ => None,
                },
                Op::Call(f, args) => {
                    let name = m.funcs[*f as usize].name.strip_prefix("dx.op.").unwrap_or(&m.funcs[*f as usize].name);
                    let args: Vec<Option<u64>> = args.iter().map(|a| value_of(m, &vals, *a)).collect();
                    let r = match float_op(name, &args) {
                        Some(x) => Some(vec![x]),
                        None => call(name, &args),
                    };
                    out.push(Given { name: name.to_owned(), args });
                    if name == stop {
                        return out;
                    }
                    r.and_then(|r| {
                        let first = r.first().copied();
                        fields.insert(i, r);
                        first
                    })
                }
                _ => {
                    let value = |v: V| value_of(m, &vals, v);
                    one(m, inst, &value, &mut |_, _| None, &mut out)
                }
            };
            vals[i as usize] = r;
        }
        from = block;
        match blk.term.expect("a terminator") {
            Term::Ret => return out,
            Term::Br(t) => block = t,
            Term::CondBr(c, t, f) => {
                let taken = value_of(m, &vals, c).unwrap_or_else(|| panic!("a branch on no value in block {block}"));
                block = if taken != 0 { t } else { f };
            }
        }
    }
    panic!("no end")
}

/// What instruction `inst` gives, its operands' values by `value`.
fn one(
    m: &Module,
    inst: &super::Inst,
    value: &dyn Fn(V) -> Option<u64>,
    call: &mut dyn FnMut(&str, &[Option<u64>]) -> Option<u64>,
    out: &mut Vec<Given>,
) -> Option<u64> {
    {
        let to = kind(m, inst.ty);
        match &inst.op {
            Op::Bin(op, a, b) => (|| {
                let (a, b) = (value(*a)?, value(*b)?);
                match to {
                    Kind::Float => {
                        let (a, b) = (f32::from_bits(a as u32), f32::from_bits(b as u32));
                        let r = match op {
                            Bin::Add => a + b,
                            Bin::Sub => a - b,
                            Bin::Mul => a * b,
                            // (LLVM's code of sdiv is fdiv's)
                            Bin::SDiv => a / b,
                            _ => return None,
                        };
                        Some(u64::from(r.to_bits()))
                    }
                    Kind::Int(bits) => {
                        let r = match op {
                            Bin::Add => a.wrapping_add(b),
                            Bin::Sub => a.wrapping_sub(b),
                            Bin::Mul => a.wrapping_mul(b),
                            Bin::UDiv => a.checked_div(b)?,
                            Bin::URem => a.checked_rem(b)?,
                            Bin::SDiv => signed(a, bits).checked_div(signed(b, bits))? as u64,
                            Bin::And => a & b,
                            Bin::Or => a | b,
                            Bin::Xor => a ^ b,
                            Bin::Shl | Bin::LShr | Bin::AShr if b >= u64::from(bits) => return None,
                            Bin::Shl => a << b,
                            Bin::LShr => a >> b,
                            Bin::AShr => (signed(a, bits) >> b) as u64,
                        };
                        Some(r & mask(bits))
                    }
                    Kind::Other => None,
                }
            })(),
            Op::Cast(op, x) => (|| {
                let from = kind(m, m.type_of(*x));
                let x = value(*x)?;
                match (op, from, to) {
                    (Cast::Bitcast, _, _) => Some(x),
                    (Cast::ZExt, _, _) => Some(x),
                    (Cast::Trunc, _, Kind::Int(bits)) => Some(x & mask(bits)),
                    (Cast::SExt, Kind::Int(from), Kind::Int(bits)) => Some(signed(x, from) as u64 & mask(bits)),
                    (Cast::FpToUi, Kind::Float, Kind::Int(bits)) => {
                        let f = f32::from_bits(x as u32).trunc();
                        // (out of range, or a NaN: undefined to LLVM)
                        (f >= 0.0 && f64::from(f) <= mask(bits) as f64).then(|| f as u64)
                    }
                    (Cast::FpToSi, Kind::Float, Kind::Int(bits)) => {
                        let f = f64::from(f32::from_bits(x as u32).trunc());
                        let most = (mask(bits) >> 1) as f64;
                        (f >= -most - 1.0 && f <= most).then(|| f as i64 as u64 & mask(bits))
                    }
                    (Cast::UiToFp, Kind::Int(_), Kind::Float) => Some(u64::from((x as f32).to_bits())),
                    (Cast::SiToFp, Kind::Int(from), Kind::Float) => Some(u64::from((signed(x, from) as f32).to_bits())),
                    _ => None,
                }
            })(),
            Op::Cmp(p, a, b) => (|| {
                let of = kind(m, m.type_of(*a));
                let (a, b) = (value(*a)?, value(*b)?);
                let holds = match of {
                    Kind::Float => float_compare(*p, f32::from_bits(a as u32), f32::from_bits(b as u32))?,
                    Kind::Int(bits) => int_compare(*p, a, b, bits)?,
                    Kind::Other => return None,
                };
                Some(u64::from(holds))
            })(),
            Op::Select(c, t, f) => value(*c).and_then(|c| value(if c != 0 { *t } else { *f })),
            Op::Call(f, args) => {
                let name = m.funcs[*f as usize].name.strip_prefix("dx.op.").unwrap_or(&m.funcs[*f as usize].name);
                let args: Vec<Option<u64>> = args.iter().map(|a| value(*a)).collect();
                let r = float_op(name, &args).or_else(|| call(name, &args));
                out.push(Given { name: name.to_owned(), args });
                r
            }
            Op::Store(_, x) => {
                out.push(Given { name: "store".to_owned(), args: vec![value(*x)] });
                None
            }
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn halves_widen_exactly() {
        for (h, f) in [
            (0x0000u16, 0.0f32),
            (0x3C00, 1.0),
            (0x4000, 2.0),
            (0xC000, -2.0),
            (0x3555, 0.333_251_95),
            (0x7BFF, 65504.0),
            (0x0001, 5.960_464_5e-8),
            (0x03FF, 6.097_555e-5),
            (0x7C00, f32::INFINITY),
            (0xFC00, f32::NEG_INFINITY),
        ] {
            assert_eq!(half_to_f32(h).to_bits(), f.to_bits(), "{h:#06x}");
        }
        assert_eq!(half_to_f32(0x8000).to_bits(), 0x8000_0000);
        assert_eq!(half_to_f32(0x7E00).to_bits(), 0x7FC0_0000);
        assert_eq!(half_to_f32(0x7C01).to_bits(), 0x7F80_2000);
        assert_eq!(half_to_f32(0xFE00).to_bits(), 0xFFC0_0000);
    }

    /// A module made by hand: floats, a compare of each kind, a select, a
    /// cast, and a call; and what has no value.
    #[test]
    fn constant_expressions_have_their_values() {
        let mut m = Module::default();
        let (void, i32t, f32t) = (m.void(), m.int(32), m.float());
        m.new_block();
        let f = |m: &mut Module, x: f32| m.f32(x.to_bits());
        let (three, half, nan) = (f(&mut m, 3.0), f(&mut m, 0.5), f(&mut m, f32::NAN));
        // 3 x 0.5 - 0.5 = 1; 1 / 0.5 = 2; floor(2.5) through a call.
        let x = m.bin(0, Bin::Mul, three, half);
        let x = m.bin(0, Bin::Sub, x, half);
        let two = m.bin(0, Bin::SDiv, x, half);
        let fty = m.func_ty(f32t, vec![i32t, f32t]);
        m.ptr(fty);
        let unary = m.function("dx.op.unary.f32", fty, None, false);
        let sum = m.bin(0, Bin::Add, two, half);
        let k27 = m.i32(27);
        let floor = m.call(0, unary, vec![k27, sum]);
        // An ordered and an unordered compare of a NaN, and integers.
        let ordered = m.cmp(0, pred::OLT, nan, two);
        let unordered = m.cmp(0, pred::ULT, nan, two);
        let as_int = m.cast(0, Cast::FpToUi, floor, i32t);
        let (k5, minus) = (m.i32(5), m.i32(-7i32 as u32));
        let picked = m.select(0, unordered, k5, as_int);
        let other = m.select(0, ordered, k5, as_int);
        let below = m.cmp(0, pred::SLT, minus, k5);
        let above = m.cmp(0, pred::IUGT, minus, k5);
        let k1 = m.i32(1);
        let shifted = m.bin(0, Bin::AShr, minus, k1);
        // Told through a call each: a sink of our own.
        let sink_ty = m.func_ty(void, vec![i32t, f32t, i32t, i32t, i32t, i32t, i32t]);
        m.ptr(sink_ty);
        let sink = m.function("dx.op.sink", sink_ty, None, false);
        let k0 = m.i32(0);
        let below = m.cast(0, Cast::ZExt, below, i32t);
        let above = m.cast(0, Cast::ZExt, above, i32t);
        m.call(0, sink, vec![k0, floor, picked, other, below, above, shifted]);
        let g = given(&m);
        assert_eq!(g.len(), 2);
        assert_eq!((g[0].name.as_str(), g[0].f32(1)), ("unary.f32", Some(2.5)));
        assert_eq!(g[1].name, "sink");
        assert_eq!(g[1].f32(1), Some(2.0));
        assert_eq!(g[1].args[2..], [Some(5), Some(2), Some(1), Some(1), Some(0xFFFF_FFFC)]);
    }
}
