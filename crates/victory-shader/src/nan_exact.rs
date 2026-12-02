//! NaN tests told by the float's bits (`VICTORY_NAN_EXACT=1`, off by
//! default; `victory-gpu`'s `nan_exact.rs` has the startup line and the
//! counters).
//!
//! A title's NaN guards are float compares (`v_cmp_u_f32 x, x`,
//! `v_cmp_neq_f32 x, x`, and every ordered compare that is meant to be
//! false for a NaN). The lowering writes them as `fcmp` with the matching
//! predicate, and a host driver that compiles under fast math may assume no
//! operand is a NaN and fold the NaN case away (reported for NVIDIA's): the
//! guard then lets the NaN through, and a NaN in a history the title blends
//! into each frame spreads as black blocks.
//!
//! The rule: every f32 and f16 compare but `f` and `tru` tells a NaN by the
//! integer pattern of its operands (`bits & 0x7FFFFFFF > 0x7F800000`,
//! [`is_nan`]), which no float assumption reaches. An ordered compare is its
//! `fcmp` and no NaN, an unordered one the ordered compare of its sense or
//! a NaN, `o` and `u` the test itself ([`form`]): no unordered `fcmp` is
//! left, and no ordered one decides a NaN case alone. The NaN of
//! `v_cvt_u16_f16` and `v_cvt_i16_f16` (NaN gives 0) and the depth
//! prologue's ordered test are told the same way. The host's present pass
//! takes the same test for the texels it reads
//! (`emit::ours::present_ps`).
//!
//! What was exact already and is left as it is: `VICTORY_NAN_GUARD`'s
//! export guard, the median of three and the float class test
//! (`v_cmp_class`), all on the bits.
//!
//! Mechanism from mandy a4fcebbf1 (`LEONIDA_NAN_EXACT`,
//! `leonida-shader/src/emit/lower.rs`; after vilocity 598050b), written
//! afresh here.
//!
//! The switch is part of the shader cache key (`victory-gpu`'s
//! `shader_cache.rs`), held only while it is on.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use crate::ir::Program;

/// A float's bits without its sign.
pub const MAGNITUDE: u32 = 0x7FFF_FFFF;
/// The bits of +infinity: a magnitude above it is a NaN's.
pub const INFINITY: u32 = 0x7F80_0000;

/// Whether `bits` are a NaN's, as the lowering tests it (in the host's
/// integer arithmetic).
pub fn is_nan(bits: u32) -> bool {
    bits & MAGNITUDE > INFINITY
}

/// `VICTORY_NAN_EXACT`'s value: on for `1` or `on`, off for unset, empty,
/// `0` or `off`; `Err` for anything else (off then; the host logs it).
pub fn parse(value: Option<&str>) -> Result<bool, String> {
    match value.map(str::trim) {
        None | Some("" | "0" | "off") => Ok(false),
        Some("1" | "on") => Ok(true),
        Some(other) => Err(other.to_owned()),
    }
}

/// Whether the rule is applied.
pub fn on() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_ON.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| parse(std::env::var("VICTORY_NAN_EXACT").ok().as_deref()).unwrap_or(false))
}

#[cfg(test)]
thread_local! {
    /// A test's choice for [`on`], for its thread only.
    pub(crate) static TEST_ON: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// What two numbers compare as, of a compare's [`Form`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Numbers {
    /// Always true (`o`).
    True,
    /// Whether any of these ordered relations holds (none: never, `u`).
    Any(&'static [Relation]),
}

/// An ordered relation of two numbers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Relation {
    Less,
    Equal,
    LessEqual,
    Greater,
    GreaterEqual,
}

/// A float compare with its NaN case apart: what it gives for two numbers,
/// and what it gives when either operand is a NaN.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Form {
    pub numbers: Numbers,
    pub nan: bool,
}

/// The [`Form`] of float compare `op` (the part of its name between
/// `v_cmp_` and the type); `None` for the ones the rule leaves (`f`, `tru`:
/// constants; `class`: on the bits already) and for no compare at all.
pub(crate) fn form(op: &str) -> Option<Form> {
    use Relation::*;
    let (relations, nan): (&'static [Relation], bool) = match op {
        "o" => {
            return Some(Form {
                numbers: Numbers::True,
                nan: false,
            });
        }
        "u" => (&[], true),
        "lt" => (&[Less], false),
        "eq" => (&[Equal], false),
        "le" => (&[LessEqual], false),
        "gt" => (&[Greater], false),
        "ge" => (&[GreaterEqual], false),
        "lg" => (&[Less, Greater], false),
        // "not greater or equal" and the like: true for a NaN.
        "nge" => (&[Less], true),
        "nlg" => (&[Equal], true),
        "ngt" => (&[LessEqual], true),
        "nle" => (&[Greater], true),
        "neq" => (&[Less, Greater], true),
        "nlt" => (&[GreaterEqual], true),
        _ => return None,
    };
    Some(Form {
        numbers: Numbers::Any(relations),
        nan,
    })
}

/// Whether the rule changes how instruction `name` is lowered: a float
/// compare with a [`form`], or a float to 16-bit integer conversion.
pub fn covers(name: &str) -> bool {
    if matches!(name, "v_cvt_u16_f16" | "v_cvt_i16_f16") {
        return true;
    }
    let Some(rest) = name.strip_prefix("v_cmp_").or(name.strip_prefix("v_cmpx_")) else {
        return false;
    };
    matches!(rest.rsplit_once('_'), Some((op, "f32" | "f16")) if form(op).is_some())
}

/// How many instructions of `p` the rule covers ([`covers`]).
pub fn count(p: &Program) -> usize {
    p.blocks.iter().flat_map(|b| &b.insts).filter(|i| covers(i.name())).count()
}

/// Programs translated in this process with the rule on, those of them
/// with an instruction the rule covers, and such instructions.
static TRANSLATED: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// `p` was translated with the rule on.
pub(crate) fn translated(p: &Program) {
    let tests = count(p) as u64;
    TRANSLATED[0].fetch_add(1, Relaxed);
    if tests > 0 {
        TRANSLATED[1].fetch_add(1, Relaxed);
        TRANSLATED[2].fetch_add(tests, Relaxed);
    }
}

/// The programs this process translated with the rule on (not those a
/// shader cache held), those of them the rule changed, and the NaN tests
/// it wrote by the bits in them (one per covered instruction).
pub fn totals() -> [u64; 3] {
    [0, 1, 2].map(|n| TRANSLATED[n].load(Relaxed))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// NaNs of every kind, infinities, zeros, the smallest and largest
    /// numbers.
    pub(crate) const SAMPLES: [u32; 14] = [
        0x7FC0_0000, // quiet NaN
        0xFFC0_0000, // negative quiet NaN
        0x7F80_0001, // signalling NaN
        0xFF80_0001,
        0x7FFF_FFFF,
        0xFFFF_FFFF,
        0x7F80_0000, // +infinity
        0xFF80_0000, // -infinity
        0x0000_0000,
        0x8000_0000, // -0
        0x0000_0001, // the smallest denormal
        0x7F7F_FFFF, // the largest number
        0x3F80_0000, // 1
        0xC000_0000, // -2
    ];

    #[test]
    fn the_switch_is_1_or_on() {
        assert_eq!(parse(None), Ok(false));
        assert_eq!(parse(Some("")), Ok(false));
        assert_eq!(parse(Some("0")), Ok(false));
        assert_eq!(parse(Some("off")), Ok(false));
        assert_eq!(parse(Some("1")), Ok(true));
        assert_eq!(parse(Some(" on ")), Ok(true));
        assert_eq!(parse(Some("2")), Err("2".to_owned()));
    }

    /// The integer test is `f32::is_nan` for every kind of pattern.
    #[test]
    fn the_bits_tell_a_nan() {
        for bits in SAMPLES {
            assert_eq!(is_nan(bits), f32::from_bits(bits).is_nan(), "{bits:#010x}");
        }
        // Every exponent with a zero and a non-zero mantissa, both signs.
        for e in 0..=255u32 {
            for m in [0, 1, 0x40_0000, 0x7F_FFFF] {
                for s in [0, 0x8000_0000] {
                    let bits = s | e << 23 | m;
                    assert_eq!(is_nan(bits), f32::from_bits(bits).is_nan(), "{bits:#010x}");
                }
            }
        }
    }

    /// What a [`Form`] gives for `a` and `b`, as the lowering writes it:
    /// the NaN test on the bits, the relations asked of numbers only.
    fn by_form(f: Form, a: f32, b: f32) -> bool {
        if is_nan(a.to_bits()) || is_nan(b.to_bits()) {
            return f.nan;
        }
        match f.numbers {
            Numbers::True => true,
            Numbers::Any(relations) => relations.iter().any(|r| match r {
                Relation::Less => a < b,
                Relation::Equal => a == b,
                Relation::LessEqual => a <= b,
                Relation::Greater => a > b,
                Relation::GreaterEqual => a >= b,
            }),
        }
    }

    /// Each compare's form gives what the hardware's compare gives (IEEE:
    /// the ordered ones false for a NaN, the `n` ones their negation) for
    /// every pair of the samples.
    #[test]
    #[allow(clippy::neg_cmp_op_on_partial_ord, clippy::nonminimal_bool, clippy::double_comparisons)]
    fn each_form_is_its_compare() {
        type Compare = fn(f32, f32) -> bool;
        let compares: [(&str, Compare); 14] = [
            ("lt", |a, b| a < b),
            ("eq", |a, b| a == b),
            ("le", |a, b| a <= b),
            ("gt", |a, b| a > b),
            ("ge", |a, b| a >= b),
            ("lg", |a, b| a < b || a > b),
            ("o", |a, b| !a.is_nan() && !b.is_nan()),
            ("u", |a, b| a.is_nan() || b.is_nan()),
            ("nge", |a, b| !(a >= b)),
            ("nlg", |a, b| !(a < b || a > b)),
            ("ngt", |a, b| !(a > b)),
            ("nle", |a, b| !(a <= b)),
            ("neq", |a, b| !(a == b)),
            ("nlt", |a, b| !(a < b)),
        ];
        for (op, compare) in compares {
            let f = form(op).unwrap_or_else(|| panic!("{op} has a form"));
            for a in SAMPLES.map(f32::from_bits) {
                for b in SAMPLES.map(f32::from_bits) {
                    assert_eq!(by_form(f, a, b), compare(a, b), "{op} {a:?} {b:?}");
                }
                // The guard idioms: a value against itself.
                assert_eq!(by_form(f, a, a), compare(a, a), "{op} {a:?} with itself");
            }
        }
        for left in ["f", "tru", "class", "t", "ne", ""] {
            assert_eq!(form(left), None, "{left}");
        }
    }

    #[test]
    fn float_compares_and_16_bit_conversions_are_covered() {
        for name in [
            "v_cmp_u_f32",
            "v_cmp_neq_f32",
            "v_cmp_lt_f32",
            "v_cmp_o_f16",
            "v_cmpx_nge_f32",
            "v_cmpx_gt_f16",
            "v_cvt_u16_f16",
            "v_cvt_i16_f16",
        ] {
            assert!(covers(name), "{name}");
        }
        for name in [
            "v_cmp_f_f32",
            "v_cmp_tru_f32",
            "v_cmp_class_f32",
            "v_cmp_class_f16",
            "v_cmp_eq_u32",
            "v_cmp_lt_i16",
            "v_cmp_lt_f64",
            "v_cvt_norm_u16_f16",
            "v_cvt_f32_i32",
            "v_mov_b32",
            "",
        ] {
            assert!(!covers(name), "{name}");
        }
    }
}
