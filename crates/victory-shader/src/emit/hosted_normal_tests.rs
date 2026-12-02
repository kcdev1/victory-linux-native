//! The stand-in of the reflection tracer's normal blocks
//! (`lower::hosted_normal`) on numbers.
//!
//! [`title_normal`] is the title's block 0x1dc8-0x216c written out
//! instruction for instruction (its registers as names). Three checks
//! hold it together:
//! - on the title's own containers (`VICTORY_REFLECT_RAYS_CONTAINER`,
//!   `VICTORY_REFLECT_RAYS_TWIN_CONTAINER`; skipped without), a one-lane
//!   run of each normal block's own instructions ([`Lane`]) on a triangle
//!   node, a bottom level's word and an instance node built for it gives
//!   what [`title_normal`] gives, bit for bit;
//! - the stand-in, written into a module whose reads are the test's own
//!   functions and run by `bitcode::fold` over a record and title memory
//!   the test holds, gives what [`title_normal`] gives on the triangle
//!   `crate::georecord::triangle` reads through the same record, bit for
//!   bit, over every format the record serves, words that scale and turn
//!   and both faces;
//! - where the record does not serve the hit, the stand-in says so.
//!
//! The reciprocal square root is the evaluator's correctly rounded one in
//! all three (the console's and a driver's are approximate: both run the
//! same operation on the same operands, which is what is compared).

use super::bitcode::fold::{self, Given};
use super::bitcode::{Cast, V};
use super::lower::hosted_normal::{Hit, Reads, fetch, normal};
use super::shader::Shader;
use crate::georecord::{self as gr, Geometry, Instance};
use std::collections::HashMap;

type Why = &'static str;

/// A small xorshift: the same inputs each run.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 16) as u32
    }

    fn below(&mut self, n: u32) -> u32 {
        self.next() % n
    }

    /// A finite float of moderate size, either sign.
    fn float(&mut self) -> f32 {
        let bits = self.next();
        f32::from_bits((bits & 0x807f_ffff) | (118 + self.below(18)) << 23)
    }

    fn vector(&mut self) -> [f32; 3] {
        [self.float(), self.float(), self.float()]
    }
}

fn rsq(x: f32) -> f32 {
    1.0 / x.sqrt()
}

/// The title's normal block (0x1dc8-0x216c, the reflection tracer's
/// first), instruction for instruction: `a`, `b`, `c` the node's vertices
/// at the remaining, I and J slots (v[34:36], v[37:39], v[40:42]), `word`
/// the bottom level's +60 (v28), `table` the program's code dword at a
/// byte, `table_at` the block's table (its `s_getpc_b64` plus literal),
/// `rows` the instance node's +0..+47, `kind` the hit kind (v31).
#[allow(clippy::too_many_arguments)]
fn title_normal(a: [f32; 3], b: [f32; 3], c: [f32; 3], word: u32, table: &dyn Fn(u32) -> u32, table_at: u32, rows: [f32; 12], kind: u32) -> [f32; 3] {
    let f = f32::from_bits;
    let ([mut v34, mut v35, mut v36], [mut v37, mut v38, mut v39], [mut v40, mut v41, mut v42]) = (a, b, c);
    let v28 = word;
    // 0x1efc v_cmp_lt_u32 vcc, 0xffffff, v28
    if 0x00ff_ffff < v28 {
        // 0x1f0c-0x1f18: 1.0 each
        let (mut v25, mut v43, mut v47) = (1.0f32, 1.0f32, 1.0f32);
        // 0x1f1c v_cmpx_gt_i32 exec, 0, v28
        if 0 > v28 as i32 {
            let t = 0x00fe_fefe_u32.wrapping_sub(v28 & 0x00ff_ffff); // 0x1f20, 0x1f28
            v47 = f((t << 23) & 0x7f80_0000); // 0x1f30, 0x1f3c
            v43 = f((t << 15) & 0x7f80_0000); // 0x1f34, 0x1f44
            v25 = f((t << 7) & 0x7f80_0000); // 0x1f38, 0x1f4c
        }
        // 0x1f5c-0x1f80
        v34 *= v47;
        v35 *= v43;
        v36 *= v25;
        v37 *= v47;
        v38 *= v43;
        v39 *= v25;
        v40 *= v47;
        v41 *= v43;
        v42 *= v25;
    }
    let mac = |d: f32, a: f32, b: f32| {
        let p = a * b;
        p + d
    };
    let v25 = v38 - v35; // 0x1f8c
    let v35 = v41 - v35; // 0x1f94
    let v37 = v37 - v34; // 0x1f98
    let v34 = v40 - v34; // 0x1f9c
    let v39 = v39 - v36; // 0x1fa0
    let v38 = v25 * v25; // 0x1fa4
    let v40 = v35 * v35; // 0x1fa8
    let v43 = v42 - v36; // 0x1fac
    let v38 = mac(v38, v37, v37); // 0x1fb0
    let v40 = mac(v40, v34, v34); // 0x1fb4
    let v38 = mac(v38, v39, v39); // 0x1fb8
    let v40 = mac(v40, v43, v43); // 0x1fbc
    let v38 = rsq(v38); // 0x1fc0
    let v40 = rsq(v40); // 0x1fc4
    let v37 = v37 * v38; // 0x1fc8
    let v41 = v39 * v38; // 0x1fcc
    let v25 = v25 * v38; // 0x1fd0
    let v36 = v43 * v40; // 0x1fd4
    let v35 = v35 * v40; // 0x1fd8
    let v34 = v34 * v40; // 0x1fdc
    let v40 = v37 * v36; // 0x1fe0
    let v38 = v41 * v35; // 0x1fe4
    let v39 = v41 * v34 - v40; // 0x1fe8 v_mad_f32 v39, v41, v34, -v40
    let v34 = v25 * v34; // 0x1ff0
    let v25 = v25 * v36 - v38; // 0x1ff4
    let v36 = v39 * v39; // 0x1ffc
    let v37 = v37 * v35 - v34; // 0x2000
    let v36 = mac(v36, v25, v25); // 0x2008
    let v36 = mac(v36, v37, v37); // 0x200c
    let v36 = rsq(v36); // 0x2010
    let (mut v35, mut v34, mut v25) = (v36 * v25, v36 * v39, v36 * v37); // 0x2014-0x201c
    // 0x2028 v_bfe_u32 v28, v28, 24, 6; 0x2034 v_cmpx_ne_u32 exec, 0, v28
    let o = (v28 >> 24) & 63;
    if 0x00ff_ffff < v28 && o != 0 {
        let at = table_at + 36 * o; // 0x203c, 0x2050
        let m = |n: u32| f(table(at + 4 * n));
        let (v36, v37, v38, v39) = (m(0), m(1), m(2), m(3)); // 0x2084
        let (v40, v41, v42, v43) = (m(4), m(5), m(6), m(7)); // 0x208c
        let v28 = m(8); // 0x2094 (the second s_getpc_b64's)
        let v47 = v35 * v38; // 0x20a0
        let v37 = v35 * v37; // 0x20a4
        let v36 = v35 * v36; // 0x20a8
        let v47 = mac(v47, v41, v34); // 0x20b0
        let v37 = mac(v37, v40, v34); // 0x20b4
        let v36 = mac(v36, v39, v34); // 0x20b8
        let v47 = mac(v47, v28, v25); // 0x20c0
        let v37 = mac(v37, v43, v25); // 0x20c4
        let v36 = mac(v36, v42, v25); // 0x20c8
        (v25, v34, v35) = (v47, v37, v36); // 0x20cc-0x20d4
    }
    // 0x210c, 0x2120, 0x212c: the rows at +0, +16, +32
    let (r0, r1, r2) = (&rows[0..4], &rows[4..8], &rows[8..12]);
    let v28 = v35 * r0[0]; // 0x2134
    let v39 = v35 * r1[0]; // 0x2138
    let v35b = v35 * r2[0]; // 0x2140
    let v28 = mac(v28, r0[1], v34); // 0x2144
    let v39 = mac(v39, r1[1], v34); // 0x2148
    let v35b = mac(v35b, r2[1], v34); // 0x214c
    let sign = if kind == 0xfe { 1.0f32 } else { -1.0 }; // 0x2114, 0x2150
    let v28 = mac(v28, r0[2], v25); // 0x2158
    let v39 = mac(v39, r1[2], v25); // 0x215c
    let v35b = mac(v35b, r2[2], v25); // 0x2160
    [sign * v28, sign * v39, sign * v35b] // 0x2164-0x216c: v47, v46, v45
}

// ---------------------------------------------------------------------------
// The title's blocks, one lane.

/// One lane of a wave32 program running decoded instructions by their
/// text: the registers, EXEC and SCC as that lane sees them, and memory.
struct Lane {
    regs: HashMap<String, u32>,
    exec: bool,
    scc: bool,
    memory: HashMap<u64, u32>,
    code_base: u64,
}

fn number(t: &str) -> Option<u32> {
    if let Some(h) = t.strip_prefix("lit(0x").and_then(|h| h.strip_suffix(')')) {
        return u32::from_str_radix(h, 16).ok();
    }
    if let Some(h) = t.strip_prefix("0x") {
        return u32::from_str_radix(h, 16).ok();
    }
    if let Ok(i) = t.parse::<i32>() {
        return Some(i as u32);
    }
    if t.contains('.') {
        return t.parse::<f32>().ok().map(f32::to_bits);
    }
    None
}

/// `v[a:b]` or `s[a:b]`: the first register's name, and the count.
fn range(t: &str) -> Option<(char, u32, u32)> {
    let kind = t.chars().next()?;
    let inner = t.get(1..)?.strip_prefix('[')?.strip_suffix(']')?;
    let (a, b) = inner.split_once(':')?;
    let (a, b): (u32, u32) = (a.parse().ok()?, b.parse().ok()?);
    Some((kind, a, b - a + 1))
}

impl Lane {
    fn get(&self, name: &str) -> u32 {
        if name == "exec_lo" {
            return u32::from(self.exec);
        }
        *self.regs.get(name).unwrap_or_else(|| panic!("{name} read before it is written"))
    }

    fn set(&mut self, name: &str, value: u32) {
        if name == "exec_lo" {
            self.exec = value & 1 != 0;
        } else {
            self.regs.insert(name.to_owned(), value);
        }
    }

    fn value(&self, t: &str) -> u32 {
        if let Some(r) = t.strip_prefix('-').filter(|r| r.starts_with('v') || r.starts_with('s')) {
            return self.value(r) ^ 0x8000_0000;
        }
        number(t).unwrap_or_else(|| self.get(t))
    }

    fn pair(&self, t: &str) -> u64 {
        let (kind, a, n) = range(t).unwrap_or_else(|| panic!("a pair: {t}"));
        assert_eq!(n, 2, "{t}");
        u64::from(self.get(&format!("{kind}{a}"))) | u64::from(self.get(&format!("{kind}{}", a + 1))) << 32
    }

    fn set_pair(&mut self, t: &str, v: u64) {
        let (kind, a, _) = range(t).unwrap();
        self.set(&format!("{kind}{a}"), v as u32);
        self.set(&format!("{kind}{}", a + 1), (v >> 32) as u32);
    }

    fn load(&self, at: u64) -> u32 {
        *self.memory.get(&at).unwrap_or_else(|| panic!("a load at {at:#x} of memory the test did not give"))
    }

    /// Runs `list[from..=to]`; branches go by label.
    fn run(&mut self, list: &[crate::gfx10::Instruction], from: usize, to: usize) {
        let mut i = from;
        while i <= to {
            let inst = &list[i];
            let text = inst.text(false);
            let (name, rest) = text.split_once(' ').unwrap_or((&text, ""));
            let ops: Vec<&str> = if rest.is_empty() { Vec::new() } else { rest.split(", ").collect() };
            let f = |l: &Lane, k: usize| f32::from_bits(l.value(ops[k]));
            let bit = |b: bool| u32::from(b);
            i += 1;
            match name {
                "s_waitcnt" | "s_nop" | "s_inst_prefetch" => {}
                "s_cbranch_execz" => {
                    if !self.exec {
                        let at = usize::from_str_radix(ops[0].strip_prefix("label_").unwrap(), 16).unwrap();
                        i = list.iter().position(|x| x.offset == at).unwrap();
                    }
                }
                "s_mov_b32" => {
                    let v = self.value(ops[1]);
                    self.set(ops[0], v);
                }
                "s_and_saveexec_b32" => {
                    let s = self.value(ops[1]);
                    let was = u32::from(self.exec);
                    self.set(ops[0], was);
                    self.exec = self.exec && s & 1 != 0;
                    self.scc = self.exec;
                }
                "s_and_b32" | "s_or_b32" | "s_xor_b32" => {
                    let (a, b) = (self.value(ops[1]), self.value(ops[2]));
                    let r = match name {
                        "s_and_b32" => a & b,
                        "s_or_b32" => a | b,
                        _ => a ^ b,
                    };
                    self.scc = r != 0;
                    self.set(ops[0], r);
                }
                "s_getpc_b64" => {
                    let pc = self.code_base + inst.offset as u64 + 4;
                    self.set_pair(ops[0], pc);
                }
                "s_add_u32" => {
                    let (a, b) = (self.value(ops[1]), self.value(ops[2]));
                    let (r, carry) = a.overflowing_add(b);
                    self.scc = carry;
                    self.set(ops[0], r);
                }
                "s_addc_u32" => {
                    let (a, b) = (self.value(ops[1]), self.value(ops[2]));
                    let r = u64::from(a) + u64::from(b) + u64::from(self.scc);
                    self.scc = r >> 32 != 0;
                    self.set(ops[0], r as u32);
                }
                _ if name.starts_with("v_cmpx_") => {
                    let (a, b) = (self.value(ops[1]), self.value(ops[2]));
                    let holds = compare(name.trim_start_matches("v_cmpx_"), a, b);
                    self.exec = self.exec && holds;
                }
                _ if name.starts_with("v_cmp_") => {
                    let (a, b) = (self.value(ops[1]), self.value(ops[2]));
                    let holds = compare(name.trim_start_matches("v_cmp_"), a, b);
                    let v = bit(self.exec && holds);
                    self.set(ops[0], v);
                }
                _ if !self.exec => {}
                "v_mov_b32" => {
                    let v = self.value(ops[1]);
                    self.set(ops[0], v);
                }
                "v_and_b32" | "v_or_b32" | "v_add_nc_u32" | "v_sub_nc_u32" | "v_lshrrev_b32" | "v_lshlrev_b32" | "v_mul_u32_u24" => {
                    let (a, b) = (self.value(ops[1]), self.value(ops[2]));
                    let r = match name {
                        "v_and_b32" => a & b,
                        "v_or_b32" => a | b,
                        "v_add_nc_u32" => a.wrapping_add(b),
                        "v_sub_nc_u32" => a.wrapping_sub(b),
                        "v_lshrrev_b32" => b >> (a & 31),
                        "v_lshlrev_b32" => b << (a & 31),
                        _ => (a & 0xff_ffff).wrapping_mul(b & 0xff_ffff),
                    };
                    self.set(ops[0], r);
                }
                "v_or3_b32" => {
                    let r = self.value(ops[1]) | self.value(ops[2]) | self.value(ops[3]);
                    self.set(ops[0], r);
                }
                "v_bfe_u32" => {
                    let (x, off, width) = (self.value(ops[1]), self.value(ops[2]) & 31, self.value(ops[3]) & 31);
                    let r = if width == 0 { 0 } else { (x >> off) & ((1u64 << width) - 1) as u32 };
                    self.set(ops[0], r);
                }
                "v_lshlrev_b64" => {
                    let (sh, x) = (self.value(ops[1]) & 63, self.pair(ops[2]));
                    self.set_pair(ops[0], x << sh);
                }
                "v_add_co_u32" => {
                    let (a, b) = (self.value(ops[2]), self.value(ops[3]));
                    let (r, carry) = a.overflowing_add(b);
                    self.set(ops[0], r);
                    self.set(ops[1], bit(carry));
                }
                "v_add_co_ci_u32" => {
                    let (a, b, c) = (self.value(ops[2]), self.value(ops[3]), self.value(ops[4]) & 1);
                    let r = u64::from(a) + u64::from(b) + u64::from(c);
                    self.set(ops[0], r as u32);
                    self.set(ops[1], bit(r >> 32 != 0));
                }
                "v_cndmask_b32" => {
                    let r = if self.value(ops[3]) & 1 != 0 { self.value(ops[2]) } else { self.value(ops[1]) };
                    self.set(ops[0], r);
                }
                "v_mul_f32" | "v_sub_f32" => {
                    let r = if name == "v_mul_f32" { f(self, 1) * f(self, 2) } else { f(self, 1) - f(self, 2) };
                    self.set(ops[0], r.to_bits());
                }
                "v_mac_f32" => {
                    let p = f(self, 1) * f(self, 2);
                    let r = p + f(self, 0);
                    self.set(ops[0], r.to_bits());
                }
                "v_mad_f32" => {
                    let p = f(self, 1) * f(self, 2);
                    let r = p + f(self, 3);
                    self.set(ops[0], r.to_bits());
                }
                "v_rsq_f32" => {
                    let r = rsq(f(self, 1));
                    self.set(ops[0], r.to_bits());
                }
                _ if name.starts_with("global_load_dword") => {
                    let n = match name {
                        "global_load_dword" => 1,
                        "global_load_dwordx3" => 3,
                        "global_load_dwordx4" => 4,
                        _ => panic!("{text}"),
                    };
                    let offset = ops[2].split_once("inst_offset:").map_or(0, |(_, o)| o.parse::<u64>().unwrap());
                    let at = self.pair(ops[1]) + offset;
                    let (kind, first) = match range(ops[0]) {
                        Some((kind, a, _)) => (kind, a),
                        None => ('v', ops[0][1..].parse().unwrap()),
                    };
                    for k in 0..n {
                        assert!(self.memory.contains_key(&(at + 4 * u64::from(k))), "{text} at {:#x}: {at:#x}", inst.offset);
                        let v = self.load(at + 4 * u64::from(k));
                        self.set(&format!("{kind}{}", first + k), v);
                    }
                }
                _ => panic!("not run here: {text} at {:#x}", inst.offset),
            }
        }
    }
}

fn compare(op: &str, a: u32, b: u32) -> bool {
    match op {
        "lt_u32" => a < b,
        "gt_u32" => a > b,
        "eq_u32" => a == b,
        "ne_u32" => a != b,
        "gt_i32" => (a as i32) > (b as i32),
        "lt_i32" => (a as i32) < (b as i32),
        _ => panic!("compare {op}"),
    }
}

/// A program of the family as its tests name it.
struct Program {
    switch: &'static str,
    normals: &'static [usize],
}

const PROGRAMS: [Program; 2] = [
    Program { switch: "VICTORY_REFLECT_RAYS_CONTAINER", normals: &[0x1dc8, 0x4968, 0x7554, 0x8bb4] },
    Program { switch: "VICTORY_REFLECT_RAYS_TWIN_CONTAINER", normals: &[0x1f0c, 0x35c8] },
];

fn native(bytes: &[u8]) -> crate::NativeProgram {
    let c = crate::Container::parse(bytes).unwrap();
    let dxil = c.part(crate::FourCC::DXIL).unwrap();
    let mut programs = crate::native_programs(dxil.data).unwrap();
    crate::native::translated_program(&mut programs).unwrap().clone()
}

/// The register operand `k` of the first instruction from `list[from]` on
/// whose text starts with `prefix` and holds `with`; its index.
fn find(list: &[crate::gfx10::Instruction], from: usize, prefix: &str, with: &str) -> (usize, String) {
    let n = (from..list.len())
        .find(|&n| {
            let t = list[n].text(false);
            t.starts_with(prefix) && t.contains(with)
        })
        .unwrap_or_else(|| panic!("no {prefix} {with} after {:#x}", list[from].offset));
    (n, list[n].text(false))
}

/// Each normal block of each program, run on one lane over a node built
/// for random triangles (each kind of triangle in a node, each order of
/// its vertices), words that scale and turn (the program's own table),
/// matrices and both faces: what [`title_normal`] gives, bit for bit.
#[test]
fn the_title_normal_blocks_are_the_reference() {
    for program in &PROGRAMS {
        let Some(path) = std::env::var_os(program.switch) else {
            eprintln!("{} names no container; skipped", program.switch);
            continue;
        };
        let native = native(&std::fs::read(path).unwrap());
        let code = native.patched_code();
        let list = crate::gfx10::decode(&code).unwrap();
        let code_dword = |at: u32| u32::from_le_bytes(code[at as usize..at as usize + 4].try_into().unwrap());
        let code_base = 0x7_0000_0000u64;
        let mut rng = Rng(0x5eed_0f_9e0d_0001);
        for &slot_mov in program.normals {
            let at_mov = list.iter().position(|x| x.offset == slot_mov).unwrap();
            // From the lane mask's save before it to the face's sign times
            // the third row.
            let start = (0..at_mov).rev().find(|&n| list[n].text(false).starts_with("s_and_saveexec_b32")).unwrap();
            let saved = list[start].text(false);
            let mask = saved.split(", ").nth(1).unwrap().to_owned();
            let (_, kind_text) = find(&list, start, "v_and_b32", ", 7, v");
            let pointer = kind_text.rsplit(", ").next().unwrap().to_owned();
            let (_, inst_text) = find(&list, start, "v_or_b32", ", 60, v");
            let inst_lo: u32 = inst_text.rsplit(", v").next().unwrap().parse().unwrap();
            let (_, face_text) = find(&list, start, "v_cmp_eq_u32", "lit(0x000000fe)");
            let face = face_text.rsplit(", ").next().unwrap().to_owned();
            let (getpc, _) = find(&list, at_mov, "s_getpc_b64", "");
            let literal = list[getpc + 1].words[1];
            let table_at = (list[getpc].offset as u32 + 4).wrapping_add(literal);
            let (sign, _) = find(&list, at_mov, "v_cndmask_b32", "-1.0, 1.0");
            let muls: Vec<usize> = (sign + 1..list.len()).filter(|&n| list[n].text(false).starts_with("v_mul_f32")).take(3).collect();
            let outs: Vec<String> = muls.iter().map(|&n| list[n].text(false)["v_mul_f32 ".len()..].split(", ").next().unwrap().to_owned()).collect();
            for case in 0..400 {
                let (a, b, c) = (rng.vector(), rng.vector(), rng.vector());
                let word = match case % 4 {
                    0 => rng.below(0x0100_0000),
                    1 => 0x8000_0000 | (0x7c + rng.below(8)) | (0x7c + rng.below(8)) << 8 | (0x7c + rng.below(8)) << 16,
                    2 => (1 + rng.below(63)) << 24 | rng.below(0x0100_0000),
                    _ => 0x8000_0000 | (rng.below(64)) << 24 | (0x7c + rng.below(8)) | (0x7c + rng.below(8)) << 8 | 0x7e << 16,
                };
                let rows: [f32; 12] = std::array::from_fn(|_| rng.float());
                let kind_of_hit = if rng.below(2) == 0 { 0xfe } else { 0xff };
                // The node: triangle `t`'s vertices at their places, its I
                // and J slots picked among the triangle's three.
                let t = rng.below(4);
                let (i_pos, j_pos) = loop {
                    let (i, j) = (rng.below(3), rng.below(3));
                    if i != j {
                        break (i, j);
                    }
                };
                let other = 3 - i_pos - j_pos;
                let places = crate::bvh::TRIANGLE_VERTICES[t as usize];
                let mut node = [0u32; 16];
                for w in node.iter_mut() {
                    *w = rng.float().to_bits();
                }
                for (pos, v) in [(other, a), (i_pos, b), (j_pos, c)] {
                    let n = places[pos as usize] as usize;
                    for k in 0..3 {
                        node[3 * n + k] = v[k].to_bits();
                    }
                }
                let byte = i_pos | j_pos << 2;
                node[15] = (rng.next() & !(0xff << (8 * t))) | byte << (8 * t);
                let (inst, blas, node_index) = (0x10_0000u64, 0x2000_0000u64, 0x123u64);
                let tri = blas + (node_index << 6);
                let mut memory = HashMap::new();
                memory.insert(inst + 60, (blas >> 8) as u32);
                memory.insert(blas + 60, word);
                for (n, w) in node.iter().enumerate() {
                    memory.insert(tri + 4 * n as u64, *w);
                }
                for (n, r) in rows.iter().enumerate() {
                    memory.insert(inst + 4 * n as u64, r.to_bits());
                }
                // (+48..+59 the id, mask and flags; +60 the bottom level)
                for n in 0..3 {
                    memory.insert(inst + 48 + 4 * n, rng.next());
                }
                for at in (0..code.len() as u64 - 3).step_by(4) {
                    memory.insert(code_base + at, code_dword(at as u32));
                }
                let mut lane = Lane { regs: HashMap::new(), exec: true, scc: false, memory, code_base };
                lane.set(&mask, 1);
                lane.set(&pointer, ((node_index << 3) | u64::from(t)) as u32);
                lane.set(&format!("v{inst_lo}"), inst as u32);
                lane.set(&format!("v{}", inst_lo + 1), (inst >> 32) as u32);
                lane.set(&face, kind_of_hit);
                lane.run(&list, start, *muls.last().unwrap());
                let got = [0, 1, 2].map(|k| lane.get(&outs[k]));
                let want = title_normal(a, b, c, word, &code_dword, table_at, rows, kind_of_hit).map(f32::to_bits);
                assert_eq!(got, want, "{} block {slot_mov:#x} case {case}: word {word:#x} kind {t}", program.switch);
            }
            // What the table holds: entries whose 3x3 is a signed
            // permutation (a turn the cross product goes through exactly).
            let entry = |o: u32| -> Vec<f32> { (0..9).map(|n| f32::from_bits(code_dword(table_at + 36 * o + 4 * n))).collect() };
            let permutations = (1..64)
                .filter(|&o| {
                    let m = entry(o);
                    m.iter().all(|x| [0.0, 1.0, -1.0].contains(x))
                        && (0..3).all(|r| m[3 * r..3 * r + 3].iter().filter(|x| **x != 0.0).count() == 1)
                })
                .count();
            eprintln!(
                "{} block {slot_mov:#x}: table at {table_at:#x} (entries 1-63: {permutations} signed permutations; entry 1 {:?}), 400 cases alike",
                program.switch,
                entry(1)
            );
        }
    }
}

// ---------------------------------------------------------------------------
// The stand-in on numbers.

/// The stand-in's reads as functions of the test's own, which
/// [`fold::given_with`] answers from the record, memory and table.
struct Numbers {
    s: Shader,
    record: V,
    title: V,
    table: V,
}

impl Numbers {
    fn new() -> Numbers {
        let mut s = Shader::new(false);
        let (i32t, i1) = (s.t.i32, s.t.i1);
        let one = s.m.func_ty(i32t, vec![i32t]);
        s.m.ptr(one);
        let three = s.m.func_ty(i32t, vec![i32t, i32t, i1]);
        s.m.ptr(three);
        let record = s.m.function("dx.op.georecord.record", one, None, false);
        let title = s.m.function("dx.op.georecord.title", three, None, false);
        let table = s.m.function("dx.op.georecord.table", one, None, false);
        Numbers { s, record, title, table }
    }
}

impl Reads for Numbers {
    fn at(&mut self) -> (&mut Shader, usize) {
        let entry = self.s.entry;
        (&mut self.s, entry)
    }

    fn record(&mut self, byte: V) -> Result<V, Why> {
        let entry = self.s.entry;
        Ok(self.s.m.call(entry, self.record, vec![byte]))
    }

    fn title(&mut self, lo: V, hi: V, guard: V) -> Result<V, Why> {
        let entry = self.s.entry;
        Ok(self.s.m.call(entry, self.title, vec![lo, hi, guard]))
    }

    fn table(&mut self, byte: V) -> Result<V, Why> {
        let entry = self.s.entry;
        Ok(self.s.m.call(entry, self.table, vec![byte]))
    }
}

/// The stand-in for `hit` (its ids and face as constants) over `record`,
/// `memory` and `table` (at code byte `table_at`): whether it was served,
/// and the normal's bits.
fn stand_in(record: &[u8], memory: &HashMap<u64, u32>, table: &HashMap<u32, u32>, table_at: u32, ids: [u32; 3], front: bool) -> (u64, [u32; 3]) {
    let mut n = Numbers::new();
    let hit = Hit {
        instance: n.s.m.i32(ids[0]),
        geometry: n.s.m.i32(ids[1]),
        primitive: n.s.m.i32(ids[2]),
        front: n.s.m.bool(front),
    };
    let f = fetch(&mut n, hit).unwrap();
    let out = normal(&mut n, &f, table_at, hit.front).unwrap();
    let entry = n.s.entry;
    let (void, i32t, f32t) = (n.s.t.void, n.s.t.i32, n.s.t.f32);
    let served = n.s.m.cast(entry, Cast::ZExt, f.served, i32t);
    let sink_ty = n.s.m.func_ty(void, vec![i32t, f32t, f32t, f32t]);
    n.s.m.ptr(sink_ty);
    let sink = n.s.m.function("dx.op.sink", sink_ty, None, false);
    n.s.m.call(entry, sink, vec![served, out[0], out[1], out[2]]);
    let mut hook = |name: &str, args: &[Option<u64>]| -> Option<u64> {
        match name {
            "georecord.record" => {
                let b = args[0]? as usize;
                Some(u64::from(u32::from_le_bytes(record.get(b..b + 4)?.try_into().ok()?)))
            }
            "georecord.title" => {
                if args[2]? == 0 {
                    return Some(0);
                }
                let at = args[0]? | args[1]? << 32;
                assert!(at.is_multiple_of(4), "{at:#x}");
                Some(u64::from(*memory.get(&at).unwrap_or_else(|| panic!("a read at {at:#x} of memory the test did not give"))))
            }
            "georecord.table" => Some(u64::from(*table.get(&(args[0]? as u32)).unwrap_or(&0))),
            _ => None,
        }
    };
    let given: Vec<Given> = fold::given_with(&n.s.m, &mut hook);
    let sink = given.iter().find(|g| g.name == "sink").unwrap();
    let bits = |k: usize| sink.args[k].unwrap_or_else(|| panic!("operand {k} has no value")) as u32;
    (sink.args[0].unwrap(), [bits(1), bits(2), bits(3)])
}

fn put(memory: &mut HashMap<u64, u32>, at: u64, bytes: &[u8]) {
    assert!(at.is_multiple_of(4) && bytes.len().is_multiple_of(4));
    for (n, c) in bytes.chunks_exact(4).enumerate() {
        memory.insert(at + 4 * n as u64, u32::from_le_bytes(c.try_into().unwrap()));
    }
}

fn dwords(d: &[u32]) -> Vec<u8> {
    d.iter().flat_map(|w| w.to_le_bytes()).collect()
}

/// The stand-in against the title's arithmetic on the triangle the record
/// gives, over each format, word kind and face.
#[test]
fn the_stand_in_is_the_titles_normal_on_numbers() {
    let mut rng = Rng(0x0123_4567_89ab_cdef);
    let table_at = 0xd5a0u32;
    let table: HashMap<u32, u32> = (0..64 * 9).map(|n| (table_at + 4 * n, rng.float().to_bits())).collect();
    let table_dword = |at: u32| table[&at];
    // Vertex buffers: floats (stride 16) and format 16 (stride 8, block
    // before), 64 vertices each; index buffers of each format.
    let mut memory = HashMap::new();
    let (vb6, vb16) = (0x10_0000u64, 0x20_0020u64);
    let floats: Vec<[f32; 3]> = (0..64).map(|_| rng.vector()).collect();
    for (i, v) in floats.iter().enumerate() {
        put(&mut memory, vb6 + 16 * i as u64, &dwords(&[v[0].to_bits(), v[1].to_bits(), v[2].to_bits(), rng.next()]));
    }
    let packed: Vec<[u32; 2]> = (0..64).map(|_| [rng.next(), rng.next()]).collect();
    for (i, p) in packed.iter().enumerate() {
        put(&mut memory, vb16 + 8 * i as u64, &dwords(p));
    }
    let triangles: Vec<[u32; 3]> = (0..20).map(|_| [rng.below(64), rng.below(64), rng.below(64)]).collect();
    let (ib16, ib32, ib53) = (0x30_0000u64, 0x40_0000u64, 0x50_0000u64);
    let mut r16: Vec<u8> = vec![0xab, 0xcd];
    r16.extend(triangles.iter().flatten().flat_map(|&i| (i as u16).to_le_bytes()));
    r16.extend([0xef, 0x01]);
    put(&mut memory, ib16, &r16);
    put(&mut memory, ib32, &dwords(&triangles.iter().flatten().copied().collect::<Vec<_>>()));
    // Meshlets: one group of base 0 (its locals the indices themselves,
    // the index values the identity), then the 20 words.
    let mut m53 = dwords(&[1, 20, 0, 0, 0, 0, 0]);
    m53.extend(dwords(&triangles.iter().map(|t| t[0] | t[1] << 7 | t[2] << 14).collect::<Vec<_>>()));
    m53.extend((0..64u16).flat_map(u16::to_le_bytes));
    put(&mut memory, ib53, &m53);
    let turn = [0.8, -0.6, 0.0, 12.5, 0.6, 0.8, 0.0, -3.25, 0.0, 0.0, 1.0, 0.1];
    let scale: [f32; 12] = std::array::from_fn(|_| rng.float());
    let geometries = [
        Geometry::of(vb6, ib16 + 2, gr::R32G32B32_FLOAT, gr::R16_UINT, 16, 64, 60, 0),
        Geometry::of(vb6, ib32, gr::R32G32B32_FLOAT, gr::R32_UINT, 16, 64, 60, 0),
        Geometry::of(vb16, ib53, gr::QUANTIZED, gr::MESHLETS, 8, 64, 60, 0),
        Geometry::of(vb16, ib53, gr::QUANTIZED, gr::MESHLETS, 0x8008, 64, 60, 0),
        Geometry::of(vb6, 0, gr::R32G32B32_FLOAT, 0, 16, 60, 0, 0),
        Geometry::of(vb16, ib32, gr::QUANTIZED, gr::R32_UINT, 8, 64, 60, 0),
        Geometry::of(vb6, ib32, gr::R32G32B32_FLOAT, gr::R32_UINT, 16, 64, 60, 0x40),
        // Transforms the host read: a turn with a shift and a scale.
        Geometry::of_with(vb6, ib16 + 2, gr::R32G32B32_FLOAT, gr::R16_UINT, 16, 64, 60, 0x40, Some(turn)),
        Geometry::of_with(vb16, ib53, gr::QUANTIZED, gr::MESHLETS, 0x8008, 64, 60, 0x80, Some(scale)),
    ];
    let mut cases = 0;
    for mode in [0u32, 1, 2] {
        let mut block = dwords(&[rng.float().to_bits(), rng.float().to_bits(), rng.float().to_bits(), mode]);
        block.extend(dwords(&[rng.float().to_bits(), rng.float().to_bits(), rng.float().to_bits(), 0]));
        put(&mut memory, vb16 - gr::BLOCK, &block);
        let words = [
            0,
            rng.below(0x0100_0000),
            0x8000_0000 | 0x7c | 0x81 << 8 | 0x7f << 16,
            (1 + rng.below(63)) << 24,
            0x8000_0000 | (1 + rng.below(63)) << 24 | 0x7d | 0x80 << 8 | 0x82 << 16,
        ];
        for &word in &words {
            let matrix: [f32; 12] = std::array::from_fn(|_| rng.float());
            let instances = [
                Instance { geometries: None, word, matrix },
                Instance { geometries: Some((&geometries, 9)), word, matrix },
            ];
            let record = gr::build(&instances);
            for (g, geometry) in geometries.iter().enumerate() {
                for _ in 0..3 {
                    let prim = rng.below(20);
                    let front = rng.below(2) == 0;
                    let (served, got) = stand_in(&record, &memory, &table, table_at, [1, g as u32, prim], front);
                    let mut read = |at: u64| memory.get(&at).copied();
                    match gr::triangle(&record, &mut read, 1, g as u32, prim) {
                        Ok(t) => {
                            let [a, b, c] = t.positions;
                            let kind = if front { 0xfe } else { 0xff };
                            let want = title_normal(a, b, c, t.word, &table_dword, table_at, t.matrix, kind);
                            assert_eq!(served, 1, "geometry {g}");
                            assert_eq!(got, want.map(f32::to_bits), "mode {mode} word {word:#x} geometry {g} triangle {prim}");
                            cases += 1;
                        }
                        Err(why) => {
                            assert_eq!(geometry.why, gr::WHY_TRANSFORM, "{why:?}");
                            assert_eq!(served, 0);
                        }
                    }
                }
            }
            // No table, past the geometries, past the instances, no record.
            assert_eq!(stand_in(&record, &memory, &table, table_at, [0, 0, 0], true).0, 0);
            assert_eq!(stand_in(&record, &memory, &table, table_at, [1, geometries.len() as u32, 0], true).0, 0);
            assert_eq!(stand_in(&record, &memory, &table, table_at, [2, 0, 0], true).0, 0);
            // (the host binds 256 bytes of zeros where it has no record)
            assert_eq!(stand_in(&[0; 256], &memory, &table, table_at, [0, 0, 0], true).0, 0);
        }
    }
    assert_eq!(cases, 3 * 5 * 8 * 3);
}

/// The stand-in reads only through its reads (the record, title memory,
/// the table): every `dx.op` it makes itself is one of its three
/// reciprocal square roots.
#[test]
fn the_stand_in_reads_only_what_it_says() {
    let mut n = Numbers::new();
    let hit = Hit { instance: n.s.m.i32(0), geometry: n.s.m.i32(0), primitive: n.s.m.i32(0), front: n.s.m.bool(true) };
    let f = fetch(&mut n, hit).unwrap();
    normal(&mut n, &f, 0xd5a0, hit.front).unwrap();
    // Every dx.op the stand-in makes is a read of the test's or a float
    // operation: its rsqrt three times, nothing else.
    let ops: Vec<&String> = n.s.ops.iter().filter(|o| !o.starts_with("georecord.")).collect();
    assert_eq!(ops, ["unary.f32", "unary.f32", "unary.f32"]);
}
