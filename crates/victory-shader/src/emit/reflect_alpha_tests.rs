//! The reflection tracer's in-loop alpha test (`splice::reflect`,
//! `6d7fe7745ab9c6d8`) on numbers: the title's own instructions run on a
//! wave of 32 lanes against a reference written out instruction for
//! instruction, in its two forms.
//!
//! [`title_alpha`] is the test of loop 1 (0x1390-0x1a84) for one lane:
//! - with [`Wave::Own`] each lane reads through its own views (the
//!   per-lane form: the physically intended result, `rays-lane`);
//! - with [`Wave::Console`] the three values the console reads for the
//!   wave are given as the wave has them: the vertex buffer's view of the
//!   first lane at 0x1768 (`v_readfirstlane_b32`, no loop), and the height
//!   less 1 (0x195c) and the base level (0x1994) of the texture of the
//!   LAST turn of their descriptor loops (the lanes left last: the group
//!   whose first lane is the highest).
//!
//! On the title's container (`VICTORY_REFLECT_RAYS_CONTAINER`; skipped
//! without) a 32-lane run of the code ([`Machine`]: EXEC, the masked
//! branches, the ten descriptor loops and the wave's reads as the
//! hardware runs them) gives, for every lane, what the console form of
//! the reference gives, bit for bit: accepted or not, the rejection count
//! left (v26 against v19, a rejected kind-3 surface adding the whole
//! budget), and the sample's texture, coordinates and level. Where every
//! alpha-tested material has the same `t339[m]` dword 4 and textures of
//! the same dword 2 bits 14-29 and dword 3 bits 12-15 (`splice::reflect`'s
//! condition), the two forms agree in every lane; where it does not, they
//! do not (in the runs below, somewhere).
//!
//! `v_log_f32`, `v_sqrt_f32` are the host CPU's in both (the console's are
//! approximate: both run the same operation on the same operands, which
//! is what is compared); a sample is the test's function of its operands.

use std::collections::HashMap;

/// A small xorshift: the same inputs each run.
pub(super) struct Rng(pub u64);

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

    /// A finite float in [lo, hi).
    fn range(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * (self.below(1 << 20) as f32 / (1 << 20) as f32)
    }
}

/// The test's memory: dwords it gave, and every other dword a function of
/// its address (so that an index buffer and its meshlet table can be read
/// anywhere, as the code computes).
#[derive(Clone, Default)]
pub(super) struct Memory {
    pub given: HashMap<u64, u32>,
}

impl Memory {
    pub fn read(&self, at: u64) -> u32 {
        assert_eq!(at & 3, 0, "a dword read at {at:#x}");
        if let Some(&v) = self.given.get(&at) {
            return v;
        }
        let mut x = at.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0x5bd1_e995;
        x ^= x >> 29;
        x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
        x ^= x >> 32;
        x as u32
    }

    pub fn put(&mut self, at: u64, words: &[u32]) {
        for (k, &w) in words.iter().enumerate() {
            self.given.insert(at + 4 * k as u64, w);
        }
    }

    /// A buffer descriptor's base address and stride (GFX10: dword 0, dword
    /// 1 bits 0-15, its stride bits 16-29).
    pub fn base(d: &[u32]) -> (u64, u32) {
        (u64::from(d[0]) | u64::from(d[1] & 0xffff) << 32, d[1] >> 16 & 0x3fff)
    }

    /// `buffer_load_*` of dword `k` at byte `byte` of the buffer `d`.
    pub fn buffer(&self, d: &[u32], byte: u32, k: u32) -> u32 {
        let (base, _) = Self::base(d);
        self.read(base + u64::from(byte) + 4 * u64::from(k))
    }

    /// The same at index `index` (`idxen`).
    pub fn indexed(&self, d: &[u32], index: u32, byte: u32, k: u32) -> u32 {
        let (_, stride) = Self::base(d);
        self.buffer(d, index.wrapping_mul(stride).wrapping_add(byte), k)
    }
}

/// `BUF_FMT_16_16_SNORM`'s conversion of a half word.
pub(super) fn snorm(h: u32) -> f32 {
    (f32::from(h as u16 as i16) / 32767.0).max(-1.0)
}

/// The sample the test's textures give (alpha, `dmask 0x8`): a function
/// of the descriptor and the operands.
pub(super) fn texel(desc: &[u32; 8], u: f32, v: f32, level: f32) -> f32 {
    let mut x = u64::from(desc[0]) ^ u64::from(u.to_bits()) << 7 ^ u64::from(v.to_bits()) << 29 ^ u64::from(level.to_bits()) << 3;
    x = x.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    x ^= x >> 31;
    (x & 0xff) as f32 / 255.0 * 0.2
}

/// What one lane gives the alpha test of loop 1 at 0x1390 (the registers
/// as the console's walk leaves them there).
#[derive(Clone, Copy, Debug)]
pub(super) struct Lane {
    /// v26, v19: rejections so far, the ray's budget.
    pub v26: u32,
    pub v19: u32,
    /// v[69]:v[73]: the instance node's address.
    pub inst: u64,
    /// v25: the triangle node's pointer; v63: the instance's contribution.
    pub v25: u32,
    pub v63: u32,
    /// s16: the lanes whose node pointers (v25, v35) are not 0.
    pub s16: bool,
    /// v60, v61: the barycentrics; v52: the candidate's distance.
    pub v60: f32,
    pub v61: f32,
    pub v52: f32,
    /// v20, v21, v23, v24: the cone's spread and the three it measures.
    pub v20: f32,
    pub v21: f32,
    pub v23: f32,
    pub v24: f32,
    /// Template B: the lane is one whose alpha test is off (`s15`, `s55`:
    /// its ray's `v28` was not -1).
    pub off: bool,
}

/// What the test leaves in a lane.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Left {
    /// v64 at 0x1a84: -1 the candidate is accepted, 0 rejected.
    pub v64: u32,
    pub v26: u32,
    /// The sample: its texture's descriptor and its coordinates and level.
    pub sample: Option<([u32; 8], [u32; 3])>,
}

/// Which views a lane reads through (see the module notes).
#[derive(Clone, Copy)]
pub(super) enum Wave {
    Own,
    /// The vertex view's offset the first lane reads (`t339[m]` dword 4
    /// times 32), and the texture descriptor of the last turn.
    Console { vertex: u32, last: [u32; 8] },
}

/// The heap's view at byte `offset` from its base `heap`, `n` dwords.
pub(super) fn view<const N: usize>(mem: &Memory, heap: u64, offset: u32) -> [u32; N] {
    std::array::from_fn(|k| mem.read(heap + u64::from(offset) + 4 * k as u64))
}

/// The title's alpha test of loop 1 (0x1390-0x1a84), one lane, instruction
/// for instruction (its registers as names): `t339` the material buffer's
/// descriptor (s[40:43]), `heap` the view heap's address (s[10:11]).
pub(super) fn title_alpha(l: &Lane, mem: &Memory, t339: &[u32; 4], heap: u64, wave: Wave) -> (Left, [u32; 4]) {
    let g = |at: u64| mem.read(at);
    let mut v26 = l.v26;
    // 0x1390 v_mov_b32 v65, -1; 0x1398 v_cmpx_lt_u32 exec, v26, v19
    let mut v65 = u32::MAX;
    let mut sample = None;
    let mut m_out = [0; 4];
    if v26 < l.v19 {
        // 0x13a8-0x13b8: v64 = 1 (it was -1); 0x13b0 the instance's +48
        let mut v64 = 1u32;
        let word48 = g(l.inst + 48);
        // 0x13c4-0x13cc: bit 23 of its ID: alpha tested
        if word48 >> 23 & 1 == 1 {
            let v63 = l.v63 & 0x3fff; // 0x13d8
            // 0x13e0-0x1440: the geometry's index through the triangle node
            let mut geometry = 0u32;
            let blas = u64::from(g(l.inst + 60)) << 8;
            let node = blas + (u64::from(l.v25 >> 3) << 6);
            if l.s16 {
                geometry = g(node + 48) >> 8;
            }
            let v68 = geometry.wrapping_add(v63); // 0x1444: m
            // 0x144c-0x146c: t339[m] dwords 0, 1, 3, 4 and 17-20
            let d = |k: u32| mem.indexed(t339, v68, 4 * k, 0);
            let d0 = d(0);
            m_out = [v68, d0, d(3), d(4)];
            // 0x1448, 0x1474-0x14e0: the primitive's field of the node
            let mut v76 = u32::MAX;
            if l.s16 {
                let slot = l.v25 & 7;
                let off = if 2 > slot { slot * 4 + 52 } else { 52 };
                v76 = g(node + u64::from(off));
            }
            let kind = d0 & 7; // 0x19bc
            let (td, [u, v, level]) = title_sample(l, mem, t339, heap, wave, v68, v76, kind == 3);
            let alpha = texel(&td, u, v, level); // 0x1a30
            sample = Some((td, [u.to_bits(), v.to_bits(), level.to_bits()]));
            let add = if kind == 3 { l.v19 } else { 1 }; // 0x1a4c
            let passed = 0.1f32 <= alpha; // 0x1a54
            let v63 = add.wrapping_add(v26); // 0x1a5c
            v64 = u32::from(passed); // 0x1a60
            v26 = if passed { v26 } else { v63 }; // 0x1a68
        }
        // 0x1a74, 0x1a78
        v65 = if v64 != 0 { u32::MAX } else { 0 };
    }
    (Left { v64: v65, v26, sample }, m_out)
}

/// Template B's `m` for a lane (the candidate code before the test,
/// 0x3e74-0x3ef4): the geometry's index through the triangle node where
/// the lane's node pointers are not 0 (else 0), plus the instance's +52
/// word's low 14 bits.
pub(super) fn title_m_b(l: &Lane, mem: &Memory) -> u32 {
    let blas = u64::from(mem.read(l.inst + 60)) << 8;
    let node = blas + (u64::from(l.v25 >> 3) << 6);
    let geometry = if l.s16 { mem.read(node + 48) >> 8 } else { 0 };
    geometry.wrapping_add(l.v63 & 0x3fff)
}

/// The title's alpha test of template B (loop 3's, 0x3f48-0x4568; loops
/// 4 and 6 are the same instructions in another schedule), one lane, as
/// [`title_alpha`]: no lane leaves at the budget (`v_cmp_ge_u32 vcc, v34,
/// v19` only masks: a lane past it, or whose alpha test is off, keeps -1
/// and its budget), no bit 23 is read (every candidate the class code
/// hands it is tested), the level is never 3, the bound is `t339[m]` dword
/// 21 (`alpha >= bound`, 0x4558), and a rejection adds 1 to the budget
/// (`v_add_co_ci_u32 .., 0, v34, vcc` of `!(alpha >= bound)`, 0x4564).
/// [`Lane::v26`] stands for the budget (v34), `v60`, `v61` the
/// barycentrics (v59, v60), `v52` the distance (v51).
pub(super) fn title_alpha_b(l: &Lane, mem: &Memory, t339: &[u32; 4], heap: u64, wave: Wave) -> (Left, [u32; 4]) {
    let m = title_m_b(l, mem);
    let d = |k: u32| mem.indexed(t339, m, 4 * k, 0);
    let m_out = [m, d(0), d(3), d(4)];
    // 0x3f48-0x3f5c: v64 = -1, v62 = v34; the test where v34 < v19 and on
    let (mut v64, mut v62, mut sample) = (u32::MAX, l.v26, None);
    if !(l.v26 >= l.v19 || l.off) {
        let bound = f32::from_bits(d(21)); // 0x3f88
        // 0x3f90-0x4000: the primitive's field of the node (s16's lanes)
        let mut v75 = u32::MAX;
        if l.s16 {
            let blas = u64::from(mem.read(l.inst + 60)) << 8;
            let node = blas + (u64::from(l.v25 >> 3) << 6);
            let slot = l.v25 & 7;
            v75 = mem.read(node + u64::from(if slot < 2 { 52 + 4 * slot } else { 52 }));
        }
        let (td, [u, v, level]) = title_sample(l, mem, t339, heap, wave, m, v75, false);
        let alpha = texel(&td, u, v, level); // 0x4538
        sample = Some((td, [u.to_bits(), v.to_bits(), level.to_bits()]));
        let passed = alpha >= bound; // 0x4558
        v64 = if passed { u32::MAX } else { 0 }; // 0x455c
        v62 = l.v26.wrapping_add(u32::from(!passed)); // 0x4564, 0x4568
    }
    (Left { v64, v26: v62, sample }, m_out)
}

/// The sample's texture and its coordinates and level (template A,
/// loop 1: 0x14e4-0x1a00; template B, loop 3: 0x4004-0x4514, the same
/// instructions in another schedule), one lane: `m` the material, `v76`
/// the triangle node's primitive field (-1 where the lane's node pointers
/// are 0), `kind3` a kind-3 surface of template A (its level 3).
#[allow(clippy::too_many_arguments)]
fn title_sample(l: &Lane, mem: &Memory, t339: &[u32; 4], heap: u64, wave: Wave, m: u32, v76: u32, kind3: bool) -> ([u32; 8], [f32; 3]) {
    let f = f32::from_bits;
    let d = |k: u32| mem.indexed(t339, m, 4 * k, 0);
    let (d1, d3, d4) = (d(1), d(3), d(4));
    let (d17, d18, d19, d20) = (f(d(17)), f(d(18)), f(d(19)), f(d(20)));
    let w = 1.0 - l.v60 - l.v61; // 0x14e4, 0x14f8 (v69)
    // The index view, its own in every turn of its loops.
    let iv: [u32; 4] = view(mem, heap, d3 << 5);
    let b = |byte: u32| mem.buffer(&iv, byte, 0);
    // 0x1520: header, dwords 0 and 1
    let (h0, h1) = (b(0), b(4));
    let v73 = h0 << 4; // 0x1538
    let mut v75 = (v73 & 0x001f_fff0) | 12; // 0x1544
    let v76 = (v76 << 2).wrapping_add(v75); // 0x1550
    let mlet = b(v76); // 0x1578
    let v76 = (mlet >> 17) & 0x7ff0; // 0x1590, 0x159c
    let (v77, v78) = (b(v76.wrapping_add(12)), b(v76.wrapping_add(16))); // 0x15c8
    let v76 = v78 & 0xffff; // 0x15e0
    let v77 = v77 << 2; // 0x15e8
    let v74 = h1 << 2; // 0x15ec
    let v76 = (v77 & 0x0001_0000) | v76; // 0x15f8
    let v77 = mlet << 1; // 0x1604
    let v76 = v76 << 1; // 0x1608
    v75 = v75.wrapping_add(v74).wrapping_add(v76); // 0x160c
    let v74 = v77 & 0xfe; // 0x1614
    let v74 = v75.wrapping_add(v74); // 0x161c
    let v76 = v74 & 0x7fff_fffc; // 0x1620
    let v77 = b(v76); // 0x1648
    let v76 = (mlet >> 6) & 0xfe; // 0x165c, 0x1678
    let v74 = (v74 >> 1) & 1; // 0x1660, 0x1680
    let (v78, v77) = (v77 >> 16, v77 & 0xffff); // 0x1668, 0x166c
    let v76 = v75.wrapping_add(v76); // 0x1688
    let v74 = if v74 == 1 { v78 } else { v77 }; // 0x168c, 0x1690
    let v77 = v76 & 0x7fff_fffc; // 0x1694
    let v78 = b(v77); // 0x16c0
    let v73 = (mlet >> 13) & 0xfe; // 0x16d4, 0x16f0
    let v76 = (v76 >> 1) & 1; // 0x16d8, 0x16f8
    let (v77, v78) = (v78 >> 16, v78 & 0xffff); // 0x16e0, 0x16e4
    let v75 = v75.wrapping_add(v73); // 0x1700
    let v73 = if v76 == 1 { v77 } else { v78 }; // 0x1704, 0x1710
    let v76 = v75 & 0x7fff_fffc; // 0x1708
    let v77 = b(v76); // 0x1738
    let v71 = d4 << 5; // 0x174c
    let v72 = (v75 >> 1) & 1; // 0x1750, 0x176c
    let v70 = (d1 >> 6) & 1; // 0x1754, 0x1770
    let (v75, v76) = (v77 >> 16, v77 & 0xffff); // 0x175c, 0x1760
    let v76 = if v72 == 1 { v75 } else { v76 }; // 0x177c, 0x1780
    let (v77, v74) = if v70 == 1 { (v76, v74) } else { (v74, v76) }; // 0x1784-0x178c
    // 0x1768: the vertex view, the first lane's on the console
    let vertex = match wave {
        Wave::Own => v71,
        Wave::Console { vertex, .. } => vertex,
    };
    let vv: [u32; 4] = view(mem, heap, vertex);
    let hdr = mem.buffer(&vv, 12, 0); // 0x1794
    let v75 = (hdr >> 7) & 0x01ff_fffc; // 0x17a0, 0x17ac
    let v70 = hdr >> 3; // 0x17a4
    let format = hdr & 15; // 0x17a8
    let v72 = v70 & 60; // 0x17b4
    let u24 = |a: u32, b: u32, c: u32| (a & 0xff_ffff).wrapping_mul(b & 0xff_ffff).wrapping_add(c);
    // 0x17b8-0x18a0: two floats, or two snorm halves times dword 31
    let uv = |at: u32| -> (f32, f32) {
        if format == 2 {
            (f(mem.buffer(&vv, at, 0)), f(mem.buffer(&vv, at, 1)))
        } else {
            let scale = f(mem.buffer(&vv, 124, 0));
            let x = mem.buffer(&vv, at, 0);
            (scale * snorm(x & 0xffff), scale * snorm(x >> 16))
        }
    };
    let (x0, y0) = uv(u24(v77, v72, v75)); // 0x17bc (v70, v71)
    let (x1, y1) = uv(u24(v72, v73, v75)); // 0x180c (v76, v77)
    let (x2, y2) = uv(u24(v72, v74, v75)); // 0x1854 (v72, v73)
    let tex = d(13); // 0x18a4 (v74)
    let mac = |d: f32, a: f32, b: f32| {
        let p = a * b;
        p + d
    };
    let mut v68 = l.v23 * l.v23; // 0x18ac
    let mut v75 = l.v60 * x1; // 0x18b4
    let mut v76 = l.v60 * y1; // 0x18b8
    v68 = mac(v68, l.v24, l.v24); // 0x18c4
    v75 = mac(v75, w, x0); // 0x18c8
    v76 = mac(v76, w, y0); // 0x18cc
    let v69 = 0.0 + l.v20; // 0x18d0
    v68 = mac(v68, l.v21, l.v21); // 0x18d4
    v75 = mac(v75, l.v61, x2); // 0x18d8
    v76 = mac(v76, l.v61, y2); // 0x18dc
    v68 = v68.sqrt(); // 0x18e0
    let u = d17 * v75 + d19; // 0x18e4
    let v = d18 * v76 + d20; // 0x18ec
    v68 = v68 * 0.0 + 0.0; // 0x18f4
    v68 = mac(v68, v69, l.v52); // 0x18fc
    // 0x1904-0x1930: the texture's width, the lane's own
    let td: [u32; 8] = view(mem, heap, tex << 5);
    let v67 = ((u64::from(td[2]) << 32 | u64::from(td[1])) >> 30) as u32; // 0x191c
    let v67 = (v67 & 0xffff).wrapping_add(1); // 0x1940
    // 0x195c, 0x1994: height less 1 and base level, the last turn's on the console
    let last = match wave {
        Wave::Own => td,
        Wave::Console { last, .. } => last,
    };
    let s50 = ((last[2] >> 14) & 0xffff).wrapping_add(1); // 0x195c, 0x1974
    let base = (last[3] >> 12) & 15; // 0x1994
    let v67 = v67 >> base; // 0x19ac
    let v69 = s50 >> base; // 0x19b0
    v68 = v68 + v68; // 0x19b8
    let v67 = v67 as i32 as f32; // 0x19c4
    let v69 = v69 as i32 as f32; // 0x19c8
    v68 = v68.log2(); // 0x19cc
    let v67 = v67.min(v69); // 0x19d8
    let v67 = v67.log2(); // 0x19dc
    v68 = 7.0 + v68; // 0x19e0
    v68 = 0.0f32.max(v68); // 0x19e8
    let v67 = -1.0 + v67; // 0x19ec
    let v67 = -5.0 + v67; // 0x19f0
    let v67 = 0.0f32.max(v67); // 0x19f8
    let v67 = v68.min(v67); // 0x19fc
    let level = if kind3 { 3.0 } else { v67 }; // A: 0x19d0, 0x1a00
    (td, [u, v, level])
}

// ---------------------------------------------------------------------------
// The title's code, 32 lanes.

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

fn compare(op: &str, a: u32, b: u32) -> bool {
    let (x, y) = (f32::from_bits(a), f32::from_bits(b));
    match op {
        "lt_u32" => a < b,
        "ge_u32" => a >= b,
        "gt_u32" => a > b,
        "eq_u32" => a == b,
        "ne_u32" => a != b,
        "le_f32" => x <= y,
        "ge_f32" => x >= y,
        "nge_f32" => !(x >= y),
        "lt_f32" => x < y,
        "gt_f32" => x > y,
        _ => panic!("compare {op}"),
    }
}

fn is_vgpr(t: &str) -> bool {
    t.starts_with('v') && t[1..].starts_with(|c: char| c.is_ascii_digit())
}

/// A wave32 running decoded instructions by their text: SGPRs (VCC
/// among them) and EXEC the wave's, VGPRs each lane's; memory.
pub(super) struct Machine<'m> {
    pub s: HashMap<String, u32>,
    pub v: Vec<HashMap<String, u32>>,
    pub exec: u32,
    pub scc: bool,
    pub mem: &'m Memory,
    /// Each sample: its lane, texture, coordinates and level.
    pub samples: Vec<(usize, [u32; 8], [u32; 3])>,
}

impl Machine<'_> {
    fn sget(&self, name: &str) -> u32 {
        if name == "exec_lo" {
            return self.exec;
        }
        *self.s.get(name).unwrap_or_else(|| panic!("{name} read before it is written"))
    }

    fn sset(&mut self, name: &str, value: u32) {
        if name == "exec_lo" {
            self.exec = value;
        } else {
            self.s.insert(name.to_owned(), value);
        }
    }

    /// Operand `t` in lane `l`.
    fn value(&self, l: usize, t: &str) -> u32 {
        let t = t.split(' ').next().unwrap();
        if let Some(r) = t.strip_prefix('-').filter(|r| r.starts_with('v') || r.starts_with('s')) {
            return self.value(l, r) ^ 0x8000_0000;
        }
        if let Some(n) = number(t) {
            return n;
        }
        if is_vgpr(t) {
            return *self.v[l].get(t).unwrap_or_else(|| panic!("{t} read before it is written in lane {l}"));
        }
        self.sget(t)
    }

    fn vset(&mut self, l: usize, name: &str, value: u32) {
        if is_vgpr(name) {
            self.v[l].insert(name.to_owned(), value);
        } else {
            // a lane mask's bit
            let m = self.s.get(name).copied().unwrap_or(0);
            let m = if value & 1 != 0 { m | 1 << l } else { m & !(1 << l) };
            self.sset(name, m);
        }
    }

    fn sregs(&self, t: &str) -> Vec<u32> {
        let (_, a, n) = range(t).unwrap_or_else(|| panic!("a range: {t}"));
        (a..a + n).map(|k| self.sget(&format!("s{k}"))).collect()
    }

    fn vnames(t: &str) -> Vec<String> {
        match range(t) {
            Some((kind, a, n)) => (a..a + n).map(|k| format!("{kind}{k}")).collect(),
            None => vec![t.to_owned()],
        }
    }

    fn lanes(&self) -> impl Iterator<Item = usize> + use<> {
        let exec = self.exec;
        (0..32).filter(move |l| exec >> l & 1 != 0)
    }

    /// Runs `list[from..=to]`; branches go by label.
    pub fn run(&mut self, list: &[crate::gfx10::Instruction], from: usize, to: usize) {
        let mut i = from;
        let mut steps = 0;
        while i <= to {
            steps += 1;
            assert!(steps < 100_000, "no end");
            let inst = &list[i];
            let text = inst.text(false);
            let (name, rest) = text.split_once(' ').unwrap_or((&text, ""));
            let ops: Vec<&str> = if rest.is_empty() { Vec::new() } else { rest.split(", ").collect() };
            let modifiers = rest;
            i += 1;
            let jump = |at: &str| {
                let at = usize::from_str_radix(at.strip_prefix("label_").unwrap(), 16).unwrap();
                list.iter().position(|x| x.offset == at).unwrap()
            };
            match name {
                "s_waitcnt" | "s_nop" | "s_inst_prefetch" => {}
                "s_cbranch_execz" => {
                    if self.exec == 0 {
                        i = jump(ops[0]);
                    }
                }
                "s_cbranch_execnz" => {
                    if self.exec != 0 {
                        i = jump(ops[0]);
                    }
                }
                "s_mov_b32" => {
                    let v = self.value(0, ops[1]);
                    self.sset(ops[0], v);
                }
                "s_and_saveexec_b32" => {
                    let s = self.value(0, ops[1]);
                    let was = self.exec;
                    self.sset(ops[0], was);
                    self.exec = was & s;
                    self.scc = self.exec != 0;
                }
                "s_andn2_wrexec_b32" => {
                    let s = self.value(0, ops[1]);
                    self.exec = s & !self.exec;
                    self.sset(ops[0], self.exec);
                    self.scc = self.exec != 0;
                }
                "s_and_b32" | "s_or_b32" | "s_xor_b32" | "s_andn2_b32" => {
                    let (a, b) = (self.value(0, ops[1]), self.value(0, ops[2]));
                    let r = match name {
                        "s_and_b32" => a & b,
                        "s_or_b32" => a | b,
                        "s_andn2_b32" => a & !b,
                        _ => a ^ b,
                    };
                    self.scc = r != 0;
                    self.sset(ops[0], r);
                }
                "s_add_u32" => {
                    let (a, b) = (self.value(0, ops[1]), self.value(0, ops[2]));
                    let (r, carry) = a.overflowing_add(b);
                    self.scc = carry;
                    self.sset(ops[0], r);
                }
                "s_bfe_u32" => {
                    let (x, c) = (self.value(0, ops[1]), self.value(0, ops[2]));
                    let (off, width) = (c & 31, c >> 16 & 127);
                    let r = if width == 0 { 0 } else { (x >> off) & ((1u64 << width.min(32)) - 1) as u32 };
                    self.scc = r != 0;
                    self.sset(ops[0], r);
                }
                "s_load_dwordx4" | "s_load_dwordx8" => {
                    let n = if name.ends_with("x4") { 4 } else { 8 };
                    let base = self.sregs(ops[1]);
                    let at = (u64::from(base[0]) | u64::from(base[1] & 0xffff) << 32) + u64::from(self.value(0, ops[2]));
                    let (_, a, _) = range(ops[0]).unwrap();
                    for k in 0..n {
                        let w = self.mem.read(at + 4 * u64::from(k));
                        self.sset(&format!("s{}", a + k), w);
                    }
                }
                "v_readfirstlane_b32" => {
                    let first = self.lanes().next().expect("a first lane");
                    let v = self.value(first, ops[1]);
                    self.sset(ops[0], v);
                }
                _ if name.starts_with("v_cmpx_") => {
                    let op = name.trim_start_matches("v_cmpx_");
                    let mut exec = 0;
                    for l in self.lanes() {
                        if compare(op, self.value(l, ops[1]), self.value(l, ops[2])) {
                            exec |= 1 << l;
                        }
                    }
                    self.exec = exec;
                }
                _ if name.starts_with("v_cmp_") => {
                    let op = name.trim_start_matches("v_cmp_");
                    let mut mask = 0;
                    for l in self.lanes() {
                        if compare(op, self.value(l, ops[1]), self.value(l, ops[2])) {
                            mask |= 1 << l;
                        }
                    }
                    self.sset(ops[0], mask);
                }
                _ if name.starts_with("v_") || name.contains("buffer_load") || name.starts_with("global_load") || name.starts_with("image_") => {
                    for l in self.lanes().collect::<Vec<_>>() {
                        self.lane(l, inst.offset, name, &ops, modifiers, &text);
                    }
                }
                _ => panic!("not run here: {text} at {:#x}", inst.offset),
            }
        }
    }

    fn lane(&mut self, l: usize, offset: usize, name: &str, ops: &[&str], modifiers: &str, text: &str) {
        let x = |m: &Self, k: usize| m.value(l, ops[k]);
        let f = |m: &Self, k: usize| f32::from_bits(m.value(l, ops[k]));
        let mask = |m: &Self, k: usize| m.value(0, ops[k]) >> l & 1 != 0;
        let fset = |m: &mut Self, r: f32| m.vset(l, ops[0], r.to_bits());
        match name {
            "v_mov_b32" => {
                let v = x(self, 1);
                self.vset(l, ops[0], v);
            }
            "v_and_b32" | "v_or_b32" | "v_lshrrev_b32" | "v_lshlrev_b32" | "v_sub_nc_u32" => {
                let (a, b) = (x(self, 1), x(self, 2));
                let r = match name {
                    "v_and_b32" => a & b,
                    "v_or_b32" => a | b,
                    "v_sub_nc_u32" => a.wrapping_sub(b),
                    "v_lshrrev_b32" => b >> (a & 31),
                    _ => b << (a & 31),
                };
                self.vset(l, ops[0], r);
            }
            "v_add_nc_u32" => {
                let mut a = x(self, 1);
                if modifiers.contains("src0_sel:WORD_0") {
                    a &= 0xffff;
                } else {
                    assert!(!modifiers.contains("sel:"), "{text}");
                }
                let r = a.wrapping_add(x(self, 2));
                self.vset(l, ops[0], r);
            }
            "v_add3_u32" => {
                let r = x(self, 1).wrapping_add(x(self, 2)).wrapping_add(x(self, 3));
                self.vset(l, ops[0], r);
            }
            "v_lshl_add_u32" => {
                let r = (x(self, 1) << (x(self, 2) & 31)).wrapping_add(x(self, 3));
                self.vset(l, ops[0], r);
            }
            "v_and_or_b32" => {
                let r = (x(self, 1) & x(self, 2)) | x(self, 3);
                self.vset(l, ops[0], r);
            }
            "v_mad_u32_u24" => {
                let r = (x(self, 1) & 0xff_ffff).wrapping_mul(x(self, 2) & 0xff_ffff).wrapping_add(x(self, 3));
                self.vset(l, ops[0], r);
            }
            "v_alignbit_b32" => {
                let r = ((u64::from(x(self, 1)) << 32 | u64::from(x(self, 2))) >> (x(self, 3) & 31)) as u32;
                self.vset(l, ops[0], r);
            }
            "v_lshlrev_b64" => {
                let sh = x(self, 1) & 63;
                let src = Self::vnames(ops[2]);
                let v = u64::from(self.value(l, &src[0])) | u64::from(self.value(l, &src[1])) << 32;
                let r = v << sh;
                let dst = Self::vnames(ops[0]);
                self.vset(l, &dst[0], r as u32);
                self.vset(l, &dst[1], (r >> 32) as u32);
            }
            "v_add_co_u32" => {
                let (r, carry) = x(self, 2).overflowing_add(x(self, 3));
                self.vset(l, ops[0], r);
                self.vset(l, ops[1], u32::from(carry));
            }
            "v_add_co_ci_u32" => {
                let c = u32::from(mask(self, 4));
                let r = u64::from(x(self, 2)) + u64::from(x(self, 3)) + u64::from(c);
                self.vset(l, ops[0], r as u32);
                self.vset(l, ops[1], u32::from(r >> 32 != 0));
            }
            "v_cndmask_b32" => {
                let r = if mask(self, 3) { x(self, 2) } else { x(self, 1) };
                self.vset(l, ops[0], r);
            }
            "v_mul_f32" => {
                let r = f(self, 1) * f(self, 2);
                fset(self, r);
            }
            "v_sub_f32" => {
                let r = f(self, 1) - f(self, 2);
                fset(self, r);
            }
            "v_add_f32" => {
                let r = f(self, 1) + f(self, 2);
                fset(self, r);
            }
            "v_min_f32" => {
                let r = f(self, 1).min(f(self, 2));
                fset(self, r);
            }
            "v_max_f32" => {
                let r = f(self, 1).max(f(self, 2));
                fset(self, r);
            }
            "v_mac_f32" => {
                let p = f(self, 1) * f(self, 2);
                let r = p + f(self, 0);
                fset(self, r);
            }
            "v_mad_f32" => {
                let p = f(self, 1) * f(self, 2);
                let r = p + f(self, 3);
                fset(self, r);
            }
            "v_sqrt_f32" => {
                let r = f(self, 1).sqrt();
                fset(self, r);
            }
            "v_log_f32" => {
                let r = f(self, 1).log2();
                fset(self, r);
            }
            "v_cvt_f32_i32" => {
                let r = x(self, 1) as i32 as f32;
                fset(self, r);
            }
            "global_load_dword" => {
                let a = Self::vnames(ops[1]);
                let at = u64::from(self.value(l, &a[0])) | u64::from(self.value(l, &a[1])) << 32;
                assert!(ops[2] == "off", "{text}");
                let v = self.mem.read(at);
                self.vset(l, ops[0], v);
            }
            _ if name.starts_with("buffer_load_dword") || name == "tbuffer_load_format_xy" => {
                let d = self.sregs(ops[2]);
                let tail: Vec<&str> = ops[3].split(' ').collect();
                assert_eq!(tail[0], "0", "{text}");
                let offset: u32 = tail.iter().find_map(|t| t.strip_prefix("offset:")).map_or(0, |o| o.parse().unwrap());
                let vaddr = x(self, 1);
                let (idxen, offen) = (tail.contains(&"idxen"), tail.contains(&"offen"));
                let byte = if offen { vaddr.wrapping_add(offset) } else { offset };
                let index = if idxen { vaddr } else { 0 };
                let dst = Self::vnames(ops[0]);
                if name == "tbuffer_load_format_xy" {
                    assert!(text.contains("BUF_FMT_16_16_SNORM") && !idxen, "{text}");
                    let w = self.mem.indexed(&d, index, byte, 0);
                    self.vset(l, &dst[0], snorm(w & 0xffff).to_bits());
                    self.vset(l, &dst[1], snorm(w >> 16).to_bits());
                } else {
                    for (k, r) in dst.iter().enumerate() {
                        let w = self.mem.indexed(&d, index, byte, k as u32);
                        self.vset(l, r, w);
                    }
                }
            }
            "image_sample_l" => {
                assert!(text.contains("dmask:0x8") && text.contains("SQ_RSRC_IMG_2D"), "{text}");
                let coords: Vec<&str> = ops[1].trim_start_matches('[').trim_end_matches(']').split(',').collect();
                let d: [u32; 8] = self.sregs(ops[2]).try_into().unwrap();
                let c: [u32; 3] = std::array::from_fn(|k| self.value(l, coords[k]));
                let alpha = texel(&d, f32::from_bits(c[0]), f32::from_bits(c[1]), f32::from_bits(c[2]));
                self.vset(l, ops[0], alpha.to_bits());
                self.samples.push((l, d, c));
            }
            _ => panic!("not run here: {text} at {offset:#x}"),
        }
    }
}

pub(super) fn native(bytes: &[u8]) -> crate::NativeProgram {
    let c = crate::Container::parse(bytes).unwrap();
    let dxil = c.part(crate::FourCC::DXIL).unwrap();
    let mut programs = crate::native_programs(dxil.data).unwrap();
    crate::native::translated_program(&mut programs).unwrap().clone()
}

/// The places of a scene of `materials` materials for the test: the
/// material buffer's descriptor (stride 128), the heap, instance nodes
/// and bottom levels.
pub(super) const T339: [u32; 4] = [0x0, 0x3 | 128 << 16, 0xffff_ffff, 0];
pub(super) const HEAP: u64 = 0x4_0000_0000;
const INSTANCES: u64 = 0x1_0000_0000;
const BLAS: u64 = 0x2_0000_0000;

/// A scene: `materials` materials, each with its own index view, vertex
/// view and texture unless `shared_vertex` (every material one vertex
/// view) and `same_extent` (every texture the same height and base level).
pub(super) fn scene(rng: &mut Rng, materials: u32, shared_vertex: bool, same_extent: bool) -> Memory {
    let mut mem = Memory::default();
    let (h, b) = (rng.next(), rng.next());
    for m in 0..materials {
        // t339[m]: dword 0 kind (3 for one in four), dword 1 (bit 6 the
        // winding), dword 3 the index view, dword 4 the vertex view, dword
        // 13 the texture, dwords 17-20 the coordinates' scale and bias.
        let kind = if rng.below(4) == 0 { 3 } else { rng.below(8) };
        let (iv, vv, tv) = (100 + 3 * m, if shared_vertex { 99 } else { 101 + 3 * m }, 102 + 3 * m);
        let mut e = [0u32; 32];
        for w in e.iter_mut() {
            *w = rng.next();
        }
        e[0] = (e[0] & !7) | kind;
        e[3] = iv;
        e[4] = vv;
        e[13] = tv;
        for k in 17..21 {
            e[k] = rng.range(-2.0, 2.0).to_bits();
        }
        mem.put(0x3_0000_0000 + 128 * u64::from(m), &e);
        // the views: buffers of their own, in their own 16 MiB
        for view in [iv, vv] {
            let base = 0x10_0000_0000u64 + (u64::from(view) << 24);
            mem.put(HEAP + 32 * u64::from(view), &[base as u32, (base >> 32) as u32, 0xffff_ffff, 0]);
        }
        let mut t: [u32; 8] = std::array::from_fn(|_| rng.next());
        if same_extent {
            t[2] = (t[2] & !(0xffff << 14)) | (h & (0xffff << 14));
            t[3] = (t[3] & !(15 << 12)) | (b & (15 << 12));
        }
        mem.put(HEAP + 32 * u64::from(tv), &t);
    }
    if shared_vertex {
        let base = 0x10_0000_0000u64 + (99u64 << 24);
        mem.put(HEAP + 32 * 99, &[base as u32, (base >> 32) as u32, 0xffff_ffff, 0]);
    }
    mem
}

/// One lane's candidate: an instance node (its ID's bit 23 for three in
/// four), a bottom level whose triangle node names geometry `g` (so that
/// `m` = contribution + `g` is below `materials`).
pub(super) fn candidate(rng: &mut Rng, mem: &mut Memory, lane: usize, materials: u32) -> Lane {
    let inst = INSTANCES + 64 * lane as u64;
    let id = rng.below(1 << 23) | if rng.below(4) != 0 { 1 << 23 } else { 0 };
    mem.put(inst + 48, &[id | rng.below(256) << 24]);
    let blas = BLAS + 0x1_0000 * lane as u64;
    mem.put(inst + 60, &[(blas >> 8) as u32]);
    let n = rng.below(64);
    let slot = rng.below(8);
    let s16 = rng.below(8) != 0;
    let geometry = rng.below(materials);
    let contribution = if s16 { rng.below(materials - geometry) } else { rng.below(materials) };
    let node = blas + u64::from(n) * 64;
    mem.put(node + 48, &[geometry << 8 | rng.below(256)]);
    for k in 0..3 {
        // the primitive's field: a meshlet triangle somewhere in the first 1024
        mem.put(node + 52 + 4 * k, &[rng.below(1024)]);
    }
    let v60 = rng.range(0.0, 1.0);
    let v61 = rng.range(0.0, 1.0 - v60);
    let v19 = 1 + rng.below(8);
    Lane {
        v26: rng.below(v19 + 2),
        v19,
        inst,
        v25: n << 3 | slot,
        v63: contribution | rng.below(1 << 18) << 14,
        s16,
        v60,
        v61,
        v52: rng.range(0.01, 200.0),
        v20: rng.range(0.0, 0.05),
        v21: rng.range(-1.0, 1.0),
        v23: rng.range(-1.0, 1.0),
        v24: rng.range(-1.0, 1.0),
        off: rng.below(5) == 0,
    }
}

/// Runs loop 1's test (0x1390-0x1a84) of the title's code on `lanes`
/// (the lanes entering it: EXEC) over `mem`.
pub(super) fn run_title(list: &[crate::gfx10::Instruction], lanes: &[Option<Lane>], mem: &Memory) -> (Vec<Option<Left>>, u32) {
    let at = |o: usize| list.iter().position(|x| x.offset == o).unwrap();
    let mut m = Machine { s: HashMap::new(), v: vec![HashMap::new(); 32], exec: 0, scc: false, mem, samples: Vec::new() };
    let mut s16 = 0u32;
    for (k, l) in lanes.iter().enumerate() {
        let Some(l) = l else { continue };
        m.exec |= 1 << k;
        s16 |= u32::from(l.s16) << k;
        let v = &mut m.v[k];
        for (name, x) in [
            ("v26", l.v26),
            ("v19", l.v19),
            ("v69", l.inst as u32),
            ("v73", (l.inst >> 32) as u32),
            ("v25", l.v25),
            ("v63", l.v63),
            ("v64", u32::MAX),
            ("v60", l.v60.to_bits()),
            ("v61", l.v61.to_bits()),
            ("v52", l.v52.to_bits()),
            ("v20", l.v20.to_bits()),
            ("v21", l.v21.to_bits()),
            ("v23", l.v23.to_bits()),
            ("v24", l.v24.to_bits()),
            // read by the buffer loads that take no address (no idxen, no offen)
            ("v0", 0),
        ] {
            v.insert(name.to_owned(), x);
        }
    }
    let exec = m.exec;
    m.s.insert("s16".into(), s16);
    for (k, w) in T339.iter().enumerate() {
        m.s.insert(format!("s{}", 40 + k), *w);
    }
    m.s.insert("s10".into(), HEAP as u32);
    m.s.insert("s11".into(), (HEAP >> 32) as u32);
    for k in 88..92 {
        m.s.insert(format!("s{k}"), 0);
    }
    m.run(list, at(0x1390), at(0x1a84));
    assert_eq!(m.exec, exec, "EXEC as it entered");
    let mut out = vec![None; 32];
    for (k, l) in lanes.iter().enumerate() {
        if l.is_some() {
            let sample = m.samples.iter().find(|s| s.0 == k).map(|s| (s.1, s.2));
            assert!(m.samples.iter().filter(|s| s.0 == k).count() <= 1);
            out[k] = Some(Left { v64: m.v[k]["v64"], v26: m.v[k]["v26"], sample });
        }
    }
    (out, exec)
}

/// The console form's two wave values for `lanes` (see the module notes).
pub(super) fn console_wave(lanes: &[Option<Lane>], mem: &Memory) -> Wave {
    console_wave_of(lanes, mem, false)
}

/// [`console_wave`] of template A, or of template B (`b`: the lanes at its
/// test are those with budget left whose alpha test is on).
pub(super) fn console_wave_of(lanes: &[Option<Lane>], mem: &Memory, b: bool) -> Wave {
    // the lanes at the alpha test: budget left, bit 23 set (A) or the
    // test on (B)
    let tested: Vec<(usize, [u32; 4])> = lanes
        .iter()
        .enumerate()
        .filter_map(|(k, l)| {
            let l = l.as_ref()?;
            if b {
                let (_, m) = title_alpha_b(l, mem, &T339, HEAP, Wave::Own);
                return (l.v26 < l.v19 && !l.off).then_some((k, m));
            }
            let (_, m) = title_alpha(l, mem, &T339, HEAP, Wave::Own);
            (l.v26 < l.v19 && mem.read(l.inst + 48) >> 23 & 1 == 1).then_some((k, m))
        })
        .collect();
    let Some(&(_, first)) = tested.first() else {
        return Wave::Own;
    };
    let vertex = first[3] << 5;
    // the texture loop's turns: by the first lane left; the last group is
    // the one whose first lane is the highest
    let tex = |m: &[u32; 4]| mem.indexed(&T339, m[0], 52, 0);
    let mut firsts: Vec<(usize, u32)> = Vec::new();
    for &(k, m) in &tested {
        if !firsts.iter().any(|f| f.1 == tex(&m)) {
            firsts.push((k, tex(&m)));
        }
    }
    let last_tex = firsts.last().unwrap().1;
    Wave::Console { vertex, last: view(mem, HEAP, last_tex << 5) }
}

#[test]
fn the_title_alpha_test_is_the_reference_in_both_forms() {
    let Some(path) = std::env::var_os("VICTORY_REFLECT_RAYS_CONTAINER") else {
        eprintln!("VICTORY_REFLECT_RAYS_CONTAINER names no container; skipped");
        return;
    };
    let native = native(&std::fs::read(path).unwrap());
    let list = crate::gfx10::decode(&native.patched_code()).unwrap();
    let mut rng = Rng(0x5eed_a1fa_0000_0001);
    let (mut agree, mut differ, mut samples) = (0, 0, 0);
    for case in 0..300 {
        let materials = 1 + rng.below(6);
        let holds = case % 2 == 0;
        let mut mem = scene(&mut rng, materials, holds, holds);
        let lanes: Vec<Option<Lane>> =
            (0..32).map(|k| (rng.below(5) != 0).then(|| candidate(&mut rng, &mut mem, k, materials))).collect();
        if lanes.iter().all(Option::is_none) {
            continue;
        }
        let (title, _) = run_title(&list, &lanes, &mem);
        let wave = console_wave(&lanes, &mem);
        let mut same = true;
        for (k, l) in lanes.iter().enumerate() {
            let Some(l) = l else { continue };
            let (console, _) = title_alpha(l, &mem, &T339, HEAP, wave);
            let (own, _) = title_alpha(l, &mem, &T339, HEAP, Wave::Own);
            assert_eq!(title[k], Some(console), "case {case} lane {k}: the title's code and the console form");
            samples += usize::from(console.sample.is_some());
            if holds {
                assert_eq!(console, own, "case {case} lane {k}: where the condition holds the forms agree");
            }
            same &= console == own;
        }
        if !holds {
            if same { agree += 1 } else { differ += 1 }
        }
    }
    eprintln!("alpha tests sampled {samples}; condition failing: forms agree in {agree} waves, differ in {differ}");
    assert!(samples > 1000 && differ > 50, "{samples} {differ}");
}

/// A template B test's registers (loops 3, 4 and 6: one test in three
/// schedules).
pub(super) struct LoopB {
    /// Its first instruction (`v_cmp_ge_u32 vcc, v34, v19`) and its last
    /// (the budget's `v_add_co_ci_u32`).
    pub from: usize,
    pub to: usize,
    /// The lanes whose alpha test is off (`s15`, `s55`), and those whose
    /// node pointers are not 0 (`s16`, `s69`).
    pub off: &'static str,
    pub s16: &'static str,
    /// `m`, the instance node's address (low, high), the triangle node's
    /// pointer, the barycentrics, the distance.
    pub m: &'static str,
    pub inst: [&'static str; 2],
    pub tri: &'static str,
    pub bary: [&'static str; 2],
    pub t: &'static str,
    /// The three the cone measures, in [`Lane`]'s `v23`, `v24`, `v21`
    /// order (the first squared first).
    pub cone: [&'static str; 3],
    /// Where it leaves -1 or 0, and the budget.
    pub taken: &'static str,
    pub budget: &'static str,
}

pub(super) const LOOPS_B: [LoopB; 3] = [
    LoopB {
        from: 0x3f48,
        to: 0x4568,
        off: "s15",
        s16: "s16",
        m: "v63",
        inst: ["v68", "v72"],
        tri: "v25",
        bary: ["v59", "v60"],
        t: "v51",
        cone: ["v23", "v24", "v21"],
        taken: "v64",
        budget: "v62",
    },
    LoopB {
        from: 0x57e8,
        to: 0x5e28,
        off: "s55",
        s16: "s69",
        m: "v70",
        inst: ["v67", "v69"],
        tri: "v21",
        bary: ["v64", "v65"],
        t: "v56",
        cone: ["v24", "v25", "v23"],
        taken: "v71",
        budget: "v73",
    },
    LoopB {
        from: 0x80f8,
        to: 0x8730,
        off: "s55",
        s16: "s16",
        m: "v66",
        inst: ["v71", "v75"],
        tri: "v38",
        bary: ["v62", "v63"],
        t: "v54",
        cone: ["v24", "v25", "v23"],
        taken: "v67",
        budget: "v65",
    },
];

/// Runs template B's test `b` of the title's code on `lanes` over `mem`
/// (as [`run_title`]).
pub(super) fn run_title_b(list: &[crate::gfx10::Instruction], b: &LoopB, lanes: &[Option<Lane>], mem: &Memory) -> Vec<Option<Left>> {
    let at = |o: usize| list.iter().position(|x| x.offset == o).unwrap();
    let mut m = Machine { s: HashMap::new(), v: vec![HashMap::new(); 32], exec: 0, scc: false, mem, samples: Vec::new() };
    let (mut s16, mut off) = (0u32, 0u32);
    for (k, l) in lanes.iter().enumerate() {
        let Some(l) = l else { continue };
        m.exec |= 1 << k;
        s16 |= u32::from(l.s16) << k;
        off |= u32::from(l.off) << k;
        let v = &mut m.v[k];
        for (name, x) in [
            ("v34", l.v26),
            ("v19", l.v19),
            (b.m, title_m_b(l, mem)),
            (b.inst[0], l.inst as u32),
            (b.inst[1], (l.inst >> 32) as u32),
            (b.tri, l.v25),
            (b.bary[0], l.v60.to_bits()),
            (b.bary[1], l.v61.to_bits()),
            (b.t, l.v52.to_bits()),
            ("v20", l.v20.to_bits()),
            (b.cone[0], l.v23.to_bits()),
            (b.cone[1], l.v24.to_bits()),
            (b.cone[2], l.v21.to_bits()),
            ("v0", 0),
        ] {
            v.insert(name.to_owned(), x);
        }
    }
    let exec = m.exec;
    m.s.insert(b.s16.into(), s16);
    m.s.insert(b.off.into(), off);
    for (k, w) in T339.iter().enumerate() {
        m.s.insert(format!("s{}", 40 + k), *w);
    }
    m.s.insert("s10".into(), HEAP as u32);
    m.s.insert("s11".into(), (HEAP >> 32) as u32);
    for k in (24..32).chain(88..92) {
        m.s.insert(format!("s{k}"), 0);
    }
    m.run(list, at(b.from), at(b.to));
    // (the instruction after the last restores EXEC from its save)
    let mut out = vec![None; 32];
    for (k, l) in lanes.iter().enumerate() {
        if l.is_some() {
            assert!(exec >> k & 1 != 0);
            let sample = m.samples.iter().find(|s| s.0 == k).map(|s| (s.1, s.2));
            assert!(m.samples.iter().filter(|s| s.0 == k).count() <= 1);
            out[k] = Some(Left { v64: m.v[k][b.taken], v26: m.v[k][b.budget], sample });
        }
    }
    out
}

/// Template B's tests of loops 3, 4 and 6 (`splice::reflect`'s notes),
/// run on 32 lanes of the title's code, are [`title_alpha_b`]'s console
/// form in every lane, bit for bit: accepted or not, the budget left, and
/// the sample's texture, coordinates and level; where `splice::reflect`'s
/// condition holds, its per-lane form too (somewhere not, where it does
/// not).
#[test]
fn the_title_alpha_test_b_is_the_reference_in_both_forms() {
    let Some(path) = std::env::var_os("VICTORY_REFLECT_RAYS_CONTAINER") else {
        eprintln!("VICTORY_REFLECT_RAYS_CONTAINER names no container; skipped");
        return;
    };
    let native = native(&std::fs::read(path).unwrap());
    let list = crate::gfx10::decode(&native.patched_code()).unwrap();
    for (n, b) in LOOPS_B.iter().enumerate() {
        let mut rng = Rng(0x5eed_a1fa_000b_0001 + n as u64);
        let (mut agree, mut differ, mut samples, mut accepted, mut rejected) = (0, 0, 0, 0, 0);
        for case in 0..300 {
            let materials = 1 + rng.below(6);
            let holds = case % 2 == 0;
            let mut mem = scene(&mut rng, materials, holds, holds);
            let lanes: Vec<Option<Lane>> =
                (0..32).map(|k| (rng.below(5) != 0).then(|| candidate(&mut rng, &mut mem, k, materials))).collect();
            if lanes.iter().all(Option::is_none) {
                continue;
            }
            let title = run_title_b(&list, b, &lanes, &mem);
            let wave = console_wave_of(&lanes, &mem, true);
            let mut same = true;
            for (k, l) in lanes.iter().enumerate() {
                let Some(l) = l else { continue };
                let (console, _) = title_alpha_b(l, &mem, &T339, HEAP, wave);
                let (own, _) = title_alpha_b(l, &mem, &T339, HEAP, Wave::Own);
                assert_eq!(title[k], Some(console), "loop at {:#x}, case {case} lane {k}: the title's code and the console form", b.from);
                if console.sample.is_some() {
                    samples += 1;
                    if console.v64 == u32::MAX { accepted += 1 } else { rejected += 1 }
                }
                if holds {
                    assert_eq!(console, own, "case {case} lane {k}: where the condition holds the forms agree");
                }
                same &= console == own;
            }
            if !holds {
                if same { agree += 1 } else { differ += 1 }
            }
        }
        eprintln!(
            "template B test {:#x}: sampled {samples} ({accepted} accepted, {rejected} rejected); condition failing: forms agree in {agree} waves, differ in {differ}",
            b.from
        );
        assert!(samples > 1000 && accepted > 100 && rejected > 100 && differ > 50, "{samples} {accepted} {rejected} {differ}");
    }
}

// ---------------------------------------------------------------------------
// The kept test as the lowering runs it (`hosted_reflect.rs`), on numbers.

/// What one lane's run of the probe stand-in made: every call on its way
/// to the sink, in order.
type Calls = Vec<super::bitcode::fold::Given>;

/// t339's stride on the host: its used-resource entry's (the title's
/// structured buffer of 29 dwords a material; the console's descriptor
/// says the same, the test's [`T339`] rounds it up).
const T339_STRIDE: u32 = 116;
const T339_HOST: [u32; 4] = [0x0, 0x3 | T339_STRIDE << 16, 0xffff_ffff, 0];

/// A heap handle's value in the probe's hook: its index, tagged.
const HEAP_HANDLE: u64 = 1 << 40;
/// The material buffer's handle (any handle not from the heap).
const T339_HANDLE: u64 = 2 << 40;

/// The probe's answers for one lane: the entry registers and the two
/// candidates, memory and the views as the host has them.
fn probe_call(name: &str, args: &[Option<u64>], lanes: [&Lane; 2], budget: u32, mem: &Memory, cone: [u32; 4]) -> Option<Vec<u64>> {
    let arg = |k: usize| args.get(k).copied().flatten();
    let desc4 = |index: u64| -> [u32; 4] { view(mem, HEAP, (index as u32) << 5) };
    let desc8 = |index: u64| -> [u32; 8] { view(mem, HEAP, (index as u32) << 5) };
    Some(match name {
        "probe" => {
            let k = arg(0)? as u32;
            let l = lanes[0];
            let x = match k {
                0x100.. => match k - 0x100 {
                    0 => 0,
                    19 => l.v19,
                    // the cone's spread, and the direction it measures
                    n if n == cone[0] => l.v20.to_bits(),
                    n if n == cone[1] => l.v23.to_bits(),
                    n if n == cone[2] => l.v24.to_bits(),
                    n if n == cone[3] => l.v21.to_bits(),
                    // (what a lane the test leaves alone keeps: never what
                    // it leaves, as the reference has it)
                    n => 0xdead_0000 | n,
                },
                0x10 => budget,
                _ => {
                    let c = lanes[(k / 16 - 1) as usize];
                    let blas = u64::from(mem.read(c.inst + 60)) << 8;
                    let node = blas + (u64::from(c.v25 >> 3) << 6);
                    match k % 16 {
                        1 => mem.read(c.inst + 48) & 0xff_ffff,
                        2 => mem.read(node + 48) >> 8,
                        3 => {
                            let slot = c.v25 & 7;
                            mem.read(node + u64::from(if slot < 2 { 52 + 4 * slot } else { 52 }))
                        }
                        4 => c.v63,
                        5 => c.v52.to_bits(),
                        6 => c.v60.to_bits(),
                        7 => c.v61.to_bits(),
                        8 => title_m_b(c, mem),
                        f => panic!("candidate field {f}"),
                    }
                }
            };
            vec![u64::from(x)]
        }
        "createHandleFromHeap" => vec![HEAP_HANDLE | arg(1)?],
        "createHandleFromBinding" => vec![T339_HANDLE],
        "annotateHandle" => vec![arg(1).unwrap_or(T339_HANDLE)],
        "bufferLoad.i32" | "bufferLoad.f32" | "rawBufferLoad.i32" | "rawBufferLoad.f32" => {
            let Some(h) = arg(1) else {
                // the host's table of strides by heap slot (a root view
                // made outside the probe's way): the console view's stride
                let slot = arg(2)? / 4;
                return Some(vec![u64::from(desc4(slot)[1] >> 16 & 0x3fff), 0, 0, 0, 0]);
            };
            let words: Vec<u64> = if h & HEAP_HANDLE != 0 {
                // a view of the heap: raw, from its base
                let d = desc4(h & 0xffff_ffff);
                let byte = arg(2)? as u32;
                (0..4).map(|k| u64::from(mem.buffer(&d, byte, k))).collect()
            } else {
                // t339, raw: the index times its stride is in the offset
                let byte = arg(2)? as u32;
                (0..4).map(|k| u64::from(mem.buffer(&T339_HOST, byte, k))).collect()
            };
            words.into_iter().chain([0]).collect()
        }
        // integer operations through `dx.op` (as DXIL defines them)
        "binary.i32" | "tertiary.i32" | "quaternary.i32" | "unary.i32" => {
            let (op, a, b) = (arg(0)?, arg(1)? as u32, arg(2).map(|x| x as u32));
            let c = arg(3).map(|x| x as u32);
            let bfe = |w: u32, o: u32, x: u32, signed: bool| {
                let (w, o) = (w & 31, o & 31);
                if w == 0 {
                    0
                } else if w + o < 32 {
                    let r = (x << (32 - w - o)) as i32;
                    if signed { (r >> (32 - w)) as u32 } else { (r as u32) >> (32 - w) }
                } else if signed {
                    ((x as i32) >> o) as u32
                } else {
                    x >> o
                }
            };
            let r = match op {
                30 => a.reverse_bits(),
                31 => a.count_ones(),
                32 => if a == 0 { u32::MAX } else { a.trailing_zeros() },
                33 => if a == 0 { u32::MAX } else { 31 - a.leading_zeros() },
                37 => (a as i32).max(b? as i32) as u32,
                38 => (a as i32).min(b? as i32) as u32,
                39 => a.max(b?),
                40 => a.min(b?),
                48 | 49 => a.wrapping_mul(b?).wrapping_add(c?),
                51 => bfe(a, b?, c?, true),
                52 => bfe(a, b?, c?, false),
                53 => {
                    let (w, o, x, y) = (a & 31, b? & 31, c?, arg(4)? as u32);
                    let mask = (((1u64 << w) - 1) as u32) << o;
                    ((x << o) & mask) | (y & !mask)
                }
                _ => return None,
            };
            vec![u64::from(r)]
        }
        "getDimensions" => {
            let index = arg(1)? & 0xffff_ffff;
            if !(index >= 102 && (index - 102) % 3 == 0) {
                // a buffer view of the scene's: as large as its records say
                return Some(vec![u64::from(desc4(index)[2]), 0, 0, 0]);
            }
            let d = desc8(index);
            let w = ((u64::from(d[2]) << 32 | u64::from(d[1])) >> 30) as u32 & 0x3fff;
            let h = (d[2] >> 14) & 0x3fff;
            let base = (d[3] >> 12) & 15;
            vec![u64::from(((w + 1) >> base).max(1)), u64::from(((h + 1) >> base).max(1)), 1, 1]
        }
        "sampleLevel.f32" => {
            let d = desc8(arg(1)? & 0xffff_ffff);
            let f = |k: usize| arg(k).map(|x| f32::from_bits(x as u32));
            let alpha = texel(&d, f(3)?, f(4)?, f(10)?);
            vec![0, 0, 0, u64::from(alpha.to_bits()), 0]
        }
        _ => return None,
    })
}

/// A scene the host can hold: textures whose sizes at their base level
/// are at least 1 (the host's view of a texture starts at its base level,
/// `getDimensions` of it is what the console's code shifts down to) and
/// whose descriptor words outside the size fields are 0 where the code
/// reads them as the size.
fn host_scene(rng: &mut Rng, materials: u32) -> Memory {
    let mut mem = scene(rng, materials, false, false);
    for m in 0..materials {
        // t339 at the host's stride
        let e: [u32; 29] = std::array::from_fn(|k| mem.read(0x3_0000_0000 + 128 * u64::from(m) + 4 * k as u64));
        mem.put(0x3_0000_0000 + u64::from(T339_STRIDE) * u64::from(m), &e);
    }
    for m in 0..materials {
        let tv = 102 + 3 * m;
        let at = HEAP + 32 * u64::from(tv);
        let mut t: [u32; 8] = view(&mem, HEAP, tv << 5);
        let base = rng.below(4);
        let w = (1 << base) - 1 + rng.below(4096);
        let h = (1 << base) - 1 + rng.below(4096);
        t[1] = (t[1] & 0x3fff_ffff) | (w & 3) << 30;
        t[2] = (t[2] & 0xc000_0000) | w >> 2 | h << 14;
        t[3] = (t[3] & !(15 << 12)) | base << 12;
        mem.put(at, &t);
    }
    mem
}

/// The kept alpha test of loops 1, 2 and 5 (template A; of loops 3, 4
/// and 6, template B, against [`title_alpha_b`]: its mask of the lanes
/// whose test is off given empty) as the lowering runs it per lane (the
/// `rays-lane` form, `hosted_reflect.rs`: predication, each lane's own
/// descriptors, the values of a host candidate given in place of the node
/// reads, the budget carried to the next candidate), on numbers through
/// `bitcode::fold::run_from`, is the reference's per-lane form for every
/// lane: accepted or not, the budget, and the sample's texture,
/// coordinates and level; for two candidates in a row. (`title_alpha` is
/// loop 1's; loops 2 and 5 are its instructions in another schedule, their
/// registers mapped: the budget v34, the cone's direction v24, v25, v23.)
#[test]
fn the_kept_alpha_test_is_the_per_lane_reference_on_numbers() {
    use crate::splice::reflect;
    let Some(path) = std::env::var_os("VICTORY_REFLECT_RAYS_CONTAINER") else {
        eprintln!("VICTORY_REFLECT_RAYS_CONTAINER names no container; skipped");
        return;
    };
    let native = native(&std::fs::read(path).unwrap());
    assert!(
        native.used.iter().any(|u| u.lower_bound == 339 && u.table_offset_dwords == 0x240 / 4 && u.stride == T339_STRIDE),
        "t339's stride"
    );
    // (probe id, exit, the register the console copies the result to, cone;
    // template B's exit after its EXEC restore and the move after it)
    let loops = [
        (0x1a88, 64, [20, 23, 24, 21]),
        (0x3558, 70, [20, 24, 25, 23]),
        (0x71a8, 67, [20, 24, 25, 23]),
        (0x4578, 63, [20, 23, 24, 21]),
        (0x5e38, 72, [20, 24, 25, 23]),
        (0x8740, 66, [20, 24, 25, 23]),
    ];
    for (k, &(id, a)) in reflect::PROBES.iter().enumerate() {
        let (exit, copy, cone) = loops[k];
        kept_alpha_on_numbers(&native, id, a, exit, copy, cone, 0x5eed_a1fa_0000_0002 + k as u64);
    }
}

#[allow(clippy::too_many_arguments)]
fn kept_alpha_on_numbers(native: &crate::NativeProgram, id: u8, a: &crate::splice::reflect::Alpha, exit: usize, copy: u8, cone: [u32; 4], seed: u64) {
    use crate::ir::Reg;
    use std::cell::RefCell;
    use std::rc::Rc;
    let native = native.clone();
    let template_b = a.off.is_some();
    let list = crate::gfx10::decode(&native.patched_code()).unwrap();
    let plan = crate::splice::reflect::plan(&list, a).unwrap();
    let hosted = crate::ir::Hosted {
        id,
        entry: a.from,
        exit,
        holes: Vec::new(),
        kept: plan.kept.clone(),
        reads: vec![Reg::V(a.bound), Reg::V(a.budget.1), Reg::V(34)],
        writes: vec![Reg::V(a.budget.1), Reg::V(copy), Reg::V(a.taken.1)],
        exec_copies: Vec::new(),
        narrow: None,
        dead: Vec::new(),
    };
    let p = crate::spill::build_hosted(&native, &[hosted]).unwrap();
    let st = crate::structure::structure(&p).unwrap();
    let res = crate::resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
    let io = crate::io::raise(&p, &native).unwrap();
    // The cases: a scene, two candidates of one ray (each in a lane of its
    // own: the lanes of a wave meet here only through what each reads).
    let mut rng = Rng(seed);
    let mut cases: Vec<(Memory, Lane, Lane, u32)> = Vec::new();
    for _ in 0..400 {
        let materials = 1 + rng.below(6);
        let mut mem = host_scene(&mut rng, materials);
        // (a host candidate is a triangle: its node pointer is never 0)
        // (template B: the stand-in runs the test only where it is on)
        let mut lane = |k: usize, mem: &mut Memory| loop {
            let c = candidate(&mut rng, mem, k, materials);
            if c.s16 {
                break Lane { off: c.off && !template_b, ..c };
            }
        };
        let a = lane(0, &mut mem);
        let mut b = lane(1, &mut mem);
        // the same ray: its budget and cone
        b.v19 = a.v19;
        (b.v20, b.v21, b.v23, b.v24) = (a.v20, a.v21, a.v23, a.v24);
        let budget = a.v26;
        cases.push((mem, a, b, budget));
    }
    let cases = Rc::new(cases);
    let found: Rc<RefCell<Vec<(Calls, Option<String>)>>> = Rc::new(RefCell::new(Vec::new()));
    let (c, f) = (cases.clone(), found.clone());
    super::lower::TEST_MODULE.set(Some(Box::new(move |m| {
        let start = super::lower::hosted_reflect::PROBE_START.get().expect("the probe ran");
        for (mem, a, b, budget) in c.iter() {
            let mut hook = |name: &str, args: &[Option<u64>]| probe_call(name, args, [a, b], *budget, mem, cone);
            let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| super::bitcode::fold::run_from(m, start, "sink", &mut hook)));
            f.borrow_mut().push(match r {
                Ok(calls) => (calls, None),
                Err(e) => (Vec::new(), Some(e.downcast_ref::<String>().cloned().unwrap_or_else(|| format!("{:?}", e.downcast_ref::<&str>())))),
            });
        }
    })));
    let wave = super::lower::TEST_HOST_WAVE.replace(Some(32));
    let parts = super::lower::Parts {
        native: &native,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: Vec::new(),
        outputs: Vec::new(),
        prims: Vec::new(),
        mesh_stride: 0,
    };
    // (as `emit` does: the texture's size is read from loads that only
    // measure it, each lane's own)
    let lowered = match super::lower::lower(&parts) {
        Err(crate::ShaderError::Unsupported { what, .. }) if what == super::lower::ONLY_DATA => {
            found.borrow_mut().clear();
            super::lower::with_measured_descriptors(|| super::lower::lower(&parts))
        }
        r => r,
    };
    super::lower::TEST_HOST_WAVE.set(wave);
    super::lower::TEST_MODULE.set(None);
    lowered.unwrap();
    let found = found.borrow();
    assert_eq!(found.len(), cases.len());
    let (mut sampled, mut accepted, mut rejected) = (0, 0, 0);
    for (n, ((mem, a, b, _), (calls, failed))) in cases.iter().zip(found.iter()).enumerate() {
        if let Some(why) = failed {
            let names: Vec<&str> = calls.iter().map(|c| c.name.as_str()).collect();
            panic!("case {n}: {why} ({names:?})");
        }
        let sink = calls.iter().find(|c| c.name == "sink").unwrap_or_else(|| panic!("case {n}: no sink"));
        let got = |k: usize| sink.args[k].unwrap_or_else(|| panic!("case {n}: sink operand {k} has no value")) as u32;
        let samples: Vec<([u32; 8], [u32; 3])> = calls
            .iter()
            .filter(|c| c.name == "sampleLevel.f32")
            .map(|c| {
                let d = view(mem, HEAP, ((c.args[1].unwrap() & 0xffff_ffff) as u32) << 5);
                let bits = |k: usize| c.args[k].unwrap() as u32;
                (d, [bits(3), bits(4), bits(10)])
            })
            .collect();
        let reference = if template_b { title_alpha_b } else { title_alpha };
        let (one, _) = reference(a, mem, &T339_HOST, HEAP, Wave::Own);
        let b2 = Lane { v26: one.v26, ..*b };
        let (two, _) = reference(&b2, mem, &T339_HOST, HEAP, Wave::Own);
        assert_eq!((got(0), got(1)), (one.v64, one.v26), "case {n}: the first candidate");
        assert_eq!((got(2), got(3)), (two.v64, two.v26), "case {n}: the second, with the budget the first left");
        let want: Vec<([u32; 8], [u32; 3])> = [one.sample, two.sample].into_iter().flatten().collect();
        assert_eq!(samples, want, "case {n}: the samples");
        sampled += want.len();
        for x in [one.v64, two.v64] {
            if x == u32::MAX { accepted += 1 } else { rejected += 1 }
        }
    }
    eprintln!(
        "kept alpha test {:#x} on numbers: {} candidates, {sampled} sampled, {accepted} accepted, {rejected} rejected",
        a.from,
        2 * cases.len()
    );
    assert!(sampled > 200 && rejected > 50 && accepted > 50, "{sampled} {accepted} {rejected}");
}
