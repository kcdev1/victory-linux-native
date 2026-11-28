//! A stand-in, emitted as DXIL, for one title compute program a host with
//! 32-lane waves cannot run: `alphaResolve:CS_AlphTransmissionPrefilterMip`
//! ([`PREFILTER_MIP_HASH`]), the first pass of the window-glass chain
//! (alpha transmission: rain droplets, the refraction blur of what lies
//! behind the glass). Its translation needs `WaveSize(64)`: a
//! `v_readlane_b32 ..., 32` and an LDS write, `s_barrier` and LDS read all
//! inside the bounds guard that opens at 0x0e8 and jumps to `s_endpgm`, so
//! the barrier is not one every host thread reaches (`lower.rs`,
//! `lds_meetings`). Without it the Gaussian, denoise and history passes
//! after it read zeros and the glass draws add nothing.
//!
//! The stand-in computes what the console code computes, read from its
//! GFX10 code (and checked against our own translation of it): a 16x16
//! group of 256 threads, one per texel of the first output level, over a
//! grid `cb[0] x cb[1]` (640x360 in the frame studied, 40x23 groups).
//! Everything else in the program's order:
//!
//! 1. `uv = (2 * x + 1, 2 * y + 1) * cb[6..8]` (the centre of a 2x2 block
//!    of the colour source, 1280x720 there); three `gather4` of its red,
//!    green and blue. The four texels go as they are (alpha 1) to the
//!    full-size output (table dword 40).
//! 2. Each texel a weight: 1 / (1 + luma * exposure) where it is lit (a
//!    channel not 0) and in front (its gathered depth, table dword 16,
//!    below the depth `d0` sampled at level 0 of table dword 0, or `d0`
//!    0), else 0; the colours scaled by `params[0]` first; luma
//!    0.2125/0.7154/0.0721; exposure the red of the 1x1 texture at
//!    global table dword 1272 when `cb` dword 14 is set, else 0. Level 0:
//!    the weighted average and the largest weighted depth; the average
//!    times `params[1]` to table dword 48.
//! 3. Levels 1 to 4 the same over 2x2 blocks of the level before: each
//!    contributor's weight from its own level's values and the depth
//!    sampled at its own `uv` at that level (point); the averages times
//!    `params[1]` to table dwords 32, 64, 24, 56. As on the console, the
//!    contributors of level 4 are the group's first four threads, each
//!    with the values of one 8x8 block's first thread but its own `uv`.
//!
//! Inferred (not in the code): what the textures are. In frame 1291 the
//! colour source is taken to be the scene's HDR colour and the depths the
//! transmission depth and its tile mips (pass order; a dropped dispatch
//! lists no views).
//!
//! The steps keep the console's order of operations, its rounding steps
//! (`v_mul_legacy_f32` as [`Ops::mul0`], `v_fmac_f32` as a multiply-add)
//! and its order of the sums across lanes: on the CPU they give what a
//! lane-by-lane model of the console code gives bit for bit (the tests).
//! On the host a division stands for `v_rcp_f32`, so the last bit may
//! differ. Where the two differ by design: an 8x8 block of the group
//! outside the grid (its threads end at the guard, so the console's last
//! level reads what LDS held before) counts with weight 0, and every store
//! is bounds-checked against its view.
//!
//! Bindings: the translation's, so the host's root signature and binding
//! for the title's program serve unchanged ([`prefilter_bindings`] reads
//! them off the translation): the user-data dwords of the title's root
//! parameters 0 (the global table) and 1 (the pass's own table) as byte
//! offsets of their first descriptors, the views from the view heap at
//! `(offset + 4 * dword) / 32`, and the program's two immediate samplers
//! (point and bilinear, clamped) as the same static samplers.

use super::HostShader;
use super::bitcode::{Attr, Bin, Cast, Term, V, pred};
use super::shader::Shader;
use crate::native::{HwStage, RootType};

/// The title's container hash (the first 16 hex digits of its BLAKE3, as
/// `victory-gpu` logs shaders).
pub const PREFILTER_MIP_HASH: &str = "2da4beb386509b77";

/// The program's immediate samplers: point, clamped (its samples and the
/// colour gathers), and bilinear, clamped (the depth gather).
const POINT: [u32; 4] = [0x92, 0x00c0_0000, 0x1400_0000, 0];
const LINEAR: [u32; 4] = [0x92, 0x00c0_0000, 0x1850_0000, 0];

/// Dwords of the pass's own table: the views.
const DEPTH_MIPS: u32 = 0;
const COLOUR: u32 = 8;
const DEPTH: u32 = 16;
const CONSTANTS: u32 = 72;
/// Dwords of the global table: two scale factors (a raw buffer) and the
/// exposure (a 1x1 texture).
const PARAMS: u32 = 304;
const EXPOSURE: u32 = 1272;

/// Threads of a group, a 16x16 tile of the first level.
const THREADS: u32 = 256;
/// Dwords of LDS: per thread five values (weight, red, green, blue,
/// weighted depth) of what it gives a 2x2 block, then five more (the 8x8
/// blocks' values for the last level).
const LDS_DWORDS: u32 = 2 * 5 * THREADS;
/// Where the last level reads the 8x8 blocks' values.
const BLOCKS: u32 = 5 * THREADS;

/// Where the stand-in finds what it reads, from the translation's
/// bindings.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PrefilterBindings {
    /// The user-data dwords the root signature gives (the translation's).
    pub user_dwords: u32,
    /// The user-data dword of the global table (title root parameter 0).
    pub global: u32,
    /// The user-data dword of the pass's own table (root parameter 1).
    pub local: u32,
    /// The static samplers: how many, and which is which.
    pub samplers: u32,
    pub point: u32,
    pub linear: u32,
}

/// The bindings of the title's program as its translation has them, or
/// why the stand-in cannot take them (another program or another
/// translation).
pub fn prefilter_bindings(host: &HostShader) -> Result<PrefilterBindings, &'static str> {
    if host.stage != HwStage::Cs {
        return Err("not a compute program");
    }
    let table = |slot: u8| {
        host.user_data
            .iter()
            .find(|u| u.root == RootType::Table && u.slot == slot && u.dword == 0)
            .map(|u| u.index)
    };
    let global = table(0).ok_or("no global table at root parameter 0")?;
    let local = table(1).ok_or("no pass table at root parameter 1")?;
    if host.user_data.len() != 2 {
        return Err("user data other than the two tables");
    }
    let sampler = |words: [u32; 4]| host.samplers.iter().position(|w| *w == words).map(|n| n as u32);
    let point = sampler(POINT).ok_or("no point sampler")?;
    let linear = sampler(LINEAR).ok_or("no bilinear sampler")?;
    if host.samplers.len() != host.static_samplers.len() {
        return Err("samplers without static descriptions");
    }
    Ok(PrefilterBindings {
        user_dwords: host.user_data_dwords(),
        global,
        local,
        samplers: host.samplers.len() as u32,
        point,
        linear,
    })
}

/// An output: the full-size copy, or a level (0 to 4).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Out {
    Copy,
    Level(u32),
}

impl Out {
    /// Its dword in the pass's table.
    fn dword(self) -> u32 {
        match self {
            Out::Copy => 40,
            Out::Level(0) => 48,
            Out::Level(1) => 32,
            Out::Level(2) => 64,
            Out::Level(3) => 24,
            Out::Level(_) => 56,
        }
    }

    pub(crate) const ALL: [Out; 6] =
        [Out::Copy, Out::Level(0), Out::Level(1), Out::Level(2), Out::Level(3), Out::Level(4)];
}

/// What the whole dispatch reads alike.
#[derive(Clone, Copy)]
pub(crate) struct Inputs<F, I> {
    /// The grid (`cb` dwords 0 and 1).
    pub size: [I; 2],
    /// `cb` dwords 6 and 7.
    pub step: [F; 2],
    /// 0 unless `cb` dword 14 is set.
    pub exposure: F,
    /// `params[0]`, `params[1]`.
    pub pre: F,
    pub post: F,
}

/// The steps the stand-in is made of, emitted ([`Emit`]) or on the CPU
/// (the tests). Float compares are ordered.
pub(crate) trait Ops {
    type F: Copy;
    type I: Copy;
    type B: Copy;
    fn f(&mut self, x: f32) -> Self::F;
    fn i(&mut self, x: u32) -> Self::I;
    fn add(&mut self, a: Self::F, b: Self::F) -> Self::F;
    fn mul(&mut self, a: Self::F, b: Self::F) -> Self::F;
    /// `a * b + c`.
    fn fma(&mut self, a: Self::F, b: Self::F, c: Self::F) -> Self::F;
    fn div(&mut self, a: Self::F, b: Self::F) -> Self::F;
    fn max(&mut self, a: Self::F, b: Self::F) -> Self::F;
    fn lt(&mut self, a: Self::F, b: Self::F) -> Self::B;
    fn eq(&mut self, a: Self::F, b: Self::F) -> Self::B;
    /// Ordered and unequal (the console's `v_cmp_lg`).
    fn ne(&mut self, a: Self::F, b: Self::F) -> Self::B;
    fn and(&mut self, a: Self::B, b: Self::B) -> Self::B;
    fn or(&mut self, a: Self::B, b: Self::B) -> Self::B;
    fn pick(&mut self, c: Self::B, t: Self::F, f: Self::F) -> Self::F;
    fn iadd(&mut self, a: Self::I, b: Self::I) -> Self::I;
    fn shl(&mut self, a: Self::I, n: u32) -> Self::I;
    fn shr(&mut self, a: Self::I, n: u32) -> Self::I;
    fn iand(&mut self, a: Self::I, m: u32) -> Self::I;
    fn ult(&mut self, a: Self::I, b: Self::I) -> Self::B;
    fn to_f(&mut self, a: Self::I) -> Self::F;
    /// The thread in its group (0 to 255), the group (axis 0 or 1).
    fn thread(&mut self) -> Self::I;
    fn group(&mut self, axis: u32) -> Self::I;
    fn inputs(&mut self) -> Inputs<Self::F, Self::I>;
    /// A gather of the colour source's channel `Some(c)` (point sampler),
    /// or of the depth (`None`, bilinear sampler), in the gather's order:
    /// (u0,v1) (u1,v1) (u1,v0) (u0,v0).
    fn gather(&mut self, channel: Option<u32>, uv: [Self::F; 2]) -> [Self::F; 4];
    /// The red of the depth mips at `level`, point sampled.
    fn depth(&mut self, uv: [Self::F; 2], level: u32) -> Self::F;
    /// A store of `rgb` and alpha 1 at `(x, y)` of `out` where `when` holds
    /// and the place is inside the view.
    fn store(&mut self, out: Out, when: Self::B, at: [Self::I; 2], rgb: [Self::F; 3]);
    fn lds_write(&mut self, at: Self::I, x: Self::F);
    fn lds_read(&mut self, at: Self::I) -> Self::F;

    /// The console's `v_mul_legacy_f32`: 0 when either factor is 0.
    fn mul0(&mut self, a: Self::F, b: Self::F) -> Self::F {
        let zero = self.f(0.0);
        let az = self.eq(a, zero);
        let bz = self.eq(b, zero);
        let either = self.or(az, bz);
        let p = self.mul(a, b);
        self.pick(either, zero, p)
    }
}

/// A thread's place and the values it carries from phase to phase.
pub(crate) struct Thread<F, I, B> {
    pub inputs: Inputs<F, I>,
    /// Its place in the group and in the grid.
    pub local: [I; 2],
    pub at: [I; 2],
    pub tid: I,
    /// Inside the grid (the console's guard).
    pub inside: B,
    pub uv: [F; 2],
    /// The level's average colour and largest weighted depth at its place.
    pub rgb: [F; 3],
    pub depth: F,
}

/// The phases after [`begin`], a group barrier before each.
pub(crate) const PHASES: usize = 8;

/// A thread's weight for its values `rgb` and depth `have` against the
/// depth `d` sampled for its level, where `inside`.
fn weight<O: Ops>(o: &mut O, inside: O::B, rgb: [O::F; 3], have: O::F, d: O::F, exposure: O::F) -> O::F {
    let zero = o.f(0.0);
    let one = o.f(1.0);
    let open = o.eq(d, zero);
    let before = o.lt(have, d);
    let front = o.or(open, before);
    let r = o.ne(rgb[0], zero);
    let g = o.ne(rgb[1], zero);
    let b = o.ne(rgb[2], zero);
    let rg = o.or(r, g);
    let lit = o.or(rg, b);
    let valid = o.and(inside, front);
    let valid = o.and(valid, lit);
    let c = o.f(0.7154);
    let luma = o.mul0(c, rgb[1]);
    let c = o.f(0.2125);
    let luma = o.fma(c, rgb[0], luma);
    let c = o.f(0.0721);
    let luma = o.fma(c, rgb[2], luma);
    let scale = o.fma(luma, exposure, one);
    let k = o.div(one, scale);
    o.pick(valid, k, zero)
}

/// `sums / max(1e-4, weight)`, as the console: times the reciprocal.
fn average<O: Ops>(o: &mut O, sums: [O::F; 3], weight: O::F) -> [O::F; 3] {
    let least = o.f(f32::from_bits(0x38d1_b717));
    let w = o.max(least, weight);
    let one = o.f(1.0);
    let inv = o.div(one, w);
    sums.map(|s| o.mul0(s, inv))
}

/// The thread's place, the inputs, the full-size copy and level 0.
pub(crate) fn begin<O: Ops>(o: &mut O) -> Thread<O::F, O::I, O::B> {
    let inputs = o.inputs();
    let tid = o.thread();
    let lx = o.iand(tid, 15);
    let ly = o.shr(tid, 4);
    let local = [lx, ly];
    let at: [O::I; 2] = std::array::from_fn(|k| {
        let g = o.group(k as u32);
        let g = o.shl(g, 4);
        o.iadd(g, local[k])
    });
    let ix = o.ult(at[0], inputs.size[0]);
    let iy = o.ult(at[1], inputs.size[1]);
    let inside = o.and(ix, iy);
    let one = o.f(1.0);
    let uv: [O::F; 2] = std::array::from_fn(|k| {
        let twice = o.shl(at[k], 1);
        let t = o.to_f(twice);
        let t = o.add(one, t);
        o.mul0(inputs.step[k], t)
    });
    let colour: [[O::F; 4]; 3] = std::array::from_fn(|c| o.gather(Some(c as u32), uv));
    // The 2x2 block as it is: (u0,v0) (u1,v0) (u0,v1) (u1,v1).
    let twice = at.map(|a| o.shl(a, 1));
    let next = twice.map(|t| {
        let one = o.i(1);
        o.iadd(t, one)
    });
    for (n, dx, dy) in [(3, false, false), (2, true, false), (0, false, true), (1, true, true)] {
        let place = [if dx { next[0] } else { twice[0] }, if dy { next[1] } else { twice[1] }];
        o.store(Out::Copy, inside, place, [colour[0][n], colour[1][n], colour[2][n]]);
    }
    let d0 = o.depth(uv, 0);
    let depths = o.gather(None, uv);
    let zero = o.f(0.0);
    let (mut sum_w, mut sums, mut most) = (zero, [zero; 3], zero);
    // The console's order: (u0,v0) (u1,v0) (u0,v1) (u1,v1).
    for (k, n) in [3, 2, 0, 1].into_iter().enumerate() {
        let rgb: [O::F; 3] = std::array::from_fn(|c| o.mul0(inputs.pre, colour[c][n]));
        let w = weight(o, inside, rgb, depths[n], d0, inputs.exposure);
        let d = o.mul0(w, depths[n]);
        if k == 0 {
            sum_w = w;
            sums = rgb.map(|c| o.mul0(w, c));
            most = o.max(zero, d);
        } else {
            sum_w = o.add(sum_w, w);
            for c in 0..3 {
                sums[c] = o.fma(w, rgb[c], sums[c]);
            }
            most = o.max(d, most);
        }
    }
    let rgb = average(o, sums, sum_w);
    let out = rgb.map(|c| o.mul0(inputs.post, c));
    o.store(Out::Level(0), inside, at, out);
    Thread {
        inputs,
        local,
        at,
        tid,
        inside,
        uv,
        rgb,
        depth: most,
    }
}

/// LDS dword of value `field` (0 to 4) of thread `slot` in the area at
/// `base`.
fn lds_at<O: Ops>(o: &mut O, base: u32, field: u32, slot: O::I) -> O::I {
    let off = o.i(base + field * THREADS);
    o.iadd(off, slot)
}

/// What a thread gives its level-`level` block: its weight, its values
/// and its weighted depth, at its own slot.
fn contribute<O: Ops>(o: &mut O, t: &Thread<O::F, O::I, O::B>, level: u32, rgb: [O::F; 3], depth: O::F, inside: O::B) {
    let d = o.depth(t.uv, level);
    let w = weight(o, inside, rgb, depth, d, t.inputs.exposure);
    let zero = o.f(0.0);
    let wd = o.mul0(w, depth);
    let wd = o.max(zero, wd);
    for (field, x) in [w, rgb[0], rgb[1], rgb[2], wd].into_iter().enumerate() {
        let at = lds_at(o, 0, field as u32, t.tid);
        o.lds_write(at, x);
    }
}

/// The 2x2 block at the thread's place (`step` threads apart): its
/// average and largest weighted depth, in the console's order (the
/// thread with the next one in x, then the pair below added).
fn combine<O: Ops>(o: &mut O, t: &Thread<O::F, O::I, O::B>, step: u32) -> ([O::F; 3], O::F) {
    let [lx, ly] = t.local;
    let offsets = [(0, 0), (step, 0), (0, step), (step, step)];
    // (other threads read places past the group: wrapped into it, unused)
    let v: [[O::F; 5]; 4] = std::array::from_fn(|n| {
        let (dx, dy) = offsets[n];
        let (kx, ky) = (o.i(dx), o.i(dy));
        let x = o.iadd(lx, kx);
        let x = o.iand(x, 15);
        let y = o.iadd(ly, ky);
        let y = o.iand(y, 15);
        let y = o.shl(y, 4);
        let slot = o.iadd(y, x);
        std::array::from_fn(|field| {
            let at = lds_at(o, 0, field as u32, slot);
            o.lds_read(at)
        })
    });
    let pair = |o: &mut O, a: usize, b: usize, c: usize| {
        let p = o.mul0(v[b][0], v[b][c]);
        o.fma(v[a][0], v[a][c], p)
    };
    let w_ab = o.add(v[0][0], v[1][0]);
    let w_cd = o.add(v[2][0], v[3][0]);
    let w = o.add(w_cd, w_ab);
    let sums: [O::F; 3] = std::array::from_fn(|c| {
        let ab = pair(o, 0, 1, c + 1);
        let cd = pair(o, 2, 3, c + 1);
        o.add(cd, ab)
    });
    let d_ab = o.max(v[0][4], v[1][4]);
    let d_cd = o.max(v[2][4], v[3][4]);
    let depth = o.max(d_ab, d_cd);
    (average(o, sums, w), depth)
}

/// Whether the thread's place in the group is a multiple of `step` (0 for
/// the group's first thread only).
fn every<O: Ops>(o: &mut O, t: &Thread<O::F, O::I, O::B>, step: u32) -> O::B {
    let mask = if step == 0 { 15 } else { step - 1 };
    let x = o.iand(t.local[0], mask);
    let y = o.iand(t.local[1], mask);
    let xy = o.iadd(x, y);
    // (both 0: no integer equality among the steps)
    let one = o.i(1);
    o.ult(xy, one)
}

/// Phase `k` (0 to [`PHASES`] - 1) of the levels after 0.
pub(crate) fn phase<O: Ops>(o: &mut O, k: usize, t: &mut Thread<O::F, O::I, O::B>) {
    let level = k as u32 / 2 + 1;
    match k {
        // Levels 1 to 3: every thread gives its block what it holds (only
        // those at multiples of the level's step are read).
        0 | 2 | 4 => contribute(o, t, level, t.rgb, t.depth, t.inside),
        1 | 3 | 5 | 7 => {
            let step = if level == 4 { 1 } else { 1 << (level - 1) };
            let (rgb, depth) = combine(o, t, step);
            let own = every(o, t, if level == 4 { 0 } else { 2 * step });
            let when = o.and(own, t.inside);
            let place = t.at.map(|a| o.shr(a, level));
            let out = rgb.map(|c| o.mul0(t.inputs.post, c));
            o.store(Out::Level(level), when, place, out);
            t.rgb = rgb;
            t.depth = depth;
            if level == 3 {
                // The 8x8 blocks' values for the last level, every thread
                // at its slot (only the blocks' first threads are read).
                let zero = o.f(0.0);
                let one = o.f(1.0);
                let inside = o.pick(t.inside, one, zero);
                for (field, x) in [inside, rgb[0], rgb[1], rgb[2], depth].into_iter().enumerate() {
                    let at = lds_at(o, BLOCKS, field as u32, t.tid);
                    o.lds_write(at, x);
                }
            }
        }
        // Level 4: the group's first four threads, each the values of one
        // 8x8 block at its own place.
        _ => {
            let x = o.shl(t.local[0], 3);
            let x = o.iand(x, 15);
            let y = o.shl(t.local[1], 3);
            let y = o.iand(y, 15);
            let y = o.shl(y, 4);
            let slot = o.iadd(y, x);
            let v: [O::F; 5] = std::array::from_fn(|field| {
                let at = lds_at(o, BLOCKS, field as u32, slot);
                o.lds_read(at)
            });
            let zero = o.f(0.0);
            let there = o.ne(v[0], zero);
            let inside = o.and(t.inside, there);
            contribute(o, t, 4, [v[1], v[2], v[3]], v[4], inside);
        }
    }
}

/// [`Ops`] emitted into a compute shader.
struct Emit {
    s: Shader,
    cur: usize,
    local: V,
    global: V,
    point: V,
    linear: V,
    depth_mips: V,
    colour: V,
    depth: V,
    outs: Vec<(Out, V, [V; 2])>,
}

impl Emit {
    fn new(b: PrefilterBindings) -> Self {
        let mut s = Shader::new(false);
        s.threads = Some([THREADS, 1, 1]);
        s.user_data = b.user_dwords;
        s.samplers = b.samplers;
        s.lds_dwords = LDS_DWORDS;
        let user = s.user_data_handle();
        let e = s.entry;
        let i32t = s.t.i32;
        let word = |s: &mut Shader, index: u32| {
            let row = s.m.i32(index / 4);
            let ret = s.t.cbuf_ret;
            let r = s.op(e, "cbufferLoadLegacy.i32", Attr::ReadOnly, ret, 59, &[user, row]);
            s.m.extract(e, r, index % 4)
        };
        let local = word(&mut s, b.local);
        let global = word(&mut s, b.global);
        let point = s.sampler_handle(e, b.point);
        let linear = s.sampler_handle(e, b.linear);
        let mut e = Emit {
            s,
            cur: e,
            local,
            global,
            point,
            linear,
            // (made below)
            depth_mips: user,
            colour: user,
            depth: user,
            outs: Vec::new(),
        };
        // Texture2D<float4>, read (2) or written (2 | UAV).
        e.depth_mips = e.view(local, DEPTH_MIPS, (2, 0x409));
        e.colour = e.view(local, COLOUR, (2, 0x409));
        e.depth = e.view(local, DEPTH, (2, 0x409));
        for out in Out::ALL {
            let h = e.view(local, out.dword(), (2 | 0x1000, 0x409));
            let dims = e.s.m.named_struct("dx.types.Dimensions", vec![i32t; 4]);
            let iu = e.s.m.undef(i32t);
            let d = e.s.op(e.cur, "getDimensions", Attr::ReadOnly, dims, 72, &[h, iu]);
            let size = [0, 1].map(|k| e.s.m.extract(e.cur, d, k));
            e.outs.push((out, h, size));
        }
        e
    }

    /// The view at `dword` of the table whose first byte `table` gives.
    fn view(&mut self, table: V, dword: u32, props: (u32, u32)) -> V {
        let c = self.cur;
        let bytes = self.s.m.i32(4 * dword);
        let at = self.s.m.bin(c, Bin::Add, table, bytes);
        let five = self.s.m.i32(5);
        let index = self.s.m.bin(c, Bin::LShr, at, five);
        self.s.heap_handle(c, index, false, false, props)
    }

    fn finish(self) -> Vec<u8> {
        let mut s = self.s;
        s.m.terminate(self.cur, Term::Ret);
        s.finish()
    }
}

impl Ops for Emit {
    type F = V;
    type I = V;
    type B = V;
    fn f(&mut self, x: f32) -> V {
        self.s.m.f32(x.to_bits())
    }
    fn i(&mut self, x: u32) -> V {
        self.s.m.i32(x)
    }
    fn add(&mut self, a: V, b: V) -> V {
        self.s.m.bin(self.cur, Bin::Add, a, b)
    }
    fn mul(&mut self, a: V, b: V) -> V {
        self.s.m.bin(self.cur, Bin::Mul, a, b)
    }
    fn fma(&mut self, a: V, b: V, c: V) -> V {
        let f32t = self.s.t.f32;
        // FMad, as the translation emits `v_fmac_f32`.
        self.s.op(self.cur, "tertiary.f32", Attr::ReadNone, f32t, 46, &[a, b, c])
    }
    fn div(&mut self, a: V, b: V) -> V {
        self.s.m.bin(self.cur, Bin::SDiv, a, b)
    }
    fn max(&mut self, a: V, b: V) -> V {
        let f32t = self.s.t.f32;
        self.s.op(self.cur, "binary.f32", Attr::ReadNone, f32t, 35, &[a, b])
    }
    fn lt(&mut self, a: V, b: V) -> V {
        self.s.m.cmp(self.cur, pred::OLT, a, b)
    }
    fn eq(&mut self, a: V, b: V) -> V {
        self.s.m.cmp(self.cur, pred::OEQ, a, b)
    }
    fn ne(&mut self, a: V, b: V) -> V {
        self.s.m.cmp(self.cur, pred::ONE, a, b)
    }
    fn and(&mut self, a: V, b: V) -> V {
        self.s.m.bin(self.cur, Bin::And, a, b)
    }
    fn or(&mut self, a: V, b: V) -> V {
        self.s.m.bin(self.cur, Bin::Or, a, b)
    }
    fn pick(&mut self, c: V, t: V, f: V) -> V {
        self.s.m.select(self.cur, c, t, f)
    }
    fn iadd(&mut self, a: V, b: V) -> V {
        self.s.m.bin(self.cur, Bin::Add, a, b)
    }
    fn shl(&mut self, a: V, n: u32) -> V {
        let n = self.s.m.i32(n);
        self.s.m.bin(self.cur, Bin::Shl, a, n)
    }
    fn shr(&mut self, a: V, n: u32) -> V {
        let n = self.s.m.i32(n);
        self.s.m.bin(self.cur, Bin::LShr, a, n)
    }
    fn iand(&mut self, a: V, m: u32) -> V {
        let m = self.s.m.i32(m);
        self.s.m.bin(self.cur, Bin::And, a, m)
    }
    fn ult(&mut self, a: V, b: V) -> V {
        self.s.m.cmp(self.cur, pred::IULT, a, b)
    }
    fn to_f(&mut self, a: V) -> V {
        let f32t = self.s.t.f32;
        self.s.m.cast(self.cur, Cast::UiToFp, a, f32t)
    }
    fn thread(&mut self) -> V {
        let (i32t, x) = (self.s.t.i32, self.s.m.i32(0));
        self.s.op(self.cur, "threadIdInGroup.i32", Attr::ReadNone, i32t, 95, &[x])
    }
    fn group(&mut self, axis: u32) -> V {
        let (i32t, k) = (self.s.t.i32, self.s.m.i32(axis));
        self.s.op(self.cur, "groupId.i32", Attr::ReadNone, i32t, 94, &[k])
    }
    fn inputs(&mut self) -> Inputs<V, V> {
        let c = self.cur;
        let (i32t, f32t) = (self.s.t.i32, self.s.t.f32);
        let cb = self.view(self.local, CONSTANTS, (13, 0x1_0000));
        let row = |e: &mut Emit, n: u32| {
            let r = e.s.m.i32(n);
            let ret = e.s.t.cbuf_ret;
            e.s.op(c, "cbufferLoadLegacy.i32", Attr::ReadOnly, ret, 59, &[cb, r])
        };
        let (r0, r1, r3) = (row(self, 0), row(self, 1), row(self, 3));
        let size = [0, 1].map(|k| self.s.m.extract(c, r0, k));
        let step = [2, 3].map(|k| {
            let x = self.s.m.extract(c, r1, k);
            self.s.m.cast(c, Cast::Bitcast, x, f32t)
        });
        let flag = self.s.m.extract(c, r3, 2);
        let params = self.view(self.global, PARAMS, (11, 0));
        let (zero, iu, both, align) = (self.s.m.i32(0), self.s.m.undef(i32t), self.s.m.i8(3), self.s.m.i32(4));
        let ret = self.s.t.res_ret;
        let p = self.s.op(c, "rawBufferLoad.f32", Attr::ReadOnly, ret, 139, &[params, zero, iu, both, align]);
        let (pre, post) = (self.s.m.extract(c, p, 0), self.s.m.extract(c, p, 1));
        // The exposure only where the flag says there is one.
        let (load, join) = (self.s.m.new_block(), self.s.m.new_block());
        let set = self.s.m.cmp(c, pred::NE, flag, zero);
        self.s.m.terminate(c, Term::CondBr(set, load, join));
        self.cur = load;
        let tex = self.view(self.global, EXPOSURE, (2, 0x409));
        let args = [tex, zero, zero, zero, iu, iu, iu, iu];
        let r = self.s.op(load, "textureLoad.f32", Attr::ReadOnly, ret, 66, &args);
        let loaded = self.s.m.extract(load, r, 0);
        self.s.m.terminate(load, Term::Br(join));
        let exposure = self.s.m.phi(join, f32t);
        let none = self.s.m.f32(0);
        self.s.m.set_phi(exposure, vec![(loaded, load), (none, c)]);
        self.cur = join;
        Inputs {
            size,
            step,
            exposure,
            pre,
            post,
        }
    }
    fn gather(&mut self, channel: Option<u32>, uv: [V; 2]) -> [V; 4] {
        let (h, sampler) = match channel {
            Some(_) => (self.colour, self.point),
            None => (self.depth, self.linear),
        };
        let fu = self.s.m.undef(self.s.t.f32);
        let (zero, ch) = (self.s.m.i32(0), self.s.m.i32(channel.unwrap_or(0)));
        let args = [h, sampler, uv[0], uv[1], fu, fu, zero, zero, ch];
        let ret = self.s.t.res_ret;
        let r = self.s.op(self.cur, "textureGather.f32", Attr::ReadOnly, ret, 73, &args);
        [0, 1, 2, 3].map(|k| self.s.m.extract(self.cur, r, k))
    }
    fn depth(&mut self, uv: [V; 2], level: u32) -> V {
        let fu = self.s.m.undef(self.s.t.f32);
        let iu = self.s.m.undef(self.s.t.i32);
        let zero = self.s.m.i32(0);
        let lod = self.s.m.f32((level as f32).to_bits());
        let args = [self.depth_mips, self.point, uv[0], uv[1], fu, fu, zero, zero, iu, lod];
        let ret = self.s.t.res_ret;
        let r = self.s.op(self.cur, "sampleLevel.f32", Attr::ReadOnly, ret, 62, &args);
        self.s.m.extract(self.cur, r, 0)
    }
    fn store(&mut self, out: Out, when: V, at: [V; 2], rgb: [V; 3]) {
        let &(_, h, size) = self.outs.iter().find(|o| o.0 == out).expect("every output has a view");
        let c = self.cur;
        let in_x = self.s.m.cmp(c, pred::IULT, at[0], size[0]);
        let in_y = self.s.m.cmp(c, pred::IULT, at[1], size[1]);
        let inside = self.s.m.bin(c, Bin::And, in_x, in_y);
        let go = self.s.m.bin(c, Bin::And, when, inside);
        let (then, next) = (self.s.m.new_block(), self.s.m.new_block());
        self.s.m.terminate(c, Term::CondBr(go, then, next));
        let iu = self.s.m.undef(self.s.t.i32);
        let one = self.s.m.f32(1f32.to_bits());
        let all = self.s.m.i8(0xF);
        let args = [h, at[0], at[1], iu, rgb[0], rgb[1], rgb[2], one, all];
        let void = self.s.t.void;
        self.s.op(then, "textureStore.f32", Attr::NoUnwind, void, 67, &args);
        self.s.m.terminate(then, Term::Br(next));
        self.cur = next;
    }
    fn lds_write(&mut self, at: V, x: V) {
        let lds = self.s.lds();
        let i32t = self.s.t.i32;
        let ptr = self.s.m.element(self.cur, lds, at);
        let bits = self.s.m.cast(self.cur, Cast::Bitcast, x, i32t);
        self.s.m.store(self.cur, ptr, bits);
    }
    fn lds_read(&mut self, at: V) -> V {
        let lds = self.s.lds();
        let f32t = self.s.t.f32;
        let ptr = self.s.m.element(self.cur, lds, at);
        let bits = self.s.m.load(self.cur, ptr);
        self.s.m.cast(self.cur, Cast::Bitcast, bits, f32t)
    }
}

/// The stand-in's DXIL (`cs_6_6`, 256 threads, no wave size) for the
/// bindings `b`.
pub fn prefilter_mip_cs(b: PrefilterBindings) -> Vec<u8> {
    let mut e = Emit::new(b);
    let mut t = begin(&mut e);
    for k in 0..PHASES {
        // Every thread of the group gets here: no branch is open.
        let mode = e.s.m.i32(1 | 8);
        let void = e.s.t.void;
        e.s.op(e.cur, "barrier", Attr::NoDuplicate, void, 80, &[mode]);
        phase(&mut e, k, &mut t);
    }
    e.finish()
}

#[cfg(test)]
#[path = "prefilter_tests.rs"]
mod tests;
