//! The stand-in on the CPU against a lane-by-lane model of the console
//! program (its GFX10 code, register by register), and its DXIL.

use super::*;
use crate::dxbc::{Container, FourCC};
use crate::emit::sampler::StaticSampler;
use crate::emit::UserData;

/// A frame's inputs: the grid, the textures as functions of their texels,
/// the constants.
struct Scene {
    size: [u32; 2],
    exposure: f32,
    pre: f32,
    post: f32,
}

fn hash(a: u32) -> u32 {
    let mut x = a.wrapping_mul(0x9E37_79B1) ^ 0x5bd1_e995;
    x ^= x >> 15;
    x = x.wrapping_mul(0x85EB_CA77);
    x ^= x >> 13;
    x.wrapping_mul(0xC2B2_AE3D) ^ (x >> 16)
}

fn unit(seed: u32) -> f32 {
    (hash(seed) >> 8) as f32 / (1 << 24) as f32
}

impl Scene {
    /// The colour source and the depths it is gathered with: twice the
    /// grid.
    fn source(&self) -> [u32; 2] {
        self.size.map(|n| 2 * n)
    }
    fn colour(&self, x: u32, y: u32, c: u32) -> f32 {
        let seed = x * 7919 + y * 104_729 + c * 1_299_709;
        // Black texels now and then, and dark ones whose channels differ.
        if hash(x * 31 + y * 17 + 5).is_multiple_of(7) { 0.0 } else { 4.0 * unit(seed) }
    }
    /// Mostly in front of the depth mips (0.3 to 1), not always.
    fn gathered_depth(&self, x: u32, y: u32) -> f32 {
        0.6 * unit(x * 613 + y * 2_909 + 77)
    }
    /// The depth mips: four times the grid at level 0 (so that level 4
    /// still has a texel or two per group). Some 0 (open), some
    /// near (behind what the blocks hold: weight 0), most far.
    fn mip_depth(&self, level: u32, x: u32, y: u32) -> f32 {
        let seed = level * 999_331 + x * 3_571 + y * 6_131 + 9;
        match hash(seed) % 11 {
            0 => 0.0,
            1 | 2 => 0.05,
            _ if level == 0 => 0.3 + 0.7 * unit(seed ^ 0x55),
            _ => 0.7 + 0.3 * unit(seed ^ 0x55),
        }
    }
    fn gather(&self, channel: Option<u32>, uv: [f32; 2]) -> [f32; 4] {
        let [w, h] = self.source();
        let lo = |t: f32, n: u32| ((t * n as f32 - 0.5).floor() as i64).clamp(0, n as i64 - 1) as u32;
        let hi = |t: f32, n: u32| ((t * n as f32 - 0.5).floor() as i64 + 1).clamp(0, n as i64 - 1) as u32;
        let (x0, x1, y0, y1) = (lo(uv[0], w), hi(uv[0], w), lo(uv[1], h), hi(uv[1], h));
        let read = |x, y| match channel {
            Some(c) => self.colour(x, y, c),
            None => self.gathered_depth(x, y),
        };
        [read(x0, y1), read(x1, y1), read(x1, y0), read(x0, y0)]
    }
    fn depth(&self, uv: [f32; 2], level: u32) -> f32 {
        let [w, h] = self.size.map(|n| ((4 * n) >> level).max(1));
        let at = |t: f32, n: u32| ((t * n as f32).floor() as i64).clamp(0, n as i64 - 1) as u32;
        self.mip_depth(level, at(uv[0], w), at(uv[1], h))
    }
    fn groups(&self) -> [u32; 2] {
        self.size.map(|n| n.div_ceil(16))
    }
    /// The views' sizes (rounded up, so the last group's partial blocks
    /// are stored too).
    fn out_size(&self, out: Out) -> [u32; 2] {
        match out {
            Out::Copy => self.source(),
            Out::Level(l) => self.size.map(|n| n.div_ceil(1 << l)),
        }
    }
}

/// What a dispatch stored, by output and place.
type Stored = std::collections::BTreeMap<(u32, u32, u32), [f32; 3]>;

fn key(out: Out) -> u32 {
    match out {
        Out::Copy => 9,
        Out::Level(l) => l,
    }
}

fn put(scene: &Scene, stored: &mut Stored, out: Out, at: [u32; 2], rgb: [f32; 3]) {
    let size = scene.out_size(out);
    if at[0] < size[0] && at[1] < size[1] {
        stored.insert((key(out), at[0], at[1]), rgb);
    }
}

/// The steps on the CPU, for one thread of one group.
struct Cpu<'a> {
    scene: &'a Scene,
    tid: u32,
    group: [u32; 2],
    lds: &'a mut [f32],
    stored: &'a mut Stored,
}

impl Ops for Cpu<'_> {
    type F = f32;
    type I = u32;
    type B = bool;
    fn f(&mut self, x: f32) -> f32 {
        x
    }
    fn i(&mut self, x: u32) -> u32 {
        x
    }
    fn add(&mut self, a: f32, b: f32) -> f32 {
        a + b
    }
    fn mul(&mut self, a: f32, b: f32) -> f32 {
        a * b
    }
    fn fma(&mut self, a: f32, b: f32, c: f32) -> f32 {
        a.mul_add(b, c)
    }
    fn div(&mut self, a: f32, b: f32) -> f32 {
        a / b
    }
    fn max(&mut self, a: f32, b: f32) -> f32 {
        a.max(b)
    }
    fn lt(&mut self, a: f32, b: f32) -> bool {
        a < b
    }
    fn eq(&mut self, a: f32, b: f32) -> bool {
        a == b
    }
    // (ordered: false for NaN, as `!=` is not)
    #[allow(clippy::double_comparisons)]
    fn ne(&mut self, a: f32, b: f32) -> bool {
        a < b || a > b
    }
    fn and(&mut self, a: bool, b: bool) -> bool {
        a && b
    }
    fn or(&mut self, a: bool, b: bool) -> bool {
        a || b
    }
    fn pick(&mut self, c: bool, t: f32, f: f32) -> f32 {
        if c { t } else { f }
    }
    fn iadd(&mut self, a: u32, b: u32) -> u32 {
        a.wrapping_add(b)
    }
    fn shl(&mut self, a: u32, n: u32) -> u32 {
        a << n
    }
    fn shr(&mut self, a: u32, n: u32) -> u32 {
        a >> n
    }
    fn iand(&mut self, a: u32, m: u32) -> u32 {
        a & m
    }
    fn ult(&mut self, a: u32, b: u32) -> bool {
        a < b
    }
    fn to_f(&mut self, a: u32) -> f32 {
        a as f32
    }
    fn thread(&mut self) -> u32 {
        self.tid
    }
    fn group(&mut self, axis: u32) -> u32 {
        self.group[axis as usize]
    }
    fn inputs(&mut self) -> Inputs<f32, u32> {
        let s = self.scene;
        Inputs {
            size: s.size,
            step: s.source().map(|n| 1.0 / n as f32),
            exposure: s.exposure,
            pre: s.pre,
            post: s.post,
        }
    }
    fn gather(&mut self, channel: Option<u32>, uv: [f32; 2]) -> [f32; 4] {
        self.scene.gather(channel, uv)
    }
    fn depth(&mut self, uv: [f32; 2], level: u32) -> f32 {
        self.scene.depth(uv, level)
    }
    fn store(&mut self, out: Out, when: bool, at: [u32; 2], rgb: [f32; 3]) {
        if when {
            put(self.scene, self.stored, out, at, rgb);
        }
    }
    fn lds_write(&mut self, at: u32, x: f32) {
        self.lds[at as usize] = x;
    }
    fn lds_read(&mut self, at: u32) -> f32 {
        self.lds[at as usize]
    }
}

/// The stand-in's phases, thread by thread with the barriers between.
fn stand_in(scene: &Scene) -> Stored {
    let mut stored = Stored::new();
    let [gw, gh] = scene.groups();
    for gy in 0..gh {
        for gx in 0..gw {
            // (NaN: a read of a place no thread wrote shows)
            let mut lds = vec![f32::NAN; LDS_DWORDS as usize];
            let mut threads = Vec::new();
            for tid in 0..THREADS {
                let mut c = Cpu {
                    scene,
                    tid,
                    group: [gx, gy],
                    lds: &mut lds,
                    stored: &mut stored,
                };
                threads.push(begin(&mut c));
            }
            for k in 0..PHASES {
                for (tid, t) in threads.iter_mut().enumerate() {
                    let mut c = Cpu {
                        scene,
                        tid: tid as u32,
                        group: [gx, gy],
                        lds: &mut lds,
                        stored: &mut stored,
                    };
                    phase(&mut c, k, t);
                }
            }
        }
    }
    stored
}

/// The console program lane by lane, as its code reads (register names in
/// the comments; `ml` is `v_mul_legacy_f32`, `fmac` a fused multiply-add):
/// threads in Morton order in 64-lane waves, the cross-lane steps
/// (`quad_perm`, `ds_swizzle`, `v_readlane_b32 ..., 32`) between lanes,
/// the LDS meeting of the waves' first lanes. Lanes past the grid run
/// nothing; LDS a block outside the grid leaves holds zeros.
fn console(scene: &Scene) -> Stored {
    let ml = |a: f32, b: f32| if a == 0.0 || b == 0.0 { 0.0 } else { a * b };
    // (`v_cmp_lg`: ordered, false for NaN)
    #[allow(clippy::double_comparisons)]
    let lg = |a: f32| a < 0.0 || a > 0.0;
    let least = f32::from_bits(0x38d1_b717);
    let (e, pre, post) = (scene.exposure, scene.pre, scene.post);
    let k_of = |r: f32, g: f32, b: f32| {
        let l = ml(0.7154, g);
        let l = 0.2125f32.mul_add(r, l);
        let l = 0.0721f32.mul_add(b, l);
        1.0 / l.mul_add(e, 1.0)
    };
    let step = scene.source().map(|n| 1.0 / n as f32);
    let mut stored = Stored::new();
    let [gw, gh] = scene.groups();
    for gy in 0..gh {
        for gx in 0..gw {
            const N: usize = 256;
            // v4/v5: the lane's place (even and odd bits of its number).
            let place = |i: usize| {
                let (mut x, mut y) = (0, 0);
                for b in 0..4 {
                    x |= (i >> (2 * b) & 1) << b;
                    y |= (i >> (2 * b + 1) & 1) << b;
                }
                (x as u32, y as u32)
            };
            let lx: Vec<u32> = (0..N).map(|i| place(i).0).collect();
            let ly: Vec<u32> = (0..N).map(|i| place(i).1).collect();
            let x: Vec<u32> = (0..N).map(|i| gx * 16 + lx[i]).collect();
            let y: Vec<u32> = (0..N).map(|i| gy * 16 + ly[i]).collect();
            let live: Vec<bool> = (0..N).map(|i| x[i] < scene.size[0] && y[i] < scene.size[1]).collect();
            let uv: Vec<[f32; 2]> = (0..N)
                .map(|i| [ml(step[0], 1.0 + (2 * x[i]) as f32), ml(step[1], 1.0 + (2 * y[i]) as f32)])
                .collect();
            // Level 0 (0x164-0x4cc): v13 v11 v12 red green blue, v14 depth.
            let (mut r, mut g, mut b, mut m) = (vec![0f32; N], vec![0f32; N], vec![0f32; N], vec![0f32; N]);
            for i in (0..N).filter(|&i| live[i]) {
                let cr = scene.gather(Some(0), uv[i]);
                let cg = scene.gather(Some(1), uv[i]);
                let cb = scene.gather(Some(2), uv[i]);
                let (x2, y2) = (2 * x[i], 2 * y[i]);
                put(scene, &mut stored, Out::Copy, [x2, y2], [cr[3], cg[3], cb[3]]);
                put(scene, &mut stored, Out::Copy, [x2 | 1, y2], [cr[2], cg[2], cb[2]]);
                put(scene, &mut stored, Out::Copy, [x2, y2 | 1], [cr[0], cg[0], cb[0]]);
                put(scene, &mut stored, Out::Copy, [x2 | 1, y2 | 1], [cr[1], cg[1], cb[1]]);
                let d = scene.depth(uv[i], 0); // v18
                let gd = scene.gather(None, uv[i]); // v14..v17
                let c = |n: usize| [ml(pre, cr[n]), ml(pre, cg[n]), ml(pre, cb[n])];
                let w_of = |n: usize| {
                    let [cr, cg, cb] = c(n);
                    let ok = (d == 0.0 || gd[n] < d) && (lg(cr) || lg(cg) || lg(cb));
                    ml(k_of(cr, cg, cb), if ok { 1.0 } else { 0.0 })
                };
                // (u0,v0): v24 v17 v22 v23, depth v28
                let [r3, g3, b3] = c(3);
                let w3 = w_of(3);
                let mut sw = w3;
                let (mut sr, mut sg, mut sb) = (ml(w3, r3), ml(w3, g3), ml(w3, b3));
                let mut most = 0f32.max(ml(w3, gd[3]));
                for n in [2, 0, 1] {
                    let [cr, cg, cb] = c(n);
                    let w = w_of(n);
                    sw += w;
                    sr = w.mul_add(cr, sr);
                    sg = w.mul_add(cg, sg);
                    sb = w.mul_add(cb, sb);
                    most = ml(w, gd[n]).max(most);
                }
                let inv = 1.0 / least.max(sw);
                (r[i], g[i], b[i], m[i]) = (ml(sr, inv), ml(sg, inv), ml(sb, inv), most);
                put(scene, &mut stored, Out::Level(0), [x[i], y[i]], [ml(post, r[i]), ml(post, g[i]), ml(post, b[i])]);
            }
            // Levels 1 to 3: lanes `ax` and `ay` apart, each lane's own
            // level depth; `cross` reads the lane `ay` apart (DPP, swizzle,
            // or v_readlane of lane 32 of the wave).
            for (level, ax, ay) in [(1u32, 1usize, 2usize), (2, 4, 8), (3, 16, 32)] {
                let mut w = vec![0f32; N];
                let mut wd = vec![0f32; N];
                for i in (0..N).filter(|&i| live[i]) {
                    let d = scene.depth(uv[i], level);
                    let ok = (d == 0.0 || m[i] < d) && (lg(r[i]) || lg(g[i]) || lg(b[i]));
                    w[i] = ml(k_of(r[i], g[i], b[i]), if ok { 1.0 } else { 0.0 });
                    wd[i] = 0f32.max(ml(w[i], m[i]));
                }
                let other_y = |i: usize| if level == 3 { (i & !63) | 32 } else { i ^ ay };
                // first across x (fmac with the neighbour's product), then
                // the pair `ay` apart added
                let pair_w: Vec<f32> = (0..N).map(|i| w[i] + w[i ^ ax]).collect();
                let pair = |v: &[f32], i: usize| w[i].mul_add(v[i], ml(w[i ^ ax], v[i ^ ax]));
                let pr: Vec<f32> = (0..N).map(|i| pair(&r, i)).collect();
                let pg: Vec<f32> = (0..N).map(|i| pair(&g, i)).collect();
                let pb: Vec<f32> = (0..N).map(|i| pair(&b, i)).collect();
                let pd: Vec<f32> = (0..N).map(|i| wd[i].max(wd[i ^ ax])).collect();
                let (mut nr, mut ng, mut nb, mut nm) = (r.clone(), g.clone(), b.clone(), m.clone());
                for i in (0..N).filter(|&i| live[i]) {
                    let o = other_y(i);
                    let inv = 1.0 / least.max(pair_w[o] + pair_w[i]);
                    nr[i] = ml(pr[o] + pr[i], inv);
                    ng[i] = ml(pg[o] + pg[i], inv);
                    nb[i] = ml(pb[o] + pb[i], inv);
                    nm[i] = pd[i].max(pd[o]);
                    let mask = (1 << level) - 1;
                    if lx[i] & mask == 0 && ly[i] & mask == 0 {
                        let rgb = [ml(post, nr[i]), ml(post, ng[i]), ml(post, nb[i])];
                        put(scene, &mut stored, Out::Level(level), [x[i] >> level, y[i] >> level], rgb);
                    }
                }
                (r, g, b, m) = (nr, ng, nb, nm);
            }
            // The waves' first lanes to LDS (0x980-0x99c): depth at dword
            // idx, colour at 3 idx + 4.
            let mut lds = [0f32; 16];
            for i in (0..N).filter(|&i| live[i] && (lx[i] | ly[i]) & 7 == 0) {
                let idx = ((ly[i] >> 2) & !1) as usize + (lx[i] >> 3) as usize;
                lds[idx] = m[i];
                lds[3 * idx + 4..3 * idx + 7].copy_from_slice(&[r[i], g[i], b[i]]);
            }
            // The first quad (0x9cc-0xb58): each lane the block x + 2y at
            // its own place.
            let mut w = [0f32; 4];
            let mut c = [[0f32; 3]; 4];
            for i in (0..4).filter(|&i| live[i]) {
                let idx = (lx[i] + 2 * ly[i]) as usize;
                let d = scene.depth(uv[i], 4);
                let [cr, cg, cb] = [lds[3 * idx + 4], lds[3 * idx + 5], lds[3 * idx + 6]];
                let ok = (lds[idx] < d || d == 0.0) && (lg(cr) || lg(cg) || lg(cb));
                w[i] = ml(k_of(cr, cg, cb), if ok { 1.0 } else { 0.0 });
                c[i] = [cr, cg, cb];
            }
            if live[0] {
                let pw = |i: usize| w[i] + w[i ^ 1];
                let pc = |i: usize, k: usize| w[i].mul_add(c[i][k], ml(w[i ^ 1], c[i ^ 1][k]));
                let inv = 1.0 / least.max(pw(2) + pw(0));
                let rgb: [f32; 3] = std::array::from_fn(|k| ml(post, ml(pc(2, k) + pc(0, k), inv)));
                put(scene, &mut stored, Out::Level(4), [gx, gy], rgb);
            }
        }
    }
    stored
}

fn scene() -> Scene {
    // 72x40: the last group column and row half outside the grid, as the
    // frame's last row (360 = 22.5 groups).
    Scene {
        size: [72, 40],
        exposure: 0.37,
        pre: 1.5,
        post: 0.8,
    }
}

/// The stand-in stores what the console program stores, at every place
/// of every output: a few rounding steps differ at most.
#[test]
fn the_stand_in_computes_what_the_console_program_computes() {
    for exposure in [0.37, 0.0] {
        let scene = Scene { exposure, ..scene() };
        let ours = stand_in(&scene);
        let theirs = console(&scene);
        assert_eq!(ours.keys().collect::<Vec<_>>(), theirs.keys().collect::<Vec<_>>());
        let mut exact = 0;
        for (k, a) in &ours {
            let b = theirs[k];
            for c in 0..3 {
                let tol = 1e-5 * b[c].abs().max(1e-3);
                assert!((a[c] - b[c]).abs() <= tol, "{k:?} channel {c}: ours {} console {}", a[c], b[c]);
                exact += usize::from(a[c].to_bits() == b[c].to_bits());
            }
        }
        // Every output stored, mostly lit, and the levels not all alike.
        for out in Out::ALL {
            let [w, h] = scene.out_size(out);
            let n = ours.keys().filter(|k| k.0 == key(out)).count() as u32;
            assert_eq!(n, w * h, "{out:?}");
            let lit = ours.iter().filter(|(k, v)| k.0 == key(out) && v[0] > 0.0).count() as u32;
            assert!(lit * 2 > n, "{out:?}: {lit} of {n} lit");
        }
        eprintln!("{exact} of {} channels bit for bit", 3 * ours.len());
    }
}

/// The level-4 blocks outside the grid count with weight 0: the last
/// group column's first level-4 texel is its two inside blocks' average.
#[test]
fn a_block_outside_the_grid_has_no_weight() {
    let scene = scene();
    let ours = stand_in(&scene);
    let last = ours[&(4, 4, 0)];
    assert!(last.iter().all(|c| c.is_finite() && *c >= 0.0));
    let (a, b) = (ours[&(3, 8, 0)], ours[&(3, 8, 1)]);
    // Bounded by its inside blocks' values (times the post scale twice:
    // stored values carry it, the average does not).
    for c in 0..3 {
        let (lo, hi) = (a[c].min(b[c]), a[c].max(b[c]));
        assert!(last[c] >= lo * 0.999 - 1e-6 && last[c] <= hi * 1.001 + 1e-6, "{c}: {last:?} {a:?} {b:?}");
    }
}

fn host_shader() -> HostShader {
    HostShader {
        stage: HwStage::Cs,
        dxil: Vec::new(),
        user_data: vec![
            UserData { index: 4, slot: 0, root: RootType::Table, dword: 0 },
            UserData { index: 5, slot: 1, root: RootType::Table, dword: 0 },
        ],
        samplers: vec![POINT, LINEAR],
        static_samplers: vec![StaticSampler::from_words(POINT), StaticSampler::from_words(LINEAR)],
        root_cbvs: Vec::new(),
        root_srvs: Vec::new(),
        root_uavs: Vec::new(),
        root_indexed_views: Vec::new(),
    }
}

/// The bindings as the translation has them (user data dwords 4 and 5,
/// the samplers in their order); anything else is not taken.
#[test]
fn the_bindings_are_read_off_the_translation() {
    let host = host_shader();
    let b = prefilter_bindings(&host).unwrap();
    assert_eq!(b, PrefilterBindings { user_dwords: 8, global: 4, local: 5, samplers: 2, point: 0, linear: 1 });
    let mut swapped = host.clone();
    swapped.samplers.reverse();
    swapped.static_samplers.reverse();
    assert_eq!(prefilter_bindings(&swapped).map(|b| (b.point, b.linear)), Ok((1, 0)));
    let mut other = host.clone();
    other.user_data[1].slot = 2;
    assert!(prefilter_bindings(&other).is_err());
    let mut other = host.clone();
    other.samplers[0][2] = 0;
    assert!(prefilter_bindings(&other).is_err());
    let mut other = host;
    other.stage = HwStage::Ps;
    assert!(prefilter_bindings(&other).is_err());
}

fn parts(code: &[u8]) -> Container<'_> {
    Container::parse(code).unwrap()
}

/// A compute shader of 256 threads with no wave size, LDS, the user data,
/// two static samplers and its views from the heap.
#[test]
fn the_stand_in_is_a_compute_shader_of_256_threads_without_a_wave_size() {
    let cs = prefilter_mip_cs(prefilter_bindings(&host_shader()).unwrap());
    let dxil = parts(&cs).part(FourCC::DXIL).unwrap().data;
    assert_eq!(dxil[..4], [0x66, 0, 5, 0]);
    let psv = parts(&cs).part(FourCC::PSV0).unwrap().data;
    assert_eq!(psv[4 + 36..4 + 48], [0, 1, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0]);
    let count = u32::from_le_bytes(psv[52..56].try_into().unwrap()) as usize;
    let registers: Vec<(u32, u32, u32)> = (0..count)
        .map(|n| {
            let at = 60 + 24 * n;
            let word = |k: usize| u32::from_le_bytes(psv[at + 4 * k..at + 4 * k + 4].try_into().unwrap());
            (word(0), word(1), word(2))
        })
        .collect();
    // b0 (user data), s0 and s1, all in space 0.
    assert_eq!(registers, [(2, 0, 0), (1, 0, 0), (1, 0, 1)]);
    let sfi0 = parts(&cs).part(FourCC::SFI0).unwrap().data;
    let flags = u64::from_le_bytes(sfi0.try_into().unwrap());
    assert_ne!(flags & 0x200_0000, 0, "reads the view heap");
}

/// dxil-spirv (vkd3d-proton's translator) takes the stand-in and its
/// SPIR-V validates, when `VICTORY_DXIL_SPIRV` names its command-line
/// tool; else skipped. `VICTORY_DXIL_SPIRV_SHOW=1` prints the GLSL.
#[test]
fn dxil_spirv_takes_the_stand_in() {
    let Some(tool) = std::env::var_os("VICTORY_DXIL_SPIRV") else {
        eprintln!("VICTORY_DXIL_SPIRV names no dxil-spirv; skipped");
        return;
    };
    let dir = std::env::temp_dir().join(format!("victory-prefilter-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let (input, glsl) = (dir.join("prefilter.dxil"), dir.join("prefilter.glsl"));
    std::fs::write(&input, prefilter_mip_cs(prefilter_bindings(&host_shader()).unwrap())).unwrap();
    let out = std::process::Command::new(&tool)
        .arg(&input)
        .args(["--validate", "--bindless", "--root-constant", "0", "0", "0", "8", "--glsl", "--output"])
        .arg(&glsl)
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let text = std::fs::read_to_string(&glsl).unwrap_or_default();
    if std::env::var_os("VICTORY_DXIL_SPIRV_SHOW").is_some() {
        eprintln!("{text}");
    }
    assert!(text.contains("local_size_x = 256"));
    assert_eq!(text.matches("barrier();").count(), PHASES, "a group barrier before each phase");
    assert!(!text.contains("subgroup"), "no wave operations");
    let _ = std::fs::remove_dir_all(&dir);
}

/// `VICTORY_PREFILTER_CONTAINER=<file>`: the title's container (as
/// `VICTORY_DUMP_MATCH` or `VICTORY_SHADER_SAVE` writes it, named by its
/// hash): its translation for a host of 32-lane waves has the bindings the
/// stand-in takes, and the stand-in for them is made; else skipped.
#[test]
fn the_stand_in_takes_the_titles_translation() {
    let Some(path) = std::env::var_os("VICTORY_PREFILTER_CONTAINER") else {
        eprintln!("VICTORY_PREFILTER_CONTAINER names no container; skipped");
        return;
    };
    let bytes = std::fs::read(path).unwrap();
    let was = super::super::lower::TEST_HOST_WAVE.replace(Some(32));
    let host = super::super::translate(&bytes);
    super::super::lower::TEST_HOST_WAVE.set(was);
    let host = host.unwrap();
    eprintln!("user data {:?}\nsamplers {:x?}", host.user_data, host.samplers);
    let b = prefilter_bindings(&host).unwrap();
    assert_eq!((b.global, b.local, b.point, b.linear), (4, 5, 0, 1));
    assert!(b.user_dwords >= 6);
    let cs = prefilter_mip_cs(b);
    assert_eq!(parts(&cs).part(FourCC::DXIL).unwrap().data[..4], [0x66, 0, 5, 0]);
}
