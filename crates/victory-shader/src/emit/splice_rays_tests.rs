//! The reflection tracer's splice in the per-lane form
//! (`crate::splice::reflect::RAYS_PROGRAM`, `hosted_reflect.rs`,
//! `VICTORY_HOST_RT_REFLECT=rays-lane`) on the title's own container
//! (`VICTORY_REFLECT_RAYS_CONTAINER`, `6d7fe7745ab9c6d8`); skipped without
//! it.

use super::{HostShader, SLOT_TLAS, USER_HOST_TLAS, lower, translate};
use crate::emit::shader::SLOT_GEORECORD;
use crate::ir::Reg;
use crate::native::RootType;
use crate::splice::{self, TEST_PROBES, reflect};

fn container() -> Option<Vec<u8>> {
    let Some(path) = std::env::var_os("VICTORY_REFLECT_RAYS_CONTAINER") else {
        eprintln!("VICTORY_REFLECT_RAYS_CONTAINER names no container; skipped");
        return None;
    };
    Some(std::fs::read(path).unwrap())
}

/// `bytes` translated for waves of 32 with the probes switch and the
/// rays switch as given.
fn translated(bytes: &[u8], probes: bool, rays: bool) -> Result<HostShader, crate::ShaderError> {
    let wave = lower::TEST_HOST_WAVE.replace(Some(32));
    let was = TEST_PROBES.replace(Some(probes));
    let was_rays = reflect::TEST_RAYS.replace(Some(rays));
    let r = translate(bytes);
    reflect::TEST_RAYS.set(was_rays);
    TEST_PROBES.set(was);
    lower::TEST_HOST_WAVE.set(wave);
    r
}

fn native(bytes: &[u8]) -> crate::NativeProgram {
    let c = crate::Container::parse(bytes).unwrap();
    let dxil = c.part(crate::FourCC::DXIL).unwrap();
    let mut programs = crate::native_programs(dxil.data).unwrap();
    crate::native::translated_program(&mut programs).unwrap().clone()
}

/// Each region leaves for the code after it exactly what its stand-in
/// writes (and EXEC where the pair's narrows it), its bytes are the code
/// decoded, and its loops' node tests are inside it, the others' outside.
#[test]
fn every_value_a_reflection_region_leaves_is_accounted_for() {
    let Some(bytes) = container() else { return };
    let native = native(&bytes);
    let p = crate::spill::build(&native).unwrap();
    let st = crate::structure::structure(&p).unwrap();
    let code = native.patched_code();
    let regions = reflect::rays_regions();
    let mut seen = Vec::new();
    for r in &regions {
        let d = reflect::rays(r.query).unwrap();
        let at = splice::escaping_at_except(&p, &st, r, d.dead).unwrap();
        let mut shown: Vec<String> = at.iter().map(|(reg, o)| format!("{reg:?}@{o:#x}")).collect();
        shown.sort();
        let hash = splice::sun::code_hash(&code, r.entry, r.exit).unwrap();
        eprintln!("{:?} [{:#x}, {:#x}) code {hash} leaves {}", r.query, r.entry, r.exit, shown.join(" "));
        let mut left: Vec<Reg> = at.iter().map(|e| e.0).collect();
        left.sort();
        left.dedup();
        let mut want = splice::written(r);
        if d.narrow.is_some() {
            want.push(Reg::S(crate::ir::EXEC));
        }
        want.sort();
        seen.push((r.query, hash, d.code, left, want));
    }
    for (query, hash, code, left, want) in seen {
        assert_eq!(left, want, "{query:?}");
        assert_eq!(hash, code, "{query:?}");
    }
    let list = crate::gfx10::decode(&code).unwrap();
    for i in list.iter().filter(|i| i.name().is_some_and(|n| n.starts_with("image_bvh"))) {
        let inside = regions.iter().any(|r| r.contains(i.offset));
        assert_eq!(inside, reflect::NODE_TESTS.contains(&i.offset), "{:#x}", i.offset);
        assert_eq!(regions.iter().filter(|r| r.contains(i.offset)).count(), 1, "{:#x}", i.offset);
    }
    assert_eq!(reflect::NODE_TESTS.len(), 7);
}

/// The splice is made: inside each region only its kept instructions
/// (before its stand-in, in its block), the stand-in and the jumps (and the
/// pairs' EXEC save, put back and narrowed); no node test of any of the
/// seven loops and no load through a structure's address in them; every
/// instruction outside the regions there as before, in order.
#[test]
fn the_reflection_splice_is_made_and_the_rest_is_unchanged() {
    let Some(bytes) = container() else { return };
    let native = native(&bytes);
    let p0 = crate::spill::build(&native).unwrap();
    let p = splice::build(&native, &p0, &reflect::RAYS_PROGRAM).unwrap();
    let regions = reflect::rays_regions();
    let list = crate::gfx10::decode(&native.patched_code()).unwrap();
    let insts = || p.blocks.iter().flat_map(|b| &b.insts);
    for r in &regions {
        let d = reflect::rays(r.query).unwrap();
        let kept = reflect::kept(&list, d).unwrap();
        let id = r.query as u8;
        let block = p.blocks.iter().find(|b| b.insts.iter().any(|i| i.machine.hosted_region() == Some(id))).unwrap();
        let at = block.insts.iter().position(|i| i.machine.hosted_region() == Some(id)).unwrap();
        let mut inside: Vec<(usize, &str)> =
            insts().filter(|i| r.contains(i.machine.offset)).map(|i| (i.machine.offset, i.name())).collect();
        inside.sort();
        inside.dedup();
        let mut own = 0;
        for &(o, name) in &inside {
            if kept.contains(&o) {
                let k = block.insts.iter().position(|n| n.machine.offset == o);
                assert!(k.is_some_and(|k| k < at), "{:?}: {name} at {o:#x} is not before its stand-in", r.query);
                let gone = ["image_bvh", "global_", "flat_", "ds_", "s_cbranch", "s_branch"];
                assert!(!gone.iter().any(|g| name.starts_with(g)), "{:?}: {name} at {o:#x}", r.query);
            } else {
                own += 1;
                let ours = [crate::gfx10::HOSTED, "s_branch", "s_mov_b32", "v_cmpx_ne_u32"];
                assert!(ours.contains(&name), "{:?}: {name} at {o:#x} is left", r.query);
            }
        }
        let want = if d.narrow.is_some() { 6 } else if r.holes.is_empty() { 1 } else { 3 };
        assert_eq!(own, want, "{:?}: {inside:?}", r.query);
        assert_eq!(insts().filter(|i| i.machine.hosted_region() == Some(id)).count(), 1);
        eprintln!("{:?}: {} instructions kept", r.query, kept.len());
    }
    let tests = |p: &crate::ir::Program| -> Vec<usize> {
        let mut t: Vec<usize> = p.blocks.iter().flat_map(|b| &b.insts).filter(|i| i.name().starts_with("image_bvh")).map(|i| i.machine.offset).collect();
        t.sort();
        t.dedup();
        t
    };
    assert_eq!(tests(&p0), [0xdf4, 0x278c, 0x3a84, 0x5324, 0x6504, 0x7c34, 0xa5a4]);
    assert!(tests(&p).is_empty(), "{:x?}", tests(&p));
    let all0 = || p0.blocks.iter().flat_map(|b| &b.insts);
    // (and the dead code before a loop's head, removed with its region)
    let outside = |i: &&crate::ir::Inst| {
        let o = i.machine.offset;
        !regions.iter().any(|r| r.contains(o) || reflect::rays(r.query).unwrap().dead.contains(&o))
    };
    let words = |list: Vec<&crate::ir::Inst>| -> Vec<(usize, Vec<u32>)> {
        let mut w: Vec<(usize, Vec<u32>)> = list.iter().map(|i| (i.machine.offset, i.machine.words.clone())).collect();
        w.sort();
        w.dedup();
        w
    };
    let (before, after) = (words(all0().filter(outside).collect()), words(insts().filter(outside).collect()));
    assert_eq!(before.len(), after.len());
    assert!(before == after, "an instruction outside the regions changed");
}

/// Without the rays switch the program translates as with the probe
/// tracer's alone and as with neither; with it the seven loops are ray
/// queries: three host top levels as root SRVs, their user-data words for
/// the title views t355 (dword 8), t354 (32) and t356 (56) of table slot
/// 1, and the geometry records of the first two beside them.
#[test]
fn the_rays_switch_changes_the_reflection_tracer() {
    let Some(bytes) = container() else { return };
    let unset = translated(&bytes, false, false).unwrap();
    let probes = translated(&bytes, true, false).unwrap();
    let alone = translated(&bytes, false, true).unwrap();
    assert_eq!(unset.dxil, probes.dxil);
    assert_eq!(unset.dxil, alone.dxil);
    let spliced = translated(&bytes, true, true).unwrap();
    assert_ne!(spliced.dxil, unset.dxil);
    let first = reflect::RAYS_PROGRAM.first_view;
    for k in first..first + 3 {
        assert!(spliced.root_srvs.contains(&(SLOT_TLAS + k)), "{:?}", spliced.root_srvs);
        assert!(!unset.root_srvs.contains(&(SLOT_TLAS + k)));
    }
    // (the normals read t355's and t354's records; the far loop none)
    for j in 0..2 {
        assert!(spliced.root_srvs.contains(&(SLOT_GEORECORD + j)), "{:?}", spliced.root_srvs);
    }
    let mut views: Vec<(u32, u8, u32)> = spliced
        .user_data
        .iter()
        .filter_map(|u| match u.root {
            RootType::Other(code) if (USER_HOST_TLAS..USER_HOST_TLAS + 64).contains(&code) => {
                Some((code - USER_HOST_TLAS, u.slot, u.dword))
            }
            _ => None,
        })
        .collect();
    views.sort();
    views.dedup();
    let f = u32::from(first);
    assert_eq!(views, [(f, 1, 8), (f + 1, 1, 32), (f + 2, 1, 56)]);
    // (the pass that picks a dispatch's half, `s13` = `s6`: the host reads
    // it from the root constants for its counter line)
    for host in [&unset, &spliced] {
        let pass = host.user_data.iter().find(|u| u.index == reflect::HALF_USER_DATA).expect("the pass is read");
        assert_eq!((pass.root, pass.dword), (RootType::Constants, 0));
    }
    eprintln!(
        "unset {}: root srvs {:?}\nspliced {}: root srvs {:?}, uavs {:?}",
        &blake3::hash(&unset.dxil).to_hex()[..32],
        unset.root_srvs,
        &blake3::hash(&spliced.dxil).to_hex()[..32],
        spliced.root_srvs,
        spliced.root_uavs,
    );
}

/// dxil-spirv (`VICTORY_DXIL_SPIRV=<tool>`) takes the spliced program: seven
/// ray queries (loop 1, loops 2 and 5, the far loop, loop 3, loops 4 and
/// 6), each with its candidates confirmed in a loop; as many samples as
/// before (the alpha test's once in each near query, in place of each
/// loop's own).
#[test]
fn dxil_spirv_takes_the_spliced_reflection_tracer() {
    let Some(bytes) = container() else { return };
    let Some(tool) = std::env::var_os("VICTORY_DXIL_SPIRV") else {
        eprintln!("VICTORY_DXIL_SPIRV names no dxil-spirv; skipped");
        return;
    };
    let dir = std::env::temp_dir().join(format!("victory-rays-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let mut samples = Vec::new();
    for (name, on) in [("unset", false), ("spliced", true)] {
        let host = translated(&bytes, on, on).unwrap();
        let mut roots = Vec::new();
        for (kind, slots) in [("cbv", &host.root_cbvs), ("srv", &host.root_srvs), ("uav", &host.root_uavs)] {
            for &slot in slots {
                roots.extend(["--root-descriptor".to_owned(), kind.into(), "1".into(), slot.to_string()]);
            }
        }
        let dwords = host.user_data_dwords().max(4).to_string();
        let (input, spv) = (dir.join(format!("{name}.dxil")), dir.join(format!("{name}.spv")));
        std::fs::write(&input, &host.dxil).unwrap();
        let out = std::process::Command::new(&tool)
            .arg(&input)
            .args(["--validate", "--bindless", "--root-constant", "0", "0", "0", &dwords])
            .args(&roots)
            .arg("--output")
            .arg(&spv)
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "{name}: {}{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        let words: Vec<u32> = std::fs::read(&spv)
            .unwrap()
            .chunks_exact(4)
            .map(|w| u32::from_le_bytes(w.try_into().unwrap()))
            .collect();
        assert_eq!(words[0], 0x0723_0203, "{name}: not SPIR-V");
        let mut codes = Vec::new();
        let mut at = 5;
        while at < words.len() {
            let len = (words[at] >> 16) as usize;
            assert!(len > 0 && at + len <= words.len(), "{name}: bad instruction at word {at}");
            codes.push(words[at] & 0xffff);
            at += len;
        }
        let count = |code: u32| codes.iter().filter(|&&c| c == code).count();
        eprintln!(
            "{name}: {} words; initialize {}, proceed {}, confirm {}, terminate {}, sample explicit lod {}",
            words.len(),
            count(4473),
            count(4477),
            count(4476),
            count(4474),
            count(88)
        );
        let queries = if on { 7 } else { 0 };
        for code in [4473, 4477, 4476, 4474] {
            assert_eq!(count(code), queries, "{name}: SPIR-V opcode {code}");
        }
        samples.push(count(88));
    }
    assert_eq!(samples[0], samples[1], "OpImageSampleExplicitLod");
    let _ = std::fs::remove_dir_all(&dir);
}

// ---- the stand-ins on numbers, against the decode written out ----

use super::lower::hosted_reflect::{RAYS_NUMBERS, RAYS_STARTS, RaysProbe};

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
    fn range(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * (self.next() % 10_000) as f32 / 10_000.0
    }
}

/// One triangle a ray meets, in the walk's order.
#[derive(Clone, Copy, Debug)]
struct Tri {
    t: f32,
    front: bool,
    id: u32,
    contribution: u32,
    geometry: u32,
    primitive: u32,
    index: u32,
    bary: [f32; 2],
    /// Opaque by its geometry's and instance's flags: the query commits it
    /// without the candidate code.
    opaque: bool,
    /// `t339[m]` dword 0.
    f: u32,
}

fn tri(rng: &mut Rng) -> Tri {
    let flags = [0, 0, 0x1000, 0x800, 0x4000, 0x20000, 0x200, 0x200, 0x10][rng.below(9) as usize];
    Tri {
        t: rng.range(0.5, 300.0),
        front: rng.below(2) == 0,
        id: rng.next() & 0x7f_ffff,
        contribution: rng.next() & 0xff_ffff,
        geometry: rng.below(8),
        primitive: rng.below(5000),
        index: rng.below(300),
        bary: [rng.range(0.0, 0.5), rng.range(0.0, 0.5)],
        opaque: rng.below(5) == 0,
        f: flags,
    }
}

/// A ray query as a driver walks one: the triangles in order, those not
/// nearer than the committed hit left out, an opaque one committed by
/// itself, the others handed to the candidate code.
#[derive(Default)]
struct Walk {
    tris: Vec<Tri>,
    next: usize,
    t_max: f32,
    current: Option<Tri>,
    committed: Option<Tri>,
    /// What `TraceRayInline` was given: origin, TMin, direction, TMax, mask,
    /// flags.
    traced: Vec<u64>,
}

impl Walk {
    fn proceed(&mut self) -> bool {
        self.current = None;
        while let Some(&c) = self.tris.get(self.next) {
            self.next += 1;
            if !(c.t < self.t_max) {
                continue;
            }
            if c.opaque {
                self.committed = Some(c);
                self.t_max = c.t;
                continue;
            }
            self.current = Some(c);
            return true;
        }
        false
    }
}

/// The calls of a stand-in run on numbers: the probe's live-ins, the
/// walks (one a `TraceRayInline`, in order), a material for the candidate
/// being looked at, `cb[0x2d0]`; anything else 0.
struct Answers<'c> {
    probe: &'c dyn Fn(u32) -> u32,
    walks: Vec<Walk>,
    at: usize,
    bounds: [f32; 2],
    /// The indexes the material loads were given, with the candidate's `m`
    /// (the contribution's bits in `m_mask` plus the geometry index).
    materials: Vec<(Vec<Option<u64>>, u32)>,
    m_mask: u32,
}

impl Answers<'_> {
    fn call(&mut self, name: &str, args: &[Option<u64>]) -> Option<Vec<u64>> {
        let arg = |k: usize| args.get(k).copied().flatten();
        let f = |x: f32| u64::from(x.to_bits());
        if name == "probe" {
            return Some(vec![u64::from((self.probe)(arg(0)? as u32))]);
        }
        if name.starts_with("rayQuery_") || name == "allocateRayQuery" {
            let code = arg(0)? as u32;
            use crate::emit::ray_query::op;
            if code == op::ALLOCATE_RAY_QUERY {
                return Some(vec![7]);
            }
            if code == op::TRACE_RAY_INLINE {
                let w = &mut self.walks[self.at];
                w.traced = args[3..].iter().map(|a| a.unwrap_or(u64::MAX)).collect();
                w.t_max = f32::from_bits(arg(12)? as u32);
                self.at += 1;
                return Some(vec![0]);
            }
            let w = &mut self.walks[self.at - 1];
            let c = w.current;
            let h = w.committed;
            let comp = arg(2).unwrap_or(0) as usize;
            return Some(vec![match code {
                op::PROCEED => u64::from(w.proceed()),
                op::ABORT => {
                    w.next = w.tris.len();
                    0
                }
                op::COMMIT_NON_OPAQUE_TRIANGLE_HIT => {
                    let c = c?;
                    w.committed = Some(c);
                    w.t_max = c.t;
                    0
                }
                op::CANDIDATE_TYPE => u64::from(crate::emit::ray_query::CANDIDATE_NON_OPAQUE_TRIANGLE),
                op::COMMITTED_STATUS => u64::from(h.is_some()),
                op::CANDIDATE_TRIANGLE_RAY_T => f(c?.t),
                op::CANDIDATE_TRIANGLE_FRONT_FACE => u64::from(c?.front),
                op::CANDIDATE_INSTANCE_ID => u64::from(c?.id),
                op::CANDIDATE_INSTANCE_CONTRIBUTION => u64::from(c?.contribution),
                op::CANDIDATE_GEOMETRY_INDEX => u64::from(c?.geometry),
                op::CANDIDATE_PRIMITIVE_INDEX => u64::from(c?.primitive),
                op::CANDIDATE_TRIANGLE_BARYCENTRICS => f(c?.bary[comp]),
                op::COMMITTED_RAY_T => f(h?.t),
                op::COMMITTED_TRIANGLE_FRONT_FACE => u64::from(h?.front),
                op::COMMITTED_INSTANCE_INDEX => u64::from(h?.index),
                op::COMMITTED_INSTANCE_ID => u64::from(h?.id),
                op::COMMITTED_GEOMETRY_INDEX => u64::from(h?.geometry),
                op::COMMITTED_PRIMITIVE_INDEX => u64::from(h?.primitive),
                op::COMMITTED_INSTANCE_CONTRIBUTION => u64::from(h?.contribution),
                op::COMMITTED_TRIANGLE_BARYCENTRICS => f(h?.bary[comp]),
                _ => return None,
            }]);
        }
        if name.starts_with("cbufferLoadLegacy") {
            return Some(vec![f(self.bounds[0]), f(self.bounds[1]), 0, 0]);
        }
        if name.contains("ufferLoad") {
            // the candidate's material while one is looked at
            let c = self.walks.get(self.at.wrapping_sub(1)).and_then(|w| w.current);
            if let Some(c) = c {
                self.materials.push((args.to_vec(), (c.contribution & self.m_mask) + c.geometry));
                return Some(vec![u64::from(c.f), 0, 0, 0, 0]);
            }
            return Some(vec![0; 5]);
        }
        Some(vec![0; 5])
    }
}

/// Loop 1 (loop 3 with `b`: template B's classes) as the title's code
/// takes a walk's triangles (the module notes of `splice::reflect`): the
/// outputs of its region, in its order.
fn title_near(tris: &[Tri], t_max: f32, trackers: [u32; 4], b: bool) -> Vec<u32> {
    let (mut t9, mut id9, mut t_t) = (f32::from_bits(trackers[1]), trackers[2], f32::from_bits(trackers[3]));
    let mut tmax = t_max;
    let mut hit: Option<Tri> = None;
    for c in tris {
        if !(c.t < tmax) {
            continue;
        }
        let taken = if c.opaque {
            true
        } else if b && c.f & 0x200 != 0 {
            // (template B: 0x200 first, no 0x1000 class)
            if c.t < t9 {
                t9 = c.t;
                id9 = c.id & 0x3ff;
            }
            false
        } else if (!b && c.f & 0x1000 != 0) || c.f & 0x800 != 0 {
            false
        } else if c.f & 0x3c000 != 0 {
            if c.t < t_t {
                t_t = c.t;
            }
            false
        } else if c.f & 0x200 != 0 {
            if c.t < t9 {
                t9 = c.t;
                id9 = c.id & 0x3ff;
            }
            false
        } else {
            true
        };
        if taken {
            hit = Some(*c);
            tmax = c.t;
        }
    }
    let t = tmax;
    let id9_out = if t9 <= t { id9 } else { 31 };
    let on = |x: u32, miss: u32| if hit.is_some() { x } else { miss };
    let h = hit.unwrap_or(tris.first().copied().unwrap_or_else(|| tri(&mut Rng(1))));
    let t_out = (0.0f32 + (0.0f32 + t)).to_bits();
    vec![
        id9_out,
        on(h.geometry, u32::MAX),
        on(h.geometry + (h.contribution & 0xff_ffff), u32::MAX),
        on(h.index, u32::MAX),
        on(h.bary[1].to_bits(), 0),
        u32::from(hit.is_some()),
        on(u32::from(h.front), 0),
        on(h.primitive, u32::MAX),
        on(t_out, (-1.0f32).to_bits()),
        u32::from(hit.is_some()),
        on(h.bary[0].to_bits(), 0),
        // the normal: no geometry record serves the hit here
        0,
        0,
        0,
    ]
}

/// The far loop as the title's code takes a walk: its flag.
fn title_far(tris: &[Tri], reach: f32, bounds: [f32; 2]) -> u32 {
    let (mut tmax, mut t_f, mut hit) = (10000.0f32, 10000.0f32, false);
    for c in tris {
        if !(c.t < tmax) {
            continue;
        }
        if c.opaque || !c.front {
            tmax = c.t;
            hit = true;
        } else {
            t_f = t_f.min(c.t);
        }
    }
    let (s2, s3) = (bounds[0], bounds[1]);
    let around = s2 + reach > t_f && reach - s2 < tmax;
    let beyond = tmax < t_f && tmax >= reach - s3;
    u32::from(hit && (around || beyond))
}

/// Loop 1's and the far loop's stand-ins (the alpha test off: its runner is
/// checked on numbers in `emit/reflect_alpha_tests.rs`), run on numbers
/// in the spliced program as lowered: a walk of random triangles each,
/// the candidates' materials of every class, opaque ones among them;
/// their outputs are the decode's written out, the material load is given
/// each candidate's `m`, and the far loop's ray is the region's.
#[test]
fn the_reflection_stand_ins_are_the_title_loops_on_numbers() {
    use std::cell::RefCell;
    use std::rc::Rc;
    let Some(bytes) = container() else { return };
    type Case = (Vec<Tri>, [u32; 4], f32, [f32; 2]);
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    let mut cases: Vec<Case> = Vec::new();
    for _ in 0..300 {
        let n = rng.below(9) as usize;
        let tris: Vec<Tri> = (0..n).map(|_| tri(&mut rng)).collect();
        let trackers = [rng.below(4), 10000.0f32.to_bits(), 31, 10000.0f32.to_bits()];
        let reach = rng.range(0.0, 300.0);
        let bounds = [rng.range(0.0, 50.0), rng.range(0.0, 50.0)];
        cases.push((tris, trackers, reach, bounds));
    }
    let cases = Rc::new(cases);
    type Found = Vec<(u8, Vec<Option<u64>>, Vec<u64>, Vec<(Vec<Option<u64>>, u32)>)>;
    let found: Rc<RefCell<Found>> = Rc::new(RefCell::new(Vec::new()));
    let (c, fo) = (cases.clone(), found.clone());
    super::lower::TEST_MODULE.set(Some(Box::new(move |m| {
        // (each region's last start: a lowering made again leaves the first's)
        let mut starts: Vec<(u8, usize)> = Vec::new();
        for (id, start) in RAYS_STARTS.with_borrow(|v| v.clone()).into_iter().rev() {
            if !starts.iter().any(|s| s.0 == id) {
                starts.push((id, start));
            }
        }
        starts.sort();
        for (id, start) in starts {
            if id == splice::Query::ReflectPair as u8 || id == splice::Query::ReflectPair2 as u8 {
                continue;
            }
            let m_mask = if id == splice::Query::ReflectNear2 as u8 { 0x3fff } else { 0xff_ffff };
            for (tris, trackers, reach, bounds) in c.iter() {
                let probe = |k: u32| -> u32 {
                    match k {
                        0..=2 => [1.0f32, 2.0, 3.0][k as usize].to_bits(),
                        3..=5 => [0.0f32, 0.0, 1.0][k as usize - 3].to_bits(),
                        RaysProbe::T_MAX => 10000.0f32.to_bits(),
                        RaysProbe::ALPHA_ON => 0,
                        RaysProbe::MASK => 0xc5,
                        RaysProbe::RADIUS => 5.0f32.to_bits(),
                        RaysProbe::REACH => reach.to_bits(),
                        16..=23 => trackers.get(k as usize - 16).copied().unwrap_or(0),
                        32..=34 => 1,
                        _ => panic!("probe {k}"),
                    }
                };
                let walks = vec![Walk { tris: tris.clone(), ..Walk::default() }];
                let mut a = Answers { probe: &probe, walks, at: 0, bounds: *bounds, materials: Vec::new(), m_mask };
                let calls = super::bitcode::fold::run_from(m, start, "sink", &mut |n, args| a.call(n, args));
                let sink = calls.iter().find(|c| c.name == "sink").map(|c| c.args.clone()).unwrap_or_default();
                fo.borrow_mut().push((id, sink, a.walks[0].traced.clone(), a.materials));
            }
        }
    })));
    RAYS_STARTS.with_borrow_mut(Vec::clear);
    let was = RAYS_NUMBERS.replace(true);
    let r = translated(&bytes, true, true);
    RAYS_NUMBERS.set(was);
    super::lower::TEST_MODULE.set(None);
    r.unwrap();
    let found = found.borrow();
    assert_eq!(found.len(), 3 * cases.len());
    let (mut hits, mut far_set, mut materials) = (0, 0, 0);
    let mut stride: Option<u64> = None;
    for (n, (id, sink, traced, loads)) in found.iter().enumerate() {
        let case = &cases[n % cases.len()];
        let got: Vec<u32> = sink.iter().map(|x| x.unwrap_or_else(|| panic!("case {n}: an output with no value")) as u32).collect();
        let near2 = *id == splice::Query::ReflectNear2 as u8;
        if *id == splice::Query::ReflectNear as u8 || near2 {
            let want = title_near(&case.0, 10000.0, case.1, near2);
            assert_eq!(got[..want.len()], want[..], "case {n}: loop {}, {:?}", if near2 { 3 } else { 1 }, case.0);
            hits += want[5] as usize;
            // the ray: from the origin, TMin 0, along the direction, to TMax,
            // the title's mask, back faces culled
            let bits = |x: f32| u64::from(x.to_bits());
            let cull = u64::from(crate::emit::ray_query::RAY_FLAG_CULL_BACK_FACING);
            let ray = [cull, 0xc5, bits(1.0), bits(2.0), bits(3.0), bits(0.0), bits(0.0), bits(0.0), bits(1.0), bits(10000.0)];
            assert_eq!(traced[..], ray[..], "case {n}");
            // each material load at its candidate's `m` (by the index the
            // load is given: one an `m`, the same scale for all)
            for (args, m) in loads {
                // (`rawBufferLoad`'s byte: `m` times the table's stride)
                let byte = args.get(2).copied().flatten().unwrap_or_else(|| panic!("case {n}: material load {args:?}"));
                if *m == 0 {
                    assert_eq!(byte, 0, "case {n}: material load {args:?} for m 0");
                    materials += 1;
                    continue;
                }
                let m = u64::from(*m);
                assert_eq!(byte % m, 0, "case {n}: material load {args:?} for m {m}");
                let k = *stride.get_or_insert(byte / m);
                assert_eq!(byte, k * m, "case {n}: material load {args:?} for m {m}");
                materials += 1;
            }
        } else {
            let want = title_far(&case.0, case.2, case.3);
            assert_eq!(got[0], want, "case {n}: the far loop, {:?}", case.0);
            far_set += want as usize;
            assert!(loads.is_empty());
        }
    }
    eprintln!(
        "reflection stand-ins on numbers: {} walks each, loops 1 and 3 {hits} hits, {materials} materials (stride {stride:?}); far flag {far_set} set",
        cases.len()
    );
}

/// Loops 2 and 5 (loops 4 and 6 with `two`: template B's classes, no
/// `t1`) as the title's code takes their walks (the module notes of
/// `splice::reflect`): the outputs of the pair's region, in its order, and
/// loop 5's (6's) ray where it is traced (origin, TMax).
#[allow(clippy::too_many_arguments)]
fn title_pair(a: &[Tri], b: &[Tri], q: [f32; 3], d: [f32; 3], radius: f32, budget: u32, two: bool) -> (Vec<u32>, Option<([f32; 3], f32)>) {
    let _ = budget;
    let far = 10000.0f32;
    let (mut t1, mut t8, mut id8, mut t_t, mut rec, mut t9, mut id9) = (far, far, 0u32, far, 0u32, far, 31u32);
    // loop 2 (`main`), then loop 5 with its trackers
    let mut walk = |tris: &[Tri], t_max: f32, main: bool, t1: &mut f32, t8: &mut f32, id8: &mut u32, t_t: &mut f32| {
        let mut tmax = t_max;
        let mut hit: Option<Tri> = None;
        for c in tris {
            if !(c.t < tmax) {
                continue;
            }
            let m = (c.contribution & if two { 0x3fff } else { 0xff_ffff }) + c.geometry;
            let taken = if c.opaque {
                true
            } else if two && c.f & 0x200 != 0 {
                // (template B: 0x200 first, loop 4's `t9`, loop 6 passes)
                if main && c.t < t9 {
                    t9 = c.t;
                    id9 = c.id & 0x3ff;
                }
                false
            } else if !two && c.f & 0x1000 != 0 {
                *t1 = t1.min(c.t);
                false
            } else if c.f & 0x800 != 0 {
                if c.t < *t8 {
                    *t8 = c.t;
                    *id8 = (c.id & 0x3ff) + 1;
                }
                false
            } else if c.f & 0x3c000 != 0 {
                let alt = c.f & 0x20000;
                let nearer = c.t < *t_t;
                if main {
                    rec = if nearer && alt == 0 { (rec & 0x8000_0000) | m | 0x4000 | ((c.primitive << 15) & 0x7fff_8000) } else { rec | alt << 14 };
                }
                if nearer {
                    *t_t = c.t;
                }
                false
            } else if c.f & 0x200 != 0 {
                if main && c.t < t9 {
                    t9 = c.t;
                    id9 = c.id & 0x3ff;
                }
                false
            } else {
                true
            };
            if taken {
                hit = Some(*c);
                tmax = c.t;
            }
        }
        (hit, tmax)
    };
    let (hit2, t2) = walk(a, far, true, &mut t1, &mut t8, &mut id8, &mut t_t);
    let t_t2 = t_t;
    // the sphere step: y, x, z, each multiply rounded
    let mut qq = q[1] * q[1];
    let mut qd = q[1] * d[1];
    qq += q[0] * q[0];
    qd += q[0] * d[0];
    qq += q[2] * q[2];
    qd += q[2] * d[2];
    let w = qq + radius * -radius;
    let w = qd * qd - w;
    let step = if radius > 0.0 { w.sqrt() - qd } else { 0.0 };
    let left = far - step;
    let run5 = hit2.is_none() && 0.0 < left;
    let from = [0, 1, 2].map(|k| q[k] + d[k] * step);
    let (hit5, t5) = if run5 { walk(b, left, false, &mut t1, &mut t8, &mut id8, &mut t_t) } else { (None, left) };
    // (loop 5 changes no record, `t9` or `id9`)
    let translucent = if t_t2 < t2 { rec } else { 0 };
    let id9_out = if t9 <= t2 { id9 } else { 31 };
    let hit = hit2.or(hit5);
    let t = if hit2.is_some() { t2 } else if run5 { t5 } else { t2 };
    let step_out = if hit2.is_some() { 0.0 } else { step };
    let surface = u32::from(t1 <= t);
    let id8_out = if hit.is_some() && t8 <= t { id8 } else { 0 };
    let from5 = u32::from(hit.is_some() && hit2.is_none());
    let on = |x: u32, miss: u32| if hit.is_some() { x } else { miss };
    let h = hit.unwrap_or(Tri { t: 0.0, front: false, id: 0, contribution: 0, geometry: 0, primitive: 0, index: 0, bary: [0.0; 2], opaque: false, f: 0 });
    let t_out = (step_out + (0.0f32 + t)).to_bits();
    let outs = vec![
        id9_out,
        translucent,
        on(h.geometry, u32::MAX),
        on(h.geometry + (h.contribution & 0xff_ffff), u32::MAX),
        on(h.index, u32::MAX),
        on(h.bary[1].to_bits(), 0),
        from5,
        on(h.bary[0].to_bits(), 0),
        on(h.bary[1].to_bits(), 0),
        on(u32::from(h.front), 0),
        on(h.primitive, u32::MAX),
        on(t_out, (-1.0f32).to_bits()),
        u32::from(hit.is_some()),
        on(h.bary[0].to_bits(), 0),
        id8_out,
        surface,
        0,
        0,
        0,
        from5,
    ];
    // (the second pair's flag is v44, before the normal's v45-v47; the
    // first pair's v48 after them)
    let mut outs = outs;
    if two {
        let flag = outs.pop().unwrap();
        outs.insert(16, flag);
    }
    (outs, run5.then_some((from, left)))
}

/// Loops 2 and 5's stand-in (the alpha test off), run on numbers as loop
/// 1's: two walks a case (loop 5's taken only after a miss of loop 2's),
/// radii inside and outside the point and none; its outputs and loop 5's
/// ray are the decode's written out.
#[test]
fn the_reflection_pair_is_the_title_loops_on_numbers() {
    for two in [false, true] {
        reflection_pair_on_numbers(two);
    }
}

/// The first pair, or the second (`two`: loops 4 and 6).
fn reflection_pair_on_numbers(two: bool) {
    use std::cell::RefCell;
    use std::rc::Rc;
    let Some(bytes) = container() else { return };
    let query = if two { splice::Query::ReflectPair2 } else { splice::Query::ReflectPair };
    type Case = (Vec<Tri>, Vec<Tri>, f32, u32);
    let mut rng = Rng(0x2545_f491_4f6c_dd1d);
    let mut cases: Vec<Case> = Vec::new();
    for _ in 0..300 {
        let (n, k) = (rng.below(7) as usize, rng.below(7) as usize);
        let a: Vec<Tri> = (0..n).map(|_| tri(&mut rng)).collect();
        let b: Vec<Tri> = (0..k).map(|_| tri(&mut rng)).collect();
        let radius = [5.0f32, 2.0, 0.0, -1.0, 40.0][rng.below(5) as usize];
        cases.push((a, b, radius, rng.below(4)));
    }
    let cases = Rc::new(cases);
    type Found = Vec<(Vec<Option<u64>>, Vec<Vec<u64>>)>;
    let found: Rc<RefCell<Found>> = Rc::new(RefCell::new(Vec::new()));
    let (c, fo) = (cases.clone(), found.clone());
    super::lower::TEST_MODULE.set(Some(Box::new(move |m| {
        let start = RAYS_STARTS
            .with_borrow(|v| v.iter().rev().find(|s| s.0 == query as u8).map(|s| s.1))
            .expect("the pair's stand-in ran");
        for (a, b, radius, budget) in c.iter() {
            // (the second pair has no `t1`)
            let far = 10000.0f32.to_bits();
            let trackers: Vec<u32> = if two {
                vec![*budget, far, 0, far, 0, far, 31]
            } else {
                vec![*budget, far, far, 0, far, 0, far, 31]
            };
            let probe = |k: u32| -> u32 {
                match k {
                    0..=2 => [1.0f32, 2.0, 3.0][k as usize].to_bits(),
                    3..=5 => [0.0f32, 0.0, 1.0][k as usize - 3].to_bits(),
                    RaysProbe::T_MAX => 10000.0f32.to_bits(),
                    RaysProbe::ALPHA_ON => 0,
                    RaysProbe::MASK => 0xd5,
                    RaysProbe::RADIUS => radius.to_bits(),
                    16..=23 => trackers[k as usize - 16],
                    32..=34 => 1,
                    _ => panic!("probe {k}"),
                }
            };
            let walks = vec![Walk { tris: a.clone(), ..Walk::default() }, Walk { tris: b.clone(), ..Walk::default() }];
            let m_mask = if two { 0x3fff } else { 0xff_ffff };
            let mut ans = Answers { probe: &probe, walks, at: 0, bounds: [0.0; 2], materials: Vec::new(), m_mask };
            let calls = super::bitcode::fold::run_from(m, start, "sink", &mut |n, args| ans.call(n, args));
            let sink = calls.iter().find(|c| c.name == "sink").map(|c| c.args.clone()).unwrap_or_default();
            fo.borrow_mut().push((sink, ans.walks.iter().map(|w| w.traced.clone()).collect()));
        }
    })));
    RAYS_STARTS.with_borrow_mut(Vec::clear);
    let was = RAYS_NUMBERS.replace(true);
    let r = translated(&bytes, true, true);
    RAYS_NUMBERS.set(was);
    super::lower::TEST_MODULE.set(None);
    r.unwrap();
    let found = found.borrow();
    assert_eq!(found.len(), cases.len());
    let (mut second, mut hits) = (0, 0);
    let bits = |x: f32| u64::from(x.to_bits());
    let cull = u64::from(crate::emit::ray_query::RAY_FLAG_CULL_BACK_FACING);
    for (n, ((sink, traced), (a, b, radius, budget))) in found.iter().zip(cases.iter()).enumerate() {
        let got: Vec<u32> = sink.iter().map(|x| x.unwrap_or_else(|| panic!("case {n}: an output with no value")) as u32).collect();
        let (q, d) = ([1.0f32, 2.0, 3.0], [0.0f32, 0.0, 1.0]);
        let (want, five) = title_pair(a, b, q, d, *radius, *budget, two);
        assert_eq!(got[..want.len()], want[..], "case {n}: radius {radius}, loop 2 {a:?}, loop 5 {b:?}");
        assert_eq!(traced[0][..], [cull, 0xd5, bits(1.0), bits(2.0), bits(3.0), bits(0.0), bits(0.0), bits(0.0), bits(1.0), bits(10000.0)][..], "case {n}");
        match five {
            Some((from, left)) => {
                let ray = [cull, 0xd5, bits(from[0]), bits(from[1]), bits(from[2]), bits(0.0), bits(0.0), bits(0.0), bits(1.0), bits(left)];
                assert_eq!(traced[1][..], ray[..], "case {n}: loop 5's ray");
                second += 1;
            }
            None => assert!(traced[1].is_empty(), "case {n}: loop 5 traced after a hit"),
        }
        hits += want[12] as usize;
    }
    eprintln!("reflection pair {query:?} on numbers: {} cases, its second loop traced in {second}, {hits} hits", cases.len());
}
