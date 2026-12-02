//! The probe tracer's splice (`crate::splice`, `hosted.rs`) on the title's
//! own container: `VICTORY_PROBES_CONTAINER=<file>` (as `VICTORY_SHADER_SAVE`
//! writes it, `f22a76fcb967ee59.compute`); skipped without it.
//! `VICTORY_PROBES_DXIL_HASH=<32 hex digits>`: the census hash
//! (`census_tests.rs`) of its translation by an earlier build, which the
//! translation without the switch must still have.

use super::{HostShader, USER_HOST_TLAS, SLOT_TLAS, lower, translate};
use crate::native::RootType;
use crate::splice::{self, TEST_PROBES};

fn container() -> Option<Vec<u8>> {
    let Some(path) = std::env::var_os("VICTORY_PROBES_CONTAINER") else {
        eprintln!("VICTORY_PROBES_CONTAINER names no container; skipped");
        return None;
    };
    Some(std::fs::read(path).unwrap())
}

/// `bytes` translated as for the RTX 3080 here (waves of 32), with the
/// switch as `probes` says.
fn translated(bytes: &[u8], probes: bool) -> Result<HostShader, crate::ShaderError> {
    let wave = lower::TEST_HOST_WAVE.replace(Some(32));
    let was = TEST_PROBES.replace(Some(probes));
    let r = translate(bytes);
    TEST_PROBES.set(was);
    lower::TEST_HOST_WAVE.set(wave);
    r
}

/// The program `bytes` holds, as the translator takes it.
fn native(bytes: &[u8]) -> crate::NativeProgram {
    let c = crate::Container::parse(bytes).unwrap();
    let dxil = c.part(crate::FourCC::DXIL).unwrap();
    let mut programs = crate::native_programs(dxil.data).unwrap();
    crate::native::translated_program(&mut programs).unwrap().clone()
}

/// The registers each region leaves for the code after it, as the splice
/// checks them: the stand-in's outputs and its EXEC copy, nothing else.
#[test]
fn every_value_a_region_leaves_is_accounted_for() {
    let Some(bytes) = container() else { return };
    let native = native(&bytes);
    let p = crate::spill::build(&native).unwrap();
    let st = crate::structure::structure(&p).unwrap();
    for r in splice::probe_regions() {
        let at = splice::escaping_at(&p, &st, &r).unwrap();
        let shown: Vec<String> = at.iter().map(|(reg, o)| format!("{reg:?}@{o:#x}")).collect();
        eprintln!("{:?} [{:#x}, {:#x}) leaves {}", r.query, r.entry, r.exit, shown.join(" "));
        let left: Vec<crate::ir::Reg> = at.iter().map(|e| e.0).collect();
        let written = splice::written(&r);
        for reg in &left {
            let known = written.contains(reg) || r.exec_copy.is_some_and(|s| *reg == crate::ir::Reg::S(s));
            if !known {
                eprintln!("{:?} leaves {reg:?}, which its stand-in does not write", r.query);
            }
        }
    }
    splice::build(&native, &p, &splice::PROBES_PROGRAM).unwrap();
}

/// What the spliced program is made of: inside each region only its
/// stand-in, its EXEC copy and its kept material load; no node test and
/// no load through a structure's address anywhere.
#[test]
fn no_node_test_or_structure_load_is_left_in_the_regions() {
    let Some(bytes) = container() else { return };
    let native = native(&bytes);
    let p0 = crate::spill::build(&native).unwrap();
    let p = splice::build(&native, &p0, &splice::PROBES_PROGRAM).unwrap();
    let regions = splice::probe_regions();
    let insts = || p.blocks.iter().flat_map(|b| &b.insts);
    for r in &regions {
        let inside: Vec<&crate::ir::Inst> =
            insts().filter(|i| (r.entry..r.exit).contains(&i.machine.offset)).collect();
        let names: Vec<&str> = inside.iter().map(|i| i.name()).collect();
        let mut want = Vec::new();
        want.extend(r.materials.iter().map(|_| "buffer_load_dword"));
        want.push(crate::gfx10::HOSTED);
        if r.exec_copy.is_some() {
            want.push("s_mov_b32");
        }
        assert_eq!(names, want, "{:?}", r.query);
        assert_eq!(inside.iter().filter(|i| i.machine.hosted_region() == Some(r.query as u8)).count(), 1);
    }
    for i in insts() {
        let name = i.name();
        assert!(!name.starts_with("image_bvh"), "a node test at {:#x}", i.machine.offset);
        let inside = regions.iter().any(|r| (r.entry..r.exit).contains(&i.machine.offset));
        assert!(
            !(inside && (name.starts_with("global_") || name.starts_with("flat_") || name.starts_with("ds_"))),
            "{name} at {:#x}",
            i.machine.offset
        );
    }
    // Before the splice the regions held the five node tests and the LDS stack.
    let before = p0.blocks.iter().flat_map(|b| &b.insts).filter(|i| i.name().starts_with("image_bvh")).count();
    assert_eq!(before, 5);
}

/// Without the switch the program translates as before (the earlier
/// build's census hash, when given); with it the regions are ray queries:
/// three host top levels as root SRVs `t247`-`t249` and their user-data
/// words for the title views t356 (dword 8), t355 (24) and t357 (48) of
/// table slot 1, and title memory by address no longer read.
#[test]
fn the_switch_alone_changes_the_probe_tracer() {
    let Some(bytes) = container() else { return };
    let unset = translated(&bytes, false).unwrap();
    let hash = blake3::hash(&unset.dxil).to_hex()[..32].to_owned();
    if let Ok(want) = std::env::var("VICTORY_PROBES_DXIL_HASH") {
        assert_eq!(hash, want.trim(), "the translation without the switch changed");
    }
    let spliced = translated(&bytes, true).unwrap();
    assert_ne!(spliced.dxil, unset.dxil);
    for k in 0..3 {
        assert!(spliced.root_srvs.contains(&(SLOT_TLAS + k)), "{:?}", spliced.root_srvs);
        assert!(!unset.root_srvs.contains(&(SLOT_TLAS + k)));
    }
    let mut views: Vec<(u32, u8, u32)> = spliced
        .user_data
        .iter()
        .filter_map(|u| match u.root {
            RootType::Other(code) if (USER_HOST_TLAS..USER_HOST_TLAS + 3).contains(&code) => {
                Some((code - USER_HOST_TLAS, u.slot, u.dword))
            }
            _ => None,
        })
        .collect();
    views.sort();
    assert_eq!(views, [(0, 1, 8), (1, 1, 24), (2, 1, 48)]);
    eprintln!(
        "unset {hash}: root srvs {:?}, uavs {:?}\nspliced {}: root srvs {:?}, uavs {:?}, user data {}",
        unset.root_srvs,
        unset.root_uavs,
        &blake3::hash(&spliced.dxil).to_hex()[..32],
        spliced.root_srvs,
        spliced.root_uavs,
        spliced.user_data.len()
    );
    assert!(
        !spliced.root_srvs.contains(&super::SLOT_MEMORY),
        "the spliced program still reads title memory by address"
    );
    // Its committed hits counted in diagnostics builds only.
    assert_eq!(spliced.root_uavs.contains(&super::SLOT_HITS), splice::HITS_COUNTED);
    assert!(!unset.root_uavs.contains(&super::SLOT_HITS));
    if let Ok(dir) = std::env::var("VICTORY_PROBES_OUT") {
        std::fs::write(std::path::Path::new(&dir).join("probes-spliced.dxil"), &spliced.dxil).unwrap();
        std::fs::write(std::path::Path::new(&dir).join("probes-unset.dxil"), &unset.dxil).unwrap();
    }
}

/// dxil-spirv (vkd3d-proton's translator) takes the spliced program with
/// `--validate`, its structures as root SRVs (by address, as vkd3d-proton
/// passes root SRVs), and the SPIR-V holds five ray queries walked with
/// candidates committed and aborted. Skipped without `VICTORY_DXIL_SPIRV`.
#[test]
fn dxil_spirv_takes_the_spliced_program() {
    let Some(bytes) = container() else { return };
    let Some(tool) = std::env::var_os("VICTORY_DXIL_SPIRV") else {
        eprintln!("VICTORY_DXIL_SPIRV names no dxil-spirv; skipped");
        return;
    };
    let dir = std::env::temp_dir().join(format!("victory-probes-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    for (name, probes) in [("unset", false), ("spliced", true)] {
        let host = translated(&bytes, probes).unwrap();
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
            "{name}: {} words; initialize {}, proceed {}, confirm {}, terminate {}, from address {}",
            words.len(),
            count(4473),
            count(4477),
            count(4476),
            count(4474),
            count(4447)
        );
        if probes {
            // OpRayQueryInitializeKHR, ProceedKHR, ConfirmIntersectionKHR,
            // TerminateKHR: one each per query (L1-L5).
            for code in [4473, 4477, 4476, 4474] {
                assert_eq!(count(code), 5, "{name}: SPIR-V opcode {code}");
            }
            assert!(count(4447) >= 1, "{name}: no structure from an address");
            // OpAtomicIAdd: the title's own per-bin add (0x509c), and in
            // diagnostics builds five per query (its committed hit, its
            // ray traced, its ray asked, its candidates' faces met).
            let atomics = if splice::HITS_COUNTED { 26 } else { 1 };
            assert_eq!(count(234), atomics, "{name}: OpAtomicIAdd");
        } else {
            assert_eq!(count(4473), 0, "{name}");
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// The probe tracer's hit record (tools/host-rt-checks-2026-11-27.md
/// section 2d) from the registers the splice writes and the title's code
/// after it: a CPU model, against the title's own packing code
/// (0x4dd8-0x4f04, run here one lane at a time) and against a hit's values.
mod record {
    use crate::gfx10::{self, Fields, Instruction, Operand};
    use std::collections::HashMap;

    /// A register file of one lane: VGPRs and SGPRs (operand codes).
    #[derive(Default, Clone)]
    pub(super) struct Lane {
        pub v: HashMap<u8, u32>,
        pub s: HashMap<u8, u32>,
    }

    fn legacy_mul(a: f32, b: f32) -> f32 {
        if a == 0.0 || b == 0.0 { 0.0 } else { a * b }
    }

    /// `v_cvt_u32_f32`: NaN and negatives 0, saturated.
    fn cvt_u32(f: f32) -> u32 {
        if f.is_nan() || f <= 0.0 { 0 } else if f >= 4294967296.0 { u32::MAX } else { f as u32 }
    }

    /// f32 to f16 bits, rounded to nearest even (the program sets that mode).
    pub(super) fn f16_bits(f: f32) -> u32 {
        let x = f.to_bits();
        let sign = (x >> 16) & 0x8000;
        let exp = ((x >> 23) & 0xff) as i32;
        let man = x & 0x7f_ffff;
        if exp == 0xff {
            return sign | 0x7c00 | if man != 0 { 0x200 } else { 0 };
        }
        let e = exp - 127 + 15;
        if e >= 0x1f {
            return sign | 0x7c00;
        }
        if e <= 0 {
            if e < -10 {
                return sign;
            }
            let m = man | 0x80_0000;
            let shift = (14 - e) as u32;
            let half = 1 << (shift - 1);
            let mut r = m >> shift;
            let rem = m & ((1 << shift) - 1);
            if rem > half || (rem == half && r & 1 != 0) {
                r += 1;
            }
            return sign | r;
        }
        let mut r = ((e as u32) << 10) | (man >> 13);
        let rem = man & 0x1fff;
        if rem > 0x1000 || (rem == 0x1000 && r & 1 != 0) {
            r += 1;
        }
        sign | r
    }

    pub(super) fn f16_value(h: u32) -> f32 {
        let exp = (h >> 10) & 0x1f;
        let man = (h & 0x3ff) as f32;
        let v = if exp == 0 {
            man / 1024.0 * 2f32.powi(-14)
        } else {
            (1.0 + man / 1024.0) * 2f32.powi(exp as i32 - 15)
        };
        if h & 0x8000 != 0 { -v } else { v }
    }

    fn operand(l: &Lane, op: &Operand) -> u32 {
        match *op {
            Operand::Vector { reg, .. } => l.v.get(&reg).copied().unwrap_or(0),
            Operand::Scalar { code, .. } => l.s.get(&code).copied().unwrap_or(0),
            Operand::Literal(x) => x,
            Operand::Const(c) => match c {
                128..=192 => u32::from(c - 128),
                193..=208 => (-(i32::from(c) - 192)) as u32,
                240 => 0.5f32.to_bits(),
                241 => (-0.5f32).to_bits(),
                242 => 1.0f32.to_bits(),
                243 => (-1.0f32).to_bits(),
                244 => 2.0f32.to_bits(),
                245 => (-2.0f32).to_bits(),
                246 => 4.0f32.to_bits(),
                247 => (-4.0f32).to_bits(),
                _ => panic!("constant {c}"),
            },
            Operand::Attr { .. } => panic!("an attribute"),
        }
    }

    /// Runs the straight-line VALU code `code` on one lane (EXEC set).
    pub(super) fn run(code: &[Instruction], l: &mut Lane) {
        for inst in code {
            let name = inst.name().unwrap();
            let Fields::Valu(v) = inst.fields(false) else {
                // (scalar loads, mode and wait instructions: nothing the record reads)
                assert!(matches!(name, "s_setreg_imm32_b32" | "s_load_dwordx4" | "s_waitcnt"), "{name}");
                continue;
            };
            assert!(v.dpp.is_none() && v.abs == 0 && v.neg == 0 && !v.clamp && v.omod == 0, "{name}");
            let src: Vec<u32> = v.src.iter().map(|o| operand(l, o)).collect();
            let f = |k: usize| f32::from_bits(src[k]);
            let r = match name {
                "v_cmp_ne_u32" => u32::from(src[0] != src[1]),
                "v_cmp_eq_u32" => u32::from(src[0] == src[1]),
                "v_mul_legacy_f32" => legacy_mul(f(0), f(1)).to_bits(),
                "v_cvt_f16_f32" => f16_bits(f(0)),
                "v_cvt_u32_f32" => cvt_u32(f(0)),
                "v_cndmask_b32" => {
                    if src[2] & 1 != 0 { src[1] } else { src[0] }
                }
                "v_lshlrev_b32" => src[1] << (src[0] & 31),
                "v_or_b32" => src[0] | src[1],
                "v_and_b32" => src[0] & src[1],
                "v_or3_b32" => src[0] | src[1] | src[2],
                "v_lshl_or_b32" => (src[0] << (src[1] & 31)) | src[2],
                "v_lshl_add_u32" => (src[0] << (src[1] & 31)).wrapping_add(src[2]),
                "v_add_nc_u32" => src[0].wrapping_add(src[1]),
                "v_mov_b32" => src[0],
                other => panic!("{other} in the packing code"),
            };
            let r = match v.sdwa {
                None => r,
                Some(s) => {
                    assert_eq!((s.dst_sel, s.dst_unused), (5, 0), "{name}: only WORD_1, zeros elsewhere");
                    (r & 0xffff) << 16
                }
            };
            match v.dst {
                Some(Operand::Vector { reg, .. }) => {
                    l.v.insert(reg, r);
                }
                Some(Operand::Scalar { code, .. }) => {
                    l.s.insert(code, r);
                }
                ref d => panic!("{name}: destination {d:?}"),
            }
        }
    }

    /// The record as section 2d lays it out, from the registers the
    /// packing code reads.
    pub(super) fn reference(l: &Lane) -> [u32; 3] {
        let v = |r: u8| l.v.get(&r).copied().unwrap_or(0);
        let fv = |r: u8| f32::from_bits(v(r));
        let u11 = |x: f32| cvt_u32(legacy_mul(2047.0, x));
        let bit = |r: u8, b: u32| u32::from(v(r) != 0) << b;
        let d0 = (f16_bits(fv(23)) & 0x7fff) | bit(29, 15) | (u11(fv(20)) & 0xffff) << 16 | v(15) << 27;
        let d1 = (v(18) & 0x3ff) | ((v(27) << 10) & 0x1_fc00) | v(19) << 17;
        let d2 = u11(fv(25)) | ((v(22) << 11) & 0x0fff_f800) | bit(28, 28) | bit(21, 29) | bit(24, 30) | bit(30, 31);
        [d0, d1, d2]
    }

    /// The title's packing code: from 0x4dd8 up to its first store.
    pub(super) fn packing(list: &[Instruction]) -> Vec<Instruction> {
        let from = list.partition_point(|i| i.offset < 0x4dd8);
        let to = list.partition_point(|i| i.offset < 0x4f04);
        assert_eq!(list[to].name(), Some("buffer_store_format_xyzw"));
        list[from..to].to_vec()
    }

    /// The three record dwords the stores take: v7, v11, v21.
    pub(super) fn stored(l: &Lane) -> [u32; 3] {
        [7u8, 11, 21].map(|r| l.v.get(&r).copied().unwrap_or(0))
    }

    pub(super) fn decode(code: &[u8]) -> Vec<Instruction> {
        gfx10::decode(code).unwrap()
    }
}

/// A small deterministic generator for the cases.
fn next(seed: &mut u64) -> u32 {
    *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    (*seed >> 33) as u32
}

/// The packing model is the title's packing code: the same three dwords
/// for 2000 lanes of register values in the ranges the splice and the
/// title's code give them (and for out-of-range ones).
#[test]
fn the_hit_record_model_is_the_titles_packing() {
    let Some(bytes) = container() else { return };
    let native = native(&bytes);
    let list = record::decode(&native.patched_code());
    let code = record::packing(&list);
    let mut seed = 0x5eed;
    for case in 0..2000 {
        let mut l = record::Lane::default();
        let r = |l: &mut record::Lane, reg: u8, value: u32| {
            l.v.insert(reg, value);
        };
        let small = |seed: &mut u64, n: u32| next(seed) % n;
        let unit = |seed: &mut u64| (next(seed) % 100_001) as f32 / 100_000.0;
        let wild = case % 10 == 9;
        let any = |seed: &mut u64, n: u32| if wild { next(seed) } else { small(seed, n) };
        r(&mut l, 15, any(&mut seed, 32));
        r(&mut l, 18, any(&mut seed, 1024));
        r(&mut l, 19, any(&mut seed, 1 << 15));
        r(&mut l, 22, any(&mut seed, 1 << 17));
        r(&mut l, 27, any(&mut seed, 128));
        for reg in [21, 24, 28, 29, 30] {
            r(&mut l, reg, small(&mut seed, 2));
        }
        let t = (next(&mut seed) % 2_000_000) as f32 / 100.0;
        r(&mut l, 23, if case % 7 == 3 { (-1.0f32).to_bits() } else { t.to_bits() });
        r(&mut l, 25, unit(&mut seed).to_bits());
        r(&mut l, 20, unit(&mut seed).to_bits());
        let want = record::reference(&l);
        record::run(&code, &mut l);
        assert_eq!(record::stored(&l), want, "case {case}");
    }
}

/// A committed hit through the splice's outputs (U1's, `hosted_near`:
/// geometry, instance index, primitive, `1e-4 + t`, front face,
/// barycentrics, the 0x200 surface's id; the title zeroes v27 and v29
/// after it) and the title's packing gives back its values: t as an f16
/// of `t + 1e-4` in 15 bits, the barycentrics in 11 bits, the ids in their
/// fields; a miss gives the title's miss record.
#[test]
fn a_hit_comes_back_from_its_record() {
    let Some(bytes) = container() else { return };
    let native = native(&bytes);
    let code = record::packing(&record::decode(&native.patched_code()));
    let mut seed = 0xb17;
    for case in 0..500 {
        let hit = case % 5 != 4;
        let t = 0.01 + (next(&mut seed) % 1_000_000) as f32 / 1000.0;
        let (u, v) = ((next(&mut seed) % 1000) as f32 / 2000.0, (next(&mut seed) % 1000) as f32 / 2000.0);
        let (geometry, index, primitive, id9) =
            (next(&mut seed) % 1024, next(&mut seed) % (1 << 15), next(&mut seed) % (1 << 17), next(&mut seed) % 32);
        let front = next(&mut seed) % 2 == 1;
        let mut l = record::Lane::default();
        let out = |miss: u32, x: u32| if hit { x } else { miss };
        l.v.insert(15, id9);
        l.v.insert(18, out(u32::MAX, geometry));
        l.v.insert(19, out(u32::MAX, index));
        l.v.insert(22, out(u32::MAX, primitive));
        l.v.insert(23, out((-1.0f32).to_bits(), (1e-4f32 + t).to_bits()));
        l.v.insert(24, out(0, u32::from(front)));
        l.v.insert(25, out(0, u.to_bits()));
        l.v.insert(20, out(0, v.to_bits()));
        l.v.insert(21, u32::from(hit));
        for reg in [27, 28, 29, 30] {
            l.v.insert(reg, 0);
        }
        record::run(&code, &mut l);
        let [d0, d1, d2] = record::stored(&l);
        if !hit {
            // f16(-1.0) & 0x7fff, id9; geometry 0x3ff; 0x7fff index
            assert_eq!((d0 & 0x7fff, d0 >> 27), (0x3c00, id9), "case {case}");
            assert_eq!((d1 & 0x3ff, d1 >> 17), (0x3ff, 0x7fff), "case {case}");
            continue;
        }
        let back_t = record::f16_value(d0 & 0x7fff);
        assert_eq!(d0 & 0x7fff, record::f16_bits(1e-4f32 + t) & 0x7fff, "case {case}");
        assert!((back_t - t).abs() <= t * 1e-3 + 2e-4, "case {case}: {back_t} for {t}");
        assert_eq!(d0 >> 27, id9);
        assert_eq!(d1 & 0x3ff, geometry);
        assert_eq!(d1 >> 17, index);
        assert_eq!((d2 >> 11) & 0x1_ffff, primitive);
        assert_eq!(d2 >> 30 & 1, u32::from(front));
        assert_eq!(d2 >> 29 & 1, 1, "a hit");
        let (back_u, back_v) = ((d2 & 0x7ff) as f32 / 2047.0, ((d0 >> 16) & 0x7ff) as f32 / 2047.0);
        assert!((back_u - u).abs() <= 1.0 / 2047.0 && (back_v - v).abs() <= 1.0 / 2047.0, "case {case}");
    }
}

/// The irradiance cache's shadow trace (`splice::shadow_regions`,
/// `VICTORY_HOST_RT_IC=shadow`) on the title's own container:
/// `VICTORY_IC_SHADOW_CONTAINER=<file>` (`f607780aa8e502d0.compute`);
/// skipped without it.
mod shadow {
    use super::{SLOT_TLAS, USER_HOST_TLAS, lower, native, record, translate};
    use crate::native::RootType;
    use crate::splice::{self, IC_SHADOW_PROGRAM, TEST_IC_SHADOW, TEST_PROBES};

    fn container() -> Option<Vec<u8>> {
        let Some(path) = std::env::var_os("VICTORY_IC_SHADOW_CONTAINER") else {
            eprintln!("VICTORY_IC_SHADOW_CONTAINER names no container; skipped");
            return None;
        };
        Some(std::fs::read(path).unwrap())
    }

    /// `bytes` translated for waves of 32 with the probes switch and the
    /// shadow switch as given.
    fn translated(bytes: &[u8], probes: bool, shadow: bool) -> Result<super::HostShader, crate::ShaderError> {
        let wave = lower::TEST_HOST_WAVE.replace(Some(32));
        let was = TEST_PROBES.replace(Some(probes));
        let was_shadow = TEST_IC_SHADOW.replace(Some(shadow));
        let r = translate(bytes);
        TEST_IC_SHADOW.set(was_shadow);
        TEST_PROBES.set(was);
        lower::TEST_HOST_WAVE.set(wave);
        r
    }

    /// Each region leaves for the code after it only what its stand-in
    /// writes (v7) and its EXEC copy (S1's s7), and the splice is made.
    #[test]
    fn every_value_a_shadow_region_leaves_is_accounted_for() {
        let Some(bytes) = container() else { return };
        let native = native(&bytes);
        let p = crate::spill::build(&native).unwrap();
        let st = crate::structure::structure(&p).unwrap();
        for r in splice::shadow_regions() {
            let at = splice::escaping_at(&p, &st, &r).unwrap();
            let shown: Vec<String> = at.iter().map(|(reg, o)| format!("{reg:?}@{o:#x}")).collect();
            eprintln!("{:?} [{:#x}, {:#x}) leaves {}", r.query, r.entry, r.exit, shown.join(" "));
            let mut left: Vec<crate::ir::Reg> = at.iter().map(|e| e.0).collect();
            left.sort();
            let mut want = vec![crate::ir::Reg::V(splice::SHADOW_HIT)];
            want.extend(r.exec_copy.map(crate::ir::Reg::S));
            want.sort();
            assert_eq!(left, want, "{:?}", r.query);
        }
        splice::build(&native, &p, &IC_SHADOW_PROGRAM).unwrap();
    }

    /// Inside each region only its stand-in (and S1's EXEC copy); no node
    /// test, no load through a structure's address and no LDS stack left
    /// anywhere in the program.
    #[test]
    fn no_node_test_or_structure_load_is_left() {
        let Some(bytes) = container() else { return };
        let native = native(&bytes);
        let p0 = crate::spill::build(&native).unwrap();
        let p = splice::build(&native, &p0, &IC_SHADOW_PROGRAM).unwrap();
        let regions = splice::shadow_regions();
        let insts = || p.blocks.iter().flat_map(|b| &b.insts);
        for r in &regions {
            let names: Vec<&str> =
                insts().filter(|i| (r.entry..r.exit).contains(&i.machine.offset)).map(|i| i.name()).collect();
            let mut want = vec![crate::gfx10::HOSTED];
            if r.exec_copy.is_some() {
                want.push("s_mov_b32");
            }
            assert_eq!(names, want, "{:?}", r.query);
        }
        for i in insts() {
            let name = i.name();
            assert!(!name.starts_with("image_bvh"), "a node test at {:#x}", i.machine.offset);
            assert!(
                !(name.starts_with("global_") || name.starts_with("flat_") || name.starts_with("ds_")),
                "{name} at {:#x}",
                i.machine.offset
            );
        }
        let before = p0.blocks.iter().flat_map(|b| &b.insts).filter(|i| i.name().starts_with("image_bvh")).count();
        assert_eq!(before, 2);
    }

    /// The program changes only with both switches: with the probe
    /// tracer's alone it translates as without either; with both, two
    /// host top levels as root SRVs (views 3 and 4) and their user-data
    /// words for the title views t356 (table dword 24) and t355 (32) of
    /// slot 1, and title memory by address no longer read.
    #[test]
    fn the_shadow_switch_changes_the_shadow_trace() {
        let Some(bytes) = container() else { return };
        let unset = translated(&bytes, false, false).unwrap();
        let probes = translated(&bytes, true, false).unwrap();
        let shadow_alone = translated(&bytes, false, true).unwrap();
        assert_eq!(probes.dxil, unset.dxil, "the probe tracer's switch alone changed the shadow trace");
        assert_eq!(shadow_alone.dxil, unset.dxil, "the shadow switch without the probes' changed it");
        let spliced = translated(&bytes, true, true).unwrap();
        assert_ne!(spliced.dxil, unset.dxil);
        let first = IC_SHADOW_PROGRAM.first_view;
        for k in first..first + 2 {
            assert!(spliced.root_srvs.contains(&(SLOT_TLAS + k)), "{:?}", spliced.root_srvs);
            assert!(!unset.root_srvs.contains(&(SLOT_TLAS + k)));
        }
        for k in 0..first {
            assert!(!spliced.root_srvs.contains(&(SLOT_TLAS + k)), "{:?}", spliced.root_srvs);
        }
        let mut views: Vec<(u32, u8, u32)> = spliced
            .user_data
            .iter()
            .filter_map(|u| match u.root {
                RootType::Other(code) if (USER_HOST_TLAS..USER_HOST_TLAS + 8).contains(&code) => {
                    Some((code - USER_HOST_TLAS, u.slot, u.dword))
                }
                _ => None,
            })
            .collect();
        views.sort();
        assert_eq!(views, [(3, 1, 24), (4, 1, 32)]);
        assert!(
            !spliced.root_srvs.contains(&super::super::SLOT_MEMORY),
            "the spliced program still reads title memory by address"
        );
        assert_eq!(spliced.root_uavs.contains(&super::super::SLOT_HITS), splice::HITS_COUNTED);
        eprintln!(
            "unset {}: root srvs {:?}; spliced {}: root srvs {:?}, uavs {:?}",
            &blake3::hash(&unset.dxil).to_hex()[..32],
            unset.root_srvs,
            &blake3::hash(&spliced.dxil).to_hex()[..32],
            spliced.root_srvs,
            spliced.root_uavs
        );
        if let Ok(dir) = std::env::var("VICTORY_PROBES_OUT") {
            std::fs::write(std::path::Path::new(&dir).join("shadow-spliced.dxil"), &spliced.dxil).unwrap();
        }
    }

    /// dxil-spirv takes the spliced program with `--validate`: two ray
    /// queries (S1, S2), each initialized, proceeded, with a commit and an
    /// abort. Skipped without `VICTORY_DXIL_SPIRV`.
    #[test]
    fn dxil_spirv_takes_the_spliced_shadow_trace() {
        let Some(bytes) = container() else { return };
        let Some(tool) = std::env::var_os("VICTORY_DXIL_SPIRV") else {
            eprintln!("VICTORY_DXIL_SPIRV names no dxil-spirv; skipped");
            return;
        };
        let dir = std::env::temp_dir().join(format!("victory-shadow-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let host = translated(&bytes, true, true).unwrap();
        let mut roots = Vec::new();
        for (kind, slots) in [("cbv", &host.root_cbvs), ("srv", &host.root_srvs), ("uav", &host.root_uavs)] {
            for &slot in slots {
                roots.extend(["--root-descriptor".to_owned(), kind.into(), "1".into(), slot.to_string()]);
            }
        }
        let dwords = host.user_data_dwords().max(4).to_string();
        let (input, spv) = (dir.join("shadow.dxil"), dir.join("shadow.spv"));
        std::fs::write(&input, &host.dxil).unwrap();
        let out = std::process::Command::new(&tool)
            .arg(&input)
            .args(["--validate", "--bindless", "--root-constant", "0", "0", "0", &dwords])
            .args(&roots)
            .arg("--output")
            .arg(&spv)
            .output()
            .unwrap();
        let said = |b: &[u8]| String::from_utf8_lossy(b).into_owned();
        assert!(out.status.success(), "{}{}", said(&out.stdout), said(&out.stderr));
        let words: Vec<u32> =
            std::fs::read(&spv).unwrap().chunks_exact(4).map(|w| u32::from_le_bytes(w.try_into().unwrap())).collect();
        assert_eq!(words[0], 0x0723_0203, "not SPIR-V");
        let mut codes = Vec::new();
        let mut at = 5;
        while at < words.len() {
            let len = (words[at] >> 16) as usize;
            assert!(len > 0 && at + len <= words.len(), "bad instruction at word {at}");
            codes.push(words[at] & 0xffff);
            at += len;
        }
        let count = |code: u32| codes.iter().filter(|&&c| c == code).count();
        for code in [4473, 4477, 4476, 4474] {
            assert_eq!(count(code), 2, "SPIR-V opcode {code}");
        }
        assert!(count(4447) >= 1, "no structure from an address");
        // OpAtomicIAdd: five per query in diagnostics builds, none else.
        assert_eq!(count(234), if splice::HITS_COUNTED { 10 } else { 0 }, "OpAtomicIAdd");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// What the title's code after S2 stores from the stand-in's v7: a hit
    /// (1, as the title's triangle node pointer is never 0) 0 in all four
    /// channels, a miss 0.5 (0x134c-0x1364, run one lane at a time).
    #[test]
    fn a_hit_stores_shadow_and_a_miss_light() {
        let Some(bytes) = container() else { return };
        let native = native(&bytes);
        let list = record::decode(&native.patched_code());
        let from = list.partition_point(|i| i.offset < 0x134c);
        let to = list.partition_point(|i| i.offset < 0x1368);
        assert_eq!(list[to].name(), Some("v_mul_lo_u32"));
        assert_eq!(list[to + 2].name(), Some("buffer_store_format_xyzw"));
        for (hit, want) in [(1u32, 0.0f32), (0, 0.5)] {
            let mut l = record::Lane::default();
            l.v.insert(splice::SHADOW_HIT, hit);
            for r in 2..6 {
                l.v.insert(r, 0xdead_beef);
            }
            record::run(&list[from..to], &mut l);
            for r in 2..6u8 {
                assert_eq!(f32::from_bits(l.v[&r]), want, "v{r} for v7 = {hit}");
            }
        }
    }
}

/// The irradiance cache's gather (`splice::gather_regions`,
/// `VICTORY_HOST_RT_IC=gather`) on the title's own container:
/// `VICTORY_IC_GATHER_CONTAINER=<file>` (`b58eb3ca6ee46427.compute`);
/// skipped without it.
mod gather {
    use super::{SLOT_TLAS, USER_HOST_TLAS, lower, native, translate};
    use crate::ir::Reg;
    use crate::native::RootType;
    use crate::splice::{self, IC_GATHER_PROGRAM, TEST_IC_GATHER, TEST_IC_SHADOW, TEST_PROBES};

    fn container() -> Option<Vec<u8>> {
        let Some(path) = std::env::var_os("VICTORY_IC_GATHER_CONTAINER") else {
            eprintln!("VICTORY_IC_GATHER_CONTAINER names no container; skipped");
            return None;
        };
        Some(std::fs::read(path).unwrap())
    }

    /// `bytes` translated for waves of 32 with the three switches as given.
    pub(super) fn translated(
        bytes: &[u8],
        probes: bool,
        shadow: bool,
        gather: bool,
    ) -> Result<super::HostShader, crate::ShaderError> {
        let wave = lower::TEST_HOST_WAVE.replace(Some(32));
        let was = TEST_PROBES.replace(Some(probes));
        let was_shadow = TEST_IC_SHADOW.replace(Some(shadow));
        let was_gather = TEST_IC_GATHER.replace(Some(gather));
        let r = translate(bytes);
        TEST_IC_GATHER.set(was_gather);
        TEST_IC_SHADOW.set(was_shadow);
        TEST_PROBES.set(was);
        lower::TEST_HOST_WAVE.set(wave);
        r
    }

    /// Each region leaves for the code after it exactly what its stand-in
    /// writes (and G7 its EXEC copy, s21), and the splice is made.
    #[test]
    fn every_value_a_gather_region_leaves_is_accounted_for() {
        let Some(bytes) = container() else { return };
        let native = native(&bytes);
        let p = crate::spill::build(&native).unwrap();
        let st = crate::structure::structure(&p).unwrap();
        let mut wrong = Vec::new();
        for r in splice::gather_regions() {
            let at = splice::escaping_at(&p, &st, &r).unwrap();
            let shown: Vec<String> = at.iter().map(|(reg, o)| format!("{reg:?}@{o:#x}")).collect();
            eprintln!("{:?} [{:#x}, {:#x}) leaves {}", r.query, r.entry, r.exit, shown.join(" "));
            let mut left: Vec<Reg> = at.iter().map(|e| e.0).collect();
            left.sort();
            let mut want = splice::written(&r);
            want.extend(r.exec_copy.map(Reg::S));
            want.sort();
            if left != want {
                wrong.push(format!("{:?}: leaves {left:?}, its stand-in writes {want:?}", r.query));
            }
        }
        assert!(wrong.is_empty(), "{}", wrong.join("\n"));
        splice::build(&native, &p, &IC_GATHER_PROGRAM).unwrap();
    }

    /// Inside each region only its kept material loads, its stand-in, G7's
    /// EXEC copy and, for a region of parts, the jumps from its entry and to
    /// its exit; no node test, no load through a structure's address and no
    /// LDS stack left anywhere in the program (all were the regions').
    #[test]
    fn no_node_test_or_structure_load_is_left() {
        let Some(bytes) = container() else { return };
        let native = native(&bytes);
        let p0 = crate::spill::build(&native).unwrap();
        let p = splice::build(&native, &p0, &IC_GATHER_PROGRAM).unwrap();
        let regions = splice::gather_regions();
        let insts = || p.blocks.iter().flat_map(|b| &b.insts);
        for r in &regions {
            let mut inside: Vec<(usize, &str)> =
                insts().filter(|i| r.contains(i.machine.offset)).map(|i| (i.machine.offset, i.name())).collect();
            inside.sort();
            let names: Vec<&str> = inside.iter().map(|i| i.1).collect();
            let mut want = Vec::new();
            if !r.holes.is_empty() {
                want.push("s_branch");
            }
            want.extend(r.materials.iter().map(|_| "buffer_load_dword"));
            want.push(crate::gfx10::HOSTED);
            if r.exec_copy.is_some() {
                want.push("s_mov_b32");
            }
            if !r.holes.is_empty() {
                want.push("s_branch");
            }
            assert_eq!(names, want, "{:?}", r.query);
            if !r.holes.is_empty() {
                assert_eq!(inside[0].0, r.entry, "{:?}: the entry's jump", r.query);
            }
            let kept: Vec<usize> = inside.iter().filter(|i| i.1 == "buffer_load_dword").map(|i| i.0).collect();
            assert_eq!(kept, r.materials, "{:?}", r.query);
        }
        for i in insts() {
            let name = i.name();
            assert!(!name.starts_with("image_bvh"), "a node test at {:#x}", i.machine.offset);
            assert!(
                !(name.starts_with("global_") || name.starts_with("flat_") || name.starts_with("ds_")),
                "{name} at {:#x}",
                i.machine.offset
            );
        }
        let before = p0.blocks.iter().flat_map(|b| &b.insts).filter(|i| i.name().starts_with("image_bvh")).count();
        assert_eq!(before, 8);
    }

    /// The program changes only with the probes' switch and `gather`: with
    /// either alone, or with `shadow`, it translates as without any; with
    /// both, three host top levels as root SRVs (views 5-7) and their
    /// user-data words for the title views t356 (table dword 16), t355 (32)
    /// and t357 (48) of slot 1, and title memory by address no longer read.
    #[test]
    fn the_gather_switch_changes_the_gather() {
        let Some(bytes) = container() else { return };
        let unset = translated(&bytes, false, false, false).unwrap();
        for (probes, shadow, gather) in [(true, false, false), (false, false, true), (true, true, false), (false, true, true)] {
            let other = translated(&bytes, probes, shadow, gather).unwrap();
            assert_eq!(other.dxil, unset.dxil, "changed with probes {probes} shadow {shadow} gather {gather}");
        }
        let spliced = translated(&bytes, true, false, true).unwrap();
        assert_ne!(spliced.dxil, unset.dxil);
        assert_eq!(translated(&bytes, true, true, true).unwrap().dxil, spliced.dxil, "the shadow switch changed the gather");
        let first = IC_GATHER_PROGRAM.first_view;
        for k in 0..first + 3 {
            assert_eq!(spliced.root_srvs.contains(&(SLOT_TLAS + k)), k >= first, "{:?}", spliced.root_srvs);
            assert!(!unset.root_srvs.contains(&(SLOT_TLAS + k)));
        }
        let mut views: Vec<(u32, u8, u32)> = spliced
            .user_data
            .iter()
            .filter_map(|u| match u.root {
                RootType::Other(code) if (USER_HOST_TLAS..USER_HOST_TLAS + 8).contains(&code) => {
                    Some((code - USER_HOST_TLAS, u.slot, u.dword))
                }
                _ => None,
            })
            .collect();
        views.sort();
        assert_eq!(views, [(5, 1, 16), (6, 1, 32), (7, 1, 48)]);
        assert!(
            unset.root_srvs.contains(&super::super::SLOT_MEMORY),
            "the unspliced gather reads title memory by address"
        );
        assert!(
            !spliced.root_srvs.contains(&super::super::SLOT_MEMORY),
            "the spliced gather still reads title memory by address"
        );
        assert_eq!(spliced.root_uavs.contains(&super::super::SLOT_HITS), splice::HITS_COUNTED);
        eprintln!(
            "unset {}: root srvs {:?}; spliced {}: root srvs {:?}, uavs {:?}",
            &blake3::hash(&unset.dxil).to_hex()[..32],
            unset.root_srvs,
            &blake3::hash(&spliced.dxil).to_hex()[..32],
            spliced.root_srvs,
            spliced.root_uavs
        );
        if let Ok(dir) = std::env::var("VICTORY_PROBES_OUT") {
            std::fs::write(std::path::Path::new(&dir).join("gather-spliced.dxil"), &spliced.dxil).unwrap();
        }
    }

    /// dxil-spirv takes the spliced gather with `--validate`: eight ray
    /// queries (L1-L8), each initialized, proceeded, with a commit and an
    /// abort. Skipped without `VICTORY_DXIL_SPIRV`.
    #[test]
    fn dxil_spirv_takes_the_spliced_gather() {
        let Some(bytes) = container() else { return };
        let Some(tool) = std::env::var_os("VICTORY_DXIL_SPIRV") else {
            eprintln!("VICTORY_DXIL_SPIRV names no dxil-spirv; skipped");
            return;
        };
        let dir = std::env::temp_dir().join(format!("victory-gather-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let mut atomics = Vec::new();
        for (name, gather) in [("unset", false), ("spliced", true)] {
            let host = translated(&bytes, gather, false, gather).unwrap();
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
            let said = |b: &[u8]| String::from_utf8_lossy(b).into_owned();
            assert!(out.status.success(), "{name}: {}{}", said(&out.stdout), said(&out.stderr));
            let words: Vec<u32> =
                std::fs::read(&spv).unwrap().chunks_exact(4).map(|w| u32::from_le_bytes(w.try_into().unwrap())).collect();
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
                "{name}: {} words; initialize {}, proceed {}, confirm {}, terminate {}, from address {}, atomics {}",
                words.len(),
                count(4473),
                count(4477),
                count(4476),
                count(4474),
                count(4447),
                count(234)
            );
            let queries = if gather { 8 } else { 0 };
            for code in [4473, 4477, 4476, 4474] {
                assert_eq!(count(code), queries, "{name}: SPIR-V opcode {code}");
            }
            if gather {
                assert!(count(4447) >= 1, "no structure from an address");
            }
            atomics.push(count(234));
        }
        // OpAtomicIAdd: the title's own, and five per query in diagnostics
        // builds (its committed hit, ray traced, ray asked, candidates'
        // faces met).
        assert_eq!(atomics[1], atomics[0] + if splice::HITS_COUNTED { 40 } else { 0 }, "OpAtomicIAdd");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// One lane's operations on the CPU, for the stand-in's own post-block
    /// (`hosted::PostOps`): every value its bits, an i1 0 or 1.
    struct Cpu;

    impl crate::emit::lower::hosted::PostOps for Cpu {
        type V = u32;
        fn float(&mut self, bits: u32) -> u32 {
            bits
        }
        fn int(&mut self, x: u32) -> u32 {
            x
        }
        fn truth(&mut self, b: bool) -> u32 {
            u32::from(b)
        }
        fn fadd(&mut self, a: u32, b: u32) -> u32 {
            (f32::from_bits(a) + f32::from_bits(b)).to_bits()
        }
        fn fcmp(&mut self, p: u8, a: u32, b: u32) -> u32 {
            use crate::emit::bitcode::pred;
            let (a, b) = (f32::from_bits(a), f32::from_bits(b));
            u32::from(match p {
                pred::OGT => a > b,
                pred::OLT => a < b,
                pred::OLE => a <= b,
                p => panic!("predicate {p}"),
            })
        }
        fn fmin(&mut self, a: u32, b: u32) -> u32 {
            // Of two zeros -0 unless neither is (`Lower::max_min`).
            if (a | b) & 0x7fff_ffff == 0 { a | b } else { f32::from_bits(a).min(f32::from_bits(b)).to_bits() }
        }
        fn select(&mut self, c: u32, t: u32, f: u32) -> u32 {
            if c != 0 { t } else { f }
        }
        fn and(&mut self, a: u32, b: u32) -> u32 {
            a & b
        }
        fn xor(&mut self, a: u32, b: u32) -> u32 {
            a ^ b
        }
        fn zext(&mut self, b: u32) -> u32 {
            b
        }
        fn bits(&mut self, f: u32) -> u32 {
            f
        }
    }

    /// One lane of G1: its committed hit (a miss: t the TMax, the rest 0)
    /// and its trackers.
    #[derive(Clone, Copy, Debug)]
    struct Lane {
        hit: bool,
        t: f32,
        t_b: f32,
        t1: f32,
        t8: f32,
        id8: u32,
        t9: f32,
        id9: u32,
        geometry: u32,
        index: u32,
        primitive: u32,
        front: bool,
        bary: [f32; 2],
    }

    /// The VGPRs G1's stand-in leaves for lane `l`, by its region's outs
    /// (`splice::gather_regions`): the stand-in's own post-block
    /// (`hosted::gather_field_post`) run on the CPU.
    fn post(l: &Lane) -> std::collections::BTreeMap<u8, u32> {
        use crate::emit::lower::hosted::{Committed, gather_field_post};
        let on = |x: u32| if l.hit { x } else { 0 };
        let hit = Committed {
            hit: u32::from(l.hit),
            t: l.t.to_bits(),
            bary: [on(l.bary[0].to_bits()), on(l.bary[1].to_bits())],
            front: on(u32::from(l.front)),
            index: on(l.index),
            geometry: on(l.geometry),
            primitive: on(l.primitive),
            hit_group: on(7),
        };
        let far = 10000f32.to_bits();
        // t1, t8, id8, tT, its record, t9, id9, tB
        let tr = [l.t1.to_bits(), l.t8.to_bits(), l.id8, far, 0, l.t9.to_bits(), l.id9, l.t_b.to_bits()];
        let outs = gather_field_post(&mut Cpu, &hit, &tr);
        let region = splice::gather_regions().into_iter().find(|r| r.query == splice::Query::GatherField).unwrap();
        region
            .outs
            .iter()
            .map(|&(reg, out)| {
                let v = outs.iter().find(|(o, _)| *o == out).unwrap_or_else(|| panic!("G1 leaves no {out:?}"));
                (reg, v.1)
            })
            .collect()
    }

    /// The title's packing of the hit record (0x8280-0x83bc, run one lane at
    /// a time with the stage merges' registers as G1's stand-in leaves them,
    /// its own post-block run on the CPU, v12 1 for a near hit or back
    /// surface, v23 0, v29 no far hit) gives a hit's values back as the
    /// resolve decodes them (the probe tracer's layout): t as an f16 in 15
    /// bits, the barycentrics in 11 bits, the ids in their fields, a surface
    /// at the hit's own distance taken as not past it; a hit past its back
    /// surface the back surface's distance and geometry 0x3ff, one with a
    /// back surface within 1e-4 before it the hit; a miss with none
    /// geometry 0x3ff, index 0x7fff, no near bit.
    #[test]
    fn a_gather_hit_comes_back_from_its_record() {
        let Some(bytes) = container() else { return };
        let native = native(&bytes);
        let list = super::record::decode(&native.patched_code());
        let from = list.partition_point(|i| i.offset < 0x8280);
        let to = list.partition_point(|i| i.offset < 0x83c0);
        assert_eq!(list[to].name(), Some("buffer_store_format_xyzw"));
        let code: Vec<crate::gfx10::Instruction> = list[from..to]
            .iter()
            .filter(|i| !matches!(i.name(), Some("s_mul_i32" | "s_or_b32" | "s_mov_b32" | "v_mul_u32_u24")))
            .cloned()
            .collect();
        let mut seed = 0x9a7;
        for case in 0..800 {
            let next = |s: &mut u64| super::next(s);
            let t = 0.01 + (next(&mut seed) % 1_000_000) as f32 / 1000.0;
            let kind = case % 8;
            // 0: a 0x200 surface before the hit; 1: a back surface before
            // it; 2: a 0x1000 surface before it; 3: a 0x800 surface before
            // it; 4: a miss with a back surface; 5: a miss without; 6: the
            // 0x1000, 0x800 and 0x200 surfaces at the hit (`<=`: theirs);
            // 7: a back surface within the title's 1e-4 before the hit
            // (`t > 1e-4 + tB` does not hold: the hit's).
            let hit = !matches!(kind, 4 | 5);
            let at = |k: &[usize], x: f32| if k.contains(&kind) { x } else { 10000.0 };
            let l = Lane {
                hit,
                t: if hit { t } else { 50.0 },
                t_b: if kind == 7 { t - 5e-5 } else { at(&[1, 4], t * 0.5) },
                t1: at(&[2, 6], if kind == 6 { t } else { t * 0.25 }),
                t8: at(&[3, 6], if kind == 6 { t } else { t * 0.75 }),
                id8: 1 + next(&mut seed) % 100,
                t9: at(&[0, 6], if kind == 6 { t } else { t * 0.5 }),
                id9: next(&mut seed) % 31,
                geometry: next(&mut seed) % 1023,
                index: next(&mut seed) % (1 << 15),
                primitive: next(&mut seed) % (1 << 17),
                front: next(&mut seed) % 2 == 1,
                bary: [(next(&mut seed) % 1000) as f32 / 2000.0, (next(&mut seed) % 1000) as f32 / 2000.0],
            };
            let mut lane = super::record::Lane::default();
            for (reg, v) in post(&l) {
                lane.v.insert(reg, v);
            }
            // v12: 1 for a near hit or a back surface (the stage merges')
            let near = kind != 5;
            lane.v.insert(12, u32::from(near));
            lane.v.insert(23, 0);
            lane.v.insert(29, 0);
            super::record::run(&code, &mut lane);
            let [d0, d1, d2] = [12u8, 16, 20].map(|r| lane.v[&r]);
            let (geometry, index) = (d1 & 0x3ff, d1 >> 17);
            assert_eq!(d2 >> 31, u32::from(near), "case {case}: the near bit");
            let id9 = if matches!(kind, 0 | 6) { l.id9 } else { 31 };
            assert_eq!(d0 >> 27, id9, "case {case}: id9");
            assert_eq!(d0 >> 15 & 1, u32::from(matches!(kind, 2 | 6)), "case {case}: the surface bit");
            match kind {
                0 | 2 | 3 | 6 | 7 => {
                    assert_eq!(d0 & 0x7fff, super::record::f16_bits(l.t) & 0x7fff, "case {case}");
                    assert_eq!((geometry, index), (l.geometry, l.index), "case {case}");
                    assert_eq!((d2 >> 11) & 0x1_ffff, l.primitive, "case {case}");
                    assert_eq!(d2 >> 30 & 1, u32::from(l.front), "case {case}");
                    let id8 = if matches!(kind, 3 | 6) { l.id8 & 0x7f } else { 0 };
                    assert_eq!((d1 >> 10) & 0x7f, id8, "case {case}: id8");
                    let (u, v) = ((d2 & 0x7ff) as f32 / 2047.0, ((d0 >> 16) & 0x7ff) as f32 / 2047.0);
                    assert!((u - l.bary[0]).abs() <= 1.0 / 2047.0 && (v - l.bary[1]).abs() <= 1.0 / 2047.0, "case {case}");
                }
                1 | 4 => {
                    // the back surface: its distance, geometry 0x3ff, no ids
                    assert_eq!(d0 & 0x7fff, super::record::f16_bits(l.t_b) & 0x7fff, "case {case}");
                    assert_eq!((geometry, index), (0x3ff, 0x7fff), "case {case}");
                    assert_eq!(d2 >> 30 & 1, 0, "case {case}");
                    assert_eq!((d1 >> 10) & 0x7f, 0, "case {case}: id8");
                }
                _ => {
                    assert_eq!(d0 & 0x7fff, super::record::f16_bits(-1.0) & 0x7fff, "case {case}");
                    assert_eq!((geometry, index), (0x3ff, 0x7fff), "case {case}");
                }
            }
        }
    }
}

/// The primary gather (`splice::primary_gather_regions`,
/// `VICTORY_HOST_RT_GATHERS=primary`) on the title's own container:
/// `VICTORY_PRIMARY_GATHER_CONTAINER=<file>` (`3592426e3e9142d8.compute`);
/// skipped without it. The test against the irradiance cache gather's
/// container needs `VICTORY_IC_GATHER_CONTAINER` as well.
mod primary_gather {
    use super::{SLOT_TLAS, USER_HOST_TLAS, lower, native, translate};
    use crate::ir::Reg;
    use crate::native::RootType;
    use crate::splice::{self, PRIMARY_GATHER_PROGRAM, TEST_IC_GATHER, TEST_IC_SHADOW, TEST_PRIMARY_GATHER, TEST_PROBES};
    use std::collections::BTreeMap;

    fn container_of(name: &str) -> Option<Vec<u8>> {
        let Some(path) = std::env::var_os(name) else {
            eprintln!("{name} names no container; skipped");
            return None;
        };
        Some(std::fs::read(path).unwrap())
    }

    fn container() -> Option<Vec<u8>> {
        container_of("VICTORY_PRIMARY_GATHER_CONTAINER")
    }

    /// `bytes` translated for waves of 32 with the probes' switch, the
    /// irradiance cache's two and `primary` as given.
    fn translated(
        bytes: &[u8],
        probes: bool,
        ic: bool,
        primary: bool,
    ) -> Result<super::HostShader, crate::ShaderError> {
        let wave = lower::TEST_HOST_WAVE.replace(Some(32));
        let was = TEST_PROBES.replace(Some(probes));
        let was_shadow = TEST_IC_SHADOW.replace(Some(ic));
        let was_gather = TEST_IC_GATHER.replace(Some(ic));
        let was_primary = TEST_PRIMARY_GATHER.replace(Some(primary));
        let r = translate(bytes);
        TEST_PRIMARY_GATHER.set(was_primary);
        TEST_IC_GATHER.set(was_gather);
        TEST_IC_SHADOW.set(was_shadow);
        TEST_PROBES.set(was);
        lower::TEST_HOST_WAVE.set(wave);
        r
    }

    /// The primary gather is spliced only with the probes' switch and
    /// `primary`; the irradiance cache's entries and its own do not turn
    /// each other's programs on.
    #[test]
    fn the_primary_gather_needs_both_switches() {
        let hash = |s: &str| u64::from_str_radix(s, 16).unwrap();
        let was = (TEST_PROBES.get(), TEST_IC_GATHER.get(), TEST_PRIMARY_GATHER.get());
        for (probes, ic, primary) in
            [(false, false, false), (true, false, false), (false, false, true), (true, true, false), (true, false, true)]
        {
            TEST_PROBES.set(Some(probes));
            TEST_IC_GATHER.set(Some(ic));
            TEST_PRIMARY_GATHER.set(Some(primary));
            assert_eq!(splice::spliced(hash(splice::PRIMARY_GATHER)).is_some(), probes && primary);
            assert_eq!(splice::spliced_named(splice::PRIMARY_GATHER).is_some(), probes && primary);
            assert_eq!(splice::spliced(hash(splice::IC_GATHER)).is_some(), probes && ic);
        }
        TEST_PROBES.set(was.0);
        TEST_IC_GATHER.set(was.1);
        TEST_PRIMARY_GATHER.set(was.2);
        assert!(std::ptr::eq(splice::view_program(8).unwrap(), &PRIMARY_GATHER_PROGRAM));
        assert!(std::ptr::eq(splice::view_program(10).unwrap(), &PRIMARY_GATHER_PROGRAM));
    }

    /// The switch is a list, and the cache key's record names each program
    /// it splices and nothing else.
    #[test]
    fn the_gathers_switch_is_keyed_by_the_programs_it_splices() {
        let key = |v: &str| splice::gathers_key(v).map(|k| String::from_utf8(k).unwrap());
        assert_eq!(key("primary").as_deref(), Some("VICTORY_HOST_RT_GATHERS:primary=3592426e3e9142d8"));
        assert_eq!(key(" Primary , other"), key("primary"));
        for none in ["", "primaries", "other", "0"] {
            assert_eq!(key(none), None, "{none}");
        }
        for (name, program) in splice::GATHERS {
            assert!(key(name).unwrap().contains(program));
            assert!(splice::PROGRAMS.iter().any(|s| s.hash == program));
        }
    }

    /// Each of its regions is the irradiance cache gather's region it is
    /// lowered as, with registers of its own, and the stand-in's reads are
    /// those registers.
    #[test]
    fn each_region_is_lowered_as_the_gathers_of_its_kind() {
        let (ic, own) = (splice::gather_regions(), splice::primary_gather_regions());
        assert_eq!(ic.len(), own.len());
        let regs = splice::gather_registers(splice::Query::PrimaryPair).unwrap();
        for (a, b) in ic.iter().zip(&own) {
            assert_eq!(b.query.as_gather(), Some(a.query));
            assert_eq!(a.query.as_gather(), Some(a.query));
            assert!(std::ptr::eq(splice::gather_registers(b.query).unwrap(), regs));
            assert!(!std::ptr::eq(splice::gather_registers(a.query).unwrap(), regs));
            // The same outs, in the same order.
            let kinds = |r: &splice::Region| r.outs.iter().map(|o| o.1).collect::<Vec<_>>();
            assert_eq!(kinds(a), kinds(b), "{:?}", b.query);
            assert_eq!((a.holes.len(), a.materials.len()), (b.holes.len(), b.materials.len()));
            assert_eq!(a.exec_copy.is_some(), b.exec_copy.is_some());
            let again = matches!(a.query, splice::Query::GatherMainOn | splice::Query::GatherPairOn);
            let mut want: Vec<u8> = if again { regs.again_point.to_vec() } else { regs.point.to_vec() };
            want.extend(regs.direction);
            if a.query != splice::Query::GatherFar {
                want.push(if again { regs.again_t_max } else { regs.t_max });
            }
            if matches!(a.query, splice::Query::GatherPair | splice::Query::GatherPairOn) {
                want.push(if again { regs.again_reach } else { regs.reach });
                assert_eq!(b.scalars, [regs.radius]);
            } else {
                assert!(b.scalars.is_empty());
            }
            assert_eq!(b.vectors, want, "{:?}", b.query);
        }
        assert_eq!(splice::Query::Near.as_gather(), None);
        assert!(splice::gather_registers(splice::Query::ShadowMain).is_none());
    }

    /// Each region leaves for the code after it exactly what its stand-in
    /// writes (and G7 its EXEC copy, s13), and the splice is made.
    #[test]
    fn every_value_a_primary_region_leaves_is_accounted_for() {
        let Some(bytes) = container() else { return };
        let native = native(&bytes);
        let p = crate::spill::build(&native).unwrap();
        let st = crate::structure::structure(&p).unwrap();
        let mut wrong = Vec::new();
        for r in splice::primary_gather_regions() {
            let at = splice::escaping_at(&p, &st, &r).unwrap();
            let shown: Vec<String> = at.iter().map(|(reg, o)| format!("{reg:?}@{o:#x}")).collect();
            eprintln!("{:?} [{:#x}, {:#x}) leaves {}", r.query, r.entry, r.exit, shown.join(" "));
            let mut left: Vec<Reg> = at.iter().map(|e| e.0).collect();
            left.sort();
            let mut want = splice::written(&r);
            want.extend(r.exec_copy.map(Reg::S));
            want.sort();
            if left != want {
                wrong.push(format!("{:?}: leaves {left:?}, its stand-in writes {want:?}", r.query));
            }
        }
        assert!(wrong.is_empty(), "{}", wrong.join("\n"));
        splice::build(&native, &p, &PRIMARY_GATHER_PROGRAM).unwrap();
    }

    /// Inside each region only its kept material loads, its stand-in, G7's
    /// EXEC copy and, for a region of parts, the jumps from its entry and to
    /// its exit; no node test, no load through a structure's address and no
    /// LDS stack left anywhere in the program; and every instruction outside
    /// the regions is there as it was, in its order.
    #[test]
    fn no_node_test_or_structure_load_is_left() {
        let Some(bytes) = container() else { return };
        let native = native(&bytes);
        let p0 = crate::spill::build(&native).unwrap();
        let p = splice::build(&native, &p0, &PRIMARY_GATHER_PROGRAM).unwrap();
        let regions = splice::primary_gather_regions();
        let insts = || p.blocks.iter().flat_map(|b| &b.insts);
        for r in &regions {
            let mut inside: Vec<(usize, &str)> =
                insts().filter(|i| r.contains(i.machine.offset)).map(|i| (i.machine.offset, i.name())).collect();
            inside.sort();
            let names: Vec<&str> = inside.iter().map(|i| i.1).collect();
            let mut want = Vec::new();
            if !r.holes.is_empty() {
                want.push("s_branch");
            }
            want.extend(r.materials.iter().map(|_| "buffer_load_dword"));
            want.push(crate::gfx10::HOSTED);
            if r.exec_copy.is_some() {
                want.push("s_mov_b32");
            }
            if !r.holes.is_empty() {
                want.push("s_branch");
            }
            assert_eq!(names, want, "{:?}", r.query);
            if !r.holes.is_empty() {
                assert_eq!(inside[0].0, r.entry, "{:?}: the entry's jump", r.query);
            }
            let kept: Vec<usize> = inside.iter().filter(|i| i.1 == "buffer_load_dword").map(|i| i.0).collect();
            assert_eq!(kept, r.materials, "{:?}", r.query);
        }
        for i in insts() {
            let name = i.name();
            assert!(!name.starts_with("image_bvh"), "a node test at {:#x}", i.machine.offset);
            assert!(
                !(name.starts_with("global_") || name.starts_with("flat_") || name.starts_with("ds_")),
                "{name} at {:#x}",
                i.machine.offset
            );
        }
        let before = p0.blocks.iter().flat_map(|b| &b.insts).filter(|i| i.name().starts_with("image_bvh")).count();
        assert_eq!(before, 8);
        // Outside the regions: the machine words as they were.
        let outside = |p: &crate::ir::Program| {
            let mut v: Vec<(usize, Vec<u32>)> = p
                .blocks
                .iter()
                .flat_map(|b| &b.insts)
                .filter(|i| !regions.iter().any(|r| r.contains(i.machine.offset)))
                .map(|i| (i.machine.offset, i.machine.words.clone()))
                .collect();
            v.sort();
            v.dedup();
            v
        };
        assert_eq!(outside(&p), outside(&p0), "an instruction outside the regions changed");
    }

    /// An instruction's mnemonic and operands with the register numbers
    /// and the branch target taken out (`v_cndmask_b32 v#, 0, v#, vcc_lo`):
    /// what two inlinings of one function share.
    pub(super) fn shape(i: &crate::gfx10::Instruction) -> String {
        let text = i.text(false);
        let bytes = text.as_bytes();
        let Some(space) = text.find(' ') else { return text };
        let mut out = text[..space].to_owned();
        let mut k = space;
        while k < bytes.len() {
            let c = bytes[k] as char;
            let word = k > 0 && (bytes[k - 1].is_ascii_alphanumeric() || bytes[k - 1] == b'_');
            let register = (c == 'v' || c == 's')
                && !word
                && bytes.get(k + 1).is_some_and(|n| n.is_ascii_digit() || *n == b'[');
            if register {
                out.push(c);
                out.push('#');
                k += 1;
                if bytes[k] == b'[' {
                    // a range `[a:b]`: its length stays
                    let end = k + text[k..].find(']').unwrap();
                    let (a, b) = text[k + 1..end].split_once(':').unwrap();
                    out.push_str(&format!("x{}", b.parse::<u32>().unwrap() - a.parse::<u32>().unwrap() + 1));
                    k = end + 1;
                } else {
                    while k < bytes.len() && bytes[k].is_ascii_digit() {
                        k += 1;
                    }
                }
            } else if text[k..].starts_with("label_") {
                out.push_str("label");
                k += 6;
                while k < bytes.len() && bytes[k].is_ascii_hexdigit() {
                    k += 1;
                }
            } else {
                out.push(c);
                k += 1;
            }
        }
        out
    }

    /// The trace is the irradiance cache gather's: region by region the
    /// same instructions (mnemonic, literals, operand kinds; registers and
    /// branch targets aside, [`shape`]), as many of each; so are the spans
    /// the regions' rays come from. (Their order differs only by neighbours
    /// the scheduler swapped; the pairing one by one, with every branch to
    /// its pair's target, was made offline for the decode.) And the
    /// instructions the decode names are each other's.
    #[test]
    fn the_trace_is_the_irradiance_cache_gathers() {
        let Some(bytes) = container() else { return };
        let Some(ic_bytes) = container_of("VICTORY_IC_GATHER_CONTAINER") else { return };
        let (own, ic) = (native(&bytes), native(&ic_bytes));
        let own = crate::gfx10::decode(&own.patched_code()).unwrap();
        let ic = crate::gfx10::decode(&ic.patched_code()).unwrap();
        let shapes = |list: &[crate::gfx10::Instruction], inside: &dyn Fn(usize) -> bool| {
            let mut m: BTreeMap<String, u32> = BTreeMap::new();
            for i in list.iter().filter(|i| inside(i.offset)) {
                *m.entry(shape(i)).or_default() += 1;
            }
            m
        };
        let total = |m: &BTreeMap<String, u32>| m.values().sum::<u32>();
        let mut counted = 0;
        for (a, b) in splice::gather_regions().iter().zip(&splice::primary_gather_regions()) {
            let (sa, sb) = (shapes(&ic, &|o| a.contains(o)), shapes(&own, &|o| b.contains(o)));
            eprintln!("{:?}: {} instructions, {} shapes", b.query, total(&sb), sb.len());
            assert!(total(&sa) > 300);
            counted += total(&sa);
            assert_eq!(sa, sb, "{:?} is not {:?}", b.query, a.query);
        }
        assert_eq!(counted, 5010, "the regions' instructions");
        // The whole trace of the first six loops, the code between the
        // regions with it (the rays' TMax, the second trace's origin, the
        // lanes each region takes), L8's part and L7's.
        for (a, b) in [((0x628, 0x5e24), (0x70c, 0x5f04)), ((0x84e8, 0x9198), (0x8d20, 0x99d0)), ((0x6f90, 0x77d0), (0x7724, 0x7f68))] {
            let (sa, sb) = (shapes(&ic, &|o| (a.0..a.1).contains(&o)), shapes(&own, &|o| (b.0..b.1).contains(&o)));
            assert_eq!(sa, sb, "[{:#x}, {:#x}) is not [{:#x}, {:#x})", b.0, b.1, a.0, a.1);
        }
        // The instance masks: 0x58 in seven loops, any bit in L7; in both.
        for list in [&ic, &own] {
            let masks = list.iter().filter(|i| i.text(false).contains("lit(0x58000000)")).count();
            assert_eq!(masks, 7);
        }
        let at = |list: &[crate::gfx10::Instruction], o: usize| {
            let n = list.binary_search_by_key(&o, |i| i.offset).unwrap_or_else(|_| panic!("no instruction at {o:#x}"));
            shape(&list[n])
        };
        // The second trace's origin and reach, the first's reach, the
        // radius; each region's exit; each node test; each material load.
        let named = [(0x27e8, 0x28c8), (0x27f0, 0x28d0), (0x27f8, 0x28d8), (0x2834, 0x2914), (0x8e4, 0x9c8), (0x644, 0x728)];
        for (a, b) in named {
            assert_eq!(at(&ic, a), at(&own, b), "{a:#x} and {b:#x}");
        }
        for (a, b) in splice::gather_regions().iter().zip(&splice::primary_gather_regions()) {
            assert_eq!(at(&ic, a.exit), at(&own, b.exit), "{:?}'s exit", b.query);
            for (x, y) in a.materials.iter().zip(b.materials) {
                assert_eq!(at(&ic, *x), at(&own, *y), "{:?}'s material load", b.query);
            }
        }
    }

    /// The program changes only with the probes' switch and `primary`: with
    /// either alone, or with the irradiance cache's entries, it translates
    /// as without any; with both, three host top levels as root SRVs (views
    /// 8-10) and their user-data words for the title views t356 (table
    /// dword 16), t355 (32) and t357 (48) of slot 1, and title memory by
    /// address no longer read.
    #[test]
    fn the_primary_switch_changes_the_primary_gather() {
        let Some(bytes) = container() else { return };
        let unset = translated(&bytes, false, false, false).unwrap();
        for (probes, ic, primary) in [(true, false, false), (false, false, true), (true, true, false), (false, true, true)] {
            let other = translated(&bytes, probes, ic, primary).unwrap();
            assert_eq!(other.dxil, unset.dxil, "changed with probes {probes} ic {ic} primary {primary}");
        }
        let spliced = translated(&bytes, true, false, true).unwrap();
        assert_ne!(spliced.dxil, unset.dxil);
        assert_eq!(translated(&bytes, true, true, true).unwrap().dxil, spliced.dxil, "the cache's switch changed it");
        let first = PRIMARY_GATHER_PROGRAM.first_view;
        assert_eq!(first, 8);
        for k in 0..splice::VIEWS {
            let own = (first..first + 3).contains(&k);
            assert_eq!(spliced.root_srvs.contains(&(SLOT_TLAS + k)), own, "{:?}", spliced.root_srvs);
            assert!(!unset.root_srvs.contains(&(SLOT_TLAS + k)));
        }
        let mut views: Vec<(u32, u8, u32)> = spliced
            .user_data
            .iter()
            .filter_map(|u| match u.root {
                RootType::Other(code) if (USER_HOST_TLAS..USER_HOST_TLAS + u32::from(splice::VIEWS)).contains(&code) => {
                    Some((code - USER_HOST_TLAS, u.slot, u.dword))
                }
                _ => None,
            })
            .collect();
        views.sort();
        assert_eq!(views, [(8, 1, 16), (9, 1, 32), (10, 1, 48)]);
        assert!(
            unset.root_srvs.contains(&super::super::SLOT_MEMORY),
            "the unspliced primary gather reads title memory by address"
        );
        assert!(
            !spliced.root_srvs.contains(&super::super::SLOT_MEMORY),
            "the spliced primary gather still reads title memory by address"
        );
        assert_eq!(spliced.root_uavs.contains(&super::super::SLOT_HITS), splice::HITS_COUNTED);
        eprintln!(
            "unset {}: root srvs {:?}; spliced {}: root srvs {:?}, uavs {:?}",
            &blake3::hash(&unset.dxil).to_hex()[..32],
            unset.root_srvs,
            &blake3::hash(&spliced.dxil).to_hex()[..32],
            spliced.root_srvs,
            spliced.root_uavs
        );
        // The irradiance cache gather does not change with `primary`.
        if let Some(ic) = container_of("VICTORY_IC_GATHER_CONTAINER") {
            let with = translated(&ic, true, true, true).unwrap();
            let without = translated(&ic, true, true, false).unwrap();
            assert_eq!(with.dxil, without.dxil, "`primary` changed the irradiance cache gather");
        }
        if let Ok(dir) = std::env::var("VICTORY_PROBES_OUT") {
            std::fs::write(std::path::Path::new(&dir).join("primary-gather-spliced.dxil"), &spliced.dxil).unwrap();
        }
    }

    /// dxil-spirv takes the spliced primary gather with `--validate`: eight
    /// ray queries (L1-L8), each initialized, proceeded, with a commit and
    /// an abort. Skipped without `VICTORY_DXIL_SPIRV`.
    #[test]
    fn dxil_spirv_takes_the_spliced_primary_gather() {
        let Some(bytes) = container() else { return };
        let Some(tool) = std::env::var_os("VICTORY_DXIL_SPIRV") else {
            eprintln!("VICTORY_DXIL_SPIRV names no dxil-spirv; skipped");
            return;
        };
        let dir = std::env::temp_dir().join(format!("victory-primary-gather-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let mut atomics = Vec::new();
        for (name, on) in [("unset", false), ("spliced", true)] {
            let host = translated(&bytes, on, false, on).unwrap();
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
            let said = |b: &[u8]| String::from_utf8_lossy(b).into_owned();
            assert!(out.status.success(), "{name}: {}{}", said(&out.stdout), said(&out.stderr));
            let words: Vec<u32> =
                std::fs::read(&spv).unwrap().chunks_exact(4).map(|w| u32::from_le_bytes(w.try_into().unwrap())).collect();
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
                "{name}: {} words; initialize {}, proceed {}, confirm {}, terminate {}, from address {}, atomics {}",
                words.len(),
                count(4473),
                count(4477),
                count(4476),
                count(4474),
                count(4447),
                count(234)
            );
            let queries = if on { 8 } else { 0 };
            for code in [4473, 4477, 4476, 4474] {
                assert_eq!(count(code), queries, "{name}: SPIR-V opcode {code}");
            }
            if on {
                assert!(count(4447) >= 1, "no structure from an address");
            }
            atomics.push(count(234));
        }
        // OpAtomicIAdd: the title's own, and five per query in diagnostics
        // builds.
        assert_eq!(atomics[1], atomics[0] + if splice::HITS_COUNTED { 40 } else { 0 }, "OpAtomicIAdd");
        let _ = std::fs::remove_dir_all(&dir);
    }
}

/// The alpha gather (`splice::alpha_gather_regions`,
/// `VICTORY_HOST_RT_GATHERS=alpha`) on the title's own container:
/// `VICTORY_ALPHA_GATHER_CONTAINER=<file>` (`36f04a4ed0ad1d9b.compute`);
/// skipped without it. The test against the irradiance cache gather's
/// container needs `VICTORY_IC_GATHER_CONTAINER` as well.
mod alpha_gather {
    use super::{SLOT_TLAS, USER_HOST_TLAS, lower, native, translate};
    use crate::ir::Reg;
    use crate::native::RootType;
    use crate::splice::{
        self, ALPHA_GATHER_PROGRAM, Query, TEST_ALPHA_GATHER, TEST_IC_GATHER, TEST_IC_SHADOW, TEST_PRIMARY_GATHER,
        TEST_PROBES,
    };
    use std::collections::BTreeMap;

    fn container_of(name: &str) -> Option<Vec<u8>> {
        let Some(path) = std::env::var_os(name) else {
            eprintln!("{name} names no container; skipped");
            return None;
        };
        Some(std::fs::read(path).unwrap())
    }

    fn container() -> Option<Vec<u8>> {
        container_of("VICTORY_ALPHA_GATHER_CONTAINER")
    }

    /// `bytes` translated for waves of 32 with the probes' switch, the
    /// irradiance cache's two and `primary` as `others`, and `alpha`.
    fn translated(
        bytes: &[u8],
        probes: bool,
        others: bool,
        alpha: bool,
    ) -> Result<super::HostShader, crate::ShaderError> {
        let wave = lower::TEST_HOST_WAVE.replace(Some(32));
        let was = TEST_PROBES.replace(Some(probes));
        let was_shadow = TEST_IC_SHADOW.replace(Some(others));
        let was_gather = TEST_IC_GATHER.replace(Some(others));
        let was_primary = TEST_PRIMARY_GATHER.replace(Some(others));
        let was_alpha = TEST_ALPHA_GATHER.replace(Some(alpha));
        let r = translate(bytes);
        TEST_ALPHA_GATHER.set(was_alpha);
        TEST_PRIMARY_GATHER.set(was_primary);
        TEST_IC_GATHER.set(was_gather);
        TEST_IC_SHADOW.set(was_shadow);
        TEST_PROBES.set(was);
        lower::TEST_HOST_WAVE.set(wave);
        r
    }

    /// The alpha gather is spliced only with the probes' switch and
    /// `alpha`; `primary` and the irradiance cache's entries do not turn it
    /// on, nor it them.
    #[test]
    fn the_alpha_gather_needs_both_switches() {
        let hash = |s: &str| u64::from_str_radix(s, 16).unwrap();
        let was = (TEST_PROBES.get(), TEST_PRIMARY_GATHER.get(), TEST_ALPHA_GATHER.get());
        for (probes, primary, alpha) in
            [(false, false, false), (true, false, false), (false, false, true), (true, true, false), (true, false, true)]
        {
            TEST_PROBES.set(Some(probes));
            TEST_PRIMARY_GATHER.set(Some(primary));
            TEST_ALPHA_GATHER.set(Some(alpha));
            assert_eq!(splice::spliced(hash(splice::ALPHA_GATHER)).is_some(), probes && alpha);
            assert_eq!(splice::spliced_named(splice::ALPHA_GATHER).is_some(), probes && alpha);
            assert_eq!(splice::spliced(hash(splice::PRIMARY_GATHER)).is_some(), probes && primary);
        }
        TEST_PROBES.set(was.0);
        TEST_PRIMARY_GATHER.set(was.1);
        TEST_ALPHA_GATHER.set(was.2);
        assert_eq!(ALPHA_GATHER_PROGRAM.first_view, splice::PRIMARY_GATHER_PROGRAM.first_view + 3);
        assert!(std::ptr::eq(splice::view_program(11).unwrap(), &ALPHA_GATHER_PROGRAM));
        assert!(std::ptr::eq(splice::view_program(12).unwrap(), &ALPHA_GATHER_PROGRAM));
        // (its views end at 12: the next is another program's, or none)
        assert!(splice::view_program(13).is_none_or(|s| !std::ptr::eq(s, &ALPHA_GATHER_PROGRAM)));
        let key = splice::gathers_key("alpha").map(|k| String::from_utf8(k).unwrap());
        assert_eq!(key.as_deref(), Some("VICTORY_HOST_RT_GATHERS:alpha=36f04a4ed0ad1d9b"));
        let both = splice::gathers_key("alpha,primary").map(|k| String::from_utf8(k).unwrap());
        assert_eq!(both.as_deref(), Some("VICTORY_HOST_RT_GATHERS:primary=3592426e3e9142d8,alpha=36f04a4ed0ad1d9b"));
    }

    /// A1 and A2 are lowered as the irradiance cache gather's G2 and G58
    /// with the alpha gather's registers and mask 0x48; A4 is its own.
    #[test]
    fn its_regions_are_the_gathers_main_and_pair_and_the_ray_up() {
        let regions = splice::alpha_gather_regions();
        let kinds: Vec<Query> = regions.iter().map(|r| r.query).collect();
        assert_eq!(kinds, [Query::AlphaMain, Query::AlphaPair, Query::AlphaUp]);
        assert_eq!(Query::AlphaMain.as_gather(), Some(Query::GatherMain));
        assert_eq!(Query::AlphaPair.as_gather(), Some(Query::GatherPair));
        assert_eq!(Query::AlphaUp.as_gather(), None);
        let regs = splice::gather_registers(Query::AlphaPair).unwrap();
        assert!(std::ptr::eq(regs, splice::gather_registers(Query::AlphaMain).unwrap()));
        assert!(splice::gather_registers(Query::AlphaUp).is_none());
        assert_eq!(regs.mask, 0x48);
        assert_eq!(splice::gather_registers(Query::GatherMain).unwrap().mask, 0x58);
        assert_eq!(splice::gather_registers(Query::PrimaryMain).unwrap().mask, 0x58);
        let mut want: Vec<u8> = regs.point.to_vec();
        want.extend(regs.direction);
        want.push(regs.t_max);
        assert_eq!(regions[0].vectors, want);
        want.push(regs.reach);
        assert_eq!(regions[1].vectors, want);
        assert_eq!(regions[1].scalars, [regs.radius]);
        let mut up = regs.point.to_vec();
        up.push(regs.t_max);
        assert_eq!(regions[2].vectors, up);
        // Each region's outs are the kinds its stand-in gives.
        let has = |r: &splice::Region, o: splice::Out| r.outs.iter().any(|x| x.1 == o);
        assert!(has(&regions[0], splice::Out::Found) && !has(&regions[0], splice::Out::MissFlag));
        assert!(has(&regions[1], splice::Out::GatherId8Packed) && !has(&regions[1], splice::Out::GatherId8));
        assert_eq!(regions[2].outs, [(7, splice::Out::Id9)]);
    }

    /// Each region leaves for the code after it exactly what its stand-in
    /// writes, and the splice is made.
    #[test]
    fn every_value_an_alpha_region_leaves_is_accounted_for() {
        let Some(bytes) = container() else { return };
        let native = native(&bytes);
        let p = crate::spill::build(&native).unwrap();
        let st = crate::structure::structure(&p).unwrap();
        let mut wrong = Vec::new();
        for r in splice::alpha_gather_regions() {
            let at = splice::escaping_at(&p, &st, &r).unwrap();
            let shown: Vec<String> = at.iter().map(|(reg, o)| format!("{reg:?}@{o:#x}")).collect();
            eprintln!("{:?} [{:#x}, {:#x}) leaves {}", r.query, r.entry, r.exit, shown.join(" "));
            let mut left: Vec<Reg> = at.iter().map(|e| e.0).collect();
            left.sort();
            let mut want = splice::written(&r);
            want.extend(r.exec_copy.map(Reg::S));
            want.sort();
            if left != want {
                wrong.push(format!("{:?}: leaves {left:?}, its stand-in writes {want:?}", r.query));
            }
        }
        assert!(wrong.is_empty(), "{}", wrong.join("\n"));
        splice::build(&native, &p, &ALPHA_GATHER_PROGRAM).unwrap();
    }

    /// Inside each region only its kept material loads and its stand-in;
    /// no node test, no load through a structure's address and no LDS
    /// stack left anywhere in the program; and every instruction outside
    /// the regions is there as it was.
    #[test]
    fn no_node_test_or_structure_load_is_left() {
        let Some(bytes) = container() else { return };
        let native = native(&bytes);
        let p0 = crate::spill::build(&native).unwrap();
        let p = splice::build(&native, &p0, &ALPHA_GATHER_PROGRAM).unwrap();
        let regions = splice::alpha_gather_regions();
        let insts = || p.blocks.iter().flat_map(|b| &b.insts);
        for r in &regions {
            let mut inside: Vec<(usize, &str)> =
                insts().filter(|i| r.contains(i.machine.offset)).map(|i| (i.machine.offset, i.name())).collect();
            inside.sort();
            let names: Vec<&str> = inside.iter().map(|i| i.1).collect();
            let mut want: Vec<&str> = r.materials.iter().map(|_| "buffer_load_dword").collect();
            want.push(crate::gfx10::HOSTED);
            assert_eq!(names, want, "{:?}", r.query);
            let kept: Vec<usize> = inside.iter().filter(|i| i.1 == "buffer_load_dword").map(|i| i.0).collect();
            assert_eq!(kept, r.materials, "{:?}", r.query);
        }
        for i in insts() {
            let name = i.name();
            assert!(!name.starts_with("image_bvh"), "a node test at {:#x}", i.machine.offset);
            assert!(
                !(name.starts_with("global_") || name.starts_with("flat_") || name.starts_with("ds_")),
                "{name} at {:#x}",
                i.machine.offset
            );
        }
        let before = p0.blocks.iter().flat_map(|b| &b.insts).filter(|i| i.name().starts_with("image_bvh")).count();
        assert_eq!(before, 4);
        let outside = |p: &crate::ir::Program| {
            let mut v: Vec<(usize, Vec<u32>)> = p
                .blocks
                .iter()
                .flat_map(|b| &b.insts)
                .filter(|i| !regions.iter().any(|r| r.contains(i.machine.offset)))
                .map(|i| (i.machine.offset, i.machine.words.clone()))
                .collect();
            v.sort();
            v.dedup();
            v
        };
        assert_eq!(outside(&p), outside(&p0), "an instruction outside the regions changed");
    }

    /// L1, L2 and L3 are the irradiance cache gather's L2, L5 and L8 (and
    /// the sphere step its own), instruction for instruction as many of
    /// each (registers and branch targets aside, `shape`), the instance
    /// mask 0x48 for 0x58; the post-blocks are G2's and G58's up to their
    /// last lines; and L4 is what `emit::hosted`'s `alpha_up` reads.
    #[test]
    fn its_loops_are_the_irradiance_cache_gathers() {
        let Some(bytes) = container() else { return };
        let Some(ic_bytes) = container_of("VICTORY_IC_GATHER_CONTAINER") else { return };
        let own = crate::gfx10::decode(&native(&bytes).patched_code()).unwrap();
        let ic = crate::gfx10::decode(&native(&ic_bytes).patched_code()).unwrap();
        let shape = |i: &crate::gfx10::Instruction| {
            super::primary_gather::shape(i).replace("lit(0x48000000)", "lit(0x58000000)")
        };
        let shapes = |list: &[crate::gfx10::Instruction], from: usize, to: usize| {
            let mut m: BTreeMap<String, u32> = BTreeMap::new();
            for i in list.iter().filter(|i| (from..to).contains(&i.offset)) {
                *m.entry(shape(i)).or_default() += 1;
            }
            m
        };
        // (L1 / L2, L2 / L5, the step, L3 / L8, the post-blocks' heads)
        for ((a0, a1), (b0, b1)) in [
            ((0x1b30, 0x2510), (0x510, 0xef0)),
            ((0x4568, 0x5040), (0x1410, 0x1ee8)),
            ((0x5074, 0x50c4), (0x1f1c, 0x1f6c)),
            ((0x84e8, 0x8eb0), (0x2018, 0x29e0)),
            ((0x2510, 0x2754), (0xef0, 0x1134)),
            ((0x8eb0, 0x9114), (0x29e0, 0x2c44)),
        ] {
            let (sa, sb) = (shapes(&ic, a0, a1), shapes(&own, b0, b1));
            assert!(sa.values().sum::<u32>() > 15);
            assert_eq!(sa, sb, "[{b0:#x}, {b1:#x}) is not [{a0:#x}, {a1:#x})");
        }
        let masks = |list: &[crate::gfx10::Instruction], m: &str| list.iter().filter(|i| i.text(false).contains(m)).count();
        assert_eq!((masks(&own, "lit(0x48000000)"), masks(&own, "lit(0x58000000)")), (3, 1));
        let at = |o: usize| {
            let n = own.binary_search_by_key(&o, |i| i.offset).unwrap_or_else(|_| panic!("no instruction at {o:#x}"));
            own[n].text(false)
        };
        // A4: straight up (x, y 0 from v7, v8 at 0x39d4-0x39d8; z 1.0), mask
        // 0x58, the cull sign times 1, its one material load, the post.
        for (o, text) in [
            (0x39d4, "v_mov_b32 v7, 0"),
            (0x3a00, "v_mov_b32 v13, v8"),
            (0x3a1c, "v_mov_b32 v28, 1.0"),
            (0x3e04, "v_and_b32 v37, lit(0x58000000), v30"),
            (0x3f58, "v_mul_i32_i24 v36, 1, v36"),
            (0x40f0, "buffer_load_dword v46, v46, s[24:27], 0 idxen"),
            (0x434c, "v_cmp_le_f32 vcc_lo, v9, v4"),
            (0x4350, "v_cndmask_b32 v7, 31, v25, vcc_lo"),
        ] {
            assert!(at(o).starts_with(text), "{o:#x}: {}", at(o));
        }
        // ... and the loops of A1, A2 cull nothing, as the gather's.
        let culls = |list: &[crate::gfx10::Instruction]| {
            list.iter().filter(|i| i.text(false).starts_with("v_mul_i32_i24") && i.text(false).contains(", 0, v")).count()
        };
        assert_eq!((culls(&ic), culls(&own)), (8, 3));
    }

    /// The program changes only with the probes' switch and `alpha`; with
    /// both, two host top levels as root SRVs (views 11, 12) and their
    /// user-data words for t356 (table dword 8) and t355 (24) of slot 1,
    /// and title memory by address no longer read.
    #[test]
    fn the_alpha_switch_changes_the_alpha_gather() {
        let Some(bytes) = container() else { return };
        let unset = translated(&bytes, false, false, false).unwrap();
        for (probes, others, alpha) in [(true, false, false), (false, false, true), (true, true, false), (false, true, true)] {
            let other = translated(&bytes, probes, others, alpha).unwrap();
            assert_eq!(other.dxil, unset.dxil, "changed with probes {probes} others {others} alpha {alpha}");
        }
        let spliced = translated(&bytes, true, false, true).unwrap();
        assert_ne!(spliced.dxil, unset.dxil);
        assert_eq!(translated(&bytes, true, true, true).unwrap().dxil, spliced.dxil, "another gather's switch changed it");
        let first = ALPHA_GATHER_PROGRAM.first_view;
        for k in 0..splice::VIEWS {
            let own = (first..first + 2).contains(&k);
            assert_eq!(spliced.root_srvs.contains(&(SLOT_TLAS + k)), own, "{:?}", spliced.root_srvs);
            assert!(!unset.root_srvs.contains(&(SLOT_TLAS + k)));
        }
        let mut views: Vec<(u32, u8, u32)> = spliced
            .user_data
            .iter()
            .filter_map(|u| match u.root {
                RootType::Other(code) if (USER_HOST_TLAS..USER_HOST_TLAS + u32::from(splice::VIEWS)).contains(&code) => {
                    Some((code - USER_HOST_TLAS, u.slot, u.dword))
                }
                _ => None,
            })
            .collect();
        views.sort();
        assert_eq!(views, [(11, 1, 8), (12, 1, 24)]);
        assert!(
            unset.root_srvs.contains(&super::super::SLOT_MEMORY),
            "the unspliced alpha gather reads title memory by address"
        );
        assert!(
            !spliced.root_srvs.contains(&super::super::SLOT_MEMORY),
            "the spliced alpha gather still reads title memory by address"
        );
        assert_eq!(spliced.root_uavs.contains(&super::super::SLOT_HITS), splice::HITS_COUNTED);
        eprintln!(
            "unset {}: root srvs {:?}; spliced {}: root srvs {:?}, uavs {:?}",
            &blake3::hash(&unset.dxil).to_hex()[..32],
            unset.root_srvs,
            &blake3::hash(&spliced.dxil).to_hex()[..32],
            spliced.root_srvs,
            spliced.root_uavs
        );
        // The other gathers do not change with `alpha`.
        for name in ["VICTORY_IC_GATHER_CONTAINER", "VICTORY_PRIMARY_GATHER_CONTAINER"] {
            if let Some(other) = container_of(name) {
                let with = translated(&other, true, true, true).unwrap();
                let without = translated(&other, true, true, false).unwrap();
                assert_eq!(with.dxil, without.dxil, "`alpha` changed {name}'s program");
            }
        }
    }

    /// dxil-spirv takes the spliced alpha gather with `--validate`: four ray
    /// queries (L1-L4), each initialized, proceeded, with a commit and an
    /// abort. Skipped without `VICTORY_DXIL_SPIRV`.
    #[test]
    fn dxil_spirv_takes_the_spliced_alpha_gather() {
        let Some(bytes) = container() else { return };
        let Some(tool) = std::env::var_os("VICTORY_DXIL_SPIRV") else {
            eprintln!("VICTORY_DXIL_SPIRV names no dxil-spirv; skipped");
            return;
        };
        let dir = std::env::temp_dir().join(format!("victory-alpha-gather-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let mut atomics = Vec::new();
        for (name, on) in [("unset", false), ("spliced", true)] {
            let host = translated(&bytes, on, false, on).unwrap();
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
            let said = |b: &[u8]| String::from_utf8_lossy(b).into_owned();
            assert!(out.status.success(), "{name}: {}{}", said(&out.stdout), said(&out.stderr));
            let words: Vec<u32> =
                std::fs::read(&spv).unwrap().chunks_exact(4).map(|w| u32::from_le_bytes(w.try_into().unwrap())).collect();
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
                "{name}: {} words; initialize {}, proceed {}, confirm {}, terminate {}, from address {}, atomics {}",
                words.len(),
                count(4473),
                count(4477),
                count(4476),
                count(4474),
                count(4447),
                count(234)
            );
            let queries = if on { 4 } else { 0 };
            for code in [4473, 4477, 4476, 4474] {
                assert_eq!(count(code), queries, "{name}: SPIR-V opcode {code}");
            }
            if on {
                assert!(count(4447) >= 1, "no structure from an address");
            }
            atomics.push(count(234));
        }
        // OpAtomicIAdd: the title's own, and five per query in diagnostics
        // builds.
        assert_eq!(atomics[1], atomics[0] + if splice::HITS_COUNTED { 20 } else { 0 }, "OpAtomicIAdd");
        let _ = std::fs::remove_dir_all(&dir);
    }
}

/// The reflections' sun shadow trace (`splice::reflect_shadow_regions`,
/// `VICTORY_HOST_RT_REFLECT=shadows`) on the title's own container:
/// `VICTORY_REFLECT_SHADOWS_CONTAINER=<file>` (`0873f80dd84a3c5c.compute`,
/// or as `VICTORY_DUMP_MATCH` writes it); skipped without it.
mod reflect_shadow {
    use super::{SLOT_TLAS, USER_HOST_TLAS, lower, native, translate};
    use crate::gfx10::{Fields, Instruction, Operand};
    use crate::ir::Reg;
    use crate::native::RootType;
    use crate::splice::{
        self, REFLECT_SHADOWS_PROGRAM, TEST_IC_GATHER, TEST_IC_SHADOW, TEST_PROBES, TEST_REFLECT_SHADOWS,
    };
    use std::collections::HashMap;

    fn container() -> Option<Vec<u8>> {
        let Some(path) = std::env::var_os("VICTORY_REFLECT_SHADOWS_CONTAINER") else {
            eprintln!("VICTORY_REFLECT_SHADOWS_CONTAINER names no container; skipped");
            return None;
        };
        Some(std::fs::read(path).unwrap())
    }

    /// `bytes` translated for waves of 32 with the probes' switch, the
    /// irradiance cache's two and the reflections' as given.
    fn translated(bytes: &[u8], probes: bool, ic: bool, shadows: bool) -> Result<super::HostShader, crate::ShaderError> {
        let wave = lower::TEST_HOST_WAVE.replace(Some(32));
        let was = TEST_PROBES.replace(Some(probes));
        let was_ic = (TEST_IC_SHADOW.replace(Some(ic)), TEST_IC_GATHER.replace(Some(ic)));
        let was_shadows = TEST_REFLECT_SHADOWS.replace(Some(shadows));
        let r = translate(bytes);
        TEST_REFLECT_SHADOWS.set(was_shadows);
        TEST_IC_SHADOW.set(was_ic.0);
        TEST_IC_GATHER.set(was_ic.1);
        TEST_PROBES.set(was);
        lower::TEST_HOST_WAVE.set(wave);
        r
    }

    /// Each region leaves for the code after it exactly what its stand-in
    /// writes (v15 for RS1, v14 for RS2 and RS3) and its EXEC copy (s9,
    /// s5, s5), and the splice is made.
    #[test]
    fn every_value_a_region_leaves_is_accounted_for() {
        let Some(bytes) = container() else { return };
        let native = native(&bytes);
        let p = crate::spill::build(&native).unwrap();
        let st = crate::structure::structure(&p).unwrap();
        let mut wrong = Vec::new();
        for r in splice::reflect_shadow_regions() {
            let at = splice::escaping_at(&p, &st, &r).unwrap();
            let shown: Vec<String> = at.iter().map(|(reg, o)| format!("{reg:?}@{o:#x}")).collect();
            eprintln!("{:?} [{:#x}, {:#x}) leaves {}", r.query, r.entry, r.exit, shown.join(" "));
            let mut left: Vec<Reg> = at.iter().map(|e| e.0).collect();
            left.sort();
            let mut want = splice::written(&r);
            want.extend(r.exec_copy.map(Reg::S));
            want.sort();
            if left != want {
                wrong.push(format!("{:?}: leaves {left:?}, its stand-in writes {want:?}", r.query));
            }
        }
        assert!(wrong.is_empty(), "{}", wrong.join("\n"));
        splice::build(&native, &p, &REFLECT_SHADOWS_PROGRAM).unwrap();
    }

    /// Inside each region only its stand-in, its EXEC copy and, for RS3 (a
    /// region of two parts), the jumps from its entry and to its exit; no
    /// node test, no load through a structure's address and no LDS stack
    /// left anywhere in the program (all were the regions'); every
    /// instruction outside the regions is there as before, in order.
    #[test]
    fn no_node_test_or_structure_load_is_left_and_the_rest_is_unchanged() {
        let Some(bytes) = container() else { return };
        let native = native(&bytes);
        let p0 = crate::spill::build(&native).unwrap();
        let p = splice::build(&native, &p0, &REFLECT_SHADOWS_PROGRAM).unwrap();
        let regions = splice::reflect_shadow_regions();
        let insts = || p.blocks.iter().flat_map(|b| &b.insts);
        for r in &regions {
            let mut inside: Vec<(usize, &str)> =
                insts().filter(|i| r.contains(i.machine.offset)).map(|i| (i.machine.offset, i.name())).collect();
            inside.sort();
            let names: Vec<&str> = inside.iter().map(|i| i.1).collect();
            let mut want = Vec::new();
            if !r.holes.is_empty() {
                want.push("s_branch");
            }
            want.push(crate::gfx10::HOSTED);
            want.push("s_mov_b32");
            if !r.holes.is_empty() {
                want.push("s_branch");
            }
            assert_eq!(names, want, "{:?}", r.query);
            if !r.holes.is_empty() {
                assert_eq!(inside[0].0, r.entry, "{:?}: the entry's jump", r.query);
            }
            let stand_ins = insts().filter(|i| i.machine.hosted_region() == Some(r.query as u8)).count();
            assert_eq!(stand_ins, 1, "{:?}", r.query);
        }
        for i in insts() {
            let name = i.name();
            assert!(!name.starts_with("image_bvh"), "a node test at {:#x}", i.machine.offset);
            assert!(
                !(name.starts_with("global_") || name.starts_with("flat_") || name.starts_with("ds_")),
                "{name} at {:#x}",
                i.machine.offset
            );
        }
        let all0 = || p0.blocks.iter().flat_map(|b| &b.insts);
        assert_eq!(all0().filter(|i| i.name().starts_with("image_bvh")).count(), 3);
        // The words of every instruction outside the regions, by offset.
        let outside = |i: &&crate::ir::Inst| !regions.iter().any(|r| r.contains(i.machine.offset));
        let words = |list: Vec<&crate::ir::Inst>| -> Vec<(usize, Vec<u32>)> {
            let mut w: Vec<(usize, Vec<u32>)> = list.iter().map(|i| (i.machine.offset, i.machine.words.clone())).collect();
            w.sort();
            w.dedup();
            w
        };
        let (before, after) = (words(all0().filter(outside).collect()), words(insts().filter(outside).collect()));
        assert!(before.len() > 300, "{}", before.len());
        assert_eq!(before, after, "the code outside the regions changed");
    }

    /// The program changes only with the probes' switch and `shadows`
    /// both: with either alone, or with the irradiance cache's switches, it
    /// translates as without any; with both, two host top levels as root
    /// SRVs (views 13 and 14, and no other program's) and their user-data
    /// words for the title views t355 (table dword 8) and t354 (32) of
    /// slot 1, and title memory by address no longer read.
    #[test]
    fn the_reflections_switch_changes_the_sun_shadow_trace() {
        let Some(bytes) = container() else { return };
        let unset = translated(&bytes, false, false, false).unwrap();
        for (probes, ic, shadows) in [(true, false, false), (false, false, true), (true, true, false), (false, true, true)] {
            let other = translated(&bytes, probes, ic, shadows).unwrap();
            assert_eq!(other.dxil, unset.dxil, "changed with probes {probes} ic {ic} shadows {shadows}");
        }
        assert!(unset.root_srvs.contains(&super::super::SLOT_MEMORY), "the program walks title memory by address");
        let spliced = translated(&bytes, true, false, true).unwrap();
        assert_ne!(spliced.dxil, unset.dxil);
        assert_eq!(translated(&bytes, true, true, true).unwrap().dxil, spliced.dxil);
        let first = REFLECT_SHADOWS_PROGRAM.first_view;
        for k in 0..splice::VIEWS {
            let ours = (first..first + 2).contains(&k);
            assert_eq!(spliced.root_srvs.contains(&(SLOT_TLAS + k)), ours, "{:?}", spliced.root_srvs);
            assert!(!unset.root_srvs.contains(&(SLOT_TLAS + k)));
        }
        let mut views: Vec<(u32, u8, u32)> = spliced
            .user_data
            .iter()
            .filter_map(|u| match u.root {
                RootType::Other(code)
                    if (USER_HOST_TLAS..USER_HOST_TLAS + u32::from(splice::VIEWS)).contains(&code) =>
                {
                    Some((code - USER_HOST_TLAS, u.slot, u.dword))
                }
                _ => None,
            })
            .collect();
        views.sort();
        assert_eq!(views, [(13, 1, 8), (14, 1, 32)]);
        assert!(
            !spliced.root_srvs.contains(&super::super::SLOT_MEMORY),
            "the spliced program still reads title memory by address"
        );
        assert_eq!(spliced.root_uavs.contains(&super::super::SLOT_HITS), splice::HITS_COUNTED);
        // Our root SRVs end below the next slot of ours.
        assert!(SLOT_TLAS + splice::VIEWS <= super::super::shader::SLOT_VIEW_KINDS);
        eprintln!(
            "unset {}: root srvs {:?}; spliced {}: root srvs {:?}, uavs {:?}",
            &blake3::hash(&unset.dxil).to_hex()[..32],
            unset.root_srvs,
            &blake3::hash(&spliced.dxil).to_hex()[..32],
            spliced.root_srvs,
            spliced.root_uavs
        );
        if let Ok(dir) = std::env::var("VICTORY_PROBES_OUT") {
            std::fs::write(std::path::Path::new(&dir).join("reflect-shadows-spliced.dxil"), &spliced.dxil).unwrap();
        }
    }

    /// dxil-spirv takes the spliced program with `--validate`: three ray
    /// queries (RS1, RS2, RS3), each initialized, proceeded, with a commit
    /// and an abort. Skipped without `VICTORY_DXIL_SPIRV`.
    #[test]
    fn dxil_spirv_takes_the_spliced_sun_shadow_trace() {
        let Some(bytes) = container() else { return };
        let Some(tool) = std::env::var_os("VICTORY_DXIL_SPIRV") else {
            eprintln!("VICTORY_DXIL_SPIRV names no dxil-spirv; skipped");
            return;
        };
        let dir = std::env::temp_dir().join(format!("victory-reflect-shadows-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let host = translated(&bytes, true, false, true).unwrap();
        let mut roots = Vec::new();
        for (kind, slots) in [("cbv", &host.root_cbvs), ("srv", &host.root_srvs), ("uav", &host.root_uavs)] {
            for &slot in slots {
                roots.extend(["--root-descriptor".to_owned(), kind.into(), "1".into(), slot.to_string()]);
            }
        }
        let dwords = host.user_data_dwords().max(4).to_string();
        let (input, spv) = (dir.join("shadows.dxil"), dir.join("shadows.spv"));
        std::fs::write(&input, &host.dxil).unwrap();
        let out = std::process::Command::new(&tool)
            .arg(&input)
            .args(["--validate", "--bindless", "--root-constant", "0", "0", "0", &dwords])
            .args(&roots)
            .arg("--output")
            .arg(&spv)
            .output()
            .unwrap();
        let said = |b: &[u8]| String::from_utf8_lossy(b).into_owned();
        assert!(out.status.success(), "{}{}", said(&out.stdout), said(&out.stderr));
        let words: Vec<u32> =
            std::fs::read(&spv).unwrap().chunks_exact(4).map(|w| u32::from_le_bytes(w.try_into().unwrap())).collect();
        assert_eq!(words[0], 0x0723_0203, "not SPIR-V");
        let mut codes = Vec::new();
        let mut at = 5;
        while at < words.len() {
            let len = (words[at] >> 16) as usize;
            assert!(len > 0 && at + len <= words.len(), "bad instruction at word {at}");
            codes.push(words[at] & 0xffff);
            at += len;
        }
        let count = |code: u32| codes.iter().filter(|&&c| c == code).count();
        // OpRayQueryInitializeKHR, Proceed, ConfirmIntersection, Terminate
        for code in [4473, 4477, 4476, 4474] {
            assert_eq!(count(code), 3, "SPIR-V opcode {code}");
        }
        assert!(count(4447) >= 1, "no structure from an address");
        // OpAtomicIAdd: five per query in diagnostics builds, none else.
        assert_eq!(count(234), if splice::HITS_COUNTED { 15 } else { 0 }, "OpAtomicIAdd");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// One lane of the title's straight-line code `code`: its VGPRs, and
    /// the scalars its compares write (VCC, EXEC).
    fn run(code: &[Instruction], v: &mut HashMap<u8, u32>) -> HashMap<u8, u32> {
        let mut s: HashMap<u8, u32> = HashMap::new();
        for inst in code {
            let name = inst.name().unwrap();
            let Fields::Valu(f) = inst.fields(false) else {
                assert_eq!(name, "s_mov_b32", "{name}");
                continue;
            };
            assert!(f.dpp.is_none() && f.sdwa.is_none() && f.abs == 0 && f.neg == 0, "{name}");
            let src: Vec<u32> = f
                .src
                .iter()
                .map(|o| match *o {
                    Operand::Vector { reg, .. } => v.get(&reg).copied().unwrap_or(0),
                    Operand::Scalar { code, .. } => s.get(&code).copied().unwrap_or(0),
                    Operand::Literal(x) => x,
                    Operand::Const(c @ 128..=192) => u32::from(c - 128),
                    ref other => panic!("{name}: operand {other:?}"),
                })
                .collect();
            let r = match name {
                "v_and_b32" => src[0] & src[1],
                "v_cmp_gt_u32" => u32::from(src[0] > src[1]),
                "v_cmp_ne_u32" | "v_cmpx_ne_u32" => u32::from(src[0] != src[1]),
                "v_cndmask_b32" => {
                    if src[2] & 1 != 0 { src[1] } else { src[0] }
                }
                other => panic!("{other} in the code after a region"),
            };
            match f.dst {
                Some(Operand::Vector { reg, .. }) => {
                    v.insert(reg, r);
                }
                Some(Operand::Scalar { code, .. }) => {
                    s.insert(code, r);
                }
                ref d => panic!("{name}: destination {d:?}"),
            }
        }
        s
    }

    /// What the title's code after each region does with the hit register:
    /// it stores the ray's record with bit 15 (0x1dc4, 0x1e24) for the
    /// lanes its `v_cmpx_ne_u32` keeps, and keeps a lane exactly where the
    /// register is not 0, whatever else it holds (the title's triangle
    /// node pointer with bit 2 either way; the stand-in's 1). So the
    /// stand-in's 1 and 0 store what the title's hit and miss store.
    #[test]
    fn a_hit_marks_the_ray_and_a_miss_does_not() {
        let Some(bytes) = container() else { return };
        let native = native(&bytes);
        let list = crate::gfx10::decode(&native.patched_code()).unwrap();
        // (the code after RS2, RS3 and RS1: its first instruction, its
        // compare, the hit register)
        let after = [
            (0x1634, 0x164c, splice::REFLECT_SHADOW_HIT),
            (0x1d74, 0x1d90, splice::REFLECT_SHADOW_HIT),
            (0x1dd8, 0x1df0, splice::REFLECT_SHADOW_FIELD_HIT),
        ];
        for (from, last, reg) in after {
            let (a, b) = (list.partition_point(|i| i.offset < from), list.partition_point(|i| i.offset <= last));
            assert_eq!(list[b - 1].name(), Some("v_cmpx_ne_u32"), "{last:#x}");
            for (hit, kept) in [(0u32, false), (1, true), (0x0012_3458, true), (0x0012_345c, true), (4, true)] {
                let mut v = HashMap::from([(reg, hit)]);
                let s = run(&list[a..b], &mut v);
                let exec = s[&crate::ir::EXEC];
                assert_eq!(exec != 0, kept, "v{reg} = {hit:#x} after {from:#x}");
            }
        }
        // The stores those lanes reach set bit 15 of the record.
        for store in [0x1dc4usize, 0x1e24] {
            let n = list.partition_point(|i| i.offset < store);
            assert_eq!(list[n].name(), Some("buffer_store_format_xyzw"));
            let marks = list[..n].iter().rev().take(8).any(|i| {
                i.name() == Some("v_or3_b32") && i.words.iter().any(|&w| w == 0x0000_8000)
            });
            assert!(marks, "no bit 15 before the store at {store:#x}");
        }
    }
}

/// The lamp shadow tracer's and the laser's splices (`splice::lamps`,
/// `VICTORY_HOST_RT_LAMPS`) on the title's own containers.
#[path = "splice_lamps_tests.rs"]
mod lamps;

/// The reflections' ray tracers, left as they are (`splice::REFLECT_RAYS`,
/// `splice::REFLECT_RAYS_TWIN`), on the title's own containers.
#[path = "splice_reflect_tests.rs"]
mod reflect_rays;
/// The particle collision tracer (`splice::particles`): not spliced, and
/// why, on the title's own container.
#[path = "splice_particles_tests.rs"]
mod particles;
