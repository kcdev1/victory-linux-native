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
