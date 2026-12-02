//! The distant sun shadow trace's splice (`crate::splice::sun`,
//! `hosted_sun.rs`, `VICTORY_HOST_RT_SUN=trace`) on the title's own
//! container: `VICTORY_SUN_TRACE_CONTAINER=<file>` (as `VICTORY_DUMP_MATCH`
//! or `VICTORY_SHADER_SAVE` writes it, `a1b20bc47e3c9597`); skipped
//! without it.

use super::{HostShader, SLOT_TLAS, USER_HOST_TLAS, lower, translate};
use crate::ir::Reg;
use crate::native::RootType;
use crate::splice::sun::{self, TEST_TRACE, TRACE_PROGRAM};
use crate::splice::{self, TEST_PROBES};

fn container() -> Option<Vec<u8>> {
    let Some(path) = std::env::var_os("VICTORY_SUN_TRACE_CONTAINER") else {
        eprintln!("VICTORY_SUN_TRACE_CONTAINER names no container; skipped");
        return None;
    };
    Some(std::fs::read(path).unwrap())
}

/// `bytes` translated for waves of 32 with the probes switch and the sun
/// switch as given.
fn translated(bytes: &[u8], probes: bool, trace: bool) -> Result<HostShader, crate::ShaderError> {
    let wave = lower::TEST_HOST_WAVE.replace(Some(32));
    let was = TEST_PROBES.replace(Some(probes));
    let was_trace = TEST_TRACE.replace(Some(trace));
    let r = translate(bytes);
    TEST_TRACE.set(was_trace);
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

/// Each region's bytes are the code decoded, and it leaves for the code
/// after it only what its stand-in writes and its EXEC copy; the splice
/// is made.
#[test]
fn every_value_a_sun_region_leaves_is_accounted_for() {
    let Some(bytes) = container() else { return };
    let native = native(&bytes);
    let p = crate::spill::build(&native).unwrap();
    let st = crate::structure::structure(&p).unwrap();
    let code = native.patched_code();
    let mut seen = Vec::new();
    for r in sun::trace_regions() {
        let w = sun::walk(r.query).unwrap();
        let hash = sun::code_hash(&code, r.entry, r.exit).unwrap();
        let at = splice::escaping_at(&p, &st, &r).unwrap();
        let shown: Vec<String> = at.iter().map(|(reg, o)| format!("{reg:?}@{o:#x}")).collect();
        eprintln!("{:?} [{:#x}, {:#x}) code {hash} leaves {}", r.query, r.entry, r.exit, shown.join(" "));
        let mut left: Vec<Reg> = at.iter().map(|e| e.0).collect();
        left.sort();
        let mut want = splice::written(&r);
        // (EXEC as it was entered where no copy restores it: checked by
        // the splice)
        want.push(Reg::S(r.exec_copy.unwrap_or(crate::ir::EXEC)));
        want.sort();
        seen.push((r.query, hash, w.code, left, want));
    }
    for (query, hash, code, left, want) in seen {
        assert_eq!(hash, code, "{query:?}");
        assert_eq!(left, want, "{query:?}");
    }
    splice::build(&native, &p, &TRACE_PROGRAM).unwrap();
}

/// Inside each region only what its walk keeps, its stand-in and its EXEC
/// copy; no node test, no load through a structure's address, no LDS stack
/// and no first-lane read left in any.
#[test]
fn no_node_test_or_structure_load_is_left() {
    let Some(bytes) = container() else { return };
    let native = native(&bytes);
    let p0 = crate::spill::build(&native).unwrap();
    let p = splice::build(&native, &p0, &TRACE_PROGRAM).unwrap();
    let regions = sun::trace_regions();
    let insts = || p.blocks.iter().flat_map(|b| &b.insts);
    for r in &regions {
        let w = sun::walk(r.query).unwrap();
        let inside: Vec<&crate::ir::Inst> = insts().filter(|i| r.contains(i.machine.offset)).collect();
        assert_eq!(inside.iter().filter(|i| i.machine.hosted_region() == Some(r.query as u8)).count(), 1);
        // Every kept instruction is in the stand-in's block, before it
        // (the stand-in runs them; anywhere else they would run as code).
        let block = p.blocks.iter().find(|b| b.insts.iter().any(|i| i.machine.hosted_region() == Some(r.query as u8)));
        let block = block.unwrap();
        let at = block.insts.iter().position(|i| i.machine.hosted_region() == Some(r.query as u8)).unwrap();
        for i in inside.iter().filter(|i| i.machine.hosted_region().is_none() && i.machine.offset != r.exit - 4) {
            let k = block.insts.iter().position(|n| n.machine.offset == i.machine.offset);
            assert!(k.is_some_and(|k| k < at), "{:#x} is not before its stand-in", i.machine.offset);
        }
        let mut kept = 0;
        for i in &inside {
            let (name, o) = (i.name(), i.machine.offset);
            if i.machine.hosted_region().is_some() || o == r.exit - 4 {
                continue;
            }
            assert!(w.runs(o), "{name} at {o:#x} is not kept");
            kept += 1;
            let gone = ["image_bvh", "global_", "flat_", "ds_", "v_readfirstlane", "s_cbranch", "v_cmpx"];
            assert!(!gone.iter().any(|g| name.starts_with(g)), "{name} at {o:#x}");
        }
        // The two flag loads, the alpha test with its sample, and A's and
        // C's surface test.
        let names: Vec<&str> = inside.iter().map(|i| i.name()).collect();
        assert_eq!(names.iter().filter(|n| **n == "image_sample_lz").count(), 1, "{:?}", r.query);
        assert_eq!(names.iter().filter(|n| **n == "s_load_dwordx8").count(), 1, "{:?}", r.query);
        let loads = names.iter().filter(|n| **n == "buffer_load_dword").count();
        assert_eq!(loads, if w.post.is_some() { 5 } else { 3 }, "{:?}", r.query);
        eprintln!("{:?}: {kept} instructions kept", r.query);
    }
    for i in insts() {
        assert!(!i.name().starts_with("image_bvh"), "a node test at {:#x}", i.machine.offset);
    }
    let before = p0.blocks.iter().flat_map(|b| &b.insts).filter(|i| i.name().starts_with("image_bvh")).count();
    assert_eq!(before, 8);
}

/// Without the sun switch the program translates as with the probe
/// tracer's alone and as with neither; with it the walks are ray queries:
/// two host top levels as root SRVs and their user-data words for the
/// title views t356 (dword 8) and t355 (dword 24) of table slot 1.
#[test]
fn the_sun_switch_changes_the_sun_trace() {
    let Some(bytes) = container() else { return };
    let unset = translated(&bytes, false, false).unwrap();
    let probes = translated(&bytes, true, false).unwrap();
    let alone = translated(&bytes, false, true).unwrap();
    assert_eq!(unset.dxil, probes.dxil);
    assert_eq!(unset.dxil, alone.dxil);
    let spliced = translated(&bytes, true, true).unwrap();
    assert_ne!(spliced.dxil, unset.dxil);
    let first = TRACE_PROGRAM.first_view;
    for k in first..first + 2 {
        assert!(spliced.root_srvs.contains(&(SLOT_TLAS + k)), "{:?}", spliced.root_srvs);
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
    assert_eq!(views, [(u32::from(first), 1, 8), (u32::from(first) + 1, 1, 24)]);
    eprintln!(
        "unset {}: root srvs {:?}\nspliced {}: root srvs {:?}, uavs {:?}, samplers {:?}",
        &blake3::hash(&unset.dxil).to_hex()[..32],
        unset.root_srvs,
        &blake3::hash(&spliced.dxil).to_hex()[..32],
        spliced.root_srvs,
        spliced.root_uavs,
        spliced.samplers,
    );
    // The alpha test's sampler is still the title's immediate one.
    assert!(spliced.samplers.contains(&[0x92, 0x00c0_0000, 0x1850_0000, 0]), "{:?}", spliced.samplers);
}

/// dxil-spirv (`VICTORY_DXIL_SPIRV=<tool>`) takes the spliced program: four
/// ray queries, each with its candidates confirmed in a loop, and the
/// alpha test's texture picked from the heap per lane.
#[test]
fn dxil_spirv_takes_the_spliced_sun_trace() {
    let Some(bytes) = container() else { return };
    let Some(tool) = std::env::var_os("VICTORY_DXIL_SPIRV") else {
        eprintln!("VICTORY_DXIL_SPIRV names no dxil-spirv; skipped");
        return;
    };
    let dir = std::env::temp_dir().join(format!("victory-sun-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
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
        // OpRayQueryInitializeKHR, ProceedKHR, ConfirmIntersectionKHR,
        // TerminateKHR: one each per walk.
        let queries = if on { 4 } else { 0 };
        for code in [4473, 4477, 4476, 4474] {
            assert_eq!(count(code), queries, "{name}: SPIR-V opcode {code}");
        }
        // OpImageSampleExplicitLod: the alpha test's, one per walk, with
        // and without the splice.
        assert_eq!(count(88), 4, "{name}: OpImageSampleExplicitLod");
    }
    let _ = std::fs::remove_dir_all(&dir);
}
