//! The sun family's other walks spliced (`crate::splice::walks`,
//! `hosted_sun.rs`, `VICTORY_HOST_RT_WALKS`) on the title's own containers:
//! `VICTORY_SUN_WALKS_CONTAINERS=<folder>` holding them (as
//! `VICTORY_DUMP_MATCH` or `VICTORY_SHADER_SAVE` writes them, each file's
//! name ending in `.<hash>.cdxil`); skipped without it, and a program whose
//! container is not there is skipped.

use super::{HostShader, SLOT_TLAS, USER_HOST_TLAS, lower, translate};
use crate::ir::Reg;
use crate::native::RootType;
use crate::splice::walks::{self, TEST_WALKS};
use crate::splice::{self, Spliced, TEST_PROBES, sun};

/// The family's programs, each with its switch entry and how many node
/// tests it has.
fn programs() -> [(&'static Spliced, &'static str, usize); 3] {
    [
        (&walks::UPSAMPLE_PROGRAM, "upsample", 4),
        (&walks::LEAK_PROGRAM, "leak", 10),
        (&walks::LEAK_UPSAMPLE_PROGRAM, "leakup", 6),
    ]
}

fn container(hash: &str) -> Option<Vec<u8>> {
    let Some(dir) = std::env::var_os("VICTORY_SUN_WALKS_CONTAINERS") else {
        eprintln!("VICTORY_SUN_WALKS_CONTAINERS names no folder; skipped");
        return None;
    };
    let end = format!(".{hash}.cdxil");
    let found = std::fs::read_dir(dir)
        .unwrap()
        .filter_map(|e| e.ok())
        .find(|e| e.file_name().to_string_lossy().ends_with(&end));
    let Some(found) = found else {
        eprintln!("no container of {hash}; skipped");
        return None;
    };
    Some(std::fs::read(found.path()).unwrap())
}

/// `bytes` translated for waves of 32 with the probes switch and the
/// family's switch (`entries`) as given.
fn translated(bytes: &[u8], probes: bool, entries: Option<&'static str>) -> Result<HostShader, crate::ShaderError> {
    let wave = lower::TEST_HOST_WAVE.replace(Some(32));
    let was = TEST_PROBES.replace(Some(probes));
    let was_walks = TEST_WALKS.replace(Some(entries.unwrap_or("")));
    let r = translate(bytes);
    TEST_WALKS.set(was_walks);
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
fn every_value_a_walk_region_leaves_is_accounted_for() {
    for (s, _, _) in programs() {
        let Some(bytes) = container(s.hash) else { continue };
        let native = native(&bytes);
        let p = crate::spill::build(&native).unwrap();
        let st = crate::structure::structure(&p).unwrap();
        let code = native.patched_code();
        let mut seen = Vec::new();
        for r in walks::regions(s) {
            let code_of = sun::walk(r.query).map(|w| w.code).or(walks::far(r.query).map(|f| f.code)).unwrap();
            let hash = sun::code_hash(&code, r.entry, r.exit).unwrap();
            let at = splice::escaping_at(&p, &st, &r).unwrap();
            let shown: Vec<String> = at.iter().map(|(reg, o)| format!("{reg:?}@{o:#x}")).collect();
            eprintln!("{} {:?} [{:#x}, {:#x}) code {hash} leaves {}", s.hash, r.query, r.entry, r.exit, shown.join(" "));
            let mut left: Vec<Reg> = at.iter().map(|e| e.0).collect();
            left.sort();
            let mut want = splice::written(&r);
            want.push(Reg::S(r.exec_copy.unwrap_or(crate::ir::EXEC)));
            want.sort();
            seen.push((r.query, hash, code_of, left, want));
        }
        for (query, hash, code, left, want) in seen {
            assert_eq!(hash, code, "{query:?}");
            assert_eq!(left, want, "{query:?}");
        }
        splice::build(&native, &p, s).unwrap();
    }
}

/// Inside each region only what its walk keeps, its stand-in and its EXEC
/// copy; no node test, no load through a structure's address, no LDS stack
/// and no first-lane read left in any; and every instruction outside the
/// regions is still there, as it was.
#[test]
fn no_node_test_or_structure_load_is_left() {
    for (s, _, tests) in programs() {
        let Some(bytes) = container(s.hash) else { continue };
        let native = native(&bytes);
        let p0 = crate::spill::build(&native).unwrap();
        let p = splice::build(&native, &p0, s).unwrap();
        let regions = walks::regions(s);
        let insts = || p.blocks.iter().flat_map(|b| &b.insts);
        for r in &regions {
            let id = Some(r.query as u8);
            let Some(w) = sun::walk(r.query) else {
                // A far walk keeps nothing: only its stand-in is left.
                let inside: Vec<&crate::ir::Inst> = insts().filter(|i| r.contains(i.machine.offset)).collect();
                assert_eq!(inside.len(), 1, "{:?}", r.query);
                assert_eq!(inside[0].machine.hosted_region(), id);
                continue;
            };
            let inside: Vec<&crate::ir::Inst> = insts().filter(|i| r.contains(i.machine.offset)).collect();
            assert_eq!(inside.iter().filter(|i| i.machine.hosted_region() == id).count(), 1);
            let block = p.blocks.iter().find(|b| b.insts.iter().any(|i| i.machine.hosted_region() == id)).unwrap();
            let at = block.insts.iter().position(|i| i.machine.hosted_region() == id).unwrap();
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
            // The two flag loads, the alpha test with its sample, and the
            // surface test after a near walk.
            let names: Vec<&str> = inside.iter().map(|i| i.name()).collect();
            assert_eq!(names.iter().filter(|n| **n == "image_sample_lz").count(), 1, "{:?}", r.query);
            assert_eq!(names.iter().filter(|n| **n == "s_load_dwordx8").count(), 1, "{:?}", r.query);
            let loads = names.iter().filter(|n| **n == "buffer_load_dword").count();
            assert_eq!(loads, if w.post.is_some() { 5 } else { 3 }, "{:?}", r.query);
            eprintln!("{} {:?}: {kept} instructions kept", s.hash, r.query);
        }
        for i in insts() {
            assert!(!i.name().starts_with("image_bvh"), "a node test at {:#x}", i.machine.offset);
        }
        let before = p0.blocks.iter().flat_map(|b| &b.insts).filter(|i| i.name().starts_with("image_bvh")).count();
        assert_eq!(before, tests);
        // Outside the regions: the same instructions, in the same order.
        let outside = |q: &crate::ir::Program| -> Vec<(usize, String)> {
            let mut v: Vec<(usize, String)> = q
                .blocks
                .iter()
                .flat_map(|b| &b.insts)
                .filter(|i| i.machine.hosted_region().is_none() && !regions.iter().any(|r| r.contains(i.machine.offset)))
                .map(|i| (i.machine.offset, format!("{:?}", i.machine.words)))
                .collect();
            v.sort();
            v.dedup();
            v
        };
        assert_eq!(outside(&p), outside(&p0), "{}", s.hash);
    }
}

/// Without the family's switch each program translates as with the probe
/// tracer's alone and as with neither, and the sun trace's switch changes
/// none of them; with its entry the walks are ray queries: its host top
/// levels as root SRVs and their user-data words for the title views of
/// table slot 1.
#[test]
fn each_entry_changes_its_program() {
    for (s, entry, _) in programs() {
        let Some(bytes) = container(s.hash) else { continue };
        let unset = translated(&bytes, false, None).unwrap();
        let probes = translated(&bytes, true, None).unwrap();
        let alone = translated(&bytes, false, Some(entry)).unwrap();
        let was = sun::TEST_TRACE.replace(Some(true));
        let sun_on = translated(&bytes, true, None).unwrap();
        sun::TEST_TRACE.set(was);
        assert_eq!(unset.dxil, probes.dxil);
        assert_eq!(unset.dxil, alone.dxil);
        assert_eq!(unset.dxil, sun_on.dxil);
        let spliced = translated(&bytes, true, Some(entry)).unwrap();
        assert_ne!(spliced.dxil, unset.dxil);
        let first = s.first_view;
        let n = s.tlas.len() as u8;
        for k in first..first + n {
            assert!(spliced.root_srvs.contains(&(SLOT_TLAS + k)), "{:?}", spliced.root_srvs);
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
        let want: Vec<(u32, u8, u32)> =
            s.tlas.iter().enumerate().map(|(k, &(_, dword))| (u32::from(first) + k as u32, 1, dword)).collect();
        assert_eq!(views, want);
        eprintln!(
            "{}: unset {} spliced {}: root srvs {:?}, samplers {:?}",
            s.hash,
            &blake3::hash(&unset.dxil).to_hex()[..32],
            &blake3::hash(&spliced.dxil).to_hex()[..32],
            spliced.root_srvs,
            spliced.samplers,
        );
        // The alpha test's sampler is still the title's immediate one.
        assert!(spliced.samplers.contains(&[0x92, 0x00c0_0000, 0x1850_0000, 0]), "{:?}", spliced.samplers);
    }
}

/// dxil-spirv (`VICTORY_DXIL_SPIRV=<tool>`) takes each spliced program: a
/// ray query a walk, each with its candidates confirmed in a loop, and the
/// alpha tests' samples all still there.
#[test]
fn dxil_spirv_takes_the_spliced_walks() {
    let Some(tool) = std::env::var_os("VICTORY_DXIL_SPIRV") else {
        eprintln!("VICTORY_DXIL_SPIRV names no dxil-spirv; skipped");
        return;
    };
    for (s, entry, _) in programs() {
        let Some(bytes) = container(s.hash) else { continue };
        let dir = std::env::temp_dir().join(format!("victory-walks-{}-{}", s.hash, std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let queries = walks::regions(s).len();
        let candidates = walks::regions(s).iter().filter(|r| sun::walk(r.query).is_some()).count();
        let mut samples = None;
        for (name, on) in [("unset", false), ("spliced", true)] {
            let host = translated(&bytes, on, on.then_some(entry)).unwrap();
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
                "{} {name}: {}{}",
                s.hash,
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
                "{} {name}: {} words; initialize {}, proceed {}, confirm {}, terminate {}, sample explicit lod {}",
                s.hash,
                words.len(),
                count(4473),
                count(4477),
                count(4476),
                count(4474),
                count(88)
            );
            // OpRayQueryInitializeKHR, ProceedKHR: one each per walk;
            // ConfirmIntersectionKHR, TerminateKHR: one each per walk with
            // candidate code (a far walk has none).
            let (asked, confirmed) = if on { (queries, candidates) } else { (0, 0) };
            for (code, n) in [(4473, asked), (4477, asked), (4476, confirmed), (4474, confirmed)] {
                assert_eq!(count(code), n, "{} {name}: SPIR-V opcode {code}", s.hash);
            }
            // OpImageSampleExplicitLod: as many with the splice as without.
            match samples {
                None => samples = Some(count(88)),
                Some(n) => assert_eq!(count(88), n, "{} {name}: OpImageSampleExplicitLod", s.hash),
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}
