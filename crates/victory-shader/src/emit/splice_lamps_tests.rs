//! The lamp shadow tracer's and the laser's splices (`crate::splice::lamps`,
//! `hosted_lamps.rs`; `VICTORY_HOST_RT_LAMPS`) on the title's own
//! containers: `VICTORY_LAMP_SHADOWS_CONTAINER=<file>`
//! (`559d9f0184e15fe3`, as `VICTORY_SHADER_SAVE` or `VICTORY_DUMP_MATCH`
//! writes it) and `VICTORY_LASER_CONTAINER=<file>` (`32ed072b9f845048`);
//! each program's tests are skipped without its container. Where the lamp
//! shadow tracer's group count comes from is read in two more,
//! `VICTORY_SHADOW_ARGS_CONTAINER` (`495c6013589afd60`) and
//! `VICTORY_SHADOW_CLASSIFY_CONTAINER` (`5cf00dc39042edaf`).
//! `VICTORY_DXIL_SPIRV=<dxil-spirv>` for the validation, as the others'.

use super::{SLOT_TLAS, USER_HOST_TLAS, lower, native, translate};
use crate::gfx10::{self, Fields, Instruction, Operand};
use crate::ir::Reg;
use crate::native::RootType;
use crate::splice::lamps::{self, LAMP_SHADOWS_PROGRAM, LASER_PROGRAM, TEST_LASER, TEST_SHADOWS};
use crate::splice::{self, Region, Spliced, TEST_PROBES};
use std::collections::HashMap;

/// One program of the family, for the tests both run.
struct Case {
    program: &'static Spliced,
    container: &'static str,
    /// The title view its top level is: the dword in table slot 1.
    dword: u32,
    /// The registers its region leaves: the hit, the distance, the visits.
    leaves: [u8; 3],
    /// Node tests and LDS instructions before the splice, and the LDS
    /// instructions the splice leaves (outside the walk).
    node_tests: usize,
    lds: (usize, usize),
    /// An offset inside the walk where EXEC is still narrowed (the bottom
    /// level's loop, before the restore after it).
    short_exit: usize,
}

const SHADOWS: Case = Case {
    program: &LAMP_SHADOWS_PROGRAM,
    container: "VICTORY_LAMP_SHADOWS_CONTAINER",
    dword: 24,
    leaves: [lamps::SHADOW_TMAX, lamps::SHADOW_HIT, lamps::SHADOW_VISITS],
    node_tests: 2,
    lds: (20, 12),
    // (0x1fe0 restores EXEC from s3)
    short_exit: 0x1fe0,
};

const LASER: Case = Case {
    program: &LASER_PROGRAM,
    container: "VICTORY_LASER_CONTAINER",
    dword: 8,
    leaves: [lamps::LASER_TMAX, lamps::LASER_HIT, lamps::LASER_VISITS],
    node_tests: 2,
    lds: (8, 0),
    // (0xc30 restores EXEC from s1)
    short_exit: 0xc30,
};

impl Case {
    fn bytes(&self) -> Option<Vec<u8>> {
        let Some(path) = std::env::var_os(self.container) else {
            eprintln!("{} names no container; skipped", self.container);
            return None;
        };
        Some(std::fs::read(path).unwrap())
    }

    fn region(&self) -> Region {
        let mut regions = if std::ptr::eq(self.program, &LASER_PROGRAM) {
            lamps::laser_regions()
        } else {
            lamps::shadow_regions()
        };
        assert_eq!(regions.len(), 1);
        regions.remove(0)
    }

    /// Whether the family's switch names this program, with `on`.
    fn switched(&self, on: bool) -> (bool, bool) {
        if std::ptr::eq(self.program, &LASER_PROGRAM) { (false, on) } else { (on, false) }
    }
}

/// `bytes` translated for waves of 32 with the probe tracer's switch and
/// the family's two entries as given.
fn translated(bytes: &[u8], probes: bool, (shadows, laser): (bool, bool)) -> Result<super::HostShader, crate::ShaderError> {
    let wave = lower::TEST_HOST_WAVE.replace(Some(32));
    let was = TEST_PROBES.replace(Some(probes));
    let was_shadows = TEST_SHADOWS.replace(Some(shadows));
    let was_laser = TEST_LASER.replace(Some(laser));
    let r = translate(bytes);
    TEST_LASER.set(was_laser);
    TEST_SHADOWS.set(was_shadows);
    TEST_PROBES.set(was);
    lower::TEST_HOST_WAVE.set(wave);
    r
}

/// The region leaves for the code after it only what its stand-in writes
/// (the hit, the distance, the node visits), and the splice is made.
fn leaves_what_its_stand_in_writes(case: &Case) {
    let Some(bytes) = case.bytes() else { return };
    let native = native(&bytes);
    let p = crate::spill::build(&native).unwrap();
    let st = crate::structure::structure(&p).unwrap();
    let r = case.region();
    let at = splice::escaping_at(&p, &st, &r).unwrap();
    let shown: Vec<String> = at.iter().map(|(reg, o)| format!("{reg:?}@{o:#x}")).collect();
    eprintln!("{:?} [{:#x}, {:#x}) leaves {}", r.query, r.entry, r.exit, shown.join(" "));
    let mut left: Vec<Reg> = at.iter().map(|e| e.0).collect();
    left.sort();
    let mut want: Vec<Reg> = case.leaves.iter().map(|&v| Reg::V(v)).collect();
    want.sort();
    let mut written = splice::written(&r);
    written.sort();
    assert_eq!(written, want);
    // ... and EXEC, which the walk narrows and restores itself before
    // every way out: the entry's, by its values (`lamps::exec_kept`).
    want.push(Reg::S(crate::ir::EXEC));
    want.sort();
    assert_eq!(left, want, "{:?}", r.query);
    assert!(lamps::exec_kept(&p, &r), "{:?} does not leave EXEC as it found it", r.query);
    // A region cut short of the walk's last restore does not.
    let short = Region { exit: case.short_exit, ..r.clone() };
    assert!(!lamps::exec_kept(&p, &short), "{:?} cut at {:#x}", r.query, case.short_exit);
    splice::build(&native, &p, case.program).unwrap();
}

#[test]
fn the_lamp_shadow_region_leaves_what_its_stand_in_writes() {
    leaves_what_its_stand_in_writes(&SHADOWS);
}

#[test]
fn the_laser_region_leaves_what_its_stand_in_writes() {
    leaves_what_its_stand_in_writes(&LASER);
}

/// Inside the region only what it keeps of the ray's set-up and its
/// stand-in; no node test and no load through a structure's address
/// anywhere, no LDS stack in the region; and every instruction outside the
/// region is the one it was, word for word.
fn only_the_region_changes(case: &Case) {
    let Some(bytes) = case.bytes() else { return };
    let native = native(&bytes);
    let p0 = crate::spill::build(&native).unwrap();
    let p = splice::build(&native, &p0, case.program).unwrap();
    let r = case.region();
    let all = |p: &crate::ir::Program| -> Vec<(usize, String, Vec<u32>)> {
        let mut v: Vec<_> = p
            .blocks
            .iter()
            .flat_map(|b| &b.insts)
            .map(|i| (i.machine.offset, i.name().to_owned(), i.machine.words.clone()))
            .collect();
        v.sort();
        v
    };
    let (before, after) = (all(&p0), all(&p));
    let inside: Vec<&str> = after.iter().filter(|i| r.contains(i.0)).map(|i| i.1.as_str()).collect();
    let mut want: Vec<&str> = lamps::kept_names(r.query).to_vec();
    want.push(gfx10::HOSTED);
    assert_eq!(inside, want, "{:?}", r.query);
    // What it keeps is the title's own instruction, where it was.
    for (&o, &name) in lamps::kept(r.query).iter().zip(lamps::kept_names(r.query)) {
        let was = before.iter().find(|i| i.0 == o).unwrap();
        assert_eq!(was.1, name);
        assert!(after.contains(was), "{name} at {o:#x}");
    }
    let outside = |v: &[(usize, String, Vec<u32>)]| -> Vec<(usize, String, Vec<u32>)> {
        v.iter().filter(|i| !r.contains(i.0)).cloned().collect()
    };
    assert_eq!(outside(&before), outside(&after), "an instruction outside the region changed");
    let count = |v: &[(usize, String, Vec<u32>)], prefix: &str| v.iter().filter(|i| i.1.starts_with(prefix)).count();
    assert_eq!(count(&before, "image_bvh"), case.node_tests);
    assert_eq!(count(&after, "image_bvh"), 0);
    assert_eq!(count(&after, "global_") + count(&after, "flat_"), 0);
    assert_eq!((count(&before, "ds_"), count(&after, "ds_")), case.lds);
    // The load of the top level's root node through its address (a
    // scalar load whose base the code built) went with the region.
    let loads_inside = before.iter().filter(|i| r.contains(i.0) && i.1.starts_with("s_load_dword")).count();
    assert!(loads_inside >= 2, "{loads_inside}");
}

/// The walk samples no texture and reads no material or vertex data (the
/// alpha question): inside the region, apart from what it keeps of the
/// ray's set-up, the title reads only through the structure's own
/// addresses (scalar loads of nodes and instances, global loads of leaf
/// words and parent pointers) and runs its node tests; no image other
/// than the node test, no buffer view. So no triangle is cut out on the
/// console: every one is an occluder, as `FORCE_OPAQUE` makes it here.
fn reads_no_texture_or_material_in_the_walk(case: &Case) {
    let Some(bytes) = case.bytes() else { return };
    let native = native(&bytes);
    let r = case.region();
    let list = gfx10::decode(&native.patched_code()).unwrap();
    let kept = lamps::kept(r.query);
    let mut reads = Vec::new();
    for i in list.iter().filter(|i| r.contains(i.offset) && !kept.contains(&i.offset)) {
        let name = i.name().unwrap();
        let memory = ["image_", "buffer_", "tbuffer_", "s_buffer_", "global_", "flat_", "scratch_", "s_load_"];
        if memory.iter().any(|m| name.starts_with(m)) {
            reads.push(name);
        }
    }
    let other: Vec<&&str> =
        reads.iter().filter(|n| !(n.starts_with("image_bvh") || n.starts_with("s_load_") || n.starts_with("global_load_"))).collect();
    assert!(other.is_empty(), "{:?} reads {other:?} in its walk", r.query);
    assert_eq!(reads.iter().filter(|n| n.starts_with("image_bvh")).count(), case.node_tests);
}

#[test]
fn the_lamp_shadow_walk_reads_no_texture_or_material() {
    reads_no_texture_or_material_in_the_walk(&SHADOWS);
}

#[test]
fn the_laser_walk_reads_no_texture_or_material() {
    reads_no_texture_or_material_in_the_walk(&LASER);
}

#[test]
fn only_the_lamp_shadow_region_changes() {
    only_the_region_changes(&SHADOWS);
}

#[test]
fn only_the_laser_region_changes() {
    only_the_region_changes(&LASER);
}

/// The program changes only with both switches: with the probe tracer's
/// alone, or the family's alone, it translates as without either; with
/// both, one host top level as the root SRV of its view and the user-data
/// word for the title view in table slot 1, and title memory by address no
/// longer read. The other entry of the family's switch does not change it.
fn the_switches_change_it(case: &Case) {
    let Some(bytes) = case.bytes() else { return };
    let off = (false, false);
    let unset = translated(&bytes, false, off).unwrap();
    let probes = translated(&bytes, true, off).unwrap();
    let alone = translated(&bytes, false, case.switched(true)).unwrap();
    let (a, b) = case.switched(true);
    let other = translated(&bytes, true, (!a, !b)).unwrap();
    assert_eq!(probes.dxil, unset.dxil, "the probe tracer's switch alone changed it");
    assert_eq!(alone.dxil, unset.dxil, "the family's switch without the probes' changed it");
    assert_eq!(other.dxil, unset.dxil, "the family's other entry changed it");
    assert!(unset.root_srvs.contains(&super::super::SLOT_MEMORY), "it read no title memory by address before");
    let spliced = translated(&bytes, true, case.switched(true)).unwrap();
    assert_ne!(spliced.dxil, unset.dxil);
    let view = case.program.first_view;
    for k in 0..splice::VIEWS {
        assert_eq!(spliced.root_srvs.contains(&(SLOT_TLAS + k)), k == view, "{:?}", spliced.root_srvs);
        assert!(!unset.root_srvs.contains(&(SLOT_TLAS + k)));
    }
    let views: Vec<(u32, u8, u32)> = spliced
        .user_data
        .iter()
        .filter_map(|u| match u.root {
            RootType::Other(code) if (USER_HOST_TLAS..USER_HOST_TLAS + u32::from(splice::VIEWS)).contains(&code) => {
                Some((code - USER_HOST_TLAS, u.slot, u.dword))
            }
            _ => None,
        })
        .collect();
    assert_eq!(views, [(u32::from(view), 1, case.dword)]);
    assert!(
        !spliced.root_srvs.contains(&super::super::SLOT_MEMORY),
        "the spliced program still reads title memory by address"
    );
    assert_eq!(spliced.root_uavs.contains(&super::super::SLOT_HITS), splice::HITS_COUNTED);
    assert!(!unset.root_uavs.contains(&super::super::SLOT_HITS));
    eprintln!(
        "{} unset {}: root srvs {:?}; spliced {}: root srvs {:?}, uavs {:?}",
        case.program.hash,
        &blake3::hash(&unset.dxil).to_hex()[..32],
        unset.root_srvs,
        &blake3::hash(&spliced.dxil).to_hex()[..32],
        spliced.root_srvs,
        spliced.root_uavs
    );
    if let Ok(dir) = std::env::var("VICTORY_PROBES_OUT") {
        let name = format!("{}-spliced.dxil", case.program.hash);
        std::fs::write(std::path::Path::new(&dir).join(name), &spliced.dxil).unwrap();
    }
}

#[test]
fn the_switches_change_the_lamp_shadow_tracer() {
    the_switches_change_it(&SHADOWS);
}

#[test]
fn the_switches_change_the_laser() {
    the_switches_change_it(&LASER);
}

/// dxil-spirv takes the spliced program with `--validate`: one ray query,
/// initialized once, proceeded, with its commit and its abort (the loop's
/// body, which no candidate reaches), and none in the program without the
/// switches. Skipped without `VICTORY_DXIL_SPIRV`.
fn dxil_spirv_takes_it(case: &Case) {
    let Some(bytes) = case.bytes() else { return };
    let Some(tool) = std::env::var_os("VICTORY_DXIL_SPIRV") else {
        eprintln!("VICTORY_DXIL_SPIRV names no dxil-spirv; skipped");
        return;
    };
    let dir = std::env::temp_dir().join(format!("victory-lamps-{}-{}", case.program.hash, std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    // The SPIR-V opcodes of the program with the switches as given.
    let codes = |name: &str, on: bool| -> Vec<u32> {
        let host = translated(&bytes, on, case.switched(on)).unwrap();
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
        codes
    };
    let (unset, spliced) = (codes("unset", false), codes("spliced", true));
    let count = |codes: &[u32], code: u32| codes.iter().filter(|&&c| c == code).count();
    // OpRayQueryInitializeKHR, ProceedKHR, ConfirmIntersectionKHR, TerminateKHR
    for code in [4473, 4477, 4476, 4474] {
        assert_eq!(count(&spliced, code), 1, "SPIR-V opcode {code}");
        assert_eq!(count(&unset, code), 0, "SPIR-V opcode {code} without the switches");
    }
    assert!(count(&spliced, 4447) >= 1, "no structure from an address");
    // OpAtomicIAdd: five more for the query in diagnostics builds, none else
    // (the lamp shadow tracer has three of its own).
    let added = count(&spliced, 234) - count(&unset, 234);
    assert_eq!(added, if splice::HITS_COUNTED { 5 } else { 0 }, "OpAtomicIAdd");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn dxil_spirv_takes_the_spliced_lamp_shadow_tracer() {
    dxil_spirv_takes_it(&SHADOWS);
}

#[test]
fn dxil_spirv_takes_the_spliced_laser() {
    dxil_spirv_takes_it(&LASER);
}

/// One lane's registers (operand codes for the scalars; a lane mask is the
/// lane's bit, 1 or 0).
#[derive(Default)]
struct Lane {
    v: HashMap<u8, u32>,
    s: HashMap<u8, u32>,
}

/// Runs the title's straight-line code `code` after a region on one lane:
/// the instructions of the two tails only.
fn run(code: &[Instruction], l: &mut Lane) {
    let operand = |l: &Lane, op: &Operand| -> u32 {
        match *op {
            Operand::Vector { reg, .. } => l.v.get(&reg).copied().unwrap_or(0),
            Operand::Scalar { code, .. } => l.s.get(&code).copied().unwrap_or(0),
            Operand::Literal(x) => x,
            Operand::Const(c) => match c {
                128..=192 => u32::from(c - 128),
                242 => 1.0f32.to_bits(),
                _ => panic!("constant {c}"),
            },
            Operand::Attr { .. } => panic!("an attribute"),
        }
    };
    for inst in code {
        let name = inst.name().unwrap();
        let (dst, r) = match inst.fields(false) {
            Fields::Valu(v) => {
                assert!(v.dpp.is_none() && v.abs == 0 && v.neg == 0 && !v.clamp && v.omod == 0 && v.sdwa.is_none());
                let src: Vec<u32> = v.src.iter().map(|o| operand(l, o)).collect();
                let r = match name {
                    "v_and_b32" => src[0] & src[1],
                    "v_cmp_ne_u32" => u32::from(src[0] != src[1]),
                    "v_cmp_gt_u32" => u32::from(src[0] > src[1]),
                    "v_cmp_lt_u32" => u32::from(src[0] < src[1]),
                    "v_add_f32" => (f32::from_bits(src[0]) + f32::from_bits(src[1])).to_bits(),
                    "v_cndmask_b32" => {
                        if src[2] & 1 != 0 { src[1] } else { src[0] }
                    }
                    other => panic!("{other} after a region"),
                };
                (v.dst, r)
            }
            Fields::Sop { dst, src, .. } => {
                assert_eq!(name, "s_or_b32");
                (dst, operand(l, &src[0]) | operand(l, &src[1]))
            }
            _ => panic!("{name} after a region"),
        };
        match dst {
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

/// The title's code from `from` up to `to` (both instruction offsets).
fn tail(native: &crate::NativeProgram, from: usize, to: usize) -> Vec<Instruction> {
    let list = gfx10::decode(&native.patched_code()).unwrap();
    let (a, b) = (list.partition_point(|i| i.offset < from), list.partition_point(|i| i.offset < to));
    assert_eq!((list[a].offset, list[b].offset), (from, to));
    list[a..b].to_vec()
}

/// What the lamp shadow tracer's code after the region (0x20b8-0x20f8)
/// makes of the stand-in's registers: a hit (v17 = 1) stores visibility 0
/// (v27) and the hit's distance (v32); a miss (v17 = 0, v15 the ray's
/// TMax) visibility 1 and the "no occluder" distance -1000; a lane the
/// code before the walk had decided (s1) stays in shadow whatever the
/// query gave. The node visits the stand-in writes (0) never raise the
/// budget's flag.
#[test]
fn a_lamp_shadow_hit_stores_shadow_and_a_miss_light() {
    let Some(bytes) = SHADOWS.bytes() else { return };
    let native = native(&bytes);
    let code = tail(&native, 0x20b8, 0x20f8);
    let (t, t_max) = (3.25f32.to_bits(), 17.5f32.to_bits());
    let none = (-1000.0f32).to_bits();
    for (hit, distance, decided, visibility, stored) in [
        (1u32, t, 0u32, 0.0f32, t),
        (0, t_max, 0, 1.0, none),
        (0, t_max, 1, 0.0, none),
        (1, t, 1, 0.0, t),
    ] {
        let mut l = Lane::default();
        l.v.insert(lamps::SHADOW_HIT, hit);
        l.v.insert(lamps::SHADOW_TMAX, distance);
        l.v.insert(lamps::SHADOW_VISITS, 0);
        l.s.insert(1, decided);
        run(&code, &mut l);
        assert_eq!(f32::from_bits(l.v[&27]), visibility, "v27 for a hit {hit}, decided {decided}");
        assert_eq!(l.v[&32], stored, "v32 for a hit {hit}");
    }
}

/// What the laser's code after the region (0xcc8-0xcec) stores from the
/// stand-in's registers: a hit (v7 = 1) its distance plus 0.04, a miss the
/// greatest float.
#[test]
fn a_laser_hit_stores_its_distance_and_a_miss_the_greatest_float() {
    let Some(bytes) = LASER.bytes() else { return };
    let native = native(&bytes);
    let code = tail(&native, 0xcc8, 0xcec);
    for (hit, distance, stored) in [(1u32, 12.5f32, 12.5f32 + 0.04), (0, 40.0, f32::MAX)] {
        let mut l = Lane::default();
        l.v.insert(lamps::LASER_HIT, hit);
        l.v.insert(lamps::LASER_TMAX, distance.to_bits());
        l.v.insert(lamps::LASER_VISITS, 0);
        run(&code, &mut l);
        assert_eq!(f32::from_bits(l.v[&1]), stored, "v1 for a hit {hit}");
    }
}

/// The ray flags and masks of the two queries: lamp shadows end at the
/// first hit, the laser keeps the nearest; both cull back faces and take
/// every triangle as opaque.
#[test]
fn lamp_shadows_end_at_the_first_hit_and_the_laser_keeps_the_nearest() {
    use super::lower::hosted::lamps::{LASER_FLAGS, LASER_MASK, SHADOW_FLAGS, SHADOW_MASK};
    use crate::emit::ray_query::{RAY_FLAG_ACCEPT_FIRST_HIT, RAY_FLAG_CULL_BACK_FACING, RAY_FLAG_FORCE_OPAQUE};
    let common = RAY_FLAG_FORCE_OPAQUE | RAY_FLAG_CULL_BACK_FACING;
    assert_eq!(SHADOW_FLAGS, common | RAY_FLAG_ACCEPT_FIRST_HIT);
    assert_eq!(LASER_FLAGS, common);
    assert_eq!((SHADOW_MASK, LASER_MASK), (0xc0, 0xd5));
}

/// Why the runs of 2026-12-01 (v2, v3: 33 to 39 dispatches a line) asked
/// no lamp shadow ray: a lane is counted as asked where the stand-in
/// begins (`hosted.rs`' `host_query`, before its test of the ray's TMax and
/// of the host's top level), so no lane reached the walk; the splice is not
/// what skips them.
/// - The stand-in runs for exactly the lanes that run the title's
///   instruction before the walk (0x1400, `v_mov_b32 v17, 0`): the same
///   condition, by the structure of the spliced program.
/// - The title's only ways around the walk before it are three branches
///   the whole wave takes: no lane on the screen (0xd40, to 0x212c), the
///   wave's lamp without bit 28 in its record's third dword (0xdbc, to
///   0x20f8: no ray traced shadow for it), and no lane left to trace once
///   those facing away are decided (0x1284, to 0x20f8). And the dispatch is
///   indirect: its group count is what `CS_SetShadowMaskIndirectArgs`
///   (495c6013) copies, the tiles `CS_GenerateShadowMasks_Checkerboard`
///   (5cf00dc3) appended to counter dword 5
///   ([`the_lamp_shadow_tracers_group_count_is_counter_dword_5`]).
#[test]
fn the_lamp_shadow_stand_in_runs_where_the_walk_did() {
    let Some(bytes) = SHADOWS.bytes() else { return };
    let native = native(&bytes);
    let p0 = crate::spill::build(&native).unwrap();
    let p = splice::build(&native, &p0, &LAMP_SHADOWS_PROGRAM).unwrap();
    let mut st = crate::structure::structure(&p).unwrap();
    let mut runs = |o: Option<usize>| -> Vec<crate::structure::Bool> {
        let mut all = Vec::new();
        for (b, block) in p.blocks.iter().enumerate() {
            for (i, inst) in block.insts.iter().enumerate() {
                let here = match o {
                    Some(o) => inst.machine.offset == o,
                    None => inst.machine.hosted_region() == Some(splice::Query::LampShadow as u8),
                };
                if here {
                    let g = st.guards[b][i].unwrap_or(crate::structure::Bool::TRUE);
                    all.push(st.bools.and(st.reach[b], g));
                }
            }
        }
        all
    };
    let (before, stand_in) = (runs(Some(0x1400)), runs(None));
    assert_eq!(before.len(), 1);
    assert_eq!(stand_in, before, "the stand-in runs for other lanes than the walk");
    assert_ne!(stand_in[0], crate::structure::Bool::FALSE);
    // The branches before the walk that leave past it.
    let list = gfx10::decode(&native.patched_code()).unwrap();
    let mut around = Vec::new();
    for inst in list.iter().filter(|i| i.offset < 0x1404) {
        let name = inst.name().unwrap_or("");
        if name.starts_with("s_cbranch") || name == "s_branch" {
            let next = inst.offset + 4 * inst.words.len();
            let target = (next as i64 + 4 * i64::from(inst.words[0] as u16 as i16)) as usize;
            if target >= 0x1404 {
                around.push((inst.offset, name, target));
            }
        }
    }
    assert_eq!(
        around,
        [(0xd40, "s_cbranch_execz", 0x212c), (0xdbc, "s_cbranch_scc1", 0x20f8), (0x1284, "s_cbranch_scc0", 0x20f8)]
    );
}

/// The container environment variable `var` names, if it names one.
fn container(var: &str) -> Option<Vec<u8>> {
    let Some(path) = std::env::var_os(var) else {
        eprintln!("{var} names no container; skipped");
        return None;
    };
    Some(std::fs::read(path).unwrap())
}

/// Each `(offset, name, words)` is the instruction at that offset of
/// `native`'s code, word for word.
fn holds(native: &crate::NativeProgram, what: &str, expect: &[(usize, &str, &[u32])]) {
    let list = gfx10::decode(&native.patched_code()).unwrap();
    for &(at, name, words) in expect {
        let i = list.iter().find(|i| i.offset == at).unwrap_or_else(|| panic!("{what}: no instruction at {at:#x}"));
        assert_eq!((i.name(), &i.words[..]), (Some(name), words), "{what} at {at:#x}");
    }
}

/// Whether `native` reads register `register` (of `kind`, `stride` bytes an
/// element) through dword `dword` of its table in user data 5 (slot 1).
fn reads(native: &crate::NativeProgram, kind: crate::ResourceType, dword: u32, register: u32, stride: u32) -> bool {
    native.used.iter().any(|u| {
        (u.kind, u.root, u.user_data, u.table_offset_dwords, u.lower_bound, u.stride)
            == (kind, RootType::Table, 5, dword, register, stride)
    })
}

/// Where the lamp shadow tracer's group count comes from (`splice::lamps`'
/// notes), on the title's containers: the tracer's
/// (`VICTORY_LAMP_SHADOWS_CONTAINER`), `CS_SetShadowMaskIndirectArgs`'
/// (`VICTORY_SHADOW_ARGS_CONTAINER`, `495c6013589afd60`) and
/// `CS_GenerateShadowMasks_Checkerboard_NoHair`'s
/// (`VICTORY_SHADOW_CLASSIFY_CONTAINER`, `5cf00dc39042edaf`); each part is
/// skipped without its container.
/// - The tracer reads one 8-byte tile record a group, from u49 (table dword
///   56) by its group id (s7).
/// - 495c6013 writes counter dword 4 of u31, divided by 1 or 2, into u50
///   (table dword 16) always, and copies counter dword 5 into u51 (table
///   dword 8), the tracer's indirect record, when its root constant (s6) is
///   not 0.
/// - 5cf00dc3 adds to counter dword 5 and writes the 8-byte tile record to
///   u49 (table dword 72 there); counter dword 4 goes with the 12-byte
///   records of u48. Which tiles it adds depends on the boxes of t380
///   (table dword 8, 24 bytes each), `b5 + 0x60` of them and at most 256.
#[test]
fn the_lamp_shadow_tracers_group_count_is_counter_dword_5() {
    use crate::ResourceType::{Cbv, Srv, Uav};
    if let Some(bytes) = SHADOWS.bytes() {
        let tracer = native(&bytes);
        assert!(reads(&tracer, Uav, 56, 49, 8), "the tracer's tile records");
        holds(&tracer, "the tracer", &[
            // v4 = the group id; s[0:3] = table dword 56 (u49)
            (0x2c, "v_mov_b32", &[0x7E08_0207]),
            (0x38, "s_load_dwordx4", &[0xF408_0028, 0xFA00_00E0]),
            (0xa0, "buffer_load_dwordx2", &[0xE034_2000, 0x8000_0404]),
        ]);
    }
    if let Some(bytes) = container("VICTORY_SHADOW_ARGS_CONTAINER") {
        let args = native(&bytes);
        assert!(reads(&args, Uav, 0, 31, 4), "u31, the counters");
        assert!(reads(&args, Uav, 8, 51, 1), "u51 at table dword 8");
        assert!(reads(&args, Uav, 16, 50, 1), "u50 at table dword 16");
        assert!(
            args.used.iter().any(|u| (u.kind, u.user_data, u.table_offset_dwords, u.lower_bound) == (Cbv, 4, 1424, 5)),
            "b5, dword 1424 of the table in user data 4"
        );
        assert!(
            args.layout.iter().any(|p| (p.root, p.user_data, p.base_register) == (RootType::Constants, 6, 500)),
            "the root constant b500 in s6"
        );
        holds(&args, "495c6013", &[
            // counter dword 4, divided as b5 + 0x88 says, into table dword
            // 16 (u50)
            (0x24, "v_mov_b32", &[0x7E00_0284]),
            (0x40, "buffer_load_format_x", &[0xE000_2000, 0x8000_0000]),
            (0x48, "s_buffer_load_dword", &[0xF420_0104, 0xFA00_0088]),
            (0x94, "s_load_dwordx4", &[0xF408_0206, 0xFA00_0040]),
            (0xe0, "buffer_store_dword", &[0xE070_0000, 0x8002_0000]),
            // past the copy when s6 is 0
            (0xd4, "s_cmp_eq_u32", &[0xBF06_8006]),
            (0xe8, "s_cbranch_scc1", &[0xBF85_0008]),
            // counter dword 5 into table dword 8 (u51)
            (0xec, "v_mov_b32", &[0x7E00_0285]),
            (0xf0, "s_load_dwordx4", &[0xF408_0106, 0xFA00_0020]),
            (0xf8, "buffer_load_format_x", &[0xE000_2000, 0x8000_0000]),
            (0x104, "buffer_store_dword", &[0xE070_0000, 0x8001_0000]),
        ]);
    }
    if let Some(bytes) = container("VICTORY_SHADOW_CLASSIFY_CONTAINER") {
        let classify = native(&bytes);
        assert!(reads(&classify, Uav, 56, 31, 4), "u31, the counters");
        assert!(reads(&classify, Uav, 64, 48, 12), "u48, the dword 4 list");
        assert!(reads(&classify, Uav, 72, 49, 8), "u49, the dword 5 list");
        assert!(reads(&classify, Srv, 8, 380, 24), "t380, the boxes");
        holds(&classify, "5cf00dc3", &[
            // the boxes: b5 + 0x60 of them, at most 256, from table dword 8
            (0x1214, "s_buffer_load_dword", &[0xF420_074A, 0xFA00_0060]),
            (0x13ec, "s_movk_i32", &[0xB00F_0100]),
            (0x1400, "s_min_u32", &[0x83C4_0F1D]),
            (0x75a0, "s_load_dwordx4", &[0xF408_040D, 0xFA00_0020]),
            // counter dword 4 and its 12-byte record in u48
            (0x7a74, "v_mov_b32", &[0x7E4C_0284]),
            (0x7a80, "buffer_atomic_add", &[0xE0C8_6000, 0x8004_2326]),
            (0x7a98, "s_load_dwordx4", &[0xF408_040D, 0xFA00_0100]),
            (0x7ae4, "buffer_store_dwordx3", &[0xE07C_2000, 0x8004_2629]),
            // counter dword 5 and its 8-byte record in u49
            (0x7bc0, "s_load_dwordx4", &[0xF408_040D, 0xFA00_00E0]),
            (0x7bcc, "v_mov_b32", &[0x7E44_0285]),
            (0x7bd8, "buffer_atomic_add", &[0xE0C8_6000, 0x8004_2122]),
            (0x7bf0, "s_load_dwordx4", &[0xF408_040D, 0xFA00_0120]),
            (0x7c1c, "buffer_store_dwordx2", &[0xE074_2000, 0x8004_2427]),
        ]);
    }
}
