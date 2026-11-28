//! Console wave64 compute programs that `VICTORY_WAVE32_ALLOW` lists ([`super::allow`]) on a
//! host of 32-lane waves: a lane branch that only raises an LDS flag runs as two host waves.
//! Lowered, validated by `dxil.dll` when present, and run on the host GPU when it takes
//! waves of 32.

use super::host::{Dispatch, Host, Root, View};
use super::{HostShader, lower, validator};
use crate::native::{
    ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
};
use crate::{ShaderError, io, resource, structure};

/// A wave64 compute program of 64 threads (one console wave; the thread index in v0) with 4
/// root constants in s0..s3, a raw UAV's descriptor in s[8:11] and 512 bytes of LDS, then
/// `body`.
fn native(body: &[u32]) -> NativeProgram {
    let mut words = vec![
        0xBE85_0380, // s_mov_b32 s5, 0
        0x3D << 26 | 0x02 << 18 | 8 << 6 | 2,
        125 << 25, // s_load_dwordx4 s[8:11], s[4:5], 0
    ];
    words.extend_from_slice(body);
    words.push(0xBF81_0000); // s_endpgm
    let param = |root, sgprs, user_data, slot| RootParam {
        root,
        table_offset_dwords: 0,
        sgprs,
        base_register: 0,
        user_data,
        slot,
    };
    NativeProgram {
        stage: HwStage::Cs,
        wave64: true,
        vgprs: 16,
        layout: vec![param(RootType::Constants, 4, 0, 0), param(RootType::Table, 1, 4, 1)],
        used: vec![UsedResource {
            kind: ResourceType::Uav,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 4,
            user_data: 4,
            slot: 1,
        }],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 5 << 1 | 1 << 15, // 5 user SGPRs: s0..s4; 512 bytes of LDS
            threads: [64, 1, 1],
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

/// One console wave of 64 threads with 512 bytes of LDS and a flag at LDS 0: every thread
/// clears it, the threads below s0 raise it (`ds_write_b32` of 1) and read it back inside
/// their branch (unless s1 is set), and every thread stores the flag plus one to its own
/// dword of the UAV. `second`: one more write to the flag in the branch, after the read, of
/// this constant. (avatar ad0f9dda, 25025d2f)
fn flag_program(second: Option<u32>) -> NativeProgram {
    const fn ds(op: u32, vdst: u32, addr: u32, data0: u32) -> [u32; 2] {
        [0x36 << 26 | op << 18, vdst << 24 | data0 << 8 | addr]
    }
    const DS_WRITE_B32: u32 = 0x0D;
    const DS_READ_B32: u32 = 0x36;
    let mut body = vec![0x7E12_0280]; // v_mov_b32 v9, 0
    body.extend(ds(DS_WRITE_B32, 0, 9, 9)); // ds_write_b32 v9, v9
    // (past the read, a scalar exit makes the read blocks of their own)
    let mut rest = ds(DS_READ_B32, 3, 9, 0).to_vec(); // ds_read_b32 v3, v9
    if let Some(k) = second {
        rest.extend([0x7E0C_02FF, k]); // v_mov_b32 v6, k
        rest.extend(ds(DS_WRITE_B32, 0, 9, 6)); // ds_write_b32 v9, v6
    }
    let mut branch = vec![0x7E04_0281]; // v_mov_b32 v2, 1
    branch.extend(ds(DS_WRITE_B32, 0, 9, 2)); // ds_write_b32 v9, v2
    branch.extend([
        0xBF07_8001,                     // s_cmp_lg_u32 s1, 0
        0xBF85_0000 | rest.len() as u32, // s_cbranch_scc1 past the rest
    ]);
    branch.extend(rest);
    body.extend([
        0x7D88_0000,                       // v_cmp_gt_u32 vcc, s0, v0
        0xBE8C_246A,                       // s_and_saveexec_b64 s[12:13], vcc
        0xBF88_0000 | branch.len() as u32, // s_cbranch_execz past the branch
    ]);
    body.extend(branch);
    body.push(0xBEFE_040C); // s_mov_b64 exec, s[12:13]
    body.extend(ds(DS_READ_B32, 5, 9, 0)); // ds_read_b32 v5, v9
    body.extend([
        0x4A0A_0A81, // v_add_nc_u32 v5, 1, v5
        0x3402_0082, // v_lshlrev_b32 v1, 2, v0
        0x38 << 26 | 0x1C << 18 | 1 << 12,
        0x80 << 24 | 2 << 16 | 5 << 8 | 1, // buffer_store_dword v5, v1, s[8:11], 0 offen
    ]);
    native(&body)
}

/// `native` lowered for a host of 32-lane waves, as a program `VICTORY_WAVE32_ALLOW` lists
/// (`listed`) or not: the shader, and the wave size it asks of the host.
fn flag_lowered(native: &NativeProgram, listed: bool) -> Result<(HostShader, Option<u32>), ShaderError> {
    let p = crate::spill::build(native).expect("build");
    let st = structure::structure(&p).expect("structure");
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resource::track");
    let io = io::raise(&p, native).expect("io::raise");
    let was = (lower::TEST_HOST_WAVE.replace(Some(32)), super::allow::TEST_ALLOWED.replace(Some(listed)));
    let lowered = lower::lower(&lower::Parts {
        native,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: Vec::new(),
        outputs: Vec::new(),
        prims: Vec::new(),
        mesh_stride: 0,
    });
    lower::TEST_HOST_WAVE.set(was.0);
    super::allow::TEST_ALLOWED.set(was.1);
    let lowered = lowered?;
    let shader = HostShader {
        stage: HwStage::Cs,
        dxil: lowered.dxil,
        user_data: lowered.user_data,
        samplers: lowered.samplers,
        static_samplers: Vec::new(),
        root_cbvs: lowered.root_cbvs,
        root_srvs: lowered.root_srvs,
        root_uavs: lowered.root_uavs,
        root_indexed_views: res.root_indexed_views,
    };
    Ok((shader, lowered.wave_size))
}

#[test]
fn a_branch_that_only_raises_an_lds_flag_runs_in_waves_of_32_when_listed() {
    // a read that misses the other host wave's write changes nothing the branch leaves behind
    assert_eq!(flag_lowered(&flag_program(None), true).expect("lower").1, Some(32));
    // after the read the branch writes the flag again, with the same constant
    assert_eq!(flag_lowered(&flag_program(Some(1)), true).expect("lower").1, Some(32));
    // a program the list does not name keeps its 64 lanes
    assert_eq!(flag_lowered(&flag_program(None), false).expect("lower").1, Some(64));
}

#[test]
fn a_branch_that_writes_two_values_to_lds_keeps_64_lanes() {
    // a second value after the read: what the flag ends up holding depends on what was read
    assert_eq!(flag_lowered(&flag_program(Some(2)), true).expect("lower").1, Some(64));
}

/// On a hardware device of 32-lane waves: every thread of both host waves stores the flag
/// as the console leaves it, for any number of threads in the branch and either way past
/// its read (avatar 25025d2f).
#[test]
fn both_host_waves_see_the_lds_flag_after_the_branch() {
    let (shader, wave) = flag_lowered(&flag_program(Some(1)), true).expect("lower");
    assert_eq!(wave, Some(32));
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut dxil = shader.dxil.clone();
        v.validate(&mut dxil).expect("validate");
    }
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let Ok(host) = Host::new(false) else {
        eprintln!("no SM 6.6 hardware device; not run");
        return;
    };
    let Ok((root, pso)) = host.compute_pipeline(&shader) else {
        eprintln!("the hardware device does not take waves of 32; not run");
        return;
    };
    for below in [0, 1, 31, 32, 33, 63, 64] {
        for skip in [0, 1] {
            let mut ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
            for u in &shader.user_data {
                if let (RootType::Constants, 0, d @ 0..=1) = (u.root, u.slot, u.dword) {
                    ud[u.index as usize] = [below, skip][d as usize];
                }
            }
            let out = host
                .dispatch(
                    &root,
                    &pso,
                    &Dispatch {
                        roots: vec![(0, Root::Constants(ud))],
                        views: &[View::RawUav(64)],
                        samplers: &[],
                        groups: [1, 1, 1],
                    },
                )
                .unwrap_or_else(|e| panic!("dispatch failed: {e}"));
            assert_eq!(out[0], [1 + u32::from(below != 0); 64], "{below} threads in the branch, skip {skip}");
        }
    }
    eprintln!("ran on the hardware device: the flag as the console leaves it in every case");
}

/// One console wave counting rounds in s20 until it equals `bound`'s value, a lane branch in
/// each round (`v_cmp_gt_u32 vcc, s0, v0`, the lanes below s0 writing v1), and `before` ahead
/// of the loop: the IR, its structure with that branch taken wave-wide, and the branch's block.
fn counted_loop(before: &[u32], bound: u32) -> (crate::ir::Program, structure::Structured, std::collections::HashSet<usize>) {
    let mut body = vec![0xBE94_0380]; // s_mov_b32 s20, 0
    body.extend_from_slice(before);
    body.extend([
        0x7D88_0000,             // v_cmp_gt_u32 vcc, s0, v0
        0xBE8C_246A,             // s_and_saveexec_b64 s[12:13], vcc
        0xBF88_0001,             // s_cbranch_execz past the v_mov
        0x7E02_0281,             // v_mov_b32 v1, 1
        0xBEFE_040C,             // s_mov_b64 exec, s[12:13]
        0x8114_8114,             // s_add_i32 s20, s20, 1
        0xBF06_0014 | bound << 8, // s_cmp_eq_u32 s20, s<bound>
        0xBF84_FFF8,             // s_cbranch_scc0 back to the v_cmp
    ]);
    let p = crate::spill::build(&native(&body)).expect("build");
    let branch = (0..p.blocks.len())
        .find(|&b| p.blocks[b].insts.last().is_some_and(|i| i.name() == "s_cbranch_execz"))
        .expect("the lane branch");
    let wide = std::collections::HashSet::from([branch]);
    let st = structure::structure_wide(&p, &wide).expect("structure");
    (p, st, wide)
}

/// A loop around a branch taken wave-wide is left in the same round by both host waves only
/// when its exit test reads values both hold (the review of a17d7843: a latch one host wave
/// reads differently keeps it going round to a barrier the other never reaches).
#[test]
fn a_loop_around_a_wave_wide_branch_must_be_left_on_shared_values() {
    use std::collections::HashSet;
    let left = |before: &[u32], bound, own: &dyn Fn(&crate::ir::Program) -> HashSet<crate::ir::Value>, firstlane_own| {
        let (p, st, wide) = counted_loop(before, bound);
        let firstlane_own = vec![firstlane_own; p.blocks.len()];
        super::loops_left_together(&p, &st, &wide, &own(&p), &firstlane_own).map_err(|e| e.1)
    };
    let none = |_: &crate::ir::Program| HashSet::new();
    // the bound is a root constant (s1): both host waves stop in the same round
    assert_eq!(left(&[], 1, &none, false), Ok(()));
    // nothing taken wave-wide inside it: no barrier there, nothing to ask
    let (p, st, _) = counted_loop(&[], 1);
    assert_eq!(super::loops_left_together(&p, &st, &Default::default(), &HashSet::new(), &[]), Ok(()));
    // read off the first lane or counted from EXEC: the lowering gives both halves the
    // console wave's value
    const FIRST: u32 = 0x7E2A_0500; // v_readfirstlane_b32 s21, v0
    assert_eq!(left(&[FIRST], 21, &none, false), Ok(()));
    assert_eq!(left(&[0xBE95_107E], 21, &none, false), Ok(())); // s_bcnt1_i32_b64 s21, exec
    // a first-lane read each host wave makes for itself: of a value it holds alike in its
    // own lanes (`own_bits`), or under VICTORY_FIRSTLANE_OWN=1 where not every lane runs
    let v0 = |p: &crate::ir::Program| {
        p.inputs.iter().filter(|i| i.0 == crate::ir::Reg::V(0)).map(|i| i.1).collect()
    };
    const OWN: &str = "a first-lane read each host wave makes for itself";
    assert_eq!(left(&[FIRST], 21, &v0, false), Err(OWN));
    assert_eq!(left(&[FIRST], 21, &none, true), Err(OWN));
    // the time
    assert_eq!(left(&[0xF490_0580, 0], 23, &none, false), Err("the hardware's state")); // s_memtime s[22:23]
}
