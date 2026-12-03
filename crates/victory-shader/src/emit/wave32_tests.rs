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

// ---- Listed programs' other forms: thread groups of several console waves whose LDS stays
// ---- private to one host wave, the allocation idiom on an LDS counter, a loop's exit taken
// ---- wave-wide (`<hash>:exits`), one wave-wide branch outside loops.

const DS_ADD_RTN_U32: u32 = 0x20;
const DS_WRITE_B32: u32 = 0x0D;
const DS_READ_B32: u32 = 0x36;
const S_BARRIER: u32 = 0xBF8A_0000;

/// A DS instruction: `op vdst, addr, data0 offset:offset`.
const fn ds_at(op: u32, vdst: u32, addr: u32, data0: u32, offset: u32) -> [u32; 2] {
    [0x36 << 26 | op << 18 | offset, vdst << 24 | data0 << 8 | addr]
}

/// `native` with `threads` threads in a group of `[threads, 1, 1]`.
fn native_of(body: &[u32], threads: u32) -> NativeProgram {
    let mut n = native(body);
    if let StageIo::Cs(cs) = &mut n.io {
        cs.threads = [threads, 1, 1];
    }
    n
}

/// `body` in an `s_and_saveexec_b64 s[12:13], vcc` / `s_cbranch_execz` branch, EXEC restored
/// after it.
fn branch(body: &[u32]) -> Vec<u32> {
    let mut w = vec![0xBE8C_246A, 0xBF88_0000 | body.len() as u32]; // s_and_saveexec_b64, s_cbranch_execz
    w.extend_from_slice(body);
    w.push(0xBEFE_040C); // s_mov_b64 exec, s[12:13]
    w
}

/// `s_cmp_lg_u32 s2, 0` and `s_cbranch_scc1` past `skipped`: a scalar branch, which keeps a
/// lane branch around it a region of blocks (no form of the program flattens it).
fn scalar_skip(skipped: &[u32]) -> Vec<u32> {
    let mut w = vec![0xBF07_8002, 0xBF85_0000 | skipped.len() as u32];
    w.extend_from_slice(skipped);
    w
}

/// `v_mbcnt_lo_u32_b32 v6, -1, 0` and `v_mbcnt_hi_u32_b32 v6, -1, v6` (the lane's number, so
/// lanes 32..63 of a console wave cross into the other host wave), then the lane stores v5 at
/// dword v6 of the UAV.
const STORE_V5_AT_LANE: [u32; 8] = [
    0xD765_0006,
    0x0001_00C1, // v_mbcnt_lo_u32_b32 v6, -1, 0
    0xD766_0006,
    0x0002_0CC1, // v_mbcnt_hi_u32_b32 v6, -1, v6
    0x3402_0C82, // v_lshlrev_b32 v1, 2, v6
    0xE070_1000,
    0x8002_0501, // buffer_store_dword v5, v1, s[8:11], 0 offen
    0x7E0A_0280, // v_mov_b32 v5, 0
];

/// The whole path a program takes (`super::emit`, its other forms too) for a host of 32-lane
/// waves, listed (`listed`, `<hash>:exits` with `exits`) or not: the wave size the host
/// module asks for.
fn emitted(native: &NativeProgram, listed: bool, exits: bool) -> Result<Option<u32>, ShaderError> {
    let bytes = crate::dxbc::build(&[]);
    let c = crate::Container::parse(&bytes).expect("container");
    let p = crate::spill::build(native).expect("build");
    let st = structure::structure(&p).expect("structure");
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resource::track");
    let io = io::raise(&p, native).expect("io::raise");
    let was = (
        lower::TEST_HOST_WAVE.replace(Some(32)),
        super::allow::TEST_ALLOWED.replace(Some(listed)),
        super::allow::TEST_EXITS.replace(Some(exits)),
    );
    let shader = super::emit(&c, native, &p, &st, &io, &res);
    lower::TEST_HOST_WAVE.set(was.0);
    super::allow::TEST_ALLOWED.set(was.1);
    super::allow::TEST_EXITS.set(was.2);
    let shader = shader?;
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut dxil = shader.dxil.clone();
        v.validate(&mut dxil).expect("validate");
    }
    Ok(super::required_wave(&shader.dxil))
}

/// The instructions' names, in order, as the IR has them.
fn names(native: &NativeProgram) -> Vec<&'static str> {
    let p = crate::spill::build(native).expect("build");
    p.blocks.iter().flat_map(|b| &b.insts).map(|i| i.name()).collect()
}

/// Two console waves (128 threads). Every thread clears LDS dword 0; after a barrier the thread
/// `v0 == 0` (`single`; else the threads below s0) reads the dword, adds one and writes it back
/// in one lane branch; after another barrier every thread stores it at its own lane's dword.
/// (`GpuParticleUpdate`'s thread-0 totals, `vfx_triangleClip:CS_CollectTriangles_Meshlets`'s
/// thread-0 reservation.)
fn one_thread_program(single: bool) -> NativeProgram {
    let mut body = vec![
        if single { 0x7D84_0080 } else { 0x7D88_0000 }, // v_cmp_eq_u32 vcc, 0, v0 / v_cmp_gt_u32 vcc, s0, v0
        0xBE8E_046A,                                    // s_mov_b64 s[14:15], vcc
        0x7E12_0280,                                    // v_mov_b32 v9, 0
    ];
    body.extend(ds_at(DS_WRITE_B32, 0, 9, 9, 0)); // ds_write_b32 v9, v9
    body.extend([S_BARRIER, 0xBE8C_240E, 0]); // s_and_saveexec_b64 s[12:13], s[14:15]; execz below
    let inner: Vec<u32> = [
        ds_at(DS_READ_B32, 3, 9, 0, 0).to_vec(), // ds_read_b32 v3, v9
        scalar_skip(&[0x4A06_0681]),             // v_add_nc_u32 v3, 1, v3 unless s2
        ds_at(DS_WRITE_B32, 0, 9, 3, 0).to_vec(), // ds_write_b32 v9, v3
    ]
    .concat();
    let at = body.len() - 1;
    body[at] = 0xBF88_0000 | inner.len() as u32; // s_cbranch_execz past it
    body.extend(inner);
    body.extend([0xBEFE_040C, S_BARRIER]); // s_mov_b64 exec, s[12:13]
    body.extend(ds_at(DS_READ_B32, 5, 9, 0, 0)); // ds_read_b32 v5, v9
    body.extend(&STORE_V5_AT_LANE[..7]);
    native_of(&body, 128)
}

/// A lane branch of one thread of the group reads and writes LDS on its own: listed, each
/// console wave runs as two host waves; not as a branch of many threads.
#[test]
fn a_region_only_one_thread_runs_keeps_its_lds_to_itself() {
    let n = one_thread_program(true);
    let start = ["s_mov_b32", "s_load_dwordx4", "v_cmp_eq_u32", "s_mov_b64", "v_mov_b32", "ds_write_b32"];
    assert!(names(&n).starts_with(&start));
    assert!(names(&n).contains(&"v_mbcnt_hi_u32_b32"));
    assert_eq!(flag_lowered(&n, true).expect("lower").1, Some(32));
    assert_eq!(flag_lowered(&n, false).expect("lower").1, Some(64));
    // the threads below s0: another host wave's read can miss a write
    assert_eq!(flag_lowered(&one_thread_program(false), true).expect("lower").1, Some(64));
    // (every form of it: the lane branch taken apart into code all lanes run is exact too)
    assert_eq!(emitted(&n, true, false).expect("emit"), Some(32));
}

/// Two console waves (128 threads); in a branch of the threads below s0 each reads LDS dword
/// `read / 4` (`v10` holds 0, `v11` 4) and adds one to dword 1 with `ds_add_rtn_u32`, or with
/// `plain` writes it, and stores what it got. `max`: a `ds_max_u32` of dword 1 too.
fn atomics_program(read: u32, plain: bool, max: bool) -> NativeProgram {
    let mut body = vec![
        0x7E14_0280, // v_mov_b32 v10, 0
        0x7E16_0284, // v_mov_b32 v11, 4
        0x7D88_0000, // v_cmp_gt_u32 vcc, s0, v0
    ];
    let mut inner = ds_at(DS_READ_B32, 3, if read == 0 { 10 } else { 11 }, 0, 0).to_vec();
    inner.push(0x7E04_0281); // v_mov_b32 v2, 1
    if plain {
        inner.extend(ds_at(DS_WRITE_B32, 0, 11, 2, 0)); // ds_write_b32 v11, v2
        inner.push(0x7E08_0280); // v_mov_b32 v4, 0
    } else {
        inner.extend(ds_at(DS_ADD_RTN_U32, 4, 11, 2, 0)); // ds_add_rtn_u32 v4, v11, v2
    }
    if max {
        inner.extend(ds_at(0x08, 0, 11, 2, 0)); // ds_max_u32 v11, v2
    }
    inner.extend(scalar_skip(&[0x4A0A_0903])); // v_add_nc_u32 v5, v3, v4 unless s2
    body.extend(branch(&inner));
    body.extend(&STORE_V5_AT_LANE[..7]);
    native_of(&body, 128)
}

/// A lane branch that reads LDS and adds to a counter there runs as two host waves when no read
/// can see the counter: what each atomic returns is the counter in some order of the adds, as
/// between console waves.
#[test]
fn a_region_of_atomics_and_reads_of_other_dwords_runs_in_waves_of_32_when_listed() {
    let n = atomics_program(0, false, false);
    assert!(names(&n).contains(&"ds_add_rtn_u32"));
    assert_eq!(flag_lowered(&n, true).expect("lower").1, Some(32));
    assert_eq!(flag_lowered(&n, false).expect("lower").1, Some(64));
    // a read of the counter's own dword could miss the other host wave's add
    assert_eq!(flag_lowered(&atomics_program(4, false, false), true).expect("lower").1, Some(64));
    // a plain write: the read and the write need the console's order
    assert_eq!(flag_lowered(&atomics_program(4, true, false), true).expect("lower").1, Some(64));
    // an add and a maximum of one dword: another order, another value
    let mixed = atomics_program(0, false, true);
    assert!(names(&mixed).contains(&"ds_max_u32"));
    assert_eq!(flag_lowered(&mixed, true).expect("lower").1, Some(64));
}

/// Two console waves (128 threads). A loop each lane goes round from its thread index (v12)
/// in steps of s3 while below s0, so lanes leave it one by one; in each round those below s1
/// (`v12 < s1`) reserve slots as the title's compute programs do on an LDS counter: the
/// ballot's count (`s_bcnt1`) goes into the first lane's `ds_add_rtn_u32` on dword 1, every lane
/// takes the base it returned (`v_readfirstlane`) plus its rank in the ballot (`v_mbcnt`), and
/// stores LDS dword 0 there. `total_as_data`: the count added to the slot as well.
/// (`vfx_triangleClip:CS_CollectTriangles_Meshlets` 0x3970-0x3c08.)
fn lds_idiom_program(total_as_data: bool) -> NativeProgram {
    let mut body = vec![
        0x7E14_0280, // v_mov_b32 v10, 0
        0x7E18_0300, // v_mov_b32 v12, v0
        0xBE8C_047E, // s_mov_b64 s[12:13], exec
        0x7DA8_0000, // v_cmpx_gt_u32 exec, s0, v0
        0,           // s_cbranch_execz past the loop
    ];
    let mut inner = vec![
        0x7D88_1801, // v_cmp_gt_u32 vcc, s1, v12
        0x878E_7E6A, // s_and_b64 s[14:15], vcc, exec
        0xBE90_100E, // s_bcnt1_i32_b64 s16, s[14:15]
        0xD765_0004,
        0x0001_000E, // v_mbcnt_lo_u32_b32 v4, s14, 0
        0xD766_0004,
        0x0002_080F, // v_mbcnt_hi_u32_b32 v4, s15, v4
        0xBE91_147E, // s_ff1_i32_b64 s17, exec
        0xD765_0005,
        0x0001_00C1, // v_mbcnt_lo_u32_b32 v5, -1, 0
        0xD766_0005,
        0x0002_0AC1, // v_mbcnt_hi_u32_b32 v5, -1, v5
        0xBE92_047E, // s_mov_b64 s[18:19], exec
        0x7DA4_0A11, // v_cmpx_eq_u32 exec, s17, v5
        0x7E0C_0210, // v_mov_b32 v6, s16
        0x7E0E_0284, // v_mov_b32 v7, 4
    ];
    inner.extend(ds_at(DS_ADD_RTN_U32, 8, 7, 6, 0)); // ds_add_rtn_u32 v8, v7, v6
    inner.extend([
        0xBEFE_0412, // s_mov_b64 exec, s[18:19]
        0x7E28_0508, // v_readfirstlane_b32 s20, v8
        0x4A12_0814, // v_add_nc_u32 v9, s20, v4
    ]);
    if total_as_data {
        inner.push(0x4A12_1210); // v_add_nc_u32 v9, s16, v9
    }
    inner.extend(ds_at(DS_READ_B32, 3, 10, 0, 0)); // ds_read_b32 v3, v10
    inner.extend([
        0x3402_1282, // v_lshlrev_b32 v1, 2, v9
        0xE070_1000,
        0x8002_0301, // buffer_store_dword v3, v1, s[8:11], 0 offen
    ]);
    // (the latch a block of its own, as in the title's loop)
    inner.extend(scalar_skip(&[0x7E04_0281])); // v_mov_b32 v2, 1 unless s2
    inner.extend([
        0x4A18_1803, // v_add_nc_u32 v12, s3, v12
        0x7DA8_1800, // v_cmpx_gt_u32 exec, s0, v12
    ]);
    // s_cbranch_execnz back to the loop's start
    inner.push(0xBF89_0000 | (-(inner.len() as i32 + 1) as u32 & 0xFFFF));
    let at = body.len() - 1;
    body[at] = 0xBF88_0000 | inner.len() as u32;
    body.extend(inner);
    body.push(0xBEFE_040C); // s_mov_b64 exec, s[12:13]
    native_of(&body, 128)
}

/// The allocation idiom on an LDS counter, inside a loop where the two host waves cannot
/// exchange: each host wave reserves its own slots (`with_local_waves`, the form the idiom on a
/// buffer counter already takes). Only for a listed program; a count used as data is not the
/// idiom.
#[test]
fn the_allocation_idiom_on_an_lds_counter_is_exact_per_host_wave_when_listed() {
    let n = lds_idiom_program(false);
    let p = crate::spill::build(&n).expect("build");
    let st = structure::structure(&p).expect("structure");
    let idiom = |listed| {
        let was = super::allow::TEST_ALLOWED.replace(Some(listed));
        let r = lower::wave_local(&p, &st);
        super::allow::TEST_ALLOWED.set(was);
        r
    };
    assert_eq!(idiom(true), Ok(()));
    assert_eq!(idiom(false).map_err(|e| e.1), Err("a count or sum over the wave used as data"));
    assert!(names(&n).contains(&"s_cbranch_execnz"));
    assert_eq!(emitted(&n, true, false).expect("emit"), Some(32));
    assert_eq!(emitted(&n, false, false).expect("emit"), Some(64));
    let p = crate::spill::build(&lds_idiom_program(true)).expect("build");
    let st = structure::structure(&p).expect("structure");
    let was = super::allow::TEST_ALLOWED.replace(Some(true));
    let r = lower::wave_local(&p, &st);
    super::allow::TEST_ALLOWED.set(was);
    assert_eq!(r.map_err(|e| e.1), Err("a count or sum over the wave used as data"));
}

/// The idiom's slots, 64 lanes against two host waves of 32 (a model of what the form does):
/// every lane of the ballot gets a slot, no slot twice, the same slots and the same counter in
/// any order of the host waves' reservations, only which lane has which may differ.
#[test]
fn the_idiom_in_two_halves_gives_the_same_slots_as_one_wave_of_64() {
    // lane t of the console wave is in the ballot when its bit of `ballot` is set
    let reserve = |counter: &mut u32, lanes: &[(usize, bool)]| -> Vec<(usize, u32)> {
        let count = lanes.iter().filter(|l| l.1).count() as u32;
        let base = *counter;
        *counter += count;
        let mut rank = 0;
        let mut out = Vec::new();
        for &(lane, on) in lanes {
            if on {
                out.push((lane, base + rank));
                rank += 1;
            }
        }
        out
    };
    for (seed, start) in [(0x9E37_79B9_7F4A_7C15u64, 0u32), (0xFFFF_0000_0000_FFFF, 7), (0, 3), (u64::MAX, 100)] {
        let lanes: Vec<(usize, bool)> = (0..64).map(|t| (t, seed >> t & 1 == 1)).collect();
        let mut one = start;
        let console = reserve(&mut one, &lanes);
        for upper_first in [false, true] {
            let mut two = start;
            let (lo, hi) = lanes.split_at(32);
            let mut split = if upper_first {
                [reserve(&mut two, hi), reserve(&mut two, lo)].concat()
            } else {
                [reserve(&mut two, lo), reserve(&mut two, hi)].concat()
            };
            assert_eq!(one, two, "the counter");
            split.sort_unstable();
            let lanes = |s: &[(usize, u32)]| s.iter().map(|s| s.0).collect::<Vec<_>>();
            assert_eq!(lanes(&split), lanes(&console));
            let mut a: Vec<u32> = console.iter().map(|s| s.1).collect();
            let mut b: Vec<u32> = split.iter().map(|s| s.1).collect();
            a.sort_unstable();
            b.sort_unstable();
            assert_eq!(a, b, "the slots");
            if !upper_first {
                // lower half first: lane for lane as on the console
                assert_eq!(split, console);
            }
        }
    }
}

/// One console wave (64 threads, `GpuParticleUpdate:CS_Visibility`'s shape): every lane clears
/// LDS dwords 0..3; thread 0 (`v0 == 0`) reads dword 1, adds one and writes dword 2; every lane
/// reads dword 2 and, unless it is 0 (a branch on VCC, which the console takes when some lane's
/// bit is set: here every lane's is the same), reads dword 0 and adds one to dword 3 with
/// `ds_add_rtn_u32`; every lane stores what it got. `same`: the branch's read is of dword 3,
/// the counter itself.
fn visibility_program(same: bool) -> NativeProgram {
    let mut body = vec![
        0x7D84_0080, // v_cmp_eq_u32 vcc, 0, v0
        0xBE8E_046A, // s_mov_b64 s[14:15], vcc
        0x7E12_0280, // v_mov_b32 v9, 0
        0x7E04_0281, // v_mov_b32 v2, 1
    ];
    for k in 0..4 {
        body.extend(ds_at(DS_WRITE_B32, 0, 9, 9, 4 * k)); // ds_write_b32 v9, v9 offset:4k
    }
    let one: Vec<u32> = [
        ds_at(DS_READ_B32, 3, 9, 0, 4).to_vec(), // ds_read_b32 v3, v9 offset:4
        scalar_skip(&[0x4A06_0681]),            // v_add_nc_u32 v3, 1, v3 unless s2
        ds_at(DS_WRITE_B32, 0, 9, 3, 8).to_vec(), // ds_write_b32 v9, v3 offset:8
    ]
    .concat();
    // s_and_saveexec_b64 s[12:13], s[14:15]; s_cbranch_execz past it
    body.extend([0xBE8C_240E, 0xBF88_0000 | one.len() as u32]);
    body.extend(one);
    body.push(0xBEFE_040C); // s_mov_b64 exec, s[12:13]
    body.extend(ds_at(DS_READ_B32, 1, 9, 0, 8)); // ds_read_b32 v1, v9 offset:8
    let skipped: Vec<u32> = [
        ds_at(DS_READ_B32, 6, 9, 0, if same { 12 } else { 0 }).to_vec(), // ds_read_b32 v6, v9
        ds_at(DS_ADD_RTN_U32, 4, 9, 2, 12).to_vec(),                     // ds_add_rtn_u32 v4, v9, v2 offset:12
        scalar_skip(&[0x4A0A_0906]), // v_add_nc_u32 v5, v6, v4 unless s2
    ]
    .concat();
    body.extend([
        0x7E0A_0280, // v_mov_b32 v5, 0
        0x7D84_0280, // v_cmp_eq_u32 vcc, 0, v1
        0x87EA_6A7E, // s_and_b64 vcc, exec, vcc
        0xBF87_0000 | skipped.len() as u32, // s_cbranch_vccnz past it
    ]);
    body.extend(skipped);
    body.extend(&STORE_V5_AT_LANE[..7]);
    native(&body)
}

/// Listed, `GpuParticleUpdate:CS_Visibility`'s shape runs in waves of 32: its thread-0 region
/// becomes code every lane runs (each LDS access a meeting of the host waves), and the branch
/// on VCC holds a read of another dword than its atomic's. Not listed, or with the read of
/// the counter, 64 lanes.
#[test]
fn the_particle_visibility_shape_runs_in_waves_of_32_when_listed() {
    let n = visibility_program(false);
    assert!(names(&n).contains(&"s_cbranch_vccnz") && names(&n).contains(&"ds_add_rtn_u32"));
    assert_eq!(emitted(&n, true, false).expect("emit"), Some(32));
    assert_eq!(emitted(&n, false, false).expect("emit"), Some(64));
    assert_eq!(emitted(&visibility_program(true), false, false).expect("emit"), Some(64));
}

/// One console wave, a loop on s20 (left at s1, or on the time with `timed`) whose lanes also
/// leave one by one (`v_cmp_ge_u32 vcc, s20, v0`; `s_andn2_b64` of the lanes still going and
/// `s_cbranch_scc0` out when none is: the volumetrics' slice loop), a wave OR in every round.
fn lanes_leaving_loop(timed: bool) -> NativeProgram {
    let mut body = vec![
        0xBE94_0380, // s_mov_b32 s20, 0
        0xBE96_047E, // s_mov_b64 s[22:23], exec
        0x7E0A_0281, // v_mov_b32 v5, 1
        0x2C0C_0081, // v_lshrrev_b32 v6, 1, v0
        0x340E_0B06, // v_lshlrev_b32 v7, v6, v5
    ];
    if timed {
        body.extend([0xF490_0600, 0]); // s_memtime s[24:25]
    }
    let mut round: Vec<u32> = super::wave::WAVE_OR_V7_TO_S7.to_vec();
    round.extend([
        0x7E04_0207, // v_mov_b32 v2, s7
        0x3402_0082, // v_lshlrev_b32 v1, 2, v0
        0xE070_1000,
        0x8002_0201, // buffer_store_dword v2, v1, s[8:11], 0 offen
        0x7D8C_0014, // v_cmp_ge_u32 vcc, s20, v0
        0x8A96_6A16, // s_andn2_b64 s[22:23], s[22:23], vcc
        0xBF84_0004, // s_cbranch_scc0 out of the loop
        0xBEFE_0416, // s_mov_b64 exec, s[22:23]
        0x8114_8114, // s_add_i32 s20, s20, 1
        if timed { 0xBF06_1814 } else { 0xBF06_0114 }, // s_cmp_eq_u32 s20, s24 / s1
    ]);
    round.push(0xBF84_0000 | (-(round.len() as i32 + 1) as u32 & 0xFFFF)); // s_cbranch_scc0 back
    body.extend(round);
    native(&body)
}

/// A loop's exit test taken wave-wide (`<hash>:exits`): both host waves leave in the same
/// round when its other exit tests read values both hold, else it is refused; a plain listing
/// refuses a loop's own branch as before; `<hash>:loops` asks nothing.
#[test]
fn a_loops_exit_test_is_taken_wave_wide_only_with_exits_and_shared_exits() {
    // (the lanes leave the loop at its first block: a listed program's lane loops are taken as
    // `VICTORY_WAVE_LANE_LOOPS=1` takes them, with the switch or without)
    for lanes in [true, false] {
        let was = (lower::TEST_LANE_LOOPS.replace(Some(lanes)), super::allow::TEST_ALLOWED.replace(Some(true)));
        loop_exits_with_exits_and_shared_exits();
        lower::TEST_LANE_LOOPS.set(was.0);
        super::allow::TEST_ALLOWED.set(was.1);
    }
}

fn loop_exits_with_exits_and_shared_exits() {
    let widened = |n: &NativeProgram, no_loops: bool, latch: bool| {
        let bytes = crate::dxbc::build(&[]);
        let c = crate::Container::parse(&bytes).expect("container");
        let p = crate::spill::build(n).expect("build");
        let was = lower::TEST_HOST_WAVE.replace(Some(32));
        let r = super::widen(&c, n, &p, false, no_loops, latch);
        lower::TEST_HOST_WAVE.set(was);
        r.map(|r| r.1).map_err(|e| match e {
            ShaderError::Unsupported { what, .. } => what,
            e => panic!("{e}"),
        })
    };
    let n = lanes_leaving_loop(false);
    assert!(names(&n).contains(&"s_andn2_b64"));
    // `<hash>:exits`
    assert_eq!(widened(&n, false, true), Ok(Some(32)));
    assert_eq!(emitted(&n, true, true).expect("emit"), Some(32));
    // listed plainly
    assert_eq!(
        widened(&n, true, true),
        Err("a loop's branch taken wave-wide (VICTORY_WAVE_WIDE=1, <hash>:exits or <hash>:loops)")
    );
    // left on the time as well: one host wave could go round once more than the other
    let timed = lanes_leaving_loop(true);
    assert!(names(&timed).contains(&"s_memtime"));
    assert_eq!(
        widened(&timed, false, true),
        Err("a wave-wide branch in a loop left on a value the host waves may not share (VICTORY_WAVE_LATCH=0 or <hash>:loops)")
    );
    // (`<hash>:loops` does not ask: the lowering's own refusal of the time is what is left)
    assert_eq!(widened(&timed, false, false), Err("a scalar memory read as data"));
}

/// A loop whose lanes leave one by one at its first block (one block from its start to that
/// branch): only some lanes run that block after the first round, so a wave OR there is no
/// code every lane runs with `VICTORY_WAVE_LANE_LOOPS=1`, or in a program `VICTORY_WAVE32_ALLOW`
/// lists. (Off, as by default for the others, it is: the two host waves exchange in a loop they
/// may leave in different rounds.)
#[test]
fn a_loop_left_lane_by_lane_at_its_first_block_is_not_code_every_lane_runs() {
    let p = crate::spill::build(&lanes_leaving_loop(false)).expect("build");
    let st = structure::structure(&p).expect("structure");
    let or = (0..p.blocks.len())
        .find(|&b| p.blocks[b].insts.iter().any(|i| i.name() == "v_permlanex16_b32"))
        .expect("the wave OR's block");
    for on in [true, false] {
        let was = lower::TEST_LANE_LOOPS.replace(Some(on));
        let all = lower::all_lane_blocks(&st).expect("all-lane blocks");
        // (a program `VICTORY_WAVE32_ALLOW` lists: never all-lane, whatever the switch)
        let listed = super::allow::TEST_ALLOWED.replace(Some(true));
        let all_listed = lower::all_lane_blocks(&st).expect("all-lane blocks");
        super::allow::TEST_ALLOWED.set(listed);
        lower::TEST_LANE_LOOPS.set(was);
        assert!(all[0] && all[or] != on, "{on}: {all:?}");
        assert!(all_listed[0] && !all_listed[or], "{on}: {all_listed:?}");
    }
}

/// Two console waves (128 threads); in a branch of the threads below s0 (its join gone, as
/// `ir::without_skips` leaves it, with `narrow`): `v7` is 0, then 16 in the lanes below s1 only
/// (`narrow`, an `s_and_saveexec_b64` with no skip) or in all of them; every lane adds one to
/// dword `v7` (`ds_add_u32`) and reads dword 0. With `narrow` the lanes at or above s1 add to
/// dword 0, which the read can see: another host wave's adds could land after it.
fn narrowed_address_program(narrow: bool) -> NativeProgram {
    let mut body = vec![
        0x7E04_0281, // v_mov_b32 v2, 1
        0x7E0A_0280, // v_mov_b32 v5, 0
        0x7D88_0000, // v_cmp_gt_u32 vcc, s0, v0
    ];
    let mut inner = vec![0x7E0E_0280]; // v_mov_b32 v7, 0
    if narrow {
        inner.extend([
            0x7D88_0001, // v_cmp_gt_u32 vcc, s1, v0
            0xBE90_246A, // s_and_saveexec_b64 s[16:17], vcc
            0x7E0E_0290, // v_mov_b32 v7, 16
            0x88FE_107E, // s_or_b64 exec, exec, s[16:17]
        ]);
    } else {
        inner.push(0x7E0E_0290); // v_mov_b32 v7, 16
    }
    inner.extend(ds_at(0x00, 0, 7, 2, 0)); // ds_add_u32 v7, v2
    inner.push(0x7E12_0280); // v_mov_b32 v9, 0
    inner.extend(ds_at(DS_READ_B32, 6, 9, 0, 0)); // ds_read_b32 v6, v9
    inner.extend(scalar_skip(&[0x7E0A_0306])); // v_mov_b32 v5, v6 unless s2
    body.extend(branch(&inner));
    body.extend(&STORE_V5_AT_LANE[..7]);
    native_of(&body, 128)
}

/// An LDS address is a constant only where the instruction that wrote it ran under the access's
/// own EXEC: a `v_mov_b32` under a narrower EXEC leaves the other lanes' old value, so the
/// region's atomics may hit the dword its read sees.
#[test]
fn an_address_written_under_a_narrower_exec_is_no_constant_of_the_access() {
    let n = narrowed_address_program(false);
    assert!(names(&n).contains(&"ds_add_u32"));
    assert_eq!(flag_lowered(&n, true).expect("lower").1, Some(32));
    let narrow = narrowed_address_program(true);
    assert!(names(&narrow).contains(&"s_or_b64"));
    assert_eq!(flag_lowered(&narrow, true).expect("lower").1, Some(64));
}

/// `lds_idiom_program`'s loop with no lane branch around it (every lane starts it), its read's
/// address written in the loop. Listed, the two host waves of a console wave meet before the
/// loop and after it, never in it: the lanes leave it one by one at its latch, and in a group of
/// several console waves each host wave goes round as often as its own lanes need.
#[test]
fn a_lane_loops_latch_gets_no_group_barrier() {
    let mut body = vec![
        0x7E18_0300, // v_mov_b32 v12, v0
        0xBE8C_047E, // s_mov_b64 s[12:13], exec
    ];
    let n = lds_idiom_program(false);
    // the loop of `lds_idiom_program` with `v_mov_b32 v10, 0` at its start: from its
    // `v_cmp_gt_u32 vcc, s1, v12` to its `s_cbranch_execnz`
    let words: Vec<u32> = n.code.chunks(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
    let start = words.iter().position(|&w| w == 0x7D88_1801).expect("the loop");
    let end = words.iter().position(|&w| w >> 16 == 0xBF89).expect("its latch");
    let mut inner = vec![0x7E14_0280]; // v_mov_b32 v10, 0
    inner.extend(&words[start..end]);
    inner.push(0xBF89_0000 | (-(inner.len() as i32 + 1) as u32 & 0xFFFF)); // s_cbranch_execnz
    body.extend(inner);
    body.push(0xBEFE_040C); // s_mov_b64 exec, s[12:13]
    let n = native_of(&body, 128);
    assert!(names(&n).contains(&"s_cbranch_execnz") && !names(&n).contains(&"s_cbranch_execz"));
    for lanes in [false, true] {
        let was = lower::TEST_LANE_LOOPS.replace(Some(lanes));
        lower::TEST_BARRIERS.set(None);
        let wave = emitted(&n, true, false).expect("emit");
        let places = lower::TEST_BARRIERS.take();
        lower::TEST_LANE_LOOPS.set(was);
        assert_eq!(wave, Some(32), "{lanes}");
        let places = places.expect("lowered for waves of 32");
        assert!(places.iter().any(|p| p.1 == "meet"), "{places:?}");
        // (every group barrier where every thread runs it once)
        assert!(places.iter().all(|p| p.3.is_empty()), "{lanes}: {places:?}");
    }
}
