//! The particle collision tracer (`crate::splice::particles`): not
//! spliced; what its notes say a splice would need, checked on the title's
//! own container `VICTORY_PARTICLES_CONTAINER=<file>` (`caf96a3229145fa6`,
//! as `VICTORY_DUMP_MATCH` writes it); skipped without it.

use super::{lower, translate};
use crate::gfx10::{self, Fields, Instruction};
use crate::splice::particles::{
    ALPHA_BOUND, ALPHA_SAMPLE, CANDIDATE, COLLISION, DESCRIPTOR_LOOPS, FIRST_LANE_READS, NODE_TEST,
};
use crate::splice::{self, TEST_PROBES, lamps, sun};

fn container() -> Option<Vec<u8>> {
    let Some(path) = std::env::var_os("VICTORY_PARTICLES_CONTAINER") else {
        eprintln!("VICTORY_PARTICLES_CONTAINER names no container; skipped");
        return None;
    };
    Some(std::fs::read(path).unwrap())
}

fn code(bytes: &[u8]) -> Vec<Instruction> {
    let c = crate::Container::parse(bytes).unwrap();
    let dxil = c.part(crate::FourCC::DXIL).unwrap();
    let mut programs = crate::native_programs(dxil.data).unwrap();
    let native = crate::native::translated_program(&mut programs).unwrap().clone();
    gfx10::decode(&native.patched_code()).unwrap()
}

/// A branch's target.
fn target(i: &Instruction) -> usize {
    let next = i.offset + 4 * i.words.len();
    (next as i64 + 4 * i64::from(i.words[0] as u16 as i16)) as usize
}

/// No switch splices it: with every family's switch on, the program
/// translates as with none.
#[test]
fn no_switch_splices_the_particle_tracer() {
    let hash = u64::from_str_radix(COLLISION, 16).unwrap();
    let was = (
        TEST_PROBES.get(),
        lamps::TEST_SHADOWS.get(),
        lamps::TEST_LASER.get(),
        sun::TEST_TRACE.get(),
    );
    let all = |on: bool| {
        TEST_PROBES.set(Some(on));
        lamps::TEST_SHADOWS.set(Some(on));
        lamps::TEST_LASER.set(Some(on));
        sun::TEST_TRACE.set(Some(on));
    };
    all(true);
    assert!(splice::spliced(hash).is_none() && splice::spliced_named(COLLISION).is_none());
    assert!(!splice::PROGRAMS.iter().any(|s| s.hash == COLLISION));
    if let Some(bytes) = container() {
        let wave = lower::TEST_HOST_WAVE.replace(Some(32));
        let on = translate(&bytes).map(|h| h.dxil).map_err(|e| e.to_string());
        all(false);
        let off = translate(&bytes).map(|h| h.dxil).map_err(|e| e.to_string());
        lower::TEST_HOST_WAVE.set(wave);
        assert!(on == off, "the switches change the particle tracer");
    }
    TEST_PROBES.set(was.0);
    lamps::TEST_SHADOWS.set(was.1);
    lamps::TEST_LASER.set(was.2);
    sun::TEST_TRACE.set(was.3);
}

/// The walk is the template's on the 64-bit node test, in a wave64
/// program; its candidate code reads three values from the first lane
/// outside any descriptor loop, has ten descriptor loops and branches of
/// its own, and tests the texture's alpha against the material's dword 21.
#[test]
fn the_particle_walk_is_as_its_notes_say() {
    let Some(bytes) = container() else { return };
    let list = code(&bytes);
    let named = |o: usize| list.iter().find(|i| i.offset == o).and_then(|i| i.name()).unwrap_or("");
    // One node test, the 64-bit one; EXEC in pairs.
    let tests: Vec<(usize, &str)> = list
        .iter()
        .filter(|i| i.name().is_some_and(|n| n.starts_with("image_bvh")))
        .map(|i| (i.offset, i.name().unwrap()))
        .collect();
    assert_eq!(tests, [(NODE_TEST, "image_bvh64_intersect_ray")]);
    let count = |name: &str| list.iter().filter(|i| i.name() == Some(name)).count();
    assert!(count("s_and_saveexec_b64") > 0 && count("s_and_saveexec_b32") == 0, "not a wave64 program");
    // The candidate code's first-lane reads: in a descriptor loop (a
    // backward `s_cbranch_execnz` to it, with `v_cmpx_eq_u32` after it) or
    // not.
    let inside = |i: &&Instruction| (CANDIDATE.0..=CANDIDATE.1).contains(&i.offset);
    let candidate: Vec<&Instruction> = list.iter().filter(inside).collect();
    let back: Vec<usize> = candidate
        .iter()
        .filter(|i| i.name() == Some("s_cbranch_execnz") && target(i) < i.offset)
        .map(|i| target(i))
        .collect();
    let (mut looped, mut bare) = (Vec::new(), Vec::new());
    for (n, i) in candidate.iter().enumerate() {
        if i.name() != Some("v_readfirstlane_b32") {
            continue;
        }
        if back.contains(&i.offset) {
            assert_eq!(candidate[n + 1].name(), Some("v_cmpx_eq_u32"), "{:#x}", i.offset);
            looped.push(i.offset);
        } else {
            bare.push(i.offset);
        }
    }
    assert_eq!(looped, DESCRIPTOR_LOOPS);
    assert_eq!(bare, FIRST_LANE_READS);
    // (no loop holds a bare read: each loop is its read, the test, one
    // load or sample and the branch back)
    for &o in &FIRST_LANE_READS {
        assert!(!candidate.iter().any(|i| i.name() == Some("s_cbranch_execnz") && target(i) < o && o < i.offset));
    }
    // Its own branches: the choices of the vertex format and the loads
    // through node addresses under a lane condition.
    let saves: Vec<usize> =
        candidate.iter().filter(|i| i.name() == Some("s_and_saveexec_b64")).map(|i| i.offset).collect();
    assert_eq!(saves, [0x2a30, 0x2af0, 0x2e48, 0x2e94, 0x2ee4]);
    // The alpha test: the sample of one channel at a level, against dword 21.
    assert_eq!(named(ALPHA_SAMPLE), "image_sample_l");
    let bound = list.iter().find(|i| i.offset == ALPHA_BOUND).unwrap();
    assert_eq!(bound.name(), Some("buffer_load_dword"));
    let Fields::Buffer { offset, idxen, .. } = bound.fields(false) else { panic!("not a buffer load") };
    assert_eq!((offset, idxen), (84, true));
    assert_eq!(named(CANDIDATE.1), "v_cmp_ge_f32");
}
