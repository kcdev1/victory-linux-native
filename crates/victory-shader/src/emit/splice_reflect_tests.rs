//! The reflections' ray tracers (`splice::REFLECT_RAYS`,
//! `splice::REFLECT_RAYS_TWIN`), left as they are, on the title's own
//! containers: `VICTORY_REFLECT_RAYS_CONTAINER=<file>`
//! (`6d7fe7745ab9c6d8.compute`) and `VICTORY_REFLECT_RAYS_TWIN_CONTAINER`
//! (`41d9434155880e8a.compute`); each test is skipped without its file.
//!
//! What is checked is what keeps them from being spliced (the module notes
//! of `splice` say it in full): the alpha test inside their near loops, a
//! texture sampled in a loop over the lanes' descriptors, and after the
//! loops the hit triangle's vertices read through its node; and that no
//! switch changes their translation.

use super::{lower, native, translate};
use crate::gfx10::{self, Instruction};
use crate::splice::{self, TEST_ALPHA_GATHER, TEST_IC_GATHER, TEST_IC_SHADOW, TEST_PRIMARY_GATHER, TEST_PROBES};

/// One program of the family, as decoded.
struct Decoded {
    switch: &'static str,
    hash: &'static str,
    /// The node tests (`image_bvh64_intersect_ray`), one a loop.
    loops: &'static [usize],
    /// The alpha test's sample (`image_sample_l`), one a near loop.
    samples: &'static [usize],
    /// The post-blocks forming the hit's geometric normal: the instruction
    /// moving the vertex slot table `0x43312210` into an SGPR.
    normals: &'static [usize],
}

const RAYS: Decoded = Decoded {
    switch: "VICTORY_REFLECT_RAYS_CONTAINER",
    hash: splice::REFLECT_RAYS,
    loops: &[0xdf4, 0x278c, 0x3a84, 0x5324, 0x6504, 0x7c34, 0xa5a4],
    samples: &[0x1a30, 0x3500, 0x4538, 0x5df8, 0x7150, 0x8700],
    normals: &[0x1dc8, 0x4968, 0x7554, 0x8bb4],
};

const TWIN: Decoded = Decoded {
    switch: "VICTORY_REFLECT_RAYS_TWIN_CONTAINER",
    hash: splice::REFLECT_RAYS_TWIN,
    loops: &[0xd9c, 0x255c, 0x4f8c],
    samples: &[0x1b40, 0x3060],
    normals: &[0x1f0c, 0x35c8],
};

/// The vertex slot table: for triangle `k` of a node, which of its five
/// vertices are the triangle's (`crate::bvh`).
const SLOTS: u32 = 0x4331_2210;

fn container(d: &Decoded) -> Option<Vec<u8>> {
    let Some(path) = std::env::var_os(d.switch) else {
        eprintln!("{} names no container; skipped", d.switch);
        return None;
    };
    Some(std::fs::read(path).unwrap())
}

fn decoded(bytes: &[u8]) -> Vec<Instruction> {
    gfx10::decode(&native(bytes).patched_code()).unwrap()
}

fn at(list: &[Instruction], offset: usize) -> usize {
    list.binary_search_by_key(&offset, |i| i.offset).unwrap_or_else(|_| panic!("no instruction at {offset:#x}"))
}

fn named(list: &[Instruction], offset: usize) -> &'static str {
    list[at(list, offset)].name().unwrap_or("")
}

/// Each loop's node test where the decode has it and no other; each near
/// loop but the far field's samples the material's texture (alpha) after
/// its node test and before the next loop, inside a loop over the lanes'
/// descriptors (`v_readfirstlane_b32`, the descriptor's load, the sample,
/// `s_andn2_wrexec_b32`, back while lanes are left).
fn the_alpha_test_is_in_the_loops(d: &Decoded) {
    let Some(bytes) = container(d) else { return };
    let list = decoded(&bytes);
    let tests: Vec<usize> =
        list.iter().filter(|i| i.name().is_some_and(|n| n.starts_with("image_bvh"))).map(|i| i.offset).collect();
    assert_eq!(tests, d.loops);
    for &o in d.loops {
        assert_eq!(named(&list, o), "image_bvh64_intersect_ray");
    }
    assert_eq!(d.samples.len(), d.loops.len() - 1);
    for (k, &o) in d.samples.iter().enumerate() {
        assert_eq!(named(&list, o), "image_sample_l", "{o:#x}");
        assert!(d.loops[k] < o && o < d.loops[k + 1], "{o:#x}");
        let n = at(&list, o);
        let before: Vec<&str> = list[n - 8..n].iter().filter_map(|i| i.name()).collect();
        assert!(before.contains(&"v_readfirstlane_b32") && before.contains(&"s_load_dwordx8"), "{o:#x}: {before:?}");
        let after: Vec<&str> = list[n + 1..n + 3].iter().filter_map(|i| i.name()).collect();
        assert_eq!(after, ["s_andn2_wrexec_b32", "s_cbranch_execnz"], "{o:#x}");
    }
}

/// Each normal's post-block (one a near loop or pair of loops) loads the
/// three vertices of the hit triangle through its node (three
/// `global_load_dwordx3` after the slot table), normalises both edges and
/// their cross product (three `v_rsq_f32`) and turns it by an orientation
/// from the program's own constants (`s_getpc_b64`): a ray query gives no
/// triangle's vertices.
fn the_hit_normal_reads_the_triangle_node(d: &Decoded) {
    let Some(bytes) = container(d) else { return };
    let list = decoded(&bytes);
    let slots: Vec<usize> = list
        .iter()
        .filter(|i| i.name() == Some("s_mov_b32") && i.words.contains(&SLOTS))
        .map(|i| i.offset)
        .collect();
    assert_eq!(slots, d.normals);
    for &o in d.normals {
        let n = at(&list, o);
        let next: Vec<&str> = list[n..n + 140].iter().filter_map(|i| i.name()).collect();
        let count = |name: &str| next.iter().filter(|&&x| x == name).count();
        assert_eq!(count("global_load_dwordx3"), 3, "{o:#x}");
        assert_eq!(count("v_rsq_f32"), 3, "{o:#x}");
        assert!(count("s_getpc_b64") >= 1, "{o:#x}");
        let first_load = next.iter().position(|&x| x == "global_load_dwordx3").unwrap();
        let first_rsq = next.iter().position(|&x| x == "v_rsq_f32").unwrap();
        assert!(first_load < first_rsq, "{o:#x}");
    }
}

/// With every splice switch on, the program is translated as with none:
/// it is no spliced program's, so nothing of it is replaced.
fn no_switch_changes_it(d: &Decoded) {
    let Some(bytes) = container(d) else { return };
    let hash = u64::from_str_radix(d.hash, 16).unwrap();
    let cells = [&TEST_PROBES, &TEST_IC_SHADOW, &TEST_IC_GATHER, &TEST_PRIMARY_GATHER, &TEST_ALPHA_GATHER];
    let more = [
        &splice::TEST_REFLECT_SHADOWS,
        &splice::lamps::TEST_SHADOWS,
        &splice::lamps::TEST_LASER,
        &splice::sun::TEST_TRACE,
    ];
    let wave = lower::TEST_HOST_WAVE.replace(Some(32));
    let run = |on: bool| {
        let was: Vec<Option<bool>> = cells.iter().chain(&more).map(|c| c.replace(Some(on))).collect();
        assert!(splice::spliced(hash).is_none() && splice::spliced_named(d.hash).is_none());
        let r = translate(&bytes);
        for (c, w) in cells.iter().chain(&more).zip(was) {
            c.set(w);
        }
        r.unwrap()
    };
    let unset = run(false);
    let every = run(true);
    lower::TEST_HOST_WAVE.set(wave);
    assert_eq!(every.dxil, unset.dxil);
    assert_eq!(every.root_srvs, unset.root_srvs);
}

/// The SGPR codes an instruction reads (`Sop` and VALU sources; one code a
/// dword) and the one it writes first (`Sop`, VALU and `Smem`
/// destinations).
fn scalars(i: &Instruction) -> (Vec<u8>, Option<u8>) {
    use crate::gfx10::{Fields, Operand};
    let codes = |o: &Operand| match *o {
        Operand::Scalar { code, dwords } => (code..code + dwords).collect(),
        _ => Vec::new(),
    };
    match &i.fields(false) {
        Fields::Sop { dst, src, .. } => {
            (src.iter().flat_map(codes).collect(), dst.as_ref().and_then(|d| codes(d).first().copied()))
        }
        Fields::Valu(v) => (v.src.iter().flat_map(codes).collect(), v.dst.as_ref().and_then(|d| codes(d).first().copied())),
        Fields::Smem { data, .. } => (Vec::new(), data.as_ref().and_then(|d| codes(d).first().copied())),
        _ => (Vec::new(), None),
    }
}

/// What makes the alpha test the console's only where the lanes at it
/// agree (the module notes of `splice`, and the host's check per
/// dispatch): of the `v_readfirstlane_b32` before each sample, ten are the
/// heads of per-lane descriptor loops (`v_cmpx_eq_u32 exec, s, v` next,
/// `s_andn2_wrexec_b32` and `s_cbranch_execnz` back), and the others are
/// read once for the wave with no loop: in the tracer one, the vertex
/// buffer's view (`t339[m]` dword 4 times 32, `s_load_dwordx4` from the
/// heap next); in the twin seven (that one, the meshlet header's place and
/// the vertex header's fields). And two of the loops over the texture's
/// descriptor (`s_load_dwordx8`) leave a scalar that the code after them
/// reads: `s_bfe_u32` of its dword 2 bits 14-29 (the height less 1) and of
/// its dword 3 bits 12-15 (the base level), written in each turn of the
/// loop, so that after it every lane reads the LAST turn's: the texture of
/// the lanes the loop took last.
fn the_alpha_test_reads_values_for_the_wave(d: &Decoded, wave_reads: usize) {
    let Some(bytes) = container(d) else { return };
    let list = decoded(&bytes);
    let name = |i: &Instruction| i.name().unwrap_or("");
    for &sample in d.samples {
        let s = at(&list, sample);
        // The alpha test's (no other within 0x580 bytes before its sample).
        let heads: Vec<usize> = (0..=s)
            .filter(|&n| list[n].offset + 0x580 > sample && name(&list[n]) == "v_readfirstlane_b32")
            .collect();
        let next = |n: usize| (n + 1..).find(|&k| name(&list[k]) != "s_nop").unwrap();
        let once: Vec<usize> = heads.iter().copied().filter(|&n| name(&list[next(n)]) != "v_cmpx_eq_u32").collect();
        assert_eq!((heads.len() - once.len(), once.len()), (10, wave_reads), "{sample:#x}");
        let views: Vec<usize> =
            once.iter().copied().filter(|&o| (o + 1..o + 5).any(|k| name(&list[k]) == "s_load_dwordx4")).collect();
        assert_eq!(views.len(), 1, "{sample:#x}");
        let o = views[0];
        let (_, wave) = scalars(&list[o]);
        let load = (o + 1..o + 5).find(|&k| name(&list[k]) == "s_load_dwordx4").unwrap();
        let crate::gfx10::Fields::Smem { soffset: crate::gfx10::Operand::Scalar { code, .. }, .. } = list[load].fields(false) else {
            panic!("{sample:#x}")
        };
        assert_eq!(Some(code), wave, "{sample:#x}");
        let base = |n: usize| match list[n].fields(false) {
            crate::gfx10::Fields::Smem { data: Some(crate::gfx10::Operand::Scalar { code, .. }), .. } => code,
            _ => panic!("{sample:#x}"),
        };
        // The loops: each head's body to its back edge.
        let mut leaking = Vec::new();
        for &h in heads.iter().filter(|&&n| !once.contains(&n)) {
            let back = (h..).find(|&k| name(&list[k]) == "s_cbranch_execnz").unwrap();
            assert_eq!(name(&list[back - 1]), "s_andn2_wrexec_b32", "{:#x}", list[h].offset);
            let wide = (h..back).find(|&k| name(&list[k]) == "s_load_dwordx8").map(base);
            for k in h + 1..back {
                let (_, Some(dst)) = scalars(&list[k]) else { continue };
                if name(&list[k]) != "s_bfe_u32" {
                    continue;
                }
                // The first instruction after the loop that reads or writes it reads it.
                let after = (back + 1..s).find(|&j| {
                    let (reads, writes) = scalars(&list[j]);
                    reads.contains(&dst) || writes == Some(dst)
                });
                if after.is_some_and(|j| scalars(&list[j]).0.contains(&dst)) {
                    let base = wide.unwrap_or_else(|| panic!("{:#x}", list[k].offset));
                    leaking.push((list[k].words.get(1).copied(), scalars(&list[k]).0[0] - base));
                }
            }
        }
        // dword 2's bits 14-29 and dword 3's bits 12-15 of the descriptor.
        assert_eq!(leaking, [(Some(0x0010_000e), 2), (Some(0x0004_000c), 3)], "{sample:#x}");
    }
}

#[test]
fn the_reflection_tracers_alpha_test_reads_values_for_the_wave() {
    the_alpha_test_reads_values_for_the_wave(&RAYS, 1);
    the_alpha_test_reads_values_for_the_wave(&TWIN, 7);
}

#[test]
fn the_reflection_tracers_alpha_test_is_in_the_loops() {
    the_alpha_test_is_in_the_loops(&RAYS);
    the_alpha_test_is_in_the_loops(&TWIN);
}

#[test]
fn the_reflection_tracers_hit_normal_reads_the_triangle_node() {
    the_hit_normal_reads_the_triangle_node(&RAYS);
    the_hit_normal_reads_the_triangle_node(&TWIN);
}

#[test]
fn no_switch_changes_the_reflection_tracers() {
    no_switch_changes_it(&RAYS);
    no_switch_changes_it(&TWIN);
}
