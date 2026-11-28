//! The irradiance cache's room test, opened for probes the title gave no
//! room (`VICTORY_CACHE_ROOMS=1`, off by default; `victory-gpu`'s
//! `cache_rooms.rs` counts what it opens and what it gives).
//!
//! Grand Theft Auto VI's irradiance cache keeps, per grid cell, a word of
//! the probe it holds: the probe's index (bits 0-16), its room (bits 17-28),
//! bit 29 "inside geometry", bit 31 "exterior". Every pass that reads the
//! cache's light weighs each of the 8 cells around its point by whether the
//! cell's room is the room of what asks: the light mixer
//! (`LightMixOutputCS_Scene_Lights` and `_Scene_Emitters`, the adaptive
//! emissives' intensity among it), `CS_LightMixer_SampleIrradianceCache`,
//! `CS_Primary_Shade` and its Verify, `CS_ShadeAlpha`,
//! `CS_IrradianceCache_Shade` and its Verify, and the probe resolves at
//! their hits. All of them decode the cell's room the same way (the console
//! compiler's code for one source function): `v_bfe_u32 z, e, 17, 12`, then
//! `v_cndmask_b32 z', 0x1ffd, z, (e >> 29 & 4) == 0` (0x1ffd for an
//! exterior cell), and compare `z'` with the asker's room: equal, or for the
//! asker's wildcards 0x1ffe (any cell) and 0x1fff (interior or exterior
//! cells, by a flag) against the literals 0 and 0x1ffd.
//!
//! The cell's room is written each frame by `CS_IrradianceCache_
//! InsideGeometryCheck` from a count and a room that only the ray-traced
//! resolves fill: the room of the nearest zoned hit, kept only if more than
//! 31 of the cell's 64 rays hit zoned geometry. With nothing traced (our
//! layer's default: `VICTORY_RT_LEAVE_OUT=resolves` and no structure
//! builder) every cell has room 0, so an interior asker (a room id the
//! title hands out at run time, 0x81 for the diner's phone in ph6) finds
//! no cell at all: the adaptive emissives sit at their floor (2750 x 0.0002
//! for the phone's screen) and every other reader gets no cache light
//! indoors (handoff2 'PROBE GRID READ 2026-11-27 22:40').
//!
//! The rule, by that idiom and not by program: an equality test of a decoded
//! cell room against a register (not a literal: the asker's room) also
//! passes when the cell's room is 0 and the cell is not exterior: a probe
//! with no room counts as the asker's, as the title's own asker wildcard
//! 0x1ffe makes every cell count. `v_cmp_eq` becomes `== || z' == 0`,
//! `v_cmp_ne` `!= && z' != 0`. The class tests against the literals (the
//! 0x1fff asker's interior-or-exterior choice) are left: a cell of room 0
//! stays an exterior-class cell there, as the title encodes it, so an
//! asker of 0x1fff that wants interior cells still finds none
//! (shortcut: not opened; no such asker was seen lit or dark at the phone).
//! A probe with a room the title set (any traced hit with count over 31)
//! is tested as before.
//!
//! The probe's light is not changed: an interior asker gets the light an
//! outdoor asker (room 0) or an exterior-class one (0x1fff) gets from the
//! same probe today, which with nothing traced is the sky the gather's rays
//! all missed into. It is not held to a lower level: the probes are shared
//! by every asker, and the readers normalise their corners' weights
//! (ab619d0b 0x1b64 adds each corner's weight to v19, 0x1b94-0x1ba0 divide
//! the colour by it), so a hold would dim the askers lit today as much as
//! the ones the rule opens, and a weight of ours for the opened corners
//! cancels when all eight are opened (every probe of an interior here).
//! For the adaptive intensity this needs none: only the gathered luminance
//! enters, through the title's log-like curve and its exposure term
//! (w about 913 for the phone from the sky probes at t = 2^-10 by the
//! curve's arithmetic, not measured, against 0.55 at the floor). Readers that add the probe's light linearly
//! (`CS_IrradianceCache_Shade`, `CS_Primary_Shade`, `CS_ShadeAlpha`, the
//! lights `CS_LightMixer_SampleIrradianceCache` feeds) give an interior
//! that light where they gave none (shortcut: the visual risk of this
//! rule, judged by the frames).
//!
//! The decoded room is followed through phis, copies and the writes of
//! other values into its register in other lanes (the console compiler's
//! if/else under EXEC: the 0x1fff asker's branch writes its weight over
//! the room in its own lanes, the equality test runs in the others); a
//! compare is opened only where structurisation's lane bits of EXEC show
//! no lane runs both it and such a write ([`compares`]). Over the 2,409
//! saved containers (the census test, run in the build sandbox) the rule
//! opens 1,258 compares in 259 programs: the light mixers (Scene_Lights 4,
//! Scene_Emitters 4), `CS_LightMixer_SampleIrradianceCache` 1,
//! `CS_IrradianceCache_Shade` 9 and its Verify 9 and Secondary 6,
//! `CS_Primary_Shade` 6 and its Verify 6, `CS_ShadeAlpha` 4,
//! `CS_ScreenProbe_RayMiss` 4, 198 `CS_RaytracingResolve_*` and 2
//! `CS_DummyResolve` programs, and 49 more not in the names listing; no
//! other kind of program.
//!
//! Not with `VICTORY_HOST_RT_IC=gather` ([`crate::splice::ic_gather_on`]):
//! there the spliced gather's hits reach the resolves and the title sets
//! real rooms, and a room of 0 means "too few zoned hits" as on the
//! console, which the rule would let through doorways. With
//! `VICTORY_HOST_RT=probes` alone it is applied, and it also opens the
//! probe resolves' cache lookups at their hits (198 programs of the
//! census): a second change to that arm, which the host's startup line
//! names. Whether that mode gives probes real rooms is shown by the
//! census's "a room" count (`victory-gpu`'s `cache_rooms.rs`). The switch
//! is part of the shader cache key (`victory-gpu`'s `shader_cache.rs`).

use std::collections::HashMap;

use crate::gfx10::{Fields, Operand};
use crate::ir::{Program, Reg, Value};
use crate::structure::{Bool, Structured};

/// The decoded room of an exterior cell (bit 31 of the cell's word).
pub const EXTERIOR: u32 = 0x1ffd;
/// The first bit and the width of the room field of a cell's word.
pub const FIELD: (u32, u32) = (17, 12);

/// `VICTORY_CACHE_ROOMS`'s value: on for `1` or `on`, off for unset, empty,
/// `0` or `off`; `Err` for anything else (off then; the host logs it).
pub fn parse(value: Option<&str>) -> Result<bool, String> {
    match value.map(str::trim) {
        None | Some("" | "0" | "off") => Ok(false),
        Some("1" | "on") => Ok(true),
        Some(other) => Err(other.to_owned()),
    }
}

/// Whether the switch asks for the rule (whatever else is set).
pub fn asked() -> bool {
    static ASKED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ASKED.get_or_init(|| parse(std::env::var("VICTORY_CACHE_ROOMS").ok().as_deref()).unwrap_or(false))
}

/// Whether the rule is applied: asked for, and the cache's gather is not
/// spliced onto host rays (see the module).
pub fn on() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_ON.get() {
        return on;
    }
    asked() && !crate::splice::ic_gather_on()
}

#[cfg(test)]
thread_local! {
    static WHY: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    pub(crate) static TEST_ON: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// A compare the rule opens: which of its two operands is the cell's room,
/// and whether it tests equality (else inequality).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Compare {
    pub zone: usize,
    pub equal: bool,
}

/// Inline constant codes of 17 and 12 (128 + n).
const SEVENTEEN: u8 = 128 + 17;
const TWELVE: u8 = 128 + 12;

/// The value an instruction's source `k` reads, if it is a register.
fn read_of(inst: &crate::ir::Inst, op: Operand) -> Option<Value> {
    match op {
        Operand::Vector { reg, dwords: 1 } => inst.read(Reg::V(reg)),
        Operand::Scalar { code, dwords: 1 } => inst.read(Reg::S(code)),
        _ => None,
    }
}

/// The value an instruction writes to its single VGPR destination.
fn vgpr_written(inst: &crate::ir::Inst, dst: Option<Operand>) -> Option<Value> {
    match dst {
        Some(Operand::Vector { reg, dwords: 1 }) => inst.write(Reg::V(reg)),
        _ => None,
    }
}

/// Lanes a vector instruction runs in: its EXEC's lane bit where
/// structurisation knows it ([`Structured::masks`]), with its block's reach
/// and its guard.
type Lanes = (Bool, Option<Bool>, Option<Bool>);

/// Most writes of other values into a room's register (in other lanes)
/// followed per room before it is let go.
const MOST_WRITES: usize = 16;

/// The compares of `p` the rule opens, by (block, instruction): those that
/// test a decoded cell room (see the module) against a register.
///
/// A room is followed through `v_mov_b32` copies and phis, and through the
/// writes of other values into its register in some lanes (the console
/// compiler's if/else under EXEC: the 0x1fff asker's branch writes its
/// weight over the room in its own lanes, and the equality test runs in the
/// others, ab619d0b 0x1a80-0x1ad0): a compare is opened only if no lane it
/// runs in can be one such a write ran in (`st`'s lane conditions; without
/// them, no such write is followed).
pub fn compares(p: &Program, st: Option<&Structured>) -> HashMap<(usize, usize), Compare> {
    let insts = || {
        p.blocks
            .iter()
            .enumerate()
            .flat_map(|(b, block)| block.insts.iter().enumerate().map(move |(i, inst)| (b, i, inst)))
    };
    let plain = |f: &crate::gfx10::Valu| f.sdwa.is_none() && f.dpp.is_none() && f.abs == 0 && f.neg == 0 && f.omod == 0;
    let lanes = |b: usize, i: usize| -> Option<Lanes> {
        let st = st?;
        let exec = p.blocks[b].insts[i].read(Reg::S(crate::ir::EXEC)).and_then(|v| st.masks.get(&v).copied());
        Some((*st.reach.get(b)?, *st.guards.get(b)?.get(i)?, exec))
    };
    // The room fields: `v_bfe_u32 d, e, 17, 12`.
    let mut field = std::collections::HashSet::new();
    for (_, _, inst) in insts() {
        let Fields::Valu(f) = &inst.fields else { continue };
        if inst.name() == "v_bfe_u32"
            && plain(f)
            && matches!(f.src.get(1..3), Some([Operand::Const(SEVENTEEN), Operand::Const(TWELVE)]))
            && let Some(v) = vgpr_written(inst, f.dst)
        {
            field.insert(v);
        }
    }
    // The decoded rooms: `v_cndmask_b32 d, 0x1ffd, field, m` (either order),
    // each with the lanes other values were written over it in.
    let mut rooms: HashMap<Value, Vec<Lanes>> = HashMap::new();
    for (_, _, inst) in insts() {
        let Fields::Valu(f) = &inst.fields else { continue };
        if inst.name() != "v_cndmask_b32" || !plain(f) {
            continue;
        }
        let (Some(&a), Some(&b)) = (f.src.first(), f.src.get(1)) else { continue };
        let picks = |lit: Operand, other: Operand| {
            lit == Operand::Literal(EXTERIOR) && read_of(inst, other).is_some_and(|v| field.contains(&v))
        };
        if (picks(a, b) || picks(b, a))
            && let Some(v) = vgpr_written(inst, f.dst)
        {
            rooms.insert(v, Vec::new());
        }
    }
    if rooms.is_empty() {
        return HashMap::new();
    }
    let mut dropped = std::collections::HashSet::new();
    loop {
        let mut added: Vec<(Value, Vec<Lanes>)> = Vec::new();
        for (b, i, inst) in insts() {
            let Fields::Valu(f) = &inst.fields else { continue };
            let Some(Operand::Vector { reg, dwords: 1 }) = f.dst else { continue };
            let Some(new) = inst.write(Reg::V(reg)) else { continue };
            if rooms.contains_key(&new) || dropped.contains(&new) {
                continue;
            }
            if inst.name() == "v_mov_b32" && plain(f) {
                // A copy.
                // shortcut: taken as a room in every lane, also those the
                // copy does not run in (the compiler copies a room where
                // it is live: no such copy was seen in the readers).
                if let Some(written) = f.src.first().and_then(|&s| read_of(inst, s)).and_then(|v| rooms.get(&v)) {
                    added.push((new, written.clone()));
                }
                continue;
            }
            // Another value over a room (made from it or not), in the
            // lanes this runs in: the room stays in the others.
            if let Some(old) = inst.read(Reg::V(reg)).and_then(|v| rooms.get(&v))
                && let Some(here) = lanes(b, i)
            {
                let mut written = old.clone();
                written.push(here);
                if written.len() > MOST_WRITES {
                    dropped.insert(new);
                } else {
                    added.push((new, written));
                }
            }
        }
        for block in &p.blocks {
            for phi in &block.phis {
                if !matches!(phi.reg, Reg::V(_)) || rooms.contains_key(&phi.value) || dropped.contains(&phi.value) {
                    continue;
                }
                let mut written = Vec::new();
                let all = phi.args.iter().all(|a| {
                    *a == phi.value
                        || rooms.get(a).is_some_and(|w| {
                            written.extend(w.iter().copied());
                            true
                        })
                });
                if all {
                    written.sort_unstable_by_key(|&(r, g, e)| (r, g, e));
                    written.dedup();
                    if written.len() > MOST_WRITES {
                        dropped.insert(phi.value);
                    } else {
                        added.push((phi.value, written));
                    }
                }
            }
        }
        if added.is_empty() {
            break;
        }
        for (v, w) in added {
            rooms.entry(v).or_insert(w);
        }
    }
    // Whether some lane runs both `a` and `b`.
    let share = |a: Lanes, b: Lanes| {
        let Some(st) = st else { return true };
        // Both EXECs' lane bits where known: exactly the lanes each runs
        // in (a block's reach is only what holds on entry, and forgets
        // what a loop redefines).
        let all: Vec<(Bool, bool)> = match (a.2, b.2) {
            (Some(x), Some(y)) => vec![(x, true), (y, true)],
            _ => [Some(a.0), a.1, Some(b.0), b.1].into_iter().flatten().map(|g| (g, true)).collect(),
        };
        st.bools.meet(&all)
    };
    // The compares of a room with a register that holds no room, in lanes
    // where no other value was written over it.
    let mut out = HashMap::new();
    for (b, i, inst) in insts() {
        let Fields::Valu(f) = &inst.fields else { continue };
        let name = inst.name();
        let rest = name.strip_prefix("v_cmp_").or_else(|| name.strip_prefix("v_cmpx_"));
        let equal = match rest {
            Some("eq_u32" | "eq_i32") => true,
            Some("ne_u32" | "ne_i32" | "lg_u32" | "lg_i32") => false,
            _ => continue,
        };
        if !plain(f) {
            continue;
        }
        let (Some(&x), Some(&y)) = (f.src.first(), f.src.get(1)) else { continue };
        let (rx, ry) = (read_of(inst, x), read_of(inst, y));
        let room = |v: Option<Value>| v.and_then(|v| rooms.get(&v));
        let (zone, written) = match (room(rx), room(ry), rx.is_some(), ry.is_some()) {
            (Some(w), None, _, true) => (0, w),
            (None, Some(w), true, _) => (1, w),
            _ => continue,
        };
        if !written.is_empty() {
            let Some(here) = lanes(b, i) else { continue };
            if written.iter().any(|&w| share(w, here)) {
                #[cfg(test)]
                if WHY.get() {
                    let shared: Vec<_> = written.iter().map(|&w| (share(w, here), w)).collect();
                    eprintln!("ROOMS-WHY {:#x}: shares lanes with writes {shared:?}; here {here:?}", inst.machine.offset);
                }
                continue;
            }
        }
        out.insert((b, i), Compare { zone, equal });
    }
    out
}

/// The room test of a probe of decoded room `zone` for an asker of room
/// `asker` as the title's code makes it, with the rule ([`on`]) or without:
/// for tests (and the model the host's counters follow). The wildcards
/// 0x1ffe and 0x1fff are the title's ([`crate::rooms`] module); `interior`
/// is the 0x1fff asker's flag 0x200.
pub fn passes(zone: u32, asker: u32, interior: bool, rule: bool) -> bool {
    match asker {
        0x1ffe => true,
        0x1fff => {
            let cell_interior = zone != 0 && zone != EXTERIOR;
            cell_interior == interior
        }
        _ => zone == asker || rule && zone == 0,
    }
}

/// The decoded room of a cell's word `e`, as the readers decode it.
pub fn decoded(e: u32) -> u32 {
    if e >> 31 != 0 { EXTERIOR } else { e >> FIELD.0 & ((1 << FIELD.1) - 1) }
}

/// The light mixer's decode of a cell's room (see the tests), for the
/// lowering's tests.
#[cfg(test)]
pub(crate) fn tests_decode() -> [u32; 7] {
    tests::DECODE
}

#[cfg(test)]
mod tests {
    use super::*;

    const S_ENDPGM: u32 = 0xBF81_0000;

    /// The room test of the light mixer `LightMixOutputCS_Scene_Lights`
    /// (ab619d0b7b7684d2), its instructions as the console compiled them
    /// (0x1820, 0x1a58, 0x1a70, 0x1ad0, 0x1a88, 0x1a90), wave64.
    pub(super) const DECODE: [u32; 7] = [
        0xD548_0026, 0x0231_2326, // v_bfe_u32 v38, v38, 17, 12
        0xD4C2_0008, 0x0002_4E80, // v_cmp_eq_u32 s[8:9], 0, v39
        0xD501_0027, 0x0022_4CFF, 0x0000_1FFD, // v_cndmask_b32 v39, 0x1ffd, v38, s[8:9]
    ];
    const EQUAL: [u32; 2] = [0xD4C2_0008, 0x0002_1127]; // v_cmp_eq_u32 s[8:9], v39, v8
    const CLASS: [u32; 5] = [
        0xD4C5_0008, 0x0002_4E80, // v_cmp_ne_u32 s[8:9], 0, v39
        0xD4C5_000A, 0x0002_4EFF, 0x0000_1FFD, // v_cmp_ne_u32 s[10:11], 0x1ffd, v39
    ];

    fn program(parts: &[&[u32]]) -> Program {
        let mut words: Vec<u32> = parts.iter().flat_map(|p| p.iter().copied()).collect();
        words.push(S_ENDPGM);
        let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        crate::ir::build(&code, true, 256).unwrap()
    }

    #[test]
    fn the_light_mixers_room_compare_is_found() {
        let p = program(&[&DECODE, &EQUAL, &CLASS]);
        let found = compares(&p, None);
        // The decode is 3 instructions; the equality test is the 4th; the
        // class tests against literals are not opened.
        assert_eq!(found.len(), 1, "{found:?}");
        assert_eq!(found.get(&(0, 3)), Some(&Compare { zone: 0, equal: true }));
    }

    /// The light mixer's room test as the console compiled it
    /// (ab619d0b7b7684d2 0x15e0, 0x1820, 0x1a58-0x1ae4): the asker's 0x1fff
    /// branch writes its weight over the room in its own lanes under EXEC,
    /// and the equality test runs in the other lanes.
    fn split_by_exec() -> Program {
        program(&[
            &[0xD4C2_0000, 0x0002_10FF, 0x0000_1FFF], // v_cmp_eq_u32 s[0:1], 0x1fff, v8
            &DECODE,
            &[
                0x0E4C_592B, // v_mul_legacy_f32 v38, v43, v44
                0xBE8C_2400, // s_and_saveexec_b64 s[12:13], s[0:1]
                0xBF88_0010, // s_cbranch_execz label_1ac8
                0xD4C5_0008, 0x0002_4E80, // v_cmp_ne_u32 s[8:9], 0, v39
                0xD4C5_000A, 0x0002_4EFF, 0x0000_1FFD, // v_cmp_ne_u32 s[10:11], 0x1ffd, v39
                0x8788_0A08, // s_and_b64 s[8:9], s[8:9], s[10:11]
                0xBE88_2408, // s_and_saveexec_b64 s[8:9], s[8:9]
                0xBF80_0000, // s_nop 0
                0x0E4E_1B26, // v_mul_legacy_f32 v39, v38, v13
                0xBF80_0000,
                0x8AFE_7E08, // s_andn2_b64 exec, s[8:9], exec
                0xBF80_0000,
                0x0E4E_3926, // v_mul_legacy_f32 v39, v38, v28
                0xBF80_0000,
                0xBEFE_0408, // s_mov_b64 exec, s[8:9]
                0xBF80_0000,
                0x8AFE_7E0C, // label_1ac8: s_andn2_b64 exec, s[12:13], exec
                0xBF80_0000,
            ],
            &EQUAL,
            &[
                0xD501_0027, 0x0021_E480, // v_cndmask_b32 v39, 0, 1.0, s[8:9]
                0x0E4E_4F26, // v_mul_legacy_f32 v39, v38, v39
                0x024E_4D27, // v_cndmask_b32 v39, v39, v38, vcc
                0xBEFE_040C, // s_mov_b64 exec, s[12:13]
            ],
        ])
    }

    #[test]
    fn the_light_mixers_test_beside_the_wildcard_branch_is_found() {
        let p = split_by_exec();
        let st = crate::structure::structure(&p).unwrap();
        let found = compares(&p, Some(&st));
        assert_eq!(found.len(), 1, "{found:?}");
        let (&(b, i), &c) = found.iter().next().unwrap();
        assert_eq!(c, Compare { zone: 0, equal: true });
        // The equality test after the branch (3 + 7 + 21 dwords in).
        assert_eq!(p.blocks[b].insts[i].machine.offset, 4 * 31);
        // Without the lanes, the weights written over the room hide it.
        assert!(compares(&p, None).is_empty());
    }

    #[test]
    fn the_other_operand_order_and_inequality_are_found() {
        // v_cmp_ne_u32 s[8:9], v8, v39 (VOP3: src0 v8, src1 v39).
        let ne = [0xD4C5_0008, 0x0002_4F08];
        let p = program(&[&DECODE, &ne]);
        assert_eq!(compares(&p, None).get(&(0, 3)), Some(&Compare { zone: 1, equal: false }));
    }

    #[test]
    fn a_compare_of_a_room_with_no_decode_is_left() {
        // The same compare with no `v_bfe_u32 .., 17, 12` before it.
        let p = program(&[&EQUAL]);
        assert!(compares(&p, None).is_empty());
        // A field of other bits (16, 12) is no room either.
        let other = [0xD548_0026, 0x0231_2126, 0xD4C2_0008, 0x0002_4E80, 0xD501_0027, 0x0022_4CFF, 0x0000_1FFD];
        let p = program(&[&other, &EQUAL]);
        assert!(compares(&p, None).is_empty());
    }

    #[test]
    fn a_room_copied_by_a_move_is_followed() {
        // v_mov_b32 v40, v39; v_cmp_eq_u32 s[8:9], v40, v8.
        let copy = [0x7E50_0327];
        let eq = [0xD4C2_0008, 0x0002_1128];
        let p = program(&[&DECODE, &copy, &eq]);
        assert_eq!(compares(&p, None).get(&(0, 4)), Some(&Compare { zone: 0, equal: true }));
    }

    #[test]
    fn the_test_as_the_title_makes_it_and_with_the_rule() {
        // The phone's record (room 0x81) against the probes ph6 found
        // around it (room bits 0, bit 31 clear): rejected, then passed.
        let cell = 0x0000_0041;
        assert_eq!(decoded(cell), 0);
        assert!(!passes(decoded(cell), 0x81, false, false));
        assert!(passes(decoded(cell), 0x81, false, true));
        // A cell the title gave another room stays rejected; its own room
        // passes either way.
        let other = 0x62 << 17 | 7;
        assert!(!passes(decoded(other), 0x81, false, true));
        assert!(passes(decoded(other), 0x62, false, true));
        // An exterior cell is not opened for an interior asker.
        let exterior = 1 << 31 | 5;
        assert_eq!(decoded(exterior), EXTERIOR);
        assert!(!passes(decoded(exterior), 0x81, false, true));
        // The askers' own wildcards are as before: 0x1ffe takes any cell,
        // 0x1fff by class, a room-0 cell being of the exterior class.
        assert!(passes(0, 0x1ffe, false, false));
        assert!(passes(0, 0x1fff, false, true));
        assert!(!passes(0, 0x1fff, true, true));
        // An outdoor asker (room 0) took room-0 cells before already.
        assert!(passes(0, 0, false, false));
    }

    #[test]
    fn the_switch_values() {
        assert_eq!(parse(None), Ok(false));
        assert_eq!(parse(Some("")), Ok(false));
        assert_eq!(parse(Some("0")), Ok(false));
        assert_eq!(parse(Some("off")), Ok(false));
        assert_eq!(parse(Some("1")), Ok(true));
        assert_eq!(parse(Some(" on ")), Ok(true));
        assert_eq!(parse(Some("yes")), Err("yes".to_owned()));
    }

    /// The census of the rule over saved containers, inside the build
    /// sandbox only (they are untrusted data): `VICTORY_ROOMS_DIR=<dir>`
    /// of `<hash>.compute` files, `--ignored --nocapture`. Prints each
    /// program the rule opens compares in, with their count, and the total.
    #[test]
    #[ignore]
    fn census_of_saved_containers() {
        let Some(dir) = std::env::var_os("VICTORY_ROOMS_DIR") else {
            eprintln!("VICTORY_ROOMS_DIR not set");
            return;
        };
        let mut entries: Vec<_> = std::fs::read_dir(dir).unwrap().filter_map(Result::ok).map(|e| e.path()).collect();
        entries.sort();
        let (mut programs, mut opened, mut seen, mut failed, mut unstructured) = (0, 0, 0, 0, 0);
        for path in entries {
            let Ok(bytes) = std::fs::read(&path) else { continue };
            let Ok(c) = crate::dxbc::Container::parse(&bytes) else { continue };
            let Some(dxil) = c.part(crate::dxbc::FourCC::DXIL) else { continue };
            let Ok(mut natives) = crate::native_programs(dxil.data) else { continue };
            let Some(native) = crate::native::translated_program(&mut natives) else { continue };
            seen += 1;
            let Ok(p) = crate::spill::build(native) else {
                failed += 1;
                continue;
            };
            let st = crate::structure::structure(&p);
            let name = path.file_name().unwrap().to_string_lossy().into_owned();
            WHY.set(std::env::var("VICTORY_ROOMS_WHY").is_ok_and(|w| name.starts_with(&w)));
            if let Err(e) = &st {
                unstructured += 1;
                if std::env::var_os("VICTORY_ROOMS_WHY").is_some() {
                    eprintln!("ROOMS {}: not structured: {e}", path.display());
                }
            }
            let found = compares(&p, st.as_ref().ok());
            if !found.is_empty() {
                programs += 1;
                opened += found.len();
                let eq = found.values().filter(|c| c.equal).count();
                eprintln!("ROOMS {name}: {} compares ({eq} equal, {} not equal)", found.len(), found.len() - eq);
            }
        }
        eprintln!(
            "ROOMS total: {programs} programs of {seen} ({failed} not built, {unstructured} not structured), {opened} compares"
        );
    }
}
