//! Console wave64 compute programs that a host of 32-lane waves (NVIDIA) refuses as
//! translated (`WaveSize(64)`), named one by one for forms of ours that make them run in
//! waves of 32 but have not run here in general: `VICTORY_WAVE32_ALLOW`.
//!
//! A program on the list gets:
//! - lane-branch regions that only raise an LDS flag as two host waves
//!   (`lower::lds_flag_region`, the idea of avatar ad0f9dda; `VICTORY_LDS_FLAGS=0` turns
//!   that off for the listed programs too);
//! - its per-lane branches taken wave-wide ([`super::widen`]), as `VICTORY_WAVE_WIDE=1` gives
//!   every program, except where a branch so taken decides a loop: a loop latch or exit
//!   test. Such a branch puts group barriers in every iteration, and runs 121-124 lost the
//!   card to the wave-wide form. `<hash>:loops` on the list allows those too, for that
//!   program alone. `VICTORY_WAVE_WIDE=0` still turns the form off for all.
//!   Also refused where a branch so taken stands inside a loop that is left on a value the
//!   two host waves may hold differently (a first-lane read each makes for itself, the
//!   hardware's state): one host wave would go round again and wait at a barrier the other
//!   never reaches ([`super::loops_left_together`]; `VICTORY_WAVE_LATCH=0` turns that off,
//!   and `<hash>:loops` does for that program). `<hash>:exits` allows a loop's own branch
//!   taken wave-wide (the halves exchange its test, so they go round together) while still
//!   asking that of the loop's other exit tests: the volumetrics' slice loops
//!   (`water_shading:CS_TransmissionVolumetrics_Tiled` 5dc3b25986622949, `_LocalLights`
//!   6f225b641c5b0708), left when no lane of the console wave marches on.
//! - lane-branch regions whose LDS accesses no other host wave's can change
//!   (`lower::lds_private_region`: one thread runs it, or it only adds to LDS counters with
//!   atomics and reads other dwords), and the allocation idiom on an LDS counter
//!   (`ds_add_rtn_u32` by the first lane) each host wave on its own (`lower::wave_local`).
//!   An LDS address counts as a constant only where it was written under the access's own
//!   EXEC (or the program's first).
//! - a lane loop's own branch block counted as one only some lanes run (`lower::fix_lane_loops`,
//!   as `VICTORY_WAVE_LANE_LOOPS=1` does for every program): the host waves never meet or
//!   exchange in a loop that its lanes leave one by one.
//!
//! `VICTORY_WAVE_WHY=1` prints where a listed form waits for its group (`WAVE64-BARRIER`:
//! `once`, or the branches that decide how often a thread gets there).
//!
//! Programs are named by the hash a run's log gives them (`hash=` in "shader translated",
//! "host pipeline refused"): the first 16 hex digits of the container's BLAKE3. Under
//! `VICTORY_SHADER_SWAP` that is the replacement's.

use std::cell::Cell;
use std::sync::OnceLock;

/// The programs listed when `VICTORY_WAVE32_ALLOW` is unset: those whose listed form is
/// exact and takes no loop's own branch wave-wide (`<hash>:loops`, `:exits`).
/// - `2cc4c197ee29e291` (`sr_tracing:CS_Tiling_Generate_Opaque`): its lane-branch region only
///   raises an LDS flag; the waves meet at its edges, in blocks every lane runs.
/// - `8dd8d739047fe557` (`shader_binning_utils:CS_GenerateShaderBinOffsets`, six dispatches a
///   frame in front of every resolve family): one wave-wide branch, no loop. Its unlisted form
///   sums the bins' counts per half-wave, so bins 0..31 of each group of 64 start from 0 and
///   the lists of different bins overlap: seen on the card in 29 of 29 deciding dumps
///   (tools/others-study-2026-12-01/rt-run-a/report-dump-bin-offsets.md). Listed, on the card
///   (handoff2.md 2026-12-01 18:25 run rb, 18:35 run x1): 0 overlapped slots, the counter the
///   sum of all counts, ray hits with no light 57 % -> 13 % and 12 %, no fault.
///   `VICTORY_WAVE32_ALLOW=2cc4c197ee29e291` is the list as it was.
/// - `369cbe906ea72764` (`GpuParticleUpdate:CS_Visibility`, one group of 64 threads): without
///   its execz skips (`ir::without_skips`) every LDS access but the loop's at 0x508-0x5e4 is in
///   a block all threads run and gets its group barrier, so thread 0's read of the totals
///   sees both host waves' atomics; that loop (behind the VCC branch at 0x504, which every
///   lane takes alike: they all read one LDS dword) only reads dword 0 and adds to dwords 4
///   and 5 (`lower::lds_private_region`). Exact up to which lane an LDS atomic's return goes
///   to, which DXIL leaves open within one wave as well. Its group is one console wave; the
///   barriers of its LDS accesses in the loop at 0xf8-0x48c (block 0x360) depend only on the
///   scalar tests at 0xb8 and 0x48c of s94, a constant-buffer value (`(s37 + 63) >> 6`), alike
///   in both host waves; the others stand where every thread gets once
///   (`VICTORY_WAVE_WHY=1`, `WAVE64-BARRIER`). Its loop at 0x508 has none. Refused on the RTX
///   3080 every run
///   since 2026-11-28; offline only (no card run yet).
/// - `6b82bc7d22016cb5` (`vfx_triangleClip:CS_CollectTriangles_Meshlets`, groups of 1024): its
///   thread-0 region and its region of LDS atomics keep their LDS to one host wave
///   (`lower::lds_private_region`), and its reservation of triangle slots is the allocation
///   idiom on an LDS counter, each host wave reserving its own (`lower::wave_local`). Every
///   group barrier of its form (7 blocks: the title's 3, the meetings, the LDS accesses' and
///   the wave base's) stands where no branch decides whether or how often a thread gets there
///   (`WAVE64-BARRIER ... once`), so all 32 host waves of a group of 1024 reach each once.
///   Exact up to which slot of a console wave's reservation a triangle gets, as between the
///   console's own 16 waves of a group. Offline only.
pub const WAVE32_ALLOW_DEFAULT: &[&str] =
    &["2cc4c197ee29e291", "8dd8d739047fe557", "369cbe906ea72764", "6b82bc7d22016cb5"];

/// What `VICTORY_WAVE32_ALLOW` lists.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Allow {
    /// `all`: every program (to measure what the forms do over a whole pack).
    pub all: bool,
    pub hashes: Vec<u64>,
    /// Those of `hashes` named `<hash>:loops`: also where a loop's branch is taken wave-wide.
    pub loops: Vec<u64>,
    /// Those of `hashes` named `<hash>:exits`: also where a loop's branch is taken wave-wide,
    /// while every other exit test of those loops reads values both host waves hold
    /// ([`super::loops_left_together`] is still asked).
    pub exits: Vec<u64>,
}

impl Allow {
    /// The list `value` (the switch's) names: unset, [`WAVE32_ALLOW_DEFAULT`]; else words
    /// separated by commas: a 16-digit hash (`<hash>:loops`: see the module notes), `default`
    /// (the default list), `all`, or `none` (nothing; so is an empty value). Other words are
    /// left out.
    pub fn parse(value: Option<&str>) -> Allow {
        let default = || WAVE32_ALLOW_DEFAULT.iter().filter_map(|h| hash_of(h));
        let Some(value) = value else {
            return Allow { hashes: default().collect(), ..Allow::default() };
        };
        let mut allow = Allow::default();
        for word in value.split(',').map(str::trim) {
            match word {
                "all" => allow.all = true,
                "default" => allow.hashes.extend(default()),
                _ => {
                    let (word, loops) = word.strip_suffix(":loops").map_or((word, false), |w| (w, true));
                    let (word, exits) = word.strip_suffix(":exits").map_or((word, false), |w| (w, true));
                    if let Some(h) = hash_of(word) {
                        allow.hashes.push(h);
                        if loops {
                            allow.loops.push(h);
                        }
                        if exits {
                            allow.exits.push(h);
                        }
                    }
                }
            }
        }
        allow
    }

    pub fn contains(&self, hash: u64) -> bool {
        self.all || self.hashes.contains(&hash)
    }
}

/// A 16-digit hex hash as a number.
fn hash_of(word: &str) -> Option<u64> {
    (word.len() == 16).then(|| u64::from_str_radix(word, 16).ok()).flatten()
}

/// `VICTORY_WAVE32_ALLOW` as this process has it. Part of the shader cache key.
pub fn wave32_allow() -> &'static Allow {
    static ALLOW: OnceLock<Allow> = OnceLock::new();
    ALLOW.get_or_init(|| Allow::parse(std::env::var("VICTORY_WAVE32_ALLOW").ok().as_deref()))
}

thread_local! {
    /// See [`with_program_hash`].
    static PROGRAM: Cell<Option<u64>> = const { Cell::new(None) };
    #[cfg(test)]
    pub(super) static TEST_ALLOWED: Cell<Option<bool>> = const { Cell::new(None) };
    #[cfg(test)]
    pub(super) static TEST_EXITS: Cell<Option<bool>> = const { Cell::new(None) };
}

/// Runs `f` with the program translated on this thread named `hash` (16 hex digits, see the
/// module notes), for [`allowed`].
pub fn with_program_hash<R>(hash: &str, f: impl FnOnce() -> R) -> R {
    let was = PROGRAM.replace(hash_of(hash));
    let r = f();
    PROGRAM.set(was);
    r
}

/// Whether `VICTORY_WAVE32_ALLOW` lists the program translated on this thread.
pub(super) fn allowed() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_ALLOWED.get() {
        return on;
    }
    PROGRAM.get().is_some_and(|h| wave32_allow().contains(h))
}

/// Whether the list names the program translated on this thread `<hash>:loops`.
pub(super) fn loops_allowed() -> bool {
    #[cfg(test)]
    if TEST_ALLOWED.get().is_some() {
        return false;
    }
    PROGRAM.get().is_some_and(|h| wave32_allow().loops.contains(&h))
}

/// Whether the list names the program translated on this thread `<hash>:exits`.
pub(super) fn exits_allowed() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_EXITS.get() {
        return on;
    }
    PROGRAM.get().is_some_and(|h| wave32_allow().exits.contains(&h))
}

/// The program translated on this thread, as [`with_program_hash`] names it (for logs).
pub(super) fn program() -> Option<u64> {
    PROGRAM.get()
}

/// `VICTORY_WAVE_LATCH=0`: a listed program's branches are taken wave-wide inside loops
/// whatever leaves those loops ([`super::loops_left_together`] is not asked). Part of the
/// shader cache key.
pub(super) fn latch_check_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WAVE_LATCH").is_none_or(|v| v != "0"))
}

/// `VICTORY_LDS_FLAGS=0`: a listed program's region that reads and writes LDS is refused as
/// for the others, even where it only raises a flag. Part of the shader cache key.
pub(super) fn lds_flags_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_LDS_FLAGS").is_none_or(|v| v != "0"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_switch_names_hashes_the_default_list_all_or_none() {
        let (tiling, bin_offsets) = (0x2cc4_c197_ee29_e291, 0x8dd8_d739_047f_e557);
        let (visibility, meshlets) = (0x369c_be90_6ea7_2764, 0x6b82_bc7d_2201_6cb5);
        assert_eq!(
            Allow::parse(None),
            Allow { hashes: vec![tiling, bin_offsets, visibility, meshlets], ..Allow::default() }
        );
        assert_eq!(Allow::parse(Some("")), Allow::default());
        assert_eq!(Allow::parse(Some("none")), Allow::default());
        assert_eq!(
            Allow::parse(Some("default, 02384a60fda6f2d0,5dc3b25986622949:loops, 6f225b641c5b0708:exits")),
            Allow {
                all: false,
                hashes: vec![
                    tiling,
                    bin_offsets,
                    visibility,
                    meshlets,
                    0x0238_4a60_fda6_f2d0,
                    0x5dc3_b259_8662_2949,
                    0x6f22_5b64_1c5b_0708,
                ],
                loops: vec![0x5dc3_b259_8662_2949],
                exits: vec![0x6f22_5b64_1c5b_0708],
            }
        );
        // (the list as it was before the bin offsets joined it, by name)
        assert_eq!(Allow::parse(Some("2cc4c197ee29e291")), Allow { hashes: vec![tiling], ..Allow::default() });
        // (every default is a hash the list takes, and none is `<hash>:loops` or `:exits`)
        assert_eq!(Allow::parse(Some("default")).hashes.len(), WAVE32_ALLOW_DEFAULT.len());
        assert!(Allow::parse(None).loops.is_empty() && Allow::parse(None).exits.is_empty());
        // (the defaults as they were before version 9, by name)
        assert_eq!(
            Allow::parse(Some("2cc4c197ee29e291,8dd8d739047fe557")).hashes,
            vec![tiling, bin_offsets]
        );
        assert!(Allow::parse(None).contains(bin_offsets) && !Allow::parse(Some("none")).contains(bin_offsets));
        // (a prefix or a typo names nothing)
        assert_eq!(Allow::parse(Some("369cbe90,369cbe906ea7276x")), Allow::default());
        assert!(Allow::parse(Some("all")).contains(1));
        assert!(!Allow::parse(Some("none")).contains(tiling));
    }

    #[test]
    fn only_the_program_named_is_allowed() {
        assert!(with_program_hash("2cc4c197ee29e291", || PROGRAM.get()).is_some());
        assert_eq!(PROGRAM.get(), None);
        assert_eq!(with_program_hash("2cc4c197", || PROGRAM.get()), None);
    }
}
