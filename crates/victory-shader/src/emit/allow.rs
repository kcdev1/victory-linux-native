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
//!   and `<hash>:loops` does for that program).
//!
//! Programs are named by the hash a run's log gives them (`hash=` in "shader translated",
//! "host pipeline refused"): the first 16 hex digits of the container's BLAKE3. Under
//! `VICTORY_SHADER_SWAP` that is the replacement's.

use std::cell::Cell;
use std::sync::OnceLock;

/// The programs listed when `VICTORY_WAVE32_ALLOW` is unset: those whose listed form is
/// exact and puts no group barrier inside a branch.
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
pub const WAVE32_ALLOW_DEFAULT: &[&str] = &["2cc4c197ee29e291", "8dd8d739047fe557"];

/// What `VICTORY_WAVE32_ALLOW` lists.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Allow {
    /// `all`: every program (to measure what the forms do over a whole pack).
    pub all: bool,
    pub hashes: Vec<u64>,
    /// Those of `hashes` named `<hash>:loops`: also where a loop's branch is taken wave-wide.
    pub loops: Vec<u64>,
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
                    if let Some(h) = hash_of(word) {
                        allow.hashes.push(h);
                        if loops {
                            allow.loops.push(h);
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
        assert_eq!(Allow::parse(None), Allow { hashes: vec![tiling, bin_offsets], ..Allow::default() });
        assert_eq!(Allow::parse(Some("")), Allow::default());
        assert_eq!(Allow::parse(Some("none")), Allow::default());
        assert_eq!(
            Allow::parse(Some("default, 369cbe906ea72764,5dc3b25986622949:loops")),
            Allow {
                all: false,
                hashes: vec![tiling, bin_offsets, 0x369c_be90_6ea7_2764, 0x5dc3_b259_8662_2949],
                loops: vec![0x5dc3_b259_8662_2949],
            }
        );
        // (the list as it was before the bin offsets joined it, by name)
        assert_eq!(Allow::parse(Some("2cc4c197ee29e291")), Allow { hashes: vec![tiling], ..Allow::default() });
        // (every default is a hash the list takes, and none is `<hash>:loops`)
        assert_eq!(Allow::parse(Some("default")).hashes.len(), WAVE32_ALLOW_DEFAULT.len());
        assert!(Allow::parse(None).loops.is_empty());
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
