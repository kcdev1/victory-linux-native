//! Cube arrays read as cube arrays (`VICTORY_CUBE_ARRAYS=1`, off by
//! default): the host's side of `victory_shader::cube_arrays`, which is the
//! switch's startup line and the counters that say whether the rule met
//! anything (`count`: the counters without the rule).
//!
//! The rule itself is the translator's: a title's `TextureCubeArray`
//! access reaches it as a 2D-array access through the cube array's
//! descriptor, and it is lowered as a cube array's (its slice, the face
//! plus 8 x the cube, taken apart). Nothing changes here: the host's view
//! of a title view always has the title's dimension, so the cube array view
//! such a program needs is the one it is given with or without the rule.
//!
//! Counted, and said every 5 s while the switch is set:
//! - the shader views of cube arrays the title writes (object and placed
//!   views, by their description's dimension), of them those of more than
//!   one cube or not from the first face, and the most cubes a view had:
//!   whether the title has such views at all;
//! - the programs translated (or found in the cache) in this run and
//!   those of them that read a cube array, with their accesses: each is
//!   logged once by its hash. The count is made from the title's container
//!   by the translator's own rule (`victory_shader::cube_arrays::count`),
//!   whatever the cache held;
//! - the draws and dispatches of such programs in the 5 s.
//!
//! With `1` the accesses counted are the ones the translation in use reads
//! as a cube array (the shader cache keys on the switch); with `count` they
//! are what the rule would take.
//!
//! Frame time: a compare per shader view the title writes, a load per
//! stage of each draw and dispatch; per program once, on the thread that
//! translates it, an inflate and a pass over its words, for those with a
//! `v_cubeid_f32` and a 2D-array image instruction (one in six of the
//! 2,409 saved containers) the program's values too (about 10 ms each),
//! and for those that read a cube array (2 of them) the translator's
//! stages up to the descriptors. With the switch unset: the dimension
//! compare, and one read of the mode per draw, dispatch and program.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::Relaxed};

/// `D3D12_SRV_DIMENSION_TEXTURECUBEARRAY`, in a view description's second
/// word.
const CUBE_ARRAY: u32 = 10;

/// What `VICTORY_CUBE_ARRAYS` asks for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Mode {
    Off,
    /// The counters only.
    Count,
    /// The rule and the counters.
    On,
}

/// `VICTORY_CUBE_ARRAYS`'s value: `Err` for an unknown one (off then).
fn parse(value: Option<&str>) -> Result<Mode, String> {
    match value.map(str::trim) {
        Some("count") => Ok(Mode::Count),
        v => victory_shader::cube_arrays::parse(v).map(|on| if on { Mode::On } else { Mode::Off }),
    }
}

/// The mode of this run, decided once (and logged).
pub(crate) fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let value = std::env::var("VICTORY_CUBE_ARRAYS").ok();
        let mode = parse(value.as_deref()).unwrap_or_else(|bad| {
            tracing::warn!(value = %bad, "VICTORY_CUBE_ARRAYS is 1, on, count, 0 or off: off");
            Mode::Off
        });
        match mode {
            Mode::On => tracing::info!(
                "cube arrays: a program's 2D-array accesses through a cube array's descriptor are read as a cube \
                 array's, the cube and the face taken from the slice (VICTORY_CUBE_ARRAYS=1)"
            ),
            Mode::Count => tracing::info!("cube arrays: the counters only (VICTORY_CUBE_ARRAYS=count)"),
            Mode::Off => {}
        }
        mode
    })
}

/// Shader views of cube arrays the title wrote: all, of more than one
/// cube, not from the first face; and the most cubes one had.
static VIEWS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
static MOST_CUBES: AtomicU32 = AtomicU32::new(0);

/// The title wrote a shader view of description `desc` (its first ten
/// words: format, dimension, component mapping, a pad, then for a cube
/// array the first level, the levels, the first face and the cubes).
pub(crate) fn view_written(desc: &[u32]) {
    if desc.get(1) != Some(&CUBE_ARRAY) || mode() == Mode::Off {
        return;
    }
    let (first, cubes) = (desc.get(6).copied().unwrap_or(0), desc.get(7).copied().unwrap_or(0));
    VIEWS[0].fetch_add(1, Relaxed);
    if cubes > 1 {
        VIEWS[1].fetch_add(1, Relaxed);
    }
    if first != 0 {
        VIEWS[2].fetch_add(1, Relaxed);
    }
    MOST_CUBES.fetch_max(cubes, Relaxed);
}

/// Programs translated in this run, those that read a cube array, and
/// their accesses.
static PROGRAMS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
/// Draws and dispatches of programs that read a cube array.
static DRAWN: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// A program of the title's container `container` was translated (or found
/// translated): how many of its accesses are a cube array's, counted and,
/// if any, logged. 0 while the mode is off (nothing is looked at then).
pub(crate) fn translated(container: &[u8], hash: &str, stage: &str) -> u32 {
    if mode() == Mode::Off {
        return 0;
    }
    PROGRAMS[0].fetch_add(1, Relaxed);
    let accesses = victory_shader::cube_arrays::count(container) as u32;
    if accesses > 0 {
        PROGRAMS[1].fetch_add(1, Relaxed);
        PROGRAMS[2].fetch_add(u64::from(accesses), Relaxed);
        tracing::info!(
            stage,
            hash,
            accesses,
            "a program that reads a cube array ({})",
            if mode() == Mode::On {
                "VICTORY_CUBE_ARRAYS=1: as a cube array"
            } else {
                "VICTORY_CUBE_ARRAYS=count: as a 2D array, as without the switch"
            }
        );
    }
    accesses
}

/// A draw (or with `compute` a dispatch) of host pipeline `p` was recorded.
pub(crate) fn drawn(p: &crate::pipeline::host::HostPipeline, compute: bool) {
    if mode() != Mode::Off && p.stages.iter().any(|s| s.shader.cube_reads.load(Relaxed) != 0) {
        DRAWN[usize::from(compute)].fetch_add(1, Relaxed);
    }
}

/// The counters line, every 5 s while the mode is not off (`None` then).
pub(crate) fn line() -> Option<String> {
    if mode() == Mode::Off {
        return None;
    }
    let [draws, dispatches] = [0, 1].map(|n| DRAWN[n].swap(0, Relaxed));
    let [views, many, later] = [0, 1, 2].map(|n| VIEWS[n].load(Relaxed));
    let [programs, reading, accesses] = [0, 1, 2].map(|n| PROGRAMS[n].load(Relaxed));
    Some(text(mode(), [views, many, later, u64::from(MOST_CUBES.load(Relaxed))], [programs, reading, accesses], [draws, dispatches]))
}

/// [`line`]'s text from the counters.
fn text(mode: Mode, views: [u64; 4], programs: [u64; 3], drawn: [u64; 2]) -> String {
    format!(
        "cube arrays (VICTORY_CUBE_ARRAYS={}): programs that read one {} of {} translated, {} accesses {}; draws of them \
         in 5 s {}, dispatches {}; shader views of cube arrays the title wrote {} ({} of more than one cube, most cubes \
         {}, {} not from the first face)",
        if mode == Mode::On { "1" } else { "count" },
        programs[1],
        programs[0],
        programs[2],
        if mode == Mode::On { "read as a cube array's" } else { "left a 2D array's" },
        drawn[0],
        drawn[1],
        views[0],
        views[1],
        views[3],
        views[2],
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn modes_from_the_variable() {
        assert_eq!(parse(None), Ok(Mode::Off));
        assert_eq!(parse(Some("")), Ok(Mode::Off));
        assert_eq!(parse(Some("0")), Ok(Mode::Off));
        assert_eq!(parse(Some("off")), Ok(Mode::Off));
        assert_eq!(parse(Some("count")), Ok(Mode::Count));
        assert_eq!(parse(Some("1")), Ok(Mode::On));
        assert_eq!(parse(Some("on")), Ok(Mode::On));
        assert!(parse(Some("2")).is_err());
    }

    #[test]
    fn the_line_says_what_was_counted() {
        assert_eq!(
            text(Mode::On, [12, 3, 1, 16], [2630, 2, 2], [140, 0]),
            "cube arrays (VICTORY_CUBE_ARRAYS=1): programs that read one 2 of 2630 translated, 2 accesses read as a cube \
             array's; draws of them in 5 s 140, dispatches 0; shader views of cube arrays the title wrote 12 (3 of more \
             than one cube, most cubes 16, 1 not from the first face)"
        );
        assert!(text(Mode::Count, [0; 4], [5, 0, 0], [0, 0]).contains("=count): programs that read one 0 of 5 translated, 0 accesses left a 2D array's;"));
    }
}
