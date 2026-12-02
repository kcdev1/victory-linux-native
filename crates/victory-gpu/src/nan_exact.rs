//! NaN tests told by a float's bits (`VICTORY_NAN_EXACT=1`, off by
//! default): the host's side of `victory_shader::nan_exact`, which is the
//! switch's startup line, the present pass's guard and the counters that
//! say the rule engaged.
//!
//! The rule itself is the translator's: a title's float compares (its NaN
//! guards among them) and the NaN tests of the lowering's own are written
//! on the operands' integer pattern, so a host driver that folds a
//! compare's NaN case under fast math changes nothing. Here the present
//! pass (`crate::present`) takes the same test for the texels it reads: a
//! NaN or +infinity in a float picture is 1 and -infinity 0 instead of a NaN
//! that the back buffer stores as black (`victory_shader::emit::ours::
//! present_ps`).
//!
//! Counted, and said every 5 s while the switch is on:
//! - the programs this run translated itself with the rule, those of them
//!   it changed (a float compare or a float to 16-bit integer conversion)
//!   and the tests written by the bits, one per such instruction
//!   (`victory_shader::nan_exact::totals`);
//! - the programs whose translation came from the shader cache instead:
//!   the cache keys on the switch, so those were translated with the rule
//!   by an earlier run (their instructions are not counted again);
//! - the planes drawn through the guarded present pass in the 5 s, and
//!   those of them that are float pictures (the only ones that can hold a
//!   NaN). A single plane shown whole and unscaled is copied, not drawn,
//!   and is not counted.
//!
//! Frame time: with the switch on a count per translated program and per
//! drawn plane, and in the present pass's pixel program five integer
//! operations per texel channel read; in translated programs two masks and
//! two integer compares per float compare. With it unset: one read of the
//! switch per translated program and per present.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// Whether the rule is on in this run, decided once (and logged).
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let value = std::env::var("VICTORY_NAN_EXACT").ok();
        let on = victory_shader::nan_exact::parse(value.as_deref()).unwrap_or_else(|bad| {
            tracing::warn!(value = %bad, "VICTORY_NAN_EXACT is 1, on, 0 or off: off");
            false
        });
        if on {
            tracing::info!(
                "NaN tests by the bits: a translated program's float compares and the present pass tell a NaN by \
                 its integer pattern, which a driver's fast math cannot fold away (VICTORY_NAN_EXACT=1)"
            );
        }
        on
    })
}

/// Programs whose translation this run has (made here or found in the
/// shader cache), counted while the rule is on.
static PROGRAMS: AtomicU64 = AtomicU64::new(0);
/// Planes drawn through the guarded present pass: all, float pictures.
static PLANES: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// A program's translation is known (translated or found translated).
pub(crate) fn program() {
    if on() {
        PROGRAMS.fetch_add(1, Relaxed);
    }
}

/// Whether a picture read as `format` (a `DXGI_FORMAT` the present pass
/// reads, `present::view_format`) holds floats, which may be a NaN:
/// R32G32B32A32_FLOAT, R16G16B16A16_FLOAT, R11G11B10_FLOAT.
fn float_picture(format: i32) -> bool {
    matches!(format, 2 | 10 | 26)
}

/// The present pass drew a plane read as `format`.
pub(crate) fn plane_drawn(format: i32) {
    if on() {
        PLANES[0].fetch_add(1, Relaxed);
        if float_picture(format) {
            PLANES[1].fetch_add(1, Relaxed);
        }
    }
}

/// The counters line, every 5 s while the rule is on (`None` otherwise).
pub(crate) fn line() -> Option<String> {
    if !on() {
        return None;
    }
    let planes = [0, 1].map(|n| PLANES[n].swap(0, Relaxed));
    Some(text(PROGRAMS.load(Relaxed), victory_shader::nan_exact::totals(), planes))
}

/// [`line`]'s text from the counters: the programs known, what the
/// translator counted of those it translated here, and the planes drawn.
fn text(programs: u64, [here, changed, tests]: [u64; 3], [planes, float]: [u64; 2]) -> String {
    format!(
        "NaN tests by the bits (VICTORY_NAN_EXACT=1): programs translated here {here}, {changed} of them with float \
         compares or 16-bit conversions, {tests} tests written by the bits; programs from the shader cache (keyed on \
         the switch) {}; planes drawn through the guarded present pass in 5 s {planes}, {float} of them float pictures",
        programs.saturating_sub(here),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_line_says_what_was_counted() {
        assert_eq!(
            text(2630, [2600, 2411, 51234], [600, 0]),
            "NaN tests by the bits (VICTORY_NAN_EXACT=1): programs translated here 2600, 2411 of them with float \
             compares or 16-bit conversions, 51234 tests written by the bits; programs from the shader cache (keyed on \
             the switch) 30; planes drawn through the guarded present pass in 5 s 600, 0 of them float pictures"
        );
        // A program translated again to check a cache entry is not a
        // negative count.
        assert!(text(5, [7, 7, 9], [0, 0]).contains("(keyed on the switch) 0;"));
    }

    #[test]
    fn float_pictures_are_the_ones_that_can_hold_a_nan() {
        for format in [2, 10, 26] {
            assert!(float_picture(format), "{format}");
        }
        // R10G10B10A2_UNORM, R8G8B8A8_UNORM, B8G8R8A8_UNORM, B8G8R8X8_UNORM.
        for format in [24, 28, 87, 88] {
            assert!(!float_picture(format), "{format}");
        }
    }
}
