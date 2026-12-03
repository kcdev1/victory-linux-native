//! Texture feedback from mesh programs (`VICTORY_FEEDBACK_MESH=1`, off by
//! default; `victory-gpu`'s `feedback_mesh.rs` has the startup line and
//! the counters).
//!
//! Texture feedback (`emit::shader::texture_feedback`,
//! `VICTORY_TEXTURE_FEEDBACK`) makes a program set a bit for each texture
//! it picks from the view heap at an index it computes, so the host knows
//! which of those slots the title's draws read. Mesh programs were left
//! out: the mark picks one lane of a wave to write, and a mesh program has
//! no wave size to go by. So a texture that only mesh programs read was
//! never seen read, whatever the host did with that: served first when due
//! and queued when null (`VICTORY_SEEN_FIRST`), looked at first once
//! called done (`VICTORY_TEXTURE_DONE_LOOKS`), kept while its next copy is
//! made (`VICTORY_TEXTURE_SWAP`), kept from a let-go
//! (`VICTORY_SEEN_KEEP`), counted when null or popped out.
//!
//! The title's tint palettes are such textures: `MS_VS_TransformD` (the
//! decal and prop transform) loads its vertex colour from a
//! one-dimensional texture picked by an index of the material record
//! (`image_load` at `row * row size + the vertex's index`), and no pixel
//! program reads it. A palette that reads nothing gives a tint of 0: the
//! surface keeps its alpha and loses its colour (the cell's wall decal:
//! its source colour 0,0,0 at alpha 0.35 in the runs that show it dark).
//!
//! The rule: with texture feedback on (mode 1 or 2), a mesh program marks
//! too. Without wave operations: every lane that runs the read loads the
//! bit's dword and sets the bit if it is clear, so after the first lanes
//! of a frame the mark costs the others one load. Mode 2's test (only
//! programs with a UAV of their own) is a pixel program's early depth
//! test, which a mesh program has not: it marks in both modes.
//!
//! The switch is part of the shader cache key (`victory-gpu`'s
//! `shader_cache.rs`), held only while it is on, under its own name.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// `VICTORY_FEEDBACK_MESH`'s value: on for `1` or `on`, off for unset,
/// empty, `0` or `off`; `Err` for anything else (off then; the host logs
/// it).
pub fn parse(value: Option<&str>) -> Result<bool, String> {
    match value.map(str::trim) {
        None | Some("" | "0" | "off") => Ok(false),
        Some("1" | "on") => Ok(true),
        Some(other) => Err(other.to_owned()),
    }
}

/// Whether the rule is applied.
pub fn on() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_ON.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| parse(std::env::var("VICTORY_FEEDBACK_MESH").ok().as_deref()).unwrap_or(false))
}

#[cfg(test)]
thread_local! {
    /// A test's choice for [`on`], for its thread only.
    pub(crate) static TEST_ON: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Marks made in mesh programs this process translated (programs the
/// shader cache gave are not counted).
static MARKS: AtomicU64 = AtomicU64::new(0);

/// A mesh program's read was given its mark.
pub(crate) fn marked() {
    MARKS.fetch_add(1, Relaxed);
}

/// The marks made in mesh programs translated here.
pub fn marks() -> u64 {
    MARKS.load(Relaxed)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_switch_is_off_unless_set_to_1_or_on() {
        for off in [None, Some(""), Some("0"), Some("off"), Some(" 0 ")] {
            assert_eq!(parse(off), Ok(false), "{off:?}");
        }
        for on in [Some("1"), Some("on"), Some(" 1 ")] {
            assert_eq!(parse(on), Ok(true), "{on:?}");
        }
        assert_eq!(parse(Some("2")), Err("2".to_owned()));
        assert_eq!(parse(Some("yes")), Err("yes".to_owned()));
    }
}
