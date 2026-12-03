//! Texture feedback from mesh programs (`VICTORY_FEEDBACK_MESH=1`, off by
//! default): the host's side of `victory_shader::feedback_mesh`, which is
//! the switch's startup line and the counters that say the rule engaged.
//!
//! The rule itself is the translator's: with texture feedback on
//! (`VICTORY_TEXTURE_FEEDBACK=1` or `2`), a mesh program sets the bit of
//! each texture it picks from the view heap too (`crate::feedback` reads
//! the bits). The title's tint palettes are read by mesh programs alone
//! (`MS_VS_TransformD`: a one-dimensional texture picked by an index of
//! the material record), so until now the host never saw them read: not
//! served first nor queued when null (`VICTORY_SEEN_FIRST`), looked at
//! last once called done (`VICTORY_TEXTURE_DONE_LOOKS`), not kept through
//! a change of view (`VICTORY_TEXTURE_SWAP`), not counted when null or
//! popped out (`crate::feedback`, `crate::popout`). Nothing changes here
//! in what the host does with a slot seen read: those rules now see these
//! slots.
//!
//! Counted, and said every 5 s while the switch is on:
//! - the mesh programs this run knows (translated here or found in the
//!   shader cache, which keys on the switch) whose translation marks, and
//!   the marks written by the translations made here;
//! - the draws of the 5 s with such a mesh program (each binds the bits).
//!
//! What it finds is on texture feedback's own lines (`crate::feedback`:
//! slots seen read that are null, due, stuck) and on the lines of the
//! rules above.
//!
//! Frame time: with the switch on, in a mesh program that picks a texture
//! by index, one load of the bit's dword per lane that runs the read (and
//! an atomic OR for the lanes that find the bit clear: the first of a
//! frame), and one root parameter set per draw with such a program. With
//! it unset: one read of the switch per program whose translation becomes
//! known.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// Whether the rule is on in this run, decided once (and logged).
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let value = std::env::var("VICTORY_FEEDBACK_MESH").ok();
        let on = victory_shader::feedback_mesh::parse(value.as_deref()).unwrap_or_else(|bad| {
            tracing::warn!(value = %bad, "VICTORY_FEEDBACK_MESH is 1, on, 0 or off: off");
            false
        });
        if on {
            let mode = crate::descriptor::host::texture_feedback_switch();
            if mode == 0 {
                tracing::warn!(
                    "VICTORY_FEEDBACK_MESH=1 does nothing without VICTORY_TEXTURE_FEEDBACK=1 or 2: no program marks"
                );
            }
            tracing::info!(
                mode,
                "texture feedback from mesh programs: a mesh program marks the textures it picks from the view heap \
                 too (the title's tint palettes), every lane that runs the read, so the rules that go by slots seen \
                 read see them (VICTORY_FEEDBACK_MESH=1)"
            );
        }
        on
    })
}

/// Mesh programs known to this run whose translation marks.
static PROGRAMS: AtomicU64 = AtomicU64::new(0);
/// Draws with such a program since the last line.
static DRAWS: AtomicU64 = AtomicU64::new(0);

/// The translation of a program of `stage` is known (made here or found in
/// the shader cache); `root_uavs` are its root UAV slots.
pub(crate) fn program(stage: &str, root_uavs: &[u8]) {
    if stage == "mesh" && root_uavs.contains(&victory_shader::emit::SLOT_SEEN) && on() {
        PROGRAMS.fetch_add(1, Relaxed);
    }
}

/// A draw binds the bits for a program of `stage`.
pub(crate) fn bound(stage: &str) {
    if stage == "mesh" && on() {
        DRAWS.fetch_add(1, Relaxed);
    }
}

/// The counters line, every 5 s while the rule is on (`None` otherwise).
pub(crate) fn line() -> Option<String> {
    if !on() {
        return None;
    }
    Some(text(PROGRAMS.load(Relaxed), victory_shader::feedback_mesh::marks(), DRAWS.swap(0, Relaxed)))
}

/// [`line`]'s text from the counters.
fn text(programs: u64, marks: u64, draws: u64) -> String {
    format!(
        "texture feedback from mesh programs (VICTORY_FEEDBACK_MESH=1): mesh programs that mark {programs} (marks \
         written by the translations made here {marks}; the others came from the shader cache, keyed on the \
         switch); draws with one in 5 s {draws}"
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_line_says_programs_marks_and_draws() {
        let line = text(41, 7, 1234);
        assert!(line.contains("(VICTORY_FEEDBACK_MESH=1)"), "{line}");
        assert!(line.contains("mesh programs that mark 41 "), "{line}");
        assert!(line.contains("made here 7;"), "{line}");
        assert!(line.contains("draws with one in 5 s 1234"), "{line}");
    }
}
