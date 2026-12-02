//! Glass that marches for its reflections on screen (`VICTORY_GLASS_SSR=1`,
//! off unless set): the host's side, which is the counters that say whether
//! the rule engaged.
//!
//! The rule itself is a patch of the title's code, written by the launcher
//! before the title starts (`victory_game::glass`, after zeex64's
//! revictory, crates/victory-loader/src/glass_ssr.rs, b1d65e8): the
//! title's reflection pre-pass for see-through surfaces becomes
//! `sr_tracing:CS_RayPrePass_Alpha_SSR`, which marches each ray over the
//! screen first, instead of `CS_RayPrePass_Alpha`, which does not. The
//! launcher's line at the start says whether it was written ("glass
//! reflections ..."); nothing changes here, the title only dispatches
//! another of its own programs.
//!
//! Counted, and said every 5 s while the switch is on: the dispatches of
//! either program in the 5 s, direct and indirect. The rule is engaged
//! when the marching one runs and the other does not; when the plain one
//! still runs the patch was refused (another build, or the block's bytes
//! differ).
//!
//! Frame time: with the switch on, one scan of each compute container the
//! title passes for the two names, and a compare per dispatch. With it
//! unset: one read of the switch per container and per dispatch.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// The see-through pre-pass that marches on screen, by its name in the
/// container (`CS_RayPrePass_Alpha_SSR_..._Wrapped`), and the start of
/// both programs' names (the plain one: `CS_RayPrePass_Alpha_..._Wrapped`).
const MARCHING: &[u8] = b"CS_RayPrePass_Alpha_SSR";
const EITHER: &[u8] = b"CS_RayPrePass_Alpha";

/// `VICTORY_GLASS_SSR`'s value, read as the launcher reads it
/// (`victory_game::glass::asked`): on for `1` or `on`, off when unset,
/// empty, `0` or `off`; `Err` (off) for anything else.
fn parse(value: Option<&str>) -> Result<bool, String> {
    match value.map(str::trim) {
        None | Some("" | "0") => Ok(false),
        Some("1") => Ok(true),
        Some(v) if v.eq_ignore_ascii_case("off") => Ok(false),
        Some(v) if v.eq_ignore_ascii_case("on") => Ok(true),
        Some(v) => Err(v.to_owned()),
    }
}

/// Whether the switch is on in this run, decided once (and logged).
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let value = std::env::var("VICTORY_GLASS_SSR").ok();
        let on = parse(value.as_deref()).unwrap_or_else(|bad| {
            tracing::warn!(value = %bad, "VICTORY_GLASS_SSR is 1, on, 0 or off: off");
            false
        });
        if on {
            tracing::info!(
                "glass reflections: the title's see-through reflection pre-pass was asked to march on screen \
                 (VICTORY_GLASS_SSR=1, a patch of the title's code written at the start); its dispatches are counted \
                 every 5 s"
            );
        }
        on
    })
}

/// What compute container `bytes` is to the rule: `Some(true)` for the
/// see-through pre-pass that marches on screen, `Some(false)` for the one
/// that does not, `None` for any other program.
fn prepass_of(bytes: &[u8]) -> Option<bool> {
    let named = |name: &[u8]| bytes.windows(name.len()).any(|w| w == name);
    if named(MARCHING) {
        Some(true)
    } else if named(EITHER) {
        Some(false)
    } else {
        None
    }
}

/// [`prepass_of`] while the switch is on; `None` for every program while
/// it is not (nothing is looked at then).
pub(crate) fn prepass(stage: &str, bytes: &[u8]) -> Option<bool> {
    if stage != "compute" || !on() {
        return None;
    }
    prepass_of(bytes)
}

/// Dispatches of the see-through pre-pass: the plain one, the marching one.
static DISPATCHED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// A dispatch (direct or indirect) of host pipeline `p` was recorded.
pub(crate) fn dispatched(p: &crate::pipeline::host::HostPipeline) {
    if let Some(marching) = p.stages.first().and_then(|s| s.shader.glass_prepass) {
        DISPATCHED[usize::from(marching)].fetch_add(1, Relaxed);
    }
}

/// The counters line, every 5 s while the switch is on (`None` otherwise).
pub(crate) fn line() -> Option<String> {
    if !on() {
        return None;
    }
    let [plain, marching] = [0, 1].map(|n| DISPATCHED[n].swap(0, Relaxed));
    Some(text(plain, marching))
}

/// [`line`]'s text from the counters.
fn text(plain: u64, marching: u64) -> String {
    format!(
        "glass reflections (VICTORY_GLASS_SSR=1): dispatches of the see-through pre-pass in 5 s: {marching} marching \
         on screen (CS_RayPrePass_Alpha_SSR), {plain} not (CS_RayPrePass_Alpha): {}",
        match (plain, marching) {
            (0, 0) => "none ran",
            (0, _) => "the rule is engaged",
            (_, 0) => "NOT engaged, the title's code was not patched (the start's \"glass reflections\" line says why)",
            _ => "both ran, the rule holds for a part of them only",
        }
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn on_only_when_asked() {
        assert_eq!(parse(None), Ok(false));
        assert_eq!(parse(Some("")), Ok(false));
        assert_eq!(parse(Some("0")), Ok(false));
        assert_eq!(parse(Some("off")), Ok(false));
        assert_eq!(parse(Some("1")), Ok(true));
        assert_eq!(parse(Some(" on ")), Ok(true));
        assert!(parse(Some("2")).is_err());
        assert!(parse(Some("count")).is_err());
    }

    #[test]
    fn names_the_two_see_through_pre_passes() {
        assert_eq!(prepass_of(b"DXBC sr_tracing:CS_RayPrePass_Alpha_SSR_a80bdf75_Wrapped\0"), Some(true));
        assert_eq!(prepass_of(b"DXBC sr_tracing:CS_RayPrePass_Alpha_a80bdf75_Wrapped\0"), Some(false));
        for other in [
            &b"CS_RayPrePass_Opaque_SSR_a80bdf75_Wrapped\0"[..],
            b"CS_RayPrePass_Opaque_a80bdf75_Wrapped\0",
            b"CS_RayPrePass_Water_SSR_5f27049d_Wrapped\0",
            b"CS_RayPrePass_Water_5f27049d_Wrapped\0",
            b"CS_Tiling_Generate_Alpha_a80bdf75_Wrapped\0",
            b"CS_TemporalResolve1_Alpha_a80bdf75_Wrapped\0",
            b"",
        ] {
            assert_eq!(prepass_of(other), None);
        }
    }

    #[test]
    fn the_line_says_whether_the_rule_engaged() {
        assert_eq!(
            text(0, 150),
            "glass reflections (VICTORY_GLASS_SSR=1): dispatches of the see-through pre-pass in 5 s: 150 marching on \
             screen (CS_RayPrePass_Alpha_SSR), 0 not (CS_RayPrePass_Alpha): the rule is engaged"
        );
        assert!(text(150, 0).ends_with(
            "0 marching on screen (CS_RayPrePass_Alpha_SSR), 150 not (CS_RayPrePass_Alpha): NOT engaged, the title's \
             code was not patched (the start's \"glass reflections\" line says why)"
        ));
        assert!(text(0, 0).ends_with(": none ran"));
        assert!(text(3, 147).ends_with(": both ran, the rule holds for a part of them only"));
    }
}
