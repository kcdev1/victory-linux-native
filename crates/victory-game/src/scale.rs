//! The internal render scale of the Series X 1.0.2.1 build, and pinning it.
//!
//! The title draws its 3D world at a dynamic scale of the output size and
//! stretches it back with its own temporal upscaler. On our host the card
//! is slow enough that the scale sits at its floor, 2/3 (2560x1440 scene
//! targets at a 3840x2160 output). The floor is an immediate float (2/3)
//! that the scale code loads as its minimum, right before it takes the
//! larger of that and the settings' maximum (`vmaxss xmm0, xmm0,
//! [rsi+0x90]`). [`render_scale`] writes the scale asked for over the
//! immediate and turns the `vmaxss` into a `vmovss` of the same operands,
//! so the minimum is the scale and the maximum is not taken into account:
//! the scale is fixed. The world is then drawn at `scale` of the output
//! size in both directions (0.5 at 3840x2160: 1920x1080).
//!
//! [`OWN_UPSCALER`] keeps the title's upscaler choice on its own (id 6):
//! `mov eax, 6` then `cmovne eax, ecx` picks FSR when the profile asks for
//! it, and the patch makes the `cmovne` a three-byte `nop`.
//!
//! [`WATCHDOG`] disarms the title's main-thread watchdog, which ends the
//! process (a write to address 0) when the main thread has not advanced
//! for about 30 one-second ticks.
//!
//! The offsets and bytes are those nvidia/main's afd84de12f (loader
//! hooks.rs, after vitutu1/victory-perf and ZigZagBoi1/ScarlettPort) found
//! in this build. Every patch names the bytes it expects, and is written
//! only when the executable is that build and the bytes are those.
// shortcut: their FSR scale and FSR size patches (a load repointed to a
// read-only 0.5, 0.4, 1/3 or 0.75, and a vtable slot) are for Series S,
// which picks FSR; FSR's programs do not translate here, and Series X
// keeps its own upscaler. Not ported.

/// First 16 hex digits of the BLAKE3 of the Series X 1.0.2.1 executable.
pub const BUILD_1_0_2_1: &str = "b99f876b74d4a77f";

/// The scale's floor in this build: today's scale on our host.
pub const FLOOR: f32 = 2.0 / 3.0;
/// The smallest scale taken; a smaller one is raised to it.
pub const SMALLEST: f32 = 0.2;

/// Whether `blake3_hex` (of the original executable) is the build these
/// patches are for.
pub fn is_1_0_2_1(blake3_hex: &str) -> bool {
    blake3_hex
        .get(..BUILD_1_0_2_1.len())
        .is_some_and(|prefix| prefix.eq_ignore_ascii_case(BUILD_1_0_2_1))
}

/// One code patch: the image must hold `expect` at `rva` before `new` (as
/// long) is written there.
#[derive(Debug, Clone, PartialEq)]
pub struct Patch {
    pub what: &'static str,
    pub rva: usize,
    pub expect: Vec<u8>,
    pub new: Vec<u8>,
}

/// The largest scale taken as the floor itself: 2/3 written out in
/// decimals (0.667, 0.6667) asks for today's scale, not for more pixels.
pub const FLOOR_TYPED: f32 = 0.667;

/// The scale `text` (`VICTORY_RENDER_SCALE`) asks for, or why it is refused.
/// A scale under [`SMALLEST`] is raised to it, and one up to [`FLOOR_TYPED`]
/// is lowered to [`FLOOR`]. Above that, a scale is refused unless
/// `above_floor` (`VICTORY_RENDER_SCALE_ABOVE_FLOOR=1`): the patch pins the
/// minimum and the maximum both, so nothing else holds it back, and 0.75 or
/// 0.9 draw 27% or 82% more pixels than today's 2/3 while live runs already
/// reach the 11.1-11.3 GB VRAM watchdog (and the card has been lost twice
/// to full VRAM). 1.0 or more is refused always: a full-size world at a
/// 3840x2160 output is more than our card and memory carry (on Series S,
/// scale 1.0 stopped at a breakpoint in the title at start).
pub fn parse(text: &str, above_floor: bool) -> Result<f32, String> {
    let scale: f32 = text
        .trim()
        .parse()
        .map_err(|_| format!("{text:?} is not a number"))?;
    if !scale.is_finite() || scale <= 0.0 {
        return Err(format!("{text:?} is not a scale above 0"));
    }
    if scale >= 1.0 {
        return Err(format!(
            "{scale} is 1.0 or more; take a scale under 1 (0.5: half width and height)"
        ));
    }
    if scale <= FLOOR_TYPED {
        return Ok(scale.clamp(SMALLEST, FLOOR));
    }
    if !above_floor {
        return Err(format!(
            "{scale} is above the title's floor of 2/3 (more pixels and video memory than \
             it draws on our host); take 0.667 or less, or set \
             VICTORY_RENDER_SCALE_ABOVE_FLOOR=1"
        ));
    }
    Ok(scale)
}

/// The two patches that fix the render scale at `scale`.
pub fn render_scale(scale: f32) -> [Patch; 2] {
    [
        Patch {
            what: "render scale: the own upscaler's minimum",
            rva: 0x28f1e7e,
            expect: FLOOR.to_le_bytes().to_vec(),
            new: scale.to_le_bytes().to_vec(),
        },
        Patch {
            what: "render scale: its maximum not taken (vmaxss -> vmovss)",
            rva: 0x28f1e87,
            // vmaxss xmm0, xmm0, [rsi+0x90]
            expect: vec![0xc5, 0xfa, 0x5f, 0x86, 0x90, 0, 0, 0],
            // vmovss xmm0, [rsi+0x90]
            new: vec![0xc5, 0xfa, 0x10, 0x86, 0x90, 0, 0, 0],
        },
    ]
}

/// The patch that keeps the title's own upscaler on every profile.
pub fn own_upscaler() -> Patch {
    Patch {
        what: "upscaler: always the title's own (cmovne -> nop)",
        rva: 0x7e9426,
        // cmovne eax, ecx
        expect: vec![0x0f, 0x45, 0xc1],
        // nop dword [rax]
        new: vec![0x0f, 0x1f, 0x00],
    }
}

/// The patches that disarm the title's main-thread watchdog: its loop
/// jumps over the handler call and the fallback fault after it, and the
/// handler's own fault (`mov dword [0], imm32`) becomes a `nop`. A stall
/// that ended the title after about 30 s then lasts as long as it lasts.
pub fn watchdog() -> [Patch; 2] {
    [
        Patch {
            what: "watchdog: the handler call and the fallback fault skipped",
            rva: 0x2215c27,
            // mov rax, [rip+disp32] (the handler)
            expect: vec![0x48, 0x8b, 0x05, 0x1a, 0x07, 0xfa, 0x04],
            // jmp +0x18 (the loop's normal path), then nops
            new: vec![0xeb, 0x18, 0x90, 0x90, 0x90, 0x90, 0x90],
        },
        Patch {
            what: "watchdog: the handler's fault (mov dword [0], imm32) a nop",
            rva: 0x23cf683,
            expect: vec![0xc7, 0x04, 0x25, 0, 0, 0, 0, 0x21, 0xd4, 0x8b, 0x4d],
            // an eleven-byte nop
            new: vec![0x66, 0x66, 0x2e, 0x0f, 0x1f, 0x84, 0, 0, 0, 0, 0],
        },
    ]
}

/// The first patch of `patches` that the image does not take as it is:
/// `read(rva, len)` gives the image's bytes there, `None` outside it. A
/// set of patches is written only when this is `None`, so that it is
/// written whole or not at all.
pub fn mismatch<'a>(
    patches: &'a [Patch],
    read: impl Fn(usize, usize) -> Option<Vec<u8>>,
) -> Option<&'a Patch> {
    patches.iter().find(|p| {
        p.new.len() != p.expect.len()
            || read(p.rva, p.expect.len()).is_none_or(|now| now != p.expect)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scales_up_to_the_floor_are_taken_and_tiny_ones_raised() {
        assert_eq!(parse("0.5", false), Ok(0.5));
        assert_eq!(parse(" 0.25 ", false), Ok(0.25));
        assert_eq!(parse("0.1", false), Ok(SMALLEST));
        assert_eq!(parse("0.6", false), Ok(0.6));
        assert!(parse("1", false).is_err());
        assert!(parse("1.0", false).is_err());
        assert!(parse("1.5", false).is_err());
        assert!(parse("0", false).is_err());
        assert!(parse("-0.5", false).is_err());
        assert!(parse("NaN", false).is_err());
        assert!(parse("inf", false).is_err());
        assert!(parse("half", false).is_err());
    }

    #[test]
    fn two_thirds_typed_out_is_the_floor() {
        assert_eq!(parse("0.667", false), Ok(FLOOR));
        assert_eq!(parse("0.6667", false), Ok(FLOOR));
        assert_eq!(parse("0.66666667", false), Ok(FLOOR));
        assert_eq!(render_scale(FLOOR)[0].new, render_scale(FLOOR)[0].expect);
    }

    #[test]
    fn above_the_floor_only_when_asked() {
        assert!(parse("0.668", false).is_err());
        assert!(parse("0.75", false).is_err());
        assert!(parse("0.9", false).is_err());
        assert_eq!(parse("0.75", true), Ok(0.75));
        assert_eq!(parse("0.9", true), Ok(0.9));
        assert_eq!(parse("0.5", true), Ok(0.5));
        assert!(parse("1", true).is_err());
        assert!(parse("1.5", true).is_err());
    }

    #[test]
    fn the_floor_is_the_builds_immediate() {
        // AB AA 2A 3F, as afd84de12f expects there.
        assert_eq!(FLOOR.to_le_bytes(), [0xab, 0xaa, 0x2a, 0x3f]);
    }

    #[test]
    fn every_patch_is_as_long_as_what_it_replaces() {
        let all = [
            &render_scale(0.5)[..],
            &[own_upscaler()][..],
            &watchdog()[..],
        ]
        .concat();
        assert!(all.iter().all(|p| p.new.len() == p.expect.len()));
        assert_eq!(render_scale(0.5)[0].new, 0.5f32.to_le_bytes());
    }

    #[test]
    fn only_the_build_is_patched() {
        assert!(is_1_0_2_1("b99f876b74d4a77f03af5f87"));
        assert!(is_1_0_2_1("B99F876B74D4A77F"));
        assert!(!is_1_0_2_1("b99f876b74d4a77e03af5f87"));
        assert!(!is_1_0_2_1("b99f87"));
    }

    #[test]
    fn a_set_is_written_whole_or_not_at_all() {
        let patches = render_scale(0.5);
        let mut image = vec![0u8; 0x28f1e87 + 8];
        image[0x28f1e7e..][..4].copy_from_slice(&patches[0].expect);
        image[0x28f1e87..][..8].copy_from_slice(&patches[1].expect);
        let read = |image: &[u8], rva: usize, len: usize| {
            image.get(rva..rva.checked_add(len)?).map(<[u8]>::to_vec)
        };
        assert_eq!(mismatch(&patches, |rva, len| read(&image, rva, len)), None);
        // Patched already (or another build at that place): the second
        // patch's bytes differ, nothing is written.
        image[0x28f1e87 + 2] = 0x10;
        assert_eq!(
            mismatch(&patches, |rva, len| read(&image, rva, len)),
            Some(&patches[1])
        );
        // Outside the image.
        assert_eq!(
            mismatch(&patches, |rva, len| read(&image[..0x100], rva, len)),
            Some(&patches[0])
        );
    }
}
