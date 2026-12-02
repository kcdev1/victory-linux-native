//! Glass that marches for its reflections on screen, in the Series X
//! 1.0.2.1 build (`VICTORY_GLASS_SSR=1`, off unless set).
//!
//! What the title does (image offsets, read in our 1.0.2.1 executable):
//! before it traces reflection rays for one kind of surface (the word at
//! `[r14]`: 0 opaque, 1 see-through, 2 water) it runs a pre-pass, one of
//! six programs of its `sr_tracing` set, which are its passes 4 to 9 in
//! the order `shaders.rpf` holds them: `CS_RayPrePass_Opaque`,
//! `_Opaque_SSR`, `_Alpha`, `_Alpha_SSR`, `_Water`, `_Water_SSR`. The
//! `_SSR` ones march the ray over the screen's depth first, so that what
//! is in the picture is reflected without a traced ray. The block at
//! 0x3592841 picks the pass ([`pass`] is that block):
//! - `test cl, 5` (0x3592854) on `1 << kind`: only opaque and water may
//!   march;
//! - opaque marches when a setting (the float at 0xab4b8bc) is at least a
//!   constant (0x5fc6ed8); water always; see-through never;
//! - the pass is 4 + march + 2 x (kind is 1), or 8 + march for water.
//!
//! In our frame listings (run rt-run-a of 2026-12-01, 18 frames from 600
//! to 1203) the frames dispatch `CS_RayPrePass_Opaque_SSR`
//! (7168dd781ca7efb9) and `CS_RayPrePass_Alpha` (d2b169b82f67ec5b), and
//! none `CS_RayPrePass_Alpha_SSR` (edb8e66237fc38e6): the opaque pre-pass
//! marches, the see-through one does not. While the ray-tracing structure
//! builder is off every traced ray misses, so glass (windows, bottles, a
//! car's windscreen) reflects the sky probe alone.
//!
//! [`march`] makes the immediate of that `test` 7: see-through surfaces
//! then pass it as water does, and their pre-pass is 7,
//! `CS_RayPrePass_Alpha_SSR`, whatever the opaque setting says. Nothing
//! else of the block changes, and no other kind's pass does ([`pass`]'s
//! tests).
//!
//! The mechanism is the one zeex64's revictory found
//! (crates/victory-loader/src/glass_ssr.rs, b1d65e8); the site and the
//! block were read in our executable and the code here is our own.
// shortcut: Series X 1.0.2.1 only (a fixed offset, sixteen bytes compared);
// another build is left alone and says so. `CS_RayPrePass_Alpha_SSR` has
// not run on our host before this switch: the 5 s line of victory-gpu's
// `glass_ssr.rs` says whether the title dispatches it.

use crate::scale::Patch;

/// Where the pass block's `test cl, 5` is.
pub const TEST: usize = 0x3592854;

/// The sixteen bytes from [`TEST`] on, as the 1.0.2.1 build has them.
pub const TEST_BYTES: [u8; 16] = [
    0xf6, 0xc1, 0x05, // test cl, 5
    0x0f, 0x95, 0xc1, // setne cl
    0x89, 0xca, // mov edx, ecx
    0xf6, 0xd2, // not dl
    0x08, 0xc2, // or dl, al
    0xf6, 0xc2, 0x01, // test dl, 1
    0x74, // je (the opaque setting's compare)
];

/// The kinds that may march, as the build has them (opaque and water) and
/// with the see-through kind.
pub const MAY_MARCH: u8 = 0b101;
pub const MAY_MARCH_WITH_GLASS: u8 = 0b111;

/// What `VICTORY_GLASS_SSR`'s value asks for: on for `1` or `on`, off when
/// unset, empty, `0` or `off`; `Err` (off, to be logged) for anything else.
pub fn asked(value: Option<&str>) -> Result<bool, String> {
    match value.map(str::trim) {
        None | Some("" | "0") => Ok(false),
        Some("1") => Ok(true),
        Some(v) if v.eq_ignore_ascii_case("off") => Ok(false),
        Some(v) if v.eq_ignore_ascii_case("on") => Ok(true),
        Some(v) => Err(v.to_owned()),
    }
}

/// The patch that lets see-through surfaces march: [`TEST_BYTES`] with the
/// immediate [`MAY_MARCH_WITH_GLASS`]. All sixteen bytes are compared, one
/// differs.
pub fn march() -> Patch {
    let mut new = TEST_BYTES;
    new[2] = MAY_MARCH_WITH_GLASS;
    Patch {
        what: "glass reflections: the see-through pre-pass may march on screen (test cl, 5 -> 7)",
        rva: TEST,
        expect: TEST_BYTES.to_vec(),
        new: new.to_vec(),
    }
}

/// The pre-pass the title's block at 0x3592841 picks for surfaces of
/// `kind`, as a pass of `sr_tracing`, with `may_march` the `test`'s
/// immediate and `opaque_marches` what the opaque setting's compare gives.
/// For the tests and the reader; nothing at run time calls it.
pub fn pass(kind: u32, may_march: u8, opaque_marches: bool) -> u32 {
    // shlx ecx, 1, edi (the count's low five bits); setne al (kind != 0)
    let passes = ((1u32 << (kind & 31)) as u8) & may_march != 0;
    let other = kind != 0;
    // (not cl | al) & 1 == 0: opaque that passed the test.
    let march = if passes && !other {
        opaque_marches
    } else {
        other && passes
    };
    if kind == 2 {
        8 | u32::from(march)
    } else {
        4 + u32::from(march) + 2 * u32::from(kind == 1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn on_only_when_asked() {
        assert_eq!(asked(None), Ok(false));
        assert_eq!(asked(Some("")), Ok(false));
        assert_eq!(asked(Some(" ")), Ok(false));
        assert_eq!(asked(Some("0")), Ok(false));
        assert_eq!(asked(Some("off")), Ok(false));
        assert_eq!(asked(Some("1")), Ok(true));
        assert_eq!(asked(Some(" on ")), Ok(true));
        assert_eq!(asked(Some("ON")), Ok(true));
        assert_eq!(asked(Some("2")), Err("2".to_owned()));
        assert_eq!(asked(Some("yes")), Err("yes".to_owned()));
    }

    #[test]
    fn one_byte_of_the_block_changes() {
        let p = march();
        assert_eq!(p.rva, 0x3592854);
        assert_eq!(p.expect, TEST_BYTES);
        assert_eq!(p.new.len(), p.expect.len());
        let differing: Vec<usize> = (0..p.new.len())
            .filter(|&at| p.new[at] != p.expect[at])
            .collect();
        assert_eq!(differing, [2]);
        assert_eq!((p.expect[2], p.new[2]), (0x05, 0x07));
    }

    #[test]
    fn the_build_never_marches_for_glass() {
        for opaque in [false, true] {
            // Opaque: passes 4 and 5 by its setting; water always 9.
            assert_eq!(pass(0, MAY_MARCH, opaque), 4 + u32::from(opaque));
            assert_eq!(pass(1, MAY_MARCH, opaque), 6);
            assert_eq!(pass(2, MAY_MARCH, opaque), 9);
        }
    }

    #[test]
    fn with_the_patch_only_glass_changes_its_pass() {
        for opaque in [false, true] {
            assert_eq!(pass(1, MAY_MARCH_WITH_GLASS, opaque), 7);
            for kind in (0..32).filter(|&k| k != 1) {
                assert_eq!(
                    pass(kind, MAY_MARCH_WITH_GLASS, opaque),
                    pass(kind, MAY_MARCH, opaque),
                    "kind {kind}"
                );
            }
        }
    }

    #[test]
    fn refused_where_the_block_differs() {
        let p = [march()];
        let mut image = vec![0u8; TEST + TEST_BYTES.len()];
        image[TEST..].copy_from_slice(&TEST_BYTES);
        let read = |image: &[u8], rva: usize, len: usize| {
            image.get(rva..rva.checked_add(len)?).map(<[u8]>::to_vec)
        };
        assert_eq!(
            crate::scale::mismatch(&p, |rva, len| read(&image, rva, len)),
            None
        );
        // Patched already.
        image[TEST + 2] = MAY_MARCH_WITH_GLASS;
        assert_eq!(
            crate::scale::mismatch(&p, |rva, len| read(&image, rva, len)),
            Some(&p[0])
        );
        // Another build: the immediate as expected, a byte after it not.
        image[TEST + 2] = MAY_MARCH;
        image[TEST + 15] = 0x75;
        assert_eq!(
            crate::scale::mismatch(&p, |rva, len| read(&image, rva, len)),
            Some(&p[0])
        );
        // Outside the image.
        assert_eq!(
            crate::scale::mismatch(&p, |rva, len| read(&image[..TEST + 8], rva, len)),
            Some(&p[0])
        );
    }
}
