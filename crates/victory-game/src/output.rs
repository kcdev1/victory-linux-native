//! The output size of the Series X 1.0.2.1 build (`VICTORY_OUTPUT`), set
//! where the title applies its settings.
//!
//! What the title does (image offsets, read in our 1.0.2.1 executable):
//! the settings applier (0x22434a0; its one caller is 0x1d71397) passes
//! the output size held in the live settings (`[rsi+0x204]` width,
//! `[rsi+0x208]` height; 3840x2160 on Series X) to 0x2478130, which stores
//! it as the screen size (0xa9438cc, 0xa9438d0). That setter is the only
//! code with a direct (rip-relative) store to those two words, and the
//! applier's block holds its only two calls; stores through a pointer
//! would not show in that scan. When the height moved the block also calls
//! 0xd8c3a0. 0x5eb24f0 copies the screen size to 0x75e6fe0, the back
//! buffer maker (0x247ad10) reads that copy, and our swap chain is made at
//! the back buffers' size. The render size (0x7b4e10) reads the same two
//! settings words; the world is drawn at the upscaler's scale of it
//! (VICTORY_RENDER_SCALE pins that, crate::scale).
//!
//! `VICTORY_DISPLAY_MODE` (victory-gpu dxgi.rs) changes only the mode our
//! DXGI output lists, and nothing on this path reads that list.
//! `VICTORY_TITLE_RESOLUTION` (crate::modes) is another route: it caps the
//! title's own mode table and rewrites the size in settings.xml, and with
//! it the targets did shrink (TODO.md, fifth round). Which of the two moved
//! them, and what it left in the settings words and the screen size, was
//! not traced; the two switches are not taken together.
//!
//! [`applier`] rewrites the applier's block (0x224352b to 0x2243568, 61
//! bytes): it puts the size asked for into the two settings words, keeps
//! the old screen height in `ebp`, calls the setter with the new size, and
//! calls 0xd8c3a0 with `cl` = 1 when the height is not the old one. The two
//! words keep the size asked for, so readers of the settings that run
//! later (the render size among them) get it too; which readers run
//! before the applier was not established. The block writes `rbp`, `rcx`
//! and `rdx`, the registers the title's own size-change path writes there;
//! the function restores `rbp` and `rdi` (0x142243799) before anything
//! reads them again.
//!
//! The back buffers are carved from a fixed pool: 0x247ad45 picks 64 MiB
//! or 82 MiB (0x4000000 or 0x5200000, by what 0x75140 returns; which
//! profile gets which was not checked here). The title then stops at an
//! `int3` (0x247af2d) unless the pool's left-over, as an unsigned number,
//! is at most 2 MiB: a pool used up, not overfilled. A smaller output, or
//! 3840x2160 in the larger pool, leaves more over. [`pool_check`] raises
//! that bound to 2 GiB - 1, so the `int3` still comes when the left-over
//! is negative (more carved than the pool holds) and no longer when the
//! pool is only partly used. The pool keeps its size (title memory).
//!
//! The mechanism is the one dfmbrollins/victory-linux-nvidia found
//! (crates/victory-loader/src/resolution.rs); the sites were checked in
//! our executable and the code here is our own.
// shortcut: Series X 1.0.2.1 only (fixed offsets, compared byte for byte);
// another build leaves every site alone and says so.

use crate::scale::Patch;

/// The title's settings words for the output size are 0x204 and 0x208 of
/// the settings `rsi` points at.
const WIDTH_FIELD: [u8; 4] = [0x04, 0x02, 0x00, 0x00];
const HEIGHT_FIELD: [u8; 4] = [0x08, 0x02, 0x00, 0x00];

/// Where the block that applies the settings' size starts.
pub const APPLIER: usize = 0x224352b;
/// The screen size setter (`mov [width], ecx; mov [height], edx; ret`).
pub const SET_SCREEN_SIZE: usize = 0x2478130;
/// The screen width and height the setter stores.
pub const SCREEN_WIDTH: usize = 0xa9438cc;
pub const SCREEN_HEIGHT: usize = 0xa9438d0;
/// What the applier calls (with `cl` = 1) when the screen height changed.
pub const HEIGHT_CHANGED: usize = 0xd8c3a0;
/// The back buffer pool's left-over check (`cmp rax, 1FFFFFh`).
pub const POOL_CHECK: usize = 0x247af25;

/// The applier's block as the 1.0.2.1 build has it.
pub const APPLIER_BYTES: [u8; 61] = [
    0x8b, 0x0d, 0x9b, 0x03, 0x70, 0x08, // mov ecx, [screen width]
    0x8b, 0x86, 0x04, 0x02, 0x00, 0x00, // mov eax, [rsi+0x204]
    0x39, 0xc1, // cmp ecx, eax
    0x75, 0x0d, // jne +0x0d (the size-change path)
    0x8b, 0x96, 0x08, 0x02, 0x00, 0x00, // mov edx, [rsi+0x208]
    0xe8, 0xea, 0x4b, 0x23, 0x00, // call set screen size
    0xeb, 0x20, // jmp the end
    0x8b, 0xbe, 0x08, 0x02, 0x00, 0x00, // mov edi, [rsi+0x208]
    0x8b, 0x2d, 0x7c, 0x03, 0x70, 0x08, // mov ebp, [screen height]
    0x89, 0xc1, // mov ecx, eax
    0x89, 0xfa, // mov edx, edi
    0xe8, 0xd3, 0x4b, 0x23, 0x00, // call set screen size
    0x39, 0xfd, // cmp ebp, edi
    0x74, 0x07, // je the end
    0xb1, 0x01, // mov cl, 1
    0xe8, 0x38, 0x8e, 0xb4, 0xfe, // call height changed
];

/// The pool check as the build has it: `cmp rax, 1FFFFFh; jbe +1; int3`.
pub const POOL_CHECK_BYTES: [u8; 9] = [0x48, 0x3d, 0xff, 0xff, 0x1f, 0x00, 0x76, 0x01, 0xcc];

/// The pool check's bound once patched: 2 GiB - 1, the largest `cmp rax,
/// imm32` takes unsigned (the immediate is sign-extended).
pub const POOL_BOUND: u32 = 0x7fff_ffff;

/// The size `text` (`VICTORY_OUTPUT`) asks for: one of the title's own
/// modes (1280x720, 1664x936, 1920x1080, 2560x1440, 3840x2160), since the
/// device matches the settings against that table.
pub fn parse(text: &str) -> Result<(u32, u32), String> {
    crate::settings::parse_output_size(text).ok_or_else(|| {
        format!(
            "{text:?} is not one of the title's modes \
             (1280x720, 1664x936, 1920x1080, 2560x1440, 3840x2160)"
        )
    })
}

/// The `rel32` of an instruction at `at` (image offset of its first
/// byte) of `len` bytes whose last four are the displacement to `to`.
fn rel32(at: usize, len: usize, to: usize) -> [u8; 4] {
    ((to as i64 - (at + len) as i64) as i32).to_le_bytes()
}

/// The applier's block for `size`, as long as [`APPLIER_BYTES`]; it falls
/// through to the title's next instruction.
fn applier_code((width, height): (u32, u32)) -> Vec<u8> {
    let mut c = Vec::with_capacity(APPLIER_BYTES.len());
    // mov dword [rsi+0x204], width; mov dword [rsi+0x208], height
    c.extend([0xc7, 0x86]);
    c.extend(WIDTH_FIELD);
    c.extend(width.to_le_bytes());
    c.extend([0xc7, 0x86]);
    c.extend(HEIGHT_FIELD);
    c.extend(height.to_le_bytes());
    // mov ebp, [screen height]: the height before
    c.extend([0x8b, 0x2d]);
    c.extend(rel32(APPLIER + c.len() - 2, 6, SCREEN_HEIGHT));
    // mov ecx, width; mov edx, height; call set screen size
    c.push(0xb9);
    c.extend(width.to_le_bytes());
    c.push(0xba);
    c.extend(height.to_le_bytes());
    c.push(0xe8);
    c.extend(rel32(APPLIER + c.len() - 1, 5, SET_SCREEN_SIZE));
    // cmp ebp, height; je past the call
    c.extend([0x81, 0xfd]);
    c.extend(height.to_le_bytes());
    let skip = c.len();
    c.extend([0x74, 0]);
    // mov cl, 1; call height changed
    c.extend([0xb1, 0x01, 0xe8]);
    c.extend(rel32(APPLIER + c.len() - 1, 5, HEIGHT_CHANGED));
    // The rest is one nop: nop dword [rax+rax*1+0].
    let rest = APPLIER_BYTES.len() - c.len();
    debug_assert_eq!(rest, 5);
    c.extend([0x0f, 0x1f, 0x44, 0x00, 0x00]);
    c[skip + 1] = (APPLIER_BYTES.len() - (skip + 2)) as u8;
    c
}

/// The patch that makes the title apply `size` as its output size.
pub fn applier(size: (u32, u32)) -> Patch {
    Patch {
        what: "output size: the settings' size set to the one asked for, then applied",
        rva: APPLIER,
        expect: APPLIER_BYTES.to_vec(),
        new: applier_code(size),
    }
}

/// The patch that lets the back buffers leave part of their pool unused:
/// the bound of `cmp rax, imm32` goes from 2 MiB - 1 to [`POOL_BOUND`], so
/// only a negative left-over (wrapped) still reaches the `int3`.
pub fn pool_check() -> Patch {
    let mut new = POOL_CHECK_BYTES.to_vec();
    new[2..6].copy_from_slice(&POOL_BOUND.to_le_bytes());
    Patch {
        what: "output size: the back buffer pool may be left partly unused (overfilled still stops)",
        rva: POOL_CHECK,
        expect: POOL_CHECK_BYTES.to_vec(),
        new,
    }
}

/// The patches `VICTORY_OUTPUT` writes for `size`, in the order they are
/// written: the pool check first, for any size (3840x2160 in the 82 MiB
/// pool leaves more than 2 MiB over too), since it is harmless on its own
/// and the applier without it would stop the title at the `int3`; then the
/// applier.
pub fn patches(size: (u32, u32)) -> Vec<Patch> {
    vec![pool_check(), applier(size)]
}

/// The title's image as the patches see it.
pub trait Image {
    /// `len` bytes at `rva`; `None` outside the image.
    fn read(&self, rva: usize, len: usize) -> Option<Vec<u8>>;
    fn write(&mut self, rva: usize, bytes: &[u8]) -> Result<(), String>;
}

/// What became of one site.
#[derive(Debug, Clone, PartialEq)]
pub enum Outcome {
    Patched,
    /// Its bytes are not the build's: the first that differs, at this
    /// offset into the site.
    Differs(usize),
    /// Not inside the image.
    Outside,
    /// Its own bytes are the build's, but another site's are not: the
    /// set is written whole or not at all.
    OtherSiteDiffers,
    /// The write failed (maybe partly written); the sites before it in the
    /// set are written, those after it are not tried.
    Failed(String),
    /// Not tried: a site before it in the set failed to be written.
    NotTried,
}

/// Writes `patches` into `image` if every site holds the bytes it
/// expects, else none; the outcome of each site, in order.
pub fn apply(patches: &[Patch], image: &mut impl Image) -> Vec<Outcome> {
    let found: Vec<Option<Outcome>> = patches
        .iter()
        .map(|p| match image.read(p.rva, p.expect.len()) {
            None => Some(Outcome::Outside),
            Some(_) if p.new.len() != p.expect.len() => Some(Outcome::Failed(
                "replacement not as long as the bytes compared".to_owned(),
            )),
            Some(now) => now
                .iter()
                .zip(&p.expect)
                .position(|(a, b)| a != b)
                .map(Outcome::Differs),
        })
        .collect();
    if found.iter().any(Option::is_some) {
        return found
            .into_iter()
            .map(|f| f.unwrap_or(Outcome::OtherSiteDiffers))
            .collect();
    }
    let mut outcomes = Vec::with_capacity(patches.len());
    for p in patches {
        if outcomes.iter().any(|o| matches!(o, Outcome::Failed(_))) {
            outcomes.push(Outcome::NotTried);
            continue;
        }
        outcomes.push(match image.write(p.rva, &p.new) {
            Ok(()) => Outcome::Patched,
            Err(e) => Outcome::Failed(e),
        });
    }
    outcomes
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What one instruction of a block must hold, besides its first bytes.
    enum Holds {
        Nothing,
        /// A `rel32` in its last four bytes, reaching this image offset.
        Rel32(usize),
        /// A `rel8` in its last byte, reaching this offset into the block.
        Rel8(usize),
        /// A 32-bit value in its last four bytes (a field offset or an
        /// immediate).
        Word(u32),
        /// `mov dword [rsi+field], value`: the field, then the value.
        Store(u32, u32),
    }
    use Holds::*;

    /// Walks `code` (placed at [`APPLIER`]) instruction by instruction:
    /// each starts with its opcode bytes, is as long as listed and holds
    /// what is listed; together they cover the block exactly.
    fn walk(code: &[u8], insns: &[(&[u8], usize, Holds)]) {
        let word = |end: usize| u32::from_le_bytes(code[end - 4..end].try_into().unwrap());
        let mut at = 0;
        for (n, (opcode, len, holds)) in insns.iter().enumerate() {
            let end = at + len;
            assert!(code[at..end].starts_with(opcode), "instruction {n} at {at}");
            match *holds {
                Nothing => {}
                Rel32(to) => {
                    let next = (APPLIER + end) as i64;
                    assert_eq!(next + i64::from(word(end) as i32), to as i64, "instruction {n}");
                }
                Rel8(to) => assert_eq!(end as i64 + i64::from(code[end - 1] as i8), to as i64),
                Word(value) => assert_eq!(word(end), value, "instruction {n}"),
                Store(field, value) => {
                    assert_eq!(word(at + 6), field, "instruction {n}");
                    assert_eq!(word(end), value, "instruction {n}");
                }
            }
            at = end;
        }
        assert_eq!(at, code.len(), "the instructions cover the block");
    }

    #[test]
    fn only_the_titles_modes_are_taken() {
        assert_eq!(parse("1920x1080"), Ok((1920, 1080)));
        assert_eq!(parse(" 1280X720 "), Ok((1280, 720)));
        assert_eq!(parse("3840x2160"), Ok((3840, 2160)));
        assert!(parse("1600x900").is_err());
        assert!(parse("1080p").is_err());
        assert!(parse("").is_err());
    }

    /// The bytes compared are the title's block as its disassembly reads:
    /// width check, the same-size path, the size-change path.
    #[test]
    fn the_applier_table_is_the_titles_block() {
        walk(
            &APPLIER_BYTES,
            &[
                (&[0x8b, 0x0d], 6, Rel32(SCREEN_WIDTH)),
                (&[0x8b, 0x86], 6, Word(0x204)),
                (&[0x39, 0xc1], 2, Nothing),
                (&[0x75], 2, Rel8(29)),
                (&[0x8b, 0x96], 6, Word(0x208)),
                (&[0xe8], 5, Rel32(SET_SCREEN_SIZE)),
                (&[0xeb], 2, Rel8(61)),
                (&[0x8b, 0xbe], 6, Word(0x208)),
                (&[0x8b, 0x2d], 6, Rel32(SCREEN_HEIGHT)),
                (&[0x89, 0xc1], 2, Nothing),
                (&[0x89, 0xfa], 2, Nothing),
                (&[0xe8], 5, Rel32(SET_SCREEN_SIZE)),
                (&[0x39, 0xfd], 2, Nothing),
                (&[0x74], 2, Rel8(61)),
                (&[0xb1, 0x01], 2, Nothing),
                (&[0xe8], 5, Rel32(HEIGHT_CHANGED)),
            ],
        );
        assert_eq!(u32::from_le_bytes(WIDTH_FIELD), 0x204);
        assert_eq!(u32::from_le_bytes(HEIGHT_FIELD), 0x208);
    }

    /// The new block for `(w, h)`: both stores, the old height, the
    /// setter, the height test, the height-changed call, one nop.
    fn new_block_holds(w: u32, h: u32) {
        walk(
            &applier_code((w, h)),
            &[
                (&[0xc7, 0x86], 10, Store(0x204, w)),
                (&[0xc7, 0x86], 10, Store(0x208, h)),
                (&[0x8b, 0x2d], 6, Rel32(SCREEN_HEIGHT)),
                (&[0xb9], 5, Word(w)),
                (&[0xba], 5, Word(h)),
                (&[0xe8], 5, Rel32(SET_SCREEN_SIZE)),
                (&[0x81, 0xfd], 6, Word(h)),
                (&[0x74], 2, Rel8(61)),
                (&[0xb1, 0x01], 2, Nothing),
                (&[0xe8], 5, Rel32(HEIGHT_CHANGED)),
                (&[0x0f, 0x1f, 0x44, 0x00, 0x00], 5, Nothing),
            ],
        );
    }

    #[test]
    fn the_new_block_stores_the_size_then_applies_it() {
        for size in [(1280, 720), (1664, 936), (1920, 1080), (2560, 1440), (3840, 2160)] {
            new_block_holds(size.0, size.1);
        }
    }

    #[test]
    fn the_pool_check_keeps_stopping_an_overfilled_pool() {
        let p = pool_check();
        assert_eq!(p.new.len(), p.expect.len());
        // Only the bound changes; the jbe and the int3 stay.
        assert_eq!(p.new[..2], p.expect[..2]);
        assert_eq!(p.new[6..], p.expect[6..]);
        let bound = i64::from(i32::from_le_bytes(p.new[2..6].try_into().unwrap()));
        assert_eq!(bound, i64::from(POOL_BOUND), "positive once sign-extended");
        // 3840x2160 buffers that fill the 64 MiB pool leave 18 MiB of the
        // 82 MiB one: the 2 MiB bound stopped there, the new one passes.
        let left = (0x520_0000u64 - 0x400_0000) as i64;
        assert!(left > 0x1f_ffff && left <= bound);
        // A wrapped left-over is still above the bound.
        assert!((-0x1000i64) as u64 > bound as u64);
    }

    #[test]
    fn the_pool_check_is_written_first_at_every_size() {
        for size in [(1280, 720), (1920, 1080), (3840, 2160)] {
            let set = patches(size);
            assert_eq!(set.iter().map(|p| p.rva).collect::<Vec<_>>(), [POOL_CHECK, APPLIER]);
        }
    }

    impl Image for Vec<u8> {
        fn read(&self, rva: usize, len: usize) -> Option<Vec<u8>> {
            self.get(rva..rva.checked_add(len)?).map(<[u8]>::to_vec)
        }
        fn write(&mut self, rva: usize, bytes: &[u8]) -> Result<(), String> {
            let place = self.get_mut(rva..rva + bytes.len()).ok_or("outside")?;
            place.copy_from_slice(bytes);
            Ok(())
        }
    }

    /// A synthetic image with the build's bytes at both sites.
    fn build_image() -> Vec<u8> {
        let mut image = vec![0xcc; POOL_CHECK + 0x20];
        image[APPLIER..][..APPLIER_BYTES.len()].copy_from_slice(&APPLIER_BYTES);
        image[POOL_CHECK..][..POOL_CHECK_BYTES.len()].copy_from_slice(&POOL_CHECK_BYTES);
        image
    }

    #[test]
    fn matching_sites_are_patched() {
        let mut image = build_image();
        let set = patches((1920, 1080));
        assert_eq!(apply(&set, &mut image), [Outcome::Patched, Outcome::Patched]);
        assert_eq!(image[APPLIER..][..61], applier_code((1920, 1080)));
        assert_eq!(image[POOL_CHECK..][..9], pool_check().new);
        // Everything else as it was.
        let mut rest = image.clone();
        rest[APPLIER..][..61].copy_from_slice(&APPLIER_BYTES);
        rest[POOL_CHECK..][..9].copy_from_slice(&POOL_CHECK_BYTES);
        assert_eq!(rest, build_image());
        // A second time the bytes are no longer the build's (the bound's
        // first two bytes, ff ff, are the same in both).
        assert_eq!(apply(&set, &mut image), [Outcome::Differs(4), Outcome::Differs(0)]);
    }

    #[test]
    fn a_site_that_differs_leaves_the_set_alone() {
        // Another build: one byte of the applier's block moved.
        let mut image = build_image();
        image[APPLIER + 23] ^= 1;
        let before = image.clone();
        assert_eq!(
            apply(&patches((1920, 1080)), &mut image),
            [Outcome::OtherSiteDiffers, Outcome::Differs(23)]
        );
        assert_eq!(image, before, "nothing written");
        // The int3 already a nop (VICTORY_TITLE_RESOLUTION's patch).
        let mut image = build_image();
        image[POOL_CHECK + 8] = 0x90;
        let before = image.clone();
        assert_eq!(
            apply(&patches((1280, 720)), &mut image),
            [Outcome::Differs(8), Outcome::OtherSiteDiffers]
        );
        assert_eq!(image, before);
        // An image too small for the pool check.
        let mut short = build_image()[..POOL_CHECK + 4].to_vec();
        let before = short.clone();
        assert_eq!(
            apply(&patches((1920, 1080)), &mut short),
            [Outcome::Outside, Outcome::OtherSiteDiffers]
        );
        assert_eq!(short, before);
    }

    /// An image whose writes fail from the `n`th on.
    struct FailsFrom(Vec<u8>, usize);
    impl Image for FailsFrom {
        fn read(&self, rva: usize, len: usize) -> Option<Vec<u8>> {
            self.0.read(rva, len)
        }
        fn write(&mut self, rva: usize, bytes: &[u8]) -> Result<(), String> {
            if self.1 == 0 {
                return Err("protection not changed".to_owned());
            }
            self.1 -= 1;
            self.0.write(rva, bytes)
        }
    }

    #[test]
    fn a_failed_write_leaves_the_applier_as_the_title_has_it() {
        // The second write (the applier) fails: the pool check alone is
        // written, and the title's own block still runs.
        let mut image = FailsFrom(build_image(), 1);
        let out = apply(&patches((1920, 1080)), &mut image);
        assert_eq!(out[0], Outcome::Patched);
        assert!(matches!(out[1], Outcome::Failed(_)));
        assert_eq!(image.0[APPLIER..][..61], APPLIER_BYTES);
        // The first fails: nothing else is tried.
        let mut image = FailsFrom(build_image(), 0);
        let out = apply(&patches((1920, 1080)), &mut image);
        assert!(matches!(out[0], Outcome::Failed(_)));
        assert_eq!(out[1], Outcome::NotTried);
        assert_eq!(image.0, build_image());
    }
}
