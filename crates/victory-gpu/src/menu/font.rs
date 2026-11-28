//! The built-in 5x7 bitmap font of the frame-rate counter and the settings
//! menu, and the rectangles that draw text with it: no shader (the host has
//! no HLSL compiler on Linux), only `ClearRenderTargetView` rectangles.
//!
//! A glyph is seven rows from the top, each the low five bits with the
//! leftmost pixel the highest. Capitals, digits, the punctuation the menu
//! writes, and the counter's lower-case `f p s m`; anything else is blank.

use windows::Win32::Foundation::RECT;

/// Font pixels of a glyph: columns, rows.
pub(crate) const GLYPH_WIDTH: i32 = 5;
pub(crate) const GLYPH_HEIGHT: i32 = 7;
/// Font pixels from one glyph to the next (a blank column between).
pub(crate) const ADVANCE: i32 = GLYPH_WIDTH + 1;

/// The glyph of `c`; characters without one are blank.
pub(crate) fn glyph(c: u8) -> [u8; 7] {
    match c {
        b'0' => [0b01110, 0b10001, 0b10011, 0b10101, 0b11001, 0b10001, 0b01110],
        b'1' => [0b00100, 0b01100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110],
        b'2' => [0b01110, 0b10001, 0b00001, 0b00010, 0b00100, 0b01000, 0b11111],
        b'3' => [0b11111, 0b00010, 0b00100, 0b00010, 0b00001, 0b10001, 0b01110],
        b'4' => [0b00010, 0b00110, 0b01010, 0b10010, 0b11111, 0b00010, 0b00010],
        b'5' => [0b11111, 0b10000, 0b11110, 0b00001, 0b00001, 0b10001, 0b01110],
        b'6' => [0b00110, 0b01000, 0b10000, 0b11110, 0b10001, 0b10001, 0b01110],
        b'7' => [0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b01000, 0b01000],
        b'8' => [0b01110, 0b10001, 0b10001, 0b01110, 0b10001, 0b10001, 0b01110],
        b'9' => [0b01110, 0b10001, 0b10001, 0b01111, 0b00001, 0b00010, 0b01100],
        b'A' => [0b01110, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001],
        b'B' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10001, 0b10001, 0b11110],
        b'C' => [0b01110, 0b10001, 0b10000, 0b10000, 0b10000, 0b10001, 0b01110],
        b'D' => [0b11100, 0b10010, 0b10001, 0b10001, 0b10001, 0b10010, 0b11100],
        b'E' => [0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b11111],
        b'F' => [0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b10000],
        b'G' => [0b01110, 0b10001, 0b10000, 0b10111, 0b10001, 0b10001, 0b01111],
        b'H' => [0b10001, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001],
        b'I' => [0b01110, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110],
        b'J' => [0b00111, 0b00010, 0b00010, 0b00010, 0b00010, 0b10010, 0b01100],
        b'K' => [0b10001, 0b10010, 0b10100, 0b11000, 0b10100, 0b10010, 0b10001],
        b'L' => [0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b11111],
        b'M' => [0b10001, 0b11011, 0b10101, 0b10101, 0b10001, 0b10001, 0b10001],
        b'N' => [0b10001, 0b10001, 0b11001, 0b10101, 0b10011, 0b10001, 0b10001],
        b'O' => [0b01110, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110],
        b'P' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10000, 0b10000, 0b10000],
        b'Q' => [0b01110, 0b10001, 0b10001, 0b10001, 0b10101, 0b10010, 0b01101],
        b'R' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10100, 0b10010, 0b10001],
        b'S' => [0b01111, 0b10000, 0b10000, 0b01110, 0b00001, 0b00001, 0b11110],
        b'T' => [0b11111, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100],
        b'U' => [0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110],
        b'V' => [0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01010, 0b00100],
        b'W' => [0b10001, 0b10001, 0b10001, 0b10101, 0b10101, 0b10101, 0b01010],
        b'X' => [0b10001, 0b10001, 0b01010, 0b00100, 0b01010, 0b10001, 0b10001],
        b'Y' => [0b10001, 0b10001, 0b01010, 0b00100, 0b00100, 0b00100, 0b00100],
        b'Z' => [0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b10000, 0b11111],
        b'.' => [0, 0, 0, 0, 0, 0b01100, 0b01100],
        b',' => [0, 0, 0, 0, 0b01100, 0b00100, 0b01000],
        b':' => [0, 0b01100, 0b01100, 0, 0b01100, 0b01100, 0],
        b';' => [0, 0b01100, 0b01100, 0, 0b01100, 0b00100, 0b01000],
        b'-' => [0, 0, 0, 0b11111, 0, 0, 0],
        b'+' => [0, 0b00100, 0b00100, 0b11111, 0b00100, 0b00100, 0],
        b'*' => [0, 0b00100, 0b10101, 0b01110, 0b10101, 0b00100, 0],
        b'/' => [0b00001, 0b00010, 0b00010, 0b00100, 0b01000, 0b01000, 0b10000],
        b'(' => [0b00010, 0b00100, 0b01000, 0b01000, 0b01000, 0b00100, 0b00010],
        b')' => [0b01000, 0b00100, 0b00010, 0b00010, 0b00010, 0b00100, 0b01000],
        b'<' => [0b00010, 0b00100, 0b01000, 0b10000, 0b01000, 0b00100, 0b00010],
        b'>' => [0b01000, 0b00100, 0b00010, 0b00001, 0b00010, 0b00100, 0b01000],
        b'=' => [0, 0, 0b11111, 0, 0b11111, 0, 0],
        b'\'' => [0b00100, 0b00100, 0b01000, 0, 0, 0, 0],
        b'%' => [0b11000, 0b11001, 0b00010, 0b00100, 0b01000, 0b10011, 0b00011],
        b'?' => [0b01110, 0b10001, 0b00001, 0b00010, 0b00100, 0, 0b00100],
        b'!' => [0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0, 0b00100],
        b'_' => [0, 0, 0, 0, 0, 0, 0b11111],
        b'f' => [0b00110, 0b01001, 0b01000, 0b11100, 0b01000, 0b01000, 0b01000],
        b'p' => [0, 0, 0b11110, 0b10001, 0b11110, 0b10000, 0b10000],
        b's' => [0, 0, 0b01110, 0b10000, 0b01110, 0b00001, 0b11110],
        b'm' => [0, 0, 0b11010, 0b10101, 0b10101, 0b10001, 0b10001],
        _ => [0; 7],
    }
}

/// The runs of lit pixels in a glyph row: (first column, past the last).
pub(crate) fn runs(row: u8) -> impl Iterator<Item = (i32, i32)> {
    let lit = move |x: i32| x < GLYPH_WIDTH && row >> (GLYPH_WIDTH - 1 - x) & 1 != 0;
    let mut x = 0;
    std::iter::from_fn(move || {
        while x < GLYPH_WIDTH && !lit(x) {
            x += 1;
        }
        if x >= GLYPH_WIDTH {
            return None;
        }
        let start = x;
        while lit(x) {
            x += 1;
        }
        Some((start, x))
    })
}

/// The blocks that light `glyph`, in font pixels: (left, top, right,
/// bottom). A run of a row and the same run in the rows below it are one
/// block (the strokes of `I`, `H` or `0` are one block each, not seven), so
/// a glyph takes about half the rectangles one per run would.
pub(crate) fn blocks(glyph: [u8; 7]) -> impl Iterator<Item = (i32, i32, i32, i32)> {
    // Runs already taken by a block from a row above.
    let mut taken = [0u8; 7];
    let has = move |row: u8, run: (i32, i32)| runs(row).any(|r| r == run);
    (0..GLYPH_HEIGHT as usize).flat_map(move |y| {
        let mut found = Vec::new();
        for run in runs(glyph[y]) {
            let mask = ((1u8 << (run.1 - run.0)) - 1) << (GLYPH_WIDTH - run.1);
            if taken[y] & mask != 0 {
                continue;
            }
            let mut end = y + 1;
            while end < GLYPH_HEIGHT as usize && has(glyph[end], run) {
                taken[end] |= mask;
                end += 1;
            }
            found.push((run.0, y as i32, run.1, end as i32));
        }
        found
    })
}

/// Rectangles in pixels for `text` with its top left at `(x, y)`, a font
/// pixel `scale` pixels, clipped to `clip`, pushed to `out` while it holds
/// fewer than `most`. Characters past `clip`'s right are left out.
pub(crate) fn text(text: &[u8], x: i32, y: i32, scale: i32, clip: RECT, most: usize, out: &mut Vec<RECT>) {
    for (i, &c) in text.iter().enumerate() {
        let x0 = x + i as i32 * ADVANCE * scale;
        if x0 >= clip.right {
            break;
        }
        for (left, top, right, bottom) in blocks(glyph(c)) {
            if out.len() >= most {
                return;
            }
            let r = RECT {
                left: (x0 + left * scale).max(clip.left),
                top: (y + top * scale).max(clip.top),
                right: (x0 + right * scale).min(clip.right),
                bottom: (y + bottom * scale).min(clip.bottom),
            };
            if r.left < r.right && r.top < r.bottom {
                out.push(r);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The characters the menu and the counter write.
    pub(crate) const DRAWN: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.,:;-+*/()<>='%?!_fpsm";

    fn lit(g: [u8; 7], x: i32, y: i32) -> bool {
        g[y as usize] >> (GLYPH_WIDTH - 1 - x) & 1 != 0
    }

    #[test]
    fn every_drawn_character_has_its_own_glyph() {
        for &c in DRAWN {
            let g = glyph(c);
            assert!(g.iter().any(|&row| row != 0), "{}", c as char);
            assert!(g.iter().all(|&row| row < 1 << GLYPH_WIDTH), "{}", c as char);
        }
        for (i, &a) in DRAWN.iter().enumerate() {
            for &b in &DRAWN[i + 1..] {
                assert_ne!(glyph(a), glyph(b), "{} and {}", a as char, b as char);
            }
        }
        assert_eq!(glyph(b' '), [0; 7]);
        assert_eq!(glyph(b'~'), [0; 7]);
    }

    #[test]
    fn blocks_light_exactly_the_glyph() {
        for c in 0..=255u8 {
            let g = glyph(c);
            let mut count = [[0u8; GLYPH_WIDTH as usize]; GLYPH_HEIGHT as usize];
            let mut n = 0;
            for (left, top, right, bottom) in blocks(g) {
                n += 1;
                assert!(0 <= left && left < right && right <= GLYPH_WIDTH);
                assert!(0 <= top && top < bottom && bottom <= GLYPH_HEIGHT);
                for y in top..bottom {
                    for x in left..right {
                        count[y as usize][x as usize] += 1;
                    }
                }
            }
            for y in 0..GLYPH_HEIGHT {
                for x in 0..GLYPH_WIDTH {
                    assert_eq!(count[y as usize][x as usize], u8::from(lit(g, x, y)), "{} ({x}, {y})", c as char);
                }
            }
            let per_run: usize = g.iter().map(|&row| runs(row).count()).sum();
            assert!(n <= per_run);
        }
        // Strokes merge: I is three blocks (top bar, stem, bottom bar).
        assert_eq!(blocks(glyph(b'I')).count(), 3);
        assert_eq!(blocks(glyph(b'H')).count(), 5);
    }

    #[test]
    fn text_rectangles_are_the_glyphs_at_scale() {
        let clip = RECT { left: 0, top: 0, right: 1000, bottom: 1000 };
        let mut out = Vec::new();
        text(b"AZ", 10, 20, 3, clip, usize::MAX, &mut out);
        let shown = |x: i32, y: i32| out.iter().any(|r| r.left <= x && x < r.right && r.top <= y && y < r.bottom);
        for (i, &c) in b"AZ".iter().enumerate() {
            for y in 0..GLYPH_HEIGHT {
                for x in 0..GLYPH_WIDTH {
                    let (px, py) = (10 + (i as i32 * ADVANCE + x) * 3 + 1, 20 + y * 3 + 1);
                    assert_eq!(shown(px, py), lit(glyph(c), x, y));
                }
            }
        }
        // Clipped and bounded.
        let small = RECT { left: 12, top: 22, right: 20, bottom: 30 };
        out.clear();
        text(b"WWWW", 10, 20, 3, small, 5, &mut out);
        assert!(out.len() <= 5 && !out.is_empty());
        for r in &out {
            assert!(r.left >= 12 && r.right <= 20 && r.top >= 22 && r.bottom <= 30 && r.left < r.right);
        }
    }
}
