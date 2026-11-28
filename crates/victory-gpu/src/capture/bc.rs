//! Block-compressed texels decoded on the CPU, for texture dumps
//! (`VICTORY_DUMP_COPIES`, `VICTORY_DUMP_SOURCES`): BC1 to BC5 and BC7, to
//! 8-bit RGBA. Values come out as stored (an sRGB format's bytes are not
//! made linear). BC6H is not decoded.

/// The block family of DXGI format `format` and its bytes per 4x4 block,
/// for the formats [`decode`] knows (BC6H too, which it does not decode).
pub(super) fn family(format: u32) -> Option<(&'static str, usize)> {
    Some(match format {
        70..=72 => ("bc1", 8),
        73..=75 => ("bc2", 16),
        76..=78 => ("bc3", 16),
        79..=81 => ("bc4", 8),
        82..=84 => ("bc5", 16),
        94..=96 => ("bc6h", 16),
        97..=99 => ("bc7", 16),
        _ => return None,
    })
}

/// `bw` by `bh` blocks of `format`, rows of blocks `pitch` bytes apart in
/// `rows`, as RGBA rows of `4 * bw` texels. `None` for a format not
/// decoded (BC6H, not block-compressed) or rows too short.
pub(super) fn decode(format: u32, bw: usize, bh: usize, pitch: usize, rows: &[u8]) -> Option<Vec<u8>> {
    let (kind, bytes) = family(format)?;
    if kind == "bc6h" || bw == 0 || bh == 0 || rows.len() < pitch * (bh - 1) + bw * bytes {
        return None;
    }
    let width = bw * 4;
    let mut out = vec![0u8; width * bh * 4 * 4];
    for by in 0..bh {
        for bx in 0..bw {
            let block = &rows[by * pitch + bx * bytes..][..bytes];
            let texels = match kind {
                "bc1" => bc1(block, true),
                "bc2" => bc2(block),
                "bc3" => bc3(block),
                "bc4" => bc4(block),
                "bc5" => bc5(block),
                _ => bc7(block.try_into().ok()?),
            };
            for (i, t) in texels.iter().enumerate() {
                let (x, y) = (bx * 4 + i % 4, by * 4 + i / 4);
                out[(y * width + x) * 4..][..4].copy_from_slice(t);
            }
        }
    }
    Some(out)
}

fn rgb565(c: u16) -> [u32; 3] {
    let (r, g, b) = (u32::from(c >> 11), u32::from(c >> 5 & 0x3f), u32::from(c & 0x1f));
    [r << 3 | r >> 2, g << 2 | g >> 4, b << 3 | b >> 2]
}

/// The colour half of a BC1, BC2 or BC3 block (8 bytes). `alpha_mode`: BC1,
/// where `c0 <= c1` selects three colours and transparent black; BC2 and
/// BC3 always use four colours.
fn bc1(block: &[u8], alpha_mode: bool) -> [[u8; 4]; 16] {
    let c0 = u16::from_le_bytes([block[0], block[1]]);
    let c1 = u16::from_le_bytes([block[2], block[3]]);
    let (a, b) = (rgb565(c0), rgb565(c1));
    let mix = |wa: u32, wb: u32, d: u32| -> [u8; 4] {
        let c = [0, 1, 2].map(|i| ((wa * a[i] + wb * b[i] + d / 2) / d) as u8);
        [c[0], c[1], c[2], 255]
    };
    let palette = if !alpha_mode || c0 > c1 {
        [mix(1, 0, 1), mix(0, 1, 1), mix(2, 1, 3), mix(1, 2, 3)]
    } else {
        [mix(1, 0, 1), mix(0, 1, 1), mix(1, 1, 2), [0, 0, 0, 0]]
    };
    let indices = u32::from_le_bytes([block[4], block[5], block[6], block[7]]);
    std::array::from_fn(|i| palette[(indices >> (2 * i) & 3) as usize])
}

/// A BC4 channel (8 bytes: two endpoints, sixteen 3-bit indices).
fn channel(block: &[u8]) -> [u8; 16] {
    let (a, b) = (u32::from(block[0]), u32::from(block[1]));
    let palette: [u8; 8] = std::array::from_fn(|i| {
        let i = i as u32;
        match i {
            0 => a as u8,
            1 => b as u8,
            _ if a > b => (((8 - i) * a + (i - 1) * b + 3) / 7) as u8,
            6 => 0,
            7 => 255,
            _ => (((6 - i) * a + (i - 1) * b + 2) / 5) as u8,
        }
    });
    let mut bits = 0u64;
    for (i, &byte) in block[2..8].iter().enumerate() {
        bits |= u64::from(byte) << (8 * i);
    }
    std::array::from_fn(|i| palette[(bits >> (3 * i) & 7) as usize])
}

fn bc2(block: &[u8]) -> [[u8; 4]; 16] {
    let mut out = bc1(&block[8..], false);
    for (i, t) in out.iter_mut().enumerate() {
        let a = block[i / 2] >> (4 * (i % 2)) & 0xf;
        t[3] = a << 4 | a;
    }
    out
}

fn bc3(block: &[u8]) -> [[u8; 4]; 16] {
    let mut out = bc1(&block[8..], false);
    let alpha = channel(&block[..8]);
    for (t, a) in out.iter_mut().zip(alpha) {
        t[3] = a;
    }
    out
}

fn bc4(block: &[u8]) -> [[u8; 4]; 16] {
    channel(block).map(|r| [r, r, r, 255])
}

fn bc5(block: &[u8]) -> [[u8; 4]; 16] {
    let (r, g) = (channel(&block[..8]), channel(&block[8..]));
    std::array::from_fn(|i| [r[i], g[i], 0, 255])
}

/// BC7 two-subset partitions: bit `i` set puts texel `i` in subset 1.
const PARTITIONS_2: [u16; 64] = [
    0xcccc, 0x8888, 0xeeee, 0xecc8, 0xc880, 0xfeec, 0xfec8, 0xec80, 0xc800, 0xffec, 0xfe80, 0xe800, 0xffe8, 0xff00,
    0xfff0, 0xf000, 0xf710, 0x008e, 0x7100, 0x08ce, 0x008c, 0x7310, 0x3100, 0x8cce, 0x088c, 0x3110, 0x6666, 0x366c,
    0x17e8, 0x0ff0, 0x718e, 0x399c, 0xaaaa, 0xf0f0, 0x5a5a, 0x33cc, 0x3c3c, 0x55aa, 0x9696, 0xa55a, 0x73ce, 0x13c8,
    0x324c, 0x3bdc, 0x6996, 0xc33c, 0x9966, 0x0660, 0x0272, 0x04e4, 0x4e40, 0x2720, 0xc936, 0x936c, 0x39c6, 0x639c,
    0x9336, 0x9cc6, 0x817e, 0xe718, 0xccf0, 0x0fcc, 0x7744, 0xee22,
];

/// BC7 three-subset partitions, the subset of each texel.
const PARTITIONS_3: [[u8; 16]; 64] = [
    [0, 0, 1, 1, 0, 0, 1, 1, 0, 2, 2, 1, 2, 2, 2, 2],
    [0, 0, 0, 1, 0, 0, 1, 1, 2, 2, 1, 1, 2, 2, 2, 1],
    [0, 0, 0, 0, 2, 0, 0, 1, 2, 2, 1, 1, 2, 2, 1, 1],
    [0, 2, 2, 2, 0, 0, 2, 2, 0, 0, 1, 1, 0, 1, 1, 1],
    [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 2, 2, 1, 1, 2, 2],
    [0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 2, 2, 0, 0, 2, 2],
    [0, 0, 2, 2, 0, 0, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1],
    [0, 0, 1, 1, 0, 0, 1, 1, 2, 2, 1, 1, 2, 2, 1, 1],
    [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2],
    [0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2],
    [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2],
    [0, 0, 1, 2, 0, 0, 1, 2, 0, 0, 1, 2, 0, 0, 1, 2],
    [0, 1, 1, 2, 0, 1, 1, 2, 0, 1, 1, 2, 0, 1, 1, 2],
    [0, 1, 2, 2, 0, 1, 2, 2, 0, 1, 2, 2, 0, 1, 2, 2],
    [0, 0, 1, 1, 0, 1, 1, 2, 1, 1, 2, 2, 1, 2, 2, 2],
    [0, 0, 1, 1, 2, 0, 0, 1, 2, 2, 0, 0, 2, 2, 2, 0],
    [0, 0, 0, 1, 0, 0, 1, 1, 0, 1, 1, 2, 1, 1, 2, 2],
    [0, 1, 1, 1, 0, 0, 1, 1, 2, 0, 0, 1, 2, 2, 0, 0],
    [0, 0, 0, 0, 1, 1, 2, 2, 1, 1, 2, 2, 1, 1, 2, 2],
    [0, 0, 2, 2, 0, 0, 2, 2, 0, 0, 2, 2, 1, 1, 1, 1],
    [0, 1, 1, 1, 0, 1, 1, 1, 0, 2, 2, 2, 0, 2, 2, 2],
    [0, 0, 0, 1, 0, 0, 0, 1, 2, 2, 2, 1, 2, 2, 2, 1],
    [0, 0, 0, 0, 0, 0, 1, 1, 0, 1, 2, 2, 0, 1, 2, 2],
    [0, 0, 0, 0, 1, 1, 0, 0, 2, 2, 1, 0, 2, 2, 1, 0],
    [0, 1, 2, 2, 0, 1, 2, 2, 0, 0, 1, 1, 0, 0, 0, 0],
    [0, 0, 1, 2, 0, 0, 1, 2, 1, 1, 2, 2, 2, 2, 2, 2],
    [0, 1, 1, 0, 1, 2, 2, 1, 1, 2, 2, 1, 0, 1, 1, 0],
    [0, 0, 0, 0, 0, 1, 1, 0, 1, 2, 2, 1, 1, 2, 2, 1],
    [0, 0, 2, 2, 1, 1, 0, 2, 1, 1, 0, 2, 0, 0, 2, 2],
    [0, 1, 1, 0, 0, 1, 1, 0, 2, 0, 0, 2, 2, 2, 2, 2],
    [0, 0, 1, 1, 0, 1, 2, 2, 0, 1, 2, 2, 0, 0, 1, 1],
    [0, 0, 0, 0, 2, 0, 0, 0, 2, 2, 1, 1, 2, 2, 2, 1],
    [0, 0, 0, 0, 0, 0, 0, 2, 1, 1, 2, 2, 1, 2, 2, 2],
    [0, 2, 2, 2, 0, 0, 2, 2, 0, 0, 1, 2, 0, 0, 1, 1],
    [0, 0, 1, 1, 0, 0, 1, 2, 0, 0, 2, 2, 0, 2, 2, 2],
    [0, 1, 2, 0, 0, 1, 2, 0, 0, 1, 2, 0, 0, 1, 2, 0],
    [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 0, 0, 0, 0],
    [0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0],
    [0, 1, 2, 0, 2, 0, 1, 2, 1, 2, 0, 1, 0, 1, 2, 0],
    [0, 0, 1, 1, 2, 2, 0, 0, 1, 1, 2, 2, 0, 0, 1, 1],
    [0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 0, 0, 0, 0, 1, 1],
    [0, 1, 0, 1, 0, 1, 0, 1, 2, 2, 2, 2, 2, 2, 2, 2],
    [0, 0, 0, 0, 0, 0, 0, 0, 2, 1, 2, 1, 2, 1, 2, 1],
    [0, 0, 2, 2, 1, 1, 2, 2, 0, 0, 2, 2, 1, 1, 2, 2],
    [0, 0, 2, 2, 0, 0, 1, 1, 0, 0, 2, 2, 0, 0, 1, 1],
    [0, 2, 2, 0, 1, 2, 2, 1, 0, 2, 2, 0, 1, 2, 2, 1],
    [0, 1, 0, 1, 2, 2, 2, 2, 2, 2, 2, 2, 0, 1, 0, 1],
    [0, 0, 0, 0, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1],
    [0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 2, 2, 2, 2],
    [0, 2, 2, 2, 0, 1, 1, 1, 0, 2, 2, 2, 0, 1, 1, 1],
    [0, 0, 0, 2, 1, 1, 1, 2, 0, 0, 0, 2, 1, 1, 1, 2],
    [0, 0, 0, 0, 2, 1, 1, 2, 2, 1, 1, 2, 2, 1, 1, 2],
    [0, 2, 2, 2, 0, 1, 1, 1, 0, 1, 1, 1, 0, 2, 2, 2],
    [0, 0, 0, 2, 1, 1, 1, 2, 1, 1, 1, 2, 0, 0, 0, 2],
    [0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 2, 2, 2, 2],
    [0, 0, 0, 0, 0, 0, 0, 0, 2, 1, 1, 2, 2, 1, 1, 2],
    [0, 1, 1, 0, 0, 1, 1, 0, 2, 2, 2, 2, 2, 2, 2, 2],
    [0, 0, 2, 2, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 2, 2],
    [0, 0, 2, 2, 1, 1, 2, 2, 1, 1, 2, 2, 0, 0, 2, 2],
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 1, 1, 2],
    [0, 0, 0, 2, 0, 0, 0, 1, 0, 0, 0, 2, 0, 0, 0, 1],
    [0, 2, 2, 2, 1, 2, 2, 2, 0, 2, 2, 2, 1, 2, 2, 2],
    [0, 1, 0, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2],
    [0, 1, 1, 1, 2, 0, 1, 1, 2, 2, 0, 1, 2, 2, 2, 0],
];

/// The anchor texel of subset 1 of each two-subset partition.
const ANCHOR_2: [u8; 64] = [
    15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 2, 8, 2, 2, 8, 8, 15, 2, 8, 2, 2, 8, 8, 2, 2,
    15, 15, 6, 8, 2, 8, 15, 15, 2, 8, 2, 2, 2, 15, 15, 6, 6, 2, 6, 8, 15, 15, 2, 2, 15, 15, 15, 15, 15, 2, 2, 15,
];

/// The anchor texels of subsets 1 and 2 of each three-subset partition.
const ANCHOR_3: [[u8; 64]; 2] = [
    [
        3, 3, 15, 15, 8, 3, 15, 15, 8, 8, 6, 6, 6, 5, 3, 3, 3, 3, 8, 15, 3, 3, 6, 10, 5, 8, 8, 6, 8, 5, 15, 15, 8, 15,
        3, 5, 6, 10, 8, 15, 15, 3, 15, 5, 15, 15, 15, 15, 3, 15, 5, 5, 5, 8, 5, 10, 5, 10, 8, 13, 15, 12, 3, 3,
    ],
    [
        15, 8, 8, 3, 15, 15, 3, 8, 15, 15, 15, 15, 15, 15, 15, 8, 15, 8, 15, 3, 15, 8, 15, 8, 3, 15, 6, 10, 15, 15, 10,
        8, 15, 3, 15, 10, 10, 8, 9, 10, 6, 15, 8, 15, 3, 6, 6, 8, 15, 3, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 3,
        15, 15, 8,
    ],
];

const WEIGHTS_2: [u32; 4] = [0, 21, 43, 64];
const WEIGHTS_3: [u32; 8] = [0, 9, 18, 27, 37, 46, 55, 64];
const WEIGHTS_4: [u32; 16] = [0, 4, 9, 13, 17, 21, 26, 30, 34, 38, 43, 47, 51, 55, 60, 64];

/// Bits of a block, least significant first.
struct Bits<'a> {
    block: &'a [u8; 16],
    at: u32,
}

impl Bits<'_> {
    fn take(&mut self, n: u32) -> u32 {
        let mut v = 0;
        for i in 0..n {
            let bit = self.at + i;
            if bit < 128 {
                v |= u32::from(self.block[(bit / 8) as usize] >> (bit % 8) & 1) << i;
            }
        }
        self.at += n;
        v
    }
}

fn weight(bits: u32, index: u32) -> u32 {
    match bits {
        2 => WEIGHTS_2[index as usize & 3],
        3 => WEIGHTS_3[index as usize & 7],
        _ => WEIGHTS_4[index as usize & 15],
    }
}

/// An endpoint value of `n` bits widened to 8.
fn widen(v: u32, n: u32) -> u32 {
    if n >= 8 {
        return v & 0xff;
    }
    let v = v << (8 - n);
    v | v >> n
}

fn bc7(block: &[u8; 16]) -> [[u8; 4]; 16] {
    // Subsets, partition bits, rotation bits, index selection bit, colour
    // bits, alpha bits, P-bits per endpoint, P-bits per subset, index bits,
    // second index bits.
    const MODES: [[u32; 10]; 8] = [
        [3, 4, 0, 0, 4, 0, 1, 0, 3, 0],
        [2, 6, 0, 0, 6, 0, 0, 1, 3, 0],
        [3, 6, 0, 0, 5, 0, 0, 0, 2, 0],
        [2, 6, 0, 0, 7, 0, 1, 0, 2, 0],
        [1, 0, 2, 1, 5, 6, 0, 0, 2, 3],
        [1, 0, 2, 0, 7, 8, 0, 0, 2, 2],
        [1, 0, 0, 0, 7, 7, 1, 0, 4, 0],
        [2, 6, 0, 0, 5, 5, 1, 0, 2, 0],
    ];
    let Some(mode) = (0..8).find(|&m| block[0] >> m & 1 == 1) else {
        return [[0; 4]; 16];
    };
    let [ns, pb, rb, isb, cb, ab, epb, spb, ib, ib2] = MODES[mode];
    let mut bits = Bits { block, at: mode as u32 + 1 };
    let partition = bits.take(pb) as usize;
    let rotation = bits.take(rb);
    let selection = bits.take(isb);
    let ends = (ns * 2) as usize;
    let mut ep = [[0u32; 4]; 6];
    for c in 0..3 {
        for e in ep.iter_mut().take(ends) {
            e[c] = bits.take(cb);
        }
    }
    if ab > 0 {
        for e in ep.iter_mut().take(ends) {
            e[3] = bits.take(ab);
        }
    }
    let (mut cbits, mut abits) = (cb, ab);
    if epb == 1 {
        for e in ep.iter_mut().take(ends) {
            let p = bits.take(1);
            for c in e.iter_mut() {
                *c = *c << 1 | p;
            }
        }
    }
    if spb == 1 {
        for s in 0..ns as usize {
            let p = bits.take(1);
            for e in &mut ep[2 * s..2 * s + 2] {
                for c in e.iter_mut() {
                    *c = *c << 1 | p;
                }
            }
        }
    }
    if epb == 1 || spb == 1 {
        cbits += 1;
        if ab > 0 {
            abits += 1;
        }
    }
    for e in ep.iter_mut().take(ends) {
        for c in 0..3 {
            e[c] = widen(e[c], cbits);
        }
        e[3] = if ab > 0 { widen(e[3], abits) } else { 255 };
    }
    let subset = |i: usize| -> usize {
        match ns {
            2 => usize::from(PARTITIONS_2[partition] >> i & 1 == 1),
            3 => usize::from(PARTITIONS_3[partition][i]),
            _ => 0,
        }
    };
    let anchor = |i: usize| -> bool {
        i == 0
            || match ns {
                2 => i == usize::from(ANCHOR_2[partition]),
                3 => i == usize::from(ANCHOR_3[0][partition]) || i == usize::from(ANCHOR_3[1][partition]),
                _ => false,
            }
    };
    let mut first = [0u32; 16];
    for (i, v) in first.iter_mut().enumerate() {
        *v = bits.take(ib - u32::from(anchor(i)));
    }
    let mut second = [0u32; 16];
    if ib2 > 0 {
        for (i, v) in second.iter_mut().enumerate() {
            *v = bits.take(ib2 - u32::from(i == 0));
        }
    }
    let mix = |a: u32, b: u32, w: u32| ((64 - w) * a + w * b + 32) >> 6;
    std::array::from_fn(|i| {
        let s = subset(i);
        let (e0, e1) = (ep[2 * s], ep[2 * s + 1]);
        let (wc, wa) = if ib2 == 0 {
            let w = weight(ib, first[i]);
            (w, w)
        } else if selection == 0 {
            (weight(ib, first[i]), weight(ib2, second[i]))
        } else {
            (weight(ib2, second[i]), weight(ib, first[i]))
        };
        let mut t = [0u8; 4];
        for c in 0..3 {
            t[c] = mix(e0[c], e1[c], wc) as u8;
        }
        t[3] = mix(e0[3], e1[3], wa) as u8;
        match rotation {
            1 => t.swap(0, 3),
            2 => t.swap(1, 3),
            3 => t.swap(2, 3),
            _ => {}
        }
        t
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One BC3 block worked out by hand: alpha endpoints 252 and 0 (eight
    /// values), colour endpoints white and black (four colours).
    #[test]
    fn bc3_block_decodes_to_its_palette() {
        let mut block = [0u8; 16];
        block[0] = 252;
        block[1] = 0;
        // Alpha indices: texel 0 -> 0, texel 1 -> 1, texel 2 -> 2.
        block[2] = 1 << 3 | 2 << 6;
        // c0 = 0xffff (white), c1 = 0 (black).
        block[8] = 0xff;
        block[9] = 0xff;
        // Colour indices: texels 0 to 3 -> 0, 1, 2, 3.
        block[12] = 1 << 2 | 2 << 4 | 3 << 6;
        let out = decode(78, 1, 1, 16, &block).unwrap();
        let texel = |i: usize| -> [u8; 4] { out[[0, 4, 8, 12][i % 4] + (i / 4) * 16..][..4].try_into().unwrap() };
        assert_eq!(texel(0), [255, 255, 255, 252]);
        assert_eq!(texel(1), [0, 0, 0, 0]);
        // (2 * 255 + 0) / 3 and (6 * 252 + 0) / 7.
        assert_eq!(texel(2), [170, 170, 170, 216]);
        assert_eq!(texel(3), [85, 85, 85, 252]);
        assert_eq!(texel(4), [255, 255, 255, 252]);
        assert_eq!(texel(15), [255, 255, 255, 252]);
    }

    /// Blocks land at their place: two blocks side by side, rows `pitch`
    /// bytes apart.
    #[test]
    fn blocks_are_laid_out_left_to_right_and_down() {
        // A red BC1 block (c0 = c1 = red: three-colour mode, index 0) and a
        // blue one, then padding to a pitch of 24.
        let mut rows = vec![0u8; 24];
        rows[..4].copy_from_slice(&[0x00, 0xf8, 0x00, 0xf8]);
        rows[8..12].copy_from_slice(&[0x1f, 0x00, 0x1f, 0x00]);
        let out = decode(71, 2, 1, 24, &rows).unwrap();
        assert_eq!(out.len(), 8 * 4 * 4);
        assert_eq!(&out[..4], &[255, 0, 0, 255]);
        assert_eq!(&out[4 * 4..4 * 4 + 4], &[0, 0, 255, 255]);
        // Last row, last texel: blue.
        assert_eq!(&out[(3 * 8 + 7) * 4..][..4], &[0, 0, 255, 255]);
        // BC1 three-colour mode: index 3 is transparent black.
        let block = [0x00, 0x00, 0x00, 0xf8, 0x03, 0, 0, 0];
        let out = decode(71, 1, 1, 8, &block).unwrap();
        assert_eq!(&out[..4], &[0, 0, 0, 0]);
        assert_eq!(&out[4..8], &[0, 0, 0, 255]);
    }

    /// A mode 6 BC7 block built bit by bit: endpoints (255, 1, 129, 255)
    /// and (1, 255, 129, 255) with both P-bits 1; texel 0 index 0, texel 1
    /// index 15, texel 2 index 8 (weight 34).
    #[test]
    fn bc7_mode_6_block_interpolates_its_endpoints() {
        let mut block = [0u8; 16];
        let mut at = 0u32;
        let mut put = |v: u32, n: u32| {
            for i in 0..n {
                if v >> i & 1 == 1 {
                    block[(at / 8) as usize] |= 1 << (at % 8);
                }
                at += 1;
            }
        };
        put(1 << 6, 7);
        for v in [127, 0, 0, 127, 64, 64, 127, 127] {
            put(v, 7);
        }
        put(1, 1);
        put(1, 1);
        put(0, 3);
        put(15, 4);
        put(8, 4);
        for _ in 3..16 {
            put(0, 4);
        }
        assert_eq!(at, 128);
        let out = decode(98, 1, 1, 16, &block).unwrap();
        assert_eq!(&out[..4], &[255, 1, 129, 255]);
        assert_eq!(&out[4..8], &[1, 255, 129, 255]);
        // (30 * 255 + 34 * 1 + 32) >> 6 = 120, (30 * 1 + 34 * 255 + 32) >> 6 = 136.
        assert_eq!(&out[8..12], &[120, 136, 129, 255]);
    }

    /// The tables agree with each other: every anchor lies in its subset,
    /// and texel 0 is in subset 0.
    #[test]
    fn bc7_anchors_lie_in_their_subsets() {
        for p in 0..64 {
            assert_eq!(PARTITIONS_2[p] & 1, 0, "two subsets, partition {p}");
            assert_eq!(PARTITIONS_2[p] >> ANCHOR_2[p] & 1, 1, "two subsets, partition {p}");
            assert_eq!(PARTITIONS_3[p][0], 0, "three subsets, partition {p}");
            assert_eq!(PARTITIONS_3[p][usize::from(ANCHOR_3[0][p])], 1, "three subsets, partition {p}");
            assert_eq!(PARTITIONS_3[p][usize::from(ANCHOR_3[1][p])], 2, "three subsets, partition {p}");
        }
    }

    #[test]
    fn bc6h_and_plain_formats_are_not_decoded() {
        assert!(decode(95, 1, 1, 16, &[0; 16]).is_none());
        assert!(decode(28, 1, 1, 16, &[0; 16]).is_none());
        assert!(decode(78, 1, 1, 16, &[0; 8]).is_none());
    }
}
