//! The game's own display mode table, and capping it.
//!
//! On the console the game does not ask the system for display modes
//! before it sizes its output: its adapter code lists a fixed table of five
//! 60 Hz modes (1280x720, 1664x936, 1920x1080, 2560x1440, 3840x2160; read
//! only data, 0x14615c0c0 in the April 2026 build), one per back buffer
//! format. The device's output size is the settings' size (3840x2160 on
//! Series X, probably from its platform presets) matched against that
//! list: an exact match, else the listed mode nearest in width plus
//! height. That size goes to the window and to the screen-sized targets.
//!
//! [`capped`] rewrites the larger entries to the size asked for, so that
//! the match lands on it: the device, window and targets are then made at
//! that size, whatever the settings ask for. The back buffers then leave
//! most of their fixed block unused, which the game asserts against
//! ([`back_buffer_assert`]).
// shortcut: the settings keep their own size; where the game applies the
// settings after start (the window size setter, which also asks for a
// device reset when the height changes) it may go back to 3840x2160.

/// Width, height, refresh numerator and denominator, as the table holds
/// them (16 bytes per mode).
const TABLE: [[u32; 4]; 5] = [
    [1280, 720, 60, 1],
    [1664, 936, 60, 1],
    [1920, 1080, 60, 1],
    [2560, 1440, 60, 1],
    [3840, 2160, 60, 1],
];

/// The table's bytes as the build stores them.
pub fn table() -> [u8; 80] {
    bytes(&TABLE)
}

/// The table with every mode larger than `size` replaced by `size`.
pub fn capped(size: (u32, u32)) -> [u8; 80] {
    let mut modes = TABLE;
    for mode in &mut modes {
        if mode[0] > size.0 || mode[1] > size.1 {
            (mode[0], mode[1]) = size;
        }
    }
    bytes(&modes)
}

/// Where the table starts in `data` (a read-only section), if it is there
/// exactly once.
pub fn find(data: &[u8]) -> Option<usize> {
    let table = table();
    let mut hits = memchr::memmem::find_iter(data, &table);
    let first = hits.next()?;
    hits.next().is_none().then_some(first)
}

/// The end of the function that makes the back buffers (0x14247ad10 in the
/// April 2026 build). They are carved from one block of fixed size (64 MiB,
/// Series S 82 MiB: two 3840x2160 buffers fill it), and the game asserts
/// (`int3`) that less than 2 MiB of it is left:
/// `mov rax,[rsp+78h]; sub rax,[rsp+70h]; add rax,[rip+..];
/// cmp rax,1FFFFFh; jbe +1; int3`. At a smaller output most of the block is
/// left, so a capped table needs this assertion gone.
const BACK_BUFFER_ASSERT: [u8; 26] = [
    0x48, 0x8b, 0x44, 0x24, 0x78, // mov rax, [rsp+0x78]
    0x48, 0x2b, 0x44, 0x24, 0x70, // sub rax, [rsp+0x70]
    0x48, 0x03, 0x05, 0, 0, 0, 0, // add rax, [rip+disp32]
    0x48, 0x3d, 0xff, 0xff, 0x1f, 0x00, // cmp rax, 0x1fffff
    0x76, 0x01, // jbe +1
    0xcc, // int3
];
/// The displacement's bytes, which any build may move.
const ANY: std::ops::Range<usize> = 13..17;

/// Where the back-buffer assertion's `int3` is in `code` (an executable
/// section), if the pattern is there exactly once; overwrite it with a
/// `nop` (0x90) and the block's slack is let go.
pub fn back_buffer_assert(code: &[u8]) -> Option<usize> {
    let pattern = &BACK_BUFFER_ASSERT;
    let mut found = None;
    for at in memchr::memmem::find_iter(code, &pattern[..ANY.start]) {
        let Some(window) = code.get(at..at + pattern.len()) else {
            break;
        };
        if window[ANY.end..] == pattern[ANY.end..] {
            if found.is_some() {
                return None;
            }
            found = Some(at + pattern.len() - 1);
        }
    }
    found
}

fn bytes(modes: &[[u32; 4]; 5]) -> [u8; 80] {
    let mut out = [0; 80];
    let (words, _) = out.as_chunks_mut::<4>();
    for (word, value) in words.iter_mut().zip(modes.iter().flatten()) {
        *word = value.to_le_bytes();
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn modes(bytes: &[u8; 80]) -> Vec<(u32, u32)> {
        let (words, _) = bytes.as_chunks::<4>();
        let words: Vec<u32> = words.iter().map(|w| u32::from_le_bytes(*w)).collect();
        words.chunks(4).map(|m| (m[0], m[1])).collect()
    }

    #[test]
    fn larger_modes_become_the_cap() {
        let at_1080 = [
            (1280, 720),
            (1664, 936),
            (1920, 1080),
            (1920, 1080),
            (1920, 1080),
        ];
        assert_eq!(modes(&capped((1920, 1080))), at_1080);
        assert_eq!(
            modes(&capped((2560, 1440)))[3..],
            [(2560, 1440), (2560, 1440)]
        );
        assert_eq!(capped((3840, 2160)), table());
        // Refresh rates stay.
        assert_eq!(&capped((1920, 1080))[56..64], &[60, 0, 0, 0, 1, 0, 0, 0]);
    }

    #[test]
    fn the_back_buffer_assertion_is_found_once() {
        // As the April 2026 build has it, 0x14247af14 to 0x14247af2d.
        let site = [
            0x48, 0x8b, 0x44, 0x24, 0x78, 0x48, 0x2b, 0x44, 0x24, 0x70, 0x48, 0x03, 0x05, 0xcb,
            0xc0, 0x16, 0x05, 0x48, 0x3d, 0xff, 0xff, 0x1f, 0x00, 0x76, 0x01, 0xcc,
        ];
        let mut code = vec![0x48; 10];
        code.extend_from_slice(&site);
        code.extend_from_slice(&[0x48, 0x8d, 0x15]);
        assert_eq!(back_buffer_assert(&code), Some(10 + 25));
        assert_eq!(code[10 + 25], 0xcc);
        // Another displacement matches too; another threshold does not.
        let mut other = site;
        other[13] = 0;
        assert_eq!(back_buffer_assert(&other), Some(25));
        other[19] = 0xfe;
        assert_eq!(back_buffer_assert(&other), None);
        // Twice is ambiguous; cut short is absent.
        let twice = [&site[..], &site[..]].concat();
        assert_eq!(back_buffer_assert(&twice), None);
        assert_eq!(back_buffer_assert(&site[..25]), None);
    }

    #[test]
    fn the_table_is_found_once_or_not_at_all() {
        let mut data = vec![0xcc; 64];
        data.extend_from_slice(&table());
        data.extend_from_slice(&[0; 16]);
        assert_eq!(find(&data), Some(64));
        data.extend_from_slice(&table());
        assert_eq!(find(&data), None, "ambiguous");
        assert_eq!(find(&[0; 100]), None);
    }
}
