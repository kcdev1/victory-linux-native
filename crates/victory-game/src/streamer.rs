//! Two limits of the title's texture streaming in the Series X 1.0.2.1
//! build that were sized for the console, raised (`VICTORY_STREAM_LIMITS=1`;
//! `ring` or `caps` raises one of the two, so that a run can tell which of
//! them a change comes from: [`Raised`]), and a line that says what the
//! title's own counts hold then.
//!
//! What the title does (image offsets, read in our 1.0.2.1 executable):
//!
//! The batch ring. Every streaming read and page operation of the title
//! goes through a ring of batches; each batch has a DirectStorage queue and
//! status array of its own (the batch maker 0x28c9460, the streaming
//! device's method +0x210). 0x28cb7d0 makes the ring: an array of 16
//! pointers (`mov ecx, 80h; call` the allocator), then one batch a slot
//! while the count ([`RING_BATCHES`]) is under 16 (`cmp cl, 10h; jb`); a
//! batch that cannot be made ends the loop (with under two it stops at an
//! `int3`). The ring's two other arrays (0x9c3e098, 0x9c3e070) are then
//! allocated and cleared by that count, and every user wraps its slot
//! numbers at it, not at 16: taking the next slot (0x4f8eca0), retiring
//! the oldest (0x28c8c90, reached from 0x65c0), the free-request count
//! (0x4f2a4d0, by the free slots at 0x9c3e0c1) and the teardown
//! (0x28cb910). Slot numbers are bytes with 0xff for none. When every
//! batch is in flight ([`RING_IN_FLIGHT`], counted up at 0x194167 and down
//! at 0x28c8cfa), the next one waits in 0x28c8c90 for the oldest to be
//! seen done.
//!
//! Job list caps. 0x3bdd9b0 sets the three caps the main thread's texture
//! level job list builder checks (0xfcf00): 1,024 pages of 64 KiB
//! ([`CAP_PAGES`]), 512 level changes ([`CAP_CHANGES`]) and 128 new
//! textures ([`CAP_NEW`]) a list. In loading screens (its argument 1, from
//! 0x6ed1c0) it sets all three to 0x100000 instead, so what holds a list's
//! entries takes far more than the doubled caps.
//!
//! [`limits`] makes the ring 32 batches (the array's size and the loop's
//! bound) and doubles the three caps outside loading screens. What still
//! bounds the memory in flight is the title's own: 0x4f2a440 lets a list
//! go only while the bytes in flight stay within 512 MiB (`cmp rdx,
//! 20000000h`), and a doubled list is at most 128 MiB of pages.
//!
//! [`Watch`] is the proof in the log: it sums looks at the title's own
//! counts into a line every [`WATCH_SAY_MS`] ([`Told`]).
// After revictory 287fecd (crates/victory-loader/src/stream_limits.rs:
// VICTORY_TITLE_STREAM_RING, VICTORY_TITLE_TEX_JOB_CAPS), which found both
// places; the sites and every user of the ring were read again in our
// executable, and the code here is our own.
// shortcut: Series X 1.0.2.1 only (fixed offsets, compared byte for byte).
// Not ported: retiring completed batches first, and the ring's polls.

use crate::scale::Patch;

/// The ring's batches as the build makes them, and with the limits raised.
pub const RING_OWN: u8 = 16;
pub const RING_RAISED: u8 = 32;

/// A job list's caps outside loading screens (pages of 64 KiB, level
/// changes, new textures) as the build sets them, and with the limits
/// raised.
pub const CAPS_OWN: [u32; 3] = [0x400, 0x200, 0x80];
pub const CAPS_RAISED: [u32; 3] = [0x800, 0x400, 0x100];
/// Each of the three in a loading screen.
pub const CAPS_LOADING: u32 = 0x10_0000;

/// The ring's own counts in this build's data, each a byte: the batches it
/// was made with (0 until it is made, and after its teardown), and those
/// submitted and not yet seen done.
pub const RING_BATCHES: usize = 0x9c3_e0bf;
pub const RING_IN_FLIGHT: usize = 0x9c3_e0c0;
/// The caps as the title holds them, each a `u32`.
pub const CAP_NEW: usize = 0x9c3_e1c0;
pub const CAP_CHANGES: usize = 0x9c3_e1c4;
pub const CAP_PAGES: usize = 0x9c3_e1c8;

/// Where the ring's maker asks for its pointer array.
pub const RING_ARRAY_SITE: usize = 0x28c_b7e7;
/// Where its loop stores the count and compares it.
pub const RING_LOOP_SITE: usize = 0x28c_b85f;
/// The caps setter's three loads and three stores (the function from its
/// ninth byte to its `ret`).
pub const CAPS_SITE: usize = 0x3bd_d9b8;

/// The caps setter's loads and stores for `caps` (pages, changes, new
/// textures): the build's own bytes with those immediates.
fn caps_code(caps: [u32; 3]) -> Vec<u8> {
    let [pages, changes, new] = caps.map(u32::to_le_bytes);
    let mut code = Vec::with_capacity(48);
    code.extend([0x41, 0xb9]); // mov r9d, pages
    code.extend(pages);
    code.push(0xba); // mov edx, changes
    code.extend(changes);
    code.extend([0x41, 0xb8]); // mov r8d, new textures
    code.extend(new);
    code.extend([0x44, 0x0f, 0x44, 0xc8]); // cmove r9d, eax (a loading screen's)
    code.extend([0x0f, 0x44, 0xd0]); // cmove edx, eax
    code.extend([0x44, 0x0f, 0x44, 0xc0]); // cmove r8d, eax
    code.extend([0x44, 0x89, 0x0d, 0xed, 0x07, 0x06, 0x06]); // mov [pages], r9d
    code.extend([0x89, 0x15, 0xe3, 0x07, 0x06, 0x06]); // mov [changes], edx
    code.extend([0x44, 0x89, 0x05, 0xd8, 0x07, 0x06, 0x06]); // mov [new textures], r8d
    code
}

/// The patches of `VICTORY_STREAM_LIMITS=1`, one set (written whole or not
/// at all, [`crate::scale::mismatch`]): the ring made for [`RING_RAISED`]
/// batches, and a job list's caps outside loading screens doubled.
pub fn limits() -> [Patch; 3] {
    // mov ecx, (eight bytes a batch); call (the allocator, 0x4f97130)
    let array = |batches: u8| {
        let [a, b, c, d] = (u32::from(batches) * 8).to_le_bytes();
        vec![0xb9, a, b, c, d, 0xe8, 0x3f, 0xb9, 0x6c, 0x02]
    };
    // mov [count], cl; cmp cl, (batches); jb (the loop)
    let bound = |batches: u8| {
        vec![
            0x88, 0x0d, 0x5a, 0x28, 0x37, 0x07, 0x80, 0xf9, batches, 0x72, 0xa6,
        ]
    };
    [
        Patch {
            what: "streamer: the ring's pointer array for 32 batches (mov ecx, 80h -> 100h)",
            rva: RING_ARRAY_SITE,
            expect: array(RING_OWN),
            new: array(RING_RAISED),
        },
        Patch {
            what: "streamer: the ring's loop makes 32 batches (cmp cl, 10h -> 20h)",
            rva: RING_LOOP_SITE,
            expect: bound(RING_OWN),
            new: bound(RING_RAISED),
        },
        Patch {
            what: "streamer: a job list's caps doubled (pages 400h -> 800h, changes 200h -> \
                   400h, new textures 80h -> 100h)",
            rva: CAPS_SITE,
            expect: caps_code(CAPS_OWN),
            new: caps_code(CAPS_RAISED),
        },
    ]
}

/// Which of the two limits `VICTORY_STREAM_LIMITS` raises.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Raised {
    pub ring: bool,
    pub caps: bool,
}

impl Raised {
    /// What the switch's value asks for: nothing when it is empty or `0`
    /// (or unset, which the caller knows); `ring` or `caps` one of the two;
    /// anything else both, as before the two could be told apart.
    pub fn of(value: &str) -> Option<Raised> {
        let (ring, caps) = match value {
            "" | "0" => return None,
            "ring" => (true, false),
            "caps" => (false, true),
            _ => (true, true),
        };
        Some(Raised { ring, caps })
    }

    /// Its patches, one set (written whole or not at all): of [`limits`],
    /// the ring's two, the caps' one, or all three.
    pub fn patches(self) -> Vec<Patch> {
        let [array, bound, caps] = limits();
        let ring = [array, bound].into_iter().filter(|_| self.ring);
        ring.chain(Some(caps).filter(|_| self.caps)).collect()
    }

    /// The line said once its patches are written.
    pub fn line(self) -> String {
        let ring = format!(
            "the title's batch ring made {RING_RAISED} batches (its own: {RING_OWN})"
        );
        let what = match (self.ring, self.caps) {
            (true, true) => {
                format!("(VICTORY_STREAM_LIMITS): {ring} and a job list's caps doubled")
            }
            (true, false) => {
                format!("(VICTORY_STREAM_LIMITS=ring): {ring}; a job list's caps are the title's own")
            }
            _ => "(VICTORY_STREAM_LIMITS=caps): a job list's caps doubled; the batch ring is \
                  the title's own"
                .to_owned(),
        };
        format!("streamer       limits raised {what}; its counts are said here every 5 s")
    }
}

/// How often the watch says its line.
pub const WATCH_SAY_MS: u64 = 5_000;
/// How often the watch looks.
pub const WATCH_LOOK_MS: u64 = 10;

/// What the watch reads in the title's data, at one moment.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct StreamerState {
    /// [`RING_BATCHES`]: 0 while there is no ring.
    pub batches: u8,
    /// [`RING_IN_FLIGHT`].
    pub in_flight: u8,
    /// [`CAP_PAGES`], [`CAP_CHANGES`], [`CAP_NEW`]: zeros until the title
    /// has set them.
    pub caps: [u32; 3],
}

/// The watch's line: the title's counts over the last [`WATCH_SAY_MS`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Told {
    /// The ring's batches and the caps at the last look.
    pub batches: u8,
    pub caps: [u32; 3],
    /// Looks in this line, and how long they took.
    pub looks: u32,
    pub ms: u64,
    /// The most batches a look found in flight.
    pub most: u8,
    /// Looks that found more in flight than the title's own ring holds
    /// ([`RING_OWN`]): only a raised ring has them.
    pub past_own: u32,
    /// Looks that found every batch in flight: the title waits for the
    /// oldest then, or is about to.
    pub all: u32,
    /// Looks that found the caps at [`CAPS_RAISED`].
    pub caps_raised: u32,
    /// `past_own` and `all` since the start.
    pub past_own_total: u64,
    pub all_total: u64,
}

impl std::fmt::Display for Told {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let Told {
            batches,
            caps: [pages, changes, new],
            looks,
            most,
            past_own,
            all,
            caps_raised,
            past_own_total,
            all_total,
            ..
        } = *self;
        write!(f, "streamer       ")?;
        if batches == 0 {
            write!(f, "no ring yet")?;
        } else {
            write!(
                f,
                "ring of {batches} batches (the title's own: {RING_OWN}), last {:.1} s: at most \
                 {most} in flight, over {RING_OWN} in {past_own} of {looks} looks, all \
                 {batches} in {all} (since the start: {past_own_total} and {all_total})",
                self.ms as f64 / 1000.0
            )?;
        }
        let [own_pages, own_changes, own_new] = CAPS_OWN;
        write!(
            f,
            "; job list caps {pages} pages, {changes} changes, {new} new textures"
        )?;
        if self.caps == [CAPS_LOADING; 3] {
            write!(f, ", a loading screen's")?;
        }
        write!(
            f,
            " (raised in {caps_raised} of {looks} looks; the title's own: {own_pages}, \
             {own_changes}, {own_new})"
        )
    }
}

/// Sums looks at the title's streamer into a line every [`WATCH_SAY_MS`].
/// A line is left out while nothing is in flight and the ring and the caps
/// are as the line before said them, and until the title has made either.
#[derive(Debug, Default)]
pub struct Watch {
    /// When this line's looks began.
    since_ms: Option<u64>,
    looks: u32,
    most: u8,
    past_own: u32,
    all: u32,
    caps_raised: u32,
    past_own_total: u64,
    all_total: u64,
    /// The ring and the caps of the last line said.
    said: Option<(u8, [u32; 3])>,
}

impl Watch {
    /// One look, about every [`WATCH_LOOK_MS`].
    pub fn look(&mut self, now_ms: u64, state: StreamerState) -> Option<Told> {
        let since = *self.since_ms.get_or_insert(now_ms);
        self.looks += 1;
        self.most = self.most.max(state.in_flight);
        if state.in_flight > RING_OWN {
            self.past_own += 1;
            self.past_own_total += 1;
        }
        if state.batches != 0 && state.in_flight >= state.batches {
            self.all += 1;
            self.all_total += 1;
        }
        self.caps_raised += u32::from(state.caps == CAPS_RAISED);
        let ms = now_ms.saturating_sub(since);
        if ms < WATCH_SAY_MS {
            return None;
        }
        let told = Told {
            batches: state.batches,
            caps: state.caps,
            looks: self.looks,
            ms,
            most: self.most,
            past_own: self.past_own,
            all: self.all,
            caps_raised: self.caps_raised,
            past_own_total: self.past_own_total,
            all_total: self.all_total,
        };
        (self.since_ms, self.looks, self.most) = (None, 0, 0);
        (self.past_own, self.all, self.caps_raised) = (0, 0, 0);
        let facts = (state.batches, state.caps);
        let nothing_made = facts == (0, [0; 3]) && self.said.is_none();
        if nothing_made || (told.most == 0 && self.said == Some(facts)) {
            return None;
        }
        self.said = Some(facts);
        Some(told)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scale::mismatch;

    /// Where the `disp32` ending `len` bytes into `p.expect` points
    /// (rip-relative: from the end of its instruction, `after` bytes on).
    fn target(p: &Patch, len: usize, after: usize) -> usize {
        let disp = i32::from_le_bytes(p.expect[len - 4..len].try_into().unwrap());
        (p.rva as i64 + (len + after) as i64 + i64::from(disp)) as usize
    }

    #[test]
    fn only_the_immediates_change() {
        let [array, bound, caps] = limits();
        for p in [&array, &bound, &caps] {
            assert_eq!(p.new.len(), p.expect.len(), "{}", p.what);
        }
        let changed = |p: &Patch| -> Vec<usize> {
            (0..p.expect.len())
                .filter(|&i| p.expect[i] != p.new[i])
                .collect()
        };
        // mov ecx, imm32: 80h -> 100h, eight bytes a batch.
        assert_eq!(array.expect[0], 0xb9);
        assert_eq!(array.expect[1..5], 0x80u32.to_le_bytes());
        assert_eq!(array.new[1..5], 0x100u32.to_le_bytes());
        assert_eq!(changed(&array), [1, 2]);
        assert_eq!(u32::from(RING_RAISED) * 8, 0x100);
        // cmp cl, imm8: the count stays a byte, under the 0xff of "no slot".
        assert_eq!(bound.expect[6..8], [0x80, 0xf9]);
        assert_eq!((bound.expect[8], bound.new[8]), (0x10, 0x20));
        assert_eq!(changed(&bound), [8]);
        assert_eq!(bound.expect[9], 0x72, "jb back into the loop");
        // mov r9d / edx / r8d, imm32.
        assert_eq!(caps.expect.len(), 48);
        assert_eq!(caps.expect[..2], [0x41, 0xb9]);
        assert_eq!(caps.expect[6], 0xba);
        assert_eq!(caps.expect[11..13], [0x41, 0xb8]);
        assert_eq!(caps.expect[2..6], 0x400u32.to_le_bytes());
        assert_eq!(caps.expect[7..11], 0x200u32.to_le_bytes());
        assert_eq!(caps.expect[13..17], 0x80u32.to_le_bytes());
        assert_eq!(caps.new[2..6], 0x800u32.to_le_bytes());
        assert_eq!(caps.new[7..11], 0x400u32.to_le_bytes());
        assert_eq!(caps.new[13..17], 0x100u32.to_le_bytes());
        assert_eq!(changed(&caps), [3, 8, 13, 14]);
        for (own, raised) in CAPS_OWN.iter().zip(CAPS_RAISED) {
            assert_eq!(own * 2, raised);
        }
    }

    #[test]
    fn the_sites_name_the_counts_the_watch_reads() {
        let [array, bound, caps] = limits();
        // The array's call goes to the allocator the ring's other arrays
        // come from.
        assert_eq!(target(&array, 10, 0), 0x4f9_7130);
        // The loop stores the count the watch reads, and jumps back to the
        // batch maker's call inside the function.
        assert_eq!(target(&bound, 6, 0), RING_BATCHES);
        let back = bound.rva + 11 - (0x100 - bound.expect[10] as usize);
        assert_eq!(back, 0x28c_b810);
        assert!(back > array.rva + array.new.len() && back < bound.rva);
        // The caps' stores, in the order pages, changes, new textures.
        assert_eq!(target(&caps, 35, 0), CAP_PAGES);
        assert_eq!(target(&caps, 41, 0), CAP_CHANGES);
        assert_eq!(target(&caps, 48, 0), CAP_NEW);
        // The setter's `ret` follows the last store: the patch ends inside
        // the function (0x3bdd9b0, 57 bytes).
        assert_eq!(caps.rva + caps.expect.len(), 0x3bd_d9b0 + 56);
        // No patch reaches into another.
        assert!(array.rva + array.new.len() <= bound.rva);
        assert!(bound.rva + bound.new.len() <= caps.rva);
    }

    #[test]
    fn the_switch_raises_both_limits_or_the_one_it_names() {
        assert_eq!(Raised::of(""), None);
        assert_eq!(Raised::of("0"), None);
        let both = Raised { ring: true, caps: true };
        // Any other value is both, as it was before `ring` and `caps`.
        assert!(["1", "2", "yes", "Ring", " ring"].iter().all(|v| Raised::of(v) == Some(both)));
        let ring = Raised::of("ring").unwrap();
        let caps = Raised::of("caps").unwrap();
        assert_eq!((ring.ring, ring.caps, caps.ring, caps.caps), (true, false, false, true));

        let [array, bound, list_caps] = limits();
        assert_eq!(both.patches(), limits());
        assert_eq!(ring.patches(), [array, bound]);
        assert_eq!(caps.patches(), [list_caps]);
        // The ring's two go together or not at all: a ring of 32 in an array
        // for 16 must not be.
        let other_bound = |rva: usize, _len: usize| {
            let p = limits().into_iter().find(|p| p.rva == rva)?;
            Some(if rva == RING_LOOP_SITE { p.new } else { p.expect })
        };
        assert_eq!(mismatch(&ring.patches(), other_bound).map(|p| p.rva), Some(RING_LOOP_SITE));
        assert_eq!(mismatch(&caps.patches(), other_bound), None);

        // The line of both is the one said before the switch took names.
        assert_eq!(
            both.line(),
            "streamer       limits raised (VICTORY_STREAM_LIMITS): the title's batch ring made 32 \
             batches (its own: 16) and a job list's caps doubled; its counts are said here every 5 s"
        );
        assert!(ring.line().contains("=ring") && ring.line().contains("caps are the title's own"));
        assert!(caps.line().contains("=caps") && caps.line().contains("ring is the title's own"));
        assert!(!caps.line().contains("32 batches") && !ring.line().contains("doubled"));
    }

    #[test]
    fn a_doubled_list_stays_inside_the_titles_budget_in_flight() {
        // 0x4f2a440: bytes in flight within 20000000h, or the list waits.
        let budget = 0x2000_0000u64;
        assert!(u64::from(CAPS_RAISED[0]) * 0x1_0000 <= budget / 4);
        // And far under what a loading screen's lists may hold.
        assert!(CAPS_RAISED.iter().all(|&cap| cap < CAPS_LOADING));
    }

    #[test]
    fn the_set_is_written_whole_or_not_at_all() {
        let patches = limits();
        let read = |skip: Option<usize>| {
            let patches = patches.clone();
            move |rva: usize, len: usize| {
                let at = patches.iter().position(|p| p.rva == rva)?;
                (skip != Some(at) && len == patches[at].expect.len())
                    .then(|| patches[at].expect.clone())
            }
        };
        assert_eq!(mismatch(&patches, read(None)), None);
        for at in 0..patches.len() {
            assert_eq!(mismatch(&patches, read(Some(at))), Some(&patches[at]));
        }
        // Another build's caps (one byte off), with the ring as expected:
        // refused at the caps, so the ring is not written either.
        let other = |rva: usize, _len: usize| {
            let p = patches.iter().find(|p| p.rva == rva)?;
            let mut bytes = p.expect.clone();
            if rva == CAPS_SITE {
                bytes[3] = 0x08;
            }
            Some(bytes)
        };
        assert_eq!(mismatch(&patches, other), Some(&patches[2]));
        // Written already: the new bytes are not the expected ones.
        let written =
            |rva: usize, _len: usize| patches.iter().find(|p| p.rva == rva).map(|p| p.new.clone());
        assert_eq!(mismatch(&patches, written), Some(&patches[0]));
        // Outside the image.
        assert_eq!(mismatch(&patches, |_, _| None), Some(&patches[0]));
    }

    fn state(batches: u8, in_flight: u8, caps: [u32; 3]) -> StreamerState {
        StreamerState {
            batches,
            in_flight,
            caps,
        }
    }

    /// Looks every 10 ms from `from_ms` for 5 s with `in_flight(i)`; the
    /// lines said.
    fn window(
        watch: &mut Watch,
        from_ms: u64,
        batches: u8,
        caps: [u32; 3],
        in_flight: impl Fn(u64) -> u8,
    ) -> Vec<Told> {
        (0..=WATCH_SAY_MS / WATCH_LOOK_MS)
            .filter_map(|i| {
                let now = from_ms + i * WATCH_LOOK_MS;
                watch.look(now, state(batches, in_flight(i), caps))
            })
            .collect()
    }

    #[test]
    fn a_raised_ring_is_told_with_its_looks_past_sixteen() {
        let mut watch = Watch::default();
        // 501 looks: 17 to 32 in flight in every fifth, 8 in the others;
        // all 32 in every fiftieth.
        let in_flight = |i: u64| match i {
            i if i % 50 == 0 => 32,
            i if i % 5 == 0 => 24,
            _ => 8,
        };
        let said = window(&mut watch, 1_000, RING_RAISED, CAPS_RAISED, in_flight);
        assert_eq!(
            said,
            [Told {
                batches: 32,
                caps: CAPS_RAISED,
                looks: 501,
                ms: 5_000,
                most: 32,
                past_own: 101,
                all: 11,
                caps_raised: 501,
                past_own_total: 101,
                all_total: 11,
            }]
        );
        assert_eq!(
            said[0].to_string(),
            "streamer       ring of 32 batches (the title's own: 16), last 5.0 s: at most 32 in \
             flight, over 16 in 101 of 501 looks, all 32 in 11 (since the start: 101 and 11); \
             job list caps 2048 pages, 1024 changes, 256 new textures (raised in 501 of 501 \
             looks; the title's own: 1024, 512, 128)"
        );
        // The next line starts its looks over and keeps the totals.
        let said = window(&mut watch, 6_010, RING_RAISED, CAPS_RAISED, |_| 20);
        assert_eq!(said.len(), 1);
        assert_eq!((said[0].looks, said[0].most), (501, 20));
        assert_eq!((said[0].past_own, said[0].all), (501, 0));
        assert_eq!((said[0].past_own_total, said[0].all_total), (602, 11));
    }

    #[test]
    fn the_titles_own_ring_never_counts_past_sixteen() {
        let mut watch = Watch::default();
        let said = window(&mut watch, 0, RING_OWN, CAPS_OWN, |i| (i % 17) as u8);
        assert_eq!(said.len(), 1);
        assert_eq!((said[0].batches, said[0].most), (16, 16));
        assert_eq!((said[0].past_own, said[0].caps_raised), (0, 0));
        // 16 in flight at i = 16, 33, ..., 492.
        assert_eq!(said[0].all, 29);
        assert_eq!(
            said[0].to_string(),
            "streamer       ring of 16 batches (the title's own: 16), last 5.0 s: at most 16 in \
             flight, over 16 in 0 of 501 looks, all 16 in 29 (since the start: 0 and 29); job \
             list caps 1024 pages, 512 changes, 128 new textures (raised in 0 of 501 looks; the \
             title's own: 1024, 512, 128)"
        );
    }

    #[test]
    fn nothing_is_said_before_the_title_makes_either_and_idle_lines_are_left_out() {
        let mut watch = Watch::default();
        // Nothing made yet: no line, however long.
        for from in [0, 5_010, 10_020] {
            assert!(window(&mut watch, from, 0, [0; 3], |_| 0).is_empty());
        }
        // The caps are set before the ring is made: said once.
        let said = window(&mut watch, 15_030, 0, CAPS_RAISED, |_| 0);
        assert_eq!(said.len(), 1);
        assert_eq!(
            said[0].to_string(),
            "streamer       no ring yet; job list caps 2048 pages, 1024 changes, 256 new textures \
             (raised in 501 of 501 looks; the title's own: 1024, 512, 128)"
        );
        assert!(window(&mut watch, 20_040, 0, CAPS_RAISED, |_| 0).is_empty());
        // The ring is made: said, though nothing is in flight.
        let said = window(&mut watch, 25_050, RING_RAISED, CAPS_RAISED, |_| 0);
        assert_eq!(said.len(), 1);
        assert_eq!((said[0].batches, said[0].most, said[0].all), (32, 0, 0));
        // Idle and unchanged: left out. A loading screen's caps: said.
        assert!(window(&mut watch, 30_060, RING_RAISED, CAPS_RAISED, |_| 0).is_empty());
        let said = window(&mut watch, 35_070, RING_RAISED, [CAPS_LOADING; 3], |_| 0);
        assert_eq!(said.len(), 1);
        assert_eq!(said[0].caps_raised, 0);
        assert!(
            said[0].to_string().ends_with(
                "job list caps 1048576 pages, 1048576 changes, 1048576 new textures, a loading \
                 screen's (raised in 0 of 501 looks; the title's own: 1024, 512, 128)"
            ),
            "{}",
            said[0]
        );
        // Anything in flight: said again.
        let said = window(&mut watch, 40_080, RING_RAISED, [CAPS_LOADING; 3], |i| {
            u8::from(i == 3)
        });
        assert_eq!(said.len(), 1);
        assert_eq!(said[0].most, 1);
    }
}
