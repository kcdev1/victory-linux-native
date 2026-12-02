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
//! [`watchdog`] disarms the title's main-thread watchdog, which ends the
//! process (a write to address 0) when the main thread has not advanced
//! for about 30 one-second ticks. [`Quieted`] then says in the log what
//! the watchdog would have ended.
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

/// The patches that disarm the title's main-thread watchdog
/// (`VICTORY_NO_WATCHDOG=1`).
///
/// What the watchdog is, read from this build (its thread's function is at
/// 0x2215a60): once a second it compares the main loop's last report
/// ([`WATCHDOG_BEAT`], a counter reading stored by 0x22159f0) with the one
/// it saw the second before. After 30 seconds in a row without a new one it
/// calls its handler (the pointer at 0x71b6348; in our crash reports
/// 0x23cf620, which after one call with a short text writes 0x4d8bd421 to
/// address 0: the fault at exe+0x23cf683 those reports end at), and should
/// the handler be unset or return, it writes 0 to address 0 itself and
/// breaks (`int3`). The count starts over while [`WATCHDOG_HELD`] is set (by
/// one event and cleared by the next: suspend and resume, by their use),
/// when one of its seconds took over two (the process stood still), and
/// while timed sections are under way ([`WATCHDOG_SCOPES`]; in the first
/// loop a section older than 300 s calls the same handler). The function
/// holds the loop twice (which one runs is chosen once, by the pointer at
/// 0x71b62f0; the first in every run we have a stack of: the handler's
/// return address is 0x2215c35), each with its own call and fault.
///
/// The patches: each loop jumps over its handler call and its own fault to
/// where the loop goes on (the second loop's continuation takes the count
/// from `eax`, which the skipped code had zeroed, so the patch zeroes it),
/// and the handler's fault becomes a `nop` for any other caller. After the
/// skip the count goes on downwards from 0, which takes 2^32 seconds to
/// come back, or starts over at 30 with the next report: a stall that ended
/// the title after 30 s lasts as long as it lasts, and nothing of the title
/// says so ([`Quieted`] does). That fault was what ended several of our runs
/// after a lost device or a deadlock: with the switch set such a process
/// stands, holding its video memory, until something outside ends it, so the
/// switch belongs in no default set and in no run without a time limit.
// After mandy 43489ce3b (d3d12/crates/leonida-loader/src/hooks.rs), which
// quiets the watchdog by default with the first and the third patch; the
// second loop's patch is ours.
pub fn watchdog() -> [Patch; 3] {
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
            what: "watchdog: the same in its second loop (count from a zeroed eax)",
            rva: 0x2215d9b,
            // mov rax, [rip+disp32] (the handler)
            expect: vec![0x48, 0x8b, 0x05, 0xa6, 0x05, 0xfa, 0x04],
            // xor eax, eax; jmp +0x18 (that loop's normal path), then nops
            new: vec![0x31, 0xc0, 0xeb, 0x18, 0x90, 0x90, 0x90],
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

/// The watchdog's own state in this build's data, for [`Quieted`]: the
/// callback it registers when its thread starts and clears when it ends (a
/// pointer, null while no watchdog runs).
pub const WATCHDOG_RUNS: usize = 0x71b6310;
/// A byte, bit 0: the title is suspended and the watchdog does not count.
pub const WATCHDOG_HELD: usize = 0x71b6330;
/// A `u32`: timed sections under way; the watchdog does not count then.
pub const WATCHDOG_SCOPES: usize = 0x71b6334;
/// A `u64`: the main loop's last report, a counter reading. The watchdog
/// stores it too, when the resume flag (the byte at 0x71b6331) is set and
/// when one of its seconds took over two: a new value here is not always the
/// main loop's ([`BEAT_MOVED`]).
pub const WATCHDOG_BEAT: usize = 0x71b6338;
/// Why a stall is over when [`WATCHDOG_BEAT`] holds another value: which of
/// its three writers it was cannot be told from the field.
pub const BEAT_MOVED: &str = "the report field moved (the main loop reported, the title resumed, \
                              or a second of the title's watchdog took over two)";
/// A byte, bit 0: the watchdog was told to end (the title is closing).
pub const WATCHDOG_ENDED: usize = 0x71b6340;

/// The watchdog's limit: seconds in a row without a report.
pub const WATCHDOG_LIMIT_MS: u64 = 30_000;
/// A second of the watchdog's that took longer starts its count over.
pub const WATCHDOG_STOOD_MS: u64 = 2_000;
/// How often a stall past the limit is said again.
pub const WATCHDOG_SAY_MS: u64 = 5_000;

/// What the watchdog reads, at one moment.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct WatchdogState {
    /// Its thread runs and was not told to end.
    pub runs: bool,
    /// It does not count: suspended, or timed sections under way.
    pub held: bool,
    /// The main loop's last report.
    pub beat: u64,
}

/// What [`Quieted::tick`] has to say.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Stall {
    /// No report for `seconds`, past the limit; `stalls` such stalls so far.
    Standing { seconds: u64, stalls: u32 },
    /// The stall said before is over after `seconds`, and `why`.
    Over {
        seconds: u64,
        stalls: u32,
        why: &'static str,
    },
}

/// The disarmed watchdog's count, kept by us: the same rule as its own
/// loop, so that a stall it would have ended is said in the log, with how
/// long it has lasted, every [`WATCHDOG_SAY_MS`], and counted. (A timed
/// section past its 300 s is not: the count waits while sections run.)
#[derive(Debug, Default)]
pub struct Quieted {
    beat: u64,
    /// When the count started, and the tick before this one.
    since_ms: u64,
    last_ms: Option<u64>,
    /// When the stall under way was last said.
    said_ms: Option<u64>,
    stalls: u32,
}

impl Quieted {
    /// One look at the watchdog's state, about once a second.
    pub fn tick(&mut self, now_ms: u64, state: WatchdogState) -> Option<Stall> {
        let stood = self
            .last_ms
            .replace(now_ms)
            .is_none_or(|last| now_ms.saturating_sub(last) > WATCHDOG_STOOD_MS);
        if !state.runs || state.held || stood || state.beat != self.beat {
            let why = if state.beat != self.beat {
                BEAT_MOVED
            } else if !state.runs {
                "the title's watchdog has ended (the title closes)"
            } else if state.held {
                "the title's watchdog waits (suspended, or a timed section runs)"
            } else {
                "the process stood still, as the title's watchdog starts over"
            };
            let over = self.said_ms.take().map(|_| Stall::Over {
                seconds: now_ms.saturating_sub(self.since_ms) / 1000,
                stalls: self.stalls,
                why,
            });
            (self.beat, self.since_ms) = (state.beat, now_ms);
            return over;
        }
        let silent = now_ms.saturating_sub(self.since_ms);
        if silent < WATCHDOG_LIMIT_MS {
            return None;
        }
        match self.said_ms {
            Some(said) if now_ms.saturating_sub(said) < WATCHDOG_SAY_MS => return None,
            Some(_) => {}
            None => self.stalls += 1,
        }
        self.said_ms = Some(now_ms);
        Some(Stall::Standing {
            seconds: silent / 1000,
            stalls: self.stalls,
        })
    }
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

    /// Where a short jump at `at` (`eb rel8`) lands.
    fn lands(at: usize, rel: u8) -> usize {
        at + 2 + rel as usize
    }

    #[test]
    fn the_watchdog_patches_jump_to_where_each_loop_goes_on() {
        let [first, second, fault] = watchdog();
        for p in [&first, &second, &fault] {
            assert_eq!(p.new.len(), p.expect.len(), "{}", p.what);
        }
        // The skipped block of each loop: mov rax, [handler] (7), test rax,
        // rax (3), je (2), call rax (2), mov dword [0], 0 (11), then int3
        // (1) in the first and xor eax, eax (2), int3 (1) in the second.
        assert_eq!(first.new[0], 0xeb);
        assert_eq!(
            lands(first.rva, first.new[1]),
            first.rva + 7 + 3 + 2 + 2 + 11 + 1
        );
        assert_eq!(lands(first.rva, first.new[1]), 0x2215c41);
        assert_eq!(second.new[..3], [0x31, 0xc0, 0xeb]);
        assert_eq!(
            lands(second.rva + 2, second.new[3]),
            second.rva + 7 + 3 + 2 + 2 + 11 + 2 + 1
        );
        assert_eq!(lands(second.rva + 2, second.new[3]), 0x2215db7);
        // Both loads are of the one handler pointer (rip-relative).
        let pointer =
            |p: &Patch| p.rva + 7 + u32::from_le_bytes(p.expect[3..7].try_into().unwrap()) as usize;
        assert_eq!(pointer(&first), 0x71b6348);
        assert_eq!(pointer(&second), 0x71b6348);
        // The fault's own length, a nop of that length, and the place our
        // crash reports name.
        assert_eq!(fault.rva, 0x23cf683);
        assert_eq!(fault.expect[..3], [0xc7, 0x04, 0x25]);
        assert_eq!(fault.new[..6], [0x66, 0x66, 0x2e, 0x0f, 0x1f, 0x84]);
        // No patch reaches into another.
        assert!(first.rva + first.new.len() <= second.rva);
        assert!(second.rva + second.new.len() <= fault.rva);
    }

    #[test]
    fn the_watchdog_set_is_written_whole_or_not_at_all() {
        let patches = watchdog();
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
        // Written already: the new bytes are not the expected ones.
        let written =
            |rva: usize, _len: usize| patches.iter().find(|p| p.rva == rva).map(|p| p.new.clone());
        assert_eq!(mismatch(&patches, written), Some(&patches[0]));
    }

    fn state(beat: u64) -> WatchdogState {
        WatchdogState {
            runs: true,
            held: false,
            beat,
        }
    }

    #[test]
    fn a_stall_past_the_limit_is_said_every_five_seconds_and_counted_once() {
        let mut quiet = Quieted::default();
        let mut said = Vec::new();
        // Reports every second for ten seconds, then none for 45.
        for second in 0..=55u64 {
            let beat = second.min(10) + 100;
            if let Some(stall) = quiet.tick(second * 1000, state(beat)) {
                said.push((second, stall));
            }
        }
        let standing = |seconds, stalls| Stall::Standing { seconds, stalls };
        assert_eq!(
            said,
            vec![
                (40, standing(30, 1)),
                (45, standing(35, 1)),
                (50, standing(40, 1)),
                (55, standing(45, 1)),
            ]
        );
        // The report field moves: said once, then silence. The reason names
        // every writer of the field, not the main loop alone.
        assert_eq!(
            quiet.tick(56_000, state(111)),
            Some(Stall::Over {
                seconds: 46,
                stalls: 1,
                why: BEAT_MOVED
            })
        );
        assert!(["main loop", "resumed", "took over two"].iter().all(|part| BEAT_MOVED.contains(part)));
        assert_eq!(quiet.tick(57_000, state(112)), None);
        // A second stall counts as the second.
        let mut last = None;
        for second in 58..=88u64 {
            last = quiet.tick(second * 1000, state(112)).or(last);
        }
        assert_eq!(last, Some(standing(30, 2)));
    }

    #[test]
    fn nothing_is_said_of_a_main_loop_that_reports() {
        let mut quiet = Quieted::default();
        for second in 0..600u64 {
            // A report every 29 seconds: under the limit each time.
            assert_eq!(quiet.tick(second * 1000, state(second / 29)), None);
        }
    }

    #[test]
    fn the_count_starts_over_as_the_watchdogs_own_does() {
        // No watchdog thread yet, or told to end: nothing counts.
        let mut quiet = Quieted::default();
        for second in 0..100u64 {
            let idle = WatchdogState {
                runs: false,
                ..state(0)
            };
            assert_eq!(quiet.tick(second * 1000, idle), None);
        }
        // From its start, a main loop that never reports is a stall.
        let mut first = None;
        for second in 100..=131u64 {
            first = first.or(quiet.tick(second * 1000, state(0)).map(|s| (second, s)));
        }
        assert_eq!(
            first,
            Some((
                129,
                Stall::Standing {
                    seconds: 30,
                    stalls: 1
                }
            ))
        );
        // Suspended (or timed sections under way): the stall is over and
        // the count waits.
        let held = WatchdogState {
            held: true,
            ..state(0)
        };
        assert_eq!(
            quiet.tick(132_000, held),
            Some(Stall::Over {
                seconds: 33,
                stalls: 1,
                why: "the title's watchdog waits (suspended, or a timed section runs)"
            })
        );
        for second in 133..200u64 {
            assert_eq!(quiet.tick(second * 1000, held), None);
        }
        // A tick that came over two seconds late (the process stood still,
        // as under the launcher's pause): the count starts over, so 29
        // silent seconds on each side of it are no stall.
        let mut quiet = Quieted::default();
        let mut now = 0;
        for _ in 0..=29 {
            assert_eq!(quiet.tick(now, state(7)), None);
            now += 1000;
        }
        now += 60_000;
        for _ in 0..=29 {
            assert_eq!(quiet.tick(now, state(7)), None);
            now += 1000;
        }
        assert!(matches!(
            quiet.tick(now, state(7)),
            Some(Stall::Standing {
                seconds: 30,
                stalls: 1
            })
        ));
        // The same in the middle of a stall that was said: it is over by
        // the watchdog's rule, and the log says why.
        assert_eq!(
            quiet.tick(now + 10_000, state(7)),
            Some(Stall::Over {
                seconds: 40,
                stalls: 1,
                why: "the process stood still, as the title's watchdog starts over"
            })
        );
        // The title closes during the next one.
        let mut then = now + 10_000;
        let mut said = 0;
        for _ in 0..31 {
            then += 1000;
            said += u32::from(quiet.tick(then, state(7)).is_some());
        }
        assert_eq!(said, 1);
        let closing = WatchdogState {
            runs: false,
            ..state(7)
        };
        assert_eq!(
            quiet.tick(then + 1000, closing),
            Some(Stall::Over {
                seconds: 32,
                stalls: 2,
                why: "the title's watchdog has ended (the title closes)"
            })
        );
    }
}
