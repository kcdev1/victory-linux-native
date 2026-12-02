//! Test-run shortcut, off by default: with `VICTORY_SKIP_BINK=intro` every
//! Bink movie that does not loop and that the title opened from memory
//! (the studio logos and the intro video, which it loads whole before its
//! streaming is up) stops once its first frame is decoded; with
//! `VICTORY_SKIP_BINK=1` every movie that does not loop stops, the ones
//! that play in the world too. Runs b0 and b1 spent 15.4 and 15.6 s in
//! the intro, and the title only starts its story load after it (no
//! DirectStorage request in the intro's last 5 to 10 s). The intro keeps
//! the movie's own clock (`BinkWait`), so `VICTORY_FRAME_SPEED` cannot
//! shorten it (b0).
//!
//! Why `intro`: `1` also stops the clips of a television in the world.
//! Each clip is then held on its first frame until the title, finding it
//! over, opens the next one a second or two later, so the diner's
//! television showed one flat colour (run tg, 2026-12-01: the video
//! target at frame 740 is a clip's opening blue card, [25, 166, 254] in
//! every texel; at 760 and 780 it holds true first frames of two other
//! clips, and 46 movies were opened in 110 s). With the movies playing
//! the same television shows the film. In both runs with the names
//! logged (tv1, tg) the intro is the only movie whose open names memory
//! that starts with a Bink header (`KB2n`); the television's clips and
//! the phone's screen are opened by another route.
//!
//! How: the title keeps using its own Bink2Scarlett.dll, which opens,
//! decodes and closes every movie. With the switch set, the imports of a
//! few of its exports are bound to the thunks of this file instead
//! ([`BinkSkipper`] around the loader's resolver). A thunk passes the call
//! on until the movie's first frame is decoded, so the title never shows
//! frame buffers nothing was decoded into. From then on the movie's frame
//! counters are held at its frame count and the thunks reply in the DLL's
//! place: no time left to wait, no frame to skip, decodes done, no step
//! and no seek. The title's player then finds the movie over by its own
//! test, `LastFrameNum >= Frames` after a step (exe 0x1402ef326; it takes
//! the frame count when it opens the movie, 0x14442ec49). A movie with
//! the loop flag set is never touched (menu backgrounds); nor is one of a
//! single frame.
//!
//! Every thunked export takes the movie handle and at most three more
//! integer or pointer arguments (`BinkOpenWithOptions`: a name, options
//! and flags), so a thunk takes four argument registers and gives all four
//! back to the DLL. An export the title looks up with `GetProcAddress`
//! would not be thunked; this title imports all of the ones used here.
//!
//! Each movie is logged once ("Bink movie seen", with what was decided for
//! it), and a line at most every 5 s counts them: "Bink movies since the
//! last line: ...".
//!
//! The switch unset, empty or `0`: no import is bound differently and this
//! file logs nothing.
// shortcut: with `1`, whether a movie stops is decided by its loop flag
// alone, so a movie that plays once in a scene stops too; with `intro`,
// by that and by how it was opened, so a movie of the world that the title
// opened from memory would stop and an intro it streamed would play. Each
// movie is logged, which names any such case.
// Credit: ending a skipped movie by moving it to its last frame is an idea
// seen in another VIctory fork (trustno1 e31f4740); none of its code is
// used here.

use std::collections::BTreeMap;
use std::sync::{Mutex, MutexGuard, OnceLock, PoisonError};
use std::time::{Duration, Instant};

use victory_loader::{ImportResolver, Provenance, Resolution};
use victory_pe::ImportSymbol;

/// What `VICTORY_SKIP_BINK` asks for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Mode {
    /// Every movie plays.
    Off,
    /// Every movie that does not loop stops.
    All,
    /// Of those, only the ones the title opened from memory.
    Intro,
}

/// `VICTORY_SKIP_BINK`: [`Mode::All`] for `1`, [`Mode::Intro`] for
/// `intro`, [`Mode::Off`] when unset, empty or `0`, `None` for any other
/// value.
fn switch_value(raw: Option<&str>) -> Option<Mode> {
    match raw.unwrap_or_default().trim() {
        "" | "0" => Some(Mode::Off),
        "1" => Some(Mode::All),
        "intro" => Some(Mode::Intro),
        _ => None,
    }
}

/// Which movies are stopped early, read from the environment once.
fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let raw = std::env::var("VICTORY_SKIP_BINK").ok();
        let Some(mode) = switch_value(raw.as_deref()) else {
            tracing::warn!(
                value = raw.as_deref().unwrap_or_default(),
                "VICTORY_SKIP_BINK: not 1, intro or 0, so every movie plays"
            );
            return Mode::Off;
        };
        match mode {
            Mode::Off => {}
            Mode::All => tracing::info!(
                "VICTORY_SKIP_BINK: Bink movies that do not loop stop after their first frame"
            ),
            Mode::Intro => tracing::info!(
                "VICTORY_SKIP_BINK=intro: Bink movies opened from memory that do not loop stop \
                 after their first frame; the others play"
            ),
        }
        mode
    })
}

/// Whether a movie stops once its first frame is decoded. `from_memory`:
/// its open named a Bink file in memory, not a name.
fn stops(mode: Mode, loops: bool, frames: u32, from_memory: bool) -> bool {
    let once = !loops && frames > 1;
    match mode {
        // A thunk only runs with the switch set; `Off` here is a test,
        // which binds the thunks itself.
        Mode::Off | Mode::All => once,
        Mode::Intro => once && from_memory,
    }
}

/// Whether `head`, the first bytes an open names, starts a Bink file:
/// `BIK` (Bink 1) or `KB2` (Bink 2) and a revision letter.
fn is_bink_header(head: [u8; 4]) -> bool {
    (head.starts_with(b"BIK") || head.starts_with(b"KB2")) && head[3].is_ascii_alphabetic()
}

// Byte offsets of the u32 fields read or written in the Bink 2 movie that
// a handle points at, as this title's Bink2Scarlett.dll uses them
// (`BinkShouldSkip` at 0x5640 reads the two frame numbers and the count,
// `BinkSetWillLoop` at 0x5620 sets the loop bit).
const WIDTH: usize = 0x0;
const HEIGHT: usize = 0x4;
/// How many frames the movie has.
const FRAME_COUNT: usize = 0x8;
/// The frame being decoded or shown, counted from 1.
const CURRENT_FRAME: usize = 0xc;
/// The frame shown last: the one the title compares with the count.
const SHOWN_FRAME: usize = 0x10;
const FLAGS: usize = 0x20;
/// In the flags: start again after the last frame.
const LOOP_BIT: u32 = 0x80;

/// The u32 at `offset` in `movie`.
///
/// # Safety
/// `movie` is a handle the Bink DLL returned and has not closed yet.
unsafe fn field(movie: usize, offset: usize) -> u32 {
    // SAFETY: the caller's; the fields are 4-byte aligned.
    unsafe { ((movie + offset) as *const u32).read() }
}

/// Sets the u32 at `offset` in `movie`.
///
/// # Safety
/// As for [`field`].
unsafe fn set_field(movie: usize, offset: usize, value: u32) {
    // SAFETY: the caller's.
    unsafe { ((movie + offset) as *mut u32).write(value) }
}

/// Puts `movie` on its last frame, where the title's test ends it.
///
/// # Safety
/// As for [`field`].
unsafe fn hold_on_last_frame(movie: usize) {
    // SAFETY: the caller's. The DLL is no longer called for this movie
    // (only to close it), so nothing else writes these fields.
    unsafe {
        let count = field(movie, FRAME_COUNT);
        set_field(movie, CURRENT_FRAME, count);
        set_field(movie, SHOWN_FRAME, count);
    }
}

/// The thunked exports. The discriminant is the index into [`THUNKS`] and
/// into [`Skipper::dll_entry`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Export {
    Open,
    Close,
    Wait,
    ShouldSkip,
    DoFrame,
    DoFrameAsync,
    DoFrameAsyncMulti,
    DoFrameAsyncWait,
    NextFrame,
    Goto,
}

const EXPORTS: usize = 10;

impl Export {
    const ALL: [Export; EXPORTS] = [
        Export::Open,
        Export::Close,
        Export::Wait,
        Export::ShouldSkip,
        Export::DoFrame,
        Export::DoFrameAsync,
        Export::DoFrameAsyncMulti,
        Export::DoFrameAsyncWait,
        Export::NextFrame,
        Export::Goto,
    ];

    fn symbol(self) -> &'static str {
        match self {
            Export::Open => "BinkOpenWithOptions",
            Export::Close => "BinkClose",
            Export::Wait => "BinkWait",
            Export::ShouldSkip => "BinkShouldSkip",
            Export::DoFrame => "BinkDoFrame",
            Export::DoFrameAsync => "BinkDoFrameAsync",
            Export::DoFrameAsyncMulti => "BinkDoFrameAsyncMulti",
            Export::DoFrameAsyncWait => "BinkDoFrameAsyncWait",
            Export::NextFrame => "BinkNextFrame",
            Export::Goto => "BinkGoto",
        }
    }

    fn named(symbol: &str) -> Option<Export> {
        Self::ALL
            .into_iter()
            .find(|export| export.symbol() == symbol)
    }

    /// What the title gets from this export, in the DLL's place, for a
    /// stopped movie; `None` for the two that always reach the DLL.
    fn reply_when_stopped(self) -> Option<usize> {
        match self {
            Export::Open | Export::Close => None,
            // A decode started, or waited for, is reported as done.
            Export::DoFrameAsync | Export::DoFrameAsyncMulti | Export::DoFrameAsyncWait => Some(1),
            // No time left to wait, no frame to skip, nothing decoded, the
            // movie neither stepped nor moved.
            Export::Wait
            | Export::ShouldSkip
            | Export::DoFrame
            | Export::NextFrame
            | Export::Goto => Some(0),
        }
    }
}

/// The signature every thunked export is called with (see the module
/// comment).
type BinkFn = extern "win64" fn(usize, usize, usize, usize) -> usize;

extern "win64" fn thunk<const SLOT: usize>(a: usize, b: usize, c: usize, d: usize) -> usize {
    intercept(Export::ALL[SLOT], [a, b, c, d])
}

const THUNKS: [BinkFn; EXPORTS] = [
    thunk::<0>, thunk::<1>, thunk::<2>, thunk::<3>, thunk::<4>, thunk::<5>, thunk::<6>, thunk::<7>,
    thunk::<8>, thunk::<9>,
];

/// What happens to a movie.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Fate {
    /// The DLL plays it as usual.
    Plays,
    /// It stops once its first frame is decoded; until then every call
    /// reaches the DLL. `decode_started`: the DLL accepted an asynchronous
    /// decode of it.
    StopsSoon { decode_started: bool },
    /// Held on its last frame; the thunks reply in the DLL's place.
    Stopped,
}

/// A movie's fate after the DLL returned `ret` from `export`.
fn next_fate(fate: Fate, export: Export, ret: usize) -> Fate {
    let Fate::StopsSoon { decode_started } = fate else {
        return fate;
    };
    // Bink returns 32-bit values; the upper half of the register is junk.
    let accepted = ret as u32 != 0;
    match export {
        // A synchronous decode: the first frame is in its buffers now.
        Export::DoFrame => Fate::Stopped,
        Export::DoFrameAsync | Export::DoFrameAsyncMulti => Fate::StopsSoon {
            decode_started: decode_started || accepted,
        },
        // The wait for a started decode came back done.
        Export::DoFrameAsyncWait if decode_started && accepted => Fate::Stopped,
        _ => fate,
    }
}

struct OpenMovie {
    /// The name the title opened it by (empty when it was opened before
    /// the thunks were bound).
    name: String,
    /// The open named a Bink file in memory ([`is_bink_header`]).
    from_memory: bool,
    /// Decided at the first call after the open, once the title has set
    /// the loop flag (it sets it before every step).
    fate: Option<Fate>,
}

/// Movies by what was decided for them at their first call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Tally {
    seen: u64,
    /// Stopped once their first frame was decoded.
    stopped: u64,
    /// Left playing because they loop or have one frame.
    looping: u64,
    /// Left playing with `intro` because they were not opened from memory.
    of_the_world: u64,
}

impl Tally {
    const NONE: Tally = Tally {
        seen: 0,
        stopped: 0,
        looping: 0,
        of_the_world: 0,
    };

    fn count(&mut self, stop: bool, once: bool) {
        self.seen += 1;
        if stop {
            self.stopped += 1;
        } else if once {
            self.of_the_world += 1;
        } else {
            self.looping += 1;
        }
    }
}

/// The least time between two counting lines.
const LINE_EVERY: Duration = Duration::from_secs(5);

/// The counting line for `now` after `told` was said, if anything was
/// counted since.
fn tally_line(now: Tally, told: Tally) -> Option<String> {
    (now != told).then(|| {
        format!(
            "Bink movies since the last line: seen {} (since the start {}); stopped after their \
             first frame {} ({}); left playing: looping or of one frame {} ({}), not opened from \
             memory (VICTORY_SKIP_BINK=intro) {} ({})",
            now.seen - told.seen,
            now.seen,
            now.stopped - told.stopped,
            now.stopped,
            now.looping - told.looping,
            now.looping,
            now.of_the_world - told.of_the_world,
            now.of_the_world,
        )
    })
}

struct Skipper {
    /// The Bink DLL's own address of each export, by [`Export`]
    /// discriminant; 0 until that export is bound.
    dll_entry: [usize; EXPORTS],
    /// The movies open now, by handle.
    open: BTreeMap<usize, OpenMovie>,
    /// Every movie decided so far, and what the last counting line said.
    tally: Tally,
    told: Tally,
    told_at: Option<Instant>,
}

static SKIPPER: Mutex<Skipper> = Mutex::new(Skipper {
    dll_entry: [0; EXPORTS],
    open: BTreeMap::new(),
    tally: Tally::NONE,
    told: Tally::NONE,
    told_at: None,
});

fn skipper() -> MutexGuard<'static, Skipper> {
    SKIPPER.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Calls the Bink DLL's own `export`.
fn call_dll(export: Export, [a, b, c, d]: [usize; 4]) -> usize {
    // The lock is released before the call: some of these block.
    let entry = skipper().dll_entry[export as usize];
    // SAFETY: a thunk is only handed out after its export's address was
    // stored, and the title passed these four registers (module comment).
    let real = unsafe { std::mem::transmute::<usize, BinkFn>(entry) };
    real(a, b, c, d)
}

/// Longest movie name read.
const NAME_LIMIT: usize = 260;

/// The NUL-ended name at `at` (the title's argument to the open).
fn name_at(at: usize) -> String {
    if at == 0 {
        return String::new();
    }
    let bytes: Vec<u8> = (0..NAME_LIMIT)
        // SAFETY: the title passes a NUL-ended name; reading stops at the
        // NUL or at the limit.
        .map(|i| unsafe { ((at + i) as *const u8).read() })
        .take_while(|&byte| byte != 0)
        .collect();
    String::from_utf8_lossy(&bytes).into_owned()
}

/// Whether the open's first argument, `at`, points at a Bink file in
/// memory ([`is_bink_header`]), not at a name.
fn opened_from_memory(at: usize) -> bool {
    if at == 0 {
        return false;
    }
    let mut head = [0u8; 4];
    for (i, byte) in head.iter_mut().enumerate() {
        // SAFETY: as in `name_at`: a NUL-ended name, read up to its NUL,
        // or a Bink file, which is longer than its header.
        *byte = unsafe { ((at + i) as *const u8).read() };
        if *byte == 0 {
            break;
        }
    }
    is_bink_header(head)
}

/// Says the counting line when one is due.
fn say_tally(skipper: &mut Skipper) {
    if skipper.told_at.is_some_and(|at| at.elapsed() < LINE_EVERY) {
        return;
    }
    if let Some(line) = tally_line(skipper.tally, skipper.told) {
        tracing::info!("{line}");
        skipper.told = skipper.tally;
        skipper.told_at = Some(Instant::now());
    }
}

/// The fate of `movie`, decided and logged at its first call.
fn fate_of(movie: usize) -> Fate {
    let mut skipper = skipper();
    say_tally(&mut skipper);
    let open = skipper.open.entry(movie).or_insert_with(|| OpenMovie {
        name: String::new(),
        from_memory: false,
        fate: None,
    });
    if let Some(fate) = open.fate {
        return fate;
    }
    // SAFETY: the title calls Bink with a movie it opened and has not
    // closed (a close removes it from `open`).
    let (width, height, frames, flags) = unsafe {
        (
            field(movie, WIDTH),
            field(movie, HEIGHT),
            field(movie, FRAME_COUNT),
            field(movie, FLAGS),
        )
    };
    let loops = flags & LOOP_BIT != 0;
    let from_memory = open.from_memory;
    let stop = stops(mode(), loops, frames, from_memory);
    tracing::info!(
        name = %open.name,
        width,
        height,
        frames,
        loops,
        from_memory,
        stop,
        "Bink movie seen"
    );
    let fate = if stop {
        Fate::StopsSoon {
            decode_started: false,
        }
    } else {
        Fate::Plays
    };
    open.fate = Some(fate);
    skipper.tally.count(stop, !loops && frames > 1);
    fate
}

/// Body of every thunk.
fn intercept(export: Export, args: [usize; 4]) -> usize {
    let movie = args[0];
    match export {
        Export::Open => {
            // `movie` is the name here; the DLL returns the handle.
            let handle = call_dll(export, args);
            if handle != 0 {
                let open = OpenMovie {
                    name: name_at(movie),
                    from_memory: opened_from_memory(movie),
                    fate: None,
                };
                skipper().open.insert(handle, open);
            }
            handle
        }
        Export::Close => {
            skipper().open.remove(&movie);
            call_dll(export, args)
        }
        // A failed open's null handle: the DLL deals with it.
        _ if movie == 0 => call_dll(export, args),
        _ => {
            let fate = fate_of(movie);
            if fate == Fate::Stopped
                && let Some(reply) = export.reply_when_stopped()
            {
                // SAFETY: as in `fate_of`.
                unsafe { hold_on_last_frame(movie) };
                return reply;
            }
            let ret = call_dll(export, args);
            let next = next_fate(fate, export, ret);
            if next != fate {
                let mut skipper = skipper();
                if let Some(open) = skipper.open.get_mut(&movie) {
                    if next == Fate::Stopped {
                        // SAFETY: as in `fate_of`.
                        unsafe { hold_on_last_frame(movie) };
                        tracing::info!(
                            name = %open.name,
                            "Bink movie stopped: first frame decoded, put on its last"
                        );
                    }
                    open.fate = Some(next);
                }
            }
            ret
        }
    }
}

/// The address the title gets for the import `dll!symbol` that the loader
/// found at `address`: a thunk when `VICTORY_SKIP_BINK` is `1` or `intro`
/// and it is one of the exports above.
pub fn rebind(dll: &str, symbol: &str, address: usize) -> usize {
    rebind_when(mode() != Mode::Off, dll, symbol, address)
}

fn rebind_when(on: bool, dll: &str, symbol: &str, address: usize) -> usize {
    if !on || address == 0 || !dll.to_ascii_lowercase().starts_with("bink") {
        return address;
    }
    let Some(export) = Export::named(symbol) else {
        return address;
    };
    let mut skipper = skipper();
    let entry = &mut skipper.dll_entry[export as usize];
    if *entry != 0 && *entry != address {
        // shortcut: the thunks hold one address per export, so only the
        // first Bink DLL bound is covered.
        tracing::warn!(
            dll,
            symbol,
            "VICTORY_SKIP_BINK: not the first Bink DLL bound, so its movies play"
        );
        return address;
    }
    *entry = address;
    THUNKS[export as usize] as usize
}

/// An import resolver that asks `.0`, then hands the title a thunk for
/// each Bink export it found in a title DLL ([`rebind`]).
pub struct BinkSkipper<'a>(pub &'a dyn ImportResolver);

impl ImportResolver for BinkSkipper<'_> {
    fn resolve(&self, dll: &str, symbol: &ImportSymbol) -> Resolution {
        let resolution = self.0.resolve(dll, symbol);
        if let (
            Resolution::Found {
                address,
                provenance: Provenance::Title,
            },
            ImportSymbol::Name { name, .. },
        ) = (resolution, symbol)
        {
            return Resolution::Found {
                address: rebind(dll, name, address),
                provenance: Provenance::Title,
            };
        }
        resolution
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn switch_is_one_intro_or_off() {
        assert_eq!(switch_value(None), Some(Mode::Off));
        assert_eq!(switch_value(Some("")), Some(Mode::Off));
        assert_eq!(switch_value(Some("0")), Some(Mode::Off));
        assert_eq!(switch_value(Some("1")), Some(Mode::All));
        assert_eq!(switch_value(Some("\t1 ")), Some(Mode::All));
        assert_eq!(switch_value(Some("intro")), Some(Mode::Intro));
        assert_eq!(switch_value(Some(" intro\n")), Some(Mode::Intro));
        assert_eq!(switch_value(Some("Intro")), None);
        assert_eq!(switch_value(Some("yes")), None);
        assert_eq!(switch_value(Some("all")), None);
    }

    #[test]
    fn intro_stops_only_movies_opened_from_memory() {
        // `1` (and a test's thunks, bound with the switch unset): the loop
        // flag and the frame count alone, as before `intro` existed.
        for mode in [Mode::All, Mode::Off] {
            for from_memory in [false, true] {
                assert!(stops(mode, false, 450, from_memory));
                assert!(!stops(mode, true, 151, from_memory));
                assert!(!stops(mode, false, 1, from_memory));
            }
        }
        // `intro`: the intro (run tg: 3840x2160, 450 frames, its open names
        // `KB2n`) stops; a television clip (1920x1080, 11974 frames, not
        // from memory) plays; so do a looping phone screen and a still.
        assert!(stops(Mode::Intro, false, 450, true));
        assert!(!stops(Mode::Intro, false, 11974, false));
        assert!(!stops(Mode::Intro, true, 151, false));
        assert!(!stops(Mode::Intro, true, 151, true));
        assert!(!stops(Mode::Intro, false, 1, true));

        assert!(is_bink_header(*b"KB2n"));
        assert!(is_bink_header(*b"KB2a"));
        assert!(is_bink_header(*b"BIKi"));
        // A name, a short name (the rest is zero), other bytes.
        assert!(!is_bink_header(*b"movi"));
        assert!(!is_bink_header(*b"KB2\0"));
        assert!(!is_bink_header(*b"KB\0\0"));
        assert!(!is_bink_header(*b"KB2/"));
        assert!(!is_bink_header([0xf0, 0x2e, 0x6f, 0xba]));

        // What an open names: a Bink file in memory, a name, nothing.
        let file = *b"KB2n\x10\x5f\x00\x01 the rest of the file";
        assert!(opened_from_memory(file.as_ptr() as usize));
        assert!(!opened_from_memory(c"movies\\intro.bk2".as_ptr() as usize));
        assert!(!opened_from_memory(c"KB".as_ptr() as usize));
        assert!(!opened_from_memory(0));
    }

    #[test]
    fn the_counting_line_tells_what_changed() {
        let mut tally = Tally::NONE;
        assert_eq!(tally_line(tally, Tally::NONE), None);
        // The intro stops; two television clips play under `intro`; the
        // phone's screen loops.
        tally.count(true, true);
        let told = tally;
        tally.count(false, true);
        tally.count(false, true);
        tally.count(false, false);
        assert_eq!(
            tally,
            Tally {
                seen: 4,
                stopped: 1,
                looping: 1,
                of_the_world: 2
            }
        );
        assert_eq!(
            tally_line(tally, told).as_deref(),
            Some(
                "Bink movies since the last line: seen 3 (since the start 4); stopped after \
                 their first frame 0 (1); left playing: looping or of one frame 1 (1), not \
                 opened from memory (VICTORY_SKIP_BINK=intro) 2 (2)"
            )
        );
        assert_eq!(tally_line(tally, tally), None);
    }

    #[test]
    fn a_movie_stops_once_its_first_frame_is_decoded() {
        let soon = Fate::StopsSoon {
            decode_started: false,
        };
        let started = Fate::StopsSoon {
            decode_started: true,
        };
        // No call but a finished decode stops it.
        for export in [
            Export::Wait,
            Export::ShouldSkip,
            Export::NextFrame,
            Export::Goto,
            Export::DoFrameAsyncWait,
        ] {
            assert_eq!(next_fate(soon, export, 1), soon, "{export:?}");
        }
        assert_eq!(next_fate(soon, Export::DoFrame, 0), Fate::Stopped);
        // Asynchronously: accepted, then waited for.
        assert_eq!(next_fate(soon, Export::DoFrameAsync, 0), soon);
        assert_eq!(next_fate(soon, Export::DoFrameAsync, 1), started);
        assert_eq!(next_fate(started, Export::DoFrameAsyncMulti, 0), started);
        assert_eq!(next_fate(started, Export::DoFrameAsyncWait, 0), started);
        assert_eq!(
            next_fate(started, Export::DoFrameAsyncWait, 0x5_0000_0000),
            started
        );
        assert_eq!(
            next_fate(started, Export::DoFrameAsyncWait, 1),
            Fate::Stopped
        );
        // A movie that plays, or has stopped, stays so.
        assert_eq!(next_fate(Fate::Plays, Export::DoFrame, 1), Fate::Plays);
        assert_eq!(next_fate(Fate::Stopped, Export::Goto, 0), Fate::Stopped);
        // Replies for a stopped movie; open and close always reach the DLL.
        assert_eq!(Export::Wait.reply_when_stopped(), Some(0));
        assert_eq!(Export::DoFrame.reply_when_stopped(), Some(0));
        assert_eq!(Export::DoFrameAsync.reply_when_stopped(), Some(1));
        assert_eq!(Export::DoFrameAsyncWait.reply_when_stopped(), Some(1));
        assert_eq!(Export::Open.reply_when_stopped(), None);
        assert_eq!(Export::Close.reply_when_stopped(), None);
        // Every export's symbol finds it again, and its discriminant is its
        // place in `ALL` (the thunks rely on that).
        for (slot, export) in Export::ALL.into_iter().enumerate() {
            assert_eq!(Export::named(export.symbol()), Some(export));
            assert_eq!(export as usize, slot);
        }
    }

    /// The fake DLL's calls, by symbol, in order.
    static DLL_CALLS: Mutex<Vec<&'static str>> = Mutex::new(Vec::new());
    /// What the fake open returns.
    static NEXT_HANDLE: Mutex<usize> = Mutex::new(0);

    fn dll_calls() -> Vec<&'static str> {
        std::mem::take(&mut *DLL_CALLS.lock().unwrap())
    }

    /// One fake DLL export per slot of [`Export::ALL`].
    extern "win64" fn fake<const SLOT: usize>(movie: usize, _: usize, _: usize, _: usize) -> usize {
        let export = Export::ALL[SLOT];
        DLL_CALLS.lock().unwrap().push(export.symbol());
        match export {
            Export::Open => *NEXT_HANDLE.lock().unwrap(),
            Export::Wait => 3,
            Export::DoFrameAsync | Export::DoFrameAsyncMulti | Export::DoFrameAsyncWait => 1,
            Export::NextFrame => {
                // SAFETY: a test movie.
                unsafe {
                    let shown = field(movie, CURRENT_FRAME);
                    set_field(movie, SHOWN_FRAME, shown);
                    set_field(movie, CURRENT_FRAME, shown + 1);
                }
                0
            }
            _ => 0,
        }
    }

    const FAKES: [BinkFn; EXPORTS] = [
        fake::<0>, fake::<1>, fake::<2>, fake::<3>, fake::<4>, fake::<5>, fake::<6>, fake::<7>,
        fake::<8>, fake::<9>,
    ];

    /// A test movie (only the fields up to the flags), never freed.
    fn test_movie(frames: u32, flags: u32) -> usize {
        let movie = Box::leak(Box::new([0u32; FLAGS / 4 + 1])).as_mut_ptr() as usize;
        // SAFETY: just allocated, large enough.
        unsafe {
            set_field(movie, WIDTH, 1920);
            set_field(movie, HEIGHT, 1080);
            set_field(movie, FRAME_COUNT, frames);
            set_field(movie, CURRENT_FRAME, 1);
            set_field(movie, FLAGS, flags);
        }
        movie
    }

    fn frames_of(movie: usize) -> (u32, u32) {
        // SAFETY: a test movie.
        unsafe { (field(movie, CURRENT_FRAME), field(movie, SHOWN_FRAME)) }
    }

    // The thunks share one global table, so this is the only test that
    // binds them.
    #[test]
    fn bound_thunks_stop_movies_that_do_not_loop() {
        const DLL: &str = "Bink2Scarlett.dll";
        // Left alone: switch off, another DLL, an export not thunked.
        assert_eq!(rebind_when(false, DLL, "BinkWait", 0x40), 0x40);
        assert_eq!(rebind_when(true, "xmem.dll", "BinkWait", 0x40), 0x40);
        assert_eq!(rebind_when(true, DLL, "BinkPause", 0x40), 0x40);

        let mut bound = [None::<BinkFn>; EXPORTS];
        for export in Export::ALL {
            let fake = FAKES[export as usize] as usize;
            let address = rebind_when(true, DLL, export.symbol(), fake);
            assert_eq!(address, THUNKS[export as usize] as usize);
            // Binding the same address again gives the same thunk.
            assert_eq!(rebind_when(true, DLL, export.symbol(), fake), address);
            // SAFETY: a thunk, of this type.
            bound[export as usize] = Some(unsafe { std::mem::transmute::<usize, BinkFn>(address) });
        }
        let call = |export: Export, a: usize, b: usize| bound[export as usize].unwrap()(a, b, 0, 0);
        // Another Bink DLL's export at another address keeps it.
        assert_eq!(rebind_when(true, "BINK2b.dll", "BinkWait", 0x80), 0x80);

        // The intro: opened by name, plays to its first decoded frame,
        // then stops on its last without the DLL.
        let intro = test_movie(453, 0);
        *NEXT_HANDLE.lock().unwrap() = intro;
        let name = c"movies\\intro.bk2";
        assert_eq!(call(Export::Open, name.as_ptr() as usize, 0), intro);
        assert_eq!(skipper().open[&intro].name, "movies\\intro.bk2");
        assert_eq!(call(Export::Wait, intro, 0), 3);
        assert_eq!(call(Export::DoFrameAsyncMulti, intro, 2), 1);
        assert_eq!(frames_of(intro), (1, 0));
        assert_eq!(call(Export::DoFrameAsyncWait, intro, u32::MAX as usize), 1);
        assert_eq!(frames_of(intro), (453, 453));
        assert_eq!(
            dll_calls(),
            [
                "BinkOpenWithOptions",
                "BinkWait",
                "BinkDoFrameAsyncMulti",
                "BinkDoFrameAsyncWait"
            ]
        );
        assert_eq!(call(Export::Wait, intro, 0), 0);
        assert_eq!(call(Export::ShouldSkip, intro, 0), 0);
        assert_eq!(call(Export::NextFrame, intro, 0), 0);
        assert_eq!(call(Export::Goto, intro, 1), 0);
        assert_eq!(call(Export::DoFrameAsync, intro, 2), 1);
        assert_eq!(call(Export::DoFrameAsyncWait, intro, 0), 1);
        assert_eq!(frames_of(intro), (453, 453));
        assert!(dll_calls().is_empty());

        // A menu background loops and plays; so does a one-frame movie.
        let menu = test_movie(120, LOOP_BIT);
        assert_eq!(call(Export::DoFrame, menu, 0), 0);
        assert_eq!(call(Export::NextFrame, menu, 0), 0);
        assert_eq!(frames_of(menu), (2, 1));
        let still = test_movie(1, 0);
        assert_eq!(call(Export::DoFrame, still, 0), 0);
        assert_eq!(call(Export::Wait, still, 0), 3);
        assert_eq!(
            dll_calls(),
            ["BinkDoFrame", "BinkNextFrame", "BinkDoFrame", "BinkWait"]
        );

        // Closes reach the DLL and forget the movies.
        for movie in [intro, menu, still] {
            call(Export::Close, movie, 0);
        }
        assert_eq!(dll_calls(), ["BinkClose"; 3]);
        assert!(skipper().open.is_empty());

        // A failed open records nothing, and its null handle goes to the
        // DLL.
        *NEXT_HANDLE.lock().unwrap() = 0;
        assert_eq!(call(Export::Open, name.as_ptr() as usize, 0), 0);
        assert_eq!(call(Export::Wait, 0, 0), 3);
        assert_eq!(dll_calls(), ["BinkOpenWithOptions", "BinkWait"]);
        assert!(skipper().open.is_empty());
    }
}
