//! Test-run shortcut, off by default: with `VICTORY_SKIP_BINK=1` every
//! Bink movie that does not loop (the studio logos, the intro video) stops
//! once its first frame is decoded. Runs b0 and b1 spent 15.4 and 15.6 s in
//! the intro, and the title only starts its story load after it (no
//! DirectStorage request in the intro's last 5 to 10 s). The intro keeps
//! the movie's own clock (`BinkWait`), so `VICTORY_FRAME_SPEED` cannot
//! shorten it (b0).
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
//! The switch unset, empty or `0`: no import is bound differently and this
//! file logs nothing.
// shortcut: whether a movie stops is decided by its loop flag alone, so a
// movie that plays once in a scene stops too; each movie is logged
// ("Bink movie seen", with its name), which names any such case.
// Credit: ending a skipped movie by moving it to its last frame is an idea
// seen in another VIctory fork (trustno1 e31f4740); none of its code is
// used here.

use std::collections::BTreeMap;
use std::sync::{Mutex, MutexGuard, OnceLock, PoisonError};

use victory_loader::{ImportResolver, Provenance, Resolution};
use victory_pe::ImportSymbol;

/// `VICTORY_SKIP_BINK`: `Some(true)` for `1`, `Some(false)` when unset,
/// empty or `0`, `None` for any other value.
fn switch_value(raw: Option<&str>) -> Option<bool> {
    match raw.unwrap_or_default().trim() {
        "" | "0" => Some(false),
        "1" => Some(true),
        _ => None,
    }
}

/// Whether movies are stopped early, read from the environment once.
fn requested() -> bool {
    static REQUESTED: OnceLock<bool> = OnceLock::new();
    *REQUESTED.get_or_init(|| {
        let raw = std::env::var("VICTORY_SKIP_BINK").ok();
        let Some(on) = switch_value(raw.as_deref()) else {
            tracing::warn!(
                value = raw.as_deref().unwrap_or_default(),
                "VICTORY_SKIP_BINK: not 1 or 0, so every movie plays"
            );
            return false;
        };
        if on {
            tracing::info!(
                "VICTORY_SKIP_BINK: Bink movies that do not loop stop after their first frame"
            );
        }
        on
    })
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
    /// Decided at the first call after the open, once the title has set
    /// the loop flag (it sets it before every step).
    fate: Option<Fate>,
}

struct Skipper {
    /// The Bink DLL's own address of each export, by [`Export`]
    /// discriminant; 0 until that export is bound.
    dll_entry: [usize; EXPORTS],
    /// The movies open now, by handle.
    open: BTreeMap<usize, OpenMovie>,
}

static SKIPPER: Mutex<Skipper> = Mutex::new(Skipper {
    dll_entry: [0; EXPORTS],
    open: BTreeMap::new(),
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

/// The fate of `movie`, decided and logged at its first call.
fn fate_of(movie: usize) -> Fate {
    let mut skipper = skipper();
    let open = skipper.open.entry(movie).or_insert_with(|| OpenMovie {
        name: String::new(),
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
    let stop = !loops && frames > 1;
    tracing::info!(
        name = %open.name,
        width,
        height,
        frames,
        loops,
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
/// found at `address`: a thunk when `VICTORY_SKIP_BINK=1` and it is one of
/// the exports above.
pub fn rebind(dll: &str, symbol: &str, address: usize) -> usize {
    rebind_when(requested(), dll, symbol, address)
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
    fn switch_is_one_or_off() {
        assert_eq!(switch_value(None), Some(false));
        assert_eq!(switch_value(Some("")), Some(false));
        assert_eq!(switch_value(Some("0")), Some(false));
        assert_eq!(switch_value(Some("1")), Some(true));
        assert_eq!(switch_value(Some("\t1 ")), Some(true));
        assert_eq!(switch_value(Some("yes")), None);
        assert_eq!(switch_value(Some("all")), None);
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
