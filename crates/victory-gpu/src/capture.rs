//! Presented frames written to PNG files, to see what reaches the screen:
//! with `VICTORY_CAPTURE=<folder>`, every frame whose number is a power of
//! two (the frames the log reports) is saved as `frame-<n>.png`, at half
//! size. Only in builds with diagnostics.
//!
//! `frame-<n>.png` is the present's first plane alone. Series S presents
//! two (`crate::present`): the game and, laid over it, the interface, which
//! holds the menus, the loading screens, the prompts and the intro's movie.
//! With `VICTORY_CAPTURE_WINDOW=1` a saved frame whose present composes
//! planes is saved a second time as `window-<n>.png` ([`window`]): the
//! window's back buffer, as shown.

use std::path::PathBuf;

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;

mod bc;

pub(crate) use crate::shot::read_back;
use crate::shot::read_back_of;

/// The folder frames go to, if capturing.
pub(crate) fn folder() -> Option<&'static PathBuf> {
    static FOLDER: std::sync::OnceLock<Option<PathBuf>> = std::sync::OnceLock::new();
    FOLDER
        .get_or_init(|| std::env::var_os("VICTORY_CAPTURE").map(PathBuf::from))
        .as_ref()
}

/// Frames listed in `VICTORY_CAPTURE_FRAMES` (comma-separated): saved
/// too, and their draws traced at debug level.
pub(crate) fn listed(n: u64) -> bool {
    static LIST: std::sync::OnceLock<Vec<u64>> = std::sync::OnceLock::new();
    let named = LIST.get_or_init(|| frame_list("VICTORY_CAPTURE_FRAMES")).contains(&n);
    // `VICTORY_CAPTURE_WORLD`: also the 2nd and the 6th frame after the first
    // one that ran 500 draws or more (a title's first 3D frames: their
    // numbers depend on how long the menus were shown), and the 30th and
    // the 80th (the title opens with a cutscene made in the
    // engine: later shots of it, in case the first is dark by design).
    //
    // `VICTORY_CAPTURE_WORLD_ALSO` (comma-separated): more frames counted
    // from that first one (the title's blue patches show from
    // about the 118th frame on, when the window's model has arrived and
    // the reflections hold values: none of the four above has them).
    static ALSO: std::sync::OnceLock<Vec<u64>> = std::sync::OnceLock::new();
    let also = ALSO.get_or_init(|| frame_list("VICTORY_CAPTURE_WORLD_ALSO"));
    let first = WORLD.load(std::sync::atomic::Ordering::Relaxed);
    let after = n.wrapping_sub(first);
    named
        || first != u64::MAX && ([2, 6, 30, 80].contains(&after) || also.contains(&after))
        || first_bind_frame(n)
        || shader_frame(n)
}

/// `VICTORY_CAPTURE_WINDOW=1` (off unless `1`; read once): each saved
/// frame whose present composes planes is also saved as
/// `window-<n>.png`, the window's back buffer with every plane laid over
/// the first, before the frame-rate counter and the settings menu are
/// drawn. What `frame-<n>.png` cannot show: with the movies on, the saved
/// frames of the intro (1 to about 840 on Series S) were all black while
/// each frame's listing has the movie's three planes uploaded, converted
/// and drawn into the 3840x2160 interface plane (run rtph1, frames 256,
/// 384, 512). A present of one plane copied whole is not saved twice
/// (`frame-<n>.png` is that window); `VICTORY_FPS_OVERLAY_SHOT` of the
/// same frame replaces the file with the window and its counter.
pub(crate) fn window() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = window_from(std::env::var("VICTORY_CAPTURE_WINDOW").ok().as_deref());
        if on {
            tracing::info!(
                "VICTORY_CAPTURE_WINDOW: a saved frame whose present composes planes is also saved as \
                 window-<frame>.png, the window as shown (frame-<frame>.png is the first plane alone)"
            );
        }
        on
    })
}

fn window_from(value: Option<&str>) -> bool {
    value.is_some_and(|v| v.trim() == "1")
}

/// Windows saved so far ([`window`]), for the line said with each.
static WINDOWS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Saves the window of frame `frame`, read back by [`read_back`] from the
/// swap chain's back buffer.
pub(crate) fn save_window(
    frame: u64,
    planes: usize,
    buffer: &ID3D12Resource,
    footprint: &D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
) {
    save_read_back_as(&format!("window-{frame}"), buffer, footprint);
    let saved = WINDOWS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
    tracing::info!(
        frame,
        planes,
        saved,
        "VICTORY_CAPTURE_WINDOW: the window as shown read back (planes composed; windows saved so far)"
    );
}

fn frame_list(name: &str) -> Vec<u64> {
    std::env::var(name).unwrap_or_default().split(',').filter_map(|f| f.trim().parse().ok()).collect()
}

/// `VICTORY_LIST_FRAMES` adds operation listings and host submission IDs
/// for the named frames. These frames do not request a present readback.
/// So does a sighting (`crate::sighting`, F9) for the frame it lists.
#[cfg(feature = "diagnostics")]
pub(crate) fn ops_requested(frame: u64) -> bool {
    ops_named(frame) || crate::sighting::listing(frame)
}

/// Whether `VICTORY_LIST_FRAMES` names `frame`.
#[cfg(feature = "diagnostics")]
fn ops_named(frame: u64) -> bool {
    static LIST: std::sync::OnceLock<Vec<u64>> = std::sync::OnceLock::new();
    LIST.get_or_init(|| frame_list("VICTORY_LIST_FRAMES")).contains(&frame)
}

/// `VICTORY_CAPTURE_SHADER=<hash>[,<hash>...]` (16-digit hashes, or
/// prefixes of 8 digits or more; at most [`WANTED_MOST`]): for each, the
/// frame in which a pipeline with that shader is first bound, and the
/// frame after it, are captured like listed frames (op listing; with
/// `VICTORY_DUMP_TARGETS`, their targets; with `VICTORY_DUMP_SOURCES`,
/// `VICTORY_DUMP_AFTER`, ... their dumps). For passes whose frame moves
/// from run to run, such as the per-character skin bake
/// (`PS_BakeDecorations`) or the lighting table `PS_IntegrateEnvBRDF`
/// draws once (frame 396 to 499, 2026-12-02): fixed frame numbers missed
/// them, or took 180 listed frames to catch one.
static SHADER_FIRST: [std::sync::atomic::AtomicU64; WANTED_MOST] =
    [const { std::sync::atomic::AtomicU64::new(u64::MAX) }; WANTED_MOST];

/// The hashes `VICTORY_CAPTURE_SHADER` names at most.
const WANTED_MOST: usize = 8;

/// The shaders `VICTORY_CAPTURE_SHADER` names (lower case; empty: none).
pub(crate) fn wanted_shaders() -> &'static [String] {
    static WANTED: std::sync::OnceLock<Vec<String>> = std::sync::OnceLock::new();
    WANTED.get_or_init(|| {
        let (wanted, refused) = parse_wanted(&std::env::var("VICTORY_CAPTURE_SHADER").unwrap_or_default());
        if !refused.is_empty() {
            tracing::warn!(
                "VICTORY_CAPTURE_SHADER: entries left out (not 8 to 16 hex digits, or past {WANTED_MOST}): {}",
                refused.join(",")
            );
        }
        wanted
    })
}

/// [`wanted_shaders`] from the switch's text, and the entries refused.
fn parse_wanted(value: &str) -> (Vec<String>, Vec<String>) {
    let (mut wanted, mut refused) = (Vec::new(), Vec::new());
    for entry in parse_hashes(value) {
        let ok = (8..=16).contains(&entry.len()) && entry.chars().all(|c| c.is_ascii_hexdigit());
        if ok && wanted.len() < WANTED_MOST {
            wanted.push(entry);
        } else {
            refused.push(entry);
        }
    }
    (wanted, refused)
}

/// Which of [`wanted_shaders`] names shader `hash`.
fn wanted_index(wanted: &[String], hash: &str) -> Option<usize> {
    wanted.iter().position(|w| hash.starts_with(w.as_str()))
}

/// Whether `VICTORY_CAPTURE_SHADER` names shader `hash`.
pub(crate) fn wanted_shader(hash: &str) -> bool {
    wanted_index(wanted_shaders(), hash).is_some()
}

/// Whether frame `n` is the frame of a wanted shader's first bind or the
/// one after it.
fn first_bind_frame(n: u64) -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    SHADER_FIRST.iter().any(|f| covers_first(f.load(Relaxed), n))
}

/// Frame `n` is first bind frame `first` (`u64::MAX`: none) or the next.
fn covers_first(first: u64, n: u64) -> bool {
    first != u64::MAX && (n == first || n == first.saturating_add(1))
}

/// A pipeline with shader `hash` was bound for the first time, while frame
/// `frame` is being recorded.
pub(crate) fn shader_bound(hash: &str, frame: u64) {
    let Some(i) = wanted_index(wanted_shaders(), hash) else {
        return;
    };
    use std::sync::atomic::Ordering::Relaxed;
    if SHADER_FIRST[i].compare_exchange(u64::MAX, frame, Relaxed, Relaxed).is_ok() {
        tracing::info!(hash, frame, "VICTORY_CAPTURE_SHADER: the shader's first bind; frames {} and {} are captured", frame, frame + 1);
    }
}

/// `VICTORY_CAPTURE_SHADER_FRAMES=<n>` (at most 16): after the first bind's
/// two frames, up to `n` more frames in which a draw or dispatch with that
/// shader runs are captured, each from that draw on. A pipeline is bound
/// for the first time once, and the title bakes more characters later
/// with the same one (the 1,024-texel bake came first, Series S's
/// 128-texel ones after).
static SHADER_FRAMES: [std::sync::atomic::AtomicU64; 16] =
    [const { std::sync::atomic::AtomicU64::new(u64::MAX) }; 16];
static SHADER_FRAMES_TAKEN: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

fn shader_frames_most() -> usize {
    static MOST: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *MOST.get_or_init(|| {
        std::env::var("VICTORY_CAPTURE_SHADER_FRAMES").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0).min(16)
    })
}

/// Whether frame `n` is one of [`SHADER_FRAMES`].
fn shader_frame(n: u64) -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    let taken = SHADER_FRAMES_TAKEN.load(Relaxed).min(16);
    SHADER_FRAMES[..taken].iter().any(|f| f.load(Relaxed) == n)
}

/// `VICTORY_CAPTURE_SHADER_SIZE=<n>,...`: [`SHADER_FRAMES`] are taken only
/// by draws whose first viewport is `n` texels wide or high (a bake's
/// viewport is the size of the mip it draws: 1,024 for the first bake,
/// 128 for Series S's later ones), so other bakes with the same shader in
/// the frames after the first do not use up the slots. Empty: any draw or
/// dispatch.
fn shader_sizes() -> &'static [u32] {
    static SIZES: std::sync::OnceLock<Vec<u32>> = std::sync::OnceLock::new();
    SIZES.get_or_init(|| {
        std::env::var("VICTORY_CAPTURE_SHADER_SIZE")
            .unwrap_or_default()
            .split(',')
            .filter_map(|v| v.trim().parse().ok())
            .collect()
    })
}

/// Whether a draw with first viewport `viewport` (width, height; none for
/// a dispatch or a draw without one) may take a [`SHADER_FRAMES`] slot.
fn size_wanted(sizes: &[u32], viewport: Option<(u32, u32)>) -> bool {
    sizes.is_empty() || viewport.is_some_and(|(w, h)| sizes.contains(&w) || sizes.contains(&h))
}

/// A draw or dispatch with the shader `VICTORY_CAPTURE_SHADER` names is
/// recorded in frame `frame` (`viewport`: its first viewport's width and
/// height, none for a dispatch): captured from here on, if
/// `VICTORY_CAPTURE_SHADER_FRAMES` leaves room and the viewport is one
/// `VICTORY_CAPTURE_SHADER_SIZE` names.
pub(crate) fn shader_drawn(frame: u64, viewport: Option<(u32, u32)>) {
    use std::sync::atomic::Ordering::Relaxed;
    let most = shader_frames_most();
    let bound = SHADER_FIRST.iter().any(|f| f.load(Relaxed) != u64::MAX);
    if most == 0 || !bound || first_bind_frame(frame) || shader_frame(frame) {
        return;
    }
    if !size_wanted(shader_sizes(), viewport) {
        // Once a frame: which sizes were passed over.
        static SKIPPED: std::sync::Mutex<(u64, Vec<Option<(u32, u32)>>)> = std::sync::Mutex::new((0, Vec::new()));
        let mut skipped = SKIPPED.lock().unwrap_or_else(|e| e.into_inner());
        if skipped.0 != frame {
            *skipped = (frame, Vec::new());
        }
        if !skipped.1.contains(&viewport) {
            skipped.1.push(viewport);
            tracing::info!(
                frame,
                ?viewport,
                sizes = ?shader_sizes(),
                "VICTORY_CAPTURE_SHADER_SIZE: a draw with the shader at another size; no frame slot taken"
            );
        }
        return;
    }
    let i = SHADER_FRAMES_TAKEN.fetch_add(1, Relaxed);
    if i >= most {
        SHADER_FRAMES_TAKEN.store(most, Relaxed);
        // Once: the frames from here on are missed.
        static FULL: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        if !FULL.swap(true, Relaxed) {
            tracing::info!(frame, most, ?viewport, "VICTORY_CAPTURE_SHADER_FRAMES: all slots taken; later draws with the shader are not captured");
        }
        return;
    }
    SHADER_FRAMES[i].store(frame, Relaxed);
    tracing::info!(frame, taken = i + 1, most, ?viewport, "VICTORY_CAPTURE_SHADER_FRAMES: a draw with the shader; frame {frame} is captured from here on");
}

/// With a capture folder, for the frames [`listed`] or [`ops_requested`]: `what` is added to
/// the frame's `frame-<n>-ops.txt`, one line per draw, dispatch, copy or
/// drop in the order recorded (the title records on several threads, so
/// lines of different lists interleave; each names its list). The file
/// says which pass writes which target, to find the pass whose output
/// stays empty.
#[cfg(feature = "diagnostics")]
pub(crate) fn op(list: usize, what: impl FnOnce() -> String) {
    op_at(crate::queue::presented() + 1, list, None, what);
}

#[cfg(feature = "diagnostics")]
pub(crate) fn host_op(list: &crate::host::HostList, what: impl FnOnce() -> String) {
    let now = crate::queue::presented() + 1;
    let frame = if list_whole() {
        let mut frames = RECORDING_FRAMES.lock().unwrap_or_else(|e| e.into_inner());
        recording_frame(&mut frames, list.recording(), now)
    } else {
        now
    };
    let recording = ops_requested(frame).then(|| list.recording());
    op_at(frame, std::ptr::from_ref(list) as usize, recording, what);
}

/// `VICTORY_LIST_WHOLE=1` (off unless `1`): the ops a host list records
/// (draws, dispatches, copies: what [`host_op`] notes) go to the listing
/// of the frame in which that recording began, not of the frame being
/// built when each is noted. Without it a listing is cut at the present:
/// the title records its late passes (the tiled lighting among them) on
/// threads still recording when the frame is presented, so their ops land
/// in the next frame's listing, which is not written unless that frame is
/// listed too (bl105 and lt110 frames 1100-1150: no lighting draw in the
/// file; eb114, every frame from 380 to 560 listed: the lighting at the
/// start of frame 457's file, spread over 458's, at the end of 459's).
/// Lines noted by list address alone (`STENCIL REF`, `DEPTH BOUNDS`) and
/// the queues' lines (`SUBMIT`, `RUN held`) keep the present's count.
#[cfg(feature = "diagnostics")]
fn list_whole() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_LIST_WHOLE").is_ok_and(|v| v.trim() == "1"))
}

/// The frame each live host list recording began in ([`list_whole`]).
#[cfg(feature = "diagnostics")]
static RECORDING_FRAMES: std::sync::LazyLock<std::sync::Mutex<std::collections::HashMap<u64, u64>>> =
    std::sync::LazyLock::new(Default::default);

/// Presents a recording's ops follow the frame it began in at most; a
/// recording older than that (one the title keeps and submits often) goes
/// on with the present's count.
#[cfg(any(feature = "diagnostics", test))]
const WHOLE_LAG: u64 = 2;

/// The listing an op of recording `recording` (0: none) goes to while frame
/// `now` is being built: the frame the recording began in, within
/// [`WHOLE_LAG`] presents. Recordings older than that are let go of once
/// `frames` grows large.
#[cfg(any(feature = "diagnostics", test))]
fn recording_frame(frames: &mut std::collections::HashMap<u64, u64>, recording: u64, now: u64) -> u64 {
    if recording == 0 {
        return now;
    }
    let start = *frames.entry(recording).or_insert(now);
    if frames.len() > 4096 {
        frames.retain(|_, f| now.saturating_sub(*f) <= WHOLE_LAG);
    }
    if now.saturating_sub(start) > WHOLE_LAG { now } else { start }
}

#[cfg(feature = "diagnostics")]
fn op_at(frame: u64, list: usize, recording: Option<u64>, what: impl FnOnce() -> String) {
    use std::io::Write;
    // A frame a switch names is listed in the capture folder, as before;
    // one only a sighting lists (`crate::sighting`, F9), in its own file.
    let named = listed(frame) || ops_named(frame);
    if !named && !crate::sighting::listing(frame) {
        // Before the world: the last lines are kept, and written out when
        // it starts (`before-world-ops.txt`): what the title drew just
        // before (the title shows a title card there, whose text
        // did not show).
        if world_on() && WORLD.load(std::sync::atomic::Ordering::Relaxed) == u64::MAX {
            // At most 300 lines of a frame: the world's first frame alone
            // (thousands of operations, recorded before it is known to be
            // the world's) pushed everything before it out.
            static IN_FRAME: std::sync::Mutex<(u64, u32)> = std::sync::Mutex::new((0, 0));
            {
                let mut in_frame = IN_FRAME.lock().unwrap_or_else(|e| e.into_inner());
                if in_frame.0 != frame {
                    *in_frame = (frame, 0);
                }
                in_frame.1 += 1;
                if in_frame.1 > 300 {
                    return;
                }
            }
            let what = what();
            let mut ring = RING.lock().unwrap_or_else(|e| e.into_inner());
            if ring.len() >= RING_LINES {
                ring.pop_front();
            }
            ring.push_back(format!("frame {frame} list {list:#x} {what}"));
        }
        return;
    }
    let folder = if named { folder() } else { None };
    if folder.is_none() && !crate::sighting::listing(frame) {
        return;
    }
    // The open file, and each frame's lines so far: an operation of a frame
    // recorded after the next one began reopens that frame's file to
    // append (created anew, the file lost the frame's other lines), and
    // numbers on from them.
    static FILE: std::sync::Mutex<(Option<(u64, std::fs::File)>, Vec<(u64, u64)>)> =
        std::sync::Mutex::new((None, Vec::new()));
    let what = what();
    let mut guard = FILE.lock().unwrap_or_else(|e| e.into_inner());
    let (file, counts) = &mut *guard;
    if file.as_ref().is_none_or(|f| f.0 != frame) {
        let path = match folder {
            Some(folder) => folder.join(format!("frame-{frame}-ops.txt")),
            None => match crate::sighting::ops_file(frame) {
                Some(path) => path,
                None => return,
            },
        };
        let seen = counts.iter().any(|c| c.0 == frame);
        let opened = if seen {
            std::fs::OpenOptions::new().append(true).open(path)
        } else {
            std::fs::File::create(path)
        };
        let Ok(opened) = opened else {
            return;
        };
        if !seen {
            counts.push((frame, 0));
        }
        *file = Some((frame, opened));
    }
    let Some(c) = counts.iter_mut().find(|c| c.0 == frame) else {
        return;
    };
    c.1 += 1;
    if let Some((_, f)) = file.as_mut() {
        let _ = writeln!(f, "{} list {list:#x} {what}", c.1);
        if let Some(recording) = recording {
            let _ = writeln!(f, "    ~recording {recording}");
        }
    }
    let number = c.1;
    drop(guard);
    LAST_OP.lock().unwrap_or_else(|e| e.into_inner()).insert(list, (frame, number));
}

/// Joins a host submission to its recorded command lists. The title's
/// ExecuteCommandLists markers name guest lists and can precede the send.
#[cfg(feature = "diagnostics")]
pub(crate) fn host_submission(number: u64, lists: &[&crate::host::HostList]) {
    let frame = crate::queue::presented() + 1;
    if !ops_requested(frame) || lists.is_empty() {
        return;
    }
    op_at(frame, 0, None, || {
        use std::fmt::Write;
        let mut line = format!("HOST SUBMIT {number}");
        for list in lists {
            // A held list is moved before submission. Its recording ID
            // stays the same while the Rust wrapper's address changes.
            let _ = write!(line, " {}", list.recording());
        }
        line
    });
}

/// The number [`op`] last gave a line of each list, and its frame.
#[cfg(feature = "diagnostics")]
static LAST_OP: std::sync::LazyLock<std::sync::Mutex<std::collections::HashMap<usize, (u64, u64)>>> =
    std::sync::LazyLock::new(Default::default);

/// The frame and number of the last line [`op`] wrote for `list` (the
/// `<op>` at the head of a `frame-<n>-ops.txt` line), if any: a list is
/// recorded by one thread, so right after a draw's line it is that draw's.
#[cfg(feature = "diagnostics")]
pub(crate) fn last_op(list: usize) -> Option<(u64, u64)> {
    LAST_OP.lock().unwrap_or_else(|e| e.into_inner()).get(&list).copied()
}

/// The last lines of [`op`] before the world.
#[cfg(feature = "diagnostics")]
static RING: std::sync::Mutex<std::collections::VecDeque<String>> =
    std::sync::Mutex::new(std::collections::VecDeque::new());
#[cfg(feature = "diagnostics")]
const RING_LINES: usize = 6000;

/// Whether `VICTORY_CAPTURE_WORLD` is set.
fn world_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_CAPTURE_WORLD").is_some())
}

/// The first frame that ran 500 draws or more (`VICTORY_CAPTURE_WORLD`).
static WORLD: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(u64::MAX);

/// At the present of `frame`: the draws run on the host so far.
pub(crate) fn frame_drew(frame: u64, drawn: u64) {
    use std::sync::atomic::Ordering::Relaxed;
    static LAST: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let before = LAST.swap(drawn, Relaxed);
    if world_on()
        && drawn.saturating_sub(before) >= 500
        && WORLD.compare_exchange(u64::MAX, frame, Relaxed, Relaxed).is_ok()
    {
        tracing::info!(frame, "the first frame of 500 draws or more: frames {} and {} are captured", frame + 2, frame + 6);
        #[cfg(feature = "diagnostics")]
        if let Some(folder) = folder() {
            let lines: Vec<String> = std::mem::take(&mut *RING.lock().unwrap_or_else(|e| e.into_inner())).into();
            let _ = std::fs::write(folder.join("before-world-ops.txt"), lines.join("
"));
        }
    }
}

/// Whether frame `n` is saved.
pub(crate) fn wanted(n: u64) -> bool {
    // Before the world, with `VICTORY_CAPTURE_WORLD`: every 16th frame too
    // (small pictures of menus, loading screens and title cards).
    let before_world = world_on() && n.is_multiple_of(16) && WORLD.load(std::sync::atomic::Ordering::Relaxed) == u64::MAX;
    // In the world: every 8th frame's picture, a timeline of the opening
    // cutscene (its shots do not fall on the same frame numbers from run to
    // run, so single frames cannot be compared between runs).
    let first = WORLD.load(std::sync::atomic::Ordering::Relaxed);
    let in_world = world_on() && first != u64::MAX && n > first && (n - first).is_multiple_of(8);
    folder().is_some() && (n.is_power_of_two() || listed(n) || before_world || in_world)
}

thread_local! {
    /// Where this thread's pictures go instead of [`folder`]: a sighting's
    /// folder while its targets are dumped ([`dump_targets`]).
    static INTO: std::cell::RefCell<Option<PathBuf>> = const { std::cell::RefCell::new(None) };
}

/// Saves 8-bit RGBA or BGRA rows (`pitch` bytes apart) as `<name>.png`,
/// at half size.
fn save_as(name: &str, width: u32, height: u32, pitch: usize, bgra: bool, rows: &[u8]) {
    save_scaled(name, width, height, pitch, bgra, rows, 2);
}

/// As [`save_as`], every `step`th pixel of every `step`th row (1: full
/// size).
fn save_scaled(name: &str, width: u32, height: u32, pitch: usize, bgra: bool, rows: &[u8], step: u32) {
    let into = INTO.with_borrow(Clone::clone);
    let Some(folder) = into.as_ref().or(folder()) else { return };
    let step = step.max(1);
    let (w, h) = ((width / step).max(1), (height / step).max(1));
    let step = step as usize;
    // Filter byte 0 per row, then RGB of the pixels kept.
    let mut raw = Vec::with_capacity((w as usize * 3 + 1) * h as usize);
    for y in 0..h as usize {
        raw.push(0);
        let row = &rows[(step * y).min(height as usize - 1) * pitch..];
        for x in 0..w as usize {
            let p = &row[(step * x).min(width as usize - 1) * 4..][..3];
            if bgra {
                raw.extend([p[2], p[1], p[0]]);
            } else {
                raw.extend_from_slice(p);
            }
        }
    }
    let png = crate::shot::png(w, h, &raw);
    let path = folder.join(format!("{name}.png"));
    match std::fs::create_dir_all(folder).and_then(|()| std::fs::write(&path, png)) {
        Ok(()) => tracing::info!(path = %path.display(), "frame saved"),
        Err(e) => tracing::warn!(error = %e, path = %path.display(), "frame not saved"),
    }
}

/// Saves a frame read back by [`read_back`] (8-bit color only).
pub(crate) fn save_read_back(
    frame: u64,
    buffer: &ID3D12Resource,
    footprint: &D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
) {
    save_read_back_as(&format!("frame-{frame}"), buffer, footprint);
}

/// As [`save_read_back`], as `<name>.png`.
pub(crate) fn save_read_back_as(
    name: &str,
    buffer: &ID3D12Resource,
    footprint: &D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
) {
    let f = footprint.Footprint;
    let bgra = match f.Format {
        DXGI_FORMAT_R8G8B8A8_UNORM | DXGI_FORMAT_R8G8B8A8_UNORM_SRGB => false,
        DXGI_FORMAT_B8G8R8A8_UNORM | DXGI_FORMAT_B8G8R8A8_UNORM_SRGB => true,
        other => {
            tracing::warn!(format = other.0, "frame not saved: not 8-bit color");
            return;
        }
    };
    let mut data = std::ptr::null_mut();
    // SAFETY: the copy finished (every submission is waited for); the
    // mapping spans the footprint's rows.
    unsafe {
        if buffer.Map(0, None, Some(&mut data)).is_err() {
            return;
        }
        let len = f.RowPitch as usize * f.Height as usize;
        let rows = std::slice::from_raw_parts(data.cast::<u8>(), len);
        save_as(name, f.Width, f.Height, f.RowPitch as usize, bgra, rows);
        buffer.Unmap(0, None);
    }
}

/// With `VICTORY_DUMP_TARGETS` set: title textures the frames listed in
/// `VICTORY_CAPTURE_FRAMES` render to or write, in first-use order, saved
/// at that frame's present as `frame-<n>-<i>-<resource>-<w>x<h>-f<format>.png`
/// (what each holds at the end of the frame; formats normalized to show
/// structure: floats scaled by their largest value, depth by its range).
/// The host copies are held: the title may release a target before the
/// frame is presented.
///
/// The same list holds the destinations of the frame's copies
/// (`VICTORY_DUMP_COPIES`), the sources of block copies, and the textures
/// the shaders `VICTORY_DUMP_SOURCES` names sample: `<i>` is the order of
/// first use over all of them, so the files of one frame sort by the step
/// that first touched each texture. Their names carry the role after `<i>`
/// (`-copy`, `-blocks`, `-src`; targets keep the plain name).
static TARGETS: std::sync::Mutex<Vec<Noted>> = std::sync::Mutex::new(Vec::new());

/// A texture [`dump_targets`] saves.
struct Noted {
    resource: usize,
    copy: std::sync::Arc<crate::resource::HostTexture>,
    role: Role,
    /// What noted it, for its dump lines (`VICTORY_DUMP_PED_ALBEDO`: the
    /// draws and record words that name it); empty for the other roles.
    why: String,
}

/// What a dumped texture is to its frame.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Role {
    /// Rendered to, a depth target, or stored to (`VICTORY_DUMP_TARGETS`).
    Target,
    /// The source of a copy of blocks into a block-compressed texture: a
    /// texture of one texel a block, the output of a compute compressor
    /// (`VICTORY_DUMP_COPIES`).
    Blocks,
    /// The destination of a copy (`VICTORY_DUMP_COPIES`).
    Copy,
    /// Sampled by a shader `VICTORY_DUMP_SOURCES` names.
    Source,
    /// Named by the material words of a draw `VICTORY_DUMP_PED_ALBEDO`
    /// looks at (`crate::draw`, `State::dump_ped_albedo`).
    Ped,
    /// A render target as a draw left it (`VICTORY_DUMP_AFTER`).
    After,
}

impl Role {
    fn word(self) -> &'static str {
        match self {
            Role::Target => "target",
            Role::Blocks => "blocks",
            Role::Copy => "copy",
            Role::Source => "src",
            Role::Ped => "ped",
            Role::After => "after",
        }
    }
}

/// Copies of blocks in the frame being built: the source texture (one
/// texel a block) and the destination's block-compressed format, which the
/// source's dump decodes it as too.
static BLOCKS: std::sync::Mutex<Vec<(usize, u32)>> = std::sync::Mutex::new(Vec::new());

fn dump_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| folder().is_some() && std::env::var_os("VICTORY_DUMP_TARGETS").is_some())
}

/// `VICTORY_DUMP_RAW=1` (off unless `1`): each texture dump's values are
/// also saved whole as `<name>.npy` beside its PNG ([`raw_texels`]): every
/// texel at full size, every channel (alpha too), floats as 32-bit floats,
/// normalized formats as their 0..1 (or -1..1) values, integer formats as
/// 32-bit integers. The PNG is scaled for display through 8 bits (a cube
/// curve for float colour) and at half size for targets: the 2026-12-02
/// lighting table's 0.5 was read through that. `tools/dumpval.py` reads
/// the `.npy` when it is there.
fn raw_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_DUMP_RAW").is_ok_and(|v| v.trim() == "1"))
}

/// The values of a texture's texels as a NumPy array ([`raw_texels`]).
#[derive(Debug, PartialEq)]
struct Raw {
    /// NumPy's type: `<f4`, `<u4` or `<i4`.
    descr: &'static str,
    channels: usize,
    /// The values, little-endian, row by row.
    bytes: Vec<u8>,
}

/// What a texel of `format` holds, for [`raw_texels`]: bytes a texel,
/// channels, and the array's type.
fn raw_layout(format: u32) -> Option<(usize, usize, &'static str)> {
    const F: &str = "<f4";
    const U: &str = "<u4";
    const I: &str = "<i4";
    Some(match format {
        1 | 3 => (16, 4, U),
        2 => (16, 4, F),
        4 => (16, 4, I),
        5 | 7 => (12, 3, U),
        6 => (12, 3, F),
        8 => (12, 3, I),
        9..=11 | 13 => (8, 4, F),
        12 => (8, 4, U),
        14 => (8, 4, I),
        15 | 17 => (8, 2, U),
        16 => (8, 2, F),
        18 => (8, 2, I),
        19..=22 => (8, 1, F),
        23 | 24 | 89 => (4, 4, F),
        25 => (4, 4, U),
        26 | 67 => (4, 3, F),
        27..=29 | 31 | 87 | 88 | 90..=93 => (4, 4, F),
        30 => (4, 4, U),
        32 => (4, 4, I),
        33..=35 | 37 => (4, 2, F),
        36 => (4, 2, U),
        38 => (4, 2, I),
        39..=41 | 44..=46 => (4, 1, F),
        42 | 47 => (4, 1, U),
        43 => (4, 1, I),
        48 | 49 | 51 => (2, 2, F),
        50 => (2, 2, U),
        52 => (2, 2, I),
        53..=56 | 58 => (2, 1, F),
        57 => (2, 1, U),
        59 => (2, 1, I),
        60 | 61 | 63 | 65 => (1, 1, F),
        62 => (1, 1, U),
        64 => (1, 1, I),
        _ => return None,
    })
}

/// The `w` by `h` texels of a mip read back (rows `pitch` bytes apart) as
/// [`Raw`] values; `None` for a format not handled (block-compressed ones
/// among them) or rows too short.
fn raw_texels(format: u32, w: usize, h: usize, pitch: usize, rows: &[u8]) -> Option<Raw> {
    let (n, channels, descr) = raw_layout(format)?;
    if !spans(rows, pitch, w, h, n) {
        return None;
    }
    let u16_at = |b: &[u8], i: usize| u16::from_le_bytes([b[2 * i], b[2 * i + 1]]);
    let u32_at = |b: &[u8], i: usize| u32::from_le_bytes(b[4 * i..4 * i + 4].try_into().unwrap_or([0; 4]));
    let unorm = |v: u32, bits: u32| v as f32 / ((1u64 << bits) - 1) as f32;
    let snorm = |v: i32, bits: u32| (v as f32 / ((1i64 << (bits - 1)) - 1) as f32).max(-1.0);
    let mut bytes = Vec::with_capacity(w * h * channels * 4);
    let push_f = |v: f32, out: &mut Vec<u8>| out.extend(v.to_le_bytes());
    for y in 0..h {
        for x in 0..w {
            let b = &rows[y * pitch + x * n..][..n];
            match format {
                // Words as they are (integer and typeless 32-bit formats).
                1 | 3 | 4 | 5 | 7 | 8 | 15 | 17 | 18 | 42 | 43 => {
                    for i in 0..channels {
                        bytes.extend(u32_at(b, i).to_le_bytes());
                    }
                }
                2 | 6 | 16 | 39..=41 | 19..=22 => {
                    for i in 0..channels {
                        bytes.extend(u32_at(b, i).to_le_bytes());
                    }
                }
                9 | 10 | 33 | 34 | 53 | 54 => {
                    for i in 0..channels {
                        push_f(half(u16_at(b, i)), &mut bytes);
                    }
                }
                11 | 35 | 55 | 56 => {
                    for i in 0..channels {
                        push_f(unorm(u32::from(u16_at(b, i)), 16), &mut bytes);
                    }
                }
                13 | 37 | 58 => {
                    for i in 0..channels {
                        push_f(snorm(i32::from(u16_at(b, i) as i16), 16), &mut bytes);
                    }
                }
                12 | 36 | 57 => {
                    for i in 0..channels {
                        bytes.extend(u32::from(u16_at(b, i)).to_le_bytes());
                    }
                }
                14 | 38 | 59 => {
                    for i in 0..channels {
                        bytes.extend(i32::from(u16_at(b, i) as i16).to_le_bytes());
                    }
                }
                23 | 24 | 25 | 89 => {
                    let v = u32_at(b, 0);
                    let c = [v & 0x3ff, v >> 10 & 0x3ff, v >> 20 & 0x3ff, v >> 30];
                    for (i, &c) in c.iter().enumerate() {
                        match format {
                            25 => bytes.extend(c.to_le_bytes()),
                            // The XR bias: 384 is 0.0, 894 is 1.0.
                            89 if i < 3 => push_f((c as f32 - 384.0) / 510.0, &mut bytes),
                            _ => push_f(unorm(c, if i < 3 { 10 } else { 2 }), &mut bytes),
                        }
                    }
                }
                26 => {
                    let v = u32_at(b, 0);
                    for c in [small_float(v & 0x7ff, 6), small_float(v >> 11 & 0x7ff, 6), small_float(v >> 22, 5)] {
                        push_f(c, &mut bytes);
                    }
                }
                67 => {
                    let v = u32_at(b, 0);
                    let scale = 2f32.powi((v >> 27) as i32 - 24);
                    for k in 0..3 {
                        push_f((v >> (9 * k) & 0x1ff) as f32 * scale, &mut bytes);
                    }
                }
                27..=29 | 87 | 88 | 90..=93 => {
                    let rgba = if matches!(format, 27..=29) { [b[0], b[1], b[2], b[3]] } else { [b[2], b[1], b[0], b[3]] };
                    for c in rgba {
                        push_f(unorm(u32::from(c), 8), &mut bytes);
                    }
                }
                31 | 51 | 63 => {
                    for &c in &b[..channels] {
                        push_f(snorm(i32::from(c as i8), 8), &mut bytes);
                    }
                }
                30 | 50 | 62 => {
                    for &c in &b[..channels] {
                        bytes.extend(u32::from(c).to_le_bytes());
                    }
                }
                32 | 52 | 64 => {
                    for &c in &b[..channels] {
                        bytes.extend(i32::from(c as i8).to_le_bytes());
                    }
                }
                48 | 49 | 60 | 61 | 65 => {
                    for &c in &b[..channels] {
                        push_f(unorm(u32::from(c), 8), &mut bytes);
                    }
                }
                44..=46 => push_f(unorm(u32_at(b, 0) & 0xff_ffff, 24), &mut bytes),
                47 => bytes.extend((u32_at(b, 0) >> 24).to_le_bytes()),
                _ => return None,
            }
        }
    }
    Some(Raw { descr, channels, bytes })
}

/// A NumPy `.npy` file (format 1.0) of `raw`'s values, `h` by `w` by
/// its channels.
fn npy(h: usize, w: usize, raw: &Raw) -> Vec<u8> {
    let mut header = format!(
        "{{'descr': '{}', 'fortran_order': False, 'shape': ({h}, {w}, {}), }}",
        raw.descr, raw.channels
    );
    // Magic, version, length, header: a multiple of 64 bytes, ended by a newline.
    let total = (10 + header.len() + 1).next_multiple_of(64);
    header.extend(std::iter::repeat_n(' ', total - 10 - header.len() - 1));
    header.push('\n');
    let mut out = Vec::with_capacity(total + raw.bytes.len());
    out.extend_from_slice(b"\x93NUMPY\x01\x00");
    out.extend((header.len() as u16).to_le_bytes());
    out.extend_from_slice(header.as_bytes());
    out.extend_from_slice(&raw.bytes);
    out
}

/// Saves `raw` as `<name>.npy` where [`save_scaled`] saves pictures.
fn save_npy(name: &str, h: usize, w: usize, raw: &Raw) {
    let into = INTO.with_borrow(Clone::clone);
    let Some(folder) = into.as_ref().or(folder()) else { return };
    let path = folder.join(format!("{name}.npy"));
    match std::fs::create_dir_all(folder).and_then(|()| std::fs::write(&path, npy(h, w, raw))) {
        Ok(()) => tracing::info!(path = %path.display(), "raw values saved"),
        Err(e) => tracing::warn!(error = %e, path = %path.display(), "raw values not saved"),
    }
}

/// `VICTORY_DUMP_MIPS=1`: every mip of each dumped target, not mip 0 alone.
fn mips_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_DUMP_MIPS").is_ok_and(|v| v.trim() == "1"))
}

/// `VICTORY_DUMP_COPIES=1`: the destinations of the captured frames' copies
/// are dumped, every mip ([`copy_frame`]).
fn copies_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| folder().is_some() && std::env::var("VICTORY_DUMP_COPIES").is_ok_and(|v| v.trim() == "1"))
}

/// `VICTORY_DUMP_SOURCES=<hash>,...` (16-digit shader hashes or prefixes):
/// for the captured frames' draws and dispatches with one of these
/// shaders, the words of their constant buffers and the views they name
/// are logged, and the textures they sample are dumped once a frame
/// (`crate::draw`, `State::dump_sources`).
fn source_list() -> &'static [String] {
    static LIST: std::sync::OnceLock<Vec<String>> = std::sync::OnceLock::new();
    LIST.get_or_init(|| {
        if folder().is_none() {
            return Vec::new();
        }
        std::env::var("VICTORY_DUMP_SOURCES")
            .unwrap_or_default()
            .split(',')
            .map(|s| s.trim().to_ascii_lowercase())
            .filter(|s| !s.is_empty())
            .collect()
    })
}

/// Whether the frame being built is captured and `VICTORY_DUMP_SOURCES`
/// names any shader.
pub(crate) fn sources_now() -> bool {
    !source_list().is_empty() && listed(crate::queue::presented() + 1)
}

/// Whether `VICTORY_DUMP_SOURCES` names shader `hash`.
pub(crate) fn source_shader(hash: &str) -> bool {
    source_list().iter().any(|w| hash.starts_with(w.as_str()))
}

/// Notes `resource` for [`dump_targets`] in `role`, once a frame (the
/// first role it is noted in stays; `why` is added to what it was noted
/// for): its step (the `<i>` of its files) if it is noted now. A source is
/// never made here: one without a host copy is said so.
fn note(resource: crate::object::This, role: Role, why: &str) -> Option<usize> {
    let mut targets = TARGETS.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(i) = targets.iter().position(|n| n.resource == resource as usize) {
        let n = &mut targets[i];
        if !why.is_empty() && n.why.len() < 400 {
            if !n.why.is_empty() {
                n.why.push_str(", ");
            }
            n.why.push_str(why);
        }
        return Some(i);
    }
    let copy = match role {
        Role::Source | Role::Ped => crate::resource::host_copy_made(resource),
        _ => crate::resource::host_copy(resource),
    };
    match copy {
        Some(copy) => {
            targets.push(Noted { resource: resource as usize, copy, role, why: why.to_owned() });
            Some(targets.len() - 1)
        }
        None => {
            if role == Role::Source {
                tracing::info!(?resource, "texture dump: a sampled source without a host copy at the draw, not dumped (tried again at its next draw)");
            }
            None
        }
    }
}

/// Notes a title texture the frame being built renders to or writes.
pub(crate) fn note_target(resource: crate::object::This) {
    // The frames a switch names, with `VICTORY_DUMP_TARGETS`; the frame a
    // sighting dumps (`crate::sighting`, F10).
    let frame = crate::queue::presented() + 1;
    if resource.is_null() || !(dump_on() && listed(frame) || crate::sighting::dumping(frame)) {
        return;
    }
    let _ = note(resource, Role::Target, "");
}

/// A copy into title texture `dst` (from texture `src`, if a texture) is
/// recorded in the frame being built (`VICTORY_DUMP_COPIES`). A copy from a
/// texture of one texel a block into a block-compressed one notes the
/// source too, decoded as the destination's blocks.
pub(crate) fn note_copy(dst: crate::object::This, src: Option<crate::object::This>) {
    if dst.is_null() || !copies_on() || !copy_frame(crate::queue::presented() + 1) {
        return;
    }
    if let Some(src) = src.filter(|s| !s.is_null())
        && let (Some(to), Some(from)) = (crate::resource::host_made(dst), crate::resource::host_made(src))
    {
        // SAFETY: live resources.
        let (a, b) = unsafe { (to.GetDesc(), from.GetDesc()) };
        let to_format = a.Format.0 as u32;
        if bc::family(to_format).is_some_and(|(_, bytes)| Some(bytes) == texel_bytes(b.Format.0 as u32)) {
            let _ = note(src, Role::Blocks, "");
            let mut blocks = BLOCKS.lock().unwrap_or_else(|e| e.into_inner());
            if !blocks.contains(&(src as usize, to_format)) {
                blocks.push((src as usize, to_format));
            }
        }
    }
    let _ = note(dst, Role::Copy, "");
}

/// Whether the copies of frame `n` are dumped (`VICTORY_DUMP_COPIES`): with
/// `VICTORY_CAPTURE_SHADER`, only the frames that shader captures (its
/// first bind's two and [`SHADER_FRAMES`]), not every listed one (each
/// dump of every mip of up to about 40 copies stalls the frame); without,
/// every [`listed`] frame.
fn copy_frame(n: u64) -> bool {
    if wanted_shaders().is_empty() {
        return listed(n);
    }
    first_bind_frame(n) || shader_frame(n)
}

/// A draw or dispatch with a shader `VICTORY_DUMP_SOURCES` names renders
/// to or stores to title texture `resource`: dumped as a target (every mip
/// with `VICTORY_DUMP_MIPS`), without `VICTORY_DUMP_TARGETS` dumping every
/// other target of the frame.
pub(crate) fn note_written(resource: crate::object::This) {
    if resource.is_null() || !sources_now() {
        return;
    }
    let _ = note(resource, Role::Target, "");
}

/// Sources noted in the frame being built, and that frame
/// (`VICTORY_DUMP_SOURCES` dumps each once a captured frame: a texture's
/// state at a later bake, after streaming or a mip drop, may differ from
/// the first).
static SOURCES_NOTED: std::sync::Mutex<(u64, Vec<usize>)> = std::sync::Mutex::new((0, Vec::new()));

/// A shader `VICTORY_DUMP_SOURCES` names samples title texture `resource`
/// (`why`: where its slot was found): dumped, every mip, at the end of the
/// frame being built, unless it is already.
pub(crate) fn note_source(resource: crate::object::This, why: &str) {
    if resource.is_null() || !sources_now() {
        return;
    }
    let frame = crate::queue::presented() + 1;
    {
        let mut noted = SOURCES_NOTED.lock().unwrap_or_else(|e| e.into_inner());
        if noted.0 != frame {
            *noted = (frame, Vec::new());
        }
        if noted.1.contains(&(resource as usize)) {
            return;
        }
    }
    if note(resource, Role::Source, "").is_some() {
        let mut noted = SOURCES_NOTED.lock().unwrap_or_else(|e| e.into_inner());
        if noted.0 == frame {
            noted.1.push(resource as usize);
        }
        tracing::info!(frame, ?resource, why, "texture dump: a sampled source noted, dumped at frame {frame}'s end");
    }
}

/// `VICTORY_DUMP_PED_ALBEDO=<hash>,...` (16-digit pixel shader hashes or
/// prefixes): for the captured frames' draws with one of these shaders (at
/// most [`PED_DRAWS`] a frame), the material words the shader picks its
/// textures by are read from title memory as it reads them, each texture
/// they name is logged with its slot and host state, and dumped once a
/// frame, every mip ([`note_ped`]; `crate::draw`, `State::dump_ped_albedo`).
/// Needs `VICTORY_CAPTURE` (the folder the dumps go to) and captured frames
/// (`VICTORY_CAPTURE_FRAMES`, `VICTORY_CAPTURE_SHADER`, ...).
fn ped_list() -> &'static [String] {
    static LIST: std::sync::OnceLock<Vec<String>> = std::sync::OnceLock::new();
    LIST.get_or_init(|| {
        if folder().is_none() {
            return Vec::new();
        }
        parse_hashes(&std::env::var("VICTORY_DUMP_PED_ALBEDO").unwrap_or_default())
    })
}

/// Comma-separated shader hashes or prefixes, lower case.
fn parse_hashes(value: &str) -> Vec<String> {
    value.split(',').map(|s| s.trim().to_ascii_lowercase()).filter(|s| !s.is_empty()).collect()
}

/// Whether the frame being built is captured and `VICTORY_DUMP_PED_ALBEDO`
/// names any shader.
pub(crate) fn ped_now() -> bool {
    !ped_list().is_empty() && listed(crate::queue::presented() + 1)
}

/// Whether `VICTORY_DUMP_PED_ALBEDO` names shader `hash`.
pub(crate) fn ped_shader(hash: &str) -> bool {
    ped_list().iter().any(|w| hash.starts_with(w.as_str()))
}

/// The draws a captured frame `VICTORY_DUMP_PED_ALBEDO` logs at most.
pub(crate) const PED_DRAWS: u32 = 24;

/// `VICTORY_DUMP_PED_ALBEDO_LAYERS=<n>` (1 to 8, default 1): the layers of
/// a material record whose textures are logged with their slots and dumped
/// (the words of all eight are logged). Layer 0 is the one a draw without
/// an id map reads.
pub(crate) fn ped_layers() -> usize {
    static LAYERS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *LAYERS.get_or_init(|| {
        std::env::var("VICTORY_DUMP_PED_ALBEDO_LAYERS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(1).clamp(1, 8)
    })
}

/// Draws with a `VICTORY_DUMP_PED_ALBEDO` shader in the frame being built
/// so far, and that frame.
static PED_COUNT: std::sync::Mutex<(u64, u32)> = std::sync::Mutex::new((0, 0));

/// A draw with a `VICTORY_DUMP_PED_ALBEDO` shader in the frame being built:
/// the frame and the draw's number among the frame's such draws (from 0),
/// if it is one of the first [`PED_DRAWS`]. The first one past them is
/// logged as such.
pub(crate) fn ped_draw() -> Option<(u64, u32)> {
    let frame = crate::queue::presented() + 1;
    let mut count = PED_COUNT.lock().unwrap_or_else(|e| e.into_inner());
    if count.0 != frame {
        *count = (frame, 0);
    }
    let n = count.1;
    count.1 = n.saturating_add(1);
    if n == PED_DRAWS {
        tracing::info!(frame, most = PED_DRAWS, "VICTORY_DUMP_PED_ALBEDO: frame {frame} has more draws with the shaders; draws {PED_DRAWS} on are not looked at");
    }
    (n < PED_DRAWS).then_some((frame, n))
}

/// Title texture `resource` is named by the material words of a draw
/// `VICTORY_DUMP_PED_ALBEDO` looks at (`why`: which draw and word): dumped,
/// every mip, at the end of the frame being built, once a frame; its step
/// (the `<i>` of its files, the `step` of its dump lines). `None` without a
/// host copy (not made here).
pub(crate) fn note_ped(resource: crate::object::This, why: &str) -> Option<usize> {
    if resource.is_null() || !ped_now() {
        return None;
    }
    note(resource, Role::Ped, why)
}

/// `VICTORY_DUMP_AFTER=<hash>[:<i>...],...` (16-digit shader hashes or
/// prefixes, each with the indices of the render targets to copy, all when
/// none are given: `909d7b7af414d9e0:0:5` copies targets 0 and 5): in a
/// captured frame, right after each draw with a stage these name, a copy
/// of those render targets as that draw left them ([`snapshot`]), dumped
/// as `frame-<n>-<i>-after-<resource>-...png` (`<n>` the frame the draw
/// was recorded in, `<i>` the snapshot's number in that frame) once the
/// list that holds the copy has run, two presents later at the earliest
/// ([`dump_after`]). What a target holds between two passes, where
/// `VICTORY_DUMP_TARGETS` shows only the frame's end. Needs
/// `VICTORY_CAPTURE` and captured frames, as the other dumps.
fn after_list() -> &'static [(String, Vec<usize>)] {
    static LIST: std::sync::OnceLock<Vec<(String, Vec<usize>)>> = std::sync::OnceLock::new();
    LIST.get_or_init(|| {
        if folder().is_none() {
            return Vec::new();
        }
        parse_after(&std::env::var("VICTORY_DUMP_AFTER").unwrap_or_default())
    })
}

/// [`after_list`]'s entries: a hash (lower case) and target indices, none
/// for all. An entry with an index that is not a number is left out.
fn parse_after(value: &str) -> Vec<(String, Vec<usize>)> {
    parse_hashes(value)
        .into_iter()
        .filter_map(|entry| {
            let mut words = entry.split(':');
            let hash = words.next()?.trim().to_owned();
            let targets: Option<Vec<usize>> = words.map(|w| w.trim().parse().ok()).collect();
            (!hash.is_empty()).then_some((hash, targets?))
        })
        .collect()
}

/// Whether the frame being built is captured and `VICTORY_DUMP_AFTER`
/// names any shader.
pub(crate) fn after_now() -> bool {
    !after_list().is_empty() && listed(crate::queue::presented() + 1)
}

/// Whether `VICTORY_DUMP_AFTER` names shader `hash`: the indices of the
/// render targets to copy (empty: all).
pub(crate) fn after_shader(hash: &str) -> Option<&'static [usize]> {
    after_list().iter().find(|w| hash.starts_with(w.0.as_str())).map(|w| w.1.as_slice())
}

/// `VICTORY_DUMP_AFTER_UAVS=<hash>[:<label>...],...` (16-digit shader
/// hashes or prefixes, each with the labels `s<slot>+<dword>` of the table
/// entries to copy, as the frame's listing names them, all when none are
/// given: `b3fab6a7f39d1a6a:s1+88:s1+120`): in a captured frame
/// (`VICTORY_CAPTURE_FRAMES`) or the frame a sighting dumps the targets of
/// (F10, `crate::sighting`), right after each draw with a stage these
/// name, a copy of each 2D texture that stage binds for unordered access
/// through its tables, as that draw left it ([`snapshot_uav`]). Dumped as
/// `VICTORY_DUMP_AFTER`'s snapshots are, under the same names, in the
/// same room a frame ([`AFTER_BYTES`]) and after the same wait.
///
/// For passes that write their targets in place and have no render target
/// (the title's tiled weathering rewrites the G-buffer's colour, material
/// and normal textures tile type by tile type; hair resolve; the decal
/// resolves): `VICTORY_DUMP_AFTER` has nothing to copy there, and the
/// frame's end shows only what the last of them left. Naming two
/// consecutive passes brackets the second. Needs `VICTORY_CAPTURE`.
/// Unset: nothing is looked at.
/// shortcut: draws only (the four kinds `VICTORY_DUMP_AFTER` takes), not
/// dispatches; a depth texture's unordered access is its colour twin's,
/// which is not copied (a line says so).
fn after_uavs_list() -> &'static [(String, Vec<String>)] {
    static LIST: std::sync::OnceLock<Vec<(String, Vec<String>)>> = std::sync::OnceLock::new();
    LIST.get_or_init(|| {
        if folder().is_none() {
            return Vec::new();
        }
        let list = parse_after_uavs(&std::env::var("VICTORY_DUMP_AFTER_UAVS").unwrap_or_default());
        if !list.is_empty() {
            tracing::info!(
                programs = list.len(),
                room_mib = AFTER_BYTES >> 20,
                "textures written in place are copied after the draws of the programs named (VICTORY_DUMP_AFTER_UAVS), in captured frames and the frames an F10 sighting dumps: {}",
                list.iter()
                    .map(|(hash, labels)| if labels.is_empty() { format!("{hash} (all)") } else { format!("{hash} ({})", labels.join(" ")) })
                    .collect::<Vec<_>>()
                    .join(", ")
            );
        }
        list
    })
}

/// [`after_uavs_list`]'s entries: a hash (lower case) and table labels,
/// none for all. An entry with a label that is not `s<slot>+<dword>` is
/// left out.
fn parse_after_uavs(value: &str) -> Vec<(String, Vec<String>)> {
    let label = |w: &str| -> Option<String> {
        let (slot, dword) = w.trim().strip_prefix('s')?.split_once('+')?;
        let (slot, dword) = (slot.parse::<u8>().ok()?, dword.parse::<u32>().ok()?);
        Some(format!("s{slot}+{dword}"))
    };
    parse_hashes(value)
        .into_iter()
        .filter_map(|entry| {
            let mut words = entry.split(':');
            let hash = words.next()?.trim().to_owned();
            let labels: Option<Vec<String>> = words.map(label).collect();
            (!hash.is_empty()).then_some((hash, labels?))
        })
        .collect()
}

/// Whether `VICTORY_DUMP_AFTER_UAVS` names any shader and the frame being
/// built is captured or is the one a sighting dumps the targets of.
pub(crate) fn after_uavs_now() -> bool {
    if after_uavs_list().is_empty() {
        return false;
    }
    let frame = crate::queue::presented() + 1;
    listed(frame) || crate::sighting::dumping(frame)
}

/// Whether `VICTORY_DUMP_AFTER_UAVS` names shader `hash`: the labels of
/// the table entries to copy (empty: all).
pub(crate) fn after_uavs_shader(hash: &str) -> Option<&'static [String]> {
    after_uavs_list().iter().find(|w| hash.starts_with(w.0.as_str())).map(|w| w.1.as_slice())
}

/// `VICTORY_DUMP_AFTER_UAVS`: snapshots taken and not taken since the
/// start, and what the last line ([`after_uavs_line`]) said of them.
static AFTER_UAVS: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];
const UAVS_TAKEN: usize = 0;
const UAVS_NOT_TAKEN: usize = 1;

/// The counters' line, at a present after which they moved (`None`
/// otherwise: a run that takes no snapshot says nothing).
fn after_uavs_line() -> Option<String> {
    use std::sync::atomic::Ordering::Relaxed;
    let now = [AFTER_UAVS[UAVS_TAKEN].load(Relaxed), AFTER_UAVS[UAVS_NOT_TAKEN].load(Relaxed)];
    let before = [AFTER_UAVS[2].swap(now[0], Relaxed), AFTER_UAVS[3].swap(now[1], Relaxed)];
    after_uavs_text(now, before)
}

/// [`after_uavs_line`]'s text for counters `now` (taken, not taken) that
/// were `before` at the last line.
fn after_uavs_text(now: [u64; 2], before: [u64; 2]) -> Option<String> {
    (now != before).then(|| {
        format!(
            "VICTORY_DUMP_AFTER_UAVS: textures written in place copied after their draw {} (since the start {}), not copied {} (since the start {}: no room left in the frame, no host copy, not a plain 2D texture, a depth texture's twin)",
            now[0].saturating_sub(before[0]),
            now[0],
            now[1].saturating_sub(before[1]),
            now[1]
        )
    })
}

/// The card memory a frame's snapshots take at most (each a whole render
/// target until it is dumped): 48 MiB, a frame's lighting and G-buffer
/// targets at 960x540 with room to spare.
const AFTER_BYTES: u64 = 48 << 20;

/// Presents after the frame of a snapshot whose list has not run by then
/// (recorded and reset without a submission, or held): it is let go of
/// without a dump, with a line that says so.
const AFTER_WAIT: u64 = 8;

/// A render target as a draw left it ([`snapshot`]).
struct Snapshot {
    /// The frame the draw was recorded in.
    frame: u64,
    /// Its number in that frame (the `<i>` of its file).
    step: u32,
    resource: usize,
    copy: ID3D12Resource,
    /// The card memory the copy takes.
    bytes: u64,
    /// The first submission of the list that holds the copy, set when it
    /// is submitted (0 before): the copy is written once
    /// [`crate::host::finished`] reaches it.
    submitted: std::sync::Arc<std::sync::atomic::AtomicU64>,
    why: String,
}

static SNAPSHOTS: std::sync::Mutex<Vec<Snapshot>> = std::sync::Mutex::new(Vec::new());

/// Records into `list`, right after a draw, a copy of render target
/// `resource` (`why`: the draw) for [`dump_after`]: its host copy goes from
/// the render-target state the draw left it in to the copy-source state
/// and back. The list keeps the copy alive until it is reset. The
/// snapshot's file name and step, if one was taken; a line in the log when
/// none could be.
pub(crate) fn snapshot(list: &crate::host::HostList, resource: crate::object::This, why: &str) -> Option<String> {
    snapshot_as(list, resource, why, false)
}

/// `VICTORY_DUMP_AFTER_UAVS`: as [`snapshot`], of a texture the draw wrote
/// in place through an unordered access view. Its host copy goes to the
/// copy-source state and back to unordered access through the list's own
/// states (`crate::list::ensure_state`, as [`card_texture_copy`] moves
/// one): the draw's preparation left it in unordered access there
/// (`crate::draw`, `readable_on`). Counted ([`AFTER_UAVS`]).
pub(crate) fn snapshot_uav(list: &crate::host::HostList, resource: crate::object::This, why: &str) -> Option<String> {
    use std::sync::atomic::Ordering::Relaxed;
    let line = snapshot_as(list, resource, why, true);
    AFTER_UAVS[if line.is_some() { UAVS_TAKEN } else { UAVS_NOT_TAKEN }].fetch_add(1, Relaxed);
    line
}

/// [`snapshot`] (`in_place` false) and [`snapshot_uav`] (true).
fn snapshot_as(list: &crate::host::HostList, resource: crate::object::This, why: &str, in_place: bool) -> Option<String> {
    const UNORDERED_ACCESS: u32 = 0x8;
    const COPY_SOURCE: u32 = 0x800;
    let switch = if in_place { "VICTORY_DUMP_AFTER_UAVS" } else { "VICTORY_DUMP_AFTER" };
    let frame = crate::queue::presented() + 1;
    let not_taken = |reason: &str| -> Option<String> {
        tracing::info!(frame, ?resource, "{switch}: no snapshot of {resource:?} for [{why}]: {reason}");
        None
    };
    let Some(host) = crate::host::host() else {
        return not_taken("no host device");
    };
    let Some(texture) = crate::resource::host_resource(resource) else {
        return not_taken("no host copy");
    };
    // SAFETY: a live resource.
    let d = unsafe { texture.GetDesc() };
    if d.SampleDesc.Count > 1 || d.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D {
        return not_taken("multisampled or not a 2D texture");
    }
    // Unordered access to a depth texture goes to its colour twin
    // (`HostList::twin_use`): the texture found here is not what the draw
    // wrote, and the list does not hold it in unordered access.
    if in_place && crate::host::legal_state(texture, UNORDERED_ACCESS) & UNORDERED_ACCESS == 0 {
        return not_taken("its host copy takes no unordered access (a depth texture: the draw wrote its colour twin)");
    }
    let mut desc = d;
    desc.Flags = D3D12_RESOURCE_FLAG_NONE;
    desc.Alignment = 0;
    // SAFETY: a plain description.
    let bytes = unsafe { host.device.GetResourceAllocationInfo(0, &[desc]) }.SizeInBytes;
    let mut snaps = SNAPSHOTS.lock().unwrap_or_else(|e| e.into_inner());
    let step = snaps.iter().filter(|s| s.frame == frame).count() as u32;
    let used: u64 = snaps.iter().filter(|s| s.frame == frame).map(|s| s.bytes).sum();
    if used.saturating_add(bytes) > AFTER_BYTES {
        static FULL: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        if FULL.swap(frame, std::sync::atomic::Ordering::Relaxed) != frame {
            tracing::info!(
                frame,
                most_mib = AFTER_BYTES >> 20,
                "{switch}: frame {frame} has more snapshots than fit; the rest are not taken"
            );
        }
        return None;
    }
    let heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_DEFAULT,
        ..Default::default()
    };
    let mut copy: Option<ID3D12Resource> = None;
    let target = D3D12_RESOURCE_STATES(crate::host::legal_state(texture, 0x4) as i32);
    // SAFETY: plain creation.
    let made = unsafe {
        host.device
            .CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COPY_DEST, None, &mut copy)
    };
    let copy = match (made, copy) {
        (Ok(()), Some(copy)) => copy,
        (Err(e), _) => return not_taken(&format!("the copy was not made ({e})")),
        (Ok(()), None) => return not_taken("the copy was not made"),
    };
    if in_place {
        // Through the states the list keeps of the texture: whatever the
        // draw's preparation left it in there, to the copy source, and
        // back to unordered access, which the next draw of the pass asks
        // for again (no barrier then).
        crate::list::ensure_state(list, resource, COPY_SOURCE);
        // SAFETY: an open list and a live texture in the copy-source
        // state; the list keeps the copy until it is reset.
        unsafe { list.list.CopyResource(&copy, texture) };
        crate::list::ensure_state(list, resource, UNORDERED_ACCESS);
    } else {
        // SAFETY: an open list with the texture in the state the draw just
        // set; the list keeps the copy until it is reset, after its last
        // submission ran.
        unsafe {
            let l = &list.list;
            l.ResourceBarrier(&[crate::host::transition(texture, target, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
            l.CopyResource(&copy, texture);
            l.ResourceBarrier(&[crate::host::transition(texture, D3D12_RESOURCE_STATE_COPY_SOURCE, target)]);
        }
    }
    list.keep(&copy);
    let submitted = std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0));
    {
        let submitted = submitted.clone();
        list.defer_host(move || {
            let _ = submitted.compare_exchange(
                0,
                crate::host::started(),
                std::sync::atomic::Ordering::AcqRel,
                std::sync::atomic::Ordering::Acquire,
            );
        });
    }
    snaps.push(Snapshot { frame, step, resource: resource as usize, copy, bytes, submitted, why: why.to_owned() });
    Some(format!(
        "SNAPSHOT of {resource:?} {}x{} f{}: frame-{frame}-{step:02}-after-{resource:?}",
        d.Width, d.Height, d.Format.0
    ))
}

/// What becomes of a snapshot at a present ([`after_due`]).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Due {
    /// Kept for a later present.
    Wait,
    /// Dumped now: its list has run.
    Dump,
    /// Let go of without a dump: its list had not run [`AFTER_WAIT`]
    /// presents after its frame.
    Drop,
}

/// What becomes at the present of `frame` of snapshots `(taken in frame,
/// first submission of their list)` (0: not submitted yet), when
/// submissions up to `finished` have run. Dumped two
/// presents after their frame at the earliest (the title may submit a list
/// it recorded in one frame after that frame's present), and only once
/// their list has run.
fn after_due(snaps: &[(u64, u64)], frame: u64, finished: u64) -> Vec<Due> {
    snaps
        .iter()
        .map(|&(f, submitted)| {
            if f.saturating_add(2) > frame {
                Due::Wait
            } else if submitted != 0 && submitted <= finished {
                Due::Dump
            } else if f.saturating_add(AFTER_WAIT) <= frame {
                Due::Drop
            } else {
                Due::Wait
            }
        })
        .collect()
}

/// At the present of frame `frame` (every present): saves the snapshots
/// [`after_due`] names and lets go of their copies.
pub(crate) fn dump_after(frame: u64) {
    if let Some(line) = after_uavs_line() {
        tracing::info!(frame, "{line}");
    }
    dump_buffers(frame);
    let (due, dropped): (Vec<Snapshot>, Vec<Snapshot>) = {
        let mut snaps = SNAPSHOTS.lock().unwrap_or_else(|e| e.into_inner());
        if snaps.is_empty() {
            return;
        }
        let states: Vec<(u64, u64)> = snaps
            .iter()
            .map(|s| (s.frame, s.submitted.load(std::sync::atomic::Ordering::Acquire)))
            .collect();
        let fates = after_due(&states, frame, crate::host::finished());
        let (mut due, mut dropped, mut kept) = (Vec::new(), Vec::new(), Vec::new());
        for (s, fate) in std::mem::take(&mut *snaps).into_iter().zip(fates) {
            match fate {
                Due::Wait => kept.push(s),
                Due::Dump => due.push(s),
                Due::Drop => dropped.push(s),
            }
        }
        *snaps = kept;
        (due, dropped)
    };
    for s in &dropped {
        tracing::info!(
            frame = s.frame,
            "VICTORY_DUMP_AFTER: snapshot frame-{}-{:02}-after-{:?} not dumped: its list had not run by present {frame} (submission {}) [{}]",
            s.frame,
            s.step,
            s.resource as crate::object::This,
            s.submitted.load(std::sync::atomic::Ordering::Acquire),
            s.why
        );
    }
    let Some(host) = crate::host::host() else { return };
    for s in &due {
        // SAFETY: a live resource.
        let d = unsafe { s.copy.GetDesc() };
        let at = At {
            frame: s.frame,
            i: s.step as usize,
            resource: s.resource as crate::object::This,
            role: Role::After,
            d,
            dropped: 0,
            named_mips: false,
            blocks: None,
            why: &s.why,
        };
        dump_one(host, &s.copy, D3D12_RESOURCE_STATE_COPY_DEST.0 as u32, &at, 0);
    }
}

/// `VICTORY_DUMP_AFTER_BUFFERS=<hash>,...` (16-digit shader hashes or
/// prefixes): in a captured frame, right after each draw or dispatch with
/// a stage these name, a copy of what the card holds in each buffer those
/// stages bind (the buffers and constants of their tables, their root
/// views; the first [`AFTER_BUFFER_BYTES`] of each, or the windows
/// `VICTORY_DUMP_AFTER_BUFFERS_RANGE` names, [`after_windows`]) as that op left it
/// ([`snapshot_buffers`]), written to `frame-<n>-after-buffers.txt` (`<n>`
/// the frame the op was recorded in) once the list that holds the copy
/// has run, two presents later at the earliest, as `VICTORY_DUMP_AFTER`'s
/// snapshots are. The `~raw` lines of `VICTORY_LIST_SLOTS` read title
/// memory when the list is recorded: what the card wrote reaches it only
/// after a submission's copy-back, frames later, and a pass recorded
/// before the one that writes a buffer shows the frame before's output.
/// These lines are the card's own bytes at the op, in the order the card
/// runs it: what a pass wrote (after a dispatch), and what a draw read
/// of a buffer it does not write. Needs `VICTORY_CAPTURE` and frames named
/// for capture or for operation listings (`VICTORY_LIST_FRAMES`).
///
/// Two more kinds of binding are taken: views a program picks from the
/// view heap by an index in a root constant (`rc<slot>.<word>`,
/// [`PICKED`]), and, for a dispatch of any program that writes argument
/// records of a named program's indirect draws (the title's GPU cull
/// passes, found by the unordered access views they bind, [`feeds_named`]),
/// all of its bindings (`(feeds <program>)` in the snapshot's head,
/// [`Snap::Feeder`]).
fn after_buffers_list() -> &'static [String] {
    static LIST: std::sync::OnceLock<Vec<String>> = std::sync::OnceLock::new();
    LIST.get_or_init(|| {
        if folder().is_none() {
            return Vec::new();
        }
        parse_hashes(&std::env::var("VICTORY_DUMP_AFTER_BUFFERS").unwrap_or_default())
    })
}

/// Whether the frame being built is captured or listed and
/// `VICTORY_DUMP_AFTER_BUFFERS` names any shader.
pub(crate) fn after_buffers_now() -> bool {
    if after_buffers_list().is_empty() {
        return false;
    }
    let frame = crate::queue::presented() + 1;
    listed(frame) || ops_requested(frame)
}

/// Whether `VICTORY_DUMP_AFTER_BUFFERS` names shader `hash`.
pub(crate) fn after_buffers_shader(hash: &str) -> bool {
    after_buffers_list().iter().any(|w| hash.starts_with(w.as_str()))
}

/// `VICTORY_DUMP_POOL=<address>+<bytes>`: one fixed buffer window from
/// each host copy a selected command list may write, at the list's close.
#[cfg(feature = "diagnostics")]
pub(crate) fn pool_window() -> Option<(u64, u64)> {
    static WINDOW: std::sync::OnceLock<Option<(u64, u64)>> = std::sync::OnceLock::new();
    let window = *WINDOW.get_or_init(|| {
        let value = std::env::var_os("VICTORY_DUMP_POOL")?;
        let window = value.to_str().and_then(parse_pool_window);
        if let Some((address, len)) = window {
            tracing::info!(address = format_args!("{address:#x}"), len, "VICTORY_DUMP_POOL: sampling writer lists at close");
        } else {
            tracing::warn!(?value, "VICTORY_DUMP_POOL expects an address and size in bytes, joined by + and aligned to four bytes");
        }
        window
    });
    let (address, len) = window?;
    let frame = crate::queue::presented() + 1;
    (listed(frame) || ops_requested(frame)).then_some((address, len))
}

#[cfg(any(feature = "diagnostics", test))]
fn parse_pool_window(value: &str) -> Option<(u64, u64)> {
    let (address, len) = value.split_once('+')?;
    let (address, len) = (parse_number(address)?, parse_number(len)?);
    address.checked_add(len)?;
    (address != 0 && address.is_multiple_of(4) && (4..=AFTER_WINDOW_MOST).contains(&len) && len.is_multiple_of(4))
        .then_some((address, len))
}

/// The bytes of each binding [`snapshot_buffers`] copies at most: 32
/// records of 128 bytes (the light mixer's), 256 palette entries of 16.
const AFTER_BUFFER_BYTES: u64 = 4096;

/// The readback memory a frame's buffer snapshots take at most.
const AFTER_BUFFERS_FRAME: u64 = 16 << 20;

/// The buffer snapshots a frame takes at most of the ops of one program
/// (the same named stages): a G-buffer program drawn hundreds of times
/// must not use up the frame's room before a pass recorded after it.
const AFTER_BUFFERS_EACH: usize = 24;

/// The bytes of one window of `VICTORY_DUMP_AFTER_BUFFERS_RANGE` at most:
/// a light-probe table of 1,835,008 bytes whole, with room to spare.
const AFTER_WINDOW_MOST: u64 = 4 << 20;

/// A window of `VICTORY_DUMP_AFTER_BUFFERS_RANGE`: the binding's label
/// (`s0+24`), the first byte from the view's start (on a word), and the
/// bytes wanted; or, with `via`, a first byte read from a word of another
/// binding ([`Via`]) when the op is recorded (`from` then unused).
#[derive(Clone, Debug, PartialEq, Eq)]
struct Window {
    label: String,
    from: u64,
    len: u64,
    via: Option<Via>,
    /// For a window [`resolve_windows`] found through its [`Via`]: the
    /// word it was read from, for its line.
    note: String,
}

/// A window's first byte taken from a word the op's records hold
/// (`<label>/<offset>[<<shift][&mask]`): the 32-bit word at `offset`
/// bytes into the view of binding `label`, read from title memory when
/// the op is recorded, shifted left and masked as 32-bit numbers, as a
/// shader does that finds its data in a big pool by a word of its own
/// per-draw record (the ped programs `MS_VS_PedTransformPreSkinD*` and
/// `MS_VS_LinearDepthPreSkin`: word 0x54 of their `s1+0` record gives,
/// shifted left 4 and masked with 0x0ffffff0, where the draw's skinned
/// vertices begin in the 50 MiB (`s0+672`) or 26 MiB (`s0+264`) pool the
/// skinning passes write).
#[derive(Clone, Debug, PartialEq, Eq)]
struct Via {
    label: String,
    offset: u64,
    shift: u32,
    mask: u32,
}

impl Via {
    /// The window's first byte for the word read (down to a word).
    fn start(&self, word: u32) -> u64 {
        u64::from(word.checked_shl(self.shift).unwrap_or(0) & self.mask) & !3
    }
}

/// [`Via`] from its text (`s1+0/0x54<<4&0x0ffffff0`); `None` if malformed.
fn parse_via(text: &str) -> Option<Via> {
    let (label, rest) = text.split_once('/')?;
    let label = label.trim().to_ascii_lowercase();
    if label.is_empty() {
        return None;
    }
    let (rest, mask) = match rest.split_once('&') {
        Some((rest, mask)) => (rest, u32::try_from(parse_number(mask)?).ok()?),
        None => (rest, u32::MAX),
    };
    let (offset, shift) = match rest.split_once("<<") {
        Some((offset, shift)) => (offset, u32::try_from(parse_number(shift)?).ok().filter(|&s| s < 32)?),
        None => (rest, 0),
    };
    Some(Via { label, offset: parse_number(offset)?, shift, mask })
}

/// `VICTORY_DUMP_AFTER_BUFFERS_RANGE=<label>:<from>:<bytes>,...` (numbers
/// decimal or `0x` hex): for each binding of a program
/// `VICTORY_DUMP_AFTER_BUFFERS` names whose label is `<label>`, the bytes
/// from `<from>` of its view (rounded down to a word), at most `<bytes>`
/// and [`AFTER_WINDOW_MOST`], in place of its first [`AFTER_BUFFER_BYTES`];
/// a label may have several windows, each its own line (`window +<from>`).
/// For a table larger than the first bytes show: the light mixer reads
/// cells of a 655,360-byte probe grid at the light's place, and the
/// probes' records they point to. `<from>` may instead be read from a
/// word of another binding ([`Via`]: `s0+672:s1+0/0x54<<4&0x0ffffff0:0x20000`);
/// its line then names the word.
fn after_windows() -> &'static [Window] {
    static WINDOWS: std::sync::OnceLock<Vec<Window>> = std::sync::OnceLock::new();
    WINDOWS.get_or_init(|| {
        let value = std::env::var("VICTORY_DUMP_AFTER_BUFFERS_RANGE").unwrap_or_default();
        let (windows, refused) = parse_windows(&value);
        if !refused.is_empty() {
            tracing::info!(
                "VICTORY_DUMP_AFTER_BUFFERS_RANGE: entries not of the form <label>:<from>:<bytes> are left out: {}",
                refused.join(",")
            );
        }
        windows
    })
}

/// A number of [`parse_windows`]: decimal or `0x` hex.
fn parse_number(text: &str) -> Option<u64> {
    let text = text.trim();
    match text.strip_prefix("0x").or_else(|| text.strip_prefix("0X")) {
        Some(hex) => u64::from_str_radix(hex, 16).ok(),
        None => text.parse().ok(),
    }
}

/// The windows of `VICTORY_DUMP_AFTER_BUFFERS_RANGE` ([`after_windows`]),
/// and the entries refused (not three fields, a bad number, no bytes).
fn parse_windows(value: &str) -> (Vec<Window>, Vec<String>) {
    let (mut windows, mut refused) = (Vec::new(), Vec::new());
    for entry in value.split(',').map(str::trim).filter(|e| !e.is_empty()) {
        let fields: Vec<&str> = entry.split(':').collect();
        let window = match fields.as_slice() {
            [label, from, len] if !label.trim().is_empty() && from.contains('/') => {
                parse_via(from).zip(parse_number(len)).filter(|&(_, len)| len >= 4).map(|(via, len)| Window {
                    label: label.trim().to_ascii_lowercase(),
                    from: 0,
                    len,
                    via: Some(via),
                    note: String::new(),
                })
            }
            [label, from, len] if !label.trim().is_empty() => {
                parse_number(from).zip(parse_number(len)).filter(|&(_, len)| len >= 4).map(|(from, len)| Window {
                    label: label.trim().to_ascii_lowercase(),
                    from: from & !3,
                    len,
                    via: None,
                    note: String::new(),
                })
            }
            _ => None,
        };
        match window {
            Some(w) => windows.push(w),
            None => refused.push(entry.to_owned()),
        }
    }
    (windows, refused)
}

/// The windows of one op ([`after_windows`]): each [`Via`] window's first
/// byte read through `word` (the 32-bit word at a binding's label and
/// byte offset, read from title memory; `None`: the op has no such
/// binding or the word is unreadable), with the word named in its note.
/// A window whose word is not read keeps its `via`, and [`plan_copies`]
/// names it as not copied.
fn resolve_windows(windows: &[Window], word: &mut dyn FnMut(&str, u64) -> Option<u32>) -> Vec<Window> {
    windows
        .iter()
        .map(|w| {
            let Some(via) = &w.via else { return w.clone() };
            match word(&via.label, via.offset) {
                Some(value) => Window {
                    label: w.label.clone(),
                    from: via.start(value),
                    len: w.len,
                    via: None,
                    note: format!(" from word {value:#010x} at {}+{:#x}", via.label, via.offset),
                },
                None => w.clone(),
            }
        })
        .collect()
}

/// `VICTORY_DUMP_AFTER_BUFFERS_SIZE=<bytes>,...`: buffer snapshots only of
/// the ops that bind a buffer view of exactly one of these sizes (a mesh
/// named by its meshlet buffer: the 44,848-byte `s1+24`/`s1+8`/`s1+16`
/// view, taken for the diner's menu tray in runs bp1-bp3, decodes to a
/// pair of shoes, 2026-11-28), so that big windows of a program drawn
/// dozens of times a frame fit the frame's room. Unset: every op of the
/// named programs. Dispatches feeding named draws ([`Snap::Feeder`]) are
/// not held to it.
fn after_sizes() -> &'static [u64] {
    static SIZES: std::sync::OnceLock<Vec<u64>> = std::sync::OnceLock::new();
    SIZES.get_or_init(|| parse_sizes(&std::env::var("VICTORY_DUMP_AFTER_BUFFERS_SIZE").unwrap_or_default()))
}

/// The sizes of [`after_sizes`]: numbers, decimal or hex; others left out.
fn parse_sizes(value: &str) -> Vec<u64> {
    value.split(',').filter_map(parse_number).filter(|&n| n > 0).collect()
}

/// Whether an op binding views of `lens` bytes is snapshotted under
/// [`after_sizes`] (`sizes`; empty: every op).
fn binds_a_size(sizes: &[u64], lens: impl IntoIterator<Item = u64>) -> bool {
    sizes.is_empty() || lens.into_iter().any(|len| sizes.contains(&len))
}

/// Whether `VICTORY_DUMP_AFTER_BUFFERS` names any shader (with a capture
/// folder), in any frame: indirect draws of the named programs then note
/// their argument records ([`note_fed`]) in frames not captured too.
pub(crate) fn after_buffers_named() -> bool {
    !after_buffers_list().is_empty()
}

/// The title addresses of the argument records of the indirect draws of
/// programs `VICTORY_DUMP_AFTER_BUFFERS` names, as seen in the frame being
/// built and the one before (joined ranges, `[start, end)`; [`Fed`]): a
/// dispatch of a captured frame that binds an unordered access view over
/// one of them writes the records such a draw executes (the title's GPU
/// cull passes), and is snapshotted with them ([`feeds_named`],
/// `snapshot_buffers` with [`Snap::Feeder`]). Learnt from the frame
/// before too: the cull passes of a frame run before its draws.
static FED: std::sync::Mutex<Fed> = std::sync::Mutex::new(Fed { frame: 0, now: Vec::new(), before: Vec::new() });

/// The joined ranges [`FED`] keeps at most, in each of its two frames.
const FED_MOST: usize = 256;

/// [`FED`]'s ranges by the frame they were noted in: the frame being built
/// (`now`) and the one before it (`before`). Older ones are let go, so
/// memory the title gives to something else later (or a big view a pass
/// binds over it then) is not taken for argument records: a false feeder
/// takes room the real ones need.
struct Fed {
    frame: u64,
    now: Vec<(u64, u64)>,
    before: Vec<(u64, u64)>,
}

impl Fed {
    /// Moves on to frame `frame`: what was noted in the frame right before
    /// it is kept as `before`, anything older let go.
    fn roll(&mut self, frame: u64) {
        if frame == self.frame {
            return;
        }
        if frame == self.frame + 1 {
            self.before = std::mem::take(&mut self.now);
        } else {
            self.before.clear();
            self.now.clear();
        }
        self.frame = frame;
    }

    /// Notes `[address, address + len)` in frame `frame` ([`add_range`]).
    fn note(&mut self, frame: u64, address: u64, len: u64) -> bool {
        self.roll(frame);
        add_range(&mut self.now, address, len, FED_MOST)
    }

    /// Whether `[address, address + len)` overlaps records noted in frame
    /// `frame` or the one before ([`overlaps`]).
    fn covers(&mut self, frame: u64, address: u64, len: u64) -> bool {
        self.roll(frame);
        overlaps(&self.now, address, len) || overlaps(&self.before, address, len)
    }

    fn len(&self) -> usize {
        self.now.len() + self.before.len()
    }
}

/// The readback memory a frame's snapshots of feeding dispatches take at
/// most (of [`AFTER_BUFFERS_FRAME`]): they run before the draws they feed,
/// and must leave room for them.
const AFTER_FEEDERS_FRAME: u64 = 4 << 20;

/// [`FED`]: the argument records `[address, address + len)` of an indirect
/// draw of a named program.
pub(crate) fn note_fed(address: u64, len: u64) {
    let frame = crate::queue::presented() + 1;
    let mut fed = FED.lock().unwrap_or_else(|e| e.into_inner());
    if !fed.note(frame, address, len) {
        static FULL: std::sync::Once = std::sync::Once::new();
        FULL.call_once(|| {
            tracing::info!(
                most = FED_MOST,
                "VICTORY_DUMP_AFTER_BUFFERS: {FED_MOST} ranges of argument records noted in a frame; records of later draws are not followed to the dispatches that write them"
            );
        });
    }
}

/// Whether `[address, address + len)` (a dispatch's unordered access view)
/// covers argument records of a named program's indirect draw noted in
/// this frame or the one before ([`FED`]).
pub(crate) fn feeds_named(address: u64, len: u64) -> bool {
    let frame = crate::queue::presented() + 1;
    FED.lock().unwrap_or_else(|e| e.into_inner()).covers(frame, address, len)
}

/// Adds `[address, address + len)` to `ranges` (sorted, each `[start,
/// end)`, those that overlap or touch joined); false, with nothing added,
/// when it would make more than `most` ranges or is empty.
fn add_range(ranges: &mut Vec<(u64, u64)>, address: u64, len: u64, most: usize) -> bool {
    let Some(end) = address.checked_add(len).filter(|_| len > 0) else {
        return false;
    };
    // The ranges that overlap or touch it, joined with it.
    let first = ranges.partition_point(|&(_, e)| e < address);
    let last = ranges.partition_point(|&(s, _)| s <= end);
    if first == last {
        if ranges.len() >= most {
            return false;
        }
        ranges.insert(first, (address, end));
        return true;
    }
    let joined = (ranges[first].0.min(address), ranges[last - 1].1.max(end));
    ranges.splice(first..last, [joined]);
    true
}

/// Whether `[address, address + len)` overlaps one of `ranges` ([`add_range`]).
fn overlaps(ranges: &[(u64, u64)], address: u64, len: u64) -> bool {
    let end = address.saturating_add(len.max(1));
    let i = ranges.partition_point(|&(_, e)| e <= address);
    ranges.get(i).is_some_and(|&(s, _)| s < end)
}

/// What a buffer snapshot is for ([`snapshot_buffers`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Snap {
    /// An op of a program `VICTORY_DUMP_AFTER_BUFFERS` names.
    Named,
    /// A dispatch that writes argument records of a named program's
    /// indirect draws ([`feeds_named`]): its bindings, whatever its
    /// program, within [`AFTER_FEEDERS_FRAME`] and not held to
    /// `VICTORY_DUMP_AFTER_BUFFERS_SIZE`.
    Feeder,
    /// `VICTORY_DUMP_AFTER_ORDER`: the op's place on the card only.
    Order,
    /// `VICTORY_DUMP_POOL`: the fixed window after a list that may write it.
    Pool,
}

/// Whether a snapshot of `bytes` fits a frame whose snapshots took
/// `used` bytes, `feeders` of them for [`Snap::Feeder`] ones; why not.
fn room_for(kind: Snap, used: u64, feeders: u64, bytes: u64) -> Result<(), &'static str> {
    if used.saturating_add(bytes) > AFTER_BUFFERS_FRAME {
        return Err("frame");
    }
    if kind == Snap::Feeder && feeders.saturating_add(bytes) > AFTER_FEEDERS_FRAME {
        return Err("feeders");
    }
    Ok(())
}

/// Bindings a shader picks from the view heap by an index in a root
/// constant (SM 6.6 dynamic resources) are labelled `rc<slot>.<word>`
/// (the root parameter and the word of its constants that held the
/// index); windows found through a word get `~submit` lines on such a
/// binding ([`submit_reads`]): the title's CPU writes what these hold
/// (instance records, matrices), and they are brought up to date once a
/// frame (`crate::draw`'s `heap_buffers`), not per list.
pub(crate) const PICKED: &str = "rc";

/// `VICTORY_DUMP_AFTER_BUFFERS_TITLE=1`: each copied binding of a buffer
/// snapshot also gets a `~title` line, title memory's bytes of the same
/// range when the op is recorded, with what the host copy holds of it
/// then in its brackets ([`crate::shadow::Shadow::state_text`]); and each
/// copied binding but a window found through a word (a pool shaders
/// write) a `~submit` line, title memory's bytes when the op's list is
/// submitted (its submission-time steps, before that submission's
/// refreshes are copied: what they copy, unless the title writes it
/// meanwhile). For data the CPU writes (per-draw records, matrices), a
/// `~submit` line that differs from the `~after` line is a card copy not
/// current at the draw, and a `~title` line that differs where `~submit`
/// does not is the title writing the record after recording the op. A
/// table's constant buffer is filled into scratch memory at submission
/// (its `~after` line says `constants filled at submission`): its `~after`
/// bytes are the host copy's, not what the op read. For data shaders write
/// (a skinning pool), title memory gets the card's bytes only after a
/// submission's copy-back, so it shows an older state.
fn after_title() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_DUMP_AFTER_BUFFERS_TITLE").is_ok_and(|v| v.trim() == "1"))
}

/// `VICTORY_DUMP_AFTER_ORDER=<hash>,...`: in a captured frame, for each op
/// with a stage these name, a line in `frame-<n>-after-buffers.txt` with
/// no bytes (`#<n> order [...]`): the op, its list and its place on the
/// card ([`snap_place`]). With the snapshots' own places it gives the order
/// on the card of a pass that writes a pool (the ped skinning) and the
/// draws that read it, which the listing (in recording order) does not.
fn after_order_list() -> &'static [String] {
    static LIST: std::sync::OnceLock<Vec<String>> = std::sync::OnceLock::new();
    LIST.get_or_init(|| {
        if folder().is_none() {
            return Vec::new();
        }
        parse_hashes(&std::env::var("VICTORY_DUMP_AFTER_ORDER").unwrap_or_default())
    })
}

/// Whether the frame being built is captured and
/// `VICTORY_DUMP_AFTER_ORDER` names any shader.
pub(crate) fn after_order_now() -> bool {
    !after_order_list().is_empty() && listed(crate::queue::presented() + 1)
}

/// Whether `VICTORY_DUMP_AFTER_ORDER` names shader `hash`.
pub(crate) fn after_order_shader(hash: &str) -> bool {
    after_order_list().iter().any(|w| hash.starts_with(w.as_str()))
}

/// The bytes of a window copied ([`Window`]): from `from` of a view of
/// `view` bytes (0: a root view, to its copy's end) whose copy has `left`
/// bytes from the view's start, at most `want` and [`AFTER_WINDOW_MOST`],
/// whole words; none when the window starts past the view's end.
fn window_len(view: u64, left: u64, from: u64, want: u64) -> Result<u64, &'static str> {
    let have = view_bytes(view, left);
    if from >= have {
        return Err("window past the view's end");
    }
    Ok(want.min(have - from).min(AFTER_WINDOW_MOST) & !3)
}

/// A binding [`snapshot_buffers`] copies: its label in the listing
/// (`s1+16`, `rootuav3`, as `VICTORY_LIST_SLOTS` names them), the title
/// address, and the bytes the view has (0 for a root view, which reads to
/// its buffer's end).
pub(crate) struct Binding {
    pub(crate) label: String,
    pub(crate) address: u64,
    pub(crate) len: u64,
    /// The host copy the op's view is on, as its binding found it.
    pub(crate) copy: Option<std::sync::Arc<crate::shadow::Shadow>>,
    /// A table's constant buffer: the op reads bytes filled into scratch
    /// memory at submission, not `copy` (its line says so).
    pub(crate) filled: bool,
    /// With no `copy`: a buffer of ours the op reads, left in
    /// `INDIRECT_ARGUMENT`, and where `address`'s bytes are in it (an
    /// indirect op's records as the clamp wrote them, `crate::indirect`).
    pub(crate) scratch: Option<(ID3D12Resource, u64)>,
    /// Bytes the card writes (a cull pass's records) or ours: title
    /// memory does not hold them, so they get no `~title` or `~submit`
    /// line ([`after_title`]).
    pub(crate) card_only: bool,
    /// A view picked from the heap by a root constant ([`PICKED`]): its
    /// heap index, named on its lines.
    pub(crate) picked: Option<u32>,
}

/// One binding's place in a buffer snapshot: label, title address, bytes,
/// where they lie in the readback buffer (an error: not copied, and why),
/// and the host copy they were copied from.
struct Copied {
    label: String,
    address: u64,
    len: u64,
    /// A window's first byte from the view's start
    /// (`VICTORY_DUMP_AFTER_BUFFERS_RANGE`): its line names it, and
    /// `address` is the view's plus it.
    window: Option<u64>,
    at: Result<u64, &'static str>,
    host: String,
    /// A window found through a word ([`resolve_windows`]): that word.
    note: String,
    /// `VICTORY_DUMP_AFTER_BUFFERS_TITLE` ([`after_title`]): title
    /// memory's bytes of the range when the op was recorded (`None`:
    /// unreadable), and what the host copy held of it then.
    title: Option<Option<Vec<u8>>>,
    state: String,
}

/// Where a buffer snapshot's op ran ([`snap_place`]), set when its list's
/// submission-time steps run: its place among every snapshot and order
/// line of all submissions ([`RUN_ORDER`]), the frames presented then,
/// and title memory's bytes then of the entries `~submit` lines are for
/// (their index in `copied`; `None`: unreadable).
struct Placed {
    run: u64,
    presented: u64,
    title: Vec<(usize, Option<Vec<u8>>)>,
}

/// The snapshots and order lines whose lists' submission-time steps have
/// run, in the order they ran: submissions one at a time (under the
/// submission lock), each's lists in the order they go to the card, each
/// list's steps in recording order. Two ops of one list, or of two lists
/// of one submission, are told apart by it, as submission numbers cannot.
static RUN_ORDER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// What the card held in an op's buffers right after it ([`snapshot_buffers`]).
struct BufferSnap {
    frame: u64,
    step: u32,
    /// The named stages of its op ([`AFTER_BUFFERS_EACH`]).
    stages: String,
    readback: Option<ID3D12Resource>,
    bytes: u64,
    copied: Vec<Copied>,
    submitted: std::sync::Arc<std::sync::atomic::AtomicU64>,
    why: String,
    /// The number of the listing's line last written for its list when it
    /// was taken (the op's own, unless a target snapshot came between).
    op: Option<u64>,
    /// An order line (`VICTORY_DUMP_AFTER_ORDER`): no bindings asked for.
    order: bool,
    /// A dispatch feeding named draws ([`Snap::Feeder`]).
    feeder: bool,
    placed: std::sync::Arc<std::sync::OnceLock<Placed>>,
}

static BUFFER_SNAPS: std::sync::Mutex<Vec<BufferSnap>> = std::sync::Mutex::new(Vec::new());

/// Where each of `lens` bytes lies in one readback buffer (each at a
/// multiple of 256 bytes), and the buffer's size (256 at least).
fn buffer_layout(lens: &[u64]) -> (Vec<u64>, u64) {
    let mut at = 0u64;
    let offsets = lens
        .iter()
        .map(|&len| {
            let here = at;
            at += len.next_multiple_of(256);
            here
        })
        .collect();
    (offsets, at.max(256))
}

/// The bytes of a binding copied: the view's (a root view's: to its
/// copy's end), at most [`AFTER_BUFFER_BYTES`], whole words.
fn copied_len(view: u64, left: u64) -> u64 {
    view_bytes(view, left).min(AFTER_BUFFER_BYTES) & !3
}

/// The bytes a view of `view` bytes has (0: a root view, to its copy's
/// end) on a copy with `left` bytes from its start.
fn view_bytes(view: u64, left: u64) -> u64 {
    if view == 0 { left } else { view.min(left) }
}

/// A binding as [`plan_copies`] sees it: its label, title address and
/// view bytes ([`Binding`]), and, when it is on a host copy, the bytes that
/// copy has from the address and the copy's name for its lines.
struct Want<'a> {
    label: &'a str,
    address: u64,
    len: u64,
    held: Option<(u64, String)>,
}

/// What [`snapshot_buffers`] copies of `wants`: one entry for each binding,
/// or for each of its windows when `windows` names its label ([`Window`]),
/// each with its place in one readback buffer or why it is not copied;
/// the copies to make (the binding's index, title address, bytes, place);
/// and the readback buffer's bytes (0: nothing to copy).
fn plan_copies(wants: &[Want], windows: &[Window]) -> (Vec<Copied>, Vec<(usize, u64, u64, u64)>, u64) {
    let mut copied: Vec<Copied> = Vec::with_capacity(wants.len());
    // (binding, title address, bytes, its entry in `copied`)
    let mut sources: Vec<(usize, u64, u64, usize)> = Vec::new();
    for (i, b) in wants.iter().enumerate() {
        let Some((left, held)) = &b.held else {
            copied.push(Copied {
                label: b.label.to_owned(),
                address: b.address,
                len: b.len,
                window: None,
                at: Err("no host copy"),
                host: String::new(),
                note: String::new(),
                title: None,
                state: String::new(),
            });
            continue;
        };
        let mine: Vec<&Window> = windows.iter().filter(|w| w.label == b.label).collect();
        if mine.is_empty() {
            let len = copied_len(b.len, *left);
            if len == 0 {
                copied.push(Copied {
                    label: b.label.to_owned(),
                    address: b.address,
                    len: b.len,
                    window: None,
                    at: Err("no bytes"),
                    host: held.clone(),
                    note: String::new(),
                    title: None,
                    state: String::new(),
                });
                continue;
            }
            sources.push((i, b.address, len, copied.len()));
            copied.push(Copied {
                label: b.label.to_owned(),
                address: b.address,
                len,
                window: None,
                at: Ok(0),
                host: held.clone(),
                note: String::new(),
                title: None,
                state: String::new(),
            });
            continue;
        }
        for w in mine {
            let address = b.address + w.from;
            let (len, at) = match window_len(b.len, *left, w.from, w.len) {
                // A window whose first byte was to be read from a word
                // that was not ([`resolve_windows`]).
                _ if w.via.is_some() => (w.len, Err("window start not read")),
                Ok(0) => (w.len, Err("no bytes")),
                Ok(len) => {
                    sources.push((i, address, len, copied.len()));
                    (len, Ok(0))
                }
                Err(why) => (w.len, Err(why)),
            };
            copied.push(Copied {
                label: b.label.to_owned(),
                address,
                len,
                window: Some(w.from),
                at,
                host: held.clone(),
                note: w.note.clone(),
                title: None,
                state: String::new(),
            });
        }
    }
    let (offsets, bytes) = buffer_layout(&sources.iter().map(|s| s.2).collect::<Vec<_>>());
    let bytes = if sources.is_empty() { 0 } else { bytes };
    for (s, &at) in sources.iter().zip(&offsets) {
        copied[s.3].at = Ok(at);
    }
    let planned = sources.iter().zip(&offsets).map(|(s, &at)| (s.0, s.1, s.2, at)).collect();
    (copied, planned, bytes)
}

/// Records into `list`, right after an op (`why`; `stages`: its named
/// stages), a copy of the card's bytes of each of `bindings` for
/// [`dump_buffers`]. Each copy goes from
/// the host copy the binding is on; between a wait for what earlier
/// commands wrote and the next command, which may write it again. The
/// listing's line for the snapshot (its step), if one was taken. With
/// `order` (`VICTORY_DUMP_AFTER_ORDER`) nothing is copied and no line is
/// given: only the op's place on the card is written ([`Placed`]).
///
/// shortcut: a host copy shaders may write is named in the
/// unordered-access state on both sides of the copy (to the copy source
/// and back): the state it is in is not tracked for buffers (a draw or
/// dispatch puts it there by promotion). On vkd3d-proton a buffer's
/// transition is a memory barrier between the two states' stages, which
/// orders the op's shader writes before the copy and the copy before the
/// next op's writes; a driver that tracks buffer states would want the
/// state it is in. A copy shaders cannot write (upload memory) is copied
/// as it is.
pub(crate) fn snapshot_buffers(
    list: &crate::host::HostList,
    bindings: &[Binding],
    stages: &str,
    why: &str,
    kind: Snap,
) -> Option<String> {
    let frame = crate::queue::presented() + 1;
    let host = crate::host::host()?;
    let order = kind == Snap::Order;
    // An order line takes no room and is not counted against the
    // program's snapshots.
    let bindings = if order { &[][..] } else { bindings };
    if kind == Snap::Named && !binds_a_size(after_sizes(), bindings.iter().map(|b| b.len)) {
        return None;
    }
    if !order {
        let snaps = BUFFER_SNAPS.lock().unwrap_or_else(|e| e.into_inner());
        if snaps.iter().filter(|s| s.frame == frame && s.stages == stages).count() >= AFTER_BUFFERS_EACH {
            static FULL: std::sync::Mutex<(u64, Vec<String>)> = std::sync::Mutex::new((0, Vec::new()));
            let mut full = FULL.lock().unwrap_or_else(|e| e.into_inner());
            if full.0 != frame {
                *full = (frame, Vec::new());
            }
            if !full.1.iter().any(|s| s == stages) {
                full.1.push(stages.to_owned());
                tracing::info!(
                    frame,
                    most = AFTER_BUFFERS_EACH,
                    "VICTORY_DUMP_AFTER_BUFFERS: frame {frame} took its most buffer snapshots of [{stages}]; the rest are not taken"
                );
            }
            return None;
        }
    }
    let scratch_held = |b: &Binding| {
        let (buffer, at) = b.scratch.as_ref()?;
        // SAFETY: a live buffer.
        let size = unsafe { buffer.GetDesc() }.Width;
        Some((size.saturating_sub(*at), format!("clamp scratch +{at:#x}")))
    };
    let wants: Vec<Want> = bindings
        .iter()
        .map(|b| Want {
            label: &b.label,
            address: b.address,
            len: b.len,
            held: b.copy.as_ref().map_or_else(|| scratch_held(b), |copy| {
                let host = format!(
                    "copy {} gpu {:#x}{}{}{}{}",
                    copy.id(),
                    copy.gpu(b.address),
                    if copy.carded() { " card" } else { "" },
                    if copy.window() { " window" } else { "" },
                    if copy.is_copy() { "" } else { " in place" },
                    if b.filled { " constants filled at submission" } else { "" }
                );
                let host = match b.picked {
                    Some(index) => format!("{host} heap {index}"),
                    None => host,
                };
                Some((copy.left(b.address), host))
            }),
        })
        .collect();
    let card_only = |label: &str| bindings.iter().any(|b| b.label == label && b.card_only);
    // A window found through a word: the word as title memory holds it now.
    let windows = if kind == Snap::Pool {
        bindings.iter().map(|b| Window { label: b.label.clone(), from: 0, len: b.len, via: None, note: String::new() }).collect()
    } else {
        resolve_windows(after_windows(), &mut |label, offset| {
            let b = bindings.iter().find(|b| b.label == label)?;
            let mut word = [0u8; 4];
            crate::host::read_into((b.address + offset) as *const u8, &mut word).then(|| u32::from_le_bytes(word))
        })
    };
    let (mut copied, planned, bytes) = plan_copies(&wants, &windows);
    if after_title() {
        for c in copied.iter_mut().filter(|c| c.at.is_ok() && !card_only(&c.label)) {
            let mut title = vec![0u8; c.len as usize];
            c.title = Some(crate::host::read_into(c.address as *const u8, &mut title).then_some(title));
            if let Some(copy) = bindings.iter().find(|b| b.label == c.label).and_then(|b| b.copy.as_ref()) {
                c.state = copy.state_text(c.address, c.len);
            }
        }
    }
    #[cfg(feature = "diagnostics")]
    let op = last_op(std::ptr::from_ref(list) as usize).filter(|o| o.0 == frame).map(|o| o.1);
    #[cfg(not(feature = "diagnostics"))]
    let op = None;
    // (buffer, offset in it, bytes, place in the readback buffer, the
    // state it is in when shaders may write it or it is ours)
    let sources: Vec<(ID3D12Resource, u64, u64, u64, Option<D3D12_RESOURCE_STATES>)> = planned
        .iter()
        .filter_map(|&(i, address, len, at)| {
            let b = &bindings[i];
            if let Some(copy) = &b.copy {
                // SAFETY: a live buffer.
                let writable =
                    unsafe { copy.buffer.GetDesc() }.Flags.0 & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 != 0;
                let state = writable.then_some(D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                return Some((copy.buffer.clone(), copy.offset(address), len, at, state));
            }
            let (buffer, base) = b.scratch.as_ref()?;
            let state = Some(D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT);
            Some((buffer.clone(), base + (address - b.address), len, at, state))
        })
        .collect();
    let mut snaps = BUFFER_SNAPS.lock().unwrap_or_else(|e| e.into_inner());
    let step = snaps.iter().filter(|s| s.frame == frame).count() as u32;
    let used: u64 = snaps.iter().filter(|s| s.frame == frame).map(|s| s.bytes).sum();
    let feeders: u64 = snaps.iter().filter(|s| s.frame == frame && s.feeder).map(|s| s.bytes).sum();
    match room_for(kind, used, feeders, bytes) {
        Ok(()) => {}
        Err("feeders") => {
            static FULL: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            if FULL.swap(frame, std::sync::atomic::Ordering::Relaxed) != frame {
                tracing::info!(
                    frame,
                    most_mib = AFTER_FEEDERS_FRAME >> 20,
                    "VICTORY_DUMP_AFTER_BUFFERS: frame {frame} has more snapshots of dispatches feeding named draws than fit; the rest are not taken"
                );
            }
            return None;
        }
        Err(_) => {
            static FULL: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            if FULL.swap(frame, std::sync::atomic::Ordering::Relaxed) != frame {
                tracing::info!(
                    frame,
                    most_mib = AFTER_BUFFERS_FRAME >> 20,
                    "VICTORY_DUMP_AFTER_BUFFERS: frame {frame} has more buffer snapshots than fit; the rest are not taken"
                );
            }
            return None;
        }
    }
    let mut readback: Option<ID3D12Resource> = None;
    if !sources.is_empty() {
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_READBACK,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: bytes,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        // SAFETY: plain creation.
        let made = unsafe {
            host.device.CreateCommittedResource(
                &heap,
                D3D12_HEAP_FLAG_NONE,
                &desc,
                D3D12_RESOURCE_STATE_COPY_DEST,
                None,
                &mut readback,
            )
        };
        let Some(to) = readback.as_ref().filter(|_| made.is_ok()) else {
            tracing::info!(frame, "VICTORY_DUMP_AFTER_BUFFERS: no readback buffer for [{why}]");
            return None;
        };
        for (buffer, from, len, at, state) in &sources {
            // SAFETY: an open list; live buffers; the range lies in the
            // host copy (`Shadow::left`) or scratch buffer and in the
            // readback buffer.
            unsafe {
                let l = &list.list;
                if let Some(state) = *state {
                    l.ResourceBarrier(&[crate::host::transition(buffer, state, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
                }
                l.CopyBufferRegion(to, *at, buffer, *from, *len);
                if let Some(state) = *state {
                    l.ResourceBarrier(&[crate::host::transition(buffer, D3D12_RESOURCE_STATE_COPY_SOURCE, state)]);
                }
            }
            list.keep(buffer);
        }
        list.keep(to);
    }
    let submitted = std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0));
    let placed = std::sync::Arc::new(std::sync::OnceLock::new());
    {
        let submitted = submitted.clone();
        let placed = placed.clone();
        // `~submit` lines: every copied binding but the windows found
        // through a word (pools shaders write; title memory there is older).
        // Nor bytes the card writes ([`Binding::card_only`]).
        let reads: Vec<(usize, u64, u64)> = if after_title() {
            submit_reads(&copied).into_iter().filter(|&(i, ..)| !card_only(&copied[i].label)).collect()
        } else {
            Vec::new()
        };
        list.defer_host(move || {
            let _ = submitted.compare_exchange(
                0,
                crate::host::started(),
                std::sync::atomic::Ordering::AcqRel,
                std::sync::atomic::Ordering::Acquire,
            );
            placed.get_or_init(|| Placed {
                run: RUN_ORDER.fetch_add(1, std::sync::atomic::Ordering::AcqRel) + 1,
                presented: crate::queue::presented(),
                title: reads
                    .iter()
                    .map(|&(i, address, len)| {
                        let mut title = vec![0u8; len as usize];
                        (i, crate::host::read_into(address as *const u8, &mut title).then_some(title))
                    })
                    .collect(),
            });
        });
    }
    if kind == Snap::Feeder && !snaps.iter().any(|s| s.frame == frame && s.feeder) {
        tracing::info!(
            frame,
            "VICTORY_DUMP_AFTER_BUFFERS: frame {frame}: first dispatch feeding named draws' argument records snapshotted ({} record ranges noted) [{why}]",
            FED.lock().unwrap_or_else(|e| e.into_inner()).len()
        );
    }
    let line = format!(
        "BUFFERS AFTER #{step}: {} of {} views and windows copied ({} bindings), in frame-{frame}-after-buffers.txt",
        sources.len(),
        copied.len(),
        bindings.len()
    );
    snaps.push(BufferSnap {
        frame,
        step,
        stages: stages.to_owned(),
        readback,
        bytes,
        copied,
        submitted,
        why: why.to_owned(),
        op,
        order,
        feeder: kind == Snap::Feeder,
        placed,
    });
    (!order).then_some(line)
}

/// The entries of `copied` that get a `~submit` line ([`after_title`]):
/// (index, title address, bytes) of each copied one but the windows found
/// through a word (pools shaders write), unless on a view picked from the
/// heap ([`PICKED`]: records the CPU writes, found through a word of the
/// pass's own constants).
fn submit_reads(copied: &[Copied]) -> Vec<(usize, u64, u64)> {
    copied
        .iter()
        .enumerate()
        .filter(|(_, c)| c.at.is_ok() && (c.note.is_empty() || c.label.starts_with(PICKED)))
        .map(|(i, c)| (i, c.address, c.len))
        .collect()
}

/// A copy of buffer bytes made on the card ([`card_copy`]), read once the
/// list that makes it has run: the light tally's reads of what a pass had
/// (`crate::host_rt_lookup`), in any frame, captured or not.
pub(crate) struct CardCopy {
    readback: ID3D12Resource,
    len: u64,
    /// The number of the submission that ran the copy (0: none yet).
    submitted: std::sync::Arc<std::sync::atomic::AtomicU64>,
    /// Whether the view's slot shows the host copy copied from (`None`:
    /// not told); the caller's to set.
    pub(crate) on_slot_copy: Option<bool>,
}

impl std::fmt::Debug for CardCopy {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CardCopy").field("len", &self.len).finish_non_exhaustive()
    }
}

impl crate::host_rt_lookup::Card for CardCopy {
    fn bytes(&self) -> crate::host_rt_lookup::CardBytes {
        use crate::host_rt_lookup::CardBytes;
        let submitted = self.submitted.load(std::sync::atomic::Ordering::Acquire);
        if submitted == 0 || submitted > crate::host::finished() {
            return CardBytes::Waiting;
        }
        let mut data: *mut std::ffi::c_void = std::ptr::null_mut();
        // SAFETY: the copy finished (its submission ran); the mapping spans
        // the buffer's `len` bytes.
        unsafe {
            if self.readback.Map(0, None, Some(&mut data)).is_err() || data.is_null() {
                return CardBytes::Lost;
            }
            let bytes = std::slice::from_raw_parts(data.cast::<u8>(), self.len as usize).to_vec();
            self.readback.Unmap(0, None);
            CardBytes::Back(bytes)
        }
    }

    fn on_slot_copy(&self) -> Option<bool> {
        self.on_slot_copy
    }

    fn landed(&self) -> bool {
        let submitted = self.submitted.load(std::sync::atomic::Ordering::Acquire);
        submitted != 0 && submitted <= crate::host::finished()
    }
}

/// Records into `list`, where it stands (right after an op), a copy of the
/// `len` bytes of title address `address` on host copy `copy` (the copy
/// the op's view is on) into a readback buffer of its own: the card's
/// bytes there as the list runs to this point, as
/// [`snapshot_buffers`] copies them (the same barriers; its shortcut on
/// buffer states holds here too). None when the range is not on the copy
/// or no readback buffer was made.
pub(crate) fn card_copy(
    list: &crate::host::HostList,
    copy: &std::sync::Arc<crate::shadow::Shadow>,
    address: u64,
    len: u64,
) -> Option<CardCopy> {
    let host = crate::host::host()?;
    if len == 0 || copy.offset_in(address).is_none() || copy.left(address) < len {
        return None;
    }
    let heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_READBACK,
        ..Default::default()
    };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: len.next_multiple_of(256),
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        ..Default::default()
    };
    let mut readback: Option<ID3D12Resource> = None;
    // SAFETY: plain creation.
    let made = unsafe {
        host.device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COPY_DEST, None, &mut readback)
    };
    let readback = readback.filter(|_| made.is_ok())?;
    // SAFETY: a live buffer.
    let writable = unsafe { copy.buffer.GetDesc() }.Flags.0 & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 != 0;
    // SAFETY: an open list; live buffers; the range lies in the host copy
    // (checked above) and in the readback buffer.
    unsafe {
        let l = &list.list;
        if writable {
            l.ResourceBarrier(&[crate::host::transition(
                &copy.buffer,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            )]);
        }
        l.CopyBufferRegion(&readback, 0, &copy.buffer, copy.offset(address), len);
        if writable {
            l.ResourceBarrier(&[crate::host::transition(
                &copy.buffer,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            )]);
        }
    }
    list.keep(&copy.buffer);
    list.keep(&readback);
    let submitted = std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0));
    {
        let submitted = submitted.clone();
        list.defer_host(move || {
            let _ = submitted.compare_exchange(
                0,
                crate::host::started(),
                std::sync::atomic::Ordering::AcqRel,
                std::sync::atomic::Ordering::Acquire,
            );
        });
    }
    Some(CardCopy { readback, len, submitted, on_slot_copy: None })
}

/// Records into `list`, where it stands, a copy of title texture
/// `resource`'s host copy (its first subresource) into a readback buffer,
/// as [`card_copy`] copies buffer bytes: the texels by row, and the shape
/// (texels across, rows, bytes a row, format). The texture is moved to the
/// copy-source state and back through the list's states
/// (`crate::list::ensure_state`), to `back` after. None for a texture with
/// no host copy, not 2D, multisampled, or no readback buffer made.
pub(crate) fn card_texture_copy(
    list: &crate::host::HostList,
    resource: crate::object::This,
    back: u32,
) -> Option<(CardCopy, (u32, u32, u32, i32))> {
    const COPY_SOURCE: u32 = 0x800;
    let host = crate::host::host()?;
    let texture = crate::resource::host_resource(resource)?;
    // SAFETY: a live resource.
    let d = unsafe { texture.GetDesc() };
    if d.SampleDesc.Count > 1 || d.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D {
        return None;
    }
    crate::list::ensure_state(list, resource, COPY_SOURCE);
    let made = read_back_of(&host.device, &list.list, texture, 0);
    crate::list::ensure_state(list, resource, back);
    let (readback, footprint) = made?;
    list.keep(texture);
    list.keep(&readback);
    let f = footprint.Footprint;
    let len = u64::from(f.RowPitch) * u64::from(f.Height);
    let submitted = std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0));
    {
        let submitted = submitted.clone();
        list.defer_host(move || {
            let _ = submitted.compare_exchange(
                0,
                crate::host::started(),
                std::sync::atomic::Ordering::AcqRel,
                std::sync::atomic::Ordering::Acquire,
            );
        });
    }
    Some((CardCopy { readback, len, submitted, on_slot_copy: None }, (f.Width, f.Height, f.RowPitch, f.Format.0)))
}

/// One binding of a buffer snapshot as its line in
/// `frame-<n>-after-buffers.txt`: as a `~raw` line of the listing, of the
/// card's bytes (`bytes`: `None` when none were copied, with why).
fn buffer_line(c: &Copied, bytes: Option<&[u8]>) -> String {
    use std::fmt::Write;
    let mut text = format!("    ~after {} at {:#x} bytes {}", c.label, c.address, c.len);
    if let Some(from) = c.window {
        let _ = write!(text, " window +{from:#x}{}", c.note);
    }
    match (bytes, c.at) {
        (Some(bytes), Ok(_)) => {
            let _ = write!(text, " [{}]:", c.host);
            for w in bytes.chunks_exact(4) {
                let _ = write!(text, " {:08x}", u32::from_le_bytes([w[0], w[1], w[2], w[3]]));
            }
        }
        (None, Ok(_)) => text.push_str(": unreadable"),
        (_, Err(why)) => {
            let _ = write!(text, ": {why}");
        }
    }
    text
}

/// The end of a buffer snapshot's head line: the listing's op number, the
/// submission that ran it, and, once its list's submission-time steps ran
/// ([`Placed`]), its place in the order they ran (`run`: the order on the
/// card of ops of one list and of lists of one submission too) and the
/// frames presented then (`presented`: two frames' work recorded in one
/// captured frame's file is told apart by it).
fn snap_place(op: Option<u64>, submitted: u64, placed: Option<&Placed>) -> String {
    let op = op.map_or_else(String::new, |op| format!(" op {op}"));
    let placed = placed.map_or_else(String::new, |p| format!(" run {} presented {}", p.run, p.presented));
    format!("{op} submission {submitted}{placed}")
}

/// A binding's `~title` line (`VICTORY_DUMP_AFTER_BUFFERS_TITLE`; `kind`
/// `title`) or `~submit` line (`submit`): title memory's bytes of its
/// range when the op was recorded, or when its list was submitted
/// (`title`; `None`: unreadable), how many of its words differ from the
/// card's (`card`), and in brackets what the host copy held of it at
/// recording (`state`; a `~submit` line has none); the words only where
/// some differ.
fn title_line(kind: &str, c: &Copied, title: Option<&[u8]>, card: Option<&[u8]>, state: Option<&str>) -> String {
    use std::fmt::Write;
    let mut text = format!("    ~{kind} {} at {:#x} bytes {}", c.label, c.address, c.len);
    let state = state.map_or_else(String::new, |s| format!(" [{s}]"));
    let Some(title) = title else {
        let _ = write!(text, ": unreadable{state}");
        return text;
    };
    let words = |b: &[u8]| b.chunks_exact(4).map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]])).collect::<Vec<_>>();
    let mine = words(title);
    match card {
        Some(card) => {
            let differ = mine.iter().zip(words(card)).filter(|(a, b)| **a != *b).count();
            let _ = write!(text, " differ {differ} of {} words{state}", mine.len());
            if differ == 0 {
                return text;
            }
        }
        None => {
            text.push_str(&state);
        }
    }
    text.push(':');
    for w in mine {
        let _ = write!(text, " {w:08x}");
    }
    text
}

/// At the present of frame `frame`: writes the buffer snapshots whose
/// lists have run ([`after_due`]) and lets go of their readback buffers.
fn dump_buffers(frame: u64) {
    use std::io::Write;
    let (due, dropped): (Vec<BufferSnap>, Vec<BufferSnap>) = {
        let mut snaps = BUFFER_SNAPS.lock().unwrap_or_else(|e| e.into_inner());
        if snaps.is_empty() {
            return;
        }
        let states: Vec<(u64, u64)> = snaps
            .iter()
            .map(|s| (s.frame, s.submitted.load(std::sync::atomic::Ordering::Acquire)))
            .collect();
        let fates = after_due(&states, frame, crate::host::finished());
        let (mut due, mut dropped, mut kept) = (Vec::new(), Vec::new(), Vec::new());
        for (s, fate) in std::mem::take(&mut *snaps).into_iter().zip(fates) {
            match fate {
                Due::Wait => kept.push(s),
                Due::Dump => due.push(s),
                Due::Drop => dropped.push(s),
            }
        }
        *snaps = kept;
        (due, dropped)
    };
    for s in &dropped {
        tracing::info!(
            frame = s.frame,
            "VICTORY_DUMP_AFTER_BUFFERS: snapshot #{} of frame {} not written: its list had not run by present {frame} [{}]",
            s.step,
            s.frame,
            s.why
        );
    }
    let Some(folder) = folder() else { return };
    for s in &due {
        let path = folder.join(format!("frame-{}-after-buffers.txt", s.frame));
        let Ok(mut file) = std::fs::OpenOptions::new().create(true).append(true).open(path) else {
            continue;
        };
        let mut text = format!(
            "#{}{} [{}]{}",
            s.step,
            if s.order { " order" } else { "" },
            s.why,
            snap_place(s.op, s.submitted.load(std::sync::atomic::Ordering::Acquire), s.placed.get())
        );
        let mut data: *mut std::ffi::c_void = std::ptr::null_mut();
        // SAFETY: the copy finished (its list ran); the mapping spans the
        // buffer, and every binding's bytes lie in it.
        unsafe {
            let mapped = s.readback.as_ref().is_some_and(|r| r.Map(0, None, Some(&mut data)).is_ok());
            for (i, c) in s.copied.iter().enumerate() {
                let bytes = match c.at {
                    Ok(at) if mapped => {
                        Some(std::slice::from_raw_parts(data.cast::<u8>().add(at as usize), c.len as usize))
                    }
                    _ => None,
                };
                text.push('\n');
                text.push_str(&buffer_line(c, bytes));
                if let Some(title) = &c.title {
                    text.push('\n');
                    text.push_str(&title_line("title", c, title.as_deref(), bytes, Some(&c.state)));
                }
                if let Some((_, title)) = s.placed.get().and_then(|p| p.title.iter().find(|t| t.0 == i)) {
                    text.push('\n');
                    text.push_str(&title_line("submit", c, title.as_deref(), bytes, None));
                }
            }
            if mapped && let Some(r) = &s.readback {
                r.Unmap(0, None);
            }
        }
        let _ = writeln!(file, "{text}");
    }
}

/// `VICTORY_DUMP_ALPHA=1`: each dump also saves its alpha channel, as grey,
/// as `<name>-alpha.png` (the files are RGB: an 8-bit target's fourth
/// byte, such as a material class or a shared exponent, is not seen).
fn alpha_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_DUMP_ALPHA").is_ok_and(|v| v.trim() == "1"))
}

/// The alpha of 8-bit RGBA texels as opaque grey texels.
fn alpha_grey(rgba: &[u8]) -> Vec<u8> {
    rgba.chunks_exact(4).flat_map(|t| [t[3], t[3], t[3], 255]).collect()
}

/// Bytes per texel of the uncompressed formats a compute compressor writes
/// blocks as (R32G32B32A32, R16G16B16A16, R32G32).
fn texel_bytes(format: u32) -> Option<usize> {
    match format {
        1..=4 => Some(16),
        9..=18 => Some(8),
        _ => None,
    }
}

/// At the present of frame `frame`: saves the noted targets.
pub(crate) fn dump_targets(frame: u64) {
    use std::sync::atomic::Ordering::Relaxed;
    let targets = std::mem::take(&mut *TARGETS.lock().unwrap_or_else(|e| e.into_inner()));
    let blocks = std::mem::take(&mut *BLOCKS.lock().unwrap_or_else(|e| e.into_inner()));
    let Some(host) = crate::host::host() else { return };
    // A sighting's targets (`crate::sighting`, F10) go to its own folder.
    INTO.set(crate::sighting::targets_folder(frame));
    let _restore = Restore;
    for (i, n) in targets.iter().enumerate() {
        let texture = &n.copy.texture;
        // SAFETY: a live resource.
        let d = unsafe { texture.GetDesc() };
        if d.SampleDesc.Count > 1 || d.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D {
            continue;
        }
        // Targets: mip 0 alone unless `VICTORY_DUMP_MIPS`, named as before.
        let every = n.role != Role::Target || mips_on();
        let mips = if every { u32::from(d.MipLevels.max(1)) } else { 1 };
        let at = At {
            frame,
            i,
            resource: n.resource as crate::object::This,
            role: n.role,
            d,
            dropped: n.copy.dropped,
            named_mips: every,
            blocks: blocks.iter().find(|b| b.0 == n.resource).map(|b| b.1),
            why: &n.why,
        };
        for mip in 0..mips {
            // Every submission has run; the dump's list moves it there and
            // back. (Read for each mip: a dump of many mips must not see
            // the state of before the last.)
            let state = n.copy.state.load(Relaxed);
            dump_one(host, texture, state, &at, mip);
        }
    }
}

/// Ends a sighting's turn of [`INTO`].
struct Restore;

impl Drop for Restore {
    fn drop(&mut self) {
        INTO.set(None);
    }
}

/// What [`dump_one`] saves a texture as.
struct At<'a> {
    frame: u64,
    i: usize,
    resource: crate::object::This,
    role: Role,
    d: D3D12_RESOURCE_DESC,
    /// The title's top mips the host copy lacks (host mip 0 is title mip
    /// `dropped`).
    dropped: u32,
    /// Whether file names carry the mip.
    named_mips: bool,
    /// The block-compressed format a copy took this texture's texels to be
    /// blocks of ([`BLOCKS`]).
    blocks: Option<u32>,
    /// What noted it ([`Noted::why`]).
    why: &'a str,
}

fn dump_one(host: &crate::host::Host, texture: &ID3D12Resource, state: u32, at: &At<'_>, mip: u32) {
    let (frame, resource, d) = (at.frame, at.resource, &at.d);
    let Ok(list) = host.new_list() else { return };
    let state = D3D12_RESOURCE_STATES(crate::host::legal_state(texture, state) as i32);
    let copy = D3D12_RESOURCE_STATE_COPY_SOURCE;
    // SAFETY: an open list of ours and a live texture.
    let read = unsafe {
        if state != copy {
            list.list
                .ResourceBarrier(&[crate::host::transition(texture, state, copy)]);
        }
        let read = read_back_of(&host.device, &list.list, texture, mip);
        // The stencil plane of a depth-stencil target, which the title's
        // lighting reads (material class in the low bits; 0x08 "inside a
        // room", which the lamps of a room are multiplied by): the plane
        // after the depth plane of a one-level, one-slice texture.
        let stencil = (mip == 0
            && matches!(d.Format.0, 19..=22 | 44..=47)
            && d.MipLevels == 1
            && d.DepthOrArraySize == 1)
            .then(|| read_back_of(&host.device, &list.list, texture, 1))
            .flatten();
        if state != copy {
            list.list
                .ResourceBarrier(&[crate::host::transition(texture, copy, state)]);
        }
        (read, stencil)
    };
    let (read, stencil) = read;
    list.close();
    host.execute(&[&list]);
    if let Some((buffer, footprint)) = stencil {
        stencil_values(&buffer, &footprint, frame, resource);
    }
    let Some((buffer, footprint)) = read else { return };
    let f = footprint.Footprint;
    // SAFETY: a live buffer.
    let len = unsafe { buffer.GetDesc() }.Width as usize;
    let mut data = std::ptr::null_mut();
    // SAFETY: the copy finished; the mapping spans the buffer.
    unsafe {
        if buffer.Map(0, None, Some(&mut data)).is_err() {
            return;
        }
        let pitch = f.RowPitch as usize;
        let rows = std::slice::from_raw_parts(data.cast::<u8>(), len);
        // A 24-bit depth plane comes back as 32-bit words: which depth values
        // (low 24 bits) and which top bytes it holds, the most common first.
        if mip == 0 && matches!(d.Format.0, 44..=47) {
            let mut depths = std::collections::HashMap::<u32, u32>::new();
            let mut tops = std::collections::HashMap::<u32, u32>::new();
            for y in 0..f.Height as usize {
                for x in 0..f.Width as usize {
                    let o = y * pitch + x * 4;
                    let w = u32::from_le_bytes(rows[o..o + 4].try_into().unwrap_or([0; 4]));
                    *depths.entry(w & 0xff_ffff).or_default() += 1;
                    *tops.entry(w >> 24).or_default() += 1;
                }
            }
            let most = |m: std::collections::HashMap<u32, u32>| {
                let mut v: Vec<(u32, u32)> = m.into_iter().collect();
                v.sort_by_key(|e| std::cmp::Reverse(e.1));
                (v.len(), v.into_iter().take(12).collect::<Vec<_>>())
            };
            tracing::info!(?resource, depths = ?most(depths), top_bytes = ?most(tops), "24-bit depth plane values (value, texels)");
        }
        let tag = if at.role == Role::Target { String::new() } else { format!("-{}", at.role.word()) };
        let suffix = if at.named_mips { format!("-mip{mip:02}") } else { String::new() };
        let name = format!(
            "frame-{frame}-{:02}{tag}-{resource:?}-{}x{}-f{}{suffix}",
            at.i, d.Width, d.Height, d.Format.0
        );
        // The mip's own size (a block-compressed footprint is a whole
        // number of blocks).
        let (w, h) = (((d.Width >> mip).max(1)) as usize, ((d.Height >> mip).max(1)) as usize);
        let format = f.Format.0 as u32;
        let decoded = decode(format, f.Width as usize, f.Height as usize, pitch, rows, w, h);
        if raw_on()
            && let Some(raw) = raw_texels(format, w, h, pitch, rows)
        {
            save_npy(&name, h, w, &raw);
        }
        // Mip 0 of a target at half size, as before; other mips at half
        // size above 512 texels a side.
        let half = (at.role == Role::Target && mip == 0) || w > 512 || h > 512;
        let what = Dumped { at, mip, w, h, format };
        match decoded {
            Some((rgba, how)) => {
                save_scaled(&name, w as u32, h as u32, w * 4, false, &rgba, if half { 2 } else { 1 });
                if alpha_on() {
                    let grey = alpha_grey(&rgba);
                    save_scaled(&format!("{name}-alpha"), w as u32, h as u32, w * 4, false, &grey, if half { 2 } else { 1 });
                }
                what.log(&how, Some(&rgba), &name);
            }
            None => {
                what.log("not decoded", None, &name);
                if !at.named_mips {
                    tracing::info!(format = f.Format.0, ?resource, "target not dumped: format");
                }
            }
        }
        // A compressor's output: its texels as the blocks a copy took them
        // to be (at the end of the frame: the last mip it compressed, over
        // the larger ones before in the rest of the texture).
        if let Some(bc_format) = at.blocks
            && let Some((_, bytes)) = bc::family(bc_format)
            && texel_bytes(format) == Some(bytes)
        {
            let (bw, bh) = (f.Width as usize, f.Height as usize);
            let name = format!("{name}-as-f{bc_format}");
            let what = Dumped { at, mip, w: bw * 4, h: bh * 4, format: bc_format };
            match bc::decode(bc_format, bw, bh, pitch, rows) {
                Some(rgba) => {
                    let half = bw * 4 > 512 || bh * 4 > 512;
                    save_scaled(&name, (bw * 4) as u32, (bh * 4) as u32, bw * 16, false, &rgba, if half { 2 } else { 1 });
                    what.log("its texels as blocks", Some(&rgba), &name);
                }
                None => what.log("its texels as blocks: not decoded", None, &name),
            }
        }
        buffer.Unmap(0, None);
    }
}

/// One mip [`dump_one`] read, for its log line.
struct Dumped<'a> {
    at: &'a At<'a>,
    mip: u32,
    w: usize,
    h: usize,
    format: u32,
}

impl Dumped<'_> {
    /// One line per dump: step (first-use order), role, texture, mip,
    /// format, how it was decoded and the mean and largest value of each
    /// channel of the decoded 8-bit RGBA, with the share of texels whose
    /// colour is below 8 (to read a dump from the log alone).
    fn log(&self, how: &str, rgba: Option<&[u8]>, name: &str) {
        let at = self.at;
        let title_mip = self.mip + at.dropped;
        let why = if at.why.is_empty() { String::new() } else { format!(" for [{}]", at.why) };
        let Some(rgba) = rgba else {
            tracing::info!(
                "texture dump: frame {} step {:02} {} {:?} mip {} (title mip {title_mip}) of {} {}x{} f{} ({}x{} f{}): {how}, no file{why}",
                at.frame, at.i, at.role.word(), at.resource, self.mip, at.d.MipLevels, self.w, self.h, self.format,
                at.d.Width, at.d.Height, at.d.Format.0
            );
            return;
        };
        let (mean, max, dark) = stats(rgba);
        tracing::info!(
            "texture dump: frame {} step {:02} {} {:?} mip {} (title mip {title_mip}) of {} {}x{} f{} ({}x{} f{}) {how}: mean rgba [{:.1}, {:.1}, {:.1}, {:.1}] max {max:?} dark {dark:.1}% file {name}.png{why}",
            at.frame, at.i, at.role.word(), at.resource, self.mip, at.d.MipLevels, self.w, self.h, self.format,
            at.d.Width, at.d.Height, at.d.Format.0, mean[0], mean[1], mean[2], mean[3]
        );
    }
}

/// The mean and largest value of each channel of 8-bit RGBA texels, and
/// the percentage of texels whose red, green and blue are all below 8.
fn stats(rgba: &[u8]) -> ([f32; 4], [u8; 4], f32) {
    let mut sum = [0u64; 4];
    let mut max = [0u8; 4];
    let mut dark = 0usize;
    for t in rgba.chunks_exact(4) {
        for c in 0..4 {
            sum[c] += u64::from(t[c]);
            max[c] = max[c].max(t[c]);
        }
        dark += usize::from(t[0] < 8 && t[1] < 8 && t[2] < 8);
    }
    let n = (rgba.len() / 4).max(1);
    (sum.map(|s| s as f32 / n as f32), max, dark as f32 * 100.0 / n as f32)
}

/// A mip read back (`fw` by `fh` texels in its footprint, rows `pitch`
/// bytes apart) as `w` by `h` 8-bit RGBA texels, and how: block-compressed
/// formats decoded ([`bc`]), 8-bit colour as is with its alpha, the rest
/// as [`to_rgba`] shows them. `None` for a format not handled.
fn decode(
    format: u32,
    fw: usize,
    fh: usize,
    pitch: usize,
    rows: &[u8],
    w: usize,
    h: usize,
) -> Option<(Vec<u8>, std::borrow::Cow<'static, str>)> {
    if let Some((family, bytes)) = bc::family(format) {
        let (bw, bh) = (fw.div_ceil(4).max(w.div_ceil(4)), fh.div_ceil(4).max(h.div_ceil(4)));
        if rows.len() < pitch * (bh - 1) + bw * bytes {
            return None;
        }
        let all = bc::decode(format, bw, bh, pitch, rows)?;
        let mut out = Vec::with_capacity(w * h * 4);
        for y in 0..h {
            out.extend_from_slice(&all[y * bw * 16..][..w * 4]);
        }
        let how = match family {
            "bc1" => "bc1 decoded",
            "bc2" => "bc2 decoded",
            "bc3" => "bc3 decoded",
            "bc4" => "bc4 decoded",
            "bc5" => "bc5 decoded",
            _ => "bc7 decoded",
        };
        return Some((out, how.into()));
    }
    // The rest checks its own length (by its texel size: a buffer of a
    // one- or two-byte format is shorter than four bytes a texel).
    let swap = match format {
        27..=32 => false,
        87 | 88 | 90..=93 => true,
        _ => {
            return scaled_rgba(format, fw, fh, pitch, rows)
                .map(|(rgba, scale)| (rgba, format!("scaled for display ({scale})").into()));
        }
    };
    if !spans(rows, pitch, w, h, 4) {
        return None;
    }
    let mut out = Vec::with_capacity(w * h * 4);
    for y in 0..h {
        for x in 0..w {
            let p = &rows[y * pitch + x * 4..][..4];
            out.extend(if swap { [p[2], p[1], p[0], p[3]] } else { [p[0], p[1], p[2], p[3]] });
        }
    }
    Some((out, "8-bit".into()))
}

/// Whether `rows` holds `h` rows of `w` texels of `bytes` bytes, `pitch`
/// bytes apart (the last without its padding, as a copyable footprint
/// lays them out).
fn spans(rows: &[u8], pitch: usize, w: usize, h: usize, bytes: usize) -> bool {
    w == 0 || h == 0 || rows.len() >= pitch * (h - 1) + w * bytes
}

/// Logs which values a stencil plane read back by [`read_back_of`] holds
/// (the most common first), how many texels have each of its bits, and the
/// box of the texels with bit 3 (0x08).
fn stencil_values(
    buffer: &ID3D12Resource,
    footprint: &D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
    frame: u64,
    resource: crate::object::This,
) {
    let f = footprint.Footprint;
    let (w, h, pitch) = (f.Width as usize, f.Height as usize, f.RowPitch as usize);
    let mut data = std::ptr::null_mut();
    // SAFETY: the copy finished; the mapping spans the footprint's rows of
    // one byte a texel, the last row without its padding.
    unsafe {
        if h == 0 || w == 0 || buffer.Map(0, None, Some(&mut data)).is_err() {
            return;
        }
        let rows = std::slice::from_raw_parts(data.cast::<u8>(), pitch * (h - 1) + w);
        let mut values = [0u32; 256];
        let mut bits = [0u32; 8];
        // Left, top, right, bottom of the texels with bit 3.
        let mut inside = [u32::MAX, u32::MAX, 0, 0];
        for y in 0..h {
            for (x, &v) in rows[y * pitch..y * pitch + w].iter().enumerate() {
                values[usize::from(v)] += 1;
                for (bit, count) in bits.iter_mut().enumerate() {
                    *count += u32::from(v >> bit & 1);
                }
                if v & 8 != 0 {
                    inside = [
                        inside[0].min(x as u32),
                        inside[1].min(y as u32),
                        inside[2].max(x as u32),
                        inside[3].max(y as u32),
                    ];
                }
            }
        }
        let mut most: Vec<(usize, u32)> = values
            .iter()
            .copied()
            .enumerate()
            .filter(|v| v.1 != 0)
            .collect();
        most.sort_by_key(|v| std::cmp::Reverse(v.1));
        most.truncate(16);
        tracing::info!(
            frame,
            ?resource,
            width = w,
            height = h,
            values = ?most,
            texels_with_bit = ?bits,
            bit3_box = ?inside,
            "stencil plane values (value, texels)"
        );
        buffer.Unmap(0, None);
    }
}

fn half(h: u16) -> f32 {
    let (sign, exp, man) = ((h >> 15) as u32, ((h >> 10) & 0x1f) as i32, (h & 0x3ff) as f32);
    let v = match exp {
        0 => man * 2f32.powi(-24),
        31 => f32::INFINITY,
        e => (1.0 + man / 1024.0) * 2f32.powi(e - 15),
    };
    if sign == 1 { -v } else { v }
}

/// A float packed in `bits` with a 5-bit exponent and `man` mantissa bits
/// (the 11- and 10-bit floats of R11G11B10).
fn small_float(bits: u32, man: u32) -> f32 {
    let (exp, m) = ((bits >> man) & 0x1f, (bits & ((1 << man) - 1)) as f32);
    match exp {
        0 => m / (1 << man) as f32 * 2f32.powi(-14),
        31 => f32::INFINITY,
        e => (1.0 + m / (1 << man) as f32) * 2f32.powi(e as i32 - 15),
    }
}

/// Rows of a host format as 8-bit RGBA: 8-bit color as is, everything else
/// as channel values scaled so the largest finite one is white (single
/// channels: lowest black, highest white, as grey). `None` for formats not
/// handled.
#[cfg(test)]
fn to_rgba(format: u32, w: usize, h: usize, pitch: usize, rows: &[u8]) -> Option<Vec<u8>> {
    scaled_rgba(format, w, h, pitch, rows).map(|(rgba, _)| rgba)
}

/// As [`to_rgba`], with how the bytes map to the target's values (a
/// picture is scaled to its own highest value, so two pictures' bytes
/// compare only through it): `value = low + (byte / 255)^3 * (high - low)`
/// for float colour, `value = low + byte / 255 * (high - low)` else.
fn scaled_rgba(format: u32, w: usize, h: usize, pitch: usize, rows: &[u8]) -> Option<(Vec<u8>, String)> {
    let mut out = Vec::with_capacity(w * h * 4);
    let px = |x: usize, y: usize, n: usize| &rows[y * pitch + x * n..][..n];
    let u16_at = |b: &[u8], i: usize| u16::from_le_bytes([b[2 * i], b[2 * i + 1]]);
    let u32_at = |b: &[u8], i: usize| u32::from_le_bytes(b[4 * i..4 * i + 4].try_into().unwrap_or([0; 4]));
    // Channel values as floats, then scaled.
    type Decode = Box<dyn Fn(&[u8]) -> [f32; 3]>;
    let (n, decode): (usize, Decode) = match format {
        27..=32 => {
            if !spans(rows, pitch, w, h, 4) {
                return None;
            }
            for y in 0..h {
                for x in 0..w {
                    let p = px(x, y, 4);
                    out.extend([p[0], p[1], p[2], 255]);
                }
            }
            return Some((out, "as is".to_owned()));
        }
        // B8G8R8A8 and B8G8R8X8 (89 is R10G10B10_XR_BIAS_A2, below).
        87 | 88 | 90..=93 => {
            if !spans(rows, pitch, w, h, 4) {
                return None;
            }
            for y in 0..h {
                for x in 0..w {
                    let p = px(x, y, 4);
                    out.extend([p[2], p[1], p[0], 255]);
                }
            }
            return Some((out, "as is".to_owned()));
        }
        23..=25 | 89 => (4, Box::new(move |b| {
            let v = u32_at(b, 0);
            [(v & 0x3ff) as f32, (v >> 10 & 0x3ff) as f32, (v >> 20 & 0x3ff) as f32]
        })),
        26 => (4, Box::new(move |b| {
            let v = u32_at(b, 0);
            [small_float(v & 0x7ff, 6), small_float(v >> 11 & 0x7ff, 6), small_float(v >> 22, 5)]
        })),
        9..=10 => (8, Box::new(move |b| [half(u16_at(b, 0)), half(u16_at(b, 1)), half(u16_at(b, 2))])),
        11..=14 => (8, Box::new(move |b| [0, 1, 2].map(|i| f32::from(u16_at(b, i))))),
        33..=34 => (4, Box::new(move |b| [half(u16_at(b, 0)), half(u16_at(b, 1)), 0.0])),
        1..=2 => (16, Box::new(move |b| {
            [0, 1, 2].map(|i| f32::from_bits(u32_at(b, i)))
        })),
        15..=16 => (8, Box::new(move |b| [f32::from_bits(u32_at(b, 0)), f32::from_bits(u32_at(b, 1)), 0.0])),
        35..=38 => (4, Box::new(move |b| [f32::from(u16_at(b, 0)), f32::from(u16_at(b, 1)), 0.0])),
        48..=52 => (2, Box::new(move |b| [f32::from(b[0]), f32::from(b[1]), 0.0])),
        // Single channels (and depth planes): shown as grey.
        39..=43 => (4, Box::new(move |b| [f32::from_bits(u32_at(b, 0)); 3])),
        19..=22 => (8, Box::new(move |b| [f32::from_bits(u32_at(b, 0)); 3])),
        44..=47 => (4, Box::new(move |b| [(u32_at(b, 0) & 0xff_ffff) as f32; 3])),
        53..=54 => (2, Box::new(move |b| [half(u16_at(b, 0)); 3])),
        55..=59 => (2, Box::new(move |b| [f32::from(u16_at(b, 0)); 3])),
        60..=65 => (1, Box::new(move |b| [f32::from(b[0]); 3])),
        _ => return None,
    };
    if !spans(rows, pitch, w, h, n) {
        return None;
    }
    let values: Vec<[f32; 3]> = (0..h)
        .flat_map(|y| (0..w).map(move |x| (x, y)))
        .map(|(x, y)| decode(px(x, y, n)))
        .collect();
    let grey = matches!(format, 19..=22 | 39..=47 | 53..=65);
    let finite = values.iter().flatten().copied().filter(|v| v.is_finite());
    let (low, high) = if grey {
        finite.fold((f32::MAX, f32::MIN), |(l, h), v| (l.min(v), h.max(v)))
    } else {
        (0.0, finite.fold(0.0f32, f32::max))
    };
    let range = (high - low).max(1e-20);
    // How much of the target holds anything: a lit scene and one bright
    // lamp on black have the same highest value.
    let above = values.iter().filter(|v| v.iter().any(|c| c.is_finite() && *c > low)).count();
    let nonzero_percent = above as f32 * 100.0 / values.len().max(1) as f32;
    tracing::info!(format, low, high, nonzero_percent, "target values");
    // Float colours (scene light) go through a cube root: scaled linearly,
    // a night scene under one lamp of 50 units came out all black.
    let curved = matches!(format, 1..=2 | 9..=10 | 26);
    let scale = format!(
        "value = {low} + {}(byte/255) * {range}",
        if curved { "cube of " } else { "" }
    );
    // Small float colour targets (the 1x1 luminance and exposure targets):
    // every texel's four channels as numbers. The picture has no alpha and
    // eight bits a channel.
    if matches!(format, 1..=2 | 9..=10) && w * h <= 16 {
        for y in 0..h {
            for x in 0..w {
                let b = px(x, y, n);
                let texel: [f32; 4] = if n == 16 {
                    [0, 1, 2, 3].map(|i| f32::from_bits(u32_at(b, i)))
                } else {
                    [0, 1, 2, 3].map(|i| half(u16_at(b, i)))
                };
                tracing::info!(format, x, y, ?texel, "target texel");
            }
        }
    }
    // R32_UINT targets hold packed light (the title reads them back as
    // R9G9B9E5): as floats their low, high and share above the lowest say
    // nothing. How many texels hold any bit, and the highest channel value
    // of the packed reading.
    if format == 42 {
        let (mut set, mut packed_high) = (0usize, 0f32);
        for y in 0..h {
            for x in 0..w {
                let v = u32_at(px(x, y, 4), 0);
                set += usize::from(v != 0);
                let scale = 2f32.powi((v >> 27) as i32 - 24);
                for k in 0..3 {
                    packed_high = packed_high.max((v >> (9 * k) & 0x1ff) as f32 * scale);
                }
            }
        }
        let nonzero_bits_percent = set as f32 * 100.0 / (w * h).max(1) as f32;
        tracing::info!(format, nonzero_bits_percent, packed_high, "target values as packed light");
        // The same words as plain numbers, by class. Tables of indices and
        // masks say nothing as floats or as packed light: in the title's
        // shadow-mask table 0 is a block in full shadow, a word up to 255
        // one value for the block, above that a block of the atlas, and all
        // ones a texel never written.
        let mut classes = [0usize; 6];
        let mut highest_below_ones = 0u32;
        for y in 0..h {
            for x in 0..w {
                let v = u32_at(px(x, y, 4), 0);
                classes[match v {
                    0 => 0,
                    1..=15 => 1,
                    16..=255 => 2,
                    256..=0x00ff_ffff => 3,
                    u32::MAX => 5,
                    _ => 4,
                }] += 1;
                if v != u32::MAX {
                    highest_below_ones = highest_below_ones.max(v);
                }
            }
        }
        tracing::info!(
            format,
            width = w,
            height = h,
            zero = classes[0],
            one_to_15 = classes[1],
            to_255 = classes[2],
            to_24_bits = classes[3],
            larger = classes[4],
            all_ones = classes[5],
            highest_below_ones,
            "target values as words"
        );
    }
    for v in values {
        let c = v.map(|c| {
            let t = ((c - low) / range).clamp(0.0, 1.0);
            ((if curved { t.cbrt() } else { t }) * 255.0) as u8
        });
        out.extend([c[0], c[1], c[2], 255]);
    }
    Some((out, scale))
}

/// Pixels per side of the grid [`probe`] reads.
const GRID: u32 = 4;
/// Bytes between the grid's pixels in the readback buffer (placement
/// alignment).
const SLOT: u64 = 512;

/// Records copies of a grid of pixels of `texture` (8-bit color, in the
/// copy-source state) into a readback buffer, to tell black frames.
pub(crate) fn probe(
    device: &ID3D12Device,
    list: &ID3D12GraphicsCommandList,
    texture: &ID3D12Resource,
) -> Option<ID3D12Resource> {
    // SAFETY: a live resource.
    let d = unsafe { texture.GetDesc() };
    if !matches!(d.Format.0, 27..=29 | 87 | 90 | 91) {
        return None;
    }
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: SLOT * u64::from(GRID * GRID),
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        ..Default::default()
    };
    let heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_READBACK,
        ..Default::default()
    };
    let mut buffer: Option<ID3D12Resource> = None;
    // SAFETY: plain creation; an open list; locations naming live resources.
    unsafe {
        device
            .CreateCommittedResource(
                &heap,
                D3D12_HEAP_FLAG_NONE,
                &desc,
                D3D12_RESOURCE_STATE_COPY_DEST,
                None,
                &mut buffer,
            )
            .ok()?;
        let buffer = buffer?;
        for i in 0..GRID * GRID {
            let (x, y) = (
                (2 * (i % GRID) + 1) * d.Width as u32 / (2 * GRID),
                (2 * (i / GRID) + 1) * d.Height / (2 * GRID),
            );
            let to = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(&buffer),
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                        Offset: SLOT * u64::from(i),
                        Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                            Format: d.Format,
                            Width: 1,
                            Height: 1,
                            Depth: 1,
                            RowPitch: 256,
                        },
                    },
                },
            };
            let from = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(texture),
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    SubresourceIndex: 0,
                },
            };
            let pixel = D3D12_BOX {
                left: x,
                top: y,
                front: 0,
                right: x + 1,
                bottom: y + 1,
                back: 1,
            };
            list.CopyTextureRegion(&to, 0, 0, 0, &from, Some(&pixel));
        }
        Some(buffer)
    }
}

/// Whether every pixel [`probe`] read is (near) black.
pub(crate) fn black(buffer: &ID3D12Resource) -> bool {
    let mut data = std::ptr::null_mut();
    // SAFETY: the copies finished (every submission is waited for).
    unsafe {
        if buffer.Map(0, None, Some(&mut data)).is_err() {
            return false;
        }
        let bytes =
            std::slice::from_raw_parts(data.cast::<u8>(), (SLOT * u64::from(GRID * GRID)) as usize);
        let level = bytes
            .chunks(SLOT as usize)
            .flat_map(|pixel| pixel[..3].iter().copied())
            .max()
            .unwrap_or(0);
        buffer.Unmap(0, None);
        let mut levels = LEVELS.lock().unwrap_or_else(|e| e.into_inner());
        if levels.len() == 12 {
            levels.pop_front();
        }
        levels.push_back(level);
        level < 8
    }
}

/// The brightest probed channel of the last frames, oldest first: a fade
/// darkens over several, a glitch drops at once.
static LEVELS: std::sync::Mutex<std::collections::VecDeque<u8>> =
    std::sync::Mutex::new(std::collections::VecDeque::new());

pub(crate) fn recent_levels() -> Vec<u8> {
    let levels = LEVELS.lock().unwrap_or_else(|e| e.into_inner());
    levels.iter().copied().collect()
}

#[cfg(test)]
mod tests {
    /// `VICTORY_CAPTURE_WINDOW` is on for `1` alone.
    #[test]
    fn the_window_is_saved_only_when_asked() {
        assert!(!super::window_from(None));
        assert!(!super::window_from(Some("")));
        assert!(!super::window_from(Some("0")));
        assert!(!super::window_from(Some("yes")));
        assert!(super::window_from(Some("1")));
        assert!(super::window_from(Some(" 1\n")));
    }

    /// `VICTORY_DUMP_PED_ALBEDO`'s list: hashes or prefixes, any case,
    /// spaces and empty entries left out.
    #[test]
    fn ped_shader_lists_are_lower_case_prefixes() {
        assert_eq!(
            super::parse_hashes(" 94D281151CA58B4F, 398971d1,,"),
            vec!["94d281151ca58b4f".to_owned(), "398971d1".to_owned()]
        );
        assert!(super::parse_hashes("").is_empty());
    }

    /// `VICTORY_DUMP_AFTER`'s snapshots are dumped two presents after the
    /// frame they were taken in at the earliest, and only once their list
    /// has run; let go of when it has not by `AFTER_WAIT` presents.
    #[test]
    fn snapshots_wait_for_their_list() {
        use super::Due::{Drop, Dump, Wait};
        // Run, but too young: kept.
        assert_eq!(super::after_due(&[(612, 5), (613, 5), (614, 5)], 614, 9), vec![Dump, Wait, Wait]);
        // Old enough, its list submitted and run.
        assert_eq!(super::after_due(&[(612, 7), (613, 9)], 615, 9), vec![Dump, Dump]);
        // Old enough, its list not submitted or not run yet: kept.
        assert_eq!(super::after_due(&[(612, 0), (612, 10)], 615, 9), vec![Wait, Wait]);
        // Its list never ran: let go of after AFTER_WAIT presents.
        assert_eq!(super::after_due(&[(612, 0), (612, 10)], 612 + super::AFTER_WAIT, 9), vec![Drop, Drop]);
        assert!(super::after_due(&[], 615, 9).is_empty());
        assert_eq!(super::after_due(&[(u64::MAX, 1)], 615, 9), vec![Wait]);
    }

    /// `VICTORY_DUMP_AFTER` entries: a hash with the indices of the targets
    /// to copy, none for all; an entry with a bad index is left out.
    #[test]
    fn after_entries_name_targets() {
        assert_eq!(
            super::parse_after("909D7B7AF414D9E0:0:5, ebe3cfbb7f589b5a,2df9:x"),
            vec![("909d7b7af414d9e0".to_owned(), vec![0, 5]), ("ebe3cfbb7f589b5a".to_owned(), vec![])]
        );
        assert!(super::parse_after("").is_empty());
        assert!(super::parse_after(":1").is_empty());
    }

    /// `VICTORY_DUMP_AFTER_UAVS` entries: a hash with the labels of the
    /// table entries to copy as the listing writes them, none for all; an
    /// entry with a label of another shape is left out, and nothing named
    /// names nothing.
    #[test]
    fn after_uavs_entries_name_table_entries() {
        assert_eq!(
            super::parse_after_uavs("B3FAB6A7F39D1A6A:s1+88: S1+120 ,144249440a4b420e, 9e34:1, 9e35:s1+x, 9e36:s300+8"),
            vec![
                ("b3fab6a7f39d1a6a".to_owned(), vec!["s1+88".to_owned(), "s1+120".to_owned()]),
                ("144249440a4b420e".to_owned(), vec![]),
            ]
        );
        assert!(super::parse_after_uavs("").is_empty());
        assert!(super::parse_after_uavs(":s1+88").is_empty());
    }

    /// The counters' line of `VICTORY_DUMP_AFTER_UAVS`: only at a present
    /// after which a count moved, with what moved and the totals.
    #[test]
    fn after_uavs_line_says_what_moved() {
        assert_eq!(super::after_uavs_text([0, 0], [0, 0]), None);
        assert_eq!(super::after_uavs_text([6, 1], [6, 1]), None);
        let line = super::after_uavs_text([12, 3], [6, 1]).unwrap_or_default();
        assert!(line.starts_with("VICTORY_DUMP_AFTER_UAVS: "), "{line}");
        assert!(line.contains("copied after their draw 6 (since the start 12)"), "{line}");
        assert!(line.contains("not copied 2 (since the start 3:"), "{line}");
    }

    /// `VICTORY_DUMP_AFTER_BUFFERS`: each binding's bytes lie on 256 in
    /// one readback buffer, a root view's to its copy's end, at most 4096
    /// bytes of whole words each.
    #[test]
    fn buffer_snapshots_lay_out_their_bindings() {
        assert_eq!(super::buffer_layout(&[16, 4096, 300]), (vec![0, 256, 4352], 4864));
        assert_eq!(super::buffer_layout(&[]), (vec![], 256));
        // A view's bytes, cut to its copy.
        assert_eq!(super::copied_len(160, 1 << 20), 160);
        assert_eq!(super::copied_len(160, 100), 100);
        assert_eq!(super::copied_len(1 << 20, 1 << 20), super::AFTER_BUFFER_BYTES);
        // A root view: to the copy's end.
        assert_eq!(super::copied_len(0, 22), 20);
        assert_eq!(super::copied_len(0, 1 << 20), super::AFTER_BUFFER_BYTES);
    }

    /// `VICTORY_DUMP_AFTER_BUFFERS_RANGE`: label, first byte (down to a
    /// word) and bytes, decimal or hex; other entries are refused.
    #[test]
    fn a_pool_snapshot_requires_an_aligned_window_in_bounds() {
        use super::parse_pool_window;
        assert_eq!(parse_pool_window("0xcc8450000+0x14000"), Some((0xcc8450000, 0x14000)));
        assert_eq!(parse_pool_window("0xcc8450001+16"), None);
        assert_eq!(parse_pool_window("0xcc8450000+15"), None);
        assert_eq!(parse_pool_window("0xcc8450000+0x400004"), None);
        assert_eq!(parse_pool_window("0xfffffffffffffffc+4"), None);
    }

    #[test]
    fn buffer_windows_are_parsed() {
        let (windows, refused) = super::parse_windows("S0+24:0x10000:0x2000, s0+296:6:1835008,x:1,s1+8::4,s0+0:0:2,:0:8");
        assert_eq!(
            windows,
            vec![
                super::Window { label: "s0+24".into(), from: 0x10000, len: 0x2000, via: None, note: String::new() },
                super::Window { label: "s0+296".into(), from: 4, len: 1835008, via: None, note: String::new() },
            ]
        );
        assert_eq!(refused, vec!["x:1", "s1+8::4", "s0+0:0:2", ":0:8"]);
        assert_eq!(super::parse_windows(""), (vec![], vec![]));
    }

    /// A window's bytes: from its first byte to the view's end (a root
    /// view's: its copy's), at most the bytes wanted and 4 MiB, whole
    /// words; none past the end.
    #[test]
    fn buffer_windows_stay_in_their_view() {
        // The probe grid: 655,360 bytes, a window of 8 KiB from 64 KiB.
        assert_eq!(super::window_len(655_360, 1 << 30, 0x10000, 0x2000), Ok(0x2000));
        // Cut to the view, and to its copy.
        assert_eq!(super::window_len(655_360, 1 << 30, 650_000, 0x2000), Ok(5360));
        assert_eq!(super::window_len(655_360, 0x10010, 0x10000, 0x2000), Ok(16));
        assert_eq!(super::window_len(0, 0x10006, 0x10000, 0x2000), Ok(4));
        // At most 4 MiB.
        assert_eq!(super::window_len(64 << 20, 1 << 30, 0, 64 << 20), Ok(super::AFTER_WINDOW_MOST));
        assert!(super::window_len(655_360, 1 << 30, 655_360, 4).is_err());
    }

    /// Each binding and each of its windows gets its own entry, in order,
    /// and each copy made lands on its own entry: its place in the
    /// readback buffer, its address (the view's plus the window's start)
    /// and bytes. Labels without windows keep their first 4096 bytes; a
    /// binding with no host copy, or a window past its view, is named and
    /// not copied.
    #[test]
    fn buffer_windows_land_on_their_entries() {
        let w = |label: &str, from, len| super::Window { label: label.into(), from, len, via: None, note: String::new() };
        let windows = [w("s0+24", 0x10000, 0x2000), w("s0+296", 0, 1_835_008), w("s0+24", 0, 64), w("s0+24", 1 << 20, 8)];
        let held = |left: u64, host: &str| Some((left, host.to_owned()));
        let wants = [
            super::Want { label: "s0+24", address: 0xb74b00000, len: 655_360, held: held(1 << 30, "copy 1") },
            super::Want { label: "s0+168", address: 0xb48d00000, len: 16, held: None },
            super::Want { label: "s0+296", address: 0xb76c60000, len: 1_835_008, held: held(1 << 30, "copy 2") },
            super::Want { label: "s1+8", address: 0xb7749dc00, len: 7168, held: held(1 << 30, "copy 3") },
        ];
        let (copied, planned, bytes) = super::plan_copies(&wants, &windows);
        let entries: Vec<_> = copied.iter().map(|c| (c.label.as_str(), c.address, c.len, c.window, c.at, c.host.as_str())).collect();
        assert_eq!(
            entries,
            vec![
                ("s0+24", 0xb74b10000, 0x2000, Some(0x10000), Ok(0), "copy 1"),
                ("s0+24", 0xb74b00000, 64, Some(0), Ok(0x2000), "copy 1"),
                ("s0+24", 0xb74c00000, 8, Some(1 << 20), Err("window past the view's end"), "copy 1"),
                ("s0+168", 0xb48d00000, 16, None, Err("no host copy"), ""),
                ("s0+296", 0xb76c60000, 1_835_008, Some(0), Ok(0x2100), "copy 2"),
                ("s1+8", 0xb7749dc00, 4096, None, Ok(0x2100 + 1_835_008), "copy 3"),
            ]
        );
        assert_eq!(
            planned,
            vec![
                (0, 0xb74b10000, 0x2000, 0),
                (0, 0xb74b00000, 64, 0x2000),
                (2, 0xb76c60000, 1_835_008, 0x2100),
                (3, 0xb7749dc00, 4096, 0x2100 + 1_835_008),
            ]
        );
        assert_eq!(bytes, 0x2100 + 1_835_008 + 4096);
        // Nothing to copy: no readback buffer.
        let (copied, planned, bytes) = super::plan_copies(&wants[1..2], &windows);
        assert_eq!((copied.len(), planned.len(), bytes), (1, 0, 0));
        // No windows: the old path, the first bytes of each view.
        let (_, planned, _) = super::plan_copies(&wants, &[]);
        assert_eq!(planned.iter().map(|p| (p.0, p.2)).collect::<Vec<_>>(), vec![(0, 4096), (2, 4096), (3, 4096)]);
    }

    /// A window's line names its first byte from the view's start; its
    /// address is the view's plus that.
    #[test]
    fn buffer_window_lines_name_their_start() {
        let c = super::Copied {
            label: "s0+24".into(),
            address: 0xb74b10000,
            len: 4,
            window: Some(0x10000),
            at: Ok(0),
            host: "copy 195 gpu 0x1aa120000".into(),
            note: String::new(),
            title: None,
            state: String::new(),
        };
        assert_eq!(
            super::buffer_line(&c, Some(&[0xff, 0xff, 0xff, 0xff])),
            "    ~after s0+24 at 0xb74b10000 bytes 4 window +0x10000 [copy 195 gpu 0x1aa120000]: ffffffff"
        );
    }

    /// A buffer snapshot's lines read as the listing's `~raw` lines: label,
    /// title address, bytes, the copy, the words.
    #[test]
    fn buffer_snapshot_lines_name_their_copy() {
        let c = super::Copied {
            label: "s0+520".into(),
            address: 0xb5ec0ba00,
            len: 8,
            window: None,
            at: Ok(256),
            host: "copy 7 gpu 0x1000 card".into(),
            note: String::new(),
            title: None,
            state: String::new(),
        };
        let words = [0x00, 0x00, 0x80, 0x3f, 0x00, 0x00, 0xc0, 0x3f];
        assert_eq!(
            super::buffer_line(&c, Some(&words)),
            "    ~after s0+520 at 0xb5ec0ba00 bytes 8 [copy 7 gpu 0x1000 card]: 3f800000 3fc00000"
        );
        assert_eq!(super::buffer_line(&c, None), "    ~after s0+520 at 0xb5ec0ba00 bytes 8: unreadable");
        let none = super::Copied { at: Err("no host copy"), host: String::new(), ..c };
        assert_eq!(super::buffer_line(&none, None), "    ~after s0+520 at 0xb5ec0ba00 bytes 8: no host copy");
    }

    /// A window's first byte read from a word of another binding: label,
    /// byte offset, then a 32-bit shift and mask, in that order; the ped
    /// programs' pool start (word 0x54 of `s1+0`, shifted 4, masked).
    #[test]
    fn windows_through_a_word_are_parsed() {
        let (windows, refused) =
            super::parse_windows("s0+672:S1+0/0x54<<4&0x0ffffff0:0x20000,s0+264:s1+0/84:64,x:/4:8,y:s1+0/4<<32:8,z:s1+0/q:8");
        let via = |offset, shift, mask| Some(super::Via { label: "s1+0".into(), offset, shift, mask });
        assert_eq!(
            windows,
            vec![
                super::Window { label: "s0+672".into(), from: 0, len: 0x20000, via: via(0x54, 4, 0x0fff_fff0), note: String::new() },
                super::Window { label: "s0+264".into(), from: 0, len: 64, via: via(84, 0, u32::MAX), note: String::new() },
            ]
        );
        assert_eq!(refused, vec!["x:/4:8", "y:s1+0/4<<32:8", "z:s1+0/q:8"]);
        let v = via(0x54, 4, 0x0fff_fff0).unwrap();
        // A 32-bit shift: the top bits (flags) are lost, as on the card.
        assert_eq!(v.start(0x3100_8a2b), 0x008a_2b0);
        assert_eq!(super::Via { label: "a".into(), offset: 0, shift: 0, mask: u32::MAX }.start(0x1003), 0x1000);
    }

    /// Each op's windows through a word are found from the word its
    /// binding holds; one whose word is not read stays unresolved and is
    /// named as not copied, not copied from the view's start.
    #[test]
    fn windows_through_a_word_land_where_the_word_says() {
        let (windows, _) = super::parse_windows("s0+672:s1+0/0x54<<4&0x0ffffff0:0x100,s1+0:0:128,s0+264:s9+0/0:16");
        let resolved = super::resolve_windows(&windows, &mut |label, offset| {
            (label == "s1+0" && offset == 0x54).then_some(0x0100_0400)
        });
        assert_eq!(resolved[0].from, 0x4000);
        assert_eq!(resolved[0].via, None);
        assert_eq!(resolved[0].note, " from word 0x01000400 at s1+0+0x54");
        assert_eq!(resolved[1], windows[1]);
        assert!(resolved[2].via.is_some());
        let held = |host: &str| Some((1u64 << 30, host.to_owned()));
        let wants = [
            super::Want { label: "s0+672", address: 0xcc5250000, len: 52_428_800, held: held("copy 1") },
            super::Want { label: "s0+264", address: 0xcc8450000, len: 26_214_400, held: held("copy 2") },
        ];
        let (copied, planned, _) = super::plan_copies(&wants, &resolved);
        let entries: Vec<_> = copied.iter().map(|c| (c.label.as_str(), c.address, c.len, c.at)).collect();
        assert_eq!(
            entries,
            vec![("s0+672", 0xcc5254000, 0x100, Ok(0)), ("s0+264", 0xcc8450000, 16, Err("window start not read"))]
        );
        assert_eq!(planned, vec![(0, 0xcc5254000, 0x100, 0)]);
        assert_eq!(
            super::buffer_line(&copied[0], Some(&[1, 0, 0, 0])),
            "    ~after s0+672 at 0xcc5254000 bytes 256 window +0x4000 from word 0x01000400 at s1+0+0x54 [copy 1]: 00000001"
        );
    }

    /// `VICTORY_DUMP_AFTER_BUFFERS_SIZE`: only ops binding a view of one of
    /// the sizes; unset, every op.
    #[test]
    fn snapshots_are_kept_to_ops_of_a_size() {
        let sizes = super::parse_sizes("44848, 0x10,x,0");
        assert_eq!(sizes, vec![44848, 16]);
        assert!(super::binds_a_size(&sizes, [128, 44848, 0]));
        assert!(!super::binds_a_size(&sizes, [128, 44849]));
        assert!(super::binds_a_size(&[], [1]));
    }

    /// A `~title` line: title memory's words where they differ from the
    /// card's, and only the count where none do; a `~submit` line the same
    /// without the copy's state; a snapshot's head names its op, its
    /// submission and, once its list ran, its place in the run order and
    /// the frames presented then.
    #[test]
    fn title_lines_name_what_differs_from_the_card() {
        let c = super::Copied {
            label: "s1+40".into(),
            address: 0x1103430,
            len: 8,
            window: None,
            at: Ok(0),
            host: "copy 1 gpu 0x10".into(),
            note: String::new(),
            title: None,
            state: "1 pages taken at askings 3..3, 0 in part, 0 never".into(),
        };
        let state = Some(c.state.as_str());
        let card = [0, 0, 0x80, 0x3f, 1, 0, 0, 0];
        let same = super::title_line("title", &c, Some(&card), Some(&card), state);
        assert_eq!(same, "    ~title s1+40 at 0x1103430 bytes 8 differ 0 of 2 words [1 pages taken at askings 3..3, 0 in part, 0 never]");
        let other = [0, 0, 0x80, 0x3f, 2, 0, 0, 0];
        assert!(super::title_line("title", &c, Some(&other), Some(&card), state).ends_with("differ 1 of 2 words [1 pages taken at askings 3..3, 0 in part, 0 never]: 3f800000 00000002"));
        assert!(super::title_line("title", &c, None, Some(&card), state).ends_with(": unreadable [1 pages taken at askings 3..3, 0 in part, 0 never]"));
        assert_eq!(super::title_line("submit", &c, Some(&card), Some(&card), None), "    ~submit s1+40 at 0x1103430 bytes 8 differ 0 of 2 words");
        assert_eq!(super::title_line("submit", &c, Some(&other), None, None), "    ~submit s1+40 at 0x1103430 bytes 8: 3f800000 00000002");
        assert_eq!(super::title_line("submit", &c, None, None, None), "    ~submit s1+40 at 0x1103430 bytes 8: unreadable");
        assert_eq!(super::snap_place(Some(14069), 51234, None), " op 14069 submission 51234");
        assert_eq!(super::snap_place(None, 0, None), " submission 0");
        let placed = super::Placed { run: 7, presented: 644, title: Vec::new() };
        assert_eq!(super::snap_place(Some(3), 9, Some(&placed)), " op 3 submission 9 run 7 presented 644");
    }

    /// `~submit` lines are for every copied binding but the windows found
    /// through a word (pools shaders write) and those not copied.
    #[test]
    fn submit_lines_leave_out_pools_and_what_was_not_copied() {
        let c = |label: &str, at: Result<u64, &'static str>, note: &str| super::Copied {
            label: label.into(),
            address: 0x1000,
            len: 64,
            window: None,
            at,
            host: String::new(),
            note: note.into(),
            title: None,
            state: String::new(),
        };
        let copied = [
            c("s1+0", Ok(0), ""),
            c("s0+672", Ok(256), " from word 0x01000400 at s1+0+0x54"),
            c("s1+40", Err("no host copy"), ""),
            c("s1+24", Ok(512), ""),
        ];
        assert_eq!(super::submit_reads(&copied), vec![(0, 0x1000, 64), (3, 0x1000, 64)]);
        // A window found through a word on a view picked from the heap by
        // a root constant (instance records the CPU writes) gets one.
        let picked = [c("rc2.1", Ok(0), " from word 0x00004000 at s0+8+0x0"), c("s0+672", Ok(256), " from word 1")];
        assert_eq!(super::submit_reads(&picked), vec![(0, 0x1000, 64)]);
    }

    /// The argument records of named indirect draws are kept as joined
    /// ranges: records 32 bytes apart (bp3: 0xb5d1e8940, 0xb5d1e8960, ...)
    /// make one range; a dispatch's unordered access view over any byte
    /// of them is found, one beside them is not.
    #[test]
    fn argument_records_join_and_are_found_by_a_covering_view() {
        let mut fed = Vec::new();
        assert!(super::add_range(&mut fed, 0xb5d1e8960, 32, 4));
        assert!(super::add_range(&mut fed, 0xb5d1e8940, 32, 4));
        assert!(super::add_range(&mut fed, 0xb5d1e89a0, 32, 4));
        // A gap of 32 bytes (0x...980) stays a gap.
        assert_eq!(fed, vec![(0xb5d1e8940, 0xb5d1e8980), (0xb5d1e89a0, 0xb5d1e89c0)]);
        assert!(super::add_range(&mut fed, 0xb5d1e8980, 32, 4));
        assert_eq!(fed, vec![(0xb5d1e8940, 0xb5d1e89c0)]);
        // The same record again changes nothing.
        assert!(super::add_range(&mut fed, 0xb5d1e8960, 12, 4));
        assert_eq!(fed, vec![(0xb5d1e8940, 0xb5d1e89c0)]);
        // The cull pass's view: the 32 KiB argument buffer A.
        assert!(super::overlaps(&fed, 0xb5d1e6000, 0x8000));
        // Views that end where the records start, or start where they end.
        assert!(!super::overlaps(&fed, 0xb5d1e6000, 0x2940));
        assert!(!super::overlaps(&fed, 0xb5d1e89c0, 0x100));
        assert!(super::overlaps(&fed, 0xb5d1e89bf, 1));
        // A root view of unknown length counts as its first byte.
        assert!(super::overlaps(&fed, 0xb5d1e8950, 0));
        assert!(!super::overlaps(&[], 0, u64::MAX));
    }

    /// Past its most ranges, a record that joins none is not kept; one that
    /// joins a range still is; an empty one never.
    #[test]
    fn argument_ranges_stop_at_their_most() {
        let mut fed = Vec::new();
        assert!(super::add_range(&mut fed, 0x1000, 16, 2));
        assert!(super::add_range(&mut fed, 0x3000, 16, 2));
        assert!(!super::add_range(&mut fed, 0x5000, 16, 2));
        assert!(super::add_range(&mut fed, 0x1010, 16, 2));
        assert!(!super::add_range(&mut fed, 0x7000, 0, 2));
        assert!(!super::add_range(&mut fed, u64::MAX - 4, 16, 2));
        assert_eq!(fed, vec![(0x1000, 0x1020), (0x3000, 0x3010)]);
        // A range that bridges two joins them.
        assert!(super::add_range(&mut fed, 0x1020, 0x1fe0, 2));
        assert_eq!(fed, vec![(0x1000, 0x3010)]);
    }

    /// Records noted in a frame are found in it and in the next one (whose
    /// cull passes run before its draws note theirs again), and let go
    /// after that, or at once when frames were skipped.
    #[test]
    fn noted_records_live_two_frames() {
        let mut fed = super::Fed { frame: 0, now: Vec::new(), before: Vec::new() };
        assert!(fed.note(10, 0xb5d1e8940, 32));
        assert!(fed.covers(10, 0xb5d1e6000, 0x8000));
        assert!(fed.covers(11, 0xb5d1e6000, 0x8000));
        // Frame 11 notes another record: frame 12 still has it, not 10's.
        assert!(fed.note(11, 0xb5d1e8a00, 32));
        assert!(fed.covers(12, 0xb5d1e8a00, 4));
        assert!(!fed.covers(12, 0xb5d1e8940, 4));
        assert_eq!(fed.len(), 1);
        // A gap of frames lets everything go.
        assert!(!fed.covers(20, 0xb5d1e8a00, 4));
        assert_eq!(fed.len(), 0);
        // Asking for the same frame again changes nothing.
        assert!(fed.note(20, 0x1000, 16));
        assert!(fed.covers(20, 0x1000, 16) && fed.covers(20, 0x1008, 1));
    }

    /// Snapshots of feeding dispatches share the frame's room and have a
    /// share of their own, so the draws they feed (recorded later) still fit.
    #[test]
    fn feeding_dispatches_leave_room_for_the_draws() {
        use super::{AFTER_BUFFERS_FRAME as ALL, AFTER_FEEDERS_FRAME as FEED, Snap, room_for};
        assert_eq!(room_for(Snap::Feeder, 0, 0, FEED), Ok(()));
        assert_eq!(room_for(Snap::Feeder, FEED, FEED, 1), Err("feeders"));
        // A named op is not held to the feeders' share.
        assert_eq!(room_for(Snap::Named, FEED, FEED, ALL - FEED), Ok(()));
        assert_eq!(room_for(Snap::Named, FEED, FEED, ALL - FEED + 1), Err("frame"));
        assert_eq!(room_for(Snap::Feeder, ALL - 8, 0, 16), Err("frame"));
    }

    /// Float colour dumps say how their bytes map back to values.
    #[test]
    fn float_dumps_name_their_scale() {
        // R16G16B16A16_FLOAT: 2.0, 0.5, 0, 1.
        let texel = [0x00, 0x40, 0x00, 0x38, 0x00, 0x00, 0x00, 0x3c];
        let (rgba, scale) = super::scaled_rgba(10, 1, 1, 8, &texel).unwrap();
        assert_eq!(rgba[0], 255);
        assert_eq!(scale, "value = 0 + cube of (byte/255) * 2");
        let (_, scale) = super::scaled_rgba(28, 1, 1, 4, &[1, 2, 3, 4]).unwrap();
        assert_eq!(scale, "as is");
    }

    /// `VICTORY_DUMP_ALPHA`: the fourth byte of each texel as grey.
    #[test]
    fn alpha_dumps_are_grey() {
        assert_eq!(super::alpha_grey(&[1, 2, 3, 24, 9, 9, 9, 64]), vec![24, 24, 24, 255, 64, 64, 64, 255]);
        assert!(super::alpha_grey(&[]).is_empty());
    }

    /// R16G16B16A16_UNORM is integers, not half floats; 89 is 10:10:10:2,
    /// not B8G8R8A8.
    #[test]
    fn unorm16_and_xr_bias_targets_decode_as_their_formats() {
        // Red 0x8000 (a half-float -0), green 0x4000, blue 0.
        let unorm16 = [0x00, 0x80, 0x00, 0x40, 0, 0, 0xff, 0xff];
        assert_eq!(super::to_rgba(11, 1, 1, 8, &unorm16), Some(vec![255, 127, 0, 255]));
        // Red 0x3ff, green 0x1ff, blue 0, alpha 3.
        let xr = (0x3ffu32 | 0x1ff << 10 | 3 << 30).to_le_bytes();
        assert_eq!(super::to_rgba(89, 1, 1, 4, &xr), Some(vec![255, 127, 0, 255]));
        // B8G8R8A8 still swaps to RGBA.
        assert_eq!(super::to_rgba(87, 1, 1, 4, &[1, 2, 3, 4]), Some(vec![3, 2, 1, 255]));
    }

    /// A mip smaller than a block (2x2 of a BC3 texture) comes out at its
    /// own size; 8-bit colour keeps its alpha; the log's numbers.
    #[test]
    fn dumps_decode_small_mips_and_keep_alpha() {
        // BC3: alpha 200 everywhere (index 0), colour c0 = red (index 0).
        let mut block = [0u8; 16];
        block[0] = 200;
        block[8..10].copy_from_slice(&0xf800u16.to_le_bytes());
        let (rgba, how) = super::decode(78, 4, 4, 256, &block, 2, 2).unwrap();
        assert_eq!(how, "bc3 decoded");
        assert_eq!(rgba, [255, 0, 0, 200].repeat(4));
        let (mean, max, dark) = super::stats(&rgba);
        assert_eq!(mean, [255.0, 0.0, 0.0, 200.0]);
        assert_eq!(max, [255, 0, 0, 200]);
        assert_eq!(dark, 0.0);
        // R8G8B8A8 and B8G8R8A8 with their alpha; rows 8 bytes apart.
        let rows = [1, 2, 3, 4, 0, 0, 0, 0, 5, 6, 7, 8];
        assert_eq!(super::decode(28, 1, 2, 8, &rows, 1, 2).unwrap().0, vec![1, 2, 3, 4, 5, 6, 7, 8]);
        assert_eq!(super::decode(87, 1, 2, 8, &rows, 1, 2).unwrap().0, vec![3, 2, 1, 4, 7, 6, 5, 8]);
        // Black texels count as dark.
        assert_eq!(super::stats(&[0, 0, 0, 255, 9, 0, 0, 255]).2, 50.0);
    }

    #[test]
    fn shader_size_filter_takes_only_named_viewports() {
        assert!(super::size_wanted(&[], None));
        assert!(super::size_wanted(&[], Some((1024, 1024))));
        assert!(super::size_wanted(&[128], Some((128, 128))));
        assert!(super::size_wanted(&[128, 256], Some((256, 64))));
        assert!(!super::size_wanted(&[128], Some((1024, 1024))));
        assert!(!super::size_wanted(&[128], None));
    }

    /// One- and two-byte formats wider than a quarter of their pitch are
    /// dumped: their buffer is as long as their own texels need (the last
    /// row without padding), not four bytes a texel.
    #[test]
    fn narrow_texels_wider_than_a_quarter_pitch_decode() {
        // R8_UNORM 256 wide, 3 rows 256 bytes apart: 256 * 2 + 256 bytes.
        let r8: Vec<u8> = (0..256 * 3).map(|i| (i % 256) as u8).collect();
        let (rgba, how) = super::decode(61, 256, 3, 256, &r8, 256, 3).unwrap();
        assert_eq!(how, "scaled for display (value = 0 + (byte/255) * 255)");
        assert_eq!(rgba.len(), 256 * 3 * 4);
        assert_eq!(&rgba[..4], &[0, 0, 0, 255]);
        assert_eq!(&rgba[255 * 4..256 * 4], &[255, 255, 255, 255]);
        // R16_UNORM 256 wide, rows 512 bytes apart.
        let r16 = vec![0x11u8; 512 * 2 + 512];
        assert!(super::decode(56, 256, 3, 512, &r16, 256, 3).is_some());
        // R8G8_UNORM 200 wide, rows 512 bytes apart (pitch past 2 bytes a texel).
        let rg8 = vec![0x40u8; 512 * 3 + 400];
        assert!(super::decode(49, 200, 4, 512, &rg8, 200, 4).is_some());
        // A buffer short of the last row's texels is not read past.
        assert!(super::decode(61, 256, 3, 256, &r8[..256 * 3 - 1], 256, 3).is_none());
        assert!(super::decode(28, 64, 2, 256, &[0; 256 + 255], 64, 2).is_none());
        assert!(super::decode(28, 64, 2, 256, &[0; 256 + 256], 64, 2).is_some());
    }

    /// `VICTORY_CAPTURE_SHADER` takes several hashes or prefixes of 8
    /// digits or more, at most eight.
    #[test]
    fn several_shaders_trigger_a_capture() {
        let (wanted, refused) =
            super::parse_wanted(" A467D848ACE5810D,8992ac65, f9b6e272,123,xyz12345678,a467d848ace5810d00");
        assert_eq!(wanted, ["a467d848ace5810d", "8992ac65", "f9b6e272"]);
        assert_eq!(refused, ["123", "xyz12345678", "a467d848ace5810d00"]);
        assert_eq!(super::wanted_index(&wanted, "8992ac65c3b6b5eb"), Some(1));
        assert_eq!(super::wanted_index(&wanted, "0000000000000000"), None);
        let many: Vec<String> = (0..10).map(|i| format!("{i:016x}")).collect();
        let (wanted, refused) = super::parse_wanted(&many.join(","));
        assert_eq!((wanted.len(), refused.len()), (super::WANTED_MOST, 2));
        // The first bind's frame and the next are captured.
        assert!(super::covers_first(455, 455) && super::covers_first(455, 456));
        assert!(!super::covers_first(455, 454) && !super::covers_first(455, 457));
        assert!(!super::covers_first(u64::MAX, u64::MAX));
    }

    /// `VICTORY_LIST_WHOLE`: a recording's ops stay in the listing of the
    /// frame it began in across the present, within two presents.
    #[test]
    fn a_recording_stays_in_its_frame() {
        let mut frames = std::collections::HashMap::new();
        assert_eq!(super::recording_frame(&mut frames, 7, 1150), 1150);
        // The present of 1150 came; the lighting list goes on recording.
        assert_eq!(super::recording_frame(&mut frames, 7, 1151), 1150);
        // A recording begun after it is the next frame's.
        assert_eq!(super::recording_frame(&mut frames, 8, 1151), 1151);
        assert_eq!(super::recording_frame(&mut frames, 7, 1152), 1150);
        // Older than two presents: the present's count again.
        assert_eq!(super::recording_frame(&mut frames, 7, 1153), 1153);
        // No recording: the present's count.
        assert_eq!(super::recording_frame(&mut frames, 0, 1153), 1153);
        // Old recordings are let go of once there are many; recent ones stay.
        for r in 100..5000 {
            super::recording_frame(&mut frames, r, 2000);
        }
        assert!(!frames.contains_key(&7) && !frames.contains_key(&8));
        assert_eq!(frames.len(), 4900);
    }

    fn raw_f32(raw: &super::Raw) -> Vec<f32> {
        raw.bytes.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect()
    }

    /// `VICTORY_DUMP_RAW`: texels as their values, every channel.
    #[test]
    fn raw_values_of_each_kind_of_format() {
        // R16G16B16A16_FLOAT: 0.5, 1.0, 0.494 (the table's 0x3fe8), alpha 1; a pitch past the row.
        let mut rows = vec![0u8; 16 + 8];
        for (i, h) in [0x3800u16, 0x3c00, 0x37e8, 0x3c00].iter().enumerate() {
            rows[2 * i..2 * i + 2].copy_from_slice(&h.to_le_bytes());
        }
        let raw = super::raw_texels(10, 1, 1, 16, &rows).unwrap();
        assert_eq!((raw.descr, raw.channels), ("<f4", 4));
        assert_eq!(raw_f32(&raw), [0.5, 1.0, super::half(0x37e8), 1.0]);
        // R11G11B10_FLOAT: 1.0 in each channel.
        let v: u32 = 0x3c0 | 0x3c0 << 11 | 0x1e0 << 22;
        assert_eq!(raw_f32(&super::raw_texels(26, 1, 1, 4, &v.to_le_bytes()).unwrap()), [1.0, 1.0, 1.0]);
        // R10G10B10A2_UNORM: 1023, 0, 511, 3.
        let v: u32 = 1023 | 511 << 20 | 3 << 30;
        let got = raw_f32(&super::raw_texels(24, 1, 1, 4, &v.to_le_bytes()).unwrap());
        assert_eq!(got[..2], [1.0, 0.0]);
        assert!((got[2] - 511.0 / 1023.0).abs() < 1e-7 && got[3] == 1.0);
        // B8G8R8A8_UNORM comes out in RGBA order.
        assert_eq!(raw_f32(&super::raw_texels(87, 1, 1, 4, &[0, 51, 255, 255]).unwrap()), [1.0, 0.2, 0.0, 1.0]);
        // R32_UINT stays an integer; R8_SNORM clamps -128 to -1.
        let raw = super::raw_texels(42, 2, 1, 8, &[1, 0, 0, 0, 0xff, 0xff, 0xff, 0xff]).unwrap();
        assert_eq!((raw.descr, raw.bytes.as_slice()), ("<u4", &[1, 0, 0, 0, 0xff, 0xff, 0xff, 0xff][..]));
        assert_eq!(raw_f32(&super::raw_texels(63, 2, 1, 2, &[0x80, 0x7f]).unwrap()), [-1.0, 1.0]);
        // R9G9B9E5: 1.0, 0.5, 0 (exponent 16: scale 2^-8).
        let v: u32 = 256 | 128 << 9 | 16 << 27;
        assert_eq!(raw_f32(&super::raw_texels(67, 1, 1, 4, &v.to_le_bytes()).unwrap()), [1.0, 0.5, 0.0]);
        // Rows too short, a block-compressed format: none.
        assert!(super::raw_texels(10, 2, 1, 16, &rows[..15]).is_none());
        assert!(super::raw_texels(71, 4, 4, 8, &[0; 64]).is_none());
    }

    /// The `.npy` header NumPy reads: magic, version 1.0, its length, a
    /// dictionary padded to 64 bytes with a newline.
    #[test]
    fn npy_files_are_numpy_arrays() {
        let raw = super::Raw { descr: "<f4", channels: 3, bytes: vec![0; 2 * 4 * 3 * 4] };
        let file = super::npy(2, 4, &raw);
        assert_eq!(&file[..8], b"\x93NUMPY\x01\x00");
        let len = usize::from(u16::from_le_bytes([file[8], file[9]]));
        assert_eq!((10 + len) % 64, 0);
        let header = std::str::from_utf8(&file[10..10 + len]).unwrap();
        assert!(header.starts_with("{'descr': '<f4', 'fortran_order': False, 'shape': (2, 4, 3), }"));
        assert!(header.ends_with('\n'));
        assert_eq!(file.len(), 10 + len + 96);
    }
}
