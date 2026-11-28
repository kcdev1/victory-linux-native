//! The stale copy probe (diagnostics builds; `VICTORY_STALE_PROBE`, off by
//! default): whether host copies of title memory hold what title memory
//! holds once the tracking brought them up to date. A write the tracking
//! does not see (through another mapping of the same pages, by the kernel,
//! one that lands between the asking and the copy) leaves the copy stale,
//! and the card draws old bytes. Ported by content from vipc 8abc315b (a
//! whole refresh for a few frames from a trigger), ede4e892/97a17ce6 (its
//! wall probe: what the forced copy found changed) and klbf a63b98fd (a
//! check mode counting the writes the tracking missed).
//!
//! `VICTORY_STALE_PROBE=<frame>[+<frames>]` (4 frames by default): while
//! frames `frame` to `frame + frames - 1` are prepared (a replay's passes
//! count the same frame numbers), every refresh of a copy that trusted the
//! tracking (`Shadow::update_free`: write watch, the region table's guards,
//! the journal of askings) is followed by a full compare of the range it
//! refreshed with title memory, and each texture, at its first refresh in a
//! frame (`texture::Staging::refresh`), by title memory detiled against its
//! staging buffer. At each present in the window, per kind of copy (title
//! buffers' copies, windows, the CPU side of both kinds of copy in the
//! card's memory, textures), a line: refreshes looked at, MB compared, MB
//! the tracking copied in them, MB copied whole (memory not watched: not
//! compared), the bytes, 4 KiB pages and 64 KiB blocks that still differed,
//! those blocks by their guard now (still guarded: nothing told the
//! tracking of the write; open: written since the last asking, which the
//! next one takes; absent: noted unmapped), the differing bytes in copies
//! shaders were declared to write (these can be bytes only the GPU wrote,
//! not stale ones), and for blocks found differing at an earlier look what
//! moved since (title memory only: a title write the tracking missed, for
//! certain; the copy only: shaders or our side wrote the copy; both;
//! neither). Then a line with the copies holding the most differing bytes,
//! and after the window's last frame the totals.
//!
//! What differs is copied again (a texture detiled again) unless
//! `VICTORY_STALE_PROBE_FIX=0`: with the fix the frames in the window draw
//! from copies that hold title memory, as vipc's forced refresh did (and,
//! like it, the fix puts title memory over bytes only the GPU wrote in a
//! copy). `VICTORY_STALE_PROBE_TEXTURES=0` leaves textures out: with them,
//! every detiling hashes the bytes it detiled for the whole run (the probe
//! compares title memory with that hash first and reads the staging buffer,
//! upload memory, only when they differ). `VICTORY_STALE_PROBE_TOP` is the
//! number of copies listed (12).
//!
//! In a replay the probe runs as in the title, over the replay's memory: the
//! replay writes the capture's pages itself, each after opening its guarded
//! blocks (`replay::play`, `page`), so what it finds there is the tracking
//! failing on its own (the journal, the guards, absent blocks, the texture
//! hash taken every eighth frame and partly mapped textures read every 30)
//! or what the capture holds that the copies do not. A title write the run
//! missed is not seen in a replay: the capture recorded what the run read,
//! and its start records every page where a copy differs from title memory
//! with the copy's bytes (`Shadow::copy_only`, "bytes only the GPU wrote"),
//! so the replay's title memory holds the stale bytes too.
//!
//! Not for a capture: the probe reads title memory without noting it, so a
//! texture its fix detiles again holds bytes the capture never recorded.
//!
//! Costs nothing when off but a look at the setting per refresh; in the
//! window a compare of every refreshed byte (in cached memory) per refresh.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::{Mutex, OnceLock};

use crate::watch::PAGE;

/// The unit of the page counts: the kernel's page.
const SMALL: usize = 4096;

/// What a copy is, for the counts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Kind {
    Buffer = 0,
    Window = 1,
    CardBuffer = 2,
    CardWindow = 3,
    Texture = 4,
}

const KINDS: usize = 5;
const NAMES: [&str; KINDS] = ["buffer", "window", "card buffer", "card window", "texture"];

impl Kind {
    /// A copy of title memory: in the card's memory or not, a window or a
    /// title buffer's.
    pub(crate) fn of(card: bool, window: bool) -> Kind {
        match (card, window) {
            (false, false) => Kind::Buffer,
            (false, true) => Kind::Window,
            (true, false) => Kind::CardBuffer,
            (true, true) => Kind::CardWindow,
        }
    }
}

struct Config {
    first: u64,
    frames: u64,
    fix: bool,
    textures: bool,
    top: usize,
}

impl Config {
    fn has(&self, frame: u64) -> bool {
        frame >= self.first && frame - self.first < self.frames
    }

    fn last(&self) -> u64 {
        self.first + self.frames - 1
    }
}

/// `<frame>` or `<frame>+<frames>`.
fn parse(v: &str) -> Option<(u64, u64)> {
    let (first, frames) = match v.split_once('+') {
        Some((a, b)) => (a.trim().parse().ok()?, b.trim().parse().ok()?),
        None => (v.trim().parse().ok()?, 4),
    };
    (first > 0 && frames > 0 && first < u64::from(u32::MAX) - frames).then_some((first, frames))
}

fn config() -> Option<&'static Config> {
    static CONFIG: OnceLock<Option<Config>> = OnceLock::new();
    CONFIG
        .get_or_init(|| {
            let v = std::env::var("VICTORY_STALE_PROBE").ok()?;
            let Some((first, frames)) = parse(&v) else {
                tracing::warn!(value = %v, "VICTORY_STALE_PROBE wants <frame> or <frame>+<frames>: the probe stays off");
                return None;
            };
            let off = |name: &str| std::env::var_os(name).is_some_and(|v| v == "0");
            let top = std::env::var("VICTORY_STALE_PROBE_TOP").ok().and_then(|v| v.parse().ok()).unwrap_or(12);
            let c = Config {
                first,
                frames,
                fix: !off("VICTORY_STALE_PROBE_FIX"),
                textures: !off("VICTORY_STALE_PROBE_TEXTURES"),
                top,
            };
            tracing::info!(
                first,
                frames,
                fix = c.fix,
                textures = c.textures,
                "stale copy probe: refreshed copies and textures compared with title memory in these frames (VICTORY_STALE_PROBE)"
            );
            Some(c)
        })
        .as_ref()
}

/// The frame being prepared, as a replay's passes and the title count it.
fn prepared() -> u64 {
    (crate::queue::presented() + 1) & 0xffff_ffff
}

/// Whether refreshes are compared now.
pub(crate) fn active() -> bool {
    config().is_some_and(|c| c.has(prepared()))
}

/// Whether detilings hash what they detiled (all the run, for the probe's
/// textures).
pub(crate) fn textures_on() -> bool {
    config().is_some_and(|c| c.textures)
}

/// Whether texture refreshes are compared now.
pub(crate) fn textures_active() -> bool {
    config().is_some_and(|c| c.textures && c.has(prepared()))
}

/// A block's guard at the look (the region table's, Linux).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Guard {
    Guarded = 0,
    Open = 1,
    Absent = 2,
    /// Windows: the probe does not ask its guards.
    #[cfg_attr(not(windows), allow(dead_code))]
    Unknown = 3,
}

fn guard(address: usize) -> Guard {
    #[cfg(not(windows))]
    {
        use victory_loader::linux::watch;
        if watch::is_guarded(address) {
            Guard::Guarded
        } else if watch::is_absent(address) {
            Guard::Absent
        } else {
            Guard::Open
        }
    }
    #[cfg(windows)]
    {
        let _ = address;
        Guard::Unknown
    }
}

pub(crate) fn hash(bytes: &[u8]) -> u128 {
    let mut first = [0u8; 16];
    first.copy_from_slice(&blake3::hash(bytes).as_bytes()[..16]);
    u128::from_le_bytes(first)
}

/// A piece found differing at an earlier look (title memory's and the
/// copy's hashes then, `before`), differing again: what moved since, as an
/// index of [`Counts::again`] (title memory only, the copy only, both,
/// neither); `None` the first time.
fn again(before: Option<(u128, u128)>, title: u128, copy: u128) -> Option<usize> {
    let (t, c) = before?;
    Some(match (t != title, c != copy) {
        (true, false) => 0,
        (false, true) => 1,
        (true, true) => 2,
        (false, false) => 3,
    })
}

/// What [`differences`] finds.
#[derive(Default, Debug, PartialEq, Eq)]
pub(crate) struct Found {
    bytes: u64,
    pages: u64,
    /// Per 64 KiB block (by address) with differing bytes: its part of the
    /// range, and those bytes.
    segments: Vec<(usize, usize, u64)>,
}

impl Found {
    /// Adds the bytes and pages of `o` (its blocks are left out: a
    /// texture's staging offsets are not title memory's).
    pub(crate) fn add_counts(&mut self, o: &Found) {
        self.bytes += o.bytes;
        self.pages += o.pages;
    }
}

/// The bytes of `title` (memory from address `at` on) that `copy` does not
/// hold, the 4 KiB pages (by address) holding them, and the 64 KiB blocks.
pub(crate) fn differences(at: usize, title: &[u8], copy: &[u8]) -> Found {
    let end = at + title.len().min(copy.len());
    let mut found = Found::default();
    let mut a = at;
    while a < end {
        let b = ((a / SMALL + 1) * SMALL).min(end);
        let (t, c) = (&title[a - at..b - at], &copy[a - at..b - at]);
        if t != c {
            let n = t.iter().zip(c).filter(|(x, y)| x != y).count() as u64;
            found.bytes += n;
            found.pages += 1;
            let block = a / PAGE;
            match found.segments.last_mut() {
                Some(s) if s.0 / PAGE == block => s.2 += n,
                _ => found.segments.push(((block * PAGE).max(at), ((block + 1) * PAGE).min(end), n)),
            }
        }
        a = b;
    }
    found
}

#[cfg(not(windows))]
fn readable(at: usize, len: usize) -> bool {
    crate::host::readable(at as *const u8, len)
}

#[cfg(windows)]
fn readable(at: usize, len: usize) -> bool {
    crate::texture::committed(at as *const u8, len)
}

/// Calls `f(at, len, bytes)` for the pieces of title memory `[from, to)` in
/// order, with their bytes as they are in place, `None` where a page cannot
/// be read. Nothing else is touched: no guard, no note for a capture. False
/// (and nothing called) while the runtime changes what title memory shows.
fn in_place(from: usize, to: usize, mut f: impl FnMut(usize, usize, Option<&[u8]>)) -> bool {
    let Some(_mapped) = crate::watch::title_memory_reading_now() else {
        return false;
    };
    // SAFETY (each use): readable title memory (just checked), which stays
    // mapped while `_mapped` is held.
    let bytes = |a: usize, b: usize| unsafe { std::slice::from_raw_parts(a as *const u8, b - a) };
    if from >= to {
        return true;
    }
    if readable(from, to - from) {
        f(from, to - from, Some(bytes(from, to)));
        return true;
    }
    let mut a = from;
    while a < to {
        let b = ((a / PAGE + 1) * PAGE).min(to);
        if readable(a, b - a) {
            f(a, b - a, Some(bytes(a, b)));
        } else {
            let mut c = a;
            while c < b {
                let d = ((c / SMALL + 1) * SMALL).min(b);
                f(c, d - c, readable(c, d - c).then(|| bytes(c, d)));
                c = d;
            }
        }
        a = b;
    }
    true
}

/// Reads title memory from `at` into `out` as [`in_place`] finds it, zeros
/// where it cannot be read (as `host::copy_mapped` puts them); the bytes
/// that could not be read, or `None` while the runtime remaps.
pub(crate) fn read_quiet(at: usize, out: &mut [u8]) -> Option<usize> {
    let mut unreadable = 0;
    in_place(at, at + out.len(), |a, len, bytes| {
        let to = &mut out[a - at..a - at + len];
        match bytes {
            Some(b) => to.copy_from_slice(b),
            None => {
                to.fill(0);
                unreadable += len;
            }
        }
    })
    .then_some(unreadable)
}

/// One kind's counts over an interval.
#[derive(Default, Clone, Copy, Debug, PartialEq, Eq)]
struct Counts {
    looks: u64,
    compared: u64,
    copied: u64,
    whole: u64,
    unreadable: u64,
    skipped: u64,
    bytes: u64,
    pages: u64,
    blocks: u64,
    /// The differing blocks by [`Guard`].
    guard: [u64; 4],
    declared: u64,
    /// Blocks found differing before and again: what moved ([`again`]).
    again: [u64; 4],
    fixed: u64,
    /// Textures (only) that differed and are partly mapped.
    partial: u64,
}

impl Counts {
    fn add(&mut self, o: &Counts) {
        self.looks += o.looks;
        self.compared += o.compared;
        self.copied += o.copied;
        self.whole += o.whole;
        self.unreadable += o.unreadable;
        self.skipped += o.skipped;
        self.bytes += o.bytes;
        self.pages += o.pages;
        self.blocks += o.blocks;
        self.declared += o.declared;
        self.fixed += o.fixed;
        self.partial += o.partial;
        for i in 0..4 {
            self.guard[i] += o.guard[i];
            self.again[i] += o.again[i];
        }
    }

    fn any(&self) -> bool {
        self.looks + self.whole + self.skipped > 0
    }
}

/// A copy with differing bytes in the interval.
#[derive(Default, Debug)]
struct Top {
    kind: usize,
    start: usize,
    len: usize,
    bytes: u64,
    blocks: u64,
    first: usize,
    guard: [u64; 4],
    declared: bool,
}

#[derive(Default)]
struct State {
    interval: [Counts; KINDS],
    total: [Counts; KINDS],
    top: HashMap<(usize, u64), Top>,
    /// Per copy and piece start: the piece's end, and title memory's and
    /// the copy's hashes of it at the last look that found them differing
    /// (after the fix: title memory's for both).
    last: BTreeMap<(u64, usize), (usize, u128, u128)>,
    /// Per texture memory (start, bytes): as `last`, the copy's hash being
    /// that of the memory last detiled.
    last_textures: HashMap<(usize, usize), (u128, u128)>,
    /// The textures looked at in this frame.
    textures: HashSet<usize>,
}

static STATE: Mutex<Option<State>> = Mutex::new(None);

fn with<R>(f: impl FnOnce(&mut State) -> R) -> R {
    f(STATE.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(State::default))
}

/// A copy of title memory, as the probe tells copies apart.
pub(crate) struct Copy {
    pub(crate) kind: Kind,
    pub(crate) id: u64,
    pub(crate) start: usize,
    pub(crate) len: usize,
    /// Whether shader writes were ever declared for it.
    pub(crate) declared: bool,
}

/// After a refresh of title memory `[from, from + data.len())` that trusted
/// the tracking and copied `copied` bytes, `data` being what the copy holds
/// there now: counts what differs, and returns the pieces to copy again
/// (none without the fix).
pub(crate) fn look(c: &Copy, from: usize, data: &[u8], copied: usize) -> Vec<(usize, usize)> {
    let fix = config().is_some_and(|c| c.fix);
    with(|s| look_in(s, c, from, data, copied, fix))
}

fn look_in(s: &mut State, c: &Copy, from: usize, data: &[u8], copied: usize, fix: bool) -> Vec<(usize, usize)> {
    let to = from + data.len();
    let k = c.kind as usize;
    let mut n = Counts { looks: 1, copied: copied as u64, ..Counts::default() };
    let mut differing: Vec<(usize, usize, u64, u128, u128)> = Vec::new();
    let read = in_place(from, to, |at, len, title| {
        let Some(title) = title else {
            n.unreadable += len as u64;
            return;
        };
        n.compared += len as u64;
        let copy = &data[at - from..at - from + len];
        let found = differences(at, title, copy);
        n.bytes += found.bytes;
        n.pages += found.pages;
        for (a, b, bytes) in found.segments {
            differing.push((a, b, bytes, hash(&title[a - at..b - at]), hash(&copy[a - at..b - at])));
        }
    });
    if !read {
        s.interval[k].skipped += 1;
        return Vec::new();
    }
    // Pieces of this copy found differing before that hold title memory now.
    if s.last.range((c.id, from)..(c.id, to)).next().is_some() {
        let now: HashSet<usize> = differing.iter().map(|d| d.0).collect();
        let gone: Vec<(u64, usize)> =
            s.last.range((c.id, from)..(c.id, to)).map(|(&key, _)| key).filter(|key| !now.contains(&key.1)).collect();
        for key in gone {
            s.last.remove(&key);
        }
    }
    let mut fixes: Vec<(usize, usize)> = Vec::new();
    if !differing.is_empty() {
        let top = s.top.entry((k, c.id)).or_insert_with(|| Top {
            kind: k,
            start: c.start,
            len: c.len,
            first: usize::MAX,
            ..Top::default()
        });
        top.declared |= c.declared;
        for (a, b, bytes, title, copy) in differing {
            n.blocks += 1;
            let g = guard(a) as usize;
            n.guard[g] += 1;
            if c.declared {
                n.declared += bytes;
            }
            let before = s.last.get(&(c.id, a)).filter(|e| e.0 == b).map(|e| (e.1, e.2));
            if let Some(i) = again(before, title, copy) {
                n.again[i] += 1;
            }
            s.last.insert((c.id, a), (b, title, if fix { title } else { copy }));
            top.bytes += bytes;
            top.blocks += 1;
            top.first = top.first.min(a);
            top.guard[g] += 1;
            if fix {
                match fixes.last_mut() {
                    Some(f) if f.1 == a => f.1 = b,
                    _ => fixes.push((a, b)),
                }
            }
        }
    }
    s.interval[k].add(&n);
    fixes
}

/// The fix copied `bytes` of a copy of kind `kind` again.
pub(crate) fn fixed(kind: Kind, bytes: usize) {
    with(|s| s.interval[kind as usize].fixed += bytes as u64);
}

/// A refresh in the window copied `bytes` whole (memory not watched).
pub(crate) fn whole(kind: Kind, bytes: usize) {
    with(|s| s.interval[kind as usize].whole += bytes as u64);
}

/// Whether texture `key` (its staging state) is still to be looked at in
/// this frame; notes it looked at.
pub(crate) fn texture_first(key: usize) -> bool {
    with(|s| s.textures.insert(key))
}

/// A texture that could not be looked at (title memory being remapped).
pub(crate) fn texture_skipped() {
    with(|s| s.interval[Kind::Texture as usize].skipped += 1);
}

/// A look at a texture after its refresh.
pub(crate) struct TextureLook {
    /// Its title memory.
    pub(crate) start: usize,
    pub(crate) size: usize,
    /// Bytes of it that could not be read.
    pub(crate) unreadable: usize,
    /// The hashes of title memory now and of what was last detiled.
    pub(crate) title: u128,
    pub(crate) copy: Option<u128>,
    /// What differs between title memory detiled and the staging buffer
    /// (staging offsets).
    pub(crate) found: Found,
}

/// Counts a texture's look; whether to detile it again (the fix).
pub(crate) fn texture(t: TextureLook) -> bool {
    let fix = config().is_some_and(|c| c.fix);
    with(|s| texture_in(s, t, fix))
}

fn texture_in(s: &mut State, t: TextureLook, fix: bool) -> bool {
    let k = Kind::Texture as usize;
    let mut n = Counts {
        looks: 1,
        compared: (t.size - t.unreadable) as u64,
        unreadable: t.unreadable as u64,
        bytes: t.found.bytes,
        pages: t.found.pages,
        ..Counts::default()
    };
    let key = (t.start, t.size);
    if t.found.bytes == 0 {
        s.last_textures.remove(&key);
        s.interval[k].add(&n);
        return false;
    }
    let copy = t.copy.unwrap_or(0);
    let mut g = [0u64; 4];
    for block in t.start / PAGE..(t.start + t.size).div_ceil(PAGE) {
        g[guard(block * PAGE) as usize] += 1;
    }
    n.blocks = g.iter().sum();
    n.guard = g;
    n.partial = u64::from(t.unreadable > 0);
    if let Some(i) = again(s.last_textures.get(&key).copied(), t.title, copy) {
        n.again[i] += 1;
    }
    s.last_textures.insert(key, (t.title, if fix { t.title } else { copy }));
    let top = s.top.entry((k, t.start as u64)).or_insert_with(|| Top {
        kind: k,
        start: t.start,
        len: t.size,
        first: t.start,
        ..Top::default()
    });
    top.bytes += t.found.bytes;
    top.blocks += n.blocks;
    for i in 0..4 {
        top.guard[i] += g[i];
    }
    // Memory partly unmapped is not detiled again: its zeros would go over
    // what the staging buffer kept of it.
    let fix = fix && t.unreadable == 0;
    if fix {
        n.fixed = t.size as u64;
    }
    s.interval[k].add(&n);
    fix
}

fn mb(bytes: u64) -> String {
    format!("{:.1}", bytes as f64 / (1 << 20) as f64)
}

fn line(frame: u64, pass: u64, kind: usize, n: &Counts, what: &str) {
    tracing::info!(
        frame,
        pass,
        kind = NAMES[kind],
        looks = n.looks,
        compared_mb = %mb(n.compared),
        tracking_copied_mb = %mb(n.copied),
        whole_mb = %mb(n.whole),
        unreadable_mb = %mb(n.unreadable),
        skipped = n.skipped,
        differing_bytes = n.bytes,
        differing_pages = n.pages,
        differing_blocks = n.blocks,
        blocks_guarded = n.guard[0],
        blocks_open = n.guard[1],
        blocks_absent = n.guard[2],
        bytes_in_declared_copies = n.declared,
        again_title_moved = n.again[0],
        again_copy_moved = n.again[1],
        again_both_moved = n.again[2],
        again_unmoved = n.again[3],
        partly_mapped = n.partial,
        fixed_mb = %mb(n.fixed),
        "{what}"
    );
}

/// The copies with the most differing bytes, most first.
fn top_text(top: &HashMap<(usize, u64), Top>, most: usize) -> String {
    let mut all: Vec<&Top> = top.values().collect();
    all.sort_by_key(|t| (std::cmp::Reverse(t.bytes), t.start));
    all.iter()
        .take(most)
        .map(|t| {
            format!(
                "{} {:#x}+{:#x}: {} bytes in {} blocks from {:#x} (guarded {}, open {}, absent {}){}",
                NAMES[t.kind],
                t.start,
                t.len,
                t.bytes,
                t.blocks,
                t.first,
                t.guard[0],
                t.guard[1],
                t.guard[2],
                if t.declared { ", shader writes declared" } else { "" }
            )
        })
        .collect::<Vec<_>>()
        .join("; ")
}

/// At the present of `frame` (a replay's later passes count from
/// `pass << 32`): the lines of the interval since the last present, if it
/// lies in the window, and after the window's last frame the totals.
pub(crate) fn presented(frame: u64) {
    let Some(c) = config() else {
        return;
    };
    let (f, pass) = (frame & 0xffff_ffff, frame >> 32);
    if !c.has(f) {
        return;
    }
    with(|s| {
        for k in 0..KINDS {
            let n = s.interval[k];
            if n.any() {
                line(f, pass, k, &n, "stale copy probe: this frame's refreshes compared with title memory");
            }
            s.total[k].add(&n);
        }
        if !s.top.is_empty() {
            tracing::info!(
                frame = f,
                pass,
                copies = s.top.len(),
                most = %top_text(&s.top, c.top),
                "stale copy probe: the copies with the most bytes that differed from title memory after their refresh"
            );
        }
        s.interval = Default::default();
        s.top.clear();
        s.textures.clear();
        if f == c.last() {
            for k in 0..KINDS {
                let n = s.total[k];
                if n.any() {
                    line(f, pass, k, &n, "stale copy probe: totals over the frames");
                }
            }
            s.total = Default::default();
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_setting_names_a_frame_and_a_count() {
        assert_eq!(parse("1291"), Some((1291, 4)));
        assert_eq!(parse("1290+2"), Some((1290, 2)));
        assert_eq!(parse(" 700 + 8 "), Some((700, 8)));
        assert_eq!(parse("0"), None);
        assert_eq!(parse("12+0"), None);
        assert_eq!(parse("on"), None);
        let c = Config { first: 1290, frames: 2, fix: true, textures: true, top: 4 };
        assert!(!c.has(1289) && c.has(1290) && c.has(1291) && !c.has(1292));
        assert_eq!(c.last(), 1291);
    }

    #[test]
    fn kinds_follow_the_copy() {
        assert_eq!(Kind::of(false, false), Kind::Buffer);
        assert_eq!(Kind::of(false, true), Kind::Window);
        assert_eq!(Kind::of(true, false), Kind::CardBuffer);
        assert_eq!(Kind::of(true, true), Kind::CardWindow);
    }

    #[test]
    fn differences_count_bytes_pages_and_blocks_by_address() {
        // From 100 bytes before a 64 KiB line, two blocks and a bit.
        let at = 3 * PAGE - 100;
        let len = 2 * PAGE + 300;
        let title: Vec<u8> = (0..len).map(|i| (i % 251) as u8).collect();
        let mut copy = title.clone();
        assert_eq!(differences(at, &title, &copy), Found::default());
        // One byte in the first (partial) block, two in one 4 KiB page of
        // the second, one in another page of it, one in the last block.
        for off in [10, 100 + 5, 100 + 6, 100 + 3 * SMALL, len - 1] {
            copy[off] ^= 1;
        }
        let found = differences(at, &title, &copy);
        assert_eq!(found.bytes, 5);
        assert_eq!(found.pages, 4);
        assert_eq!(
            found.segments,
            vec![(at, 3 * PAGE, 1), (3 * PAGE, 4 * PAGE, 3), (5 * PAGE, at + len, 1)]
        );
    }

    #[test]
    fn what_moved_since_the_last_look() {
        assert_eq!(again(None, 1, 2), None);
        assert_eq!(again(Some((1, 2)), 3, 2), Some(0), "title memory moved: a missed write");
        assert_eq!(again(Some((1, 2)), 1, 4), Some(1), "the copy moved");
        assert_eq!(again(Some((1, 2)), 5, 6), Some(2));
        assert_eq!(again(Some((1, 2)), 1, 2), Some(3));
    }

    fn copy(id: u64, start: usize, len: usize) -> Copy {
        Copy { kind: Kind::Window, id, start, len, declared: false }
    }

    #[test]
    fn a_look_counts_what_differs_and_hands_out_the_blocks_to_copy_again() {
        // "Title memory" of our own, two 64 KiB blocks on a line.
        let mut memory = vec![0u8; 3 * PAGE];
        let base = (memory.as_ptr() as usize).div_ceil(PAGE) * PAGE;
        let off = base - memory.as_ptr() as usize;
        let title = &mut memory[off..off + 2 * PAGE];
        title.iter_mut().enumerate().for_each(|(i, b)| *b = (i % 7) as u8);
        let mut data = title.to_vec();
        data[5] ^= 0xff;
        data[PAGE + 9] ^= 0xff;
        data[PAGE + 10] ^= 0xff;
        let mut s = State::default();
        let c = copy(7, base, 2 * PAGE);
        let fixes = look_in(&mut s, &c, base, &data, 64, true);
        assert_eq!(fixes, vec![(base, base + 2 * PAGE)], "adjacent blocks are one copy");
        let n = s.interval[Kind::Window as usize];
        assert_eq!((n.looks, n.compared, n.copied), (1, 2 * PAGE as u64, 64));
        assert_eq!((n.bytes, n.pages, n.blocks), (3, 2, 2));
        assert_eq!(n.again, [0; 4], "first sighting");
        assert_eq!(s.top[&(Kind::Window as usize, 7)].bytes, 3);
        // As the fix would: the copy takes title memory; then the title
        // writes the first block and the tracking does not copy it.
        data.copy_from_slice(&memory[off..off + 2 * PAGE]);
        memory[off + 20] ^= 0x55;
        let fixes = look_in(&mut s, &c, base, &data, 0, true);
        assert_eq!(fixes, vec![(base, base + PAGE)]);
        let n = s.interval[Kind::Window as usize];
        assert_eq!(n.again, [1, 0, 0, 0], "title memory moved, the copy did not");
        // The second block held title memory at the second look: forgotten.
        assert_eq!(s.last.len(), 1);
        // Without the fix: the copy keeps its bytes and the next look finds
        // neither side moved.
        let mut s2 = State::default();
        look_in(&mut s2, &c, base, &data, 0, false);
        assert!(look_in(&mut s2, &c, base, &data, 0, false).is_empty());
        assert_eq!(s2.interval[Kind::Window as usize].again, [0, 0, 0, 1]);
    }

    /// Region table memory, guarded by an asking: a block the title wrote
    /// since is open, one nothing wrote stays guarded (here its copy holds
    /// other bytes, as a write the guards did not see would leave it).
    #[cfg(not(windows))]
    #[test]
    fn differing_blocks_are_told_apart_by_their_guard() {
        use victory_loader::linux::vm;
        victory_loader::linux::signals::install();
        let base = vm::alloc(0, 2 * PAGE, vm::MEM_RESERVE | vm::MEM_COMMIT, vm::PAGE_READWRITE, vm::PAGE).unwrap();
        crate::watch::writes(base, base + 2 * PAGE, true).expect("table memory is guarded");
        assert!(victory_loader::linux::watch::is_guarded(base));
        // SAFETY: committed read-write memory; the handler takes the write.
        unsafe { ((base + PAGE + 8) as *mut u8).write_volatile(1) };
        let mut data = vec![0u8; 2 * PAGE];
        data[3] = 9;
        let mut s = State::default();
        let fixes = look_in(&mut s, &copy(1, base, 2 * PAGE), base, &data, 0, false);
        assert!(fixes.is_empty(), "no fix asked for");
        let n = s.interval[Kind::Window as usize];
        assert_eq!((n.bytes, n.blocks), (2, 2));
        assert_eq!(n.guard, [1, 1, 0, 0], "block 0 guarded, block 1 open");
        vm::free(base, 0, vm::MEM_RELEASE).unwrap();
    }

    #[test]
    fn a_texture_look_counts_its_blocks_once_and_asks_for_a_detile() {
        let mut s = State::default();
        let look = |found: Found| TextureLook {
            start: 4 * PAGE + 16,
            size: 2 * PAGE,
            unreadable: 0,
            title: 9,
            copy: Some(8),
            found,
        };
        assert!(!texture_in(&mut s, look(Found::default()), true));
        let found = Found { bytes: 40, pages: 1, segments: Vec::new() };
        assert!(texture_in(&mut s, look(found), true));
        let n = s.interval[Kind::Texture as usize];
        assert_eq!((n.looks, n.bytes, n.blocks), (2, 40, 3));
        assert_eq!(n.fixed, 2 * PAGE as u64);
        let text = top_text(&s.top, 4);
        assert!(text.starts_with("texture 0x40010+0x20000: 40 bytes in 3 blocks"), "{text}");
    }

    #[test]
    fn totals_add_up() {
        let mut a = Counts { looks: 1, bytes: 3, guard: [1, 0, 2, 0], again: [0, 1, 0, 0], ..Counts::default() };
        let b = Counts { looks: 2, bytes: 4, guard: [0, 1, 0, 0], again: [1, 0, 0, 1], ..Counts::default() };
        a.add(&b);
        assert_eq!((a.looks, a.bytes, a.guard, a.again), (3, 7, [1, 1, 2, 0], [1, 1, 0, 1]));
        assert!(a.any() && !Counts::default().any());
    }
}
