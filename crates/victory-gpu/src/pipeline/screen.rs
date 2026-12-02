//! The pipeline prebuild's progress picture in the window: the title's
//! loading screen (`VICTORY_LOADING_SCREEN=1` with `VICTORY_PREBUILD=wait`:
//! before the title's first instruction, while the prebuild runs) and the
//! window of `victory prebuild --make --window` (`super::prebuild::only`).
//! A title, a progress bar, the pipelines made of all and those refused,
//! the time gone and an estimate of the time left, in the settings menu's
//! 5x7 font (`crate::menu::font`).
//!
//! How it reaches the card (`Host::present_clears`), and nothing else:
//! `ClearRenderTargetView` calls (whole, then rectangles) straight into the
//! swap chain's current back buffer, between the transitions present to
//! render target and back that a title present through the present pass
//! makes, in a list of our own that is run and waited for (no flight in
//! the air, nothing for the relay), then the swap chain's `Present`. The
//! swap chain is the one the title's presents use afterwards, made at the
//! size and format every title run's was (1920 by 1080, R8G8B8A8), so the
//! title's first present finds it as it would have made it. No texture of
//! ours, no copy, no frame-rate counter, menu, texture feedback, capture
//! or sighting, no shader, no pipeline: the caches end as without it.
//!
//! (The first window of `prebuild --make`, 2026-12-02, drew into a texture
//! of ours and presented it through `Host::present`: a copy into the back
//! buffer, the counter's clears, the texture feedback's copies, sent ahead
//! as a flight. Its clears into our texture ran (host fence 1 reached in
//! all three card runs); the present's submission (fence 2) never ended,
//! with an Xid 13 MMU fault on the card each time.)
//!
//! A picture is drawn at the start and whenever the progress changes
//! (about once a second), on a thread of its own so that a present that
//! waits never holds the prebuild or its console line. Each waits first
//! while the launcher's pause file is there (`crate::queue::hold_while_asked`),
//! as the title's presents do. Linux only: on Windows the window would need
//! a message loop of its own, and the console line is all.

#![cfg_attr(windows, allow(dead_code))]

use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

use windows::Win32::Foundation::RECT;

use super::prebuild::Progress;
use crate::menu::font;

/// The picture's size: the title's swap chain's in every title run (149
/// runs of 2026-11 and 12, both profiles).
pub(crate) const WIDTH: u32 = 1920;
pub(crate) const HEIGHT: u32 = 1080;

/// The layout is made for 960 by 540 and drawn this many times larger.
const S: i32 = 2;

pub(crate) const BACKGROUND: [f32; 4] = [0.03, 0.04, 0.08, 1.0];
const WHITE: [f32; 4] = [1.0, 1.0, 1.0, 1.0];
const GREY: [f32; 4] = [0.6, 0.62, 0.7, 1.0];
const YELLOW: [f32; 4] = [1.0, 0.9, 0.0, 1.0];
const BAR_BACK: [f32; 4] = [0.14, 0.15, 0.22, 1.0];
const BAR_FILL: [f32; 4] = [0.2, 0.72, 0.32, 1.0];

/// Rectangles a colour can take at most.
const MOST_RECTS: usize = 4000;

/// The heading, on both screens.
const HEADING: &str = "PREPARING THE GPU PIPELINES";

/// The bar's place.
const BAR: RECT = RECT {
    left: 60 * S,
    top: 220 * S,
    right: WIDTH as i32 - 60 * S,
    bottom: 262 * S,
};

/// Whose picture it is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Kind {
    /// The title's loading screen: the title starts after it.
    Title,
    /// `victory prebuild --make --window`: no title.
    Only,
}

/// The picture for `p` of `kind` on the console model `model`: each colour
/// and its rectangles, drawn in order over [`BACKGROUND`].
pub(crate) fn layout(p: &Progress, kind: Kind, model: &str) -> Vec<([f32; 4], Vec<RECT>)> {
    let clip = RECT {
        left: 0,
        top: 0,
        right: WIDTH as i32,
        bottom: HEIGHT as i32,
    };
    let text = |s: &str, x: i32, y: i32, scale: i32| {
        let mut out = Vec::new();
        font::text(s.as_bytes(), x * S, y * S, scale * S, clip, MOST_RECTS, &mut out);
        out
    };
    let mut white = text(HEADING, 60, 80, 4);
    white.extend(text(
        match kind {
            Kind::Title => "THE GAME STARTS WHEN THEY ARE MADE",
            Kind::Only => "THE GAME IS NOT STARTED",
        },
        60,
        130,
        3,
    ));
    let mut grey = text(&format!("PROFILE {model}"), 60, 170, 3);
    let filled = if p.total == 0 {
        BAR.right - BAR.left
    } else {
        ((BAR.right - BAR.left) as f64 * p.done.min(p.total) as f64 / p.total as f64) as i32
    };
    let fill = RECT {
        right: BAR.left + filled,
        ..BAR
    };
    white.extend(text(&format!("{} OF {} MADE", p.done, p.total), 60, 290, 3));
    let mut yellow = Vec::new();
    if p.refused > 0 {
        yellow.extend(text(&format!("{} REFUSED", p.refused), 560, 290, 3));
    }
    let gone = p.elapsed.as_secs();
    let line = match (p.finished, kind, p.left()) {
        (true, Kind::Title, _) => format!("DONE IN {gone} S, THE GAME IS STARTING"),
        (true, Kind::Only, _) => format!("DONE IN {gone} S, THE LIBRARY IS SAVED"),
        (false, _, Some(left)) => format!("{gone} S GONE, ABOUT {} S LEFT", left.as_secs()),
        (false, _, None) => format!("{gone} S GONE"),
    };
    white.extend(text(&line, 60, 335, 3));
    if kind == Kind::Only {
        grey.extend(text("CLOSING THIS WINDOW STOPS IT", 60, 470, 2));
    }
    let mut drawn = vec![(BAR_BACK, vec![BAR])];
    if fill.left < fill.right {
        drawn.push((BAR_FILL, vec![fill]));
    }
    drawn.extend([(WHITE, white), (GREY, grey), (YELLOW, yellow)]);
    drawn.retain(|(_, rects)| !rects.is_empty());
    drawn
}

/// What the screen's thread is told: the latest progress, and whether it
/// is the last.
#[derive(Default)]
struct Told {
    latest: Option<Progress>,
    ended: bool,
    /// Set by the thread when it has stopped.
    stopped: bool,
}

/// The window's thread, while the prebuild runs.
pub(crate) struct Screen {
    told: Arc<(Mutex<Told>, Condvar)>,
}

impl Screen {
    /// The window's thread, started with the picture of `first`; `None`
    /// where there is none (said on the console).
    pub(crate) fn start(kind: Kind, first: Progress) -> Option<Screen> {
        #[cfg(windows)]
        {
            let _ = (kind, first);
            println!("prebuild       no window on Windows: the console line only");
            None
        }
        #[cfg(not(windows))]
        {
            let told = Arc::new((
                Mutex::new(Told {
                    latest: Some(first),
                    ..Told::default()
                }),
                Condvar::new(),
            ));
            let theirs = told.clone();
            let model = crate::console::current().name().to_uppercase();
            let spawned = std::thread::Builder::new()
                .name("victory-prebuild-screen".into())
                .spawn(move || {
                    show(&theirs, kind, &model);
                    let (lock, moved) = &*theirs;
                    lock.lock().unwrap_or_else(|e| e.into_inner()).stopped = true;
                    moved.notify_all();
                });
            match spawned {
                Ok(_) => Some(Screen { told }),
                Err(e) => {
                    println!("prebuild       no window: {e}");
                    None
                }
            }
        }
    }

    /// Shows `p` at the next picture.
    pub(crate) fn show(&self, p: Progress) {
        let (lock, moved) = &*self.told;
        lock.lock().unwrap_or_else(|e| e.into_inner()).latest = Some(p);
        moved.notify_all();
    }

    /// Shows `last` and waits up to `wait` for the thread to stop; whether
    /// it did (else a present of it is still waiting).
    pub(crate) fn end(self, last: Progress, wait: Duration) -> bool {
        let (lock, moved) = &*self.told;
        let mut told = lock.lock().unwrap_or_else(|e| e.into_inner());
        told.latest = Some(last);
        told.ended = true;
        moved.notify_all();
        let (told, _) = moved
            .wait_timeout_while(told, wait, |t| !t.stopped)
            .unwrap_or_else(|e| e.into_inner());
        told.stopped
    }
}

/// The thread: a picture whenever the progress changes (about once a
/// second), the last one when told to end.
#[cfg(not(windows))]
fn show(told: &(Mutex<Told>, Condvar), kind: Kind, model: &str) {
    let Some(host) = crate::host::host() else {
        println!("prebuild       no window: no host device yet; the console line only");
        return;
    };
    let canvas = match Canvas::new(host) {
        Ok(canvas) => canvas,
        Err(e) => {
            println!("prebuild       no window: no picture to show ({e})");
            return;
        }
    };
    let (lock, moved) = told;
    let mut shown = 0u32;
    loop {
        let (p, ended) = {
            let mut t = lock.lock().unwrap_or_else(|e| e.into_inner());
            while t.latest.is_none() && !t.ended {
                t = moved.wait(t).unwrap_or_else(|e| e.into_inner());
            }
            (t.latest.take(), t.ended)
        };
        if let Some(p) = p {
            crate::queue::hold_while_asked(crate::queue::PauseSite::Present);
            if !host.present_clears(&canvas.list, canvas.view, (WIDTH, HEIGHT), &BACKGROUND, &layout(&p, kind, model)) {
                println!("prebuild       no window: nothing could be presented after {shown} pictures; the console line only");
                return;
            }
            shown += 1;
        }
        if ended {
            println!("prebuild       loading screen: {shown} pictures shown");
            return;
        }
    }
}

/// What the pictures are recorded with: a render-target view of the back
/// buffer (written before each picture) and the list.
#[cfg(not(windows))]
struct Canvas {
    _heap: windows::Win32::Graphics::Direct3D12::ID3D12DescriptorHeap,
    view: windows::Win32::Graphics::Direct3D12::D3D12_CPU_DESCRIPTOR_HANDLE,
    list: crate::host::HostList,
}

#[cfg(not(windows))]
impl Canvas {
    fn new(host: &crate::host::Host) -> windows::core::Result<Canvas> {
        use windows::Win32::Graphics::Direct3D12::*;
        // SAFETY: plain object creation.
        let heap: ID3D12DescriptorHeap = unsafe {
            host.device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
                NumDescriptors: 1,
                ..Default::default()
            })?
        };
        // SAFETY: our heap.
        let view = unsafe { heap.GetCPUDescriptorHandleForHeapStart() };
        let list = host.new_list()?;
        list.close();
        Ok(Canvas { _heap: heap, view, list })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn progress(done: usize, total: usize, refused: usize, secs: u64, finished: bool) -> Progress {
        Progress {
            done,
            total,
            refused,
            elapsed: Duration::from_secs(secs),
            finished,
        }
    }

    fn inside(r: &RECT) -> bool {
        0 <= r.left && r.left < r.right && r.right <= WIDTH as i32 && 0 <= r.top && r.top < r.bottom && r.bottom <= HEIGHT as i32
    }

    /// The bar fills as pipelines are done; refusals are shown in yellow
    /// only when there are some; every rectangle is inside the picture, on
    /// both screens, and no colour reaches the most rectangles (none cut).
    #[test]
    fn the_picture_follows_the_progress() {
        let fill = |p: &Progress| {
            layout(p, Kind::Title, "SERIES S")
                .into_iter()
                .find(|(c, _)| *c == BAR_FILL)
                .map(|(_, r)| r[0].right - r[0].left)
        };
        let width = BAR.right - BAR.left;
        assert_eq!(fill(&progress(0, 100, 0, 0, false)), None);
        assert_eq!(fill(&progress(25, 100, 0, 5, false)), Some(width / 4));
        assert_eq!(fill(&progress(100, 100, 0, 9, true)), Some(width));
        assert_eq!(fill(&progress(0, 0, 0, 0, true)), Some(width));
        for kind in [Kind::Title, Kind::Only] {
            for p in [progress(10, 2102, 0, 3, false), progress(2102, 2102, 7, 140, true), progress(0, 99999, 99999, 99999, false)] {
                let drawn = layout(&p, kind, "XBOX SERIES X");
                assert!(drawn.iter().all(|(_, rects)| !rects.is_empty() && rects.iter().all(inside)));
                assert!(drawn.iter().all(|(_, rects)| rects.len() < MOST_RECTS));
                assert_eq!(drawn.iter().any(|(c, _)| *c == YELLOW), p.refused > 0);
            }
        }
    }

    /// The picture is the title's swap chain's size (the title's first
    /// present then finds the swap chain as it would make it), and the
    /// two screens differ only in their words.
    #[test]
    fn the_screens_are_the_titles_size_and_differ_in_words_only() {
        assert_eq!((WIDTH, HEIGHT), (1920, 1080));
        let p = progress(5, 10, 0, 4, false);
        let (title, only) = (layout(&p, Kind::Title, "X"), layout(&p, Kind::Only, "X"));
        let colours = |d: &[([f32; 4], Vec<RECT>)]| d.iter().map(|(c, _)| *c).collect::<Vec<_>>();
        assert_eq!(colours(&title), colours(&only));
        let bars = |d: &[([f32; 4], Vec<RECT>)]| {
            d.iter().filter(|(c, _)| *c == BAR_BACK || *c == BAR_FILL).cloned().collect::<Vec<_>>()
        };
        assert_eq!(bars(&title), bars(&only));
        assert_ne!(title, only);
    }

    #[test]
    fn the_estimate_is_the_pace_so_far() {
        assert_eq!(progress(0, 10, 0, 4, false).left(), None);
        assert_eq!(progress(5, 10, 0, 4, false).left(), Some(Duration::from_secs(4)));
        assert_eq!(progress(1, 4, 0, 2, false).left(), Some(Duration::from_secs(6)));
        assert_eq!(progress(10, 10, 0, 4, true).left(), Some(Duration::ZERO));
    }
}
