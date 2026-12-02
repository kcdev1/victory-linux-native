//! A frame-rate counter drawn into the presented picture, at the top left:
//! "8.0 fps  125 ms" in yellow with a thick black outline, the rate and
//! frame time over the last second, renewed four times a second.
//!
//! It is drawn on the GPU into the swap chain's back buffer, after the
//! title's picture is copied there and before the present
//! (`Host::present`), so it shows in the window on Linux (Wayland has no
//! layered windows to put over ours) as on Windows. The title's own images
//! are never touched, so saved frames (`crate::capture`, the replay's
//! `frame-<n>.png`, which read the title's presented texture) never hold
//! it.
//!
//! No shader: the host has no HLSL compiler on Linux (`crate::ambient`
//! gets by with a clear for the same reason). The text is a built-in 5x7
//! bitmap font (`crate::menu::font`) scaled to some 4% of the window's
//! height, each run of lit font pixels one rectangle; two
//! `ClearRenderTargetView` calls with those rectangles draw it: the
//! rectangles grown by the outline's width in black, then the font's own
//! in yellow. The rectangles are made again only when the text or the size
//! changes, in vectors kept from the start (no allocation a frame).
//!
//! The settings menu (`crate::menu`, F1) is drawn here too, under the
//! counter, the same way: a box, the cursor's bar and its text in white,
//! laid out only when it changes and only while it is open.
//!
//! `VICTORY_FPS_OVERLAY=0` leaves the counter out at the start; the menu
//! turns it on and off at once ([`COUNTER_ON`]). In builds with
//! diagnostics, `VICTORY_FPS_OVERLAY_SHOT=<frame>[,<frame>...]` (with
//! `VICTORY_CAPTURE=<folder>`) saves those frames' back buffers, counter
//! and menu included, as `window-<frame>.png` (half size), to see the
//! picture as shown.

use std::fmt::Write as _;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D12::*;
use windows::core::Interface as _;

#[cfg(test)]
use crate::menu::font::GLYPH_WIDTH;
use crate::menu::font::{ADVANCE, GLYPH_HEIGHT, glyph, runs};

/// Whether the counter is drawn now: `VICTORY_FPS_OVERLAY` at the start,
/// then the settings menu's FRAME-RATE COUNTER.
pub(crate) static COUNTER_ON: AtomicBool = AtomicBool::new(true);

/// Whether the counter is drawn: unless `VICTORY_FPS_OVERLAY=0`.
fn wanted() -> bool {
    wanted_from(std::env::var("VICTORY_FPS_OVERLAY").ok().as_deref())
}

fn wanted_from(value: Option<&str>) -> bool {
    value.is_none_or(|v| v.trim() != "0")
}

/// Whether `frame`'s back buffer is saved with the counter
/// (`VICTORY_FPS_OVERLAY_SHOT`: a frame, or several comma-separated).
#[cfg(feature = "diagnostics")]
pub(crate) fn shot(frame: u64) -> bool {
    static SHOT: std::sync::OnceLock<Vec<u64>> = std::sync::OnceLock::new();
    SHOT.get_or_init(|| shots(std::env::var("VICTORY_FPS_OVERLAY_SHOT").ok().as_deref()))
        .contains(&frame)
}

/// Show the present number so a window recording can be joined to the
/// corresponding command listing without forcing a synchronous readback.
#[cfg(feature = "diagnostics")]
fn frame_number() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_FPS_OVERLAY_FRAME").is_some_and(|value| value == "1"))
}

#[cfg(feature = "diagnostics")]
fn shots(value: Option<&str>) -> Vec<u64> {
    value
        .unwrap_or_default()
        .split(',')
        .filter_map(|f| f.trim().parse().ok())
        .collect()
}

/// Characters drawn at most; the text is cut there.
const MAX_CHARS: usize = 24;
/// Rectangles one colour can need: a glyph row has at most three runs.
const MAX_RECTS: usize = MAX_CHARS * GLYPH_HEIGHT as usize * 3;

/// Sizes in pixels for a back buffer `height` tall: a font pixel (the
/// glyphs some 4% of the height: 6 at 1080, 42 pixels tall), the outline
/// and the margin from the corner.
fn metrics(height: u32) -> (i32, i32, i32) {
    let scale = ((height + 87) / 175).max(1) as i32;
    let outline = ((scale * 2 + 2) / 3).max(1);
    (scale, outline, scale * 2 + outline)
}

/// The rectangles that draw `text` on a `width` by `height` back buffer:
/// the font's own (`fill`) and the outline's (`outline`, the same grown by
/// its width), clipped to the buffer. The vectors are cleared first and
/// never grow past [`MAX_RECTS`].
fn layout(text: &[u8], width: u32, height: u32, fill: &mut Vec<RECT>, outline: &mut Vec<RECT>) {
    fill.clear();
    outline.clear();
    let (scale, grow, margin) = metrics(height);
    let (w, h) = (width.min(i32::MAX as u32) as i32, height.min(i32::MAX as u32) as i32);
    let clip = |r: RECT| {
        let r = RECT {
            left: r.left.clamp(0, w),
            top: r.top.clamp(0, h),
            right: r.right.clamp(0, w),
            bottom: r.bottom.clamp(0, h),
        };
        (r.left < r.right && r.top < r.bottom).then_some(r)
    };
    for (i, &c) in text.iter().take(MAX_CHARS).enumerate() {
        let x0 = margin + i as i32 * ADVANCE * scale;
        if x0 >= w {
            break;
        }
        for (y, &row) in glyph(c).iter().enumerate() {
            let top = margin + y as i32 * scale;
            for (from, to) in runs(row) {
                let r = RECT {
                    left: x0 + from * scale,
                    top,
                    right: x0 + to * scale,
                    bottom: top + scale,
                };
                let grown = RECT {
                    left: r.left - grow,
                    top: r.top - grow,
                    right: r.right + grow,
                    bottom: r.bottom + grow,
                };
                if fill.len() < MAX_RECTS
                    && let Some(r) = clip(r)
                {
                    fill.push(r);
                }
                if outline.len() < MAX_RECTS
                    && let Some(r) = clip(grown)
                {
                    outline.push(r);
                }
            }
        }
    }
}

/// Time a sample of the rate spans at least; the text is renewed when one
/// ends.
const SAMPLE: Duration = Duration::from_millis(250);
/// Samples the rate is averaged over (a second).
const SAMPLES: usize = 4;

/// The frame rate over the last few samples, from the presents' times.
#[derive(Default)]
struct Rate {
    /// When the sample under way began (the first present, then the
    /// present that ended the last sample).
    since: Option<Instant>,
    /// Presents since then.
    frames: u32,
    /// The last samples: frames and seconds.
    samples: [(u32, f64); SAMPLES],
    /// Samples held (up to [`SAMPLES`]) and where the next goes.
    held: usize,
    next: usize,
}

impl Rate {
    /// Counts a present at `now`; whether a sample ended (the rate
    /// changed).
    fn frame(&mut self, now: Instant) -> bool {
        let Some(since) = self.since else {
            self.since = Some(now);
            return false;
        };
        self.frames += 1;
        let span = now.saturating_duration_since(since);
        if span < SAMPLE {
            return false;
        }
        self.samples[self.next] = (self.frames, span.as_secs_f64());
        self.next = (self.next + 1) % SAMPLES;
        self.held = (self.held + 1).min(SAMPLES);
        (self.since, self.frames) = (Some(now), 0);
        true
    }

    /// Frames a second and milliseconds a frame over the samples held.
    fn value(&self) -> Option<(f64, f64)> {
        let (frames, seconds) = self.samples[..self.held]
            .iter()
            .fold((0u32, 0.0), |(f, s), &(sf, ss)| (f + sf, s + ss));
        (frames > 0 && seconds > 0.0).then(|| {
            let frames = f64::from(frames);
            (frames / seconds, seconds * 1000.0 / frames)
        })
    }
}

/// The counter's text for `value` (frames a second, ms a frame), into
/// `out`: "8.0 fps  125 ms", or "-- fps" before the first sample.
fn text(value: Option<(f64, f64)>, out: &mut String) {
    out.clear();
    match value {
        Some((fps, ms)) => {
            let _ = write!(out, "{:.1} fps  {:.0} ms", fps.min(9999.9), ms.min(99999.0));
        }
        None => out.push_str("-- fps"),
    }
}

const YELLOW: [f32; 4] = [1.0, 0.9, 0.0, 1.0];
const BLACK: [f32; 4] = [0.0, 0.0, 0.0, 1.0];
/// The menu's box, the cursor's bar and its text.
const MENU_BOX: [f32; 4] = [0.02, 0.02, 0.05, 1.0];
const MENU_BAR: [f32; 4] = [0.15, 0.2, 0.45, 1.0];
const WHITE: [f32; 4] = [1.0, 1.0, 1.0, 1.0];
/// Back buffers given views at most (the swap chain has two).
const VIEWS: usize = 4;

/// The settings menu's rectangles and what they were laid out for.
struct MenuDrawing {
    lines: Vec<String>,
    boxes: [RECT; 2],
    text: Vec<RECT>,
    /// The menu's generation, the counter text's and the size.
    laid: Option<(u64, u64, u32, u32)>,
    /// The most rectangles the text took, for the log.
    most: usize,
}

/// The counter and the settings menu of one swap chain: the rate, text and
/// rectangles, and render-target views of the back buffers, made once.
pub(crate) struct Overlay {
    heap: ID3D12DescriptorHeap,
    step: usize,
    /// The back buffer whose view each slot holds (its pointer; 0: none).
    views: [usize; VIEWS],
    rate: Rate,
    text: String,
    /// Bumped whenever `text` changes.
    text_generation: u64,
    fill: Vec<RECT>,
    outline: Vec<RECT>,
    /// The size and text the rectangles were laid out for.
    laid: Option<(u32, u32)>,
    /// Made the first time the menu opens.
    menu: Option<MenuDrawing>,
    /// Back buffers that cannot be render targets: not drawn.
    refused: bool,
}

// SAFETY: D3D12 objects are free-threaded; the rest is plain data.
unsafe impl Send for Overlay {}

impl Overlay {
    /// The counter and the menu, unless both are left out
    /// (`VICTORY_FPS_OVERLAY=0` and `VICTORY_MENU=0`) or no descriptor heap
    /// could be made.
    pub(crate) fn new(device: &ID3D12Device) -> Option<Overlay> {
        let counter = wanted();
        let menu = crate::menu::enabled();
        if !counter {
            tracing::info!("no frame-rate counter (VICTORY_FPS_OVERLAY=0)");
        }
        if !counter && !menu {
            return None;
        }
        // SAFETY: plain creation and queries.
        let made = unsafe {
            device
                .CreateDescriptorHeap::<ID3D12DescriptorHeap>(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
                    NumDescriptors: VIEWS as u32,
                    ..Default::default()
                })
                .map(|heap| (heap, device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV)))
        };
        let (heap, step) = made
            .inspect_err(|e| tracing::warn!(error = %e, "no frame-rate counter or settings menu: no descriptor heap"))
            .ok()?;
        if counter {
            tracing::info!("frame-rate counter drawn at the window's top left (VICTORY_FPS_OVERLAY=0 leaves it out)");
        }
        // The menu's own reading of the switch, unless the menu is left out.
        if !menu {
            COUNTER_ON.store(counter, Ordering::Relaxed);
        }
        let mut text = String::with_capacity(64);
        self::text(None, &mut text);
        Some(Overlay {
            heap,
            step: step as usize,
            views: [0; VIEWS],
            rate: Rate::default(),
            text,
            text_generation: 0,
            fill: Vec::with_capacity(MAX_RECTS),
            outline: Vec::with_capacity(MAX_RECTS),
            laid: None,
            menu: None,
            refused: false,
        })
    }

    /// Counts a present at `now`.
    pub(crate) fn frame(&mut self, now: Instant, _presented: u64) {
        let new_rate = self.rate.frame(now);
        #[cfg(feature = "diagnostics")]
        let show_number = frame_number();
        #[cfg(not(feature = "diagnostics"))]
        let show_number = false;
        if new_rate || show_number {
            text(self.rate.value(), &mut self.text);
            if show_number {
                let _ = write!(self.text, "  f{_presented}");
            }
            self.text_generation += 1;
            self.laid = None;
        }
    }

    /// Whether anything is to be drawn this frame: the counter is on or
    /// the menu open (two atomic loads).
    pub(crate) fn showing(&self) -> bool {
        COUNTER_ON.load(Ordering::Relaxed) || crate::menu::is_open()
    }

    /// The back buffers were made again (another size or format): their
    /// views go.
    pub(crate) fn forget_views(&mut self) {
        self.views = [0; VIEWS];
        self.laid = None;
    }

    /// Whether the counter can be drawn into `back`: it can be a render
    /// target.
    pub(crate) fn drawable(&mut self, back: &ID3D12Resource) -> bool {
        if self.refused {
            return false;
        }
        // SAFETY: a live resource.
        let flags = unsafe { back.GetDesc() }.Flags;
        if flags.0 & D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET.0 == 0 {
            tracing::warn!(flags = flags.0, "no frame-rate counter or settings menu: the back buffers cannot be render targets");
            self.refused = true;
            return false;
        }
        true
    }

    /// Lays the menu out for a `width` by `height` back buffer if it
    /// changed since; the drawing.
    fn menu_drawing(&mut self, width: u32, height: u32) -> &MenuDrawing {
        let key = (crate::menu::generation(), self.text_generation, width, height);
        let drawing = self.menu.get_or_insert_with(|| MenuDrawing {
            lines: Vec::with_capacity(crate::menu::LINES),
            boxes: [RECT::default(); 2],
            text: Vec::with_capacity(crate::menu::MOST_RECTS),
            laid: None,
            most: 0,
        });
        if drawing.laid != Some(key) {
            let status = format!("{width}X{height}, {}", self.text);
            let cursor = crate::menu::lines(&status, &mut drawing.lines);
            crate::menu::layout(&drawing.lines, cursor, width, height, &mut drawing.boxes, &mut drawing.text);
            drawing.laid = Some(key);
            if drawing.text.len() > drawing.most {
                drawing.most = drawing.text.len();
                tracing::info!(rectangles = drawing.most, width, height, "settings menu: the most rectangles its text took so far");
            }
        }
        drawing
    }

    /// Records the menu (while open) and the counter (while on) over
    /// `back`, back buffer `index` of a `width` by `height` swap chain, in
    /// `list`; `back` is in the render-target state and stays in it.
    ///
    /// # Safety
    /// `list` is open and `back` is a live back buffer of that swap chain.
    pub(crate) unsafe fn draw(
        &mut self,
        device: &ID3D12Device,
        list: &ID3D12GraphicsCommandList,
        back: &ID3D12Resource,
        index: u32,
        width: u32,
        height: u32,
    ) {
        let counter = COUNTER_ON.load(Ordering::Relaxed);
        if counter && self.laid != Some((width, height)) {
            layout(self.text.as_bytes(), width, height, &mut self.fill, &mut self.outline);
            self.laid = Some((width, height));
        }
        let slot = index as usize % VIEWS;
        // SAFETY: our heap, a slot of it; a live back buffer. Render-target
        // views are read when a command is recorded, so a slot is
        // rewritten freely.
        let view = unsafe {
            let view = D3D12_CPU_DESCRIPTOR_HANDLE {
                ptr: self.heap.GetCPUDescriptorHandleForHeapStart().ptr + slot * self.step,
            };
            let raw = back.as_raw() as usize;
            if self.views[slot] != raw {
                device.CreateRenderTargetView(back, None, view);
                self.views[slot] = raw;
            }
            view
        };
        if crate::menu::is_open() {
            let drawing = self.menu_drawing(width, height);
            // SAFETY: as above; rectangles inside the buffer.
            unsafe {
                list.ClearRenderTargetView(view, &MENU_BOX, Some(&drawing.boxes[..1]));
                list.ClearRenderTargetView(view, &MENU_BAR, Some(&drawing.boxes[1..]));
                if !drawing.text.is_empty() {
                    list.ClearRenderTargetView(view, &WHITE, Some(&drawing.text));
                }
            }
        }
        if counter {
            // SAFETY: as above.
            unsafe {
                if !self.outline.is_empty() {
                    list.ClearRenderTargetView(view, &BLACK, Some(&self.outline));
                }
                if !self.fill.is_empty() {
                    list.ClearRenderTargetView(view, &YELLOW, Some(&self.fill));
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(feature = "diagnostics")]
    #[test]
    fn window_shots_are_one_frame_or_a_list() {
        assert_eq!(shots(Some("512")), [512]);
        assert_eq!(shots(Some("256, 512,896")), [256, 512, 896]);
        assert_eq!(shots(Some("x,7")), [7]);
        assert!(shots(None).is_empty());
    }

    fn shown(fill: &[RECT], x: i32, y: i32) -> bool {
        fill.iter().any(|r| r.left <= x && x < r.right && r.top <= y && y < r.bottom)
    }

    #[test]
    fn on_unless_zero() {
        assert!(wanted_from(None));
        assert!(wanted_from(Some("1")));
        assert!(wanted_from(Some("")));
        assert!(!wanted_from(Some("0")));
        assert!(!wanted_from(Some(" 0 ")));
    }

    #[test]
    fn the_text() {
        let mut out = String::new();
        text(None, &mut out);
        assert_eq!(out, "-- fps");
        text(Some((8.0, 125.0)), &mut out);
        assert_eq!(out, "8.0 fps  125 ms");
        text(Some((59.94, 16.683)), &mut out);
        assert_eq!(out, "59.9 fps  17 ms");
        text(Some((1e9, 1e9)), &mut out);
        assert_eq!(out, "9999.9 fps  99999 ms");
        assert!(out.len() <= MAX_CHARS);
    }

    #[test]
    fn the_text_keeps_its_buffer() {
        let mut out = String::with_capacity(64);
        let at = out.as_ptr();
        for i in 0..100 {
            text(Some((f64::from(i), 1000.0 / f64::from(i + 1))), &mut out);
        }
        assert_eq!(out.as_ptr(), at);
    }

    #[test]
    fn every_character_of_the_text_has_a_glyph() {
        for c in b"0123456789.-fpsm".iter() {
            let g = glyph(*c);
            assert!(g.iter().any(|&row| row != 0), "{}", *c as char);
            assert!(g.iter().all(|&row| row < 1 << GLYPH_WIDTH), "{}", *c as char);
        }
        assert_eq!(glyph(b' '), [0; 7]);
        assert_eq!(glyph(b'~'), [0; 7]);
        let digits: Vec<[u8; 7]> = (b'0'..=b'9').map(glyph).collect();
        for (i, a) in digits.iter().enumerate() {
            for b in &digits[i + 1..] {
                assert_ne!(a, b);
            }
        }
        // The point sits on the baseline, the lower-case letters below the
        // capitals' top.
        assert_eq!(glyph(b'.')[..5], [0; 5]);
        for c in [b'p', b's', b'm'] {
            assert_eq!(glyph(c)[..2], [0, 0]);
        }
    }

    #[test]
    fn runs_of_a_row() {
        assert_eq!(runs(0).collect::<Vec<_>>(), []);
        assert_eq!(runs(0b11111).collect::<Vec<_>>(), [(0, 5)]);
        assert_eq!(runs(0b10101).collect::<Vec<_>>(), [(0, 1), (2, 3), (4, 5)]);
        assert_eq!(runs(0b01110).collect::<Vec<_>>(), [(1, 4)]);
        assert_eq!(runs(0b11010).collect::<Vec<_>>(), [(0, 2), (3, 4)]);
    }

    #[test]
    fn about_four_percent_of_the_height() {
        let (scale, outline, margin) = metrics(1080);
        assert_eq!((scale, outline), (6, 4));
        assert_eq!(scale * GLYPH_HEIGHT, 42);
        assert!(margin >= outline);
        assert_eq!(metrics(2160).0, 12);
        assert_eq!(metrics(720).0, 4);
        // Tiny windows still draw, one pixel a font pixel.
        assert_eq!(metrics(10), (1, 1, 3));
        assert_eq!(metrics(0).0, 1);
    }

    #[test]
    fn the_layout_draws_the_glyphs() {
        let (mut fill, mut outline) = (Vec::new(), Vec::new());
        layout(b"8.0", 1920, 1080, &mut fill, &mut outline);
        let (scale, grow, margin) = metrics(1080);
        // A font pixel at (column, row) of character i.
        let at = |i: i32, x: i32, y: i32| (margin + (i * ADVANCE + x) * scale + 1, margin + y * scale + 1);
        for (i, c) in b"8.0".iter().enumerate() {
            for (y, row) in glyph(*c).iter().enumerate() {
                for x in 0..GLYPH_WIDTH {
                    let lit = row >> (GLYPH_WIDTH - 1 - x) & 1 != 0;
                    let (px, py) = at(i as i32, x, y as i32);
                    assert_eq!(shown(&fill, px, py), lit, "{} ({x}, {y})", *c as char);
                }
            }
        }
        // Each outline rectangle is its fill grown by the outline.
        assert_eq!(fill.len(), outline.len());
        for (f, o) in fill.iter().zip(&outline) {
            assert_eq!(
                (o.left, o.top, o.right, o.bottom),
                (f.left - grow, f.top - grow, f.right + grow, f.bottom + grow)
            );
        }
        // Nothing outside the top left corner.
        let right = outline.iter().map(|r| r.right).max().unwrap();
        let bottom = outline.iter().map(|r| r.bottom).max().unwrap();
        assert!(right < 1920 / 4 && bottom < 1080 / 10, "{right} {bottom}");
        assert!(outline.iter().all(|r| r.left >= 0 && r.top >= 0));
    }

    #[test]
    fn the_layout_is_clipped_and_bounded() {
        let (mut fill, mut outline) = (Vec::with_capacity(MAX_RECTS), Vec::with_capacity(MAX_RECTS));
        let long = [b'8'; 100];
        layout(&long, 40, 30, &mut fill, &mut outline);
        assert!(!fill.is_empty());
        for r in fill.iter().chain(&outline) {
            assert!(0 <= r.left && r.left < r.right && r.right <= 40, "{r:?}");
            assert!(0 <= r.top && r.top < r.bottom && r.bottom <= 30, "{r:?}");
        }
        let (f, o) = (fill.as_ptr(), outline.as_ptr());
        layout(&long, 100_000, 100_000, &mut fill, &mut outline);
        assert!(fill.len() <= MAX_RECTS && outline.len() <= MAX_RECTS);
        // The vectors were made big enough at the start.
        assert_eq!((fill.as_ptr(), outline.as_ptr()), (f, o));
        layout(b"", 1920, 1080, &mut fill, &mut outline);
        assert!(fill.is_empty() && outline.is_empty());
    }

    #[test]
    fn the_rate_over_the_last_second() {
        let start = Instant::now();
        let mut rate = Rate::default();
        let ms = |n: u64| start + Duration::from_millis(n);
        // 8 fps: a present every 125 ms.
        let mut changed = 0;
        for i in 0..=16 {
            changed += u32::from(rate.frame(ms(i * 125)));
        }
        // A sample ends with every second present (250 ms).
        assert_eq!(changed, 8);
        let (fps, frame) = rate.value().unwrap();
        assert!((fps - 8.0).abs() < 1e-9, "{fps}");
        assert!((frame - 125.0).abs() < 1e-9, "{frame}");
        // Then 50 fps for 1.4 s: the last four samples are all of it.
        let mut t = 16 * 125;
        for _ in 0..70 {
            t += 20;
            rate.frame(ms(t));
        }
        let (fps, frame) = rate.value().unwrap();
        assert!((fps - 50.0).abs() < 0.5, "{fps}");
        assert!((frame - 20.0).abs() < 0.2, "{frame}");
    }

    #[test]
    fn no_rate_before_a_sample() {
        let start = Instant::now();
        let mut rate = Rate::default();
        assert!(rate.value().is_none());
        assert!(!rate.frame(start));
        assert!(!rate.frame(start + Duration::from_millis(100)));
        assert!(rate.value().is_none());
        // A long stall ends the sample: two frames in 4.1 s.
        assert!(rate.frame(start + Duration::from_millis(4100)));
        let (fps, frame) = rate.value().unwrap();
        assert!((fps - 2.0 / 4.1).abs() < 1e-9 && (frame - 2050.0).abs() < 1e-6, "{fps} {frame}");
    }
}
