//! The settings menu: F1 in the title's window opens a box over the picture
//! with the switches a player can understand (console profile, render
//! scale, the frame-rate counter, ...). A change is saved at once to the
//! settings file the launcher passes (`VICTORY_SETTINGS_FILE`), which the
//! launcher applies at the next start; the counter changes at once. RESTART
//! NOW ends the run with [`settings::RESTART_STATUS`], which the launcher
//! answers by starting the title again (a restart cannot be started from
//! inside the sandbox).
//!
//! Keys: F1 opens and closes it, Esc closes it, Up and Down pick a line,
//! Left and Right change a value, Enter changes a value or runs an action
//! (RESTART NOW, QUIT and DEFAULTS want a second Enter). While it is open
//! the title gets no keys at all (its keyboard and its keyboard stand-in
//! pad, both made from the same keys in victory-hle's `gameinput`); keys
//! held as it closes stay away from the title until they are let go, so
//! the closing Esc never reaches the title's own pause menu. F1 never
//! reaches the title. A gamepad still drives the title, and the title is
//! not paused.
//!
//! Drawn like the frame-rate counter (`crate::fps_overlay`): rectangles
//! cleared into the swap chain's back buffer after the title's picture is
//! copied there, never into the title's own images. Closed, it costs an
//! atomic load a frame: no rectangles are made and nothing is allocated.
//!
//! The capture key (F9, `crate::sighting`) is not the menu's: it is taken
//! before the menu sees the keys and works with the menu open or closed;
//! the menu only says so on a line of its own.
//!
//! `VICTORY_MENU=0` leaves it out entirely (F1 then reaches the title). In
//! builds with diagnostics, `VICTORY_MENU_OPEN=1` opens it at the start.
//! What the launcher passes: `VICTORY_SETTINGS_FILE` (where changes go),
//! `VICTORY_SETTINGS_READ=0` (a test start: the file is written but never
//! read), `VICTORY_SETTINGS_APPLIED` and `VICTORY_SETTINGS_PINNED`
//! (comma-separated names: taken from the file at this start, and set by
//! the caller's environment, which the file cannot change) and
//! `VICTORY_MENU_RESTART=1` (the launcher starts the title again after
//! RESTART NOW; without it that line is QUIT THE GAME).

pub(crate) mod font;
pub mod settings;

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};
use std::sync::{LazyLock, Mutex};

use windows::Win32::Foundation::RECT;

use settings::SETTINGS;

/// Virtual keys the menu reads.
const VK_ENTER: u8 = 0x0D;
const VK_ESC: u8 = 0x1B;
const VK_LEFT: u8 = 0x25;
const VK_UP: u8 = 0x26;
const VK_RIGHT: u8 = 0x27;
const VK_DOWN: u8 = 0x28;
const VK_F1: u8 = 0x70;

/// A key press the menu acts on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Key {
    F1,
    Up,
    Down,
    Left,
    Right,
    Enter,
    Esc,
}

impl Key {
    fn of(vk: u8) -> Option<Key> {
        Some(match vk {
            VK_F1 => Key::F1,
            VK_UP => Key::Up,
            VK_DOWN => Key::Down,
            VK_LEFT => Key::Left,
            VK_RIGHT => Key::Right,
            VK_ENTER => Key::Enter,
            VK_ESC => Key::Esc,
            _ => return None,
        })
    }
}

/// How the menu asks the run to end.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum End {
    /// QUIT THE GAME: exit status 0.
    Quit,
    /// RESTART NOW: [`settings::RESTART_STATUS`].
    Restart,
}

impl End {
    /// The process's exit status.
    pub fn status(self) -> i32 {
        match self {
            End::Quit => 0,
            End::Restart => settings::RESTART_STATUS,
        }
    }
}

/// A set of virtual keys.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Keys([u64; 4]);

impl Keys {
    fn insert(&mut self, vk: u8) {
        self.0[usize::from(vk >> 6)] |= 1 << (vk & 63);
    }

    pub fn contains(&self, vk: u8) -> bool {
        self.0[usize::from(vk >> 6)] >> (vk & 63) & 1 != 0
    }

    fn and(self, other: Keys) -> Keys {
        Keys(std::array::from_fn(|i| self.0[i] & other.0[i]))
    }

    fn without(self, other: Keys) -> Keys {
        Keys(std::array::from_fn(|i| self.0[i] & !other.0[i]))
    }

    fn iter(self) -> impl Iterator<Item = u8> {
        (0..=255u8).filter(move |&vk| self.contains(vk))
    }
}

impl FromIterator<u8> for Keys {
    fn from_iter<I: IntoIterator<Item = u8>>(keys: I) -> Keys {
        let mut set = Keys::default();
        for vk in keys {
            set.insert(vk);
        }
        set
    }
}

/// What a poll of the keyboard gives the title: the keys held back from it,
/// and whether the menu opened or closed at this poll.
#[derive(Clone, Copy, Debug, Default)]
pub struct Verdict {
    held: Keys,
    pub open: bool,
    pub opened: bool,
    pub closed: bool,
}

impl Verdict {
    /// Whether key `vk`, held down, reaches the title.
    pub fn passes(&self, vk: u8) -> bool {
        !self.held.contains(vk)
    }
}

/// Which keys reach the title, from poll to poll: only presses (down now,
/// up at the last poll) act on the menu.
#[derive(Default)]
struct Filter {
    previous: Keys,
    held: Keys,
}

impl Filter {
    fn step(&mut self, down: Keys, menu: &mut Menu, sink: Sink) -> (Verdict, Option<End>) {
        let pressed = down.without(self.previous);
        self.previous = down;
        let was_open = menu.open;
        let mut end = None;
        for vk in pressed.iter() {
            match Key::of(vk) {
                Some(key) if key == Key::F1 || menu.open => {
                    if let Some(e) = menu.press(key, &mut *sink) {
                        end = Some(e);
                    }
                }
                // Any other key says no to RESTART, QUIT or DEFAULTS.
                None if menu.open => menu.cancel(),
                _ => {}
            }
        }
        // Open: every key stays with us. Just closed: the keys down now
        // stay until let go. F1 never reaches the title.
        self.held = if menu.open || was_open { down } else { self.held.and(down) };
        if down.contains(VK_F1) {
            self.held.insert(VK_F1);
        }
        let verdict = Verdict {
            held: self.held,
            open: menu.open,
            opened: menu.open && !was_open,
            closed: was_open && !menu.open,
        };
        (verdict, end)
    }
}

/// Where a change is written: (setting, choice) entries, the whole file.
type Sink<'a> = &'a mut dyn FnMut(&[(usize, usize)]) -> std::io::Result<()>;

/// A setting's value at this start.
#[derive(Clone, Debug, PartialEq)]
enum Now {
    Choice(usize),
    /// A value the menu does not offer (set by hand), as written.
    Other(String),
}

impl Now {
    fn choice(&self) -> Option<usize> {
        match self {
            Now::Choice(c) => Some(*c),
            Now::Other(_) => None,
        }
    }
}

/// The lines below the settings.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Action {
    End,
    Defaults,
    Close,
}

const ACTIONS: [Action; 3] = [Action::End, Action::Defaults, Action::Close];
const ROWS: usize = SETTINGS.len() + ACTIONS.len();

/// The note line.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Note {
    Hint,
    Saved { live: bool },
    CouldNotSave,
    Pinned,
    ConfirmEnd,
    ConfirmDefaults,
    DefaultsSaved,
    Ending,
}

/// What the menu starts with.
pub(crate) struct Start {
    /// Each setting's value at this start.
    now: Vec<Now>,
    /// What the settings file holds (read only when it is kept).
    saved: Vec<(usize, usize)>,
    pinned: Vec<bool>,
    applied: Vec<bool>,
    /// The file is read at the next start (not a test start).
    kept: bool,
    /// There is a file to write.
    file: bool,
    /// The launcher starts the title again after RESTART NOW.
    restart: bool,
    /// F9 saves the picture on screen (`crate::sighting`).
    sightings: bool,
}

/// The menu's state; the keys and the drawing are outside it.
pub(crate) struct Menu {
    open: bool,
    at: usize,
    confirm: Option<Action>,
    note: Note,
    now: Vec<Now>,
    /// Each setting's value as this run started (`now` changes for a live
    /// setting).
    first: Vec<Now>,
    /// What the next start runs with, as far as the file goes.
    next: Vec<Option<usize>>,
    pinned: Vec<bool>,
    applied: Vec<bool>,
    kept: bool,
    file: bool,
    restart: bool,
    sightings: bool,
    /// Bumped by every key the menu takes: the drawing lays it out again.
    generation: u64,
}

impl Menu {
    fn new(start: Start) -> Menu {
        let mut next = vec![None; SETTINGS.len()];
        for (setting, choice) in start.saved {
            next[setting] = Some(choice);
        }
        Menu {
            open: false,
            at: 0,
            confirm: None,
            note: Note::Hint,
            first: start.now.clone(),
            now: start.now,
            next,
            pinned: start.pinned,
            applied: start.applied,
            kept: start.kept,
            file: start.file,
            restart: start.restart,
            sightings: start.sightings,
            generation: 0,
        }
    }

    /// The frame-rate counter's value now.
    fn counter_on(&self) -> bool {
        let i = settings::find("VICTORY_FPS_OVERLAY").expect("in the table");
        self.now[i] == Now::Choice(0)
    }

    /// Acts on `key`; the end the run is asked for, if any.
    fn press(&mut self, key: Key, sink: Sink) -> Option<End> {
        self.generation += 1;
        let confirm = self.confirm.take();
        if self.note == Note::Ending {
            return None;
        }
        if confirm.is_some() {
            self.note = Note::Hint;
        }
        match key {
            Key::F1 => {
                self.open = !self.open;
                self.note = Note::Hint;
            }
            Key::Esc => self.open = false,
            Key::Up => self.at = (self.at + ROWS - 1) % ROWS,
            Key::Down => self.at = (self.at + 1) % ROWS,
            Key::Left | Key::Right | Key::Enter if self.at < SETTINGS.len() => {
                self.change(self.at, key != Key::Left, sink);
            }
            Key::Enter => match ACTIONS[self.at - SETTINGS.len()] {
                Action::End if confirm == Some(Action::End) => {
                    self.note = Note::Ending;
                    let end = if self.restart { End::Restart } else { End::Quit };
                    tracing::info!(status = end.status(), "settings menu: {end:?} asked for");
                    return Some(end);
                }
                Action::Defaults if confirm == Some(Action::Defaults) => {
                    self.next.iter_mut().for_each(|n| *n = None);
                    self.note = match self.write(sink) {
                        Ok(()) => Note::DefaultsSaved,
                        Err(()) => Note::CouldNotSave,
                    };
                }
                Action::Close => self.open = false,
                action => {
                    self.confirm = Some(action);
                    self.note = if action == Action::End { Note::ConfirmEnd } else { Note::ConfirmDefaults };
                }
            },
            Key::Left | Key::Right => {}
        }
        None
    }

    /// A key the menu does not use: a RESTART, QUIT or DEFAULTS waiting for
    /// its second Enter is called off.
    fn cancel(&mut self) {
        if self.confirm.take().is_some() && self.note != Note::Ending {
            self.note = Note::Hint;
            self.generation += 1;
        }
    }

    /// Steps setting `i` to its next (`forward`) or previous value and
    /// writes the file.
    fn change(&mut self, i: usize, forward: bool, sink: Sink) {
        if self.pinned[i] {
            self.note = Note::Pinned;
            return;
        }
        let setting = &SETTINGS[i];
        let n = setting.choices.len();
        let shown = self.next[i].or(self.now[i].choice());
        let choice = match (shown, forward) {
            (Some(c), true) => (c + 1) % n,
            (Some(c), false) => (c + n - 1) % n,
            (None, true) => 0,
            (None, false) => n - 1,
        };
        self.next[i] = Some(choice);
        if setting.live {
            self.now[i] = Now::Choice(choice);
        }
        self.note = match self.write(sink) {
            Ok(()) => Note::Saved { live: setting.live },
            Err(()) => Note::CouldNotSave,
        };
    }

    /// Writes the file (when there is one).
    fn write(&self, sink: Sink) -> Result<(), ()> {
        if !self.file {
            return Ok(());
        }
        let entries: Vec<(usize, usize)> = self.next.iter().enumerate().filter_map(|(i, c)| Some((i, (*c)?))).collect();
        sink(&entries).map_err(|e| tracing::warn!(error = %e, "settings menu: the settings file could not be written"))
    }

    /// The value shown for setting `i`, and its mark: what the next start
    /// gets, as far as the menu goes; a pinned one is this run's value,
    /// since the caller's environment wins over the file.
    fn shown(&self, i: usize) -> (String, &'static str) {
        let setting = &SETTINGS[i];
        let next = if self.pinned[i] { None } else { self.next[i].map(Now::Choice) };
        let value = match next.as_ref().unwrap_or(&self.now[i]) {
            Now::Choice(c) => setting.choices[*c].shown.to_owned(),
            Now::Other(text) => shown_text(text, VALUE_WIDTH),
        };
        let mark = if self.pinned[i] {
            "SET BY CALLER"
        } else if let Some(c) = self.next[i]
            && self.now[i] != Now::Choice(c)
        {
            "NEXT START"
        } else if self.next[i].is_none() && (self.applied[i] || self.now[i] != self.first[i]) {
            // From the file at this start, or changed at once (the
            // counter) and then put back to the default by DEFAULTS.
            "DEFAULT NEXT"
        } else {
            ""
        };
        (value, mark)
    }

    fn note(&self) -> &'static str {
        match self.note {
            Note::Hint if self.kept => "A CHANGE IS SAVED AT ONCE FOR THE NEXT START.",
            Note::Hint if self.file => "TEST START: CHANGES ARE NOT KEPT FOR THE NEXT START.",
            Note::Hint => "NO SETTINGS FILE AT THIS START: CHANGES ARE NOT KEPT.",
            Note::Saved { live: true } if !self.kept => "CHANGED NOW; NOT KEPT FOR THE NEXT START.",
            Note::Saved { live: true } => "CHANGED NOW, AND SAVED FOR THE NEXT START.",
            Note::Saved { .. } if self.kept => "SAVED: IT APPLIES AT THE NEXT START.",
            Note::Saved { .. } => "NOT KEPT: THIS START'S CHANGES ARE NOT READ AGAIN.",
            Note::CouldNotSave => "COULD NOT SAVE THE SETTINGS FILE (SEE THE LOG).",
            Note::Pinned => "SET BY YOUR ENVIRONMENT: THE MENU CANNOT CHANGE IT.",
            Note::ConfirmEnd if self.restart => "ENTER AGAIN: THE RUN ENDS AND STARTS AGAIN.",
            Note::ConfirmEnd => "ENTER AGAIN TO QUIT THE GAME. ANY OTHER KEY: NO.",
            Note::ConfirmDefaults => "ENTER AGAIN: THE NEXT START USES THE DEFAULTS.",
            Note::DefaultsSaved if self.kept => "DEFAULTS SAVED FOR THE NEXT START.",
            Note::DefaultsSaved => "DEFAULTS SET, BUT NOT KEPT AT THIS START.",
            Note::Ending => "ENDING THE RUN ...",
        }
    }

    fn about(&self) -> [&'static str; 2] {
        if self.at < SETTINGS.len() {
            return SETTINGS[self.at].about;
        }
        match ACTIONS[self.at - SETTINGS.len()] {
            Action::End if self.restart => [
                "ENDS THIS RUN (THE TITLE IS SUSPENDED FIRST); THE LAUNCHER",
                "STARTS IT AGAIN WITH THE SAVED SETTINGS.",
            ],
            Action::End => ["ENDS THE GAME (THE TITLE IS SUSPENDED FIRST). THIS START", "CANNOT BE STARTED AGAIN FROM HERE."],
            Action::Defaults => [
                "FORGETS EVERY SAVED CHANGE: THE NEXT START USES THE",
                "LAUNCHER'S DEFAULTS (YOUR OWN VICTORY_ SWITCHES STILL WIN).",
            ],
            Action::Close => ["CLOSES THIS MENU; F1 OPENS IT AGAIN.", ""],
        }
    }

    /// The menu's text into `lines` (at most [`LINES`] of at most
    /// [`COLUMNS`] characters); `status` goes after "THIS START:". Returns
    /// the line the cursor is on.
    fn lines(&self, status: &str, lines: &mut Vec<String>) -> usize {
        lines.clear();
        lines.push(format!("{:<44}{:>16}", "VICTORY SETTINGS", "F1 OR ESC: CLOSE"));
        lines.push("UP/DOWN: PICK   LEFT/RIGHT: CHANGE   ENTER: CHANGE OR DO".to_owned());
        lines.push(format!("THIS START: {status}"));
        // The capture key works with the menu open or closed.
        lines.push(if self.sightings { SIGHTING_HELP.to_owned() } else { String::new() });
        lines.push(String::new());
        let mut cursor = 0;
        for (i, setting) in SETTINGS.iter().enumerate() {
            if setting.fix && !SETTINGS[i - 1].fix {
                lines.push("  PICTURE FIXES (KEEP THEM ON; OFF ONLY TO COMPARE)".to_owned());
            }
            if i == self.at {
                cursor = lines.len();
            }
            let (value, mark) = self.shown(i);
            let at = if i == self.at { '>' } else { ' ' };
            lines.push(format!("{at} {:<LABEL_WIDTH$} < {value:<VALUE_WIDTH$} > {mark}", setting.label));
        }
        lines.push(String::new());
        for (j, action) in ACTIONS.iter().enumerate() {
            let row = SETTINGS.len() + j;
            if row == self.at {
                cursor = lines.len();
            }
            let text = match action {
                Action::End if self.restart => "RESTART NOW",
                Action::End => "QUIT THE GAME",
                Action::Defaults => "DEFAULTS FOR THE NEXT START",
                Action::Close => "CLOSE",
            };
            let at = if row == self.at { '>' } else { ' ' };
            lines.push(format!("{at} {text}"));
        }
        lines.push(String::new());
        lines.extend(self.about().map(str::to_owned));
        lines.push(String::new());
        lines.push(self.note().to_owned());
        for line in lines.iter_mut() {
            if line.len() > COLUMNS {
                line.truncate(COLUMNS);
            }
            line.make_ascii_uppercase();
        }
        lines.truncate(LINES);
        cursor
    }
}

/// The capture key's line (`crate::sighting`).
const SIGHTING_HELP: &str = "F9 (ANY TIME): SAVES THE PICTURE ON SCREEN AS EVIDENCE";

const LABEL_WIDTH: usize = 21;
const VALUE_WIDTH: usize = 12;

/// `text` as the font can draw it, at most `width` characters: upper case,
/// `?` for what it has no glyph for.
fn shown_text(text: &str, width: usize) -> String {
    text.trim()
        .bytes()
        .take(width)
        .map(|b| {
            let b = b.to_ascii_uppercase();
            if b == b' ' || font::glyph(b) != [0; 7] { b as char } else { '?' }
        })
        .collect()
}

/// The box: characters a line, lines.
pub(crate) const COLUMNS: usize = 60;
pub(crate) const LINES: usize = 25;
/// Font pixels from one line to the next, and around the text.
const LINE_ADVANCE: i32 = font::GLYPH_HEIGHT + 2;
const PAD: i32 = 4;
/// The box in font pixels.
const BOX_WIDTH: i32 = COLUMNS as i32 * font::ADVANCE - 1 + 2 * PAD;
const BOX_HEIGHT: i32 = LINES as i32 * LINE_ADVANCE - 2 + 2 * PAD;
/// Rectangles the text takes at most (the layout test finds well under).
pub(crate) const MOST_RECTS: usize = 6000;

/// Pixels a font pixel on a `width` by `height` back buffer: 3 at 1080p,
/// 6 at 4K, at least 1.
fn scale(width: u32, height: u32) -> i32 {
    let (w, h) = (width.min(1 << 16) as i32, height.min(1 << 16) as i32);
    (h / 360).min((w - 32) / BOX_WIDTH).max(1)
}

/// The menu's rectangles on a `width` by `height` back buffer: the box,
/// the cursor's bar (`boxes`) and the text, at most [`MOST_RECTS`], all
/// clipped to the buffer.
pub(crate) fn layout(lines: &[String], cursor: usize, width: u32, height: u32, boxes: &mut [RECT; 2], text: &mut Vec<RECT>) {
    text.clear();
    let s = scale(width, height);
    let (w, h) = (width.min(1 << 16) as i32, height.min(1 << 16) as i32);
    let (bw, bh) = (BOX_WIDTH * s, BOX_HEIGHT * s);
    let (left, top) = ((w - bw).max(0) / 2, (h - bh).max(0) / 2);
    let clip = |r: RECT| RECT {
        left: r.left.clamp(0, w),
        top: r.top.clamp(0, h),
        right: r.right.clamp(0, w),
        bottom: r.bottom.clamp(0, h),
    };
    boxes[0] = clip(RECT { left, top, right: left + bw, bottom: top + bh });
    let line_top = |i: usize| top + (PAD + i as i32 * LINE_ADVANCE) * s;
    boxes[1] = clip(RECT {
        left: left + (PAD - 2) * s,
        top: line_top(cursor) - s,
        right: left + bw - (PAD - 2) * s,
        bottom: line_top(cursor) + (font::GLYPH_HEIGHT + 1) * s,
    });
    for (i, line) in lines.iter().take(LINES).enumerate() {
        font::text(line.as_bytes(), left + PAD * s, line_top(i), s, boxes[0], MOST_RECTS, text);
    }
}

/// The menu and its key filter, once made (`None`: `VICTORY_MENU=0`).
struct Global {
    filter: Filter,
    menu: Menu,
    file: Option<PathBuf>,
}

static GLOBAL: LazyLock<Option<Mutex<Global>>> = LazyLock::new(|| start().map(Mutex::new));
/// Read every frame without the lock.
static OPEN: AtomicBool = AtomicBool::new(false);
static GENERATION: AtomicU64 = AtomicU64::new(0);
/// 0, or 1 + the end asked for, until taken.
static END: AtomicU8 = AtomicU8::new(0);
/// The keys held from the title at the last poll.
static HELD: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

fn lock(global: &Mutex<Global>) -> std::sync::MutexGuard<'_, Global> {
    global.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// The menu from the environment, unless `VICTORY_MENU=0`.
fn start() -> Option<Global> {
    let env = |name: &str| std::env::var(name).ok();
    if env("VICTORY_MENU").is_some_and(|v| v.trim() == "0") {
        tracing::info!("no settings menu (VICTORY_MENU=0): F1 goes to the title");
        return None;
    }
    let file = env("VICTORY_SETTINGS_FILE").filter(|f| !f.trim().is_empty()).map(PathBuf::from);
    let kept = file.is_some() && env("VICTORY_SETTINGS_READ").is_none_or(|v| v.trim() != "0");
    let names = |name: &str| {
        let list = env(name).unwrap_or_default();
        SETTINGS.iter().map(|s| list.split(',').any(|n| n.trim() == s.name)).collect::<Vec<bool>>()
    };
    let now = SETTINGS
        .iter()
        .map(|s| {
            let text = if s.name == "VICTORY_CONSOLE" {
                Some(crate::console::current().name_for_menu().to_owned())
            } else {
                env(s.name)
            };
            match (s.now)(text.as_deref()) {
                Some(c) => Now::Choice(c),
                None => Now::Other(text.unwrap_or_default()),
            }
        })
        .collect();
    let saved = match (&file, kept) {
        (Some(path), true) => settings::read_file(path),
        _ => Vec::new(),
    };
    let start = Start {
        now,
        saved,
        pinned: names("VICTORY_SETTINGS_PINNED"),
        applied: names("VICTORY_SETTINGS_APPLIED"),
        kept,
        file: file.is_some(),
        restart: env("VICTORY_MENU_RESTART").is_some_and(|v| v.trim() == "1"),
        sightings: crate::sighting::enabled(),
    };
    tracing::info!(
        file = file.as_ref().map(|f| f.display().to_string()).unwrap_or_default(),
        kept,
        restart = start.restart,
        "settings menu: F1 in the window opens it (VICTORY_MENU=0 leaves it out)"
    );
    #[cfg_attr(not(feature = "diagnostics"), allow(unused_mut))]
    let mut menu = Menu::new(start);
    #[cfg(feature = "diagnostics")]
    if env("VICTORY_MENU_OPEN").is_some_and(|v| v.trim() == "1") {
        menu.open = true;
        tracing::info!("settings menu opened at the start (VICTORY_MENU_OPEN=1)");
    }
    OPEN.store(menu.open, Ordering::Release);
    crate::fps_overlay::COUNTER_ON.store(menu.counter_on(), Ordering::Relaxed);
    Some(Global { filter: Filter::default(), menu, file })
}

/// Whether the menu is in this run (not `VICTORY_MENU=0`).
pub(crate) fn enabled() -> bool {
    GLOBAL.is_some()
}

/// Whether the menu is open now (one atomic load).
pub(crate) fn is_open() -> bool {
    OPEN.load(Ordering::Acquire)
}

/// Bumped by every change of what the menu shows.
pub(crate) fn generation() -> u64 {
    GENERATION.load(Ordering::Acquire)
}

/// The menu's lines with `status` after "THIS START:", and the cursor's
/// line.
pub(crate) fn lines(status: &str, lines: &mut Vec<String>) -> usize {
    match GLOBAL.as_ref() {
        Some(global) => lock(global).menu.lines(status, lines),
        None => {
            lines.clear();
            0
        }
    }
}

/// Takes one poll of the keyboard: the keys held down (virtual keys, the
/// title's window focused; none without focus). The menu acts on the
/// presses among them; the verdict says which keys reach the title.
/// Called by victory-hle's input poll (every 8 ms).
pub fn take_keys(down: impl IntoIterator<Item = u8>) -> Verdict {
    let Some(global) = GLOBAL.as_ref() else {
        return Verdict::default();
    };
    let down: Keys = down.into_iter().collect();
    let mut guard = lock(global);
    let Global { filter, menu, file } = &mut *guard;
    let mut sink = |entries: &[(usize, usize)]| match file {
        Some(path) => {
            settings::write_file(path, entries)?;
            tracing::info!(path = %path.display(), entries = entries.len(), "settings menu: wrote the settings file");
            Ok(())
        }
        None => Ok(()),
    };
    let (verdict, end) = filter.step(down, menu, &mut sink);
    if verdict.opened {
        tracing::info!("settings menu opened");
    }
    if verdict.closed {
        tracing::info!("settings menu closed");
    }
    for (slot, word) in HELD.iter().zip(verdict.held.0) {
        slot.store(word, Ordering::Relaxed);
    }
    crate::fps_overlay::COUNTER_ON.store(menu.counter_on(), Ordering::Relaxed);
    GENERATION.store(menu.generation, Ordering::Release);
    OPEN.store(menu.open, Ordering::Release);
    if let Some(end) = end {
        END.store(1 + end as u8, Ordering::Release);
    }
    verdict
}

/// The end the menu asked for, once.
pub fn end_asked() -> Option<End> {
    match END.swap(0, Ordering::AcqRel) {
        1 => Some(End::Quit),
        2 => Some(End::Restart),
        _ => None,
    }
}

/// Whether key `vk` is kept from the title now: the menu is open, or the
/// key was held back at the last poll (for the scripted keys that also
/// press a real pad's buttons, `VICTORY_KEYS`).
pub fn withheld(vk: u8) -> bool {
    is_open() || HELD[usize::from(vk >> 6)].load(Ordering::Relaxed) >> (vk & 63) & 1 != 0
}

impl crate::console::Console {
    /// The settings file's word for this model.
    fn name_for_menu(self) -> &'static str {
        match self {
            crate::console::Console::SeriesS => "series-s",
            crate::console::Console::SeriesX => "series-x",
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The line of the first setting: after the title, the keys, this
    /// start, the capture key's line and an empty one.
    const FIRST: usize = 5;

    fn start(kept: bool, restart: bool) -> Start {
        Start {
            now: SETTINGS.iter().map(|_| Now::Choice(0)).collect(),
            saved: Vec::new(),
            pinned: vec![false; SETTINGS.len()],
            applied: vec![false; SETTINGS.len()],
            kept,
            file: true,
            restart,
            sightings: true,
        }
    }

    /// A menu and the files its sink was asked to write.
    struct Rig {
        menu: Menu,
        filter: Filter,
        writes: Vec<Vec<(usize, usize)>>,
        fail: bool,
    }

    impl Rig {
        fn new(start: Start) -> Rig {
            Rig { menu: Menu::new(start), filter: Filter::default(), writes: Vec::new(), fail: false }
        }

        fn press(&mut self, key: Key) -> Option<End> {
            let fail = self.fail;
            let writes = &mut self.writes;
            let mut sink = |e: &[(usize, usize)]| {
                if fail {
                    return Err(std::io::Error::other("full"));
                }
                writes.push(e.to_vec());
                Ok(())
            };
            self.menu.press(key, &mut sink)
        }

        /// One poll with `down` held; the keys that reach the title.
        fn poll(&mut self, down: &[u8]) -> (Vec<u8>, Option<End>) {
            let writes = &mut self.writes;
            let mut sink = |e: &[(usize, usize)]| {
                writes.push(e.to_vec());
                Ok(())
            };
            let (verdict, end) = self.filter.step(down.iter().copied().collect(), &mut self.menu, &mut sink);
            (down.iter().copied().filter(|&k| verdict.passes(k)).collect(), end)
        }

        fn text(&self) -> Vec<String> {
            let mut lines = Vec::new();
            self.menu.lines("1920X1080, 8.0 fps  125 ms", &mut lines);
            lines
        }
    }

    #[test]
    fn f1_and_esc_open_and_close() {
        let mut rig = Rig::new(start(true, true));
        assert!(!rig.menu.open);
        rig.press(Key::F1);
        assert!(rig.menu.open);
        rig.press(Key::Esc);
        assert!(!rig.menu.open);
        rig.press(Key::F1);
        rig.press(Key::F1);
        assert!(!rig.menu.open);
        let g = rig.menu.generation;
        rig.press(Key::F1);
        assert!(rig.menu.generation > g);
    }

    #[test]
    fn up_and_down_wrap() {
        let mut rig = Rig::new(start(true, true));
        rig.press(Key::F1);
        rig.press(Key::Up);
        assert_eq!(rig.menu.at, ROWS - 1);
        rig.press(Key::Down);
        assert_eq!(rig.menu.at, 0);
        for _ in 0..ROWS {
            rig.press(Key::Down);
        }
        assert_eq!(rig.menu.at, 0);
        // The heading of the picture fixes is no row: the cursor goes from
        // the last plain setting to the first fix in one step.
        let first_fix = SETTINGS.iter().position(|s| s.fix).unwrap();
        for _ in 0..first_fix - 1 {
            rig.press(Key::Down);
        }
        let lines = rig.text();
        let before = lines.iter().position(|l| l.starts_with('>')).unwrap();
        rig.press(Key::Down);
        let lines = rig.text();
        let after = lines.iter().position(|l| l.starts_with('>')).unwrap();
        assert_eq!(after, before + 2);
        assert!(lines[before + 1].contains("PICTURE FIXES"));
    }

    #[test]
    fn left_and_right_cycle_and_write_at_once() {
        let mut rig = Rig::new(start(true, true));
        rig.press(Key::F1);
        rig.press(Key::Down); // render scale: 3 choices
        rig.press(Key::Right);
        assert_eq!(rig.writes, [vec![(1, 1)]]);
        rig.press(Key::Right);
        rig.press(Key::Right);
        assert_eq!(rig.menu.next[1], Some(0));
        rig.press(Key::Left);
        assert_eq!(rig.menu.next[1], Some(2));
        rig.press(Key::Enter);
        assert_eq!(rig.menu.next[1], Some(0));
        assert_eq!(rig.writes.len(), 5);
        assert_eq!(rig.menu.note, Note::Saved { live: false });
        assert!(rig.text().iter().any(|l| l.contains("SAVED: IT APPLIES AT THE NEXT START")));
        // Another setting joins the file; the first stays.
        rig.press(Key::Up);
        rig.press(Key::Right);
        assert_eq!(rig.writes.last().unwrap(), &vec![(0, 1), (1, 0)]);
        let line = rig.text().into_iter().find(|l| l.contains("CONSOLE PROFILE")).unwrap();
        assert!(line.contains("SERIES X") && line.ends_with("NEXT START"), "{line}");
        // A failed write says so.
        rig.fail = true;
        rig.press(Key::Right);
        assert_eq!(rig.menu.note, Note::CouldNotSave);
    }

    #[test]
    fn the_counter_changes_at_once() {
        let mut rig = Rig::new(start(true, true));
        let i = settings::find("VICTORY_FPS_OVERLAY").unwrap();
        assert!(rig.menu.counter_on());
        rig.press(Key::F1);
        for _ in 0..i {
            rig.press(Key::Down);
        }
        rig.press(Key::Right);
        assert!(!rig.menu.counter_on());
        assert_eq!(rig.menu.note, Note::Saved { live: true });
        let line = rig.text().into_iter().find(|l| l.contains("FRAME-RATE COUNTER")).unwrap();
        assert!(line.contains("< OFF") && !line.contains("NEXT START"), "{line}");
        rig.press(Key::Left);
        assert!(rig.menu.counter_on());
    }

    #[test]
    fn a_pinned_setting_does_not_change() {
        let mut s = start(true, true);
        s.pinned[0] = true;
        let mut rig = Rig::new(s);
        rig.press(Key::F1);
        rig.press(Key::Right);
        rig.press(Key::Enter);
        assert_eq!(rig.menu.next[0], None);
        assert!(rig.writes.is_empty());
        assert_eq!(rig.menu.note, Note::Pinned);
        assert!(rig.text()[FIRST].ends_with("SET BY CALLER"));
    }

    #[test]
    fn a_pinned_setting_shows_this_runs_value() {
        // The caller set SERIES X; the file still holds SERIES S.
        let mut s = start(true, true);
        s.pinned[0] = true;
        s.now[0] = Now::Choice(1);
        s.saved = vec![(0, 0)];
        let rig = Rig::new(s);
        let line = &rig.text()[FIRST];
        assert!(line.contains("< SERIES X") && line.ends_with("SET BY CALLER"), "{line}");
    }

    #[test]
    fn a_value_set_by_hand_shows_as_written() {
        let mut s = start(true, true);
        s.now[1] = Now::Other("0.4".to_owned());
        let mut rig = Rig::new(s);
        assert!(rig.text()[FIRST + 1].contains("< 0.4 "), "{}", rig.text()[FIRST + 1]);
        rig.press(Key::F1);
        rig.press(Key::Down);
        rig.press(Key::Left);
        assert_eq!(rig.menu.next[1], Some(2));
    }

    #[test]
    fn restart_and_quit_want_a_second_enter() {
        let mut rig = Rig::new(start(true, true));
        rig.press(Key::F1);
        rig.menu.at = SETTINGS.len();
        assert_eq!(rig.press(Key::Enter), None);
        assert_eq!(rig.menu.note, Note::ConfirmEnd);
        // Any other key cancels.
        rig.press(Key::Left);
        assert_eq!(rig.press(Key::Enter), None);
        assert_eq!(rig.press(Key::Enter), Some(End::Restart));
        assert_eq!(End::Restart.status(), 75);
        // Nothing more once ending.
        assert_eq!(rig.press(Key::Enter), None);
        assert!(rig.text().iter().any(|l| l == "> RESTART NOW"));

        let mut rig = Rig::new(start(false, false));
        rig.press(Key::F1);
        rig.menu.at = SETTINGS.len();
        assert!(rig.text().iter().any(|l| l == "> QUIT THE GAME"));
        rig.press(Key::Enter);
        rig.press(Key::Esc);
        rig.press(Key::F1);
        assert_eq!(rig.press(Key::Enter), None);
        assert_eq!(rig.press(Key::Enter), Some(End::Quit));
        assert_eq!(End::Quit.status(), 0);
    }

    #[test]
    fn a_key_the_menu_does_not_use_says_no() {
        const VK_W: u8 = 0x57;
        for at in [SETTINGS.len(), SETTINGS.len() + 1] {
            let mut rig = Rig::new(start(true, false));
            rig.poll(&[VK_F1]);
            rig.poll(&[]);
            rig.menu.at = at;
            rig.poll(&[VK_ENTER]);
            rig.poll(&[]);
            assert!(rig.menu.confirm.is_some());
            let g = rig.menu.generation;
            rig.poll(&[VK_W]);
            rig.poll(&[]);
            assert_eq!(rig.menu.confirm, None);
            assert_eq!(rig.menu.note, Note::Hint);
            assert!(rig.menu.generation > g);
            // The next Enter asks again, it does not act.
            assert_eq!(rig.poll(&[VK_ENTER]).1, None);
            assert!(rig.menu.confirm.is_some());
            assert!(rig.writes.is_empty());
        }
        // A menu key after the first Enter takes the question off the note.
        let mut rig = Rig::new(start(true, true));
        rig.press(Key::F1);
        rig.menu.at = SETTINGS.len();
        rig.press(Key::Enter);
        rig.press(Key::Up);
        assert_eq!(rig.menu.note, Note::Hint);
    }

    #[test]
    fn defaults_mark_a_counter_changed_at_this_start() {
        let i = settings::find("VICTORY_FPS_OVERLAY").unwrap();
        let mut rig = Rig::new(start(true, true));
        rig.press(Key::F1);
        rig.menu.at = i;
        rig.press(Key::Right);
        assert!(!rig.menu.counter_on());
        rig.menu.at = SETTINGS.len() + 1;
        rig.press(Key::Enter);
        rig.press(Key::Enter);
        assert_eq!(rig.menu.note, Note::DefaultsSaved);
        let line = rig.text().into_iter().find(|l| l.contains("FRAME-RATE COUNTER")).unwrap();
        assert!(line.contains("< OFF") && line.ends_with("DEFAULT NEXT"), "{line}");
        // Unchanged settings carry no mark.
        let line = rig.text().into_iter().find(|l| l.contains("CONSOLE PROFILE")).unwrap();
        assert!(!line.contains("NEXT"), "{line}");
    }

    #[test]
    fn defaults_clear_the_file() {
        let mut s = start(true, true);
        s.saved = vec![(0, 1), (5, 1)];
        s.applied[0] = true;
        s.applied[5] = true;
        s.now[0] = Now::Choice(1);
        s.now[5] = Now::Choice(1);
        let mut rig = Rig::new(s);
        assert_eq!(rig.menu.next[0], Some(1));
        assert!(!rig.text()[FIRST].contains("NEXT"));
        rig.press(Key::F1);
        rig.menu.at = SETTINGS.len() + 1;
        rig.press(Key::Enter);
        assert!(rig.writes.is_empty());
        rig.press(Key::Enter);
        assert_eq!(rig.writes, [Vec::<(usize, usize)>::new()]);
        assert!(rig.menu.next.iter().all(Option::is_none));
        assert_eq!(rig.menu.note, Note::DefaultsSaved);
        assert!(rig.text()[FIRST].ends_with("DEFAULT NEXT"), "{}", rig.text()[FIRST]);
        // Close closes.
        rig.menu.at = SETTINGS.len() + 2;
        rig.press(Key::Enter);
        assert!(!rig.menu.open);
    }

    #[test]
    fn notes_say_whether_changes_are_kept() {
        let mut test = start(false, false);
        let rig = Rig::new(test);
        assert!(rig.text().last().unwrap().starts_with("TEST START"));
        test = start(false, false);
        test.file = false;
        let mut rig = Rig::new(test);
        assert!(rig.text().last().unwrap().contains("NOT KEPT"));
        rig.press(Key::F1);
        rig.press(Key::Right);
        // No file: nothing written, the change still shown.
        assert!(rig.writes.is_empty());
        assert_eq!(rig.menu.next[0], Some(1));
    }

    #[test]
    fn keys_reach_the_title_only_while_closed() {
        let mut rig = Rig::new(start(true, true));
        const W: u8 = b'W';
        // Closed: everything but F1 passes.
        assert_eq!(rig.poll(&[W, VK_ESC]).0, [W, VK_ESC]);
        assert_eq!(rig.poll(&[]).0, []);
        // F1 opens it; a key held as it opens no longer reaches the title.
        assert_eq!(rig.poll(&[W]).0, [W]);
        assert_eq!(rig.poll(&[W, VK_F1]).0, []);
        assert!(rig.menu.open);
        assert_eq!(rig.poll(&[W]).0, []);
        // Open: arrows move it and reach nobody else; holding moves once.
        assert_eq!(rig.poll(&[VK_DOWN]).0, []);
        assert_eq!(rig.poll(&[VK_DOWN]).0, []);
        assert_eq!(rig.menu.at, 1);
        assert_eq!(rig.poll(&[VK_ENTER]).0, []);
        assert_eq!(rig.menu.next[1], Some(1));
        // Esc closes it, and stays away from the title until let go.
        assert_eq!(rig.poll(&[VK_ESC]).0, []);
        assert!(!rig.menu.open);
        assert_eq!(rig.poll(&[VK_ESC, W]).0, [W]);
        assert_eq!(rig.poll(&[]).0, []);
        assert_eq!(rig.poll(&[VK_ESC]).0, [VK_ESC]);
        // F1 to close: the same.
        rig.poll(&[]);
        rig.poll(&[VK_F1]);
        rig.poll(&[]);
        assert!(rig.menu.open);
        assert_eq!(rig.poll(&[VK_F1, VK_ENTER]).0, []);
        assert!(!rig.menu.open);
        assert_eq!(rig.poll(&[VK_ENTER]).0, []);
        assert_eq!(rig.poll(&[]).0, []);
        assert_eq!(rig.poll(&[VK_ENTER]).0, [VK_ENTER]);
        // Focus lost (nothing down): every key let go.
        rig.poll(&[]);
        rig.poll(&[VK_F1]);
        rig.poll(&[VK_ESC]);
        assert_eq!(rig.poll(&[]).0, []);
        assert_eq!(rig.poll(&[VK_ESC]).0, [VK_ESC]);
    }

    #[test]
    fn a_held_key_does_not_repeat() {
        let mut rig = Rig::new(start(true, true));
        rig.poll(&[VK_F1]);
        for _ in 0..50 {
            rig.poll(&[VK_UP]);
        }
        assert_eq!(rig.menu.at, ROWS - 1);
    }

    #[test]
    fn the_end_comes_from_the_filter() {
        let mut rig = Rig::new(start(true, true));
        rig.poll(&[VK_F1]);
        rig.poll(&[VK_UP]); // close
        rig.poll(&[]);
        rig.poll(&[VK_UP]); // defaults
        rig.poll(&[]);
        rig.poll(&[VK_UP]); // restart
        rig.poll(&[]);
        assert_eq!(rig.poll(&[VK_ENTER]).1, None);
        rig.poll(&[]);
        assert_eq!(rig.poll(&[VK_ENTER]).1, Some(End::Restart));
    }

    /// Every state worth drawing: each cursor position, each value, each
    /// note.
    fn every_text() -> Vec<(Vec<String>, usize)> {
        let mut out = Vec::new();
        for (kept, restart, file) in [(true, true, true), (false, false, true), (false, false, false)] {
            let mut s = start(kept, restart);
            s.file = file;
            s.now[1] = Now::Other("0.41234567890123".to_owned());
            s.pinned[3] = true;
            s.applied[4] = true;
            let mut menu = Menu::new(s);
            menu.open = true;
            let status = "99999X99999, 9999.9 fps  99999 ms";
            for at in 0..ROWS {
                menu.at = at;
                for note in [
                    Note::Hint,
                    Note::Saved { live: true },
                    Note::Saved { live: false },
                    Note::CouldNotSave,
                    Note::Pinned,
                    Note::ConfirmEnd,
                    Note::ConfirmDefaults,
                    Note::DefaultsSaved,
                    Note::Ending,
                ] {
                    menu.note = note;
                    // Each text fits as written (lines() would cut it).
                    for text in menu.about().into_iter().chain([menu.note()]) {
                        assert!(text.len() <= COLUMNS, "{text}");
                    }
                    for value in 0..3 {
                        for (i, setting) in SETTINGS.iter().enumerate() {
                            menu.next[i] = Some(value % setting.choices.len());
                        }
                        let mut lines = Vec::new();
                        let cursor = menu.lines(status, &mut lines);
                        out.push((lines, cursor));
                    }
                }
            }
        }
        out
    }

    #[test]
    fn the_capture_key_has_a_line_when_it_is_in_the_run() {
        let rig = Rig::new(start(true, true));
        let with = rig.text();
        assert_eq!(with[FIRST - 2], SIGHTING_HELP);
        assert!(with[FIRST - 1].is_empty() && with[FIRST].starts_with('>'), "{with:?}");
        // `VICTORY_SIGHTING=0`: the line is empty and nothing else moves.
        let mut test = start(true, true);
        test.sightings = false;
        let without = Rig::new(test).text();
        assert!(without[FIRST - 2].is_empty());
        assert_eq!(without.len(), with.len());
        assert_eq!(without[FIRST..], with[FIRST..]);
    }

    #[test]
    fn every_line_fits_and_can_be_drawn() {
        for (lines, cursor) in every_text() {
            assert!(lines.len() <= LINES, "{}", lines.len());
            assert!(lines[cursor].starts_with('>'), "{lines:?}");
            for line in &lines {
                assert!(line.len() <= COLUMNS, "{line}");
                for c in line.bytes() {
                    assert!(c == b' ' || font::glyph(c) != [0; 7], "{:?} in {line}", c as char);
                }
            }
        }
        // Nothing is cut: the longest texts fit as written.
        for s in &SETTINGS {
            assert!(s.label.len() <= LABEL_WIDTH, "{}", s.label);
            for c in s.choices {
                assert!(c.shown.len() <= VALUE_WIDTH, "{}", c.shown);
            }
            for line in s.about {
                assert!(line.len() <= COLUMNS, "{line}");
            }
        }
        let (lines, _) = &every_text()[0];
        assert_eq!(lines.len(), LINES);
        assert_eq!(lines[0].len(), COLUMNS);
    }

    #[test]
    fn the_layout_is_bounded_and_inside_the_buffer() {
        let texts = every_text();
        let mut most = 0;
        let mut text = Vec::with_capacity(MOST_RECTS);
        let at = text.as_ptr();
        let mut boxes = [RECT::default(); 2];
        for (width, height) in [(640, 360), (1280, 720), (1920, 1080), (2560, 1440), (3840, 2160), (300, 200), (1, 1)] {
            for (lines, cursor) in &texts {
                layout(lines, *cursor, width, height, &mut boxes, &mut text);
                most = most.max(text.len());
                let (w, h) = (width as i32, height as i32);
                for r in text.iter().chain(&boxes) {
                    assert!(0 <= r.left && r.left <= r.right && r.right <= w, "{r:?} {width}x{height}");
                    assert!(0 <= r.top && r.top <= r.bottom && r.bottom <= h, "{r:?} {width}x{height}");
                }
                for r in text.iter().chain(&boxes[1..]) {
                    let b = boxes[0];
                    assert!(b.left <= r.left && r.right <= b.right && b.top <= r.top && r.bottom <= b.bottom);
                }
            }
        }
        assert!(most < MOST_RECTS, "{most}");
        assert_eq!(text.as_ptr(), at, "the vector grew");
        eprintln!("the menu takes {most} rectangles at most");
        // The whole box shows from 640x360 up, centred.
        for (width, height, s) in [(640, 360, 1), (1280, 720, 2), (1920, 1080, 3), (3840, 2160, 6)] {
            assert_eq!(scale(width, height), s);
            let (lines, cursor) = &texts[0];
            layout(lines, *cursor, width, height, &mut boxes, &mut text);
            let b = boxes[0];
            assert_eq!((b.right - b.left, b.bottom - b.top), (BOX_WIDTH * s, BOX_HEIGHT * s));
            assert!((b.left - (width as i32 - b.right)).abs() <= 1);
        }
    }

    #[test]
    fn the_layout_draws_the_text() {
        let (lines, cursor) = &every_text()[0];
        let mut text = Vec::new();
        let mut boxes = [RECT::default(); 2];
        layout(lines, *cursor, 1920, 1080, &mut boxes, &mut text);
        let s = scale(1920, 1080);
        let (left, top) = (boxes[0].left, boxes[0].top);
        let shown = |x: i32, y: i32| text.iter().any(|r| r.left <= x && x < r.right && r.top <= y && y < r.bottom);
        for (i, line) in lines.iter().enumerate().step_by(3) {
            for (j, c) in line.bytes().enumerate() {
                let g = font::glyph(c);
                for y in 0..font::GLYPH_HEIGHT {
                    for x in 0..font::GLYPH_WIDTH {
                        let lit = g[y as usize] >> (font::GLYPH_WIDTH - 1 - x) & 1 != 0;
                        let px = left + (PAD + j as i32 * font::ADVANCE + x) * s + 1;
                        let py = top + (PAD + i as i32 * LINE_ADVANCE + y) * s + 1;
                        assert_eq!(shown(px, py), lit, "{line:?} {}", c as char);
                    }
                }
            }
        }
        // The bar is behind the cursor's line.
        let bar = boxes[1];
        let y = top + (PAD + *cursor as i32 * LINE_ADVANCE) * s;
        assert!(bar.top < y && y + font::GLYPH_HEIGHT * s < bar.bottom);
    }

    #[test]
    fn shown_text_is_drawable() {
        assert_eq!(shown_text(" 0.4 ", 12), "0.4");
        assert_eq!(shown_text("structures", 12), "STRUCTURES");
        assert_eq!(shown_text("a~b\u{e9}", 12), "A?B??");
        assert_eq!(shown_text("0123456789abcdef", 12).len(), 12);
    }

    #[test]
    fn key_sets() {
        let set: Keys = [0, 63, 64, 0x70, 255].into_iter().collect();
        assert!(set.contains(0) && set.contains(63) && set.contains(64) && set.contains(255) && !set.contains(1));
        assert_eq!(set.iter().collect::<Vec<_>>(), [0, 63, 64, 0x70, 255]);
        let other: Keys = [63, 1].into_iter().collect();
        assert_eq!(set.and(other).iter().collect::<Vec<_>>(), [63]);
        assert_eq!(set.without(other).iter().count(), 4);
    }
}
