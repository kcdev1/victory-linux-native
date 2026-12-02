//! Debugging aid: scripted keys for unattended runs (`VICTORY_KEYS`), with
//! or without focus. The list is comma-separated `<when>:<key>` entries;
//! each press holds the key for 0.2 s. `<when>` is a condition, then
//! modifiers joined with `&`:
//!
//! - `20` or `time=20`: 20 s after input starts (the first poll)
//! - `frame=130`: once 130 frames were presented
//! - `open=story000.rpf`: once the title opens (or tries to open) a file
//!   whose path holds this text (any case, `/` or `\`)
//! - `after=2`: the press comes that long after the condition holds
//! - `every=1`: pressed again this often (0.4 s at least) ...
//! - `until=<condition>`: ... until that holds (looked at before each press)
//! - `times=5`: ... this many presses at most
//!
//! A key is a letter, a digit, or `Enter`, `Esc`, `Tab`, `Back`, `Up`,
//! `Down`, `Left`, `Right` (the stand-in pad's table maps them to buttons),
//! or `F1` (the settings menu, `victory_gpu::menu`), or `F9` and `F10` (the
//! capture keys, `victory_gpu::sighting`: `frame=200:F9` saves the picture
//! of frame 200 or the one after and lists the frame after that).
//! Each press is logged with its frame, so a run's log shows when the title
//! got it. Example, A from frame 120 every second until the title opens the
//! pack it loads once the account picker is answered:
//! `frame=120&every=1&until=open=core_restofworld001:Enter`.

use std::time::Duration;

/// How long a press holds its key.
const HOLD: Duration = Duration::from_millis(200);
/// The shortest repeat: the title must see the key up between presses.
const SHORTEST_REPEAT: Duration = Duration::from_millis(400);

#[derive(Clone, Debug, PartialEq)]
enum Condition {
    /// Since input started.
    Time(Duration),
    /// Frames presented.
    Frame(u64),
    /// A file whose path holds this (lower case, `/` separators) was opened.
    Open(String),
}

/// What conditions are tested against.
struct World<'a> {
    /// Since input started.
    now: Duration,
    frame: u64,
    opened: &'a dyn Fn(&str) -> bool,
}

impl Condition {
    fn holds(&self, world: &World) -> bool {
        match self {
            Condition::Time(at) => world.now >= *at,
            Condition::Frame(n) => world.frame >= *n,
            Condition::Open(text) => (world.opened)(text),
        }
    }
}

#[derive(Clone, Debug)]
struct Entry {
    /// As written, for the log.
    text: String,
    start: Condition,
    after: Duration,
    every: Option<Duration>,
    until: Option<Condition>,
    times: u32,
    key: u8,
    /// When the next press starts (once `start` held), and when the one
    /// being held ends.
    next: Option<Duration>,
    held_until: Option<Duration>,
    armed: bool,
    presses: u32,
}

impl Entry {
    /// Brings the entry to `world.now`: whether its key is down, and
    /// whether a press started now.
    fn step(&mut self, world: &World) -> (bool, bool) {
        if !self.armed && self.start.holds(world) {
            self.armed = true;
            self.next = Some(world.now + self.after);
        }
        if self.held_until.is_some_and(|end| world.now >= end) {
            self.held_until = None;
        }
        let mut started = false;
        if let (None, Some(at)) = (self.held_until, self.next.filter(|&at| world.now >= at)) {
            if self.until.as_ref().is_some_and(|c| c.holds(world)) {
                self.next = None;
            } else {
                self.held_until = Some(world.now + HOLD);
                self.presses += 1;
                started = true;
                // A late poll does not bunch the next presses up.
                self.next = self.every.filter(|_| self.presses < self.times).map(|every| {
                    let next = at + every;
                    if next > world.now + HOLD { next } else { world.now + every }
                });
            }
        }
        (self.held_until.is_some(), started)
    }
}

fn key(name: &str) -> Option<u8> {
    Some(match name {
        "Enter" => 0x0D,
        "Esc" => 0x1B,
        "Tab" => 0x09,
        "Back" => 0x08,
        "Up" => 0x26,
        "Down" => 0x28,
        "Left" => 0x25,
        "Right" => 0x27,
        // The settings menu (`victory_gpu::menu`).
        "F1" => 0x70,
        // The capture keys (`victory_gpu::sighting`): a picture; a picture
        // and the next frame's targets.
        "F9" => 0x78,
        "F10" => 0x79,
        k if k.len() == 1 && k.as_bytes()[0].is_ascii_alphanumeric() => {
            k.as_bytes()[0].to_ascii_uppercase()
        }
        _ => return None,
    })
}

fn seconds(text: &str) -> Option<Duration> {
    Duration::try_from_secs_f64(text.trim().parse().ok()?).ok()
}

/// A path as conditions compare it.
fn normalised(path: &str) -> String {
    path.to_lowercase().replace('\\', "/")
}

fn condition(text: &str) -> Option<Condition> {
    let text = text.trim();
    if let Some(at) = seconds(text) {
        return Some(Condition::Time(at));
    }
    let (name, value) = text.split_once('=')?;
    match name.trim() {
        "time" => seconds(value).map(Condition::Time),
        "frame" => value.trim().parse().ok().map(Condition::Frame),
        "open" if !value.trim().is_empty() => Some(Condition::Open(normalised(value.trim()))),
        _ => None,
    }
}

fn entry(text: &str) -> Option<Entry> {
    // The key follows the last colon (a path may hold one).
    let (when, name) = text.rsplit_once(':')?;
    let mut parts = when.split('&');
    let mut entry = Entry {
        text: text.trim().to_owned(),
        start: condition(parts.next()?)?,
        after: Duration::ZERO,
        every: None,
        until: None,
        times: u32::MAX,
        key: key(name.trim())?,
        next: None,
        held_until: None,
        armed: false,
        presses: 0,
    };
    for part in parts {
        let (name, value) = part.split_once('=')?;
        match name.trim() {
            "after" => entry.after = seconds(value)?,
            "every" => entry.every = Some(seconds(value)?.max(SHORTEST_REPEAT)),
            "until" => entry.until = Some(condition(value)?),
            "times" => entry.times = value.trim().parse().ok().filter(|&n| n > 0)?,
            _ => return None,
        }
    }
    if entry.every.is_none() {
        entry.times = 1;
    }
    Some(entry)
}

/// The entries of a `VICTORY_KEYS` list, and the ones that do not parse.
fn parse(list: &str) -> (Vec<Entry>, Vec<String>) {
    let mut entries = Vec::new();
    let mut rejected = Vec::new();
    for text in list.split(',').map(str::trim).filter(|t| !t.is_empty()) {
        match entry(text) {
            Some(e) => entries.push(e),
            None => rejected.push(text.to_owned()),
        }
    }
    (entries, rejected)
}

/// The file texts the entries wait for.
fn watched(entries: &[Entry]) -> Vec<String> {
    let mut texts: Vec<String> = entries
        .iter()
        .flat_map(|e| [Some(&e.start), e.until.as_ref()])
        .filter_map(|c| match c {
            Some(Condition::Open(text)) => Some(text.clone()),
            _ => None,
        })
        .collect();
    texts.sort();
    texts.dedup();
    texts
}

#[cfg(feature = "diagnostics")]
mod live {
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{LazyLock, Mutex};
    use std::time::Instant;

    use super::*;

    struct Script {
        /// Input start (the first poll), and the entries.
        state: Mutex<(Option<Instant>, Vec<Entry>)>,
        /// Watched file texts, and whether one was opened.
        watches: Vec<(String, AtomicBool)>,
    }

    static SCRIPT: LazyLock<Script> = LazyLock::new(|| {
        let list = std::env::var("VICTORY_KEYS").unwrap_or_default();
        let (entries, rejected) = parse(&list);
        if !rejected.is_empty() {
            tracing::warn!(?rejected, "VICTORY_KEYS: entries that do not parse are ignored");
        }
        let watches = watched(&entries)
            .into_iter()
            .map(|t| (t, AtomicBool::new(false)))
            .collect();
        Script {
            state: Mutex::new((None, entries)),
            watches,
        }
    });

    /// The scripted keys down now (virtual keys).
    pub(crate) fn keys_down() -> Vec<u8> {
        let script = &*SCRIPT;
        let mut state = script.state.lock().unwrap_or_else(|e| e.into_inner());
        let (start, entries) = &mut *state;
        if entries.is_empty() {
            return Vec::new();
        }
        let opened = |text: &str| {
            script
                .watches
                .iter()
                .any(|(t, seen)| t == text && seen.load(Ordering::Relaxed))
        };
        let world = World {
            now: start.get_or_insert_with(Instant::now).elapsed(),
            frame: victory_gpu::queue::presented(),
            opened: &opened,
        };
        let mut down = Vec::new();
        for entry in entries.iter_mut() {
            let (held, started) = entry.step(&world);
            if started {
                tracing::info!(
                    entry = entry.text.as_str(),
                    press = entry.presses,
                    frame = world.frame,
                    secs = format_args!("{:.2}", world.now.as_secs_f64()),
                    "scripted key pressed"
                );
            }
            if held && !down.contains(&entry.key) {
                down.push(entry.key);
            }
        }
        down
    }

    /// A file was opened: `path` is called for its path only if an entry
    /// still waits for one.
    pub(crate) fn opened_with(path: impl FnOnce() -> Option<String>) {
        let watches = &SCRIPT.watches;
        if watches.iter().all(|(_, seen)| seen.load(Ordering::Relaxed)) {
            return;
        }
        let Some(path) = path() else { return };
        let path = normalised(&path);
        for (text, seen) in watches {
            if !seen.load(Ordering::Relaxed) && path.contains(text.as_str()) {
                seen.store(true, Ordering::Relaxed);
                tracing::info!(
                    path = path.as_str(),
                    watch = text.as_str(),
                    "scripted keys: a watched file was opened"
                );
            }
        }
    }

    /// A NUL-terminated UTF-16 path as text.
    pub(crate) fn wide_text(path: *const u16) -> Option<String> {
        if path.is_null() {
            return None;
        }
        // SAFETY: callers pass the title's NUL-terminated path.
        unsafe {
            let len = (0..).take_while(|&i| *path.add(i) != 0).count();
            Some(String::from_utf16_lossy(std::slice::from_raw_parts(path, len)))
        }
    }
}

#[cfg(feature = "diagnostics")]
pub(crate) use live::{keys_down, opened_with, wide_text};

#[cfg(test)]
mod tests {
    use super::*;

    fn ms(n: u64) -> Duration {
        Duration::from_millis(n)
    }

    /// Runs `entries` from 0 to `until` in 8 ms polls (the input poll);
    /// returns when each press started (ms) and its frame.
    fn run(
        entries: &mut [Entry],
        until: u64,
        frame_at: impl Fn(u64) -> u64,
        opened_at: impl Fn(&str, u64) -> bool,
    ) -> Vec<(u64, u8)> {
        let mut presses = Vec::new();
        for t in (0..=until).step_by(8) {
            let opened = |text: &str| opened_at(text, t);
            let world = World { now: ms(t), frame: frame_at(t), opened: &opened };
            for e in entries.iter_mut() {
                if e.step(&world).1 {
                    presses.push((t, e.key));
                }
            }
        }
        presses
    }

    #[test]
    fn seconds_entries_press_once_as_before() {
        let (mut entries, rejected) = parse("20:Enter, 30:Enter,40:x");
        assert!(rejected.is_empty());
        let presses = run(&mut entries, 45_000, |_| 0, |_, _| false);
        assert_eq!(presses, vec![(20_000, 0x0D), (30_000, 0x0D), (40_000, b'X')]);
        // Held for 0.2 s, then up.
        let mut e = entry("1:Enter").unwrap();
        let never = |_: &str| false;
        let world = |t| World { now: ms(t), frame: 0, opened: &never };
        assert_eq!(e.step(&world(1_000)), (true, true));
        assert_eq!(e.step(&world(1_150)), (true, false));
        assert_eq!(e.step(&world(1_200)), (false, false));
        assert_eq!(e.step(&world(5_000)), (false, false));
    }

    #[test]
    fn repeats_until_a_file_is_opened() {
        let (mut entries, _) = parse("frame=120&every=1&until=open=core_restofworld001:Enter");
        assert_eq!(watched(&entries), vec!["core_restofworld001".to_owned()]);
        // 30 frames a second; the pack opens at 6.5 s.
        let presses = run(
            &mut entries,
            20_000,
            |t| t * 30 / 1000,
            |text, t| text == "core_restofworld001" && t >= 6_500,
        );
        let times: Vec<u64> = presses.iter().map(|p| p.0).collect();
        assert_eq!(times, vec![4_000, 5_000, 6_000]);
    }

    #[test]
    fn after_and_times_bound_the_presses() {
        let (mut entries, _) = parse("open=Story000\\Story000.rpf&after=2&every=0.1&times=3:Esc");
        // The repeat is held to 0.4 s; paths match in any case and slash.
        let presses = run(&mut entries, 10_000, |_| 0, |text, t| {
            text == "story000/story000.rpf" && t >= 1_000
        });
        let times: Vec<u64> = presses.iter().map(|p| p.0).collect();
        assert_eq!(times, vec![3_000, 3_400, 3_800]);
        assert!(presses.iter().all(|p| p.1 == 0x1B));
    }

    #[test]
    fn frame_conditions_wait_for_frames() {
        let (mut entries, _) = parse("frame=100:Enter,time=1.5:Back");
        // 10 frames a second: frame 100 at 10 s.
        let presses = run(&mut entries, 12_000, |t| t / 100, |_, _| false);
        assert_eq!(presses, vec![(1_504, 0x08), (10_000, 0x0D)]);
    }

    #[test]
    fn bad_entries_are_reported() {
        let list = "20:Enter,20:Bogus,frame=x:Enter,open=:Enter,1&every=1&sometimes=2:Enter,nothing";
        let (entries, rejected) = parse(list);
        assert_eq!(entries.len(), 1);
        assert_eq!(rejected.len(), 5);
        // A path with a colon keeps it.
        let e = entry("open=G:\\pack\\story000.rpf:Enter").unwrap();
        assert_eq!(e.text, "open=G:\\pack\\story000.rpf:Enter");
        assert_eq!(e.start, Condition::Open("g:/pack/story000.rpf".to_owned()));
    }

    #[test]
    fn f1_drives_the_settings_menu() {
        let (entries, rejected) = parse("frame=300:F1,frame=330:Down,frame=345:Right,frame=380:Esc");
        assert!(rejected.is_empty());
        assert_eq!(entries.iter().map(|e| e.key).collect::<Vec<_>>(), [0x70, 0x28, 0x27, 0x1B]);
        assert_eq!(key("F2"), None);
    }

    #[test]
    fn f9_and_f10_ask_for_sightings() {
        let (entries, rejected) = parse("frame=200:F9,frame=400:F10");
        assert!(rejected.is_empty());
        assert_eq!(entries.iter().map(|e| e.key).collect::<Vec<_>>(), [0x78, 0x79]);
        assert_eq!(key("F11"), None);
    }
}
