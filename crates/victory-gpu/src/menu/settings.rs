//! The settings the menu offers, the file it keeps them in, and the reading
//! of that file.
//!
//! The file is written from inside the sandbox, by the process the
//! untrusted title runs in, so for the launcher it is untrusted data: the
//! launcher (`tools/linux/victory-sandbox.sh`, `settings_read`) never sources or
//! evaluates it. It takes only `NAME=value` lines whose name is in its own
//! list and whose value is one of that name's words, ignoring everything
//! else. [`parse_file`] is the same reading in Rust, and a test runs both
//! over the same files and compares; another holds this table equal to the
//! launcher's list.
//!
//! The list holds switches a player can understand, nothing that loosens a
//! guard: no VRAM caps or reserves, temperature or power settings, paths,
//! binds, binaries, `VKD3D_*` or `LD_*` (a test checks the names).

use std::io::Write as _;
use std::path::Path;

/// The exit status that asks the launcher to start the title again (the
/// menu's RESTART NOW); `EX_TEMPFAIL`, which nothing else here uses.
pub const RESTART_STATUS: i32 = 75;

/// One value of a setting: the word in the file and the environment, and
/// how the menu shows it.
pub(crate) struct Choice {
    pub value: &'static str,
    pub shown: &'static str,
}

const fn choice(value: &'static str, shown: &'static str) -> Choice {
    Choice { value, shown }
}

/// A setting: its switch, label, values, help, and how the runtime reads
/// the switch's text ([`Setting::now`]).
pub(crate) struct Setting {
    pub name: &'static str,
    pub label: &'static str,
    pub choices: &'static [Choice],
    /// Applies at once (the counter), not only at the next start.
    pub live: bool,
    /// One of the picture fixes (listed under their own heading).
    pub fix: bool,
    pub about: [&'static str; 2],
    /// The choice the switch's text (`None`: unset) selects, read as the
    /// runtime reads it; `None` for a value the menu does not offer.
    pub now: fn(Option<&str>) -> Option<usize>,
}

fn trimmed(text: Option<&str>) -> &str {
    text.map_or("", str::trim)
}

/// `VICTORY_CONSOLE`: read from `crate::console::current()` at the start;
/// this is for the tests and a start without the launcher.
fn console_now(text: Option<&str>) -> Option<usize> {
    match crate::console::Console::parse(trimmed(text)) {
        Some(crate::console::Console::SeriesS) => Some(0),
        Some(crate::console::Console::SeriesX) => Some(1),
        None => None,
    }
}

/// `VICTORY_RENDER_SCALE` (apps/victory run.rs, `victory_game::scale`):
/// unset or empty keeps the title's own scale; up to 0.667 is taken as 2/3.
fn scale_now(text: Option<&str>) -> Option<usize> {
    let text = trimmed(text);
    if text.is_empty() {
        return Some(2);
    }
    match text.parse::<f32>() {
        Ok(v) if (v - 0.5).abs() < 1e-6 => Some(0),
        Ok(v) if (0.666..=0.667).contains(&v) => Some(1),
        _ => None,
    }
}

/// `VICTORY_FPS_OVERLAY` (`crate::fps_overlay`): on unless `0`.
fn counter_now(text: Option<&str>) -> Option<usize> {
    Some(usize::from(text.is_some_and(|v| v.trim() == "0")))
}

/// `VICTORY_HOST_RT` (`crate::host_rt::wanted`).
fn host_rt_now(text: Option<&str>) -> Option<usize> {
    match trimmed(text) {
        "" | "0" | "off" => Some(0),
        "probes" => Some(1),
        _ => None,
    }
}

/// `VICTORY_SKIP_BINK` (victory-hle `bink`): empty or `0` plays; `intro`
/// (what SKIP writes) and `1` (which also stops the movies of the world,
/// a television's clips: only from the environment) both show as SKIP.
fn bink_now(text: Option<&str>) -> Option<usize> {
    match trimmed(text) {
        "" | "0" => Some(0),
        "intro" | "1" => Some(1),
        _ => None,
    }
}

/// `VICTORY_AMBIENT_GI` (`crate::ambient::parse_gi`).
fn gi_now(text: Option<&str>) -> Option<usize> {
    match trimmed(text) {
        "1" => Some(0),
        "" | "0" => Some(1),
        v if v.eq_ignore_ascii_case("on") => Some(0),
        v if v.eq_ignore_ascii_case("off") => Some(1),
        _ => None,
    }
}

/// `VICTORY_AMBIENT_REFLECT` (`crate::ambient::parse_reflect`): a cap of
/// 0.5 is the launcher's; unset, empty, `off` or a cap of 0 is off.
fn reflect_now(text: Option<&str>) -> Option<usize> {
    let text = trimmed(text);
    if text.is_empty() || text.eq_ignore_ascii_case("off") {
        return Some(1);
    }
    match text.parse::<f32>() {
        Ok(0.0) => Some(1),
        Ok(v) if (v - 0.5).abs() < 1e-6 => Some(0),
        _ => None,
    }
}

/// `VICTORY_TEXTURE_STANDIN` (`crate::standin`): on only for `1`.
fn standin_now(text: Option<&str>) -> Option<usize> {
    Some(usize::from(text != Some("1")))
}

/// `VICTORY_UAV_DEPTH_GUARD` (`crate::draw`): `1`, `all` or `on`.
fn depth_guard_now(text: Option<&str>) -> Option<usize> {
    let v = trimmed(text);
    Some(usize::from(!(v == "1" || v.eq_ignore_ascii_case("all") || v.eq_ignore_ascii_case("on"))))
}

/// `VICTORY_GPU_FILLED` (`crate::filled`): `1` on, `2` a diagnostics
/// mode the menu does not offer.
fn filled_now(text: Option<&str>) -> Option<usize> {
    match text {
        Some("1") => Some(0),
        Some("2") => None,
        _ => Some(1),
    }
}

const ON_OFF: &[Choice] = &[choice("1", "ON"), choice("0", "OFF")];

/// The settings, in the menu's order. The launcher's list
/// (`settings_allowed` in `tools/linux/victory-sandbox.sh`) holds the same
/// names and values.
pub(crate) const SETTINGS: [Setting; 10] = [
    Setting {
        name: "VICTORY_CONSOLE",
        label: "CONSOLE PROFILE",
        choices: &[choice("series-s", "SERIES S"), choice("series-x", "SERIES X")],
        live: false,
        fix: false,
        about: [
            "SERIES S IS FASTER AND TAKES ABOUT 2 GB LESS VIDEO MEMORY.",
            "A PROFILE'S FIRST START MAKES PIPELINES FOR MINUTES.",
        ],
        now: console_now,
    },
    Setting {
        name: "VICTORY_RENDER_SCALE",
        label: "RENDER SCALE",
        choices: &[choice("0.5", "0.5 (HALF)"), choice("0.667", "0.667 (2/3)"), choice("own", "TITLE'S OWN")],
        live: false,
        fix: false,
        about: [
            "THE SIZE THE WORLD IS DRAWN AT. LARGER IS SHARPER, SLOWER",
            "AND TAKES MORE VIDEO MEMORY. THE TITLE'S OWN STAYS AT 2/3.",
        ],
        now: scale_now,
    },
    Setting {
        name: "VICTORY_FPS_OVERLAY",
        label: "FRAME-RATE COUNTER",
        choices: ON_OFF,
        live: true,
        fix: false,
        about: ["FRAMES A SECOND AND MS A FRAME AT THE TOP LEFT.", "CHANGES AT ONCE."],
        now: counter_now,
    },
    Setting {
        name: "VICTORY_HOST_RT",
        label: "HARDWARE RAY TRACING",
        choices: &[choice("off", "OFF"), choice("probes", "ON")],
        live: false,
        fix: false,
        about: [
            "THE GAME'S LIGHT, SHADOWS AND REFLECTIONS TRACED ON THE",
            "CARD (ON BY DEFAULT). OFF IS FASTER AND LESS ACCURATE.",
        ],
        now: host_rt_now,
    },
    Setting {
        name: "VICTORY_SKIP_BINK",
        label: "INTRO VIDEOS",
        choices: &[choice("0", "PLAY"), choice("intro", "SKIP")],
        live: false,
        fix: false,
        about: [
            "SKIP: THE INTRO'S MOVIES STOP AFTER THEIR FIRST FRAME.",
            "MOVIES IN THE WORLD (A TELEVISION) PLAY EITHER WAY.",
        ],
        now: bink_now,
    },
    Setting {
        name: "VICTORY_AMBIENT_GI",
        label: "BOUNCE LIGHT",
        choices: ON_OFF,
        live: false,
        fix: true,
        about: ["LIGHT BOUNCED FROM THE LAST FRAME'S COLOURS, IN PLACE OF", "THE RAYS THE CONSOLE TRACES."],
        now: gi_now,
    },
    Setting {
        name: "VICTORY_AMBIENT_REFLECT",
        label: "REFLECTION HOLD",
        choices: &[choice("0.5", "ON"), choice("off", "OFF")],
        live: false,
        fix: true,
        about: ["REFLECTIONS HELD TO THE AMBIENT LIGHT. OFF: OPEN SKY IN", "EVERY REFLECTION (GLOWING EYES)."],
        now: reflect_now,
    },
    Setting {
        name: "VICTORY_TEXTURE_STANDIN",
        label: "TEXTURE STAND-INS",
        choices: ON_OFF,
        live: false,
        fix: true,
        about: ["A TEXTURE NOT READY YET IS DRAWN BLURRY, NEVER BLACK.", ""],
        now: standin_now,
    },
    Setting {
        name: "VICTORY_UAV_DEPTH_GUARD",
        label: "DEPTH TEST ON WRITES",
        choices: ON_OFF,
        live: false,
        fix: true,
        about: ["GLASS AND DECALS WRITE MEMORY ONLY WHERE THEY ARE SEEN,", "AS ON THE CONSOLE."],
        now: depth_guard_now,
    },
    Setting {
        name: "VICTORY_GPU_FILLED",
        label: "GPU-FILLED TEXTURES",
        choices: ON_OFF,
        live: false,
        fix: true,
        about: ["TEXTURES THE CARD FILLED ARE KEPT AS IT FILLED THEM.", "OFF: MOSAIC FACES COME BACK."],
        now: filled_now,
    },
];

/// The setting called `name`.
pub(crate) fn find(name: &str) -> Option<usize> {
    SETTINGS.iter().position(|s| s.name == name)
}

/// The file's limits, the launcher's too: bytes read, lines read, bytes a
/// line. Past them nothing is taken.
pub(crate) const MOST_BYTES: usize = 4096;
pub(crate) const MOST_LINES: usize = 64;
pub(crate) const LONGEST_LINE: usize = 200;

/// A line's name: `VICTORY_` and 1 to 40 of `A-Z 0-9 _`.
fn good_name(name: &[u8]) -> bool {
    name.strip_prefix(b"VICTORY_").is_some_and(|rest| {
        (1..=40).contains(&rest.len()) && rest.iter().all(|&b| b.is_ascii_uppercase() || b.is_ascii_digit() || b == b'_')
    })
}

/// A line's value: 1 to 12 of `a-z 0-9 . -`.
pub(crate) fn good_value(value: &[u8]) -> bool {
    (1..=12).contains(&value.len())
        && value.iter().all(|&b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'.' || b == b'-')
}

/// The choice line `line` (without its newline) sets: (setting, choice).
fn line_entry(line: &[u8]) -> Option<(usize, usize)> {
    if line.len() > LONGEST_LINE || !line.iter().all(|&b| (0x20..=0x7E).contains(&b)) {
        return None;
    }
    let eq = line.iter().position(|&b| b == b'=')?;
    let (name, value) = (&line[..eq], &line[eq + 1..]);
    if !good_name(name) || !good_value(value) {
        return None;
    }
    let setting = find(std::str::from_utf8(name).ok()?)?;
    let choice = SETTINGS[setting].choices.iter().position(|c| c.value.as_bytes() == value)?;
    Some((setting, choice))
}

/// What a settings file says, read as the launcher reads it: the first
/// [`MOST_BYTES`] bytes, of them the first [`MOST_LINES`] lines that end
/// in a newline (a last line without one may be cut: not taken), each an
/// exact `NAME=value` of the table. A setting's last line wins; settings
/// come in the order they first appeared.
pub(crate) fn parse_file(bytes: &[u8]) -> Vec<(usize, usize)> {
    let bytes = &bytes[..bytes.len().min(MOST_BYTES)];
    let mut entries: Vec<(usize, usize)> = Vec::new();
    let lines = bytes.split_inclusive(|&b| b == b'\n').filter(|l| l.ends_with(b"\n"));
    for line in lines.take(MOST_LINES) {
        let Some((setting, choice)) = line_entry(&line[..line.len() - 1]) else {
            continue;
        };
        match entries.iter_mut().find(|e| e.0 == setting) {
            Some(e) => e.1 = choice,
            None => entries.push((setting, choice)),
        }
    }
    entries
}

/// The file's first line.
pub(crate) const HEADER: &str = "# VIctory settings menu (F1). The launcher takes only NAME=value lines from its own list.";

/// The file's text for `entries` (setting, choice), in the table's order;
/// an entry out of the table is left out.
pub(crate) fn file_text(entries: &[(usize, usize)]) -> String {
    let mut text = format!("{HEADER}\n");
    for (i, setting) in SETTINGS.iter().enumerate() {
        let Some(&(_, choice)) = entries.iter().rev().find(|e| e.0 == i) else {
            continue;
        };
        if let Some(c) = setting.choices.get(choice) {
            text.push_str(setting.name);
            text.push('=');
            text.push_str(c.value);
            text.push('\n');
        }
    }
    text
}

/// Writes `entries` to `path` whole or not at all: into `<path>.new`, then
/// renamed over `path`. No fsync: this runs on the input thread under the
/// menu's lock, and the launcher reads the file after this process ended
/// (the page cache has it); a file lost or cut by a power cut only reads
/// as fewer entries.
pub(crate) fn write_file(path: &Path, entries: &[(usize, usize)]) -> std::io::Result<()> {
    let text = file_text(entries);
    let mut new = path.as_os_str().to_owned();
    new.push(".new");
    let new = std::path::PathBuf::from(new);
    let written = (|| {
        let mut file = std::fs::File::create(&new)?;
        file.write_all(text.as_bytes())?;
        drop(file);
        std::fs::rename(&new, path)
    })();
    if written.is_err() {
        let _ = std::fs::remove_file(&new);
    }
    written
}

/// Reads the file at `path` (its first [`MOST_BYTES`] bytes); nothing when
/// it cannot be read.
pub(crate) fn read_file(path: &Path) -> Vec<(usize, usize)> {
    use std::io::Read as _;
    let mut bytes = Vec::with_capacity(MOST_BYTES);
    match std::fs::File::open(path).and_then(|f| f.take(MOST_BYTES as u64).read_to_end(&mut bytes)) {
        Ok(_) => parse_file(&bytes),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Vec::new(),
        Err(e) => {
            tracing::warn!(path = %path.display(), error = %e, "settings menu: the settings file could not be read");
            Vec::new()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The launcher (our own code), which holds the launcher's list and
    /// reading between marker lines.
    pub(crate) const LAUNCHER: &str = include_str!("../../../../tools/linux/victory-sandbox.sh");

    /// The launcher's lines between `# --- settings menu: <what> begin`
    /// and its end marker.
    pub(crate) fn launcher_block(what: &str) -> String {
        let begin = format!("# --- settings menu: {what} begin ---");
        let end = format!("# --- settings menu: {what} end ---");
        let mut block = String::new();
        let mut inside = false;
        for line in LAUNCHER.lines() {
            if line.trim() == begin {
                inside = true;
            } else if line.trim() == end {
                return block;
            } else if inside {
                block.push_str(line);
                block.push('\n');
            }
        }
        panic!("no {what} block in the launcher");
    }

    fn entries(text: &[u8]) -> Vec<(&'static str, &'static str)> {
        parse_file(text)
            .into_iter()
            .map(|(s, c)| (SETTINGS[s].name, SETTINGS[s].choices[c].value))
            .collect()
    }

    #[test]
    fn the_table_is_the_launchers_list() {
        let block = launcher_block("list");
        let listed: Vec<Vec<&str>> = block
            .lines()
            .filter_map(|l| l.trim().strip_prefix('\'').and_then(|l| l.strip_suffix('\'')))
            .map(|l| l.split_whitespace().collect())
            .collect();
        let ours: Vec<Vec<&str>> = SETTINGS
            .iter()
            .map(|s| std::iter::once(s.name).chain(s.choices.iter().map(|c| c.value)).collect())
            .collect();
        assert_eq!(listed, ours);
    }

    #[test]
    fn the_restart_status_is_the_launchers() {
        let block = launcher_block("restart");
        assert!(block.contains(&format!("menu_restart_status={RESTART_STATUS}")), "{block}");
    }

    #[test]
    fn no_setting_loosens_a_guard() {
        for s in &SETTINGS {
            for word in ["VRAM", "TEMP", "POWER", "SETTINGS", "MENU", "PAUSE", "CAP_", "RESERVE", "MIP", "LIMIT", "_MB", "PATH"] {
                assert!(!s.name.contains(word), "{}", s.name);
            }
            for end in ["_DIR", "_FILE", "_BIN", "_EXE", "_SRC", "_LIB", "_DXBC", "_VKD3D", "_CONFIG"] {
                assert!(!s.name.ends_with(end), "{}", s.name);
            }
            assert!(good_name(s.name.as_bytes()), "{}", s.name);
            assert!(s.choices.len() >= 2);
            for (i, c) in s.choices.iter().enumerate() {
                assert!(good_value(c.value.as_bytes()), "{}={}", s.name, c.value);
                for (j, d) in s.choices.iter().enumerate() {
                    assert!(i == j || !d.value.starts_with(c.value), "{}: {} and {}", s.name, c.value, d.value);
                }
                // Each offered value reads back as itself.
                let read = (s.now)(Some(if c.value == "own" { "" } else { c.value }));
                assert_eq!(read, Some(i), "{}={}", s.name, c.value);
            }
        }
        for prefix in ["VKD3D_", "LD_", "DXVK_", "SDL_", "VK_", "WINE", "__GL"] {
            assert!(SETTINGS.iter().all(|s| !s.name.starts_with(prefix)));
        }
    }

    #[test]
    fn the_runtimes_readings_of_each_switch() {
        let now = |name: &str, text: Option<&str>| (SETTINGS[find(name).unwrap()].now)(text);
        assert_eq!(now("VICTORY_RENDER_SCALE", None), Some(2));
        assert_eq!(now("VICTORY_RENDER_SCALE", Some(" 0.50 ")), Some(0));
        assert_eq!(now("VICTORY_RENDER_SCALE", Some("0.6667")), Some(1));
        assert_eq!(now("VICTORY_RENDER_SCALE", Some("0.4")), None);
        assert_eq!(now("VICTORY_FPS_OVERLAY", None), Some(0));
        assert_eq!(now("VICTORY_FPS_OVERLAY", Some(" 0")), Some(1));
        assert_eq!(now("VICTORY_HOST_RT", None), Some(0));
        assert_eq!(now("VICTORY_HOST_RT", Some("structures")), None);
        assert_eq!(now("VICTORY_AMBIENT_GI", None), Some(1));
        assert_eq!(now("VICTORY_AMBIENT_GI", Some("ON")), Some(0));
        assert_eq!(now("VICTORY_AMBIENT_REFLECT", None), Some(1));
        assert_eq!(now("VICTORY_AMBIENT_REFLECT", Some("0")), Some(1));
        assert_eq!(now("VICTORY_AMBIENT_REFLECT", Some("0.3,0.1")), None);
        assert_eq!(now("VICTORY_TEXTURE_STANDIN", Some(" 1")), Some(1));
        assert_eq!(now("VICTORY_UAV_DEPTH_GUARD", Some("all")), Some(0));
        assert_eq!(now("VICTORY_GPU_FILLED", Some("2")), None);
        assert_eq!(now("VICTORY_GPU_FILLED", None), Some(1));
        assert_eq!(now("VICTORY_SKIP_BINK", Some("yes")), None);
        assert_eq!(now("VICTORY_SKIP_BINK", None), Some(0));
        assert_eq!(now("VICTORY_SKIP_BINK", Some("intro")), Some(1));
        assert_eq!(now("VICTORY_SKIP_BINK", Some("1")), Some(1));
        assert_eq!(now("VICTORY_CONSOLE", Some("xss")), Some(0));
    }

    #[test]
    fn the_file_is_read_strictly() {
        assert_eq!(entries(b"VICTORY_CONSOLE=series-x\n"), [("VICTORY_CONSOLE", "series-x")]);
        for bad in [
            &b"VICTORY_CONSOLE = series-x\n"[..],
            b" VICTORY_CONSOLE=series-x\n",
            b"export VICTORY_CONSOLE=series-x\n",
            b"VICTORY_CONSOLE=$(touch x)\n",
            b"VICTORY_CONSOLE=`id`\n",
            b"VICTORY_CONSOLE=series-x;id\n",
            b"VICTORY_CONSOLE=\"series-x\"\n",
            b"VICTORY_CONSOLE=series-x\r\n",
            b"VICTORY_CONSOLE=\n",
            b"VICTORY_CONSOLE=series-x \n",
            b"VICTORY_CONSOLE=SERIES-X\n",
            b"VICTORY_CONSOLE=series-y\n",
            b"VICTORY_CONSOLE=series-s-x\n",
            b"VICTORY_CONSOL=series-x\n",
            b"VICTORY_CON\0SOLE=series-x\n",
            b"VICTORY_CONSOLE=series-\xc3\xa9\n",
            b"VICTORY_VRAM_CAP_MIB=0\n",
            b"LD_PRELOAD=x\n",
            b"VKD3D_CONFIG=x\n",
            b"VICTORY_BIN=x\n",
            b"VICTORY_CONSOLE=series-x=1\n",
            b"VICTORY_CONSOLE=series-x",
        ] {
            assert!(entries(bad).is_empty(), "{:?}", String::from_utf8_lossy(bad));
        }
        // The last of a name wins, in the order names first came.
        assert_eq!(
            entries(b"VICTORY_GPU_FILLED=0\nnoise\nVICTORY_CONSOLE=series-x\nVICTORY_GPU_FILLED=1\n"),
            [("VICTORY_GPU_FILLED", "1"), ("VICTORY_CONSOLE", "series-x")]
        );
        // Lines past the 64th are not read.
        let mut long = b"# x\n".repeat(63);
        long.extend_from_slice(b"VICTORY_CONSOLE=series-x\nVICTORY_GPU_FILLED=0\n");
        assert_eq!(entries(&long), [("VICTORY_CONSOLE", "series-x")]);
        // Bytes past the 4096th are not read: a line cut there is not taken.
        let mut big = vec![b'#'; 4096 - 10];
        big.extend_from_slice(b"\nVICTORY_CONSOLE=series-x\n");
        assert!(entries(&big).is_empty());
        // A line of more than 200 bytes is not taken.
        assert!(line_entry(b"VICTORY_CONSOLE=series-x").is_some());
        let mut wide = b"VICTORY_CONSOLE=series-x".to_vec();
        wide.extend(std::iter::repeat_n(b'x', 200));
        assert!(line_entry(&wide).is_none());
    }

    #[test]
    fn the_file_is_written_whole_with_only_listed_lines() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("settings.txt");
        let want = [(0, 1), (1, 2), (2, 1), (9, 1), (9, 0), (42, 0), (3, 9)];
        write_file(&path, &want).unwrap();
        let text = std::fs::read(&path).unwrap();
        assert!(text.len() < MOST_BYTES);
        assert!(text.starts_with(HEADER.as_bytes()));
        // One entry each, the last of a setting winning; out-of-table ones
        // and unknown choices are left out.
        assert_eq!(
            String::from_utf8(text.clone()).unwrap(),
            format!(
                "{HEADER}\nVICTORY_CONSOLE=series-x\nVICTORY_RENDER_SCALE=own\nVICTORY_FPS_OVERLAY=0\nVICTORY_GPU_FILLED=1\n"
            )
        );
        assert_eq!(parse_file(&text), [(0, 1), (1, 2), (2, 1), (9, 0)]);
        assert_eq!(read_file(&path), [(0, 1), (1, 2), (2, 1), (9, 0)]);
        let names: Vec<_> = std::fs::read_dir(dir.path()).unwrap().map(|e| e.unwrap().file_name()).collect();
        assert_eq!(names, ["settings.txt"]);
        // Every possible entry fits the limits.
        let all: Vec<(usize, usize)> = (0..SETTINGS.len()).map(|s| (s, SETTINGS[s].choices.len() - 1)).collect();
        let text = file_text(&all);
        assert!(text.len() < MOST_BYTES && text.lines().count() < MOST_LINES);
        assert!(text.lines().all(|l| l.len() <= LONGEST_LINE));
        assert_eq!(parse_file(text.as_bytes()), all);
        // No file: nothing; a folder that is not there: an error, no file.
        assert!(read_file(&dir.path().join("none")).is_empty());
        assert!(write_file(&dir.path().join("none/settings.txt"), &all).is_err());
    }

    /// The cases both readings are run over: (file bytes, why).
    pub(crate) fn cases() -> Vec<(Vec<u8>, &'static str)> {
        let mut cases: Vec<(Vec<u8>, &'static str)> = vec![
            (b"VICTORY_CONSOLE=series-x\n".to_vec(), "one line"),
            (file_text(&[(0, 0), (1, 1), (3, 1), (4, 1)]).into_bytes(), "the writer's file"),
            (b"VICTORY_CONSOLE=series-x".to_vec(), "no newline"),
            (b"VICTORY_CONSOLE=series-x\r\nVICTORY_GPU_FILLED=0\n".to_vec(), "carriage return"),
            (b"VICTORY_CON\0SOLE=series-x\nVICTORY_HOST_RT=prob\0es\n".to_vec(), "NUL bytes"),
            (b"VICTORY_SKIP_BINK=1\xff\nVICTORY_SKIP_BINK=\xc3\xa91\n".to_vec(), "high bytes"),
            (b"VICTORY_CONSOLE=$(id)\nVICTORY_CONSOLE=`id`\nVICTORY_CONSOLE=a;b\n".to_vec(), "shell"),
            (b" VICTORY_CONSOLE=series-x\nVICTORY_CONSOLE =series-x\nexport VICTORY_GPU_FILLED=0\n".to_vec(), "spaces"),
            (b"VICTORY_VRAM_CAP_MIB=0\nLD_PRELOAD=x\nVKD3D_CONFIG=x\nVICTORY_BIN=x\n".to_vec(), "guards"),
            (b"VICTORY_GPU_FILLED=0\nVICTORY_CONSOLE=series-x\nVICTORY_GPU_FILLED=1\n".to_vec(), "last wins"),
            (b"VICTORY_RENDER_SCALE=own\nVICTORY_RENDER_SCALE=0.4\nVICTORY_RENDER_SCALE=\n".to_vec(), "values"),
            (b"VICTORY_AMBIENT_REFLECT=0.5\n\n\nVICTORY_HOST_RT=probes\n".to_vec(), "blank lines"),
            (b"VICTORY_CONSOLE=series-x=1\nVICTORY_CONSOLE==series-x\nVICTORY_CONSOLE\n".to_vec(), "equals"),
            (b"victory_console=series-x\nVICTORY_CONSOLE=Series-X\n".to_vec(), "case"),
            (b"VICTORY_CONSOLE=series-s\n\x1b[31mVICTORY_GPU_FILLED=0\n".to_vec(), "escape"),
            (b"VICTORY_CONSOLE=series-s\nVICTORY_CONSOLE=series-x\\\nVICTORY_GPU_FILLED=0\n".to_vec(), "backslash"),
            (b"VICTORY_CONSOLE=series-x\n".repeat(80), "many lines"),
            (Vec::new(), "empty"),
        ];
        let mut long = b"# x\n".repeat(63);
        long.extend_from_slice(b"VICTORY_CONSOLE=series-x\nVICTORY_GPU_FILLED=0\n");
        cases.push((long, "64 lines"));
        let mut big = vec![b'#'; 4090];
        big.extend_from_slice(b"\nVICTORY_CONSOLE=series-x\nVICTORY_GPU_FILLED=0\n");
        cases.push((big, "4096 bytes"));
        let mut near = vec![b'#'; 4096 - 26];
        near.extend_from_slice(b"\nVICTORY_CONSOLE=series-x\n");
        cases.push((near, "ends at 4096 bytes"));
        let mut wide = b"VICTORY_GPU_FILLED=0\n".to_vec();
        wide.extend(std::iter::repeat_n(b'x', 300));
        wide.extend_from_slice(b"\nVICTORY_CONSOLE=series-x\n");
        cases.push((wide, "a wide line"));
        cases
    }

    /// The launcher's reading of `file`, by the launcher's own `settings_read`.
    #[cfg(unix)]
    fn launcher_read(file: &Path) -> Option<String> {
        let script = format!("set -euo pipefail\n{}\n{}\nsettings_read \"$1\"\n", launcher_block("list"), launcher_block("read"));
        let out = std::process::Command::new("bash")
            .args(["-c", &script, "bash"])
            .arg(file)
            .env_clear()
            .env("PATH", "/usr/bin:/bin")
            .output()
            .ok()?;
        assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
        Some(String::from_utf8(out.stdout).unwrap())
    }

    #[cfg(unix)]
    #[test]
    fn the_launcher_reads_the_file_as_we_do() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("settings.txt");
        let mut compared = 0;
        for (bytes, why) in cases() {
            std::fs::write(&file, &bytes).unwrap();
            let Some(theirs) = launcher_read(&file) else {
                eprintln!("no bash: the launcher's reading not compared");
                return;
            };
            let ours: String = parse_file(&bytes)
                .into_iter()
                .map(|(s, c)| format!("{} {}\n", SETTINGS[s].name, SETTINGS[s].choices[c].value))
                .collect();
            assert_eq!(theirs, ours, "{why}");
            compared += 1;
        }
        assert!(compared > 20);
        // A link or a folder is not read.
        std::fs::write(dir.path().join("real.txt"), b"VICTORY_CONSOLE=series-x\n").unwrap();
        let link = dir.path().join("link.txt");
        std::os::unix::fs::symlink(dir.path().join("real.txt"), &link).unwrap();
        assert_eq!(launcher_read(&link).unwrap(), "");
        assert_eq!(launcher_read(dir.path()).unwrap(), "");
        assert_eq!(launcher_read(&dir.path().join("none")).unwrap(), "");
    }
}
