//! Which console the title runs on. Titles pick settings (resolution,
//! memory budgets) by it, so the user chooses; Series X unless told.

use std::sync::atomic::{AtomicBool, Ordering};

const GIB: usize = 1 << 30;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum Console {
    #[default]
    SeriesX,
    SeriesS,
}

impl Console {
    /// Title memory in bytes: (GPU-optimal, standard). Series X in the
    /// advanced configuration; Series S has one range, counted as standard
    /// (7,776 MiB, the published console-mode figure).
    // shortcut: later system updates gave Series S titles more (amount not
    // published here); the title sizes nothing from this figure
    // (it goes by the device type), so update it if a title does.
    pub const fn title_memory(self) -> (usize, usize) {
        match self {
            Console::SeriesX => (10 * GIB, 7 * GIB / 2),
            Console::SeriesS => (0, 7_776 << 20),
        }
    }

    pub const fn name(self) -> &'static str {
        match self {
            Console::SeriesX => "Xbox Series X",
            Console::SeriesS => "Xbox Series S",
        }
    }

    /// The largest output mode the model offers a game: Series S renders
    /// games for 1440p at most (it shows 4K for video only).
    pub const fn largest_mode(self) -> (u32, u32) {
        match self {
            Console::SeriesX => (3840, 2160),
            Console::SeriesS => (2560, 1440),
        }
    }

    /// `series-x` or `series-s` (as `--console` takes them; `x`, `s`,
    /// `xsx`, `xss` too, any case).
    pub fn parse(text: &str) -> Option<Console> {
        match text.trim().to_ascii_lowercase().as_str() {
            "series-x" | "seriesx" | "x" | "xsx" => Some(Console::SeriesX),
            "series-s" | "seriess" | "s" | "xss" => Some(Console::SeriesS),
            _ => None,
        }
    }

    /// `VICTORY_CONSOLE`, for when the command line names no model.
    pub fn from_env() -> Option<Console> {
        let text = std::env::var("VICTORY_CONSOLE").ok()?;
        let console = Console::parse(&text);
        if console.is_none() {
            tracing::warn!(value = %text, "VICTORY_CONSOLE is not series-x or series-s; ignored");
        }
        console
    }
}

static SERIES_S: AtomicBool = AtomicBool::new(false);

/// Set before the title starts.
pub fn set(console: Console) {
    SERIES_S.store(console == Console::SeriesS, Ordering::Relaxed);
}

pub fn current() -> Console {
    if SERIES_S.load(Ordering::Relaxed) {
        Console::SeriesS
    } else {
        Console::SeriesX
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn models_parse_as_the_command_line_spells_them() {
        assert_eq!(Console::parse("series-s"), Some(Console::SeriesS));
        assert_eq!(Console::parse(" Series-X "), Some(Console::SeriesX));
        assert_eq!(Console::parse("XSS"), Some(Console::SeriesS));
        assert_eq!(Console::parse("one"), None);
        assert_eq!(Console::parse(""), None);
    }

    #[test]
    fn series_s_is_smaller_everywhere() {
        let (x, s) = (Console::SeriesX, Console::SeriesS);
        let total = |c: Console| c.title_memory().0 + c.title_memory().1;
        assert!(total(s) < total(x));
        assert_eq!(total(x), 27 * GIB / 2);
        assert_eq!(s.largest_mode(), (2560, 1440));
        assert_eq!(x.largest_mode(), (3840, 2160));
    }
}
