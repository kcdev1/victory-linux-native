//! Waits of ours that can stop the title for good, noted while they last,
//! for a watchdog that says in the log which thread waits on what once one
//! lasts too long (`crate::host::stall_watch`; it runs with
//! `crate::host::late`, or with `VICTORY_STALL_WATCH=1`).
//!
//! With submissions sent ahead, waits for the card, for the thread that
//! lands flights and for the submission lock are on several threads, and a
//! wait nobody ends freezes the title with nothing in the log: on Linux a
//! fence wait without an event blocks inside vkd3d-proton until the value
//! is reached, with no timeout. What the player sees about 30 s into such a
//! stall is the title's own hang watchdog ending the process with a write
//! to address 0 at `game_scarlett_master.exe+0x23cf683`.
//!
//! Only the bookkeeping is here (no device): [`Waits`] and [`Progress`].

use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};

/// One wait under way.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Wait {
    pub(crate) id: u64,
    /// The waiting thread, as the log's other lines name threads, and its
    /// name if it has one.
    pub(crate) thread: u32,
    pub(crate) name: Option<String>,
    /// What it waits for, and a number that goes with it (a fence value,
    /// lists, the reason of a settle).
    pub(crate) what: &'static str,
    pub(crate) value: u64,
    /// Since when (milliseconds, `crate::host::now_ms`).
    pub(crate) since: u64,
    /// How often the watchdog has named it.
    pub(crate) said: u32,
}

/// The waits under way, in the order they began.
#[derive(Default)]
pub(crate) struct Waits {
    waits: Vec<Wait>,
    next: u64,
}

impl Waits {
    /// A wait begins; its number, for [`Waits::end`].
    pub(crate) fn begin(&mut self, thread: u32, name: Option<String>, what: &'static str, value: u64, now: u64) -> u64 {
        self.next += 1;
        self.waits.push(Wait { id: self.next, thread, name, what, value, since: now, said: 0 });
        self.next
    }

    /// Wait `id` ended: how often the watchdog named it and since when it
    /// lasted, if it was under way.
    pub(crate) fn end(&mut self, id: u64) -> Option<Wait> {
        let at = self.waits.iter().position(|w| w.id == id)?;
        Some(self.waits.remove(at))
    }

    /// The waits that have lasted `limit` ms once more since the watchdog
    /// last named them (the first time at `limit`, then at twice that, and
    /// so on), noted as named; oldest first.
    pub(crate) fn overdue(&mut self, now: u64, limit: u64) -> Vec<Wait> {
        let limit = limit.max(1);
        let mut out = Vec::new();
        for wait in &mut self.waits {
            let lasted = now.saturating_sub(wait.since);
            if lasted >= limit.saturating_mul(u64::from(wait.said) + 1) {
                wait.said = (lasted / limit) as u32;
                out.push(wait.clone());
            }
        }
        out
    }

    /// Every wait under way (for the watchdog's line about one of them).
    pub(crate) fn all(&self) -> &[Wait] {
        &self.waits
    }
}

/// Whether a line of flights moves: flights the card has run are landed.
/// The watchdog asks once a second.
#[derive(Default)]
pub(crate) struct Progress {
    /// Landings so far when last asked, and since when flights the card
    /// has run waited with that count unchanged (0: none waited).
    landed: u64,
    waiting_since: u64,
    said: u32,
}

impl Progress {
    /// Asked at `now`: `ready` whether the first thing in the line is
    /// something the card has run (it can be landed), `landed` the landings
    /// so far. How long, in ms, landable flights have waited without a
    /// landing, when that reached `limit` once more since last said.
    pub(crate) fn stuck(&mut self, ready: bool, landed: u64, now: u64, limit: u64) -> Option<u64> {
        let limit = limit.max(1);
        if !ready || landed != self.landed {
            self.landed = landed;
            self.waiting_since = if ready { now } else { 0 };
            self.said = 0;
            return None;
        }
        if self.waiting_since == 0 {
            self.waiting_since = now.max(1);
            return None;
        }
        let lasted = now.saturating_sub(self.waiting_since);
        if lasted >= limit.saturating_mul(u64::from(self.said) + 1) {
            self.said = (lasted / limit) as u32;
            return Some(lasted);
        }
        None
    }
}

static WAITS: Mutex<Waits> = Mutex::new(Waits { waits: Vec::new(), next: 0 });

/// Whether waits are noted (the watchdog runs).
static ON: AtomicBool = AtomicBool::new(false);

fn waits() -> std::sync::MutexGuard<'static, Waits> {
    WAITS.lock().unwrap_or_else(|e| e.into_inner())
}

/// Waits are noted from now on.
pub(crate) fn start() {
    ON.store(true, Ordering::Release);
}

/// A wait under way; it ends when this is dropped.
pub(crate) struct Waiting(u64);

/// The calling thread begins to wait for `what` (`value` goes with it).
/// Nothing is noted while the watchdog does not run.
pub(crate) fn begin(what: &'static str, value: u64) -> Waiting {
    if !ON.load(Ordering::Acquire) {
        return Waiting(0);
    }
    let thread = std::thread::current();
    let name = thread.name().map(str::to_owned);
    let now = crate::host::now_ms();
    Waiting(waits().begin(crate::host::thread_id(), name, what, value, now))
}

impl Drop for Waiting {
    fn drop(&mut self) {
        if self.0 == 0 {
            return;
        }
        let ended = waits().end(self.0);
        if let Some(wait) = ended
            && wait.said > 0
        {
            tracing::warn!(
                thread = wait.thread,
                "stall over: the wait for {} ({}) ended after {:.1} s",
                wait.what,
                wait.value,
                crate::host::now_ms().saturating_sub(wait.since) as f64 / 1000.0
            );
        }
    }
}

/// For the watchdog: the waits that are due to be named at `now`, and
/// every wait under way.
pub(crate) fn overdue(now: u64, limit: u64) -> (Vec<Wait>, Vec<Wait>) {
    let mut waits = waits();
    let due = waits.overdue(now, limit);
    let all = if due.is_empty() { Vec::new() } else { waits.all().to_vec() };
    (due, all)
}

/// Every wait under way.
pub(crate) fn under_way() -> Vec<Wait> {
    waits().all().to_vec()
}

/// A wait as the watchdog's line names it.
pub(crate) fn describe(wait: &Wait, now: u64) -> String {
    let name = wait.name.as_deref().map_or_else(|| "a title thread".to_owned(), |n| format!("\"{n}\""));
    format!(
        "thread {} ({name}) for {} ({}) for {:.1} s",
        wait.thread,
        wait.what,
        wait.value,
        now.saturating_sub(wait.since) as f64 / 1000.0
    )
}

#[cfg(test)]
mod tests {
    use super::{Progress, Waits};

    /// A wait is named when it reaches the limit, then each time it lasts
    /// the limit once more, never twice for the same stretch; one that
    /// ended is not named.
    #[test]
    fn a_long_wait_is_named_once_per_limit() {
        let mut waits = Waits::default();
        let a = waits.begin(7, Some("victory-relay".into()), "the card", 12, 1_000);
        let b = waits.begin(8, None, "the submission lock", 0, 5_000);
        assert!(waits.overdue(10_999, 10_000).is_empty());
        let due = waits.overdue(11_000, 10_000);
        assert_eq!(due.iter().map(|w| w.id).collect::<Vec<_>>(), [a]);
        // Not again in the same stretch.
        assert!(waits.overdue(14_000, 10_000).is_empty());
        // b reaches its first, a nothing new.
        let due = waits.overdue(15_000, 10_000);
        assert_eq!(due.iter().map(|w| w.id).collect::<Vec<_>>(), [b]);
        // a at twice the limit.
        let due = waits.overdue(21_000, 10_000);
        assert_eq!(due.iter().map(|w| (w.id, w.said)).collect::<Vec<_>>(), [(a, 2)]);
        // Ended: gone, and says it was named.
        assert_eq!(waits.end(a).map(|w| w.said), Some(2));
        assert_eq!(waits.end(a), None);
        assert_eq!(waits.all().len(), 1);
        // A watchdog that looks late names a wait once, at what it lasted.
        let due = waits.overdue(60_000, 10_000);
        assert_eq!(due.iter().map(|w| (w.id, w.said)).collect::<Vec<_>>(), [(b, 5)]);
        assert!(waits.overdue(64_999, 10_000).is_empty());
        assert_eq!(waits.overdue(65_000, 10_000).len(), 1);
    }

    /// Landable flights that wait without a landing are named after the
    /// limit; a landing, or nothing landable, starts the count again.
    #[test]
    fn a_line_that_does_not_move_is_named() {
        let mut p = Progress::default();
        assert_eq!(p.stuck(false, 0, 1_000, 10_000), None);
        assert_eq!(p.stuck(true, 0, 2_000, 10_000), None);
        assert_eq!(p.stuck(true, 0, 11_999, 10_000), None);
        assert_eq!(p.stuck(true, 0, 12_000, 10_000), Some(10_000));
        assert_eq!(p.stuck(true, 0, 13_000, 10_000), None);
        assert_eq!(p.stuck(true, 0, 22_000, 10_000), Some(20_000));
        // A landing: the count starts again from there.
        assert_eq!(p.stuck(true, 1, 23_000, 10_000), None);
        assert_eq!(p.stuck(true, 1, 32_999, 10_000), None);
        assert_eq!(p.stuck(true, 1, 33_000, 10_000), Some(10_000));
        // Nothing landable (the card still runs the first flight).
        assert_eq!(p.stuck(false, 1, 40_000, 10_000), None);
        assert_eq!(p.stuck(true, 1, 41_000, 10_000), None);
        assert_eq!(p.stuck(true, 1, 50_999, 10_000), None);
        assert_eq!(p.stuck(true, 1, 51_000, 10_000), Some(10_000));
    }
}
