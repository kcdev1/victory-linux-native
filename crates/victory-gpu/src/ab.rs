//! Switches that change while the title runs, so that one run measures
//! both sides of a switch in the same scene, on the same heat.
//!
//! `VICTORY_AB=<seconds>,<SWITCH>[,<SWITCH>...]` (off unless set; seconds
//! of 3 or more, one to eight names): the run is cut into phases of about
//! that many seconds, counted from zero. Bit n of the phase counter drives
//! switch n, so that every combination of the switches comes in a round of
//! two to the power of their number phases; every second round the whole
//! pattern is turned over (on where it was off), so that whatever grows
//! steadily through a run (the card warming, a scene filling) adds to one
//! round's differences what it takes from the next one's. A switch named
//! here does not go by its own variable any more.
//!
//! A phase ends at the frame-rate line that follows its seconds
//! ([`window`], called where the `frame stats` line is made), and its
//! numbers are those of that line: the frames' median (and mean), the
//! card's busy time, the time in submissions and of it running, per frame.
//! The frames up to the first frame-rate line of a phase are left out (the
//! switches have just changed under submissions that were under way); the
//! run's first frame-rate line starts the first phase. One line a phase:
//!
//! ```text
//! A/B phase 5 (round 1): VICTORY_SCALAR 0 VICTORY_WIDE_MERGE 1: 112 frames, frame median 88.5 ms (mean 89.0), ...
//! ```
//!
//! and after every whole round one line a switch, of all rounds so far (the
//! last one printed is the run's): the mean of "on minus off" between the
//! phases of a round that differ in that switch alone, the error of that
//! mean, and the spread of the differences. Whether the frame median's
//! difference is within twice its error is said after an even number of
//! rounds only: after an odd one the last round's drift is not cancelled,
//! and a run is ended by kill, as likely on an odd round as on an even one
//! (read the last line that judges).
//!
//! ```text
//! A/B summary VICTORY_SCALAR, on minus off, 4 pairs in 2 rounds: frame median +0.31 ms +-0.21 (spread 0.42), ...
//! ```
//!
//! A name that no code asks about is an A/A test: its line shows what the
//! run's own unrest looks like as a difference, and must be zero within
//! its error. Name one beside the switch under test to know how far the
//! other lines can be trusted (the line says when nobody has asked).
//!
//! # Adding a switch
//!
//! A switch takes part only if the code that reads it asks [`on`] (or a
//! [`Switch`] kept in a static, where it is asked many times a frame) with
//! the value its own variable gave, instead of using that value:
//!
//! ```text
//! fn wide_merge() -> bool {
//!     static ON: OnceLock<bool> = OnceLock::new();
//!     let own = *ON.get_or_init(|| std::env::var_os("VICTORY_WIDE_MERGE").is_some_and(|v| v == "1"));
//!     crate::ab::on("VICTORY_WIDE_MERGE", own)
//! }
//! ```
//!
//! Without `VICTORY_AB`, and for a name it does not list, [`on`] gives that
//! value back. Only a switch that all of this holds for may ask:
//!
//! - it is read when the work is done (every frame, every submission, every
//!   call), not once into a structure that is kept;
//! - each read decides one piece of work that stands on its own: where two
//!   places must agree within a submission, one of them reads and hands the
//!   answer on;
//! - both sides leave the same bytes behind (or differ only in what the
//!   picture may differ in from one frame to the next);
//! - it is not in the shader cache key (`crate::shader_cache`: a shader
//!   translated under one side would be used under the other), and nothing
//!   it decides is made once and kept (resources, heaps, pipelines, formats);
//! - it is not a safety rule (the indirect clamp, the launch guard, the
//!   memory caps, the heat rules).
//!
//! Those that ask now: `VICTORY_SCALAR` (`crate::simd`), and
//! `VICTORY_WIDE_MERGE` and `VICTORY_WIDE_REFRESH` (`crate::host`).
//!
//! The idea is mandy's (d3d12/crates/leonida-gpu/src/ab.rs, commit
//! 4c36dba7c) and revictory's (crates/victory-gpu/src/ab.rs, commit
//! 1e86438); written afresh: the phases follow our frame-rate line and its
//! counters, the pattern turns over every second round, and the differences
//! are summed up by switch.

use std::sync::atomic::{AtomicU32, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

/// What `VICTORY_AB` asks for.
struct Asked {
    seconds: f64,
    switches: Vec<String>,
}

/// The shortest phase: the frames up to a phase's first frame-rate line (a
/// second or more) are left out, and something has to be left.
const LEAST_SECONDS: f64 = 3.0;

/// The most switches at once (a round of 256 phases).
const MOST_SWITCHES: usize = 8;

fn parse(text: &str) -> Option<Asked> {
    let mut parts = text.split(',').map(str::trim);
    let seconds = parts.next()?.parse::<f64>().ok().filter(|s| s.is_finite() && *s >= LEAST_SECONDS)?;
    let switches: Vec<String> = parts.filter(|s| !s.is_empty()).map(str::to_owned).collect();
    let twice = switches.iter().enumerate().any(|(i, s)| switches[..i].contains(s));
    (!switches.is_empty() && switches.len() <= MOST_SWITCHES && !twice).then_some(Asked { seconds, switches })
}

/// `VICTORY_AB`, read once and said once in the log.
fn asked() -> Option<&'static Asked> {
    static ASKED: OnceLock<Option<Asked>> = OnceLock::new();
    ASKED
        .get_or_init(|| {
            let text = std::env::var("VICTORY_AB").ok()?;
            let asked = parse(&text);
            match &asked {
                Some(a) => tracing::info!(
                    "VICTORY_AB: a phase of about {} s after the other, these switches changed from phase to phase and no \
                     longer by their own variables: {} (bit n of the phase counter drives switch n, turned over every second \
                     round; a line a phase, a summary a switch after every round of {} phases)",
                    a.seconds,
                    a.switches.join(", "),
                    1u32 << a.switches.len()
                ),
                None => tracing::warn!(
                    "VICTORY_AB={text} is not understood (seconds, {LEAST_SECONDS} or more, then one to {MOST_SWITCHES} \
                     different switch names, commas between): no switch changes during the run"
                ),
            }
            asked
        })
        .as_ref()
}

/// The switches that are on now, a bit each (the first phase's: none).
static STATES: AtomicU32 = AtomicU32::new(0);

/// The switches some code has asked about, a bit each: one that never
/// appears here is an A/A test, or a name spelt wrong.
static READ: AtomicU32 = AtomicU32::new(0);

/// The number of `name` among the switches that change.
fn bit(name: &str) -> Option<u32> {
    Some(asked()?.switches.iter().position(|s| s == name)? as u32)
}

/// Whether the switch of that number is on now.
fn state(bit: u32) -> bool {
    if READ.load(Relaxed) >> bit & 1 == 0 {
        READ.fetch_or(1 << bit, Relaxed);
    }
    STATES.load(Relaxed) >> bit & 1 != 0
}

/// Whether the switch `name` is on now: what the phase says if
/// `VICTORY_AB` lists it, otherwise `own` (what its own variable said, read
/// once by the caller). See the module's text for what may ask.
pub(crate) fn on(name: &str, own: bool) -> bool {
    match bit(name) {
        Some(bit) => state(bit),
        None => own,
    }
}

/// [`on`] for a switch asked many times a frame: kept in a static, it looks
/// its name up once.
pub(crate) struct Switch {
    name: &'static str,
    bit: OnceLock<Option<u32>>,
}

impl Switch {
    pub(crate) const fn new(name: &'static str) -> Self {
        Switch { name, bit: OnceLock::new() }
    }

    /// As [`on`].
    pub(crate) fn on(&self, own: bool) -> bool {
        match *self.bit.get_or_init(|| bit(self.name)) {
            Some(bit) => state(bit),
            None => own,
        }
    }
}

/// The switches that are on in phase `phase` of `switches` switches, a bit
/// each: bit n of the phase counter is switch n, and every second round is
/// the first turned over.
fn states(phase: u64, switches: usize) -> u32 {
    let all = (1u64 << switches) - 1;
    let within = phase & all;
    let turned = (phase >> switches) & 1 != 0;
    (if turned { !within & all } else { within }) as u32
}

/// What `states` says of each switch: `VICTORY_X 1 VICTORY_Y 0`.
fn label(switches: &[String], states: u32) -> String {
    switches.iter().enumerate().map(|(n, s)| format!("{s} {}", states >> n & 1)).collect::<Vec<_>>().join(" ")
}

/// What a phase and a summary tell, in this order.
const NAMES: [&str; 4] = ["frame median", "card busy", "in submissions", "running"];

/// Differences taken so far: how many, their mean, and the sum of their
/// squared distances from it.
#[derive(Clone, Copy, Default)]
struct Spread {
    n: u64,
    mean: f64,
    squares: f64,
}

impl Spread {
    fn add(&mut self, d: f64) {
        self.n += 1;
        let from = d - self.mean;
        self.mean += from / self.n as f64;
        self.squares += from * (d - self.mean);
    }

    /// The differences' standard deviation (of a sample); `None` of fewer
    /// than two.
    fn spread(&self) -> Option<f64> {
        (self.n >= 2).then(|| (self.squares / (self.n - 1) as f64).max(0.0).sqrt())
    }

    /// The standard error of their mean.
    fn error(&self) -> Option<f64> {
        self.spread().map(|s| s / (self.n as f64).sqrt())
    }
}

/// A phase that has ended.
struct Ended {
    phase: u64,
    /// The switches that were on in it, and those on in the next.
    states: u32,
    next: u32,
    /// Its counted frames; their mean time; and [`NAMES`]' numbers, `None`
    /// if no frame was counted.
    frames: usize,
    mean: f64,
    values: Option<[f64; 4]>,
    /// With it a round ended: so many are whole now.
    rounds: Option<u64>,
}

/// The bookkeeping of a run: no clock and no log of its own (the time comes
/// with the calls), so that the tests can drive it.
struct Book {
    switches: usize,
    seconds: f64,
    /// The phase under way, when it began (seconds; `None` before the run's
    /// first frame-rate line, which starts the first phase), and whether its
    /// first frame-rate line is still to come (the frames before it are
    /// left out).
    phase: u64,
    began: Option<f64>,
    settling: bool,
    /// Frame times (ms) since the last frame-rate line, and the phase's
    /// counted ones.
    lately: Vec<f64>,
    frames: Vec<f64>,
    /// Of the phase's counted frame-rate lines: their frames, and card busy,
    /// in submissions and running ms summed over them.
    weight: f64,
    sums: [f64; 3],
    /// The round under way: each ended phase's numbers by its switches'
    /// states.
    round: Vec<Option<[f64; 4]>>,
    rounds: u64,
    /// By switch and by [`NAMES`]: on minus off, over all rounds so far.
    spreads: Vec<[Spread; 4]>,
}

impl Book {
    fn new(switches: usize, seconds: f64) -> Self {
        Book {
            switches,
            seconds,
            phase: 0,
            began: None,
            settling: true,
            lately: Vec::new(),
            frames: Vec::new(),
            weight: 0.0,
            sums: [0.0; 3],
            round: vec![None; 1 << switches],
            rounds: 0,
            spreads: vec![[Spread::default(); 4]; switches],
        }
    }

    /// A frame of `ms` was presented.
    fn frame(&mut self, ms: f64) {
        self.lately.push(ms);
    }

    /// A frame-rate line at `now` (seconds on any clock): over `frames`
    /// frames it told `per_frame` ms of card busy, in submissions and
    /// running. The phase it ended, if it ended one.
    fn window(&mut self, now: f64, frames: f64, per_frame: [f64; 3]) -> Option<Ended> {
        let Some(began) = self.began else {
            self.began = Some(now);
            self.lately.clear();
            return None;
        };
        if std::mem::take(&mut self.settling) {
            self.lately.clear();
        } else {
            self.frames.append(&mut self.lately);
            self.weight += frames;
            for (sum, v) in self.sums.iter_mut().zip(per_frame) {
                *sum += v * frames;
            }
        }
        if now - began < self.seconds {
            return None;
        }
        let was = states(self.phase, self.switches);
        let count = self.frames.len();
        let mean = self.frames.iter().sum::<f64>() / count.max(1) as f64;
        let values = (count > 0 && self.weight > 0.0).then(|| {
            self.frames.sort_by(f64::total_cmp);
            let [busy, total, running] = self.sums.map(|s| s / self.weight);
            [self.frames[count / 2], busy, total, running]
        });
        self.round[was as usize] = values;
        let whole = (self.phase + 1).is_multiple_of(1 << self.switches);
        if whole {
            self.round_ended();
        }
        let ended = Ended {
            phase: self.phase,
            states: was,
            next: states(self.phase + 1, self.switches),
            frames: count,
            mean,
            values,
            rounds: whole.then_some(self.rounds),
        };
        self.phase += 1;
        (self.began, self.settling) = (Some(now), true);
        self.frames.clear();
        (self.weight, self.sums) = (0.0, [0.0; 3]);
        Some(ended)
    }

    /// A round is whole: for every switch, each two of its phases that
    /// differ in that switch alone give a difference, on minus off.
    fn round_ended(&mut self) {
        for (n, spreads) in self.spreads.iter_mut().enumerate() {
            for off in (0..self.round.len()).filter(|s| s >> n & 1 == 0) {
                if let (Some(off), Some(on)) = (self.round[off], self.round[off | 1 << n]) {
                    for (spread, (on, off)) in spreads.iter_mut().zip(on.iter().zip(off)) {
                        spread.add(on - off);
                    }
                }
            }
        }
        self.round.fill(None);
        self.rounds += 1;
    }
}

/// The line of a phase that ended.
fn phase_line(switches: &[String], ended: &Ended) -> String {
    let told = match ended.values {
        Some([median, busy, total, running]) => format!(
            "{} frames, frame median {median:.1} ms (mean {:.1}), card busy {busy:.1} ms, in submissions {total:.1} ms, \
             running {running:.1} ms",
            ended.frames, ended.mean
        ),
        None => "no frame counted (those up to a phase's first frame-rate line are left out)".to_owned(),
    };
    format!(
        "A/B phase {} (round {}): {}: {told}; next: {}",
        ended.phase,
        ended.phase >> switches.len(),
        label(switches, ended.states),
        label(switches, ended.next)
    )
}

/// The summary line of one switch after `rounds` whole rounds; `read`:
/// whether any code has asked about it. Whether the frame median's
/// difference is within twice its error is said after an even number of
/// rounds only.
fn summary_line(name: &str, spreads: &[Spread; 4], rounds: u64, read: bool) -> String {
    let unread = if read { "" } else { " (no code has asked about this switch: an A/A test, or a name spelt wrong)" };
    let even = rounds.is_multiple_of(2);
    let rounds = if rounds == 1 { "1 round".to_owned() } else { format!("{rounds} rounds") };
    let pairs = match spreads[0].n {
        0 => return format!("A/B summary {name}, on minus off, no pairs in {rounds}{unread}"),
        1 => "1 pair".to_owned(),
        n => format!("{n} pairs"),
    };
    let told: Vec<String> = NAMES
        .iter()
        .zip(spreads)
        .map(|(what, s)| match (s.error(), s.spread()) {
            (Some(error), Some(spread)) => format!("{what} {:+.2} ms +-{error:.2} (spread {spread:.2})", s.mean),
            _ => format!("{what} {:+.2} ms (one pair: no error yet)", s.mean),
        })
        .collect();
    // The pattern is turned over every second round: what grows steadily
    // through the run cancels over an even number of rounds only, and after
    // an odd one it sits in the mean with a small error. No word then.
    let verdict = match spreads[0].error() {
        Some(_) if !even => {
            "; an odd number of rounds: a steady drift is not cancelled, the difference is judged after the next round"
        }
        Some(error) if spreads[0].mean.abs() <= 2.0 * error => "; the frame median's difference is within twice its error",
        Some(_) => "; the frame median's difference is beyond twice its error",
        None => "",
    };
    format!("A/B summary {name}, on minus off, {pairs} in {rounds}: {}{verdict}{unread}", told.join(", "))
}

/// The run's book, the clock it is read by, and when the last frame was
/// presented.
struct Run {
    book: Book,
    started: std::time::Instant,
    last: Option<std::time::Instant>,
}

static RUN: Mutex<Option<Run>> = Mutex::new(None);

fn with_run<T>(asked: &Asked, f: impl FnOnce(&mut Run) -> T) -> T {
    let mut run = RUN.lock().unwrap_or_else(|e| e.into_inner());
    f(run.get_or_insert_with(|| Run {
        book: Book::new(asked.switches.len(), asked.seconds),
        started: std::time::Instant::now(),
        last: None,
    }))
}

/// A frame was presented (the presenting thread, before the frame-rate
/// line of that frame if it makes one).
pub(crate) fn presented() {
    let Some(asked) = asked() else {
        return;
    };
    let now = std::time::Instant::now();
    with_run(asked, |run| {
        if let Some(last) = run.last.replace(now) {
            run.book.frame((now - last).as_secs_f64() * 1000.0);
        }
    });
}

/// The frame-rate line of `frames` frames was made: `per_frame` its card
/// busy, in submissions and running ms as the `frame stats` line tells
/// them. Ends the phase if its seconds have passed: its line, after a
/// whole round the summaries, and the switches of the next phase.
pub(crate) fn window(frames: f64, per_frame: [f64; 3]) {
    let Some(asked) = asked() else {
        return;
    };
    with_run(asked, |run| {
        let now = run.started.elapsed().as_secs_f64();
        let Some(ended) = run.book.window(now, frames, per_frame) else {
            return;
        };
        tracing::info!("{}", phase_line(&asked.switches, &ended));
        if let Some(rounds) = ended.rounds {
            let read = READ.load(Relaxed);
            for (n, (name, spreads)) in asked.switches.iter().zip(&run.book.spreads).enumerate() {
                tracing::info!("{}", summary_line(name, spreads, rounds, read >> n & 1 != 0));
            }
        }
        STATES.store(ended.next, Relaxed);
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn seconds_and_switches_are_read() {
        let a = parse("10, VICTORY_A,VICTORY_B").unwrap();
        assert_eq!((a.seconds, a.switches), (10.0, vec!["VICTORY_A".to_owned(), "VICTORY_B".to_owned()]));
        assert!(parse("10").is_none(), "no switch");
        assert!(parse("x,VICTORY_A").is_none());
        assert!(parse("2,VICTORY_A").is_none(), "too short for a frame-rate line to be left out");
        assert!(parse("inf,VICTORY_A").is_none());
        assert!(parse("10,VICTORY_A,VICTORY_A").is_none(), "a switch twice");
        assert!(parse("10,A,B,C,D,E,F,G,H").is_some());
        assert!(parse("10,A,B,C,D,E,F,G,H,I").is_none(), "nine switches");
    }

    #[test]
    fn a_bit_of_the_phase_counter_drives_each_switch_and_every_second_round_is_turned_over() {
        let two: Vec<u32> = (0..8).map(|p| states(p, 2)).collect();
        assert_eq!(two, [0b00, 0b01, 0b10, 0b11, 0b11, 0b10, 0b01, 0b00]);
        let one: Vec<u32> = (0..6).map(|p| states(p, 1)).collect();
        assert_eq!(one, [0, 1, 1, 0, 0, 1]);
        // Every round has every combination once.
        for round in 0..4u64 {
            let mut seen: Vec<u32> = (0..8).map(|i| states(round * 8 + i, 3)).collect();
            seen.sort_unstable();
            assert_eq!(seen, (0..8).collect::<Vec<u32>>());
        }
        let names = ["VICTORY_A".to_owned(), "VICTORY_B".to_owned()];
        assert_eq!(label(&names, 0b10), "VICTORY_A 0 VICTORY_B 1");
    }

    #[test]
    fn a_switch_not_listed_goes_by_its_own_variable() {
        // (The tests run without `VICTORY_AB`.)
        assert!(on("VICTORY_NONE_SUCH", true));
        assert!(!on("VICTORY_NONE_SUCH", false));
        static KEPT: Switch = Switch::new("VICTORY_NONE_SUCH");
        assert!(KEPT.on(true));
        assert!(!KEPT.on(false));
    }

    #[test]
    fn a_spread_is_mean_deviation_and_error() {
        let mut s = Spread::default();
        assert!(s.spread().is_none());
        s.add(1.0);
        assert!(s.spread().is_none() && s.error().is_none());
        for d in [3.0, 5.0, 7.0] {
            s.add(d);
        }
        assert_eq!(s.n, 4);
        assert!((s.mean - 4.0).abs() < 1e-12);
        // The squares: 9 + 1 + 1 + 9 = 20, over 3.
        assert!((s.spread().unwrap() - (20.0f64 / 3.0).sqrt()).abs() < 1e-12);
        assert!((s.error().unwrap() - (20.0f64 / 3.0).sqrt() / 2.0).abs() < 1e-12);
    }

    /// Drives a book through `phases` phases of ten seconds, a frame-rate
    /// line a second; `frame_ms(phase, states, second)` is every frame's
    /// time in that second (ten frames a second), and the other three
    /// numbers are a half, a quarter and an eighth of it.
    fn drive(book: &mut Book, phases: u64, frame_ms: impl Fn(u64, u32, u64) -> f64) -> Vec<Ended> {
        let mut ended = Vec::new();
        let mut now = 0.0;
        // The run's first line starts the first phase.
        book.frame(1000.0);
        assert!(book.window(now, 1.0, [0.0; 3]).is_none());
        for phase in 0..phases {
            let on = states(phase, book.switches);
            for second in 0..10 {
                let ms = frame_ms(phase, on, second);
                for _ in 0..10 {
                    book.frame(ms);
                }
                now += 1.0;
                if let Some(e) = book.window(now, 10.0, [ms / 2.0, ms / 4.0, ms / 8.0]) {
                    assert_eq!(second, 9, "a phase ends at the line after its seconds");
                    ended.push(e);
                }
            }
        }
        assert_eq!(ended.len() as u64, phases);
        ended
    }

    #[test]
    fn a_phase_counts_the_frames_after_its_first_line_and_tells_the_lines_numbers() {
        let mut book = Book::new(1, 10.0);
        // The first second of a phase is slow (the switch just changed):
        // left out. Then 100 ms with the switch off, 90 with it on.
        let ended = drive(&mut book, 2, |_, on, second| if second == 0 { 500.0 } else { 100.0 - 10.0 * f64::from(on) });
        let [off, on] = [&ended[0], &ended[1]];
        assert_eq!((off.phase, off.states, off.next, off.frames), (0, 0, 1, 90));
        assert_eq!(off.values, Some([100.0, 50.0, 25.0, 12.5]));
        assert_eq!(off.mean, 100.0);
        assert!(off.rounds.is_none());
        assert_eq!((on.phase, on.states, on.next, on.frames), (1, 1, 1, 90));
        assert_eq!(on.values, Some([90.0, 45.0, 22.5, 11.25]));
        assert_eq!(on.rounds, Some(1));
        let d = &book.spreads[0];
        assert_eq!(d.map(|s| s.n), [1; 4]);
        assert_eq!(d.map(|s| s.mean), [-10.0, -5.0, -2.5, -1.25]);
        let names = ["VICTORY_X".to_owned()];
        assert_eq!(
            phase_line(&names, on),
            "A/B phase 1 (round 0): VICTORY_X 1: 90 frames, frame median 90.0 ms (mean 90.0), card busy 45.0 ms, \
             in submissions 22.5 ms, running 11.2 ms; next: VICTORY_X 1"
        );
        assert_eq!(
            summary_line("VICTORY_X", d, 1, true),
            "A/B summary VICTORY_X, on minus off, 1 pair in 1 round: frame median -10.00 ms (one pair: no error yet), \
             card busy -5.00 ms (one pair: no error yet), in submissions -2.50 ms (one pair: no error yet), \
             running -1.25 ms (one pair: no error yet)"
        );
    }

    #[test]
    fn a_phase_with_no_frames_gives_no_pair() {
        let mut book = Book::new(1, 10.0);
        assert!(book.window(0.0, 1.0, [0.0; 3]).is_none());
        // One line after ten seconds, and it is the phase's first: left out.
        book.frame(10_000.0);
        let ended = book.window(10.0, 1.0, [1.0; 3]).unwrap();
        assert_eq!((ended.frames, ended.values), (0, None));
        let names = ["VICTORY_X".to_owned()];
        assert_eq!(
            phase_line(&names, &ended),
            "A/B phase 0 (round 0): VICTORY_X 0: no frame counted (those up to a phase's first frame-rate line are left \
             out); next: VICTORY_X 1"
        );
        book.window(11.0, 1.0, [1.0; 3]);
        book.frame(50.0);
        let ended = book.window(21.0, 1.0, [1.0; 3]).unwrap();
        assert_eq!((ended.frames, ended.rounds), (1, Some(1)));
        assert_eq!(book.spreads[0][0].n, 0);
        assert_eq!(
            summary_line("VICTORY_X", &book.spreads[0], 1, false),
            "A/B summary VICTORY_X, on minus off, no pairs in 1 round (no code has asked about this switch: an A/A test, \
             or a name spelt wrong)"
        );
    }

    /// Unrest that is the same in every run of the tests: -1 to 1.
    fn unrest(seed: &mut u64) -> f64 {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((*seed >> 33) as f64 / (1u64 << 31) as f64) * 2.0 - 1.0
    }

    #[test]
    fn a_switch_nobody_reads_shows_zero_and_a_switch_that_is_read_its_effect() {
        // Two switches: the first takes 2 ms off every frame, nothing reads
        // the second. A quiet run first: no unrest at all.
        let mut book = Book::new(2, 10.0);
        drive(&mut book, 4 * 6, |_, on, _| 80.0 - 2.0 * f64::from(on & 1));
        let [read, unread] = [book.spreads[0][0], book.spreads[1][0]];
        assert_eq!((read.n, unread.n), (12, 12), "two pairs a round and a switch");
        assert_eq!((read.mean, read.spread()), (-2.0, Some(0.0)));
        assert_eq!((unread.mean, unread.spread()), (0.0, Some(0.0)));
        assert_eq!(
            summary_line("VICTORY_NOBODY", &book.spreads[1], 6, false),
            "A/B summary VICTORY_NOBODY, on minus off, 12 pairs in 6 rounds: frame median +0.00 ms +-0.00 (spread 0.00), \
             card busy +0.00 ms +-0.00 (spread 0.00), in submissions +0.00 ms +-0.00 (spread 0.00), running +0.00 ms \
             +-0.00 (spread 0.00); the frame median's difference is within twice its error (no code has asked about this \
             switch: an A/A test, or a name spelt wrong)"
        );

        // Then with every second of frames up to 1.5 ms off its place.
        let mut book = Book::new(2, 10.0);
        let seed = std::cell::Cell::new(7u64);
        drive(&mut book, 4 * 12, |_, on, _| {
            let mut s = seed.get();
            let noise = 1.5 * unrest(&mut s);
            seed.set(s);
            80.0 - 2.0 * f64::from(on & 1) + noise
        });
        let [read, unread] = [book.spreads[0][0], book.spreads[1][0]];
        assert_eq!((read.n, unread.n), (24, 24));
        let (read_error, unread_error) = (read.error().unwrap(), unread.error().unwrap());
        assert!(unread_error > 0.0 && unread_error < 0.5, "the error is told: {unread_error}");
        assert!(unread.mean.abs() <= 3.0 * unread_error, "A/A: {} within three times {unread_error}", unread.mean);
        assert!((read.mean + 2.0).abs() <= 3.0 * read_error, "the effect: {} within three times {read_error} of -2", read.mean);
        assert!(read.mean.abs() > 5.0 * read_error, "and told apart from none");
        // The line's word goes by twice the error.
        let within = unread.mean.abs() <= 2.0 * unread_error;
        let line = summary_line("VICTORY_NOBODY", &book.spreads[1], 12, false);
        assert_eq!(line.contains("is within twice its error"), within, "{line}");
        assert_eq!(line.contains("is beyond twice its error"), !within, "{line}");
        assert!(summary_line("VICTORY_READ", &book.spreads[0], 12, true).contains("is beyond twice its error"));
    }

    #[test]
    fn what_grows_steadily_through_the_run_cancels_over_two_rounds() {
        // The card warms: every phase 0.5 ms slower than the one before. No
        // switch does anything.
        let mut book = Book::new(2, 10.0);
        drive(&mut book, 4, |phase, _, _| 80.0 + 0.5 * phase as f64);
        // One round: the drift looks like an effect, the larger the bit.
        assert_eq!(book.spreads[0][0].mean, 0.5);
        assert_eq!(book.spreads[1][0].mean, 1.0);
        // Two rounds, the second turned over: it is gone from the mean, and
        // the spread says how unsure that is.
        let mut book = Book::new(2, 10.0);
        drive(&mut book, 8, |phase, _, _| 80.0 + 0.5 * phase as f64);
        for (n, drift) in [(0, 0.5), (1, 1.0)] {
            let s = book.spreads[n][0];
            assert_eq!(s.n, 4);
            assert!(s.mean.abs() < 1e-9, "switch {n}: {}", s.mean);
            assert!(s.spread().unwrap() >= drift, "switch {n}: {:?}", s.spread());
        }
    }

    /// The review of 608fb79f: a run is ended by kill, as likely after an
    /// odd round as after an even one, and the drift then sits in the mean.
    #[test]
    fn no_word_on_the_difference_after_an_odd_number_of_rounds() {
        // The card warms by 0.5 ms a phase; no switch does anything.
        let warming = |phase: u64, _: u32, _: u64| 80.0 + 0.5 * phase as f64;
        // One round: the drift is all there, and both pairs agree on it:
        // no error at all. "Beyond twice its error" it said.
        let mut book = Book::new(2, 10.0);
        drive(&mut book, 4, warming);
        for (n, drift) in [(0, 0.5), (1, 1.0)] {
            let s = book.spreads[n][0];
            assert_eq!((s.mean, s.error()), (drift, Some(0.0)));
            let line = summary_line("VICTORY_NOBODY", &book.spreads[n], 1, false);
            assert!(line.contains("an odd number of rounds: a steady drift is not cancelled"), "{line}");
            assert!(!line.contains("twice its error"), "{line}");
        }
        // Three rounds: a third of it is left in the mean.
        let mut book = Book::new(2, 10.0);
        drive(&mut book, 4 * 3, warming);
        for (n, drift) in [(0, 0.5), (1, 1.0)] {
            let s = book.spreads[n][0];
            assert!((s.mean - drift / 3.0).abs() < 1e-9, "switch {n}: {}", s.mean);
            let line = summary_line("VICTORY_NOBODY", &book.spreads[n], 3, false);
            assert!(line.contains("an odd number of rounds") && !line.contains("twice its error"), "{line}");
        }
        // One more round and it is judged: within.
        let mut book = Book::new(2, 10.0);
        drive(&mut book, 4 * 4, warming);
        for n in 0..2 {
            let line = summary_line("VICTORY_NOBODY", &book.spreads[n], 4, false);
            assert!(line.contains("is within twice its error") && !line.contains("odd number"), "{line}");
        }
        // One pair has no error and gets no word either way.
        let mut book = Book::new(1, 10.0);
        drive(&mut book, 2, |_, _, _| 80.0);
        let line = summary_line("VICTORY_X", &book.spreads[0], 1, true);
        assert!(!line.contains("odd number") && !line.contains("twice its error"), "{line}");
    }
}
