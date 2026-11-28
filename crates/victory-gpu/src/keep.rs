//! Host copies of textures the title fills: when they are let go and how
//! soon they are made again, in every build; and `VICTORY_TEXTURE_KEEP=1`
//! (off unless set), which keeps idle copies inside the budget for a time
//! instead of letting each go once nothing holds it.
//!
//! Today the sweep (`crate::resource::let_go_idle`, once a second) lets go
//! every copy no list and no slot holds that nothing asked for within
//! `crate::host::vram_idle_ms` (1 s at 85 percent of the budget and over,
//! where the Series S world sits: 87 to 92 percent in runs m2, w1, c1, g0,
//! g1 and q1) and 4 frames. A copy the title shows again is then made and
//! uploaded anew. How soon that happens was not known: the memory line
//! counts "made again" without any timing. The table here notes each let
//! go and puts each copy made again in a bucket of frames since its let go
//! ([`bucket`]).
//!
//! The keep rule, in our words: while what the cap holds is under 88
//! percent of it, only copies idle 600 s go; from 88 percent the sweep lets
//! go the longest idle first, of those idle 5 s, until use is down to 85
//! percent; from 95 percent the same with those idle 1.5 s. The cap is the
//! one the budget gives today (`crate::vram`, the launcher's reserve
//! untouched), and 88 percent is under the 90 percent line where new copies
//! stop, so the rule needs no VRAM beyond today's budget. When the pass
//! must make room, kept copies idle 1.5 s go first, oldest first
//! (`crate::resource::let_go_kept`).
//!
//! Idea from dfmbrollins/victory-linux-nvidia (commit 8d79927a and
//! vram_keep), written afresh.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// Whether idle copies are kept inside the budget (`VICTORY_TEXTURE_KEEP=1`).
pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("VICTORY_TEXTURE_KEEP").is_some_and(|v| v == "1");
        if on {
            tracing::info!(
                "host copies the title fills: idle ones kept for {} s while the cap holds under {}%, else the \
                 longest idle let go down to {}% (VICTORY_TEXTURE_KEEP)",
                ROOMY_GO_MS / 1000,
                KEEP_PERCENT,
                DOWN_TO_PERCENT
            );
        }
        on
    })
}

/// Under [`KEEP_PERCENT`] of the budget: a copy goes after this long
/// unasked for.
pub(crate) const ROOMY_GO_MS: u64 = 600_000;
/// From [`KEEP_PERCENT`] on: copies unasked for this long may go, the
/// longest unasked first.
pub(crate) const FULL_GO_MS: u64 = 5_000;
/// From [`SHORT_PERCENT`] on, and when the pass asks the kept copies for
/// room (`crate::resource::let_go_kept`): the same after this long.
pub(crate) const FULLER_GO_MS: u64 = 1_500;
/// Under this share of the budget idle copies are kept.
pub(crate) const KEEP_PERCENT: u64 = 88;
/// From this share the short idle time holds.
pub(crate) const SHORT_PERCENT: u64 = 95;
/// What the longest-idle let go brings the use down to.
pub(crate) const DOWN_TO_PERCENT: u64 = 85;

/// What the sweep lets go under the keep rule.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Rule {
    /// A copy must have gone unasked for this long (and 4 frames).
    pub(crate) idle_ms: u64,
    /// `Some(bytes)`: only the longest idle, up to these bytes; `None`:
    /// every copy idle so long.
    pub(crate) most: Option<u64>,
}

/// The keep rule for the card's memory as `crate::host::Host::video_memory`
/// gives it (budget, use, ...). Pure, for testing.
pub(crate) fn rule(video_memory: Option<[u64; 4]>) -> Rule {
    let Some([budget, used, ..]) = video_memory.filter(|m| m[0] > 0) else {
        return Rule { idle_ms: FULL_GO_MS, most: None };
    };
    let share = |percent: u64| (u128::from(budget) * u128::from(percent) / 100) as u64;
    let used_wide = u128::from(used) * 100;
    if used_wide < u128::from(budget) * u128::from(KEEP_PERCENT) {
        return Rule { idle_ms: ROOMY_GO_MS, most: None };
    }
    let most = Some(used.saturating_sub(share(DOWN_TO_PERCENT)));
    if used_wide < u128::from(budget) * u128::from(SHORT_PERCENT) {
        Rule { idle_ms: FULL_GO_MS, most }
    } else {
        Rule { idle_ms: FULLER_GO_MS, most }
    }
}

/// Why a copy was let go: by the sweep as today ([`AGE`]); by the keep
/// rule after its long idle ([`KEPT`]) or for its budget, oldest first
/// ([`BUDGET`]); for room (`crate::room` and `let_go_kept`, [`ROOM`]).
pub(crate) const AGE: usize = 0;
pub(crate) const KEPT: usize = 1;
pub(crate) const BUDGET: usize = 2;
pub(crate) const ROOM: usize = 3;
const WHYS: usize = 4;

/// The buckets of frames from a copy's let go to its making again: up to
/// 30, 120, 600, 3,600 frames, and later.
pub(crate) const BUCKETS: [u64; 4] = [30, 120, 600, 3600];

/// The bucket of a copy made again `frames` after its let go. Pure.
pub(crate) fn bucket(frames: u64) -> usize {
    BUCKETS.iter().position(|&most| frames <= most).unwrap_or(BUCKETS.len())
}

/// Copies let go, by title texture: the frame, the bytes and why. Bounded:
/// the oldest are forgotten (counted) past [`TABLE_MOST`].
#[derive(Default)]
pub(crate) struct Table {
    by: std::collections::HashMap<usize, (u64, u64, u8)>,
    order: std::collections::VecDeque<(usize, u64)>,
    most: usize,
    forgotten: u64,
}

/// The most copies the table remembers.
pub(crate) const TABLE_MOST: usize = 131_072;

impl Table {
    pub(crate) fn new(most: usize) -> Table {
        Table { most: most.max(1), ..Table::default() }
    }

    /// Texture `key`'s copy went in `frame` (`bytes`, `why`).
    pub(crate) fn note(&mut self, key: usize, frame: u64, bytes: u64, why: usize) {
        self.by.insert(key, (frame, bytes, why as u8));
        self.order.push_back((key, frame));
        while self.by.len() > self.most || self.order.len() > self.most * 2 {
            let Some((old, at)) = self.order.pop_front() else { break };
            // Only the entry this order entry was for (noted again since:
            // a later one stands).
            if self.by.get(&old).is_some_and(|e| e.0 == at) && self.by.len() > self.most {
                self.by.remove(&old);
                self.forgotten += 1;
            }
        }
    }

    /// Texture `key`'s copy is made again: when it went, its bytes and
    /// why, if remembered; forgotten here.
    pub(crate) fn take(&mut self, key: usize) -> Option<(u64, u64, usize)> {
        self.by.remove(&key).map(|(frame, bytes, why)| (frame, bytes, usize::from(why)))
    }

    pub(crate) fn len(&self) -> usize {
        self.by.len()
    }
}

static TABLE: std::sync::Mutex<Option<Table>> = std::sync::Mutex::new(None);

/// Since the start, by why: copies let go and their bytes.
pub(crate) static LET_GO: [[AtomicU64; 2]; WHYS] = [const { [const { AtomicU64::new(0) }; 2] }; WHYS];
/// Since the start, by bucket ([`bucket`]): copies made again and their
/// bytes; then those made again whose let go the table had forgotten.
pub(crate) static AGAIN: [[AtomicU64; 2]; BUCKETS.len() + 2] =
    [const { [const { AtomicU64::new(0) }; 2] }; BUCKETS.len() + 2];
/// Since the start, by why: copies made again within 120 frames of their
/// let go.
pub(crate) static AGAIN_SOON: [AtomicU64; WHYS] = [const { AtomicU64::new(0) }; WHYS];
/// At the last sweep: idle copies the keep rule held that today's rule
/// would have let go, and their bytes.
pub(crate) static KEPT_NOW: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
/// Since the start: sweeps, their microseconds, and the longest.
pub(crate) static SWEEPS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
/// Since the start: times room was asked of the copies the keep rule holds
/// (`crate::resource::let_go_kept`), the bytes they gave, the times they
/// gave less than was asked (room was then made as without the rule), and
/// the microseconds those walks took.
pub(crate) static ROOM_KEPT: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// Title texture `key`'s host copy of `bytes` was let go (`why`).
pub(crate) fn let_go(key: usize, bytes: u64, why: usize) {
    let why = why.min(WHYS - 1);
    LET_GO[why][0].fetch_add(1, Relaxed);
    LET_GO[why][1].fetch_add(bytes, Relaxed);
    let frame = crate::frame::current();
    TABLE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get_or_insert_with(|| Table::new(TABLE_MOST))
        .note(key, frame, bytes, why);
}

/// Title texture `key`, whose copy was let go once, has one of `bytes`
/// made again.
pub(crate) fn made_again(key: usize, bytes: u64) {
    let found = TABLE.lock().unwrap_or_else(|e| e.into_inner()).as_mut().and_then(|t| t.take(key));
    let (b, why) = match found {
        Some((frame, _, why)) => (bucket(crate::frame::current().saturating_sub(frame)), Some(why)),
        None => (BUCKETS.len() + 1, None),
    };
    AGAIN[b][0].fetch_add(1, Relaxed);
    AGAIN[b][1].fetch_add(bytes, Relaxed);
    if let Some(why) = why
        && b <= 1
    {
        AGAIN_SOON[why.min(WHYS - 1)].fetch_add(1, Relaxed);
    }
}

/// A sweep took `micros`.
pub(crate) fn swept(micros: u64) {
    SWEEPS[0].fetch_add(1, Relaxed);
    SWEEPS[1].fetch_add(micros, Relaxed);
    SWEEPS[2].fetch_max(micros, Relaxed);
}

/// The counts the 5 s line compares with those of the line before.
const COUNTS: usize = 2 * WHYS + 2 * (BUCKETS.len() + 2) + WHYS + 3 + 4 + 1;

fn counts() -> [u64; COUNTS] {
    let mut out = [0; COUNTS];
    let mut i = 0;
    let mut put = |v: u64| {
        out[i] = v;
        i += 1;
    };
    for w in &LET_GO {
        put(w[0].load(Relaxed));
        put(w[1].load(Relaxed));
    }
    for b in &AGAIN {
        put(b[0].load(Relaxed));
        put(b[1].load(Relaxed));
    }
    for s in &AGAIN_SOON {
        put(s.load(Relaxed));
    }
    for s in &SWEEPS {
        put(s.load(Relaxed));
    }
    for r in &ROOM_KEPT {
        put(r.load(Relaxed));
    }
    put(crate::draw::HEAP_TEXTURES_RECHECKED[1].load(Relaxed));
    out
}

/// Once a second, from the sweep (`crate::host`): every 5 s, the line of
/// let go and made again copies, and of blind changes, in every build;
/// with `VICTORY_TEXTURE_LEVELS` the line of that rule too.
pub(crate) fn tick() {
    static LAST: std::sync::Mutex<Option<(u64, [u64; COUNTS], [u64; crate::levels::COUNTS])>> = std::sync::Mutex::new(None);
    let now_ms = crate::host::now_ms();
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    let now = counts();
    let levels = crate::levels::counts();
    let Some((at, before, levels_before)) = last.as_ref() else {
        *last = Some((now_ms, now, levels));
        return;
    };
    if now_ms < at + 5000 {
        return;
    }
    let remembered = TABLE.lock().unwrap_or_else(|e| e.into_inner()).as_ref().map_or((0, 0), |t| (t.len(), t.forgotten));
    tracing::info!("{}", line(before, &now, remembered, on(), [KEPT_NOW[0].load(Relaxed), KEPT_NOW[1].load(Relaxed)]));
    if crate::levels::on() {
        tracing::info!("{}", crate::levels::line(&levels, levels_before));
    }
    *last = Some((now_ms, now, levels));
}

/// The 5 s line's text. Pure, for testing.
fn line(before: &[u64; COUNTS], now: &[u64; COUNTS], remembered: (usize, u64), keep: bool, kept: [u64; 2]) -> String {
    let d = |i: usize| now[i].saturating_sub(before[i]);
    let mb = |b: u64| b >> 20;
    let why = |w: usize| (d(2 * w), mb(d(2 * w + 1)));
    let at = 2 * WHYS;
    let again = |b: usize| (d(at + 2 * b), mb(d(at + 2 * b + 1)));
    let soon = at + 2 * (BUCKETS.len() + 2);
    let sweeps = soon + WHYS;
    let room = sweeps + 3;
    let changed = room + 4;
    let looks = d(sweeps);
    let ms_each = if looks == 0 { 0.0 } else { d(sweeps + 1) as f64 / looks as f64 / 1000.0 };
    let (b0, b1, b2, b3, b4, lost) = (again(0), again(1), again(2), again(3), again(4), again(5));
    let made = b0.0 + b1.0 + b2.0 + b3.0 + b4.0 + lost.0;
    let let_go: u64 = (0..WHYS).map(|w| why(w).0).sum();
    let mut text = format!(
        "textures let go and made again, last 5 s: changed after its upload with nothing to tell of it {} \
         (since the start {}); host copies the title fills let go {} (by age {} {} MB, kept then let go {} {} MB, \
         for the budget oldest first {} {} MB, for room {} {} MB); made again {}, within 30/120/600/3600/later \
         frames of their let go {}/{}/{}/{}/{} ({}/{}/{}/{}/{} MB), let go unknown {}; made again within 120 \
         frames by why: age {}, kept {}, budget {}, room {}; table {} remembered, {} forgotten; sweeps {} at \
         {:.2} ms each, the longest since the start {:.2} ms",
        d(changed),
        now[changed],
        let_go,
        why(AGE).0,
        why(AGE).1,
        why(KEPT).0,
        why(KEPT).1,
        why(BUDGET).0,
        why(BUDGET).1,
        why(ROOM).0,
        why(ROOM).1,
        made,
        b0.0,
        b1.0,
        b2.0,
        b3.0,
        b4.0,
        b0.1,
        b1.1,
        b2.1,
        b3.1,
        b4.1,
        lost.0,
        d(soon + AGE),
        d(soon + KEPT),
        d(soon + BUDGET),
        d(soon + ROOM),
        remembered.0,
        remembered.1,
        looks,
        ms_each,
        now[sweeps + 2] as f64 / 1000.0,
    );
    if keep {
        text.push_str(&format!(
            "; keep (VICTORY_TEXTURE_KEEP): idle copies kept now {} {} MB, room asked of kept copies {} times \
             at {:.2} ms each, {} MB given, less than asked {} times",
            kept[0],
            mb(kept[1]),
            d(room),
            if d(room) == 0 { 0.0 } else { d(room + 3) as f64 / d(room) as f64 / 1000.0 },
            mb(d(room + 1)),
            d(room + 2),
        ));
    }
    text
}

#[cfg(test)]
mod tests {
    use super::*;

    const MB: u64 = 1 << 20;

    #[test]
    fn idle_copies_stay_under_88_percent() {
        let cap = 8173 * MB;
        // 85.0%: kept for 600 s.
        assert_eq!(rule(Some([cap, cap * 85 / 100, 0, 0])), Rule { idle_ms: ROOMY_GO_MS, most: None });
        // 87.9%.
        assert_eq!(rule(Some([cap, cap * 879 / 1000, 0, 0])).idle_ms, ROOMY_GO_MS);
    }

    #[test]
    fn from_88_percent_the_longest_idle_go_down_to_85() {
        let cap = 10_000 * MB;
        let r = rule(Some([cap, 8_800 * MB, 0, 0]));
        assert_eq!(r, Rule { idle_ms: FULL_GO_MS, most: Some(300 * MB) });
        let r = rule(Some([cap, 9_400 * MB, 0, 0]));
        assert_eq!(r, Rule { idle_ms: FULL_GO_MS, most: Some(900 * MB) });
        let r = rule(Some([cap, 9_500 * MB, 0, 0]));
        assert_eq!(r, Rule { idle_ms: FULLER_GO_MS, most: Some(1_000 * MB) });
        // Over the budget: the same, more to go.
        let r = rule(Some([cap, 11_000 * MB, 0, 0]));
        assert_eq!(r, Rule { idle_ms: FULLER_GO_MS, most: Some(2_500 * MB) });
    }

    #[test]
    fn no_budget_known_lets_go_after_5_s() {
        assert_eq!(rule(None), Rule { idle_ms: FULL_GO_MS, most: None });
        assert_eq!(rule(Some([0, 5, 0, 0])), Rule { idle_ms: FULL_GO_MS, most: None });
    }

    #[test]
    fn frames_since_the_let_go_fall_in_buckets() {
        assert_eq!(bucket(0), 0);
        assert_eq!(bucket(30), 0);
        assert_eq!(bucket(31), 1);
        assert_eq!(bucket(120), 1);
        assert_eq!(bucket(121), 2);
        assert_eq!(bucket(600), 2);
        assert_eq!(bucket(3600), 3);
        assert_eq!(bucket(3601), 4);
        assert_eq!(bucket(u64::MAX), 4);
    }

    #[test]
    fn the_table_forgets_its_oldest_past_its_bound() {
        let mut t = Table::new(3);
        for key in 1..=5 {
            t.note(key, key as u64 * 10, 100, AGE);
        }
        assert_eq!(t.len(), 3);
        assert_eq!(t.forgotten, 2);
        assert_eq!(t.take(1), None);
        assert_eq!(t.take(2), None);
        assert_eq!(t.take(3), Some((30, 100, AGE)));
        assert_eq!(t.take(3), None);
    }

    #[test]
    fn a_copy_let_go_again_counts_from_its_last_let_go() {
        let mut t = Table::new(2);
        t.note(7, 10, 1, AGE);
        t.note(8, 11, 1, AGE);
        // 7 again, later: its new entry stands, the old order entry is
        // not taken for it.
        t.note(7, 50, 2, ROOM);
        t.note(9, 60, 1, AGE);
        assert_eq!(t.take(7), Some((50, 2, ROOM)));
        assert_eq!(t.take(8), None);
        assert_eq!(t.take(9), Some((60, 1, AGE)));
    }

    #[test]
    fn the_line_says_the_last_five_seconds() {
        let before = [0u64; COUNTS];
        let mut now = [0u64; COUNTS];
        // 3 let go by age, 2 MB.
        now[0] = 3;
        now[1] = 2 * MB;
        // One made again within 30 frames, one later than 3,600.
        let at = 2 * WHYS;
        now[at] = 1;
        now[at + 8] = 1;
        let changed = COUNTS - 1;
        now[changed] = 1050;
        let text = line(&before, &now, (3, 0), false, [0, 0]);
        assert!(text.contains("changed after its upload with nothing to tell of it 1050 (since the start 1050)"), "{text}");
        assert!(text.contains("let go 3 (by age 3 2 MB"), "{text}");
        assert!(text.contains("made again 2, within 30/120/600/3600/later frames of their let go 1/0/0/0/1"), "{text}");
        assert!(!text.contains("keep (VICTORY_TEXTURE_KEEP)"));
        assert!(line(&before, &now, (3, 0), true, [4, 5 * MB]).contains("idle copies kept now 4 5 MB"));
    }
}
