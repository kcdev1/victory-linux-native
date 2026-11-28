//! `VICTORY_PICK_FRESH=1` (off unless set; Linux): COUNTING ONLY. What a
//! refresh of the heap pass's spans at every later submission that picks
//! buffers from the heap would copy, counted on a 5 s line ([`line`]); the
//! refresh itself is not built.
//!
//! The bytes of buffers shaders pick from the view heap by index are
//! brought up to date once per frame and heap, by the first list recorded
//! with such a shader (`draw.rs` `heap_buffers`, its own "seen a frame
//! late" shortcut): what the title writes into them after that list's
//! preparing is read a frame late by every later list of the frame (run
//! g0, `VICTORY_GEO_CHECK=1`: 12.3 of 13.6 looks a frame late, 961 late
//! block-looks, 218-260 blocks newly late a frame). The rule designed
//! against it copies, at every picking submission, the blocks of the
//! pass's spans the guards show written since. Its stated cost may be over
//! 2 ms a frame (each newly late block once: 14-17 MB, 2.6-3.8 ms of
//! copying, mostly moved from the next pass; up to 63 MB if every late
//! block-look is a rewrite), so only its counter is built: which blocks it
//! would ask for, the first time in a pass (what the cheaper "once a
//! pass" form would copy) and again (an upper bound for the full form:
//! nothing guards them again here, so a block written once is asked at
//! every look after), and the blocks it would leave out.
//!
//! At the pass list's step in its submission ([`publish`]) the guard bits
//! of the plan's blocks are taken; after the steps of each submission with
//! a list picking from the heap ([`submitted`]) a block is one the rule
//! would ask for if it is open now (or was found written by another
//! copy's asking since, [`found_written`]) and is neither noted absent by
//! the loader (nothing to read) nor opened by a copy-back of shaders'
//! writes into its own copy (that copy holds the bytes, [`back_write`]). A
//! block copied into the pass's copy since ([`copied`]) is followed again.
//! Copies that are not write-watched are left out of the plan and counted
//! apart (every pass copies them whole).
//!
//! Nothing here waits, copies or guards. Off when unset; both console
//! profiles alike.

use std::cell::RefCell;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock, RwLock};

/// The write watch's block, and the blocks of one guard word.
pub(crate) const BLOCK: u64 = 0x1_0000;
pub(crate) const WORD_BLOCKS: u64 = 64;

/// `VICTORY_PICK_FRESH` as asked: on only for `1`. Pure, for testing.
fn parse_on(asked: Option<&str>) -> bool {
    asked.map(str::trim) == Some("1")
}

/// Whether the count is on (`VICTORY_PICK_FRESH=1`, Linux).
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let asked = parse_on(std::env::var("VICTORY_PICK_FRESH").ok().as_deref());
        if asked && cfg!(windows) {
            tracing::warn!("VICTORY_PICK_FRESH: not available on Windows (no guard bits): off");
            return false;
        }
        if asked {
            tracing::info!(
                "picked buffers a refresh at every later picking submission would copy are counted (VICTORY_PICK_FRESH; \
                 counting only: the refresh is not built, its stated cost may be over 2 ms a frame)"
            );
        }
        asked
    })
}

/// The guard bits of word `word` (blocks `word * 64 ..`): set is guarded.
fn guard_word(word: u64) -> u64 {
    #[cfg(not(windows))]
    return victory_loader::linux::watch::guard_word(word as usize);
    #[cfg(windows)]
    {
        let _ = word;
        0
    }
}

/// The blocks of word `word` the loader notes absent (nothing to read).
fn absent_word(word: u64) -> u64 {
    #[cfg(not(windows))]
    return victory_loader::linux::watch::absent_word(word as usize);
    #[cfg(windows)]
    {
        let _ = word;
        0
    }
}

/// The blocks of `[from, to)` in each guard word: (word, mask), in order.
pub(crate) fn words_of(from: u64, to: u64, mut each: impl FnMut(u64, u64)) {
    if from >= to {
        return;
    }
    let (first, last) = (from / BLOCK, (to - 1) / BLOCK);
    for word in first / WORD_BLOCKS..=last / WORD_BLOCKS {
        let lo = first.max(word * WORD_BLOCKS) - word * WORD_BLOCKS;
        let hi = last.min(word * WORD_BLOCKS + WORD_BLOCKS - 1) - word * WORD_BLOCKS;
        let mask = if hi - lo == 63 { u64::MAX } else { ((1u64 << (hi - lo + 1)) - 1) << lo };
        each(word, mask);
    }
}

/// What one frame's pass over a heap's buffer views refreshes: the span of
/// title memory its picked views cover on each host copy, and those
/// spans' blocks by guard word. Made where the pass is recorded (also
/// `crate::geo_lag`'s).
pub(crate) struct Plan {
    /// Guard words, in order, and the spans' blocks in each.
    pub(crate) words: Vec<u64>,
    pub(crate) masks: Vec<u64>,
    /// (from, to, copy id), by `from`.
    pub(crate) spans: Vec<(u64, u64, u64)>,
    /// (copy id, index in `spans`), by id.
    pub(crate) by_id: Vec<(u64, u32)>,
}

impl Plan {
    /// The plan for `spans` (copy id, from, to).
    pub(crate) fn new(spans: impl IntoIterator<Item = (u64, u64, u64)>) -> Plan {
        let mut spans: Vec<(u64, u64, u64)> = spans.into_iter().filter(|s| s.1 < s.2).map(|(id, f, t)| (f, t, id)).collect();
        spans.sort_unstable();
        let mut pairs: Vec<(u64, u64)> = Vec::with_capacity(spans.len() * 2);
        for &(from, to, _) in &spans {
            words_of(from, to, |w, m| pairs.push((w, m)));
        }
        pairs.sort_unstable_by_key(|p| p.0);
        let (mut words, mut masks): (Vec<u64>, Vec<u64>) = (Vec::with_capacity(pairs.len()), Vec::with_capacity(pairs.len()));
        for (w, m) in pairs {
            if words.last() == Some(&w) {
                *masks.last_mut().expect("as words") |= m;
            } else {
                words.push(w);
                masks.push(m);
            }
        }
        let mut by_id: Vec<(u64, u32)> = spans.iter().enumerate().map(|(i, s)| (s.2, i as u32)).collect();
        by_id.sort_unstable();
        Plan { words, masks, spans, by_id }
    }

    pub(crate) fn word_index(&self, word: u64) -> Option<usize> {
        self.words.binary_search(&word).ok()
    }

    /// A span over some of block `block`: the copy id and the span.
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    pub(crate) fn span_over(&self, block: u64) -> Option<(u64, u64, u64)> {
        let (at, end) = (block * BLOCK, block * BLOCK + BLOCK);
        let k = self.spans.partition_point(|s| s.0 < end);
        self.spans[..k].iter().rev().take(16).find(|s| at < s.1).map(|s| (s.2, s.0, s.1))
    }

    /// The spans of copy `id`.
    pub(crate) fn spans_of(&self, id: u64) -> impl Iterator<Item = (u64, u64)> + '_ {
        let k = self.by_id.partition_point(|p| p.0 < id);
        self.by_id[k..].iter().take_while(move |p| p.0 == id).map(|p| {
            let s = self.spans[p.1 as usize];
            (s.0, s.1)
        })
    }

    /// The blocks of copy `id`'s spans inside `[lo, hi)`: (word, mask).
    pub(crate) fn own_words(&self, id: u64, lo: u64, hi: u64) -> Vec<(u64, u64)> {
        let mut own = Vec::new();
        for (from, to) in self.spans_of(id) {
            words_of(from.max(lo), to.min(hi), |w, m| own.push((w, m)));
        }
        own
    }
}

#[derive(Clone, Copy)]
enum N {
    Passes,
    Followed,
    OpenAtStep,
    Words,
    Unwatched,
    UnwatchedBytes,
    Looks,
    Lists,
    ListsBefore,
    Asked,
    First,
    Again,
    Found,
    BeforeStep,
    Absent,
    Own,
    CostPlanNs,
    CostLookNs,
    CostHookNs,
    Count,
}

static COUNTS: [AtomicU64; N::Count as usize] = [const { AtomicU64::new(0) }; N::Count as usize];

fn add(n: N, v: u64) {
    if v != 0 {
        COUNTS[n as usize].fetch_add(v, Ordering::Relaxed);
    }
}

/// One look at a pass's blocks after a later submission's steps, in blocks.
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
struct Look {
    /// What the rule would ask for: open now (or found written by another
    /// copy's asking), not absent, not opened by a copy-back into its copy.
    asked: u64,
    /// Of them, not asked at an earlier look of this pass (the "once a
    /// pass" form copies these), and the rest.
    first: u64,
    again: u64,
    /// Of them, found written by another copy's asking (guarded again).
    found: u64,
    /// Of them, open since before the pass list's step (not followed).
    before_step: u64,
    /// Open blocks left out: noted absent; opened by a copy-back into the
    /// pass's own copy.
    absent: u64,
    own: u64,
}

/// The bits of one guard word's blocks in a [`Pass`].
#[derive(Default)]
struct Word {
    /// Guarded at the pass list's step (or at a copy into the pass's copy
    /// since).
    guarded: AtomicU64,
    /// Found written by an asking of another copy since (re-guarded).
    found: AtomicU64,
    /// Opened by a copy-back of shaders' writes into the pass's own copy.
    own: AtomicU64,
    /// Asked for at a look of this pass already.
    asked: AtomicU64,
}

/// One heap's pass as its list was submitted.
struct Pass {
    heap: usize,
    /// The frame the pass was recorded in.
    frame: u64,
    plan: Arc<Plan>,
    words: Vec<Word>,
}

impl Pass {
    /// The pass of `plan` for heap `heap`, recorded in `frame`, at its
    /// list's step, the guards read by `read`: (pass, blocks guarded, open).
    fn take(heap: usize, frame: u64, plan: Arc<Plan>, read: impl Fn(u64) -> u64) -> (Pass, u64, u64) {
        let (mut followed, mut open) = (0, 0);
        let words = plan
            .words
            .iter()
            .zip(&plan.masks)
            .map(|(&w, &m)| {
                let g = read(w) & m;
                followed += u64::from(g.count_ones());
                open += u64::from((m & !g).count_ones());
                let word = Word::default();
                word.guarded.store(g, Ordering::Relaxed);
                word
            })
            .collect();
        (Pass { heap, frame, plan, words }, followed, open)
    }

    /// What the rule would ask for now, the guards read by `guard` and the
    /// absent bits by `absent` ([`Look`]).
    fn look(&self, guard: impl Fn(u64) -> u64, absent: impl Fn(u64) -> u64) -> Look {
        let mut l = Look::default();
        for (i, (&w, &m)) in self.plan.words.iter().zip(&self.plan.masks).enumerate() {
            let word = &self.words[i];
            let found = word.found.load(Ordering::Relaxed) & m;
            let open = m & !guard(w);
            if open == 0 && found == 0 {
                continue;
            }
            let own = word.own.load(Ordering::Relaxed);
            let gone = if open == 0 { 0 } else { open & absent(w) };
            l.absent += u64::from(gone.count_ones());
            l.own += u64::from((open & own & !gone).count_ones());
            let asked = ((open & !gone) | found) & !own;
            if asked == 0 {
                continue;
            }
            let first = asked & !word.asked.fetch_or(asked, Ordering::Relaxed);
            l.asked += u64::from(asked.count_ones());
            l.first += u64::from(first.count_ones());
            l.again += u64::from((asked & !first).count_ones());
            l.found += u64::from((asked & found & !open).count_ones());
            l.before_step += u64::from((asked & !word.guarded.load(Ordering::Relaxed)).count_ones());
        }
        l
    }

    /// Blocks `blocks` were found written by an asking (and guarded
    /// again): stale in the pass's copy, unless what opened them was a
    /// copy-back into that copy (then they are followed again).
    fn found(&self, blocks: impl Iterator<Item = u64>) {
        for block in blocks {
            if let Some(i) = self.plan.word_index(block / WORD_BLOCKS) {
                let bit = 1u64 << (block % WORD_BLOCKS);
                if self.plan.masks[i] & bit == 0 {
                    continue;
                }
                let word = &self.words[i];
                if word.own.load(Ordering::Relaxed) & bit == 0 || word.own.fetch_and(!bit, Ordering::Relaxed) & bit == 0 {
                    word.found.fetch_or(bit, Ordering::Relaxed);
                }
            }
        }
    }

    /// Blocks of `[lo, hi)` were copied into copy `id`: those of its spans
    /// are current again, followed from the guards read by `read`.
    fn copied(&self, id: u64, lo: u64, hi: u64, read: &impl Fn(u64) -> u64) {
        for (from, to) in self.plan.spans_of(id) {
            words_of(from.max(lo), to.min(hi), |w, m| {
                if let Some(i) = self.plan.word_index(w) {
                    let m = m & self.plan.masks[i];
                    let word = &self.words[i];
                    for clear in [&word.found, &word.own] {
                        if clear.load(Ordering::Relaxed) & m != 0 {
                            clear.fetch_and(!m, Ordering::Relaxed);
                        }
                    }
                    word.guarded.fetch_and(!m, Ordering::Relaxed);
                    word.guarded.fetch_or(read(w) & m, Ordering::Relaxed);
                }
            });
        }
    }

    /// A copy-back of copy `id` is about to write `[lo, hi)`, the guards
    /// read by `read` before it: the guarded blocks of `id`'s spans it
    /// opens hold in that copy what is written (not stale there).
    fn back(&self, id: u64, lo: u64, hi: u64, read: &impl Fn(u64) -> u64) {
        for (w, m) in self.plan.own_words(id, lo, hi) {
            if let Some(i) = self.plan.word_index(w) {
                let mine = m & self.plan.masks[i] & read(w);
                if mine != 0 {
                    self.words[i].own.fetch_or(mine, Ordering::Relaxed);
                }
            }
        }
    }
}

/// Each heap's last pass as submitted (a few heaps at most).
static PASSES: RwLock<Vec<Arc<Pass>>> = RwLock::new(Vec::new());
static ANY: AtomicBool = AtomicBool::new(false);

fn passes() -> Option<std::sync::RwLockReadGuard<'static, Vec<Arc<Pass>>>> {
    (on() && ANY.load(Ordering::Acquire)).then(|| PASSES.read().unwrap_or_else(|e| e.into_inner()))
}

/// One call in 64 of the hooks is timed (times 64 into the own time).
fn hook_timed() -> Option<std::time::Instant> {
    static CALLS: AtomicU64 = AtomicU64::new(0);
    CALLS.fetch_add(1, Ordering::Relaxed).is_multiple_of(64).then(std::time::Instant::now)
}

fn hook_done(t: Option<std::time::Instant>) {
    if let Some(t) = t {
        add(N::CostHookNs, 64 * t.elapsed().as_nanos() as u64);
    }
}

/// The plan of a heap pass over `spans` (copy id, from, to, whether the
/// copy is write-watched), where the pass is recorded: the watched copies'
/// spans; the others are counted.
pub(crate) fn plan(spans: impl Iterator<Item = (u64, u64, u64, bool)>) -> Arc<Plan> {
    let started = std::time::Instant::now();
    let (mut unwatched, mut bytes) = (0, 0);
    let plan = Plan::new(spans.filter_map(|(id, from, to, watched)| {
        if !watched {
            unwatched += 1;
            bytes += to.saturating_sub(from);
        }
        watched.then_some((id, from, to))
    }));
    add(N::Unwatched, unwatched);
    add(N::UnwatchedBytes, bytes);
    add(N::CostPlanNs, started.elapsed().as_nanos() as u64);
    Arc::new(plan)
}

/// The pass list of heap `heap` (the host heap's address), recorded in
/// frame `frame`, is at its step in its submission, whose asking guarded
/// its spans `plan`.
pub(crate) fn publish(heap: usize, frame: u64, plan: &Arc<Plan>) {
    if !on() {
        return;
    }
    let started = std::time::Instant::now();
    let (pass, followed, open) = Pass::take(heap, frame, plan.clone(), guard_word);
    add(N::Passes, 1);
    add(N::Followed, followed);
    add(N::OpenAtStep, open);
    add(N::Words, plan.words.len() as u64);
    {
        let mut all = PASSES.write().unwrap_or_else(|e| e.into_inner());
        match all.iter().position(|p| p.heap == heap) {
            // A pass list of an earlier frame submitted late keeps the newer.
            Some(k) if all[k].frame > frame => {}
            Some(k) => all[k] = Arc::new(pass),
            None => all.push(Arc::new(pass)),
        }
        ANY.store(true, Ordering::Release);
    }
    add(N::CostLookNs, started.elapsed().as_nanos() as u64);
}

thread_local! {
    /// The lists of the submission being prepared on this thread that pick
    /// buffers by index: (heap, frame recorded in).
    static PENDING: RefCell<Vec<(usize, u64)>> = const { RefCell::new(Vec::new()) };
}

/// A list recorded in frame `recorded` that picks buffers from heap `heap`
/// by index is at its step in its submission (the pass list too, after
/// [`publish`]). Looked at in [`submitted`].
pub(crate) fn picked(heap: usize, recorded: u64) {
    if on() {
        PENDING.with(|p| p.borrow_mut().push((heap, recorded)));
    }
}

/// The steps of every list of the submission being prepared are done and
/// its refreshes flushed: what its lists that pick buffers by index read
/// is the host copies as they are now. One look per heap against its
/// newest pass.
pub(crate) fn submitted() {
    if !on() {
        return;
    }
    let pending = PENDING.with(|p| std::mem::take(&mut *p.borrow_mut()));
    if pending.is_empty() {
        return;
    }
    let started = std::time::Instant::now();
    let mut heaps: Vec<usize> = pending.iter().map(|p| p.0).collect();
    heaps.sort_unstable();
    heaps.dedup();
    for heap in heaps {
        let pass = passes().and_then(|all| all.iter().find(|p| p.heap == heap).cloned());
        let Some(pass) = pass else {
            continue;
        };
        let lists = pending.iter().filter(|p| p.0 == heap);
        add(N::Looks, 1);
        add(N::Lists, lists.clone().count() as u64);
        add(N::ListsBefore, lists.filter(|p| p.1 > pass.frame).count() as u64);
        let l = pass.look(guard_word, absent_word);
        add(N::Asked, l.asked);
        add(N::First, l.first);
        add(N::Again, l.again);
        add(N::Found, l.found);
        add(N::BeforeStep, l.before_step);
        add(N::Absent, l.absent);
        add(N::Own, l.own);
    }
    add(N::CostLookNs, started.elapsed().as_nanos() as u64);
}

/// An asking found journal pages `pages` written (one page is one block).
pub(crate) fn found_written(pages: &[usize]) {
    if pages.is_empty() {
        return;
    }
    let Some(all) = passes() else {
        return;
    };
    let t = hook_timed();
    for p in all.iter() {
        p.found(pages.iter().map(|&b| b as u64));
    }
    hook_done(t);
}

/// We wrote title memory `[at, at + len)` at a submission (the title's
/// buffer copies on the CPU), told to the journal as written.
pub(crate) fn wrote(at: usize, len: usize) {
    if len == 0 {
        return;
    }
    let Some(all) = passes() else {
        return;
    };
    let t = hook_timed();
    let (first, last) = (at as u64 / BLOCK, (at + len - 1) as u64 / BLOCK);
    for p in all.iter() {
        p.found(first..=last);
    }
    hook_done(t);
}

/// Title memory `[lo, hi)` was copied into host copy `id`.
pub(crate) fn copied(id: u64, lo: usize, hi: usize) {
    if lo >= hi {
        return;
    }
    let Some(all) = passes() else {
        return;
    };
    let t = hook_timed();
    for p in all.iter() {
        p.copied(id, lo as u64, hi as u64, &guard_word);
    }
    hook_done(t);
}

/// A copy-back of host copy `id` (shaders' writes) is about to write title
/// memory `[at, at + len)` (before `crate::watch::writing` opens it).
pub(crate) fn back_write(id: u64, at: usize, len: usize) {
    if len == 0 {
        return;
    }
    let Some(all) = passes() else {
        return;
    };
    let t = hook_timed();
    for p in all.iter() {
        p.back(id, at as u64, (at + len) as u64, &guard_word);
    }
    hook_done(t);
}

/// The 5 s line, per frame over `frames`, the counts taken; `None` with
/// the count off.
pub(crate) fn line(frames: f64) -> Option<String> {
    if !on() {
        return None;
    }
    let frames = frames.max(1.0);
    let c: Vec<f64> = COUNTS.iter().map(|a| a.swap(0, Ordering::Relaxed) as f64 / frames).collect();
    let g = |n: N| c[n as usize];
    let mb = |blocks: f64| blocks * BLOCK as f64 / 1e6;
    Some(format!(
        "picked buffers a refresh at every later picking submission would copy, per frame (VICTORY_PICK_FRESH; counting \
         only, the refresh is not built): heap passes {:.2}, {:.0} blocks followed in {:.0} guard words, {:.0} open at the \
         pass list's step; spans of copies not write-watched {:.1} ({:.1} MB, copied whole by every pass, not followed); \
         {:.1} looks ({:.1} lists picking by index, {:.2} of them recorded after the pass they read); blocks it would ask \
         {:.1} ({:.1} MB): {:.1} first at this pass ({:.1} MB, what a refresh once a pass would copy), {:.1} asked again at \
         a later look ({:.1} MB, an upper bound: nothing guards them again here), {:.1} found by another copy's asking, \
         {:.1} open since before the pass list's step; left out: {:.1} absent, {:.1} opened by a copy-back into their own \
         copy; the count's own time {:.3} ms (plans) + {:.3} ms (passes and looks) + about {:.3} ms (hooks, 1 call in 64 \
         timed)",
        g(N::Passes),
        g(N::Followed),
        g(N::Words),
        g(N::OpenAtStep),
        g(N::Unwatched),
        g(N::UnwatchedBytes) / 1e6,
        g(N::Looks),
        g(N::Lists),
        g(N::ListsBefore),
        g(N::Asked),
        mb(g(N::Asked)),
        g(N::First),
        mb(g(N::First)),
        g(N::Again),
        mb(g(N::Again)),
        g(N::Found),
        g(N::BeforeStep),
        g(N::Absent),
        g(N::Own),
        g(N::CostPlanNs) / 1e6,
        g(N::CostLookNs) / 1e6,
        g(N::CostHookNs) / 1e6,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn switch_is_on_only_for_one() {
        assert!(!parse_on(None));
        assert!(!parse_on(Some("0")));
        assert!(!parse_on(Some("")));
        assert!(parse_on(Some("1")));
    }

    /// Guard (and absent) words the tests set by hand, one per word.
    struct Bits(Vec<AtomicU64>);

    impl Bits {
        fn new(words: usize) -> Bits {
            Bits((0..words).map(|_| AtomicU64::new(0)).collect())
        }
        fn guarded(plan: &Plan) -> Bits {
            let n = plan.words.last().map_or(0, |&w| w as usize + 1);
            let b = Bits::new(n);
            for (&w, &m) in plan.words.iter().zip(&plan.masks) {
                b.0[w as usize].fetch_or(m, Ordering::Relaxed);
            }
            b
        }
        fn read(&self) -> impl Fn(u64) -> u64 + '_ {
            |w| self.0.get(w as usize).map_or(0, |a| a.load(Ordering::Acquire))
        }
        fn clear(&self, b: u64) {
            self.0[(b / 64) as usize].fetch_and(!(1 << (b % 64)), Ordering::Relaxed);
        }
        fn set(&self, b: u64) {
            self.0[(b / 64) as usize].fetch_or(1 << (b % 64), Ordering::Relaxed);
        }
    }

    fn pass(plan: Plan, guards: &Bits) -> Pass {
        Pass::take(1, 3, Arc::new(plan), guards.read()).0
    }

    /// A block of the pass's spans the title writes after the pass list's
    /// step is asked for at every later look; the first time once.
    #[test]
    fn a_block_written_after_the_pass_is_asked_first_once_then_again() {
        let plan = Plan::new([(7, 0, 4 * BLOCK)]);
        let guards = Bits::guarded(&plan);
        let none = Bits::new(1);
        let p = pass(plan, &guards);
        assert_eq!(p.look(guards.read(), none.read()), Look::default());
        guards.clear(2);
        let l = p.look(guards.read(), none.read());
        assert_eq!((l.asked, l.first, l.again, l.before_step), (1, 1, 0, 0));
        let l = p.look(guards.read(), none.read());
        assert_eq!((l.asked, l.first, l.again), (1, 0, 1));
    }

    /// Absent blocks and blocks a copy-back into the pass's own copy opened
    /// are not asked for; a copy-back of another copy's is.
    #[test]
    fn absent_and_own_copy_back_blocks_are_left_out() {
        let plan = Plan::new([(7, 0, 4 * BLOCK), (9, 64 * BLOCK, 66 * BLOCK)]);
        let guards = Bits::guarded(&plan);
        let absent = Bits::new(2);
        let p = pass(plan, &guards);
        // Block 0 absent and open.
        guards.clear(0);
        absent.set(0);
        // Copy 7 writes back block 1, copy 9's copy-back writes block 3.
        p.back(7, BLOCK, 2 * BLOCK, &guards.read());
        guards.clear(1);
        p.back(9, 3 * BLOCK, 4 * BLOCK, &guards.read());
        guards.clear(3);
        let l = p.look(guards.read(), absent.read());
        assert_eq!((l.absent, l.own, l.asked), (1, 1, 1));
    }

    /// A block another copy's asking found written (and guarded again) is
    /// asked for; one copied into the pass's copy since is followed again.
    #[test]
    fn found_blocks_are_asked_until_copied_into_the_pass_copy() {
        let plan = Plan::new([(7, 0, 4 * BLOCK)]);
        let guards = Bits::guarded(&plan);
        let none = Bits::new(1);
        let p = pass(plan, &guards);
        p.found([2u64, 500].into_iter());
        let l = p.look(guards.read(), none.read());
        assert_eq!((l.asked, l.found), (1, 1));
        p.copied(7, 2 * BLOCK, 3 * BLOCK, &guards.read());
        assert_eq!(p.look(guards.read(), none.read()).asked, 0);
        // A copy into another copy does not clear it.
        p.found([1u64].into_iter());
        p.copied(9, 0, 4 * BLOCK, &guards.read());
        assert_eq!(p.look(guards.read(), none.read()).asked, 1);
    }

    /// Blocks open at the pass list's step (written between the asking and
    /// the step) are asked for and counted apart.
    #[test]
    fn blocks_open_at_the_step_are_asked_and_counted_apart() {
        let plan = Plan::new([(7, 0, 4 * BLOCK)]);
        let guards = Bits::guarded(&plan);
        guards.clear(1);
        let (p, followed, open) = Pass::take(1, 3, Arc::new(plan), guards.read());
        assert_eq!((followed, open), (3, 1));
        let l = p.look(guards.read(), Bits::new(1).read());
        assert_eq!((l.asked, l.before_step), (1, 1));
    }

    /// Unwatched copies are left out of the plan.
    #[test]
    fn the_plan_holds_watched_copies_only() {
        let p = plan([(7, 0, 2 * BLOCK, true), (9, 64 * BLOCK, 65 * BLOCK, false)].into_iter());
        assert_eq!(p.words, vec![0]);
        assert_eq!(p.masks, vec![0b11]);
    }
}
