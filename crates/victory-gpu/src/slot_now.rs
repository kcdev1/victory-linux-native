//! `VICTORY_SLOT_NOW=1`: a buffer view the title writes into a
//! shader-visible slot is shown at once when the host copy it would be made
//! on is made already (`crate::descriptor::host::HostHeap::mirror`).
//!
//! The title picks buffers from the view heap by index (instance matrices,
//! meshlet buffers, vertex pools, bone rings). On the console a descriptor
//! is good the moment it is written. Here a buffer view written by the
//! title was made null on the host heap at once, and made only by the next
//! frame's heap pass (`crate::draw` `heap_buffers`) or a draw that reads
//! it through a table: every list the card ran in between that picked the
//! slot read zeros, lists already submitted among them (run g0 with
//! `VICTORY_GEO_CHECK=1`: 427.6 such writes a frame, 231-266 of them while
//! a list picking from the heap was on the card). The reason it was left
//! for later is that making it made the host copy of the whole buffer (up
//! to hundreds of MiB, `crate::shadow::find`) on the title's thread, for
//! views nothing might read; and a write has no list to copy bytes into.
//!
//! With the rule a title write of a picked buffer view (a buffer shader or
//! unordered access view of a resource or of placed memory: not a
//! constant view, not a texture, [`picked_buffer`]) is made now if the copy
//! [`crate::shadow::find`] would name holds a host buffer already
//! (`crate::shadow::find_made`: it makes nothing, so no copy and no card
//! memory is spent on a view nobody reads). Otherwise the slot is left null
//! as before. A slot made so is put in its heap's [`Pending`] set (only
//! once a list has picked from the heap: before, the heap's first pass
//! looks at every slot written). The next list asking `heap_buffers` for
//! the heap takes the set: the frame's pass list leaves the slots to its
//! pass (its spans cover every slot written before it, through the heap's
//! changed slots), any other list brings each view's range up to date in
//! itself, on its first picking draw or at a later one (a list that used
//! the heap before the write and draws more after it); a range outside the
//! pass's spans would show what the copy last held. A refresh of a copy
//! that is not write-watched copies the range whole each time (counted
//! apart): the pass copies such a copy every frame too, so that is added
//! copying, not moved.
//! `VICTORY_SLOT_NOW=first-use` also makes a missing host copy at the
//! write once a list has picked from the heap. Before then, the heap's
//! first pass can make the copy. The new view uses the same pending
//! refresh as a view of an existing copy.
//!
//! shortcut: lists that read such a slot before its range's refresh read
//! the copy as its last refresh left it (a ring's records of the last
//! frame, say), where they read zeros before: lists on the card at the
//! write (counted at the write), and lists submitted before the list that
//! took the slot, or after the take of the set and before the next
//! (counted at each submission with slots waiting). On the console the
//! card reads memory when it runs. Bytes written after the taking list's
//! preparing are seen at the next refresh.
//!
//! Off when unset, both console profiles alike. What it did is on a 5 s
//! line ([`line`]).

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU64, Ordering::Relaxed};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mode {
    Off,
    Existing,
    FirstUse,
}

fn parse_mode(asked: Option<&str>) -> Mode {
    match asked.map(str::trim) {
        Some("1") => Mode::Existing,
        Some("first-use") => Mode::FirstUse,
        _ => Mode::Off,
    }
}

fn mode() -> Mode {
    static MODE: std::sync::OnceLock<Mode> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| {
        let mode = parse_mode(std::env::var("VICTORY_SLOT_NOW").ok().as_deref());
        match mode {
            Mode::Off => {}
            Mode::Existing => tracing::info!(
                "buffer views the title writes into shader-visible slots are shown at once on a host copy made already \
                 (VICTORY_SLOT_NOW)"
            ),
            Mode::FirstUse => tracing::info!(
                "buffer views the title writes into shader-visible slots can make their first copy at the write \
                 (VICTORY_SLOT_NOW=first-use)"
            ),
        }
        mode
    })
}

pub(crate) fn on() -> bool {
    mode() != Mode::Off
}

/// Whether a title write of `view` is of a buffer a shader may pick from
/// the heap by index: a buffer shader or unordered access view of a
/// resource or of placed memory. Constant views (the title writes some
/// 14,000 a frame for tables), textures and samplers are not. The set
/// `VICTORY_GEO_CHECK` counts as shown null until made.
pub(crate) fn picked_buffer(view: &crate::descriptor::View) -> bool {
    use crate::descriptor::View;
    match view {
        View::Constant(..) | View::Sampler(_) | View::ConsoleSampler(_) => false,
        View::Placed(_, resource, _) => resource[0] == 1,
        View::Shader(r, _) | View::Unordered(r, _, _) => crate::resource::buffer_bytes(*r as crate::object::This).is_some(),
    }
}

/// What the host can make of a picked buffer view at the title's write
/// (`crate::descriptor::host::make_at_once`).
#[derive(Debug)]
pub(crate) enum Made<K> {
    /// Made on a copy made already: the host resource the slot shows.
    Shown(K),
    /// Made on a copy requested at the write.
    FirstUse(K),
    /// The copy it would be made on has no host buffer yet.
    NoCopy,
    /// The host would make none (no description, of no elements, not on
    /// an element of its copy, a view the host refuses): as the pass.
    Refused,
}

impl<K> Made<K> {
    fn make_missing(self, eager: bool, make: impl FnOnce() -> Option<K>) -> Self {
        match self {
            Self::NoCopy if eager => make().map_or(Self::NoCopy, Self::FirstUse),
            _ => self,
        }
    }

    pub(crate) fn at_first_use(self, pending: &Pending, make: impl FnOnce() -> Option<K>) -> Self {
        self.make_missing(mode() == Mode::FirstUse && pending.has_picked(), || {
            count(FIRST_USE_TRIED, 1);
            make()
        })
    }
}

/// What a title write of a slot does (pure, for testing).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum At {
    /// The slot is made from the view now.
    Now,
    /// The slot is made now after requesting a host copy.
    FirstUse,
    /// Left null until a pass or a draw makes it: no host copy yet.
    NoCopy,
    /// Left null: the host makes none.
    Refused,
    /// Not the rule's: as before.
    AsBefore,
}

/// [`At`] for a write of a slot: `on`, the rule is on; `left`, the slot
/// is left for later as before (a title write of a buffer view, not for a
/// draw); `view_heap`, not a sampler heap; `waiting`, the view waits for a
/// texture's copy; `picked`, [`picked_buffer`]; `made` what the host made
/// (asked only when all else holds). Pure, for testing.
pub(crate) fn decide<K>(on: bool, left: bool, view_heap: bool, waiting: bool, picked: bool, made: impl FnOnce() -> Made<K>) -> (At, Option<K>) {
    if !(on && left && view_heap && !waiting && picked) {
        return (At::AsBefore, None);
    }
    match made() {
        Made::Shown(k) => (At::Now, Some(k)),
        Made::FirstUse(k) => (At::FirstUse, Some(k)),
        Made::NoCopy => (At::NoCopy, None),
        Made::Refused => (At::Refused, None),
    }
}

/// What [`Pending::push`] did with a slot made at the title's write.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Put {
    /// Put for the next list picking from the heap.
    New,
    /// It was there already: made again before a list took it.
    Again,
    /// No list has picked from the heap yet: not kept (its first pass looks
    /// at every slot written since the last, `crate::draw` `heap_buffers`).
    NotPicked,
}

/// A view heap's title slots made at the title's write since a list last
/// took them ([`Pending::take`]): their ranges are brought up to date in
/// that list. A set, so a slot written again before a take is there once;
/// kept only for a heap some list has picked from ([`Pending::picked`]),
/// so the set of a heap nothing picks from stays empty. Beside it, what the
/// line counts of lists that may read such a slot's range before it is
/// brought up to date ([`submitted`]).
#[derive(Default)]
pub(crate) struct Pending {
    slots: std::sync::Mutex<std::collections::HashSet<u32>>,
    /// Slots in `slots` (read without the lock at every picking draw).
    queued: AtomicU64,
    /// Slots made at the write whose ranges no submission has brought up
    /// to date yet: put and not taken, or taken by a list not yet at its
    /// submission's steps. A lower bound: the heap's pass submission sets
    /// it to the slots still put ([`settle`]).
    waiting: AtomicI64,
    /// The newest submission with a list picking from the heap.
    sent: AtomicU64,
    /// Whether a list has picked from the heap.
    picked: AtomicBool,
}

impl Pending {
    /// Slot `index` was made at the title's write.
    pub(crate) fn push(&self, index: u32) -> Put {
        if !self.has_picked() {
            return Put::NotPicked;
        }
        let mut set = self.slots.lock().unwrap_or_else(|e| e.into_inner());
        if !set.insert(index) {
            return Put::Again;
        }
        self.queued.fetch_add(1, Relaxed);
        self.waiting.fetch_add(1, Relaxed);
        Put::New
    }

    /// A list picks from the heap.
    pub(crate) fn picked(&self) {
        if !self.has_picked() {
            self.picked.store(true, Relaxed);
        }
    }

    fn has_picked(&self) -> bool {
        self.picked.load(Relaxed)
    }

    /// Whether slots are put (no lock).
    pub(crate) fn queued(&self) -> bool {
        self.queued.load(Relaxed) != 0
    }

    /// The slots put since the last take, each once, in order.
    pub(crate) fn take(&self) -> Vec<u32> {
        let mut slots: Vec<u32> = {
            let mut set = self.slots.lock().unwrap_or_else(|e| e.into_inner());
            if set.is_empty() {
                return Vec::new();
            }
            self.queued.store(0, Relaxed);
            set.drain().collect()
        };
        slots.sort_unstable();
        slots
    }

    /// `n` slots taken no longer wait (their record is gone: nothing to
    /// bring up to date).
    pub(crate) fn gone(&self, n: u64) {
        if n != 0 {
            self.waiting.fetch_sub(n as i64, Relaxed);
        }
    }

    /// Whether a submission with a list picking from the heap has not
    /// finished on the card, `finished` being the last one that has
    /// (`crate::host::finished`): its lists read a slot made now on the
    /// copy as its last refresh left it.
    pub(crate) fn in_air(&self, finished: u64) -> bool {
        self.sent.load(Relaxed) > finished
    }

    /// Slots waiting (none below 0).
    fn waiting(&self) -> u64 {
        self.waiting.load(Relaxed).max(0) as u64
    }
}

/// A list's steps in its submission for heap `pending`'s slots
/// ([`Step::run`], from `HostList::defer_host`): `taken` slots it brings up
/// to date; `list`: counted as a list picking from the heap (its first
/// ask); `pass`: the heap's pass list (its spans cover every slot written
/// before it).
pub(crate) struct Step {
    pending: Arc<Pending>,
    taken: AtomicU64,
    list: bool,
    pass: bool,
}

impl Step {
    pub(crate) fn new(pending: Arc<Pending>, taken: u64, list: bool, pass: bool) -> Step {
        Step { pending, taken: AtomicU64::new(taken), list, pass }
    }

    /// At the list's step: noted for [`submitted`] (the slots taken once,
    /// should the list run again).
    pub(crate) fn run(&self) {
        if !on() {
            return;
        }
        let taken = self.taken.swap(0, Relaxed);
        STEPS.with(|s| s.borrow_mut().push((self.pending.clone(), taken, self.list, self.pass)));
    }
}

thread_local! {
    /// The steps of the submission being prepared on this thread:
    /// (heap's set, slots taken, a picking list, the pass list).
    static STEPS: std::cell::RefCell<Vec<(Arc<Pending>, u64, bool, bool)>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// The waiting count of `pending` after a submission whose lists of the
/// heap took `taken` slots (`pass`: the heap's pass list among them, which
/// brought every slot written before it up to date: what still waits is
/// what is put). Pure but for `pending`, for testing.
fn settle(pending: &Pending, taken: u64, pass: bool) -> u64 {
    if pass {
        pending.waiting.store(pending.queued.load(Relaxed) as i64, Relaxed);
    } else if taken != 0 {
        pending.waiting.fetch_sub(taken as i64, Relaxed);
    }
    pending.waiting()
}

/// The steps of every list of submission `submission` are done and its
/// refreshes flushed (`crate::host`): every list of it reads the host
/// copies as they are now. Per heap, the slots its lists brought up to date
/// no longer wait; if some still do, its picking lists may read their
/// ranges as the copies' last refresh left them (counted).
pub(crate) fn submitted(submission: u64) {
    if !on() {
        return;
    }
    let steps = STEPS.with(|s| std::mem::take(&mut *s.borrow_mut()));
    if steps.is_empty() {
        return;
    }
    let mut heaps: Vec<&Arc<Pending>> = Vec::new();
    for (p, ..) in &steps {
        if !heaps.iter().any(|h| Arc::ptr_eq(h, p)) {
            heaps.push(p);
        }
    }
    for p in heaps {
        let mine = steps.iter().filter(|s| Arc::ptr_eq(&s.0, p));
        let taken: u64 = mine.clone().map(|s| s.1).sum();
        let lists = mine.clone().filter(|s| s.2).count() as u64;
        let pass = mine.clone().any(|s| s.3);
        p.sent.fetch_max(submission, Relaxed);
        let waiting = settle(p, taken, pass);
        if waiting > 0 && lists > 0 {
            count(WAIT_LOOKS, 1);
            count(WAIT_LISTS, lists);
            count(WAIT_SLOTS, waiting);
        }
    }
}

/// Since the last line: picked buffer view writes looked at; made at once
/// (of them unordered access views; while a list picking from the heap was
/// in the air; made again before a list took them; on heaps no list picked
/// from yet; made at first use and attempts); left null for want of a copy;
/// left null, refused; taken by
/// the heap's pass list (covered by its spans); ranges brought up to date
/// by a later list using the heap, and their view bytes (of them at a
/// later draw of a list that used the heap before; on copies not
/// write-watched, and their bytes, which each such refresh copies whole);
/// slots taken that no longer showed the view made at the write (made
/// again or written since); taken slots whose range's copy is not the one
/// the slot shows; (diagnostics, `VICTORY_GEO_CHECK`) ranges outside the
/// heap's newest pass spans and their blocks; submissions of picking lists
/// while slots waited for their range's refresh, their picking lists, and
/// the waiting slots summed; the time at the writes and at the takes, in
/// ns (one picked write in 64 timed, times 64).
pub(crate) static COUNTS: [AtomicU64; 25] = [const { AtomicU64::new(0) }; 25];
pub(crate) const WRITES: usize = 0;
pub(crate) const NOW: usize = 1;
pub(crate) const NOW_UNORDERED: usize = 2;
pub(crate) const NO_COPY: usize = 3;
pub(crate) const REFUSED: usize = 4;
pub(crate) const DRAINED: usize = 5;
pub(crate) const DRAINED_BYTES: usize = 6;
pub(crate) const DRAIN_GONE: usize = 7;
pub(crate) const DRAIN_ELSEWHERE: usize = 8;
pub(crate) const WRITE_NS: usize = 9;
pub(crate) const DRAIN_NS: usize = 10;
pub(crate) const NOW_IN_AIR: usize = 11;
pub(crate) const NOW_AGAIN: usize = 12;
pub(crate) const NOW_NOT_PICKED: usize = 13;
pub(crate) const COVERED: usize = 14;
pub(crate) const DRAINED_LATER: usize = 15;
pub(crate) const DRAIN_UNWATCHED: usize = 16;
pub(crate) const DRAIN_UNWATCHED_BYTES: usize = 17;
pub(crate) const DRAIN_UNLOOKED: usize = 18;
pub(crate) const DRAIN_UNLOOKED_BLOCKS: usize = 19;
pub(crate) const WAIT_LOOKS: usize = 20;
pub(crate) const WAIT_LISTS: usize = 21;
pub(crate) const WAIT_SLOTS: usize = 22;
const FIRST_USE: usize = 23;
const FIRST_USE_TRIED: usize = 24;

pub(crate) fn count(i: usize, n: u64) {
    if n != 0 {
        COUNTS[i].fetch_add(n, Relaxed);
    }
}

/// One picked write in 64 is timed ([`write_done`]).
pub(crate) fn write_timed() -> Option<std::time::Instant> {
    static CALLS: AtomicU64 = AtomicU64::new(0);
    CALLS.fetch_add(1, Relaxed).is_multiple_of(64).then(std::time::Instant::now)
}

pub(crate) fn write_done(t: Option<std::time::Instant>) {
    if let Some(t) = t {
        count(WRITE_NS, 64 * t.elapsed().as_nanos() as u64);
    }
}

/// A write decided `at` (an unordered access view's: `unordered`).
pub(crate) fn decided(at: At, unordered: bool) {
    match at {
        At::AsBefore => return,
        At::Now | At::FirstUse => {
            count(if at == At::FirstUse { FIRST_USE } else { NOW }, 1);
            count(NOW_UNORDERED, u64::from(unordered));
        }
        At::NoCopy => count(NO_COPY, 1),
        At::Refused => count(REFUSED, 1),
    }
    count(WRITES, 1);
}

/// A slot made at the write was `put`; `in_air`: [`Pending::in_air`].
pub(crate) fn put(put: Put, in_air: bool) {
    match put {
        Put::New => {}
        Put::Again => count(NOW_AGAIN, 1),
        Put::NotPicked => count(NOW_NOT_PICKED, 1),
    }
    count(NOW_IN_AIR, u64::from(in_air));
}

/// The 5 s line, per frame over `frames`, the counts taken; `None` with
/// the rule off. `geo`: the geometry check is on (its field is printed).
pub(crate) fn line(frames: f64, geo: bool) -> Option<String> {
    if !on() {
        return None;
    }
    let frames = frames.max(1.0);
    let c: Vec<f64> = COUNTS.iter().map(|a| a.swap(0, Relaxed) as f64 / frames).collect();
    let unlooked = if geo {
        format!(
            ", {:.1} of these ranges ({:.1} blocks of 64 KiB) outside the heap's newest pass spans (VICTORY_GEO_CHECK              does not follow them)",
            c[DRAIN_UNLOOKED], c[DRAIN_UNLOOKED_BLOCKS]
        )
    } else {
        String::new()
    };
    let first_use = if mode() == Mode::FirstUse {
        format!(", {:.1} first-use views made in {:.1} attempts", c[FIRST_USE], c[FIRST_USE_TRIED])
    } else {
        String::new()
    };
    Some(format!(
        "buffer slots written by the title per frame (VICTORY_SLOT_NOW): {:.1} picked buffer views, {:.1} shown at once \
         on a host copy made already{first_use} ({:.1} unordered; {:.1} while a list picking from the heap was in the air, \
         which reads the copy as its last refresh left it; {:.1} made again before a list took them; {:.1} on heaps no list \
         picked from yet, left to the first pass), left null: {:.1} no host copy yet, {:.1} refused by the host; taken by \
         the heap's pass list {:.1} (its spans cover them); ranges brought up to date by another list using the heap \
         {:.1} ({:.2} MB of view ranges; {:.1} at a later draw of a list that used the heap before; {:.1} on copies not \
         write-watched, {:.2} MB copied whole each time), {:.1} slots no longer showing the view made at the write, {:.1} \
         on another copy than the slot shows{unlooked}; {:.1} submissions of picking lists ({:.1} lists) while slots \
         shown at once waited for their range's refresh ({:.1} slots summed, a lower bound; the lists may not pick \
         them); time {:.3} ms at the writes (1 picked write in 64 timed) + {:.3} ms at the lists",
        c[WRITES],
        c[NOW],
        c[NOW_UNORDERED],
        c[NOW_IN_AIR],
        c[NOW_AGAIN],
        c[NOW_NOT_PICKED],
        c[NO_COPY],
        c[REFUSED],
        c[COVERED],
        c[DRAINED],
        c[DRAINED_BYTES] / 1e6,
        c[DRAINED_LATER],
        c[DRAIN_UNWATCHED],
        c[DRAIN_UNWATCHED_BYTES] / 1e6,
        c[DRAIN_GONE],
        c[DRAIN_ELSEWHERE],
        c[WAIT_LOOKS],
        c[WAIT_LISTS],
        c[WAIT_SLOTS],
        c[WRITE_NS] / 1e6,
        c[DRAIN_NS] / 1e6,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::descriptor::View;

    #[test]
    fn switch_distinguishes_existing_copies_and_first_use() {
        assert_eq!(parse_mode(None), Mode::Off);
        assert_eq!(parse_mode(Some("0")), Mode::Off);
        assert_eq!(parse_mode(Some("")), Mode::Off);
        assert_eq!(parse_mode(Some("1")), Mode::Existing);
        assert_eq!(parse_mode(Some("first-use")), Mode::FirstUse);
    }

    #[test]
    fn first_use_only_tries_to_make_a_missing_copy() {
        let unexpected = || panic!("only the first-use mode should try to make a missing copy");
        assert!(matches!(Made::Shown(1).make_missing(true, unexpected), Made::Shown(1)));
        assert!(matches!(Made::Refused.make_missing(true, unexpected), Made::Refused));
        assert!(matches!(Made::NoCopy.make_missing(false, unexpected), Made::NoCopy));
        assert!(matches!(Made::<u32>::NoCopy.make_missing(true, || None), Made::NoCopy));
        assert_eq!(
            decide(true, true, true, false, true, || Made::NoCopy.make_missing(true, || Some(7))),
            (At::FirstUse, Some(7))
        );
    }

    /// The rule shows a written buffer view at once only on a copy made
    /// already; with the switch off, or for anything that is not a title
    /// write of a picked buffer view, every write goes as before (the host
    /// is not even asked).
    #[test]
    fn a_written_buffer_view_is_shown_at_once_only_on_a_copy_made_already() {
        let made = || Made::Shown(7u32);
        assert_eq!(decide(true, true, true, false, true, made), (At::Now, Some(7)));
        assert_eq!(decide(true, true, true, false, true, || Made::<u32>::NoCopy), (At::NoCopy, None));
        assert_eq!(decide(true, true, true, false, true, || Made::<u32>::Refused), (At::Refused, None));
        let never = || -> Made<u32> { panic!("the host is asked only for the rule's writes") };
        for (on, left, view_heap, waiting, picked) in [
            (false, true, true, false, true),
            (true, false, true, false, true),
            (true, true, false, false, true),
            (true, true, true, true, true),
            (true, true, true, false, false),
        ] {
            assert_eq!(decide(on, left, view_heap, waiting, picked, never), (At::AsBefore, None));
        }
    }

    /// The views the rule makes are the buffer views of placed memory (and
    /// of buffer objects, which need the resource table): not constant
    /// views, placed textures or samplers.
    #[test]
    fn only_buffer_views_are_picked_buffers() {
        let mut buffer = [0u32; 14];
        buffer[0] = 1;
        let mut texture = [0u32; 14];
        texture[0] = 3;
        assert!(picked_buffer(&View::Placed(false, buffer, [0; 16])));
        assert!(picked_buffer(&View::Placed(true, buffer, [0; 16])));
        assert!(!picked_buffer(&View::Placed(false, texture, [0; 16])));
        assert!(!picked_buffer(&View::Constant(0x1000, 256)));
        assert!(!picked_buffer(&View::Sampler([0; 13])));
    }

    /// A slot made at a write twice before a list takes the set comes out
    /// once; a second take is empty.
    #[test]
    fn slots_made_at_the_write_are_taken_once() {
        let p = Pending::default();
        assert!(p.take().is_empty());
        // Not kept before a list picked from the heap.
        assert_eq!(p.push(5), Put::NotPicked);
        assert!(!p.queued());
        p.picked();
        assert_eq!(p.push(9), Put::New);
        assert_eq!(p.push(3), Put::New);
        assert_eq!(p.push(9), Put::Again);
        assert!(p.queued());
        assert_eq!(p.waiting(), 2);
        assert_eq!(p.take(), vec![3, 9]);
        assert!(!p.queued());
        assert!(p.take().is_empty());
    }

    /// Slots made at the write wait until a submission with the list that
    /// took them is prepared; one whose record went no longer waits; the
    /// pass list's submission leaves waiting only what is put after its
    /// take. A list's step that runs twice gives its slots once.
    #[test]
    fn slots_wait_until_the_list_that_took_them_is_submitted() {
        let p = Arc::new(Pending::default());
        p.picked();
        for i in 0..4 {
            p.push(i);
        }
        let taken = p.take();
        assert_eq!(taken.len(), 4);
        p.gone(1);
        assert_eq!(p.waiting(), 3);
        // Another submission before it: still waiting.
        assert_eq!(settle(&p, 0, false), 3);
        assert_eq!(settle(&p, 3, false), 0);
        // Put, taken by the pass list, two more put after its take.
        p.push(7);
        let _ = p.take();
        p.push(8);
        p.push(9);
        assert_eq!(p.waiting(), 3);
        assert_eq!(settle(&p, 0, true), 2);
        // A step run twice.
        let step = Step::new(p.clone(), 2, true, false);
        assert_eq!(step.taken.swap(0, Relaxed), 2);
        assert_eq!(step.taken.swap(0, Relaxed), 0);
    }

    /// A slot made at once while a submission picking from the heap has
    /// not finished is in the air; once it has, not.
    #[test]
    fn a_slot_made_under_a_picking_submission_on_the_card_is_in_the_air() {
        let p = Pending::default();
        assert!(!p.in_air(0));
        p.sent.fetch_max(12, Relaxed);
        assert!(p.in_air(11));
        assert!(!p.in_air(12));
    }
}
