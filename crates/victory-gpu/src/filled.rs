//! Textures the title fills whose host copy a copy on the GPU wrote
//! (`VICTORY_GPU_FILLED=1`; off by default).
//!
//! A texture the title fills (its host copy has no render target, depth or
//! unordered access flags: `crate::texture::title_written`) is brought up
//! to date from title memory: its staging buffer is detiled and copied in
//! (`crate::texture::upload`). The title also copies into such textures on
//! the GPU (a copy of a texture region or of a resource, a resolve): then
//! the host copy holds what the copy wrote, and title memory holds nothing
//! valid for it (on the console the copy writes that memory; here it
//! writes the host copy only).
//!
//! The decoration bake (ts3 frame 1025, ts4): `PS_BakeDecorations` draws a
//! ped's face into 2048x2048 targets, the result is compressed and copied
//! into a 1024x1024 BC3 texture the title fills. The texture pass had
//! recorded uploads of that texture from title memory before the bake's
//! copies (op 3302 on another list, op 3347 on the bake's own, the copies
//! at 15475); the other list was submitted after the bake's, and its
//! upload put title memory over the baked face: the waitress's mosaic,
//! until the title baked the ped again. The upload was skipped only on
//! lists recorded after the copy (`crate::texture::host_written`).
//!
//! With the switch:
//! - a copy into such a texture marks the subresources it writes (a region
//!   copy its whole subresource) GPU-filled when its list is submitted, in
//!   submission order (`HostList::commit_fills`): the order lists run in;
//! - an upload from title memory is recorded for the list's prelude, which
//!   is made at submission and runs just before the list, and that leaves
//!   out the subresources GPU-filled by then (an upload recorded before
//!   the copy on a list that runs after it); an upload asked for while all
//!   of the subresources are GPU-filled (on the list itself, or by lists
//!   submitted already) is not recorded. An upload that runs before the
//!   copy (in the same list's prelude, or on a list submitted before) is
//!   left as it is: the copy goes over it.
//! - the state ends when the title's CPU writes the texture's memory again:
//!   the write watch reports the memory written after the copy and its
//!   bytes hash otherwise than at the copy; or when the title releases the
//!   texture (a texture placed anew is another resource);
//! - a copy from a texture GPU-filled into another marks the other as
//!   well (as any copy into a texture the title fills does);
//! - a GPU-filled texture's host copy is never let go for room or as idle
//!   (`crate::resource::let_go_idle`): its contents cannot be made again
//!   from title memory. Counted.
//!
//! shortcut: memory the write watch cannot watch (physical-page views)
//! stays GPU-filled until the texture is released, as every texture the
//! host copied into stayed without the switch. A CPU write anywhere in the
//! texture's memory ends the state of all its subresources.

use std::collections::HashMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// The switch's value: 0 off, 1 on, 2 on without the left-out at
/// submission ([`keep_late`]).
fn mode() -> u8 {
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| {
        let mode = match std::env::var("VICTORY_GPU_FILLED").as_deref() {
            Ok("1") => 1,
            Ok("2") => 2,
            _ => 0,
        };
        if mode != 0 {
            tracing::info!(
                "textures the title fills that a copy on the GPU wrote keep what it wrote: no upload from title memory goes \
                 over it (also one recorded before the copy that runs after it), until the title writes their memory again; \
                 their host copies are not let go (VICTORY_GPU_FILLED={mode})"
            );
        }
        if mode == 2 {
            tracing::warn!(
                "VICTORY_GPU_FILLED=2 (diagnostics A/B): an upload recorded before a copy, on a list that runs after it, is \
                 NOT left out: it goes over the copy, as without the switch (the mosaic comes back by design)"
            );
        }
        mode
    })
}

/// Whether the switch is on (`VICTORY_GPU_FILLED=1` or `2`).
pub(crate) fn on() -> bool {
    mode() != 0
}

/// `VICTORY_GPU_FILLED=2`, an A/B for the dark clothes after the cut to
/// the diner (gf3 520, gf4 520, gf5 512-516): everything as with 1, but an
/// upload recorded before a copy that runs after it is made at submission
/// (over the copy, as the main build did), not left out. Counted as
/// `not_left_out_mode2`. If the clothes are right with 2 (and the
/// waitress's mosaic back), the left-out is what darkens them.
pub(crate) fn keep_late() -> bool {
    mode() == 2
}

/// A set of a texture's host subresources (by index).
#[derive(Clone, Default, Debug)]
pub(crate) struct Subs(Vec<u64>);

/// The same subresources (whatever words of none follow).
impl PartialEq for Subs {
    fn eq(&self, other: &Subs) -> bool {
        let n = self.0.len().max(other.0.len());
        (0..n).all(|i| self.0.get(i).copied().unwrap_or(0) == other.0.get(i).copied().unwrap_or(0))
    }
}

impl Eq for Subs {}

impl Subs {
    /// Subresources `[0, count)`.
    pub(crate) fn all(count: u32) -> Subs {
        let mut s = Subs::default();
        for sub in 0..count {
            s.insert(sub);
        }
        s
    }

    pub(crate) fn one(sub: u32) -> Subs {
        let mut s = Subs::default();
        s.insert(sub);
        s
    }

    pub(crate) fn insert(&mut self, sub: u32) {
        let word = sub as usize / 64;
        if self.0.len() <= word {
            self.0.resize(word + 1, 0);
        }
        self.0[word] |= 1 << (sub % 64);
    }

    #[cfg(test)]
    pub(crate) fn contains(&self, sub: u32) -> bool {
        self.0.get(sub as usize / 64).is_some_and(|w| w & (1 << (sub % 64)) != 0)
    }

    /// Adds those of `other`.
    pub(crate) fn add(&mut self, other: &Subs) {
        if self.0.len() < other.0.len() {
            self.0.resize(other.0.len(), 0);
        }
        for (a, b) in self.0.iter_mut().zip(&other.0) {
            *a |= b;
        }
    }

    /// These without those of `other`.
    pub(crate) fn without(&self, other: &Subs) -> Subs {
        let mut s = self.clone();
        for (a, b) in s.0.iter_mut().zip(&other.0) {
            *a &= !b;
        }
        s
    }

    pub(crate) fn len(&self) -> u32 {
        self.0.iter().map(|w| w.count_ones()).sum()
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.0.iter().all(|&w| w == 0)
    }

    /// The subresources, in order.
    pub(crate) fn iter(&self) -> impl Iterator<Item = u32> + '_ {
        self.0
            .iter()
            .enumerate()
            .flat_map(|(i, &w)| (0..64).filter(move |b| w & (1 << b) != 0).map(move |b| (i * 64 + b) as u32))
    }
}

/// A texture's title memory, as the table looks at it.
pub(crate) trait Memory {
    /// The write watch's asking now and, for each page of the memory
    /// written since tracking began, the asking that last found it
    /// written (`crate::watch::writes`); `None`: not write-watched.
    fn ask(&mut self) -> Option<(u64, Vec<u64>)>;
    /// A hash of the memory's bytes as they are now.
    fn hash(&mut self) -> u128;
}

/// A GPU-filled texture.
#[derive(Debug)]
struct Entry {
    subs: Subs,
    /// The write watch's asking when a copy was last submitted or the
    /// memory last looked at; `None`: the memory is not write-watched.
    asked: Option<u64>,
    /// The memory's bytes then (pages written since the copy that hash as
    /// they did were others' data in the same pages, or the same bytes).
    hash: u128,
    /// The frame it was last looked at in ([`Table::record`]): once a
    /// frame at most.
    looked: Option<u64>,
    /// The frame an upload of it from title memory was last left out at
    /// submission in ([`Table::left_out`]), if no copy was submitted into
    /// it since ([`Table::commit`]): while the entry lives, no upload from
    /// title memory runs into those subresources.
    left_at: Option<u64>,
}

/// What [`Table::record`] found for an upload.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Recorded {
    /// The subresources it may copy: none GPU-filled.
    pub(crate) open: Subs,
    /// The texture's GPU-filled state ended just now: the title wrote its
    /// memory again.
    pub(crate) ended: bool,
}

/// The GPU-filled textures, by title resource.
#[derive(Default, Debug)]
pub(crate) struct Table {
    map: HashMap<usize, Entry>,
}

/// Whether a page of `asked`'s answer was written after asking `since`.
fn written_after(since: u64, asked: &Option<(u64, Vec<u64>)>) -> bool {
    asked.as_ref().is_some_and(|(_, pages)| pages.iter().any(|&w| w > since))
}

impl Table {
    /// A list that copies into subresources `subs` of `resource` is
    /// submitted (in submission order with the lists it runs among).
    /// What the title wrote into the memory before is gone under the copy:
    /// the hash is taken anew if anything was written since the last look.
    /// True if the texture was not GPU-filled.
    pub(crate) fn commit(&mut self, resource: usize, subs: &Subs, memory: &mut impl Memory) -> bool {
        match self.map.get_mut(&resource) {
            Some(e) => {
                if let Some(since) = e.asked {
                    let asked = memory.ask();
                    if written_after(since, &asked) {
                        e.hash = memory.hash();
                    }
                    e.asked = asked.map(|a| a.0);
                }
                e.subs.add(subs);
                // What the copy wrote is what the title asked for last: an
                // upload left out before it no longer stands for the bytes.
                e.left_at = None;
                false
            }
            None => {
                let asked = memory.ask().map(|a| a.0);
                let hash = if asked.is_some() { memory.hash() } else { 0 };
                self.map.insert(resource, Entry { subs: subs.clone(), asked, hash, looked: None, left_at: None });
                true
            }
        }
    }

    /// An upload of `resource` (`count` subresources) about to be recorded
    /// on a list that copied `local` into it already (a copy recorded
    /// before on the same list; not submitted yet): what it may copy. The
    /// memory is looked at once a frame (`frame`): written by the title
    /// since the copy, the state ends.
    pub(crate) fn record(
        &mut self,
        resource: usize,
        count: u32,
        local: Option<&Subs>,
        frame: u64,
        memory: &mut impl Memory,
    ) -> Recorded {
        let mut open = Subs::all(count);
        if let Some(local) = local {
            open = open.without(local);
        }
        let Some(e) = self.map.get_mut(&resource) else {
            return Recorded { open, ended: false };
        };
        if let Some(since) = e.asked
            && e.looked != Some(frame)
        {
            e.looked = Some(frame);
            let asked = memory.ask();
            if written_after(since, &asked) && memory.hash() != e.hash {
                self.map.remove(&resource);
                return Recorded { open, ended: true };
            }
            if let Some((now, _)) = asked {
                e.asked = Some(now);
            }
        }
        Recorded { open: open.without(&e.subs), ended: false }
    }

    /// Of an upload of `subs` recorded for a list's prelude, the
    /// subresources to copy once the lists submitted before it have run:
    /// those not GPU-filled now.
    pub(crate) fn plan(&self, resource: usize, subs: &Subs) -> Subs {
        match self.map.get(&resource) {
            Some(e) => subs.without(&e.subs),
            None => subs.clone(),
        }
    }

    pub(crate) fn contains(&self, resource: usize) -> bool {
        self.map.contains_key(&resource)
    }

    /// An upload of `resource` from title memory was left out at
    /// submission in `frame` ([`Table::plan`] took subresources from it).
    pub(crate) fn left_out(&mut self, resource: usize, frame: u64) {
        if let Some(e) = self.map.get_mut(&resource) {
            e.left_at = Some(frame);
        }
    }

    /// The frame an upload of `resource` was last left out at submission
    /// in, if it is GPU-filled still and no copy into it was submitted
    /// since.
    pub(crate) fn left_at(&self, resource: usize) -> Option<u64> {
        self.map.get(&resource)?.left_at
    }

    /// GPU-filled textures whose memory the write watch cannot watch: their
    /// state ends only when the title releases them.
    pub(crate) fn unwatched(&self) -> u64 {
        self.map.values().filter(|e| e.asked.is_none()).count() as u64
    }

    /// The title released `resource`.
    pub(crate) fn forget(&mut self, resource: usize) {
        self.map.remove(&resource);
    }

    /// GPU-filled textures and subresources.
    pub(crate) fn count(&self) -> (u64, u64) {
        (self.map.len() as u64, self.map.values().map(|e| u64::from(e.subs.len())).sum())
    }
}

/// `VICTORY_UPLOADS_AHEAD`: one host copy's uploads of a submission, run
/// ahead of its first list ([`ahead`]).
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Ahead {
    /// The host copy.
    pub(crate) copy: usize,
    /// The place in the submission of the first list that carried an
    /// upload of it: the lists that ran before the upload until now.
    pub(crate) first: usize,
    /// The last of its uploads (in the order given): whose staging buffer
    /// the copies read.
    pub(crate) last: usize,
    /// The subresources to copy: those of all its uploads, less those
    /// GPU-filled before the submission.
    pub(crate) run: Subs,
    /// Of those asked for, left out as GPU-filled.
    pub(crate) left_out: u32,
}

/// `VICTORY_UPLOADS_AHEAD`: the prelude uploads of a submission's lists,
/// in submission order, as (host copy, title resource, place of the list,
/// subresources), by host copy, in the order first met. Planned against
/// what lists submitted before filled (`table`), not against copies in
/// this submission: they run after the uploads and go over them, as a copy
/// goes over an upload in its own list's prelude.
pub(crate) fn ahead(table: &Table, uploads: &[(usize, usize, usize, &Subs)]) -> Vec<Ahead> {
    let mut out: Vec<(Ahead, usize, Subs)> = Vec::new();
    // Where each copy is in `out` (gf5 494: 1980 uploads in one submission,
    // looked up under the table's lock).
    let mut at: HashMap<usize, usize> = HashMap::with_capacity(uploads.len());
    for (i, &(copy, resource, place, subs)) in uploads.iter().enumerate() {
        match at.get(&copy) {
            Some(&k) => {
                let (a, _, asked) = &mut out[k];
                a.last = i;
                asked.add(subs);
            }
            None => {
                at.insert(copy, out.len());
                let a = Ahead { copy, first: place, last: i, run: Subs::default(), left_out: 0 };
                out.push((a, resource, subs.clone()));
            }
        }
    }
    out.into_iter()
        .map(|(mut a, resource, asked)| {
            a.run = table.plan(resource, &asked);
            a.left_out = asked.len() - a.run.len();
            a
        })
        .collect()
}

static TABLE: Mutex<Option<Table>> = Mutex::new(None);

/// Runs `f` on the table.
pub(crate) fn with<R>(f: impl FnOnce(&mut Table) -> R) -> R {
    let mut table = TABLE.lock().unwrap_or_else(|e| e.into_inner());
    f(table.get_or_insert_with(Table::default))
}

/// Whether `resource` is GPU-filled (an empty table without the switch).
pub(crate) fn contains(resource: usize) -> bool {
    TABLE.lock().unwrap_or_else(|e| e.into_inner()).as_ref().is_some_and(|t| t.contains(resource))
}

/// The title released `resource`.
pub(crate) fn forget(resource: usize) {
    if let Some(t) = TABLE.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
        t.forget(resource);
    }
}

/// Counts for the line every five seconds ([`line`]): subresource copies
/// from title memory left out at submission (recorded before the copy that
/// ran before them), and not recorded (asked for after the copy); GPU-filled
/// states ended by a CPU write; lists submitted with copies into textures
/// the title fills, and of those the copies that made a texture GPU-filled;
/// evictions refused (`crate::resource::let_go_for_room`); uploads asked
/// for (once per list) of textures whose upload was left out at
/// submission before and that are GPU-filled still; with
/// `VICTORY_GPU_FILLED=2`, subresource copies that were not left out.
/// Taken at each line.
pub(crate) static COUNTS: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];
pub(crate) const SUPPRESSED_BEFORE: usize = 0;
pub(crate) const SUPPRESSED_AFTER: usize = 1;
pub(crate) const ENDED: usize = 2;
pub(crate) const COMMITS: usize = 3;
pub(crate) const MADE: usize = 4;
pub(crate) const REFUSED: usize = 5;
pub(crate) const ASKED_LEFT: usize = 6;
pub(crate) const NOT_LEFT_OUT: usize = 7;

/// At the last sweep (`crate::resource::let_go_idle`): GPU-filled host
/// copies that would have been let go as idle and were kept, and their
/// bytes.
pub(crate) static KEPT: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

pub(crate) fn count(i: usize, n: u64) {
    COUNTS[i].fetch_add(n, Relaxed);
}

/// The line every five seconds, with the switch.
pub(crate) fn line() -> Option<String> {
    if !on() {
        return None;
    }
    let [before, after, ended, commits, made, refused, asked_left, not_left_out] =
        [0, 1, 2, 3, 4, 5, 6, 7].map(|i| COUNTS[i].swap(0, Relaxed));
    let (textures, subs, unwatched, left) = with(|t| {
        let (textures, subs) = t.count();
        (textures, subs, t.unwatched(), t.map.values().filter(|e| e.left_at.is_some()).count())
    });
    Some(format!(
        "GPU-filled textures (VICTORY_GPU_FILLED={}): gpu_filled_subresources {subs} of {textures} textures now \
         (unwatched {unwatched} of them: they end only when released; left_out_still {left} of them: an upload from title \
         memory was left out at submission and neither an upload nor a copy ran since); uploads from title memory suppressed (subresources) per 5 s: \
         suppressed_recorded_before {before} (left out at submission), suppressed_recorded_after {after}, \
         asked_after_left_out {asked_left} (asks of textures left out before, once per list); not_left_out_mode2 \
         {not_left_out}; gpu_filled_ended_by_cpu_write {ended}; copies submitted {commits}, {made} of them made a texture \
         GPU-filled; kept_from_eviction {} ({:.1} MB) at the last sweep, evictions_refused {refused}",
        mode(),
        KEPT[0].load(Relaxed),
        KEPT[1].load(Relaxed) as f64 / 1048576.0
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Title memory as the write watch and a hash see it: pages written
    /// (by asking), and the bytes' version.
    #[derive(Default)]
    struct Fake {
        asking: u64,
        /// The asking that last found each page written.
        pages: Vec<u64>,
        /// Written since the last asking.
        dirty: bool,
        bytes: u128,
        watched: bool,
        asks: u32,
        hashes: u32,
    }

    impl Fake {
        fn watched() -> Fake {
            Fake { watched: true, pages: vec![0; 4], ..Fake::default() }
        }

        /// The title writes the memory (new bytes, or the same again).
        fn write(&mut self, new: bool) {
            self.dirty = true;
            if new {
                self.bytes += 1;
            }
        }
    }

    impl Memory for Fake {
        fn ask(&mut self) -> Option<(u64, Vec<u64>)> {
            self.asks += 1;
            if !self.watched {
                return None;
            }
            self.asking += 1;
            if std::mem::take(&mut self.dirty) {
                self.pages[1] = self.asking;
            }
            Some((self.asking, self.pages.clone()))
        }

        fn hash(&mut self) -> u128 {
            self.hashes += 1;
            self.bytes
        }
    }

    /// A host texture's subresource as it is on the card: title memory
    /// (with its version) or what copy `n` wrote.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Texel {
        Title(u128),
        Gpu(u32),
    }

    /// A recorded host list: uploads for its prelude (texture,
    /// subresources) and its copies into textures the title fills (texture,
    /// subresources, copy number), in recorded order.
    #[derive(Default)]
    struct List {
        uploads: Vec<(usize, Subs)>,
        copies: Vec<(usize, Subs, u32)>,
    }

    impl List {
        fn local(&self, resource: usize) -> Option<Subs> {
            let mut s: Option<Subs> = None;
            for (r, subs, _) in &self.copies {
                if *r == resource {
                    s.get_or_insert_with(Subs::default).add(subs);
                }
            }
            s
        }

        /// `crate::texture::upload` with the switch.
        fn upload(&mut self, t: &mut Table, resource: usize, count: u32, frame: u64, m: &mut Fake) -> Recorded {
            let local = self.local(resource);
            let r = t.record(resource, count, local.as_ref(), frame, m);
            if !r.open.is_empty() {
                self.uploads.push((resource, r.open.clone()));
            }
            r
        }

        fn copy(&mut self, resource: usize, subs: Subs, n: u32) {
            self.copies.push((resource, subs, n));
        }
    }

    /// `HostList::submit`'s order: for each list, its prelude's uploads
    /// (planned against what lists before it copied), the list itself,
    /// then its copies committed. Returns the subresource copies left out.
    fn submit(t: &mut Table, card: &mut HashMap<(usize, u32), Texel>, lists: &[&List], m: &mut Fake) -> u32 {
        let mut left_out = 0;
        for list in lists {
            for (r, subs) in &list.uploads {
                let run = t.plan(*r, subs);
                left_out += subs.len() - run.len();
                for sub in run.iter() {
                    card.insert((*r, sub), Texel::Title(m.bytes));
                }
            }
            for (r, subs, n) in &list.copies {
                for sub in subs.iter() {
                    card.insert((*r, sub), Texel::Gpu(*n));
                }
            }
            for (r, subs, _) in &list.copies {
                t.commit(*r, subs, m);
            }
        }
        left_out
    }

    const FACE: usize = 0x1000;

    #[test]
    fn subresource_sets() {
        let mut a = Subs::all(70);
        assert_eq!(a.len(), 70);
        assert!(a.contains(69) && !a.contains(70));
        let b = Subs::one(65);
        a = a.without(&b);
        assert!(!a.contains(65) && a.contains(64));
        assert_eq!(a.len(), 69);
        let mut c = Subs::one(3);
        c.add(&Subs::one(100));
        assert_eq!(c.iter().collect::<Vec<_>>(), vec![3, 100]);
        assert!(Subs::default().is_empty() && !c.is_empty());
        assert!(Subs::one(2).without(&Subs::all(200)).is_empty());
    }

    /// ts3 frame 1025: the texture pass records an upload on another list
    /// before the bake's copy; that list is submitted after the bake's.
    #[test]
    fn an_upload_recorded_before_the_copy_on_a_list_that_runs_after_it_is_left_out() {
        let (mut t, mut card, mut m) = (Table::default(), HashMap::new(), Fake::watched());
        let mut other = List::default();
        let mut bake = List::default();
        let r = other.upload(&mut t, FACE, 11, 1, &mut m);
        assert_eq!(r.open, Subs::all(11));
        bake.copy(FACE, Subs::all(11), 1);
        let left_out = submit(&mut t, &mut card, &[&bake, &other], &mut m);
        assert_eq!(left_out, 11);
        for sub in 0..11 {
            assert_eq!(card[&(FACE, sub)], Texel::Gpu(1));
        }
        // Submitted the other way round, the upload runs first and the copy
        // goes over it: nothing left out.
        let (mut t, mut card) = (Table::default(), HashMap::new());
        let mut other = List::default();
        let mut bake = List::default();
        other.upload(&mut t, FACE, 11, 1, &mut m);
        bake.copy(FACE, Subs::all(11), 1);
        assert_eq!(submit(&mut t, &mut card, &[&other, &bake], &mut m), 0);
        assert_eq!(card[&(FACE, 0)], Texel::Gpu(1));
    }

    /// gf5 512 to 518: a bake left out at 512 and baked again at 514. What
    /// the texture holds then is the new bake: asks of it no longer report
    /// the left-out of 512.
    #[test]
    fn a_copy_submitted_after_a_left_out_ends_the_mark() {
        let (mut t, mut card, mut m) = (Table::default(), HashMap::new(), Fake::watched());
        let mut bake = List::default();
        let mut other = List::default();
        other.upload(&mut t, FACE, 11, 512, &mut m);
        bake.copy(FACE, Subs::all(11), 1);
        assert_eq!(submit(&mut t, &mut card, &[&bake, &other], &mut m), 11);
        t.left_out(FACE, 512);
        assert_eq!(t.left_at(FACE), Some(512));
        let mut again = List::default();
        again.copy(FACE, Subs::all(11), 2);
        submit(&mut t, &mut card, &[&again], &mut m);
        assert_eq!(t.left_at(FACE), None);
        assert!(t.contains(FACE));
        assert_eq!(card[&(FACE, 0)], Texel::Gpu(2));
        // Left out again after that bake: marked again.
        t.left_out(FACE, 518);
        assert_eq!(t.left_at(FACE), Some(518));
    }

    #[test]
    fn on_the_same_list_an_upload_before_the_copy_runs_before_it_and_one_after_is_not_recorded() {
        let (mut t, mut card, mut m) = (Table::default(), HashMap::new(), Fake::watched());
        let mut bake = List::default();
        // op 3347: before the copy, on the bake's own list.
        assert_eq!(bake.upload(&mut t, FACE, 11, 1, &mut m).open, Subs::all(11));
        bake.copy(FACE, Subs::all(11), 7);
        // A later draw of the list samples it: nothing to upload.
        assert!(bake.upload(&mut t, FACE, 11, 1, &mut m).open.is_empty());
        assert_eq!(submit(&mut t, &mut card, &[&bake], &mut m), 0);
        assert_eq!(card[&(FACE, 3)], Texel::Gpu(7));
        // Next frame's lists ask for it: not recorded.
        let mut next = List::default();
        assert!(next.upload(&mut t, FACE, 11, 2, &mut m).open.is_empty());
        assert!(next.uploads.is_empty());
        // The same list run twice in one submission: its second prelude
        // finds the first run's copy.
        let mut again = List::default();
        let (mut t, mut card) = (Table::default(), HashMap::new());
        again.upload(&mut t, FACE, 11, 1, &mut m);
        again.copy(FACE, Subs::all(11), 9);
        assert_eq!(submit(&mut t, &mut card, &[&again, &again], &mut m), 11);
        assert_eq!(card[&(FACE, 0)], Texel::Gpu(9));
    }

    #[test]
    fn a_cpu_write_after_the_copy_ends_the_state_and_one_before_it_does_not() {
        let (mut t, mut card, mut m) = (Table::default(), HashMap::new(), Fake::watched());
        // The title wrote the memory before the copy was submitted: the
        // copy goes over it.
        m.write(true);
        let mut bake = List::default();
        bake.copy(FACE, Subs::all(4), 1);
        submit(&mut t, &mut card, &[&bake], &mut m);
        let mut l = List::default();
        assert!(l.upload(&mut t, FACE, 4, 1, &mut m).open.is_empty());
        // Others' data in the same pages, or the same bytes again: still
        // GPU-filled (looked at again in the next frame).
        m.write(false);
        let r = l.upload(&mut t, FACE, 4, 2, &mut m);
        assert_eq!(r, Recorded { open: Subs::default(), ended: false });
        // The title writes new bytes: from the next look on, title memory.
        m.write(true);
        let hashes = m.hashes;
        // Not in the same frame: one look a frame.
        assert!(l.upload(&mut t, FACE, 4, 2, &mut m).open.is_empty());
        assert_eq!(m.hashes, hashes);
        let r = l.upload(&mut t, FACE, 4, 3, &mut m);
        assert_eq!(r, Recorded { open: Subs::all(4), ended: true });
        assert!(!t.contains(FACE));
        submit(&mut t, &mut card, &[&l], &mut m);
        assert_eq!(card[&(FACE, 0)], Texel::Title(m.bytes));
    }

    #[test]
    fn a_second_copy_over_a_cpu_write_takes_the_hash_anew() {
        let (mut t, mut card, mut m) = (Table::default(), HashMap::new(), Fake::watched());
        let mut a = List::default();
        a.copy(FACE, Subs::all(2), 1);
        submit(&mut t, &mut card, &[&a], &mut m);
        // Written, then copied over again before any look.
        m.write(true);
        let mut b = List::default();
        b.copy(FACE, Subs::all(2), 2);
        submit(&mut t, &mut card, &[&b], &mut m);
        let mut l = List::default();
        assert!(l.upload(&mut t, FACE, 2, 5, &mut m).open.is_empty());
        assert!(t.contains(FACE));
    }

    #[test]
    fn a_region_copy_marks_its_subresource_only() {
        let (mut t, mut card, mut m) = (Table::default(), HashMap::new(), Fake::watched());
        let mut other = List::default();
        other.upload(&mut t, FACE, 11, 1, &mut m);
        let mut bake = List::default();
        // A copy of a region of mip 0.
        bake.copy(FACE, Subs::one(0), 1);
        assert_eq!(submit(&mut t, &mut card, &[&bake, &other], &mut m), 1);
        assert_eq!(card[&(FACE, 0)], Texel::Gpu(1));
        assert_eq!(card[&(FACE, 1)], Texel::Title(m.bytes));
        // Asked for later: the other mips only.
        let mut next = List::default();
        assert_eq!(next.upload(&mut t, FACE, 11, 2, &mut m).open, Subs::all(11).without(&Subs::one(0)));
        assert_eq!(t.count(), (1, 1));
    }

    #[test]
    fn a_copy_from_one_gpu_filled_texture_into_another_keeps_both() {
        const OTHER: usize = 0x2000;
        let (mut t, mut card, mut m) = (Table::default(), HashMap::new(), Fake::watched());
        let mut bake = List::default();
        bake.copy(FACE, Subs::all(3), 1);
        // The copy's source is uploaded first (if it were not GPU-filled),
        // its destination marked.
        bake.upload(&mut t, FACE, 3, 1, &mut m);
        bake.copy(OTHER, Subs::all(3), 2);
        let mut later = List::default();
        later.upload(&mut t, OTHER, 3, 1, &mut m);
        assert_eq!(submit(&mut t, &mut card, &[&bake, &later], &mut m), 3);
        assert_eq!(card[&(OTHER, 2)], Texel::Gpu(2));
        assert!(t.contains(FACE) && t.contains(OTHER));
    }

    /// `crate::resource::let_go_idle` and `let_go_for_room` let a host
    /// copy go only if `crate::texture::host_wrote` is false: with the
    /// switch, while the texture is not in the table. A copy let go is made
    /// again from title memory.
    #[test]
    fn a_gpu_filled_copy_is_kept_from_eviction_until_the_title_writes_it() {
        let (mut t, mut card, mut m) = (Table::default(), HashMap::new(), Fake::watched());
        let evict = |t: &Table, card: &mut HashMap<(usize, u32), Texel>, bytes: u128| {
            if t.contains(FACE) {
                return false;
            }
            card.insert((FACE, 0), Texel::Title(bytes));
            true
        };
        let mut bake = List::default();
        bake.copy(FACE, Subs::all(1), 1);
        // Recorded, not submitted: the list holds the host copy (no idle
        // copy to let go), and the table does not have it yet.
        assert!(!t.contains(FACE));
        submit(&mut t, &mut card, &[&bake], &mut m);
        assert!(!evict(&t, &mut card, m.bytes));
        assert_eq!(card[&(FACE, 0)], Texel::Gpu(1));
        m.write(true);
        let mut l = List::default();
        assert!(l.upload(&mut t, FACE, 1, 1, &mut m).ended);
        assert!(evict(&t, &mut card, m.bytes));
        assert_eq!(card[&(FACE, 0)], Texel::Title(m.bytes));
    }

    /// `HostList::submit` with `VICTORY_UPLOADS_AHEAD`: every prelude upload
    /// of the submission ([`ahead`]) before its first list, then each list's
    /// reads (`reads`: what it samples, before its own copies), copies and
    /// commits. Without `run_ahead`, as [`submit`], with the reads. Returns
    /// the subresource copies left out and what each read found
    /// (subresource 0).
    fn submit_reads(
        t: &mut Table,
        card: &mut HashMap<(usize, u32), Texel>,
        lists: &[(&List, &[usize])],
        m: &mut Fake,
        run_ahead: bool,
    ) -> (u32, Vec<Option<Texel>>) {
        let mut left_out = 0;
        let mut seen = Vec::new();
        if run_ahead {
            let mut uploads = Vec::new();
            for (place, (list, _)) in lists.iter().enumerate() {
                if lists[..place].iter().any(|(l, _)| std::ptr::eq(*l, *list)) {
                    continue;
                }
                for (r, subs) in &list.uploads {
                    uploads.push((*r, *r, place, subs));
                }
            }
            for a in ahead(t, &uploads) {
                left_out += a.left_out;
                for sub in a.run.iter() {
                    card.insert((a.copy, sub), Texel::Title(m.bytes));
                }
            }
        }
        for (list, reads) in lists {
            if !run_ahead {
                for (r, subs) in &list.uploads {
                    let run = t.plan(*r, subs);
                    left_out += subs.len() - run.len();
                    for sub in run.iter() {
                        card.insert((*r, sub), Texel::Title(m.bytes));
                    }
                }
            }
            for r in reads.iter() {
                seen.push(card.get(&(*r, 0)).copied());
            }
            for (r, subs, n) in &list.copies {
                for sub in subs.iter() {
                    card.insert((*r, sub), Texel::Gpu(*n));
                }
            }
            for (r, subs, _) in &list.copies {
                t.commit(*r, subs, m);
            }
        }
        (left_out, seen)
    }

    /// gf5 494 op 2129: the list that carries the pass's fresh uploads is
    /// the 5th of 7; a list recorded before it that samples one of them
    /// read a copy nothing was uploaded into.
    #[test]
    fn uploads_ahead_run_before_every_list_of_the_submission() {
        let (mut t, mut m) = (Table::default(), Fake::watched());
        let ped = List::default();
        let mut pass = List::default();
        pass.upload(&mut t, FACE, 8, 1, &mut m);
        let (mut card, mut card_ahead) = (HashMap::new(), HashMap::new());
        let lists: [(&List, &[usize]); 2] = [(&ped, &[FACE]), (&pass, &[])];
        let (_, seen) = submit_reads(&mut t, &mut card, &lists, &mut m, false);
        assert_eq!(seen, vec![None]);
        let (left_out, seen) = submit_reads(&mut Table::default(), &mut card_ahead, &lists, &mut m, true);
        assert_eq!((left_out, seen), (0, vec![Some(Texel::Title(m.bytes))]));
        assert_eq!(card, card_ahead);
    }

    /// The bake of ts3 frame 1025 in one submission: the bake's list
    /// copies, the other list (after it) had recorded an upload before the
    /// copy. Run ahead the upload goes under the copy; the copy's result
    /// stays, and the texture is GPU-filled for what follows.
    #[test]
    fn an_upload_ahead_goes_under_a_copy_of_the_same_submission() {
        let (mut t, mut m) = (Table::default(), Fake::watched());
        let mut other = List::default();
        other.upload(&mut t, FACE, 11, 1, &mut m);
        let mut bake = List::default();
        bake.copy(FACE, Subs::all(11), 3);
        let mut card = HashMap::new();
        let lists: [(&List, &[usize]); 3] = [(&bake, &[]), (&other, &[FACE]), (&other, &[FACE])];
        let (left_out, seen) = submit_reads(&mut t, &mut card, &lists, &mut m, true);
        assert_eq!(left_out, 0);
        assert_eq!(seen, vec![Some(Texel::Gpu(3)); 2]);
        for sub in 0..11 {
            assert_eq!(card[&(FACE, sub)], Texel::Gpu(3));
        }
        let mut next = List::default();
        assert!(next.upload(&mut t, FACE, 11, 2, &mut m).open.is_empty());
        // GPU-filled by a submission before: left out ahead as well.
        let mut late = List::default();
        late.uploads.push((FACE, Subs::all(11)));
        let lists: [(&List, &[usize]); 1] = [(&late, &[FACE])];
        let (left_out, seen) = submit_reads(&mut t, &mut card, &lists, &mut m, true);
        assert_eq!((left_out, seen), (11, vec![Some(Texel::Gpu(3))]));
    }

    #[test]
    fn uploads_of_one_copy_on_two_lists_run_ahead_once() {
        const OTHER: usize = 0x2000;
        let t = Table::default();
        let (a, b, c) = (Subs::one(0), Subs::one(2), Subs::all(3));
        let uploads = [(FACE, FACE, 2, &a), (OTHER, OTHER, 3, &c), (FACE, FACE, 5, &b)];
        let got = ahead(&t, &uploads);
        let mut ab = a.clone();
        ab.add(&b);
        assert_eq!(
            got,
            vec![
                Ahead { copy: FACE, first: 2, last: 2, run: ab, left_out: 0 },
                Ahead { copy: OTHER, first: 3, last: 1, run: c.clone(), left_out: 0 },
            ]
        );
    }

    /// `crate::texture::plan_uploads` marks a texture whose upload it left
    /// out; the mark lasts while the texture is GPU-filled (no upload from
    /// title memory runs into it meanwhile) and goes with the state.
    #[test]
    fn a_left_out_upload_is_marked_until_the_state_ends() {
        let (mut t, mut card, mut m) = (Table::default(), HashMap::new(), Fake::watched());
        let mut other = List::default();
        other.upload(&mut t, FACE, 11, 1, &mut m);
        let mut bake = List::default();
        bake.copy(FACE, Subs::all(11), 1);
        assert_eq!(submit(&mut t, &mut card, &[&bake, &other], &mut m), 11);
        assert_eq!(t.left_at(FACE), None);
        t.left_out(FACE, 5);
        assert_eq!((t.left_at(FACE), t.unwatched()), (Some(5), 0));
        // Not GPU-filled: nothing to mark.
        t.left_out(0x2000, 5);
        assert_eq!(t.left_at(0x2000), None);
        // The title writes new bytes: the state ends, the mark with it.
        m.write(true);
        let mut l = List::default();
        assert!(l.upload(&mut t, FACE, 11, 6, &mut m).ended);
        assert_eq!(t.left_at(FACE), None);
        // GPU-filled in memory the write watch cannot watch: counted.
        let mut unwatched = Fake::default();
        let mut again = List::default();
        again.copy(FACE, Subs::all(1), 2);
        submit(&mut t, &mut card, &[&again], &mut unwatched);
        assert_eq!(t.unwatched(), 1);
    }

    #[test]
    fn unwatched_memory_stays_gpu_filled_until_released() {
        let (mut t, mut card) = (Table::default(), HashMap::new());
        let mut m = Fake::default();
        let mut bake = List::default();
        bake.copy(FACE, Subs::all(1), 1);
        submit(&mut t, &mut card, &[&bake], &mut m);
        m.write(true);
        let mut l = List::default();
        assert!(l.upload(&mut t, FACE, 1, 9, &mut m).open.is_empty());
        assert_eq!(m.hashes, 0);
        t.forget(FACE);
        assert_eq!(l.upload(&mut t, FACE, 1, 10, &mut m).open, Subs::all(1));
    }
}
