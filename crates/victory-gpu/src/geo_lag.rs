//! Geometry lag (diagnostics builds, with `VICTORY_GEO_CHECK=1`; off unless
//! set): bytes or views a shader that picks buffers from the view heap by
//! an index it computes reads older than title memory (or the title's
//! descriptor) holds when its list is submitted. Counted per frame on the
//! 5 s lines ([`line`]); near the frames `VICTORY_CAPTURE_FRAMES` lists
//! ([`in_window`]) also per frame on a `geometry lag frame:` line, and each
//! late block named by its title address in a `geometry lag:` line, so a
//! find can be matched by address against that frame's ops listing.
//!
//! The diner's brown plane (2026-11-28) is drawn for 2-7 frames while the
//! waitress walks up, in every cut run that captures every second frame;
//! the investigations left these ways standing for streamed or rewritten
//! geometry to be read old:
//!
//! - picked buffer written after the heap pass ([`pass_copied`],
//!   [`submitted`]): the bytes of buffers picked by index are brought up to
//!   date once per frame and heap, by the first list recorded with such a
//!   shader (`draw.rs` `heap_buffers`, its own "seen a frame late"
//!   shortcut). At that list's step in its submission the guard bits of
//!   every block of the pass's spans are taken; after the steps of each
//!   later submission (and of the pass's own: every list of a submission
//!   reads the host copies as its preparing left them), the blocks guarded
//!   then and written since (open now, or found written by a later asking
//!   of another copy: [`found_written`]) and not copied again into the
//!   pass's copy since ([`copied`]) are what that submission's lists that
//!   pick from the heap read old. A list recorded in a later frame than
//!   the newest pass reads the previous frame's ("recorded after the
//!   pass"). Late blocks are told apart by what wrote them: a file read of
//!   ours ([`file_write`], [`file_reads_begin`]: DirectStorage, ReadFile,
//!   fread; DirectStorage's writes into physical pages, [`files_wrote`]), a
//!   title buffer copy we ran on the CPU ([`wrote`]), a copy-back of
//!   shaders' writes from another host copy ([`back_write`]; one into the
//!   pass's own copy is not late), or the title.
//! - picked slot without a view ([`HeapNotes`]): the title writing a buffer
//!   view into a shader-visible slot makes the host slot null until the
//!   next heap pass or a draw reading it through a table makes it
//!   (`descriptor/host.rs` `mirror`, "Buffer views are made only for
//!   draws"); on the console the new view is good at once. Counted at each
//!   submission of lists picking from the heap, and at the write when such
//!   a submission has not finished on the card (its lists read the null).
//! - file read faulted ([`file_fault`]): a ReadFile into title memory the
//!   kernel could not write (a block guarded again between our opening and
//!   the read) returns short, the tail left as it was.
//!
//! Nothing here waits, queries the card, copies or settles: the guard bits
//! are plain atomic reads (one 64-bit word for 64 blocks), the look is done
//! once per submission and heap, and the hooks on the askings and copies
//! are one shared lock and two binary searches. The own time is printed on
//! the line (the hooks one call in 64 timed).
//!
//! shortcut: lower bounds. A block written between the submission's asking
//! and the pass list's step is not followed (counted "open at the pass"),
//! nor are blocks of copies that are not write-watched; a copy of a block
//! into the pass's copy clears the block for every span over it, and a
//! copy-back into a copy with a span over a block counts as one into the
//! pass's copy (spans of two copies sharing a block are rare); writes after
//! a submission's preparing and before the card runs it are not seen; a
//! block late is named by its first cause (a copy-back's block the title
//! writes too stays a copy-back's); a title buffer copy run after the pass
//! list in its submission is late for the lists of the submission ahead of
//! the copy too, which on the console run before it. Linux only (the guard
//! bits); constant buffer views and placed textures are left out of the
//! slot count (the title writes some 14,000 constant views a frame for
//! tables; geometry is not read through them).
#![cfg_attr(not(feature = "diagnostics"), allow(dead_code))]

use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock};

use crate::pick_fresh::{BLOCK, Plan, WORD_BLOCKS, words_of};

/// `VICTORY_GEO_CHECK` as asked: on only for `1`. Pure, for testing.
fn parse_on(asked: Option<&str>) -> bool {
    asked.map(str::trim) == Some("1")
}

/// Whether the check is on (`VICTORY_GEO_CHECK=1`).
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = parse_on(std::env::var("VICTORY_GEO_CHECK").ok().as_deref());
        if on {
            tracing::info!(
                "geometry lag: picked buffers written after the heap pass, picked slots without a view and \
                 file reads that faulted are counted (VICTORY_GEO_CHECK)"
            );
        }
        on
    })
}

/// The frame the capture lists ops for now (`crate::capture::op`'s).
fn listing_now() -> u64 {
    crate::queue::presented() + 1
}

/// Whether listing frame `n` is a frame `listed` names or next to one: with
/// every second frame captured, every frame between is too. Pure.
fn near_listed(n: u64, listed: impl Fn(u64) -> bool) -> bool {
    listed(n) || listed(n + 1) || (n > 0 && listed(n - 1))
}

/// Whether listing frame `n` is in the window where every find is named and
/// a per-frame line is said: next to a frame `VICTORY_CAPTURE_FRAMES` lists.
fn in_window(n: u64) -> bool {
    near_listed(n, crate::capture::listed)
}

fn parse_refresh_range(value: &str) -> Option<(usize, usize)> {
    let (start, len) = value.split_once('+')?;
    let number = |v: &str| {
        let v = v.trim();
        match v.strip_prefix("0x") {
            Some(hex) => usize::from_str_radix(hex, 16).ok(),
            None => v.parse().ok(),
        }
    };
    let (start, len) = (number(start)?, number(len)?);
    (len != 0).then_some((start, start.checked_add(len)?))
}

/// `VICTORY_GEO_CHECK_RANGE=<address>+<bytes>`: trace refreshes overlapping
/// this range on and around the captured frames.
fn refresh_trace(from: usize, to: usize) -> Option<(usize, usize, u64)> {
    static RANGE: OnceLock<Option<(usize, usize)>> = OnceLock::new();
    let (start, end) = (*RANGE.get_or_init(|| {
        let value = std::env::var("VICTORY_GEO_CHECK_RANGE").ok()?;
        let range = parse_refresh_range(&value);
        if range.is_none() {
            tracing::warn!(value, "VICTORY_GEO_CHECK_RANGE expects address+bytes");
        }
        range
    }))?;
    let (from, to) = (from.max(start), to.min(end));
    let listing = listing_now();
    (from < to && on() && (in_window(listing) || near_listed(listing, crate::capture::ops_requested)))
        .then_some((from, to, listing))
}

pub(crate) fn trace_watch(from: usize, to: usize, asking: u64, cached: bool) {
    let Some((from, to, listing)) = refresh_trace(from, to) else { return };
    #[cfg(not(windows))]
    let open: Vec<_> = (from / crate::watch::PAGE..to.div_ceil(crate::watch::PAGE))
        .map(|page| page * crate::watch::PAGE)
        .filter(|&at| !victory_loader::linux::watch::is_guarded(at) && !victory_loader::linux::watch::is_absent(at))
        .map(|at| format!("{at:#x}"))
        .collect();
    #[cfg(windows)]
    let open: Vec<String> = Vec::new();
    tracing::info!(listing, submission = crate::host::started(), from = format_args!("{from:#x}"),
        to = format_args!("{to:#x}"), asking, cached, ?open, "geometry refresh: watch answer");
}

pub(crate) fn trace_copy(event: &'static str, copy: u64, from: usize, to: usize, carded: bool) {
    if let Some((from, to, listing)) = refresh_trace(from, to) {
        tracing::info!(listing, submission = crate::host::started(), copy, from = format_args!("{from:#x}"),
            to = format_args!("{to:#x}"), carded, event, "geometry refresh: copy range");
    }
}

/// Fingerprint the same diagnostic window wherever it passes through a
/// CPU-side refresh or copy-back. Full bytes are in the card snapshots.
pub(crate) fn trace_copy_bytes(event: &'static str, copy: u64, address: usize, bytes: &[u8]) {
    let Some((from, to, listing)) = refresh_trace(address, address + bytes.len()) else { return };
    let bytes = &bytes[from - address..to - address];
    let (hash, zeros) = fingerprint(bytes);
    tracing::info!(listing, submission = crate::host::started(), copy,
        from = format_args!("{from:#x}"), to = format_args!("{to:#x}"), event,
        hash = format_args!("{hash:016x}"), zeros, "geometry refresh: bytes");
}

/// Fingerprint the slice of a CPU upload that overlaps the traced range.
pub(crate) fn trace_card_upload(
    copy: u64,
    sent_as: u64,
    address: usize,
    len: usize,
    read: impl FnOnce(usize, &mut [u8]),
) {
    let Some((from, to, listing)) = refresh_trace(address, address + len) else { return };
    let mut bytes = vec![0; to - from];
    read(from - address, &mut bytes);
    let (hash, zeros) = fingerprint(&bytes);
    tracing::info!(listing, submission = crate::host::started(), copy, sent_as,
        from = format_args!("{from:#x}"), to = format_args!("{to:#x}"),
        hash = format_args!("{hash:016x}"), zeros, "geometry refresh: upload");
}

fn fingerprint(bytes: &[u8]) -> (u64, usize) {
    bytes.iter().fold((0xcbf29ce484222325u64, 0usize), |(hash, zeros), &byte| {
        ((hash ^ u64::from(byte)).wrapping_mul(0x100000001b3), zeros + usize::from(byte == 0))
    })
}

/// Attribute title bytes that still differ from the GPU after a relay
/// merge. A processed byte can differ only if its reference matched the
/// GPU; other differences are in ranges reserved for a CPU-side send.
pub(crate) fn trace_relay_remainder(
    copy: u64,
    address: usize,
    gpu: &[u8],
    title: &[u8],
    processed: impl Iterator<Item = (usize, usize)>,
) {
    let Some((from, to, listing)) = refresh_trace(address, address + gpu.len()) else { return };
    let zeros = |from: usize, to: usize| {
        let span = from - address..to - address;
        gpu[span.clone()].iter().zip(&title[span]).filter(|(g, t)| **g != 0 && **t == 0).count()
    };
    let total = zeros(from, to);
    if total == 0 {
        return;
    }
    let unchanged = processed.map(|(a, b)| (a.max(from), b.min(to)))
        .filter(|&(a, b)| a < b).map(|(a, b)| zeros(a, b)).sum::<usize>();
    tracing::info!(listing, submission = crate::host::started(), copy,
        from = format_args!("{from:#x}"), to = format_args!("{to:#x}"),
        unchanged, skipped = total - unchanged, "geometry refresh: relay merge kept zeros");
}

pub(crate) fn trace_exact_merge(copy: u64, from: usize, to: usize, recovered: usize, ranges: usize) {
    if ranges != 0 && let Some((from, to, listing)) = refresh_trace(from, to) {
        tracing::info!(listing, submission = crate::host::started(), copy,
            from = format_args!("{from:#x}"), to = format_args!("{to:#x}"), ranges, recovered,
            "geometry refresh: exact GPU write merge");
    }
}

#[derive(Clone, Copy)]
enum N {
    Passes,
    Followed,
    OpenAtPass,
    Words,
    Lists,
    ListsAfterPass,
    Looks,
    LooksLate,
    ListsLate,
    LateBlocks,
    LateFound,
    LateFiles,
    LateCopies,
    LateBacks,
    OwnBacks,
    Filling,
    NewTitle,
    NewFound,
    NewFiles,
    NewCopies,
    NewBacks,
    Unsaid,
    SlotsNulled,
    SlotsReplaced,
    SlotsInAir,
    LooksNull,
    ListsNull,
    NullSlots,
    FileFaults,
    FileFaultBytes,
    CostPassNs,
    CostLookNs,
    CostHookNs,
    Count,
}

/// For the 5 s line, and for the window's per-frame line.
static COUNTS: [AtomicU64; N::Count as usize] = [const { AtomicU64::new(0) }; N::Count as usize];
static FRAME_COUNTS: [AtomicU64; N::Count as usize] = [const { AtomicU64::new(0) }; N::Count as usize];

fn add(n: N, v: u64) {
    if v != 0 {
        COUNTS[n as usize].fetch_add(v, Ordering::Relaxed);
        FRAME_COUNTS[n as usize].fetch_add(v, Ordering::Relaxed);
    }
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

/// A span's part in [`spans_key`]: order does not matter. Pure.
fn span_hash(id: u64, from: u64, to: u64) -> u64 {
    let mut x = id ^ from.rotate_left(17) ^ to.rotate_left(41);
    // splitmix64's finish.
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

/// The spans' count and summed [`span_hash`]: a plan whose spans give the
/// same key is the same plan (a frame's pass most often finds the spans
/// of the last). Pure.
fn spans_key(spans: impl IntoIterator<Item = (u64, u64, u64)>) -> (u64, u64) {
    spans.into_iter().fold((0, 0), |(n, h), (id, f, t)| (n + 1, h.wrapping_add(span_hash(id, f, t))))
}

/// The plan for heap `heap`'s pass over `spans` (copy id, from, to): the
/// last one made for the heap if its spans are the same.
pub(crate) fn plan<I>(heap: usize, spans: impl Fn() -> I) -> Arc<Plan>
where
    I: Iterator<Item = (u64, u64, u64)>,
{
    static LAST: Mutex<Vec<(usize, (u64, u64), Arc<Plan>)>> = Mutex::new(Vec::new());
    let started = std::time::Instant::now();
    let key = spans_key(spans());
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(p) = last.iter().find(|l| l.0 == heap && l.1 == key) {
        add(N::CostPassNs, started.elapsed().as_nanos() as u64);
        return p.2.clone();
    }
    let p = Arc::new(Plan::new(spans()));
    last.retain(|l| l.0 != heap);
    last.truncate(7);
    last.push((heap, key, p.clone()));
    add(N::CostPassNs, started.elapsed().as_nanos() as u64);
    p
}

/// What wrote a late block, by its first cause, as named: a title write
/// seen by its guard, one found by another copy's asking, a file read of
/// ours, a title buffer copy we ran on the CPU, a copy-back of shaders'
/// writes from another copy.
const KIND_TITLE: usize = 0;
const KIND_FOUND: usize = 1;
const KIND_FILE: usize = 2;
const KIND_COPY: usize = 3;
const KIND_BACK: usize = 4;
const KIND_LETTERS: [char; 5] = ['w', 'a', 'f', 'c', 'b'];

/// A look at a heap's pass blocks after a later submission's steps.
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
struct Look {
    /// Blocks written since the pass's copy (and not copied again).
    late: u64,
    /// Of them, found written by an asking of another copy (re-guarded).
    found: u64,
    /// Of them, opened for a file read of ours.
    files: u64,
    /// Of them, written by a title buffer copy we ran on the CPU.
    copies: u64,
    /// Of them, opened by a copy-back of shaders' writes from another copy.
    backs: u64,
    /// Blocks open from a copy-back into the pass's own copy (not late).
    own: u64,
    /// Blocks of the pass a file read of ours is filling now.
    filling: u64,
    /// Late blocks not late at an earlier look of this pass, by kind.
    new: [u64; 5],
    /// Of those, the ones past the naming cap ([`NAMED_A_LOOK`]: not named).
    unnamed: u64,
}

/// One heap's pass as its list was submitted: which of its blocks were
/// guarded then, and what happened to them since.
struct Snap {
    heap: usize,
    /// The frame the pass was recorded in, and its listing frame.
    frame: u64,
    listed: u64,
    /// The submission that copied it.
    submission: u64,
    plan: Arc<Plan>,
    /// Per word of the plan, its blocks' bits every look reads, and those
    /// read for words with late blocks only.
    bits: Vec<Bits>,
    marks: Vec<Marks>,
}

/// The bits of one guard word's blocks in a [`Snap`] that every look reads.
struct Bits {
    /// Blocks guarded at the pass's submission (or copied into the pass's
    /// copy since, guarded at the copy).
    guarded: AtomicU64,
    /// Guarded blocks an asking of another copy found written (guarded
    /// again, so the bits no longer show it) and not copied since.
    late: AtomicU64,
}

/// The rest of one guard word's bits in a [`Snap`].
#[derive(Default)]
struct Marks {
    /// Blocks opened for a file read of ours since.
    files: AtomicU64,
    /// Blocks a title buffer copy we ran wrote since.
    copies: AtomicU64,
    /// Guarded blocks a copy-back of another copy opened.
    backs: AtomicU64,
    /// Guarded blocks a copy-back into the pass's copy opened (that copy
    /// holds what was written: not late while open).
    own: AtomicU64,
    /// Late blocks named (or past the cap) at a look.
    said: AtomicU64,
}

impl Snap {
    /// The pass of `plan` for heap `heap` as its list is submitted, the
    /// guards read by `read`: (snap, blocks followed, blocks open).
    fn take(heap: usize, (frame, listed, submission): (u64, u64, u64), plan: Arc<Plan>, read: impl Fn(u64) -> u64) -> (Snap, u64, u64) {
        let (mut followed, mut open) = (0, 0);
        let bits: Vec<Bits> = plan
            .words
            .iter()
            .zip(&plan.masks)
            .map(|(&w, &m)| {
                let g = read(w) & m;
                followed += u64::from(g.count_ones());
                open += u64::from((m & !g).count_ones());
                Bits { guarded: AtomicU64::new(g), late: AtomicU64::new(0) }
            })
            .collect();
        let marks = (0..bits.len()).map(|_| Marks::default()).collect();
        let snap = Snap { heap, frame, listed, submission, plan, bits, marks };
        (snap, followed, open)
    }

    /// The blocks written since, the guards read by `read`; the late blocks
    /// not late at an earlier look are noted said and returned (block,
    /// kind), at most `cap` of them.
    fn look(&self, read: impl Fn(u64) -> u64, cap: usize) -> (Look, Vec<(u64, usize)>) {
        let mut l = Look::default();
        let mut new = Vec::new();
        for (i, &w) in self.plan.words.iter().enumerate() {
            let bits = &self.bits[i];
            let g = bits.guarded.load(Ordering::Relaxed);
            let found = bits.late.load(Ordering::Relaxed);
            if g == 0 && found == 0 {
                continue;
            }
            let opened = g & !read(w);
            if opened == 0 && found == 0 {
                continue;
            }
            let marks = &self.marks[i];
            let own = marks.own.load(Ordering::Relaxed);
            l.own += u64::from((opened & own).count_ones());
            let late = (opened | found) & !own;
            if late == 0 {
                continue;
            }
            let found_only = late & found & !opened;
            let files = late & marks.files.load(Ordering::Relaxed);
            let copies = late & marks.copies.load(Ordering::Relaxed);
            let backs = late & marks.backs.load(Ordering::Relaxed);
            l.late += u64::from(late.count_ones());
            l.found += u64::from(found_only.count_ones());
            l.files += u64::from(files.count_ones());
            l.copies += u64::from(copies.count_ones());
            l.backs += u64::from(backs.count_ones());
            let fresh = late & !marks.said.fetch_or(late, Ordering::Relaxed);
            let mut left = fresh;
            while left != 0 {
                let b = u64::from(left.trailing_zeros());
                left &= left - 1;
                let bit = 1u64 << b;
                let kind = if backs & bit != 0 {
                    KIND_BACK
                } else if files & bit != 0 {
                    KIND_FILE
                } else if copies & bit != 0 {
                    KIND_COPY
                } else if found_only & bit != 0 {
                    KIND_FOUND
                } else {
                    KIND_TITLE
                };
                l.new[kind] += 1;
                if new.len() < cap {
                    new.push((w * WORD_BLOCKS + b, kind));
                } else {
                    l.unnamed += 1;
                }
            }
        }
        (l, new)
    }

    /// Blocks of `[lo, hi)` were copied into copy `id`: those of its
    /// spans are current again, followed from the guards read by `read`
    /// (a block open at the copy, written before it, is no longer followed:
    /// the copy may hold its new bytes).
    fn copied(&self, id: u64, lo: u64, hi: u64, read: &impl Fn(u64) -> u64) {
        for (from, to) in self.plan.spans_of(id) {
            let (a, b) = (from.max(lo), to.min(hi));
            words_of(a, b, |w, m| {
                if let Some(i) = self.plan.word_index(w) {
                    let m = m & self.plan.masks[i];
                    let (bits, marks) = (&self.bits[i], &self.marks[i]);
                    for clear in [&bits.late, &marks.files, &marks.copies, &marks.backs, &marks.own, &marks.said] {
                        if clear.load(Ordering::Relaxed) & m != 0 {
                            clear.fetch_and(!m, Ordering::Relaxed);
                        }
                    }
                    bits.guarded.fetch_and(!m, Ordering::Relaxed);
                    bits.guarded.fetch_or(read(w) & m, Ordering::Relaxed);
                }
            });
        }
    }

    /// Blocks `blocks` were found written by an asking: those guarded at
    /// the pass (or since its copy) are late, unless what opened them was
    /// a copy-back into the pass's copy (then they are followed again).
    fn found(&self, blocks: impl Iterator<Item = u64>) {
        for block in blocks {
            if let Some(i) = self.plan.word_index(block / WORD_BLOCKS) {
                let bit = 1u64 << (block % WORD_BLOCKS);
                let bits = &self.bits[i];
                if bits.guarded.load(Ordering::Relaxed) & bit == 0 {
                    continue;
                }
                let own = &self.marks[i].own;
                if own.load(Ordering::Relaxed) & bit == 0 || own.fetch_and(!bit, Ordering::Relaxed) & bit == 0 {
                    bits.late.fetch_or(bit, Ordering::Relaxed);
                }
            }
        }
    }

    /// Marks `[at, at + len)` in the mask `which` picks.
    fn mark(&self, which: fn(&Marks) -> &AtomicU64, at: u64, len: u64) {
        words_of(at, at.saturating_add(len), |w, m| {
            if let Some(i) = self.plan.word_index(w) {
                which(&self.marks[i]).fetch_or(m & self.plan.masks[i], Ordering::Relaxed);
            }
        });
    }

    /// `[at, at + len)` is opened (or written past the guards) for a file
    /// read of ours.
    fn file(&self, at: u64, len: u64) {
        self.mark(|b| &b.files, at, len);
    }

    /// The blocks of the plan in `[at, at + len)`.
    fn blocks_in(&self, at: u64, len: u64) -> u64 {
        let mut n = 0;
        words_of(at, at.saturating_add(len), |w, m| {
            if let Some(i) = self.plan.word_index(w) {
                n += u64::from((m & self.plan.masks[i]).count_ones());
            }
        });
        n
    }

    /// A copy-back of copy `id` is about to write `[lo, hi)`, the guards
    /// read by `read` before it: blocks followed and still guarded are
    /// opened by it; those of `id`'s spans are the pass's own copy's (it
    /// holds the bytes), the others another copy's.
    fn back(&self, id: u64, lo: u64, hi: u64, read: &impl Fn(u64) -> u64) {
        let own = self.plan.own_words(id, lo, hi);
        words_of(lo, hi, |w, m| {
            if let Some(i) = self.plan.word_index(w) {
                let m = m & self.plan.masks[i];
                let bits = &self.bits[i];
                let fresh = m & read(w) & bits.guarded.load(Ordering::Relaxed) & !bits.late.load(Ordering::Relaxed);
                if fresh == 0 {
                    return;
                }
                let mine = fresh & own.iter().filter(|o| o.0 == w).fold(0, |a, o| a | o.1);
                self.marks[i].own.fetch_or(mine, Ordering::Relaxed);
                self.marks[i].backs.fetch_or(fresh & !mine, Ordering::Relaxed);
            }
        });
    }
}

/// The blocks of `[from, to)` that are in none of `plan`'s spans: a look
/// does not follow them. Pure.
fn blocks_outside(plan: &Plan, from: u64, to: u64) -> u64 {
    let mut n = 0;
    words_of(from, to, |w, m| {
        let have = plan.word_index(w).map_or(0, |i| plan.masks[i]);
        n += u64::from((m & !have).count_ones());
    });
    n
}

/// `VICTORY_SLOT_NOW` (`crate::slot_now`): the blocks of `[from, to)`, a
/// range of a slot made at the title's write brought up to date by a list,
/// outside the spans of heap `heap`'s newest pass as submitted: the looks
/// do not follow them (the range is not late there, nor measured). `None`
/// with the check off or before the heap's first pass.
pub(crate) fn outside_pass(heap: usize, from: u64, to: u64) -> Option<u64> {
    if !on() {
        return None;
    }
    let snap = snaps()?.iter().find(|s| s.heap == heap).cloned()?;
    Some(blocks_outside(&snap.plan, from, to))
}

/// Late blocks in address order (block, kind) as runs: consecutive blocks
/// of one copy and kind. (copy id, from, to, kind), copy 0 where no span
/// was found. Pure.
fn runs_of(plan: &Plan, blocks: &[(u64, usize)]) -> Vec<(u64, u64, u64, usize)> {
    let mut runs: Vec<(u64, u64, u64, usize)> = Vec::new();
    for &(block, kind) in blocks {
        let at = block * BLOCK;
        let copy = plan.span_over(block).map_or(0, |s| s.0);
        if let Some(r) = runs.last_mut()
            && r.0 == copy
            && r.3 == kind
            && r.2 == at
        {
            r.2 += BLOCK;
            continue;
        }
        runs.push((copy, at, at + BLOCK, kind));
    }
    runs
}

/// Each heap's last pass as submitted (a few heaps at most).
static SNAPS: RwLock<Vec<Arc<Snap>>> = RwLock::new(Vec::new());
static ANY: AtomicBool = AtomicBool::new(false);

fn snaps() -> Option<std::sync::RwLockReadGuard<'static, Vec<Arc<Snap>>>> {
    ANY.load(Ordering::Acquire).then(|| SNAPS.read().unwrap_or_else(|e| e.into_inner()))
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

/// Title memory file reads of ours are filling now (address, bytes), each
/// once per read under way ([`file_reads_begin`]).
static UNDER_WAY: Mutex<Vec<(usize, usize)>> = Mutex::new(Vec::new());

fn under_way() -> Vec<(usize, usize)> {
    UNDER_WAY.lock().unwrap_or_else(|e| e.into_inner()).clone()
}

/// The pass list of heap `heap` (the host heap's address), recorded in
/// frame `frame` (listing frame `listed`), is at its step in its
/// submission: its spans `plan` are being brought up to date by this
/// submission, whose asking guarded them.
pub(crate) fn pass_copied(heap: usize, frame: u64, listed: u64, plan: &Arc<Plan>) {
    if !on() {
        return;
    }
    let started = std::time::Instant::now();
    let (snap, followed, open) = Snap::take(heap, (frame, listed, crate::host::started()), plan.clone(), guard_word);
    // File reads of ours under way: what they write from now on is theirs.
    for (at, len) in under_way() {
        snap.file(at as u64, len as u64);
    }
    add(N::Passes, 1);
    add(N::Followed, followed);
    add(N::OpenAtPass, open);
    add(N::Words, plan.words.len() as u64);
    {
        let mut all = SNAPS.write().unwrap_or_else(|e| e.into_inner());
        match all.iter().position(|s| s.heap == heap) {
            // A pass list of an earlier frame submitted late keeps the newer.
            Some(k) if all[k].frame > frame => {}
            Some(k) => all[k] = Arc::new(snap),
            None => all.push(Arc::new(snap)),
        }
        ANY.store(true, Ordering::Release);
    }
    add(N::CostPassNs, started.elapsed().as_nanos() as u64);
}

/// A list that picks buffers by index, as its step in its submission
/// noted it: looked at after the submission's steps ([`submitted`]).
struct Pending {
    heap: usize,
    /// The frame it was recorded in, and its listing frame.
    recorded: u64,
    listed: u64,
    programs: String,
    notes: Arc<HeapNotes>,
}

thread_local! {
    /// The lists of the submission being prepared on this thread.
    static PENDING: RefCell<Vec<Pending>> = const { RefCell::new(Vec::new()) };
}

/// A list recorded in frame `recorded` (listing frame `listed`) that
/// picks buffers from heap `heap` by index (`programs`: its first such
/// pipeline's shaders) is at its step in its submission (the frame's pass
/// list too, after [`pass_copied`]). `notes`: the heap's slots
/// ([`HeapNotes`]). Looked at in [`submitted`].
pub(crate) fn picked(heap: usize, recorded: u64, listed: u64, programs: &str, notes: &Arc<HeapNotes>) {
    if !on() {
        return;
    }
    PENDING.with(|p| {
        p.borrow_mut().push(Pending { heap, recorded, listed, programs: programs.to_owned(), notes: notes.clone() })
    });
}

/// The steps of every list of submission `submission` are done and its
/// refreshes flushed (`crate::host`): every list of it reads the host
/// copies as they are now, so the lists that pick buffers by index are
/// looked at now, once per heap, against the heap's newest pass.
pub(crate) fn submitted(submission: u64) {
    if !on() {
        return;
    }
    let pending = PENDING.with(|p| std::mem::take(&mut *p.borrow_mut()));
    if pending.is_empty() {
        return;
    }
    let started = std::time::Instant::now();
    let listing = listing_now();
    frame_turn(listing);
    let at = At { submission, frame: crate::frame::current(), listing, window: in_window(listing) };
    let mut heaps: Vec<usize> = Vec::new();
    for p in &pending {
        if !heaps.contains(&p.heap) {
            heaps.push(p.heap);
        }
    }
    let files = under_way();
    for heap in heaps {
        let lists: Vec<&Pending> = pending.iter().filter(|p| p.heap == heap).collect();
        let programs = programs_of(&lists);
        let notes = &lists[0].notes;
        notes.sent.fetch_max(submission, Ordering::Relaxed);
        notes.look(heap, lists.len() as u64, &programs, &at);
        let snap = snaps().and_then(|all| all.iter().find(|s| s.heap == heap).cloned());
        if let Some(snap) = snap {
            let (l, new) = look_at(&snap, &lists, &files, guard_word);
            name_late(&snap, &lists, &programs, &at, &l, &new);
        }
    }
    add(N::CostLookNs, started.elapsed().as_nanos() as u64);
}

/// Where a look is made: the submission, `crate::frame::current`, the
/// listing frame, and whether it is in the window ([`in_window`]).
struct At {
    submission: u64,
    frame: u64,
    listing: u64,
    window: bool,
}

/// The lists' programs, each once: at most 4 named.
fn programs_of(lists: &[&Pending]) -> String {
    let mut seen: Vec<&str> = Vec::new();
    for p in lists {
        if !seen.contains(&p.programs.as_str()) {
            seen.push(&p.programs);
        }
    }
    let more = seen.len().saturating_sub(4);
    let mut s = seen[..seen.len().min(4)].join(", ");
    if more > 0 {
        s.push_str(&format!(" and {more} more"));
    }
    s
}

/// Late blocks a look names at most (a block of 64 KiB each).
const NAMED_A_LOOK: usize = 4096;

/// The look of `lists` (one submission's, one heap's) at `snap`, the file
/// reads `files` under way, the guards read by `read`, counted.
fn look_at(snap: &Snap, lists: &[&Pending], files: &[(usize, usize)], read: impl Fn(u64) -> u64) -> (Look, Vec<(u64, usize)>) {
    let k = lists.len() as u64;
    add(N::Lists, k);
    add(N::ListsAfterPass, lists.iter().filter(|p| p.recorded > snap.frame).count() as u64);
    let mut filling = 0;
    for &(at, len) in files {
        snap.file(at as u64, len as u64);
        filling += snap.blocks_in(at as u64, len as u64);
    }
    let (mut l, new) = snap.look(read, NAMED_A_LOOK);
    l.filling = filling;
    add(N::Looks, 1);
    add(N::OwnBacks, l.own);
    add(N::Filling, l.filling);
    if l.late != 0 {
        add(N::LooksLate, 1);
        add(N::ListsLate, k);
        add(N::LateBlocks, l.late);
        add(N::LateFound, l.found);
        add(N::LateFiles, l.files);
        add(N::LateCopies, l.copies);
        add(N::LateBacks, l.backs);
        let kinds = [N::NewTitle, N::NewFound, N::NewFiles, N::NewCopies, N::NewBacks];
        for (n, &v) in kinds.into_iter().zip(&l.new) {
            add(n, v);
        }
    }
    (l, new)
}

/// Runs named in one line.
const RUNS_A_LINE: usize = 16;

/// The `geometry lag:` lines naming the newly late blocks `new` of a look
/// `l` at `snap` by `lists`.
fn name_late(snap: &Snap, lists: &[&Pending], programs: &str, at: &At, l: &Look, new: &[(u64, usize)]) {
    let mut unsaid = l.unnamed;
    if !new.is_empty() {
        let runs = runs_of(&snap.plan, new);
        let parts = runs.len().div_ceil(RUNS_A_LINE);
        let after = lists.iter().filter(|p| p.recorded > snap.frame).count();
        let listed: Vec<u64> = {
            let mut v: Vec<u64> = lists.iter().map(|p| p.listed).collect();
            v.sort_unstable();
            v.dedup();
            v
        };
        for (part, chunk) in runs.chunks(RUNS_A_LINE).enumerate() {
            let text = || {
                let named: Vec<String> = chunk
                    .iter()
                    .map(|&(copy, from, to, kind)| format!("copy {copy} {from:#x}..{to:#x} {}", KIND_LETTERS[kind]))
                    .collect();
                format!(
                    "listing frame {} (frame {}), submission {}: {} lists picking by index from heap {:#x} (recorded in \
                     listing frames {listed:?}{}; {programs}) read the pass of listing frame {} (frame {}, submission \
                     {}); blocks newly late (64 KiB of title memory written since that pass copied it and not copied \
                     again; w title write, a title write found by another copy's asking, f a file read of ours, c a \
                     title buffer copy we ran on the CPU, b a copy-back of shaders' writes from another copy): {}; part \
                     {} of {parts}; in all at this look {} late ({} w found, {} f, {} c, {} b), {} open from a copy-back \
                     into the pass's own copy (not late), {} being filled by a file read of ours",
                    at.listing,
                    at.frame,
                    at.submission,
                    lists.len(),
                    snap.heap,
                    if after > 0 { format!(", {after} of them after the pass's frame: they read the previous pass") } else { String::new() },
                    snap.listed,
                    snap.frame,
                    snap.submission,
                    named.join(", "),
                    part + 1,
                    l.late,
                    l.found,
                    l.files,
                    l.copies,
                    l.backs,
                    l.own,
                    l.filling,
                )
            };
            if !said(Kind::PickedLate, None, at, text) {
                unsaid += runs[part * RUNS_A_LINE..].iter().map(|r| (r.2 - r.1) / BLOCK).sum::<u64>();
                break;
            }
        }
    }
    add(N::Unsaid, unsaid);
}

/// The asking found blocks `blocks` written (journal pages: one page is
/// one block): in a pass's spans, they are late unless copied again.
pub(crate) fn found_written(blocks: &[usize]) {
    if blocks.is_empty() || !on() {
        return;
    }
    let Some(all) = snaps() else {
        return;
    };
    let t = hook_timed();
    for s in all.iter() {
        s.found(blocks.iter().map(|&b| b as u64));
    }
    hook_done(t);
}

/// We wrote title memory `[at, at + len)` at a submission (the title's
/// buffer copies on the CPU), told to the journal as written.
pub(crate) fn wrote(at: usize, len: usize) {
    if len == 0 || !on() {
        return;
    }
    let Some(all) = snaps() else {
        return;
    };
    let t = hook_timed();
    let (first, last) = (at as u64 / BLOCK, (at + len - 1) as u64 / BLOCK);
    for s in all.iter() {
        s.mark(|b| &b.copies, at as u64, len as u64);
        s.found(first..=last);
    }
    hook_done(t);
}

/// Title memory `[lo, hi)` was copied into host copy `id`.
pub(crate) fn copied(id: u64, lo: usize, hi: usize) {
    if lo >= hi || !on() {
        return;
    }
    let Some(all) = snaps() else {
        return;
    };
    let t = hook_timed();
    for s in all.iter() {
        s.copied(id, lo as u64, hi as u64, &guard_word);
    }
    hook_done(t);
}

/// A copy-back of host copy `id` (shaders' writes) is about to write title
/// memory `[at, at + len)` (before `crate::watch::writing` opens it).
pub(crate) fn back_write(id: u64, at: usize, len: usize) {
    if len == 0 || !on() {
        return;
    }
    let Some(all) = snaps() else {
        return;
    };
    let t = hook_timed();
    for s in all.iter() {
        s.back(id, at as u64, (at + len) as u64, &guard_word);
    }
    hook_done(t);
}

/// A file read of ours (DirectStorage, ReadFile, fread) is about to write
/// title memory `[at, at + len)` through the kernel.
pub(crate) fn file_write(at: usize, len: usize) {
    if len == 0 || !on() {
        return;
    }
    let Some(all) = snaps() else {
        return;
    };
    let t = hook_timed();
    for s in all.iter() {
        s.file(at as u64, len as u64);
    }
    hook_done(t);
}

/// DirectStorage wrote title memory `ranges` (address, bytes) through
/// physical pages, past the views' guards.
pub(crate) fn files_wrote(ranges: &[(usize, usize)]) {
    for &(at, len) in ranges {
        file_write(at, len);
    }
}

/// A DirectStorage request starts filling title memory `ranges` (its
/// address, or the title memory that shows its physical pages), and goes
/// on for tens of milliseconds: passes taken and looks made meanwhile
/// count its blocks as a file read's ([`file_reads_end`] when done).
pub(crate) fn file_reads_begin(ranges: &[(usize, usize)]) {
    if !on() {
        return;
    }
    UNDER_WAY.lock().unwrap_or_else(|e| e.into_inner()).extend(ranges.iter().copied().filter(|r| r.1 > 0));
    files_wrote(ranges);
}

/// The request of [`file_reads_begin`] is done.
pub(crate) fn file_reads_end(ranges: &[(usize, usize)]) {
    if !on() {
        return;
    }
    {
        let mut all = UNDER_WAY.lock().unwrap_or_else(|e| e.into_inner());
        for r in ranges {
            if let Some(k) = all.iter().position(|a| a == r) {
                all.swap_remove(k);
            }
        }
    }
    files_wrote(ranges);
}

/// ReadFile could not have the kernel write `[at, at + len)` (`EFAULT`)
/// after `done` bytes of the read: the read returns short, or fails.
pub(crate) fn file_fault(at: usize, len: usize, done: usize) {
    if !on() {
        return;
    }
    add(N::FileFaults, 1);
    add(N::FileFaultBytes, len as u64);
    let here = here();
    said(Kind::FileFault, Some(at as u64), &here, || {
        format!(
            "listing frame {} (frame {}): ReadFile into title memory {at:#x}+{len:#x} failed with EFAULT after {done} \
             bytes (a block guarded again between our opening and the kernel's write): {}",
            here.listing,
            here.frame,
            if done == 0 { "the read fails" } else { "the read returns short, the rest of the buffer left as it was" }
        )
    });
}

/// Where a find away from a submission is made.
fn here() -> At {
    let listing = listing_now();
    At { submission: crate::host::started(), frame: crate::frame::current(), listing, window: in_window(listing) }
}

/// A host view heap's buffer slots the title wrote a view into that the
/// host shows as null until a pass or a draw makes it, one bit per slot
/// (held by the host heap, `crate::descriptor::host::HostHeap`).
#[derive(Default)]
pub(crate) struct HeapNotes {
    bits: OnceLock<Box<[AtomicU64]>>,
    /// Slots set now.
    nulled: AtomicI64,
    /// The last slot set: its record's key, and (frame << 32 | slot).
    last_key: AtomicU64,
    last_at: AtomicU64,
    /// The newest submission with a list picking from the heap.
    sent: AtomicU64,
}

impl HeapNotes {
    /// The title wrote a buffer view (record `key`) into slot `index` of a
    /// heap of `count` slots, and the host slot is null until made;
    /// `replaced`: it showed another view before.
    pub(crate) fn written(&self, count: u32, index: u32, key: u64, replaced: bool) {
        if on() {
            let sent = self.sent.load(Ordering::Relaxed);
            if self.note(count, index, key, replaced, sent > crate::host::finished()) {
                let here = here();
                said(Kind::SlotInAir, Some(u64::from(index)), &here, || {
                    let view = crate::descriptor::view_of_record(key)
                        .map(|v| format!("{v:?}").chars().take(200).collect::<String>())
                        .unwrap_or_else(|| "not known".into());
                    format!(
                        "listing frame {} (frame {}): the title wrote a buffer view into slot {index} of a heap whose \
                         lists picking by index went up to submission {sent}, which has not finished on the card: they \
                         read the slot null ({view})",
                        here.listing, here.frame
                    )
                });
            }
        }
    }

    /// [`HeapNotes::written`]; `in_air`: a submission picking from the
    /// heap has not finished. Returns whether it is counted so.
    fn note(&self, count: u32, index: u32, key: u64, replaced: bool, in_air: bool) -> bool {
        if index >= count {
            return false;
        }
        let bits = self.bits.get_or_init(|| (0..count.div_ceil(64)).map(|_| AtomicU64::new(0)).collect());
        let bit = 1u64 << (index % 64);
        if bits[(index / 64) as usize].fetch_or(bit, Ordering::Relaxed) & bit == 0 {
            self.nulled.fetch_add(1, Ordering::Relaxed);
        }
        add(N::SlotsNulled, 1);
        if replaced {
            add(N::SlotsReplaced, 1);
        }
        if in_air {
            add(N::SlotsInAir, 1);
        }
        self.last_key.store(key, Ordering::Relaxed);
        self.last_at.store(crate::frame::current() << 32 | u64::from(index), Ordering::Relaxed);
        in_air
    }

    /// Slot `index` shows a view again, holds none to show, or was written
    /// with something else than a buffer view waiting to be made.
    pub(crate) fn made(&self, index: u32) {
        let Some(bits) = self.bits.get() else {
            return;
        };
        let bit = 1u64 << (index % 64);
        if let Some(word) = bits.get((index / 64) as usize)
            && word.load(Ordering::Relaxed) & bit != 0
            && word.fetch_and(!bit, Ordering::Relaxed) & bit != 0
        {
            self.nulled.fetch_sub(1, Ordering::Relaxed);
        }
    }

    fn is_set(&self, index: u32) -> bool {
        self.bits
            .get()
            .and_then(|b| b.get((index / 64) as usize))
            .is_some_and(|w| w.load(Ordering::Relaxed) >> (index % 64) & 1 != 0)
    }

    /// `lists` lists picking from this heap are in a submission.
    fn look(&self, heap: usize, lists: u64, programs: &str, at: &At) {
        let n = self.nulled.load(Ordering::Relaxed).max(0) as u64;
        if n == 0 {
            return;
        }
        add(N::LooksNull, 1);
        add(N::ListsNull, lists);
        add(N::NullSlots, n);
        let last = self.last_at.load(Ordering::Relaxed);
        let (written, slot) = (last >> 32, last as u32);
        if !self.is_set(slot) {
            return;
        }
        let key = self.last_key.load(Ordering::Relaxed);
        said(Kind::SlotNull, Some((heap as u64) << 24 ^ u64::from(slot)), at, || {
            let view = crate::descriptor::view_of_record(key)
                .map(|v| format!("{v:?}").chars().take(200).collect::<String>())
                .unwrap_or_else(|| "not known".into());
            format!(
                "listing frame {} (frame {}), submission {}: {lists} lists picking buffers by index ({programs}): {n} \
                 buffer slots of their heap hold a view the title wrote that the host shows as null until a heap pass \
                 or a draw makes it (latest: slot {slot}, written in frame {written}, {view})",
                at.listing, at.frame, at.submission
            )
        });
    }
}

#[derive(Clone, Copy)]
enum Kind {
    PickedLate,
    SlotNull,
    SlotInAir,
    FileFault,
}

const KINDS: usize = 4;

impl Kind {
    fn text(self) -> &'static str {
        match self {
            Kind::PickedLate => "picked buffer written after the heap pass",
            Kind::SlotNull => "picked slot without a view",
            Kind::SlotInAir => "picked slot nulled under a list in the air",
            Kind::FileFault => "file read faulted",
        }
    }
}

/// Lines a frame per kind, at most: in the window, and outside it.
const LINES_IN_WINDOW: u64 = 64;
const LINES_A_FRAME: u64 = 4;
/// Outside the window, a find of one key (a slot, an address) is said
/// again after this many frames at the soonest.
const AGAIN_AFTER: u64 = 64;

static FINDS: [AtomicU64; KINDS] = [const { AtomicU64::new(0) }; KINDS];
/// Per kind: (listing frame, lines said in it).
static SAID_FRAME: [Mutex<(u64, u64)>; KINDS] = [const { Mutex::new((u64::MAX, 0)) }; KINDS];
/// The listing frame each key was last said in, per kind.
static SAID_KEYS: Mutex<Option<HashMap<(u8, u64), u64>>> = Mutex::new(None);

/// Whether key `key` of a kind, last said in frame `last` (if ever), is
/// said in frame `frame`. Pure, for testing.
fn again(last: Option<u64>, frame: u64) -> bool {
    last.is_none_or(|l| frame >= l.saturating_add(AGAIN_AFTER) || frame < l)
}

/// One `geometry lag:` line for a find of `kind` (about `key`, outside
/// the window new keys only, [`again`]), at most [`LINES_IN_WINDOW`] or
/// [`LINES_A_FRAME`] lines a frame per kind. Whether it was said.
fn said(kind: Kind, key: Option<u64>, at: &At, text: impl FnOnce() -> String) -> bool {
    let n = FINDS[kind as usize].fetch_add(1, Ordering::Relaxed) + 1;
    let frame = at.listing;
    {
        let mut keys = SAID_KEYS.lock().unwrap_or_else(|e| e.into_inner());
        let keys = keys.get_or_insert_with(HashMap::new);
        if keys.len() > 8192 {
            keys.retain(|_, &mut l| !again(Some(l), frame));
        }
        if let Some(key) = key
            && !at.window
            && !again(keys.get(&(kind as u8, key)).copied(), frame)
        {
            return false;
        }
        let mut f = SAID_FRAME[kind as usize].lock().unwrap_or_else(|e| e.into_inner());
        if f.0 != frame {
            *f = (frame, 0);
        }
        if f.1 >= if at.window { LINES_IN_WINDOW } else { LINES_A_FRAME } {
            return false;
        }
        f.1 += 1;
        if let Some(key) = key {
            keys.insert((kind as u8, key), frame);
        }
    }
    tracing::warn!(
        frame = at.frame,
        listing = at.listing,
        found = n,
        captured = crate::capture::listed(at.listing),
        "geometry lag: {}: {} (VICTORY_GEO_CHECK)",
        kind.text(),
        text()
    );
    true
}

/// A submission of listing frame `listing` is looked at: the per-frame
/// counts of the frame before it are said if it was in the window, and
/// started again.
fn frame_turn(listing: u64) {
    static AT: Mutex<u64> = Mutex::new(u64::MAX);
    let mut at = AT.lock().unwrap_or_else(|e| e.into_inner());
    if *at == listing {
        return;
    }
    let ended = std::mem::replace(&mut *at, listing);
    let c: Vec<u64> = FRAME_COUNTS.iter().map(|a| a.swap(0, Ordering::Relaxed)).collect();
    if ended == u64::MAX || !in_window(ended) {
        return;
    }
    let g = |n: N| c[n as usize];
    tracing::info!(
        listing = ended,
        captured = crate::capture::listed(ended),
        "geometry lag frame: listing frame {ended} (VICTORY_GEO_CHECK; the finds must be 0): heap passes {}; lists \
         picking by index {} ({} recorded after the pass they read), looks {} ({} late, {} late blocks); blocks newly \
         late {} title writes, {} title writes found by an asking, {} file reads of ours, {} title buffer copies we \
         ran, {} copy-backs from another copy; {} of them not named (line cap); {} copy-back blocks into the \
         pass's own copy (not late), {} blocks being filled by a file read of ours; buffer slots shown null at looks \
         {} ({} looks), {} nulled while a list picking from the heap was in the air; file reads that faulted {}",
        g(N::Passes),
        g(N::Lists),
        g(N::ListsAfterPass),
        g(N::Looks),
        g(N::LooksLate),
        g(N::LateBlocks),
        g(N::NewTitle),
        g(N::NewFound),
        g(N::NewFiles),
        g(N::NewCopies),
        g(N::NewBacks),
        g(N::Unsaid),
        g(N::OwnBacks),
        g(N::Filling),
        g(N::NullSlots),
        g(N::LooksNull),
        g(N::SlotsInAir),
        g(N::FileFaults),
    );
}

/// The 5 s line's text, per frame over `frames`, the counts taken.
pub(crate) fn line(frames: f64) -> String {
    if !on() {
        return "geometry lag: not looked for (VICTORY_GEO_CHECK unset or 0)".into();
    }
    let frames = frames.max(1.0);
    let c: Vec<f64> = COUNTS.iter().map(|a| a.swap(0, Ordering::Relaxed) as f64 / frames).collect();
    let g = |n: N| c[n as usize];
    format!(
        "geometry lag per frame (VICTORY_GEO_CHECK; the finds must be 0): heap passes {:.2} submitted, {:.0} blocks \
         followed in {:.0} guard words, {:.0} open at the pass (not followed); lists picking by index {:.1} ({:.2} \
         recorded after the pass they read), {:.1} looks, {:.2} of them late ({:.1} lists), {:.1} late blocks at those \
         looks ({:.1} found by another copy's asking, {:.1} opened for a file read of ours, {:.1} written by a title \
         buffer copy we ran, {:.1} opened by a copy-back from another copy); blocks newly late {:.1} title writes, \
         {:.1} found by an asking, {:.1} file reads, {:.1} title buffer copies, {:.1} copy-backs ({:.1} of them not \
         named: line cap); {:.1} copy-back blocks into the pass's own copy (not late), {:.1} blocks being filled by a file \
         read of ours; buffer slots written by the title and shown null until made: {:.1} ({:.1} over a view shown, \
         {:.2} while a list picking from the heap was in the air), {:.2} looks with such slots ({:.1} lists), {:.1} \
         slots; file reads that faulted (EFAULT) {:.2} ({:.0} bytes); the check's own time {:.3} ms (passes) + {:.3} \
         ms (looks) + about {:.3} ms (hooks, 1 call in 64 timed)",
        g(N::Passes),
        g(N::Followed),
        g(N::Words),
        g(N::OpenAtPass),
        g(N::Lists),
        g(N::ListsAfterPass),
        g(N::Looks),
        g(N::LooksLate),
        g(N::ListsLate),
        g(N::LateBlocks),
        g(N::LateFound),
        g(N::LateFiles),
        g(N::LateCopies),
        g(N::LateBacks),
        g(N::NewTitle),
        g(N::NewFound),
        g(N::NewFiles),
        g(N::NewCopies),
        g(N::NewBacks),
        g(N::Unsaid),
        g(N::OwnBacks),
        g(N::Filling),
        g(N::SlotsNulled),
        g(N::SlotsReplaced),
        g(N::SlotsInAir),
        g(N::LooksNull),
        g(N::ListsNull),
        g(N::NullSlots),
        g(N::FileFaults),
        g(N::FileFaultBytes),
        g(N::CostPassNs) / 1e6,
        g(N::CostLookNs) / 1e6,
        g(N::CostHookNs) / 1e6,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    const MB: u64 = 1 << 20;

    /// `VICTORY_SLOT_NOW`: a range brought up to date by a list is followed
    /// by the looks only where a span of the pass's plan holds its blocks
    /// (of any copy: the guards are by address).
    #[test]
    fn blocks_of_a_range_outside_the_pass_spans_are_counted() {
        let plan = Plan::new([(1, 0x10_0000, 0x12_0000), (2, 0x40_0000, 0x40_8000)]);
        // Inside a span.
        assert_eq!(blocks_outside(&plan, 0x10_8000, 0x11_8000), 0);
        // Half in (blocks 0x10, 0x11), half past it (0x12, 0x13).
        assert_eq!(blocks_outside(&plan, 0x11_0000, 0x14_0000), 2);
        // Another copy's span over the block: followed.
        assert_eq!(blocks_outside(&plan, 0x40_0000, 0x40_0030), 0);
        // Far away, across a guard word: 3,328 records of 48 bytes from the
        // end of a block reach into 3 more.
        assert_eq!(blocks_outside(&plan, 0x7f_f000, 0x7f_f000 + 3328 * 48), 4);
        assert_eq!(blocks_outside(&plan, 0x20_0000, 0x20_0000), 0);
    }

    #[test]
    fn switch_is_on_only_for_one() {
        assert!(!parse_on(None));
        assert!(!parse_on(Some("0")));
        assert!(!parse_on(Some("")));
        assert!(!parse_on(Some("yes")));
        assert!(parse_on(Some("1")));
        assert!(parse_on(Some(" 1 ")));
    }

    #[test]
    fn the_window_holds_listed_frames_and_their_neighbours() {
        // Every second frame of 600-760, as the cut runs capture.
        let listed = |n: u64| (600..=760).contains(&n) && n % 2 == 0;
        assert!(near_listed(600, listed));
        assert!(near_listed(601, listed));
        assert!(near_listed(599, listed));
        assert!(near_listed(761, listed));
        assert!(!near_listed(598, listed));
        assert!(!near_listed(762, listed));
        assert!(!near_listed(0, |_| false));
    }

    #[test]
    fn words_of_cuts_ranges_by_guard_word() {
        let mut got = Vec::new();
        // Blocks 62..=65: two in word 0, two in word 1.
        words_of(62 * BLOCK, 66 * BLOCK, |w, m| got.push((w, m)));
        assert_eq!(got, vec![(0, 0b11 << 62), (1, 0b11)]);
        got.clear();
        // A whole word, and a range ending inside a block.
        words_of(64 * BLOCK, 128 * BLOCK, |w, m| got.push((w, m)));
        assert_eq!(got, vec![(1, u64::MAX)]);
        got.clear();
        words_of(BLOCK + 5, BLOCK + 6, |w, m| got.push((w, m)));
        assert_eq!(got, vec![(0, 0b10)]);
        got.clear();
        words_of(10, 10, |w, m| got.push((w, m)));
        assert!(got.is_empty());
    }

    #[test]
    fn plan_joins_words_and_finds_spans() {
        // Copy 7 over blocks 0..2, copy 9 over blocks 1..3 (overlapping),
        // copy 11 far away, copy 15 starting inside block 2000.
        let plan = Plan::new([
            (7, 0, 2 * BLOCK),
            (9, BLOCK, 3 * BLOCK),
            (11, 1000 * BLOCK, 1001 * BLOCK),
            (13, 4, 4),
            (15, 2000 * BLOCK + 0x100, 2001 * BLOCK),
        ]);
        assert_eq!(plan.words, vec![0, 1000 / 64, 2000 / 64]);
        assert_eq!(plan.masks[0], 0b111);
        assert_eq!(plan.masks[1], 1 << (1000 % 64));
        assert_eq!(plan.span_over(1).map(|s| s.0), Some(9));
        assert_eq!(plan.span_over(0).map(|s| s.0), Some(7));
        assert_eq!(plan.span_over(500), None);
        // A span that starts inside the block is over it.
        assert_eq!(plan.span_over(2000).map(|s| s.0), Some(15));
        assert_eq!(plan.spans_of(11).collect::<Vec<_>>(), vec![(1000 * BLOCK, 1001 * BLOCK)]);
        assert_eq!(plan.spans_of(13).count(), 0);
        assert_eq!(plan.own_words(9, 0, 2 * BLOCK), vec![(0, 0b10)]);
    }

    #[test]
    fn a_plan_is_made_again_only_when_its_spans_change() {
        let a = [(7, 0, 2 * BLOCK), (9, BLOCK, 3 * BLOCK)];
        let b = [(9, BLOCK, 3 * BLOCK), (7, 0, 2 * BLOCK)];
        assert_eq!(spans_key(a), spans_key(b));
        assert_ne!(spans_key(a), spans_key([(7, 0, 2 * BLOCK), (9, BLOCK, 4 * BLOCK)]));
        assert_ne!(spans_key(a), spans_key([(7, 0, 2 * BLOCK)]));
        let heap = 0x5e0_0000;
        let first = plan(heap, || a.into_iter());
        assert!(Arc::ptr_eq(&first, &plan(heap, || b.into_iter())));
        let other = plan(heap, || [(7, 0, 2 * BLOCK)].into_iter());
        assert!(!Arc::ptr_eq(&first, &other));
        assert_eq!(other.words, vec![0]);
        assert_eq!(other.masks, vec![0b11]);
        // Another heap's plan is its own.
        assert!(!Arc::ptr_eq(&other, &plan(heap + 1, || [(7, 0, 2 * BLOCK)].into_iter())));
    }

    /// Guard words the tests set by hand: one per word up to the plan's
    /// last, as the loader keeps them (an array read, as in a run).
    struct Guards(Vec<AtomicU64>);

    impl Guards {
        fn all(plan: &Plan) -> Guards {
            let n = plan.words.last().map_or(0, |&w| w as usize + 1);
            let g = Guards((0..n).map(|_| AtomicU64::new(0)).collect());
            for (&w, &m) in plan.words.iter().zip(&plan.masks) {
                g.0[w as usize].fetch_or(m, Ordering::Relaxed);
            }
            g
        }
        fn read(&self) -> impl Fn(u64) -> u64 + '_ {
            |w| self.0.get(w as usize).map_or(0, |a| a.load(Ordering::Acquire))
        }
        /// The title writes block `b`: open.
        fn write(&self, b: u64) {
            self.0[(b / 64) as usize].fetch_and(!(1 << (b % 64)), Ordering::Relaxed);
        }
        /// An asking guards block `b` again.
        fn guard(&self, b: u64) {
            self.0[(b / 64) as usize].fetch_or(1 << (b % 64), Ordering::Relaxed);
        }
    }

    fn take(plan: &Arc<Plan>, guards: &Guards) -> (Snap, u64, u64) {
        Snap::take(1, (3, 3, 1), plan.clone(), guards.read())
    }

    fn late(snap: &Snap, guards: &Guards) -> Look {
        snap.look(guards.read(), usize::MAX).0
    }

    #[test]
    fn a_block_written_after_the_pass_is_late_until_copied_again() {
        let plan = Arc::new(Plan::new([(7, 0, 4 * BLOCK)]));
        let guards = Guards::all(&plan);
        let (snap, followed, open) = take(&plan, &guards);
        assert_eq!((followed, open), (4, 0));
        assert_eq!(late(&snap, &guards), Look::default());
        // The title writes block 2 after the pass's copy.
        guards.write(2);
        let (l, new) = snap.look(guards.read(), usize::MAX);
        assert_eq!((l.late, l.found, l.files, new), (1, 0, 0, vec![(2, KIND_TITLE)]));
        // Another copy over the same memory asks: guarded again, found
        // written; the pass's copy still holds the old bytes.
        guards.guard(2);
        snap.found([2u64].into_iter());
        let l = late(&snap, &guards);
        assert_eq!((l.late, l.found), (1, 1));
        // A copy of another host copy does not make the pass's current.
        snap.copied(8, 0, 4 * BLOCK, &guards.read());
        assert_eq!(late(&snap, &guards).late, 1);
        // The pass's copy takes it again: current.
        snap.copied(7, 2 * BLOCK, 3 * BLOCK, &guards.read());
        assert_eq!(late(&snap, &guards), Look::default());
        // And a later write is seen again (followed from the copy's guard).
        guards.write(2);
        assert_eq!(late(&snap, &guards).late, 1);
        // A copy made while the block is open (written before the copy,
        // after the pass's look) took its new bytes: not late, and no
        // longer followed until a copy finds it guarded.
        snap.copied(7, 2 * BLOCK, 3 * BLOCK, &guards.read());
        assert_eq!(late(&snap, &guards), Look::default());
        guards.guard(2);
        guards.write(2);
        assert_eq!(late(&snap, &guards).late, 0);
        guards.guard(2);
        snap.copied(7, 2 * BLOCK, 3 * BLOCK, &guards.read());
        guards.write(2);
        assert_eq!(late(&snap, &guards).late, 1);
    }

    #[test]
    fn late_blocks_are_named_once_per_pass_until_copied_again() {
        let plan = Arc::new(Plan::new([(7, 0, 8 * BLOCK), (9, 8 * BLOCK, 9 * BLOCK)]));
        let guards = Guards::all(&plan);
        let (snap, ..) = take(&plan, &guards);
        for b in [1, 2, 3, 5, 7, 8] {
            guards.write(b);
        }
        let (l, new) = snap.look(guards.read(), usize::MAX);
        assert_eq!(l.late, 6);
        assert_eq!(l.new[KIND_TITLE], 6);
        // Runs: 1..4, 5, 7 of copy 7, then 8 of copy 9.
        let runs = runs_of(&plan, &new);
        assert_eq!(
            runs,
            vec![
                (7, BLOCK, 4 * BLOCK, KIND_TITLE),
                (7, 5 * BLOCK, 6 * BLOCK, KIND_TITLE),
                (7, 7 * BLOCK, 8 * BLOCK, KIND_TITLE),
                (9, 8 * BLOCK, 9 * BLOCK, KIND_TITLE)
            ]
        );
        // The next look counts them late but names nothing new.
        let (l, new) = snap.look(guards.read(), usize::MAX);
        assert_eq!((l.late, new.len()), (6, 0));
        // Copied again and written again: named again.
        snap.copied(7, 0, 8 * BLOCK, &guards.read());
        guards.guard(1);
        snap.copied(7, BLOCK, 2 * BLOCK, &guards.read());
        guards.write(1);
        let (l, new) = snap.look(guards.read(), usize::MAX);
        assert_eq!(new, vec![(1, KIND_TITLE)]);
        assert_eq!(l.late, 2);
        // A cap leaves the rest counted, not named.
        guards.guard(4);
        snap.copied(7, 4 * BLOCK, 5 * BLOCK, &guards.read());
        guards.write(4);
        guards.guard(6);
        snap.copied(7, 6 * BLOCK, 7 * BLOCK, &guards.read());
        guards.write(6);
        let (l, new) = snap.look(guards.read(), 1);
        assert_eq!((new.len(), l.unnamed), (1, 1));
    }

    #[test]
    fn blocks_open_at_the_pass_are_not_followed_and_asking_finds_skip_them() {
        let plan = Arc::new(Plan::new([(7, 0, 2 * BLOCK)]));
        let guards = Guards::all(&plan);
        guards.write(1);
        let (snap, followed, open) = take(&plan, &guards);
        assert_eq!((followed, open), (1, 1));
        // Found written at an asking: it may have been written before the
        // pass's copy, so it is not counted late.
        snap.found([1u64].into_iter());
        assert_eq!(late(&snap, &guards).late, 0);
    }

    #[test]
    fn file_reads_and_title_copies_are_counted_apart() {
        let plan = Arc::new(Plan::new([(7, 0, 8 * BLOCK)]));
        let guards = Guards::all(&plan);
        let (snap, ..) = take(&plan, &guards);
        snap.file(3 * BLOCK + 100, 2 * BLOCK);
        guards.write(3);
        guards.write(4);
        guards.write(6);
        let l = late(&snap, &guards);
        assert_eq!((l.late, l.files), (3, 2));
        // Outside the plan: nothing.
        snap.file(100 * BLOCK, BLOCK);
        assert_eq!(late(&snap, &guards).files, 2);
        // A title buffer copy we ran (told to the journal; `wrote`).
        snap.mark(|b| &b.copies, 0, 100);
        snap.found([0u64].into_iter());
        let (l, new) = snap.look(guards.read(), usize::MAX);
        assert_eq!((l.late, l.copies, l.found), (4, 1, 1));
        // Named by kind, each once: block 0 now, the others at the first
        // looks above; a pass taken again names them again.
        assert_eq!(new, vec![(0, KIND_COPY)]);
        assert_eq!(snap.blocks_in(3 * BLOCK + 100, 2 * BLOCK), 3);
        let guards = Guards::all(&plan);
        let (snap, ..) = take(&plan, &guards);
        snap.file(3 * BLOCK, BLOCK);
        snap.mark(|b| &b.copies, 0, 100);
        guards.write(3);
        guards.write(6);
        snap.found([0u64].into_iter());
        let (_, new) = snap.look(guards.read(), usize::MAX);
        assert_eq!(new, vec![(0, KIND_COPY), (3, KIND_FILE), (6, KIND_TITLE)]);
    }

    #[test]
    fn copy_backs_into_the_pass_copy_are_not_late_and_others_are_apart() {
        // Copy 7 over blocks 0..4, copy 9 over blocks 4..8.
        let plan = Arc::new(Plan::new([(7, 0, 4 * BLOCK), (9, 4 * BLOCK, 8 * BLOCK)]));
        let guards = Guards::all(&plan);
        let (snap, ..) = take(&plan, &guards);
        // A copy-back of copy 7 over blocks 1 and 5 (5 is copy 9's span).
        snap.back(7, BLOCK + 8, 5 * BLOCK + 8, &guards.read());
        for b in 1..=5 {
            guards.write(b);
        }
        let (l, new) = snap.look(guards.read(), usize::MAX);
        // Blocks 1-3 the pass's copy 7 holds; 4 and 5 copy 9 does not.
        assert_eq!((l.late, l.backs, l.own), (2, 2, 3));
        assert!(new.iter().all(|b| b.1 == KIND_BACK));
        // An asking finds the own blocks written (by our copy-back): they
        // are followed again, not late; a title write after is late.
        guards.guard(1);
        snap.found([1u64].into_iter());
        assert_eq!(late(&snap, &guards).own, 2);
        assert_eq!(late(&snap, &guards).late, 2);
        guards.write(1);
        let l = late(&snap, &guards);
        assert_eq!((l.late, l.backs), (3, 2));
        // A block already late when the copy-back comes stays the title's.
        let (snap, ..) = take(&plan, &guards);
        guards.guard(6);
        snap.copied(9, 6 * BLOCK, 7 * BLOCK, &guards.read());
        guards.guard(6);
        snap.found([6u64].into_iter());
        snap.back(9, 6 * BLOCK, 7 * BLOCK, &guards.read());
        let l = late(&snap, &guards);
        assert_eq!((l.found >= 1, l.own, l.backs), (true, 0, 0));
    }

    #[test]
    fn a_heap_pass_written_after_is_late_for_a_later_submission() {
        let heap = 0x7700_0000;
        let plan = Arc::new(Plan::new([(7, 0, 4 * BLOCK)]));
        let guards = Guards::all(&plan);
        let (snap, ..) = Snap::take(heap, (10, 20, 5), plan.clone(), guards.read());
        let notes = Arc::new(HeapNotes::default());
        let p = |recorded| Pending { heap, recorded, listed: recorded + 10, programs: "a/b".into(), notes: notes.clone() };
        let lists = [p(10), p(11)];
        let refs: Vec<&Pending> = lists.iter().collect();
        // Nothing written: the submission's lists read current bytes (the
        // pass list's own submission is looked at so too).
        assert_eq!(look_at(&snap, &refs, &[], guards.read()).0.late, 0);
        guards.write(3);
        // A file read under way over block 0, not written yet.
        let (l, new) = look_at(&snap, &refs, &[(0, 100)], guards.read());
        assert_eq!((l.late, l.filling, new), (1, 1, vec![(3, KIND_TITLE)]));
        assert_eq!(programs_of(&refs), "a/b");
    }

    #[test]
    fn slots_nulled_by_title_writes_are_counted_until_made() {
        let n = HeapNotes::default();
        assert!(!n.note(100, 5, 1, false, false));
        n.note(100, 5, 2, true, false);
        assert!(n.note(100, 70, 3, false, true));
        n.note(100, 100, 4, false, false);
        assert_eq!(n.nulled.load(Ordering::Relaxed), 2);
        n.made(5);
        n.made(5);
        n.made(99);
        assert_eq!(n.nulled.load(Ordering::Relaxed), 1);
        assert!(n.is_set(70) && !n.is_set(5));
        assert_eq!(n.last_at.load(Ordering::Relaxed) as u32, 70);
        // Notes of a heap no slot was written in hold nothing.
        let empty = HeapNotes::default();
        empty.made(3);
        assert_eq!(empty.nulled.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn a_key_is_said_again_only_after_its_frames() {
        assert!(again(None, 10));
        assert!(!again(Some(10), 10));
        assert!(!again(Some(10), 10 + AGAIN_AFTER - 1));
        assert!(again(Some(10), 10 + AGAIN_AFTER));
        // A frame count that went back (a replay) says it.
        assert!(again(Some(10), 5));
    }

    /// The own time at the diner's sizes (a1, 2026-11-28: 4,313-4,577
    /// copies and 1.8-2.1 GB of picked spans; 31.8 submissions and up to 51
    /// picking lists a frame; ~3,700 guarded blocks copied and ~1,700
    /// askings a frame): one plan and snapshot, 32 looks (one per
    /// submission) with 32 blocks named, 4,000 copy hooks, 2,000 asking
    /// hooks and 500 copy-back hooks, printed. The bound asserted is loose
    /// (a test machine under load); the printed figure is the one reported.
    #[test]
    fn cost_at_the_diners_sizes() {
        let copies = 4_600u64;
        // Spans of ~460 KB spread over 64 GB, as the pools' copies lie.
        let spans: Vec<(u64, u64, u64)> =
            (0..copies).map(|i| (i + 1, 0x7_0000_0000 + i * 14 * MB, 0x7_0000_0000 + i * 14 * MB + 460 * 1024)).collect();
        let started = std::time::Instant::now();
        let plan = plan(0x6e0_0000, || spans.iter().copied());
        let guards = Guards::all(&plan);
        let (snap, followed, _) = take(&plan, &guards);
        let pass = started.elapsed();
        // The next frame's pass over the same spans: the plan is kept.
        let started = std::time::Instant::now();
        let again = super::plan(0x6e0_0000, || spans.iter().copied());
        let (_next, ..) = take(&again, &guards);
        let kept = started.elapsed();
        assert!(Arc::ptr_eq(&plan, &again));
        let started = std::time::Instant::now();
        let mut late = 0;
        let mut named = 0;
        for k in 0..32u64 {
            guards.write((spans[(k * 97 % copies) as usize].1) / BLOCK);
            let (l, new) = snap.look(guards.read(), NAMED_A_LOOK);
            late += l.late;
            named += runs_of(&plan, &new).len();
        }
        let looks = started.elapsed();
        let started = std::time::Instant::now();
        for k in 0..4_000u64 {
            let s = spans[(k * 31 % copies) as usize];
            snap.copied(s.0, s.1, s.1 + BLOCK, &guards.read());
        }
        for k in 0..2_000u64 {
            snap.found([spans[(k * 13 % copies) as usize].1 / BLOCK].into_iter());
        }
        for k in 0..500u64 {
            let s = spans[(k * 7 % copies) as usize];
            snap.back(s.0, s.1, s.1 + 4096, &guards.read());
        }
        let hooks = started.elapsed();
        println!(
            "geo_lag cost: {} words, {followed} blocks; plan and snapshot {:.3} ms (kept plan {:.3} ms), 32 looks \
             {:.3} ms ({named} runs named), 6,500 hooks {:.3} ms (late seen {late})",
            plan.words.len(),
            pass.as_secs_f64() * 1e3,
            kept.as_secs_f64() * 1e3,
            looks.as_secs_f64() * 1e3,
            hooks.as_secs_f64() * 1e3
        );
        assert!(late > 0);
        assert!(named > 0);
        assert!((kept + looks + hooks).as_millis() < 50);
    }
}
