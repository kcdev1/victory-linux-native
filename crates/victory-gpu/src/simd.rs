//! The copies' byte loops, thirty-two bytes at a time.
//!
//! `crate::shadow` walks a copy's bytes against its reference in a handful
//! of loops: where two stretches first and last differ, the runs of bytes
//! that differ, and the three merges that put what the card wrote into
//! title memory. The build is for any x86-64 processor, so the compiler
//! makes the merges sixteen bytes wide at best and leaves the searches to
//! eight bytes and the runs to one. Each loop has a second form here on
//! AVX2, taken when the processor has it (asked once, at run time). The
//! scalar forms are the loops as they were: the fallback, the ends of a
//! stretch that is not a multiple of the step, and what the tests hold the
//! AVX2 forms to, byte for byte.
//!
//! Always on; `VICTORY_SCALAR=1` forces the scalar forms. The frame-rate
//! line's block says how much went through the AVX2 forms ([`line`]). Both
//! forms leave the same bytes, and every call asks anew: the switch may
//! change during a run (`VICTORY_AB`, `crate::ab`).
//!
//! The idea is mandy's (d3d12/crates/leonida-gpu/src/shadow.rs, commit
//! 04d40581d: merge_piece, back_piece, changed_runs); written afresh for
//! our loops, which store every byte as the scalar ones do.

use std::sync::atomic::{AtomicU64, Ordering};

/// Calls of the merges and of [`changed_runs`] that took the AVX2 form
/// since [`line`] last took them, and the bytes they were given.
static BY_32: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// A stretch shorter than this goes to the scalar form at once (the
/// searches and the runs step by 64 bytes, the merges by 32).
#[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
const LEAST: usize = 64;

/// Whether the AVX2 forms are used: the processor has AVX2 and
/// `VICTORY_SCALAR=1` is not set. Read once, and said once in the log;
/// with `VICTORY_AB` naming `VICTORY_SCALAR`, the phase says instead of the
/// variable whether the scalar forms are forced.
#[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
fn avx2() -> bool {
    static ON: std::sync::OnceLock<(bool, bool)> = std::sync::OnceLock::new();
    static CHANGED: crate::ab::Switch = crate::ab::Switch::new("VICTORY_SCALAR");
    let (has, scalar) = *ON.get_or_init(|| {
        let scalar = std::env::var_os("VICTORY_SCALAR").is_some_and(|v| v == "1");
        let has = has_avx2();
        if scalar {
            tracing::info!("VICTORY_SCALAR=1: the copies' compares and merges run their scalar loops");
        } else if has {
            tracing::info!(
                "the copies' compares and merges run 32 bytes at a time (AVX2; VICTORY_SCALAR=1 forces the scalar loops)"
            );
        } else {
            tracing::info!("no AVX2 on this processor: the copies' compares and merges run their scalar loops");
        }
        (has, scalar)
    });
    has && !CHANGED.on(scalar)
}

#[cfg(target_arch = "x86_64")]
fn has_avx2() -> bool {
    std::arch::is_x86_feature_detected!("avx2")
}

#[cfg(not(target_arch = "x86_64"))]
fn has_avx2() -> bool {
    false
}

#[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
fn count(bytes: usize) {
    BY_32[0].fetch_add(1, Ordering::Relaxed);
    BY_32[1].fetch_add(bytes as u64, Ordering::Relaxed);
}

/// For the frame-rate line's block: what went through the AVX2 forms per
/// frame since the last one. Silent when nothing did (the scalar loops are
/// forced, or the processor has no AVX2: the line at the start says which).
pub(crate) fn line(frames: f64) {
    let [calls, bytes] = [0, 1].map(|i| BY_32[i].swap(0, Ordering::Relaxed) as f64 / frames);
    if calls > 0.0 {
        tracing::info!(
            "the copies' merges and searches for changed runs 32 bytes at a time per frame (AVX2; VICTORY_SCALAR=1 forces \
             the scalar loops): {calls:.0} over {:.2} MB",
            bytes / (1 << 20) as f64
        );
    }
}

/// Where `a` and `b` (of one length) first differ.
pub(crate) fn first_difference(a: &[u8], b: &[u8]) -> Option<usize> {
    #[cfg(target_arch = "x86_64")]
    if a.len().min(b.len()) >= LEAST && avx2() {
        // SAFETY: the processor has AVX2 (`avx2`).
        return unsafe { by_32::first_difference(a, b) };
    }
    first_difference_scalar(a, b)
}

/// [`first_difference`], compared eight bytes at a time.
fn first_difference_scalar(a: &[u8], b: &[u8]) -> Option<usize> {
    let whole = a.len().min(b.len()) / 8 * 8;
    let from = a[..whole]
        .as_chunks::<8>().0.iter()
        .zip(b[..whole].chunks_exact(8))
        .position(|(x, y)| x != y)
        .map_or(whole, |word| word * 8);
    a[from..].iter().zip(&b[from..]).position(|(x, y)| x != y).map(|i| from + i)
}

/// Where `a` and `b` (of one length) last differ.
pub(crate) fn last_difference(a: &[u8], b: &[u8]) -> Option<usize> {
    #[cfg(target_arch = "x86_64")]
    if a.len().min(b.len()) >= LEAST && avx2() {
        // SAFETY: the processor has AVX2 (`avx2`).
        return unsafe { by_32::last_difference(a, b) };
    }
    last_difference_scalar(a, b)
}

/// [`last_difference`], compared eight bytes at a time.
fn last_difference_scalar(a: &[u8], b: &[u8]) -> Option<usize> {
    let whole = a.len().min(b.len()) / 8 * 8;
    if let Some(i) = a[whole..].iter().zip(&b[whole..]).rposition(|(x, y)| x != y) {
        return Some(whole + i);
    }
    let word = a[..whole]
        .as_chunks::<8>().0.iter()
        .zip(b[..whole].chunks_exact(8))
        .rposition(|(x, y)| x != y)?
        * 8;
    a[word..word + 8]
        .iter()
        .zip(&b[word..word + 8])
        .rposition(|(x, y)| x != y)
        .map(|i| word + i)
}

/// The runs of bytes where `now` differs from `was` (of one length), as
/// (offset, bytes) in order: every differing byte is in a run and no equal
/// byte is.
pub(crate) fn changed_runs(now: &[u8], was: &[u8]) -> Vec<(usize, usize)> {
    #[cfg(target_arch = "x86_64")]
    if now.len().min(was.len()) >= LEAST && avx2() {
        count(now.len().min(was.len()));
        // SAFETY: the processor has AVX2 (`avx2`).
        return unsafe { by_32::changed_runs(now, was) };
    }
    changed_runs_scalar(now, was)
}

/// [`changed_runs`], byte by byte where bytes differ.
fn changed_runs_scalar(now: &[u8], was: &[u8]) -> Vec<(usize, usize)> {
    let n = now.len().min(was.len());
    let mut runs = Vec::new();
    let mut i = 0;
    while i < n {
        // Equal bytes, eight at a time while they last.
        while i + 8 <= n && now[i..i + 8] == was[i..i + 8] {
            i += 8;
        }
        while i < n && now[i] == was[i] {
            i += 1;
        }
        if i >= n {
            break;
        }
        let first = i;
        while i < n && now[i] != was[i] {
            i += 1;
        }
        runs.push((first, i - first));
    }
    runs
}

/// The relay's merge of a stretch of a copy (`crate::shadow::merge_piece`
/// says what the three are): every byte the card changed (`now` differs
/// from `held`) goes into `title` and into `held`; every other byte of
/// both stays as it is. Whether `title` changed.
pub(crate) fn merge_piece(now: &[u8], held: &mut [u8], title: &mut [u8]) -> bool {
    #[cfg(target_arch = "x86_64")]
    if now.len().min(held.len()).min(title.len()) >= LEAST && avx2() {
        count(now.len().min(held.len()).min(title.len()));
        // SAFETY: the processor has AVX2 (`avx2`).
        return unsafe { by_32::merge_piece(now, held, title) };
    }
    merge_piece_scalar(now, held, title)
}

/// [`merge_piece`], without a branch.
fn merge_piece_scalar(now: &[u8], held: &mut [u8], title: &mut [u8]) -> bool {
    let mut differs = 0u8;
    for ((n, h), t) in now.iter().zip(held.iter_mut()).zip(title.iter_mut()) {
        let wrote = if *n != *h { 0xffu8 } else { 0 };
        let merged = (*t & !wrote) | (*n & wrote);
        differs |= merged ^ *t;
        *t = merged;
        *h = (*h & !wrote) | (*n & wrote);
    }
    differs != 0
}

/// The merge of a waited-for submission into a copy in the PC's memory
/// (`Shadow::copy_back_with`): `host` is the copy, `old` its bytes before
/// the submission, `title` title memory as just read. Title memory with
/// the card's bytes put in (those of `host` that are not what `old`
/// holds); the copy takes the result, so the title's bytes elsewhere.
/// Whether `title` changed.
pub(crate) fn back_piece(title: &mut [u8], host: &mut [u8], old: &[u8]) -> bool {
    #[cfg(target_arch = "x86_64")]
    if title.len().min(host.len()).min(old.len()) >= LEAST && avx2() {
        count(title.len().min(host.len()).min(old.len()));
        // SAFETY: the processor has AVX2 (`avx2`).
        return unsafe { by_32::back_piece(title, host, old) };
    }
    back_piece_scalar(title, host, old)
}

/// [`back_piece`], without a branch, so that the loop runs many bytes at
/// a time: the card's byte where the copy's byte is not what it was before
/// the submission, else the title's. (With the two searches before it this
/// was 44 ms a frame for 970 pieces.)
fn back_piece_scalar(title: &mut [u8], host: &mut [u8], old: &[u8]) -> bool {
    let mut differs = 0u8;
    for ((t, h), o) in title.iter_mut().zip(host.iter_mut()).zip(old) {
        let gpu = if *h != *o { 0xffu8 } else { 0 };
        let merged = (*t & !gpu) | (*h & gpu);
        differs |= merged ^ *t;
        *t = merged;
        *h = merged;
    }
    differs != 0
}

/// The merge of a copy in the card's memory (`Shadow::card_merge`): `gpu`
/// is what the card's side holds, `old` the CPU's side (what the card's
/// side held when the shaders started), `title` title memory as just
/// read. As [`back_piece`], with the CPU's side taking the result.
/// Whether `title` changed.
pub(crate) fn card_piece(title: &mut [u8], gpu: &[u8], old: &mut [u8]) -> bool {
    #[cfg(target_arch = "x86_64")]
    if title.len().min(gpu.len()).min(old.len()) >= LEAST && avx2() {
        count(title.len().min(gpu.len()).min(old.len()));
        // SAFETY: the processor has AVX2 (`avx2`).
        return unsafe { by_32::card_piece(title, gpu, old) };
    }
    card_piece_scalar(title, gpu, old)
}

/// [`card_piece`], without a branch.
fn card_piece_scalar(title: &mut [u8], gpu: &[u8], old: &mut [u8]) -> bool {
    let mut differs = 0u8;
    for ((t, g), o) in title.iter_mut().zip(gpu).zip(old.iter_mut()) {
        let wrote = if *g != *o { 0xffu8 } else { 0 };
        let merged = (*t & !wrote) | (*g & wrote);
        differs |= merged ^ *t;
        *t = merged;
        *o = merged;
    }
    differs != 0
}

/// The AVX2 forms. Each walks whole steps and hands what is left at the
/// end to its scalar form; each stores exactly the bytes its scalar form
/// stores, with the same values.
#[cfg(target_arch = "x86_64")]
mod by_32 {
    use std::arch::x86_64::{
        __m256i, _mm256_blendv_epi8, _mm256_cmpeq_epi8, _mm256_loadu_si256, _mm256_movemask_epi8, _mm256_or_si256,
        _mm256_setzero_si256, _mm256_storeu_si256, _mm256_testz_si256, _mm256_xor_si256,
    };

    /// A bit for each of the 32 bytes from `i` on: set where `a` and `b`
    /// hold the same byte.
    ///
    /// # Safety
    /// AVX2, and 32 bytes from `i` on inside both.
    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn equal_32(a: &[u8], b: &[u8], i: usize) -> u32 {
        debug_assert!(i + 32 <= a.len().min(b.len()));
        // SAFETY: the caller's.
        unsafe {
            let x = _mm256_loadu_si256(a.as_ptr().add(i).cast());
            let y = _mm256_loadu_si256(b.as_ptr().add(i).cast());
            _mm256_movemask_epi8(_mm256_cmpeq_epi8(x, y)) as u32
        }
    }

    /// As [`equal_32`], for the 64 bytes from `i` on, the first byte the
    /// lowest bit.
    ///
    /// # Safety
    /// AVX2, and 64 bytes from `i` on inside both.
    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn equal_64(a: &[u8], b: &[u8], i: usize) -> u64 {
        // SAFETY: the caller's.
        unsafe { u64::from(equal_32(a, b, i)) | u64::from(equal_32(a, b, i + 32)) << 32 }
    }

    /// # Safety
    /// AVX2.
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn first_difference(a: &[u8], b: &[u8]) -> Option<usize> {
        let n = a.len().min(b.len());
        let mut i = 0;
        while i + 64 <= n {
            // SAFETY: 64 bytes from `i` on are inside both.
            let equal = unsafe { equal_64(a, b, i) };
            if equal != u64::MAX {
                return Some(i + (!equal).trailing_zeros() as usize);
            }
            i += 64;
        }
        super::first_difference_scalar(&a[i..n], &b[i..n]).map(|at| i + at)
    }

    /// # Safety
    /// AVX2.
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn last_difference(a: &[u8], b: &[u8]) -> Option<usize> {
        let mut end = a.len().min(b.len());
        while end >= 64 {
            // SAFETY: the 64 bytes before `end` are inside both.
            let equal = unsafe { equal_64(a, b, end - 64) };
            if equal != u64::MAX {
                return Some(end - 1 - (!equal).leading_zeros() as usize);
            }
            end -= 64;
        }
        super::last_difference_scalar(&a[..end], &b[..end])
    }

    /// # Safety
    /// AVX2.
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn changed_runs(now: &[u8], was: &[u8]) -> Vec<(usize, usize)> {
        let n = now.len().min(was.len());
        let mut runs = Vec::new();
        // Whether the byte before `i` differs, and where its run began.
        let (mut inside, mut began) = (false, 0);
        let mut i = 0;
        while i + 64 <= n {
            // SAFETY: 64 bytes from `i` on are inside both.
            let differ = !unsafe { equal_64(now, was, i) };
            // A bit where a byte is not as the byte before it: a run
            // begins or ends there. None in 64 equal bytes outside a run,
            // and none in 64 differing bytes inside one.
            let mut turns = differ ^ ((differ << 1) | u64::from(inside));
            while turns != 0 {
                let at = i + turns.trailing_zeros() as usize;
                if inside {
                    runs.push((began, at - began));
                } else {
                    began = at;
                }
                inside = !inside;
                turns &= turns - 1;
            }
            i += 64;
        }
        while i < n {
            if (now[i] != was[i]) != inside {
                if inside {
                    runs.push((began, i - began));
                } else {
                    began = i;
                }
                inside = !inside;
            }
            i += 1;
        }
        if inside {
            runs.push((began, n - began));
        }
        runs
    }

    /// # Safety
    /// AVX2.
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn merge_piece(now: &[u8], held: &mut [u8], title: &mut [u8]) -> bool {
        let n = now.len().min(held.len()).min(title.len());
        let mut differs = _mm256_setzero_si256();
        let mut i = 0;
        while i + 32 <= n {
            // SAFETY: 32 bytes from `i` on are inside all three.
            unsafe {
                let card = _mm256_loadu_si256(now.as_ptr().add(i).cast());
                let was = _mm256_loadu_si256(held.as_ptr().add(i).cast());
                let t = _mm256_loadu_si256(title.as_ptr().add(i).cast());
                // The title's byte where the card's is what was held, else
                // the card's.
                let merged = _mm256_blendv_epi8(card, t, _mm256_cmpeq_epi8(card, was));
                differs = _mm256_or_si256(differs, _mm256_xor_si256(merged, t));
                _mm256_storeu_si256(title.as_mut_ptr().add(i).cast(), merged);
                // What is held takes the card's byte where they differ,
                // and is the card's byte already where they do not.
                _mm256_storeu_si256(held.as_mut_ptr().add(i).cast(), card);
            }
            i += 32;
        }
        let rest = super::merge_piece_scalar(&now[i..n], &mut held[i..n], &mut title[i..n]);
        _mm256_testz_si256(differs, differs) == 0 || rest
    }

    /// The whole steps of [`super::back_piece`] and [`super::card_piece`]:
    /// for each byte, the card's (`card`) where it is not what `was`
    /// holds, else the title's, into `title` and into `out`. The bytes
    /// done (a multiple of 32, fewer than 32 short of `n`) and whether
    /// `title` changed in them.
    ///
    /// # Safety
    /// AVX2; `n` bytes at each pointer; `title` apart from the others;
    /// `out` is `card`, or `was`, or apart from all (each step is read
    /// whole before it is stored).
    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn settle(card: *const u8, was: *const u8, title: *mut u8, out: *mut u8, n: usize) -> (usize, bool) {
        let mut differs = _mm256_setzero_si256();
        let mut i = 0;
        while i + 32 <= n {
            // SAFETY: 32 bytes from `i` on are inside all (the caller's).
            unsafe {
                let c = _mm256_loadu_si256(card.add(i).cast());
                let w = _mm256_loadu_si256(was.add(i).cast());
                let t = _mm256_loadu_si256(title.add(i).cast::<__m256i>());
                let merged = _mm256_blendv_epi8(c, t, _mm256_cmpeq_epi8(c, w));
                differs = _mm256_or_si256(differs, _mm256_xor_si256(merged, t));
                _mm256_storeu_si256(title.add(i).cast(), merged);
                _mm256_storeu_si256(out.add(i).cast(), merged);
            }
            i += 32;
        }
        (i, _mm256_testz_si256(differs, differs) == 0)
    }

    /// # Safety
    /// AVX2.
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn back_piece(title: &mut [u8], host: &mut [u8], old: &[u8]) -> bool {
        let n = title.len().min(host.len()).min(old.len());
        let copy = host.as_mut_ptr();
        // SAFETY: `n` bytes are inside each; the copy is read and takes
        // the result.
        let (i, differs) = unsafe { settle(copy, old.as_ptr(), title.as_mut_ptr(), copy, n) };
        let rest = super::back_piece_scalar(&mut title[i..n], &mut host[i..n], &old[i..n]);
        differs || rest
    }

    /// # Safety
    /// AVX2.
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn card_piece(title: &mut [u8], gpu: &[u8], old: &mut [u8]) -> bool {
        let n = title.len().min(gpu.len()).min(old.len());
        let cpu = old.as_mut_ptr();
        // SAFETY: `n` bytes are inside each; the CPU's side is read and
        // takes the result.
        let (i, differs) = unsafe { settle(gpu.as_ptr(), cpu, title.as_mut_ptr(), cpu, n) };
        let rest = super::card_piece_scalar(&mut title[i..n], &gpu[i..n], &mut old[i..n]);
        differs || rest
    }
}

#[cfg(all(test, target_arch = "x86_64"))]
mod tests {
    use super::*;

    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        }

        fn below(&mut self, n: usize) -> usize {
            (self.next() % n as u64) as usize
        }
    }

    /// How the bytes of a case differ from one another.
    #[derive(Clone, Copy, Debug)]
    enum Kind {
        /// All three the same.
        Same,
        /// Every byte of each its own.
        Random,
        /// Bytes of a few values, so that many are equal by chance.
        Few,
        /// The same but for a handful of single bytes.
        Sparse,
        /// The same but for runs of one to three bytes every few bytes
        /// (numbers whose low bytes move: the cell scene's title).
        LowBytes,
        /// The same but for long runs.
        Long,
        /// Every byte differs.
        All,
    }

    const KINDS: [Kind; 7] = [Kind::Same, Kind::Random, Kind::Few, Kind::Sparse, Kind::LowBytes, Kind::Long, Kind::All];

    /// `base` with bytes changed after `kind`.
    fn changed(rng: &mut Rng, base: &[u8], kind: Kind) -> Vec<u8> {
        let n = base.len();
        let mut v = base.to_vec();
        let other = |rng: &mut Rng, b: u8| b.wrapping_add(1 + rng.below(255) as u8);
        match kind {
            Kind::Same => {}
            Kind::Random => v.iter_mut().for_each(|b| *b = rng.next() as u8),
            Kind::Few => v.iter_mut().for_each(|b| *b = rng.below(3) as u8),
            Kind::Sparse => {
                for _ in 0..(n / 40 + 1).min(n) {
                    let at = rng.below(n);
                    v[at] = other(rng, v[at]);
                }
            }
            Kind::LowBytes => {
                let mut at = rng.below(4);
                while at < n {
                    let run = 1 + rng.below(3);
                    for b in &mut v[at..(at + run).min(n)] {
                        *b = other(rng, *b);
                    }
                    at += run + 1 + rng.below(5);
                }
            }
            Kind::Long => {
                let mut at = rng.below(70);
                while at < n {
                    let run = 1 + rng.below(150);
                    for b in &mut v[at..(at + run).min(n)] {
                        *b = other(rng, *b);
                    }
                    at += run + 1 + rng.below(150);
                }
            }
            Kind::All => v.iter_mut().for_each(|b| *b = other(rng, *b)),
        }
        v
    }

    /// A stretch of `n` bytes that begins `skew` bytes into its
    /// allocation and has 40 bytes after it, all of them `bytes` and the
    /// pad around them: so that stretches begin at every place of a
    /// 32-byte line, and a store outside a stretch shows.
    struct Placed {
        all: Vec<u8>,
        skew: usize,
        n: usize,
    }

    const PAD: u8 = 0xa5;

    impl Placed {
        fn new(bytes: &[u8], skew: usize) -> Placed {
            let mut all = vec![PAD; skew + bytes.len() + 40];
            all[skew..skew + bytes.len()].copy_from_slice(bytes);
            Placed { all, skew, n: bytes.len() }
        }

        fn get(&self) -> &[u8] {
            &self.all[self.skew..self.skew + self.n]
        }

        fn get_mut(&mut self) -> &mut [u8] {
            &mut self.all[self.skew..self.skew + self.n]
        }
    }

    /// The three stretches of a case (`n` bytes each): one base, and two
    /// changed from it after `kinds`.
    fn case(rng: &mut Rng, n: usize, kinds: (Kind, Kind)) -> [Vec<u8>; 3] {
        let base: Vec<u8> = match kinds.0 {
            Kind::Few => (0..n).map(|_| rng.below(3) as u8).collect(),
            _ => (0..n).map(|_| rng.next() as u8).collect(),
        };
        let second = changed(rng, &base, kinds.0);
        let third = changed(rng, &base, kinds.1);
        [base, second, third]
    }

    /// Every form on one case, AVX2 against scalar: what they return, and
    /// every byte of every allocation after (the stretches and the pad).
    /// `skews` are where the three stretches begin in their allocations.
    fn check(a: &[u8], b: &[u8], c: &[u8], skews: [usize; 3], what: &str) {
        let placed = || (Placed::new(a, skews[0]), Placed::new(b, skews[1]), Placed::new(c, skews[2]));
        // SAFETY (each `unsafe` below): the test is not run without AVX2
        // (`have`).
        // The searches and the runs read only.
        let (x, y, _) = placed();
        assert_eq!(unsafe { by_32::first_difference(x.get(), y.get()) }, first_difference_scalar(a, b), "first {what}");
        assert_eq!(unsafe { by_32::last_difference(x.get(), y.get()) }, last_difference_scalar(a, b), "last {what}");
        let runs = unsafe { by_32::changed_runs(x.get(), y.get()) };
        assert_eq!(runs, changed_runs_scalar(a, b), "runs {what}");
        // The runs are what the definition says, whoever found them.
        let mut differs = vec![false; a.len()];
        let mut after = 0;
        for &(at, len) in &runs {
            assert!(len > 0 && (at > after || (at == 0 && after == 0)), "runs apart and in order {what}");
            differs[at..at + len].fill(true);
            after = at + len;
        }
        assert!((0..a.len()).all(|i| differs[i] == (a[i] != b[i])), "runs hold the differing bytes only {what}");

        // The relay's merge: `a` is the card now, `b` what is held, `c`
        // the title.
        let (now, mut held, mut title) = placed();
        let (now_s, mut held_s, mut title_s) = placed();
        let wide = unsafe { by_32::merge_piece(now.get(), held.get_mut(), title.get_mut()) };
        let scalar = merge_piece_scalar(now_s.get(), held_s.get_mut(), title_s.get_mut());
        assert_eq!(wide, scalar, "merge_piece {what}");
        assert!(now.all == now_s.all && held.all == held_s.all && title.all == title_s.all, "merge_piece bytes {what}");

        // The waited-for merge: `a` is the copy, `b` its bytes before,
        // `c` the title.
        let (mut host, old, mut title) = placed();
        let (mut host_s, old_s, mut title_s) = placed();
        let wide = unsafe { by_32::back_piece(title.get_mut(), host.get_mut(), old.get()) };
        let scalar = back_piece_scalar(title_s.get_mut(), host_s.get_mut(), old_s.get());
        assert_eq!(wide, scalar, "back_piece {what}");
        assert!(host.all == host_s.all && old.all == old_s.all && title.all == title_s.all, "back_piece bytes {what}");

        // The card copy's merge: `a` is the card's side, `b` the CPU's,
        // `c` the title.
        let (gpu, mut old, mut title) = placed();
        let (gpu_s, mut old_s, mut title_s) = placed();
        let wide = unsafe { by_32::card_piece(title.get_mut(), gpu.get(), old.get_mut()) };
        let scalar = card_piece_scalar(title_s.get_mut(), gpu_s.get(), old_s.get_mut());
        assert_eq!(wide, scalar, "card_piece {what}");
        assert!(gpu.all == gpu_s.all && old.all == old_s.all && title.all == title_s.all, "card_piece bytes {what}");
    }

    fn have() -> bool {
        let have = has_avx2();
        if !have {
            eprintln!("no AVX2 on this processor: the AVX2 forms are not tested");
        }
        have
    }

    /// Every length from 0 to 300, each stretch beginning at every place
    /// of a 32-byte line, every kind of difference: the AVX2 forms return
    /// and store what the scalar forms do.
    #[test]
    fn the_avx2_forms_are_the_scalar_forms_at_every_length_and_place() {
        if !have() {
            return;
        }
        let mut rng = Rng(0x5eed_0001);
        for n in 0..=300 {
            for place in 0..32 {
                // The three stretches at places of their own, each going
                // through all 32.
                let skews = [place, (place * 7 + 3) % 32, (place * 13 + 5) % 32];
                let kinds = (KINDS[rng.below(KINDS.len())], KINDS[rng.below(KINDS.len())]);
                let [a, b, c] = case(&mut rng, n, kinds);
                check(&a, &b, &c, skews, &format!("n {n} place {place} {kinds:?}"));
            }
            // Every pair of kinds at this length.
            for first in KINDS {
                for second in KINDS {
                    let [a, b, c] = case(&mut rng, n, (first, second));
                    check(&a, &b, &c, [n % 32, (n * 5 + 1) % 32, (n * 11 + 2) % 32], &format!("n {n} {first:?} {second:?}"));
                }
            }
        }
    }

    /// One byte differing, at every offset, at every length around the
    /// steps: the searches name it and the runs are that byte.
    #[test]
    fn one_differing_byte_is_found_wherever_it_is() {
        if !have() {
            return;
        }
        for n in [1usize, 31, 32, 33, 63, 64, 65, 95, 96, 127, 128, 129, 191, 192, 193, 255, 256, 257, 300] {
            let a: Vec<u8> = (0..n).map(|i| (i * 31 + 7) as u8).collect();
            for at in 0..n {
                let mut b = a.clone();
                b[at] ^= 0x80;
                // SAFETY: not run without AVX2 (`have`).
                unsafe {
                    assert_eq!(by_32::first_difference(&a, &b), Some(at), "{n} {at}");
                    assert_eq!(by_32::last_difference(&a, &b), Some(at), "{n} {at}");
                    assert_eq!(by_32::changed_runs(&a, &b), vec![(at, 1)], "{n} {at}");
                }
                check(&a, &b, &a, [at % 32, 0, (n + at) % 32], &format!("one byte: n {n} at {at}"));
            }
        }
    }

    /// Big stretches (a page, a 64 KiB piece, ragged megabytes), every
    /// kind of difference.
    #[test]
    fn the_avx2_forms_are_the_scalar_forms_on_big_stretches() {
        if !have() {
            return;
        }
        let mut rng = Rng(0x5eed_0002);
        for n in [4096usize, 4097, 65_536, 65_536 + 17, (1 << 20) + 5, (3 << 20) - 33] {
            for first in KINDS {
                let second = KINDS[rng.below(KINDS.len())];
                let [a, b, c] = case(&mut rng, n, (first, second));
                let skews = [rng.below(32), rng.below(32), rng.below(32)];
                check(&a, &b, &c, skews, &format!("n {n} {first:?} {second:?}"));
            }
        }
    }

    /// Stretches of different lengths: each form takes the shortest, as
    /// the scalar one does.
    #[test]
    fn unequal_lengths_take_the_shortest() {
        if !have() {
            return;
        }
        let mut rng = Rng(0x5eed_0003);
        for _ in 0..2000 {
            let [n0, n1, n2] = [0, 1, 2].map(|_| rng.below(301));
            let longest = n0.max(n1).max(n2);
            let kinds = (KINDS[rng.below(KINDS.len())], KINDS[rng.below(KINDS.len())]);
            let [a, b, c] = case(&mut rng, longest, kinds);
            let (a, b, c) = (&a[..n0], &b[..n1], &c[..n2]);
            // SAFETY: not run without AVX2 (`have`).
            unsafe {
                assert_eq!(by_32::first_difference(a, b), first_difference_scalar(a, b));
                assert_eq!(by_32::last_difference(a, b), last_difference_scalar(a, b));
                assert_eq!(by_32::changed_runs(a, b), changed_runs_scalar(a, b));
                let (mut h, mut t, mut hs, mut ts) = (b.to_vec(), c.to_vec(), b.to_vec(), c.to_vec());
                assert_eq!(by_32::merge_piece(a, &mut h, &mut t), merge_piece_scalar(a, &mut hs, &mut ts));
                assert!(h == hs && t == ts);
                let (mut h, mut t, mut hs, mut ts) = (a.to_vec(), c.to_vec(), a.to_vec(), c.to_vec());
                assert_eq!(by_32::back_piece(&mut t, &mut h, b), back_piece_scalar(&mut ts, &mut hs, b));
                assert!(h == hs && t == ts);
                let (mut o, mut t, mut os, mut ts) = (b.to_vec(), c.to_vec(), b.to_vec(), c.to_vec());
                assert_eq!(by_32::card_piece(&mut t, a, &mut o), card_piece_scalar(&mut ts, a, &mut os));
                assert!(o == os && t == ts);
            }
        }
    }

    /// The forms `crate::shadow` calls (whichever this run takes) are the
    /// scalar forms too.
    #[test]
    fn the_forms_called_are_the_scalar_forms() {
        let mut rng = Rng(0x5eed_0004);
        for n in [0usize, 1, 31, 32, 33, 100, 4096, 65_536 + 3] {
            for first in KINDS {
                let second = KINDS[rng.below(KINDS.len())];
                let [a, b, c] = case(&mut rng, n, (first, second));
                assert_eq!(first_difference(&a, &b), first_difference_scalar(&a, &b));
                assert_eq!(last_difference(&a, &b), last_difference_scalar(&a, &b));
                assert_eq!(changed_runs(&a, &b), changed_runs_scalar(&a, &b));
                let (mut h, mut t, mut hs, mut ts) = (b.clone(), c.clone(), b.clone(), c.clone());
                assert_eq!(merge_piece(&a, &mut h, &mut t), merge_piece_scalar(&a, &mut hs, &mut ts));
                assert!(h == hs && t == ts);
                let (mut h, mut t, mut hs, mut ts) = (a.clone(), c.clone(), a.clone(), c.clone());
                assert_eq!(back_piece(&mut t, &mut h, &b), back_piece_scalar(&mut ts, &mut hs, &b));
                assert!(h == hs && t == ts);
                let (mut o, mut t, mut os, mut ts) = (b.clone(), c.clone(), b.clone(), c.clone());
                assert_eq!(card_piece(&mut t, &a, &mut o), card_piece_scalar(&mut ts, &a, &mut os));
                assert!(o == os && t == ts);
            }
        }
    }

    /// Times each loop in both forms (not a test of anything: run it with
    /// `cargo test --release -p victory-gpu simd::tests::timings -- --ignored --nocapture`).
    /// 64 KiB pieces, as the copies are cut; one piece at a time stays in
    /// the processor's cache, 1,024 pieces (64 MB a stretch) do not.
    #[test]
    #[ignore = "a benchmark: run it alone, in release"]
    fn timings() {
        if !have() {
            return;
        }
        const PIECE: usize = 64 << 10;
        let mut rng = Rng(0x5eed_0005);
        // Best of several rounds, in ns for each KiB walked.
        let time = |bytes: usize, f: &mut dyn FnMut()| -> f64 {
            let mut best = f64::MAX;
            for _ in 0..7 {
                let start = std::time::Instant::now();
                f();
                best = best.min(start.elapsed().as_nanos() as f64);
            }
            best / (bytes as f64 / 1024.0)
        };
        let line = |what: &str, scalar: f64, wide: f64| {
            // Also as ms for 64 MB (1,024 pieces), which is easier to
            // hold against a frame.
            println!(
                "{what:<58} scalar {scalar:7.1} ns/KiB ({:6.2} ms per 64 MB)  AVX2 {wide:7.1} ns/KiB ({:6.2} ms per 64 MB)  x{:.2}",
                scalar * 65_536.0 / 1e6,
                wide * 65_536.0 / 1e6,
                scalar / wide
            );
        };
        for (pieces, rounds, where_) in [(1usize, 400usize, "one piece, in cache"), (1024, 1, "1,024 pieces, 64 MB a stretch")] {
            let n = pieces * PIECE;
            println!("--- {where_} ---");
            for kind in [Kind::Same, Kind::Sparse, Kind::LowBytes, Kind::Long, Kind::Random] {
                let [a, b, c] = case(&mut rng, n, (kind, Kind::Sparse));
                let walked = n * rounds;
                // The runs between two stretches: the title against a
                // copy's CPU side.
                let count = changed_runs_scalar(&a, &b).len() / pieces;
                let scalar = time(walked, &mut || {
                    for _ in 0..rounds {
                        for p in 0..pieces {
                            let at = p * PIECE..(p + 1) * PIECE;
                            std::hint::black_box(changed_runs_scalar(std::hint::black_box(&a[at.clone()]), &b[at]));
                        }
                    }
                });
                let wide = time(walked, &mut || {
                    for _ in 0..rounds {
                        for p in 0..pieces {
                            let at = p * PIECE..(p + 1) * PIECE;
                            // SAFETY: not run without AVX2 (`have`).
                            std::hint::black_box(unsafe { by_32::changed_runs(std::hint::black_box(&a[at.clone()]), &b[at]) });
                        }
                    }
                });
                line(&format!("changed_runs {kind:?} ({count} runs a piece)"), scalar, wide);

                // The merges do the same work whatever the bytes are (no
                // branch): the stretches are left as the first round
                // leaves them.
                let (mut h, mut t) = (b.clone(), c.clone());
                let scalar = time(walked, &mut || {
                    for _ in 0..rounds {
                        for p in 0..pieces {
                            let at = p * PIECE..(p + 1) * PIECE;
                            std::hint::black_box(merge_piece_scalar(
                                std::hint::black_box(&a[at.clone()]),
                                &mut h[at.clone()],
                                &mut t[at],
                            ));
                        }
                    }
                });
                let (mut h, mut t) = (b.clone(), c.clone());
                let wide = time(walked, &mut || {
                    for _ in 0..rounds {
                        for p in 0..pieces {
                            let at = p * PIECE..(p + 1) * PIECE;
                            // SAFETY: not run without AVX2 (`have`).
                            std::hint::black_box(unsafe {
                                by_32::merge_piece(std::hint::black_box(&a[at.clone()]), &mut h[at.clone()], &mut t[at])
                            });
                        }
                    }
                });
                line(&format!("merge_piece {kind:?}"), scalar, wide);

                let (mut h, mut t) = (a.clone(), c.clone());
                let scalar = time(walked, &mut || {
                    for _ in 0..rounds {
                        for p in 0..pieces {
                            let at = p * PIECE..(p + 1) * PIECE;
                            std::hint::black_box(back_piece_scalar(
                                &mut t[at.clone()],
                                &mut h[at.clone()],
                                std::hint::black_box(&b[at]),
                            ));
                        }
                    }
                });
                let (mut h, mut t) = (a.clone(), c.clone());
                let wide = time(walked, &mut || {
                    for _ in 0..rounds {
                        for p in 0..pieces {
                            let at = p * PIECE..(p + 1) * PIECE;
                            // SAFETY: not run without AVX2 (`have`).
                            std::hint::black_box(unsafe {
                                by_32::back_piece(&mut t[at.clone()], &mut h[at.clone()], std::hint::black_box(&b[at]))
                            });
                        }
                    }
                });
                line(&format!("back_piece {kind:?}"), scalar, wide);

                let (mut o, mut t) = (b.clone(), c.clone());
                let scalar = time(walked, &mut || {
                    for _ in 0..rounds {
                        for p in 0..pieces {
                            let at = p * PIECE..(p + 1) * PIECE;
                            std::hint::black_box(card_piece_scalar(
                                &mut t[at.clone()],
                                std::hint::black_box(&a[at.clone()]),
                                &mut o[at],
                            ));
                        }
                    }
                });
                let (mut o, mut t) = (b.clone(), c.clone());
                let wide = time(walked, &mut || {
                    for _ in 0..rounds {
                        for p in 0..pieces {
                            let at = p * PIECE..(p + 1) * PIECE;
                            // SAFETY: not run without AVX2 (`have`).
                            std::hint::black_box(unsafe {
                                by_32::card_piece(&mut t[at.clone()], std::hint::black_box(&a[at.clone()]), &mut o[at])
                            });
                        }
                    }
                });
                line(&format!("card_piece {kind:?}"), scalar, wide);
            }
            // The searches walk a whole piece when its one differing byte
            // is at the far end.
            let a: Vec<u8> = (0..n).map(|_| rng.next() as u8).collect();
            let (mut first, mut last) = (a.clone(), a.clone());
            for p in 0..pieces {
                first[(p + 1) * PIECE - 1] ^= 1;
                last[p * PIECE] ^= 1;
            }
            let walked = n * rounds;
            let scalar = time(walked, &mut || {
                for _ in 0..rounds {
                    for p in 0..pieces {
                        let at = p * PIECE..(p + 1) * PIECE;
                        std::hint::black_box(first_difference_scalar(std::hint::black_box(&a[at.clone()]), &first[at]));
                    }
                }
            });
            let wide = time(walked, &mut || {
                for _ in 0..rounds {
                    for p in 0..pieces {
                        let at = p * PIECE..(p + 1) * PIECE;
                        // SAFETY: not run without AVX2 (`have`).
                        std::hint::black_box(unsafe { by_32::first_difference(std::hint::black_box(&a[at.clone()]), &first[at]) });
                    }
                }
            });
            line("first_difference, the last byte of a piece", scalar, wide);
            let scalar = time(walked, &mut || {
                for _ in 0..rounds {
                    for p in 0..pieces {
                        let at = p * PIECE..(p + 1) * PIECE;
                        std::hint::black_box(last_difference_scalar(std::hint::black_box(&a[at.clone()]), &last[at]));
                    }
                }
            });
            let wide = time(walked, &mut || {
                for _ in 0..rounds {
                    for p in 0..pieces {
                        let at = p * PIECE..(p + 1) * PIECE;
                        // SAFETY: not run without AVX2 (`have`).
                        std::hint::black_box(unsafe { by_32::last_difference(std::hint::black_box(&a[at.clone()]), &last[at]) });
                    }
                }
            });
            line("last_difference, the first byte of a piece", scalar, wide);
        }
    }
}
