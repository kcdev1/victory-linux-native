//! Title memory in a capture (`docs/replay.md`, "Memory: by use"): what the
//! replay will hold in each page, which pages a read records, and the
//! address ranges a replay reserves. No title memory is touched here: the
//! recorder reads the pages and hands their bytes in.
// What only the replayer asks is Linux only.
#![cfg_attr(windows, allow(dead_code))]

use std::collections::{BTreeMap, HashMap};

use super::format::Hash;

/// The unit recorded: the kernel's page.
pub(crate) const PAGE: u64 = 4096;

/// How title memory was met.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Use {
    /// Read now: recorded if it differs from what the replay holds.
    Read,
    /// Taken from a copy VIctory made earlier: recorded once.
    Seen,
    /// Written by VIctory, which the replay does too: not recorded.
    Wrote,
}

/// What a page needs in the stream.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Emit {
    /// Its bytes, by hash (stored with the hash if new).
    Page(Hash),
    /// Not readable now: zeros in the replay.
    Zero,
}

/// What the replay holds of a page that could not be read.
const UNREADABLE: Hash = [0xff; 32];

/// Per page, what the replay will hold there: the hash of the bytes last
/// recorded or written by VIctory.
#[derive(Default)]
pub(crate) struct Pages {
    held: HashMap<u64, Hash>,
}

impl Pages {
    /// Whether a `Seen` page needs reading at all.
    pub(crate) fn known(&self, page: u64) -> bool {
        self.held.contains_key(&page)
    }

    /// Page `page` met as `how`, holding `bytes` (`None`: unreadable), whose
    /// hash is `hash`; what to record, if anything.
    pub(crate) fn meet(&mut self, page: u64, how: Use, hash: Option<Hash>) -> Option<Emit> {
        let now = hash.unwrap_or(UNREADABLE);
        let before = self.held.insert(page, now);
        match how {
            Use::Wrote => None,
            Use::Seen if before.is_some() => {
                // Known already: what the replay holds stays.
                self.held.insert(page, before.expect("checked"));
                None
            }
            Use::Read | Use::Seen => {
                if before == Some(now) {
                    return None;
                }
                Some(match hash {
                    Some(h) => Emit::Page(h),
                    None => Emit::Zero,
                })
            }
        }
    }

    pub(crate) fn len(&self) -> usize {
        self.held.len()
    }

    /// Before the frames: the replay will hold other bytes at `page` than
    /// title memory's (a copy's, written by the GPU only), and reads that
    /// find title memory as it is now (`hash`) record nothing; once the
    /// title writes it, a read records it. False if the page is known.
    pub(crate) fn seed(&mut self, page: u64, hash: Hash) -> bool {
        if self.held.contains_key(&page) {
            return false;
        }
        self.held.insert(page, hash);
        true
    }
}

/// The pages `[at, at + len)` touches, as page numbers.
pub(crate) fn pages(at: u64, len: usize) -> std::ops::Range<u64> {
    if len == 0 {
        return 0..0;
    }
    let end = at.saturating_add(len as u64);
    at / PAGE..end.div_ceil(PAGE)
}

/// Address ranges, merged where they touch; page-aligned outward.
#[derive(Default, Debug, Clone, PartialEq, Eq)]
pub(crate) struct Ranges(BTreeMap<u64, u64>);

impl Ranges {
    pub(crate) fn add(&mut self, at: u64, len: u64) {
        if len == 0 {
            return;
        }
        let mut start = at / PAGE * PAGE;
        let mut end = at.saturating_add(len).div_ceil(PAGE).saturating_mul(PAGE);
        // Ranges starting at or before `end` that reach `start` merge in.
        let touching: Vec<(u64, u64)> = self
            .0
            .range(..=end)
            .rev()
            .take_while(|&(_, &e)| e >= start)
            .map(|(&s, &e)| (s, e))
            .collect();
        for (s, e) in touching {
            self.0.remove(&s);
            start = start.min(s);
            end = end.max(e);
        }
        self.0.insert(start, end);
    }

    /// Whether all of `[at, at + len)` is inside one range.
    pub(crate) fn holds(&self, at: u64, len: u64) -> bool {
        let Some(end) = at.checked_add(len) else {
            return false;
        };
        self.0
            .range(..=at)
            .next_back()
            .is_some_and(|(_, &e)| end <= e)
    }

    pub(crate) fn list(&self) -> Vec<(u64, u64)> {
        self.0.iter().map(|(&s, &e)| (s, e)).collect()
    }

    pub(crate) fn bytes(&self) -> u64 {
        self.0.iter().map(|(&s, &e)| e - s).sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_record_changes_only() {
        let mut p = Pages::default();
        assert_eq!(p.meet(7, Use::Read, Some([1; 32])), Some(Emit::Page([1; 32])));
        assert_eq!(p.meet(7, Use::Read, Some([1; 32])), None, "unchanged");
        assert_eq!(p.meet(7, Use::Read, Some([2; 32])), Some(Emit::Page([2; 32])));
        assert_eq!(p.meet(7, Use::Read, None), Some(Emit::Zero));
        assert_eq!(p.meet(7, Use::Read, None), None, "still unreadable");
    }

    #[test]
    fn seen_pages_are_recorded_once() {
        let mut p = Pages::default();
        assert!(!p.known(3));
        assert_eq!(p.meet(3, Use::Seen, Some([1; 32])), Some(Emit::Page([1; 32])));
        assert!(p.known(3));
        // The title wrote it, but VIctory took nothing new: the replay
        // keeps what it holds.
        assert_eq!(p.meet(3, Use::Seen, Some([2; 32])), None);
        // A real read records the change.
        assert_eq!(p.meet(3, Use::Read, Some([2; 32])), Some(Emit::Page([2; 32])));
    }

    #[test]
    fn our_writes_are_not_recorded_but_change_what_the_replay_holds() {
        let mut p = Pages::default();
        assert_eq!(p.meet(9, Use::Read, Some([1; 32])), Some(Emit::Page([1; 32])));
        // Shaders' results copied back: the replay writes its own.
        assert_eq!(p.meet(9, Use::Wrote, Some([5; 32])), None);
        // Read again unchanged since: nothing (the replay's GPU result stays).
        assert_eq!(p.meet(9, Use::Read, Some([5; 32])), None);
        // The title wrote it since: recorded.
        assert_eq!(p.meet(9, Use::Read, Some([6; 32])), Some(Emit::Page([6; 32])));
        assert_eq!(p.len(), 1);
    }

    #[test]
    fn seeded_pages_stay_until_the_title_writes_them() {
        let mut p = Pages::default();
        assert!(p.seed(4, [1; 32]));
        assert!(!p.seed(4, [2; 32]), "known");
        assert_eq!(p.meet(4, Use::Seen, Some([1; 32])), None);
        assert_eq!(p.meet(4, Use::Read, Some([1; 32])), None, "title memory unchanged");
        assert_eq!(p.meet(4, Use::Read, Some([3; 32])), Some(Emit::Page([3; 32])));
    }

    #[test]
    fn page_spans() {
        assert_eq!(pages(0, 0), 0..0);
        assert_eq!(pages(0, 1), 0..1);
        assert_eq!(pages(4095, 2), 0..2);
        assert_eq!(pages(4096, 4096), 1..2);
        assert_eq!(pages(u64::MAX - 10, 100), (u64::MAX - 10) / PAGE..u64::MAX.div_ceil(PAGE));
    }

    #[test]
    fn ranges_merge_and_answer() {
        let mut r = Ranges::default();
        r.add(0x1000, 0x10);
        r.add(0x3000, 0x1000);
        assert_eq!(r.list(), vec![(0x1000, 0x2000), (0x3000, 0x4000)]);
        // Touching ranges merge.
        r.add(0x2000, 0x1000);
        assert_eq!(r.list(), vec![(0x1000, 0x4000)]);
        r.add(0x10_0000, 0x1);
        r.add(0x800, 0x10_0000);
        assert_eq!(r.list(), vec![(0, 0x10_1000)]);
        assert!(r.holds(0x5000, 0x100));
        assert!(!r.holds(0x10_0f00, 0x200));
        r.add(0x20_0000, 0x1000);
        assert!(!r.holds(0x10_2000, 0x100));
        assert_eq!(r.bytes(), 0x10_2000);
        r.add(5, 0);
        assert_eq!(r.list().len(), 2);
    }
}
