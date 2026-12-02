//! Byte ranges the card is known to have written, as opposed to views a
//! program might write. Either kind can also be found by the card compare.

use std::sync::{OnceLock, atomic::AtomicU64};

use crate::shadow::Shadow;

/// Include ordered buffer copies in exact relay copy-back. Off by default
/// while measuring the fetches of ranges the compare would leave out.
pub(crate) fn exact_copies() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_EXACT_COPYBACK").is_some_and(|v| v == "1"))
}

/// Bytes read back solely because a copy wrote them, and title bytes
/// recovered when the GPU and the reference held identical values.
pub(crate) static EXACT_STATS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

#[derive(Clone, Copy)]
pub(crate) struct Write {
    pub(crate) copy: u64,
    /// The CPU uploads sent before this operation are included in this stamp.
    pub(crate) sent_as: u64,
    /// Offsets in the card copy, with the end excluded.
    pub(crate) start: usize,
    pub(crate) end: usize,
}

impl Write {
    pub(crate) fn new(shadow: &Shadow, address: u64, bytes: usize, sent_as: u64) -> Option<Self> {
        if !shadow.carded() || bytes == 0 {
            return None;
        }
        let start = shadow.offset_in(address)? as usize;
        if shadow.left(address) < bytes as u64 {
            return None;
        }
        Some(Self { copy: shadow.id(), sent_as, start, end: start.checked_add(bytes)? })
    }
}
