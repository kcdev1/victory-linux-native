//! Exact position writes of a known pre-skinning program. The relay can
//! copy these positions back even when the GPU rewrote a byte with the
//! same value. Its ordinary diff still handles the rest of the UAV view.

use std::sync::{Arc, OnceLock};

use crate::{gpu_write::Write, shadow::Shadow};

pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_PRESKIN_COPYBACK").is_some_and(|v| v == "1"))
}

/// CS_PedStandardSkinning_5 writes the header and packed positions in a
/// flat dispatch with 32 lanes. Its b7 is `s1+64`, the outputs are u7/u8.
pub(crate) const SHADER: &str = "24f989b98dcb03f0";
pub(crate) const PARAM_DWORD: u32 = 64;
pub(crate) const PARAM_OFFSET: u64 = 0x34;
pub(crate) const PARAM_SIZE: u64 = 8;
pub(crate) const PARAM_BYTES: u32 = (PARAM_OFFSET + PARAM_SIZE) as u32;

pub(crate) type Pool = (Arc<Shadow>, u64, u64);

#[derive(Clone)]
pub(crate) struct Dispatch {
    /// Host upload memory of the bound CBV, kept by this list. Its fill
    /// runs before the submission's card plan reads these parameters.
    pub(crate) constants: usize,
    pub(crate) groups: [u32; 3],
    pub(crate) pools: [Option<Pool>; 2],
}

/// The exact range within the selected UAV, for the 24:24:16 format.
fn positions(flags: u32, count: u32, groups: [u32; 3]) -> Option<(usize, usize, usize)> {
    if flags & 0x3000_0000 != 0 || count == 0 || groups != [count.div_ceil(32), 1, 1] {
        return None;
    }
    let pool = usize::from(flags & 0x0300_0000 != 0);
    let offset = ((flags & 0x00ff_ffff) << 4) as usize;
    let bytes = (count as usize).checked_mul(8)?.checked_add(32)?;
    Some((pool, offset, bytes))
}

impl Dispatch {
    /// The caller holds the list's upload memory after its fills have run.
    pub(crate) unsafe fn written(&self, sent_as: u64) -> Option<Write> {
        // SAFETY: this upload allocation has at least PARAM_BYTES and is
        // kept by the command list. The submission has run its CPU fills.
        let params = unsafe { ((self.constants + PARAM_OFFSET as usize) as *const [u32; 2]).read_unaligned() };
        self.written_from(params, sent_as)
    }

    pub(crate) fn written_from(&self, [flags, count]: [u32; 2], sent_as: u64) -> Option<Write> {
        #[cfg(feature = "diagnostics")]
        if self.groups[0] == 168 {
            tracing::debug!(flags = format_args!("{flags:#x}"), count, "preskin copy-back: submitted constants");
        }
        let (pool, offset, bytes) = positions(flags, count, self.groups)?;
        let (shadow, address, len) = self.pools.get(pool)?.as_ref()?;
        if offset.checked_add(bytes)? as u64 > *len {
            return None;
        }
        let address = address.checked_add(offset as u64)?;
        let write = Write::new(shadow, address, bytes, sent_as)?;
        #[cfg(feature = "diagnostics")]
        crate::geo_lag::trace_copy("preskin position write", shadow.id(), address as usize, address as usize + bytes, true);
        Some(write)
    }
}

#[cfg(test)]
mod tests {
    use super::positions;

    #[test]
    fn packed_positions_cover_only_the_active_allocation() {
        assert_eq!(positions(0x4000_0000, 5376, [168, 1, 1]), Some((0, 0, 0xa820)));
        assert_eq!(positions(0x4100_0190, 33, [2, 1, 1]), Some((1, 0x1900, 296)));
        assert_eq!(positions(0x5000_0000, 5376, [168, 1, 1]), None);
        assert_eq!(positions(0x4000_0000, 5376, [167, 1, 1]), None);
    }
}
