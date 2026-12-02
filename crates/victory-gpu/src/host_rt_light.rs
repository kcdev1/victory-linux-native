//! What the probe tracer's hits were lit with (diagnostics builds,
//! `VICTORY_HOST_RT=probes`): a tally, on a line every 5 s with the probes
//! line (`crate::host_rt_probes`), that tells a traced picture dark because
//! its hits were not shaded from one dark because what they hit is dark.
//!
//! The screen probes' path through a frame (hp2 and hp3 listings, the
//! resolve `ae7b7f3c` read in the dark-picture study): the spliced tracer
//! `f22a76fcb967ee59` writes each ray's hit record and its material bin
//! (u16 at the ray's slot, `0xffff` for none: tools/host-rt-checks
//! section 2d, table 1 dword [`TRACER_BINS_DWORD`]) and reads the rays'
//! distances (dword [`TRACER_DISTANCE_DWORD`]); one
//! `CS_RaytracingResolve_*` dispatch a material then shades the hits and
//! stores each one's radiance (RGB9E5) and distance at the ray's slot,
//! which `CS_ScreenProbes_Inject` reads. A resolve is on the probes' path
//! when one of its unordered views is the buffer the tracer read its
//! distances from. The resolves' programs (89 in hp7 frame 600) bind the
//! same buffers at different table dwords (the distance at 128 to 176), so
//! each one's views are told apart by what they are ([`pick`]), not where
//! they sit.
//!
//! Counted:
//! - the probes' resolve dispatches run and left out, by the light of
//!   their picture;
//! - of those run, those that read (an SRV over) memory a tracer that
//!   walks address 0 wrote (every tracer but the spliced one: all its rays
//!   miss), or that the spliced tracer wrote in a dispatch with a view
//!   given no top level, by that writer: the inputs their hits are shaded
//!   without (the irradiance cache's ShadowTrace `f607780a` and
//!   GatherVBuffer `b58eb3ca` feed the resolves this way);
//! - every [`SAMPLE_FRAMES`] pictures, in a picture after at least
//!   [`SAMPLE_RUN`] pictures in a row whose light was the tracer's: read
//!   from title memory (the GPU's writes copied back after their
//!   submission), the thread groups the probes' resolves of the picture
//!   before were given (their indirect records: the hits they shaded, or
//!   would have), and every ray's bin and light: the rays, those with a
//!   bin (hits), of them those with no light, and the mean light of the
//!   hits and of the other rays;
//! - in the same samples, each ray with a bin with its hit record, split
//!   as rays and those of them with no light:
//!   - by dword 2 bit 31: a "hit" of the line above with no near hit is a
//!     ray of the far path, which the tracer bins with its constant
//!     `cb 0x4c` whether or not the far field hit (0x2efc-0x2f2c: `s24`
//!     the lanes with no near hit or geometry 0x3ff; 0x38dc-0x38e4: `v16
//!     = s25` for all of them; only the others take the hit's material,
//!     0x38f4-0x3928), so with that constant not 0xffff the line's hits
//!     hold every near miss; of them those with a far hit (bit 28);
//!   - the near hits by face (bit 30), by the resolve's lookup
//!     ([`Lookup`]: the record's instance in the instance table bit 29
//!     picks, its contribution plus the record's geometry, against the
//!     bin, and the two material records' shader and stamp), and by what
//!     the hit's view was given in its picture ([`Bound`]): a near hit
//!     whose lookup names another shader or stamp leads its wave to no
//!     light if it is the wave's first lane (the resolve reads the
//!     material of the first lane only, 0xaa4-0xab4, and stores 0 for
//!     every lane when it is not its own, 0xd40-0xdd0);
//!   - instance entries rewritten between the recording of the probe
//!     resolves and the sample (the resolves run between the two);
//! - in the same samples, the resolves' waves ([`Lists`], [`Tally::waves`]):
//!   a resolve decides a whole wave of 32 entries of its material's list
//!   by the first near hit's material, so a wave is counted by that lane's
//!   lookup (another shader or stamp: the wave stores no light), with its
//!   rays and those of them with no light. The counts, starts and list are
//!   looked for among each resolve's own views of 4-byte elements (a set
//!   a resolve, the [`MOST_LIST_SETS`] seen last), the most recently seen
//!   set that holds them taken; a sample without them is counted by why (no set of three views
//!   read, no counts but zeros, none that fit, two that fit alike);
//! - every [`SAMPLE_FRAMES`] pictures, whatever their light, the cells of
//!   the irradiance cache shadow trace's output by value: 0, 0.5 and 1.0
//!   are the only values its writers store ([`SHADOW_CELLS_DWORD`]); any
//!   other, or channels apart, is garbage. The whole buffer is read: a
//!   cell not traced in the picture keeps an older value. A sample not
//!   read is counted by why (no view seen, a format not read, its memory
//!   not read), with the format of the view last seen;
//! - on the same clock, the irradiance cache's SH (the resolves' table 0
//!   view of 56-byte elements, `s0+160` in 4a55d212: 9 coefficients, red,
//!   green and blue each, as halves, 0xf338-0xf3c8; `SpatialFilter`'s last
//!   output): the entries and those with radiance (a coefficient 0 above
//!   0 in a channel), and the mean coefficient 0, the share of cache cells
//!   that carry light into the resolves' bounce;
//! - in the samples, the cache lookup replayed at the near hits
//!   (`crate::host_rt_lookup`, a line of its own): which step of it leaves
//!   a hit without the cache's light, in the cell table as the card had it
//!   at the resolves (copied on the card after the first probe resolve of
//!   the picture that binds it, [`Tally::card_table`]), and the probe
//!   tracer's cell requests as the card had them after its dispatch
//!   ([`Tally::card_requests`]); whether that copy was back by the sample
//!   tells whether the resolves' list had run by then (the premise below).
//!
//! The memory of a sample: the probe resolves of a picture are recorded
//! after the tracer's list of that picture was submitted (the frame
//! listings: hp7 frame 1150, the trace list at operation 94, the consume
//! list with the resolves submitted at 552), and the picture after opens
//! at its ray picker, after their list's submission and before the next
//! trace list's (frame 600: consume list submitted at 2279, picker at
//! 4717): with each submission waited for and copied back (the default),
//! the bins and records read then are those the resolves shaded and the
//! light theirs.
//!
//! shortcut: only writes seen directly count (a pass that reads a
//! tracer's output and writes what the resolve reads is not followed),
//! and a write stays counted for [`TAINT_FRAMES`] pictures (the
//! irradiance cache keeps what it was given). With `VICTORY_LATE_WAIT=1`
//! the memory read for a sample may be a submission older. A ray the
//! tracer did not trace in that picture (resolved on screen) keeps an
//! older bin and record (inferred: nothing seen clears them), with the
//! light they were last shaded with. The bind of a hit's view is the
//! worst of the picture's binds of it, a bind left to the submission
//! counted for the picture open at the submission.

use std::collections::{BTreeMap, HashMap};
use std::sync::Mutex;

/// Table 1 dwords of the probe tracer (one program, see the module
/// notes).
pub(crate) const TABLE_SLOT: u8 = 1;
pub(crate) const TRACER_DISTANCE_DWORD: u32 = 32;
pub(crate) const TRACER_BINS_DWORD: u32 = 80;
/// The probe tracer's hit records: three dwords a ray at 3 x its slot
/// (`buffer_store_format_xyzw` at 0x4f04-0x4f14 through the descriptor at
/// 0x160); the resolve reads them at the same slots (0x428-0x440, its
/// table dword 48).
pub(crate) const TRACER_RECORDS_DWORD: u32 = 88;
/// The probe tracer's constants (table dword 112, `s[8:11]` from 0x278 to
/// 0x2f20) and the byte of the bin every ray without a near hit is given
/// (`s_buffer_load_dword s25, s[8:11], 0x4c` at 0x2f20, `v16 = s25` for
/// those lanes at 0x38e4).
pub(crate) const TRACER_CONSTANTS_DWORD: u32 = 112;
/// The probe tracer's requests for irradiance cache cells: a byte a cell
/// (the cell table's order), 64 stored at the cell its hit asks for
/// (`buffer_store_format_xyzw` at 0x4800 through the descriptor loaded
/// at 0x47ac, table 1 dword 72), which `RegisterAllocationRequests`
/// (e07a678d) reads after it; `ClearActivation` (ba4e20a2) zeroes them
/// first (`crate::host_rt_lookup`).
pub(crate) const TRACER_REQUESTS_DWORD: u32 = 72;
/// The probe resolves' distance atlas: table 0 dword 1080 of 4a55d212
/// (`s_load_dwordx8 s[12:19]` from 0x10e0 at 0xdbf8, gathered at 0xde8c),
/// an R16_FLOAT texture (l3 frame 600 op 3344: 1280x2560, f54); written by
/// the spliced gather b58eb3ca (table 1 dword 120, 0x83d0) and GatherCopy
/// c519f7a7 (`crate::host_rt_lookup`).
pub(crate) const ATLAS_SLOT: u8 = 0;
pub(crate) const ATLAS_DWORD: u32 = 1080;
pub(crate) const ATLAS_FORMAT: i32 = 54;
const FAR_BIN_BYTE: u64 = 0x4c;
/// The resolve's instance tables: its two table 1 views of 64-byte
/// elements, the one at the lower dword for a record with dword 2 bit 29
/// set (`CS_RaytracingResolve_ae7b7f3c` 4a55d212cc63c4ad: `s[20:23]` from
/// dword 32 at 0x128, `s[24:27]` from dword 64 at 0x130, picked at
/// 0x9c4-0x9e8; `CS_RaytracingResolve_a463d683` a5dcdb5ab74beaeb:
/// `s[24:27]` from dword 32 at 0x370 for bit 29, `s[20:23]` from dword 72
/// at 0x368 otherwise, 0x890-0x8b8), 64 bytes an instance, the
/// contribution in the low 24 bits of the dword at +52.
const INSTANCE: u64 = 64;
const INSTANCE_CONTRIBUTION: u64 = 52;
/// The resolve's material records (`s[16:19]` from table 0 dword 288 at
/// 0xa94 in 4a55d212, `s[0:3]` from the same at 0x98c in a5dcdb), 0x74
/// bytes each: its shader in dword 0 bits 22-31, a stamp in dword 2
/// (0xaa4-0xb04: both must be the resolve's, for the record of the wave's
/// first lane, or the whole wave stores no light, 0xd40-0xdd0).
pub(crate) const MATERIAL_SLOT: u8 = 0;
pub(crate) const RESOLVE_MATERIALS_DWORD: u32 = 288;
const MATERIAL: u64 = 0x74;
/// The irradiance cache shadow trace's output (`f607780aa8e502d0`: u52,
/// table dword 48, the only store at 0x1374): every cell's four channels
/// 0 (in shadow) or 0.5 (lit), or 1.0 from `b2efa9e53e9aa087` for a cell
/// whose state is 0.
pub(crate) const SHADOW_CELLS_DWORD: u32 = 48;
/// Pictures between samples, and the pictures in a row with the tracer's
/// light before one (the memory read is then the tracer's).
pub(crate) const SAMPLE_FRAMES: u64 = 16;
pub(crate) const SAMPLE_RUN: u32 = 4;
/// Pictures a tracer's write stays counted.
pub(crate) const TAINT_FRAMES: u64 = 120;
/// Bytes of one buffer a sample reads at most.
const MOST_SAMPLED: u64 = 16 << 20;
/// Lanes of a resolve's wave (wave32: `exec_lo`).
const WAVE: usize = 32;
/// Views of 4-byte elements kept as one resolve's list candidates, and
/// such sets kept (one a resolve's layout).
const MOST_LISTS: usize = 16;
const MOST_LIST_SETS: usize = 8;
/// The irradiance cache's SH entries: 56 bytes, the resolves' table 0 view
/// of them (`s0+160`, 4a55d212 0xf0c0), coefficient 0's red, green, blue
/// the first three halves.
const SH_ENTRY: u64 = 56;
const SH_SLOT: u8 = 0;
const SH_DWORD: u32 = 160;

/// What a dispatch of a title pipeline is to the tally.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Role {
    /// One of the title's tracers (`crate::pipeline::leave_out::TRACERS`),
    /// spliced or not.
    Tracer { hash: &'static str, spliced: bool },
    /// A `CS_RaytracingResolve_*` or `CS_DummyResolve_*` program.
    Resolve,
}

/// What a view names: a buffer range (title GPU addresses), a resource
/// (a texture), or a texture placed in memory (its address).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Key {
    Range(u64, u64),
    Resource(usize),
    Placed(u64),
}

impl Key {
    /// Whether the two name memory in common.
    fn meets(&self, other: &Key) -> bool {
        match (*self, *other) {
            (Key::Range(a, n), Key::Range(b, m)) => a < b.saturating_add(m) && b < a.saturating_add(n),
            (a, b) => a == b,
        }
    }
}

/// A buffer range: title GPU address and bytes.
pub(crate) type Range = Option<(u64, u64)>;

/// The views of a tracer's dispatch the tally reads: the probe tracer's
/// distances, bins, hit records and constants, the shadow trace's cells
/// (with the view's DXGI format), the irradiance cache gather's copy of
/// the IC constants (`crate::host_rt_lookup`), the probe tracer's cell
/// requests ([`TRACER_REQUESTS_DWORD`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct TracerViews {
    pub(crate) distance: Range,
    pub(crate) bins: Range,
    pub(crate) records: Range,
    pub(crate) constants: Range,
    pub(crate) requests: Range,
    pub(crate) cells: Option<(u64, u64, u32)>,
    pub(crate) ic_constants: Range,
}

/// A buffer view of a resolve's dispatch (`crate::draw`): its root slot
/// and table dword, whether it is unordered access, its range and the
/// bytes of an element.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Seen {
    pub(crate) slot: u8,
    pub(crate) dword: u32,
    pub(crate) uav: bool,
    pub(crate) range: (u64, u64),
    pub(crate) element: u64,
}

/// The views of a resolve's dispatch the tally reads ([`pick`]).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct ResolveViews {
    light: Range,
    /// The instance tables (bit 29 set, clear: see [`INSTANCE`]).
    instances: [Range; 2],
    /// Its table 1 views of 4-byte elements but those of the tracer: the
    /// candidates for its material lists ([`Lists`]).
    lists: Vec<(u64, u64)>,
}

/// A resolve's views from its own layout (`seen`), if it is on the probes'
/// path: its unordered view that meets the probe tracer's distances
/// (`probe`); the light, its other unordered view (of two or more, the one
/// twice the distance's bytes: 4 a ray against a half); its two 64-byte
/// table 1 views by dword; its views of 4-byte elements that meet none of
/// `tracer` (the tracer's own buffers) as list candidates.
fn pick(seen: &[Seen], probe: (u64, u64), tracer: &[Range]) -> Option<ResolveViews> {
    let range = |r: (u64, u64)| Key::Range(r.0, r.1);
    let distance = seen.iter().find(|s| s.uav && range(s.range).meets(&range(probe)))?.range;
    let mut others: Vec<(u64, u64)> =
        seen.iter().filter(|s| s.uav && !range(s.range).meets(&range(distance))).map(|s| s.range).collect();
    others.sort_unstable();
    others.dedup();
    let light = match others[..] {
        [one] => Some(one),
        _ => {
            let twice: Vec<_> = others.iter().filter(|r| r.1 == 2 * distance.1).collect();
            if let [one] = twice[..] { Some(*one) } else { None }
        }
    };
    let mut tables: Vec<(u32, (u64, u64))> = seen
        .iter()
        .filter(|s| !s.uav && s.slot == TABLE_SLOT && s.element == INSTANCE)
        .map(|s| (s.dword, s.range))
        .collect();
    tables.sort_unstable();
    tables.dedup_by_key(|t| t.1);
    let instances = match tables[..] {
        [(_, a), (_, b)] if a != b => [Some(a), Some(b)],
        _ => [None; 2],
    };
    let mut lists: Vec<(u64, u64)> = seen
        .iter()
        .filter(|s| !s.uav && s.slot == TABLE_SLOT && s.element == 4)
        .map(|s| s.range)
        .filter(|r| tracer.iter().flatten().all(|t| !range(*r).meets(&range(*t))))
        .collect();
    lists.sort_unstable();
    lists.dedup();
    Some(ResolveViews { light, instances, lists })
}

/// A material's list (`CS_RaytracingResolve_ae7b7f3c` 4a55d212: the
/// dispatch's material is `b = rows[cb 0x4c x s6 + group y]` at 0x78-0xa4,
/// a lane's entry `list[start[b] + 32 x group x + lane]` for the lanes
/// under `count[b]` at 0xb0-0x100, its slot `(entry & 0xffff) x 128 +
/// (entry >> 16)` at 0x10c-0x18c; a5dcdb the same at 0x78-0x12c): which
/// candidate views are the counts, starts and list is told from their
/// contents ([`Lists::find`]), and how an entry names its slot
/// ([`DECODES`]).
#[derive(Clone, Debug, PartialEq, Eq)]
struct Lists {
    counts: Vec<u32>,
    starts: Vec<u32>,
    list: Vec<u32>,
    /// Entries whose ray's bin is their list's material.
    binned_as_listed: u64,
    /// Slots an entry's low half counts ([`entry_slot`]).
    per: usize,
}

/// How the resolves make a slot of an entry: its low 16 bits times this,
/// plus its high 16. 4a55d212 x 128 (0x10c-0x18c); 871583f211e7dae3 (a
/// probes' resolve in hb frame 600: op 700, on the probe tracer's records)
/// decodes by its flavour (s7, 0x4c-0x134): x 64 past flavour 2 (0xefc),
/// the 20-bit split for 2 (0xe8-0xf0) and a probe volume's cell or a
/// pixel's ray otherwise (0x4ac, 0xd2c), those not followed here. With
/// the x 128 decode alone a list of x 64 entries has entries past the rays
/// and fits nowhere: the likely 'none fit' of hp8 and ha-hc (the line now
/// tells it apart).
const DECODES: [usize; 2] = [128, 64];

/// An entry's ray slot, its low half counting `per`.
fn entry_slot(e: u32, per: usize) -> usize {
    (e & 0xffff) as usize * per + (e >> 16) as usize
}

impl Lists {
    /// The counts, starts and list among `views` (each as dwords): of the
    /// two of the same length and a third, the ones whose lists lie apart
    /// in the third with every entry a ray of `bins`, and of those the one
    /// with the most entries binned as their list's material; none for no
    /// such or a tie.
    #[cfg(test)]
    fn find(views: &[Vec<u32>], bins: &[u16]) -> Option<Lists> {
        Self::look(views, bins).ok()
    }

    /// [`Lists::find`], or why not ([`NO_SET`] ...): each triple with each
    /// of [`DECODES`].
    fn look(views: &[Vec<u32>], bins: &[u16]) -> Result<Lists, usize> {
        if views.len() < 3 {
            return Err(NO_SET);
        }
        let mut best: Option<(u64, (usize, usize, usize, usize))> = None;
        let mut tie = false;
        let mut counted = false;
        let mut past_rays = false;
        for (c, counts) in views.iter().enumerate() {
            for (s, starts) in views.iter().enumerate() {
                if s == c || starts.len() != counts.len() {
                    continue;
                }
                counted |= counts.iter().any(|&n| n > 0);
                for (l, list) in views.iter().enumerate() {
                    if l == c || l == s {
                        continue;
                    }
                    for per in DECODES {
                        let score = match Self::fits(counts, starts, list, bins, per) {
                            Ok(score) => score,
                            Err(why) => {
                                past_rays |= why == PAST_RAYS;
                                continue;
                            }
                        };
                        // (one triple's decodes alike: its entries' slots are
                        // the same by both, the first taken)
                        match best {
                            Some((b, _)) if b > score => {}
                            Some((b, (bc, bs, bl, _))) if b == score => tie |= (bc, bs, bl) != (c, s, l),
                            _ => {
                                best = Some((score, (c, s, l, per)));
                                tie = false;
                            }
                        }
                    }
                }
            }
        }
        let Some((score, (c, s, l, per))) = best else {
            return Err(match (counted, past_rays) {
                (false, _) => NO_COUNTS,
                (true, false) => NO_FIT,
                (true, true) => PAST_RAYS,
            });
        };
        if tie {
            return Err(TIE);
        }
        Ok(Lists {
            counts: views[c].clone(),
            starts: views[s].clone(),
            list: views[l].clone(),
            binned_as_listed: score,
            per,
        })
    }

    /// Whether lists of `counts` at `starts` lie apart in `list` (and one
    /// at least: else [`NO_FIT`]) with every entry, decoded with `per`, a
    /// ray of `bins` (else [`PAST_RAYS`]): the entries binned as their
    /// list's material.
    fn fits(counts: &[u32], starts: &[u32], list: &[u32], bins: &[u16], per: usize) -> Result<u64, usize> {
        let mut spans: Vec<(u64, u64, usize)> = counts
            .iter()
            .zip(starts)
            .enumerate()
            .filter(|(_, (c, _))| **c > 0)
            .map(|(m, (c, s))| (u64::from(*s), u64::from(*c), m))
            .collect();
        if spans.is_empty() {
            return Err(NO_FIT);
        }
        spans.sort_unstable();
        let mut end = 0;
        for &(start, count, _) in &spans {
            if start < end || start + count > list.len() as u64 {
                return Err(NO_FIT);
            }
            end = start + count;
        }
        let mut score = 0;
        for (start, count, m) in spans {
            for &e in &list[start as usize..(start + count) as usize] {
                let bin = bins.get(entry_slot(e, per)).ok_or(PAST_RAYS)?;
                score += u64::from(usize::from(*bin) == m);
            }
        }
        Ok(score)
    }
}

/// Why a sample's lists were not found ([`Lists::look`]): no set of three
/// views read, no counts but zeros (or no two views of one length), no
/// triple whose lists lie apart in the third, such a triple with an entry
/// past the rays by every decode, two that fit alike.
const NO_SET: usize = 0;
const NO_COUNTS: usize = 1;
const NO_FIT: usize = 2;
const PAST_RAYS: usize = 3;
const TIE: usize = 4;
const NOT_FOUND_KINDS: usize = 5;

/// Why a sample of the cells was not read: no view of them seen, a view of
/// a format [`cells`] does not read, its memory not read.
const CELLS_NO_VIEW: usize = 0;
const CELLS_FORMAT: usize = 1;
const CELLS_MEMORY: usize = 2;
const CELLS_UNREAD_KINDS: usize = 3;

/// What decided a resolve's wave ([`Tally::waves`]): the first near hit's
/// lookup names another shader or stamp than its list's material (the
/// wave stores no light: 4a55d212 0xaa4-0xb04 then 0xd40-0xdd0, a5dcdb
/// 0x99c-0xa00 then 0xa48-0xb08, zero light and distance for every lane),
/// the same shader and stamp (it is shaded), there is no near hit (the
/// resolve stores nothing: 0xa1c-0xa20 in 4a55d212, 0x90c-0x918 in a5dcdb
/// end the program), or the lookup was not read or out of range.
const WAVE_ZEROED: usize = 0;
const WAVE_SHADED: usize = 1;
const WAVE_NO_NEAR: usize = 2;
const WAVE_UNKNOWN: usize = 3;
const WAVE_KINDS: usize = 4;

/// What the probe tracer's view was given in a picture, for the hits
/// traced on it ([`bound`]): the host top level named there at the record
/// (at the record, or at the submission for a bind left to it), another
/// named there since the record, the previous one, none; the worst of the
/// picture's binds of the view.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Bound {
    AtRecord = 0,
    Since = 1,
    Previous = 2,
    None = 3,
}
const BOUND_KINDS: usize = 5;
const BOUND_UNKNOWN: usize = 4;

/// Whether the tally is kept: `VICTORY_HOST_RT=probes`.
pub(crate) fn on() -> bool {
    victory_shader::splice::probes_on() && crate::host_rt::on()
}

/// The light of an RGB9E5 word (`DXGI_FORMAT_R9G9B9E5_SHAREDEXP`: 9-bit
/// mantissas from bit 0, the exponent in bits 27-31, bias 15).
pub(crate) fn rgb9e5(word: u32) -> [f32; 3] {
    let scale = 2f32.powi((word >> 27) as i32 - 15 - 9);
    [0, 9, 18].map(|shift| ((word >> shift) & 0x1ff) as f32 * scale)
}

/// An IEEE half as a float.
pub(crate) fn half(h: u16) -> f32 {
    let (sign, exp, man) = (u32::from(h >> 15), u32::from(h >> 10) & 0x1f, u32::from(h) & 0x3ff);
    let bits = match (exp, man) {
        (0, 0) => sign << 31,
        (0, m) => {
            let v = m as f32 / 1024.0 / 16384.0;
            return if sign == 1 { -v } else { v };
        }
        (0x1f, m) => sign << 31 | 0xff << 23 | m << 13,
        (e, m) => sign << 31 | (e + 112) << 23 | m << 13,
    };
    f32::from_bits(bits)
}

/// A probe tracer's hit record (the console's packing, 0x4dd8-0x4f14; the
/// resolve's decode, 0x454-0x4c0): dword 1 bits 17-31 the instance index,
/// bits 0-9 the geometry index; dword 2 bit 31 a near hit (L1-L3: shaded
/// by the resolve), bit 30 its front face, bit 29 its instance table
/// (set: t356, L1 or L3), bit 28 a far hit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Record {
    near: bool,
    front: bool,
    main: bool,
    far: bool,
    instance: u64,
    geometry: u32,
}

impl Record {
    fn of(b: &[u8]) -> Record {
        let d = |k: usize| u32::from_le_bytes(b[4 * k..4 * k + 4].try_into().unwrap());
        let (d1, d2) = (d(1), d(2));
        Record {
            near: d2 >> 31 != 0,
            front: d2 >> 30 & 1 != 0,
            main: d2 >> 29 & 1 != 0,
            far: d2 >> 28 & 1 != 0,
            instance: u64::from(d1 >> 17),
            geometry: d1 & 0x3ff,
        }
    }
}

/// What the resolve's lookup of a near hit's record gives against its bin
/// ([`lookup`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Lookup {
    /// `m` (the instance's contribution plus the geometry, low 14 bits) is
    /// the bin.
    Same,
    /// Another bin, whose material record names the same shader and stamp.
    OtherSameShader,
    /// Another bin of another shader or stamp: the wave it leads stores no
    /// light.
    OtherShader,
    /// The instance past its table, or `m` or the bin past the materials.
    OutOfRange,
    /// The tables or the materials were not read.
    Unread,
}
const LOOKUPS: usize = 5;

/// The resolve's `m` for record `r` (instance tables by
/// [`RESOLVE_INSTANCES_DWORDS`]): `None` past its table.
fn resolve_m(r: &Record, tables: &[Option<Vec<u8>>; 2]) -> Option<Option<u32>> {
    let table = tables[if r.main { 0 } else { 1 }].as_ref()?;
    let at = (r.instance * INSTANCE + INSTANCE_CONTRIBUTION) as usize;
    let Some(w) = table.get(at..at + 4) else { return Some(None) };
    let contribution = u32::from_le_bytes(w.try_into().unwrap()) & 0xff_ffff;
    Some(Some(contribution.wrapping_add(r.geometry) & 0x3fff))
}

/// The shader and stamp of material record `m`, if it is in `materials`.
fn material(materials: &[u8], m: u32) -> Option<(u32, u32)> {
    let at = (u64::from(m) * MATERIAL) as usize;
    let b = materials.get(at..at + 12)?;
    let d = |k: usize| u32::from_le_bytes(b[4 * k..4 * k + 4].try_into().unwrap());
    Some((d(0) >> 22, d(2)))
}

/// The resolve's lookup of near hit `r` binned `bin`.
fn lookup(r: &Record, bin: u16, tables: &[Option<Vec<u8>>; 2], materials: Option<&[u8]>) -> Lookup {
    let Some(m) = resolve_m(r, tables) else { return Lookup::Unread };
    let Some(m) = m else { return Lookup::OutOfRange };
    let Some(materials) = materials else {
        return if m == u32::from(bin) { Lookup::Same } else { Lookup::Unread };
    };
    match (material(materials, m), material(materials, u32::from(bin))) {
        (Some(_), Some(_)) if m == u32::from(bin) => Lookup::Same,
        (Some(a), Some(b)) if a == b => Lookup::OtherSameShader,
        (Some(_), Some(_)) => Lookup::OtherShader,
        _ => Lookup::OutOfRange,
    }
}

/// What a cache cell holds, its channels as floats ([`cells`]).
const CELL_KINDS: usize = 6;
const CELL_SHADOW: usize = 0;
const CELL_LIT: usize = 1;
const CELL_FRESH: usize = 2;
const CELL_OTHER: usize = 3;
const CELL_NOT_FINITE: usize = 4;
const CELL_APART: usize = 5;

/// The cells of the shadow trace's output in `bytes`, of DXGI format
/// `format`, counted by [`CELL_KINDS`] (the last: channels not alike);
/// `None` for a format this does not read.
fn cells(bytes: &[u8], format: u32) -> Option<[u64; CELL_KINDS]> {
    // (bytes a cell, channels, how a channel is held)
    #[derive(Clone, Copy, PartialEq)]
    enum Held {
        Float,
        Half,
        Unorm,
        /// R10G10B10A2_UNORM: three 10-bit channels.
        Ten,
    }
    let (size, channels, held): (usize, usize, Held) = match format {
        // R32G32B32A32_FLOAT, R32G32_FLOAT, R32_FLOAT
        2 => (16, 4, Held::Float),
        16 => (8, 2, Held::Float),
        41 => (4, 1, Held::Float),
        // R16G16B16A16_FLOAT, R16G16_FLOAT, R16_FLOAT
        10 => (8, 4, Held::Half),
        34 => (4, 2, Held::Half),
        54 => (2, 1, Held::Half),
        // R16G16B16A16_UNORM, R16G16_UNORM, R16_UNORM
        11 => (8, 4, Held::Unorm),
        35 => (4, 2, Held::Unorm),
        56 => (2, 1, Held::Unorm),
        // R8G8B8A8_UNORM(_SRGB), B8G8R8A8_UNORM, R8G8_UNORM, R8_UNORM, A8_UNORM
        28 | 29 | 87 => (4, 4, Held::Unorm),
        49 => (2, 2, Held::Unorm),
        61 | 65 => (1, 1, Held::Unorm),
        24 => (4, 3, Held::Ten),
        _ => return None,
    };
    let each = if held == Held::Ten { 4 } else { size / channels };
    let value = |b: &[u8]| -> f32 {
        match (held, each) {
            (Held::Float, _) => f32::from_le_bytes(b.try_into().unwrap()),
            (Held::Half, _) => half(u16::from_le_bytes(b.try_into().unwrap())),
            (Held::Unorm, 2) => f32::from(u16::from_le_bytes(b.try_into().unwrap())) / 65535.0,
            _ => f32::from(b[0]) / 255.0,
        }
    };
    // An 8-bit channel is a 255th apart at most (a 10-bit one a 1023rd).
    let step = match (held, each) {
        (Held::Unorm, 1) => 1.0 / 255.0,
        (Held::Ten, _) => 1.0 / 1023.0,
        _ => 0.0,
    };
    let near = |a: f32, b: f32| (a - b).abs() <= 0.5 / 255.0 + step;
    let mut n = [0u64; CELL_KINDS];
    for cell in bytes.chunks_exact(size) {
        let v: Vec<f32> = if held == Held::Ten {
            let w = u32::from_le_bytes(cell.try_into().unwrap());
            [0, 10, 20].iter().map(|s| ((w >> s) & 0x3ff) as f32 / 1023.0).collect()
        } else {
            cell.chunks_exact(each).map(value).collect()
        };
        let x = v[0];
        let kind = if !x.is_finite() {
            CELL_NOT_FINITE
        } else if x == 0.0 {
            CELL_SHADOW
        } else if near(x, 0.5) {
            CELL_LIT
        } else if near(x, 1.0) {
            CELL_FRESH
        } else {
            CELL_OTHER
        };
        n[kind] += 1;
        if v[1..].iter().any(|&c| !(c == x || near(c, x))) {
            n[CELL_APART] += 1;
        }
    }
    Some(n)
}

/// The irradiance cache's SH entries in `bytes` ([`SH_ENTRY`] each): the
/// entries, those with a coefficient 0 above 0 in a channel, and the sums
/// of coefficient 0 by channel (of finite values).
fn sh_radiance(bytes: &[u8]) -> (u64, u64, [f64; 3]) {
    let (mut entries, mut lit, mut sum) = (0u64, 0u64, [0f64; 3]);
    for e in bytes.chunks_exact(SH_ENTRY as usize) {
        entries += 1;
        let l0 = [0, 2, 4].map(|k| half(u16::from_le_bytes([e[k], e[k + 1]])));
        if l0.iter().any(|&c| c > 0.0) {
            lit += 1;
        }
        for (s, c) in sum.iter_mut().zip(l0) {
            if c.is_finite() {
                *s += f64::from(c);
            }
        }
    }
    (entries, lit, sum)
}

/// A probe resolve dispatch of a picture.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Note {
    /// Its indirect record, if it is one.
    record: Option<u64>,
    ran: bool,
    /// The writers ([`Tally::labels`]) of what it read that it is shaded
    /// without.
    missing: Vec<u16>,
}

/// Rays and of them those with no light.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Split {
    pub(crate) rays: u64,
    pub(crate) dark: u64,
}

impl Split {
    pub(crate) fn add(&mut self, dark: bool) {
        self.rays += 1;
        self.dark += u64::from(dark);
    }
}

impl std::fmt::Display for Split {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}/{}", self.rays, self.dark)
    }
}

/// Counts over a report window.
#[derive(Clone, Debug, Default, PartialEq)]
struct Window {
    /// Probe resolve dispatches by [picture traced][ran].
    resolves: [[u64; 2]; 2],
    /// Of those run, by writer: dispatches.
    missing: BTreeMap<u16, u64>,
    samples: u64,
    /// Sampled: thread groups run and left out, and run by writer.
    groups: [u64; 2],
    missing_groups: BTreeMap<u16, u64>,
    /// Sampled rays: all, with a bin, of those with no light; the light
    /// summed of those with a bin and of the others.
    rays: u64,
    hits: u64,
    dark_hits: u64,
    hit_light: [f64; 3],
    other_light: [f64; 3],
    /// Of the rays with a bin and a record, by [`ray_class`]: the rays and
    /// their light summed (the far path's, the near hits in the field
    /// view, those in the main view).
    class_rays: [u64; 3],
    class_light: [[f64; 3]; 3],
    /// Samples a read of title memory failed for.
    unread: u64,
    /// Of the rays with a bin, read with their records: those with no
    /// near hit (the far path's bin), of them those with a far hit; those
    /// with a near hit, by face (back, front), by the resolve's lookup
    /// ([`Lookup`]) and by what their view was given in the picture
    /// ([`Bound`], then unknown); of the near hits by the bind, those whose
    /// lookup names another shader.
    unrecorded: u64,
    far_path: Split,
    far_hit: Split,
    near: Split,
    faces: [Split; 2],
    lookups: [Split; LOOKUPS],
    bounds: [Split; BOUND_KINDS],
    bound_other_shader: [u64; BOUND_KINDS],
    /// The far path's bin (the tracer's `cb 0x4c`) last read, and the rays
    /// with no near hit binned otherwise.
    far_bin: Option<u32>,
    far_path_other_bin: u64,
    /// Near hits whose instance entry (contribution or bottom level) was
    /// rewritten between the probe resolves' recording and the sample.
    rewritten: u64,
    /// The resolves' waves by [`WAVE_KINDS`], and their rays; of the
    /// shaded waves' rays, near hits and the others; list entries, those
    /// binned otherwise than their list's material; samples whose lists
    /// were not found.
    waves: [u64; WAVE_KINDS],
    wave_rays: [Split; WAVE_KINDS],
    shaded_near: Split,
    shaded_other: Split,
    entries: u64,
    entries_other_bin: u64,
    lists_unread: u64,
    /// Samples whose lists were not found, by why ([`NO_SET`] ...), and
    /// those found by the decode ([`DECODES`]).
    lists_not_found: [u64; NOT_FOUND_KINDS],
    lists_decoded: [u64; DECODES.len()],
    /// The shadow trace's cells by [`CELL_KINDS`] and samples, by the light
    /// of the picture (stand-in, tracer's); samples whose cells were not
    /// read.
    cells: [[u64; CELL_KINDS]; 2],
    cell_samples: [u64; 2],
    cells_unread: u64,
    /// Of those, by why ([`CELLS_NO_VIEW`] ...), and the format of the
    /// cells' view last seen.
    cells_unread_by: [u64; CELLS_UNREAD_KINDS],
    cells_format: Option<u32>,
    /// The irradiance cache's SH, on the cells' clock: samples, samples not
    /// read (no view seen, or its memory not read), entries, of them with
    /// radiance, coefficient 0's sums by channel.
    sh_samples: u64,
    sh_unread: u64,
    sh_entries: u64,
    sh_lit: u64,
    sh_sum: [f64; 3],
}

/// The tally (see the module notes). No device; title memory is read
/// through `read`.
#[derive(Debug, Default)]
pub(crate) struct Tally {
    picture: u64,
    traced: bool,
    started: bool,
    /// The spliced tracer's distance and bin buffers, and the resolves'
    /// light buffer.
    distance: Option<(u64, u64)>,
    bins: Option<(u64, u64)>,
    light: Option<(u64, u64)>,
    /// The probe tracer's records and constants, the resolves' instance
    /// tables, materials and list candidates, the shadow trace's cells.
    records: Range,
    constants: Range,
    instances: [Range; 2],
    materials: Range,
    /// Per resolve layout, its views of 4-byte elements but the tracer's.
    lists: Vec<Vec<(u64, u64)>>,
    cells: Option<(u64, u64, u32)>,
    /// The irradiance cache's SH ([`SH_ENTRY`]).
    sh: Range,
    next_cells: u64,
    /// The probe views' binds in the picture (t356, t355: [`Bound`] as a
    /// number, [`BOUND_UNKNOWN`] without one).
    bound: [usize; 2],
    /// The instance tables as the picture's first probe resolve was
    /// recorded, for a picture that may be sampled.
    early: Option<(u64, [Option<Vec<u8>>; 2])>,
    /// Memory written by tracers that walk address 0 (or the spliced one
    /// short of a view): by key, the writer and the picture.
    taint: HashMap<Key, (u16, u64)>,
    labels: Vec<String>,
    notes: Vec<Note>,
    next_sample: u64,
    w: Window,
    /// The cache lookup replayed at the samples' near hits.
    lookup: crate::host_rt_lookup::Lookups,
}

impl Tally {
    fn label(&mut self, text: String) -> u16 {
        if let Some(i) = self.labels.iter().position(|l| *l == text) {
            return i as u16;
        }
        self.labels.push(text);
        (self.labels.len() - 1) as u16
    }

    /// A dispatch of picture `picture` (its light `traced`, after
    /// `traced_run` pictures in a row with the tracer's light): a new
    /// picture closes the one before, and samples it when due.
    fn at(&mut self, picture: u64, traced: bool, traced_run: u32, read: &mut dyn FnMut(u64, &mut [u8]) -> bool) {
        if self.started && picture == self.picture {
            return;
        }
        // A sample waiting for the card's table looks again.
        self.lookup.settle(picture);
        let notes = std::mem::take(&mut self.notes);
        let bound = std::mem::replace(&mut self.bound, [BOUND_UNKNOWN; 2]);
        let early = self.early.take().filter(|(p, _)| *p == self.picture).map(|(_, t)| t);
        if self.started && traced && traced_run >= SAMPLE_RUN && picture >= self.next_sample {
            self.next_sample = picture + SAMPLE_FRAMES;
            self.sample(&notes, bound, early, read);
        }
        // The cells on a clock of their own: whatever the light, the
        // picture closed counted by its own.
        if self.started && picture >= self.next_cells {
            self.next_cells = picture + SAMPLE_FRAMES;
            self.sample_cells(read);
            self.sample_sh(read);
        }
        self.started = true;
        self.picture = picture;
        self.traced = traced;
        self.taint.retain(|_, (_, at)| *at + TAINT_FRAMES >= picture);
    }

    /// Whether the picture open may be sampled: its light the tracer's,
    /// and the next picture's opening (or its own) due to sample. With
    /// pictures one after another, a picture's opening samples the one
    /// before, so that one is due too: a picture at or past the next
    /// sample's is sampled only when its own opening did not sample.
    fn due(&self) -> bool {
        self.traced && self.picture.saturating_add(1) >= self.next_sample
    }

    /// After a dispatch of tracer `hash` with views `views`: the probe
    /// tracer's requests and hit records copied on the card (`take`) in a
    /// picture that may be sampled, after its first dispatch of it (l1
    /// frame 600 has two, ops 2782 and 7810: the resolves at op 3865
    /// read the first's records).
    fn card_requests(&mut self, hash: &str, spliced: bool, views: &TracerViews, take: Take) {
        if !spliced || hash != victory_shader::splice::PROBES || !self.due() || !self.lookup.wants_requests(self.picture) {
            return;
        }
        // Once a picture, whether or not the copies could be made.
        self.lookup.tracer_seen(self.picture);
        if let Some(r) = views.requests
            && let Some(card) = take(r)
        {
            self.lookup.took_requests(self.picture, r, card);
        }
        if let Some(r) = views.records
            && let Some(card) = take(r)
        {
            self.lookup.took_records(self.picture, r, card);
        }
    }

    /// After a probe resolve that ran with views `seen`: the cache's cell
    /// table copied on the card (`take`) in a picture that may be sampled,
    /// once a picture, by the first such resolve that binds it; with it the
    /// SH (`take`) and the distance atlas (`atlas`) in a picture whose light
    /// was copied before its first probe resolve. The light (`light`) is
    /// held to be copied as the list closes (`hold`): the last such list
    /// closed gives the light after the picture's last probe resolve.
    fn card_table(
        &mut self,
        seen: &[Seen],
        light: Range,
        read: &mut dyn FnMut(u64, &mut [u8]) -> bool,
        take: Take,
        atlas: TakeAtlas,
        hold: Hold,
    ) {
        if !self.due() {
            return;
        }
        if let Some(r) = self.lookup.wants_table(self.picture, read)
            && seen.iter().any(|s| !s.uav && s.range == r)
            && let Some(card) = take(r)
        {
            self.lookup.took_table(self.picture, r, card);
        }
        if self.lookup.wants_sh_and_atlas(self.picture) {
            if let Some(r) = self.sh
                && let Some(card) = take(r)
            {
                self.lookup.took_sh(self.picture, r, card);
            }
            if let Some((card, shape)) = atlas() {
                self.lookup.took_atlas(self.picture, shape, card);
            }
        }
        if let Some(r) = light
            && self.lookup.wants_light_after(self.picture)
        {
            hold(r, self.picture);
        }
    }

    /// Before a probe resolve's dispatch with views `seen`: the light it
    /// writes copied on the card (`take`) before the first of a picture that
    /// may be sampled.
    fn light_before(&mut self, seen: &[Seen], take: Take) {
        let Some(probe) = self.distance else { return };
        if !self.due() || !self.lookup.wants_light_before(self.picture) {
            return;
        }
        if let Some(r) = pick(seen, probe, &[self.distance, self.bins, self.records, self.constants]).and_then(|v| v.light)
            && let Some(card) = take(r)
        {
            self.lookup.took_light_before(self.picture, r, card);
        }
    }

    /// What probe view `k` (0 t356, 1 t355) was given by a bind of this
    /// picture.
    fn bound(&mut self, k: usize, b: Bound) {
        if let Some(n) = self.bound.get_mut(k) {
            *n = if *n == BOUND_UNKNOWN { b as usize } else { (*n).max(b as usize) };
        }
    }

    /// A tracer's dispatch that ran, writing (UAVs) `writes`; for a
    /// spliced one, `short` if a view of it was given no top level, and
    /// the views the tally reads.
    fn traced(&mut self, hash: &str, spliced: bool, short: bool, writes: &[Key], views: &TracerViews) {
        self.cells = views.cells.or(self.cells);
        if hash == victory_shader::splice::IC_GATHER {
            self.lookup.gather(views.ic_constants, self.picture);
        }
        if spliced {
            self.distance = views.distance.or(self.distance);
            self.bins = views.bins.or(self.bins);
            self.records = views.records.or(self.records);
            self.constants = views.constants.or(self.constants);
            if !short {
                for k in writes {
                    self.taint.remove(k);
                }
                return;
            }
        }
        let label = if spliced && hash == victory_shader::splice::PROBES {
            "the probe tracer with a view given no top level".to_owned()
        } else if spliced {
            // (the irradiance cache's shadow trace, `VICTORY_HOST_RT_IC`)
            format!("tracer {hash} (spliced) with a view given no top level")
        } else {
            format!("tracer {hash} (walks address 0)")
        };
        let label = self.label(label);
        for &k in writes {
            self.taint.insert(k, (label, self.picture));
        }
    }

    /// A resolve dispatch, `ran` or left out, with buffer views `seen` and
    /// materials `materials`, indirect record `record` and inputs (SRVs)
    /// `reads`: counted if it is on the probes' path ([`pick`]); whether
    /// it is.
    fn resolved(
        &mut self,
        seen: &[Seen],
        materials: Range,
        ran: bool,
        record: Option<u64>,
        reads: &[Key],
        read: &mut dyn FnMut(u64, &mut [u8]) -> bool,
    ) -> bool {
        let Some(probe) = self.distance else { return false };
        let Some(views) = pick(seen, probe, &[self.distance, self.bins, self.records, self.constants]) else {
            return false;
        };
        if views.light.is_some() {
            self.light = views.light;
        }
        for (mine, given) in self.instances.iter_mut().zip(views.instances) {
            *mine = given.or(*mine);
        }
        self.materials = materials.or(self.materials);
        let mut set = views.lists;
        set.truncate(MOST_LISTS);
        if !set.is_empty() {
            // The most recently seen first: a layout that moves in comes in
            // and the oldest goes out.
            if let Some(at) = self.lists.iter().position(|s| *s == set) {
                self.lists.remove(at);
            }
            self.lists.insert(0, set);
            self.lists.truncate(MOST_LIST_SETS);
        }
        if let Some(sh) =
            seen.iter().find(|s| !s.uav && s.slot == SH_SLOT && s.dword == SH_DWORD && s.element == SH_ENTRY)
        {
            self.sh = Some(sh.range);
        }
        self.lookup.views.seen(seen, self.picture);
        // The tables as the first probe resolve of a picture that may be
        // sampled is recorded (the cache's table as the first with one).
        let due = self.due();
        if due && self.early.as_ref().is_none_or(|(p, _)| *p != self.picture) {
            let tables = self.instances.map(|r| r.and_then(|r| read_range(r, read)));
            self.early = Some((self.picture, tables));
        }
        if due {
            self.lookup.early(self.picture, read);
        }
        self.w.resolves[usize::from(self.traced)][usize::from(ran)] += 1;
        let mut missing = Vec::new();
        if ran {
            for r in reads {
                for (k, (label, _)) in &self.taint {
                    if k.meets(r) && !missing.contains(label) {
                        missing.push(*label);
                    }
                }
            }
            missing.sort_unstable();
            for &l in &missing {
                *self.w.missing.entry(l).or_default() += 1;
            }
        }
        self.notes.push(Note { record, ran, missing });
        true
    }

    /// The picture before's probe resolves (`notes`) and the rays' bins
    /// and light, read from title memory, with the records, tables and
    /// binds (`bound`, `early`: the tables at the resolves' recording).
    fn sample(
        &mut self,
        notes: &[Note],
        bound: [usize; 2],
        early: Option<[Option<Vec<u8>>; 2]>,
        read: &mut dyn FnMut(u64, &mut [u8]) -> bool,
    ) {
        self.w.samples += 1;
        let mut whole = true;
        for n in notes {
            let Some(at) = n.record else { continue };
            let mut b = [0u8; 12];
            if !read(at, &mut b) {
                whole = false;
                continue;
            }
            let dims = [0, 4, 8].map(|i| u64::from(u32::from_le_bytes(b[i..i + 4].try_into().unwrap())));
            let groups = dims[0].saturating_mul(dims[1]).saturating_mul(dims[2]);
            self.w.groups[usize::from(!n.ran)] += groups;
            if n.ran {
                for &l in &n.missing {
                    *self.w.missing_groups.entry(l).or_default() += groups;
                }
            }
        }
        if let Some((at, len)) = self.constants
            && len >= FAR_BIN_BYTE + 4
        {
            let mut b = [0u8; 4];
            if read(at + FAR_BIN_BYTE, &mut b) {
                self.w.far_bin = Some(u32::from_le_bytes(b));
            }
        }
        if let (Some(bins), Some(light)) = (self.bins, self.light) {
            let rays = (bins.1 / 2).min(light.1 / 4).min(MOST_SAMPLED / 4);
            let mut bin_bytes = vec![0u8; rays as usize * 2];
            let mut light_bytes = vec![0u8; rays as usize * 4];
            if read(bins.0, &mut bin_bytes) && read(light.0, &mut light_bytes) {
                let records = self.records.and_then(|(at, len)| {
                    let n = (len / 12).min(rays);
                    let mut b = vec![0u8; n as usize * 12];
                    read(at, &mut b).then_some(b)
                });
                let tables = self.instances.map(|r| r.and_then(|r| read_range(r, read)));
                let materials = self.materials.and_then(|r| read_range(r, read));
                let bins: Vec<u16> = bin_bytes.chunks_exact(2).map(|b| u16::from_le_bytes([b[0], b[1]])).collect();
                let mut darks = Vec::with_capacity(bins.len());
                // The near hits' slots, for the cache lookup's replay.
                let mut near = Vec::new();
                for (slot, (&bin, l)) in bins.iter().zip(light_bytes.chunks_exact(4)).enumerate() {
                    let rgb = rgb9e5(u32::from_le_bytes(l.try_into().unwrap()));
                    let dark = rgb == [0.0; 3];
                    darks.push(dark);
                    self.w.rays += 1;
                    let sum = if bin != 0xffff {
                        self.w.hits += 1;
                        if dark {
                            self.w.dark_hits += 1;
                        }
                        let record = records.as_ref().and_then(|r| r.get(12 * slot..12 * slot + 12)).map(Record::of);
                        if record.is_some_and(|r| r.near) {
                            near.push((slot, dark));
                        }
                        if let Some(k) = record.map(|r| Self::ray_class(&r)) {
                            self.w.class_rays[k] += 1;
                            for (s, c) in self.w.class_light[k].iter_mut().zip(rgb) {
                                *s += f64::from(c);
                            }
                        }
                        self.split(bin, dark, record, bound, &tables, materials.as_deref(), early.as_ref());
                        &mut self.w.hit_light
                    } else {
                        &mut self.w.other_light
                    };
                    for (s, c) in sum.iter_mut().zip(rgb) {
                        *s += f64::from(c);
                    }
                }
                if let (Some(r), Some((at, _))) = (&records, self.records) {
                    self.lookup.sample(self.picture, &near, (at, r), &tables, early.as_ref(), read);
                }
                // The latest of the resolves' sets that holds them; else the
                // furthest any set got (no set < zeros < no fit < entries
                // past the rays by every decode < a tie).
                let mut found = Err(NO_SET);
                for set in self.lists.clone() {
                    let views: Vec<Vec<u32>> = set
                        .into_iter()
                        .filter_map(|r| read_range(r, read))
                        .map(|b| b.chunks_exact(4).map(|w| u32::from_le_bytes(w.try_into().unwrap())).collect())
                        .collect();
                    match Lists::look(&views, &bins) {
                        Ok(lists) => {
                            found = Ok(lists);
                            break;
                        }
                        Err(why) => found = Err(found.err().map_or(why, |was| was.max(why))),
                    }
                }
                match found {
                    Ok(lists) => {
                        if let Some(k) = DECODES.iter().position(|&p| p == lists.per) {
                            self.w.lists_decoded[k] += 1;
                        }
                        let at = Sampled { darks: &darks, records: records.as_deref(), tables: &tables, materials: materials.as_deref() };
                        self.waves(&lists, &at);
                    }
                    Err(why) => {
                        self.w.lists_unread += 1;
                        self.w.lists_not_found[why] += 1;
                    }
                }
            } else {
                whole = false;
            }
        }
        if !whole {
            self.w.unread += 1;
        }
    }

    /// The resolves' waves of a sample: each material's list in waves of
    /// [`WAVE`] entries from its start, the wave decided by its first
    /// entry with a near hit (the lowest lane `s_ff1` picks at 0xaa8),
    /// whose lookup is taken against the list's material ([`lookup`]: the
    /// resolve checks that lane's material record against its own shader
    /// and stamp, and the list's material is one of its shader).
    ///
    /// shortcut: the resolve's two tests before it reads a record
    /// (0x1fc, a word at the slot of table 0 dword 96 under 2.0; 0x8d4)
    /// are not modelled: a lane they leave out is taken as a candidate for
    /// the first lane.
    fn waves(&mut self, lists: &Lists, at: &Sampled<'_>) {
        let w = &mut self.w;
        let mut entries = 0;
        for (m, (&count, &start)) in lists.counts.iter().zip(&lists.starts).enumerate() {
            let (start, count) = (start as usize, count as usize);
            for wave in lists.list[start..start + count].chunks(WAVE) {
                let slots: Vec<usize> = wave.iter().map(|&e| entry_slot(e, lists.per)).collect();
                let record = |slot: usize| at.records.and_then(|r| r.get(12 * slot..12 * slot + 12)).map(Record::of);
                let kind = if at.records.is_none() {
                    WAVE_UNKNOWN
                } else {
                    match slots.iter().filter_map(|&s| record(s)).find(|r| r.near) {
                        None => WAVE_NO_NEAR,
                        Some(r) => match lookup(&r, m as u16, at.tables, at.materials) {
                            Lookup::OtherShader => WAVE_ZEROED,
                            Lookup::Same | Lookup::OtherSameShader => WAVE_SHADED,
                            Lookup::OutOfRange | Lookup::Unread => WAVE_UNKNOWN,
                        },
                    }
                };
                w.waves[kind] += 1;
                for &slot in &slots {
                    let dark = at.darks.get(slot).copied().unwrap_or(false);
                    w.wave_rays[kind].add(dark);
                    if kind == WAVE_SHADED {
                        if record(slot).is_some_and(|r| r.near) {
                            w.shaded_near.add(dark);
                        } else {
                            w.shaded_other.add(dark);
                        }
                    }
                }
                entries += slots.len() as u64;
            }
        }
        w.entries += entries;
        w.entries_other_bin += entries.saturating_sub(lists.binned_as_listed);
    }

    /// The shadow trace's cells, counted by the light of the picture
    /// closed.
    fn sample_cells(&mut self, read: &mut dyn FnMut(u64, &mut [u8]) -> bool) {
        let Some((at, len, format)) = self.cells else {
            self.w.cells_unread += 1;
            self.w.cells_unread_by[CELLS_NO_VIEW] += 1;
            return;
        };
        self.w.cells_format = Some(format);
        let mut b = vec![0u8; len.min(MOST_SAMPLED) as usize];
        if !read(at, &mut b) {
            self.w.cells_unread += 1;
            self.w.cells_unread_by[CELLS_MEMORY] += 1;
            return;
        }
        match cells(&b, format) {
            Some(n) => {
                let k = usize::from(self.traced);
                self.w.cell_samples[k] += 1;
                for (s, c) in self.w.cells[k].iter_mut().zip(n) {
                    *s += c;
                }
            }
            None => {
                self.w.cells_unread += 1;
                self.w.cells_unread_by[CELLS_FORMAT] += 1;
            }
        }
    }

    /// The irradiance cache's SH: its entries with radiance.
    fn sample_sh(&mut self, read: &mut dyn FnMut(u64, &mut [u8]) -> bool) {
        let Some(bytes) = self.sh.and_then(|r| read_range(r, read)) else {
            self.w.sh_unread += 1;
            return;
        };
        let (entries, lit, sum) = sh_radiance(&bytes);
        self.w.sh_samples += 1;
        self.w.sh_entries += entries;
        self.w.sh_lit += lit;
        for (s, c) in self.w.sh_sum.iter_mut().zip(sum) {
            *s += c;
        }
    }

    /// A ray with a bin by its record: 0 the far path (no near hit), 1 a
    /// near hit in the field view, 2 a near hit in the main view.
    fn ray_class(r: &Record) -> usize {
        match (r.near, r.main) {
            (false, _) => 0,
            (true, false) => 1,
            (true, true) => 2,
        }
    }

    /// A ray with bin `bin` (not 0xffff), `dark` or not, and its record.
    #[allow(clippy::too_many_arguments)]
    fn split(
        &mut self,
        bin: u16,
        dark: bool,
        record: Option<Record>,
        bound: [usize; 2],
        tables: &[Option<Vec<u8>>; 2],
        materials: Option<&[u8]>,
        early: Option<&[Option<Vec<u8>>; 2]>,
    ) {
        let w = &mut self.w;
        let Some(r) = record else {
            w.unrecorded += 1;
            return;
        };
        if !r.near {
            w.far_path.add(dark);
            if r.far {
                w.far_hit.add(dark);
            }
            if w.far_bin.is_some_and(|b| b != u32::from(bin)) {
                w.far_path_other_bin += 1;
            }
            return;
        }
        w.near.add(dark);
        w.faces[usize::from(r.front)].add(dark);
        let l = lookup(&r, bin, tables, materials);
        w.lookups[l as usize].add(dark);
        let b = bound[if r.main { 0 } else { 1 }];
        w.bounds[b].add(dark);
        if l == Lookup::OtherShader {
            w.bound_other_shader[b] += 1;
        }
        if let Some(early) = early {
            let k = if r.main { 0 } else { 1 };
            let at = (r.instance * INSTANCE) as usize;
            // The contribution and the bottom level's address.
            let entry = |t: &Option<Vec<u8>>| {
                t.as_ref()
                    .and_then(|t| t.get(at..at + INSTANCE as usize))
                    .map(|e| (u32::from_le_bytes(e[52..56].try_into().unwrap()) & 0xff_ffff, e[56..64].to_vec()))
            };
            if let (Some(a), Some(b)) = (entry(&early[k]), entry(&tables[k]))
                && a != b
            {
                w.rewritten += 1;
            }
        }
    }

    /// The line's text; the window starts again.
    fn line(&mut self) -> String {
        let w = std::mem::take(&mut self.w);
        let by = |m: &BTreeMap<u16, u64>| {
            let parts: Vec<String> = m.iter().map(|(l, n)| format!("{} {n}", self.labels[usize::from(*l)])).collect();
            if parts.is_empty() { "none".to_owned() } else { parts.join(", ") }
        };
        let mean = |sum: [f64; 3], n: u64| {
            let n = n.max(1) as f64;
            format!("{:.4}/{:.4}/{:.4}", sum[0] / n, sum[1] / n, sum[2] / n)
        };
        let far_bin = w.far_bin.map_or("unread".to_owned(), |b| format!("{b:#x}"));
        let bound = |k: usize| format!("{}/{}", w.bounds[k], w.bound_other_shader[k]);
        let wave = |k: usize| format!("{} waves {}", w.waves[k], w.wave_rays[k]);
        let cells = |k: usize| {
            let c = w.cells[k];
            format!(
                "(samples {}) in shadow (0) {} lit (0.5) {} fresh (1.0) {} other {} not finite {} with channels apart {}",
                w.cell_samples[k],
                c[CELL_SHADOW],
                c[CELL_LIT],
                c[CELL_FRESH],
                c[CELL_OTHER],
                c[CELL_NOT_FINITE],
                c[CELL_APART]
            )
        };
        format!(
            "host rt probes light: probe resolves in traced pictures run {} left out {} (in the stand-in's run {} \
             left out {}); run with an input written by: {}; sampled pictures {} (unread {}): their probe resolves' \
             thread groups run {} left out {}, run with an input written by: {}; rays {} with a bin (hits) {}, of \
             them with no light {}; mean light of the hits {} and of the other rays {}; of the rays with a bin \
             and a record, the rays and their mean light: the far path (no near hit) {} {}, near hits in the field \
             view {} {}, in the main view {} {}; of the rays with a bin, \
             read with their hit records (rays/with no light; records unread {}): with no near hit (dword 2 bit 31 \
             clear: the far path's bin, cb 0x4c = {far_bin}; binned otherwise {}) {}, of them with a far hit (bit \
             28) {}; near hits {}: by face back {} front {} (bit 30); by the resolve's lookup (m = the contribution \
             of the record's instance in the table bit 29 picks plus its geometry): m is the bin {}, another bin of \
             the same shader and stamp {}, another shader or stamp (stores no light if it leads its wave) {}, an \
             id out of range {}, tables or materials unread {}; by what the hit's view was given in its picture \
             (rays/with no light/another shader): at the record {} another named there since {} the previous one \
             {} none {} unknown {}; instance entries rewritten between the resolves' recording and the sample {}; \
             by the resolves' waves (32 entries of a material's list from its start, decided by the first near \
             hit's lookup against the list's material; waves rays/with no light; lists not found {} (no set of three \
             views read {}, counts all zero {}, none fit {}, lists that fit with an entry past the rays by every \
             decode (x 128, x 64) {}, two fit alike {}; candidate sets {}; found with the decode x 128 {} x 64 \
             {})): another \
             shader or stamp (the wave stores no light) {}, its shader and stamp (shaded) {} (of them near hits {} \
             the others {}), no near hit (stores nothing) {}, lookup unread or out of range {}; list entries {} \
             binned otherwise than their list {}; shadow trace cells (u52, the whole buffer every 16 pictures: a \
             cell not traced keeps an older value) in pictures lit by the tracer {}; by the stand-in {} (samples \
             unread {}: no view seen {}, a format not read {}, memory not read {}; format {}); irradiance cache SH \
             (s0+160 of the resolves, 56 bytes an entry: coefficient 0 red/green/blue the first three halves) \
             samples {} (unread {}): entries {} with radiance (coefficient 0 above 0) {} ({}), mean coefficient 0 \
             {}",
            w.resolves[1][1],
            w.resolves[1][0],
            w.resolves[0][1],
            w.resolves[0][0],
            by(&w.missing),
            w.samples,
            w.unread,
            w.groups[0],
            w.groups[1],
            by(&w.missing_groups),
            w.rays,
            w.hits,
            w.dark_hits,
            mean(w.hit_light, w.hits),
            mean(w.other_light, w.rays - w.hits),
            w.class_rays[0],
            mean(w.class_light[0], w.class_rays[0]),
            w.class_rays[1],
            mean(w.class_light[1], w.class_rays[1]),
            w.class_rays[2],
            mean(w.class_light[2], w.class_rays[2]),
            w.unrecorded,
            w.far_path_other_bin,
            w.far_path,
            w.far_hit,
            w.near,
            w.faces[0],
            w.faces[1],
            w.lookups[Lookup::Same as usize],
            w.lookups[Lookup::OtherSameShader as usize],
            w.lookups[Lookup::OtherShader as usize],
            w.lookups[Lookup::OutOfRange as usize],
            w.lookups[Lookup::Unread as usize],
            bound(Bound::AtRecord as usize),
            bound(Bound::Since as usize),
            bound(Bound::Previous as usize),
            bound(Bound::None as usize),
            bound(BOUND_UNKNOWN),
            w.rewritten,
            w.lists_unread,
            w.lists_not_found[NO_SET],
            w.lists_not_found[NO_COUNTS],
            w.lists_not_found[NO_FIT],
            w.lists_not_found[PAST_RAYS],
            w.lists_not_found[TIE],
            self.lists.len(),
            w.lists_decoded[0],
            w.lists_decoded[1],
            wave(WAVE_ZEROED),
            wave(WAVE_SHADED),
            w.shaded_near,
            w.shaded_other,
            wave(WAVE_NO_NEAR),
            wave(WAVE_UNKNOWN),
            w.entries,
            w.entries_other_bin,
            cells(1),
            cells(0),
            w.cells_unread,
            w.cells_unread_by[CELLS_NO_VIEW],
            w.cells_unread_by[CELLS_FORMAT],
            w.cells_unread_by[CELLS_MEMORY],
            w.cells_format.map_or("none seen".to_owned(), |f| format!("DXGI {f}")),
            w.sh_samples,
            w.sh_unread,
            w.sh_entries,
            w.sh_lit,
            if w.sh_entries == 0 { "-".to_owned() } else { format!("{:.1}%", 100.0 * w.sh_lit as f64 / w.sh_entries as f64) },
            mean(w.sh_sum, w.sh_entries),
        )
    }
}

/// What a sample read, for [`Tally::waves`]: each slot's light is none,
/// the hit records, the instance tables and the materials.
struct Sampled<'a> {
    darks: &'a [bool],
    records: Option<&'a [u8]>,
    tables: &'a [Option<Vec<u8>>; 2],
    materials: Option<&'a [u8]>,
}

/// The bytes of buffer range `r` (at most [`MOST_SAMPLED`]), if readable.
fn read_range((at, len): (u64, u64), read: &mut dyn FnMut(u64, &mut [u8]) -> bool) -> Option<Vec<u8>> {
    let mut b = vec![0u8; len.min(MOST_SAMPLED) as usize];
    read(at, &mut b).then_some(b)
}

static TALLY: Mutex<Option<Tally>> = Mutex::new(None);

fn with<R>(f: impl FnOnce(&mut Tally) -> R) -> R {
    let mut guard = TALLY.lock().unwrap_or_else(|e| e.into_inner());
    f(guard.get_or_insert_with(Tally::default))
}

fn read_title(address: u64, out: &mut [u8]) -> bool {
    address != 0 && crate::host::read_into(address as *const u8, out)
}

/// The current picture of the probes' light.
fn opened(t: &mut Tally) {
    let (picture, traced, run) = crate::host_rt_probes::picture();
    t.at(picture, traced, run, &mut read_title);
}

/// Makes a copy on the card of a view's bytes (its range) right after the
/// dispatch being noted (`crate::capture::card_copy`), if it can.
pub(crate) type Take<'a> = &'a mut dyn FnMut((u64, u64)) -> Option<Box<dyn crate::host_rt_lookup::Card>>;

/// A tracer's dispatch ran (see [`Tally::traced`]); in a picture that may
/// be sampled, the probe tracer's requests are copied on the card after
/// it (`take`), once a picture.
pub(crate) fn traced(hash: &str, spliced: bool, short: bool, writes: &[Key], views: &TracerViews, take: Take) {
    with(|t| {
        opened(t);
        t.traced(hash, spliced, short, writes, views);
        t.card_requests(hash, spliced, views, take);
    });
}

/// A resolve's dispatch, run or left out (see [`Tally::resolved`]); in a
/// picture that may be sampled, the cache's cell table is copied on the
/// card after the first probe resolve that ran with it (`take`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn resolved(
    seen: &[Seen],
    materials: Range,
    ran: bool,
    record: Option<u64>,
    reads: &[Key],
    take: Take,
    atlas: TakeAtlas,
    hold: Hold,
) {
    with(|t| {
        opened(t);
        if t.resolved(seen, materials, ran, record, reads, &mut read_title) && ran {
            let light = t.distance.and_then(|probe| pick(seen, probe, &[t.distance, t.bins, t.records, t.constants]))
                .and_then(|v| v.light);
            t.card_table(seen, light, &mut read_title, take, atlas, hold);
        }
    });
}

/// Makes a copy on the card of the probe resolves' distance atlas
/// ([`ATLAS_DWORD`]) right after the dispatch being noted, with its shape.
pub(crate) type TakeAtlas<'a> =
    &'a mut dyn FnMut() -> Option<(Box<dyn crate::host_rt_lookup::Card>, crate::host_rt_lookup::AtlasShape)>;

/// Holds view range `range` of picture `picture` to be copied on the card
/// as the dispatch's list closes ([`hold_light`]).
pub(crate) type Hold<'a> = &'a mut dyn FnMut((u64, u64), u64);

/// Before a resolve's dispatch with buffer views `seen`: see
/// [`Tally::light_before`].
pub(crate) fn before_resolve(seen: &[Seen], take: Take) {
    if !on() {
        return;
    }
    with(|t| {
        opened(t);
        t.light_before(seen, take);
    });
}

/// The light held to be copied as its list closes: list, picture, view
/// range, the host copy and range the copy is made from.
type HeldLight = (usize, u64, (u64, u64), std::sync::Arc<crate::shadow::Shadow>, u64, u64);
static HELD: Mutex<Vec<HeldLight>> = Mutex::new(Vec::new());
static ANY_HELD: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// Lists held at most (a list never closed is let go).
const MOST_HELD: usize = 16;

/// Holds the light view `range` of picture `picture` (on host copy `copy`,
/// title range `address`, `len`) to be copied on the card as list `list`
/// closes ([`list_closing`]): one a list, the last held.
pub(crate) fn hold_light(list: usize, picture: u64, range: (u64, u64), copy: std::sync::Arc<crate::shadow::Shadow>, address: u64, len: u64) {
    let mut held = HELD.lock().unwrap_or_else(|e| e.into_inner());
    held.retain(|h| h.0 != list);
    if held.len() >= MOST_HELD {
        held.remove(0);
    }
    held.push((list, picture, range, copy, address, len));
    ANY_HELD.store(true, std::sync::atomic::Ordering::Release);
}

/// Host list `list` closes: the light held for it copied on the card at its
/// end ([`crate::host_rt_lookup::Lookups::took_light_after`]).
pub(crate) fn list_closing(list: &crate::host::HostList) {
    if !ANY_HELD.load(std::sync::atomic::Ordering::Acquire) {
        return;
    }
    let key = std::ptr::from_ref(list) as usize;
    let mine: Vec<HeldLight> = {
        let mut held = HELD.lock().unwrap_or_else(|e| e.into_inner());
        let (mine, rest): (Vec<_>, Vec<_>) = held.drain(..).partition(|h| h.0 == key);
        *held = rest;
        ANY_HELD.store(!held.is_empty(), std::sync::atomic::Ordering::Release);
        mine
    };
    for (_, picture, range, copy, address, len) in mine {
        if let Some(card) = crate::capture::card_copy(list, &copy, address, len) {
            with(|t| t.lookup.took_light_after(picture, range, Box::new(card)));
        }
    }
}

/// A bind of probe view `k` (0 t356, 1 t355) in the picture being
/// recorded (at the record, or at its list's submission for one left to
/// it) was given `b`.
pub(crate) fn bound(k: usize, b: Bound) {
    if !on() {
        return;
    }
    with(|t| {
        opened(t);
        t.bound(k, b);
    });
}

/// The lines, every 5 s with the probes line.
pub(crate) fn line() {
    let (text, lookup) = with(|t| (t.line(), t.lookup.line()));
    tracing::info!("{text}");
    tracing::info!("{lookup}");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rgb9e5_words_decode() {
        assert_eq!(rgb9e5(0), [0.0; 3]);
        // Exponent 15 + 9: mantissas as they are.
        let w = 24 << 27 | 3 << 18 | 2 << 9 | 1;
        assert_eq!(rgb9e5(w), [1.0, 2.0, 3.0]);
        // Exponent 15: a mantissa of 256 is 0.5.
        assert_eq!(rgb9e5(15 << 27 | 256), [0.5, 0.0, 0.0]);
        assert_eq!(rgb9e5(31 << 27 | 0x1ff)[0], 511.0 * 128.0);
    }

    #[derive(Debug)]
    struct NoBytes;

    impl crate::host_rt_lookup::Card for NoBytes {
        fn bytes(&self) -> crate::host_rt_lookup::CardBytes {
            crate::host_rt_lookup::CardBytes::Waiting
        }

        fn on_slot_copy(&self) -> Option<bool> {
            None
        }
    }

    /// The probe tracer's requests and hit records are copied on the card
    /// once a picture that may be sampled, after the spliced probe
    /// tracer's first dispatch of it only.
    #[test]
    fn the_requests_are_copied_once_a_sampled_picture() {
        let mut none = |_: u64, _: &mut [u8]| false;
        let views = TracerViews { requests: Some((0x9000, 64)), records: Some((0xa000, 120)), ..TracerViews::default() };
        let asked = std::cell::RefCell::new(Vec::new());
        let mut take = |r: (u64, u64)| {
            asked.borrow_mut().push(r);
            Some(Box::new(NoBytes) as Box<dyn crate::host_rt_lookup::Card>)
        };
        let mut t = Tally::default();
        t.at(1, true, SAMPLE_RUN, &mut none);
        t.card_requests("f607780aa8e502d0", true, &views, &mut take);
        t.card_requests(victory_shader::splice::PROBES, false, &views, &mut take);
        assert!(asked.borrow().is_empty());
        t.card_requests(victory_shader::splice::PROBES, true, &views, &mut take);
        t.card_requests(victory_shader::splice::PROBES, true, &views, &mut take);
        assert_eq!(*asked.borrow(), vec![(0x9000, 64), (0xa000, 120)]);
        // Picture 1 is sampled as 2 opens: the next sample is at 18's
        // opening, of 17.
        t.at(2, true, SAMPLE_RUN, &mut none);
        t.card_requests(victory_shader::splice::PROBES, true, &views, &mut take);
        assert_eq!(asked.borrow().len(), 2);
        t.at(1 + SAMPLE_FRAMES, true, SAMPLE_RUN, &mut none);
        t.card_requests(victory_shader::splice::PROBES, true, &views, &mut take);
        assert_eq!(asked.borrow().len(), 4);
        t.at(2 + SAMPLE_FRAMES, true, SAMPLE_RUN, &mut none);
        t.card_requests(victory_shader::splice::PROBES, true, &views, &mut take);
        assert_eq!(asked.borrow().len(), 4);
        // Not in a picture with the stand-in's light.
        t.at(1 + 2 * SAMPLE_FRAMES, false, 0, &mut none);
        t.card_requests(victory_shader::splice::PROBES, true, &views, &mut take);
        assert_eq!(asked.borrow().len(), 4);
        // A first dispatch whose copies could not be made: none at the
        // second either (it would be another run's).
        let mut fail = |_: (u64, u64)| None;
        let mut picture = 1 + 2 * SAMPLE_FRAMES;
        let mut next_due = |t: &mut Tally| loop {
            picture += 1;
            t.at(picture, true, SAMPLE_RUN, &mut none);
            if t.due() {
                break;
            }
        };
        next_due(&mut t);
        t.card_requests(victory_shader::splice::PROBES, true, &views, &mut fail);
        t.card_requests(victory_shader::splice::PROBES, true, &views, &mut take);
        assert_eq!(asked.borrow().len(), 4);
        next_due(&mut t);
        t.card_requests(victory_shader::splice::PROBES, true, &views, &mut take);
        assert_eq!(asked.borrow().len(), 6);
    }

    #[test]
    fn keys_meet_where_memory_is_in_common() {
        let r = |a, n| Key::Range(a, n);
        assert!(r(0x1000, 0x100).meets(&r(0x10ff, 1)));
        assert!(!r(0x1000, 0x100).meets(&r(0x1100, 0x10)));
        assert!(r(0x1000, 0x1000).meets(&r(0x1800, 0x10)));
        assert!(Key::Resource(5).meets(&Key::Resource(5)));
        assert!(!Key::Resource(5).meets(&Key::Placed(5)));
        assert!(!r(5, 1).meets(&Key::Resource(5)));
    }

    /// Title memory of a test: (address, bytes).
    fn memory(parts: Vec<(u64, Vec<u8>)>) -> impl FnMut(u64, &mut [u8]) -> bool {
        move |at, out| {
            for (a, bytes) in &parts {
                if *a <= at && at + out.len() as u64 <= a + bytes.len() as u64 {
                    let from = (at - a) as usize;
                    out.copy_from_slice(&bytes[from..from + out.len()]);
                    return true;
                }
            }
            false
        }
    }

    const DISTANCE: (u64, u64) = (0xc_e4e5_0000, 8);
    const BINS: (u64, u64) = (0xc_e42f_0000, 8);
    const LIGHT: (u64, u64) = (0xc_e4ed_0000, 16);
    const RECORD: u64 = 0x9000;

    fn tracer() -> TracerViews {
        TracerViews { distance: Some(DISTANCE), bins: Some(BINS), ..TracerViews::default() }
    }

    /// A table 1 buffer view of a resolve.
    fn seen(uav: bool, dword: u32, range: (u64, u64), element: u64) -> Seen {
        Seen { slot: TABLE_SLOT, dword, uav, range, element }
    }

    fn resolve() -> Vec<Seen> {
        vec![seen(true, 144, DISTANCE, 2), seen(true, 160, LIGHT, 4)]
    }

    /// A picture of the probes' path: the irradiance cache's tracer
    /// (walks address 0) writes what one resolve reads, the spliced tracer
    /// is given every view, two resolves on its path (one left out) and
    /// one off it.
    fn a_picture(t: &mut Tally, picture: u64, run: u32, mem: &mut dyn FnMut(u64, &mut [u8]) -> bool) {
        t.at(picture, true, run, mem);
        t.traced("f607780aa8e502d0", false, false, &[Key::Range(0x5000, 0x100)], &TracerViews::default());
        t.traced("f22a76fcb967ee59", true, false, &[Key::Range(BINS.0, BINS.1)], &tracer());
        let reads = [Key::Range(0x5080, 4), Key::Resource(7)];
        t.resolved(&resolve(), None, true, Some(RECORD), &reads, mem);
        t.resolved(&resolve(), None, false, Some(RECORD + 12), &[], mem);
        let off = [seen(true, 144, (0x1234_0000, 8), 2), seen(true, 160, (0x1235_0000, 16), 4)];
        t.resolved(&off, None, true, Some(RECORD), &reads, mem);
    }

    /// The probes' resolves are counted by run and left out, those run by
    /// the writers of what they read that walk address 0; a sample (due,
    /// after SAMPLE_RUN traced pictures) reads their records' groups and
    /// the rays' bins and light.
    #[test]
    fn the_probes_path_is_counted_and_sampled() {
        let mut t = Tally::default();
        let rays: Vec<u8> = [0x0003u16, 0xffff, 0x0010, 0xffff].iter().flat_map(|b| b.to_le_bytes()).collect();
        let lit = 24u32 << 27 | 2;
        let sky = 24u32 << 27 | 4 << 18;
        let light: Vec<u8> = [lit, sky, 0, 0].iter().flat_map(|w| w.to_le_bytes()).collect();
        let records: Vec<u8> = [5u32, 2, 1, 7, 1, 1].iter().flat_map(|w| w.to_le_bytes()).collect();
        let mut mem = memory(vec![(BINS.0, rays), (LIGHT.0, light), (RECORD, records)]);
        // The first picture: before the tracer named its buffers, the
        // resolves are not known to be the probes'.
        t.at(1, true, 0, &mut mem);
        t.resolved(&resolve(), None, true, Some(RECORD), &[], &mut mem);
        assert_eq!(t.w.resolves, [[0; 2]; 2]);
        a_picture(&mut t, 2, 0, &mut mem);
        assert_eq!(t.w.resolves, [[0, 0], [1, 1]]);
        let label = t.labels.iter().position(|l| l.contains("f607780aa8e502d0")).unwrap() as u16;
        assert_eq!(t.w.missing, BTreeMap::from([(label, 1)]));
        // Not due yet (a short run of traced pictures): no sample.
        a_picture(&mut t, 3, 2, &mut mem);
        assert_eq!(t.w.samples, 0);
        // Due: picture 3's resolves and the rays read.
        a_picture(&mut t, 4, SAMPLE_RUN, &mut mem);
        assert_eq!(t.w.samples, 1);
        assert_eq!(t.w.groups, [10, 7]);
        assert_eq!(t.w.missing_groups, BTreeMap::from([(label, 10)]));
        assert_eq!((t.w.rays, t.w.hits, t.w.dark_hits), (4, 2, 1));
        assert_eq!(t.w.hit_light, [2.0, 0.0, 0.0]);
        assert_eq!(t.w.other_light, [0.0, 0.0, 4.0]);
        // The next sample SAMPLE_FRAMES pictures on.
        a_picture(&mut t, 5, SAMPLE_RUN + 1, &mut mem);
        assert_eq!(t.w.samples, 1);
        let line = t.line();
        assert!(line.contains("traced pictures run 4 left out 4"), "{line}");
        assert!(line.contains("tracer f607780aa8e502d0 (walks address 0) 4"), "{line}");
        assert!(line.contains("rays 4 with a bin (hits) 2, of them with no light 1"), "{line}");
        assert!(line.contains("mean light of the hits 1.0000/0.0000/0.0000 and of the other rays 0.0000/0.0000/2.0000"), "{line}");
        assert_eq!(t.w, Window::default());
    }

    /// The spliced tracer short of a view leaves what it wrote counted
    /// until it writes it again given every view; a write goes uncounted
    /// TAINT_FRAMES pictures on.
    #[test]
    fn the_spliced_tracer_short_of_a_view_is_a_writer_until_it_is_whole() {
        let mut t = Tally::default();
        let mut none = memory(Vec::new());
        let records = Key::Range(0xc_e51b_0000, 12);
        t.at(1, true, 0, &mut none);
        t.traced("f22a76fcb967ee59", true, true, &[records], &tracer());
        let path = [seen(true, 152, DISTANCE, 2)];
        t.resolved(&path, None, true, None, &[records], &mut none);
        assert_eq!(t.w.missing.len(), 1);
        assert!(t.labels[0].contains("view given no top level"));
        t.at(2, true, 0, &mut none);
        t.traced("f22a76fcb967ee59", true, false, &[records], &TracerViews::default());
        t.resolved(&path, None, true, None, &[records], &mut none);
        assert_eq!(t.w.missing.values().sum::<u64>(), 1);
        t.traced("f607780aa8e502d0", false, false, &[Key::Resource(3)], &TracerViews::default());
        t.at(2 + TAINT_FRAMES, false, 0, &mut none);
        assert_eq!(t.taint.len(), 1);
        t.at(3 + TAINT_FRAMES, false, 0, &mut none);
        assert!(t.taint.is_empty());
    }

    /// A hit record: instance, geometry, and dword 2's flags.
    fn record(instance: u32, geometry: u32, near: bool, front: bool, main: bool, far: bool) -> [u32; 3] {
        let d2 = u32::from(near) << 31 | u32::from(front) << 30 | u32::from(main) << 29 | u32::from(far) << 28;
        [0, instance << 17 | geometry, d2]
    }

    /// An instance table of 64-byte entries with these contributions (and
    /// a bottom level address after each).
    fn instances(contributions: &[u32]) -> Vec<u8> {
        let mut out = Vec::new();
        for (k, c) in contributions.iter().enumerate() {
            let mut e = [0u8; 64];
            e[52..56].copy_from_slice(&(c | 0x0100_0000).to_le_bytes());
            e[56..64].copy_from_slice(&(0x5000_0000u64 + k as u64).to_le_bytes());
            out.extend_from_slice(&e);
        }
        out
    }

    #[test]
    fn halves_decode() {
        assert_eq!(half(0), 0.0);
        assert_eq!(half(0x3800), 0.5);
        assert_eq!(half(0x3c00), 1.0);
        assert_eq!(half(0xc000), -2.0);
        assert!(half(0x7c00).is_infinite() && half(0x7e00).is_nan());
        assert_eq!(half(1), 2f32.powi(-24));
    }

    /// The cells by value, in the formats read; one not read.
    #[test]
    fn shadow_cells_are_told_by_value() {
        let f32s = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
        let cells4 = f32s(&[0.0, 0.0, 0.0, 0.0, 0.5, 0.5, 0.5, 0.5, 1.0, 1.0, 1.0, 1.0, 0.7, 0.7, 0.7, 0.7]);
        let mut more = cells4.clone();
        more.extend(f32s(&[f32::NAN, 0.0, 0.0, 0.0, 0.5, 0.0, 0.5, 0.5]));
        assert_eq!(cells(&more, 2), Some([1, 2, 1, 1, 1, 2]));
        assert_eq!(cells(&[0, 0, 0, 0, 128, 128, 127, 128, 255, 255, 255, 255], 28), Some([1, 1, 1, 0, 0, 0]));
        assert_eq!(cells(&[0x00, 0x38, 0x00, 0x3c], 54), Some([0, 1, 1, 0, 0, 0]));
        assert_eq!(cells(&cells4, 99), None);
    }

    /// A sample reads each binned ray's record: the far path apart, the
    /// near hits by face, by the resolve's lookup against the bin and by
    /// their view's bind; instance entries rewritten after the resolves'
    /// recording; the shadow trace's cells.
    #[test]
    fn records_split_the_hits() {
        const RECORDS: (u64, u64) = (0x20_0000, 72);
        const CONSTANTS: (u64, u64) = (0x21_0000, 256);
        const MAIN: (u64, u64) = (0x22_0000, 64);
        const FIELD: (u64, u64) = (0x23_0000, 128);
        const MATERIALS: (u64, u64) = (0x24_0000, 0x74 * 8);
        const CELLS: (u64, u64) = (0x25_0000, 32);
        let bins: Vec<u8> = [3u16, 5, 5, 5, 0x20, 0xffff].iter().flat_map(|b| b.to_le_bytes()).collect();
        let lit = 24u32 << 27 | 2;
        let light: Vec<u8> = [lit, 0, 0, 0, 0, lit].iter().flat_map(|w| w.to_le_bytes()).collect();
        let recs = [
            // in t355's table, m = 2 + 1, the bin
            record(1, 1, true, false, false, false),
            // in t356's, m = 7: another bin of the same shader and stamp
            record(0, 0, true, false, true, false),
            // in t355's, m = 6: another shader
            record(0, 0, true, true, false, false),
            // past t355's table
            record(9, 0, true, false, false, false),
            // the far path's bin, no far hit
            record(0, 0, false, false, false, false),
            record(0, 0, false, false, false, false),
        ];
        let recs: Vec<u8> = recs.iter().flatten().flat_map(|w| w.to_le_bytes()).collect();
        let mut constants = vec![0u8; 256];
        constants[0x4c..0x50].copy_from_slice(&0x20u32.to_le_bytes());
        let mut materials = vec![0u8; 0x74 * 8];
        for (m, shader, stamp) in [(3u32, 9u32, 1u32), (5, 9, 1), (6, 4, 1), (7, 9, 1)] {
            let at = 0x74 * m as usize;
            materials[at..at + 4].copy_from_slice(&(shader << 22 | 0x55).to_le_bytes());
            materials[at + 8..at + 12].copy_from_slice(&stamp.to_le_bytes());
        }
        let cell_bytes: Vec<u8> =
            [0.0f32, 0.0, 0.0, 0.0, 0.5, 0.5, 0.5, 0.25].iter().flat_map(|x| x.to_le_bytes()).collect();
        let parts = std::cell::RefCell::new(vec![
            (BINS.0, bins),
            (LIGHT.0, light),
            (RECORDS.0, recs),
            (CONSTANTS.0, constants),
            (MAIN.0, instances(&[7])),
            (FIELD.0, instances(&[6, 2])),
            (MATERIALS.0, materials),
            (CELLS.0, cell_bytes),
        ]);
        let mut mem = |at: u64, out: &mut [u8]| {
            for (a, bytes) in parts.borrow().iter() {
                if *a <= at && at + out.len() as u64 <= a + bytes.len() as u64 {
                    let from = (at - a) as usize;
                    out.copy_from_slice(&bytes[from..from + out.len()]);
                    return true;
                }
            }
            false
        };
        let mut t = Tally::default();
        let views = TracerViews {
            distance: Some(DISTANCE),
            bins: Some((BINS.0, 12)),
            records: Some(RECORDS),
            constants: Some(CONSTANTS),
            requests: None,
            cells: None,
            ic_constants: None,
        };
        let resolve = [
            seen(false, 64, FIELD, 64),
            seen(true, 144, DISTANCE, 2),
            seen(true, 160, (LIGHT.0, 24), 4),
            seen(false, 32, MAIN, 64),
        ];
        t.at(1, true, SAMPLE_RUN, &mut mem);
        t.bound(0, Bound::AtRecord);
        t.bound(1, Bound::Since);
        t.bound(1, Bound::Previous);
        t.bound(1, Bound::AtRecord);
        t.traced("f22a76fcb967ee59", true, false, &[], &views);
        let cells = TracerViews { cells: Some((CELLS.0, CELLS.1, 2)), ..TracerViews::default() };
        t.traced("f607780aa8e502d0", true, false, &[], &cells);
        t.resolved(&resolve, Some(MATERIALS), true, None, &[], &mut mem);
        assert_eq!(t.early.as_ref().map(|e| e.0), Some(1));
        // The title rewrites t355's first entry (its bottom level) after
        // the resolves were recorded.
        parts.borrow_mut()[5].1[56] ^= 0x40;
        t.at(2, true, SAMPLE_RUN, &mut mem);
        let w = &t.w;
        assert_eq!((w.rays, w.hits, w.dark_hits, w.unrecorded), (6, 5, 4, 0));
        assert_eq!(w.far_bin, Some(0x20));
        assert_eq!((w.far_path, w.far_hit, w.far_path_other_bin), (Split { rays: 1, dark: 1 }, Split::default(), 0));
        assert_eq!(w.near, Split { rays: 4, dark: 3 });
        assert_eq!(w.faces, [Split { rays: 3, dark: 2 }, Split { rays: 1, dark: 1 }]);
        // The light by class: the far path's ray (dark), three near hits in
        // the field view, one in the main view; every hit has a record, so
        // the classes' light adds up to the hits'.
        assert_eq!(w.class_rays, [1, 3, 1]);
        assert_eq!(w.class_light[0], [0.0; 3]);
        let summed: Vec<f64> = (0..3).map(|c| w.class_light.iter().map(|l| l[c]).sum()).collect();
        assert_eq!(summed, w.hit_light.to_vec());
        let one = |dark| Split { rays: 1, dark };
        assert_eq!(w.lookups, [one(0), one(1), one(1), one(1), Split::default()]);
        // t356's view at the record; t355's the previous one (its worst).
        assert_eq!(w.bounds[Bound::AtRecord as usize], one(1));
        assert_eq!(w.bounds[Bound::Previous as usize], Split { rays: 3, dark: 2 });
        assert_eq!(w.bound_other_shader[Bound::Previous as usize], 1);
        assert_eq!(w.rewritten, 1);
        // The cells on their own clock, in the picture closed (traced).
        assert_eq!((w.cells, w.cell_samples), ([[0; CELL_KINDS], [1, 1, 0, 0, 0, 1]], [0, 1]));
        // No list candidates among the views: no waves.
        assert_eq!((w.lists_unread, w.waves), (1, [0; WAVE_KINDS]));
        let line = t.line();
        assert!(line.contains("rays 6 with a bin (hits) 5, of them with no light 4"), "{line}");
        assert!(line.contains("cb 0x4c = 0x20; binned otherwise 0) 1/1, of them with a far hit (bit 28) 0/0; near hits 4/3"), "{line}");
        assert!(line.contains("m is the bin 1/0, another bin of the same shader and stamp 1/1, another shader or stamp (stores no light if it leads its wave) 1/1, an id out of range 1/1"), "{line}");
        assert!(line.contains("at the record 1/1/0 another named there since 0/0/0 the previous one 3/2/1 none 0/0/0 unknown 0/0/0"), "{line}");
        assert!(line.contains("lit by the tracer (samples 1) in shadow (0) 1 lit (0.5) 1 fresh (1.0) 0 other 0 not finite 0 with channels apart 1; by the stand-in (samples 0) in shadow (0) 0"), "{line}");
        assert!(line.contains("(samples unread 0: no view seen 0, a format not read 0, memory not read 0; format DXGI 2)"), "{line}");
        assert!(line.contains("lists not found 1 (no set of three views read 1, counts all zero 0, none fit 0, lists that fit with an entry past the rays by every decode (x 128, x 64) 0, two fit alike 0; candidate sets 0; found with the decode x 128 0 x 64 0)"), "{line}");
    }

    /// The views of two resolves' layouts (hp7 frame 600: ae7b7f3c with the
    /// distance at dword 144, a463d683 at 152 with a 4-byte view at dword
    /// 64) are told apart the same; one with no view on the tracer's
    /// distances is not the probes'.
    #[test]
    fn a_resolves_views_are_told_from_what_they_are() {
        const RECORDS: (u64, u64) = (0xc_e51b_0000, 0x2f_d000);
        let (dist, light) = ((0xc_e4e5_0000, 0x7_f800), (0xc_e4ed_0000, 0xf_f000));
        let (bit29, other) = ((0xb_5c58_0f00, 0x6_0000), (0xb_5c29_6f00, 0x6_0000));
        let (counts, rows, starts, list) =
            ((0xb_7b79_2dc0, 0x8004), (0xc_e437_0000, 0x5a_82d4), (0xb_7b79_add0, 0x8004), (0xc_e492_0000, 0x20_0000));
        let ae = [
            seen(false, 24, (0xc_e50b_0000, 0xf_f000), 4),
            seen(false, 32, bit29, 64),
            seen(false, 48, RECORDS, 4),
            seen(false, 56, counts, 4),
            seen(false, 64, other, 64),
            seen(false, 72, rows, 4),
            seen(false, 88, starts, 4),
            seen(false, 96, list, 4),
            seen(true, 144, dist, 2),
            seen(true, 160, light, 4),
        ];
        let a4 = [
            seen(false, 24, (0xc_e50b_0000, 0xf_f000), 4),
            seen(false, 32, bit29, 64),
            seen(false, 48, RECORDS, 4),
            seen(false, 64, counts, 4),
            seen(false, 72, other, 64),
            seen(false, 80, rows, 4),
            seen(false, 96, starts, 4),
            seen(false, 104, list, 4),
            seen(true, 152, dist, 2),
            seen(true, 168, light, 4),
        ];
        let tracer = [Some(dist), Some(RECORDS)];
        let a = pick(&ae, (dist.0, 0x7_f800), &tracer).unwrap();
        let b = pick(&a4, (dist.0 + 0x100, 4), &tracer).unwrap();
        assert_eq!(a, b);
        assert_eq!(a.light, Some(light));
        assert_eq!(a.instances, [Some(bit29), Some(other)]);
        let mut lists = vec![(0xc_e50b_0000, 0xf_f000), counts, rows, starts, list];
        lists.sort_unstable();
        assert_eq!(a.lists, lists);
        assert_eq!(pick(&ae, (0x1000, 0x100), &tracer), None);
        // Of three unordered views, the light is the one 4 bytes a ray.
        let mut more = ae.to_vec();
        more.push(seen(true, 176, (0x9_0000, 0x100), 4));
        assert_eq!(pick(&more, dist, &tracer).unwrap().light, Some(light));
    }

    /// An entry `x | y << 16` of slot `x * 128 + y`.
    fn entry(slot: u32) -> u32 {
        (slot / 128) | (slot % 128) << 16
    }

    /// The counts, starts and list are told from their contents, in any
    /// order and beside a table of the same length as the counts.
    #[test]
    fn lists_are_found_from_their_contents() {
        assert_eq!(entry_slot(entry(300), 128), 300);
        let bins = [1u16, 1, 1, 2, 2, 0xffff];
        let counts = vec![0u32, 3, 2];
        let starts = vec![0u32, 0, 3];
        let rows = vec![1u32, 2, 0];
        let list: Vec<u32> = (0..5).map(entry).collect();
        let want =
            Lists { counts: counts.clone(), starts: starts.clone(), list: list.clone(), binned_as_listed: 5, per: 128 };
        let views = [rows.clone(), list.clone(), starts.clone(), counts.clone()];
        assert_eq!(Lists::find(&views, &bins), Some(want.clone()));
        assert_eq!(Lists::find(&[counts.clone(), starts.clone(), list.clone(), rows], &bins), Some(want));
        // Lists past the list, or entries past the rays, do not fit.
        assert_eq!(Lists::find(&[counts.clone(), starts.clone(), list[..4].to_vec()], &bins), None);
        assert_eq!(Lists::find(&[counts.clone(), starts.clone(), list], &bins[..4]), None);
        // Entries of a low half x 64 (871583f2's): past the rays by x 128.
        let mut bins = vec![0xffffu16; 200];
        bins[64..67].fill(1);
        bins[128..130].fill(2);
        let list = vec![1, 1 | 1 << 16, 1 | 2 << 16, 2, 2 | 1 << 16];
        let found = Lists::look(&[counts.clone(), starts.clone(), list.clone()], &bins).unwrap();
        assert_eq!((found.per, found.binned_as_listed), (64, 5));
        assert_eq!(Lists::look(&[counts, starts, list], &bins[..100]), Err(PAST_RAYS));
    }

    /// The reviewer's wave: 32 rays of one list, the first lane's record
    /// naming another shader, the other 31 the bin: one wave stores no
    /// light for all 32 (the per-ray lookup counts 31 of them "m is the
    /// bin"); a wave shaded, and one with no near hit.
    #[test]
    fn a_wave_is_decided_by_its_first_near_hit() {
        const BINS: (u64, u64) = (0x30_0000, 80);
        const LIGHT: (u64, u64) = (0x31_0000, 160);
        const RECORDS: (u64, u64) = (0x32_0000, 40 * 12);
        const MAIN: (u64, u64) = (0x33_0000, 128);
        const FIELD: (u64, u64) = (0x34_0000, 64);
        const MATERIALS: (u64, u64) = (0x35_0000, 0x74 * 8);
        const COUNTS: (u64, u64) = (0x36_0000, 32);
        const ROWS: (u64, u64) = (0x37_0000, 32);
        const STARTS: (u64, u64) = (0x38_0000, 32);
        const LIST: (u64, u64) = (0x39_0000, 160);
        let words = |v: &[u32]| -> Vec<u8> { v.iter().flat_map(|w| w.to_le_bytes()).collect() };
        let mut bins = vec![3u16; 32];
        bins.extend([5, 5, 5, 5, 7, 7, 0xffff, 0xffff]);
        let bins: Vec<u8> = bins.iter().flat_map(|b| b.to_le_bytes()).collect();
        let lit = 24u32 << 27 | 2;
        let mut light = vec![0u32; 32];
        light.extend([lit, lit, 0, 0, 0, 0, lit, lit]);
        // slot 0: m = 6 (another shader); 1-31: m = 3; 32 no near hit, 33
        // m = 5, 34-37 no near hit.
        let mut recs = vec![record(0, 0, true, false, true, false)];
        recs.extend((1..32).map(|_| record(1, 0, true, false, true, false)));
        recs.push(record(0, 0, false, false, false, false));
        recs.push(record(0, 0, true, true, false, false));
        recs.extend((34..40).map(|_| record(0, 0, false, false, false, false)));
        let recs: Vec<u8> = recs.iter().flatten().flat_map(|w| w.to_le_bytes()).collect();
        let mut materials = vec![0u8; 0x74 * 8];
        for (m, shader) in [(3u32, 9u32), (5, 9), (6, 4), (7, 9)] {
            let at = 0x74 * m as usize;
            materials[at..at + 4].copy_from_slice(&(shader << 22).to_le_bytes());
            materials[at + 8..at + 12].copy_from_slice(&1u32.to_le_bytes());
        }
        let list: Vec<u32> = (0..40).map(|s| if s < 38 { entry(s) } else { 0 }).collect();
        let mut mem = memory(vec![
            (BINS.0, bins),
            (LIGHT.0, words(&light)),
            (RECORDS.0, recs),
            (MAIN.0, instances(&[6, 3])),
            (FIELD.0, instances(&[5])),
            (MATERIALS.0, materials),
            (COUNTS.0, words(&[0, 0, 0, 32, 0, 4, 0, 2])),
            (ROWS.0, words(&[3, 5, 7, 0, 0, 0, 0, 0])),
            (STARTS.0, words(&[0, 0, 0, 0, 0, 32, 0, 36])),
            (LIST.0, words(&list)),
        ]);
        let mut t = Tally::default();
        let views = TracerViews {
            distance: Some(DISTANCE),
            bins: Some(BINS),
            records: Some(RECORDS),
            ..TracerViews::default()
        };
        let resolve = [
            seen(false, 32, MAIN, 64),
            seen(false, 48, RECORDS, 4),
            seen(false, 56, COUNTS, 4),
            seen(false, 64, FIELD, 64),
            seen(false, 72, ROWS, 4),
            seen(false, 88, STARTS, 4),
            seen(false, 96, LIST, 4),
            seen(true, 144, DISTANCE, 2),
            seen(true, 160, LIGHT, 4),
        ];
        t.at(1, true, SAMPLE_RUN, &mut mem);
        t.traced("f22a76fcb967ee59", true, false, &[], &views);
        t.resolved(&resolve, Some(MATERIALS), true, None, &[], &mut mem);
        t.at(2, true, SAMPLE_RUN, &mut mem);
        let w = &t.w;
        let s = |rays, dark| Split { rays, dark };
        // Per ray: 31 dark near hits whose m is the bin, 1 another shader.
        assert_eq!(w.lookups[Lookup::Same as usize], s(32, 31));
        assert_eq!(w.lookups[Lookup::OtherShader as usize], s(1, 1));
        // Per wave: the first lane decides all 32.
        assert_eq!(w.waves, [1, 1, 1, 0]);
        assert_eq!(w.wave_rays, [s(32, 32), s(4, 2), s(2, 2), Split::default()]);
        assert_eq!((w.shaded_near, w.shaded_other), (s(1, 0), s(3, 2)));
        assert_eq!((w.entries, w.entries_other_bin, w.lists_unread), (38, 0, 0));
        let line = t.line();
        assert!(
            line.contains(
                "lists not found 0 (no set of three views read 0, counts all zero 0, none fit 0, lists that fit \
                 with an entry past the rays by every decode (x 128, x 64) 0, two fit alike 0; candidate sets 1; \
                 found with the decode x 128 1 x 64 0)): another shader or stamp (the wave stores no light) 1 waves 32/32, its shader and \
                 stamp (shaded) 1 waves 4/2 (of them near hits 1/0 the others 3/2), no near hit (stores nothing) 1 \
                 waves 2/2, lookup unread or out of range 0 waves 0/0; list entries 38 binned otherwise than their \
                 list 0"
            ),
            "{line}"
        );
    }

    /// The cells are read every SAMPLE_FRAMES pictures whatever the light,
    /// counted by the light of the picture they close.
    #[test]
    fn shadow_cells_are_sampled_whatever_the_light() {
        const CELLS: (u64, u64) = (0x25_0000, 16);
        let half: Vec<u8> = [0.5f32; 4].iter().flat_map(|x| x.to_le_bytes()).collect();
        let mut mem = memory(vec![(CELLS.0, half)]);
        let mut t = Tally::default();
        let cells = TracerViews { cells: Some((CELLS.0, CELLS.1, 2)), ..TracerViews::default() };
        t.at(1, false, 0, &mut mem);
        t.traced("f607780aa8e502d0", true, false, &[], &cells);
        t.at(2, true, 1, &mut mem);
        assert_eq!((t.w.cells[0], t.w.cell_samples, t.w.samples), ([0, 1, 0, 0, 0, 0], [1, 0], 0));
        t.at(3, true, 2, &mut mem);
        assert_eq!(t.w.cell_samples, [1, 0]);
        t.at(2 + SAMPLE_FRAMES, true, 3, &mut mem);
        assert_eq!((t.w.cells[1], t.w.cell_samples), ([0, 1, 0, 0, 0, 0], [1, 1]));
    }

    /// Why lists are not found: too few views, counts all zero, none that
    /// fit, two that fit alike.
    #[test]
    fn lists_not_found_are_told_by_why() {
        let bins = [1u16, 1, 1, 2, 2, 0xffff];
        let list: Vec<u32> = (0..5).map(entry).collect();
        assert_eq!(Lists::look(&[vec![0, 3, 2], list.clone()], &bins), Err(NO_SET));
        assert_eq!(Lists::look(&[vec![0, 0, 0], vec![0, 0, 0], list.clone()], &bins), Err(NO_COUNTS));
        assert_eq!(Lists::look(&[vec![0, 3, 2], vec![0, 4, 3], list.clone()], &bins), Err(NO_FIT));
        // two lists that fit alike
        let twin = list.clone();
        assert_eq!(Lists::look(&[vec![0, 3, 2], vec![0, 0, 3], list, twin], &bins), Err(TIE));
    }

    /// The cells in the formats added, and a sample not read by why: no
    /// view, a format not read (the format shown), memory not read.
    #[test]
    fn shadow_cells_unread_are_told_by_why() {
        assert_eq!(cells(&[0, 128, 255, 77], 61), Some([1, 1, 1, 1, 0, 0]));
        let unorm16: Vec<u8> = [0u16, 0x8000, 0xffff].iter().flat_map(|h| h.to_le_bytes()).collect();
        assert_eq!(cells(&unorm16, 56), Some([1, 1, 1, 0, 0, 0]));
        let ten = 512u32 | 512 << 10 | 512 << 20;
        assert_eq!(cells(&ten.to_le_bytes(), 24), Some([0, 1, 0, 0, 0, 0]));
        let mut none = memory(Vec::new());
        let mut t = Tally::default();
        t.sample_cells(&mut none);
        t.cells = Some((0x40_0000, 16, 99));
        let mut some = memory(vec![(0x40_0000, vec![0u8; 16])]);
        t.sample_cells(&mut some);
        t.sample_cells(&mut none);
        assert_eq!((t.w.cells_unread, t.w.cells_unread_by, t.w.cells_format), (3, [1, 1, 1], Some(99)));
        let line = t.line();
        assert!(line.contains("(samples unread 3: no view seen 1, a format not read 1, memory not read 1; format DXGI 99)"), "{line}");
    }

    /// The resolves' sets of lists are the [`MOST_LIST_SETS`] seen last,
    /// the latest first: a layout seen again moves to the front, one new
    /// past the cap comes in and the oldest goes out. The SH is the table 0
    /// view at dword 160 alone, not another of 56-byte elements.
    #[test]
    fn list_sets_follow_the_layouts_seen_last() {
        let mut mem = memory(Vec::new());
        let mut t = Tally::default();
        let views = TracerViews { distance: Some(DISTANCE), bins: Some(BINS), ..TracerViews::default() };
        t.at(1, false, 0, &mut mem);
        t.traced("f22a76fcb967ee59", true, false, &[], &views);
        let list = |k: u64| (0x60_0000 + k * 0x1000, 64);
        let with_list = |k: u64| {
            let mut r = resolve();
            r.push(seen(false, 8, list(k), 4));
            r
        };
        let most = MOST_LIST_SETS as u64;
        for k in 0..=most {
            t.resolved(&with_list(k), None, true, None, &[], &mut mem);
        }
        assert_eq!(t.lists.len(), MOST_LIST_SETS);
        assert_eq!(t.lists[0], vec![list(most)]);
        assert!(!t.lists.contains(&vec![list(0)]));
        t.resolved(&with_list(3), None, true, None, &[], &mut mem);
        assert_eq!((t.lists.len(), &t.lists[0], &t.lists[1]), (MOST_LIST_SETS, &vec![list(3)], &vec![list(most)]));
        let mut r = resolve();
        r.push(Seen { slot: SH_SLOT, dword: 96, uav: false, range: (0x70_0000, 4 * 56), element: SH_ENTRY });
        t.resolved(&r, None, true, None, &[], &mut mem);
        assert_eq!(t.sh, None);
        r.push(Seen { slot: SH_SLOT, dword: SH_DWORD, uav: false, range: (0x71_0000, 4 * 56), element: SH_ENTRY });
        t.resolved(&r, None, true, None, &[], &mut mem);
        assert_eq!(t.sh, Some((0x71_0000, 4 * 56)));
    }

    /// The cache's SH: the entries with a coefficient 0 above 0, read from
    /// the resolves' table 0 view of 56-byte elements on the cells' clock.
    #[test]
    fn cache_sh_entries_with_radiance_are_counted() {
        const SH: (u64, u64) = (0x50_0000, 3 * 56);
        let mut entries = vec![0u8; 3 * 56];
        // entry 1: coefficient 0 green 0.5; entry 2: a higher one only
        entries[56 + 2..56 + 4].copy_from_slice(&0x3800u16.to_le_bytes());
        entries[2 * 56 + 6..2 * 56 + 8].copy_from_slice(&0x3c00u16.to_le_bytes());
        assert_eq!(sh_radiance(&entries), (3, 1, [0.0, 0.5, 0.0]));
        let mut mem = memory(vec![(SH.0, entries)]);
        let mut t = Tally::default();
        let views = TracerViews { distance: Some(DISTANCE), bins: Some(BINS), ..TracerViews::default() };
        t.at(1, false, 0, &mut mem);
        t.traced("f22a76fcb967ee59", true, false, &[], &views);
        let mut resolve = resolve();
        resolve.push(Seen { slot: SH_SLOT, dword: SH_DWORD, uav: false, range: SH, element: SH_ENTRY });
        t.resolved(&resolve, None, true, None, &[], &mut mem);
        t.at(2, false, 0, &mut mem);
        assert_eq!((t.w.sh_samples, t.w.sh_unread, t.w.sh_entries, t.w.sh_lit), (1, 0, 3, 1));
        let line = t.line();
        assert!(line.contains("samples 1 (unread 0): entries 3 with radiance (coefficient 0 above 0) 1 (33.3%), mean coefficient 0 0.0000/0.1667/0.0000"), "{line}");
    }
}
