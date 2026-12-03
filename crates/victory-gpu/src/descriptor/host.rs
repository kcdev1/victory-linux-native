//! Host descriptor heaps behind the title's shader-visible heaps (decision
//! 0007, step 3). Translated shaders index the heaps directly at the
//! title's descriptor positions, so each host heap keeps the title heap's
//! order: slot `i` is made from what the title wrote at slot `i`, when it
//! writes it (view creation and descriptor copies) and again when a draw
//! reads it through a table and finds the slot changed.

use std::sync::Mutex;

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;

use super::{VIEW_TAG, View, view_at};
use crate::host::host;

pub(crate) struct HostHeap {
    pub(crate) heap: ID3D12DescriptorHeap,
    cpu: usize,
    step: u32,
    /// Slots mirroring the title's; view heaps have `dynamic` more.
    count: u32,
    /// Dynamic slots from `first_dynamic` on: [`DYNAMIC`] in view heaps,
    /// none in sampler heaps. (Upstream falls back to 2^16 on a capped host
    /// heap; ours keeps 2^18 there: 2^16 and 2^17 both ran out in this
    /// title.)
    dynamic: u32,
    /// The host slot of the first dynamic slot: right after the title's
    /// (`count`), or with a [`victory_shader::emit::ViewLayout`] at its
    /// fixed place before the null slot at the end.
    first_dynamic: u32,
    /// The layout shaders reach this heap's slots by (view heaps whose
    /// shaders keep title indices apart from the dynamic slots).
    layout: Option<victory_shader::emit::ViewLayout>,
    sampler: bool,
    /// The record (view index and generation) each slot was last made from.
    made: Mutex<Vec<u64>>,
    /// The host resource each slot views, held while the slot does: shaders
    /// index heaps directly, so a slot the title has not rewritten since it
    /// released the resource may still be read, and a freed host resource
    /// read there is a GPU page fault (the console reads stale memory).
    kept: Mutex<Vec<Option<ID3D12Resource>>>,
    /// Title slots made again on their range's copy that did not land there
    /// (`VICTORY_SLOT_FOLLOW`, [`HostHeap::remake_buffer`]), with the record
    /// they were made from: not made again until the record changes.
    unfollowed: Mutex<std::collections::HashMap<u32, u64>>,
    /// Where the search for free dynamic slots starts, and which are taken
    /// (by lists not yet reset).
    next: Mutex<(u32, Vec<bool>)>,
    /// How many dynamic slots are free (changed under `next`'s lock): with
    /// fewer than a table needs, the search is not made. Once the world
    /// had taken them all, every later table of the frame searched every
    /// slot before it was refused.
    free: std::sync::atomic::AtomicU32,
    /// The shortest table that found no run of free slots since slots were
    /// last given back (changed under `next`'s lock; `u32::MAX`: none).
    /// Until something is given back the free runs only shrink, so a table
    /// of that length or longer is refused without the search. Enough
    /// slots were free, but in pieces, and every such table walked the
    /// whole ring before it was refused: 0.33 ms each with 131,072 slots,
    /// 1.0 s of the recording threads in a frame that refused 3,143 (run
    /// 45), under the lock all of them need. (A free run that lies across
    /// the place the search starts from is seen by neither.)
    too_long: std::sync::atomic::AtomicU32,
    /// View heaps: the bytes per element of the buffer view at each title
    /// slot, for shaders that pick a buffer by an index they compute
    /// (`victory_shader::emit::SLOT_STRIDES`): an upload buffer of
    /// `SLOT_STRIDES_COUNT` dwords (more with `VICTORY_D16_VIEW_KIND=1`,
    /// [`kinds_dwords`]), its GPU address and its mapping.
    strides: Option<(ID3D12Resource, u64, usize)>,
    /// Title slots holding buffer views. Such a view gets its host slot
    /// (and its memory a host copy) only when something reads it: a draw
    /// through a table, or [`HostHeap::buffer_slots`] for shaders that pick
    /// buffers from the whole heap.
    buffers: Mutex<std::collections::BTreeSet<u32>>,
    /// Of those and of the slots that left the set: the ones written since
    /// [`HostHeap::buffer_changes`] last took them.
    changed: Mutex<std::collections::HashSet<u32>>,
    /// Title slots holding a view of a texture the title may fill itself (a
    /// placed texture, a texture object), with the frame from which they
    /// are due: such a texture is uploaded when a draw reads it through a
    /// table; one a shader picks by a computed index is brought up to date
    /// from here ([`HostHeap::texture_slots_due`]).
    textures: Mutex<TextureQueue>,
    /// Per title slot, the frame (plus one; 0: never) in which a draw last
    /// read it through a table, or made a table it lies in (with
    /// [`TABLED_READ`] set if the draw read it). The draw that
    /// reads such a slot brings its texture up to date itself and the slot
    /// then leaves `textures`; a write of a slot that was a table's within
    /// the last [`TABLED_FRAMES`] frames is due only [`TABLED_GRACE`]
    /// frames later, by when its draw has read it. A title that builds a
    /// table per draw writes thousands of texture views a frame into slots
    /// only tables read (the title: some 2,500 a frame in its
    /// opening cutscene, a few hundred textures over and over), and every
    /// one of them stood in the queue of textures picked by index, ahead
    /// of or behind the ones shaders do pick by index.
    tabled: Vec<std::sync::atomic::AtomicU32>,
    /// Per title slot, when the pass over textures picked by index last
    /// served it (an upload, a look again at whether the title filled its
    /// memory): tenths of a second since the start, plus one (0: never),
    /// as `crate::host::moment` counts them. Nothing tells which slots a
    /// shader picks by index (a face's albedo); a copy a slot shows is not
    /// let go for room within `crate::room::idle` of this
    /// ([`HostHeap::make_room`]).
    served: Vec<std::sync::atomic::AtomicU32>,
    /// The title memory each placed texture view of this heap describes,
    /// by slot and by address ([`Spans`]): which slots a newer view of
    /// other memory there makes stale, and which to look at again when the
    /// runtime maps, unmaps or writes memory ([`remapped`]).
    placed: Mutex<Spans>,
    /// View heaps: what the pass over the heap's buffer views for shaders
    /// that pick them by index keeps (`crate::draw::State::heap_buffers`),
    /// so that it goes with the heap and not with its address.
    pub(crate) buffer_scope: crate::draw::HeapScope,
    /// `VICTORY_SLOT_NOW` (`crate::slot_now`): title slots made at the
    /// title's write whose ranges no list has brought up to date yet.
    at_once: std::sync::Arc<crate::slot_now::Pending>,
    /// `VICTORY_GEO_CHECK` (`crate::geo_lag`): buffer slots the title wrote
    /// a view into that the host shows as null until made.
    #[cfg(feature = "diagnostics")]
    pub(crate) geo: std::sync::Arc<crate::geo_lag::HeapNotes>,
    /// `VICTORY_TEXTURE_STANDIN` (`crate::standin`): the title slots whose
    /// host slot shows a stand-in, by slot. Such a slot's `made` stays 0 (no
    /// view of the title's is made there), so every path that makes it
    /// makes its view as before. Taken after `made`.
    standins: Mutex<std::collections::HashMap<u32, Shown>>,
    /// `VICTORY_TEXTURE_SWAP` (`crate::swap`): title slots that go on
    /// showing their old host copy while the copy of what the title wrote
    /// there since is made and uploaded, by slot. Such a slot's `made` is
    /// the record of the view it shows. Taken after `made`, never with
    /// `standins`.
    swaps: Mutex<std::collections::HashMap<u32, Swap>>,
    /// How many `swaps` there are (looked at without the lock).
    swapping: std::sync::atomic::AtomicUsize,
    /// `VICTORY_TEXTURE_AWAY_MS` (`crate::same`): title slots that keep
    /// what they show although their texture's memory was found not
    /// mapped, by slot: the record the slot is made from and when it was
    /// first found away (ms). Taken after `made`.
    away: Mutex<std::collections::HashMap<u32, (u64, u64)>>,
    /// Title slots that stopped showing a host copy lately, for the count
    /// of those that show it again within a few frames (`crate::same`, with
    /// `VICTORY_TEXTURE_COUNTS=1`). Taken after `kept`.
    blips: Mutex<crate::same::Blips>,
    /// `VICTORY_SHOW_AFTER` (`crate::show_after`): title slots whose view
    /// is made once the first upload into its host copy has run, by slot.
    /// Such a slot's `made` is what it was when it was held (0, or the
    /// record of the earlier view it still shows). Taken after `made`,
    /// never before it, and with neither `standins` nor `swaps` held.
    /// The bookkeeping is `crate::show_after::Holds` (tested there without
    /// a device); the heap writes the slots and counts.
    holds: Mutex<crate::show_after::Holds<std::sync::Arc<crate::resource::HostTexture>>>,
    /// How many `holds` there are (looked at without the lock).
    holding: std::sync::atomic::AtomicUsize,
}

/// A title slot that keeps showing its old copy ([`HostHeap::swaps`]).
struct Swap {
    /// The title's record written since (the view to change over to).
    key: u64,
    /// The slot's descriptor in title memory.
    handle: u64,
    /// The frame of the title's first write since the slot showed its copy.
    since: u64,
    /// The new view's host copy, made beside the old one, the frame it was,
    /// whether it had had no fill then (its first fill is then its
    /// upload), and its title texture.
    whole: Option<(std::sync::Arc<crate::resource::HostTexture>, u64, bool, usize)>,
    /// The submission whose list uploads it (0 until that list is
    /// submitted).
    switch: Option<std::sync::Arc<std::sync::atomic::AtomicU64>>,
}

/// A title slot showing a stand-in ([`HostHeap::standins`]).
struct Shown {
    /// The title's record the slot was last written with (a view of the
    /// stand-in's texture).
    key: u64,
    /// The slot's descriptor in title memory.
    handle: u64,
    tail: std::sync::Arc<crate::standin::Tail>,
    /// The frame it was shown in.
    since: u64,
    /// The whole host copy (or the small one) the pass made beside it, and
    /// the frame it did.
    whole: Option<(std::sync::Arc<crate::resource::HostTexture>, u64)>,
    /// The submission whose list uploads it (0 until that list is
    /// submitted): the slot changes over once that submission has run.
    switch: Option<std::sync::Arc<std::sync::atomic::AtomicU64>>,
    /// `VICTORY_SHOW_AFTER` (`crate::show_after`): `whole` was made beside
    /// by a draw, with no upload into it run and no list named: the slot
    /// changes over once the copy's first upload has run.
    after: bool,
}

/// What [`HostHeap::standin_at_write`] decided.
enum AtWrite {
    /// The slot is what it should be: `mirror` returns.
    Done,
    /// Made null as before; a stand-in is asked for after the slots' lock.
    Offer,
    /// As before.
    Go,
    /// As before, a slot read through a table lately (no stand-in).
    Tabled,
}

/// Title memory by the placed texture views that describe it: per span of
/// memory (its start, its end at full size) the title slots holding a
/// view of a texture that takes exactly that span. A console title need
/// not clear a descriptor when it streams a texture out, so a newer view
/// that cannot be there together with an older one is all that says the
/// older one is stale ([`Rule`] says when that is). Views of one span with
/// different descriptions (the formats of one family, say) are one
/// texture's.
///
/// Spans may overlap: a texture's smallest levels lie at the start of its
/// memory, and a title that holds only those puts the next texture where
/// the larger ones would be (the title: three 512x256 textures
/// of 0x2c000 bytes each whose starts are 0x2000 and 0x4000 apart, all
/// three read by the same frame's draws, run 188). What is there of a
/// texture ends where the next one starts.
/// No host heap is needed, so it is tested without one.
#[derive(Default)]
pub(crate) struct Spans {
    /// When a newer view makes an older one stale.
    rule: Rule,
    by_start: std::collections::BTreeMap<u64, (u64, std::collections::BTreeSet<u32>)>,
    by_slot: std::collections::HashMap<u32, u64>,
    /// `VICTORY_TEXTURE_LEVELS` (`crate::levels`): where what a slot's
    /// host copy is read from ends (its span's start up to the end of the
    /// levels the copy holds), for the slots noted so ([`Spans::hold`]):
    /// memory past it is other textures', and a range there does not make
    /// the slot due ([`Spans::slots_in`]).
    held: std::collections::HashMap<u32, u64>,
    /// The bytes a placed texture takes, by resource description: worked
    /// out once for each (a title writes the views of a few thousand
    /// descriptions, thousands of times a frame).
    sizes: std::collections::HashMap<[u32; 14], Option<u64>>,
}

/// When a view the title writes makes an older view of other memory stale.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum Rule {
    /// When it starts where the older one starts: at the same address
    /// with another length, or within the older one's first [`HEAD`]
    /// bytes (or the older within its own). No two textures share the
    /// block of their smallest levels. A view that only reaches into the
    /// address range of an older texture's larger levels says nothing.
    #[default]
    Start,
    /// Whenever their spans at full size overlap (the rule until run
    /// 188, where it made null the slots of textures packed as above:
    /// each view written took its neighbours out of the queue and off the
    /// card, for good). `VICTORY_STALE_TEXTURES=overlap`.
    Overlap,
    /// Never; a view that would be stale under [`Rule::Overlap`] is left
    /// out of the spans instead. `VICTORY_STALE_TEXTURES=0`, as before.
    Never,
}

/// The first bytes of a placed texture that are its own under
/// [`Rule::Start`]: the 4 KiB block its smallest levels share. (Of 129
/// pairs of overlapping neighbours in the listings of runs 188 and 189,
/// none starts closer than 0x2000 to the one before it.)
const HEAD: u64 = 4096;

impl Spans {
    /// The bytes of title memory a placed texture with the resource
    /// description `desc` takes (`crate::resource::placed_bytes`).
    fn bytes(&mut self, desc: &[u32; 14]) -> Option<u64> {
        if let Some(&known) = self.sizes.get(desc) {
            return known;
        }
        let bytes = crate::resource::placed_bytes(desc);
        self.sizes.insert(*desc, bytes);
        bytes
    }

    /// The starts of the spans that overlap `[start, end)`, each taken to
    /// end where the next one starts: the last span that starts before
    /// `start`, if it reaches past it at full size, and every span that
    /// starts inside.
    fn overlapping(&self, start: u64, end: u64) -> Vec<u64> {
        let before = self
            .by_start
            .range(..start)
            .next_back()
            .filter(|(_, span)| span.0 > start)
            .map(|(at, _)| *at);
        before.into_iter().chain(self.by_start.range(start..end).map(|(at, _)| *at)).collect()
    }

    /// Slot `index` holds a view of a texture in `[start, end)`. `newer`:
    /// the title wrote it now, so the slots whose views cannot be there
    /// with it ([`Rule`]) are stale: they are returned, and forgotten.
    /// Otherwise (a draw made the slot from what it held), and under
    /// [`Rule::Never`], a view that clashes with other spans is left out.
    fn note(&mut self, index: u32, start: u64, end: u64, newer: bool) -> Vec<u32> {
        let same = |span: Option<&(u64, std::collections::BTreeSet<u32>)>| span.is_some_and(|s| s.0 == end);
        if self.by_slot.get(&index) == Some(&start) && same(self.by_start.get(&start)) {
            return Vec::new();
        }
        self.forget(index);
        if end <= start {
            return Vec::new();
        }
        let rule = self.rule;
        // The spans the view cannot be there with.
        let clashing: Vec<u64> = match rule {
            Rule::Start => self
                .by_start
                .range(start.saturating_sub(HEAD - 1)..start.saturating_add(HEAD))
                .map(|(at, _)| *at)
                .collect(),
            Rule::Overlap | Rule::Never => self.overlapping(start, end),
        };
        let mut stale = Vec::new();
        for at in clashing {
            if at == start && same(self.by_start.get(&at)) {
                continue;
            }
            if !newer || rule == Rule::Never {
                return stale;
            }
            if let Some((old_end, slots)) = self.by_start.remove(&at) {
                // The first of them are said with both spans, to tell a
                // replacement from a neighbour in one launch's log.
                static SAID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                if SAID.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 48 {
                    tracing::info!(
                        slot = index,
                        start = format_args!("{start:#x}"),
                        end = format_args!("{end:#x}"),
                        stale_start = format_args!("{at:#x}"),
                        stale_end = format_args!("{old_end:#x}"),
                        stale_slots = slots.len(),
                        rule = ?rule,
                        "a placed texture view makes older views of other memory stale"
                    );
                }
                for slot in slots {
                    self.by_slot.remove(&slot);
                    stale.push(slot);
                }
            }
        }
        self.by_start.entry(start).or_insert_with(|| (end, Default::default())).1.insert(index);
        self.by_slot.insert(index, start);
        stale
    }

    /// Slot `index`'s host copy is read from title memory up to `end`
    /// only (`VICTORY_TEXTURE_LEVELS`), after [`Spans::note`].
    fn hold(&mut self, index: u32, end: u64) {
        if self.by_slot.contains_key(&index) {
            self.held.insert(index, end);
        }
    }

    /// Slot `index` holds no placed texture view any more.
    fn forget(&mut self, index: u32) {
        self.held.remove(&index);
        let Some(start) = self.by_slot.remove(&index) else {
            return;
        };
        if let Some(span) = self.by_start.get_mut(&start) {
            span.1.remove(&index);
            if span.1.is_empty() {
                self.by_start.remove(&start);
            }
        }
    }

    /// The slots whose texture's memory overlaps `[start, end)`: not those
    /// whose copy is read up to a held end at or before `start`
    /// ([`Spans::hold`]).
    fn slots_in(&self, start: u64, end: u64) -> Vec<u32> {
        self.overlapping(start, end)
            .iter()
            .filter_map(|at| self.by_start.get(at))
            .flat_map(|span| span.1.iter().copied())
            .filter(|slot| self.held.get(slot).is_none_or(|&held| held > start))
            .collect()
    }
}

/// Title memory the runtime mapped, unmapped or is about to write since a
/// texture pass last took the ranges ([`remapped`]).
static REMAPPED: Mutex<Vec<(u64, u64)>> = Mutex::new(Vec::new());

/// The lowest start and the highest end of any span of [`Spans`] so far
/// (the start is `u64::MAX` until there is one): what the runtime does to
/// memory outside is none of the texture pass's business.
static SPANNED: [std::sync::atomic::AtomicU64; 2] = [
    std::sync::atomic::AtomicU64::new(u64::MAX),
    std::sync::atomic::AtomicU64::new(0),
];

/// Since the start: slots whose view a newer view of other memory there
/// made stale; ranges of memory noted as mapped, unmapped or written;
/// ranges dropped because no pass took them; slots made due by such
/// ranges; and made slots whose memory was found unmapped (made null).
pub(crate) static STALE: [std::sync::atomic::AtomicU64; 5] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 5];

/// When a view the title writes makes older views of other memory stale
/// ([`Rule`]): where it starts in the block of their smallest levels, by
/// default; `VICTORY_STALE_TEXTURES=0`: never, as before;
/// `VICTORY_STALE_TEXTURES=overlap`: wherever their spans overlap, the rule
/// until run 188.
fn stale_rule() -> Rule {
    static RULE: std::sync::OnceLock<Rule> = std::sync::OnceLock::new();
    *RULE.get_or_init(|| match std::env::var("VICTORY_STALE_TEXTURES").as_deref() {
        Ok("0") => Rule::Never,
        Ok("overlap") => Rule::Overlap,
        _ => Rule::Start,
    })
}

/// The runtime mapped or unmapped title memory `[at, at + len)`, or is
/// about to write it through the kernel (`crate::watch`): the placed
/// textures there may have arrived, gone, or changed with no descriptor
/// written. The range is kept for the next texture pass
/// ([`HostHeap::texture_slots_remapped`]). Called with the runtime's own
/// locks held: this locks one mutex of its own and calls nothing.
pub(crate) fn remapped(at: usize, len: usize) {
    use std::sync::atomic::Ordering::Relaxed;
    /// Ranges kept until a pass takes them.
    const MOST: usize = 1 << 15;
    let (start, end) = (at as u64, at.saturating_add(len) as u64);
    if end <= SPANNED[0].load(Relaxed) || start >= SPANNED[1].load(Relaxed) {
        return;
    }
    let mut ranges = REMAPPED.lock().unwrap_or_else(|e| e.into_inner());
    STALE[1].fetch_add(1, Relaxed);
    // Pages are mapped one after the other.
    if let Some(last) = ranges.last_mut()
        && last.1 == start
    {
        last.1 = end;
        return;
    }
    if ranges.len() >= MOST {
        // No pass runs (no shader that picks textures by index is bound):
        // the slots there are looked at when they are due, as before.
        STALE[2].fetch_add(ranges.len() as u64, Relaxed);
        ranges.clear();
    }
    ranges.push((start, end));
}

/// Frames for which a slot a draw read through a table counts as a table's
/// slot ([`HostHeap::tabled`]).
const TABLED_FRAMES: u64 = 240;

/// Frames a write of a table's slot waits in the queue for the draw that
/// reads it, before the slot is taken for one shaders pick by index.
/// Frames as `crate::frame::current` counts them: in its opening cutscene
/// The title begins two or three of them per frame it presents
/// (435 begun in the 353 s of run 52's, for some 140 presented).
const TABLED_GRACE: u64 = 8;

/// In [`HostHeap::tabled`]: a draw read the slot in that frame.
const TABLED_READ: u32 = 1 << 31;

/// Since the start: writes of texture views into slots that count as a
/// table's (due later), and slots that left the queue because a draw read
/// them through a table.
pub(crate) static TABLED_WRITES: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Whether slots draws read through tables leave the queue of textures
/// picked by index; `VICTORY_TABLED_TEXTURES=1` keeps them in it as
/// before.
fn tabled_out() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TABLED_TEXTURES").is_none_or(|v| v != "1"))
}

/// Whether due slots of the queue of textures picked by index are served
/// in turns, one looked at before and one never looked at
/// ([`TextureQueue::due`]); `VICTORY_FAIR_DUE=0` serves all those looked at
/// before first, as before.
fn fair_due() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_FAIR_DUE").is_none_or(|v| v != "0"))
}

/// The most due slots a pass over textures picked by index serves ahead
/// of their turn ([`TextureQueue::due_in_order`]): the rest of a pass keeps
/// the turns that let a backlog reach every kind of slot.
const TEXTURE_FIRST_MAX: usize = 1024;

/// The title slots a pass over textures picked by index serves ahead of
/// their turn when due, from `VICTORY_TEXTURE_FIRST=<slot,...>` (decimal,
/// or hex with 0x; diagnostics builds only): a hand-picked stand-in for the
/// slots the shaders were seen to sample, to try the order with before the
/// GPU tells which they are. None when unset or empty, and the order is as
/// before.
fn texture_first() -> Option<&'static std::collections::HashSet<u32>> {
    #[cfg(feature = "diagnostics")]
    {
        static SLOTS: std::sync::OnceLock<std::collections::HashSet<u32>> = std::sync::OnceLock::new();
        let slots = SLOTS.get_or_init(|| {
            let list = std::env::var("VICTORY_TEXTURE_FIRST").unwrap_or_default();
            let slots = first_slots(&list);
            if !slots.is_empty() {
                tracing::info!(
                    "textures picked by index: {} slots served ahead of their turn when due (VICTORY_TEXTURE_FIRST)",
                    slots.len()
                );
            }
            slots
        });
        (!slots.is_empty()).then_some(slots)
    }
    #[cfg(not(feature = "diagnostics"))]
    None
}

/// Texture feedback's slots served first (`VICTORY_SEEN_FIRST=1`, and
/// only with `VICTORY_TEXTURE_FEEDBACK` set as well; off unless both): the
/// frames a slot counts as seen read for after the copy that saw it
/// (`VICTORY_SEEN_FRAMES`, 8: a read back is read a frame or two after its
/// copy, and a slot drawn every frame stays in), and the most such slots a
/// pass serves ahead of their turn (`VICTORY_SEEN_FIRST_MAX`, 1024: the
/// turns of the rest of a pass are what lets a backlog reach every kind of
/// slot, [`TextureQueue::due`]). `None`: the order and the queue are as
/// before.
pub(crate) fn seen_first() -> Option<(u64, usize)> {
    static SEEN: std::sync::OnceLock<Option<(u64, usize)>> = std::sync::OnceLock::new();
    *SEEN.get_or_init(|| {
        if std::env::var_os("VICTORY_SEEN_FIRST").is_none_or(|v| v != "1") {
            return None;
        }
        if !crate::feedback::on() {
            tracing::warn!("VICTORY_SEEN_FIRST=1 does nothing without VICTORY_TEXTURE_FEEDBACK=1 or 2");
            return None;
        }
        let number = |name: &str, default: u64| {
            std::env::var(name).ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(default)
        };
        let frames = number("VICTORY_SEEN_FRAMES", 8).max(1);
        let most = number("VICTORY_SEEN_FIRST_MAX", TEXTURE_FIRST_MAX as u64) as usize;
        tracing::info!(
            frames,
            most,
            "textures picked by index: slots the shaders were seen reading in the last {frames} frames are served ahead of \
             their turn when due, at most {most} a pass, and a null one not queued is queued (VICTORY_SEEN_FIRST)"
        );
        Some((frames, most))
    })
}

/// A whole host copy being made in place of one made small
/// ([`HostHeap::upgrade_start`]): the title texture, its small copy's host
/// texture by address, the whole copy, the heap whose slots show it (by
/// address, compared only), and the number of the submission its upload
/// went in (0 until the list is submitted).
pub(crate) struct Upgrade {
    resource: usize,
    small: usize,
    whole: std::sync::Arc<crate::resource::HostTexture>,
    heap: usize,
    number: std::sync::Arc<std::sync::atomic::AtomicU64>,
    /// `VICTORY_TEXTURE_LEVELS`: a copy the rule cut, grown
    /// (`crate::levels::GROWN`), not one made small.
    grow: bool,
}

// SAFETY: D3D12 objects are free-threaded; all access is under the mutex.
unsafe impl Send for Upgrade {}

/// The upgrades under way.
static UPGRADES: std::sync::Mutex<Vec<Upgrade>> = std::sync::Mutex::new(Vec::new());

/// The most upgrades under way at once.
const UPGRADES_MOST: usize = 64;

/// The most null slots seen read that [`HostHeap::texture_slots_seen`]
/// puts in the queue of textures picked by index in a frame.
pub(crate) const SEEN_QUEUED_MAX: usize = 256;

/// How many slots at the start of `due` ([`TextureQueue::due_in_order`]
/// with `first` and `first_max`) were served ahead of their turn: those
/// `first` holds for, up to the cut. A marked slot past the cut may come
/// right after the led ones in its own turn, so the run of marked slots
/// alone can count more than were led.
fn led(due: &[(u32, u64, usize)], first: &dyn Fn(u32) -> bool, first_max: usize) -> usize {
    due.iter().take_while(|d| first(d.0)).count().min(first_max)
}

/// [`TextureQueue::due_in_order`] (in turns when `fair`) with the slots
/// `marks` holds for served first (it says whether a slot is in the
/// `VICTORY_TEXTURE_FIRST` list, and whether the shaders were seen reading
/// it), at most `first_max`: the order, how many at its start were led
/// ([`led`]), and for each of those whether it was seen read. `marks` is
/// asked once per due slot, so a stamp that changes meanwhile (the
/// present's thread reads the read backs) cannot make the count and the
/// order disagree.
#[allow(clippy::type_complexity)]
fn first_in_order(
    queue: &TextureQueue,
    frame: u64,
    max: usize,
    fair: bool,
    first_max: usize,
    marks: &dyn Fn(u32) -> (bool, bool),
) -> (Vec<(u32, u64, usize)>, usize, Vec<bool>) {
    let marked = std::cell::RefCell::new(std::collections::HashMap::<u32, bool>::new());
    let first = |index: u32| {
        let (listed, sampled) = marks(index);
        if listed || sampled {
            marked.borrow_mut().insert(index, sampled);
        }
        listed || sampled
    };
    let due = queue.due_in_order(frame, max, fair, &first, first_max);
    let marked = marked.into_inner();
    let ahead = led(&due, &|index| marked.contains_key(&index), first_max);
    let sampled = due[..ahead].iter().map(|d| marked.get(&d.0).copied().unwrap_or(false)).collect();
    (due, ahead, sampled)
}

/// The slots of a `VICTORY_TEXTURE_FIRST` list ([`texture_first`]); what
/// does not parse is left out.
#[cfg(any(feature = "diagnostics", test))]
fn first_slots(list: &str) -> std::collections::HashSet<u32> {
    list.split(',')
        .map(str::trim)
        .filter_map(|s| match s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
            Some(hex) => u32::from_str_radix(hex, 16).ok(),
            None => s.parse().ok(),
        })
        .collect()
}

/// What the queue of textures picked by index knows of a title slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Waiting {
    /// The frame from which the slot is due.
    due: u64,
    /// The frame it was written in.
    written: u64,
    /// Which write of the queue put it here: the pass hands it back with
    /// what it did, so a slot written again meanwhile stays as written.
    write: u64,
    /// Looks in a row that found nothing to upload (its memory not mapped,
    /// or no more of it than at the last upload).
    looks: u8,
    /// Bytes of its memory that were mapped when it was last uploaded
    /// without all of it there; 0: not uploaded yet.
    mapped: u64,
    /// For a slot uploaded whole and looked at again
    /// ([`TextureQueue::recheck`]): where its memory is (address, bytes),
    /// the fingerprint it had at the upload, how many looks found it
    /// unchanged, and the frame of the upload. A fingerprint of 0: none.
    checked: (u64, u64, u64, u8, u64),
    /// The frame from which it was first due since it was written, for the
    /// time to its first upload ([`TextureQueue::uploaded`]); `None` once
    /// that upload was counted.
    first_due: Option<u64>,
    /// Its host copy was let go for room (`crate::room`) and the slot made
    /// null: served in a turn of its own ([`TextureQueue::let_go`],
    /// [`DUE_LET_GO`]) until it is uploaded again.
    room: bool,
}

impl Waiting {
    /// First due at `due`, or at the frame it was `written` in if that is
    /// later: a title's write is due at once (`due` 0), and a first due of
    /// 0 made every wait count from the run's first frame (the oldest first
    /// due 679 frames ago at frame 679, k1).
    fn new(due: u64, written: u64, write: u64) -> Self {
        let first_due = Some(due.max(written));
        Waiting { due, written, write, looks: 0, mapped: 0, checked: (0, 0, 0, 0, 0), first_due, room: false }
    }

    /// Its class in the queue ([`DUE_CLASSES`]).
    fn class(&self) -> usize {
        if self.room {
            DUE_LET_GO
        } else if self.checked.2 != 0 {
            DUE_RECHECK
        } else if self.mapped > 0 {
            DUE_PARTLY
        } else if self.looks > 0 {
            DUE_AWAY
        } else {
            DUE_FRESH
        }
    }
}

/// The classes of slots in the queue of textures picked by index: never
/// looked at since written (fresh); looked at and found without memory
/// (waiting for it); uploaded in part; uploaded whole and waiting for a
/// look at whether the title filled it afterwards (recheck). The last
/// three are the queue's "again" ([`TextureQueue::due`]). Then the slots
/// whose host copy was let go for room (`crate::room`), whatever else they
/// are, until uploaded again: counted apart, so that re-uploads of what was
/// let go do not pass for fresh textures.
pub(crate) const DUE_FRESH: usize = 0;
pub(crate) const DUE_AWAY: usize = 1;
pub(crate) const DUE_PARTLY: usize = 2;
pub(crate) const DUE_RECHECK: usize = 3;
pub(crate) const DUE_LET_GO: usize = 4;
pub(crate) const DUE_CLASSES: usize = 5;

/// The class of a wait of `frames` frames from a slot's first being due
/// to its first upload: under 1, under 10, under 100, longer.
pub(crate) fn wait_class(frames: u64) -> usize {
    match frames {
        0 => 0,
        1..10 => 1,
        10..100 => 2,
        _ => 3,
    }
}

/// The band of a due slot's age, `frames` since it was first due:
/// under 10, under 100, under 1000, longer ([`TextureQueue::due_ages`]).
pub(crate) fn age_band(frames: u64) -> usize {
    match frames {
        0..10 => 0,
        10..100 => 1,
        100..1000 => 2,
        _ => 3,
    }
}

/// The queue of title slots whose texture view waits to be brought up to
/// date for shaders that pick textures by index: which are due, and in
/// which order (no host heap needed, so it is tested without one).
#[derive(Default)]
pub(crate) struct TextureQueue {
    slots: std::collections::BTreeMap<u32, Waiting>,
    writes: u64,
}

impl TextureQueue {
    /// A texture view was written into slot `index` in `frame`, due from
    /// frame `due`. `seen`: it was not written, a draw or the pass made
    /// the host slot from a view the queue may hold already, which then
    /// stays as it is.
    fn written(&mut self, index: u32, frame: u64, due: u64, seen: bool) {
        if seen && self.slots.contains_key(&index) {
            return;
        }
        self.writes += 1;
        let write = self.writes;
        self.slots.insert(index, Waiting::new(due, frame, write));
    }

    fn remove(&mut self, index: u32) {
        self.slots.remove(&index);
    }

    /// Of `slots`, how many are due at `frame`, and how many of those
    /// were first due `frames` frames or more before it (texture
    /// feedback's census, `HostHeap::feedback_census`).
    fn due_among(&self, slots: &[u32], frame: u64, frames: u64) -> (u64, u64) {
        let (mut due, mut waiting) = (0, 0);
        for w in slots.iter().filter_map(|i| self.slots.get(i)) {
            if w.due <= frame {
                due += 1;
                if w.first_due.is_some_and(|first| frame.saturating_sub(first) >= frames) {
                    waiting += 1;
                }
            }
        }
        (due, waiting)
    }

    /// Up to `max` slots due at `frame`, each with its write number, in
    /// the order to serve them:
    /// - the ones looked at before (their memory was not mapped, or only
    ///   part of it, or a recheck), newest write first: the look is a
    ///   query, and memory that has arrived since is what the title
    ///   streamed in last;
    /// - the others, the newest write first and the oldest next, in turns:
    ///   slot order served the low slots of a backlog of 25,000-40,000
    ///   while the textures of the shot on screen waited (run 52: 98% of
    ///   the drawn pixels had no colour texture in the first 3D frames);
    /// - the two kinds one after the other, a slot looked at before first
    ///   ([`fair_due`]). With all those looked at before first, as it was,
    ///   they took more than half of each pass in the opening cutscene's
    ///   backlog (m38, earlylive: 1,600-2,700 of them due against
    ///   9,949-20,747 never looked at), the pass's bytes and time cut the
    ///   rest, and most first uploads waited 100 frames or more;
    /// - the slots whose host copy was let go for room
    ///   ([`TextureQueue::let_go`]), newest first, in a third turn (after
    ///   those looked at before, when not `fair`): such a slot showed a
    ///   texture until room was made, and a backlog of fresh slots kept it
    ///   null for good when it was served after them all.
    #[cfg(test)]
    fn due(&self, frame: u64, max: usize) -> Vec<(u32, u64)> {
        self.due_classed(frame, max).into_iter().map(|(index, write, _)| (index, write)).collect()
    }

    /// [`TextureQueue::due`], each with its class ([`DUE_CLASSES`]).
    fn due_classed(&self, frame: u64, max: usize) -> Vec<(u32, u64, usize)> {
        self.due_in_order(frame, max, fair_due(), &|_| false, 0)
    }

    /// [`TextureQueue::due_classed`], the two kinds in turns when `fair`,
    /// else those looked at before first.
    ///
    /// The due slots for which `first` holds, at most `first_max` of them,
    /// come before all the others, newest write first; each keeps its
    /// class, so the counts by class mean what they did. Past `first_max`,
    /// the newest such slots come first and the rest are served in the
    /// turn of their kind, as if `first` did not hold for them. With
    /// `first_max` 0 (as [`TextureQueue::due_classed`] passes) `first` is
    /// never asked and the order is the one above: the hook for slots the
    /// shaders were seen to sample, which wait in the turns of a backlog
    /// of tens of thousands of slots otherwise.
    fn due_in_order(
        &self,
        frame: u64,
        max: usize,
        fair: bool,
        first: &dyn Fn(u32) -> bool,
        first_max: usize,
    ) -> Vec<(u32, u64, usize)> {
        let mut again: Vec<(usize, u32, u64)> = Vec::new();
        let mut fresh: Vec<(usize, u32, u64)> = Vec::new();
        let mut let_go: Vec<(usize, u32, u64)> = Vec::new();
        let mut seen: Vec<(usize, u32, u64)> = Vec::new();
        // The turn a slot is served in when not first: 0 looked at before,
        // 1 never looked at, 2 let go for room.
        let kind = |w: &Waiting| {
            if w.room {
                2
            } else if w.looks > 0 || w.mapped > 0 {
                0
            } else {
                1
            }
        };
        for (&index, w) in self.slots.iter().filter(|(_, w)| w.due <= frame) {
            let class = w.class();
            let to = if first_max > 0 && first(index) {
                &mut seen
            } else {
                match kind(w) {
                    2 => &mut let_go,
                    0 => &mut again,
                    _ => &mut fresh,
                }
            };
            to.push((class, index, w.write));
        }
        // By the number of the write, counted over the run.
        let newest_first = |a: &(usize, u32, u64), b: &(usize, u32, u64)| b.2.cmp(&a.2);
        seen.sort_unstable_by(newest_first);
        // Those past the cut go back to their turns, before those are
        // sorted.
        for (class, index, write) in seen.drain(first_max.min(seen.len())..) {
            let to = match kind(&self.slots[&index]) {
                2 => &mut let_go,
                0 => &mut again,
                _ => &mut fresh,
            };
            to.push((class, index, write));
        }
        again.sort_unstable_by(newest_first);
        fresh.sort_unstable_by(newest_first);
        let_go.sort_unstable_by(newest_first);
        let mut fresh_order: Vec<(u32, u64, usize)> = Vec::with_capacity(fresh.len().min(max));
        let (mut new, mut old) = (0, fresh.len());
        while new < old && fresh_order.len() < max {
            fresh_order.push((fresh[new].1, fresh[new].2, fresh[new].0));
            new += 1;
            if new < old && fresh_order.len() < max {
                old -= 1;
                fresh_order.push((fresh[old].1, fresh[old].2, fresh[old].0));
            }
        }
        let mut again_order = again.iter().map(|&(class, index, write)| (index, write, class));
        let mut let_go_order = let_go.iter().map(|&(class, index, write)| (index, write, class));
        let mut order: Vec<(u32, u64, usize)>;
        if fair {
            let mut fresh_order = fresh_order.into_iter();
            order = Vec::with_capacity(seen.len() + max.min(again.len() + fresh.len() + let_go.len()));
            order.extend(seen.iter().map(|&(class, index, write)| (index, write, class)));
            while order.len() < max {
                let (a, l, b) = (again_order.next(), let_go_order.next(), fresh_order.next());
                if a.is_none() && l.is_none() && b.is_none() {
                    break;
                }
                order.extend(a);
                order.extend(l);
                order.extend(b);
            }
        } else {
            order = seen.iter().map(|&(class, index, write)| (index, write, class)).collect();
            order.extend(again_order);
            order.extend(let_go_order);
            order.extend(fresh_order);
        }
        order.truncate(max);
        order
    }

    /// The host copy title slot `index` showed was let go for room in
    /// `frame` (`crate::room`) and the slot made null: due again from the
    /// next frame, in the turn of such slots ([`TextureQueue::due`]).
    /// A slot that waits for its first upload since the title wrote it, or
    /// for its memory, stays as it is: it is served as before. One uploaded
    /// in part or waiting for a look again is due as let go: what was
    /// uploaded is gone, and a look that finds nothing new would leave the
    /// slot null.
    fn let_go(&mut self, index: u32, frame: u64) {
        self.let_go_until(index, frame, frame + 1);
    }

    /// [`TextureQueue::let_go`], due from frame `due`: a slot nobody read
    /// lately whose copy went by `crate::room::unread_on` is not served
    /// again at once, for nothing, but later, or as soon as texture
    /// feedback sees it read ([`TextureQueue::seen`]). It stays in the
    /// queue all the same: feedback does not see every read by index, and
    /// a slot out of the queue would stay null until the title wrote it.
    fn let_go_until(&mut self, index: u32, frame: u64, due: u64) {
        if self.slots.get(&index).is_some_and(|w| !w.room && w.mapped == 0 && w.checked.2 == 0) {
            return;
        }
        self.writes += 1;
        let mut w = Waiting::new(due, frame, self.writes);
        // Not a first upload since a write.
        w.first_due = None;
        w.room = true;
        self.slots.insert(index, w);
    }

    /// Whether texture feedback seeing slot `index` read at `frame` puts it
    /// in the queue or makes it due ([`TextureQueue::seen`]): not in the
    /// queue, or let go for room and due later than the next frame (only
    /// [`TextureQueue::let_go_until`] does that; [`TextureQueue::let_go`]'s
    /// are due the frame after theirs).
    fn seen_queues(&self, index: u32, frame: u64) -> bool {
        self.slots.get(&index).is_none_or(|w| w.room && w.due > frame + 1)
    }

    /// Whether slot `index` waits because its host copy was let go for
    /// room ([`TextureQueue::let_go`]).
    #[cfg(test)]
    fn let_go_for_room(&self, index: u32) -> bool {
        self.slots.get(&index).is_some_and(|w| w.room)
    }

    /// Slot `index` (as handed out with `write`) is being uploaded in
    /// `frame`: the frames since it was first due, if this is its first
    /// upload since it was written.
    /// A slot let go for room is one as any other from here on.
    fn uploaded(&mut self, index: u32, write: u64, frame: u64) -> Option<u64> {
        let w = self.same(index, write)?;
        w.room = false;
        w.first_due.take().map(|due| frame.saturating_sub(due))
    }

    /// The entry of `index` if it is still the write the pass was handed.
    fn same(&mut self, index: u32, write: u64) -> Option<&mut Waiting> {
        self.slots.get_mut(&index).filter(|w| w.write == write)
    }

    /// Slot `index` is up to date: out of the queue until written again.
    fn done(&mut self, index: u32, write: u64) {
        if self.same(index, write).is_some() {
            self.slots.remove(&index);
        }
    }

    /// Nothing to upload at slot `index` now: looked at again after 1, 2,
    /// 4, ... frames, at most `most`.
    fn later(&mut self, index: u32, write: u64, frame: u64, most: u64) {
        if let Some(w) = self.same(index, write) {
            w.due = frame + (1u64 << w.looks.min(16)).min(most.max(1));
            w.looks = w.looks.saturating_add(1);
        }
    }

    /// Slot `index` was uploaded with `mapped` bytes of its memory there,
    /// not all of it: looked at again from frame `due`.
    fn partly(&mut self, index: u32, write: u64, due: u64, mapped: u64) {
        if let Some(w) = self.same(index, write) {
            (w.due, w.looks, w.mapped) = (due, 0, mapped.max(1));
        }
    }

    /// Slot `index` was uploaded whole from memory `at` (address, bytes)
    /// with fingerprint `print`: looked at again from frame `due`, for a
    /// title that fills a texture's memory after it wrote the view (the
    /// `looks`-th such look; `uploaded` is the upload's frame).
    #[allow(clippy::too_many_arguments)]
    fn recheck(&mut self, index: u32, write: u64, due: u64, at: (u64, u64), print: u64, looks: u8, uploaded: u64) {
        if let Some(w) = self.same(index, write) {
            (w.due, w.looks, w.mapped) = (due, 1, 0);
            w.checked = (at.0, at.1, print, looks, uploaded);
        }
    }

    /// What [`TextureQueue::recheck`] noted of slot `index`, if it is
    /// waiting for such a look.
    fn checked(&self, index: u32) -> Option<(u64, u64, u64, u8, u64)> {
        self.slots.get(&index).map(|w| w.checked).filter(|c| c.2 != 0)
    }

    /// Slot `index` (as handed out with `write`), waiting for such a look,
    /// keeps what was noted of it but its print, which is `print` (not 0):
    /// its class, due frame and looks stay as they are.
    fn reprint(&mut self, index: u32, write: u64, print: u64) {
        if let Some(w) = self.same(index, write).filter(|w| w.checked.2 != 0 && print != 0) {
            w.checked.2 = print;
        }
    }

    /// Slot `index`, called done, whose memory `at` (address, bytes) a look
    /// found changed since (`crate::relook`, `VICTORY_TEXTURE_DONE_LOOKS`):
    /// back in the queue, due at `frame`, waiting for a look after a whole
    /// upload in frame `uploaded` with print `print` (one its memory does
    /// not have now): that look finds it changed and it is uploaded again,
    /// the usual looks after. Not a first upload since a write. A slot the
    /// queue holds already stays as it is. Returns whether it was put in.
    fn again(&mut self, index: u32, frame: u64, at: (u64, u64), print: u64, uploaded: u64) -> bool {
        if self.slots.contains_key(&index) || print == 0 {
            return false;
        }
        self.writes += 1;
        let mut w = Waiting::new(frame, frame, self.writes);
        w.first_due = None;
        w.looks = 1;
        w.checked = (at.0, at.1, print, 0, uploaded);
        self.slots.insert(index, w);
        true
    }

    /// [`TextureQueue::again`], with the write the slot was put in as
    /// (which the pass hands back with its look at it: the pop-out census
    /// tells the put-back from a title write by it, `crate::popout`).
    fn put_back(&mut self, index: u32, frame: u64, at: (u64, u64), print: u64, uploaded: u64) -> Option<u64> {
        self.again(index, frame, at, print, uploaded).then_some(self.writes)
    }

    /// The memory slot `index`'s texture lies in was mapped, unmapped or
    /// written in `frame`: the slot is looked at from frame `due` as one
    /// written now, whatever was known of it (a pass at work on it does
    /// not take it out).
    fn changed(&mut self, index: u32, frame: u64, due: u64) {
        self.writes += 1;
        let write = self.writes;
        let old = self.slots.get(&index);
        // Not uploaded since it was written: the wait goes on from its
        // first being due.
        let first = old.and_then(|w| w.first_due).map_or(due, |first| first.min(due));
        let due = old.map_or(due, |w| w.due.min(due));
        let mut w = Waiting::new(due, frame, write);
        w.first_due = Some(first);
        self.slots.insert(index, w);
    }

    /// Slots `slots` were seen read by the title's shaders while null and
    /// not in the queue: each not in it now is put in, due at `frame`, as
    /// one written then ([`TextureQueue::changed`]). One that is in the
    /// queue already stays as it is: `changed` would start it afresh and
    /// forget its looks and what was mapped at its last upload; but one
    /// let go for room as unread and due later
    /// ([`TextureQueue::let_go_until`]) is due at `frame`. Returns how many
    /// were put in or made due.
    fn seen(&mut self, slots: &[u32], frame: u64) -> usize {
        let mut n = 0;
        for &index in slots {
            if !self.slots.contains_key(&index) {
                self.changed(index, frame, frame);
                n += 1;
            } else if let Some(w) = self.slots.get_mut(&index).filter(|w| w.room && w.due > frame + 1) {
                // Let go for room as unread, due later
                // ([`TextureQueue::let_go_until`]): read now, due now. The
                // rule was wrong about it (`crate::room::UNREAD`).
                w.due = frame;
                n += 1;
                crate::room::UNREAD[3].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
        }
        n
    }

    /// Bytes of slot `index`'s memory that were mapped at its last upload
    /// (0: not uploaded, or all of it was).
    fn mapped(&self, index: u32) -> u64 {
        self.slots.get(&index).map_or(0, |w| w.mapped)
    }

    /// The slots due at `frame` by [`age_band`] of the frames since each was
    /// first due (since it was due, for one uploaded since its write): the
    /// four bands of those for which `read` holds (texture feedback saw them
    /// read lately), then the four of the others.
    fn due_ages(&self, frame: u64, read: &dyn Fn(u32) -> bool) -> [u64; 8] {
        let mut bands = [0u64; 8];
        for (&index, w) in self.slots.iter().filter(|(_, w)| w.due <= frame) {
            let age = frame.saturating_sub(w.first_due.unwrap_or(w.due));
            bands[if read(index) { 0 } else { 4 } + age_band(age)] += 1;
        }
        bands
    }

    /// For the frame line: slots in the queue; of them due at `frame`;
    /// waiting for their memory (looked at, never uploaded); uploaded in
    /// part; and the frames the oldest due one has waited since its write.
    /// Then the due ones by class ([`DUE_CLASSES`]), and the frames the
    /// oldest due fresh one has waited since it was first due.
    fn census(&self, frame: u64) -> [u64; 11] {
        let mut c = [self.slots.len() as u64, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
        for w in self.slots.values() {
            if w.mapped > 0 {
                c[3] += 1;
            } else if w.looks > 0 {
                c[2] += 1;
            }
            if w.due <= frame {
                c[1] += 1;
                c[4] = c[4].max(frame.saturating_sub(w.written));
                let class = w.class();
                c[5 + class] += 1;
                if class == DUE_FRESH {
                    c[10] = c[10].max(frame.saturating_sub(w.first_due.unwrap_or(w.due)));
                }
            }
        }
        c
    }
}

/// Whether `view` is of a texture the title may fill itself: a texture it
/// placed in memory, or a texture object.
pub(crate) fn is_texture_view(view: &View) -> bool {
    match view {
        View::Placed(false, resource, _) => resource[0] != 1,
        View::Shader(r, _) => crate::resource::buffer_bytes(*r as crate::object::This).is_none(),
        _ => false,
    }
}

/// Texture views left null because they name no format and the host copy
/// is typeless ([`fits`]), since the start: whoever made the view, the
/// title or we, it reads 0 everywhere without a word in the log.
pub(crate) static UNFORMATTED_TYPELESS_VIEWS: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

/// Buffer views left null because the host would refuse them
/// ([`buffer_view_ok`]), since the start.
pub(crate) static REFUSED_VIEWS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Whether the host device is gone, and why (the first time it is asked
/// after that): for passes that make many views, to name the one that did
/// it.
pub(crate) fn device_removed() -> Option<String> {
    let host = host()?;
    // SAFETY: a plain query.
    let reason = unsafe { host.device.GetDeviceRemovedReason() };
    reason.err().map(|e| e.to_string())
}

/// Writes of title view-heap slots with a placed texture view and with a
/// view of a texture object, since the start (diagnostic counts).
pub(crate) static PLACED_TEXTURE_SLOTS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub(crate) static OBJECT_TEXTURE_SLOTS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Bytes per element of a buffer view, as the console's descriptor holds
/// them for indexed reads (structured: the stride; raw: 1, the index is the
/// byte; typed: the format's); `None` if `view` is not a buffer view.
fn view_stride(view: &View) -> Option<u32> {
    let (stride, raw, format) = buffer_fields(view)?;
    Some(if stride > 0 {
        stride
    } else if raw {
        1
    } else {
        crate::resource::element(format.0 as u32).map_or(0, |(bytes, _)| bytes as u32)
    })
}

/// A buffer view's structure stride, raw flag and format; `None` if `view`
/// is not a buffer view.
fn buffer_fields(view: &View) -> Option<(u32, bool, DXGI_FORMAT)> {
    const BUFFER: u32 = 1;
    let (words, unordered): (&[u32; 10], bool) = match view {
        View::Shader(_, Some(d)) if d[1] == BUFFER => (d, false),
        View::Unordered(_, _, Some(d)) if d[1] == BUFFER => (d, true),
        View::Placed(unordered, resource, d) if resource[0] == BUFFER => {
            (d[..10].try_into().ok()?, *unordered)
        }
        _ => return None,
    };
    // SAFETY: buffer views' union members.
    Some(unsafe {
        if unordered {
            let d = uav_desc(words);
            let b = d.Anonymous.Buffer;
            (b.StructureByteStride, b.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0, d.Format)
        } else {
            let d = srv_desc(words);
            let b = d.Anonymous.Buffer;
            (b.StructureByteStride, b.Flags.0 & D3D12_BUFFER_SRV_FLAG_RAW.0 != 0, d.Format)
        }
    })
}

/// The format-kind bits of a buffer view for the table of strides
/// (`VICTORY_D16_VIEW_KIND=1`, upstream 4243a96a): a typed view (no
/// structure stride, not raw) of an integer format gets `VIEW_INTEGER`, a
/// signed one also `VIEW_SIGNED`; anything else none. Translated shaders
/// pass 16-bit typed data of such views as bits, not as halves
/// (`victory_shader::emit::d16_view_kind_on`).
fn view_kind(view: &View) -> u32 {
    use victory_shader::emit::{VIEW_INTEGER, VIEW_SIGNED};
    let Some((0, false, format)) = buffer_fields(view) else {
        return 0;
    };
    match integer_format(format.0 as u32) {
        Some(true) => VIEW_INTEGER | VIEW_SIGNED,
        Some(false) => VIEW_INTEGER,
        None => 0,
    }
}

/// Dwords of a view heap's table of strides: with
/// `VICTORY_D16_VIEW_KIND=1` also the view kinds of its dynamic slots, past
/// the title's ([`victory_shader::emit::VIEW_KINDS_COUNT`]).
fn kinds_dwords() -> u32 {
    if victory_shader::emit::d16_view_kind_on() {
        victory_shader::emit::VIEW_KINDS_COUNT
    } else {
        victory_shader::emit::SLOT_STRIDES_COUNT
    }
}

/// What a write of a dynamic slot puts in the table of strides and view
/// kinds (`VICTORY_D16_VIEW_KIND=1`): a view's stride and format kind, the
/// word [`HostHeap::note_buffer`] puts for a title slot; 0 for nothing of
/// the title's (a constant buffer of ours, a null or raw view, a slot
/// given back).
fn dynamic_word(view: Option<&View>) -> u32 {
    view.map_or(0, |v| view_stride(v).unwrap_or(0) | view_kind(v))
}

/// The dword of the table of strides and view kinds
/// (`VICTORY_D16_VIEW_KIND=1`, [`victory_shader::emit::VIEW_KINDS_COUNT`]
/// dwords) shaders read for host slot `index` of a view heap whose dynamic
/// slots are `first_dynamic..first_dynamic + dynamic`, given to shaders
/// by `layout` ([`victory_shader::emit::view_kind_word`]); `None` for a
/// slot that is not a dynamic one (title slots are
/// [`HostHeap::note_buffer`]'s), or whose index shaders read clamped onto
/// the dword no slot writes.
fn dynamic_kind_word(
    first_dynamic: u32,
    dynamic: u32,
    layout: Option<victory_shader::emit::ViewLayout>,
    index: u32,
) -> Option<u32> {
    use victory_shader::emit::{SLOT_STRIDES_COUNT, view_kind_word};
    index.checked_sub(first_dynamic).filter(|&k| k < dynamic)?;
    let shader = layout.map_or(index, |l| l.shader_index(index));
    let word = view_kind_word(shader);
    (word != SLOT_STRIDES_COUNT - 1).then_some(word)
}

/// Puts `word` in the table of strides and view kinds `table` (`len`
/// dwords) for each dynamic host slot of `first..first + n`
/// ([`dynamic_kind_word`]).
///
/// # Safety
///
/// `table` is valid for writes of `len` dwords.
unsafe fn put_dynamic_words(
    table: *mut u32,
    len: u32,
    (first_dynamic, dynamic, layout): (u32, u32, Option<victory_shader::emit::ViewLayout>),
    first: u32,
    n: u32,
    word: u32,
) {
    for index in first..first.saturating_add(n) {
        if let Some(at) = dynamic_kind_word(first_dynamic, dynamic, layout, index).filter(|&at| at < len) {
            // SAFETY: inside the table (the caller's); shaders read it
            // while we write (a dword, either value is one the slot had).
            unsafe { table.add(at as usize).write_volatile(word) };
        }
    }
}

/// Whether a DXGI format is an integer one, and if so whether signed:
/// `Some(false)` for `UINT`, `Some(true)` for `SINT`, `None` otherwise.
fn integer_format(format: u32) -> Option<bool> {
    match format {
        3 | 7 | 12 | 17 | 25 | 30 | 36 | 42 | 50 | 57 | 62 => Some(false),
        4 | 8 | 14 | 18 | 32 | 38 | 43 | 52 | 59 | 64 => Some(true),
        _ => None,
    }
}

/// Host heaps' GPU ranges (start, bytes, bytes per slot, sampler), for
/// device-removed reports: a shader indexing a heap past its end faults.
static GPU_RANGES: Mutex<Vec<(u64, u64, u64, bool)>> = Mutex::new(Vec::new());

/// For device-removed reports: where host GPU address `va` lies against
/// the host descriptor heaps.
pub(crate) fn near_heaps(va: u64) -> String {
    let ranges = GPU_RANGES.lock().unwrap_or_else(|e| e.into_inner());
    let mut text = String::new();
    for &(start, bytes, step, sampler) in ranges.iter() {
        let kind = if sampler { "sampler" } else { "view" };
        let place = if va < start {
            format!("{:#x} below", start - va)
        } else if va < start + bytes {
            format!("inside, slot {}", (va - start) / step)
        } else {
            format!("{:#x} past its end (slot {})", va - start - bytes, (va - start) / step)
        };
        text.push_str(&format!("; {kind} heap {start:#x}+{bytes:#x}: {place}"));
    }
    text
}

/// The host's limit for shader-visible view heaps on resource binding
/// tiers 1 and 2; tier 3 hardware may take more.
const PORTABLE_VIEWS: u32 = 1_000_000;

/// The size of every host view heap on a host that takes more than
/// [`PORTABLE_VIEWS`] (AMD): the title's heap (a little over 1,000,000
/// views in the retail game) plus [`DYNAMIC`] fits with room to spare, and
/// the last slot is the null slot every view index at or past it reads.
const UNCAPPED_VIEWS: u32 = 1 << 21;

/// Picks, once, the null slot at the end of every host view heap and tells
/// the translator now (`set_view_heap_limit`) instead of when the title's
/// heap is made: a shader keeps the limit it was translated with, and the
/// title makes 25 pipelines (their shaders translated at once) before it
/// makes its view heap. Called before a shader is translated and before a
/// view heap is made.
///
/// Every host clamps. A host that caps view heaps at [`PORTABLE_VIEWS`]
/// (NVIDIA) hung on a view index past the heap; one that does not (AMD
/// RDNA3, RX 7900 XT) took a page fault and removed the device on entering
/// the world: a compute program read view slot 16,777,088 (0xffff80) of a
/// heap of 1,507,328, past its end. Unclamped, that index is undefined on
/// any host.
pub(crate) fn probe_view_limit() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let Some(host) = host() else { return };
        let fits = |count: u32| {
            // SAFETY: plain heap creation; the heap is released at once.
            let made: windows::core::Result<ID3D12DescriptorHeap> = unsafe {
                host.device
                    .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                        Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                        NumDescriptors: count,
                        Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                        NodeMask: 0,
                    })
            };
            made.is_ok()
        };
        let views = if fits(UNCAPPED_VIEWS) {
            UNCAPPED_VIEWS
        } else {
            PORTABLE_VIEWS
        };
        tracing::info!(
            views,
            "host view heaps hold {views} views; view indices are clamped to the null slot at the end from the first shader on"
        );
        victory_shader::emit::set_view_heap_limit(views - 1);
        // Title view indices apart from the dynamic slots (on unless
        // `VICTORY_VIEW_REMAP=0`; part of the shader cache's key).
        let remap = std::env::var_os("VICTORY_VIEW_REMAP").is_none_or(|v| v != "0");
        victory_shader::emit::set_view_remap(remap);
        // Texture feedback (off unless `VICTORY_TEXTURE_FEEDBACK=1` or `2`;
        // part of the shader cache's key): the translator marks only once
        // the buffers behind `u252` exist (`crate::feedback`), so no
        // program it translates writes marks nothing backs.
        // shortcut: when they cannot be made, programs translated in this
        // run are cached under the switch's key without marks.
        let feedback = texture_feedback_switch();
        let feedback = if feedback != 0 && !crate::feedback::init(host) { 0 } else { feedback };
        victory_shader::emit::set_texture_feedback(feedback);
        // `VICTORY_FEEDBACK_MESH`: its startup line, beside the marks'.
        crate::feedback_mesh::on();
        match victory_shader::emit::view_layout() {
            Some(l) => tracing::info!(
                title_slots = l.title_slots,
                first_dynamic = l.first_dynamic,
                dynamic_index = victory_shader::emit::DYNAMIC_VIEW_BASE,
                "view indices: title slots below {}, the dynamic slots from {} reached by indices from {}, all else the null slot",
                l.title_slots,
                l.first_dynamic,
                victory_shader::emit::DYNAMIC_VIEW_BASE
            ),
            None => tracing::info!(remap, "view indices: title and dynamic slots share the index range (VICTORY_VIEW_REMAP=0)"),
        }
    });
}

/// `VICTORY_TEXTURE_FEEDBACK`: which programs translated from now on mark
/// the view indices of the textures they read
/// (`victory_shader::emit::set_texture_feedback`): `1` all but mesh
/// programs, `2` those that already have a UAV; unset or anything else,
/// none (0). Mesh programs too with `VICTORY_FEEDBACK_MESH=1`
/// (`crate::feedback_mesh`).
pub(crate) fn texture_feedback_switch() -> u8 {
    match std::env::var("VICTORY_TEXTURE_FEEDBACK").as_deref() {
        Ok("1") => 1,
        Ok("2") => 2,
        _ => 0,
    }
}

/// Slots past the title's in a view heap, for tables a draw needs made
/// afresh (constant buffers copied per draw). A list holds the slots it
/// took until it is reset (its submissions have run) or released.
/// 2^16 ran out in the world ("no free dynamic descriptor slots", run 11;
/// upstream PR #336 takes 2^18). On a host heap capped at 1,000,000 views
/// (NVIDIA) these come out of the title's slots, whose highest seen is
/// about 720,000: 2^17 left 868,000 of them, and ran out in the opening
/// cutscene (a frame asks for up to 16,000 tables while the frame before
/// still holds its own; a draw refused its table read slots never made
/// for it, and the card stopped within frames). 2^18 leaves 737,000; a
/// table past them is made afresh in these slots like any other.
pub(crate) const DYNAMIC: u32 = victory_shader::emit::DYNAMIC_VIEWS;

/// Where a view heap of `count` title slots keeps the title's slots and the
/// dynamic ones, on a host heap whose last slot is `null` (0: no limit):
/// the title slots it has room for, and the first dynamic slot. With a
/// `layout` (shaders keep title indices apart from the dynamic slots) the
/// dynamic slots lie at its fixed place and title slots stop before its
/// null title slot; without one they follow the title slots, which on a
/// capped heap leaves the title's slots from there on reading them.
fn view_slots(count: u32, null: u32, layout: Option<victory_shader::emit::ViewLayout>) -> (u32, u32) {
    match layout {
        Some(l) => (count.min(l.title_slots), l.first_dynamic),
        None if null == 0 || count + DYNAMIC <= null => (count, count),
        None => (null - DYNAMIC, null - DYNAMIC),
    }
}

/// The sampler indices shaders keep inside (`victory_shader`'s heap
/// handle clamps them to 2,047: the most samplers a host heap may hold).
const SAMPLER_SLOTS: u32 = 2048;

/// Whether host sampler heaps hold [`SAMPLER_SLOTS`] samplers at least, the
/// ones past the title's count plain point samplers (`VICTORY_SAMPLER_PAD=1`;
/// off by default). Shaders clamp a sampler index to 2,047, but the title's
/// sampler heap is 128: an index from 128 to 2,047 (a number read from
/// memory the host has not got yet) read up to 60 KiB past the heap's end,
/// a GPU page fault where nothing is mapped there (Xid 31; vkd3d-proton
/// gives each shader-visible heap a base of its own, so past the end is
/// unmapped address space).
fn sampler_pad() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("VICTORY_SAMPLER_PAD").is_some_and(|v| v == "1");
        if on {
            tracing::info!(slots = SAMPLER_SLOTS, "host sampler heaps hold as many samplers as shaders clamp sampler indices to (VICTORY_SAMPLER_PAD)");
        }
        on
    })
}

impl HostHeap {
    pub(crate) fn new(sampler: bool, count: u32) -> Option<Self> {
        let host = host()?;
        let kind = if sampler {
            D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER
        } else {
            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV
        };
        let make = |count: u32| -> windows::core::Result<ID3D12DescriptorHeap> {
            // SAFETY: plain heap creation.
            unsafe {
                host.device
                    .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                        Type: kind,
                        NumDescriptors: count,
                        Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                        NodeMask: 0,
                    })
            }
        };
        let extra = if sampler { 0 } else { DYNAMIC };
        // A view heap ends at the null slot shaders clamp view indices to
        // (`probe_view_limit`), whatever the title's own count: the title's
        // slots, then the dynamic ones, then null up to and with that slot.
        if !sampler {
            probe_view_limit();
        }
        let null = if sampler {
            0
        } else {
            victory_shader::emit::view_heap_limit()
        };
        let layout = if sampler || null == 0 {
            None
        } else {
            victory_shader::emit::view_layout()
        };
        let title = count;
        // A sampler heap of [`SAMPLER_SLOTS`] at least (`sampler_pad`):
        // shaders clamp sampler indices to that many, not to the title's
        // count, so a wild index stays inside the heap (on a null sampler).
        let want = if sampler && sampler_pad() { count.max(SAMPLER_SLOTS) } else { count + extra };
        let (heap, count, first_dynamic, size) = if null == 0 {
            match make(want) {
                Ok(heap) => (heap, count, count, want),
                Err(e) => {
                    tracing::warn!(error = %e, count, sampler, "no host descriptor heap");
                    return None;
                }
            }
        } else {
            let size = null + 1;
            let (fitted, first_dynamic) = view_slots(count, null, layout);
            if fitted < count {
                // shortcut: descriptors past the host's limit are left out; a title that reaches
                // them needs remapping.
                match layout {
                    Some(l) => tracing::warn!(
                        count,
                        title_slots = fitted,
                        null_slot = l.title_slots,
                        first_dynamic,
                        "host view heap capped at {size}; title views from {fitted} on read a null slot (shaders reach the dynamic slots by other indices)"
                    ),
                    None => tracing::warn!(
                        count,
                        title_slots = fitted,
                        first_dynamic,
                        "host view heap capped at {size}; title views from {fitted} to {} read the dynamic slots, past it a null slot (VICTORY_VIEW_REMAP=0)",
                        null - 1
                    ),
                }
            }
            match make(size) {
                Ok(heap) => (heap, fitted, first_dynamic, size),
                Err(e) => {
                    tracing::warn!(error = %e, count, size, "no host view heap");
                    return None;
                }
            }
        };
        // SAFETY: a live heap.
        let (cpu, step) = unsafe {
            (
                heap.GetCPUDescriptorHandleForHeapStart().ptr,
                host.device.GetDescriptorHandleIncrementSize(kind),
            )
        };
        tracing::info!(
            sampler,
            title,
            slots = size,
            title_slots = count,
            first_dynamic,
            dynamic = extra,
            remapped = layout.is_some(),
            "host descriptor heap made"
        );
        // SAFETY: a live shader-visible heap.
        let gpu = unsafe { heap.GetGPUDescriptorHandleForHeapStart().ptr };
        crate::host::va_note(gpu, u64::from(size) * u64::from(step), || format!("descriptor heap sampler={sampler}"));
        GPU_RANGES.lock().unwrap_or_else(|e| e.into_inner()).push((
            gpu,
            u64::from(size) * u64::from(step),
            u64::from(step),
            sampler,
        ));
        let strides = (!sampler)
            .then(|| {
                // `VICTORY_D16_VIEW_KIND=1`: with the kinds of the
                // dynamic slots past the title's.
                let bytes = u64::from(kinds_dwords()) * 4;
                let (buffer, data) = host.upload_buffer(bytes)?;
                // SAFETY: the buffer's whole mapping; a live buffer.
                let gpu = unsafe {
                    std::ptr::write_bytes(data, 0, bytes as usize);
                    buffer.GetGPUVirtualAddress()
                };
                crate::host::name(&buffer, || "element strides by view heap slot".to_owned());
                Some((buffer, gpu, data as usize))
            })
            .flatten();
        let h = HostHeap {
            heap,
            cpu,
            step,
            count,
            dynamic: extra,
            first_dynamic,
            layout,
            sampler,
            made: Mutex::new(vec![0; count as usize]),
            kept: Mutex::new(vec![None; (first_dynamic + extra) as usize]),
            unfollowed: Mutex::default(),
            next: Mutex::new((0, vec![false; DYNAMIC as usize])),
            free: std::sync::atomic::AtomicU32::new(DYNAMIC),
            too_long: std::sync::atomic::AtomicU32::new(u32::MAX),
            strides,
            buffers: Mutex::default(),
            changed: Mutex::default(),
            textures: Mutex::default(),
            tabled: (0..if sampler { 0 } else { count })
                .map(|_| std::sync::atomic::AtomicU32::new(0))
                .collect(),
            served: (0..if sampler { 0 } else { count })
                .map(|_| std::sync::atomic::AtomicU32::new(0))
                .collect(),
            placed: Mutex::default(),
            buffer_scope: Default::default(),
            at_once: Default::default(),
            #[cfg(feature = "diagnostics")]
            geo: Default::default(),
            standins: Mutex::default(),
            swaps: Mutex::default(),
            swapping: std::sync::atomic::AtomicUsize::new(0),
            away: Mutex::default(),
            blips: Mutex::default(),
            holds: Mutex::default(),
            holding: std::sync::atomic::AtomicUsize::new(0),
        };
        // A slot never written is undefined: shaders reading one (a slot
        // the title wrote in a way we do not know, or a table entry no
        // used-resource entry names) read a wild address. Every slot starts
        // null instead.
        let started = std::time::Instant::now();
        if let Err(e) = h.fill_null(kind, size) {
            tracing::warn!(error = %e, "host descriptor heap not made null");
        }
        tracing::debug!(ms = started.elapsed().as_millis(), "host descriptor heap made null");
        Some(h)
    }

    /// Makes the first `total` slots null: one null slot in a CPU-side heap,
    /// doubled by copies to a block, the block copied over the heap.
    fn fill_null(&self, kind: D3D12_DESCRIPTOR_HEAP_TYPE, total: u32) -> windows::core::Result<()> {
        const BLOCK: u32 = 1 << 16;
        let Some(host) = host() else { return Ok(()) };
        // SAFETY: plain heap creation and copies inside live heaps.
        unsafe {
            let block: ID3D12DescriptorHeap =
                host.device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: kind,
                    NumDescriptors: BLOCK,
                    ..Default::default()
                })?;
            let start = block.GetCPUDescriptorHandleForHeapStart();
            let at = |i: u32| D3D12_CPU_DESCRIPTOR_HANDLE {
                ptr: start.ptr + (i * self.step) as usize,
            };
            if self.sampler {
                null_sampler(start);
            } else {
                null_view(start);
            }
            let mut filled = 1;
            while filled < BLOCK {
                let n = filled.min(BLOCK - filled);
                host.device.CopyDescriptorsSimple(n, at(filled), start, kind);
                filled += n;
            }
            let mut done = 0;
            while done < total {
                let n = BLOCK.min(total - done);
                host.device.CopyDescriptorsSimple(n, self.cpu(done), start, kind);
                done += n;
            }
        }
        Ok(())
    }

    /// A plain point sampler at slot `index`, for sampler slots without a
    /// view.
    fn null_sampler(&self, index: u32) {
        null_sampler(self.cpu(index));
    }
}

/// A plain point sampler at `at`.
fn null_sampler(at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    let Some(host) = host() else { return };
    let desc = D3D12_SAMPLER_DESC {
        Filter: D3D12_FILTER_MIN_MAG_MIP_POINT,
        AddressU: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        AddressV: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        AddressW: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        MaxAnisotropy: 1,
        ComparisonFunc: D3D12_COMPARISON_FUNC_NEVER,
        ..Default::default()
    };
    // SAFETY: a slot of a sampler heap of ours.
    unsafe { host.device.CreateSampler(&desc, at) };
}

/// The first run of `n` free slots in `taken`, trying each start from the
/// cursor on, then from slot 0: a run may cross the cursor on the second
/// pass (the old search, which restarted its count there, missed such runs
/// and reported no free slots when there were), but not the heap's end.
fn free_table(taken: &[bool], cursor: usize, n: usize) -> Option<usize> {
    let end = taken.len().checked_sub(n)? + 1;
    let split = cursor.min(end);
    for starts in [split..end, 0..split] {
        let mut first = starts.start;
        while first < starts.end {
            match taken[first..first + n].iter().position(|&held| held) {
                Some(offset) => first += offset + 1,
                None => return Some(first),
            }
        }
    }
    None
}

impl HostHeap {
    /// `n` consecutive free dynamic slots (view heaps only), taken until
    /// [`HostHeap::release`]: the first's index.
    pub(crate) fn dynamic(&self, n: u32) -> Option<u32> {
        if self.sampler || n == 0 || n > self.dynamic {
            return None;
        }
        #[cfg(feature = "diagnostics")]
        let started = std::time::Instant::now();
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::DynamicAsked, 1);
        let mut guard = self.next.lock().unwrap_or_else(|e| e.into_inner());
        let (next, taken) = &mut *guard;
        let enough = self.free.load(std::sync::atomic::Ordering::Relaxed) >= n
            && n < self.too_long.load(std::sync::atomic::Ordering::Relaxed);
        let n = n as usize;
        let dynamic = (self.dynamic as usize).min(taken.len());
        let found = if enough { free_table(&taken[..dynamic], *next as usize, n) } else { None };
        let Some(first) = found else {
            if enough {
                self.too_long.fetch_min(n as u32, std::sync::atomic::Ordering::Relaxed);
            }
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| tracing::warn!(n, "no free dynamic descriptor slots: a table is not made"));
            #[cfg(feature = "diagnostics")]
            {
                use crate::copystat::{C, add};
                add(C::DynamicRefused, 1);
                add(C::DynamicNs, started.elapsed().as_nanos() as u64);
            }
            return None;
        };
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::DynamicNs, started.elapsed().as_nanos() as u64);
        taken[first..first + n].fill(true);
        self.free.fetch_sub(n as u32, std::sync::atomic::Ordering::Relaxed);
        *next = ((first + n) % DYNAMIC as usize) as u32;
        Some(self.first_dynamic + first as u32)
    }

    /// The view index shaders are given for host slot `slot` (a dynamic
    /// slot's index differs when shaders keep title indices apart from the
    /// dynamic slots, [`victory_shader::emit::ViewLayout`]).
    pub(crate) fn shader_index(&self, slot: u32) -> u32 {
        self.layout.map_or(slot, |l| l.shader_index(slot))
    }

    /// For a trace of the heap's slots (`crate::slot_trace`): whether host
    /// slot `index` is made, and its place in the queue of textures picked
    /// by index, if it has one: due from which frame, looks that found
    /// nothing, bytes mapped at its last upload in part.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn trace_slot(&self, index: u32) -> (u64, Option<(u64, u8, u64)>) {
        let made = self.made.lock().unwrap_or_else(|e| e.into_inner()).get(index as usize).copied().unwrap_or(0);
        let textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
        (made, textures.slots.get(&index).map(|w| (w.due, w.looks, w.mapped)))
    }

    /// The key host slot `index` was made from (`crate::descriptor::
    /// trace_record`; 0: null), for `crate::ped_watch`.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn made_key(&self, index: u32) -> u64 {
        self.made.lock().unwrap_or_else(|e| e.into_inner()).get(index as usize).copied().unwrap_or(0)
    }

    /// The resource host slot `index` shows, as a raw pointer; `None` if
    /// it shows none (null, or a view kept nothing): a slot whose key is
    /// set can be null when its view could not be made (no host copy then,
    /// or the copy does not fit the view) (diagnostics).
    #[cfg(feature = "diagnostics")]
    pub(crate) fn shown(&self, index: u32) -> Option<usize> {
        let kept = self.kept.lock().unwrap_or_else(|e| e.into_inner());
        kept.get(index as usize)?.as_ref().map(|r| windows::core::Interface::as_raw(r) as usize)
    }

    /// The title slots this heap has host slots for; fewer than the title's
    /// when the host caps its size.
    pub(crate) fn count(&self) -> u32 {
        self.count
    }

    /// The GPU address of the table of element strides by title slot (view
    /// heaps).
    pub(crate) fn strides_gpu(&self) -> Option<u64> {
        self.strides.as_ref().map(|s| s.1)
    }

    /// The table's buffer, for a list to hold.
    pub(crate) fn strides_buffer(&self) -> Option<&ID3D12Resource> {
        self.strides.as_ref().map(|s| &s.0)
    }

    /// Up to `max` title slots whose texture view is due at `frame`, each
    /// with its write number, in the order to serve them
    /// ([`TextureQueue::due`]), the queue's counts
    /// ([`TextureQueue::census`]), how many of the slots at the start are
    /// served ahead of their turn, and of those which because the shaders
    /// were seen reading them (none unless [`texture_first`] lists slots
    /// or [`seen_first`] is on).
    #[allow(clippy::type_complexity)]
    pub(crate) fn texture_slots_due(
        &self,
        frame: u64,
        max: usize,
    ) -> (Vec<(u32, u64, usize)>, [u64; 11], usize, Vec<bool>) {
        let textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
        let list = texture_first();
        let seen = seen_first();
        let (due, ahead, sampled) = if max == 0 {
            (Vec::new(), 0, Vec::new())
        } else if list.is_none() && seen.is_none() {
            (textures.due_classed(frame, max), 0, Vec::new())
        } else {
            let sampled = |index: u32| {
                seen.is_some_and(|(frames, _)| index < self.count && crate::feedback::sampled_within(index, frames))
            };
            let first_max = list.map_or(0, |_| TEXTURE_FIRST_MAX).max(seen.map_or(0, |(_, most)| most));
            first_in_order(&textures, frame, max, fair_due(), first_max, &|index| {
                (list.is_some_and(|slots| slots.contains(&index)), sampled(index))
            })
        };
        (due, textures.census(frame), ahead, sampled)
    }

    /// Texture feedback, sampled first ([`seen_first`]): of title slots
    /// `slots` (the newest read back's, `crate::feedback::recent`), those
    /// below the heap's count with no host view made (null) and not in the
    /// queue of textures picked by index, not read through a table lately
    /// (their draws make them), and for which `wanted` holds (seen read
    /// lately, and the title's view one of a texture the pass would
    /// upload) are put in the queue, due at `frame` ([`TextureQueue::seen`]),
    /// at most `max`. Returns how many. So too, and read through a table
    /// lately or not, are made due those that wait as let go for room as
    /// unread (`crate::room::unread_on`).
    /// A slot leaves the queue once it is up to date, and one the pass
    /// found nothing to make for leaves it too, so a slot the title's
    /// shaders read while it is null would otherwise wait for the title's
    /// next write of its view or memory.
    /// shortcut: a slot noted as made from a view the host could not make
    /// (made, but null) is not taken, as the plan has it.
    pub(crate) fn texture_slots_seen(&self, slots: &[u32], frame: u64, max: usize, wanted: &dyn Fn(u32) -> bool) -> usize {
        if max == 0 || slots.is_empty() {
            return 0;
        }
        let mut null: Vec<u32> = self.null_among(slots);
        // One held back until its copy's upload has run
        // (`crate::show_after`) was served: not put in the queue again for
        // reading null meanwhile (the censuses still count it null).
        if self.holding.load(std::sync::atomic::Ordering::Relaxed) > 0 {
            let holds = self.holds.lock().unwrap_or_else(|e| e.into_inner());
            null.retain(|i| !holds.contains(*i));
        }
        // With whether each is in the queue already: let go for room as
        // unread, due later (`crate::room::unread_on`).
        let mut out: Vec<(u32, bool)> = {
            let textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
            null.into_iter()
                .filter(|&i| textures.seen_queues(i, frame))
                .map(|i| (i, textures.slots.contains_key(&i)))
                .collect()
        };
        // The title's views are read with no lock of the heap's held.
        let mut take = Vec::with_capacity(out.len().min(max));
        for (i, queued) in out.drain(..) {
            if take.len() >= max {
                break;
            }
            // One let go as unread is made due even if a table lists it: a
            // table built every frame that does not read it would keep it
            // waiting for its turn.
            if (queued || !self.tabled_lately(i, frame)) && wanted(i) {
                take.push(i);
            }
        }
        self.textures.lock().unwrap_or_else(|e| e.into_inner()).seen(&take, frame)
    }

    /// For texture feedback's log line (`crate::feedback::census`): of the
    /// title slots `slots` shaders were seen reading, how many below the
    /// heap's count have no host view made (null), and how many of all are
    /// due in the texture queue at `frame`, and due 10 frames or more since
    /// they were first due. Read only.
    pub(crate) fn feedback_census(&self, slots: &[u32], frame: u64) -> [u64; 3] {
        let null = self.null_among(slots).len() as u64;
        let textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
        let (due, waiting) = textures.due_among(slots, frame, 10);
        [null, due, waiting]
    }

    /// The due slots by age and by whether texture feedback saw them read
    /// within `crate::feedback::seen_frames` ([`TextureQueue::due_ages`]).
    /// Read only.
    pub(crate) fn texture_due_ages(&self, frame: u64) -> [u64; 8] {
        let frames = crate::feedback::seen_frames();
        let feedback = crate::feedback::on();
        let textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
        textures.due_ages(frame, &|index| feedback && crate::feedback::sampled_within(index, frames))
    }

    /// Of title slots `slots`, those below the heap's count with no host
    /// view made (null). Read only.
    pub(crate) fn null_among(&self, slots: &[u32]) -> Vec<u32> {
        let made = self.made.lock().unwrap_or_else(|e| e.into_inner());
        // With `VICTORY_TEXTURE_STANDIN`, a slot showing a stand-in is not.
        let standins = crate::standin::on().then(|| self.standins.lock().unwrap_or_else(|e| e.into_inner()));
        slots
            .iter()
            .copied()
            .filter(|&i| i < self.count && made.get(i as usize).is_none_or(|&key| key == 0))
            .filter(|i| standins.as_ref().is_none_or(|s| !s.contains_key(i)))
            .collect()
    }

    /// Title slot `index` (as handed out with `write`) is being uploaded in
    /// `frame`: see [`TextureQueue::uploaded`].
    pub(crate) fn texture_slot_uploaded(&self, index: u32, write: u64, frame: u64) -> Option<u64> {
        self.serve(index);
        self.textures.lock().unwrap_or_else(|e| e.into_inner()).uploaded(index, write, frame)
    }

    /// Notes that the pass served title slot `index` now ([`HostHeap::served`]).
    fn serve(&self, index: u32) {
        if let Some(stamp) = self.served.get(index as usize) {
            let now = (crate::host::moment() & 0xffff_ffff) as u32;
            stamp.store(now.wrapping_add(1).max(1), std::sync::atomic::Ordering::Relaxed);
        }
    }

    /// When the pass last served title slot `index`, in tenths of a second
    /// since the start ([`HostHeap::served`]); `None`: never.
    fn served_at(&self, index: u32) -> Option<u64> {
        let stamp = self.served.get(index as usize)?.load(std::sync::atomic::Ordering::Relaxed);
        (stamp != 0).then(|| u64::from(stamp - 1))
    }

    /// Every title slot of the queue that is due at `frame`, and whether
    /// it was uploaded before (in part, or whole and waiting for another
    /// look): for the card accounting line
    /// (`crate::resource::card_accounting`).
    pub(crate) fn texture_slots_all_due(&self, frame: u64) -> Vec<(u32, bool)> {
        let textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
        textures
            .slots
            .iter()
            .filter(|(_, w)| w.due <= frame)
            .map(|(&index, w)| (index, w.mapped > 0 || w.checked.2 != 0))
            .collect()
    }

    /// The texture view of title slot `index` (as handed out with `write`)
    /// was brought up to date: due again from frame `again` (uploaded with
    /// that many bytes of its memory there, not all), or not until the
    /// slot is written again.
    pub(crate) fn texture_slot_done(&self, index: u32, write: u64, again: Option<(u64, u64)>) {
        let mut textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
        match again {
            Some((frame, mapped)) => textures.partly(index, write, frame, mapped),
            None => textures.done(index, write),
        }
    }

    /// Title slot `index` was uploaded whole: see [`TextureQueue::recheck`].
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn texture_slot_recheck(
        &self,
        index: u32,
        write: u64,
        due: u64,
        at: (u64, u64),
        print: u64,
        looks: u8,
        uploaded: u64,
    ) {
        self.serve(index);
        self.texture_slot_relook(index, write, due, at, print, looks, uploaded);
    }

    /// [`HostHeap::texture_slot_recheck`] without noting that the pass
    /// served the slot: a look of a blank source past the schedule, or one
    /// put off (`crate::relook`), keeps no copy from being let go for room.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn texture_slot_relook(
        &self,
        index: u32,
        write: u64,
        due: u64,
        at: (u64, u64),
        print: u64,
        looks: u8,
        uploaded: u64,
    ) {
        let mut textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
        textures.recheck(index, write, due, at, print, looks, uploaded);
    }

    /// Title slot `index` (as handed out with `write`), waiting for a look
    /// after a whole upload, keeps that look's state with print `print`
    /// (`crate::relook::FOUND`): see [`TextureQueue::reprint`].
    pub(crate) fn texture_slot_reprint(&self, index: u32, write: u64, print: u64) {
        self.textures.lock().unwrap_or_else(|e| e.into_inner()).reprint(index, write, print);
    }

    /// See [`TextureQueue::again`].
    /// Returns the queue's write it was put in as (`None`: not put in).
    pub(crate) fn texture_slot_again(
        &self,
        index: u32,
        frame: u64,
        at: (u64, u64),
        print: u64,
        uploaded: u64,
    ) -> Option<u64> {
        self.textures.lock().unwrap_or_else(|e| e.into_inner()).put_back(index, frame, at, print, uploaded)
    }

    /// See [`TextureQueue::checked`].
    pub(crate) fn texture_slot_checked(&self, index: u32) -> Option<(u64, u64, u64, u8, u64)> {
        self.textures.lock().unwrap_or_else(|e| e.into_inner()).checked(index)
    }

    /// Of the slots of the queue waiting for a look after a whole upload,
    /// those whose print is `print`, and of them those with `looks` looks
    /// or more (`crate::relook`'s blank slots, and those past the schedule).
    pub(crate) fn texture_slots_printed(&self, print: u64, looks: u8) -> (u64, u64) {
        let textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
        let printed = textures.slots.values().filter(|w| w.checked.2 == print);
        printed.fold((0, 0), |(n, past), w| (n + 1, past + u64::from(w.checked.3 >= looks)))
    }

    /// Whether title slot `index` is in the queue (due now or later), and
    /// whether a draw read it through a table lately (as of `frame`):
    /// such a draw brings its copy up to date itself.
    pub(crate) fn texture_slot_queued(&self, index: u32, frame: u64) -> (bool, bool) {
        let queued = self.textures.lock().unwrap_or_else(|e| e.into_inner()).slots.contains_key(&index);
        (queued, self.tabled_lately(index, frame))
    }

    /// Nothing to upload at title slot `index` now (its memory is not
    /// mapped, or no more of it than before): looked at again after 1, 2,
    /// 4, ... frames, at most `most`.
    pub(crate) fn texture_slot_later(&self, index: u32, write: u64, frame: u64, most: u64) {
        let mut textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
        textures.later(index, write, frame, most);
    }

    /// Bytes of title slot `index`'s memory that were mapped when it was
    /// last uploaded in part (0: not uploaded, or whole).
    pub(crate) fn texture_slot_mapped(&self, index: u32) -> u64 {
        self.textures.lock().unwrap_or_else(|e| e.into_inner()).mapped(index)
    }

    /// Takes the ranges of title memory the runtime mapped, unmapped or
    /// wrote since the last call ([`remapped`]) and makes the slots whose
    /// placed texture lies there due from the next frame (by when a write
    /// under way has landed): memory that arrived is uploaded, memory that
    /// went makes the slot null ([`HostHeap::texture_slot_gone`]), and a
    /// texture streamed into the place of another of the same description
    /// is uploaded although no descriptor says so. Slots tables read are
    /// left to their draws. Returns how many slots it made due.
    /// shortcut: the ranges are kept in one place for all heaps; the heap
    /// whose pass runs first takes them (a title has one view heap).
    pub(crate) fn texture_slots_remapped(&self, frame: u64) -> usize {
        use std::sync::atomic::Ordering::Relaxed;
        let ranges = std::mem::take(&mut *REMAPPED.lock().unwrap_or_else(|e| e.into_inner()));
        if ranges.is_empty() {
            return 0;
        }
        let mut slots: Vec<u32> = {
            let placed = self.placed.lock().unwrap_or_else(|e| e.into_inner());
            ranges.iter().flat_map(|&(start, end)| placed.slots_in(start, end)).collect()
        };
        slots.sort_unstable();
        slots.dedup();
        slots.retain(|&slot| !self.tabled_lately(slot, frame));
        let mut textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
        for &slot in &slots {
            textures.changed(slot, frame, frame + 1);
        }
        STALE[3].fetch_add(slots.len() as u64, Relaxed);
        slots.len()
    }

    /// Whether host slot `index` is made from the very record the title
    /// has at `handle` now. Its host texture then exists (a slot keeps what
    /// it views), so bringing that texture up to date takes no memory of
    /// the card.
    pub(crate) fn texture_slot_made_from(&self, index: u32, handle: u64) -> bool {
        if index >= self.count {
            return false;
        }
        // SAFETY: the handle is a descriptor slot in title memory.
        let [tag, i, generation] = unsafe { (handle as *const [u32; 3]).read_unaligned() };
        let key = u64::from(generation) << 32 | u64::from(i);
        if tag != VIEW_TAG {
            return false;
        }
        // And the slot holds a host resource: a slot is also noted as made
        // from a view the host could not make (`make` gave nothing, the
        // slot is null and keeps nothing). The host copy of such a
        // texture is held by no slot, may have been let go, and would be
        // made anew here, with the card full. `made` first, then `kept`,
        // as `mirror` takes them.
        let made = self.made.lock().unwrap_or_else(|e| e.into_inner());
        made.get(index as usize).is_some_and(|&made| made != 0 && made == key)
            && self
                .kept
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .get(index as usize)
                .is_some_and(Option::is_some)
    }

    /// The memory of the texture title slot `index` views is not mapped
    /// (any more): a host slot made from it becomes null again, so that
    /// the host copy can be let go (`crate::resource::let_go_idle`; a slot
    /// keeps what it views). True if the slot was made.
    pub(crate) fn texture_slot_gone(&self, index: u32) -> bool {
        let mut made = self.made.lock().unwrap_or_else(|e| e.into_inner());
        if made.get(index as usize).is_none_or(|&key| key == 0) {
            // A view held back for its upload (`crate::show_after`) is not
            // shown after all.
            self.show_after_end(index);
            // A stand-in shown there goes with its memory.
            return self.standin_drop(index);
        }
        // `VICTORY_TEXTURE_SWAP`: the memory not mapped is the new view's;
        // the slot shows its old copy, of other memory, until the swap
        // changes over or gives up (`crate::swap`).
        if self.swap_pending(index) {
            crate::swap::count(crate::swap::AWAY_KEPT, 1);
            return false;
        }
        self.unmake(&mut made, index, crate::popout::Cause::Gone);
        STALE[4].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if crate::feedback::on() && crate::feedback::sampled_within(index, crate::feedback::seen_frames()) {
            crate::feedback::SEEN[crate::feedback::SEEN_GONE].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        true
    }

    /// [`HostHeap::texture_slot_gone`] for a slot the pass found with its
    /// texture's memory not mapped. `VICTORY_TEXTURE_AWAY_MS`
    /// (`crate::same`; foxhound's `AWAY_MS` rule, descriptor/host.rs): not
    /// at the first look. A title that moves a texture in its streaming
    /// memory unmaps it before it maps it again; a slot made from a view
    /// keeps the copy it shows until the memory is still away the wait
    /// after it was first found away. The switch unset: at once, as before.
    pub(crate) fn texture_slot_away(&self, index: u32) -> bool {
        let wait = crate::same::away_ms();
        if wait != 0 {
            use crate::same::{AWAY_GONE, AWAY_KEPT, Away};
            let made = self.made.lock().unwrap_or_else(|e| e.into_inner());
            // (A stand-in, and a swap under way, go as before.)
            if let Some(&key) = made.get(index as usize).filter(|&&key| key != 0)
                && !self.swap_pending(index)
            {
                let now = crate::host::now_ms();
                let mut away = self.away.lock().unwrap_or_else(|e| e.into_inner());
                match crate::same::away(away.get(&index).copied(), key, now, wait) {
                    Away::First => {
                        away.insert(index, (key, now));
                        crate::same::count(AWAY_KEPT, 1);
                        return false;
                    }
                    Away::Wait => return false,
                    Away::Gone => {
                        away.remove(&index);
                        crate::same::count(AWAY_GONE, 1);
                    }
                }
            }
        }
        self.texture_slot_gone(index)
    }

    /// `VICTORY_TEXTURE_AWAY_MS` (`crate::same`): the memory of the texture
    /// title slot `index` views is mapped: a slot kept while it was away
    /// ([`HostHeap::texture_slot_away`]) no longer waits to be made null.
    /// Counted as back if the slot is still made from the record noted.
    pub(crate) fn texture_slot_back(&self, index: u32) {
        if !self.away.lock().unwrap_or_else(|e| e.into_inner()).contains_key(&index) {
            return;
        }
        let made = self.made.lock().unwrap_or_else(|e| e.into_inner());
        let Some((key, _)) = self.away.lock().unwrap_or_else(|e| e.into_inner()).remove(&index) else {
            return;
        };
        if made.get(index as usize).is_some_and(|&now| now == key) {
            crate::same::count(crate::same::AWAY_BACK, 1);
        }
    }

    /// Makes room on the card for textures picked by index (`crate::room`):
    /// lets go of host copies of textures the title fills, for the slots
    /// refused that `wanted` bytes (and at most `share` of what the card is
    /// over the line by, `balance`), in the order of `crate::room::order`.
    /// The title slots of this heap that show one are made null (a slot
    /// holds what it shows), and are due again in their own turn. A copy
    /// that any other slot names (a table's, a slot's earlier view retired
    /// until a submission ends, another heap's), whose slots a draw read
    /// through a table lately or the pass served within
    /// `crate::room::idle`, stays. A copy is looked at before its slots are
    /// made null, and taken after: should it fail then (asked for
    /// meanwhile), its slots are made again at once. Under the slots' lock,
    /// as `mirror` takes it: no slot is made from a view meanwhile.
    /// Texture feedback: a copy a slot seen read lately shows stays
    /// (`crate::feedback::seen_keep`); of `wanted`, the `seen` bytes slots
    /// seen read refused may also take copies served lately that no such
    /// slot shows (`crate::feedback::seen_size`).
    /// `VICTORY_ROOM_UNREAD` (`crate::room::unread_on`): after the copies
    /// idle for `crate::room::idle`, copies that only slots nobody read
    /// lately hold, idle for `crate::room::unread_idle`, for the room the
    /// `read` bytes of `wanted` that slots read lately refused ask, with
    /// what the card is over the line by first (`crate::room::unread_need`);
    /// their slots wait as let go for room, due after that window's frames
    /// or once read (`TextureQueue::let_go_until`).
    pub(crate) fn make_room(
        &self,
        balance: crate::resource::Balance,
        wanted: u64,
        share: u64,
        frame: u64,
        seen: u64,
        read: u64,
    ) {
        use crate::room::{
            Candidate, GUARD, MADE, MADE_BYTES, MADE_COPIES, MADE_GUARDED, MADE_KEPT, MADE_MIPS, MADE_PASSED,
            MADE_SHORT, MADE_SLOTS, MADE_TIMES, PENDING, READ_FRAMES, Verdict,
        };
        use std::sync::atomic::Ordering::Relaxed;
        use windows::core::Interface;
        if wanted == 0 || self.sampler {
            return;
        }
        MADE[MADE_TIMES].fetch_add(1, Relaxed);
        let now_ms = crate::host::now_ms();
        let pending = PENDING.load(Relaxed);
        // Letting go must show in the card's use (`crate::room::Guard`).
        let verdict = GUARD.lock().unwrap_or_else(|e| e.into_inner()).allows(now_ms, balance.used, balance.filled, pending);
        // `VICTORY_TEXTURE_KEEP`: the idle copies the keep rule holds go
        // first, the longest idle first (`crate::keep`), under the same
        // guard, and judged by it.
        let (wanted, share) = if crate::keep::on() && matches!(verdict, Verdict::Go) {
            let freed = crate::resource::let_go_kept(wanted);
            if freed > 0 {
                GUARD.lock().unwrap_or_else(|e| e.into_inner()).made(now_ms, balance.used, balance.filled);
            }
            if freed >= wanted {
                return;
            }
            (wanted - freed, share.saturating_sub(freed))
        } else {
            (wanted, share)
        };
        match verdict {
            Verdict::Go => {}
            Verdict::Wait => {
                MADE[MADE_GUARDED].fetch_add(1, Relaxed);
                return;
            }
            Verdict::Paused(went, fell) => {
                MADE[MADE_GUARDED].fetch_add(1, Relaxed);
                tracing::warn!(
                    copies_mb = went >> 20,
                    card_mb = fell >> 20,
                    pause_s = crate::room::PAUSE_MS / 1000,
                    "textures picked by index: host copies let go for room, and the card's use as the driver tells it \
                     hardly fell; no room is made for a while (their slots are refused, as without \
                     VICTORY_TEXTURE_MAKE_ROOM)"
                );
                return;
            }
        }
        let idle = crate::room::idle();
        // `VICTORY_ROOM_UNREAD`: copies idle for `crate::room::unread_idle`
        // are looked at too; only those no slot read lately holds may go by
        // it. Without it they are looked at once in five seconds, only to
        // count what it could take ([`crate::room::UNREAD_AVAILABLE`]).
        let unread = crate::room::unread_on();
        let wide = unread || crate::room::unread_census(now_ms);
        let short = crate::room::unread_idle();
        let (idle_ms, idle_frames) = if wide { crate::room::look_window(idle, short) } else { idle };
        let copies = crate::resource::room_copies(idle_ms, idle_frames);
        if copies.is_empty() {
            if wide {
                crate::room::UNREAD_AVAILABLE.store(0, Relaxed);
            }
            MADE[MADE_SHORT].fetch_add(1, Relaxed);
            return;
        }
        let by_texture: std::collections::HashMap<usize, usize> =
            copies.iter().enumerate().map(|(i, c)| (c.texture, i)).collect();
        // Per copy: the title slots that show it, whether a slot past them
        // (or one shown without being noted as made) does, and its host
        // texture's references: when its first slot was found, or (no slot
        // shows it) when it was found.
        let mut shown: Vec<Vec<u32>> = vec![Vec::new(); copies.len()];
        let mut past = vec![false; copies.len()];
        let mut references: Vec<u32> = copies.iter().map(|c| c.references).collect();
        let mut made = self.made.lock().unwrap_or_else(|e| e.into_inner());
        {
            let kept = self.kept.lock().unwrap_or_else(|e| e.into_inner());
            for (index, resource) in kept.iter().enumerate() {
                let Some(resource) = resource else {
                    continue;
                };
                let Some(&i) = by_texture.get(&(resource.as_raw() as usize)) else {
                    continue;
                };
                // Past the title slots, or not made from a view the slot
                // could be made from again.
                if index as u32 >= self.count || made.get(index).is_none_or(|&key| key == 0) {
                    past[i] = true;
                    continue;
                }
                if shown[i].is_empty() {
                    references[i] = crate::host::references(resource);
                }
                shown[i].push(index as u32);
            }
        }
        let now = (frame as u32).wrapping_add(1) & !TABLED_READ;
        let read_lately = |slot: u32| {
            let stamp = self.tabled_stamp(slot);
            stamp & TABLED_READ != 0 && u64::from(now.wrapping_sub(stamp & !TABLED_READ)) <= READ_FRAMES
        };
        let tenths = crate::host::moment() & 0xffff_ffff;
        // Texture feedback: copies a slot seen read lately shows.
        let (keep, size) = (crate::feedback::seen_keep(), crate::feedback::seen_size());
        let feedback = crate::feedback::on();
        let keep_frames = crate::feedback::keep_frames();
        let seen_read: Vec<bool> = shown
            .iter()
            .map(|slots| feedback && slots.iter().any(|&s| crate::feedback::sampled_within(s, keep_frames)))
            .collect();
        let candidates: Vec<Candidate> = copies
            .iter()
            .enumerate()
            .map(|(i, copy)| {
                let slots = shown[i].len() as u32;
                // Its own reference and its slots': any more is someone else's.
                let held = past[i] || references[i] != 1 + slots;
                let served = shown[i].iter().filter_map(|&s| self.served_at(s)).max();
                let read = shown[i].iter().any(|&s| read_lately(s));
                Candidate {
                    bytes: copy.bytes,
                    used: served.map_or(copy.used & 0xffff_ffff, |at| at.max(copy.used & 0xffff_ffff)),
                    shown: slots,
                    held,
                    read,
                    served: served.is_some_and(|at| tenths.saturating_sub(at) * 100 < idle.0),
                    sampled: keep.is_some() && seen_read[i],
                    long_idle: crate::host::long_ago(copy.used, idle.0, idle.1),
                    unread: wide && feedback && !read && !seen_read[i],
                    // A slot of it feedback never saw read (its stamp 0).
                    unseen: !shown[i].iter().all(|&s| crate::feedback::sampled_within(s, u64::MAX)),
                }
            })
            .collect();
        // As without the rule: of the copies idle for long only.
        MADE[MADE_PASSED].fetch_add(
            candidates.iter().filter(|c| c.long_idle && (c.held || c.read || c.served || c.sampled)).count() as u64,
            Relaxed,
        );
        crate::feedback::SEEN[crate::feedback::SEEN_KEPT].fetch_add(
            candidates.iter().filter(|c| c.long_idle && c.sampled && !c.held && !c.read && !c.served).count() as u64,
            Relaxed,
        );
        let mut order = crate::room::order(&candidates);
        // The rule's copies after those idle for long (none without it),
        // for at most the bytes slots read lately asked.
        let mut by_rule = vec![false; candidates.len()];
        let rule_from = order.len();
        if wide {
            let more = crate::room::order_unread(&candidates);
            let bytes: u64 = more.iter().map(|&i| candidates[i].bytes).sum();
            crate::room::UNREAD_AVAILABLE.store(bytes, Relaxed);
            // What the rule would take but for slots never seen read.
            let unseen: u64 = candidates
                .iter()
                .filter(|c| c.unseen && crate::room::Candidate { unseen: false, ..**c }.may_go_unread())
                .map(|c| c.bytes)
                .sum();
            crate::room::UNREAD_UNSEEN.store(unseen, Relaxed);
            if unread {
                for &i in &more {
                    by_rule[i] = true;
                }
                order.extend(more);
            } else if !candidates.iter().any(|c| c.long_idle) {
                // Only counted: as with no copy idle for long.
                MADE[MADE_SHORT].fetch_add(1, Relaxed);
                return;
            }
        }
        let rule_available: u64 = order[rule_from..].iter().map(|&i| candidates[i].bytes).sum();
        let idle_available: u64 = order[..rule_from].iter().map(|&i| candidates[i].bytes).sum();
        // For the slots seen read: copies served lately too, after the
        // idle ones, up to the bytes those slots asked.
        let seen = if size { seen.min(wanted) } else { 0 };
        let tier = order.len();
        if seen > 0 {
            order.extend(crate::room::order_for_seen(&candidates));
        }
        let served_available: u64 = order[tier..].iter().map(|&i| candidates[i].bytes).sum();
        let need = crate::room::need(balance.over, wanted, pending, share, idle_available + served_available.min(seen));
        // The rule's own need (`crate::room::unread_need`): room for the
        // slots read lately that were refused, the card brought under the
        // line first; judged by itself, not by all the refused slots want
        // (which slots nobody reads make large: it never engaged so).
        let rule_need = if unread {
            crate::room::unread_need(balance.over, read, pending, idle_available + rule_available)
        } else {
            0
        };
        // Copies served lately go for slots seen read only as without the
        // rule: when the whole ask could be met.
        let seen = if need == 0 { 0 } else { seen };
        let need = need.max(rule_need);
        if need == 0 {
            if balance.over.saturating_add(wanted) > pending {
                // The idle copies cannot bring the card under the line.
                MADE[MADE_SHORT].fetch_add(1, Relaxed);
            }
            return;
        }
        let mips = crate::room::mips();
        let mut keys: Vec<u64> = Vec::new();
        // Which candidates only the slots seen read may take, and the bytes
        // they took so far.
        let mut for_seen = vec![false; candidates.len()];
        for &i in &order[tier..] {
            for_seen[i] = true;
        }
        let (mut seen_took, mut rule_took) = (0u64, 0u64);
        let (went, _) = crate::room::take_until(&order, need, crate::room::MOST, |i| {
            if (for_seen[i] && seen_took >= seen) || (by_rule[i] && rule_took >= rule_need) {
                return None;
            }
            let copy = &copies[i];
            let slots = shown[i].len() as u32;
            // Idle for long, or (the rule's) as `crate::room::unread_idle` says.
            let idle = if candidates[i].long_idle { idle } else { short };
            // A look first: nothing is made null for a copy that cannot go.
            crate::resource::let_go_for_room(copy.resource, copy.texture, slots, idle, mips, false)?;
            keys.clear();
            keys.extend(shown[i].iter().map(|&slot| made[slot as usize]));
            for &slot in &shown[i] {
                self.unmake(&mut made, slot, crate::popout::Cause::Room);
            }
            match crate::resource::let_go_for_room(copy.resource, copy.texture, slots, idle, mips, true) {
                Some((bytes, shrink)) => {
                    use crate::feedback::{SEEN, SEEN_LET_GO, SEEN_LET_GO_KEPT_ON, SEEN_TIER2};
                    if for_seen[i] {
                        seen_took = seen_took.saturating_add(bytes);
                        SEEN[SEEN_TIER2].fetch_add(1, Relaxed);
                    }
                    // Seen read since the look, or (without the keep) at all.
                    if feedback && shown[i].iter().any(|&s| crate::feedback::sampled_within(s, keep_frames)) {
                        SEEN[SEEN_LET_GO].fetch_add(1, Relaxed);
                        if keep.is_some() {
                            SEEN[SEEN_LET_GO_KEPT_ON].fetch_add(1, Relaxed);
                        }
                    }
                    MADE[MADE_COPIES].fetch_add(1, Relaxed);
                    MADE[MADE_BYTES].fetch_add(bytes, Relaxed);
                    MADE[MADE_MIPS].fetch_add(u64::from(shrink), Relaxed);
                    let mut textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
                    if by_rule[i] {
                        use crate::room::UNREAD;
                        rule_took = rule_took.saturating_add(bytes);
                        UNREAD[0].fetch_add(1, Relaxed);
                        UNREAD[1].fetch_add(bytes, Relaxed);
                        UNREAD[2].fetch_add(u64::from(slots), Relaxed);
                    } else {
                        MADE[MADE_SLOTS].fetch_add(u64::from(slots), Relaxed);
                    }
                    for &slot in &shown[i] {
                        // Nobody read them lately: not served again at once
                        // for nothing, but due once the window they were
                        // unread for has gone by again, or as soon as
                        // feedback sees one read (a table's draw makes one,
                        // the title's write queues it afresh). Never out of
                        // the queue: a read feedback does not mark would
                        // leave the slot null for good.
                        if by_rule[i] {
                            textures.let_go_until(slot, frame, frame + 1 + short.1);
                        } else {
                            textures.let_go(slot, frame);
                        }
                    }
                    Some(bytes)
                }
                None => {
                    // Asked for or named meanwhile: it stays, and so do
                    // its slots, made again from the views they held.
                    MADE[MADE_KEPT].fetch_add(1, Relaxed);
                    for (&slot, &key) in shown[i].iter().zip(&keys) {
                        if !self.remake(&mut made, slot, key) {
                            self.textures.lock().unwrap_or_else(|e| e.into_inner()).let_go(slot, frame);
                        }
                    }
                    None
                }
            }
        });
        drop(made);
        if went > 0 {
            GUARD.lock().unwrap_or_else(|e| e.into_inner()).made(now_ms, balance.used, balance.filled);
        }
    }

    /// Texture feedback's upgrade, its first half
    /// (`crate::feedback::seen_upgrade`, `crate::resource::partial_mips`):
    /// for each of `chosen` (a title texture, its host copy made small by
    /// address, from `crate::resource::small_copy`), a whole host copy is
    /// made beside the small one and its upload recorded on `list`, the
    /// list the pass serves; when that list is submitted the upgrade notes
    /// the submission's number. Nothing is submitted here: the pass runs on
    /// a thread recording a title list, and a submission from it may wait
    /// for the card, which may wait for that very list. The slots keep
    /// showing the small copy until the submission has run
    /// ([`HostHeap::upgrade_finish`]): a list in the air that reads them
    /// meanwhile reads the small copy, never a whole one not yet filled.
    /// At most [`UPGRADES_MOST`] are under way. Returns how many started.
    /// `grow`: they are copies `VICTORY_TEXTURE_LEVELS` cut, grown
    /// (`crate::levels`; counted there, not in texture feedback's counts).
    pub(crate) fn upgrade_start(
        &self,
        list: &crate::host::HostList,
        chosen: &[(crate::object::This, usize)],
        frame: u64,
        grow: bool,
    ) -> usize {
        use crate::feedback::{SEEN, SEEN_UPGRADE_FAILED};
        use std::sync::atomic::Ordering::Relaxed;
        if chosen.is_empty() {
            return 0;
        }
        let room = UPGRADES_MOST.saturating_sub(UPGRADES.lock().unwrap_or_else(|e| e.into_inner()).len());
        let number = std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0));
        let mut started = Vec::new();
        // A growth's failure is the caller's to count.
        let failed = || {
            if !grow {
                SEEN[SEEN_UPGRADE_FAILED].fetch_add(1, Relaxed);
            }
        };
        for &(resource, small) in chosen.iter().take(room) {
            let Some(whole) = crate::resource::whole_copy(resource) else {
                failed();
                continue;
            };
            let state = whole.state.load(Relaxed);
            if !crate::texture::upload_whole(list, resource, &whole.texture, state) {
                failed();
                continue;
            }
            started.push(Upgrade {
                resource: resource as usize,
                small,
                whole,
                heap: self as *const HostHeap as usize,
                number: number.clone(),
                grow,
            });
        }
        if started.is_empty() {
            return 0;
        }
        // At submission, after the staging steps above: this submission's
        // number (a list submitted twice: the later one).
        let noted = number.clone();
        list.defer_host(move || noted.store(crate::host::started(), std::sync::atomic::Ordering::Release));
        // `VICTORY_TEXTURE_STANDIN`: each whole copy's first fill, and the
        // print of the memory it is made from.
        if crate::standin::on() || crate::swap::on() {
            let swap = crate::swap::on();
            for u in &started {
                let whole = u.whole.clone();
                let span = crate::resource::texture_span(u.resource as crate::object::This);
                list.defer_host(move || {
                    whole.note_fill(span);
                    // `VICTORY_TEXTURE_SWAP` (`crate::resource::pictures`).
                    if swap {
                        whole.note_source(span);
                    }
                });
            }
        } else if crate::show_after::counting() {
            // The number alone, where it is read (`crate::show_after`).
            let wholes: Vec<_> = started.iter().map(|u| u.whole.clone()).collect();
            list.defer_host(move || wholes.iter().for_each(|whole| whole.note_upload()));
        }
        let n = started.len();
        UPGRADES.lock().unwrap_or_else(|e| e.into_inner()).extend(started);
        let _ = frame;
        n
    }

    /// How many more upgrades may start now ([`UPGRADES_MOST`]).
    pub(crate) fn upgrade_room() -> usize {
        UPGRADES_MOST.saturating_sub(UPGRADES.lock().unwrap_or_else(|e| e.into_inner()).len())
    }

    /// Whether title texture `resource` has an upgrade under way
    /// ([`HostHeap::upgrade_start`]).
    pub(crate) fn upgrading(resource: crate::object::This) -> bool {
        UPGRADES.lock().unwrap_or_else(|e| e.into_inner()).iter().any(|u| u.resource == resource as usize)
    }

    /// Texture feedback's upgrade, its second half: each upgrade of this
    /// heap's whose upload has run puts its whole copy in place of the
    /// small one (`crate::resource::swap_whole`), and the heap's title
    /// slots that showed the small copy are made again from their views,
    /// now of the whole one. One whose small copy is gone meanwhile (let go,
    /// released, written by the host) is dropped. Under the slots' lock, as
    /// `make_room` takes it. One whose list was never submitted stays
    /// (a submission may still name its whole copy), within
    /// [`UPGRADES_MOST`].
    pub(crate) fn upgrade_finish(&self, frame: u64) {
        use crate::feedback::{SEEN, SEEN_UPGRADED, SEEN_UPGRADE_FAILED};
        use std::sync::atomic::Ordering::Relaxed;
        use windows::core::Interface;
        let finished = crate::host::finished();
        let me = self as *const HostHeap as usize;
        let ready: Vec<Upgrade> = {
            let mut pending = UPGRADES.lock().unwrap_or_else(|e| e.into_inner());
            if pending.is_empty() {
                return;
            }
            let (ready, rest): (Vec<Upgrade>, Vec<Upgrade>) = std::mem::take(&mut *pending).into_iter().partition(|u| {
                let number = u.number.load(std::sync::atomic::Ordering::Acquire);
                number != 0 && number <= finished && u.heap == me
            });
            *pending = rest;
            ready
        };
        if ready.is_empty() {
            return;
        }
        let by_texture: std::collections::HashMap<usize, usize> =
            ready.iter().enumerate().map(|(i, u)| (u.small, i)).collect();
        let mut shown: Vec<Vec<u32>> = vec![Vec::new(); ready.len()];
        let mut made = self.made.lock().unwrap_or_else(|e| e.into_inner());
        {
            let kept = self.kept.lock().unwrap_or_else(|e| e.into_inner());
            for (index, resource) in kept.iter().enumerate() {
                let Some(resource) = resource else { continue };
                let Some(&i) = by_texture.get(&(resource.as_raw() as usize)) else { continue };
                // Only title slots made from a view can be made again; the
                // others (a table's) keep the small copy alive until their
                // next view.
                if (index as u32) < self.count && made.get(index).is_some_and(|&key| key != 0) {
                    shown[i].push(index as u32);
                }
            }
        }
        for (u, slots) in ready.into_iter().zip(shown) {
            use crate::levels::{GROWN, GROWN_DROPPED, GROWN_FINISHED};
            let keys: Vec<u64> = slots.iter().map(|&slot| made[slot as usize]).collect();
            let grow = u.grow;
            if !crate::resource::swap_whole(u.resource as crate::object::This, u.small, u.whole) {
                if grow {
                    GROWN[GROWN_DROPPED].fetch_add(1, Relaxed);
                } else {
                    SEEN[SEEN_UPGRADE_FAILED].fetch_add(1, Relaxed);
                }
                continue;
            }
            if grow {
                GROWN[GROWN_FINISHED].fetch_add(1, Relaxed);
            }
            // Each view written over the one of the small copy, never null
            // in between; one the host makes nothing of now is made null.
            for (&slot, &key) in slots.iter().zip(&keys) {
                if !self.remake(&mut made, slot, key) {
                    self.unmake(&mut made, slot, crate::popout::Cause::UpgradeFail);
                    self.textures.lock().unwrap_or_else(|e| e.into_inner()).let_go(slot, frame);
                }
            }
            if !grow {
                SEEN[SEEN_UPGRADED].fetch_add(1, Relaxed);
            }
        }
    }

    /// Makes title slot `index` again from the view of `key` it was made
    /// from before [`HostHeap::unmake`]; false if that view is gone or the
    /// host makes nothing of it (the slot stays null).
    fn remake(&self, made: &mut [u64], index: u32, key: u64) -> bool {
        if key == 0 {
            return false;
        }
        let Some(view) = view_at(key as u32, (key >> 32) as u32) else {
            return false;
        };
        let Some(kept) = make(&view, self.cpu(index)) else {
            null_for(&view, self.cpu(index));
            return false;
        };
        if kept.is_some() && !self.sampler && index < self.count {
            show_after_made(&view);
        }
        if let Some(slot) = made.get_mut(index as usize) {
            *slot = key;
        }
        self.keep(index, kept);
        true
    }

    /// Makes host slot `index` null again, as it is before its view is
    /// made: a null view of the kind it held.
    /// `cause`: why, for the pop-out census (`crate::popout`).
    fn unmake(&self, made: &mut [u64], index: u32, cause: crate::popout::Cause) {
        // A view held back for its upload (`crate::show_after`) is not
        // shown after all.
        self.show_after_end(index);
        // A stand-in shown there (its `made` is 0) goes too.
        if self.standin_drop(index) {
            return;
        }
        // So does a swap (`crate::swap`): the slot shows nothing now.
        if self.swap_end(index) {
            crate::swap::count(crate::swap::ENDED, 1);
        }
        let Some(key) = made.get_mut(index as usize).map(std::mem::take) else {
            return;
        };
        if key == 0 {
            return;
        }
        match view_at(key as u32, (key >> 32) as u32) {
            Some(view) => null_for(&view, self.cpu(index)),
            None => null_view(self.cpu(index)),
        }
        if self.keep(index, None) {
            self.popped(index, key, cause);
        }
    }

    /// Title slot `index` is a table's ([`HostHeap::tabled`]). `read`: a
    /// draw read it through the table and brought what it views up to
    /// date, so the slot leaves the queue of textures picked by index; the
    /// caller makes the host slot in place ([`HostHeap::mirror`]), as the
    /// pass would have, for a shader that picks it by index all the same.
    pub(crate) fn texture_slot_tabled(&self, index: u32, read: bool) {
        self.tabled_in(index, read, crate::frame::current());
    }

    /// [`HostHeap::texture_slot_tabled`] in frame `frame`.
    fn tabled_in(&self, index: u32, read: bool, frame: u64) {
        use std::sync::atomic::Ordering::Relaxed;
        let Some(stamp) = self.tabled.get(index as usize) else {
            return;
        };
        let now = (frame as u32).wrapping_add(1) & !TABLED_READ;
        let old = stamp.load(Relaxed);
        if !read {
            if old & !TABLED_READ != now {
                stamp.store(now, Relaxed);
            }
            return;
        }
        // Once per slot and frame: tables are read by every draw.
        if old != now | TABLED_READ {
            stamp.store(now | TABLED_READ, Relaxed);
            if tabled_out() {
                let mut textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
                if textures.slots.remove(&index).is_some() {
                    TABLED_WRITES[1].fetch_add(1, Relaxed);
                }
            }
        }
    }

    /// Whether title slot `index` was a table's within the last
    /// [`TABLED_FRAMES`] frames before `frame` (never, if such slots are
    /// to be queued as any other).
    fn tabled_lately(&self, index: u32, frame: u64) -> bool {
        let stamp = self.tabled_stamp(index) & !TABLED_READ;
        let now = (frame as u32).wrapping_add(1) & !TABLED_READ;
        tabled_out() && stamp != 0 && u64::from(now.wrapping_sub(stamp)) <= TABLED_FRAMES
    }

    /// What `tabled` holds for title slot `index`; 0: never a table's.
    fn tabled_stamp(&self, index: u32) -> u32 {
        self.tabled
            .get(index as usize)
            .map_or(0, |s| s.load(std::sync::atomic::Ordering::Relaxed))
    }

    /// The queue's part of a write of title slot `index` in `frame`:
    /// `texture`, whether it now holds a view of a texture the title may
    /// fill; `seen` as for [`HostHeap::note_buffer`].
    fn queue_texture(&self, index: u32, texture: bool, seen: bool, frame: u64) {
        let stamp = if tabled_out() { self.tabled_stamp(index) } else { 0 };
        let now = (frame as u32).wrapping_add(1) & !TABLED_READ;
        // A table's slot lately: the draw that reads it uploads its
        // texture, so its write waits for that draw.
        let lately = stamp != 0 && u64::from(now.wrapping_sub(stamp & !TABLED_READ)) <= TABLED_FRAMES;
        // Made now by a draw of this frame that read it through a table:
        // up to date.
        let read_now = seen && stamp == now | TABLED_READ;
        let mut textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
        if texture && !read_now {
            let due = if lately && !seen {
                TABLED_WRITES[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                frame + TABLED_GRACE
            } else {
                0
            };
            textures.written(index, frame, due, seen);
        } else {
            textures.remove(index);
        }
    }

    /// The title slots that hold buffer views.
    pub(crate) fn buffer_slots(&self) -> Vec<u32> {
        let buffers = self.buffers.lock().unwrap_or_else(|e| e.into_inner());
        buffers.iter().copied().collect()
    }

    /// The title slots whose buffer view was written, or went, since the
    /// last call.
    pub(crate) fn buffer_changes(&self) -> Vec<u32> {
        let mut changed = self.changed.lock().unwrap_or_else(|e| e.into_inner());
        std::mem::take(&mut *changed).into_iter().collect()
    }

    /// `VICTORY_SLOT_NOW` (`crate::slot_now`): the title slots made at the
    /// title's write whose ranges no list has brought up to date yet.
    pub(crate) fn at_once(&self) -> &std::sync::Arc<crate::slot_now::Pending> {
        &self.at_once
    }

    /// The view title slot `index` (its descriptor at `handle`) shows if
    /// the slot is made from the record the title has there now; `None` if
    /// not (written since, made null, never made).
    pub(crate) fn made_view(&self, index: u32, handle: u64) -> Option<View> {
        if index >= self.count {
            return None;
        }
        #[cfg(feature = "diagnostics")]
        crate::replay::read(handle, 12);
        // SAFETY: the handle is a descriptor slot in title memory.
        let record = unsafe { (handle as *const [u32; 3]).read_unaligned() };
        let made = self.made.lock().unwrap_or_else(|e| e.into_inner());
        shows_record(made[index as usize], record).then(|| view_at(record[1], record[2])).flatten()
    }

    /// Records what title slot `index` now holds for shaders that pick
    /// buffers from the heap: its element stride in the table, and whether
    /// it is a buffer view at all.
    /// `seen`: the slot was not written now, a draw or a pass made its
    /// host slot from what it held.
    /// Returns the title slots whose placed texture view the write made
    /// stale ([`Spans`]): out of the queue of textures already, their host
    /// slots are the caller's to make null (it holds `made`).
    fn note_buffer(&self, index: u32, view: Option<&View>, seen: bool) -> Vec<u32> {
        if self.sampler {
            return Vec::new();
        }
        // Measured for the texture side of the same gap (textures a shader
        // picks by a computed index are neither made, if placed, nor
        // uploaded): slots written with a placed texture view, and with a
        // view of a texture object.
        let texture = match view {
            Some(View::Placed(false, resource, _)) if resource[0] != 1 => {
                PLACED_TEXTURE_SLOTS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                true
            }
            Some(View::Shader(r, _)) if crate::resource::buffer_bytes(*r as crate::object::This).is_none() => {
                OBJECT_TEXTURE_SLOTS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                true
            }
            _ => false,
        };
        self.queue_texture(index, texture, seen, crate::frame::current());
        // The memory a placed texture view describes. Not for a slot
        // tables read (thousands of writes a frame, each read by its
        // draw): no pass looks at it, and the same texture's view in a
        // slot shaders pick by index says what it says.
        let placed_view = match view {
            Some(View::Placed(false, resource, desc))
                if resource[0] != 1 && !self.tabled_lately(index, crate::frame::current()) =>
            {
                Some((resource, u64::from(desc[10]) | u64::from(desc[11]) << 32, crate::levels::view_first(&desc[..10])))
            }
            _ => None,
        };
        let stale = {
            use std::sync::atomic::Ordering::Relaxed;
            let mut placed = self.placed.lock().unwrap_or_else(|e| e.into_inner());
            let span = placed_view
                .and_then(|(resource, start, _)| Some((start, start.saturating_add(placed.bytes(resource)?))));
            match span {
                Some((start, end)) => {
                    SPANNED[0].fetch_min(start, Relaxed);
                    SPANNED[1].fetch_max(end, Relaxed);
                    placed.rule = stale_rule();
                    let stale = placed.note(index, start, end, !seen);
                    // Only the levels its copy holds (`VICTORY_TEXTURE_LEVELS`).
                    if crate::levels::on() {
                        let held = placed_view
                            .filter(|&(_, _, first)| first > 0)
                            .and_then(|(resource, _, first)| crate::resource::placed_held_bytes(start, resource, first))
                            .map(|held| start.saturating_add(held))
                            .filter(|&held| held < end);
                        match held {
                            Some(held) => placed.hold(index, held),
                            None => {
                                placed.held.remove(&index);
                            }
                        }
                    }
                    stale
                }
                None => {
                    placed.forget(index);
                    Vec::new()
                }
            }
        };
        if !stale.is_empty() {
            STALE[0].fetch_add(stale.len() as u64, std::sync::atomic::Ordering::Relaxed);
            let mut textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
            for &slot in &stale {
                textures.remove(slot);
            }
        }
        let stride = view.and_then(view_stride);
        if let Some((_, _, data)) = &self.strides
            && index < victory_shader::emit::SLOT_STRIDES_COUNT
        {
            // `VICTORY_D16_VIEW_KIND=1`: with the view's format kind beside
            // the stride (shaders read it through `SLOT_VIEW_KINDS`).
            let kind = match view {
                Some(v) if victory_shader::emit::d16_view_kind_on() => view_kind(v),
                _ => 0,
            };
            let word = stride.unwrap_or(0) | kind;
            // SAFETY: inside the mapping; shaders read it while we write (a
            // dword, either value is one the slot had).
            unsafe { (*data as *mut u32).add(index as usize).write_volatile(word) };
        }
        let mut buffers = self.buffers.lock().unwrap_or_else(|e| e.into_inner());
        let was = if stride.is_some() {
            buffers.insert(index);
            true
        } else {
            buffers.remove(&index)
        };
        if was {
            self.changed
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .insert(index);
        }
        stale
    }

    /// Gives back `n` dynamic slots from `first` (an index [`dynamic`]
    /// returned).
    ///
    /// [`dynamic`]: HostHeap::dynamic
    pub(crate) fn release(&self, first: u32, n: u32) {
        let Some(at) = first.checked_sub(self.first_dynamic) else {
            return;
        };
        let mut guard = self.next.lock().unwrap_or_else(|e| e.into_inner());
        let end = (at + n).min(self.dynamic) as usize;
        if let Some(slots) = guard.1.get_mut(at as usize..end) {
            let given = slots.iter().filter(|taken| **taken).count() as u32;
            self.free.fetch_add(given, std::sync::atomic::Ordering::Relaxed);
            self.too_long.store(u32::MAX, std::sync::atomic::Ordering::Relaxed);
            slots.fill(false);
            // Before the slots can be taken again (under the same lock).
            self.note_dynamic(first, end as u32 - at, None);
        }
    }

    /// `VICTORY_D16_VIEW_KIND=1`: dynamic slots `first..first + n` now
    /// hold `view` (`None`: nothing of the title's), for the table of
    /// strides and view kinds ([`dynamic_word`]). A table made afresh
    /// there (one with a constant buffer: most of the face network's) is
    /// read with its views' kinds as the title's slots are; without it,
    /// such tables read as no integer view, while the same views picked
    /// from the title's slots read as integer ones, and the programs that
    /// write the face network's data and those that read it took its
    /// 16-bit integers apart.
    fn note_dynamic(&self, first: u32, n: u32, view: Option<&View>) {
        if !victory_shader::emit::d16_view_kind_on() {
            return;
        }
        let Some((_, _, data)) = &self.strides else {
            return;
        };
        let dynamic = (self.first_dynamic, self.dynamic, self.layout);
        // SAFETY: the table's whole mapping (`kinds_dwords` with the switch).
        unsafe { put_dynamic_words(*data as *mut u32, kinds_dwords(), dynamic, first, n, dynamic_word(view)) };
    }

    /// Makes slot `index` (a dynamic one) from `view`; a null view if the
    /// host cannot. Whether the view was made.
    pub(crate) fn make_at(&self, index: u32, view: &View) -> bool {
        let kept = make(view, self.cpu(index));
        if kept.is_none() {
            null_for(view, self.cpu(index));
        }
        self.note_dynamic(index, 1, kept.is_some().then_some(view));
        let made = kept.is_some();
        self.keep(index, kept.flatten());
        made
    }

    /// Makes slot `index` read nothing: a null view, or a plain sampler.
    pub(crate) fn make_null(&self, index: u32) {
        if self.sampler {
            self.null_sampler(index);
        } else {
            null_view(self.cpu(index));
        }
        self.note_dynamic(index, 1, None);
        self.keep(index, None);
    }

    /// Slot `index` now views `resource` (or nothing of the host's): a
    /// host copy, for the pop-out census (`crate::popout`). Whether it
    /// viewed a resource before.
    fn keep(&self, index: u32, resource: Option<ID3D12Resource>) -> bool {
        self.keep_as(index, resource, false)
    }

    /// [`HostHeap::keep`]; `standin`: the resource is a stand-in
    /// (`crate::standin`), no host copy.
    fn keep_as(&self, index: u32, resource: Option<ID3D12Resource>, standin: bool) -> bool {
        let shows = resource.is_some();
        let had = {
            use windows::core::Interface;
            let mut kept = self.kept.lock().unwrap_or_else(|e| e.into_inner());
            match kept.get_mut(index as usize) {
                // A running submission may still read the old resource
                // through this slot.
                Some(slot) => {
                    // A title slot that shows the host copy it left a few
                    // frames ago is counted (`crate::same`, a count only;
                    // with `VICTORY_TEXTURE_COUNTS=1`: unset, nothing here).
                    if crate::same::counting() && index < self.count && !self.sampler {
                        let address = |r: &Option<ID3D12Resource>| r.as_ref().map(|r| r.as_raw() as usize);
                        let (old, new) = (address(slot), address(&resource));
                        // SAFETY: a live resource (the slot holds it).
                        let old_is_texture = || {
                            slot.as_ref().is_some_and(|r| unsafe { r.GetDesc() }.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER)
                        };
                        let mut blips = self.blips.lock().unwrap_or_else(|e| e.into_inner());
                        if let Some(blip) = blips.change(index, old, new, standin, crate::frame::current(), old_is_texture) {
                            crate::same::count_blip(blip);
                        }
                    }
                    std::mem::replace(slot, resource).map(crate::host::retire).is_some()
                }
                None => false,
            }
        };
        if index < self.count && crate::popout::on() {
            if !shows {
                // A stand-in let go inside a gap: null again.
                if had {
                    crate::popout::nulled(index);
                }
            } else if standin {
                crate::popout::standin(index, crate::frame::current());
            } else {
                crate::popout::shown(index, crate::frame::current());
            }
        }
        had
    }

    /// Whether host slot `index` views a resource now.
    fn showing(&self, index: u32) -> bool {
        self.kept.lock().unwrap_or_else(|e| e.into_inner()).get(index as usize).is_some_and(Option::is_some)
    }

    /// Whether title slot `index` was read lately: sampled (texture
    /// feedback) or read through a table within `frames` frames.
    fn read_within(&self, index: u32, frames: u64) -> bool {
        (crate::feedback::on() && crate::feedback::sampled_within(index, frames)) || self.tabled_within(index, frames)
    }

    /// Whether a draw read title slot `index` through a table within
    /// `frames` frames.
    fn tabled_within(&self, index: u32, frames: u64) -> bool {
        let stamp = self.tabled_stamp(index);
        let now = (crate::frame::current() as u32).wrapping_add(1) & !TABLED_READ;
        stamp & TABLED_READ != 0 && u64::from(now.wrapping_sub(stamp & !TABLED_READ)) < frames
    }

    /// The pop-out census (`crate::popout`): title slot `index`, made from
    /// record `key`, stopped showing its host copy for `cause`.
    fn popped(&self, index: u32, key: u64, cause: crate::popout::Cause) {
        if !crate::popout::on() || index >= self.count || self.sampler {
            return;
        }
        // Texture views only (buffer views are made null at every write).
        let Some(view) = view_at(key as u32, (key >> 32) as u32).filter(is_texture_view) else {
            return;
        };
        let object = matches!(view, View::Shader(..));
        let read = self.read_within(index, crate::popout::READ_FRAMES);
        crate::popout::dropped(index, cause, object, read, crate::frame::current());
    }

    /// Makes slot `index` (a dynamic one) a raw buffer view of `len` bytes
    /// of `buffer` from byte `offset` (a multiple of 16): a root SRV with a
    /// size, whose reads past it return zeros instead of reaching whatever
    /// the host placed after the buffer.
    pub(crate) fn raw_at(&self, index: u32, buffer: &ID3D12Resource, offset: u64, len: u64) {
        self.note_dynamic(index, 1, None);
        let Some(host) = host() else { return };
        let elements = (len / 4).clamp(1, u64::from(u32::MAX)) as u32;
        let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_SRV {
                    FirstElement: offset / 4,
                    NumElements: elements,
                    StructureByteStride: 0,
                    Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                },
            },
        };
        // SAFETY: a slot of our heap and a live buffer covering the range.
        unsafe {
            host.device
                .CreateShaderResourceView(buffer, Some(&desc), self.cpu(index))
        };
        self.keep(index, Some(buffer.clone()));
    }

    /// Makes slot `index` (a dynamic one) a raw buffer view that reads
    /// zeros.
    pub(crate) fn null_raw_at(&self, index: u32) {
        null_buffer_view(self.cpu(index));
        self.note_dynamic(index, 1, None);
        self.keep(index, None);
    }

    /// Makes slot `index` (a dynamic one) a raw unordered access view of
    /// `len` bytes of `buffer` from byte `offset` (a multiple of 16): a
    /// root UAV with a size, whose accesses past it do nothing instead of
    /// reaching whatever the host placed after the buffer.
    pub(crate) fn raw_uav_at(&self, index: u32, buffer: &ID3D12Resource, offset: u64, len: u64) {
        self.note_dynamic(index, 1, None);
        let Some(host) = host() else { return };
        let elements = (len / 4).clamp(1, u64::from(u32::MAX)) as u32;
        let desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_UAV {
                    FirstElement: offset / 4,
                    NumElements: elements,
                    StructureByteStride: 0,
                    CounterOffsetInBytes: 0,
                    Flags: D3D12_BUFFER_UAV_FLAG_RAW,
                },
            },
        };
        // SAFETY: a slot of our heap and a live buffer covering the range.
        unsafe {
            host.device.CreateUnorderedAccessView(
                buffer,
                None::<&ID3D12Resource>,
                Some(&desc),
                self.cpu(index),
            )
        };
        self.keep(index, Some(buffer.clone()));
    }

    /// Makes slot `index` (a dynamic one) a raw unordered access view of
    /// nothing: reads give zeros, writes are dropped.
    pub(crate) fn null_raw_uav_at(&self, index: u32) {
        self.keep(index, None);
        self.note_dynamic(index, 1, None);
        let Some(host) = host() else { return };
        let desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_UAV {
                    NumElements: 1,
                    Flags: D3D12_BUFFER_UAV_FLAG_RAW,
                    ..Default::default()
                },
            },
        };
        // SAFETY: a slot of our heap; a null resource is allowed with a desc.
        unsafe {
            host.device.CreateUnorderedAccessView(
                None::<&ID3D12Resource>,
                None::<&ID3D12Resource>,
                Some(&desc),
                self.cpu(index),
            )
        };
    }

    /// Diagnostic (a host heap capped below the title's, NVIDIA): a title
    /// slot past the host's title slots was looked at (made for a draw, or
    /// by the pass over the heap's buffer views). Counted by what shaders
    /// read there, and logged once a frame while such slots are looked at
    /// (it was a warning each time the highest one grew: 19,149 lines in
    /// one replay).
    fn past_title_slots(&self, index: u32, for_draw: bool) {
        use std::sync::atomic::Ordering::Relaxed;
        // Looked at; of them below the last dynamic slot (what shaders read
        // there: the null slot with the layout, a dynamic slot without);
        // for a draw; the highest.
        static SEEN: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];
        static HIGHEST: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        static FRAME: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(u64::MAX);
        let aliased = index < self.first_dynamic + self.dynamic;
        SEEN[0].fetch_add(1, Relaxed);
        SEEN[1].fetch_add(u64::from(aliased), Relaxed);
        SEEN[2].fetch_add(u64::from(for_draw), Relaxed);
        HIGHEST.fetch_max(index, Relaxed);
        let frame = crate::frame::current();
        if FRAME.swap(frame, Relaxed) != frame {
            let [seen, below, drawn] = [&SEEN[0], &SEEN[1], &SEEN[2]].map(|c| c.load(Relaxed));
            let reads = if self.layout.is_some() {
                "the null slot"
            } else {
                "the dynamic slots (VICTORY_VIEW_REMAP=0)"
            };
            tracing::info!(
                frame,
                seen,
                below_null = below,
                for_draw = drawn,
                highest = HIGHEST.load(Relaxed),
                title_slots = self.count,
                first_dynamic = self.first_dynamic,
                "title view slots past the host heap's title slots, so far: {below} of them below the null slot, where shaders read {reads}"
            );
        }
    }

    /// The shader-visible handle of slot `index`.
    pub(crate) fn gpu_handle(&self, index: u32) -> D3D12_GPU_DESCRIPTOR_HANDLE {
        // SAFETY: a live shader-visible heap.
        let start = unsafe { self.heap.GetGPUDescriptorHandleForHeapStart().ptr };
        D3D12_GPU_DESCRIPTOR_HANDLE {
            ptr: start + u64::from(index) * u64::from(self.step),
        }
    }

    /// Makes slot `index` (a dynamic one) a constant buffer view of host
    /// memory (the list's own, which it holds).
    pub(crate) fn constant_at(&self, index: u32, gpu: u64, size: u32) {
        self.keep(index, None);
        self.note_dynamic(index, 1, None);
        let Some(host) = host() else { return };
        let desc = D3D12_CONSTANT_BUFFER_VIEW_DESC {
            BufferLocation: gpu,
            SizeInBytes: constant_size(size),
        };
        // SAFETY: a slot of our heap; the memory is the caller's.
        unsafe {
            host.device
                .CreateConstantBufferView(Some(&desc), self.cpu(index))
        };
    }

    fn cpu(&self, index: u32) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: self.cpu + index as usize * self.step as usize,
        }
    }

    /// Makes host slot `index` from the record the title has at `handle`
    /// if it changed since, and returns the view recorded there. Buffer
    /// views are made only for draws (`for_draw`), which also copy their
    /// data: a host copy of a buffer is made on first use.
    pub(crate) fn mirror(&self, index: u32, handle: u64, for_draw: bool) -> Option<View> {
        if index >= self.count {
            self.past_title_slots(index, for_draw);
            return None;
        }
        #[cfg(feature = "diagnostics")]
        crate::replay::read(handle, 12);
        // SAFETY: the handle is a descriptor slot in title memory.
        let [tag, i, generation] = unsafe { (handle as *const [u32; 3]).read_unaligned() };
        // Generations start at 1, so a made slot's key is never 0.
        let key = u64::from(generation) << 32 | u64::from(i);
        let mut made = self.made.lock().unwrap_or_else(|e| e.into_inner());
        let view = (tag == VIEW_TAG).then(|| view_at(i, generation)).flatten();
        let Some(view) = view else {
            // Diagnostics: no view waits to be made there now.
            #[cfg(feature = "diagnostics")]
            if crate::geo_lag::on() {
                self.geo.made(index);
            }
            // Not a view of ours (never written, or of a resource the
            // title released): nothing to read.
            if self.swap_end(index) {
                crate::swap::count(crate::swap::ENDED, 1);
            }
            // Nor a view held back for its upload (`crate::show_after`).
            self.show_after_end(index);
            if made[index as usize] != 0 {
                let before = std::mem::take(&mut made[index as usize]);
                let had = self.showing(index);
                self.make_null(index);
                if had {
                    self.popped(index, before, crate::popout::Cause::NotOurs);
                }
                let _ = self.note_buffer(index, None, false);
            } else if self.standin_drop(index) {
                let _ = self.note_buffer(index, None, false);
            } else if for_draw {
                // Left for later and stale since: out of the sets and the stride table.
                let _ = self.note_buffer(index, None, false);
            }
            return None;
        };
        // Diagnostics: the slot shows the record (made), or is written with
        // another; a buffer view left null for a pass or a draw is noted
        // again below.
        #[cfg(feature = "diagnostics")]
        if crate::geo_lag::on() {
            self.geo.made(index);
        }
        if made[index as usize] == key {
            // The title wrote back the record the slot shows: a swap of it
            // (`crate::swap`) has nothing to change over to.
            if self.swapping.load(std::sync::atomic::Ordering::Relaxed) > 0 && self.swap_end(index) {
                crate::swap::count(crate::swap::ENDED, 1);
            }
        }
        if made[index as usize] != key {
            // `VICTORY_SHOW_AFTER` (`crate::show_after`): the title wrote
            // back the record a held slot is to show (nothing changes, as
            // for a slot that shows its record); any other record ends the
            // hold, and the slot goes on from what it shows.
            if self.holding.load(std::sync::atomic::Ordering::Relaxed) > 0 && self.show_after_written(index, key, for_draw) {
                return Some(view);
            }
            // Views of other textures in the memory this one describes
            // are stale: their host slots read nothing from here on, and
            // let go of the host copies they held.
            for stale in self.note_buffer(index, Some(&view), for_draw) {
                if stale != index {
                    self.unmake(&mut made, stale, crate::popout::Cause::Stale);
                }
            }
            // A view of a texture object that has no host copy yet waits
            // for it, as buffer views wait for a draw: the slot is made
            // when the texture is first used (`super::make_waiting`), or
            // here when a draw reads the slot through a table.
            let waiting = if for_draw { None } else { view.waiting_texture() };
            if let Some(texture) = waiting {
                super::wait_for(texture, handle);
            }
            let mut later = !for_draw && (view.is_buffer() || waiting.is_some());
            // Another view of the placed texture the slot shows already (a
            // title that streams a texture in writes its view again with
            // more mips each time some arrive): the slot goes on showing
            // the old view until a draw or the texture pass makes the new
            // one and uploads what it shows. Made null here, the texture
            // read as nothing for as long as it waited in the queue, every
            // time it got sharper.
            let old = later.then(|| view_at(made[index as usize] as u32, (made[index as usize] >> 32) as u32)).flatten();
            if keep_views() && old.as_ref().is_some_and(|old| same_placed_texture(old, &view)) {
                KEPT_VIEWS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                return Some(view);
            }
            // `VICTORY_KEEP_VIEWS=2`: so too a view of another placed 2D
            // texture of the same format, while the slot holds the old
            // one's host copy: a slot the title points at another ped's
            // skin shows the old skin until the new is made, not black.
            if keep_views_other()
                && old.as_ref().is_some_and(|old| same_kind_placed(old, &view))
                && self.kept.lock().unwrap_or_else(|e| e.into_inner()).get(index as usize).is_some_and(Option::is_some)
            {
                KEPT_VIEWS_OTHER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                return Some(view);
            }
            // `VICTORY_TEXTURE_SWAP` (`crate::swap`): a slot sampled lately
            // keeps the copy it shows, a picture of the same image, until
            // the new view's is uploaded.
            if !self.sampler
                && crate::swap::on()
                && self.swap_at_write(&mut made, index, key, handle, &view, later, for_draw, waiting.is_some())
            {
                return Some(view);
            }
            // `VICTORY_TEXTURE_STANDIN`: a placed texture view is shown at
            // once from a filled host copy, or gets a stand-in.
            let mut offer = false;
            let mut tabled = false;
            // A stand-in the slot showed lives until its descriptor is
            // written over below.
            let mut _left = None;
            if !self.sampler && crate::standin::on() {
                if !for_draw {
                    crate::standin::rewritten(handle);
                }
                match self.standin_at_write(&mut made, index, key, &view, later, for_draw, &mut _left) {
                    AtWrite::Done => return Some(view),
                    AtWrite::Offer => offer = true,
                    AtWrite::Tabled => tabled = true,
                    AtWrite::Go => {}
                }
            }
            // `VICTORY_SHOW_AFTER` (`crate::show_after`): a view of a
            // texture the title fills whose host copy has had no upload run
            // is not written yet; the lists on the card read the slot by
            // index, and would read the copy empty.
            if !later
                && !self.sampler
                && crate::show_after::on()
                && self.show_after_at_make(&mut made, index, key, handle, &view, _left.is_some())
            {
                return Some(view);
            }
            // `VICTORY_SLOT_NOW` (`crate::slot_now`): a buffer view a shader
            // may pick by index is made now when the host copy it is made on
            // is made already, or `first-use` makes the copy at the write.
            // The next list using the heap brings its range up to date
            // ([`HostHeap::at_once`]). Only picked writes are timed.
            let mut at_once = None;
            if later && crate::slot_now::on() && crate::slot_now::picked_buffer(&view) {
                let timed = crate::slot_now::write_timed();
                let (at, kept) = crate::slot_now::decide(true, later, !self.sampler, waiting.is_some(), true, || {
                    let at = self.cpu(index);
                    make_at_once(&view, at).at_first_use(&self.at_once, || make(&view, at).filter(Option::is_some))
                });
                crate::slot_now::decided(at, matches!(view, View::Unordered(..) | View::Placed(true, ..)));
                if let Some(kept) = kept {
                    later = false;
                    at_once = Some(kept);
                    let put = self.at_once.push(index);
                    crate::slot_now::put(put, self.at_once.in_air(crate::host::finished()));
                }
                crate::slot_now::write_done(timed);
            }
            let before = made[index as usize];
            made[index as usize] = if later { 0 } else { key };
            // Diagnostics: a buffer view the host shows as null until a
            // pass or a draw makes it.
            #[cfg(feature = "diagnostics")]
            if crate::geo_lag::on() && geo_waits(&view, later) {
                self.geo.written(self.count, index, key, before != 0);
            }
            let kept = if later {
                None
            } else if let Some(kept) = at_once {
                Some(kept)
            } else {
                let kept = make(&view, self.cpu(index));
                // Counted by what its copy holds (`crate::show_after`).
                if !self.sampler && matches!(kept, Some(Some(_))) {
                    show_after_made(&view);
                }
                kept
            };
            if kept.is_none() && !self.sampler {
                null_for(&view, self.cpu(index));
                if before != 0 && filler_only(&view_at(before as u32, (before >> 32) as u32), &view) {
                    NULLED_FILLER_ONLY.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
            }
            let shows = kept.as_ref().is_some_and(Option::is_some);
            if self.keep(index, kept.flatten()) && before != 0 && !shows {
                use crate::popout::Cause;
                let cause = if !later {
                    Cause::MakeFailed
                } else if offer {
                    Cause::WriteAsk
                } else if waiting.is_some() {
                    Cause::WriteObject
                } else if tabled {
                    Cause::WriteTabled
                } else {
                    Cause::WriteOther
                };
                self.popped(index, before, cause);
            }
            if offer {
                drop(made);
                self.standin_offer(index, handle, key, &view, false);
            }
        }
        Some(view)
    }

    /// `VICTORY_TEXTURE_STANDIN` (`crate::standin`): title slot `index` is
    /// made from record `key` of `view` (under the slots' lock, after the
    /// checks of views kept). A slot showing a stand-in keeps it when the
    /// title writes another view of its texture; any other making ends it
    /// (the descriptor is written over below). The pass making the slot
    /// (`crate::standin::deferring`) makes the host copy beside the
    /// stand-in and leaves the slot as it is ([`HostHeap::standin_switch`]).
    /// A title write of a placed texture view whose texture has a filled
    /// host copy makes the slot from it now; one of any other asks for a
    /// stand-in (made null first, as before).
    /// A stand-in ended here is put in `left`, for the caller to hold until
    /// the slot's descriptor is written over.
    #[allow(clippy::too_many_arguments)]
    fn standin_at_write(
        &self,
        made: &mut [u64],
        index: u32,
        key: u64,
        view: &View,
        later: bool,
        for_draw: bool,
        left: &mut Option<Shown>,
    ) -> AtWrite {
        use crate::standin::{AT_WRITE_ASKED, AT_WRITE_FILLED, DEFERRED, KEPT, LEFT, count};
        let placed = match view {
            View::Placed(false, resource, desc) if resource[0] != 1 => Some((resource, desc)),
            _ => None,
        };
        {
            let mut standins = self.standins.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(shown) = standins.get_mut(&index) {
                use crate::standin::OnShown;
                let same = placed.is_some_and(|(resource, desc)| {
                    let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
                    crate::resource::placed_known(address, resource).is_some_and(|t| t as usize == shown.tail.texture)
                });
                // Kept on the title's write only while its memory is what the
                // stand-in was made from: a texture placed at the same
                // address since (the same title texture, by its address and
                // description) is another image.
                let same = same
                    && (!later
                        || for_draw
                        || placed.is_some_and(|(resource, desc)| {
                            let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
                            let len = crate::resource::placed_bytes(resource).unwrap_or(0);
                            address == shown.tail.address
                                && !(crate::watch::title_writes_tracked()
                                    && crate::watch::being_written(address as usize, len as usize))
                                && crate::standin::head_print(address, len) == shown.tail.head
                        }));
                // `VICTORY_TEXTURE_SWAP`: a draw's making too keeps it, its
                // copy made beside (`crate::swap`): written now, the slot
                // would name a copy whose upload runs after the lists
                // submitted before.
                let beside_draw = crate::swap::on() && for_draw && !crate::standin::deferring_now();
                // `VICTORY_SHOW_AFTER`: so too while the copy's first
                // upload has not run (`crate::show_after`), unless the
                // draw reads this very slot in place.
                let beside_after = !beside_draw
                    && same
                    && for_draw
                    && !crate::standin::deferring_now()
                    && crate::show_after::on()
                    && !crate::show_after::in_place_now()
                    && title_copy(view, true).is_some_and(|(texture, copy)| !fill_of(texture, &copy).ready());
                let what = crate::standin::on_shown(
                    same,
                    later,
                    for_draw,
                    crate::standin::deferring_now() || beside_draw || beside_after,
                );
                if beside_draw && what == OnShown::Beside {
                    crate::swap::count(crate::swap::BESIDE_DRAW, 1);
                }
                if beside_after && what == OnShown::Beside {
                    crate::show_after::count(crate::show_after::STANDIN_KEPT, 1);
                }
                if what == OnShown::Keep {
                    shown.key = key;
                    count(KEPT, 1);
                    #[cfg(feature = "diagnostics")]
                    crate::capture::op(0, || format!("texture stand-in: slot {index} written with another view of its texture, keeps its stand-in"));
                    return AtWrite::Done;
                }
                if what == OnShown::Beside {
                    shown.key = key;
                    if shown.whole.is_none() {
                        let texture = placed_texture(view).and_then(|v| match v {
                            View::Shader(t, _) => Some(t),
                            _ => None,
                        });
                        shown.whole = texture
                            .and_then(|t| crate::resource::host_copy(t as crate::object::This))
                            .map(|c| (c, crate::frame::current()));
                        if shown.whole.is_some() {
                            count(DEFERRED, 1);
                        }
                        shown.after = beside_after && shown.whole.is_some();
                    }
                    #[cfg(feature = "diagnostics")]
                    crate::capture::op(0, || {
                        format!("texture stand-in: slot {index} served by the pass, its host copy made beside the stand-in (switched once uploaded)")
                    });
                    return AtWrite::Done;
                }
                // Made below from its view: the descriptor is written over.
                *left = standins.remove(&index);
                crate::standin::left();
                count(LEFT, 1);
            }
        }
        let decided = crate::standin::at_write(
            placed.is_some(),
            later,
            for_draw,
            || {
                placed.is_some_and(|(resource, desc)| {
                    let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
                    let len = crate::resource::placed_bytes(resource).unwrap_or(0);
                    crate::resource::placed_known(address, resource)
                        .is_some_and(|t| crate::resource::copy_shows(t, address, len))
                })
            },
            || self.tabled_lately(index, crate::frame::current()),
        );
        match decided {
            crate::standin::AtWrite::AsBefore => AtWrite::Go,
            crate::standin::AtWrite::Tabled => {
                crate::standin::skipped(crate::standin::Skip::Tabled);
                AtWrite::Tabled
            }
            crate::standin::AtWrite::Ask => {
                count(AT_WRITE_ASKED, 1);
                AtWrite::Offer
            }
            crate::standin::AtWrite::FromCopy => {
                made[index as usize] = key;
                let kept = make(view, self.cpu(index));
                if kept.is_none() {
                    null_for(view, self.cpu(index));
                }
                if matches!(kept, Some(Some(_))) {
                    show_after_made(view);
                }
                self.keep(index, kept.flatten());
                count(AT_WRITE_FILLED, 1);
                #[cfg(feature = "diagnostics")]
                crate::capture::op(0, || format!("texture stand-in: slot {index} made at the title's write from its texture's filled host copy"));
                AtWrite::Done
            }
        }
    }

    /// `VICTORY_TEXTURE_STANDIN`: a stand-in for title slot `index`, at
    /// `handle` with record `key` of `view` (`from_pass`: asked by the pass
    /// for a slot seen read that it refused). No lock of the heap's held.
    fn standin_offer(&self, index: u32, handle: u64, key: u64, view: &View, from_pass: bool) {
        let View::Placed(false, resource, desc) = view else { return };
        let frame = crate::frame::current();
        let made = crate::standin::make(resource, desc, handle, key, frame);
        if made == Err(crate::standin::Skip::PoolFull)
            && crate::feedback::on()
            && crate::feedback::sampled_within(index, crate::feedback::seen_frames())
        {
            crate::standin::count(crate::standin::POOL_FULL_SEEN, 1);
        }
        #[cfg(feature = "diagnostics")]
        crate::capture::op(0, || {
            let by = if from_pass { "the pass (seen read, refused)" } else { "the title's write" };
            match made {
                Ok(m) => format!("texture stand-in: slot {index} asked by {by}: {m:?}, shown once its fill has run"),
                Err(why) => format!("texture stand-in: slot {index} asked by {by}: none ({why:?})"),
            }
        });
        let _ = (made, from_pass);
    }

    /// `VICTORY_TEXTURE_STANDIN`: the pass refused title slot `index` (at
    /// `handle`) for want of room, and shaders were seen reading it: a
    /// stand-in, if it shows none. True if one was asked for.
    pub(crate) fn standin_from_pass(&self, index: u32, handle: u64) -> bool {
        if index >= self.count || self.sampler {
            return false;
        }
        {
            let made = self.made.lock().unwrap_or_else(|e| e.into_inner());
            if made.get(index as usize).is_none_or(|&key| key != 0) {
                return false;
            }
            if self.standins.lock().unwrap_or_else(|e| e.into_inner()).contains_key(&index) {
                return false;
            }
            // Held back until its copy's upload has run
            // (`crate::show_after`): its copy is made and its upload on
            // its way, so none is asked for (one queued before is shown
            // there meanwhile: `standin_show`).
            if self.holding.load(std::sync::atomic::Ordering::Relaxed) > 0
                && self.holds.lock().unwrap_or_else(|e| e.into_inner()).contains(index)
            {
                return false;
            }
        }
        // Its stand-in is made already, its show queued.
        if crate::standin::waiting(handle, crate::frame::current()) {
            return false;
        }
        // SAFETY: the handle is a descriptor slot in title memory.
        let [tag, i, generation] = unsafe { (handle as *const [u32; 3]).read_unaligned() };
        if tag != VIEW_TAG {
            return false;
        }
        let Some(view) = view_at(i, generation) else { return false };
        crate::standin::count(crate::standin::IN_PASS_ASKED, 1);
        self.standin_offer(index, handle, u64::from(generation) << 32 | u64::from(i), &view, true);
        true
    }

    /// `VICTORY_TEXTURE_STANDIN`: title slot `index` (at `handle`) shows
    /// `tail`, a stand-in for the view of record `key` whose fill has run
    /// ahead of every list that may read the slot from now on
    /// (`crate::standin::ready_shows`). Not if the slot was made since, or
    /// the title wrote it with another record.
    pub(crate) fn standin_show(&self, index: u32, handle: u64, key: u64, tail: &std::sync::Arc<crate::standin::Tail>) -> Result<(), &'static str> {
        if index >= self.count || self.sampler {
            return Err("not a title view slot");
        }
        // Made from title memory before a copy on the card filled the
        // texture (or the host wrote it): that memory holds another image,
        // or none. The pass makes the slot from its host copy.
        if crate::texture::host_wrote(tail.texture) {
            crate::standin::count(crate::standin::SHOW_FILLED, 1);
            return Err("GPU-filled since its stand-in was made");
        }
        let host = host().ok_or("no host")?;
        let made = self.made.lock().unwrap_or_else(|e| e.into_inner());
        if made[index as usize] != 0 {
            return Err("made since");
        }
        // Made since, its view held back until its copy's upload has run
        // (`crate::show_after`): the slot reads nothing meanwhile, and the
        // stand-in for the record it is held for is shown in place of that
        // (below, once nothing else refuses it). One held for another
        // record is not this stand-in's.
        let held = self.holding.load(std::sync::atomic::Ordering::Relaxed) > 0
            && self.holds.lock().unwrap_or_else(|e| e.into_inner()).contains(index);
        // SAFETY: the handle is a descriptor slot in title memory.
        let [tag, i, generation] = unsafe { (handle as *const [u32; 3]).read_unaligned() };
        if tag != VIEW_TAG || u64::from(generation) << 32 | u64::from(i) != key {
            return Err("written since");
        }
        let Some(View::Placed(false, _, desc)) = view_at(i, generation) else {
            return Err("its view is gone");
        };
        let words: [u32; 10] = desc[..10].try_into().unwrap_or([0; 10]);
        let mut d = srv_desc(&words);
        if !matches!(
            d.ViewDimension,
            D3D12_SRV_DIMENSION_TEXTURE2D
                | D3D12_SRV_DIMENSION_TEXTURE2DARRAY
                | D3D12_SRV_DIMENSION_TEXTURECUBE
                | D3D12_SRV_DIMENSION_TEXTURECUBEARRAY
        ) {
            return Err("a view dimension with no stand-in");
        }
        if !fits(&tail.resource, Some(&mut d.Format), false) {
            return Err("a view format of another family");
        }
        // The stand-in's levels are the title's from its first on.
        srv_without_top_mips(&mut d, tail.shape.first, u32::from(tail.shape.levels));
        // `VICTORY_SHOW_AFTER`: the hold goes over to the stand-in, the
        // copy it kept made beside (as a draw's making leaves a slot that
        // showed its stand-in already, `after`): `standin_finish` changes
        // the slot over once that copy's first upload has run, or after 30
        // frames from the hold puts the slot in the queue again. (The
        // holds' lock is let go before the stand-ins' is taken.)
        let whole = if held {
            let mut holds = self.holds.lock().unwrap_or_else(|e| e.into_inner());
            let Some(hold) = holds.to_standin(index, key) else {
                return Err("made since, held for its upload");
            };
            self.holding.store(holds.len(), std::sync::atomic::Ordering::Relaxed);
            crate::show_after::holding(holds.len());
            crate::show_after::count(crate::show_after::TO_STANDIN, 1);
            Some((hold.copy, hold.since))
        } else {
            None
        };
        let after = whole.is_some();
        // SAFETY: a live texture and a slot of our heap.
        unsafe { host.device.CreateShaderResourceView(&tail.resource, Some(&d), self.cpu(index)) };
        self.keep_as(index, Some(tail.resource.clone()), true);
        let mut standins = self.standins.lock().unwrap_or_else(|e| e.into_inner());
        let old = standins.insert(
            index,
            Shown { key, handle, tail: tail.clone(), since: crate::frame::current(), whole, switch: None, after },
        );
        #[cfg(feature = "diagnostics")]
        if after {
            crate::capture::op(0, || format!("show after: slot {index} held back shows its stand-in until its upload has run"));
        }
        if old.is_some() {
            crate::standin::left();
        }
        drop(made);
        Ok(())
    }

    /// `VICTORY_TEXTURE_STANDIN`: whether title slot `index` shows a
    /// stand-in now (`crate::ped_watch`).
    #[cfg(feature = "diagnostics")]
    pub(crate) fn standin_shown(&self, index: u32) -> bool {
        crate::standin::on() && self.standins.lock().unwrap_or_else(|e| e.into_inner()).contains_key(&index)
    }

    /// `VICTORY_TEXTURE_STANDIN`: of title slots `slots`, how many show a
    /// stand-in.
    pub(crate) fn standins_among(&self, slots: &[u32]) -> u64 {
        if !crate::standin::on() {
            return 0;
        }
        let standins = self.standins.lock().unwrap_or_else(|e| e.into_inner());
        slots.iter().filter(|i| standins.contains_key(i)).count() as u64
    }

    /// `VICTORY_TEXTURE_STANDIN`: the pass uploaded title slot `index`'s
    /// host copy made beside its stand-in on `list`: the slot changes over
    /// once the submission of that list has run.
    pub(crate) fn standin_switch(&self, list: &crate::host::HostList, index: u32) {
        let mut standins = self.standins.lock().unwrap_or_else(|e| e.into_inner());
        let Some(shown) = standins.get_mut(&index) else { return };
        if shown.whole.is_none() || shown.switch.is_some() {
            return;
        }
        let number = std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0));
        let noted = number.clone();
        list.defer_host(move || noted.store(crate::host::started(), std::sync::atomic::Ordering::Release));
        shown.switch = Some(number);
    }

    /// `VICTORY_TEXTURE_STANDIN`, at the start of the pass over textures
    /// picked by index in `frame`: the shows whose fill has run are
    /// applied; slots whose texture became GPU-filled (once the submission
    /// of that copy has run), and those whose whole copy's upload has run,
    /// show their host copy (made from their view); one whose whole copy is
    /// gone, or whose upload went to no submission in 30 frames, waits in
    /// the queue again; with the pool nine tenths taken, stand-ins of slots
    /// not seen read in `crate::standin::EVICT_FRAMES` frames (and shown 8
    /// or more) go.
    pub(crate) fn standin_finish(&self, frame: u64) {
        use crate::standin::{
            EVICTED, FILLED_SWITCHED, LEFT, REQUEUED, SWITCHED, SWITCHED_BEFORE_FINISH, WHOLE_LOST, count,
        };
        use std::sync::atomic::Ordering::Acquire;
        if self.sampler {
            return;
        }
        crate::standin::pass_started(frame);
        crate::descriptor::standin_show_all(crate::standin::ready_shows(), frame);
        let finished = crate::host::finished();
        // shortcut: taken by whichever heap's pass looks first (one view
        // heap in the titles run so far).
        let filled = crate::standin::take_filled(finished);
        let tight = crate::standin::pool_tight();
        let mut requeue = Vec::new();
        {
            let mut made = self.made.lock().unwrap_or_else(|e| e.into_inner());
            let mut standins = self.standins.lock().unwrap_or_else(|e| e.into_inner());
            if standins.is_empty() {
                return;
            }
            enum Do {
                Filled,
                Switch,
                Again,
                Evict,
            }
            let mut todo = Vec::new();
            for (&index, shown) in standins.iter() {
                if filled.contains(&shown.tail.texture) {
                    todo.push((index, Do::Filled));
                } else if let Some(number) = &shown.switch {
                    let number = number.load(Acquire);
                    if crate::standin::switch_ready(number, finished) {
                        todo.push((index, Do::Switch));
                    } else if number == 0 && shown.whole.as_ref().is_some_and(|w| frame > w.1 + 30) {
                        todo.push((index, Do::Again));
                    }
                } else if shown.after
                    && shown.whole.as_ref().is_some_and(|(whole, _)| {
                        crate::standin::switch_ready(whole.first_upload.load(std::sync::atomic::Ordering::Relaxed), finished)
                    })
                {
                    // `VICTORY_SHOW_AFTER`: a copy a draw made beside the
                    // stand-in names no list; its first upload has run.
                    todo.push((index, Do::Switch));
                } else if shown.whole.as_ref().is_some_and(|w| frame > w.1 + 30) {
                    todo.push((index, Do::Again));
                } else if tight
                    && shown.whole.is_none()
                    && frame > shown.since + 8
                    && !crate::feedback::sampled_within(index, crate::standin::EVICT_FRAMES)
                {
                    todo.push((index, Do::Evict));
                }
            }
            for (index, what) in todo {
                match what {
                    Do::Again => {
                        if let Some(shown) = standins.get_mut(&index) {
                            shown.whole = None;
                            shown.switch = None;
                            shown.after = false;
                        }
                        count(REQUEUED, 1);
                        requeue.push(index);
                    }
                    Do::Filled | Do::Switch => {
                        if matches!(what, Do::Switch) {
                            let Some(shown) = standins.get_mut(&index) else { continue };
                            // The whole copy must still be the texture's:
                            // made again from the view, the slot would show
                            // whatever copy the texture has now.
                            let texture = shown.tail.texture as crate::object::This;
                            let same = shown.whole.as_ref().is_some_and(|(whole, _)| {
                                crate::resource::host_copy_now(texture).is_some_and(|c| std::sync::Arc::ptr_eq(&c, whole))
                            });
                            if !same {
                                count(WHOLE_LOST, 1);
                                shown.whole = None;
                                shown.switch = None;
                                shown.after = false;
                                requeue.push(index);
                                continue;
                            }
                            // Must be 0: by the copy's own note, no upload
                            // into it has run (its first fill went to no
                            // submission, or to one not finished).
                            let fill = shown
                                .whole
                                .as_ref()
                                .map_or(0, |(whole, _)| whole.first_fill.load(std::sync::atomic::Ordering::Relaxed));
                            if !crate::standin::switch_ready(fill, finished) {
                                count(SWITCHED_BEFORE_FINISH, 1);
                            }
                        }
                        let Some(shown) = standins.remove(&index) else { continue };
                        crate::standin::left();
                        if made[index as usize] != 0 {
                            continue;
                        }
                        if self.remake(&mut made, index, shown.key) {
                            count(if matches!(what, Do::Filled) { FILLED_SWITCHED } else { SWITCHED }, 1);
                            crate::standin::switched(frame.saturating_sub(shown.since));
                            #[cfg(feature = "diagnostics")]
                            crate::capture::op(0, || format!("texture stand-in: slot {index} switched to its host copy"));
                        } else {
                            // The host makes nothing of the view now, or the
                            // view is gone: null (the stand-in, let go with
                            // `shown`, may soon hold another texture's
                            // bytes, or be freed), and it waits as any slot
                            // made null.
                            match view_at(shown.key as u32, (shown.key >> 32) as u32) {
                                Some(view) => null_for(&view, self.cpu(index)),
                                None => null_view(self.cpu(index)),
                            }
                            self.keep(index, None);
                            requeue.push(index);
                        }
                    }
                    Do::Evict => {
                        let Some(shown) = standins.remove(&index) else { continue };
                        crate::standin::left();
                        count(LEFT, 1);
                        count(EVICTED, 1);
                        crate::standin::evicted(shown.handle, frame);
                        match view_at(shown.key as u32, (shown.key >> 32) as u32) {
                            Some(view) => null_for(&view, self.cpu(index)),
                            None => null_view(self.cpu(index)),
                        }
                        self.keep(index, None);
                        #[cfg(feature = "diagnostics")]
                        crate::capture::op(0, || format!("texture stand-in: slot {index} let go for the pool's room (not seen read)"));
                    }
                }
            }
        }
        if !requeue.is_empty() {
            let mut textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
            for index in requeue {
                textures.written(index, frame, 0, true);
            }
        }
    }

    /// `VICTORY_TEXTURE_STANDIN`: title slot `index` (its slots' lock held)
    /// stops showing a stand-in, if it shows one, and reads nothing. True if
    /// it showed one.
    fn standin_drop(&self, index: u32) -> bool {
        if !crate::standin::on() || self.sampler {
            return false;
        }
        let Some(shown) = self.standins.lock().unwrap_or_else(|e| e.into_inner()).remove(&index) else {
            return false;
        };
        crate::standin::left();
        crate::standin::count(crate::standin::LEFT, 1);
        match view_at(shown.key as u32, (shown.key >> 32) as u32) {
            Some(view) => null_for(&view, self.cpu(index)),
            None => null_view(self.cpu(index)),
        }
        self.keep(index, None);
        true
    }

    /// `VICTORY_TEXTURE_SWAP` (`crate::swap`): title slot `index` (the
    /// slots' lock held, `made`) is made from record `key` of `view`, at
    /// `handle`; `later`, `for_draw` as in `mirror`; `waiting`, a view of a
    /// texture object with no host copy yet. True if the slot is left as it
    /// is: a title write of a slot sampled lately, and not read through a
    /// table, that shows a copy which is a picture of the new view's memory
    /// (`crate::resource::pictures`) begins a swap (the old view stays); a
    /// making of a slot with a swap under way
    /// (the pass, a draw, a texture object's waiting slots) makes the new
    /// copy beside the old one, or changes over at once if that copy holds
    /// the host's own contents.
    #[allow(clippy::too_many_arguments)]
    fn swap_at_write(
        &self,
        made: &mut [u64],
        index: u32,
        key: u64,
        handle: u64,
        view: &View,
        later: bool,
        for_draw: bool,
        waiting: bool,
    ) -> bool {
        use crate::swap::{ENDED, NOT_SAME, OBJECTS, STARTED, count};
        use std::sync::atomic::Ordering::Relaxed;
        let frame = crate::frame::current();
        let shown = made[index as usize];
        let old = || view_at(shown as u32, (shown >> 32) as u32);
        // Most makings: no swap under way, and not a write that begins one.
        if self.swapping.load(Relaxed) == 0 && (for_draw || !later || shown == 0) {
            return false;
        }
        let mut swaps = self.swaps.lock().unwrap_or_else(|e| e.into_inner());
        // Whether the slot may keep its old copy for a title write of
        // `view` (`crate::swap::keeps`): cheapest first, the prints last.
        let may_keep = || {
            let texture = waiting || matches!(view, View::Placed(false, resource, _) if resource[0] != 1);
            let Some(old) = old() else { return false };
            let compatible = texture && swap_compatible(&old, view);
            if !compatible || !self.showing(index) {
                return false;
            }
            let sampled = crate::feedback::on() && crate::feedback::sampled_within(index, crate::swap::READ_FRAMES);
            let tabled = self.tabled_within(index, crate::swap::READ_FRAMES);
            if !sampled || tabled {
                return false;
            }
            let from_copy = crate::standin::on() && placed_copy_shows(view);
            let same = !from_copy && swap_same_picture(&old, view);
            if !from_copy && !same {
                count(NOT_SAME, 1);
            }
            crate::swap::keeps(true, sampled, tabled, texture, compatible, same, from_copy)
        };
        if let std::collections::hash_map::Entry::Vacant(entry) = swaps.entry(index) {
            // Only the title's write of a view the slot would wait for.
            if for_draw || !later || shown == 0 || !may_keep() {
                return false;
            }
            entry.insert(Swap { key, handle, since: frame, whole: None, switch: None });
            self.swapping.store(swaps.len(), Relaxed);
            count(STARTED, 1);
            if waiting {
                count(OBJECTS, 1);
            }
            crate::popout::swap_started(index, frame);
            #[cfg(feature = "diagnostics")]
            crate::capture::op(0, || format!("texture swap: slot {index} written with a view of the picture it shows: keeps its host copy until the new one is uploaded"));
            return true;
        }
        if swaps.get(&index).is_some_and(|swap| swap.key != key) {
            // Written again (or copied as bytes): on towards the newer view
            // if the title wrote one the slot may wait for, else the old way
            // (a draw's making of another record too).
            if for_draw || !later || !may_keep() {
                swap_remove(&mut swaps, index);
                self.swapping.store(swaps.len(), Relaxed);
                count(ENDED, 1);
                return false;
            }
            let Some(swap) = swaps.get_mut(&index) else { return false };
            swap.key = key;
            swap.handle = handle;
            swap.whole = None;
            swap.switch = None;
        }
        let Some(swap) = swaps.get_mut(&index) else { return false };
        if !for_draw {
            return true;
        }
        let texture = match placed_texture(view).as_ref().unwrap_or(view) {
            &View::Shader(t, _) => Some(t),
            _ => None,
        };
        let Some(texture) = texture else {
            swap_remove(&mut swaps, index);
            self.swapping.store(swaps.len(), Relaxed);
            count(ENDED, 1);
            return false;
        };
        if swap.whole.is_none() {
            // Refused at the cap: the old copy stays, for as long as a
            // swap may.
            let Some(copy) = crate::resource::host_copy(texture as crate::object::This) else {
                return true;
            };
            if crate::texture::host_wrote(texture) || !crate::texture::title_written(&copy.texture) {
                // The host's own contents: nothing to upload, made now.
                let since = swap.since;
                swap_remove(&mut swaps, index);
                self.swapping.store(swaps.len(), Relaxed);
                crate::swap::switched(frame.saturating_sub(since));
                return false;
            }
            let fresh = copy.first_fill.load(Relaxed) == 0;
            swap.whole = Some((copy, frame, fresh, texture));
        }
        true
    }

    /// `VICTORY_TEXTURE_SWAP`: whether title slot `index` keeps its old
    /// copy now (a swap is under way: `crate::relook`'s ring does not look
    /// at it then).
    pub(crate) fn swap_pending(&self, index: u32) -> bool {
        self.swapping.load(std::sync::atomic::Ordering::Relaxed) > 0
            && self.swaps.lock().unwrap_or_else(|e| e.into_inner()).contains_key(&index)
    }

    /// `VICTORY_TEXTURE_SWAP`: title slot `index` (the slots' lock held)
    /// keeps its old copy no longer. True if it did.
    fn swap_end(&self, index: u32) -> bool {
        use std::sync::atomic::Ordering::Relaxed;
        if self.swapping.load(Relaxed) == 0 {
            return false;
        }
        let mut swaps = self.swaps.lock().unwrap_or_else(|e| e.into_inner());
        let ended = swap_remove(&mut swaps, index).is_some();
        self.swapping.store(swaps.len(), Relaxed);
        ended
    }

    /// `VICTORY_TEXTURE_SWAP`: the pass (or a draw) uploaded title slot
    /// `index`'s new copy made beside its old one on `list`: the slot
    /// changes over once the submission of that list has run.
    pub(crate) fn swap_switch(&self, list: &crate::host::HostList, index: u32) {
        if self.swapping.load(std::sync::atomic::Ordering::Relaxed) == 0 {
            return;
        }
        let mut swaps = self.swaps.lock().unwrap_or_else(|e| e.into_inner());
        let Some(swap) = swaps.get_mut(&index) else { return };
        if swap.whole.is_none() || swap.switch.is_some() {
            return;
        }
        let number = std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0));
        let noted = number.clone();
        list.defer_host(move || noted.store(crate::host::started(), std::sync::atomic::Ordering::Release));
        swap.switch = Some(number);
    }

    /// `VICTORY_TEXTURE_SWAP`, at the start of the pass over textures
    /// picked by index in `frame` ([`crate::swap::decide`]): swaps whose new
    /// copy's upload has run change over to it (its view written over the
    /// old one, never null in between); those whose copy went to no
    /// submission are served again; those under way for longer than
    /// `crate::swap::MOST_FRAMES` go the old way (null, a stand-in asked
    /// for, due again).
    pub(crate) fn swap_finish(&self, frame: u64) {
        use crate::swap::{GAVE_UP, Step, count};
        use std::sync::atomic::Ordering::{Acquire, Relaxed};
        if self.sampler || self.swapping.load(Relaxed) == 0 {
            return;
        }
        let finished = crate::host::finished();
        let mut requeue = Vec::new();
        let mut offers = Vec::new();
        {
            let mut made = self.made.lock().unwrap_or_else(|e| e.into_inner());
            let mut swaps = self.swaps.lock().unwrap_or_else(|e| e.into_inner());
            let todo: Vec<(u32, Step)> = swaps
                .iter()
                .filter_map(|(&index, swap)| {
                    let host_own = swap.whole.as_ref().is_some_and(|(copy, _, _, texture)| {
                        crate::texture::host_wrote(*texture) || !crate::texture::title_written(&copy.texture)
                    });
                    let switch = swap.switch.as_ref().map_or(0, |n| n.load(Acquire));
                    let fresh = swap.whole.as_ref().and_then(|(copy, _, fresh, _)| fresh.then(|| copy.first_fill.load(Relaxed)));
                    let at = swap.whole.as_ref().map(|w| w.1);
                    match crate::swap::decide(frame, swap.since, at, host_own, switch, fresh, finished) {
                        Step::Wait => None,
                        step => Some((index, step)),
                    }
                })
                .collect();
            for (index, step) in todo {
                match step {
                    Step::Wait => {}
                    Step::Again => {
                        if let Some(swap) = swaps.get_mut(&index) {
                            swap.whole = None;
                            swap.switch = None;
                        }
                        requeue.push(index);
                    }
                    Step::Switch => {
                        let Some(swap) = swaps.get_mut(&index) else { continue };
                        // The copy made beside must still be the texture's:
                        // made from the view, the slot would show whatever
                        // copy the texture has now.
                        let same = swap.whole.as_ref().is_some_and(|(whole, _, _, texture)| {
                            crate::resource::host_copy_now(*texture as crate::object::This)
                                .is_some_and(|c| std::sync::Arc::ptr_eq(&c, whole))
                        });
                        if !same {
                            swap.whole = None;
                            swap.switch = None;
                            requeue.push(index);
                            continue;
                        }
                        let Some(swap) = swap_remove(&mut swaps, index) else { continue };
                        let before = made[index as usize];
                        if self.remake(&mut made, index, swap.key) {
                            crate::swap::switched(frame.saturating_sub(swap.since));
                            #[cfg(feature = "diagnostics")]
                            crate::capture::op(0, || format!("texture swap: slot {index} changed over to its new host copy"));
                        } else {
                            // The host makes nothing of the view now (its
                            // `remake` made the slot null).
                            made[index as usize] = 0;
                            if self.keep(index, None) {
                                self.popped(index, before, crate::popout::Cause::MakeFailed);
                            }
                            requeue.push(index);
                        }
                    }
                    Step::GiveUp => {
                        let Some(swap) = swap_remove(&mut swaps, index) else { continue };
                        count(GAVE_UP, 1);
                        let before = std::mem::take(&mut made[index as usize]);
                        match view_at(swap.key as u32, (swap.key >> 32) as u32) {
                            Some(view) => {
                                null_for(&view, self.cpu(index));
                                offers.push((index, swap.handle, swap.key, view));
                            }
                            None => null_view(self.cpu(index)),
                        }
                        if self.keep(index, None) {
                            self.popped(index, before, crate::popout::Cause::SwapGaveUp);
                        }
                        requeue.push(index);
                        #[cfg(feature = "diagnostics")]
                        crate::capture::op(0, || format!("texture swap: slot {index} kept its copy as long as it may: null, as before"));
                    }
                }
            }
            self.swapping.store(swaps.len(), Relaxed);
        }
        if !requeue.is_empty() {
            let mut textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
            for &index in &requeue {
                textures.written(index, frame, 0, true);
            }
        }
        if crate::standin::on() {
            for (index, handle, key, view) in offers {
                self.standin_offer(index, handle, key, &view, false);
            }
        }
    }

    /// `VICTORY_SHOW_AFTER` (`crate::show_after`): title slot `index` is no
    /// longer held back for its copy's upload, if it was (the slot is left
    /// as it is). Under the slots' lock.
    fn show_after_end(&self, index: u32) {
        use std::sync::atomic::Ordering::Relaxed;
        if self.holding.load(Relaxed) == 0 {
            return;
        }
        let mut holds = self.holds.lock().unwrap_or_else(|e| e.into_inner());
        if holds.end(index) {
            self.holding.store(holds.len(), Relaxed);
            crate::show_after::holding(holds.len());
            crate::show_after::count(crate::show_after::ENDED, 1);
        }
    }

    /// `VICTORY_SHOW_AFTER`: title slot `index` (the slots' lock held) is
    /// made from record `key`. True if `mirror` has nothing to do: the
    /// title wrote back the record the slot is held for, or a draw or the
    /// pass makes it again while no upload into its copy has run (a table
    /// made afresh for every draw asks at every draw). A making of that
    /// record by a draw that reads the slot in place, or once the upload
    /// has run, goes on (to [`HostHeap::show_after_at_make`]); any other
    /// record ends the hold.
    fn show_after_written(&self, index: u32, key: u64, for_draw: bool) -> bool {
        use crate::show_after::Written;
        use std::sync::atomic::Ordering::Relaxed;
        let mut holds = self.holds.lock().unwrap_or_else(|e| e.into_inner());
        let ready = |copy: &std::sync::Arc<crate::resource::HostTexture>| {
            crate::show_after::fill(false, copy.first_upload.load(Relaxed), crate::host::finished()).ready()
        };
        match holds.written(index, key, for_draw, crate::show_after::in_place_now(), ready) {
            Written::Stays => true,
            Written::NotHeld | Written::GoesOn => false,
            Written::Ended => {
                self.holding.store(holds.len(), Relaxed);
                crate::show_after::holding(holds.len());
                crate::show_after::count(crate::show_after::ENDED, 1);
                false
            }
        }
    }

    /// `VICTORY_SHOW_AFTER` (`crate::show_after::at_make`): title slot
    /// `index` (the slots' lock held, `made`) is about to be made from
    /// record `key` of `view`, at `handle`; `left`, a stand-in it showed
    /// was just ended (its descriptor is still there). True if the slot is
    /// held back: its view is of a texture the title fills whose host copy
    /// (made here if there is none, as the making would) has had no upload
    /// run. The slot stays as it is, or is made null; the caller brings
    /// the copy up to date as if the slot had been made, and
    /// [`HostHeap::show_after_finish`] makes it once that has run.
    fn show_after_at_make(&self, made: &mut [u64], index: u32, key: u64, handle: u64, view: &View, left: bool) -> bool {
        use crate::show_after::{AtMake, HELD, Released, Shows, count};
        use std::sync::atomic::Ordering::Relaxed;
        use windows::core::Interface;
        let frame = crate::frame::current();
        let in_place = crate::show_after::in_place_now();
        // What ends a hold on the way out: shown now (its upload has run),
        // or made as before for another reason.
        let release = |ready: bool| {
            if self.holding.load(Relaxed) == 0 {
                return;
            }
            let mut holds = self.holds.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(how) = holds.release(index, ready, frame) {
                self.holding.store(holds.len(), Relaxed);
                crate::show_after::holding(holds.len());
                match how {
                    Released::Shown(frames) => crate::show_after::shown(frames),
                    Released::Ended => count(crate::show_after::ENDED, 1),
                }
            }
        };
        let Some((texture, copy)) = title_copy(view, true) else {
            release(false);
            return false;
        };
        let fill = fill_of(texture, &copy);
        let shown = made[index as usize];
        let shows = if shown != 0 {
            let this = self
                .kept
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .get(index as usize)
                .and_then(Option::as_ref)
                .is_some_and(|kept| kept.as_raw() == copy.texture.as_raw());
            if this {
                Shows::ThisCopy
            } else if view_at(shown as u32, (shown >> 32) as u32).is_some_and(|old| same_placed_texture(&old, view)) {
                Shows::SameTexture
            } else {
                Shows::Other
            }
        } else if left {
            Shows::StandinLeft
        } else {
            Shows::Nothing
        };
        let null = match crate::show_after::at_make(in_place, fill, shows) {
            AtMake::AsBefore => {
                release(fill.ready());
                return false;
            }
            AtMake::Hold { null } => null,
        };
        if null && shown != 0 {
            // (Ends a hold of the slot's too: put back below.)
            self.unmake(made, index, crate::popout::Cause::WriteOther);
        } else if null {
            null_for(view, self.cpu(index));
            self.keep(index, None);
        }
        let shown = made[index as usize];
        let mut holds = self.holds.lock().unwrap_or_else(|e| e.into_inner());
        if holds.hold(index, key, handle, frame, shown, copy) {
            count(HELD, 1);
            #[cfg(feature = "diagnostics")]
            crate::capture::op(0, || {
                format!("show after: slot {index} held back, its texture's host copy at {fill:?} (made once its upload has run)")
            });
        }
        self.holding.store(holds.len(), Relaxed);
        crate::show_after::holding(holds.len());
        true
    }

    /// `VICTORY_SHOW_AFTER`, at the start of the pass over textures picked
    /// by index in `frame` (`crate::show_after::decide`): each held slot
    /// whose copy's first upload has run is made from its view; one held
    /// `crate::show_after::MOST_FRAMES` frames with none run is made as
    /// before; one the title wrote, or that was made or made null since,
    /// or whose view or copy is gone, is left as it is (one with no copy
    /// waits in the queue again).
    pub(crate) fn show_after_finish(&self, frame: u64) {
        use crate::show_after::{Done, GAVE_UP, Look, Step, count};
        use std::sync::atomic::Ordering::Relaxed;
        if self.sampler || self.holding.load(Relaxed) == 0 {
            return;
        }
        let mut requeue = Vec::new();
        {
            let mut made = self.made.lock().unwrap_or_else(|e| e.into_inner());
            let mut holds = self.holds.lock().unwrap_or_else(|e| e.into_inner());
            let done = holds.finish(frame, |index, hold| {
                // SAFETY: the handle is a descriptor slot in title memory.
                let [tag, i, generation] = unsafe { (hold.handle as *const [u32; 3]).read_unaligned() };
                let as_held = tag == VIEW_TAG
                    && u64::from(generation) << 32 | u64::from(i) == hold.key
                    && made.get(index as usize).is_some_and(|&shown| shown == hold.shown);
                // The copy the view names now (nothing is made by the
                // asking, nor counted as a use: [`title_copy`]).
                let view = as_held.then(|| view_at(hold.key as u32, (hold.key >> 32) as u32)).flatten();
                let copy = view.as_ref().and_then(|view| title_copy(view, false));
                Look { as_held, view: view.is_some(), copy: copy.map(|(texture, copy)| (fill_of(texture, &copy), copy)) }
            });
            for Done { index, hold, step, no_copy } in done {
                match step {
                    Step::Wait => {}
                    Step::End => {
                        count(crate::show_after::ENDED, 1);
                        if no_copy {
                            requeue.push(index);
                        }
                    }
                    Step::Show | Step::GiveUp => {
                        let before = made[index as usize];
                        if self.remake(&mut made, index, hold.key) {
                            if step == Step::Show {
                                crate::show_after::shown(frame.saturating_sub(hold.since));
                            } else {
                                count(GAVE_UP, 1);
                            }
                            #[cfg(feature = "diagnostics")]
                            crate::capture::op(0, || {
                                let why = if step == Step::Show { "its upload has run" } else { "no upload run, as before" };
                                format!("show after: slot {index} made from its view ({why})")
                            });
                        } else {
                            // The host makes nothing of the view (its
                            // `remake` made the slot null): made from the
                            // record and null, as a making of it leaves it.
                            count(crate::show_after::ENDED, 1);
                            made[index as usize] = hold.key;
                            if self.keep(index, None) && before != 0 {
                                self.popped(index, before, crate::popout::Cause::MakeFailed);
                            }
                        }
                    }
                }
            }
            self.holding.store(holds.len(), Relaxed);
            crate::show_after::holding(holds.len());
        }
        if !requeue.is_empty() {
            let mut textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
            for index in requeue {
                textures.written(index, frame, 0, true);
            }
        }
    }

    /// Whether host slot `index` shows `buffer`; `None` if it shows no
    /// resource (a buffer view's slot must show the host copy that is
    /// brought up to date for it: `crate::draw::bound_copy`).
    pub(crate) fn shows(&self, index: u32, buffer: &ID3D12Resource) -> Option<bool> {
        let kept = self.kept.lock().unwrap_or_else(|e| e.into_inner());
        let shown = kept.get(index as usize)?.as_ref()?;
        Some(windows::core::Interface::as_raw(shown) == windows::core::Interface::as_raw(buffer))
    }

    /// Makes title slot `index` (title descriptor `handle`) again on the
    /// host copy its buffer view's range is on now, `buffer`
    /// (`VICTORY_SLOT_FOLLOW`, `crate::draw::bound_copy`): whether the slot
    /// shows it after; `None` if it was not made again. [`HostHeap::mirror`]
    /// makes a slot only when its record changes, and a buffer registered
    /// again at its place, or a smaller one made inside it, moves the range
    /// to another copy without one: the slot showed the old copy, which
    /// nothing brought up to date and whose writes nothing read back.
    ///
    /// Under the slots' lock, from the record the title has at `handle` now
    /// and only if the slot was made from that record: another bind may have
    /// made it from a newer one since the caller's `mirror` (its view's
    /// resource may be gone by now). A view the host makes nothing of
    /// leaves the slot as it was (`make` writes no descriptor then); one
    /// that does not land on `buffer` is not made again until its record
    /// changes, so a slot is made again at most once a record.
    /// shortcut: a list recorded before and not yet run reads the new copy
    /// through the slot, as it would after a title write of the slot.
    pub(crate) fn remake_buffer(&self, index: u32, handle: u64, buffer: &ID3D12Resource) -> Option<bool> {
        if index >= self.count || self.sampler {
            return None;
        }
        let made = self.made.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: the handle is a descriptor slot in title memory.
        let [tag, i, generation] = unsafe { (handle as *const [u32; 3]).read_unaligned() };
        let key = u64::from(generation) << 32 | u64::from(i);
        let mut unfollowed = self.unfollowed.lock().unwrap_or_else(|e| e.into_inner());
        if !may_remake(tag, key, made.get(index as usize).copied(), unfollowed.get(&index).copied()) {
            return None;
        }
        let view = view_at(i, generation).filter(|v| buffer_range(v).is_some())?;
        let Some(kept) = make(&view, self.cpu(index)) else {
            unfollowed.insert(index, key);
            return None;
        };
        let shows = kept.as_ref().is_some_and(|k| {
            windows::core::Interface::as_raw(k) == windows::core::Interface::as_raw(buffer)
        });
        if shows {
            unfollowed.remove(&index);
        } else {
            unfollowed.insert(index, key);
        }
        drop(unfollowed);
        self.keep(index, kept);
        drop(made);
        Some(shows)
    }

    /// What the queue of textures picked by index knows of title slot
    /// `index` at `frame`, in a few words (diagnostics).
    #[cfg(feature = "diagnostics")]
    pub(crate) fn texture_slot_state(&self, index: u32, frame: u64) -> String {
        let textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
        match textures.slots.get(&index) {
            None => "not queued".into(),
            Some(w) => format!(
                "queued due={} written@{} looks={} part_mapped={} recheck={}",
                if w.due <= frame { "now".to_string() } else { format!("@{}", w.due) },
                w.written,
                w.looks,
                w.mapped,
                w.checked.2 != 0
            ),
        }
    }

    /// The view host slot `index` was made from, in a few words, with the
    /// title and host addresses of a buffer view (diagnostics). "null" for
    /// a slot never made or left null.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn describe_slot(&self, index: u32) -> Option<String> {
        let key = *self.made.lock().unwrap_or_else(|e| e.into_inner()).get(index as usize)?;
        if key == 0 {
            return Some("null".into());
        }
        let view = view_at(key as u32, (key >> 32) as u32)?;
        let mut text: String = format!("{view:?}").chars().take(120).collect();
        if let Some((address, len)) = buffer_range(&view) {
            let host = crate::shadow::find(address, len.max(1)).map(|s| s.gpu(address));
            text.push_str(&format!(" title {address:#x}+{len:#x} host {host:#x?}"));
        }
        Some(text)
    }

    /// The heap's title slots, first dynamic slot and whether shaders keep
    /// title indices apart from the dynamic slots, in a few words
    /// (diagnostics).
    #[cfg(feature = "diagnostics")]
    pub(crate) fn slots_text(&self) -> String {
        format!(
            "host heap: title slots below {}, dynamic slots {}..{}, remap {}",
            self.count,
            self.first_dynamic,
            self.first_dynamic + self.dynamic,
            if self.layout.is_some() { "on" } else { "off" }
        )
    }

    /// For a title slot past the host's title slots (a host heap capped
    /// below the title's, NVIDIA: 737,854 title slots), what shaders read
    /// at `index` instead of the title's view (diagnostics); `None` for a
    /// slot the host has.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn past_title_text(&self, index: u32) -> Option<String> {
        if self.sampler || index < self.count {
            return None;
        }
        let reads = if self.layout.is_some() || index >= self.first_dynamic + self.dynamic {
            "the null slot".to_owned()
        } else {
            format!("dynamic slot {index} (VICTORY_VIEW_REMAP=0), whatever a list put there")
        };
        Some(format!(
            "PAST the host heap's title slots ({}): never made from the title's view, the shader reads {reads}",
            self.count
        ))
    }
}

/// Logs `what` the first time it happens.
macro_rules! once {
    ($($arg:tt)*) => {{
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::warn!($($arg)*));
    }};
}

/// A view description from its words, with the format as the host has it.
pub(crate) fn srv_desc(words: &[u32; 10]) -> D3D12_SHADER_RESOURCE_VIEW_DESC {
    let mut words = *words;
    words[0] = crate::resource::pc_format(words[0]);
    // SAFETY: 40 bytes in the host's layout.
    unsafe {
        std::ptr::from_ref(&words)
            .cast::<D3D12_SHADER_RESOURCE_VIEW_DESC>()
            .read_unaligned()
    }
}

pub(crate) fn uav_desc(words: &[u32; 10]) -> D3D12_UNORDERED_ACCESS_VIEW_DESC {
    let mut words = *words;
    words[0] = crate::resource::pc_format(words[0]);
    // SAFETY: 40 bytes in the host's layout.
    unsafe {
        std::ptr::from_ref(&words)
            .cast::<D3D12_UNORDERED_ACCESS_VIEW_DESC>()
            .read_unaligned()
    }
}

/// A buffer view of title memory at `address` on its host copy: the first
/// element moves by the copy's offset.
/// Bytes per element of a buffer view.
fn element_size(desc: &D3D12_SHADER_RESOURCE_VIEW_DESC) -> u64 {
    // SAFETY: a buffer view's union member.
    let buffer = unsafe { desc.Anonymous.Buffer };
    if buffer.StructureByteStride > 0 {
        u64::from(buffer.StructureByteStride)
    } else if buffer.Flags.0 & D3D12_BUFFER_SRV_FLAG_RAW.0 != 0 {
        4
    } else {
        crate::resource::element(desc.Format.0 as u32).map_or(0, |(bytes, _)| bytes)
    }
}

/// The title memory a buffer shader or unordered access view reads: its
/// address and length.
pub(crate) fn buffer_range(view: &View) -> Option<(u64, u64)> {
    let (base, words): (u64, &[u32; 10]) = match view {
        View::Shader(r, Some(desc)) => (
            crate::resource::buffer_bytes(*r as crate::object::This)?.0 as u64,
            desc,
        ),
        View::Placed(false, resource, desc) if resource[0] == 1 => (
            u64::from(desc[10]) | u64::from(desc[11]) << 32,
            desc[..10].try_into().ok()?,
        ),
        View::Unordered(r, _, Some(desc)) => {
            let base = crate::resource::buffer_bytes(*r as crate::object::This)?.0 as u64;
            return unordered_range(base, desc);
        }
        View::Placed(true, resource, desc) if resource[0] == 1 => {
            let base = u64::from(desc[10]) | u64::from(desc[11]) << 32;
            return unordered_range(base, desc[..10].try_into().ok()?);
        }
        _ => return None,
    };
    let desc = srv_desc(words);
    let element = element_size(&desc);
    // SAFETY: a buffer view's union member.
    let buffer = unsafe { desc.Anonymous.Buffer };
    Some((
        base + buffer.FirstElement * element,
        u64::from(buffer.NumElements) * element,
    ))
}

/// The title memory the host slot of buffer view `view` is made on
/// (address, bytes): the whole buffer the view is of, which is what
/// [`make`] finds the host copy by. [`buffer_range`] is the part of it the
/// view reads.
pub(crate) fn buffer_extent(view: &View) -> Option<(u64, u64)> {
    match view {
        View::Shader(r, Some(_)) | View::Unordered(r, _, Some(_)) => {
            let (data, len) = crate::resource::buffer_bytes(*r as crate::object::This)?;
            Some((data as u64, len))
        }
        View::Placed(_, resource, desc) if resource[0] == 1 => Some((
            u64::from(desc[10]) | u64::from(desc[11]) << 32,
            u64::from(resource[4]) | u64::from(resource[5]) << 32,
        )),
        _ => None,
    }
}

/// Whether a buffer view is brought up to date in the host copy its slot
/// shows ([`buffer_copy`]). On by default; `VICTORY_VIEW_EXTENT=0` looks the
/// copy up by the view's range alone, as before.
fn view_extent() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_VIEW_EXTENT").is_none_or(|v| v != "0"))
}

/// Whether [`HostHeap::remake_buffer`] makes a slot again: the title's
/// descriptor holds a view (`tag`, record `key`), the slot was made from
/// that record (`made`), and was not made again for it before without
/// landing (`left`).
fn may_remake(tag: u32, key: u64, made: Option<u64>, left: Option<u64>) -> bool {
    tag == VIEW_TAG && key != 0 && made == Some(key) && left != Some(key)
}

/// Whether [`buffer_copy`] finds buffer view `view`'s copy by the range it
/// reads, not by the whole buffer [`make`] made its slot on (a view that
/// begins past its buffer's end, `VICTORY_VIEW_EXTENT=0`, or a buffer no
/// host copy covers whole now): the slot may show another copy by design,
/// and making it again would not move it (or, for the last, would make
/// nothing).
pub(crate) fn copy_by_range(view: &View) -> bool {
    by_range_with(view, &|base, width| crate::shadow::find(base, width).is_some())
}

/// [`copy_by_range`], `covered` whether a host copy covers a buffer's
/// memory (base, width) whole.
fn by_range_with(view: &View, covered: &dyn Fn(u64, u64) -> bool) -> bool {
    let (Some((address, _)), Some((base, width))) = (buffer_range(view), buffer_extent(view)) else {
        return true;
    };
    !view_extent() || address < base || address - base >= width.max(1) || !covered(base, width)
}

/// The host copy buffer view `view` reads, and the title range (address,
/// bytes) it reads there; `None` for other views and empty ranges.
///
/// The copy is the one the view's slot shows: [`make`] finds it by the
/// whole buffer the view is of ([`buffer_extent`]). Looked up by the range
/// the view reads, as it was, the copy is another one wherever the two
/// lookups differ: for memory outside buffer objects, a view of a part of a
/// buffer that crosses a window line (the buffer's window is two cells, the
/// part's one), and for buffer objects, a part that also lies in a smaller
/// buffer object. The slot then showed a copy nothing brought up to date,
/// and what shaders wrote through it was looked for in the other copy.
pub(crate) fn buffer_copy(view: &View) -> Option<(std::sync::Arc<crate::shadow::Shadow>, u64, u64)> {
    let (address, len) = buffer_range(view)?;
    if len == 0 {
        return None;
    }
    if view_extent()
        && let Some((base, width)) = buffer_extent(view)
        // (The console is lax: a view may begin past its buffer's end.)
        && address >= base
        && address - base < width.max(1)
        && let Some(shadow) = crate::shadow::find(base, width)
    {
        // On the window of its own `buffer_srv` made the slot on, if any.
        let shadow = match srv_words(view) {
            Some(words) => srv_copy(shadow, base, width, &srv_desc(words), false)?,
            None => shadow,
        };
        return Some((shadow, address, len));
    }
    crate::shadow::find(address, len).map(|shadow| (shadow, address, len))
}

/// As [`buffer_copy`], making nothing (`crate::shadow::made`): the copy
/// the view's slot would show if that copy is made already, `None` if it
/// is not, or if the view would need a window of its own ([`srv_copy`]).
/// For a diagnostic looking at views no op of the run may read
/// (`VICTORY_DUMP_AFTER_BUFFERS`' views picked from the heap by a root
/// constant): a copy made for it would be a copy of a buffer, up to
/// hundreds of MiB, on the card for nothing.
#[cfg(feature = "diagnostics")]
pub(crate) fn made_buffer_copy(view: &View) -> Option<(std::sync::Arc<crate::shadow::Shadow>, u64, u64)> {
    let (address, len) = buffer_range(view)?;
    if len == 0 {
        return None;
    }
    if view_extent()
        && let Some((base, width)) = buffer_extent(view)
        && address >= base
        && address - base < width.max(1)
        && let Some(shadow) = crate::shadow::made(base, width)
    {
        if let Some(words) = srv_words(view) {
            let desc = srv_desc(words);
            let element = element_size(&desc);
            let offset = shadow.offset(address);
            if element > 1 && !offset.is_multiple_of(element) && srv_raw_window(offset, &desc).is_none() {
                return None;
            }
        }
        return Some((shadow, address, len));
    }
    crate::shadow::made(address, len).map(|shadow| (shadow, address, len))
}

/// Bytes an element of an unordered access buffer view.
fn unordered_element(words: &[u32; 10]) -> Option<u64> {
    let desc = uav_desc(words);
    // SAFETY: a buffer view's union member.
    let buffer = unsafe { desc.Anonymous.Buffer };
    if buffer.StructureByteStride > 0 {
        Some(u64::from(buffer.StructureByteStride))
    } else if buffer.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0 {
        Some(4)
    } else {
        Some(crate::resource::element(desc.Format.0 as u32)?.0)
    }
}

/// Bytes an element of a buffer shader or unordered access view (the
/// structure's stride, 4 for a raw view, else its format's), as
/// [`buffer_range`] counts them (`crate::host_rt_light`, and
/// `crate::cache_rooms` in all builds).
pub(crate) fn buffer_element(view: &View) -> Option<u64> {
    match view {
        View::Shader(_, Some(desc)) => Some(element_size(&srv_desc(desc))),
        View::Placed(false, resource, desc) if resource[0] == 1 => {
            Some(element_size(&srv_desc(desc[..10].try_into().ok()?)))
        }
        View::Unordered(_, _, Some(desc)) => unordered_element(desc),
        View::Placed(true, resource, desc) if resource[0] == 1 => unordered_element(desc[..10].try_into().ok()?),
        _ => None,
    }
}

/// [`buffer_range`] of an unordered access view of memory at `base`.
fn unordered_range(base: u64, words: &[u32; 10]) -> Option<(u64, u64)> {
    let desc = uav_desc(words);
    // SAFETY: a buffer view's union member.
    let buffer = unsafe { desc.Anonymous.Buffer };
    let element = unordered_element(words)?;
    Some((
        base + buffer.FirstElement * element,
        u64::from(buffer.NumElements) * element,
    ))
}

/// The host resource a slot made by [`make`] views, if any.
type Kept = Option<ID3D12Resource>;

/// A structured buffer view (`first`, `count` elements of `stride` bytes,
/// `offset` bytes into its host copy) as a raw view of the same bytes:
/// its first dword and its dwords. Translated shaders read untyped buffers
/// as raw bytes at `element * stride + offset` (the stride from the
/// used-resource entry, or from the table by heap slot for a buffer picked
/// by index), and a raw read through a structured view gives zeros on
/// NVIDIA (reported upstream with PR #193; structured reads through raw
/// views were right there). So the host's view is raw whenever it can be:
/// the bytes must start on 16 (the host's raw view alignment) and be whole
/// dwords. A view that cannot stays structured.
fn raw_window(offset: u64, first: u64, count: u32, stride: u32) -> Option<(u64, u32)> {
    if stride == 0 {
        return None;
    }
    let start = first.checked_mul(u64::from(stride))?.checked_add(offset)?;
    let bytes = u64::from(count) * u64::from(stride);
    (start % 16 == 0 && bytes % 4 == 0)
        .then(|| u32::try_from(bytes / 4).ok().map(|dwords| (start / 4, dwords)))
        .flatten()
}

/// Whether the host accepts a buffer view with these fields of a buffer of
/// `width` bytes. It removes the device for one it does not (view creation
/// returns nothing), and the console is laxer: the title's heap holds
/// views past their memory's end, of no elements, of typeless formats
/// without the raw flag, with strides the host has no structured buffers
/// for. Since every buffer view of the heap is made for shaders that pick
/// them by index, one such view ended the run (2026-11-24, run 10).
fn buffer_view_ok(format: DXGI_FORMAT, first: u64, count: u32, stride: u32, raw: bool, width: u64) -> bool {
    use crate::resource::family;
    let f = format.0 as u32;
    let element = if raw {
        // raw: R32 typeless, counted in dwords, starting on 16 bytes
        if format != DXGI_FORMAT_R32_TYPELESS || stride != 0 || !first.is_multiple_of(4) {
            return false;
        }
        4
    } else if stride > 0 {
        // structured: no format, a stride the host takes
        if format != DXGI_FORMAT_UNKNOWN || stride > 2048 || !stride.is_multiple_of(4) {
            return false;
        }
        u64::from(stride)
    } else {
        // typed: a format with a size that is not typeless
        let typeless = family(f) == f && family(f + 1) == f;
        match crate::resource::element(f) {
            Some((bytes, 1)) if f != 0 && !typeless && bytes > 0 => bytes,
            _ => return false,
        }
    };
    count > 0
        && first
            .checked_add(u64::from(count))
            .and_then(|end| end.checked_mul(element))
            .is_some_and(|end| end <= width)
}

fn buffer_srv(
    address: u64,
    len: u64,
    desc: D3D12_SHADER_RESOURCE_VIEW_DESC,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
) -> Option<Kept> {
    if srv_empty(address, &desc) {
        return None;
    }
    let shadow = srv_copy(crate::shadow::find(address, len)?, address, len, &desc, false)?;
    srv_on(&shadow, address, desc, at, false)
}

/// Whether a buffer shader view has no elements (logged once): the host
/// refuses such a view, the slot gets a null one instead.
fn srv_empty(address: u64, desc: &D3D12_SHADER_RESOURCE_VIEW_DESC) -> bool {
    // SAFETY: a buffer view's union member.
    let empty = unsafe { desc.Anonymous.Buffer.NumElements } == 0;
    if empty {
        once!(address = format_args!("{address:#x}"), "buffer shader view of zero elements");
    }
    empty
}

/// [`buffer_srv`] on host copy `shadow` of the memory at `address`.
/// `at_write`: at the title's write (`VICTORY_SLOT_NOW`): a view the host
/// refuses is not counted in [`REFUSED_VIEWS`], the pass that makes the
/// slot later refuses it again and counts it.
fn srv_on(
    shadow: &crate::shadow::Shadow,
    address: u64,
    mut desc: D3D12_SHADER_RESOURCE_VIEW_DESC,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
    at_write: bool,
) -> Option<Kept> {
    let offset = shadow.offset(address);
    let window = srv_raw_window(offset, &desc);
    if let Some((first, count)) = window {
        desc.Format = DXGI_FORMAT_R32_TYPELESS;
        desc.Anonymous.Buffer = D3D12_BUFFER_SRV {
            FirstElement: first,
            NumElements: count,
            StructureByteStride: 0,
            Flags: D3D12_BUFFER_SRV_FLAG_RAW,
        };
    }
    let element = element_size(&desc);
    // SAFETY: a buffer view's union member.
    let buffer = unsafe { &mut desc.Anonymous.Buffer };
    if window.is_none() {
        if element == 0 || offset % element != 0 {
            once!(
                offset,
                element,
                "buffer view not on an element of its host copy"
            );
            return None;
        }
        buffer.FirstElement += offset / element;
    }
    let (first, count, stride) = (buffer.FirstElement, buffer.NumElements, buffer.StructureByteStride);
    let raw = buffer.Flags.0 & D3D12_BUFFER_SRV_FLAG_RAW.0 != 0;
    // SAFETY: a live buffer.
    let width = unsafe { shadow.buffer.GetDesc() }.Width;
    if !buffer_view_ok(desc.Format, first, count, stride, raw, width) {
        if !at_write {
            REFUSED_VIEWS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        once!(
            format = desc.Format.0,
            first,
            count,
            stride,
            raw,
            width,
            "buffer view the host would refuse left null"
        );
        return None;
    }
    // The console has no component mapping; one the host does not know is the default's.
    if desc.Shader4ComponentMapping != D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING {
        desc.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    }
    let host = host()?;
    // SAFETY: a live buffer and a slot of our heap.
    unsafe {
        host.device
            .CreateShaderResourceView(&shadow.buffer, Some(&desc), at)
    };
    Some(Some(shadow.buffer.clone()))
}

/// A structured view as a raw view of the same bytes, `offset` bytes into
/// its host copy ([`raw_window`]); `None` for other views.
fn srv_raw_window(offset: u64, desc: &D3D12_SHADER_RESOURCE_VIEW_DESC) -> Option<(u64, u32)> {
    // SAFETY: a buffer view's union member.
    let structured = unsafe { desc.Anonymous.Buffer };
    (desc.Format == DXGI_FORMAT_UNKNOWN)
        .then(|| raw_window(offset, structured.FirstElement, structured.NumElements, structured.StructureByteStride))
        .flatten()
}

/// The host copy a buffer shader view of title memory at `address` (`len`
/// bytes) is made on, `shadow` being the copy [`crate::shadow::find`]
/// gives: a window of its own that lies on the view's elements
/// ([`crate::shadow::find_for_view`]) where `shadow` does not and the view
/// cannot be raw there. `made_only`: that window only if it is made
/// already (`crate::shadow::find_for_view_made`).
fn srv_copy(
    shadow: std::sync::Arc<crate::shadow::Shadow>,
    address: u64,
    len: u64,
    desc: &D3D12_SHADER_RESOURCE_VIEW_DESC,
    made_only: bool,
) -> Option<std::sync::Arc<crate::shadow::Shadow>> {
    let element = element_size(desc);
    let offset = shadow.offset(address);
    if element <= 1 || offset.is_multiple_of(element) || srv_raw_window(offset, desc).is_some() {
        return Some(shadow);
    }
    if made_only {
        crate::shadow::find_for_view_made(address, len, element)
    } else {
        crate::shadow::find_for_view(address, len, element)
    }
}

/// The words of a buffer shader view, for [`srv_copy`].
fn srv_words(view: &View) -> Option<&[u32; 10]> {
    match view {
        View::Shader(_, Some(words)) => Some(words),
        View::Placed(false, resource, desc) if resource[0] == 1 => desc[..10].try_into().ok(),
        _ => None,
    }
}

/// An unordered access view of title buffer memory at `address` (`len`
/// bytes) on its host copy, as [`buffer_srv`]; false if the copy cannot be
/// written by shaders (upload memory).
/// shortcut: what shaders write stays in the host copy; title memory (and
/// so the CPU, and copies run on the CPU) does not see it.
fn buffer_uav(
    address: u64,
    len: u64,
    desc: D3D12_UNORDERED_ACCESS_VIEW_DESC,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
) -> Option<Kept> {
    if uav_empty(address, &desc) {
        return None;
    }
    let shadow = crate::shadow::find(address, len)?;
    uav_on(&shadow, address, desc, at, false)
}

/// As [`srv_empty`], for an unordered access view.
fn uav_empty(address: u64, desc: &D3D12_UNORDERED_ACCESS_VIEW_DESC) -> bool {
    // SAFETY: a buffer view's union member.
    let empty = unsafe { desc.Anonymous.Buffer.NumElements } == 0;
    if empty {
        once!(address = format_args!("{address:#x}"), "unordered buffer view of zero elements");
    }
    empty
}

/// [`buffer_uav`] on host copy `shadow` of the memory at `address`
/// (`at_write`: as for [`srv_on`]).
fn uav_on(
    shadow: &crate::shadow::Shadow,
    address: u64,
    mut desc: D3D12_UNORDERED_ACCESS_VIEW_DESC,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
    at_write: bool,
) -> Option<Kept> {
    // SAFETY: a live buffer.
    let flags = unsafe { shadow.buffer.GetDesc() }.Flags;
    if flags.0 & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 == 0 {
        once!("unordered access to a buffer whose host copy shaders cannot write");
        return None;
    }
    // SAFETY: a buffer view's union member.
    let buffer = unsafe { &mut desc.Anonymous.Buffer };
    let element = if buffer.StructureByteStride > 0 {
        u64::from(buffer.StructureByteStride)
    } else if buffer.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0 {
        4
    } else {
        crate::resource::element(desc.Format.0 as u32).map_or(0, |(bytes, _)| bytes)
    };
    let offset = shadow.offset(address);
    // A structured view as a raw view of the same bytes (see `raw_window`).
    let window = (desc.Format == DXGI_FORMAT_UNKNOWN)
        .then(|| raw_window(offset, buffer.FirstElement, buffer.NumElements, buffer.StructureByteStride))
        .flatten();
    if let Some((first, count)) = window {
        buffer.FirstElement = first;
        buffer.NumElements = count;
        buffer.StructureByteStride = 0;
        buffer.Flags = D3D12_BUFFER_UAV_FLAG_RAW;
    } else {
        if element == 0 || offset % element != 0 {
            once!(offset, element, "unordered buffer view not on an element of its host copy");
            return None;
        }
        buffer.FirstElement += offset / element;
    }
    buffer.CounterOffsetInBytes = 0;
    let (first, count, stride) = (buffer.FirstElement, buffer.NumElements, buffer.StructureByteStride);
    let raw = buffer.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0;
    if window.is_some() {
        // (Left out at first: every structured unordered access view was then
        // refused by `buffer_view_ok` and left null, runs 15 and 16.)
        desc.Format = DXGI_FORMAT_R32_TYPELESS;
    }
    // SAFETY: a live buffer.
    let width = unsafe { shadow.buffer.GetDesc() }.Width;
    if !buffer_view_ok(desc.Format, first, count, stride, raw, width) {
        if !at_write {
            REFUSED_VIEWS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        once!(
            format = desc.Format.0,
            first,
            count,
            stride,
            raw,
            width,
            "unordered buffer view the host would refuse left null"
        );
        return None;
    }
    let host = host()?;
    // SAFETY: a live buffer and a slot of our heap.
    unsafe {
        host.device
            .CreateUnorderedAccessView(&shadow.buffer, None::<&ID3D12Resource>, Some(&desc), at)
    };
    Some(Some(shadow.buffer.clone()))
}

/// Whether the host can make a shader (or unordered access) view of
/// `texture` in `format` (none: the texture's own). The console allows any
/// view; the host refuses (and removes the device for) views without the
/// resource's permission, of typed depth, and in another format than a
/// typed resource's. A view of a typed texture in another format of its
/// family takes the texture's format.
/// shortcut: such a view (sRGB of UNORM, say) reads without its
/// conversion; cast with castable formats if colors come out wrong.
fn fits(texture: &ID3D12Resource, mut format: Option<&mut DXGI_FORMAT>, unordered: bool) -> bool {
    use crate::resource::{DEPTH_FORMATS, family};
    // SAFETY: a live resource.
    let d = unsafe { texture.GetDesc() };
    let allowed = if unordered {
        d.Flags.0 & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 != 0
    } else {
        d.Flags.0 & D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE.0 == 0
    };
    let own = d.Format.0 as u32;
    if !allowed || DEPTH_FORMATS.iter().any(|&(typed, _)| typed == own) {
        if unordered {
            crate::resource::DEPTH_UNORDERED[3].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        once!(
            unordered,
            format = own,
            flags = d.Flags.0,
            "view the host does not allow"
        );
        return false;
    }
    // Every family has more than one format, its typeless one first.
    let typeless = family(own) == own && family(own + 1) == own;
    if let Some(format) = format.as_deref_mut()
        && unordered
        && let Some(&(_, linear)) = crate::resource::SRGB
            .iter()
            .find(|&&(s, _)| s == format.0 as u32)
    {
        format.0 = linear as i32;
    }
    let view = format.as_ref().map_or(0, |f| f.0 as u32);
    if view == 0 {
        // A typeless texture viewed with no format: a null view, which
        // reads 0 everywhere (so did the depth test before memory writes,
        // until its view of the typeless scene depth was spelled out).
        if typeless {
            UNFORMATTED_TYPELESS_VIEWS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            once!(unordered, format = own, "a view with no format of a typeless texture: a null view");
        }
        return !typeless;
    }
    // A view of a target whose format the host refuses, in the title's
    // format: in the stand-in the host copy has.
    if view != own && crate::resource::target_format(view) == own {
        if let Some(format) = format {
            *format = d.Format;
        }
        return true;
    }
    if family(view) != family(own) {
        once!(view, own, "view format of another family");
        return false;
    }
    if let Some(format) = format
        && !typeless
    {
        *format = d.Format;
    }
    true
}

/// The title's unordered access view of a depth texture, as a view of the
/// texture's colour twin `twin` ([`crate::resource::Twin`]): the same mip
/// and slices, in the colour format of the twin's family for a depth or
/// typeless format (R16_UNORM for 16-bit depth, R32_FLOAT for 32-bit; the
/// bits are the same). Without a description: mip 0 of every slice.
/// The twin of a stencil plane (R8) stands for the views of that plane
/// only, which become R8_UINT views of its one plane; `None` for a view of
/// the depth plane, which the twin does not stand for. The depth plane has
/// a twin of its own, viewed as a depth texture's without stencil: a view
/// in the format of the depth plane of a depth-stencil format (21, 46)
/// takes the twin's colour format too.
fn twin_uav(
    twin: &ID3D12Resource,
    desc: Option<&D3D12_UNORDERED_ACCESS_VIEW_DESC>,
) -> Option<D3D12_UNORDERED_ACCESS_VIEW_DESC> {
    // SAFETY: a live resource.
    let d = unsafe { twin.GetDesc() };
    let mut desc = desc.cloned().unwrap_or_else(|| {
        let mut all = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
            ..Default::default()
        };
        if d.DepthOrArraySize > 1 {
            all.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2DARRAY;
            all.Anonymous.Texture2DArray = D3D12_TEX2D_ARRAY_UAV {
                ArraySize: u32::from(d.DepthOrArraySize),
                ..Default::default()
            };
        }
        all
    });
    // A stencil plane's twin (R8 typeless, 60): the title's view is of the
    // stencil plane if it names plane 1 or a stencil view format (22, 47).
    if d.Format.0 == 60 {
        let mut plane = 0;
        match desc.ViewDimension {
            D3D12_UAV_DIMENSION_TEXTURE2D => {
                // SAFETY: the member the dimension names.
                let mut view = unsafe { desc.Anonymous.Texture2D };
                plane = std::mem::take(&mut view.PlaneSlice);
                desc.Anonymous.Texture2D = view;
            }
            D3D12_UAV_DIMENSION_TEXTURE2DARRAY => {
                // SAFETY: the member the dimension names.
                let mut view = unsafe { desc.Anonymous.Texture2DArray };
                plane = std::mem::take(&mut view.PlaneSlice);
                desc.Anonymous.Texture2DArray = view;
            }
            _ => {}
        }
        if plane != 1 && !matches!(desc.Format.0, 22 | 47) {
            return None;
        }
        desc.Format.0 = 62;
        return Some(desc);
    }
    // None, typeless and depth formats (R16: 0, 53, 55; R32: 0, 39, 40),
    // and those of a depth-stencil format's depth plane (19 to 21, 44 to
    // 46), for the twin of such a plane.
    desc.Format.0 = match (desc.Format.0, d.Format.0) {
        (0 | 53 | 55 | 19..=21 | 44..=46, 53) => 56,
        (0 | 39 | 40 | 19..=21 | 44..=46, 39) => 41,
        (other, _) => other,
    };
    Some(desc)
}

/// A view's first mip and mip count (`u32::MAX`: all from the first) on a
/// host copy without the title's top `dropped` mips, which has `host_mips`:
/// a view of dropped mips only keeps the copy's top one.
fn mips_without_top(first: &mut u32, levels: &mut u32, dropped: u32, host_mips: u32) {
    let lost = dropped.saturating_sub(*first);
    *first = first.saturating_sub(dropped).min(host_mips.saturating_sub(1));
    if *levels != u32::MAX {
        *levels = levels.saturating_sub(lost).min(host_mips - *first).max(1);
    }
}

/// The first mip a shader view of a 2D texture (its arrays, cubes) shows;
/// 0 for other kinds.
fn srv_first(d: &D3D12_SHADER_RESOURCE_VIEW_DESC) -> u32 {
    // SAFETY: each arm reads the union member its dimension names.
    unsafe {
        match d.ViewDimension {
            D3D12_SRV_DIMENSION_TEXTURE2D => d.Anonymous.Texture2D.MostDetailedMip,
            D3D12_SRV_DIMENSION_TEXTURE2DARRAY => d.Anonymous.Texture2DArray.MostDetailedMip,
            D3D12_SRV_DIMENSION_TEXTURECUBE => d.Anonymous.TextureCube.MostDetailedMip,
            D3D12_SRV_DIMENSION_TEXTURECUBEARRAY => d.Anonymous.TextureCubeArray.MostDetailedMip,
            _ => 0,
        }
    }
}

/// [`mips_without_top`] for a shader view of a texture (2D and its arrays
/// and cubes: the textures that lose mips).
fn srv_without_top_mips(d: &mut D3D12_SHADER_RESOURCE_VIEW_DESC, dropped: u32, host_mips: u32) {
    let clamp = |c: &mut f32| *c = (*c - dropped as f32).max(0.0);
    // SAFETY: each arm reads the union member its dimension names.
    unsafe {
        match d.ViewDimension {
            D3D12_SRV_DIMENSION_TEXTURE2D => {
                let t = &mut d.Anonymous.Texture2D;
                mips_without_top(&mut t.MostDetailedMip, &mut t.MipLevels, dropped, host_mips);
                clamp(&mut t.ResourceMinLODClamp);
            }
            D3D12_SRV_DIMENSION_TEXTURE2DARRAY => {
                let t = &mut d.Anonymous.Texture2DArray;
                mips_without_top(&mut t.MostDetailedMip, &mut t.MipLevels, dropped, host_mips);
                clamp(&mut t.ResourceMinLODClamp);
            }
            D3D12_SRV_DIMENSION_TEXTURECUBE => {
                let t = &mut d.Anonymous.TextureCube;
                mips_without_top(&mut t.MostDetailedMip, &mut t.MipLevels, dropped, host_mips);
                clamp(&mut t.ResourceMinLODClamp);
            }
            D3D12_SRV_DIMENSION_TEXTURECUBEARRAY => {
                let t = &mut d.Anonymous.TextureCubeArray;
                mips_without_top(&mut t.MostDetailedMip, &mut t.MipLevels, dropped, host_mips);
                clamp(&mut t.ResourceMinLODClamp);
            }
            _ => {}
        }
    }
}

/// The format a shader view of a depth format reads it in (D32 as
/// R32_FLOAT, D24S8 as R24_UNORM_X8, D32S8 as R32_FLOAT_X8X24, D16 as
/// R16_UNORM); others as they are.
fn readable_depth(format: u32) -> u32 {
    match format {
        20 => 21,
        40 => 41,
        45 => 46,
        55 => 56,
        f => f,
    }
}

/// The title's words of a shader view of mip 0, slice 0 of the depth plane
/// of a depth texture whose host copy has format `host` (a depth format or
/// its typeless family, [`crate::resource::DEPTH_FORMATS`]), in the plane's
/// readable format (R32_FLOAT_X8X24, R32_FLOAT, R24_UNORM_X8, R16_UNORM);
/// none for other formats. Our own views of a title depth target (the depth
/// test before memory writes) are spelled out with these: a view without a
/// description takes the title's format, and a target the title made
/// typeless itself (the scene depth is R32G8X24_TYPELESS) has none to take,
/// so such a view came out null and read depth 0 at every pixel.
pub(crate) fn depth_read_words(host: u32) -> Option<[u32; 10]> {
    use crate::resource::DEPTH_FORMATS;
    let typed = DEPTH_FORMATS.iter().find(|&&(typed, typeless)| host == typed || host == typeless)?.0;
    // Format, a 2D view, the default component mapping, a pad, then the
    // first level, one level and plane 0 (as the title writes its own).
    Some([readable_depth(typed), 4, D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING, 0, 0, 1, 0, 0, 0, 0])
}

/// A shader view of all of texture `d` (every mip, slice and sample) in
/// `format`, of the texture's own dimension: what a view without a
/// description shows (PR #1406).
fn whole_srv(d: &D3D12_RESOURCE_DESC, format: DXGI_FORMAT) -> D3D12_SHADER_RESOURCE_VIEW_DESC {
    let array = u32::from(d.DepthOrArraySize);
    let (all, ms) = (u32::MAX, d.SampleDesc.Count > 1);
    let (dimension, anonymous) = match d.Dimension {
        D3D12_RESOURCE_DIMENSION_TEXTURE1D if array > 1 => (
            D3D12_SRV_DIMENSION_TEXTURE1DARRAY,
            D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture1DArray: D3D12_TEX1D_ARRAY_SRV { MipLevels: all, ArraySize: array, ..Default::default() },
            },
        ),
        D3D12_RESOURCE_DIMENSION_TEXTURE1D => (
            D3D12_SRV_DIMENSION_TEXTURE1D,
            D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture1D: D3D12_TEX1D_SRV { MipLevels: all, ..Default::default() },
            },
        ),
        D3D12_RESOURCE_DIMENSION_TEXTURE3D => (
            D3D12_SRV_DIMENSION_TEXTURE3D,
            D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture3D: D3D12_TEX3D_SRV { MipLevels: all, ..Default::default() },
            },
        ),
        _ if ms && array > 1 => (
            D3D12_SRV_DIMENSION_TEXTURE2DMSARRAY,
            D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture2DMSArray: D3D12_TEX2DMS_ARRAY_SRV { FirstArraySlice: 0, ArraySize: array },
            },
        ),
        _ if ms => (
            D3D12_SRV_DIMENSION_TEXTURE2DMS,
            D3D12_SHADER_RESOURCE_VIEW_DESC_0 { Texture2DMS: D3D12_TEX2DMS_SRV::default() },
        ),
        _ if array > 1 => (
            D3D12_SRV_DIMENSION_TEXTURE2DARRAY,
            D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture2DArray: D3D12_TEX2D_ARRAY_SRV { MipLevels: all, ArraySize: array, ..Default::default() },
            },
        ),
        _ => (
            D3D12_SRV_DIMENSION_TEXTURE2D,
            D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture2D: D3D12_TEX2D_SRV { MipLevels: all, ..Default::default() },
            },
        ),
    };
    D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: format,
        ViewDimension: dimension,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: anonymous,
    }
}

/// An unordered access view of mip 0 of texture `d` (every slice) in
/// `format`, of the texture's own dimension, as [`whole_srv`].
fn whole_uav(d: &D3D12_RESOURCE_DESC, format: DXGI_FORMAT) -> D3D12_UNORDERED_ACCESS_VIEW_DESC {
    let array = u32::from(d.DepthOrArraySize);
    let (dimension, anonymous) = match d.Dimension {
        D3D12_RESOURCE_DIMENSION_TEXTURE1D if array > 1 => (
            D3D12_UAV_DIMENSION_TEXTURE1DARRAY,
            D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                Texture1DArray: D3D12_TEX1D_ARRAY_UAV { ArraySize: array, ..Default::default() },
            },
        ),
        D3D12_RESOURCE_DIMENSION_TEXTURE1D => (
            D3D12_UAV_DIMENSION_TEXTURE1D,
            D3D12_UNORDERED_ACCESS_VIEW_DESC_0 { Texture1D: D3D12_TEX1D_UAV::default() },
        ),
        D3D12_RESOURCE_DIMENSION_TEXTURE3D => (
            D3D12_UAV_DIMENSION_TEXTURE3D,
            D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                Texture3D: D3D12_TEX3D_UAV { WSize: u32::MAX, ..Default::default() },
            },
        ),
        _ if array > 1 => (
            D3D12_UAV_DIMENSION_TEXTURE2DARRAY,
            D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                Texture2DArray: D3D12_TEX2D_ARRAY_UAV { ArraySize: array, ..Default::default() },
            },
        ),
        _ => (
            D3D12_UAV_DIMENSION_TEXTURE2D,
            D3D12_UNORDERED_ACCESS_VIEW_DESC_0 { Texture2D: D3D12_TEX2D_UAV::default() },
        ),
    };
    D3D12_UNORDERED_ACCESS_VIEW_DESC { Format: format, ViewDimension: dimension, Anonymous: anonymous }
}

/// The most a constant buffer view takes: 4096 rows of 16 bytes, all a
/// shader can index (D3D12's limit; Vulkan's maxUniformBufferRange on
/// NVIDIA).
const CONSTANT_VIEW_BYTES: u32 = 64 << 10;

/// The bytes of a host constant buffer view for a title's of `size`: whole
/// 256s, and with `clamp` at most [`CONSTANT_VIEW_BYTES`].
fn constant_bytes(size: u32, clamp: bool) -> u32 {
    if clamp {
        size.min(CONSTANT_VIEW_BYTES).next_multiple_of(256)
    } else {
        size.next_multiple_of(256)
    }
}

/// [`constant_bytes`] as the switch has it, logging the first view it cuts.
/// The title's heap holds larger sizes (up to about 4 MiB) in slots it does
/// not use; a larger view is invalid on the host. Cut by default;
/// `VICTORY_CONSTANT_CLAMP=0` passes the size as before.
fn constant_size(size: u32) -> u32 {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let clamp =
        *ON.get_or_init(|| std::env::var_os("VICTORY_CONSTANT_CLAMP").is_none_or(|v| v != "0"));
    if clamp && size > CONSTANT_VIEW_BYTES {
        once!(size, "constant buffer view cut to 64 KiB (VICTORY_CONSTANT_CLAMP=0: not cut)");
    }
    constant_bytes(size, clamp)
}

/// Makes the host descriptor for `view` at `at`: the host resource it
/// views, or `None` if it cannot.
fn make(view: &View, at: D3D12_CPU_DESCRIPTOR_HANDLE) -> Option<Kept> {
    let host = host()?;
    let device = &host.device;
    match view {
        // A null view: `null_for` writes one.
        View::Constant(0, _) => None,
        &View::Constant(address, size) => {
            let shadow = crate::shadow::find(address, u64::from(size))?;
            let gpu = shadow.gpu(address);
            if gpu % 256 != 0 {
                once!(
                    address = format_args!("{address:#x}"),
                    "constant buffer not 256-byte aligned on the host"
                );
                return None;
            }
            let desc = D3D12_CONSTANT_BUFFER_VIEW_DESC {
                BufferLocation: gpu,
                SizeInBytes: constant_size(size),
            };
            // SAFETY: a slot of our heap; the range lies in the host copy.
            unsafe { device.CreateConstantBufferView(Some(&desc), at) };
            Some(Some(shadow.buffer.clone()))
        }
        View::Shader(resource, desc) => {
            let resource = *resource as crate::object::This;
            if let Some(texture) = crate::resource::host_resource(resource) {
                // The title's views of textures with a stencil plane, as it
                // describes them (format, dimension, component mapping, a
                // pad, then first level, levels, plane): each distinct one
                // once. They say how its shaders read the stencil plane
                // (the lighting takes each pixel's material class and its
                // "inside a room" bit from it).
                #[cfg(feature = "diagnostics")]
                {
                    // SAFETY: a live resource.
                    let own = unsafe { texture.GetDesc() }.Format.0;
                    if matches!(own, 19..=22 | 44..=47) {
                        static SEEN: Mutex<Vec<(i32, Option<[u32; 10]>)>> = Mutex::new(Vec::new());
                        let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
                        if seen.len() < 64 && !seen.contains(&(own, *desc)) {
                            seen.push((own, *desc));
                            tracing::info!(
                                ?resource,
                                texture_format = own,
                                view = ?desc,
                                "shader view of a depth-stencil texture"
                            );
                        }
                    }
                }
                let mut desc = desc.as_ref().map(srv_desc);
                // A typeless host copy needs its view spelled out: all of
                // it, in the title's format (a depth one's readable twin).
                if desc.is_none()
                    && let Some(format) = crate::resource::view_format(resource)
                {
                    // SAFETY: a live texture.
                    let d = unsafe { texture.GetDesc() };
                    desc = Some(whole_srv(&d, DXGI_FORMAT(readable_depth(format) as i32)));
                }
                if !fits(texture, desc.as_mut().map(|d| &mut d.Format), false) {
                    return None;
                }
                // A host copy without the title's top mips
                // (`crate::resource::mip_drop`): the view's mips are the
                // host's.
                if let (Some(d), Some((_, title))) = (desc.as_mut(), crate::resource::texture_memory(resource)) {
                    // SAFETY: a live texture.
                    let host = unsafe { texture.GetDesc() };
                    let dropped = crate::resource::dropped_mips(&title, host.Width);
                    if dropped > 0 {
                        // `VICTORY_TEXTURE_LEVELS`: a view of a level a
                        // copy the rule cut lacks, shown clamped until it
                        // grows.
                        if crate::levels::on()
                            && srv_first(d) < dropped
                            && crate::resource::held_level(resource) == dropped
                        {
                            crate::levels::LACKING.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        }
                        srv_without_top_mips(d, dropped, u32::from(host.MipLevels));
                    }
                }
                // SAFETY: a live texture and a slot of our heap.
                unsafe {
                    device.CreateShaderResourceView(
                        texture,
                        desc.as_ref().map(std::ptr::from_ref),
                        at,
                    )
                };
                Some(Some(texture.clone()))
            } else if let (Some((data, len)), Some(desc)) =
                (crate::resource::buffer_bytes(resource), desc)
            {
                buffer_srv(data as u64, len, srv_desc(desc), at)
            } else {
                None
            }
        }
        View::Unordered(resource, _counter, desc) => {
            let resource = *resource as crate::object::This;
            let Some(texture) = crate::resource::host_resource(resource) else {
                return match (crate::resource::buffer_bytes(resource), desc) {
                    (Some((data, len)), Some(desc)) => {
                        buffer_uav(data as u64, len, uav_desc(desc), at)
                    }
                    _ => None,
                };
            };
            // The first such views of depth textures are logged as the
            // title describes them (format, dimension, then mip, slices and
            // plane): they say which planes shaders write, and as what.
            if crate::resource::depth_and_unordered(resource) {
                static LOGGED: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                if LOGGED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 512 {
                    tracing::info!(
                        ?resource,
                        view = ?desc,
                        "unordered access view of a depth texture"
                    );
                }
            }
            let mut desc = desc.as_ref().map(uav_desc);
            // A depth texture's unordered access is its colour twin's: the
            // host gives a depth texture none.
            let twin = crate::resource::twin_resource(resource)
                .and_then(|twin| Some((twin, twin_uav(twin, desc.as_ref())?)))
                // A view of the depth plane of a texture with a stencil
                // plane: of that plane's own twin.
                .or_else(|| {
                    let twin = crate::resource::twin_plane_resource(resource)?;
                    Some((twin, twin_uav(twin, desc.as_ref())?))
                });
            let texture = match twin {
                Some((twin, view)) => {
                    desc = Some(view);
                    twin
                }
                None => {
                    // A typeless host copy needs its view spelled out, as
                    // for shader views (`fits` makes an sRGB one linear).
                    if desc.is_none()
                        && let Some(format) = crate::resource::view_format(resource)
                    {
                        // SAFETY: a live texture.
                        let d = unsafe { texture.GetDesc() };
                        desc = Some(whole_uav(&d, DXGI_FORMAT(format as i32)));
                    }
                    texture
                }
            };
            if !fits(texture, desc.as_mut().map(|d| &mut d.Format), true) {
                return None;
            }
            // SAFETY: a live texture and a slot of our heap.
            unsafe {
                device.CreateUnorderedAccessView(
                    texture,
                    None::<&ID3D12Resource>,
                    desc.as_ref().map(std::ptr::from_ref),
                    at,
                )
            };
            Some(Some(texture.clone()))
        }
        View::Sampler(words) => {
            // SAFETY: 13 words in the host's layout.
            let desc = unsafe {
                std::ptr::from_ref(words)
                    .cast::<D3D12_SAMPLER_DESC>()
                    .read_unaligned()
            };
            // SAFETY: a slot of our sampler heap.
            unsafe { device.CreateSampler(&desc, at) };
            Some(None)
        }
        View::ConsoleSampler(words) => {
            let desc = crate::sampler::console(words);
            // SAFETY: a slot of our sampler heap.
            unsafe { device.CreateSampler(&desc, at) };
            Some(None)
        }
        View::Placed(unordered, resource, desc) => {
            if let Some(view) = placed_texture(view) {
                return make(&view, at);
            }
            const BUFFER: u32 = 1;
            if resource[0] != BUFFER {
                // No resource for its memory, or `VICTORY_PLACED_UAVS=0`.
                once!(dimension = resource[0], "placed unordered texture view not mirrored");
                return None;
            }
            // The resource description's width, after the alignment.
            let len = u64::from(resource[4]) | u64::from(resource[5]) << 32;
            let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
            let words: &[u32; 10] = desc[..10].try_into().unwrap_or(&[0; 10]);
            if *unordered {
                buffer_uav(address, len, uav_desc(words), at)
            } else {
                buffer_srv(address, len, srv_desc(words), at)
            }
        }
    }
}

/// Whether a host slot made from key `made` (0: not made) shows the
/// record `[tag, i, generation]` the title's descriptor holds
/// ([`HostHeap::made_view`]). Pure, for testing.
fn shows_record(made: u64, [tag, i, generation]: [u32; 3]) -> bool {
    tag == VIEW_TAG && made != 0 && made == u64::from(generation) << 32 | u64::from(i)
}

/// `VICTORY_SLOT_NOW` (`crate::slot_now`): [`make`] for a picked buffer
/// view at the title's write, on the host copy `make` would make it on,
/// but only if that copy (and for a shader view off its copy's elements,
/// its element window) holds a host buffer already: nothing is made but
/// the descriptor.
fn make_at_once(view: &View, at: D3D12_CPU_DESCRIPTOR_HANDLE) -> crate::slot_now::Made<Kept> {
    use crate::slot_now::Made;
    let unordered = |address: u64, len: u64, desc: D3D12_UNORDERED_ACCESS_VIEW_DESC| {
        if uav_empty(address, &desc) {
            return Made::Refused;
        }
        match crate::shadow::find_made(address, len) {
            None => Made::NoCopy,
            Some(shadow) => uav_on(&shadow, address, desc, at, true).map_or(Made::Refused, Made::Shown),
        }
    };
    let shader = |address: u64, len: u64, desc: D3D12_SHADER_RESOURCE_VIEW_DESC| {
        if srv_empty(address, &desc) {
            return Made::Refused;
        }
        let Some(base) = crate::shadow::find_made(address, len) else {
            return Made::NoCopy;
        };
        match srv_copy(base, address, len, &desc, true) {
            None => Made::NoCopy,
            Some(shadow) => srv_on(&shadow, address, desc, at, true).map_or(Made::Refused, Made::Shown),
        }
    };
    let buffer = |r: usize| {
        let r = r as crate::object::This;
        if crate::resource::host_resource(r).is_some() {
            return None;
        }
        crate::resource::buffer_bytes(r).map(|(data, len)| (data as u64, len))
    };
    match view {
        View::Shader(r, Some(desc)) => match buffer(*r) {
            Some((address, len)) => shader(address, len, srv_desc(desc)),
            None => Made::Refused,
        },
        View::Unordered(r, _, Some(desc)) => match buffer(*r) {
            Some((address, len)) => unordered(address, len, uav_desc(desc)),
            None => Made::Refused,
        },
        View::Placed(is_unordered, resource, desc) if resource[0] == 1 => {
            let len = u64::from(resource[4]) | u64::from(resource[5]) << 32;
            let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
            let words: &[u32; 10] = desc[..10].try_into().unwrap_or(&[0; 10]);
            if *is_unordered {
                unordered(address, len, uav_desc(words))
            } else {
                shader(address, len, srv_desc(words))
            }
        }
        // No description: `make` makes none either.
        _ => Made::Refused,
    }
}

/// Writes of a slot with another view of the placed texture it showed,
/// since the start: the slot kept showing the old view.
pub(crate) static KEPT_VIEWS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Slots made null since the start when the title wrote them with a view
/// that differed from the made one they had in words nothing reads only
/// ([`filler_only`]). A guard, 0 by construction: every path that records
/// a view with a description leaves those words out (`super::view_clean`,
/// `super::placed_clean`), so such a write gets the record the slot has
/// and is not made again. It counts if a path records them raw. (A slot
/// left for later, made 0, has no made view to compare with.)
pub(crate) static NULLED_FILLER_ONLY: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Whether `old` and `new` are views of one kind and of the same objects
/// that differ in words nothing reads only, or not at all.
fn filler_only(old: &Option<View>, new: &View) -> bool {
    let same = |unordered, a: &Option<[u32; 10]>, b: &Option<[u32; 10]>| match (a, b) {
        (Some(a), Some(b)) => super::view_clean(unordered, a) == super::view_clean(unordered, b),
        _ => a == b,
    };
    match (old, new) {
        (Some(View::Placed(unordered, resource, desc)), View::Placed(other_unordered, other, other_desc)) => {
            unordered == other_unordered
                && super::placed_clean(*unordered, resource, desc) == super::placed_clean(*unordered, other, other_desc)
        }
        (Some(View::Shader(r, a)), View::Shader(other, b)) => r == other && same(false, a, b),
        (Some(View::Unordered(r, counter, a)), View::Unordered(other, other_counter, b)) => {
            (r, counter) == (other, other_counter) && same(true, a, b)
        }
        _ => false,
    }
}

/// Whether a slot written with another view of the placed texture it
/// shows keeps showing the old one until the new is made;
/// `VICTORY_KEEP_VIEWS=0` makes it null at once, as before.
fn keep_views() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_KEEP_VIEWS").is_none_or(|v| v != "0"))
}

/// Writes of a slot with a view of another placed texture of the kind it
/// showed, since the start: the slot kept showing the old one
/// (`VICTORY_KEEP_VIEWS=2`).
pub(crate) static KEPT_VIEWS_OTHER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// `VICTORY_KEEP_VIEWS=2` (unset: 1): [`keep_views`], and a slot written
/// with a view of another placed 2D texture of the same format keeps
/// showing the old one until the new is made as well.
fn keep_views_other() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_KEEP_VIEWS").is_some_and(|v| v == "2"))
}

/// Whether both are shader views of textures the title placed in memory,
/// 2D and of one format (`VICTORY_KEEP_VIEWS=2`).
fn same_kind_placed(a: &View, b: &View) -> bool {
    match (a, b) {
        (View::Placed(false, resource, _), View::Placed(false, other, _)) => {
            resource[0] != 1 && crate::resource::placed_kind(resource).is_some_and(|k| Some(k) == crate::resource::placed_kind(other))
        }
        _ => false,
    }
}

/// `VICTORY_TEXTURE_SWAP`: the view description words of a texture view
/// (a placed texture's, a texture object's with a description).
fn texture_view_words(view: &View) -> Option<[u32; 10]> {
    match view {
        View::Placed(false, resource, desc) if resource[0] != 1 => desc[..10].try_into().ok(),
        View::Shader(_, Some(words)) => Some(*words),
        _ => None,
    }
}

/// `VICTORY_TEXTURE_SWAP`: whether a slot showing `old` may go on showing
/// it while the title wrote `new` ([`crate::swap::compatible`]).
fn swap_compatible(old: &View, new: &View) -> bool {
    let (Some(a), Some(b)) = (texture_view_words(old), texture_view_words(new)) else {
        return false;
    };
    let integer = |w: &[u32; 10]| view_integer(crate::resource::pc_format(w[0]));
    crate::swap::compatible(Some(a[1]), integer(&a), Some(b[1]), integer(&b))
}

/// [`integer_format`] for what a shader view reads: also the stencil views
/// (`X32_TYPELESS_G8X24_UINT` 22, `X24_TYPELESS_G8_UINT` 47), which read
/// unsigned integers. Pure, for testing.
fn view_integer(format: u32) -> Option<bool> {
    match format {
        22 | 47 => Some(false),
        _ => integer_format(format),
    }
}

/// `VICTORY_TEXTURE_SWAP`: a texture view's title texture (if made), the
/// address of its memory, and its resource description.
fn texture_image(view: &View) -> Option<(Option<crate::object::This>, u64, crate::resource::ResourceDesc)> {
    match view {
        View::Placed(false, resource, desc) if resource[0] != 1 => {
            let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
            Some((crate::resource::placed_known(address, resource), address, crate::resource::desc_of_words(resource)))
        }
        &View::Shader(t, _) => {
            let this = t as crate::object::This;
            let (at, desc) = crate::resource::texture_memory(this)?;
            Some((Some(this), at as u64, desc))
        }
        _ => None,
    }
}

/// `VICTORY_TEXTURE_SWAP`: whether the host copy of the texture `old`
/// views is a picture of what `new` views now (`crate::resource::pictures`).
fn swap_same_picture(old: &View, new: &View) -> bool {
    let (Some((Some(texture), old_at, old_desc)), Some((_, at, desc))) = (texture_image(old), texture_image(new)) else {
        return false;
    };
    crate::resource::pictures(texture, old_at, &old_desc, at, &desc)
}

/// `VICTORY_TEXTURE_SWAP`: takes title slot `index`'s swap out of `swaps`
/// (the caller stores the count), for the census too.
fn swap_remove(swaps: &mut std::collections::HashMap<u32, Swap>, index: u32) -> Option<Swap> {
    let swap = swaps.remove(&index)?;
    crate::popout::swap_closed(index);
    Some(swap)
}

/// `crate::show_after`: the texture `view` is a shader view of (a placed
/// texture's as the texture's) and its host copy; `make`: made now if it
/// has none, as [`make`] would. `None` for any other view, and for a
/// texture with no host copy.
///
/// Without `make` the asking changes nothing: the resource of a placed
/// texture is looked up, never made (`crate::resource::placed_known`, not
/// [`placed_texture`], which makes it on first use and asks for the
/// view's level again: `crate::resource::view_from_level`), and the copy
/// is read without counting as a use of the texture
/// (`crate::resource::host_copy_seen`). A placed texture no making has
/// made a resource for has no copy.
fn title_copy(view: &View, make: bool) -> Option<(usize, std::sync::Arc<crate::resource::HostTexture>)> {
    let texture = if make {
        let placed = placed_texture(view);
        let &View::Shader(texture, _) = placed.as_ref().unwrap_or(view) else {
            return None;
        };
        texture
    } else {
        title_texture_seen(view)?
    };
    let this = texture as crate::object::This;
    if crate::resource::buffer_bytes(this).is_some() {
        return None;
    }
    let copy = if make { crate::resource::host_copy(this) } else { crate::resource::host_copy_seen(this) }?;
    Some((texture, copy))
}

/// [`title_copy`]'s texture without `make`: the one a shader view names,
/// or the one already made for the memory of a placed texture's shader
/// view. Makes nothing and asks for nothing.
fn title_texture_seen(view: &View) -> Option<usize> {
    const BUFFER: u32 = 1;
    match view {
        View::Shader(texture, _) => Some(*texture),
        View::Placed(false, resource, desc) if resource[0] != BUFFER => {
            let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
            crate::resource::placed_known(address, resource).map(|t| t as usize)
        }
        _ => None,
    }
}

/// `crate::show_after`: what `copy`, title texture `texture`'s host copy,
/// holds now. The host's own contents: a copy the host renders to or
/// writes, one a copy on the card filled, and one filled on the card from
/// the texture whose memory it is placed in (`crate::texture::alias`).
fn fill_of(texture: usize, copy: &crate::resource::HostTexture) -> crate::show_after::Fill {
    let first = copy.first_upload.load(std::sync::atomic::Ordering::Relaxed);
    let finished = crate::host::finished();
    // Most copies: uploaded long ago.
    if first != 0 && first <= finished {
        return crate::show_after::Fill::Run;
    }
    let host_own = !crate::texture::title_written(&copy.texture)
        || crate::texture::host_wrote(texture)
        || crate::resource::aliased(texture as crate::object::This);
    crate::show_after::fill(host_own, first, finished)
}

/// `crate::show_after`: a title slot was made from `view`; counted by what
/// its texture's host copy holds. Only where makings are counted
/// (`crate::show_after::counting`: the rule on, or a diagnostics build),
/// and a count alone: nothing is made, asked for or marked used.
fn show_after_made(view: &View) {
    if !crate::show_after::counting() {
        return;
    }
    if let Some((texture, copy)) = title_copy(view, false) {
        let fill = fill_of(texture, &copy);
        // The host's own because a copy on the card filled it: so from the
        // submission that commits the fill, run or not, and neither held
        // nor counted below (`crate::show_after::CARD_FILLED`).
        if fill == crate::show_after::Fill::Own
            && crate::filled::on()
            && crate::texture::title_written(&copy.texture)
            && crate::filled::contains(texture)
        {
            crate::show_after::count(crate::show_after::CARD_FILLED, 1);
        }
        crate::show_after::made(fill, crate::show_after::in_place_now());
    }
}

/// Whether `view` is a placed texture view whose texture has a host copy
/// a title write may show at once (`crate::resource::copy_shows`).
fn placed_copy_shows(view: &View) -> bool {
    match view {
        View::Placed(false, resource, desc) if resource[0] != 1 => {
            let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
            let len = crate::resource::placed_bytes(resource).unwrap_or(0);
            crate::resource::placed_known(address, resource).is_some_and(|t| crate::resource::copy_shows(t, address, len))
        }
        _ => false,
    }
}

/// Whether both are shader views of one texture the title placed in
/// memory: the same address and the same resource description (recorded
/// without its padding words, `super::placed_clean`), whatever part of it
/// each shows.
fn same_placed_texture(a: &View, b: &View) -> bool {
    match (a, b) {
        (View::Placed(false, resource, desc), View::Placed(false, other, other_desc)) => {
            resource[0] != 1 && resource == other && desc[10..12] == other_desc[10..12]
        }
        _ => false,
    }
}

/// A shader or unordered access view of a texture the title placed in
/// memory itself, as a view of the resource made for that memory (on
/// first use): shader views and unordered ones of the same memory and
/// description share it, so what a dispatch writes, a later draw reads
/// (PR #1273). `VICTORY_PLACED_UAVS=0` leaves the unordered ones null, as
/// before: their writes are dropped.
pub(crate) fn placed_texture(view: &View) -> Option<View> {
    const BUFFER: u32 = 1;
    let View::Placed(unordered, resource, desc) = view else {
        return None;
    };
    if resource[0] == BUFFER || (*unordered && !placed_uavs()) {
        return None;
    }
    let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
    let texture = crate::resource::texture_at(address, resource)? as usize;
    // The level the view shows from: its copy is made from the lowest
    // asked (`VICTORY_TEXTURE_LEVELS`, `crate::levels`). Unordered access
    // asks for every level.
    let first = if *unordered { 0 } else { crate::levels::view_first(&desc[..10]) };
    crate::resource::view_from_level(texture as crate::object::This, first);
    let words = desc[..10].try_into().ok();
    Some(if *unordered {
        View::Unordered(texture, 0, words)
    } else {
        View::Shader(texture, words)
    })
}

/// Unordered access views of textures the title placed get the resource
/// made for their memory (on unless `VICTORY_PLACED_UAVS=0`).
fn placed_uavs() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_PLACED_UAVS").as_deref() != Ok("0"))
}

/// A null view of the kind `view` is, for a slot whose view the host
/// cannot make: unordered access (to a buffer or a 2D texture) or a shader
/// view. Writes to it are dropped, reads give zeros.
/// `VICTORY_GEO_CHECK` (`crate::geo_lag`): whether a view the title wrote
/// waits null for a pass or a draw (`later`) as a buffer a shader may pick
/// by index: a buffer view of a resource or of memory. Constant views
/// (tables) and placed textures are left out.
/// The same views `VICTORY_SLOT_NOW` makes at the write
/// (`crate::slot_now::picked_buffer`).
#[cfg(feature = "diagnostics")]
fn geo_waits(view: &View, later: bool) -> bool {
    later && crate::slot_now::picked_buffer(view)
}

fn null_for(view: &View, at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    let Some(host) = host() else { return };
    let is_buffer = |r: &usize| crate::resource::buffer_bytes(*r as crate::object::This).is_some();
    // Unordered views: whether a buffer, and the title's view dimension.
    let (buffer, dimension) = match view {
        View::Unordered(r, _, desc) => (
            is_buffer(r) || desc.is_some_and(|d| d[1] == 1),
            desc.map(|d| d[1]),
        ),
        View::Placed(true, resource, desc) => (resource[0] == 1, Some(desc[1])),
        // Shader views of buffers read nothing through a null buffer view:
        // a null 2D view where the shader expects a buffer is a mismatch
        // the hardware does not survive in general (GPU-based validation
        // reports it).
        View::Shader(r, desc) if is_buffer(r) || desc.is_some_and(|d| d[1] == 1) => {
            return null_buffer_view(at);
        }
        View::Placed(false, resource, _) if resource[0] == 1 => return null_buffer_view(at),
        // Textures: a null view of the title's dimension (1D, arrays, 3D,
        // cubes), not always 2D.
        View::Shader(_, Some(desc)) => return null_like(desc, at),
        View::Placed(false, _, desc) => {
            return null_like(desc[..10].try_into().unwrap_or(&[0; 10]), at);
        }
        View::Constant(..) => {
            let desc = D3D12_CONSTANT_BUFFER_VIEW_DESC::default();
            // SAFETY: a slot of our heap; a zero location makes a null view.
            return unsafe { host.device.CreateConstantBufferView(Some(&desc), at) };
        }
        _ => return null_view(at),
    };
    let desc = if buffer {
        D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: DXGI_FORMAT_R32_UINT,
            ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
            ..Default::default()
        }
    } else {
        null_uav_desc(dimension)
    };
    // SAFETY: a slot of our heap; a null resource is allowed with a desc.
    unsafe {
        host.device.CreateUnorderedAccessView(
            None::<&ID3D12Resource>,
            None::<&ID3D12Resource>,
            Some(&desc),
            at,
        )
    };
}

/// A null texture UAV of the title's view dimension (1D, 1D or 2D arrays,
/// 3D), 2D if it names none: a 2D null view where the shader writes a 3D
/// texture is a mismatch GPU-based validation reports (the world's wind
/// field, CS_CopyWindFieldBeforeUpdateWithSmooth, 2026-11-24).
fn null_uav_desc(dimension: Option<u32>) -> D3D12_UNORDERED_ACCESS_VIEW_DESC {
    let mut desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: DXGI_FORMAT_R32_UINT,
        ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
        ..Default::default()
    };
    match dimension.map(|d| D3D12_UAV_DIMENSION(d as i32)) {
        Some(D3D12_UAV_DIMENSION_TEXTURE1D) => {
            desc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE1D;
        }
        Some(D3D12_UAV_DIMENSION_TEXTURE1DARRAY) => {
            desc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE1DARRAY;
            desc.Anonymous.Texture1DArray = D3D12_TEX1D_ARRAY_UAV {
                ArraySize: 1,
                ..Default::default()
            };
        }
        Some(D3D12_UAV_DIMENSION_TEXTURE2DARRAY) => {
            desc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2DARRAY;
            desc.Anonymous.Texture2DArray = D3D12_TEX2D_ARRAY_UAV {
                ArraySize: 1,
                ..Default::default()
            };
        }
        Some(D3D12_UAV_DIMENSION_TEXTURE3D) => {
            desc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE3D;
            desc.Anonymous.Texture3D = D3D12_TEX3D_UAV {
                WSize: u32::MAX,
                ..Default::default()
            };
        }
        _ => {}
    }
    desc
}

/// A buffer view that reads zeros (raw, as translated shaders mostly read
/// buffers).
fn null_buffer_view(at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    let Some(host) = host() else { return };
    let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_R32_TYPELESS,
        ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Buffer: D3D12_BUFFER_SRV {
                NumElements: 1,
                Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                ..Default::default()
            },
        },
    };
    // SAFETY: a slot of our heap; a null resource is allowed with a desc.
    unsafe {
        host.device
            .CreateShaderResourceView(None::<&ID3D12Resource>, Some(&desc), at)
    };
}

/// A texture view that reads zeros with the dimension (and mip and array
/// counts) of the title's description `words`; 2D if it names none.
fn null_like(words: &[u32; 10], at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    const TEXTURES: std::ops::RangeInclusive<u32> = 2..=10;
    if !TEXTURES.contains(&words[1]) {
        return null_view(at);
    }
    let Some(host) = host() else { return };
    // One mip, one slice or cube, plane 0: fields a null view still checks.
    let mut w = [0u32; 10];
    w[1] = words[1];
    match words[1] {
        6 => {}
        7 => w[5] = 1,
        3 | 5 | 10 => (w[5], w[7]) = (1, 1),
        _ => w[5] = 1,
    }
    let mut desc = srv_desc(&w);
    desc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    desc.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    // SAFETY: a slot of our heap; a null resource is allowed with a desc.
    unsafe {
        host.device
            .CreateShaderResourceView(None::<&ID3D12Resource>, Some(&desc), at)
    };
}

/// A view that reads zeros, for slots whose view the host cannot make.
/// shortcut: slots with no view at all (kind unknown) get this null 2D
/// view; null buffer views there did not stop the world's low-address
/// page faults (2026-11-24, run w10), so they are not the cause.
fn null_view(at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    let Some(host) = host() else { return };
    let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_R8G8B8A8_UNORM,
        ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Texture2D: D3D12_TEX2D_SRV {
                MipLevels: 1,
                ..Default::default()
            },
        },
    };
    // SAFETY: a slot of our heap; a null resource is allowed with a desc.
    unsafe {
        host.device
            .CreateShaderResourceView(None::<&ID3D12Resource>, Some(&desc), at)
    };
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `VICTORY_SLOT_NOW`: a slot taken from the set made at the write is
    /// brought up to date only while it shows the record the descriptor
    /// holds now: not after the title wrote another record (or the same
    /// entry's next generation) there, nor once the slot was made null.
    #[test]
    fn a_taken_slot_shows_the_record_only_while_made_from_it() {
        let made = 7u64 << 32 | 41;
        assert!(shows_record(made, [VIEW_TAG, 41, 7]));
        assert!(!shows_record(made, [VIEW_TAG, 41, 8]));
        assert!(!shows_record(made, [VIEW_TAG, 42, 7]));
        assert!(!shows_record(made, [VIEW_TAG ^ 1, 41, 7]));
        assert!(!shows_record(0, [VIEW_TAG, 0, 0]));
    }

    /// `crate::show_after`'s count of a making looks, and makes nothing: a
    /// view of a texture placed in memory no making has made a resource
    /// for has no copy to count, and none is made for the asking (the
    /// making itself makes it, through `placed_texture`); views that are
    /// no shader view of a texture are not looked at. Fails with
    /// `placed_texture` asked for the count, which makes the resource on
    /// first use.
    #[test]
    fn counting_a_making_makes_no_texture() {
        let mut texture = [0u32; 14];
        texture[0] = 3;
        let mut desc = [0u32; 16];
        // An address nothing in a test places a texture at.
        let address = 0x5A5A_0000_F1F0_0000u64;
        (desc[10], desc[11]) = (address as u32, (address >> 32) as u32);
        let view = View::Placed(false, texture, desc);
        assert_eq!(title_texture_seen(&view), None);
        assert!(title_copy(&view, false).is_none());
        show_after_made(&view);
        assert!(crate::resource::placed_known(address, &texture).is_none());
        // Unordered access, buffers, constants, samplers: none.
        let mut buffer = texture;
        buffer[0] = 1;
        assert_eq!(title_texture_seen(&View::Placed(true, texture, desc)), None);
        assert_eq!(title_texture_seen(&View::Placed(false, buffer, desc)), None);
        assert_eq!(title_texture_seen(&View::Constant(0x1000, 256)), None);
        assert_eq!(title_texture_seen(&View::Sampler([0; 13])), None);
        assert_eq!(title_texture_seen(&View::Unordered(0x40, 0, None)), None);
        // A shader view names its texture.
        assert_eq!(title_texture_seen(&View::Shader(0x40, None)), Some(0x40));
    }

    /// `VICTORY_GEO_CHECK`: buffer views of memory waiting for a pass are
    /// noted; constant views, placed textures and samplers are not, nor a
    /// view made at once.
    #[cfg(feature = "diagnostics")]
    #[test]
    fn only_buffer_views_left_null_wait_as_picked_buffers() {
        let mut buffer = [0u32; 14];
        buffer[0] = 1;
        let mut texture = [0u32; 14];
        texture[0] = 3;
        assert!(geo_waits(&View::Placed(false, buffer, [0; 16]), true));
        assert!(geo_waits(&View::Placed(true, buffer, [0; 16]), true));
        assert!(!geo_waits(&View::Placed(false, buffer, [0; 16]), false));
        assert!(!geo_waits(&View::Placed(false, texture, [0; 16]), true));
        assert!(!geo_waits(&View::Constant(0x1000, 256), true));
        assert!(!geo_waits(&View::Sampler([0; 13]), true));
    }

    /// `VICTORY_TEXTURE_SWAP`: a stencil view reads unsigned integers; a
    /// slot showing one is no stand-in for a float depth view, nor the
    /// other way round.
    #[test]
    fn a_stencil_view_is_an_unsigned_integer_one_for_the_swap() {
        assert_eq!(view_integer(22), Some(false));
        assert_eq!(view_integer(47), Some(false));
        // The depth views beside them read floats.
        assert_eq!(view_integer(21), None);
        assert_eq!(view_integer(46), None);
        assert_eq!(view_integer(62), Some(false));
        assert_eq!(view_integer(64), Some(true));
        assert!(!crate::swap::compatible(Some(4), view_integer(46), Some(4), view_integer(47)));
    }

    /// A slot is made again on its range's copy only from the record it was
    /// made from, and once a record if that did not land.
    #[test]
    fn a_slot_follows_only_from_its_own_record() {
        let key = 2u64 << 32 | 7;
        assert!(may_remake(VIEW_TAG, key, Some(key), None));
        // Made from a newer record by another bind since.
        assert!(!may_remake(VIEW_TAG, key, Some(3u64 << 32 | 7), None));
        // Made null, or not a view of ours.
        assert!(!may_remake(VIEW_TAG, key, Some(0), None));
        assert!(!may_remake(VIEW_TAG ^ 1, key, Some(key), None));
        assert!(!may_remake(VIEW_TAG, 0, Some(0), None));
        // A past slot.
        assert!(!may_remake(VIEW_TAG, key, None, None));
        // Made again for this record before without landing; another record
        // may be.
        assert!(!may_remake(VIEW_TAG, key, Some(key), Some(key)));
        assert!(may_remake(VIEW_TAG, key, Some(key), Some(1u64 << 32 | 7)));
    }

    /// A placed buffer view's copy is found by its whole buffer, as its slot
    /// is made, unless it begins past the buffer's end or no host copy
    /// covers the buffer whole (then by its range: a slot made again would
    /// not move, `crate::bound_slots`).
    #[test]
    fn a_view_past_its_buffers_end_is_found_by_its_range() {
        // A 256-byte buffer at 0x10000; an SRV of 4-byte elements from
        // element `first`, 16 of them.
        let view = |first: u32| {
            let mut resource = [0u32; 14];
            resource[0] = 1;
            resource[4] = 256;
            let mut desc = [0u32; 16];
            desc[1] = 1;
            desc[4] = first;
            desc[6] = 16;
            desc[7] = 4;
            desc[10] = 0x10000;
            View::Placed(false, resource, desc)
        };
        assert_eq!(buffer_extent(&view(0)), Some((0x10000, 256)));
        assert_eq!(buffer_range(&view(8)), Some((0x10020, 64)));
        let covered = |_: u64, _: u64| true;
        if view_extent() {
            assert!(!by_range_with(&view(0), &covered));
            assert!(!by_range_with(&view(63), &covered));
            assert!(by_range_with(&view(64), &covered));
            // No host copy covers the buffer whole: found by its range.
            assert!(by_range_with(&view(0), &|_, _| false));
        }
        assert!(by_range_with(&View::Constant(0x10000, 16), &covered));
    }

    /// Typed buffer views of integer formats carry their kind for the table
    /// of strides (`VICTORY_D16_VIEW_KIND=1`, upstream 4243a96a); float,
    /// normalized, raw and structured ones none, nor do textures.
    #[test]
    fn integer_typed_buffer_views_are_marked_for_the_stride_table() {
        use victory_shader::emit::{VIEW_INTEGER, VIEW_SIGNED, VIEW_STRIDE_BITS};
        // Format, dimension (buffer), first element, count, stride, counter, flags.
        let uav = |format, stride, flags| View::Unordered(0, 0, Some([format, 1, 0, 0, 64, stride, 0, 0, flags, 0]));
        assert_eq!(view_kind(&uav(12, 0, 0)), VIEW_INTEGER, "R16G16B16A16_UINT");
        assert_eq!(view_kind(&uav(57, 0, 0)), VIEW_INTEGER, "R16_UINT");
        assert_eq!(view_kind(&uav(59, 0, 0)), VIEW_INTEGER | VIEW_SIGNED, "R16_SINT");
        assert_eq!(view_kind(&uav(64, 0, 0)), VIEW_INTEGER | VIEW_SIGNED, "R8_SINT");
        assert_eq!(view_kind(&uav(10, 0, 0)), 0, "R16G16B16A16_FLOAT");
        assert_eq!(view_kind(&uav(58, 0, 0)), 0, "R16_SNORM");
        assert_eq!(view_kind(&uav(39, 0, 1)), 0, "raw");
        assert_eq!(view_kind(&uav(0, 16, 0)), 0, "structured");
        // Format, dimension, mapping, first element, count, stride, flags.
        let srv = View::Shader(0, Some([62, 1, 5768, 0, 0, 0, 64, 0, 0, 0]));
        assert_eq!(view_kind(&srv), VIEW_INTEGER, "R8_UINT");
        // A 2D texture view of an integer format: no buffer view.
        let texture = View::Shader(0, Some([57, 4, 5768, 0, 1, 0, 0, 0, 0, 0]));
        assert_eq!(view_kind(&texture), 0, "R16_UINT texture");
        // The stride stays below the kind bits.
        let word = view_stride(&uav(12, 0, 0)).unwrap() | view_kind(&uav(12, 0, 0));
        assert_eq!(word, 8 | VIEW_INTEGER);
        assert_eq!(word & VIEW_STRIDE_BITS, 8);
    }

    /// `VICTORY_D16_VIEW_KIND=1`: a dynamic slot's word in the table of
    /// strides and view kinds lies where its shader index reads it, with
    /// the view layout (NVIDIA) past the title's dwords, without it at the
    /// slot's own index; title slots, and dynamic slots whose index would
    /// read the dword no slot writes, have none.
    #[test]
    fn dynamic_slots_have_their_own_view_kind_words() {
        use victory_shader::emit::{
            DYNAMIC_VIEWS, SLOT_STRIDES_COUNT, VIEW_KINDS_COUNT, ViewLayout, view_kind_word,
        };
        let l = ViewLayout::new(999_999).unwrap();
        let word = |index| dynamic_kind_word(l.first_dynamic, DYNAMIC_VIEWS, Some(l), index);
        for k in [0, 1, 77, DYNAMIC_VIEWS - 1] {
            let slot = l.first_dynamic + k;
            assert_eq!(word(slot), Some(SLOT_STRIDES_COUNT + k));
            // What a shader reads for the slot (a table's first entry).
            assert_eq!(view_kind_word(l.shader_index(slot)), SLOT_STRIDES_COUNT + k);
        }
        // Title slots, the null slots, past the heap: not dynamic.
        for slot in [0, 5, l.title_slots, l.null, l.null + 1] {
            assert_eq!(word(slot), None, "{slot}");
        }
        // No layout: dynamic slots right after the title's, at their own
        // index; none onto the last dword.
        let first = 1_245_184;
        let plain = |index| dynamic_kind_word(first, DYNAMIC_VIEWS, None, index);
        assert_eq!(plain(first), Some(first));
        assert_eq!(plain(first + DYNAMIC_VIEWS - 1), Some(first + DYNAMIC_VIEWS - 1));
        assert_eq!(plain(first - 1), None);
        assert_eq!(plain(first + DYNAMIC_VIEWS), None);
        let late = SLOT_STRIDES_COUNT - 2;
        let near = |index| dynamic_kind_word(late, 8, None, index);
        assert_eq!(near(late), Some(late));
        assert_eq!((near(late + 1), near(late + 2)), (None, None));
        assert_eq!(SLOT_STRIDES_COUNT + DYNAMIC_VIEWS, VIEW_KINDS_COUNT);
    }

    /// `VICTORY_D16_VIEW_KIND=1`: what `make_at` (a view: its stride and
    /// kind, as a title slot's), `constant_at`, `make_null`, the raw views
    /// and `release` (0) put in the table for dynamic slots, where the
    /// table's shaders read it; title slots' words stay
    /// `note_buffer`'s.
    #[test]
    fn dynamic_slot_writes_set_and_clear_their_view_kinds() {
        use victory_shader::emit::{
            DYNAMIC_VIEWS, SLOT_STRIDES_COUNT, VIEW_INTEGER, VIEW_KINDS_COUNT, VIEW_SIGNED, ViewLayout,
            view_kind_word,
        };
        // Format, dimension (buffer), first element, count, stride, counter, flags.
        let uav = |format, stride, flags| View::Unordered(0, 0, Some([format, 1, 0, 0, 64, stride, 0, 0, flags, 0]));
        let (uint, sint, half) = (uav(12, 0, 0), uav(59, 0, 0), uav(10, 0, 0));
        assert_eq!(dynamic_word(Some(&uint)), 8 | VIEW_INTEGER, "make_at, R16G16B16A16_UINT");
        assert_eq!(dynamic_word(Some(&sint)), 2 | VIEW_INTEGER | VIEW_SIGNED, "make_at, R16_SINT");
        assert_eq!(dynamic_word(Some(&half)), 8, "make_at, R16G16B16A16_FLOAT");
        assert_eq!(dynamic_word(None), 0, "constant_at, make_null, raw views, release");
        for layout in [ViewLayout::new(999_999), None] {
            let first_dynamic = layout.map_or(1_245_184, |l| l.first_dynamic);
            let heap = (first_dynamic, DYNAMIC_VIEWS, layout);
            let mut table = vec![0u32; VIEW_KINDS_COUNT as usize];
            let mut put = |first, n, view: Option<&View>| {
                // SAFETY: the whole table.
                unsafe { put_dynamic_words(table.as_mut_ptr(), VIEW_KINDS_COUNT, heap, first, n, dynamic_word(view)) };
            };
            // A table of three in dynamic slots: two integer views and a
            // constant buffer, then a slot made null.
            let t = first_dynamic + 40;
            put(t, 1, Some(&uint));
            put(t + 1, 1, Some(&sint));
            put(t + 2, 1, None);
            put(t + 3, 1, Some(&uint));
            put(t + 3, 1, None);
            // Title slots are not dynamic ones: left alone.
            put(3, 1, Some(&uint));
            let shader = |slot: u32| layout.map_or(slot, |l| l.shader_index(slot));
            let read = |table: &[u32], slot: u32| table[view_kind_word(shader(slot)) as usize];
            assert_eq!(read(&table, t), 8 | VIEW_INTEGER, "{layout:?}");
            assert_eq!(read(&table, t + 1), 2 | VIEW_INTEGER | VIEW_SIGNED, "{layout:?}");
            assert_eq!((read(&table, t + 2), read(&table, t + 3)), (0, 0), "{layout:?}");
            assert_eq!(table[3], 0, "{layout:?}");
            assert_eq!(table[SLOT_STRIDES_COUNT as usize - 1], 0, "{layout:?}");
            // Given back: the run's words cleared, a neighbour's kept.
            let mut put = |first, n, view: Option<&View>| {
                // SAFETY: the whole table.
                unsafe { put_dynamic_words(table.as_mut_ptr(), VIEW_KINDS_COUNT, heap, first, n, dynamic_word(view)) };
            };
            put(t + 4, 1, Some(&uint));
            put(t, 4, None);
            assert_eq!((read(&table, t), read(&table, t + 1)), (0, 0), "{layout:?}");
            assert_eq!(read(&table, t + 4), 8 | VIEW_INTEGER, "{layout:?}");
            // A shorter table (the switch unset sizes it so): no write past it.
            let mut short = vec![0u32; SLOT_STRIDES_COUNT as usize];
            // SAFETY: the whole table.
            unsafe { put_dynamic_words(short.as_mut_ptr(), SLOT_STRIDES_COUNT, heap, t, 1, 7) };
            assert_eq!(short.iter().filter(|&&w| w != 0).count(), usize::from(layout.is_none()));
        }
    }

    /// Constant buffer views are whole 256s, and cut to 64 KiB when asked.
    #[test]
    fn constant_buffer_views_take_at_most_64_kib() {
        assert_eq!(constant_bytes(480, true), 512);
        assert_eq!(constant_bytes(256, true), 256);
        assert_eq!(constant_bytes(64 << 10, true), 64 << 10);
        assert_eq!(constant_bytes((64 << 10) + 1, true), 64 << 10);
        assert_eq!(constant_bytes(969_472, true), 64 << 10);
        assert_eq!(constant_bytes(u32::MAX, true), 64 << 10);
        // Not cut: as before.
        assert_eq!(constant_bytes(480, false), 512);
        assert_eq!(constant_bytes(969_472, false), 969_472);
    }

    /// Views without a description of a typeless host copy show all of it,
    /// in its own dimension; depth formats are read in their readable ones.
    #[test]
    fn whole_views_take_the_textures_dimension() {
        let texture = |dimension, array: u16, samples| D3D12_RESOURCE_DESC {
            Dimension: dimension,
            Width: 64,
            Height: 64,
            DepthOrArraySize: array,
            MipLevels: 3,
            SampleDesc: DXGI_SAMPLE_DESC { Count: samples, Quality: 0 },
            ..Default::default()
        };
        let f = DXGI_FORMAT(28);
        let t2 = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
        let d = whole_srv(&texture(t2, 1, 1), f);
        assert_eq!((d.ViewDimension, d.Format), (D3D12_SRV_DIMENSION_TEXTURE2D, f));
        // SAFETY: the member the dimension names.
        assert_eq!(unsafe { d.Anonymous.Texture2D }.MipLevels, u32::MAX);
        let d = whole_srv(&texture(t2, 6, 1), f);
        assert_eq!(d.ViewDimension, D3D12_SRV_DIMENSION_TEXTURE2DARRAY);
        // SAFETY: as above.
        let a = unsafe { d.Anonymous.Texture2DArray };
        assert_eq!((a.MostDetailedMip, a.MipLevels, a.FirstArraySlice, a.ArraySize), (0, u32::MAX, 0, 6));
        assert_eq!(whole_srv(&texture(t2, 1, 4), f).ViewDimension, D3D12_SRV_DIMENSION_TEXTURE2DMS);
        assert_eq!(whole_srv(&texture(t2, 2, 4), f).ViewDimension, D3D12_SRV_DIMENSION_TEXTURE2DMSARRAY);
        let t3 = D3D12_RESOURCE_DIMENSION_TEXTURE3D;
        assert_eq!(whole_srv(&texture(t3, 8, 1), f).ViewDimension, D3D12_SRV_DIMENSION_TEXTURE3D);
        let d = whole_uav(&texture(t3, 8, 1), f);
        assert_eq!(d.ViewDimension, D3D12_UAV_DIMENSION_TEXTURE3D);
        // SAFETY: the member the dimension names.
        assert_eq!(unsafe { d.Anonymous.Texture3D }.WSize, u32::MAX);
        let d = whole_uav(&texture(t2, 4, 1), f);
        assert_eq!(d.ViewDimension, D3D12_UAV_DIMENSION_TEXTURE2DARRAY);
        // SAFETY: as above.
        assert_eq!(unsafe { d.Anonymous.Texture2DArray }.ArraySize, 4);
        assert_eq!(whole_uav(&texture(t2, 1, 1), f).ViewDimension, D3D12_UAV_DIMENSION_TEXTURE2D);
        assert_eq!((readable_depth(40), readable_depth(45), readable_depth(20), readable_depth(55)), (41, 46, 21, 56));
        assert_eq!(readable_depth(28), 28);
    }

    /// Our view of a depth target for the depth test before memory writes
    /// is spelled out for a typeless host copy too (the scene depth, which
    /// the title makes R32G8X24_TYPELESS itself): the words the title
    /// writes for its own view of the depth plane, read as mip 0 of a 2D
    /// view in the plane's readable format. Other formats get none.
    #[test]
    fn depth_targets_are_read_in_their_planes_readable_format() {
        assert_eq!(depth_read_words(19), Some([21, 4, 5768, 0, 0, 1, 0, 0, 0, 0]));
        for (host, read) in [(19, 21), (20, 21), (39, 41), (40, 41), (44, 46), (45, 46), (53, 56), (55, 56)] {
            let words = depth_read_words(host).expect("a depth format");
            let d = srv_desc(&words);
            assert_eq!((d.Format.0 as u32, d.ViewDimension), (read, D3D12_SRV_DIMENSION_TEXTURE2D), "{host}");
            // SAFETY: the member the dimension names.
            let t = unsafe { d.Anonymous.Texture2D };
            assert_eq!((t.MostDetailedMip, t.MipLevels, t.PlaneSlice), (0, 1, 0), "{host}");
        }
        for other in [0, 2, 21, 28, 41, 54, 56] {
            assert_eq!(depth_read_words(other), None, "{other}");
        }
    }

    /// A null texture UAV keeps the title's dimension (3D for the world's
    /// wind field), and is 2D when the title names none.
    #[test]
    fn null_uavs_keep_the_titles_dimension() {
        let d = null_uav_desc(Some(8));
        assert_eq!(d.ViewDimension, D3D12_UAV_DIMENSION_TEXTURE3D);
        // SAFETY: the member the dimension names.
        assert_eq!(unsafe { d.Anonymous.Texture3D.WSize }, u32::MAX);
        let d = null_uav_desc(Some(5));
        assert_eq!(d.ViewDimension, D3D12_UAV_DIMENSION_TEXTURE2DARRAY);
        // SAFETY: the member the dimension names.
        assert_eq!(unsafe { d.Anonymous.Texture2DArray.ArraySize }, 1);
        let dimension = |d| null_uav_desc(d).ViewDimension;
        assert_eq!(dimension(Some(2)), D3D12_UAV_DIMENSION_TEXTURE1D);
        assert_eq!(dimension(Some(4)), D3D12_UAV_DIMENSION_TEXTURE2D);
        assert_eq!(dimension(None), D3D12_UAV_DIMENSION_TEXTURE2D);
        // Multisampled UAVs need a cap; they stay 2D.
        assert_eq!(dimension(Some(6)), D3D12_UAV_DIMENSION_TEXTURE2D);
    }

    /// Shader and unordered views of one placed texture name one resource,
    /// made for its memory; placed buffers are not textures.
    #[test]
    fn placed_unordered_views_share_the_placed_texture() {
        let memory = vec![0u8; 1 << 16];
        let address = (memory.as_ptr() as u64).next_multiple_of(512);
        let texture = [3, 0, 0, 0, 4, 0, 4, 0x1_0001, 28, 1, 0, 0x4, 0, 0];
        let mut desc = [0u32; 16];
        (desc[0], desc[1], desc[10], desc[11]) = (28, 4, address as u32, (address >> 32) as u32);
        let Some(View::Shader(read, Some(words))) = placed_texture(&View::Placed(false, texture, desc)) else {
            panic!("no shader view of the placed texture");
        };
        assert_eq!(words, desc[..10]);
        let Some(View::Unordered(written, 0, Some(words))) = placed_texture(&View::Placed(true, texture, desc)) else {
            panic!("no unordered view of the placed texture");
        };
        assert_eq!((written, words), (read, desc[..10].try_into().unwrap()));
        let mut buffer = texture;
        buffer[0] = 1;
        assert!(placed_texture(&View::Placed(true, buffer, desc)).is_none());
    }

    /// Views of one placed texture are told from views of others by the
    /// address and the resource description, not by what they show.
    #[test]
    fn views_of_one_placed_texture_are_told_by_address_and_description() {
        let texture = [3, 0, 0, 0, 512, 0, 512, 0x8_0001, 98, 1, 0, 0x105, 0, 0];
        let view = |resource: [u32; 14], first_mip: u32, address: u32| {
            let mut desc = [0u32; 16];
            (desc[0], desc[1], desc[4], desc[5], desc[10], desc[11]) = (98, 4, first_mip, 8 - first_mip, address, 0xb);
            View::Placed(false, resource, desc)
        };
        let low = view(texture, 3, 0x1000_0000);
        // more mips of the same texture
        assert!(same_placed_texture(&low, &view(texture, 0, 0x1000_0000)));
        // another address, another description, a buffer, an unordered view
        assert!(!same_placed_texture(&low, &view(texture, 3, 0x2000_0000)));
        let mut wider = texture;
        wider[4] = 1024;
        assert!(!same_placed_texture(&low, &view(wider, 3, 0x1000_0000)));
        let mut buffer = texture;
        buffer[0] = 1;
        assert!(!same_placed_texture(&view(buffer, 3, 0x1000_0000), &view(buffer, 3, 0x1000_0000)));
        let View::Placed(_, resource, desc) = low.clone() else { unreachable!() };
        assert!(!same_placed_texture(&low, &View::Placed(true, resource, desc)));
        assert!(!same_placed_texture(&low, &View::Shader(0, None)));
    }

    /// A null 3D UAV made on the real device leaves it alive.
    #[test]
    fn null_3d_uav_is_accepted_by_the_device() {
        let Some(host) = host() else {
            return; // no host GPU
        };
        let Some(heap) = HostHeap::new(false, 4) else {
            return;
        };
        let view = View::Unordered(0, 0, Some([28, 8, 0, 0, 0, 0, 0, 0, 0, 0]));
        null_for(&view, heap.cpu(0));
        // SAFETY: a plain device query.
        assert!(unsafe { host.device.GetDeviceRemovedReason() }.is_ok());
    }

    /// Dynamic slots stay taken until given back, and runs do not wrap.
    #[test]
    fn a_structured_view_made_raw_passes_the_host_check() {
        // 100 elements of 20 bytes from element 8, in a copy that starts 32
        // bytes before the view's memory: bytes 192..2192.
        let (first, count) = raw_window(32, 8, 100, 20).unwrap();
        assert_eq!((first, count), (48, 500));
        assert!(buffer_view_ok(DXGI_FORMAT_R32_TYPELESS, first, count, 0, true, 4096));
        // the format a raw view must name; the structured one's is refused
        assert!(!buffer_view_ok(DXGI_FORMAT_UNKNOWN, first, count, 0, true, 4096));
        // past the buffer, not on 16 bytes, no elements
        assert!(!buffer_view_ok(DXGI_FORMAT_R32_TYPELESS, first, count, 0, true, 2000));
        assert!(raw_window(4, 0, 100, 20).is_none());
        assert!(!buffer_view_ok(DXGI_FORMAT_R32_TYPELESS, 0, 0, 0, true, 4096));
        // a structured view the host takes as it is
        assert!(buffer_view_ok(DXGI_FORMAT_UNKNOWN, 1, 10, 12, false, 4096));
    }

    /// The queue of textures picked by index serves a slot looked at
    /// before first, the others the newest write and the oldest in turns; a
    /// slot whose memory is not there is looked at again after
    /// 1, 2, 4 frames up to the limit; and what the pass reports about a
    /// slot written again meanwhile is dropped.
    #[test]
    fn the_texture_queue_serves_the_newest_writes_first() {
        let mut q = TextureQueue::default();
        // Slots 10..18 written in frames 1..9, slot 5 last.
        for i in 0..8u32 {
            q.written(10 + i, u64::from(i) + 1, 0, false);
        }
        q.written(5, 9, 0, false);
        let order: Vec<u32> = q.due(9, 100).into_iter().map(|d| d.0).collect();
        // newest, oldest, newest, oldest, and so on
        assert_eq!(order, [5, 10, 17, 11, 16, 12, 15, 13, 14]);
        assert_eq!(q.due(9, 2).len(), 2);
        assert_eq!(q.census(9)[..5], [9, 9, 0, 0, 8]);
        // Slot 17's memory is not mapped: again next frame, then in 2, 4, 4.
        let write = |q: &TextureQueue, index: u32| q.due(u64::MAX, 100).iter().find(|d| d.0 == index).unwrap().1;
        let w17 = write(&q, 17);
        let mut frame = 9;
        for wait in [1, 2, 4, 4] {
            q.later(17, w17, frame, 4);
            assert!(!q.due(frame + wait - 1, 100).iter().any(|d| d.0 == 17));
            frame += wait;
            // Due again, and ahead of every slot never looked at.
            assert_eq!(q.due(frame, 100)[0].0, 17);
        }
        assert_eq!(q.census(9)[2], 1);
        q.done(17, w17);
        assert!(!q.due(u64::MAX, 100).iter().any(|d| d.0 == 17));
        // Uploaded with part of its memory there: kept, with what was there.
        let w16 = write(&q, 16);
        q.partly(16, w16, 12, 4096);
        assert_eq!(q.mapped(16), 4096);
        assert_eq!(q.due(12, 100)[0].0, 16);
        // The title writes slot 16 again while the pass works on it: what
        // the pass then says about the old write changes nothing.
        q.written(16, 13, 0, false);
        q.done(16, w16);
        q.later(16, w16, 13, 4);
        assert_eq!(q.mapped(16), 0);
        assert_eq!(q.due(13, 100)[0].0, 16);
        // A draw that makes the host slot (`seen`) keeps what the queue knows,
        let w15 = write(&q, 15);
        q.partly(15, w15, 20, 8192);
        q.written(15, 14, 0, true);
        assert_eq!(q.mapped(15), 8192);
        // and queues a slot the queue did not hold.
        q.written(99, 14, 0, true);
        assert!(q.due(14, 100).iter().any(|d| d.0 == 99));
        // A write due later (a table's slot) is not handed out before.
        q.written(98, 14, 16, false);
        assert!(!q.due(15, 100).iter().any(|d| d.0 == 98));
        assert!(q.due(16, 100).iter().any(|d| d.0 == 98));
    }

    /// A new print for a slot waiting for a look (`crate::relook::FOUND`)
    /// changes nothing else of it: its class, due frame and looks stay; a
    /// slot written again meanwhile, or one not waiting for a look, is left
    /// as it is.
    #[test]
    fn a_reprinted_slot_keeps_its_look() {
        let mut q = TextureQueue::default();
        q.written(3, 1, 0, false);
        let w3 = q.due(1, 100)[0].1;
        q.recheck(3, w3, 40, (0x1000, 64), 1, 6, 2);
        q.reprint(3, w3, 3);
        assert_eq!(q.checked(3), Some((0x1000, 64, 3, 6, 2)));
        assert!(q.due(39, 100).is_empty());
        assert_eq!(q.due_classed(40, 100), [(3, w3, DUE_RECHECK)]);
        // Never 0 (no look).
        q.reprint(3, w3, 0);
        assert_eq!(q.checked(3).map(|c| c.2), Some(3));
        // Written again: the newer write stays as written.
        q.written(3, 41, 41, false);
        q.reprint(3, w3, 1);
        assert_eq!(q.checked(3), None);
        let w = q.due(41, 100)[0].1;
        q.reprint(3, w, 1);
        assert_eq!(q.checked(3), None);
    }

    /// A slot called done and put back by a look at it since
    /// (`crate::relook`) waits for a look of the schedule's kind, due now,
    /// with the print it was given and its upload's frame; one the queue
    /// holds is left as it is.
    #[test]
    fn a_done_slot_put_back_waits_for_a_look() {
        let mut q = TextureQueue::default();
        q.written(4, 1, 0, false);
        let w = q.due(1, 100)[0].1;
        q.done(4, w);
        assert!(q.due(2, 100).is_empty());
        assert!(q.again(4, 900, (0x2000, 1 << 20), 0x57, 10));
        assert_eq!(q.checked(4), Some((0x2000, 1 << 20, 0x57, 0, 10)));
        let due = q.due_classed(900, 100);
        assert_eq!(due.len(), 1);
        assert_eq!((due[0].0, due[0].2), (4, DUE_RECHECK));
        assert!(q.due(899, 100).is_empty());
        // Not a first upload since a write.
        assert_eq!(q.uploaded(4, due[0].1, 901), None);
        // Held already: left as it is; nor with no print.
        assert!(!q.again(4, 950, (0x3000, 1), 0x59, 11));
        assert_eq!(q.checked(4).map(|c| c.2), Some(0x57));
        assert!(!q.again(5, 950, (0x3000, 1), 0, 11));
    }

    /// The write a put-back is made as is the one the pass is handed with
    /// the slot (the pop-out census tells a put-back from a title write by
    /// it); none when the slot is not put in.
    #[test]
    fn a_put_back_names_the_write_the_pass_is_handed() {
        let mut q = TextureQueue::default();
        q.written(4, 1, 0, false);
        let w = q.due(1, 100)[0].1;
        q.done(4, w);
        let again = q.put_back(4, 900, (0x2000, 1 << 20), 0x57, 10);
        assert!(again.is_some_and(|a| a != w));
        assert_eq!(q.due(900, 100), vec![(4, again.unwrap())]);
        assert_eq!(q.put_back(4, 950, (0x3000, 1), 0x59, 11), None);
        assert_eq!(q.put_back(5, 950, (0x3000, 1), 0, 11), None);
    }

    /// Slots whose host copy was let go for room are served in a turn of
    /// their own, so a backlog of fresh slots does not keep them null; they
    /// are counted apart; a slot still waiting for its first upload stays
    /// as written; uploaded, a let-go slot is one as any other.
    #[test]
    fn slots_let_go_for_room_take_turns_with_the_others() {
        let mut q = TextureQueue::default();
        for i in 0..4u32 {
            q.written(10 + i, u64::from(i) + 1, 0, false);
        }
        // Slot 3 was uploaded and waits for a look again; its copy is let go.
        q.written(3, 1, 0, false);
        let w3 = q.due(1, 100).iter().find(|d| d.0 == 3).unwrap().1;
        q.recheck(3, w3, 2, (0x1000, 64), 7, 1, 1);
        q.let_go(3, 5);
        q.let_go(4, 5);
        // Slot 12 waits for its first upload since its write: as it was.
        q.let_go(12, 5);
        assert!(q.let_go_for_room(3) && q.let_go_for_room(4) && !q.let_go_for_room(12));
        assert_eq!(q.checked(3), None, "its upload is gone: no look again");
        // Due from the next frame, newest first, one in each turn of the
        // fresh slots (none looked at before is left).
        assert!(!q.due(5, 100).iter().any(|d| d.0 == 3 || d.0 == 4));
        let order: Vec<(u32, usize)> =
            q.due_in_order(6, 100, true, &|_| false, 0).into_iter().map(|d| (d.0, d.2)).collect();
        assert_eq!(
            order,
            [(4, DUE_LET_GO), (13, DUE_FRESH), (3, DUE_LET_GO), (10, DUE_FRESH), (12, DUE_FRESH), (11, DUE_FRESH)]
        );
        // A pass that takes four of them reaches both.
        assert_eq!(q.due_in_order(6, 4, true, &|_| false, 0).iter().filter(|d| d.2 == DUE_LET_GO).count(), 2);
        // Not fair: after those looked at before, before the fresh ones.
        let order: Vec<u32> = q.due_in_order(6, 100, false, &|_| false, 0).into_iter().map(|d| d.0).collect();
        assert_eq!(order, [4, 3, 13, 10, 12, 11]);
        // Counted apart, not as fresh.
        let c = q.census(6);
        assert_eq!((c[5 + DUE_FRESH], c[5 + DUE_LET_GO]), (4, 2));
        // Not a first upload since a write: no wait to count; and one as
        // any other from then on.
        let w4 = q.due(6, 100).iter().find(|d| d.0 == 4).unwrap().1;
        assert_eq!(q.uploaded(4, w4, 9), None);
        assert!(!q.let_go_for_room(4));
        q.recheck(4, w4, 10, (0x2000, 64), 9, 0, 9);
        assert_eq!(
            q.due_in_order(10, 100, true, &|_| false, 0).iter().find(|d| d.0 == 4).map(|d| d.2),
            Some(DUE_RECHECK)
        );
        // Written again by the title: served as any write.
        q.written(3, 7, 0, false);
        assert!(!q.let_go_for_room(3));
        assert_eq!(q.due(7, 100)[0].0, 3);
    }

    /// Slots looked at before and slots never looked at are served in
    /// turns, one looked at before first: a pass that can take only some of
    /// a backlog of slots looked at before still reaches the others. Not
    /// fair, those looked at before take the whole pass, as before.
    #[test]
    fn the_texture_queue_serves_looked_at_and_fresh_slots_in_turns() {
        let mut q = TextureQueue::default();
        // Slots 100..110 looked at before (their memory not there yet),
        // written 1..10; slots 1..4 never looked at, written 11..13.
        for i in 0..10u32 {
            q.written(100 + i, 1, 0, false);
        }
        for i in 0..10u32 {
            let w = q.due(u64::MAX, 100).iter().find(|d| d.0 == 100 + i).unwrap().1;
            q.later(100 + i, w, 1, 1);
        }
        for i in 1..4u32 {
            q.written(i, 2, 0, false);
        }
        let order = |max, fair| -> Vec<(u32, usize)> {
            q.due_in_order(10, max, fair, &|_| false, 0).into_iter().map(|(i, _, c)| (i, c)).collect()
        };
        // Newest first in each kind; the fresh ones newest, oldest, newest.
        assert_eq!(
            order(6, true),
            [(109, DUE_AWAY), (3, DUE_FRESH), (108, DUE_AWAY), (1, DUE_FRESH), (107, DUE_AWAY), (2, DUE_FRESH)]
        );
        // Once the fresh ones run out, the rest of those looked at before.
        let all = order(100, true);
        assert_eq!(all.len(), 13);
        assert_eq!(all[6..9], [(106, DUE_AWAY), (105, DUE_AWAY), (104, DUE_AWAY)]);
        // An odd cut ends on one looked at before.
        assert_eq!(order(3, true), [(109, DUE_AWAY), (3, DUE_FRESH), (108, DUE_AWAY)]);
        // Not fair: none of the fresh ones in a pass of 6.
        assert!(order(6, false).iter().all(|&(i, _)| i >= 100));
        assert_eq!(order(13, false)[10..], [(3, DUE_FRESH), (1, DUE_FRESH), (2, DUE_FRESH)]);
        // Fresh ones alone come in the same order either way.
        let mut fresh = TextureQueue::default();
        for i in 0..5u32 {
            fresh.written(i, 1, 0, false);
        }
        assert_eq!(fresh.due_in_order(1, 100, true, &|_| false, 0), fresh.due_in_order(1, 100, false, &|_| false, 0));
    }

    /// Due slots marked first (the hook for those the shaders were seen
    /// to sample) lead a pass, newest write first, each in its own class;
    /// at most `first_max` of them, the newest kept at the cut and the
    /// others served in their own turns; the slots not led come in the
    /// order of a queue without the led ones, fair or not; no slot comes
    /// twice; with `first_max` 0 the order is the one without marks.
    #[test]
    fn slots_marked_first_lead_the_pass_newest_first_up_to_the_cut() {
        // 20 slots written in slot order (the higher, the newer): 0..8
        // never looked at, 8..14 looked at before, 14..20 let go for room
        // (written again by that, after the others).
        let make = |without: &[u32]| {
            let mut q = TextureQueue::default();
            for i in 0..20u32 {
                q.written(i, 1, 0, false);
            }
            let write = |q: &TextureQueue, index: u32| q.due(u64::MAX, 100).iter().find(|d| d.0 == index).unwrap().1;
            for i in 8..14u32 {
                let w = write(&q, i);
                q.later(i, w, 1, 1);
            }
            for i in 14..20u32 {
                let w = write(&q, i);
                q.done(i, w);
                q.let_go(i, 1);
            }
            for &i in without {
                q.remove(i);
            }
            q
        };
        let marked = [3u32, 10, 16];
        let first = |i: u32| marked.contains(&i);
        let plain = |q: &TextureQueue, max, fair| q.due_in_order(5, max, fair, &|_| false, 0);
        let slots = |d: &[(u32, u64, usize)]| -> Vec<u32> { d.iter().map(|d| d.0).collect() };
        let q = make(&[]);
        for fair in [true, false] {
            let all = q.due_in_order(5, 100, fair, &first, 1024);
            let lead: Vec<(u32, usize)> = all[..3].iter().map(|d| (d.0, d.2)).collect();
            assert_eq!(lead, [(16, DUE_LET_GO), (10, DUE_AWAY), (3, DUE_FRESH)]);
            assert_eq!(all[3..], plain(&make(&marked), 100, fair)[..]);
            let mut each = slots(&all);
            each.sort_unstable();
            assert_eq!(each, (0..20).collect::<Vec<u32>>());
            // None led: as without marks.
            assert_eq!(q.due_in_order(5, 100, fair, &first, 0), plain(&q, 100, fair));
            // Cut at 2: the two newest lead, the third comes once, in the
            // turn of the slots never looked at.
            let cut = q.due_in_order(5, 100, fair, &first, 2);
            assert_eq!(slots(&cut[..2]), [16, 10]);
            assert_eq!(cut.iter().filter(|d| d.0 == 3).count(), 1);
            assert_eq!(cut[2..], plain(&make(&[16, 10]), 100, fair)[..]);
            // A pass shorter than the marks takes the newest of them.
            assert_eq!(slots(&q.due_in_order(5, 2, fair, &first, 1024)), [16, 10]);
            // A pass of 6 after the 3 led: 3 of the turns as without them.
            let six = q.due_in_order(5, 6, fair, &first, 1024);
            assert_eq!(six[3..], plain(&make(&marked), 3, fair)[..]);
        }
        // A marked slot not due yet is not led: at frame 1 only the
        // slots never looked at are due.
        let early = q.due_in_order(1, 100, true, &first, 1024);
        assert_eq!(early[0].0, 3);
        assert!(!early.iter().any(|d| d.0 == 10 || d.0 == 16));
        assert_eq!(early.len(), 8);
    }

    /// The `VICTORY_TEXTURE_FIRST` list: decimal or 0x hex slots, split at
    /// commas, what does not parse left out.
    #[test]
    fn the_texture_first_list_parses_decimal_and_hex_slots() {
        let slots = super::first_slots(" 3, 0x10,junk,,7 ,0XfF");
        assert_eq!(slots, [3, 16, 7, 255].into_iter().collect());
        assert!(super::first_slots("").is_empty());
    }

    /// The count of slots served ahead of their turn (`HEAP_PASS_FIRST`):
    /// those led, not a marked slot past the cut that its own turn puts
    /// right after them.
    #[test]
    fn slots_counted_ahead_are_those_led_not_those_past_the_cut() {
        // Five slots never looked at, all marked: two lead (4 and 3, the
        // newest), and the fresh turn gives 2 next, marked as well.
        let mut q = TextureQueue::default();
        for i in 0..5u32 {
            q.written(i, 1, 0, false);
        }
        let first = |_: u32| true;
        for fair in [true, false] {
            let due = q.due_in_order(1, 100, fair, &first, 2);
            assert_eq!(due.iter().map(|d| d.0).collect::<Vec<u32>>(), [4, 3, 2, 0, 1]);
            assert_eq!(super::led(&due, &first, 2), 2);
            // No cut reached: all marked ones, and none of the rest.
            let some = |i: u32| i == 1 || i == 3;
            let due = q.due_in_order(1, 100, fair, &some, 1024);
            assert_eq!(super::led(&due, &some, 1024), 2);
            // A pass cut shorter than the marks.
            let due = q.due_in_order(1, 1, fair, &first, 1024);
            assert_eq!(super::led(&due, &first, 1024), 1);
        }
        // Nothing marked: none.
        let due = q.due_in_order(1, 100, true, &|_| false, 0);
        assert_eq!(super::led(&due, &|_| false, 0), 0);
    }

    /// Texture feedback, sampled first (`VICTORY_SEEN_FIRST`): by the
    /// stamps of the read backs, the due slots seen read within the last 8
    /// frames lead the pass, newest write first in their own classes; a
    /// slot whose last read was 8 frames ago or more, or never seen read,
    /// waits its turn; a `VICTORY_TEXTURE_FIRST` slot leads with them but
    /// is not counted as seen read; the cut keeps the newest and serves
    /// the rest in their turns, once; with no stamp in the window the order
    /// is the one without marks.
    #[test]
    fn slots_seen_read_lately_lead_the_pass_by_their_stamps() {
        use crate::feedback::within;
        // 20 slots written in slot order: 0..8 never looked at, 8..14
        // looked at before, 14..20 let go for room (written again by that).
        let make = |without: &[u32]| {
            let mut q = TextureQueue::default();
            for i in 0..20u32 {
                q.written(i, 1, 0, false);
            }
            let write = |q: &TextureQueue, index: u32| q.due(u64::MAX, 100).iter().find(|d| d.0 == index).unwrap().1;
            for i in 8..14u32 {
                let w = write(&q, i);
                q.later(i, w, 1, 1);
            }
            for i in 14..20u32 {
                let w = write(&q, i);
                q.done(i, w);
                q.let_go(i, 1);
            }
            for &i in without {
                q.remove(i);
            }
            q
        };
        // Stamps as `crate::feedback::stamp` leaves them (the frame of the
        // copy plus one): slot 5 seen in the copy of frame 100 itself, 2 in
        // that of 99, 11 in that of 93 (7 frames before 100), 17 in that
        // of 92 (8 frames: out), 6 never.
        let mut stamps = [0u32; 20];
        (stamps[5], stamps[2], stamps[11], stamps[17]) = (101, 100, 94, 93);
        let frame = 100;
        let sampled = |i: u32| within(stamps[i as usize], frame, 8);
        let slots = |d: &[(u32, u64, usize)]| -> Vec<u32> { d.iter().map(|d| d.0).collect() };
        let q = make(&[]);
        for fair in [true, false] {
            let plain = |q: &TextureQueue, max| q.due_in_order(frame, max, fair, &|_| false, 0);
            let (due, ahead, seen) = first_in_order(&q, frame, 100, fair, 1024, &|i| (false, sampled(i)));
            let lead: Vec<(u32, usize)> = due[..3].iter().map(|d| (d.0, d.2)).collect();
            assert_eq!(lead, [(11, DUE_AWAY), (5, DUE_FRESH), (2, DUE_FRESH)]);
            assert_eq!((ahead, seen), (3, vec![true; 3]));
            assert_eq!(due[3..], plain(&make(&[11, 5, 2]), 100)[..]);
            let mut each = slots(&due);
            each.sort_unstable();
            assert_eq!(each, (0..20).collect::<Vec<u32>>());
            // Slot 17 in the list as well: it leads (the newest write, let
            // go for room), not counted as seen read.
            let (due, ahead, seen) = first_in_order(&q, frame, 100, fair, 1024, &|i| (i == 17, sampled(i)));
            assert_eq!(slots(&due[..4]), [17, 11, 5, 2]);
            assert_eq!((ahead, seen), (4, vec![false, true, true, true]));
            // Cut at 2: 17 and 11 lead; 5 and 2 come once each, in the turn
            // of the slots never looked at.
            let (due, ahead, seen) = first_in_order(&q, frame, 100, fair, 2, &|i| (i == 17, sampled(i)));
            assert_eq!(slots(&due[..2]), [17, 11]);
            assert_eq!((ahead, seen), (2, vec![false, true]));
            assert_eq!(due[2..], plain(&make(&[17, 11]), 100)[..]);
            assert_eq!(due.iter().filter(|d| d.0 == 5 || d.0 == 2).count(), 2);
            // A pass shorter than those seen: the newest of them.
            let (due, ahead, seen) = first_in_order(&q, frame, 2, fair, 1024, &|i| (false, sampled(i)));
            assert_eq!((slots(&due), ahead, seen), (vec![11, 5], 2, vec![true; 2]));
            // Ten frames on, no stamp is in the window: the plain order.
            let later = |i: u32| within(stamps[i as usize], frame + 10, 8);
            let (due, ahead, seen) = first_in_order(&q, frame + 10, 100, fair, 1024, &|i| (false, later(i)));
            assert_eq!((due, ahead, seen), (q.due_in_order(frame + 10, 100, fair, &|_| false, 0), 0, vec![]));
        }
    }

    /// Null slots seen read and not in the queue are put in it, due from
    /// the frame given, as written then (their first upload timed from
    /// it); a slot in the queue already keeps its looks and what was
    /// mapped at its last upload; a slot put in once is not counted again.
    /// Put in and stamped, it leads the next pass.
    #[test]
    fn slots_seen_read_and_not_queued_are_queued_once() {
        let mut q = TextureQueue::default();
        q.written(1, 10, 0, false);
        q.written(3, 10, 0, false);
        let write = |q: &TextureQueue, index: u32| q.due(u64::MAX, 100).iter().find(|d| d.0 == index).unwrap().1;
        let (w1, w3) = (write(&q, 1), write(&q, 3));
        q.later(1, w1, 20, 64);
        q.partly(3, w3, 30, 4096);
        assert_eq!(q.seen(&[1, 3, 7, 9], 50), 2);
        assert_eq!(q.seen(&[7, 9], 51), 0);
        // 1 and 3 as they were.
        assert_eq!(q.due_classed(100, 100).iter().find(|d| d.0 == 1).unwrap().2, DUE_AWAY);
        assert_eq!(q.mapped(3), 4096);
        assert_eq!((write(&q, 1), write(&q, 3)), (w1, w3));
        // 7 and 9 due from frame 50, never looked at.
        assert!(!q.due(49, 100).iter().any(|d| d.0 == 7 || d.0 == 9));
        let due = q.due_classed(50, 100);
        assert!(due.iter().filter(|d| d.0 == 7 || d.0 == 9).all(|d| d.2 == DUE_FRESH));
        assert_eq!(q.uploaded(9, write(&q, 9), 52), Some(2));
        // Stamped in the copy of frame 50, slot 7 leads at frame 51.
        let (due, ahead, seen) =
            first_in_order(&q, 51, 100, true, 1024, &|i| (false, i == 7 && crate::feedback::within(51, 51, 8)));
        assert_eq!((due[0].0, ahead, seen), (7, 1, vec![true]));
    }

    /// `VICTORY_ROOM_UNREAD`: a slot whose copy went as unread waits as let
    /// go for room, due only from the frame given, and stays in the queue;
    /// seen read before then, it is due at once (counted), once; a slot let
    /// go as before (due the next frame) is not touched by a sighting, and
    /// one waiting for its first upload since its write stays as written.
    #[test]
    fn slots_let_go_as_unread_wait_until_due_or_seen_read() {
        let mut q = TextureQueue::default();
        q.written(1, 10, 0, false);
        q.written(2, 10, 0, false);
        q.written(3, 10, 0, false);
        let write = |q: &TextureQueue, index: u32| q.due(u64::MAX, 100).iter().find(|d| d.0 == index).unwrap().1;
        for i in [1, 2] {
            let w = write(&q, i);
            q.recheck(i, w, 20, (0x1000, 64), 7, 1, 12);
        }
        q.let_go_until(1, 30, 151);
        q.let_go(2, 30);
        q.let_go_until(3, 30, 151);
        assert!(q.let_go_for_room(1) && q.let_go_for_room(2) && !q.let_go_for_room(3));
        // Not due before 151, but in the queue all the same.
        assert!(!q.due(150, 100).iter().any(|d| d.0 == 1));
        assert!(q.due(151, 100).iter().any(|d| d.0 == 1 && d.1 == write(&q, 1)));
        assert!(q.seen_queues(1, 40) && !q.seen_queues(2, 30) && !q.seen_queues(3, 40) && q.seen_queues(9, 40));
        // Seen read at 40: 1 due at once; 2 and 3 as they were; 9 put in.
        let (w2, w3) = (write(&q, 2), write(&q, 3));
        assert_eq!(q.seen(&[1, 2, 3, 9], 40), 2);
        assert!(q.due(40, 100).iter().any(|d| d.0 == 1));
        assert!(!q.seen_queues(1, 40));
        assert_eq!(q.seen(&[1], 41), 0);
        assert_eq!((write(&q, 2), write(&q, 3)), (w2, w3));
        assert_eq!(q.due_classed(40, 100).iter().find(|d| d.0 == 1).unwrap().2, DUE_LET_GO);
    }

    /// The heap's part: of the slots seen read, only those below its count,
    /// null, not queued, not read through a table lately and wanted (a view
    /// the pass would upload) are put in the queue, at most `max`.
    #[test]
    fn the_heap_queues_null_slots_seen_read_that_it_does_not_hold() {
        let Some(heap) = HostHeap::new(false, 8) else {
            return; // no host GPU
        };
        let frame = 100;
        let slots = |at: u64| -> Vec<u32> {
            let mut v: Vec<u32> = heap.texture_slots_due(at, 8).0.into_iter().map(|d| d.0).collect();
            v.sort_unstable();
            v
        };
        heap.queue_texture(4, true, false, frame);
        let w4 = heap.texture_slots_due(frame, 8).0[0].1;
        heap.texture_slot_later(4, w4, frame, 64);
        heap.tabled_in(5, true, frame);
        let wanted = |i: u32| i != 3;
        // 9 is past the count, 3 not wanted, 4 queued, 5 a table's lately.
        assert_eq!(heap.texture_slots_seen(&[1, 2, 3, 4, 5, 6, 9], frame, 2, &wanted), 2);
        assert_eq!(slots(frame), [1, 2]);
        assert_eq!(heap.texture_slots_seen(&[1, 2, 3, 4, 5, 6, 9], frame, 8, &wanted), 1);
        assert_eq!(slots(frame), [1, 2, 6]);
        // 4 kept its look: due again later, not now.
        assert_eq!(slots(u64::MAX), [1, 2, 4, 6]);
        assert_eq!(heap.texture_slots_seen(&[], frame, 8, &wanted), 0);
    }

    /// The queue says each due slot's class, counts the due ones by class,
    /// and tells the frames from a slot's first being due to its first
    /// upload once; a change of its memory before that upload keeps the
    /// wait going, one after it starts a new one.
    #[test]
    fn the_texture_queue_times_first_uploads() {
        use super::{DUE_AWAY, DUE_FRESH, DUE_PARTLY, DUE_RECHECK, wait_class};
        let mut q = TextureQueue::default();
        for i in 0..4u32 {
            q.written(i, 1, 2, false);
        }
        let classes = |q: &TextureQueue, frame| -> Vec<(u32, usize)> {
            let mut v: Vec<(u32, usize)> = q.due_classed(frame, 100).into_iter().map(|(i, _, c)| (i, c)).collect();
            v.sort_unstable();
            v
        };
        assert_eq!(classes(&q, 2), [(0, DUE_FRESH), (1, DUE_FRESH), (2, DUE_FRESH), (3, DUE_FRESH)]);
        let write = |q: &TextureQueue, index: u32| q.due(u64::MAX, 100).iter().find(|d| d.0 == index).unwrap().1;
        let [w0, w1, w2, w3] = [0, 1, 2, 3].map(|i| write(&q, i));
        q.later(1, w1, 2, 4);
        q.partly(2, w2, 3, 4096);
        q.recheck(3, w3, 3, (0x1000, 0x1000), 7, 0, 3);
        assert_eq!(classes(&q, 10), [(0, DUE_FRESH), (1, DUE_AWAY), (2, DUE_PARTLY), (3, DUE_RECHECK)]);
        let c = q.census(10);
        assert_eq!(c[5..9], [1, 1, 1, 1]);
        // Slot 0 first due in frame 2, never uploaded: 8 frames at 10.
        assert_eq!(c[10], 8);
        // The first upload of slot 0 in frame 12 waited 10 frames; a
        // second (the same write) is not counted again.
        assert_eq!(q.uploaded(0, w0, 12), Some(10));
        assert_eq!(q.uploaded(0, w0, 13), None);
        // Slot 1's memory arrives (frame 20) before its upload: its wait
        // still runs from frame 2.
        q.changed(1, 20, 21);
        let w1 = write(&q, 1);
        assert_eq!(q.uploaded(1, w1, 25), Some(23));
        // Slot 2 was uploaded in part (counted), then its memory changes:
        // a new wait, from the change's due frame.
        assert_eq!(q.uploaded(2, w2, 3), Some(1));
        q.changed(2, 30, 31);
        let w2 = write(&q, 2);
        assert_eq!(q.uploaded(2, w2, 31), Some(0));
        // An old write's upload says nothing.
        assert_eq!(q.uploaded(3, w3 + 1000, 40), None);
        assert_eq!([0, 1, 9, 10, 99, 100, 5000].map(wait_class), [0, 1, 1, 2, 2, 3, 3]);
    }

    /// A title's write is due at once (due 0, as `queue_texture` puts it):
    /// its wait runs from the frame of the write, not from the run's first
    /// frame. Unfixed, the first upload of a slot written in frame 500 and
    /// uploaded in 510 counted 510 frames, and the oldest due fresh one
    /// "waited" as many frames as the run had. A table's slot due some
    /// frames after its write waits from then.
    #[test]
    fn a_writes_wait_runs_from_its_frame() {
        let mut q = TextureQueue::default();
        q.written(5, 500, 0, false);
        q.written(6, 500, 508, false);
        assert_eq!(q.census(510)[10], 10);
        assert_eq!(q.due_among(&[5, 6], 509, 9), (2, 1));
        let write = |q: &TextureQueue, index: u32| q.due(u64::MAX, 100).iter().find(|d| d.0 == index).unwrap().1;
        let (w5, w6) = (write(&q, 5), write(&q, 6));
        assert_eq!(q.uploaded(5, w5, 510), Some(10));
        assert_eq!(q.uploaded(6, w6, 510), Some(2));
        // A change of its memory before the upload keeps the wait from the
        // write.
        q.written(7, 600, 0, false);
        q.changed(7, 605, 606);
        assert_eq!(q.uploaded(7, write(&q, 7), 610), Some(10));
    }

    /// The due slots by age since first due, apart for those read lately;
    /// slots not due are not counted, and one uploaded since its write
    /// counts from when it was due again.
    #[test]
    fn due_slots_are_banded_by_age_and_read() {
        use super::age_band;
        let mut q = TextureQueue::default();
        q.written(1, 995, 0, false);
        q.written(2, 950, 0, false);
        q.written(3, 500, 0, false);
        q.written(4, 0, 0, false);
        q.written(5, 1000, 0, false);
        q.written(9, 990, 2000, false);
        let w3 = q.due(u64::MAX, 100).iter().find(|d| d.0 == 3).unwrap().1;
        // Slot 3 uploaded in part at 990, due again at 995: 5 frames.
        assert_eq!(q.uploaded(3, w3, 990), Some(490));
        q.partly(3, w3, 995, 4096);
        let read = |i: u32| i == 1 || i == 4;
        // Read: 1 (5 frames), 4 (1000). Not: 2 (50), 3 (5), 5 (0); 9 not due.
        assert_eq!(q.due_ages(1000, &read), [1, 0, 0, 1, 2, 1, 0, 0]);
        assert_eq!([0, 9, 10, 99, 100, 999, 1000].map(age_band), [0, 0, 1, 1, 2, 2, 3]);
    }

    /// Texture feedback's census counts, of the slots it is given, those
    /// due and those first due 10 frames or more ago; slots not in the
    /// queue, or not due yet, are not counted.
    #[test]
    fn the_feedback_census_counts_due_and_long_waiting_slots() {
        let mut q = TextureQueue::default();
        q.written(1, 0, 2, false);
        q.written(2, 0, 15, false);
        q.written(3, 0, 20, false);
        q.written(4, 0, 2, false);
        // Slot 4 uploaded (in part, so still queued): its first wait ended.
        let w4 = q.due(u64::MAX, 100).iter().find(|d| d.0 == 4).unwrap().1;
        assert_eq!(q.uploaded(4, w4, 5), Some(3));
        // At frame 18: 1 (due from 2), 2 (from 15) and 4 are due, 3 not yet;
        // only 1 has waited 10 frames since first due. Slot 9 is not queued.
        assert_eq!(q.due_among(&[1, 2, 3, 4, 9], 18, 10), (3, 1));
        assert_eq!(q.due_among(&[2, 3], 25, 10), (2, 1));
        assert_eq!(q.due_among(&[], 25, 10), (0, 0));
    }

    /// Textures of which only the smallest levels are held, packed into
    /// one another's address range (the three of run 188: 0x2c000 bytes
    /// each at full size, their starts 0x2000 and 0x4000 apart): writing
    /// any of them, in any order and again, leaves the others.
    #[test]
    fn packed_neighbours_stay() {
        let mut spans = Spans::default();
        assert_eq!(spans.rule, Rule::Start);
        let at = 0xb_86bf_8000u64;
        let (a, b, c) = (at, at + 0x2000, at + 0x6000);
        assert!(spans.note(105_998, a, a + 0x2c000, true).is_empty());
        assert!(spans.note(106_004, b, b + 0x2c000, true).is_empty());
        assert!(spans.note(108_521, c, c + 0x2c000, true).is_empty());
        // The first written again (as a title does when levels arrive),
        // from another slot too: its span reaches over the other two.
        assert!(spans.note(7, a, a + 0x2c000, true).is_empty());
        assert!(spans.note(106_004, b, b + 0x2c000, true).is_empty());
        let mut all = spans.slots_in(0, u64::MAX);
        all.sort_unstable();
        assert_eq!(all, [7, 105_998, 106_004, 108_521]);
        // A draw makes a slot of the second texture: it is one of them.
        assert!(spans.note(9, b, b + 0x2c000, false).is_empty());
        assert_eq!(spans.by_slot.get(&9), Some(&b));
    }

    /// A texture written where another starts replaces it: at the same
    /// address with another length, or inside the block of its smallest
    /// levels. The packed neighbours of the one replaced stay.
    #[test]
    fn a_texture_written_at_the_start_of_another_replaces_it() {
        let mut spans = Spans::default();
        let at = 0x7_0000_0000u64;
        assert!(spans.note(1, at, at + 0x2c000, true).is_empty());
        assert!(spans.note(2, at + 0x2000, at + 0x2e000, true).is_empty());
        // Another length from the same start: slot 1 is stale, slot 2 not.
        assert_eq!(spans.note(3, at, at + 0xb000, true), [1]);
        // A start inside the first 4 KiB of slot 3's texture: stale too.
        assert_eq!(spans.note(4, at + 0x800, at + 0x1800, true), [3]);
        // And the other way: a texture that starts just before one.
        assert_eq!(spans.note(5, at + 0x1800, at + 0x4800, true), [2]);
        let mut left = spans.slots_in(0, u64::MAX);
        left.sort_unstable();
        assert_eq!(left, [4, 5]);
        // Exactly 4 KiB apart: both there.
        assert!(spans.note(6, at + 0x2800, at + 0x3800, true).is_empty());
        // A draw's view that clashes is left out, and nothing is stale.
        assert!(spans.note(8, at + 0x900, at + 0x2900, false).is_empty());
        assert_eq!(spans.by_slot.get(&8), None);
        assert_eq!(spans.by_slot.len(), 3);
    }

    /// A slot written with another texture leaves its old span; the same
    /// view written again changes nothing.
    #[test]
    fn a_slot_rewritten_moves_to_its_new_span() {
        let mut spans = Spans::default();
        assert!(spans.note(1, 0x10000, 0x3c000, true).is_empty());
        assert!(spans.note(2, 0x12000, 0x3e000, true).is_empty());
        assert!(spans.note(1, 0x10000, 0x3c000, true).is_empty());
        assert_eq!(spans.slots_in(0x10000, 0x10001), [1]);
        // Slot 1 now views a texture far away.
        assert!(spans.note(1, 0x90000, 0x91000, true).is_empty());
        assert_eq!(spans.slots_in(0x10000, 0x10001), [] as [u32; 0]);
        assert_eq!(spans.slots_in(0x12000, 0x12001), [2]);
        assert_eq!(spans.slots_in(0x90000, 0x90001), [1]);
        spans.forget(1);
        spans.forget(2);
        assert!(spans.by_start.is_empty() && spans.by_slot.is_empty());
    }

    /// Memory the runtime maps, unmaps or writes names the textures that
    /// are there: among packed neighbours the one whose held levels the
    /// range lies in (it ends where the next one starts), and the ones
    /// that start inside the range.
    #[test]
    fn memory_changed_under_packed_neighbours_names_the_ones_there() {
        let mut spans = Spans::default();
        let at = 0x7_0000_0000u64;
        assert!(spans.note(1, at, at + 0x2c000, true).is_empty());
        assert!(spans.note(2, at + 0x2000, at + 0x2e000, true).is_empty());
        assert!(spans.note(3, at + 0x6000, at + 0x32000, true).is_empty());
        // Inside the first one's held levels.
        assert_eq!(spans.slots_in(at + 0x1000, at + 0x2000), [1]);
        // Inside the second's: not the first, which ends where it starts.
        assert_eq!(spans.slots_in(at + 0x3000, at + 0x4000), [2]);
        // Past the last start: the last one.
        assert_eq!(spans.slots_in(at + 0x20000, at + 0x21000), [3]);
        // A range over all of them.
        assert_eq!(spans.slots_in(at, at + 0x8000), [1, 2, 3]);
        // Past the end of all: none.
        assert_eq!(spans.slots_in(at + 0x32000, at + 0x33000), [] as [u32; 0]);
    }

    /// `VICTORY_TEXTURE_LEVELS`: a slot whose copy holds only its first
    /// 0x1000 bytes (the tail block) is not made due by a range past them,
    /// which is the packed neighbour's; a range inside them still names
    /// it, and a newer view of the slot forgets the held end.
    #[test]
    fn a_range_past_the_held_levels_leaves_the_slot_alone() {
        let mut spans = Spans::default();
        let at = 0x7_0000_0000u64;
        assert!(spans.note(1, at, at + 0x2b000, true).is_empty());
        spans.hold(1, at + 0x1000);
        assert!(spans.note(2, at + 0x2000, at + 0x2d000, true).is_empty());
        // The neighbour's levels: only the neighbour.
        assert_eq!(spans.slots_in(at + 0x2000, at + 0x3000), [2]);
        // Between the held end and the neighbour: nobody's now.
        assert_eq!(spans.slots_in(at + 0x1000, at + 0x2000), [] as [u32; 0]);
        // The held levels themselves.
        assert_eq!(spans.slots_in(at + 0x800, at + 0x900), [1]);
        // Without a held end, as before: the first reaches to the second.
        let mut whole = Spans::default();
        assert!(whole.note(1, at, at + 0x2b000, true).is_empty());
        assert!(whole.note(2, at + 0x2000, at + 0x2d000, true).is_empty());
        assert_eq!(whole.slots_in(at + 0x1000, at + 0x2000), [1]);
        // A view of other memory in the slot forgets the held end.
        assert!(spans.note(1, at + 0x40000, at + 0x6b000, true).is_empty());
        spans.hold(7, at);
        assert_eq!(spans.slots_in(at + 0x50000, at + 0x51000), [1]);
        assert!(spans.held.is_empty(), "a slot with no span holds nothing");
    }

    /// `VICTORY_STALE_TEXTURES=0`: nothing is ever stale, and a view that
    /// overlaps others is left out of the spans, as before.
    #[test]
    fn never_stale_leaves_overlapping_views_out() {
        let mut spans = Spans { rule: Rule::Never, ..Default::default() };
        assert!(spans.note(1, 0x1000, 0x3000, true).is_empty());
        assert!(spans.note(2, 0x2000, 0x4000, true).is_empty());
        assert!(spans.note(3, 0x1000, 0x2000, true).is_empty());
        assert_eq!(spans.slots_in(0, u64::MAX), [1]);
    }

    /// The rule until run 188 (`VICTORY_STALE_TEXTURES=overlap`): a view
    /// written over memory that older views describe otherwise makes
    /// those stale; views of the same span are one texture's.
    #[test]
    fn a_newer_view_of_other_memory_makes_the_older_stale() {
        let mut spans = Spans { rule: Rule::Overlap, ..Default::default() };
        // Three textures side by side, the first in two slots.
        assert!(spans.note(1, 0x1000, 0x3000, true).is_empty());
        assert!(spans.note(2, 0x1000, 0x3000, true).is_empty());
        assert!(spans.note(3, 0x3000, 0x4000, true).is_empty());
        assert!(spans.note(4, 0x8000, 0x9000, true).is_empty());
        // The same slot written with the same span again: nothing changes.
        assert!(spans.note(2, 0x1000, 0x3000, true).is_empty());
        assert_eq!(spans.slots_in(0x2000, 0x3800), [1, 2, 3]);
        assert_eq!(spans.slots_in(0x4000, 0x8000), [] as [u32; 0]);
        // A draw makes a slot whose view overlaps them: left out, nothing stale.
        assert!(spans.note(9, 0x2000, 0x3800, false).is_empty());
        assert_eq!(spans.slots_in(0x2000, 0x3800), [1, 2, 3]);
        // The title writes a texture over the end of the first and all of
        // the second: their three slots are stale.
        let mut stale = spans.note(5, 0x2000, 0x4000, true);
        stale.sort_unstable();
        assert_eq!(stale, [1, 2, 3]);
        assert_eq!(spans.slots_in(0, u64::MAX), [5, 4]);
        // Another start in the same memory: stale in turn. Another length
        // from the same start too.
        assert_eq!(spans.note(6, 0x2800, 0x3000, true), [5]);
        assert_eq!(spans.note(7, 0x2800, 0x2c00, true), [6]);
        // A slot that moves to another texture leaves its span behind.
        assert!(spans.note(7, 0x8000, 0x9000, true).is_empty());
        assert_eq!(spans.slots_in(0x2800, 0x2c00), [] as [u32; 0]);
        assert_eq!(spans.slots_in(0x8000, 0x8001), [4, 7]);
        spans.forget(4);
        spans.forget(7);
        assert!(spans.by_start.is_empty() && spans.by_slot.is_empty());
    }

    /// Memory the runtime maps under a slot's texture makes the slot due
    /// again from the next frame; a stale slot leaves the queue.
    #[test]
    fn remapped_memory_makes_its_texture_slots_due() {
        let Some(heap) = HostHeap::new(false, 8) else {
            return; // no host GPU
        };
        let slots = |at: u64| -> Vec<u32> { heap.texture_slots_due(at, 8).0.into_iter().map(|d| d.0).collect() };
        // 64x64 BC7, one mip, at an address no test and no title uses.
        let at = 0x7fee_0000_0000u64;
        let view = |address: u64, width: u32| {
            let mut desc = [0u32; 16];
            (desc[10], desc[11]) = (address as u32, (address >> 32) as u32);
            View::Placed(false, [3, 0, 0, 0, width, 0, 64, 0x1_0001, 98, 1, 0, 0x105, 0, 0], desc)
        };
        let len = crate::resource::placed_bytes(&[3, 0, 0, 0, 64, 0, 64, 0x1_0001, 98, 1, 0, 0x105, 0, 0]).unwrap();
        assert!(heap.note_buffer(1, Some(&view(at, 64)), false).is_empty());
        let (queued, write, _) = heap.texture_slots_due(u64::MAX, 8).0[0];
        assert_eq!(queued, 1);
        heap.texture_slot_done(1, write, None);
        assert_eq!(slots(u64::MAX), []);
        // Memory elsewhere: nothing. Under the texture: due from the next frame.
        remapped((at + 2 * len) as usize, 0x1000);
        remapped(at as usize, 0x1000);
        assert_eq!(heap.texture_slots_remapped(50), 1);
        assert_eq!(slots(50), []);
        assert_eq!(slots(51), [1]);
        // A wider texture written at the same address: slot 1 is stale.
        assert_eq!(heap.note_buffer(2, Some(&view(at, 128)), false), [1]);
        assert_eq!(slots(u64::MAX), [2]);
    }

    /// A slot a draw read through a table leaves the queue; the title's
    /// next write of it waits for its draw, and is due after the grace
    /// frames if none reads it.
    #[test]
    fn slots_read_through_tables_leave_the_texture_queue() {
        let Some(heap) = HostHeap::new(false, 8) else {
            return; // no host GPU
        };
        let frame = 100;
        let slots = |at: u64| -> Vec<u32> { heap.texture_slots_due(at, 8).0.into_iter().map(|d| d.0).collect() };
        let texture = View::Placed(false, [3, 0, 0, 0, 4, 0, 4, 0x1_0001, 28, 1, 0, 0x105, 0, 0], [0; 16]);
        assert!(is_texture_view(&texture));
        heap.queue_texture(2, true, false, frame);
        heap.queue_texture(3, true, false, frame);
        assert_eq!(slots(frame), [3, 2]);
        heap.tabled_in(3, true, frame);
        assert_eq!(slots(frame), [2]);
        // Made in place by the draw that read it: still out.
        heap.queue_texture(3, true, true, frame);
        assert_eq!(slots(frame), [2]);
        // Written again in the next frame: due once the grace frames have
        // passed without a draw that reads it.
        heap.queue_texture(3, true, false, frame + 1);
        assert_eq!(slots(frame + TABLED_GRACE), [2]);
        assert_eq!(slots(frame + 1 + TABLED_GRACE), [3, 2]);
        // The draw comes after all: out again.
        heap.tabled_in(3, true, frame + 1);
        assert_eq!(slots(u64::MAX), [2]);
        // A slot of a table no draw read stays queued; its next write waits.
        heap.tabled_in(2, false, frame + 1);
        assert_eq!(slots(frame + 1), [2]);
        heap.queue_texture(2, true, false, frame + 2);
        assert_eq!(slots(frame + 2), []);
        // Long after the last table, a write is due at once.
        heap.queue_texture(2, true, false, frame + 3 + TABLED_FRAMES);
        assert_eq!(slots(frame + 3 + TABLED_FRAMES), [2]);
    }

    #[test]
    fn free_table_chooses_the_first_contiguous_fit_in_cursor_order() {
        for mask in 0u16..256 {
            let taken: [bool; 8] = std::array::from_fn(|slot| mask & (1 << slot) != 0);
            for cursor in 0..taken.len() {
                for n in 1..=taken.len() {
                    let expected = (cursor..taken.len()).chain(0..cursor).find(|&start| {
                        taken
                            .get(start..start + n)
                            .is_some_and(|table| table.iter().all(|&held| !held))
                    });
                    assert_eq!(free_table(&taken, cursor, n), expected, "{mask:#x} {cursor} {n}");
                }
            }
        }
    }

    #[test]
    fn dynamic_slots_are_held_until_released() {
        let Some(heap) = HostHeap::new(false, 4) else {
            return; // no host GPU
        };
        let first = heap.first_dynamic;
        let a = heap.dynamic(heap.dynamic - 100).unwrap();
        let b = heap.dynamic(60).unwrap();
        assert_eq!((a, b), (first, first + heap.dynamic - 100));
        // 40 left at the end: 50 do not fit until something is given back.
        assert_eq!(heap.dynamic(50), None);
        heap.release(a, 50);
        assert_eq!(heap.dynamic(50), Some(first));
        assert_eq!(heap.dynamic(40), Some(first + heap.dynamic - 40));
        // Every dynamic slot lies in the heap, past the title's.
        assert!(first >= heap.count && first + heap.dynamic <= heap.kept.lock().unwrap().len() as u32);
    }

    #[test]
    fn view_heap_slots_by_layout() {
        use super::view_slots;
        use victory_shader::emit::ViewLayout;
        let nvidia = ViewLayout::new(999_999);
        // The title's heap (1,245,184 views) on NVIDIA: the title slots stop
        // before the null title slot, the dynamic slots end at the null
        // slot at the end.
        assert_eq!(view_slots(1_245_184, 999_999, nvidia), (737_854, 737_855));
        // A small heap keeps its slots; the dynamic ones stay where shaders
        // look for them.
        assert_eq!(view_slots(4, 999_999, nvidia), (4, 737_855));
        // Without the layout (`VICTORY_VIEW_REMAP=0`), as before.
        assert_eq!(view_slots(1_245_184, 999_999, None), (737_855, 737_855));
        assert_eq!(view_slots(4, 999_999, None), (4, 4));
        // No limit.
        assert_eq!(view_slots(4, 0, None), (4, 4));
    }

    /// A view's mips on a host copy without the title's top mip: shifted,
    /// cut where they began among the dropped ones, never empty.
    #[test]
    fn views_of_textures_without_their_top_mip() {
        use super::mips_without_top;
        let view = |first: u32, levels: u32| {
            let (mut f, mut l) = (first, levels);
            mips_without_top(&mut f, &mut l, 1, 11);
            (f, l)
        };
        assert_eq!(view(0, u32::MAX), (0, u32::MAX));
        assert_eq!(view(0, 12), (0, 11));
        assert_eq!(view(0, 1), (0, 1));
        assert_eq!(view(3, 2), (2, 2));
        assert_eq!(view(11, 1), (10, 1));
        assert_eq!(view(1, 20), (0, 11));
    }

    /// Placed views that differ in words nothing reads only are "filler
    /// only" for the count of slots made null; a word a view reads, the
    /// kind or another view kind is not.
    #[test]
    fn filler_only_tells_junk_from_a_real_change() {
        let resource = |junk: u32| [3, junk, 0x1_0000, 0, 64, 0, 64, 1 << 16 | 1, 28, 1, 0, 0, 0, junk];
        let desc = |junk: u32, mips: u32| [28, 4, 0x1688, junk, 0, mips, 0, 0, junk, junk, 0x5000, 0xd, 0, 0, 0, 0];
        let old = Some(View::Placed(false, resource(7), desc(9, 1)));
        assert!(filler_only(&old, &View::Placed(false, resource(8), desc(10, 1))));
        assert!(filler_only(&old, &View::Placed(false, resource(7), desc(9, 1))));
        assert!(!filler_only(&old, &View::Placed(false, resource(7), desc(9, 2))), "another mip count");
        assert!(!filler_only(&old, &View::Placed(true, resource(7), desc(9, 1))), "unordered");
        assert!(!filler_only(&None, &View::Placed(false, resource(7), desc(9, 1))));
        assert!(!filler_only(&Some(View::Constant(0x5000, 256)), &View::Placed(false, resource(7), desc(9, 1))));
        // Views of objects: the same, and of the same objects only.
        let srv = |junk: u32, mips: u32| -> [u32; 10] { desc(junk, mips)[..10].try_into().unwrap() };
        let old = Some(View::Shader(0x40, Some(srv(9, 1))));
        assert!(filler_only(&old, &View::Shader(0x40, Some(srv(10, 1)))));
        assert!(!filler_only(&old, &View::Shader(0x40, Some(srv(10, 2)))), "another mip count");
        assert!(!filler_only(&old, &View::Shader(0x48, Some(srv(9, 1)))), "another texture");
        assert!(!filler_only(&old, &View::Shader(0x40, None)), "the resource's own view");
        assert!(filler_only(&Some(View::Shader(0x40, None)), &View::Shader(0x40, None)));
        // A 2D unordered view reads its mip and plane (words 2 and 3).
        let uav = |junk: u32, mip: u32| [28, 4, mip, 0, junk, junk, 0, 0, junk, 0];
        let old = Some(View::Unordered(0x40, 0, Some(uav(1, 0))));
        assert!(filler_only(&old, &View::Unordered(0x40, 0, Some(uav(2, 0)))));
        assert!(!filler_only(&old, &View::Unordered(0x40, 0, Some(uav(1, 1)))), "another mip");
        assert!(!filler_only(&old, &View::Unordered(0x40, 0x50, Some(uav(1, 0)))), "another counter");
    }
}
