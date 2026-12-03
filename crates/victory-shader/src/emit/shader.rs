//! A DXIL vertex, pixel, compute or mesh shader under construction: the module,
//! the `dx.op` declarations it calls, its signatures and bound resources,
//! and the metadata and container that wrap it up (SM 6.6, validator 1.6).

use super::bitcode::{Attr, Bin, Md, Module, Ty, V};
use super::container::{self, Binding, Psv, SigElement};

/// Where the shader reads its user data: `b0` in this space.
pub const USER_DATA_SPACE: u32 = 0;
/// Where immediate samplers are bound: `s<n>` in this space.
pub const SAMPLER_SPACE: u32 = 0;
/// Where root CBVs and SRVs are bound: `b<root parameter index>` and
/// `t<root parameter index>` in this space.
pub const ROOT_CBV_SPACE: u32 = 1;

/// The root SRV `t<SLOT_STRIDES>` in [`ROOT_CBV_SPACE`] of a shader that
/// reads buffers through descriptors it picks from the view heap at an
/// index it computes (SM 6.6 dynamic resources): a raw buffer of
/// [`SLOT_STRIDES_COUNT`] dwords the host keeps, dword `i` the bytes per
/// element of the buffer view at heap slot `i` (0: none or not a buffer).
/// The console's descriptor holds that stride and its hardware multiplies
/// the element index by it; the program's code does not say it, and the
/// used-resource list only names what tables hold. A shader that has this
/// root SRV also tells the host that the buffer views of the whole heap
/// must be ready when it runs, not only those its tables name.
pub const SLOT_STRIDES: u8 = 255;
/// Dwords of the [`SLOT_STRIDES`] buffer: heap indices are clamped to it.
pub const SLOT_STRIDES_COUNT: u32 = 1 << 21;
/// `VICTORY_D16_VIEW_KIND=1` (upstream 4243a96a): the bits of a
/// [`SLOT_STRIDES`] dword holding the stride; the host then adds
/// [`VIEW_INTEGER`] and [`VIEW_SIGNED`] for typed buffer views of integer
/// formats, and stride readers mask them off.
pub const VIEW_STRIDE_BITS: u32 = (1 << 30) - 1;
/// In a [`SLOT_STRIDES`] dword (`VICTORY_D16_VIEW_KIND=1`): a typed buffer
/// view of an integer format (`UINT` or `SINT`), whose 16-bit typed
/// accesses (`_d16`) pass bits.
pub const VIEW_INTEGER: u32 = 1 << 31;
/// With [`VIEW_INTEGER`]: a signed (`SINT`) format.
pub const VIEW_SIGNED: u32 = 1 << 30;
/// The root SRV `t<SLOT_VIEW_KINDS>` in [`ROOT_CBV_SPACE`] of a shader with
/// a 16-bit typed buffer access through a view from the heap
/// (`VICTORY_D16_VIEW_KIND=1`): the host binds the same table as
/// [`SLOT_STRIDES`], read for the view's format kind ([`VIEW_INTEGER`],
/// [`VIEW_SIGNED`]). A slot of its own, so that such a shader does not ask
/// for the buffer views of the whole heap as one with [`SLOT_STRIDES`] does.
/// The table then has [`VIEW_KINDS_COUNT`] dwords: the title's slots
/// first, then one per dynamic slot ([`view_kind_word`]).
pub const SLOT_VIEW_KINDS: u8 = 252;

/// Dwords of the [`SLOT_STRIDES`] table with `VICTORY_D16_VIEW_KIND=1`:
/// past the [`SLOT_STRIDES_COUNT`] dwords of the view indices below it,
/// one per dynamic slot ([`DYNAMIC_VIEWS`]), for the kinds of the views of
/// tables the host makes afresh there. With [`view_layout`] shaders are
/// given those slots as view indices from [`DYNAMIC_VIEW_BASE`] on, far
/// past the strides: clamped, all of them read the table's last dword,
/// which no slot writes, and so read as no integer view.
pub const VIEW_KINDS_COUNT: u32 = SLOT_STRIDES_COUNT + DYNAMIC_VIEWS;

/// The table of view kinds as a [`ViewLayout`] ([`view_kind_word`]): its
/// own title part is the [`SLOT_STRIDES_COUNT`] dwords (the last kept 0),
/// its dynamic part the dwords past them.
const VIEW_KINDS_LAYOUT: ViewLayout = ViewLayout {
    null: VIEW_KINDS_COUNT,
    title_slots: SLOT_STRIDES_COUNT - 1,
    first_dynamic: SLOT_STRIDES_COUNT,
};

/// The dword of the table of view kinds ([`SLOT_VIEW_KINDS`],
/// [`VIEW_KINDS_COUNT`] dwords) that a shader reads for view index `index`
/// (what [`Shader::view_kind_index`] emits, on the CPU): an index below
/// [`SLOT_STRIDES_COUNT`] its own dword, as for the strides; a dynamic
/// slot's index under [`view_layout`] (`DYNAMIC_VIEW_BASE + k`) dword
/// `SLOT_STRIDES_COUNT + k`; any other the last of the first part
/// (`SLOT_STRIDES_COUNT - 1`), which the host never writes.
pub fn view_kind_word(index: u32) -> u32 {
    view_slot(&mut Cpu, index, &VIEW_KINDS_LAYOUT)
}

/// Title memory by address (`resource::MEMORY`): console code reads and
/// writes through raw 40-bit addresses it takes from root constants,
/// descriptors and other memory (the ray-tracing structure builder and the
/// programs that walk its structures). The host keeps copies of the title
/// memory shaders use; a shader with such an access finds the copy by the
/// address:
///
/// - the root SRV `t<SLOT_MEMORY>` in [`ROOT_CBV_SPACE`] is a directory of
///   [`MEMORY_PAGES`] entries of two dwords, one per 64 KiB of title
///   address space: the number of the host copy holding that page (0: none
///   yet) and the page's byte offset in that copy;
/// - copy `n` is the raw buffer view at view-heap slot `base + n`, `base`
///   the user-data dword of kind [`USER_MEMORY_BASE`]; slot `base` itself
///   reads zeros and drops writes;
/// - the root UAV `u<SLOT_FAULTS>` takes the page numbers of accesses that
///   found no copy ([`MEMORY_FAULTS`] dwords, dword 0 a sink), which the
///   host reads afterwards to make those copies for the frames to come.
pub const SLOT_MEMORY: u8 = 254;
/// See [`SLOT_MEMORY`].
pub const SLOT_FAULTS: u8 = 253;
/// Entries of the [`SLOT_MEMORY`] directory: title addresses below 128 GiB.
pub const MEMORY_PAGES: u32 = 1 << 21;
/// Dwords of the [`SLOT_FAULTS`] buffer.
pub const MEMORY_FAULTS: u32 = 4096;

/// Texture feedback ([`texture_feedback`]): the root UAV `u<SLOT_SEEN>`
/// in [`ROOT_CBV_SPACE`] is a raw buffer of [`SEEN_BITS`] bits, one per
/// title view index (before [`view_layout`] moves it): a program that
/// samples, gathers or loads a texture it picks from the view heap at an
/// index it computes sets that index's bit, at byte `(i >> 5) * 4`, mask
/// `1 << (i & 31)`. The host reads and clears the bits each frame to learn
/// which of the slots it has not made yet the title's draws read. The
/// host binds it as one root UAV visible to every stage of a pipeline:
/// the root signature's budget is the pipeline's, not one program's.
pub const SLOT_SEEN: u8 = 252;
/// Bits of the [`SLOT_SEEN`] buffer (256 KiB), as many as the view
/// indices any host heap has ([`SLOT_STRIDES_COUNT`]). An index is
/// clamped to the last bit, which is a sink the host ignores: a mask
/// would alias other slots' bits, a clamp only sets the sink.
pub const SEEN_BITS: u32 = 1 << 21;
/// `RootType::Other` code of a user-data dword the host computes: the view
/// heap slot of the memory copies' views ([`SLOT_MEMORY`]).
pub const USER_MEMORY_BASE: u32 = 0x100;
/// `RootType::Other` code of a user-data dword the host computes: the low
/// 32 bits of the title address of the buffer view at dword `dword` of the
/// descriptor table of root parameter `slot`; [`USER_VIEW_ADDRESS`] + 1:
/// its bits from 32 up. (Console code reads the address out of a buffer
/// descriptor and uses it as a pointer.)
pub const USER_VIEW_ADDRESS: u32 = 0x101;
/// `RootType::Other` code of a user-data dword the host computes: the
/// bytes (0 to 15) by which the raw view the host binds for the root view
/// of root parameter `slot` begins before the title's address. A raw view
/// begins on 16 bytes of its host buffer; the console's root views begin
/// anywhere (the structure builder's counters sit at addresses ending in
/// 4 and c). The shader adds the dword to every byte offset through that
/// view. Asked for every root UAV, and for the root SRVs of programs with
/// a spilled user-data table.
pub const USER_VIEW_BIAS: u32 = 0x103;
/// `RootType::Other` code of a user-data dword the host computes: the view
/// index of a `Texture2D` view of the depth target the draw tests, for a
/// pixel program the console runs only for samples that passed the depth
/// test (`DB_SHADER_CONTROL.DEPTH_BEFORE_SHADER`). The program reads it
/// only when [`USER_DEPTH_FAIL`] is not 0.
pub const USER_DEPTH_VIEW: u32 = 0x104;
/// `RootType::Other` code of a user-data dword the host computes: the
/// outcomes of the draw's depth test that fail, as a mask (bit 0: the
/// pixel's depth is less than the target's, bit 1: equal, bit 2: greater),
/// for the program of [`USER_DEPTH_VIEW`]. The program's memory writes are
/// dropped where its depth fails against the view. 0 (the host's word for
/// anything it does not know) turns the test off: nothing is read and the
/// program writes as it did without it.
pub const USER_DEPTH_FAIL: u32 = 0x105;
/// [`USER_DEPTH_FAIL`] as a program reads it whose lanes take values from
/// lanes outside their quad (lane masks read as numbers, `v_mbcnt`, lane
/// reads, permutes): the host's sign that the test leaves those lanes'
/// part in such code as it was. On the console the lanes that fail are
/// not there; here they still run everything but the memory writes, so a
/// wave's count or a single lane's atomic (an append's slots) can come out
/// different. The host gives it only to programs it was told are safe.
pub const USER_DEPTH_FAIL_WAVE: u32 = 0x106;
/// Host ray tracing (`crate::splice`, `VICTORY_HOST_RT=probes`): the
/// first of [`HOST_TLAS_VIEWS`] `RootType::Other` codes of user-data
/// dwords the host computes. Dword of kind `USER_HOST_TLAS + k` names a
/// title view of a ray tracing top level (`slot` its table's root
/// parameter, `dword` the view's first dword in the table, as for
/// [`USER_VIEW_ADDRESS`]): 1 when the host binds a top level of its own
/// for the structure at that view's address as the root SRV
/// `t<SLOT_TLAS + k>` in [`ROOT_CBV_SPACE`], 0 when it has none (the
/// shader then traces nothing there: every ray misses).
pub const USER_HOST_TLAS: u32 = 0x107;
/// The top levels the spliced programs trace ([`USER_HOST_TLAS`],
/// [`SLOT_TLAS`]): views 0-2 the probe tracer's, 3-4 the irradiance cache
/// shadow trace's, 5-7 its gather's, 8-10 the primary gather's, 11-12 the
/// alpha gather's, 13-14 the reflections' sun shadow trace's, 15 the lamp
/// shadow tracer's, 16 the laser's, 17-18 the distant sun shadow trace's
/// (`crate::splice::PROGRAMS`).
pub const HOST_TLAS_VIEWS: u8 = crate::splice::VIEWS;
/// The first of the [`HOST_TLAS_VIEWS`] root SRVs `t<SLOT_TLAS + k>` in
/// [`ROOT_CBV_SPACE`] of host top levels (`RaytracingAccelerationStructure`,
/// see [`USER_HOST_TLAS`]). Ours, not the title's: root descriptors whose
/// address the host gives (a live address that is not traced where the
/// dword says 0). It was 244 while the views were 8 (t244-t251): t252 is
/// [`SLOT_VIEW_KINDS`], so more views start lower, with room for 40. No
/// title root parameter is numbered that high (a root signature has 64
/// dwords), and the shader cache key holds this number.
pub const SLOT_TLAS: u8 = 212;
const _: () = assert!(SLOT_TLAS as u32 + HOST_TLAS_VIEWS as u32 <= SLOT_VIEW_KINDS as u32);
/// The geometry records of host top levels (`crate::georecord`,
/// `VICTORY_HOST_RT_GEORECORD=1`): the root SRV `t<SLOT_GEORECORD + j>` in
/// [`ROOT_CBV_SPACE`] is the record of the top level bound as
/// `t<SLOT_TLAS + GEORECORD_VIEWS.start + j>`. The next registers after
/// the top levels'; only the reflection tracer's views have one
/// (`crate::splice::REFLECT_VIEWS`), so they end below
/// [`SLOT_VIEW_KINDS`] (t248-t250 stay free; u251 and u253 are UAVs).
pub const SLOT_GEORECORD: u8 = SLOT_TLAS + HOST_TLAS_VIEWS;
/// The views whose top levels have a record bound ([`SLOT_GEORECORD`]).
pub const GEORECORD_VIEWS: std::ops::Range<u8> = crate::splice::REFLECT_VIEWS;
const _: () = assert!(
    SLOT_GEORECORD as u32 >= SLOT_TLAS as u32 + HOST_TLAS_VIEWS as u32
        && SLOT_GEORECORD as u32 + (GEORECORD_VIEWS.end - GEORECORD_VIEWS.start) as u32 <= SLOT_VIEW_KINDS as u32
        && GEORECORD_VIEWS.end <= HOST_TLAS_VIEWS
);
/// Diagnostics (`crate::splice::hits_on`): the root UAV `u<SLOT_HITS>` in
/// [`ROOT_CBV_SPACE`] of the spliced probe tracer's counts,
/// [`HITS_DWORDS`] dwords: per count `c` ([`HITS_COUNTS`]) and counted
/// view `k` ([`HITS_VIEWS`]), 32 dwords (dword `32 * (c * HITS_VIEWS + k)
/// + (lane & 31)`,
/// spread over lanes so that the atomics of one wave do not all meet on
/// one dword). Ours, a device buffer the host gives.
pub const SLOT_HITS: u8 = 251;
/// The counts of the [`SLOT_HITS`] buffer, in its order: committed hits,
/// rays traced (a query begun on a top level given), rays asked (a query
/// reached, traced or not), rays traced that met a candidate (a triangle
/// not opaque, which the title's candidate code sees) facing front, and
/// facing back.
pub const HITS_COUNTS: u32 = 5;
/// The views the [`SLOT_HITS`] buffer counts: the [`HOST_TLAS_VIEWS`]
/// top levels', then two that only count (no top level is bound as
/// them): the reflection tracer's second half (`crate::splice::reflect`,
/// loops 3, 4 and 6, a dispatch's half by its pass) on t355
/// ([`REFLECT_SECOND_MAIN`]) and on t354 (the one after), apart from its
/// first half's on the same top levels.
pub const HITS_VIEWS: u8 = HOST_TLAS_VIEWS + 2;
pub const REFLECT_SECOND_MAIN: u8 = HOST_TLAS_VIEWS;
/// Dwords of the [`SLOT_HITS`] buffer.
pub const HITS_DWORDS: u32 = 32 * HITS_VIEWS as u32 * HITS_COUNTS;

/// `ShaderFlags` bits (metadata) and their `SFI0` feature bits.
pub(crate) mod flags {
    pub const RAW_BUFFERS: u64 = 1 << 4;
    pub const DOUBLES: u64 = 1 << 2;
    pub const STENCIL_REF: u64 = 1 << 11;
    pub const TYPED_UAV_LOADS: u64 = 1 << 13;
    pub const WAVE_OPS: u64 = 1 << 19;
    pub const BARYCENTRICS: u64 = 1 << 22;
    /// Inline ray tracing (`dx.op.allocateRayQuery`, `ray_query.rs`).
    pub const RAYTRACING_TIER_1_1: u64 = 1 << 25;
    pub const INT64: u64 = 1 << 20;
    pub const ATOMIC_TYPED64: u64 = 1 << 27;
    pub const ATOMIC_HEAP64: u64 = 1 << 32;
    pub const RESOURCE_HEAP: u64 = 1 << 30;
    pub const SAMPLER_HEAP: u64 = 1 << 31;
}

pub(crate) struct Types {
    pub void: Ty,
    pub i1: Ty,
    pub i32: Ty,
    pub f32: Ty,
    pub handle: Ty,
    pub props: Ty,
    pub bind: Ty,
    pub cbuf_ret: Ty,
    pub res_ret: Ty,
}

/// What a mesh shader declares beyond its thread-group size.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Mesh {
    pub max_vertices: u32,
    pub max_primitives: u32,
    /// 1 lines, 2 triangles.
    pub topology: u8,
}

/// What a geometry shader declares: triangles in, triangle strips out on
/// stream 0, one instance.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Geometry {
    pub max_vertices: u32,
}

/// The null slot every host view heap keeps at its end (0: no limit). Shaders translated while
/// it is set read that slot for any view index at or past it. A read past a heap's end is
/// undefined: a host that caps its heap (NVIDIA at 1 000 000 views; a retail game's heap is
/// larger) hung its GPU (GPU-based validation: "descriptor heap index out of bounds"), and AMD
/// RDNA3 took a page fault and removed the device.
static VIEW_LIMIT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// See [`VIEW_LIMIT`]: `null_slot` is the last slot of the host's view heap, kept null.
pub fn set_view_heap_limit(null_slot: u32) {
    VIEW_LIMIT.store(null_slot, std::sync::atomic::Ordering::Relaxed);
}

/// See [`VIEW_LIMIT`]: the null slot shaders translated now clamp view indices to (0: none).
pub fn view_heap_limit() -> u32 {
    VIEW_LIMIT.load(std::sync::atomic::Ordering::Relaxed)
}

/// Slots of a host view heap the host makes per draw (tables made afresh,
/// the views of title memory by address), past the title's own.
pub const DYNAMIC_VIEWS: u32 = 1 << 18;

/// Where shaders find the dynamic slots ([`DYNAMIC_VIEWS`]) with
/// [`view_layout`]: the host gives dynamic slot `k` to shaders as view
/// index `DYNAMIC_VIEW_BASE + k`, which no title slot reaches (the title's
/// heap holds 1,245,184 views; a byte offset of it still fits 32 bits).
pub const DYNAMIC_VIEW_BASE: u32 = 1 << 26;

/// Whether shaders keep the title's view indices apart from the dynamic
/// slots ([`view_layout`]); `VICTORY_VIEW_REMAP=0` (read by the host)
/// turns it off: a view index is then only clamped to the null slot.
static VIEW_REMAP: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

/// See [`VIEW_REMAP`]; set before the first shader is translated.
pub fn set_view_remap(on: bool) {
    VIEW_REMAP.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// See [`VIEW_REMAP`].
pub fn view_remap() -> bool {
    VIEW_REMAP.load(std::sync::atomic::Ordering::Relaxed)
}

/// Which programs mark the view indices of the textures they read in the
/// [`SLOT_SEEN`] bits (`VICTORY_TEXTURE_FEEDBACK`, read by the host and
/// part of the shader cache's key): 0 none (the default; the output is as
/// without it), 1 every program but mesh programs, 2 only programs that
/// already have a UAV (they store, or they read title memory by address
/// and so note missing pages in `u<SLOT_FAULTS>`). A UAV in a pixel
/// program costs it the host's early depth test; mode 2 adds the mark
/// only where that cost is already paid. Mesh programs mark in modes 1
/// and 2 with `VICTORY_FEEDBACK_MESH=1` ([`crate::feedback_mesh`]).
static TEXTURE_FEEDBACK: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// See [`TEXTURE_FEEDBACK`]; set before the first shader is translated,
/// and only by a host that binds the [`SLOT_SEEN`] buffer. Modes past 2
/// are taken as 0.
pub fn set_texture_feedback(mode: u8) {
    let mode = if mode <= 2 { mode } else { 0 };
    TEXTURE_FEEDBACK.store(mode, std::sync::atomic::Ordering::Relaxed);
}

/// See [`TEXTURE_FEEDBACK`].
pub fn texture_feedback() -> u8 {
    #[cfg(test)]
    if let Some(mode) = TEST_TEXTURE_FEEDBACK.get() {
        return mode;
    }
    TEXTURE_FEEDBACK.load(std::sync::atomic::Ordering::Relaxed)
}

#[cfg(test)]
thread_local! {
    /// A test's choice for [`texture_feedback`], for its thread only.
    pub(super) static TEST_TEXTURE_FEEDBACK: std::cell::Cell<Option<u8>> = const { std::cell::Cell::new(None) };
}

/// What the translator did with the textures it was to mark
/// ([`TEXTURE_FEEDBACK`]), counted over the process's translations
/// (shaders the cache gave are not counted).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FeedbackCounts {
    /// Reads of a texture picked from the view heap that set their bit.
    pub marked: u64,
    /// Reads of a texture chosen by control flow, by SCC or per lane
    /// (`Source::Phi`, `Select`, `Lanes`, `LanePhi`): not marked yet. They
    /// may also pick from tables, which the host knows without marks.
    pub chosen: u64,
    /// Reads of a texture whose descriptor each lane loads from memory
    /// (`Source::Fetched`): not marked yet.
    pub fetched: u64,
    /// Marks left out because their code could not be made (the read
    /// itself is translated as without the switch).
    pub failed: u64,
}

/// A field of [`FeedbackCounts`], for [`count_feedback`].
#[derive(Clone, Copy)]
pub(crate) enum Fed {
    Marked,
    Chosen,
    Fetched,
    Failed,
}

static FEEDBACK_COUNTS: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// Adds one to the [`FeedbackCounts`] field `k`.
pub(crate) fn count_feedback(k: Fed) {
    FEEDBACK_COUNTS[k as usize].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// See [`FeedbackCounts`].
pub fn texture_feedback_counts() -> FeedbackCounts {
    let n = |k: usize| FEEDBACK_COUNTS[k].load(std::sync::atomic::Ordering::Relaxed);
    FeedbackCounts {
        marked: n(0),
        chosen: n(1),
        fetched: n(2),
        failed: n(3),
    }
}

/// Where a host view heap of `null + 1` slots keeps what, when shaders
/// keep the title's view indices apart from the dynamic slots.
///
/// Without it, a host heap smaller than the title's (NVIDIA: 1,000,000
/// views, the title's 1,245,184) put the dynamic slots right after the
/// title slots it had room for, and shaders only clamped view indices to
/// the null slot at the end: a title view index between the two (737,855
/// to 999,998 on NVIDIA) read whatever a list had last made in that
/// dynamic slot (a constant buffer of a list's upload memory, a raw view of
/// another buffer, a table's texture), as any type. Gameplay frames pick
/// buffer views there by index (replay of frame 1291: 28,568 such slots
/// looked at, of 38,298 past the title part).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ViewLayout {
    /// The last slot, kept null.
    pub null: u32,
    /// Title view indices below this read their own slot; the slot itself
    /// is kept null, and every title index at or past it reads it.
    pub title_slots: u32,
    /// The first of the [`DYNAMIC_VIEWS`] dynamic slots (`title_slots + 1`);
    /// they end at `null`.
    pub first_dynamic: u32,
}

impl ViewLayout {
    /// The layout for a host view heap whose last slot is `null` (none for
    /// a heap too small to hold the dynamic slots and two null slots).
    pub fn new(null: u32) -> Option<ViewLayout> {
        let first_dynamic = null.checked_sub(DYNAMIC_VIEWS)?;
        let title_slots = first_dynamic.checked_sub(1)?;
        Some(ViewLayout { null, title_slots, first_dynamic })
    }

    /// The host slot a shader reads for view index `index` (what
    /// [`view_slot`] emits, on the CPU).
    pub fn host_slot(&self, index: u32) -> u32 {
        view_slot(&mut Cpu, index, self)
    }

    /// The view index shaders are given for host slot `slot`: dynamic slots
    /// at [`DYNAMIC_VIEW_BASE`] on, the others as they are.
    pub fn shader_index(&self, slot: u32) -> u32 {
        match slot.checked_sub(self.first_dynamic) {
            Some(k) if k < DYNAMIC_VIEWS => DYNAMIC_VIEW_BASE + k,
            _ => slot,
        }
    }
}

/// The layout shaders translated now use ([`ViewLayout`]): none without a
/// view heap limit or with `VICTORY_VIEW_REMAP=0`.
pub fn view_layout() -> Option<ViewLayout> {
    if !view_remap() {
        return None;
    }
    match view_heap_limit() {
        0 => None,
        null => ViewLayout::new(null),
    }
}

/// The integer steps of [`view_slot`], on the CPU ([`Cpu`]) or emitted.
pub(crate) trait SlotOps {
    type V: Copy;
    fn k(&mut self, value: u32) -> Self::V;
    fn umin(&mut self, a: Self::V, b: Self::V) -> Self::V;
    fn add(&mut self, a: Self::V, b: Self::V) -> Self::V;
    fn sub(&mut self, a: Self::V, b: Self::V) -> Self::V;
    fn mul(&mut self, a: Self::V, b: Self::V) -> Self::V;
}

/// [`SlotOps`] on u32 values, wrapping as the shader's i32 arithmetic does.
pub(crate) struct Cpu;

impl SlotOps for Cpu {
    type V = u32;
    fn k(&mut self, value: u32) -> u32 {
        value
    }
    fn umin(&mut self, a: u32, b: u32) -> u32 {
        a.min(b)
    }
    fn add(&mut self, a: u32, b: u32) -> u32 {
        a.wrapping_add(b)
    }
    fn sub(&mut self, a: u32, b: u32) -> u32 {
        a.wrapping_sub(b)
    }
    fn mul(&mut self, a: u32, b: u32) -> u32 {
        a.wrapping_mul(b)
    }
}

/// The host slot for view index `index` under `layout`, without compares
/// or selects (only UMin and plain integer arithmetic, as the clamp before
/// it): a title index below `title_slots` reads its slot; one from
/// [`DYNAMIC_VIEW_BASE`] on, below it plus [`DYNAMIC_VIEWS`], reads that
/// dynamic slot; any other reads the null slot at `title_slots`.
pub(crate) fn view_slot<O: SlotOps>(o: &mut O, index: O::V, layout: &ViewLayout) -> O::V {
    let (base, dynamic) = (o.k(DYNAMIC_VIEW_BASE), o.k(DYNAMIC_VIEWS));
    // The dynamic slot's number, or DYNAMIC_VIEWS for anything else (an
    // index below the base wraps far above).
    let from_base = o.sub(index, base);
    let k = o.umin(from_base, dynamic);
    // 1 for a dynamic slot, 0 otherwise.
    let left = o.sub(dynamic, k);
    let one = o.k(1);
    let is_dynamic = o.umin(left, one);
    // The title's slot, or the null slot past the title part (a dynamic
    // index lies past it too, so it gives `title_slots`).
    let title = o.k(layout.title_slots);
    let own = o.umin(index, title);
    // A dynamic slot: `title_slots + 1 + k`.
    let step = o.add(k, one);
    let past = o.mul(is_dynamic, step);
    o.add(own, past)
}

pub(crate) struct Shader {
    pub m: Module,
    /// Test builds: the property words of each handle annotation, in order.
    #[cfg(test)]
    pub annotations: Vec<(u32, u32)>,
    /// Test builds: the name of each `dx.op` call made, in order.
    #[cfg(test)]
    pub ops: Vec<String>,
    /// Test builds: the block each of `ops` was made in.
    #[cfg(test)]
    pub op_blocks: Vec<usize>,
    pub t: Types,
    pub pixel: bool,
    pub inputs: Vec<SigElement>,
    pub outputs: Vec<SigElement>,
    /// A mesh shader's per-primitive outputs.
    pub prims: Vec<SigElement>,
    /// A mesh shader (`threads` is its thread-group size).
    pub mesh: Option<Mesh>,
    /// A geometry shader (the rectangle stage, `rect.rs`); `pixel` is false.
    pub geometry: Option<Geometry>,
    /// Dwords of user data the shader reads (0: no user-data buffer).
    pub user_data: u32,
    /// Immediate samplers, bound as `s0..` in [`SAMPLER_SPACE`].
    pub samplers: u32,
    /// Bit n: immediate sampler n is a comparison sampler.
    pub cmp_samplers: u64,
    /// Root CBVs read, by root parameter index, with their handles.
    pub root_cbvs: Vec<(u8, V)>,
    /// Root SRVs (raw buffers) read, likewise.
    pub root_srvs: Vec<(u8, V)>,
    /// Root UAVs (raw buffers) read or written, likewise.
    pub root_uavs: Vec<(u8, V)>,
    /// Root SRVs of ray tracing acceleration structures (`ray_query.rs`),
    /// likewise: `t<slot>` in [`ROOT_CBV_SPACE`], after the raw ones in
    /// the SRV list.
    pub root_rtas: Vec<(u8, V)>,
    pub flags: u64,
    /// Heap handles made with a non-uniform index.
    pub nonuniform_handles: u32,
    /// A compute shader with this thread-group size.
    pub threads: Option<[u32; 3]>,
    /// The wave size a compute shader requires (`WaveSize`).
    pub wave_size: Option<u32>,
    /// Thread-group shared memory, in dwords.
    pub lds_dwords: u32,
    lds: Option<V>,
    main: V,
    pub entry: usize,
    /// The view index layout heap handles are made with ([`view_layout`]
    /// when the shader is begun).
    pub view_layout: Option<ViewLayout>,
}

/// [`SlotOps`] emitted into `block` of a shader.
struct Emit<'a> {
    s: &'a mut Shader,
    block: usize,
}

impl SlotOps for Emit<'_> {
    type V = V;
    fn k(&mut self, value: u32) -> V {
        self.s.m.i32(value)
    }
    fn umin(&mut self, a: V, b: V) -> V {
        let i32t = self.s.t.i32;
        self.s.op(self.block, "binary.i32", Attr::ReadNone, i32t, 40, &[a, b])
    }
    fn add(&mut self, a: V, b: V) -> V {
        self.s.m.bin(self.block, Bin::Add, a, b)
    }
    fn sub(&mut self, a: V, b: V) -> V {
        self.s.m.bin(self.block, Bin::Sub, a, b)
    }
    fn mul(&mut self, a: V, b: V) -> V {
        self.s.m.bin(self.block, Bin::Mul, a, b)
    }
}

impl Shader {
    pub fn new(pixel: bool) -> Self {
        let mut m = Module::default();
        let void = m.void();
        let i1 = m.int(1);
        let i8 = m.int(8);
        let i32 = m.int(32);
        let f32 = m.float();
        let i8p = m.ptr(i8);
        let handle = m.named_struct("dx.types.Handle", vec![i8p]);
        let props = m.named_struct("dx.types.ResourceProperties", vec![i32, i32]);
        let bind = m.named_struct("dx.types.ResBind", vec![i32, i32, i32, i8]);
        let cbuf_ret = m.named_struct("dx.types.CBufRet.i32", vec![i32, i32, i32, i32]);
        let res_ret = m.named_struct("dx.types.ResRet.f32", vec![f32, f32, f32, f32, i32]);
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        let main = m.function("main", main_ty, None, true);
        let entry = m.new_block();
        Shader {
            m,
            #[cfg(test)]
            annotations: Vec::new(),
            #[cfg(test)]
            ops: Vec::new(),
            #[cfg(test)]
            op_blocks: Vec::new(),
            t: Types {
                void,
                i1,
                i32,
                f32,
                handle,
                props,
                bind,
                cbuf_ret,
                res_ret,
            },
            pixel,
            inputs: Vec::new(),
            outputs: Vec::new(),
            prims: Vec::new(),
            mesh: None,
            geometry: None,
            user_data: 0,
            samplers: 0,
            cmp_samplers: 0,
            root_cbvs: Vec::new(),
            root_srvs: Vec::new(),
            root_uavs: Vec::new(),
            root_rtas: Vec::new(),
            flags: 0,
            nonuniform_handles: 0,
            threads: None,
            wave_size: None,
            lds_dwords: 0,
            lds: None,
            main,
            entry,
            view_layout: view_layout(),
        }
    }

    /// The thread-group shared memory: `[lds_dwords x i32]` in address
    /// space 3.
    pub fn lds(&mut self) -> V {
        if let Some(g) = self.lds {
            return g;
        }
        let arr = self.m.array(self.lds_dwords, self.t.i32);
        let g = self.m.global("lds", arr, 3);
        self.lds = Some(g);
        g
    }

    /// Calls `dx.op.<name>` (class and overload) with `opcode` and `args`.
    pub fn op(
        &mut self,
        block: usize,
        name: &str,
        attr: Attr,
        ret: Ty,
        opcode: u32,
        args: &[V],
    ) -> V {
        #[cfg(test)]
        {
            self.ops.push(name.to_owned());
            self.op_blocks.push(block);
        }
        let mut params = vec![self.t.i32];
        params.extend(args.iter().map(|&a| self.m.type_of(a)));
        let fty = self.m.func_ty(ret, params);
        self.m.ptr(fty);
        let f = self
            .m
            .function(&format!("dx.op.{name}"), fty, Some(attr), false);
        let mut all = vec![self.m.i32(opcode)];
        all.extend(args);
        self.m.call(block, f, all)
    }

    /// The handle of the user-data constant buffer, made in the entry block.
    pub fn user_data_handle(&mut self) -> V {
        let bind = [
            self.m.i32(0),
            self.m.i32(0),
            self.m.i32(USER_DATA_SPACE),
            self.m.i8(2), // CBV
        ];
        let bind = self.m.aggregate(self.t.bind, &bind);
        let block = self.entry;
        let (i, f) = (self.m.i32(0), self.m.bool(false));
        let h = self.op(
            block,
            "createHandleFromBinding",
            Attr::ReadNone,
            self.t.handle,
            217,
            &[bind, i, f],
        );
        // The size is known in `finish`, which fixes this placeholder.
        self.annotate(block, h, 13, u32::MAX)
    }

    /// The handle of the root CBV of root parameter `slot`, made in the
    /// entry block.
    pub fn root_cbv_handle(&mut self, slot: u8) -> V {
        if let Some(&(_, h)) = self.root_cbvs.iter().find(|r| r.0 == slot) {
            return h;
        }
        let r = self.m.i32(u32::from(slot));
        let bind = [r, r, self.m.i32(ROOT_CBV_SPACE), self.m.i8(2)];
        let bind = self.m.aggregate(self.t.bind, &bind);
        let f = self.m.bool(false);
        let block = self.entry;
        let h = self.op(
            block,
            "createHandleFromBinding",
            Attr::ReadNone,
            self.t.handle,
            217,
            &[bind, r, f],
        );
        let h = self.annotate(block, h, 13, 65536);
        self.root_cbvs.push((slot, h));
        h
    }

    /// The handle of the root SRV (a raw buffer) of root parameter `slot`.
    pub fn root_srv_handle(&mut self, slot: u8) -> V {
        if let Some(&(_, h)) = self.root_srvs.iter().find(|r| r.0 == slot) {
            return h;
        }
        let r = self.m.i32(u32::from(slot));
        let bind = [r, r, self.m.i32(ROOT_CBV_SPACE), self.m.i8(0)];
        let bind = self.m.aggregate(self.t.bind, &bind);
        let f = self.m.bool(false);
        let block = self.entry;
        let h = self.op(
            block,
            "createHandleFromBinding",
            Attr::ReadNone,
            self.t.handle,
            217,
            &[bind, r, f],
        );
        let h = self.annotate(block, h, 11, 0);
        self.flags |= flags::RAW_BUFFERS;
        self.root_srvs.push((slot, h));
        h
    }

    /// The handle of the root UAV (a raw buffer) of root parameter `slot`:
    /// `u<slot>` in [`ROOT_CBV_SPACE`].
    pub fn root_uav_handle(&mut self, slot: u8) -> V {
        if let Some(&(_, h)) = self.root_uavs.iter().find(|r| r.0 == slot) {
            return h;
        }
        let r = self.m.i32(u32::from(slot));
        let bind = [r, r, self.m.i32(ROOT_CBV_SPACE), self.m.i8(1)];
        let bind = self.m.aggregate(self.t.bind, &bind);
        let f = self.m.bool(false);
        let block = self.entry;
        let h = self.op(
            block,
            "createHandleFromBinding",
            Attr::ReadNone,
            self.t.handle,
            217,
            &[bind, r, f],
        );
        let h = self.annotate(block, h, 11 | 0x1000, 0);
        self.flags |= flags::RAW_BUFFERS;
        self.root_uavs.push((slot, h));
        h
    }

    /// The handle of the root SRV of root parameter `slot` that is a ray
    /// tracing acceleration structure (a top level, for `TraceRayInline`):
    /// `t<slot>` in [`ROOT_CBV_SPACE`], made in the entry block. The host
    /// binds the structure's GPU address as a root SRV.
    pub fn root_rtas_handle(&mut self, slot: u8) -> V {
        if let Some(&(_, h)) = self.root_rtas.iter().find(|r| r.0 == slot) {
            return h;
        }
        debug_assert!(self.root_srvs.iter().all(|r| r.0 != slot), "t{slot} is a raw SRV");
        let r = self.m.i32(u32::from(slot));
        let bind = [r, r, self.m.i32(ROOT_CBV_SPACE), self.m.i8(0)];
        let bind = self.m.aggregate(self.t.bind, &bind);
        let f = self.m.bool(false);
        let block = self.entry;
        let h = self.op(
            block,
            "createHandleFromBinding",
            Attr::ReadNone,
            self.t.handle,
            217,
            &[bind, r, f],
        );
        let (kind, props) = super::ray_query::RTAS_PROPS;
        let h = self.annotate(block, h, kind, props);
        self.root_rtas.push((slot, h));
        h
    }

    /// The handle of immediate sampler `n` (a comparison sampler when its
    /// bit in `cmp_samplers` is set).
    pub fn sampler_handle(&mut self, block: usize, n: u32) -> V {
        let bind = [
            self.m.i32(n),
            self.m.i32(n),
            self.m.i32(SAMPLER_SPACE),
            self.m.i8(3), // sampler
        ];
        let bind = self.m.aggregate(self.t.bind, &bind);
        let (i, f) = (self.m.i32(n), self.m.bool(false));
        let h = self.op(
            block,
            "createHandleFromBinding",
            Attr::ReadNone,
            self.t.handle,
            217,
            &[bind, i, f],
        );
        let cmp = if self.cmp_samplers >> n & 1 != 0 {
            0x8000
        } else {
            0
        };
        self.annotate(block, h, 14 | cmp, 0)
    }

    pub fn annotate(&mut self, block: usize, h: V, props0: u32, props1: u32) -> V {
        #[cfg(test)]
        self.annotations.push((props0, props1));
        let p = [self.m.i32(props0), self.m.i32(props1)];
        let p = self.m.aggregate(self.t.props, &p);
        self.op(
            block,
            "annotateHandle",
            Attr::ReadNone,
            self.t.handle,
            216,
            &[h, p],
        )
    }

    /// The dword of the table of view kinds for view index `index`
    /// ([`view_kind_word`]), computed in `block`.
    pub fn view_kind_index(&mut self, block: usize, index: V) -> V {
        let v = view_slot(&mut Emit { s: self, block }, index, &VIEW_KINDS_LAYOUT);
        self.m.tag(v, super::bitcode::Tag::Clamp);
        v
    }

    /// A descriptor heap handle, annotated with `props`; `nonuniform` when
    /// the index may differ between lanes (`NonUniformResourceIndex`).
    pub fn heap_handle(
        &mut self,
        block: usize,
        index: V,
        sampler: bool,
        nonuniform: bool,
        props: (u32, u32),
    ) -> V {
        // a view index past the host heap (`set_view_heap_limit`) reads its null slot instead
        let limit = view_heap_limit();
        // (as `dx.op.binary` UMin: a compare and select emitted here made the bitcode invalid)
        let layout = if sampler { None } else { self.view_layout };
        let index = if let Some(layout) = layout {
            // The title's view indices apart from the dynamic slots.
            let v = view_slot(&mut Emit { s: self, block }, index, &layout);
            self.m.tag(v, super::bitcode::Tag::Clamp);
            v
        } else if !sampler && limit != 0 {
            let null = self.m.i32(limit);
            let i32t = self.t.i32;
            let v = self.op(block, "binary.i32", Attr::ReadNone, i32t, 40, &[index, null]);
            self.m.tag(v, super::bitcode::Tag::Clamp);
            v
        } else if sampler {
            // A sampler heap has at most 2,048 samplers on any host: an
            // index past that (a number read from memory the host has not
            // got yet) stays inside the largest heap there is.
            // shortcut: not the bound heap's own count, which a title
            // heap smaller than 2,048 would need.
            let last = self.m.i32(2047);
            let i32t = self.t.i32;
            let v = self.op(block, "binary.i32", Attr::ReadNone, i32t, 40, &[index, last]);
            self.m.tag(v, super::bitcode::Tag::Clamp);
            v
        } else {
            index
        };
        self.flags |= if sampler {
            flags::SAMPLER_HEAP
        } else {
            flags::RESOURCE_HEAP
        };
        self.nonuniform_handles += u32::from(nonuniform);
        let (s, n) = (self.m.bool(sampler), self.m.bool(nonuniform));
        let h = self.op(
            block,
            "createHandleFromHeap",
            Attr::ReadNone,
            self.t.handle,
            218,
            &[index, s, n],
        );
        self.annotate(block, h, props.0, props.1)
    }

    /// The finished container.
    pub fn finish(mut self) -> Vec<u8> {
        let ud_size = (self.user_data * 4).next_multiple_of(16);
        self.fix_user_data_size(ud_size);
        // The clean-up, before anything is declared about the code: a
        // feature whose last use it removed must not be declared (the
        // validator compares the flags with what the code uses).
        let passes = super::shader_opt() & super::bitcode::opt::MODULE;
        if passes != 0 {
            self.m.optimise(passes);
            let used = self.m.usage();
            for (flag, used) in [
                (flags::WAVE_OPS, used.wave_ops),
                (flags::INT64, used.int64),
                (flags::TYPED_UAV_LOADS, used.typed_uav_loads),
                (flags::RESOURCE_HEAP, used.heap_views),
                (flags::SAMPLER_HEAP, used.heap_samplers),
                (flags::ATOMIC_TYPED64 | flags::ATOMIC_HEAP64, used.atomic64),
            ] {
                if !used {
                    self.flags &= !flag;
                }
            }
        }
        let mut resources = None;
        let mut bindings = Vec::new();
        let i32c = |s: &mut Self, v: u32| {
            let c = s.m.i32(v);
            s.m.md_value(c)
        };
        if self.user_data > 0
            || self.samplers > 0
            || !self.root_cbvs.is_empty()
            || !self.root_srvs.is_empty()
            || !self.root_uavs.is_empty()
            || !self.root_rtas.is_empty()
        {
            let empty = self.m.md_str("");
            let mut cbvs = None;
            let mut cbv_list = Vec::new();
            if self.user_data > 0 {
                let arr = self.m.array(self.user_data.next_multiple_of(4), self.t.i32);
                let ty = self.m.named_struct("UserData", vec![arr]);
                let p = self.m.ptr(ty);
                let u = self.m.undef(p);
                let ops = vec![
                    Some(i32c(&mut self, 0)),
                    Some(self.m.md_value(u)),
                    Some(empty),
                    Some(i32c(&mut self, USER_DATA_SPACE)),
                    Some(i32c(&mut self, 0)),
                    Some(i32c(&mut self, 1)),
                    Some(i32c(&mut self, ud_size)),
                    None,
                ];
                cbv_list.push(Some(self.m.md_node(ops)));
                bindings.push(Binding {
                    kind: 2,
                    space: USER_DATA_SPACE,
                    register: 0,
                    dxil_kind: 13,
                });
            }
            let blob = self.m.array(16384, self.t.i32);
            let ty = self.m.named_struct("RootCbv", vec![blob]);
            let p = self.m.ptr(ty);
            let u = self.m.undef(p);
            for (slot, _) in self.root_cbvs.clone() {
                let ops = vec![
                    Some(i32c(&mut self, cbv_list.len() as u32)),
                    Some(self.m.md_value(u)),
                    Some(empty),
                    Some(i32c(&mut self, ROOT_CBV_SPACE)),
                    Some(i32c(&mut self, u32::from(slot))),
                    Some(i32c(&mut self, 1)),
                    Some(i32c(&mut self, 65536)),
                    None,
                ];
                cbv_list.push(Some(self.m.md_node(ops)));
                bindings.push(Binding {
                    kind: 2,
                    space: ROOT_CBV_SPACE,
                    register: u32::from(slot),
                    dxil_kind: 13,
                });
            }
            if !cbv_list.is_empty() {
                cbvs = Some(self.m.md_node(cbv_list));
            }
            let mut srvs = None;
            let mut list = Vec::new();
            if !self.root_srvs.is_empty() {
                let ty = self
                    .m
                    .named_struct("struct.ByteAddressBuffer", vec![self.t.i32]);
                let p = self.m.ptr(ty);
                let u = self.m.undef(p);
                for (n, (slot, _)) in self.root_srvs.clone().into_iter().enumerate() {
                    let ops = vec![
                        Some(i32c(&mut self, n as u32)),
                        Some(self.m.md_value(u)),
                        Some(empty),
                        Some(i32c(&mut self, ROOT_CBV_SPACE)),
                        Some(i32c(&mut self, u32::from(slot))),
                        Some(i32c(&mut self, 1)),
                        Some(i32c(&mut self, 11)),
                        Some(i32c(&mut self, 0)),
                        None,
                    ];
                    list.push(Some(self.m.md_node(ops)));
                    bindings.push(Binding {
                        kind: 4,
                        space: ROOT_CBV_SPACE,
                        register: u32::from(slot),
                        dxil_kind: 11,
                    });
                }
            }
            if !self.root_rtas.is_empty() {
                // Id, variable, name, space, lower bound, range size, shape
                // (16: acceleration structure), sample count, no extra
                // properties; PSV0 calls it a typed SRV (3), as DXC does.
                let ty = self
                    .m
                    .named_struct("struct.RaytracingAccelerationStructure", vec![self.t.i32]);
                let p = self.m.ptr(ty);
                let u = self.m.undef(p);
                let kind = super::ray_query::RTAS_KIND;
                for (slot, _) in self.root_rtas.clone() {
                    let ops = vec![
                        Some(i32c(&mut self, list.len() as u32)),
                        Some(self.m.md_value(u)),
                        Some(empty),
                        Some(i32c(&mut self, ROOT_CBV_SPACE)),
                        Some(i32c(&mut self, u32::from(slot))),
                        Some(i32c(&mut self, 1)),
                        Some(i32c(&mut self, kind)),
                        Some(i32c(&mut self, 0)),
                        None,
                    ];
                    list.push(Some(self.m.md_node(ops)));
                    bindings.push(Binding {
                        kind: 3,
                        space: ROOT_CBV_SPACE,
                        register: u32::from(slot),
                        dxil_kind: kind,
                    });
                }
            }
            if !list.is_empty() {
                srvs = Some(self.m.md_node(list));
            }
            let mut uavs = None;
            if !self.root_uavs.is_empty() {
                let ty = self
                    .m
                    .named_struct("struct.RWByteAddressBuffer", vec![self.t.i32]);
                let p = self.m.ptr(ty);
                let u = self.m.undef(p);
                let no = self.m.bool(false);
                let no = self.m.md_value(no);
                let mut list = Vec::new();
                for (n, (slot, _)) in self.root_uavs.clone().into_iter().enumerate() {
                    // Id, variable, name, space, lower bound, range size,
                    // shape (11: raw buffer), globally coherent, counter,
                    // rasterizer ordered, no extra properties.
                    let ops = vec![
                        Some(i32c(&mut self, n as u32)),
                        Some(self.m.md_value(u)),
                        Some(empty),
                        Some(i32c(&mut self, ROOT_CBV_SPACE)),
                        Some(i32c(&mut self, u32::from(slot))),
                        Some(i32c(&mut self, 1)),
                        Some(i32c(&mut self, 11)),
                        Some(no),
                        Some(no),
                        Some(no),
                        None,
                    ];
                    list.push(Some(self.m.md_node(ops)));
                    bindings.push(Binding {
                        kind: 7,
                        space: ROOT_CBV_SPACE,
                        register: u32::from(slot),
                        dxil_kind: 11,
                    });
                }
                uavs = Some(self.m.md_node(list));
            }
            let mut samplers = None;
            if self.samplers > 0 {
                let ty = self.m.named_struct("struct.SamplerState", vec![self.t.i32]);
                let p = self.m.ptr(ty);
                let u = self.m.undef(p);
                let mut list = Vec::new();
                for n in 0..self.samplers {
                    let kind = (self.cmp_samplers >> n & 1) as u32;
                    let ops = vec![
                        Some(i32c(&mut self, n)),
                        Some(self.m.md_value(u)),
                        Some(empty),
                        Some(i32c(&mut self, SAMPLER_SPACE)),
                        Some(i32c(&mut self, n)),
                        Some(i32c(&mut self, 1)),
                        // Sampler kind: 1 comparison.
                        Some(i32c(&mut self, kind)),
                        None,
                    ];
                    list.push(Some(self.m.md_node(ops)));
                    bindings.push(Binding {
                        kind: 1,
                        space: SAMPLER_SPACE,
                        register: n,
                        dxil_kind: 14,
                    });
                }
                samplers = Some(self.m.md_node(list));
            }
            resources = Some(self.m.md_node(vec![srvs, uavs, cbvs, samplers]));
            // PSV0 lists them as the module does: CBVs, samplers, SRVs, UAVs.
            bindings.sort_by_key(|b| match b.kind {
                2 => 0,
                1 => 1,
                7 => 3,
                _ => 2,
            });
        }
        if let Some(r) = resources {
            self.m.named_md("dx.resources", vec![r]);
        }

        let graphics = self.threads.is_none() || self.mesh.is_some();
        if graphics {
            // shortcut: every output is declared to depend on every input; the
            // exact sets need a dependence pass. Drivers read this state.
            let scalars = |els: &[SigElement]| {
                els.iter()
                    .filter_map(|e| e.row.map(|r| r * 4 + u32::from(e.col + e.cols)))
                    .max()
                    .unwrap_or(0)
            };
            let (ni, no) = (scalars(&self.inputs), scalars(&self.outputs));
            let mut view = vec![ni, no];
            // Mesh shaders have no inputs: then the primitive outputs' count.
            if self.mesh.is_some() {
                view.push(scalars(&self.prims));
            }
            for _ in 0..ni {
                for k in 0..no.div_ceil(32) {
                    let bits = (no - 32 * k).min(32);
                    view.push(if bits == 32 {
                        u32::MAX
                    } else {
                        (1 << bits) - 1
                    });
                }
            }
            // A geometry shader lists four streams: the other three have
            // no outputs.
            if self.geometry.is_some() {
                view.extend([0, 0, 0]);
            }
            let arr = self.m.array(view.len() as u32, self.t.i32);
            let elems: Vec<V> = view.iter().map(|&v| self.m.i32(v)).collect();
            let arr = self.m.aggregate(arr, &elems);
            let arr = self.m.md_value(arr);
            let view_node = self.m.md_node(vec![Some(arr)]);
            self.m.named_md("dx.viewIdState", vec![view_node]);
        }

        let sigs = if graphics {
            let ins = self.signature_md(self.inputs.clone());
            let outs = self.signature_md(self.outputs.clone());
            let prims = self.signature_md(self.prims.clone());
            Some(self.m.md_node(vec![ins, outs, prims]))
        } else {
            None
        };
        // A pixel shader with an SV_StencilRef output (as DXC collects it).
        if self.pixel && self.outputs.iter().any(|o| o.kind == 20) {
            self.flags |= flags::STENCIL_REF;
        }
        // Entry properties: shader flags (tag 0), geometry state (1),
        // thread-group size (4), wave size (11).
        let mut props = Vec::new();
        if self.flags != 0 {
            props.push(i32c(&mut self, 0));
            let i64t = self.m.int(64);
            let f = self.m.int_const(i64t, self.flags as i64);
            props.push(self.m.md_value(f));
        }
        if let Some(g) = self.geometry {
            // Input primitive (3: triangles), maximum vertices, stream
            // mask, output topology (5: triangle strips), instances.
            props.push(i32c(&mut self, 1));
            let state = [3, g.max_vertices, 1, 5, 1].map(|n| Some(i32c(&mut self, n)));
            props.push(self.m.md_node(state.to_vec()));
        }
        if let Some(threads) = self.threads {
            let t = threads.map(|n| Some(i32c(&mut self, n)));
            let t = self.m.md_node(t.to_vec());
            match self.mesh {
                // Mesh state (tag 9): threads, maximum vertices and
                // primitives, topology, payload bytes.
                Some(mesh) => {
                    props.push(i32c(&mut self, 9));
                    let state = [
                        mesh.max_vertices,
                        mesh.max_primitives,
                        mesh.topology.into(),
                        0,
                    ]
                    .map(|n| Some(i32c(&mut self, n)));
                    let mut node = vec![Some(t)];
                    node.extend(state);
                    props.push(self.m.md_node(node));
                }
                None => {
                    props.push(i32c(&mut self, 4));
                    props.push(t);
                }
            }
        }
        if let Some(n) = self.wave_size {
            props.push(i32c(&mut self, 11));
            let n = Some(i32c(&mut self, n));
            props.push(self.m.md_node(vec![n]));
        }
        let props =
            (!props.is_empty()).then(|| self.m.md_node(props.into_iter().map(Some).collect()));
        let main = self.m.md_value(self.main);
        let name = self.m.md_str("main");
        let entry = self
            .m
            .md_node(vec![Some(main), Some(name), sigs, resources, props]);

        let ident = self.m.md_str("victory");
        let ident = self.m.md_node(vec![Some(ident)]);
        self.m.named_md("llvm.ident", vec![ident]);
        let one = i32c(&mut self, 1);
        let six = i32c(&mut self, 6);
        let version = self.m.md_node(vec![Some(one), Some(six)]);
        self.m.named_md("dx.version", vec![version]);
        self.m.named_md("dx.valver", vec![version]);
        // Program kinds: 0 pixel, 1 vertex, 2 geometry, 5 compute, 13 mesh.
        let (name, kind) = match (self.threads, self.pixel) {
            _ if self.mesh.is_some() => ("ms", 13u32),
            _ if self.geometry.is_some() => ("gs", 2),
            (Some(_), _) => ("cs", 5u32),
            (None, true) => ("ps", 0),
            (None, false) => ("vs", 1),
        };
        let name = self.m.md_str(name);
        let sm = self.m.md_node(vec![Some(name), Some(six), Some(six)]);
        self.m.named_md("dx.shaderModel", vec![sm]);
        self.m.named_md("dx.entryPoints", vec![entry]);

        // One latch per loop, as the host's translation needs (`loops.rs`);
        // after the clean-up, which may change blocks.
        let latches = self.m.single_latches();
        // Debugging: `VICTORY_CFG_DUMP=1` prints each shader's blocks, their
        // successors and back edges (with `victory translate`).
        static DUMP: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *DUMP.get_or_init(|| std::env::var_os("VICTORY_CFG_DUMP").is_some()) {
            eprintln!("CFG {latches:?}\n{}", self.m.cfg_text());
        }
        let bitcode = self.m.write();
        super::bitcode::census::note(&self.m, &bitcode);
        let mut dxil = Vec::with_capacity(24 + bitcode.len());
        dxil.extend((kind << 16 | 0x66).to_le_bytes());
        dxil.extend((((24 + bitcode.len()) / 4) as u32).to_le_bytes());
        dxil.extend(b"DXIL");
        dxil.extend(0x106u32.to_le_bytes());
        dxil.extend(16u32.to_le_bytes());
        dxil.extend((bitcode.len() as u32).to_le_bytes());
        dxil.extend(&bitcode);

        let mut features = 0u64;
        if self.flags & flags::DOUBLES != 0 {
            features |= 0x1;
        }
        if self.flags & flags::STENCIL_REF != 0 {
            features |= 0x200;
        }
        if self.flags & flags::TYPED_UAV_LOADS != 0 {
            features |= 0x800;
        }
        if self.flags & flags::WAVE_OPS != 0 {
            features |= 0x4000;
        }
        if self.flags & flags::INT64 != 0 {
            features |= 0x8000;
        }
        if self.flags & flags::BARYCENTRICS != 0 {
            features |= 0x2_0000;
        }
        if self.flags & flags::RAYTRACING_TIER_1_1 != 0 {
            features |= 0x10_0000;
        }
        if self.flags & flags::RESOURCE_HEAP != 0 {
            features |= 0x200_0000;
        }
        if self.flags & flags::SAMPLER_HEAP != 0 {
            features |= 0x400_0000;
        }
        if self.flags & flags::ATOMIC_TYPED64 != 0 {
            features |= 0x40_0000;
        }
        if self.flags & flags::ATOMIC_HEAP64 != 0 {
            features |= 0x1000_0000;
        }
        let sfi0 = features.to_le_bytes();
        let isg1 = container::signature(&self.inputs, true);
        let osg1 = container::signature(&self.outputs, false);
        let flag = if self.pixel {
            self.outputs.iter().any(|o| (17..=19).contains(&o.kind))
        } else {
            self.outputs.iter().any(|o| o.kind == 3)
        };
        let psv0 = container::psv(&Psv {
            stage: kind as u8,
            flag: flag && self.threads.is_none(),
            inputs: &self.inputs,
            outputs: &self.outputs,
            prims: &self.prims,
            mesh: self.mesh.map(|m| (m, self.lds_dwords * 4)),
            geometry: self.geometry.map(|g| g.max_vertices),
            bindings: &bindings,
            threads: self.threads.unwrap_or_default(),
            wave_size: self.wave_size,
        });
        let hash = [0u8; 20];
        let psg1 = container::signature(&self.prims, false);
        let mut parts: Vec<(&[u8; 4], &[u8])> =
            vec![(b"SFI0", &sfi0), (b"ISG1", &isg1), (b"OSG1", &osg1)];
        if self.mesh.is_some() {
            parts.push((b"PSG1", &psg1));
        }
        parts.extend([(b"PSV0", &psv0[..]), (b"HASH", &hash), (b"DXIL", &dxil)]);
        container::build(&parts)
    }

    /// The user-data buffer's annotation carries its size, known only now.
    fn fix_user_data_size(&mut self, size: u32) {
        let old = [self.m.i32(13), self.m.i32(u32::MAX)];
        let old = self.m.aggregate(self.t.props, &old);
        let new = [self.m.i32(13), self.m.i32(size)];
        let new = self.m.aggregate(self.t.props, &new);
        self.m.replace_const(old, new);
    }

    fn signature_md(&mut self, elements: Vec<SigElement>) -> Option<Md> {
        if elements.is_empty() {
            return None;
        }
        let mut list = Vec::new();
        for (id, e) in elements.iter().enumerate() {
            let c32 = |s: &mut Self, v: u32| {
                let c = s.m.i32(v);
                Some(s.m.md_value(c))
            };
            let c8 = |s: &mut Self, v: u8| {
                let c = s.m.i8(v);
                Some(s.m.md_value(c))
            };
            let idx = c32(self, e.index);
            let indices = Some(self.m.md_node(vec![idx]));
            let usage = if e.usage != 0 {
                let (tag, mask) = (c32(self, 3), c32(self, u32::from(e.usage)));
                Some(self.m.md_node(vec![tag, mask]))
            } else {
                None
            };
            let ops = vec![
                c32(self, id as u32),
                Some(self.m.md_str(&e.name)),
                c8(self, e.comp),
                c8(self, e.kind),
                indices,
                c8(self, e.interp),
                c32(self, 1),
                c8(self, e.cols),
                c32(self, e.row.unwrap_or(u32::MAX)),
                c8(self, if e.row.is_some() { e.col } else { u8::MAX }),
                usage,
            ];
            list.push(Some(self.m.md_node(ops)));
        }
        Some(self.m.md_node(list))
    }
}

#[cfg(test)]
mod view_layout_tests {
    use super::*;

    /// NVIDIA's host view heap: 1,000,000 slots.
    fn nvidia() -> ViewLayout {
        ViewLayout::new(999_999).unwrap()
    }

    #[test]
    fn the_dynamic_slots_end_at_the_null_slot_after_a_null_title_slot() {
        let l = nvidia();
        assert_eq!((l.title_slots, l.first_dynamic, l.null), (737_854, 737_855, 999_999));
        assert_eq!(l.first_dynamic + DYNAMIC_VIEWS, l.null);
        // Too small for the dynamic slots and two null slots.
        assert_eq!(ViewLayout::new(DYNAMIC_VIEWS), None);
        assert!(ViewLayout::new(DYNAMIC_VIEWS + 1).is_some());
        // The largest host heap (AMD) leaves the title's 1,245,184 views theirs.
        assert!(ViewLayout::new((1 << 21) - 1).unwrap().title_slots > 1_245_184);
    }

    #[test]
    fn title_indices_past_the_title_part_read_the_null_slot_not_a_dynamic_one() {
        let l = nvidia();
        for i in [0, 1, 12_243, 737_853] {
            assert_eq!(l.host_slot(i), i);
        }
        // The title indices that read the dynamic slots before (737,855 to
        // 999,998 on NVIDIA), the null slot, past the heap, and garbage.
        for i in [737_854, 737_855, 737_864, 999_998, 999_999, 1_000_000, 1_245_178, 16_777_088, u32::MAX] {
            assert_eq!(l.host_slot(i), l.title_slots, "{i}");
        }
        // Just around the dynamic window.
        assert_eq!(l.host_slot(DYNAMIC_VIEW_BASE - 1), l.title_slots);
        assert_eq!(l.host_slot(DYNAMIC_VIEW_BASE + DYNAMIC_VIEWS), l.title_slots);
        assert_eq!(l.host_slot(u32::MAX - DYNAMIC_VIEW_BASE), l.title_slots);
    }

    #[test]
    fn the_dynamic_slots_are_reached_from_their_shader_indices() {
        let l = nvidia();
        for k in [0, 1, 100, DYNAMIC_VIEWS - 1] {
            let slot = l.first_dynamic + k;
            let index = l.shader_index(slot);
            assert_eq!(index, DYNAMIC_VIEW_BASE + k);
            assert_eq!(l.host_slot(index), slot);
            // As a table's byte offset plus an entry's: still in 32 bits.
            let bytes = index.checked_mul(32).unwrap().checked_add(31).unwrap();
            assert_eq!(l.host_slot(bytes >> 5), slot);
        }
        // Title slots (and the null slots) are given as they are.
        for slot in [0, 5, l.title_slots, l.null] {
            assert_eq!(l.shader_index(slot), slot);
        }
        // Every host slot a shader can reach lies in the heap.
        for i in [0, 737_853, 737_854, DYNAMIC_VIEW_BASE, DYNAMIC_VIEW_BASE + DYNAMIC_VIEWS - 1, u32::MAX] {
            assert!(l.host_slot(i) < l.null, "{i}");
        }
    }

    #[test]
    fn a_heap_handle_with_the_layout_is_three_umins_and_no_compare() {
        let mut s = Shader::new(true);
        s.view_layout = Some(nvidia());
        let b = s.entry;
        let i32t = s.t.i32;
        let iu = s.m.undef(i32t);
        let args = [s.m.i32(0), s.m.i32(0), s.m.i8(0), iu];
        let index = s.op(b, "loadInput.i32", Attr::ReadNone, i32t, 4, &args);
        s.ops.clear();
        s.heap_handle(b, index, false, false, (11, 0));
        assert_eq!(s.ops, ["binary.i32", "binary.i32", "binary.i32", "createHandleFromHeap", "annotateHandle"]);
        // Samplers keep their clamp.
        s.ops.clear();
        s.heap_handle(b, index, true, false, (14, 0));
        assert_eq!(s.ops, ["binary.i32", "createHandleFromHeap", "annotateHandle"]);
    }

    /// `VICTORY_D16_VIEW_KIND=1`: the table of view kinds has a dword per
    /// dynamic slot past the title's, which a dynamic slot's shader index
    /// reaches (a table made afresh there is read with its views' kinds);
    /// title indices read their own dword as the strides do, and anything
    /// else the last title dword, which no slot writes.
    #[test]
    fn dynamic_slots_read_their_own_view_kind_words() {
        assert_eq!(VIEW_KINDS_COUNT, SLOT_STRIDES_COUNT + DYNAMIC_VIEWS);
        let last = SLOT_STRIDES_COUNT - 1;
        for i in [0, 1, 737_853, 1_245_183, last - 1] {
            assert_eq!(view_kind_word(i), i);
        }
        for i in [last, SLOT_STRIDES_COUNT, DYNAMIC_VIEW_BASE - 1, DYNAMIC_VIEW_BASE + DYNAMIC_VIEWS, u32::MAX] {
            assert_eq!(view_kind_word(i), last, "{i}");
        }
        let l = nvidia();
        for k in [0, 1, 100, DYNAMIC_VIEWS - 1] {
            let index = l.shader_index(l.first_dynamic + k);
            assert_eq!(view_kind_word(index), SLOT_STRIDES_COUNT + k);
            // An entry of a table there, by its byte offset.
            assert_eq!(view_kind_word((index * 32 + 31) >> 5), SLOT_STRIDES_COUNT + k);
        }
        // Every dword a shader can read lies in the table.
        for i in [0, last, DYNAMIC_VIEW_BASE, DYNAMIC_VIEW_BASE + DYNAMIC_VIEWS - 1, u32::MAX] {
            assert!(view_kind_word(i) < VIEW_KINDS_COUNT, "{i}");
        }
    }

    #[test]
    fn the_view_kind_index_is_three_umins_and_no_compare() {
        let mut s = Shader::new(false);
        let b = s.entry;
        let i32t = s.t.i32;
        let iu = s.m.undef(i32t);
        let args = [s.m.i32(0), s.m.i32(0), s.m.i8(0), iu];
        let index = s.op(b, "loadInput.i32", Attr::ReadNone, i32t, 4, &args);
        s.ops.clear();
        s.view_kind_index(b, index);
        assert_eq!(s.ops, ["binary.i32", "binary.i32", "binary.i32"]);
    }
}
