//! Descriptor heaps: zeroed memory, with handles that are plain addresses
//! (CPU and GPU alike, as on the console).
//!
//! Descriptor sizes: views 32 bytes and samplers 16, the size of RDNA 2's
//! image and sampler descriptors, so a title that copies descriptors itself
//! moves whole ones. Render target and depth views are ours alone; 128 bytes
//! leaves room for whatever stride a title assumes.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use crate::object::{self, DESCRIPTOR_HEAP, E_INVALIDARG, HRESULT, Iid, Object, Table, This, guid};
use crate::resource::{Memory, PAGEABLE_IIDS};

pub(crate) mod host;

const HEAP_IIDS: [Iid; 4] = [
    guid(
        0x8efb471d,
        0x616c,
        0x4f49,
        [0x90, 0xf7, 0x12, 0x7b, 0xb7, 0x63, 0xfa, 0x51],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct HeapDesc {
    kind: u32,
    count: u32,
    flags: u32,
    nodes: u32,
}

/// Newer titles (the title) pass the description followed by
/// memory of their own for the descriptors: an address and its size in
/// bytes, or a null address to have the heap allocate (inferred from the
/// title's call sites; older titles pass the plain description).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct Placement {
    address: u64,
    size: u64,
}

#[repr(C)]
pub(crate) struct Heap {
    object: Object,
    desc: HeapDesc,
    /// The first descriptor: in `memory`, or in the title's own memory.
    pub(crate) start: u64,
    memory: Option<Memory>,
    /// Shader-visible view and sampler heaps get a host heap with the same
    /// descriptor order when a draw first uses them (decision 0007, step
    /// 3); slots written before wait in `pending`.
    host: std::sync::OnceLock<Option<host::HostHeap>>,
    pending: std::sync::Mutex<Vec<u32>>,
}

pub(crate) fn heap<'a>(this: This) -> &'a Heap {
    // SAFETY: called from descriptor heap methods only.
    unsafe { &*this.cast::<Heap>() }
}

impl Heap {
    /// Whether this is a sampler heap.
    pub(crate) fn samplers(&self) -> bool {
        self.desc.kind == SAMPLERS
    }

    /// The host heap, made on first use from what the title wrote so far.
    /// Made late because a host view heap the size of the title's
    /// costs over 100 MB of commit, which its boot needs for its page pool.
    pub(crate) fn host(&self) -> Option<&host::HostHeap> {
        if let Some(h) = self.host.get() {
            return h.as_ref();
        }
        if self.desc.flags & SHADER_VISIBLE == 0 || !matches!(self.desc.kind, VIEWS_KIND | SAMPLERS)
        {
            return None;
        }
        let mut pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        // A recorder can take the fast path as soon as the OnceLock is
        // initialized. Publish only after replaying the queued writes.
        self.host
            .get_or_init(|| {
                let step = u64::from(increment(self.desc.kind)?);
                let h = host::HostHeap::new(self.samplers(), self.desc.count)?;
                for i in pending.drain(..) {
                    h.mirror(i, self.start + u64::from(i) * step, false);
                }
                Some(h)
            })
            .as_ref()
    }

    /// The title's descriptors in this heap.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn count(&self) -> u32 {
        self.desc.count
    }

    /// The handle of descriptor `index` of this heap.
    pub(crate) fn handle(&self, index: u32) -> Option<u64> {
        let step = u64::from(increment(self.desc.kind)?);
        (index < self.desc.count).then(|| self.start + u64::from(index) * step)
    }

    /// The descriptor index of `handle` in this heap, if it lies in it.
    pub(crate) fn index(&self, handle: u64) -> Option<u32> {
        let step = u64::from(increment(self.desc.kind)?);
        let at = handle.checked_sub(self.start)?;
        let index = at / step;
        (index < u64::from(self.desc.count)).then_some(index as u32)
    }
}

const VIEWS_KIND: u32 = 0;
const SAMPLERS: u32 = 1;
const SHADER_VISIBLE: u32 = 1;

/// Shader-visible heaps by address range, for mirroring descriptor writes:
/// start, end, heap.
static SHADER_HEAPS: std::sync::Mutex<Vec<(u64, u64, usize)>> = std::sync::Mutex::new(Vec::new());

/// The shader-visible heap holding `handle`, and the descriptor's index.
fn shader_slot<'a>(handle: u64) -> Option<(&'a Heap, u32)> {
    let heaps = SHADER_HEAPS.lock().unwrap_or_else(|e| e.into_inner());
    let &(_, _, at) = heaps
        .iter()
        .find(|&&(start, end, _)| (start..end).contains(&handle))?;
    // SAFETY: registered heaps are live (removed when dropped).
    let heap = unsafe { &*(at as *const Heap) };
    Some((heap, heap.index(handle)?))
}

/// Makes the host descriptor for what the title wrote at `handle`, if it
/// is in a shader-visible heap.
fn mirror(handle: u64) {
    let Some((heap, index)) = shader_slot(handle) else {
        return;
    };
    let mut pending = heap.pending.lock().unwrap_or_else(|e| e.into_inner());
    match heap.host.get() {
        None => pending.push(index),
        Some(host) => {
            drop(pending);
            if let Some(host) = host {
                host.mirror(index, handle, false);
            }
        }
    }
}

/// Gives back dynamic slots of the host heap behind the title heap at
/// `heap`, if that heap still exists.
pub(crate) fn release_dynamic(heap: usize, first: u32, n: u32) {
    let heaps = SHADER_HEAPS.lock().unwrap_or_else(|e| e.into_inner());
    if heaps.iter().any(|&(_, _, h)| h == heap)
        // SAFETY: registered heaps are live (removed when dropped).
        && let Some(Some(host)) = unsafe { &*(heap as *const Heap) }.host.get()
    {
        host.release(first, n);
    }
}

/// Runs `f` on the host heap behind the title heap at `heap`, if that heap
/// is still there and has one; made already, it is not made here
/// (`crate::ped_watch`, which looks at slots noted frames before). The
/// registry's lock is held while `f` runs, so the heap cannot be dropped
/// under it; `f` must not take that lock (the host heap's own locks are
/// taken after it, as in [`release_dynamic`]).
#[cfg(feature = "diagnostics")]
pub(crate) fn with_live_host<R>(heap: usize, f: impl FnOnce(&host::HostHeap) -> R) -> Option<R> {
    let heaps = SHADER_HEAPS.lock().unwrap_or_else(|e| e.into_inner());
    if !heaps.iter().any(|&(_, _, h)| h == heap) {
        return None;
    }
    // SAFETY: registered heaps are live (removed when dropped, under the
    // lock held here).
    let Some(Some(host)) = unsafe { &*(heap as *const Heap) }.host.get() else {
        return None;
    };
    let r = f(host);
    drop(heaps);
    Some(r)
}

impl Drop for Heap {
    fn drop(&mut self) {
        let at = std::ptr::from_ref::<Heap>(self) as usize;
        let mut heaps = SHADER_HEAPS.lock().unwrap_or_else(|e| e.into_inner());
        heaps.retain(|&(_, _, h)| h != at);
    }
}

/// Bytes per descriptor, by heap type (views, samplers, render targets,
/// depth).
fn increment(kind: u32) -> Option<u32> {
    [32, 16, 128, 128].get(kind as usize).copied()
}

/// Device method.
pub(crate) extern "win64" fn increment_size(_: This, kind: u32) -> u32 {
    increment(kind).unwrap_or(0)
}

/// What our render target views hold: the resource and the view
/// description, turned into a host view when a command uses them.
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct RtvRecord {
    tag: u32,
    described: u32,
    pub(crate) resource: This,
    desc: [u32; 6],
}
const RTV_TAG: u32 = u32::from_le_bytes(*b"vRTV");
const _: () = assert!(size_of::<RtvRecord>() <= 112);

impl RtvRecord {
    /// The view description in the host's type (the same layout).
    pub(crate) fn desc(
        &self,
    ) -> Option<windows::Win32::Graphics::Direct3D12::D3D12_RENDER_TARGET_VIEW_DESC> {
        self.host_desc(false)
    }

    /// The depth view description in the host's type (the same layout).
    pub(crate) fn depth_desc(
        &self,
    ) -> Option<windows::Win32::Graphics::Direct3D12::D3D12_DEPTH_STENCIL_VIEW_DESC> {
        self.host_desc(true)
    }

    /// The description words as a host type, the format as the host has it.
    /// Without one, a typeless host copy gets a view of mip 0 of all of it
    /// (every slice, in its own dimension: [`whole_target`]) in the title's
    /// format, which the host needs spelled out; a 2D view, as it was, if
    /// the host copy is not there.
    fn host_desc<T>(&self, depth: bool) -> Option<T> {
        assert!(size_of::<T>() <= size_of::<[u32; 6]>());
        let mut words = if self.described != 0 {
            self.desc
        } else {
            let format = crate::resource::view_format(self.resource)?;
            let shape = crate::resource::host_resource(self.resource).map(|t| {
                // SAFETY: a live resource.
                let d = unsafe { t.GetDesc() };
                (d.Dimension.0 as u32, u32::from(d.DepthOrArraySize), d.SampleDesc.Count)
            });
            whole_target(depth, format, shape.unwrap_or((3, 1, 1)))
        };
        // A target or depth view: of a target, in its stand-in format.
        words[0] = crate::resource::target_format(crate::resource::pc_format(words[0]));
        // SAFETY: both host view descriptions are 24 bytes in this layout.
        Some(unsafe { (&raw const words).cast::<T>().read_unaligned() })
    }
}

/// The words of a render target (or, `depth`, a depth) view of mip 0 of
/// all of a texture in `format`, given its host (dimension, depth or
/// slices, samples): what a view without a description shows, of the
/// texture's own dimension (PR #1406). A 2D view of an array, an MSAA or a
/// 3D target drew to its first slice only, or was not one the host takes.
fn whole_target(depth: bool, format: u32, (dimension, array, samples): (u32, u32, u32)) -> [u32; 6] {
    const TEXTURE_1D: u32 = 2;
    const TEXTURE_3D: u32 = 4;
    let (ms, slices) = (samples > 1, array > 1);
    // Render target and depth view dimensions, and the union's words.
    let (view, union): (u32, [u32; 4]) = match (dimension, depth) {
        (TEXTURE_1D, _) if slices => (if depth { 2 } else { 3 }, [0, 0, array, 0]),
        (TEXTURE_1D, _) => (if depth { 1 } else { 2 }, [0; 4]),
        // A 3D target's every depth slice (no depth views of 3D textures).
        (TEXTURE_3D, false) => (8, [0, 0, u32::MAX, 0]),
        _ if ms && slices => (if depth { 6 } else { 7 }, [0, array, 0, 0]),
        _ if ms => (if depth { 5 } else { 6 }, [0; 4]),
        _ if slices => (if depth { 4 } else { 5 }, [0, 0, array, 0]),
        _ => (if depth { 3 } else { 4 }, [0; 4]),
    };
    if depth {
        // Format, dimension, flags, then the union.
        [format, view, 0, union[0], union[1], union[2]]
    } else {
        [format, view, union[0], union[1], union[2], union[3]]
    }
}

/// Device method: records the view at `handle` (descriptor memory).
pub(crate) extern "win64" fn create_rtv(
    _: This,
    resource: This,
    desc: *const [u32; 6],
    handle: u64,
) {
    if handle == 0 {
        return;
    }
    // SAFETY: the title passes a description or null.
    let described = unsafe { desc.as_ref() };
    let record = RtvRecord {
        tag: RTV_TAG,
        described: u32::from(described.is_some()),
        resource,
        desc: described.copied().unwrap_or_default(),
    };
    // SAFETY: the handle is a descriptor slot, at least 112 bytes.
    unsafe { (handle as *mut RtvRecord).write_unaligned(record) };
}

/// Device method: a depth view, recorded as render target views are.
pub(crate) extern "win64" fn create_dsv(
    this: This,
    resource: This,
    desc: *const [u32; 6],
    handle: u64,
) {
    create_rtv(this, resource, desc, handle);
    if handle != 0 {
        // SAFETY: just written by `create_rtv`.
        unsafe { (handle as *mut u32).write_unaligned(DSV_TAG) };
    }
}
const DSV_TAG: u32 = u32::from_le_bytes(*b"vDSV");

/// A shader view or sampler as the title described it (descriptions in the
/// host's layout, kept as words), for the host to build its own from.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum View {
    /// Constant buffer: GPU address and size.
    Constant(u64, u32),
    /// Shader resource: resource, description (none: the resource's own).
    Shader(usize, Option<[u32; 10]>),
    /// Unordered access: resource, counter resource, description.
    Unordered(usize, usize, Option<[u32; 10]>),
    Sampler([u32; 13]),
    /// The console's own sampler description: flags, filters per axis,
    /// addressing, LOD and anisotropy settings, border color, then
    /// console-only tuning words.
    ConsoleSampler([u32; 27]),
    /// A view of memory without a resource object: whether it is unordered
    /// access, the resource description, then the view's (the plain one
    /// followed by the memory address and console fields).
    Placed(bool, [u32; 14], [u32; 16]),
}

impl View {
    /// Whether the view reads buffer memory (constant buffers, buffer views
    /// of resources or of memory) or memory the title placed a texture in:
    /// such views get host slots only for draws.
    fn is_buffer(&self) -> bool {
        match self {
            View::Constant(..) | View::Placed(..) => true,
            View::Shader(r, _) | View::Unordered(r, _, _) => {
                crate::resource::buffer_bytes(*r as This).is_some()
            }
            View::Sampler(_) | View::ConsoleSampler(_) => false,
        }
    }
}

/// Every distinct view in use; a descriptor holds a tag, an index into it
/// and the entry's generation, which survive titles copying descriptors as
/// bytes. A view of a resource lives as long as the resource: when the
/// title releases it, its entries are freed for reuse under a new
/// generation, so descriptors (and host slots made from them) naming the
/// old one go stale instead of naming whatever is made at the same address
/// next.
///
/// Views without a resource object have nothing that releases them, and a
/// title copies descriptors as bytes, so nothing says when the last
/// descriptor naming an entry is gone: such entries were kept for the run.
/// The title writes some 14,000 constant buffer views a frame,
/// each at the address its constants have that frame: 2,450,139 entries
/// after four minutes of play, 1,047 MB with the index, and 11,000 more
/// every second (run 65). So the two kinds that carry an address are not
/// entries any more: their records name them whole ([`constant_words`],
/// [`placed_words`]), and the table holds only what is bounded: views of
/// resource objects (freed with the resource), samplers (as many as there
/// are sampler states), and the shapes of placed views (their descriptions
/// without the address: as many as the title has kinds of textures and
/// buffers, however often it moves them).
/// `VICTORY_VIEW_INLINE=0`: every view is an entry, as before.
struct Views {
    /// Each entry's view and generation.
    list: Vec<(Option<View>, u32)>,
    index: std::collections::BTreeMap<View, u32>,
    /// Entries naming each resource.
    by_resource: std::collections::BTreeMap<usize, Vec<u32>>,
    free: Vec<u32>,
    /// The shapes of views of placed memory, and where each is.
    shapes: Vec<Shape>,
    shape_index: std::collections::BTreeMap<Shape, u32>,
}

static VIEWS: std::sync::Mutex<Views> = std::sync::Mutex::new(Views::new());
const VIEW_TAG: u32 = u32::from_le_bytes(*b"vVIE");

/// A record is the tag and two words, `i` and `generation` (the host keeps
/// them as one 64-bit key per slot). The top two bits of `generation` say
/// what the other 62 bits are: 0, entry `i` of the table at that
/// generation; [`CONSTANT`], a constant buffer view, whole; [`PLACED`], a
/// view of placed memory: its address and the number of its shape.
const KIND_SHIFT: u32 = 30;
/// Table generations stay below the kind bits (and above 0).
const GENERATIONS: u32 = (1 << KIND_SHIFT) - 1;
const CONSTANT: u32 = 1;
const PLACED: u32 = 2;
/// Bits of a constant buffer view's address in its record: any address a
/// program can have. The 15 bits above them are its size.
const CONSTANT_ADDRESS_BITS: u32 = 47;
/// Bits of a placed view's address in its record: placed memory is title
/// memory, which lies below 1 TiB. The 22 bits above them number its shape.
const PLACED_ADDRESS_BITS: u32 = 40;
const SHAPES: usize = 1 << (62 - PLACED_ADDRESS_BITS);

/// A view of placed memory without its address: whether it is unordered
/// access, the resource description, and the view's words but the two that
/// hold the address (10 and 11).
type Shape = (bool, [u32; 14], [u32; 14]);

/// Whether constant buffer views and views of placed memory are named whole
/// in their records ([`Views`]). On by default; `VICTORY_VIEW_INLINE=0`
/// makes every view a table entry, as before.
fn inline() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_VIEW_INLINE").is_none_or(|v| v != "0"))
}

/// Views named whole in their records since the start: constant buffer
/// views, views of placed memory (for the memory line).
static NAMED_WHOLE: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// The two record words of the 62 bits `payload` of kind `kind`.
fn kind_words(kind: u32, payload: u64) -> [u32; 2] {
    [payload as u32, kind << KIND_SHIFT | (payload >> 32) as u32]
}

/// The 62 bits two record words carry beside their kind.
fn payload(i: u32, generation: u32) -> u64 {
    u64::from(generation & GENERATIONS) << 32 | u64::from(i)
}

/// The record words that name the constant buffer view of `size` bytes at
/// `address` whole; `None` if they cannot: an address past 47 bits, or a
/// size of 16 KiB or more that is no multiple of 256 or reaches 4 MiB (the
/// size has 15 bits: bytes below 16 KiB, else units of 256 bytes). Such a
/// view is a table entry.
fn constant_words(address: u64, size: u32) -> Option<[u32; 2]> {
    if address >> CONSTANT_ADDRESS_BITS != 0 {
        return None;
    }
    let code = if size < 1 << 14 {
        u64::from(size)
    } else if size.is_multiple_of(256) && size >> 8 < 1 << 14 {
        1 << 14 | u64::from(size >> 8)
    } else {
        return None;
    };
    Some(kind_words(CONSTANT, code << CONSTANT_ADDRESS_BITS | address))
}

/// The constant buffer view [`constant_words`] named.
fn constant_of(i: u32, generation: u32) -> View {
    let payload = payload(i, generation);
    let code = (payload >> CONSTANT_ADDRESS_BITS) as u32;
    let size = if code >> 14 == 0 { code } else { (code & 0x3fff) << 8 };
    View::Constant(payload & ((1 << CONSTANT_ADDRESS_BITS) - 1), size)
}

/// A placed view's shape and its address.
fn shape_of(unordered: bool, resource: &[u32; 14], desc: &[u32; 16]) -> (Shape, u64) {
    let mut rest = [0u32; 14];
    rest[..10].copy_from_slice(&desc[..10]);
    rest[10..].copy_from_slice(&desc[12..]);
    (
        (unordered, *resource, rest),
        u64::from(desc[10]) | u64::from(desc[11]) << 32,
    )
}

/// The record words that name the view of placed memory at `address` with
/// shape number `shape`.
fn placed_words(shape: u32, address: u64) -> [u32; 2] {
    kind_words(PLACED, u64::from(shape) << PLACED_ADDRESS_BITS | address)
}

impl Views {
    const fn new() -> Self {
        Self {
            list: Vec::new(),
            index: std::collections::BTreeMap::new(),
            by_resource: std::collections::BTreeMap::new(),
            free: Vec::new(),
            shapes: Vec::new(),
            shape_index: std::collections::BTreeMap::new(),
        }
    }

    /// The number of `shape`, a new one if it is not there yet; `None` when
    /// the shapes are full (the view is then a table entry).
    fn shape(&mut self, shape: Shape) -> Option<u32> {
        if let Some(&at) = self.shape_index.get(&shape) {
            return Some(at);
        }
        if self.shapes.len() >= SHAPES {
            return None;
        }
        let at = self.shapes.len() as u32;
        self.shapes.push(shape);
        self.shape_index.insert(shape, at);
        Some(at)
    }

    /// The view of placed memory [`placed_words`] named.
    fn placed_of(&self, i: u32, generation: u32) -> Option<View> {
        let payload = payload(i, generation);
        let address = payload & ((1 << PLACED_ADDRESS_BITS) - 1);
        let &(unordered, resource, rest) = self.shapes.get((payload >> PLACED_ADDRESS_BITS) as usize)?;
        let mut desc = [0u32; 16];
        desc[..10].copy_from_slice(&rest[..10]);
        (desc[10], desc[11]) = (address as u32, (address >> 32) as u32);
        desc[12..].copy_from_slice(&rest[10..]);
        Some(View::Placed(unordered, resource, desc))
    }

    /// The record words of `view` as a table entry: its entry (a new or a
    /// freed one if the view is not there yet) and that entry's generation.
    fn entry(&mut self, view: View) -> [u32; 2] {
        let i = match self.index.get(&view) {
            Some(&i) => i,
            None => {
                let i = match self.free.pop() {
                    Some(i) => {
                        self.list[i as usize].0 = Some(view.clone());
                        i
                    }
                    None => {
                        self.list.push((Some(view.clone()), 1));
                        self.list.len() as u32 - 1
                    }
                };
                for r in view.resources().into_iter().filter(|&r| r != 0) {
                    self.by_resource.entry(r).or_default().push(i);
                }
                self.index.insert(view, i);
                i
            }
        };
        [i, self.list[i as usize].1]
    }

    fn forget(&mut self, resource: usize) {
        let Some(entries) = self.by_resource.remove(&resource) else {
            return;
        };
        for i in entries {
            let (slot, generation) = &mut self.list[i as usize];
            // An entry may already be freed through its other resource, or
            // now hold a view of another resource.
            if let Some(view) = slot
                && view.resources().contains(&resource)
            {
                self.index.remove(view);
                *slot = None;
                *generation = ((*generation + 1) & GENERATIONS).max(1);
                self.free.push(i);
            }
        }
    }

    fn table_view(&self, i: u32, generation: u32) -> Option<View> {
        let (view, current) = self.list.get(i as usize)?;
        // Between release and reuse, even the new generation is vacant.
        // Replay may read that generation from a captured descriptor page.
        if *current == generation { view.clone() } else { None }
    }
}

/// The two words that name `view` in a record: the view itself where its
/// kind allows ([`Views`]), else its table entry.
fn words_for(view: View) -> [u32; 2] {
    use std::sync::atomic::Ordering::Relaxed;
    if inline() {
        match &view {
            View::Constant(address, size) => {
                if let Some(words) = constant_words(*address, *size) {
                    NAMED_WHOLE[0].fetch_add(1, Relaxed);
                    return words;
                }
            }
            View::Placed(unordered, resource, desc) => {
                let (shape, address) = shape_of(*unordered, resource, desc);
                if address >> PLACED_ADDRESS_BITS == 0 {
                    let mut views = VIEWS.lock().unwrap_or_else(|e| e.into_inner());
                    if let Some(shape) = views.shape(shape) {
                        NAMED_WHOLE[1].fetch_add(1, Relaxed);
                        return placed_words(shape, address);
                    }
                }
            }
            _ => {}
        }
    }
    VIEWS.lock().unwrap_or_else(|e| e.into_inner()).entry(view)
}

/// For the memory line: the distinct views kept ([`Views`]), those of them
/// free for reuse, and the bytes the table and its index hold for them (an
/// estimate: an entry of the table, and one of the index with its share of
/// a tree node; the shapes likewise); then the entries that are constant
/// buffer views and views of placed memory (those that did not fit a
/// record, or all of them with `VICTORY_VIEW_INLINE=0`), the shapes of
/// placed views kept, and the views named whole in their records since the
/// start: constant buffer views, views of placed memory.
#[cfg(feature = "diagnostics")]
pub(crate) fn views_kept() -> [u64; 8] {
    use std::sync::atomic::Ordering::Relaxed;
    let views = VIEWS.lock().unwrap_or_else(|e| e.into_inner());
    let each = size_of::<(View, u32)>() as u64;
    let slot = size_of::<(Option<View>, u32)>() as u64;
    let shape = size_of::<Shape>() as u64;
    let (mut constants, mut placed) = (0, 0);
    for (view, _) in &views.list {
        match view {
            Some(View::Constant(..)) => constants += 1,
            Some(View::Placed(..)) => placed += 1,
            _ => {}
        }
    }
    [
        views.list.len() as u64,
        views.free.len() as u64,
        views.list.capacity() as u64 * slot
            + views.index.len() as u64 * each * 3 / 2
            + views.shapes.capacity() as u64 * shape
            + views.shape_index.len() as u64 * shape * 3 / 2,
        constants,
        placed,
        views.shapes.len() as u64,
        NAMED_WHOLE[0].load(Relaxed),
        NAMED_WHOLE[1].load(Relaxed),
    ]
}

impl View {
    /// The resource objects the view names.
    fn resources(&self) -> [usize; 2] {
        match *self {
            View::Shader(r, _) => [r, 0],
            View::Unordered(r, counter, _) => [r, counter],
            _ => [0, 0],
        }
    }

    /// The texture object the view is of, if that texture has no host copy
    /// yet (`crate::resource::host_waits`): a slot written with such a
    /// view is left null until the texture is first used.
    fn waiting_texture(&self) -> Option<usize> {
        match *self {
            View::Shader(r, _) | View::Unordered(r, _, _)
                if crate::resource::host_waits(r as This) =>
            {
                Some(r)
            }
            _ => None,
        }
    }
}

/// Title slots (their handles) written with a view of a texture object
/// that had no host copy then, by texture. A title texture gets its host
/// copy on first use (`resource.rs` `Hosted`), and the title
/// writes each texture's views into its view heap when it creates the
/// texture: making those host slots would make every host copy at once.
/// They are made when the texture is: translated shaders index the heap
/// directly, so a slot is not always made again by the draw that reads it.
static WAITING: std::sync::Mutex<std::collections::BTreeMap<usize, Vec<u64>>> =
    std::sync::Mutex::new(std::collections::BTreeMap::new());

/// Textures given their host copy since [`make_waiting`] last ran.
static MADE_LATE: std::sync::Mutex<Vec<usize>> = std::sync::Mutex::new(Vec::new());

/// Title texture `resource` was given its host copy (called under that
/// texture's own lock: nothing else is locked here).
pub(crate) fn texture_made(resource: usize) {
    MADE_LATE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push(resource);
}

/// The slot at `handle` was written with a view of texture `resource`,
/// which has no host copy: it waits for one.
fn wait_for(resource: usize, handle: u64) {
    /// A texture with more slots waiting than this is in use for all we
    /// know (its views are being copied about): its host copy is made.
    const MOST: usize = 64;
    let many = {
        let mut waiting = WAITING.lock().unwrap_or_else(|e| e.into_inner());
        let slots = waiting.entry(resource).or_default();
        if !slots.contains(&handle) {
            slots.push(handle);
        }
        slots.len() > MOST
    };
    if many {
        // Makes it, and notes it made.
        let _ = crate::resource::host_copy(resource as This);
    } else if !crate::resource::host_waits(resource as This) {
        // Made by another thread since the slot was looked at: that making
        // may have been taken by `make_waiting` before this slot was noted.
        texture_made(resource);
    }
}

/// Makes the host slots that waited for a texture's host copy, for the
/// textures made since the last call. Called before a submission runs, by
/// the thread that submits: a slot is read when a list runs.
pub(crate) fn make_waiting() {
    let made = std::mem::take(&mut *MADE_LATE.lock().unwrap_or_else(|e| e.into_inner()));
    for resource in made {
        let handles = WAITING
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&resource);
        for handle in handles.into_iter().flatten() {
            // Only if the slot still holds a view of that texture: the
            // title may have written it since (and a view of another
            // texture without a host copy must go on waiting).
            // (Looked up first: the handle is read only while its heap is
            // there.)
            let Some((heap, index)) = shader_slot(handle) else {
                continue;
            };
            let same = match view(handle) {
                Some(View::Shader(r, _) | View::Unordered(r, _, _)) => r == resource,
                _ => false,
            };
            if same && let Some(Some(host)) = heap.host.get() {
                host.mirror(index, handle, true);
            }
        }
    }
}

/// `VICTORY_TEXTURE_STANDIN` (`crate::standin::ready_shows`): each
/// stand-in whose fill has run ahead of every list that may read its slot
/// from now on is shown there, if the slot still waits for it (frame
/// `frame`).
pub(crate) fn standin_show_all(shows: Vec<crate::standin::Show>, frame: u64) {
    for show in shows {
        let shown = match shader_slot(show.handle) {
            Some((heap, index)) => match heap.host.get() {
                Some(Some(host)) => host.standin_show(index, show.handle, show.key, &show.tail),
                _ => Err("no host heap"),
            },
            None => Err("its heap is gone"),
        };
        crate::standin::shown(&show, shown.is_ok(), frame);
        crate::standin::waited(show.handle, show.key);
        #[cfg(feature = "diagnostics")]
        crate::capture::op(0, || match shown {
            Ok(()) => format!(
                "texture stand-in: slot at {:#x} shows its stand-in ({}x{} f{} from title level {}, {} levels), written in frame {}",
                show.handle, show.tail.shape.width, show.tail.shape.height, show.tail.shape.format, show.tail.shape.first,
                show.tail.shape.levels, show.frame
            ),
            Err(why) => format!("texture stand-in: slot at {:#x} not shown: {why}", show.handle),
        });
    }
}

fn record(handle: u64, view: View) {
    let _ = record_view(handle, view);
}

/// [`record`]; whether the slot held the record it now has already (the
/// same view written again).
fn record_view(handle: u64, view: View) -> bool {
    if handle == 0 {
        return false;
    }
    let [i, generation] = words_for(view);
    let record = [VIEW_TAG, i, generation];
    // SAFETY: the handle is a descriptor slot, at least 16 bytes.
    let same = unsafe { (handle as *const [u32; 3]).read_unaligned() } == record;
    // SAFETY: as above.
    unsafe { (handle as *mut [u32; 3]).write_unaligned(record) };
    mirror(handle);
    same
}

/// [`record`] for a view whose description had words nothing reads set
/// (`junk`, left out of `view`): a rewrite that kept the slot's record is
/// counted in `kept`, one that before made another record and slot key.
fn record_cleaned(handle: u64, view: View, junk: bool, kept: &std::sync::atomic::AtomicU64) {
    if record_view(handle, view) && junk {
        kept.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
}

/// The title released `resource`: the views naming it go stale.
pub(crate) fn forget(resource: usize) {
    WAITING
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .remove(&resource);
    VIEWS.lock().unwrap_or_else(|e| e.into_inner()).forget(resource);
}

/// The view the record words `i` and `generation` name: the one they hold
/// whole, or the view of entry `i` if `generation` is still its own.
fn view_at(i: u32, generation: u32) -> Option<View> {
    match generation >> KIND_SHIFT {
        0 => VIEWS.lock().unwrap_or_else(|e| e.into_inner()).table_view(i, generation),
        CONSTANT => Some(constant_of(i, generation)),
        PLACED => VIEWS.lock().unwrap_or_else(|e| e.into_inner()).placed_of(i, generation),
        _ => None,
    }
}

/// The view a host slot's key names (`crate::ped_watch`): the record words
/// it was made from ([`trace_record`]).
#[cfg(feature = "diagnostics")]
pub(crate) fn view_of_record(key: u64) -> Option<View> {
    (key != 0).then(|| view_at(key as u32, (key >> 32) as u32)).flatten()
}

/// The view recorded at `handle`, if one is (and its resource is alive).
pub(crate) fn view(handle: u64) -> Option<View> {
    if handle == 0 {
        return None;
    }
    #[cfg(feature = "diagnostics")]
    crate::replay::read(handle, 12);
    // SAFETY: the handle is a descriptor slot the title passes back.
    let [tag, i, generation] = unsafe { (handle as *const [u32; 3]).read_unaligned() };
    if tag != VIEW_TAG {
        return None;
    }
    view_at(i, generation)
}

/// [`view`], without noting the read for a replay capture (a trace of the
/// heap's slots, `crate::slot_trace`, must not change a capture).
#[cfg(feature = "diagnostics")]
pub(crate) fn view_quiet(handle: u64) -> Option<View> {
    if handle == 0 {
        return None;
    }
    // SAFETY: as in `view`.
    let [tag, i, generation] = unsafe { (handle as *const [u32; 3]).read_unaligned() };
    (tag == VIEW_TAG).then(|| view_at(i, generation)).flatten()
}

/// A replay wrote title memory `[at, at + len)` (a recorded page): the
/// slots of shader-visible heaps there are mirrored as a descriptor write
/// would mirror them. The title copies descriptors into its view heap with
/// plain memory copies too (the rings of slots its tables use each
/// frame); in the run a host slot written so is made when a draw reads it
/// through a table, and keeps what it shows. In a replay those records
/// arrive as recorded pages, so a slot that shaders pick by index, and no
/// table read in the frames replayed, stayed null: 8,647 slots of texture
/// objects at slots 361,672 to 731,328 in snap10. A slot whose record did
/// not change is left as it is.
#[cfg(feature = "diagnostics")]
pub(crate) fn replay_page_written(at: u64, len: u64) {
    let end = at.saturating_add(len);
    let heaps: Vec<(u64, u64, usize)> = SHADER_HEAPS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .filter(|&&(start, stop, _)| start < end && stop > at)
        .copied()
        .collect();
    for (start, stop, heap) in heaps {
        // SAFETY: registered heaps are live (removed when dropped).
        let heap = unsafe { &*(heap as *const Heap) };
        let Some(step) = increment(heap.desc.kind).map(u64::from) else { continue };
        let Some(Some(host)) = heap.host.get() else { continue };
        let first = at.max(start);
        let mut handle = start + (first - start).div_ceil(step) * step;
        while handle < end.min(stop) {
            // Only views of texture objects that have a host copy, made
            // as a draw reading them through a table would make them:
            // the run's host slot of any other view the title copied as
            // bytes kept what it showed until a draw or the pass over the
            // heap's views made it again (a placed view mirrored here
            // would be made null until then).
            let r = match view_quiet(handle) {
                Some(View::Shader(r, _) | View::Unordered(r, _, _)) => r as This,
                _ => std::ptr::null(),
            };
            if !r.is_null()
                && crate::resource::buffer_bytes(r).is_none()
                && crate::resource::trace_texture(r).is_some_and(|t| t.2.is_some())
                && let Some(index) = heap.index(handle)
            {
                host.mirror(index, handle, true);
            }
            handle += step;
        }
    }
}

/// A replay, as its frames start: every slot of the shader-visible heaps
/// that views a texture object with a host copy and is null is made, as a
/// draw reading it through a table would make it. In the run those slots
/// were made when the textures got their host copies, or by the draws
/// that used them; in a replay the snapshots made the host copies, and
/// 8,647 such slots (render targets, depth and unordered access textures
/// that shaders pick by index) stayed null where the run's 12,400 were
/// made. Returns the slots that view such textures and those made now.
#[cfg(feature = "diagnostics")]
pub(crate) fn replay_make_slots() -> (u64, u64) {
    let heaps: Vec<usize> = SHADER_HEAPS.lock().unwrap_or_else(|e| e.into_inner()).iter().map(|h| h.2).collect();
    let (mut seen, mut made) = (0, 0);
    for at in heaps {
        // SAFETY: registered heaps are live (removed when dropped); the
        // replay's own thread is the only one at work.
        let heap = unsafe { &*(at as *const Heap) };
        let Some(Some(host)) = heap.host.get() else {
            continue;
        };
        for index in 0..host.count() {
            let Some(handle) = heap.handle(index) else { continue };
            let r = match view_quiet(handle) {
                Some(View::Shader(r, _) | View::Unordered(r, _, _)) => r,
                _ => continue,
            };
            let this = r as This;
            if crate::resource::buffer_bytes(this).is_some()
                || crate::resource::trace_texture(this).and_then(|t| t.2).is_none()
            {
                continue;
            }
            seen += 1;
            if host.trace_slot(index).0 != 0 {
                continue;
            }
            host.mirror(index, handle, true);
            made += 1;
        }
    }
    (seen, made)
}

/// For a trace: the key a host slot made from the record at `handle` has
/// (generation and index, as `HostHeap::mirror` keeps it), and whether a
/// slot at `handle` waits for `resource`'s host copy ([`wait_for`]).
#[cfg(feature = "diagnostics")]
pub(crate) fn trace_record(handle: u64, resource: usize) -> (u64, bool) {
    // SAFETY: as in `view`.
    let [_, i, generation] = unsafe { (handle as *const [u32; 3]).read_unaligned() };
    let waiting = WAITING.lock().unwrap_or_else(|e| e.into_inner()).get(&resource).is_some_and(|h| h.contains(&handle));
    (u64::from(generation) << 32 | u64::from(i), waiting)
}

/// A description of `N` words, if the title passes one.
fn words<const N: usize>(desc: *const [u32; N]) -> Option<[u32; N]> {
    // SAFETY: the title passes a description or null.
    (!desc.is_null()).then(|| unsafe { desc.read_unaligned() })
}

/// Device method.
/// Without a description it is a null view (address 0), which replaces
/// what the slot held.
pub(crate) extern "win64" fn create_cbv(_: This, desc: *const [u32; 4], handle: u64) {
    let [lo, hi, size, _] = words(desc).unwrap_or_default();
    let address = u64::from(lo) | u64::from(hi) << 32;
    record(handle, View::Constant(address, size));
}

/// Views of resource objects written with a description since the start
/// (for the 5 s line of placed texture views), of them those whose
/// description held something other than 0 where nothing reads
/// ([`view_clean`], left out of the record), and of those the rewrites
/// that left the slot's record as it was.
pub(crate) static OBJECT_WRITTEN: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// An object view's description as recorded ([`view_clean`]), and whether
/// that changed it (counted in [`OBJECT_WRITTEN`]).
fn object_desc(unordered: bool, desc: *const [u32; 10]) -> (Option<[u32; 10]>, bool) {
    use std::sync::atomic::Ordering::Relaxed;
    let Some(raw) = words(desc) else {
        return (None, false);
    };
    let clean = view_clean(unordered, &raw);
    if !unordered {
        crate::cube_arrays::view_written(&clean);
    }
    OBJECT_WRITTEN[0].fetch_add(1, Relaxed);
    let junk = clean != raw;
    if junk {
        OBJECT_WRITTEN[1].fetch_add(1, Relaxed);
    }
    (Some(clean), junk)
}

/// Device method. The description is recorded without the words nothing
/// reads ([`view_clean`]): the view is a table entry keyed by its words.
pub(crate) extern "win64" fn create_srv(
    _: This,
    resource: This,
    desc: *const [u32; 10],
    handle: u64,
) {
    let (desc, junk) = object_desc(false, desc);
    record_cleaned(handle, View::Shader(resource as usize, desc), junk, &OBJECT_WRITTEN[2]);
}

/// Device method, recorded as [`create_srv`] records.
pub(crate) extern "win64" fn create_uav(
    _: This,
    resource: This,
    counter: This,
    desc: *const [u32; 10],
    handle: u64,
) {
    let (desc, junk) = object_desc(true, desc);
    let view = View::Unordered(resource as usize, counter as usize, desc);
    record_cleaned(handle, view, junk, &OBJECT_WRITTEN[2]);
}

/// Where the union of a view description starts, in words: a shader view
/// has its format, dimension and component mapping before it, then a word
/// of padding (the union holds 64-bit fields); an unordered one its format
/// and dimension.
const SRV_UNION: usize = 4;
const UAV_UNION: usize = 2;

/// The words of the union each view dimension's member has, by
/// `D3D12_SRV_DIMENSION` (D3D12_SHADER_RESOURCE_VIEW_DESC): up to the end
/// of its last field, so a member's tail padding is not in it. `None`: a
/// dimension we do not know (0 is UNKNOWN), whose words are all kept.
/// The multisampled 2D member has one field, defined as unused: nothing.
const SRV_READS: [Option<usize>; 12] = [
    None,
    Some(5), // buffer: first element (64 bits), count, stride, flags
    Some(3), // 1D: most detailed mip, mips, min LOD clamp
    Some(5), // 1D array: most detailed mip, mips, first slice, slices, clamp
    Some(4), // 2D: most detailed mip, mips, plane, clamp
    Some(6), // 2D array: most detailed mip, mips, first slice, slices, plane, clamp
    Some(0), // 2D multisampled
    Some(2), // 2D multisampled array: first slice, slices
    Some(3), // 3D: most detailed mip, mips, clamp
    Some(3), // cube: most detailed mip, mips, clamp
    Some(5), // cube array: most detailed mip, mips, first face, cubes, clamp
    Some(2), // acceleration structure: its address (64 bits)
];

/// The same by `D3D12_UAV_DIMENSION` (D3D12_UNORDERED_ACCESS_VIEW_DESC).
const UAV_READS: [Option<usize>; 9] = [
    None,
    Some(7), // buffer: first element (64 bits), count, stride, counter offset (64 bits), flags
    Some(1), // 1D: mip
    Some(3), // 1D array: mip, first slice, slices
    Some(2), // 2D: mip, plane
    Some(4), // 2D array: mip, first slice, slices, plane
    Some(0), // 2D multisampled
    Some(2), // 2D multisampled array: first slice, slices
    Some(3), // 3D: mip, first depth slice, depth slices
];

/// A shader (or, `unordered`, unordered access) view description, the ten
/// words of D3D12_SHADER_RESOURCE_VIEW_DESC or
/// D3D12_UNORDERED_ACCESS_VIEW_DESC (the host's layout, which
/// `host::srv_desc` and `host::uav_desc` read as they are), with the words
/// nothing reads set to 0. The title fills its descriptions on the stack,
/// and what is not a field of them keeps what the stack held, which
/// changes from call to call: one view written again with nothing changed
/// but that was another record and slot key (a table entry of its own, or
/// a placed view's shape), and the host remade the slot (null or a
/// stand-in while the remade view waited) although it showed the right
/// texture (66,033 placed textures asked for again with other filler words
/// in one run, and 86,702 shapes after 110 s that should have been a few
/// thousand).
/// Set to 0: a shader view's word 3 (padding before the union, which holds
/// 64-bit fields), and in the union the words past the member of its
/// dimension ([`SRV_READS`], [`UAV_READS`]): no D3D12 runtime reads another
/// member than the dimension's. A dimension not in the tables keeps all.
pub(crate) fn view_clean(unordered: bool, desc: &[u32; 10]) -> [u32; 10] {
    let mut desc = *desc;
    let (union, reads) = if unordered { (UAV_UNION, &UAV_READS[..]) } else { (SRV_UNION, &SRV_READS[..]) };
    if let Some(&Some(n)) = reads.get(desc[1] as usize) {
        if !unordered {
            desc[SRV_UNION - 1] = 0;
        }
        desc[union + n..].fill(0);
    }
    desc
}

/// A placed view's words with those nothing reads set to 0: in the
/// resource description (D3D12_RESOURCE_DESC, 56 bytes) words 1 (after the
/// 32-bit dimension, before the 64-bit alignment) and 13 (after the
/// flags), padding of its layout whatever its dimension; in the view
/// description's first ten words those of [`view_clean`]. Words 10 and up
/// (the address and the console's own words) are kept.
pub(crate) fn placed_clean(unordered: bool, resource: &[u32; 14], desc: &[u32; 16]) -> ([u32; 14], [u32; 16]) {
    let mut clean = *desc;
    let head: &[u32; 10] = desc[..10].try_into().unwrap_or(&[0; 10]);
    clean[..10].copy_from_slice(&view_clean(unordered, head));
    (crate::resource::unpadded(resource), clean)
}

/// Placed views written since the start (for the 5 s line of placed
/// texture views), and of them those whose words held something other
/// than 0 where nothing reads ([`placed_clean`]): in the resource
/// description, in the view description; then the rewrites with such
/// words that left the slot's record as it was.
pub(crate) static PLACED_WRITTEN: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// The view [`create_placed_srv`] and [`create_placed_uav`] record, and
/// whether any of the words nothing reads was set.
fn placed_view(unordered: bool, resource: &[u32; 14], desc: &[u32; 16]) -> (View, bool) {
    use std::sync::atomic::Ordering::Relaxed;
    let (clean, clean_desc) = placed_clean(unordered, resource, desc);
    if !unordered {
        crate::cube_arrays::view_written(&clean_desc[..10]);
    }
    PLACED_WRITTEN[0].fetch_add(1, Relaxed);
    let junk = [clean != *resource, clean_desc != *desc];
    for (n, &junk) in junk.iter().enumerate() {
        if junk {
            PLACED_WRITTEN[1 + n].fetch_add(1, Relaxed);
        }
    }
    (View::Placed(unordered, clean, clean_desc), junk[0] || junk[1])
}

/// Device methods 0x230 and 0x238: shader resource and unordered access
/// views of memory the title placed itself, `(resource desc, view desc,
/// handle)`. Recorded without the words nothing reads ([`placed_clean`]).
pub(crate) extern "win64" fn create_placed_srv(
    _: This,
    resource: *const [u32; 14],
    desc: *const [u32; 16],
    handle: u64,
) {
    if let (Some(resource), Some(desc)) = (words(resource), words(desc)) {
        let (view, junk) = placed_view(false, &resource, &desc);
        record_cleaned(handle, view, junk, &PLACED_WRITTEN[3]);
    }
}

pub(crate) extern "win64" fn create_placed_uav(
    _: This,
    resource: *const [u32; 14],
    desc: *const [u32; 16],
    handle: u64,
) {
    if let (Some(resource), Some(desc)) = (words(resource), words(desc)) {
        let (view, junk) = placed_view(true, &resource, &desc);
        record_cleaned(handle, view, junk, &PLACED_WRITTEN[3]);
    }
}

/// Device method.
pub(crate) extern "win64" fn create_sampler(_: This, desc: *const [u32; 13], handle: u64) {
    if let Some(desc) = words(desc) {
        record(handle, View::Sampler(desc));
    }
}

/// Device method 0x1e8.
pub(crate) extern "win64" fn create_sampler_x(_: This, desc: *const [u32; 27], handle: u64) {
    if let Some(desc) = words(desc) {
        record(handle, View::ConsoleSampler(desc));
    }
}

/// Device method: `count` descriptors of `kind` from `src` to `dst`.
pub(crate) extern "win64" fn copy_simple(_: This, count: u32, dst: u64, src: u64, kind: u32) {
    let step = u64::from(increment(kind).unwrap_or(0));
    let len = u64::from(count) * step;
    if dst != 0 && src != 0 {
        // A capture records the source and notes the copy (`crate::replay`).
        #[cfg(feature = "diagnostics")]
        let _noted = crate::replay::Copying::title_to_title(src, dst, len as usize);
        // SAFETY: both ranges are descriptor slots the title owns.
        unsafe { std::ptr::copy(src as *const u8, dst as *mut u8, len as usize) };
        for i in 0..u64::from(count) {
            mirror(dst + i * step);
        }
    }
}

/// Device method: ranges of descriptors (start and count each) gathered
/// from the sources and scattered to the destinations, in order.
#[allow(clippy::too_many_arguments)] // the method's own arguments
pub(crate) extern "win64" fn copy(
    _: This,
    dst_ranges: u32,
    dst_starts: *const u64,
    dst_sizes: *const u32,
    src_ranges: u32,
    src_starts: *const u64,
    src_sizes: *const u32,
    kind: u32,
) {
    let Some(step) = increment(kind) else {
        return;
    };
    // Each range as (start, count); a null size array means one descriptor
    // per range.
    let ranges = |n: u32, starts: *const u64, sizes: *const u32| -> Vec<(u64, u32)> {
        (0..n as usize)
            .map(|i| {
                // SAFETY: the title passes `n` starts and sizes (or null sizes).
                unsafe {
                    (
                        *starts.add(i),
                        if sizes.is_null() { 1 } else { *sizes.add(i) },
                    )
                }
            })
            .collect()
    };
    if dst_starts.is_null() || src_starts.is_null() {
        return;
    }
    let src = ranges(src_ranges, src_starts, src_sizes);
    let mut dst = ranges(dst_ranges, dst_starts, dst_sizes).into_iter();
    let (mut to, mut room) = dst.next().unwrap_or((0, 0));
    for (mut from, mut left) in src {
        while left > 0 {
            while room == 0 {
                let Some(next) = dst.next() else { return };
                (to, room) = next;
            }
            let n = left.min(room);
            copy_simple(std::ptr::null(), n, to, from, kind);
            let bytes = u64::from(n) * u64::from(step);
            (to, from, room, left) = (to + bytes, from + bytes, room - n, left - n);
        }
    }
}

/// The view recorded at `handle`, if one is.
pub(crate) fn rtv_record(handle: u64) -> Option<RtvRecord> {
    tagged_record(handle, RTV_TAG)
}

/// The depth view recorded at `handle`, if one is.
pub(crate) fn dsv_record(handle: u64) -> Option<RtvRecord> {
    tagged_record(handle, DSV_TAG)
}

fn tagged_record(handle: u64, tag: u32) -> Option<RtvRecord> {
    if handle == 0 {
        return None;
    }
    // SAFETY: the handle is a descriptor slot the title passes back.
    let record = unsafe { (handle as *const RtvRecord).read_unaligned() };
    (record.tag == tag).then_some(record)
}

/// Device method.
pub(crate) extern "win64" fn create_heap(
    _: This,
    desc_ptr: *const HeapDesc,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&desc) = (unsafe { desc_ptr.as_ref() }) else {
        return E_INVALIDARG;
    };
    let Some(size) = increment(desc.kind).map(|i| u64::from(i) * u64::from(desc.count.max(1)))
    else {
        return E_INVALIDARG;
    };
    // SAFETY: read only as a hint: a title that passes the plain
    // description has its own stack or data after it.
    let placement = unsafe { desc_ptr.add(1).cast::<Placement>().read_unaligned() };
    // shortcut: a placement is recognised by its size matching the count,
    // since the plain and extended descriptions share the slot and the
    // interface version; find the flag that tells them apart if a title
    // trips over this.
    let placed = placement.address != 0 && placement.size == size;
    tracing::debug!(?desc, placed, "descriptor heap");
    let (start, memory) = if placed {
        (placement.address, None)
    } else {
        match Memory::zeroed(size, 64) {
            Ok(memory) => (memory.address(), Some(memory)),
            Err(hr) => return hr,
        }
    };
    let visible = desc.flags & SHADER_VISIBLE != 0 && matches!(desc.kind, VIEWS_KIND | SAMPLERS);
    let heap = Box::new(Heap {
        object: Object::new(&FUNCTIONS),
        desc,
        start,
        memory,
        host: std::sync::OnceLock::new(),
        pending: Default::default(),
    });
    if visible {
        let at = std::ptr::from_ref::<Heap>(&heap) as usize;
        let mut heaps = SHADER_HEAPS.lock().unwrap_or_else(|e| e.into_inner());
        heaps.push((start, start + size, at));
    }
    object::hand_out(DESCRIPTOR_HEAP, heap, iid, &HEAP_IIDS, out)
}

extern "win64" fn query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    let found = object::is(iid, &HEAP_IIDS).then_some(this);
    object::answer(DESCRIPTOR_HEAP, iid, found, out)
}
extern "win64" fn release(this: This) -> u32 {
    object::release_boxed::<Heap>(this)
}
extern "win64" fn desc(this: This, out: *mut HeapDesc) {
    if !out.is_null() {
        // SAFETY: checked non-null; the title passes room for a description.
        unsafe { out.write(heap(this).desc) };
    }
}
/// The same address for the CPU and the GPU start.
extern "win64" fn start(this: This) -> u64 {
    heap(this).start
}

/// A descriptor heap's memory for a capture (`crate::replay`): first
/// descriptor, bytes, whether the heap allocated it itself, and whether it
/// holds render target or depth views (whose records name objects).
#[cfg(feature = "diagnostics")]
pub(crate) fn heap_span(this: This) -> Option<(u64, u64, bool, bool)> {
    if this.is_null() {
        return None;
    }
    let h = heap(this);
    let len = increment(h.desc.kind).map_or(0, |i| u64::from(i) * u64::from(h.desc.count.max(1)));
    Some((h.start, len, h.memory.is_some(), matches!(h.desc.kind, 2 | 3)))
}

/// IUnknown 3, object 4, device child 1, heap 3.
static FUNCTIONS: Table<24> = {
    let mut f = object::d3d12_object(object::missing_table::<DESCRIPTOR_HEAP, 24>());
    f[0] = query as *const ();
    f[2] = release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    f[8] = desc as *const (); // 0x40
    f[9] = start as *const (); // 0x48 CPU
    f[10] = start as *const (); // 0x50 GPU
    Table(f)
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::object::{S_OK, slot};

    /// What newer titles pass; tests use it throughout, so that reading the
    /// placement stays inside the value.
    #[repr(C)]
    struct Extended(HeapDesc, Placement);

    fn create(desc: HeapDesc, placement: Placement, out: &mut This) -> HRESULT {
        let extended = Extended(desc, placement);
        create_heap(std::ptr::null(), &extended.0, &HEAP_IIDS[0], out)
    }

    #[test]
    fn heaps_hold_count_descriptors_from_their_start() {
        let null = std::ptr::null();
        let desc = HeapDesc {
            kind: 0,
            count: 1000,
            flags: 1,
            nodes: 0,
        };
        let none = Placement {
            address: 0,
            size: 0,
        };
        let mut h = null;
        assert_eq!(create(desc, none, &mut h), S_OK);
        let cpu = slot::<extern "win64" fn(This) -> u64>(h, 0x48)(h);
        assert_eq!(cpu % 64, 0);
        assert_eq!(slot::<extern "win64" fn(This) -> u64>(h, 0x50)(h), cpu);
        assert_eq!(increment_size(null, 0), 32);
        // SAFETY: the heap holds 1000 descriptors of 32 bytes.
        unsafe { (cpu as *mut u8).add(999 * 32 + 31).write(1) };
        assert_eq!(increment_size(null, 9), 0);
        let bad = HeapDesc { kind: 9, ..desc };
        assert_eq!(create(bad, none, &mut h), E_INVALIDARG);
    }

    #[test]
    fn target_views_without_a_description_take_the_textures_shape() {
        use windows::Win32::Graphics::Direct3D12::*;
        let rtv = |shape| -> D3D12_RENDER_TARGET_VIEW_DESC {
            let words = whole_target(false, 28, shape);
            // SAFETY: 24 bytes in the host's layout.
            unsafe { (&raw const words).cast::<D3D12_RENDER_TARGET_VIEW_DESC>().read_unaligned() }
        };
        let dsv = |shape| -> D3D12_DEPTH_STENCIL_VIEW_DESC {
            let words = whole_target(true, 40, shape);
            // SAFETY: as above.
            unsafe { (&raw const words).cast::<D3D12_DEPTH_STENCIL_VIEW_DESC>().read_unaligned() }
        };
        assert_eq!(rtv((3, 1, 1)).ViewDimension, D3D12_RTV_DIMENSION_TEXTURE2D);
        assert_eq!(rtv((3, 1, 1)).Format.0, 28);
        let d = rtv((3, 6, 1));
        assert_eq!(d.ViewDimension, D3D12_RTV_DIMENSION_TEXTURE2DARRAY);
        // SAFETY: the member the dimension names.
        let a = unsafe { d.Anonymous.Texture2DArray };
        assert_eq!((a.MipSlice, a.FirstArraySlice, a.ArraySize, a.PlaneSlice), (0, 0, 6, 0));
        assert_eq!(rtv((3, 1, 4)).ViewDimension, D3D12_RTV_DIMENSION_TEXTURE2DMS);
        let d = rtv((3, 2, 4));
        assert_eq!(d.ViewDimension, D3D12_RTV_DIMENSION_TEXTURE2DMSARRAY);
        // SAFETY: as above.
        assert_eq!(unsafe { d.Anonymous.Texture2DMSArray }.ArraySize, 2);
        let d = rtv((4, 32, 1));
        assert_eq!(d.ViewDimension, D3D12_RTV_DIMENSION_TEXTURE3D);
        // SAFETY: as above.
        assert_eq!(unsafe { d.Anonymous.Texture3D }.WSize, u32::MAX);
        let d = dsv((3, 1, 1));
        assert_eq!((d.ViewDimension, d.Flags.0, d.Format.0), (D3D12_DSV_DIMENSION_TEXTURE2D, 0, 40));
        let d = dsv((3, 6, 1));
        assert_eq!(d.ViewDimension, D3D12_DSV_DIMENSION_TEXTURE2DARRAY);
        // SAFETY: as above.
        assert_eq!(unsafe { d.Anonymous.Texture2DArray }.ArraySize, 6);
        assert_eq!(dsv((3, 1, 4)).ViewDimension, D3D12_DSV_DIMENSION_TEXTURE2DMS);
        assert_eq!(dsv((3, 3, 4)).ViewDimension, D3D12_DSV_DIMENSION_TEXTURE2DMSARRAY);
    }

    #[test]
    fn a_null_cbv_replaces_the_slots_view() {
        let null = std::ptr::null();
        let mut slot = [0u64; 4];
        let handle = slot.as_mut_ptr() as u64;
        create_cbv(null, &[0x1000, 0, 256, 0], handle);
        assert_eq!(view(handle), Some(View::Constant(0x1000, 256)));
        create_cbv(null, std::ptr::null(), handle);
        assert_eq!(view(handle), Some(View::Constant(0, 0)));
    }

    #[test]
    fn views_survive_copies() {
        let null = std::ptr::null();
        let mut heap = vec![0u64; 4 * 8]; // four 32-byte slots
        // Written through the handles: one mutable pointer for all.
        let base = heap.as_mut_ptr() as u64;
        let at = |i: usize| base + 32 * i as u64;
        let (s0, s1, s2, s3) = (at(0), at(1), at(2), at(3));
        create_cbv(null, &[0x1000, 1, 256, 0], s0);
        assert_eq!(view(s0), Some(View::Constant(0x1_0000_1000, 256)));
        create_srv(null, null, std::ptr::null(), s1);
        assert_eq!(view(s1), Some(View::Shader(0, None)));
        // The same view twice is one entry.
        create_srv(null, null, std::ptr::null(), s2);
        // SAFETY: both slots are in `heap`.
        assert_eq!(unsafe { *(s1 as *const [u32; 3]) }, unsafe {
            *(s2 as *const [u32; 3])
        });
        // Two ranges of one into one range of two.
        let (dst, dst_n, src, src_n) = ([s2], [2u32], [s0, s1], [1u32, 1]);
        copy(
            null,
            1,
            dst.as_ptr(),
            dst_n.as_ptr(),
            2,
            src.as_ptr(),
            src_n.as_ptr(),
            0,
        );
        assert_eq!(view(s2), view(s0));
        assert_eq!(view(s3), view(s1));
        assert_eq!(view(at(0) + 8), None);
        heap[0] = 0;
    }

    /// Constant buffer views are named whole in their records: any address
    /// a program can have, any size below 16 KiB, multiples of 256 bytes
    /// up to 4 MiB; what does not fit says so.
    #[test]
    fn constant_views_fit_their_records() {
        let top = (1u64 << CONSTANT_ADDRESS_BITS) - 1;
        for address in [0u64, 0x100, 0x2602_0000, 0xd_6b60_0000, 0x7ffd_a34f_0000, top] {
            for size in [0u32, 1, 255, 256, 4000, (1 << 14) - 1, 1 << 14, 65536, (1 << 22) - 256] {
                let [i, generation] = constant_words(address, size).expect("fits");
                assert_eq!(generation >> KIND_SHIFT, CONSTANT);
                assert_eq!(view_at(i, generation), Some(View::Constant(address, size)), "{address:#x} {size}");
            }
        }
        assert_eq!(constant_words(top + 1, 256), None, "an address past 47 bits");
        assert_eq!(constant_words(0x1000, (1 << 14) + 1), None, "16 KiB or more, no multiple of 256");
        assert_eq!(constant_words(0x1000, 1 << 22), None, "4 MiB");
        // Different views never share their words.
        assert_ne!(constant_words(0x1000, 256), constant_words(0x1000, 512));
        assert_ne!(constant_words(0x1000, 256), constant_words(0x1100, 256));
        assert_ne!(constant_words(0x1000, 1 << 14), constant_words(0x1000, 64));
    }

    /// The words of each view dimension's union member up to its last
    /// field, from the D3D12 structures (the console's descriptions have
    /// the host's layout), against the tables [`placed_clean`] uses.
    #[test]
    fn placed_view_tables_follow_the_d3d12_layouts() {
        use std::mem::{align_of, offset_of, size_of, size_of_val};
        use windows::Win32::Graphics::Direct3D12::*;
        // The words a member's fields take, checked to end it (only its
        // tail padding after).
        macro_rules! words {
            ($t:ty, $last:ident) => {{
                let end = offset_of!($t, $last) + size_of_val(&<$t>::default().$last);
                assert_eq!(size_of::<$t>(), end.next_multiple_of(align_of::<$t>()), "{} ends with {}", stringify!($t), stringify!($last));
                Some(end / 4)
            }};
        }
        assert_eq!(size_of::<D3D12_SHADER_RESOURCE_VIEW_DESC>(), 40);
        assert_eq!(size_of::<D3D12_UNORDERED_ACCESS_VIEW_DESC>(), 40);
        assert_eq!(offset_of!(D3D12_SHADER_RESOURCE_VIEW_DESC, Anonymous), SRV_UNION * 4);
        assert_eq!(offset_of!(D3D12_SHADER_RESOURCE_VIEW_DESC, Shader4ComponentMapping), (SRV_UNION - 2) * 4);
        assert_eq!(offset_of!(D3D12_UNORDERED_ACCESS_VIEW_DESC, Anonymous), UAV_UNION * 4);
        let srv = [
            (D3D12_SRV_DIMENSION_BUFFER, words!(D3D12_BUFFER_SRV, Flags)),
            (D3D12_SRV_DIMENSION_TEXTURE1D, words!(D3D12_TEX1D_SRV, ResourceMinLODClamp)),
            (D3D12_SRV_DIMENSION_TEXTURE1DARRAY, words!(D3D12_TEX1D_ARRAY_SRV, ResourceMinLODClamp)),
            (D3D12_SRV_DIMENSION_TEXTURE2D, words!(D3D12_TEX2D_SRV, ResourceMinLODClamp)),
            (D3D12_SRV_DIMENSION_TEXTURE2DARRAY, words!(D3D12_TEX2D_ARRAY_SRV, ResourceMinLODClamp)),
            // Its one field is named unused: nothing to read.
            (D3D12_SRV_DIMENSION_TEXTURE2DMS, Some(0)),
            (D3D12_SRV_DIMENSION_TEXTURE2DMSARRAY, words!(D3D12_TEX2DMS_ARRAY_SRV, ArraySize)),
            (D3D12_SRV_DIMENSION_TEXTURE3D, words!(D3D12_TEX3D_SRV, ResourceMinLODClamp)),
            (D3D12_SRV_DIMENSION_TEXTURECUBE, words!(D3D12_TEXCUBE_SRV, ResourceMinLODClamp)),
            (D3D12_SRV_DIMENSION_TEXTURECUBEARRAY, words!(D3D12_TEXCUBE_ARRAY_SRV, ResourceMinLODClamp)),
            (
                D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE,
                words!(D3D12_RAYTRACING_ACCELERATION_STRUCTURE_SRV, Location),
            ),
        ];
        assert_eq!(size_of::<D3D12_TEX2DMS_SRV>(), 4);
        let mut table = vec![None; SRV_READS.len()];
        for (dimension, n) in srv {
            table[dimension.0 as usize] = n;
        }
        assert_eq!(table, SRV_READS, "shader views");
        let uav = [
            (D3D12_UAV_DIMENSION_BUFFER, words!(D3D12_BUFFER_UAV, Flags)),
            (D3D12_UAV_DIMENSION_TEXTURE1D, words!(D3D12_TEX1D_UAV, MipSlice)),
            (D3D12_UAV_DIMENSION_TEXTURE1DARRAY, words!(D3D12_TEX1D_ARRAY_UAV, ArraySize)),
            (D3D12_UAV_DIMENSION_TEXTURE2D, words!(D3D12_TEX2D_UAV, PlaneSlice)),
            (D3D12_UAV_DIMENSION_TEXTURE2DARRAY, words!(D3D12_TEX2D_ARRAY_UAV, PlaneSlice)),
            (D3D12_UAV_DIMENSION_TEXTURE2DMS, Some(0)),
            (D3D12_UAV_DIMENSION_TEXTURE2DMSARRAY, words!(D3D12_TEX2DMS_ARRAY_UAV, ArraySize)),
            (D3D12_UAV_DIMENSION_TEXTURE3D, words!(D3D12_TEX3D_UAV, WSize)),
        ];
        assert_eq!(size_of::<D3D12_TEX2DMS_UAV>(), 4);
        let mut table = vec![None; UAV_READS.len()];
        for (dimension, n) in uav {
            table[dimension.0 as usize] = n;
        }
        assert_eq!(table, UAV_READS, "unordered views");
    }

    /// For every view dimension: the words its member has are kept (the
    /// last of them too), the words past it and the padding are 0; the
    /// resource description loses words 1 and 13 only; the address and
    /// the console's words are kept; a dimension not in the tables keeps
    /// everything.
    #[test]
    fn placed_views_lose_only_words_nothing_reads() {
        let resource: [u32; 14] = std::array::from_fn(|k| 0x1e50_0000 + k as u32);
        for unordered in [false, true] {
            let (union, reads) = if unordered { (UAV_UNION, &UAV_READS[..]) } else { (SRV_UNION, &SRV_READS[..]) };
            for dimension in 0..reads.len() as u32 + 3 {
                let mut desc: [u32; 16] = std::array::from_fn(|k| 0xdead_0000 + k as u32);
                desc[1] = dimension;
                let (r, d) = placed_clean(unordered, &resource, &desc);
                for k in 0..14 {
                    assert_eq!(r[k], if k == 1 || k == 13 { 0 } else { resource[k] }, "resource word {k}");
                }
                let what = format!("unordered {unordered}, dimension {dimension}");
                let Some(Some(n)) = reads.get(dimension as usize).copied() else {
                    assert_eq!(d, desc, "{what}: an unknown dimension keeps every word");
                    continue;
                };
                for k in 0..16 {
                    let kept = k < union - 1 || (unordered && k == union - 1) || (union..union + n).contains(&k) || k >= 10;
                    assert_eq!(d[k], if kept { desc[k] } else { 0 }, "{what}: word {k}");
                }
                // The last word the member has is kept, the next is 0.
                if n > 0 {
                    assert_eq!(d[union + n - 1], desc[union + n - 1], "{what}: last word read");
                }
                if union + n < 10 {
                    assert_eq!(d[union + n], 0, "{what}: first word past the member");
                }
                // The format and dimension always; a shader view's
                // component mapping, and the padding after it is 0.
                assert_eq!(d[..2], desc[..2]);
                if !unordered {
                    assert_eq!((d[2], d[3]), (desc[2], 0), "{what}: mapping and padding");
                }
                assert_eq!(placed_clean(unordered, &r, &d), (r, d), "{what}: clean already");
                // Views of objects lose the same words.
                assert_eq!(view_clean(unordered, desc[..10].try_into().unwrap())[..], d[..10], "{what}: object view");
            }
        }
    }

    /// A view of a resource object written again with other junk where
    /// nothing reads is the same table entry and record: the slot keeps
    /// its key, and the rewrite is counted. A word a view reads, or
    /// another counter resource, is another entry.
    #[test]
    fn junk_only_rewrites_of_object_views_keep_the_entry() {
        use std::sync::atomic::Ordering::Relaxed;
        let null = std::ptr::null();
        let mut slots = [0u64; 2 * 4];
        let a = slots.as_mut_ptr() as u64;
        let b = a + 32;
        // SAFETY: both handles are slots of 32 bytes above.
        let record_words = |handle: u64| unsafe { *(handle as *const [u32; 3]) };
        // A resource object no other test uses (never looked at).
        let texture = 0x7778_0000usize;
        let entries = || VIEWS.lock().unwrap().list.iter().filter(|(v, _)| v.as_ref().is_some_and(|v| v.resources()[0] == texture)).count();
        // A 2D shader view (four mips from mip 1), junk in the padding
        // and past its member.
        let srv = |junk: u32, mips: u32| -> [u32; 10] { [28, 4, 0x1688, junk, 1, mips, 0, 0, junk ^ 0x55, junk.rotate_left(7)] };
        let kept = OBJECT_WRITTEN[2].load(Relaxed);
        create_srv(null, texture as This, &srv(0x7fff_1234, 4), a);
        create_srv(null, texture as This, &srv(0x0bad_f00d, 4), a);
        assert!(OBJECT_WRITTEN[2].load(Relaxed) > kept, "a rewrite that kept the record");
        create_srv(null, texture as This, &srv(0x3141_5926, 4), b);
        assert_eq!(record_words(a), record_words(b), "one record, so one slot key");
        assert_eq!(view(a), Some(View::Shader(texture, Some([28, 4, 0x1688, 0, 1, 4, 0, 0, 0, 0]))));
        assert_eq!(entries(), 1);
        create_srv(null, texture as This, &srv(0x3141_5926, 3), b);
        assert_ne!(record_words(a), record_words(b), "another mip count");
        assert_eq!(entries(), 2);
        // A 2D unordered view reads its mip and plane, not the six words
        // after them.
        let uav = |junk: u32, mip: u32| -> [u32; 10] { [28, 4, mip, 0, junk, junk, !junk, junk ^ 1, junk ^ 2, junk ^ 3] };
        create_uav(null, texture as This, null, &uav(0x1111_2222, 2), a);
        create_uav(null, texture as This, null, &uav(0x3333_4444, 2), b);
        assert_eq!(record_words(a), record_words(b));
        assert_eq!(entries(), 3);
        create_uav(null, texture as This, null, &uav(0x3333_4444, 1), b);
        assert_ne!(record_words(a), record_words(b), "another mip");
        create_uav(null, texture as This, 0x7779_0000usize as This, &uav(0x1111_2222, 2), b);
        assert_ne!(record_words(a), record_words(b), "another counter");
        assert_eq!(entries(), 5);
        // No description: the resource's own view, as it was.
        create_srv(null, texture as This, std::ptr::null(), a);
        assert_eq!(view(a), Some(View::Shader(texture, None)));
        forget(texture);
        forget(0x7779_0000);
        assert_eq!(entries(), 0);
    }

    /// A placed view written again with other junk where nothing reads is
    /// the same shape and the same record (the host keys a slot by it):
    /// the slot is not made again. A word a view reads still tells views
    /// apart.
    #[test]
    fn junk_only_rewrites_keep_the_shape_and_the_slot_key() {
        use std::sync::atomic::Ordering::Relaxed;
        if !inline() {
            return;
        }
        let null = std::ptr::null();
        // Written through the handles: mutable, one pointer for both.
        let mut slots = [0u64; 2 * 4];
        let a = slots.as_mut_ptr() as u64;
        let b = a + 32;
        // SAFETY: both handles are slots of 32 bytes above.
        let record_words = |handle: u64| unsafe { *(handle as *const [u32; 3]) };
        let address = 0xd_5310_0000u64;
        // A 2D texture's description and a 2D view of it (four mips from
        // mip 1), with junk where nothing reads; no other test uses them.
        let resource = |junk: u32| -> [u32; 14] { [3, junk, 0x1_0000, 0, 512, 0, 256, 4 << 16 | 1, 28, 1, 0, 0x5c9_1e07, 0, !junk] };
        let srv = |junk: u32, mips: u32| -> [u32; 16] {
            [28, 4, 0x1688, junk, 1, mips, 0, 0, junk ^ 0x55, junk.rotate_left(7), address as u32, (address >> 32) as u32, 0xc0, 0, 0, 7]
        };
        let shapes = || VIEWS.lock().unwrap().shapes.iter().filter(|s| s.1[11] == 0x5c9_1e07).count();
        let junk_before = [1, 2].map(|i| PLACED_WRITTEN[i].load(Relaxed));
        create_placed_srv(null, &resource(0x2000_0001), &srv(0x7fff_1234, 4), a);
        create_placed_srv(null, &resource(0x3141_5926), &srv(0x0bad_f00d, 4), b);
        assert_eq!(record_words(a), record_words(b), "one record, so one slot key");
        assert_eq!(view(a), view(b));
        assert_eq!(shapes(), 1, "one shape");
        // Written again into its own slot: a rewrite that kept the record.
        let kept = PLACED_WRITTEN[3].load(Relaxed);
        create_placed_srv(null, &resource(0x2718_2818), &srv(0x1414_2135, 4), a);
        assert!(PLACED_WRITTEN[3].load(Relaxed) > kept);
        assert_eq!(record_words(a), record_words(b));
        // Both had junk in both descriptions (other tests may count too).
        let junk_after = [1, 2].map(|i| PLACED_WRITTEN[i].load(Relaxed));
        assert!(junk_after[0] >= junk_before[0] + 2 && junk_after[1] >= junk_before[1] + 2);
        // Another mip count is another view.
        create_placed_srv(null, &resource(0x2000_0001), &srv(0x7fff_1234, 3), b);
        assert_ne!(record_words(a), record_words(b));
        assert_eq!(shapes(), 2);
        // The same for an unordered 2D view: its mip and plane are read,
        // the six words after them are not.
        let uav = |junk: u32, mip: u32| -> [u32; 16] {
            [28, 4, mip, 0, junk, junk, !junk, junk ^ 1, junk ^ 2, junk ^ 3, address as u32, (address >> 32) as u32, 0xc0, 0, 0, 7]
        };
        create_placed_uav(null, &resource(5), &uav(0x1111_2222, 2), a);
        create_placed_uav(null, &resource(6), &uav(0x3333_4444, 2), b);
        assert_eq!(record_words(a), record_words(b));
        assert_eq!(shapes(), 3);
        create_placed_uav(null, &resource(6), &uav(0x3333_4444, 1), b);
        assert_ne!(record_words(a), record_words(b));
        assert_eq!(shapes(), 4);
    }

    /// The leak of run 65: a title that writes constant buffer views and
    /// views of placed memory at ever new addresses adds nothing to the
    /// table; one shape stands for all the placed views alike.
    #[test]
    fn views_at_new_addresses_add_no_entries() {
        if !inline() {
            return;
        }
        let null = std::ptr::null();
        let mut slots = [0u64; 4];
        let at = slots.as_mut_ptr() as u64;
        // A resource description and a view no other test uses (without
        // the padding words, which are not recorded).
        let mut resource: [u32; 14] = std::array::from_fn(|k| 0x5ee0_0000 + k as u32);
        (resource[1], resource[13]) = (0, 0);
        let mut desc: [u32; 16] = std::array::from_fn(|k| 0x7a70_0000 + k as u32);
        let mine = |v: &View| match v {
            View::Constant(address, _) => (0x6_0000_0000..0x6_1000_0000).contains(address),
            View::Placed(_, r, _) => *r == resource,
            _ => false,
        };
        let entries = || VIEWS.lock().unwrap().list.iter().filter(|(v, _)| v.as_ref().is_some_and(mine)).count();
        let shapes = || VIEWS.lock().unwrap().shapes.iter().filter(|s| s.1 == resource).count();
        for n in 0..20_000u64 {
            let address = 0x6_0000_0000 + n * 0x100;
            create_cbv(null, &[address as u32, (address >> 32) as u32, 512, 0], at);
            assert_eq!(view(at), Some(View::Constant(address, 512)));
            let placed = 0xd_4940_0000 + n * 0x1_0000;
            (desc[10], desc[11]) = (placed as u32, (placed >> 32) as u32);
            create_placed_srv(null, &resource, &desc, at);
            assert_eq!(view(at), Some(View::Placed(false, resource, desc)));
        }
        assert_eq!(entries(), 0, "no table entries");
        assert_eq!(shapes(), 1, "one shape for 20,000 placed views");
        // The same shape, unordered: another shape.
        create_placed_uav(null, &resource, &desc, at);
        assert_eq!(view(at), Some(View::Placed(true, resource, desc)));
        assert_eq!(shapes(), 2);
        // Placed memory past 1 TiB (not title memory) is a table entry.
        (desc[10], desc[11]) = (0, 0x100);
        create_placed_srv(null, &resource, &desc, at);
        assert_eq!(view(at), Some(View::Placed(false, resource, desc)));
        assert_eq!(entries(), 1);
        // A record's words are the same for the same view (the host knows
        // a slot's view by them), and differ with the address.
        // SAFETY: both handles are slots of 32 bytes above.
        let words = |handle: u64| unsafe { *(handle as *const [u32; 3]) };
        let mut other = [0u64; 4];
        let other = other.as_mut_ptr() as u64;
        create_cbv(null, &[0x40, 6, 512, 0], at);
        create_cbv(null, &[0x40, 6, 512, 0], other);
        assert_eq!(words(at), words(other));
        create_cbv(null, &[0x140, 6, 512, 0], other);
        assert_ne!(words(at), words(other));
    }

    /// A released resource's views go stale; the same view of a new
    /// resource at the same address is a new record.
    #[test]
    fn views_die_with_their_resource() {
        let null = std::ptr::null();
        // Written through the handles: mutable, one pointer for both.
        let mut slots = [0u64; 2 * 4];
        let a = slots.as_mut_ptr() as u64;
        let b = a + 32;
        let resource = 0x7777_0000usize as This;
        create_srv(null, resource, std::ptr::null(), a);
        assert_eq!(view(a), Some(View::Shader(0x7777_0000, None)));
        forget(0x7777_0000);
        assert_eq!(view(a), None, "stale after release");
        create_srv(null, resource, std::ptr::null(), b);
        assert_eq!(view(b), Some(View::Shader(0x7777_0000, None)));
        // SAFETY: both slots are in `slots`.
        let (old, new) = unsafe { (*(a as *const [u32; 3]), *(b as *const [u32; 3])) };
        assert_ne!(old, new, "a new generation");
    }

    #[test]
    fn a_freed_view_stays_vacant_until_reused() {
        let mut views = Views::new();
        let old = View::Unordered(1, 2, None);
        let [i, generation] = views.entry(old.clone());
        assert_eq!(views.table_view(i, generation), Some(old));
        views.forget(1);
        assert_eq!(views.table_view(i, generation), None);
        assert_eq!(views.table_view(i, generation + 1), None);

        let new = View::Shader(3, None);
        assert_eq!(views.entry(new.clone()), [i, generation + 1]);
        views.forget(2);
        assert_eq!(views.table_view(i, generation + 1), Some(new));
    }

    /// The title places its shader-visible heap in its own memory
    /// and checks that the heap starts there.
    #[test]
    fn placed_heaps_start_at_the_title_memory() {
        let mut memory = vec![0u8; 64 * 32];
        let address = memory.as_mut_ptr() as u64;
        let desc = HeapDesc {
            kind: 0,
            count: 64,
            flags: 1,
            nodes: 1,
        };
        let mut h = std::ptr::null();
        assert_eq!(
            create(
                desc,
                Placement {
                    address,
                    size: 64 * 32
                },
                &mut h
            ),
            S_OK
        );
        assert_eq!(slot::<extern "win64" fn(This) -> u64>(h, 0x48)(h), address);
        assert_eq!(slot::<extern "win64" fn(This) -> u64>(h, 0x50)(h), address);
        // A size that does not match the count is not a placement.
        assert_eq!(create(desc, Placement { address, size: 7 }, &mut h), S_OK);
        assert_ne!(slot::<extern "win64" fn(This) -> u64>(h, 0x48)(h), address);
    }
}
