//! The recorded methods, described once (`docs/replay.md`, "Where calls are
//! captured"): each line names the function, its exact signature, and per
//! argument a codec. [`methods!`] makes from a line the shim a recording
//! table calls (record, then call the method) and the replay's call of the
//! same function from recorded words.
//!
//! Methods are found by function pointer ([`by_function`]), so a method
//! moving slots, or the two list and queue layouts, need nothing here.
//! Release, slot 2 of every table, is wrapped by `record` for every kind.
//! A method missing here is not recorded: getters need not be (they change
//! nothing), and frame pacing, markers and waits the replay does without.
//!
//! The encoders read what the method itself reads of the title's
//! structures, no more: they run after the call, on the same pointers.
//! Keep them in step with the methods (the layouts are asserted where the
//! types are visible).
// The replay's half (calls, names) is Linux only.
#![cfg_attr(windows, allow(dead_code))]

use super::format::{Fix, INLINE_LIMIT, Node, NodeData};
use crate::object::{
    ALLOCATOR, COMMAND_SIGNATURE, DESCRIPTOR_HEAP, DEVICE, FENCE, HEAP, LIST, PIPELINE, QUERY_HEAP,
    QUEUE, RESOURCE, ROOT_SIGNATURE, This,
};
use crate::{descriptor, fence, list, pipeline, query, queue, resource, root, signature};

/// A method argument or result as a 64-bit word, the way it travels in a
/// register (floats by their bits).
pub(crate) trait Bits: Copy {
    fn bits(self) -> u64;
    fn from_bits(w: u64) -> Self;
}

macro_rules! bits_as {
    ($($t:ty),*) => {$(
        impl Bits for $t {
            fn bits(self) -> u64 {
                self as u64
            }
            fn from_bits(w: u64) -> Self {
                w as $t
            }
        }
    )*};
}
bits_as!(u8, u16, u32, u64, i32, i64, usize);

impl Bits for f32 {
    fn bits(self) -> u64 {
        u64::from(self.to_bits())
    }
    fn from_bits(w: u64) -> Self {
        f32::from_bits(w as u32)
    }
}

impl Bits for () {
    fn bits(self) -> u64 {
        0
    }
    fn from_bits(_: u64) -> Self {}
}

impl<T> Bits for *const T {
    fn bits(self) -> u64 {
        self as u64
    }
    fn from_bits(w: u64) -> Self {
        w as *const T
    }
}

impl<T> Bits for *mut T {
    fn bits(self) -> u64 {
        self as u64
    }
    fn from_bits(w: u64) -> Self {
        w as *mut T
    }
}

/// What the recorder does with a node's object pointers and big byte
/// arrays.
pub(crate) trait Context {
    /// The fix-up for an object pointer (non-null).
    fn object(&mut self, pointer: u64) -> Fix;
    /// Bytes kept in the blob store.
    fn blob(&mut self, bytes: &[u8]) -> NodeData;
}

/// Builds the node a pointer argument names: `(context, pointer, every
/// argument word)`; `None` records a null pointer. Called with non-null
/// pointers only.
pub(crate) type Encoder = fn(&mut dyn Context, u64, &[u64]) -> Option<Node>;

#[derive(Clone, Copy)]
pub(crate) enum Codec {
    /// Integers, floats, GPU addresses, descriptor handles.
    Value,
    /// An object: recorded by id, given back as the replay's object.
    Object,
    /// Where a created object goes.
    Out,
    /// A pointer the method does not read: null in the replay.
    Null,
    /// A pointer to bytes, perhaps with objects and pointers inside.
    Node(Encoder),
}

/// When a method is recorded.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Class {
    /// From device creation on: the state the capture starts from.
    Always,
    /// Only within the captured frames.
    Frames,
}

/// What the replay does instead of calling the method.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Replay {
    Call,
    /// Submissions: lists not reset within the capture are left out.
    Execute,
    /// The present: saved, not shown.
    Present,
    /// List upload memory: the address the capture got.
    Upload,
}

/// What counts towards a frame's draws or dispatches.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Count {
    None,
    Draw,
    Dispatch,
}

/// Memory a call's result names, from its words and result.
pub(crate) type SpanOf = fn(&[u64], u64) -> Option<(u64, u64)>;

pub(crate) struct Info {
    /// Stable across builds: what the capture names the method by.
    pub(crate) name: &'static str,
    pub(crate) codecs: &'static [Codec],
    pub(crate) class: Class,
    /// The kind of object `this` is.
    pub(crate) on: usize,
    /// The kind of object its `Out` argument receives.
    pub(crate) creates: Option<usize>,
    pub(crate) count: Count,
    pub(crate) replay: Replay,
    /// A list reset: the list holds the replay's commands from here on.
    pub(crate) resets: bool,
    /// Memory the result names, as `(address, bytes)` from the words and
    /// the result: kept mapped by the replay.
    pub(crate) span: Option<SpanOf>,
}

impl Info {
    const fn new(name: &'static str, class: Class, on: usize) -> Info {
        Info {
            name,
            codecs: &[],
            class,
            on,
            creates: None,
            count: Count::None,
            replay: Replay::Call,
            resets: false,
            span: None,
        }
    }
    /// Recorded from device creation on, on an object of kind `on`.
    const fn always(name: &'static str, on: usize) -> Info {
        Info::new(name, Class::Always, on)
    }
    /// Recorded within the captured frames.
    const fn frames(name: &'static str, on: usize) -> Info {
        Info::new(name, Class::Frames, on)
    }
    const fn creates(mut self, kind: usize) -> Info {
        self.creates = Some(kind);
        self
    }
    const fn draws(mut self) -> Info {
        self.count = Count::Draw;
        self
    }
    const fn dispatches(mut self) -> Info {
        self.count = Count::Dispatch;
        self
    }
    const fn replay(mut self, replay: Replay) -> Info {
        self.replay = replay;
        self
    }
    const fn resets(mut self) -> Info {
        self.resets = true;
        self
    }
    const fn span(mut self, span: SpanOf) -> Info {
        self.span = Some(span);
        self
    }
    const fn with(mut self, codecs: &'static [Codec]) -> Info {
        self.codecs = codecs;
        self
    }
}

/// The release that frees an object, which `record` wraps for every kind
/// (slot 2 of every table): `(this)`, recorded only when it frees.
pub(crate) const fn release_info() -> Info {
    Info::always("object.release", usize::MAX).with(&[Codec::Object])
}

/// One recorded method: its description, the function, the shim a
/// recording table holds for it, and the replay's call.
pub(crate) struct Method {
    pub(crate) info: &'static Info,
    pub(crate) function: *const (),
    pub(crate) shim: *const (),
    pub(crate) call: fn(&[u64]) -> u64,
}

// SAFETY: function addresses and static descriptions only.
unsafe impl Sync for Method {}

/// One `methods!` line: `info => path(arg: type = codec, ...) -> result`.
macro_rules! method {
    ($info:expr => $path:path, ($($arg:ident : $ty:ty = $codec:expr),* $(,)?) $(-> $ret:ty)?) => {{
        static INFO: Info = $info.with(&[$($codec),*]);
        #[allow(clippy::too_many_arguments)] // the method's own arguments
        extern "win64" fn shim($($arg: $ty),*) $(-> $ret)? {
            let token = super::record::enter(&INFO);
            let r = $path($($arg),*);
            if let Some(token) = token {
                super::record::leave(token, &INFO, &[$(Bits::bits($arg)),*], Bits::bits(r));
            }
            r
        }
        #[allow(clippy::unused_unit)]
        fn call(words: &[u64]) -> u64 {
            let mut words = words.iter().copied();
            Bits::bits($path($(<$ty as Bits>::from_bits(words.next().unwrap_or(0))),*))
        }
        Method {
            info: &INFO,
            function: $path as *const (),
            shim: shim as *const (),
            call,
        }
    }};
}

macro_rules! methods {
    ($($info:expr => $path:path, ($($args:tt)*) $(-> $ret:ty)?;)*) => {
        /// Every recorded method.
        pub(crate) static METHODS: &[Method] = &[$(method!($info => $path, ($($args)*) $(-> $ret)?)),*];
    };
}

use Codec::{Null as N, Object as O, Out as OUT, Value as V};

/// A pointer argument encoded by `encoder`.
const fn node(encoder: Encoder) -> Codec {
    Codec::Node(encoder)
}

type Iid = crate::object::Iid;
type Hr = crate::object::HRESULT;

methods! {
    // Device: creation, views, descriptor copies.
    Info::always("device.create_queue", DEVICE).creates(QUEUE) => queue::create,
        (this: This = O, desc: *const queue::QueueDesc = node(one::<16>), iid: *const Iid = node(one::<16>), out: *mut This = OUT) -> Hr;
    Info::always("device.create_queue_x", DEVICE).creates(QUEUE) => queue::create_x,
        (this: This = O, desc: *const queue::QueueDescX = node(one::<16>), iid: *const Iid = node(one::<16>), out: *mut This = OUT) -> Hr;
    Info::always("device.create_allocator", DEVICE).creates(ALLOCATOR) => list::create_allocator,
        (this: This = O, kind: u32 = V, iid: *const Iid = node(one::<16>), out: *mut This = OUT) -> Hr;
    Info::always("device.create_list", DEVICE).creates(LIST) => list::create_list,
        (this: This = O, nodes: u32 = V, kind: u32 = V, allocator: This = O, pipeline: This = O,
         iid: *const Iid = node(one::<16>), out: *mut This = OUT) -> Hr;
    Info::always("device.create_list_x", DEVICE).creates(LIST) => list::create_list_x,
        (this: This = O, desc: *const list::ListDesc = node(one::<16>), allocator: This = O, pipeline: This = O,
         iid: *const Iid = node(one::<16>), out: *mut This = OUT) -> Hr;
    Info::always("device.create_graphics_pipeline", DEVICE).creates(PIPELINE) => pipeline::create_graphics,
        (this: This = O, desc: *const pipeline::GraphicsHead = node(graphics_head),
         iid: *const Iid = node(one::<16>), out: *mut This = OUT) -> Hr;
    Info::always("device.create_compute_pipeline", DEVICE).creates(PIPELINE) => pipeline::create_compute,
        (this: This = O, desc: *const pipeline::ComputeHead = node(compute_head),
         iid: *const Iid = node(one::<16>), out: *mut This = OUT) -> Hr;
    Info::always("device.create_compute_pipeline_x", DEVICE).creates(PIPELINE) => pipeline::create_compute_x,
        (this: This = O, desc: *const pipeline::ComputeHead = node(compute_head), extensions: u32 = V,
         extended: *const u8 = N, iid: *const Iid = node(one::<16>), out: *mut This = OUT) -> Hr;
    Info::always("device.create_pipeline_state", DEVICE).creates(PIPELINE) => pipeline::create_stream,
        (this: This = O, desc: *const pipeline::StreamDesc = node(stream_desc),
         iid: *const Iid = node(one::<16>), out: *mut This = OUT) -> Hr;
    // The plain description and the newer titles' placement after it.
    Info::always("device.create_descriptor_heap", DEVICE).creates(DESCRIPTOR_HEAP) => descriptor::create_heap,
        (this: This = O, desc: *const descriptor::HeapDesc = node(one::<32>), iid: *const Iid = node(one::<16>),
         out: *mut This = OUT) -> Hr;
    Info::always("device.create_root_signature", DEVICE).creates(ROOT_SIGNATURE) => root::create,
        (this: This = O, nodes: u32 = V, blob: *const u8 = node(sized::<3>), size: usize = V,
         iid: *const Iid = node(one::<16>), out: *mut This = OUT) -> Hr;
    Info::always("device.create_cbv", DEVICE) => descriptor::create_cbv,
        (this: This = O, desc: *const [u32; 4] = node(one::<16>), handle: u64 = V);
    Info::always("device.create_srv", DEVICE) => descriptor::create_srv,
        (this: This = O, resource: This = O, desc: *const [u32; 10] = node(one::<40>), handle: u64 = V);
    Info::always("device.create_uav", DEVICE) => descriptor::create_uav,
        (this: This = O, resource: This = O, counter: This = O, desc: *const [u32; 10] = node(one::<40>),
         handle: u64 = V);
    Info::always("device.create_rtv", DEVICE) => descriptor::create_rtv,
        (this: This = O, resource: This = O, desc: *const [u32; 6] = node(one::<24>), handle: u64 = V);
    Info::always("device.create_dsv", DEVICE) => descriptor::create_dsv,
        (this: This = O, resource: This = O, desc: *const [u32; 6] = node(one::<24>), handle: u64 = V);
    Info::always("device.create_sampler", DEVICE) => descriptor::create_sampler,
        (this: This = O, desc: *const [u32; 13] = node(one::<52>), handle: u64 = V);
    Info::always("device.create_sampler_x", DEVICE) => descriptor::create_sampler_x,
        (this: This = O, desc: *const [u32; 27] = node(one::<108>), handle: u64 = V);
    Info::always("device.create_placed_srv", DEVICE) => descriptor::create_placed_srv,
        (this: This = O, resource: *const [u32; 14] = node(one::<56>), desc: *const [u32; 16] = node(one::<64>),
         handle: u64 = V);
    Info::always("device.create_placed_uav", DEVICE) => descriptor::create_placed_uav,
        (this: This = O, resource: *const [u32; 14] = node(one::<56>), desc: *const [u32; 16] = node(one::<64>),
         handle: u64 = V);
    Info::always("device.copy_descriptors_simple", DEVICE) => descriptor::copy_simple,
        (this: This = O, count: u32 = V, dst: u64 = V, src: u64 = V, kind: u32 = V);
    Info::always("device.copy_descriptors", DEVICE) => descriptor::copy,
        (this: This = O, dst_ranges: u32 = V, dst_starts: *const u64 = node(items::<8, 1>),
         dst_sizes: *const u32 = node(items::<4, 1>), src_ranges: u32 = V, src_starts: *const u64 = node(items::<8, 4>),
         src_sizes: *const u32 = node(items::<4, 4>), kind: u32 = V);
    // Resources and heaps.
    Info::always("device.create_committed_resource", DEVICE).creates(RESOURCE) => resource::create_committed,
        (this: This = O, heap: *const resource::HeapProperties = node(one::<20>), heap_flags: u32 = V,
         desc: *const resource::ResourceDesc = node(one::<56>), state: u32 = V,
         clear: *const std::ffi::c_void = node(clear_value::<3>), iid: *const Iid = node(one::<16>),
         out: *mut This = OUT) -> Hr;
    Info::always("device.create_committed_resource3", DEVICE).creates(RESOURCE) => resource::create_committed3,
        (this: This = O, heap: *const resource::HeapProperties = node(one::<20>), heap_flags: u32 = V,
         desc: *const resource::ResourceDesc = node(one::<56>), layout: u32 = V,
         clear: *const std::ffi::c_void = node(clear_value::<3>), protected: This = N,
         castable_count: u32 = V, castable: *const u32 = N, iid: *const Iid = node(one::<16>),
         out: *mut This = OUT) -> Hr;
    Info::always("device.create_heap", DEVICE).creates(HEAP) => resource::create_heap,
        (this: This = O, desc: *const resource::HeapDesc = node(one::<48>), iid: *const Iid = node(one::<16>),
         out: *mut This = OUT) -> Hr;
    Info::always("device.create_placed_resource", DEVICE).creates(RESOURCE) => resource::create_placed,
        (this: This = O, heap: This = O, offset: u64 = V, desc: *const resource::ResourceDesc = node(one::<56>),
         state: u32 = V, clear: *const std::ffi::c_void = node(clear_value::<3>),
         iid: *const Iid = node(one::<16>), out: *mut This = OUT) -> Hr;
    Info::always("device.create_resource_at", DEVICE).creates(RESOURCE) => resource::create_at_address,
        (this: This = O, address: u64 = V, desc: *const resource::ResourceDesc = node(one::<56>), layout: u32 = V,
         clear: *const std::ffi::c_void = node(clear_value::<2>), iid: *const Iid = node(one::<16>),
         out: *mut This = OUT) -> Hr;
    Info::always("device.create_fence", DEVICE).creates(FENCE) => fence::create,
        (this: This = O, initial: u64 = V, flags: u32 = V, iid: *const Iid = node(one::<16>), out: *mut This = OUT) -> Hr;
    Info::always("device.create_query_heap", DEVICE).creates(QUERY_HEAP) => query::create,
        (this: This = O, desc: *const query::Desc = node(one::<12>), iid: *const Iid = node(one::<16>),
         out: *mut This = OUT) -> Hr;
    Info::always("device.create_command_signature", DEVICE).creates(COMMAND_SIGNATURE) => signature::create,
        (this: This = O, desc: *const signature::Desc = node(signature_desc), root: This = O,
         iid: *const Iid = node(one::<16>), out: *mut This = OUT) -> Hr;

    // Command lists.
    Info::frames("list.close", LIST) => list::close, (this: This = O) -> Hr;
    Info::frames("list.reset", LIST).resets() => list::reset,
        (this: This = O, allocator: This = O, pipeline: This = O) -> Hr;
    Info::frames("list.reset_x", LIST).resets() => list::reset_x,
        (this: This = O, allocator: This = O, pipeline: This = O, flags: u32 = V) -> Hr;
    Info::frames("list.draw", LIST).draws() => list::state::draw,
        (this: This = O, vertices: u32 = V, instances: u32 = V, first: u32 = V, first_instance: u32 = V);
    Info::frames("list.draw_indexed", LIST).draws() => list::state::draw_indexed,
        (this: This = O, indices: u32 = V, instances: u32 = V, first: u32 = V, base: i32 = V,
         first_instance: u32 = V);
    Info::frames("list.dispatch", LIST).dispatches() => list::state::dispatch,
        (this: This = O, x: u32 = V, y: u32 = V, z: u32 = V);
    Info::frames("list.dispatch_x", LIST).dispatches() => list::dispatch_x,
        (this: This = O, x: u32 = V, y: u32 = V, z: u32 = V, flags: u32 = V);
    Info::frames("list.dispatch_mesh", LIST).draws() => list::state::dispatch_mesh,
        (this: This = O, x: u32 = V, y: u32 = V, z: u32 = V);
    Info::frames("list.dispatch_mesh_x", LIST).draws() => list::state::dispatch_mesh_x,
        (this: This = O, x: u32 = V, flags: u64 = V, indirect: u64 = V, payload: u64 = V);
    Info::frames("list.execute_indirect", LIST).draws() => list::execute_indirect,
        (this: This = O, signature: This = O, max: u32 = V, arguments: This = O, offset: u64 = V,
         count: This = O, count_offset: u64 = V);
    Info::frames("list.copy_buffer_region", LIST) => list::copy_buffer_region,
        (this: This = O, dst: This = O, dst_offset: u64 = V, src: This = O, src_offset: u64 = V, len: u64 = V);
    Info::frames("list.copy_texture_region", LIST) => list::copy_texture_region,
        (this: This = O, dst: *const list::CopyLocation = node(copy_location), x: u32 = V,
         y: u32 = V, z: u32 = V, src: *const list::CopyLocation = node(copy_location),
         source_box: *const [u32; 6] = node(one::<24>));
    Info::frames("list.copy_texture_region_x", LIST) => list::copy_texture_region_x,
        (this: This = O, dst: *const list::CopyLocation = node(copy_location), x: u32 = V,
         y: u32 = V, z: u32 = V, src: *const list::CopyLocation = node(copy_location),
         source_box: *const [u32; 6] = node(one::<24>), flags: u32 = V);
    Info::frames("list.copy_resource", LIST) => list::copy_resource,
        (this: This = O, dst: This = O, src: This = O);
    Info::frames("list.copy_resource_x", LIST) => list::copy_resource_x,
        (this: This = O, dst: This = O, src: This = O, flags: u32 = V);
    Info::frames("list.resolve", LIST) => list::resolve,
        (this: This = O, dst: This = O, dst_sub: u32 = V, src: This = O, src_sub: u32 = V, format: u32 = V);
    Info::frames("list.copy_memory", LIST) => list::copy_memory,
        (this: This = O, dst: u64 = V, src: u64 = V, len: u64 = V, flags: u32 = V);
    Info::frames("list.resolve_queries", LIST) => list::resolve_queries,
        (this: This = O, heap: This = O, kind: u32 = V, first: u32 = V, count: u32 = V, buffer: This = O,
         offset: u64 = V);
    Info::frames("list.write32", LIST) => list::write32,
        (this: This = O, address: u64 = V, value: u32 = V, flush: u32 = V, flags: u32 = V);
    Info::frames("list.write64", LIST) => list::write64,
        (this: This = O, address: u64 = V, value: u64 = V, flush: u32 = V, flags: u32 = V);
    // Waits for memory values: the list is cut there and its queue stands
    // until the value is in memory (`queue::cuts`).
    Info::frames("list.wait_value", LIST) => list::wait_value,
        (this: This = O, address: u64 = V, comparison: u32 = V, reference: u64 = V);
    Info::frames("list.wait_value64", LIST) => list::wait_value64,
        (this: This = O, address: u64 = V, comparison: u32 = V, reference: u64 = V);
    Info::frames("list.barrier", LIST) => list::barrier,
        (this: This = O, count: u32 = V, barriers: *const list::Barrier = node(barriers)) -> u32;
    // The groups are not read (only their count), and their layout past
    // buffer barriers is not known: not followed.
    Info::frames("list.barrier_groups", LIST) => list::barrier_groups,
        (this: This = O, count: u32 = V, groups: *const u8 = N);
    Info::frames("list.sync", LIST) => list::sync,
        (this: This = O, flags: u32 = V, control: u32 = V, address: u64 = V, size: u64 = V);
    Info::frames("list.allocate_upload", LIST).replay(Replay::Upload).span(upload_span) => list::allocate_upload,
        (this: This = O, size: u64 = V, alignment: u64 = V) -> *mut u8;
    Info::frames("list.set_pipeline", LIST) => list::set_pipeline, (this: This = O, pipeline: This = O);
    Info::frames("list.topology", LIST) => list::state::topology, (this: This = O, topology: u32 = V);
    Info::frames("list.viewports", LIST) => list::state::viewports,
        (this: This = O, count: u32 = V,
         viewports: *const windows::Win32::Graphics::Direct3D12::D3D12_VIEWPORT = node(items::<24, 1>));
    Info::frames("list.scissors", LIST) => list::state::scissors,
        (this: This = O, count: u32 = V, rects: *const windows::Win32::Foundation::RECT = node(items::<16, 1>));
    Info::frames("list.blend_factor", LIST) => list::state::blend_factor,
        (this: This = O, factor: *const [f32; 4] = node(one::<16>));
    Info::frames("list.stencil_ref", LIST) => list::state::stencil_ref, (this: This = O, reference: u32 = V);
    Info::frames("list.depth_bounds", LIST) => list::state::depth_bounds,
        (this: This = O, min: f32 = V, max: f32 = V);
    Info::frames("list.heaps", LIST) => list::state::heaps,
        (this: This = O, count: u32 = V, heaps: *const This = node(objects::<1>));
    Info::frames("list.compute_table", LIST) => list::state::compute_table,
        (this: This = O, slot: u32 = V, handle: u64 = V);
    Info::frames("list.graphics_table", LIST) => list::state::graphics_table,
        (this: This = O, slot: u32 = V, handle: u64 = V);
    Info::frames("list.compute_constant", LIST) => list::state::compute_constant,
        (this: This = O, slot: u32 = V, value: u32 = V, offset: u32 = V);
    Info::frames("list.graphics_constant", LIST) => list::state::graphics_constant,
        (this: This = O, slot: u32 = V, value: u32 = V, offset: u32 = V);
    Info::frames("list.compute_constants", LIST) => list::state::compute_constants,
        (this: This = O, slot: u32 = V, count: u32 = V, values: *const u32 = node(items::<4, 2>), offset: u32 = V);
    Info::frames("list.graphics_constants", LIST) => list::state::graphics_constants,
        (this: This = O, slot: u32 = V, count: u32 = V, values: *const u32 = node(items::<4, 2>), offset: u32 = V);
    Info::frames("list.compute_view", LIST) => list::state::compute_view,
        (this: This = O, slot: u32 = V, address: u64 = V);
    Info::frames("list.graphics_view", LIST) => list::state::graphics_view,
        (this: This = O, slot: u32 = V, address: u64 = V);
    Info::frames("list.index_buffer", LIST) => list::state::index_buffer,
        (this: This = O, view: *const crate::draw::IndexView = node(one::<16>));
    Info::frames("list.vertex_buffers", LIST) => list::state::vertex_buffers,
        (this: This = O, start: u32 = V, count: u32 = V, views: *const crate::draw::VertexView = node(items::<16, 2>));
    Info::frames("list.targets", LIST) => list::state::targets,
        (this: This = O, count: u32 = V, handles: *const u64 = node(target_handles), one_range: i32 = V,
         depth: *const u64 = node(one::<8>));
    Info::frames("list.clear_rtv", LIST) => list::clear_rtv,
        (this: This = O, handle: u64 = V, color: *const [f32; 4] = node(one::<16>), count: u32 = V,
         rects: *const list::Rect = node(items::<16, 3>));
    Info::frames("list.clear_dsv", LIST) => list::clear_dsv,
        (this: This = O, handle: u64 = V, flags: u32 = V, depth: f32 = V, stencil: u8 = V, count: u32 = V,
         rects: *const list::Rect = node(items::<16, 5>));

    // Queues and fences.
    Info::frames("queue.execute", QUEUE).replay(Replay::Execute) => queue::execute,
        (this: This = O, count: u32 = V, lists: *const This = node(objects::<1>));
    Info::frames("queue.execute_x", QUEUE).replay(Replay::Execute) => queue::execute_x,
        (this: This = O, count: u32 = V, lists: *const This = node(objects::<1>), token: u64 = V, flags: u32 = V);
    // A queue that waits holds what it is given until the fence is there.
    Info::frames("queue.wait", QUEUE) => queue::wait, (this: This = O, fence: This = O, value: u64 = V) -> Hr;
    Info::frames("queue.signal", QUEUE) => queue::signal, (this: This = O, fence: This = O, value: u64 = V) -> Hr;
    Info::frames("queue.signal2_x", QUEUE) => queue::signal2_x,
        (this: This = O, fence: This = O, value: u64 = V, bottom: *const u8 = N, top: *const u8 = N) -> Hr;
    Info::frames("queue.present", QUEUE).replay(Replay::Present) => queue::present,
        (this: This = O, planes: u32 = V, plane: *const queue::Plane = node(first_plane),
         parameters: *const u8 = N) -> Hr;
    Info::frames("fence.signal", FENCE) => fence::signal, (this: This = O, value: u64 = V) -> Hr;
}

// The sizes the lines above read (`one::<N>`, `items::<SIZE, _>`), as the
// methods' own types have them.
const _: () = {
    assert!(size_of::<resource::ResourceDesc>() == 56);
    assert!(size_of::<resource::HeapProperties>() == 20);
    assert!(size_of::<resource::HeapDesc>() == 48);
    // The description, then the newer titles' placement (address, size).
    assert!(size_of::<descriptor::HeapDesc>() + 16 == 32);
    assert!(size_of::<queue::QueueDesc>() == 16);
    assert!(size_of::<queue::QueueDescX>() == 16);
    assert!(size_of::<list::ListDesc>() == 16);
    assert!(size_of::<query::Desc>() == 12);
    assert!(size_of::<crate::draw::IndexView>() == 16);
    assert!(size_of::<crate::draw::VertexView>() == 16);
    assert!(size_of::<list::Rect>() == 16);
};

/// The recorded method whose function is `function`.
pub(crate) fn by_function(function: *const ()) -> Option<&'static Method> {
    static INDEX: std::sync::OnceLock<std::collections::HashMap<usize, usize>> = std::sync::OnceLock::new();
    let index = INDEX.get_or_init(|| {
        METHODS
            .iter()
            .enumerate()
            .map(|(i, m)| (m.function as usize, i))
            .collect()
    });
    index.get(&(function as usize)).map(|&i| &METHODS[i])
}

/// The index in [`METHODS`] of the method described by `info`.
pub(crate) fn index_of(info: &'static Info) -> Option<usize> {
    static INDEX: std::sync::OnceLock<std::collections::HashMap<usize, usize>> = std::sync::OnceLock::new();
    let index = INDEX.get_or_init(|| {
        METHODS
            .iter()
            .enumerate()
            .map(|(i, m)| (std::ptr::from_ref(m.info) as usize, i))
            .collect()
    });
    index.get(&(std::ptr::from_ref(info) as usize)).copied()
}

/// The recorded method named `name`.
pub(crate) fn by_name(name: &str) -> Option<&'static Method> {
    METHODS.iter().find(|m| m.info.name == name)
}

/// Bytes of a node: inline, or in the blob store when big.
fn data(cx: &mut dyn Context, bytes: Vec<u8>) -> Node {
    if bytes.len() > INLINE_LIMIT {
        let data = cx.blob(&bytes);
        Node { data, fixes: Vec::new() }
    } else {
        Node::inline(bytes)
    }
}

/// `len` bytes the title passes at `at`.
fn read(at: u64, len: usize) -> Vec<u8> {
    if len == 0 {
        return Vec::new();
    }
    // SAFETY: the method just read the same bytes from the title's pointer.
    unsafe { std::slice::from_raw_parts(at as *const u8, len) }.to_vec()
}

fn word(bytes: &[u8], at: usize) -> u64 {
    bytes
        .get(at..at + 8)
        .map_or(0, |b| u64::from_le_bytes(b.try_into().expect("8 bytes")))
}

fn word32(bytes: &[u8], at: usize) -> u32 {
    bytes
        .get(at..at + 4)
        .map_or(0, |b| u32::from_le_bytes(b.try_into().expect("4 bytes")))
}

/// The object pointer at `at` in `bytes`, as a fix-up (none for null).
fn object_at(cx: &mut dyn Context, node: &mut Node, bytes: &[u8], at: usize) {
    let p = word(bytes, at);
    if p != 0 && at + 8 <= bytes.len() {
        node.fixes.push((at as u32, cx.object(p)));
    }
}

/// The pointer at `at` in `bytes`: what `child` makes of it, or null.
fn pointer_at(
    node: &mut Node,
    bytes: &[u8],
    at: usize,
    child: impl FnOnce(u64) -> Option<Node>,
) {
    let p = word(bytes, at);
    if at + 8 > bytes.len() {
        return;
    }
    let fix = if p == 0 { None } else { child(p) };
    node.fixes.push((at as u32, fix.map_or(Fix::Null, Fix::Node)));
}

/// Sorts fix-ups by offset, as the format wants them.
fn sorted(mut node: Node) -> Node {
    node.fixes.sort_by_key(|&(at, _)| at);
    node
}

/// `N` bytes.
fn one<const N: usize>(cx: &mut dyn Context, at: u64, _: &[u64]) -> Option<Node> {
    Some(data(cx, read(at, N)))
}

/// Items of `SIZE` bytes, as many as argument `COUNT` says.
fn items<const SIZE: usize, const COUNT: usize>(cx: &mut dyn Context, at: u64, words: &[u64]) -> Option<Node> {
    let count = words.get(COUNT).copied().unwrap_or(0) as u32 as usize;
    Some(data(cx, read(at, count * SIZE)))
}

/// As many bytes as argument `SIZE` says.
fn sized<const SIZE: usize>(cx: &mut dyn Context, at: u64, words: &[u64]) -> Option<Node> {
    let len = words.get(SIZE).copied().unwrap_or(0) as usize;
    Some(data(cx, read(at, len)))
}

/// Object pointers, as many as argument `COUNT` says.
fn objects<const COUNT: usize>(cx: &mut dyn Context, at: u64, words: &[u64]) -> Option<Node> {
    let count = words.get(COUNT).copied().unwrap_or(0) as u32 as usize;
    let bytes = read(at, count * 8);
    let mut node = Node::inline(bytes.clone());
    for i in 0..count {
        object_at(cx, &mut node, &bytes, i * 8);
    }
    Some(node)
}

/// A clear value: read for textures only, as the creation does
/// (argument `DESC` is the resource description; dimension 1 is a buffer).
fn clear_value<const DESC: usize>(cx: &mut dyn Context, at: u64, words: &[u64]) -> Option<Node> {
    let desc = words.get(DESC).copied().unwrap_or(0);
    // SAFETY: the creation read the description's first word.
    let dimension = (desc != 0).then(|| unsafe { (desc as *const u32).read_unaligned() });
    const BUFFER: u32 = 1;
    (dimension.is_some_and(|d| d != BUFFER)).then(|| data(cx, read(at, 20)))
}

/// Shader bytecode at `at` of `bytes` (pointer, size): its own node.
fn bytecode(cx: &mut dyn Context, node: &mut Node, bytes: &[u8], at: usize) {
    let size = word(bytes, at + 8) as usize;
    pointer_at(node, bytes, at, |p| (size > 0).then(|| data(cx, read(p, size))));
}

/// The graphics description as `pipeline::create_graphics` reads it: the
/// root signature, then five stages.
fn graphics_head(cx: &mut dyn Context, at: u64, _: &[u64]) -> Option<Node> {
    const LEN: usize = 8 + 5 * 16;
    const _: () = assert!(size_of::<pipeline::GraphicsHead>() == LEN);
    let bytes = read(at, LEN);
    let mut node = Node::inline(bytes.clone());
    object_at(cx, &mut node, &bytes, 0);
    for stage in 0..5 {
        bytecode(cx, &mut node, &bytes, 8 + stage * 16);
    }
    Some(sorted(node))
}

/// The compute description: root signature, then the one stage.
fn compute_head(cx: &mut dyn Context, at: u64, _: &[u64]) -> Option<Node> {
    const _: () = assert!(size_of::<pipeline::ComputeHead>() == 24);
    let bytes = read(at, 24);
    let mut node = Node::inline(bytes.clone());
    object_at(cx, &mut node, &bytes, 0);
    bytecode(cx, &mut node, &bytes, 8);
    Some(sorted(node))
}

/// A stream description `(size, stream)`; the stream's subobjects as
/// `pipeline::create_stream` walks them, their pointers followed (root
/// signature, shaders, input layout) or set to null where nothing reads
/// them (stream output, cached blob, view instancing).
fn stream_desc(cx: &mut dyn Context, at: u64, _: &[u64]) -> Option<Node> {
    const _: () = assert!(size_of::<pipeline::StreamDesc>() == 16);
    let head = read(at, 16);
    let size = (word(&head, 0) as usize).min(super::format::NODE_LIMIT);
    let mut node = Node::inline(head.clone());
    pointer_at(&mut node, &head, 8, |p| Some(stream(cx, p, size)));
    Some(node)
}

fn stream(cx: &mut dyn Context, at: u64, size: usize) -> Node {
    let bytes = read(at, size);
    let mut node = Node::inline(bytes.clone());
    let mut off = 0;
    while off + 8 <= size {
        let kind = word32(&bytes, off);
        let Some((len, stage)) = pipeline::subobject(kind) else {
            break;
        };
        if off + len > size {
            break;
        }
        match kind {
            0 => object_at(cx, &mut node, &bytes, off + 8),
            12 => {
                let count = word32(&bytes, off + 16) as usize;
                pointer_at(&mut node, &bytes, off + 8, |p| Some(input_layout(cx, p, count)));
            }
            7 => {
                pointer_at(&mut node, &bytes, off + 8, |_| None);
                pointer_at(&mut node, &bytes, off + 24, |_| None);
            }
            19 => pointer_at(&mut node, &bytes, off + 8, |_| None),
            22 => pointer_at(&mut node, &bytes, off + 16, |_| None),
            _ if stage.is_some() => bytecode(cx, &mut node, &bytes, off + 8),
            _ => {}
        }
        off += len;
    }
    // Inline even when big: the fix-ups are what matters, and streams are
    // small (shader bytes went to blobs).
    sorted(node)
}

/// Input elements, 32 bytes each, a semantic name first.
fn input_layout(_: &mut dyn Context, at: u64, count: usize) -> Node {
    let bytes = read(at, count * 32);
    let mut node = Node::inline(bytes.clone());
    for i in 0..count {
        pointer_at(&mut node, &bytes, i * 32, |p| Some(Node::inline(c_string(p))));
    }
    node
}

/// A NUL-terminated name, with its NUL (at most 256 bytes).
fn c_string(at: u64) -> Vec<u8> {
    let mut name = Vec::new();
    for i in 0..256 {
        // SAFETY: the pipeline creation read the same name.
        let b = unsafe { *((at + i) as *const u8) };
        name.push(b);
        if b == 0 {
            return name;
        }
    }
    name.push(0);
    name
}

/// A command signature description: stride, count, arguments, nodes.
fn signature_desc(cx: &mut dyn Context, at: u64, _: &[u64]) -> Option<Node> {
    const _: () = assert!(size_of::<signature::Desc>() == 24);
    let bytes = read(at, 24);
    let count = word32(&bytes, 4) as usize;
    let mut node = Node::inline(bytes.clone());
    pointer_at(&mut node, &bytes, 8, |p| (count > 0).then(|| data(cx, read(p, count * 16))));
    Some(node)
}

/// A texture copy location: the resource, then a subresource or footprint.
fn copy_location(cx: &mut dyn Context, at: u64, _: &[u64]) -> Option<Node> {
    const LEN: usize = size_of::<list::CopyLocation>();
    let bytes = read(at, LEN);
    let mut node = Node::inline(bytes.clone());
    object_at(cx, &mut node, &bytes, 0);
    Some(node)
}

/// Resource barriers (argument 1 counts them): transitions and UAV
/// barriers name one resource, aliasing barriers two.
fn barriers(cx: &mut dyn Context, at: u64, words: &[u64]) -> Option<Node> {
    const LEN: usize = 32;
    const _: () = assert!(size_of::<list::Barrier>() == LEN);
    let count = words.get(1).copied().unwrap_or(0) as u32 as usize;
    let bytes = read(at, count * LEN);
    let mut node = Node::inline(bytes.clone());
    for i in 0..count {
        let b = i * LEN;
        object_at(cx, &mut node, &bytes, b + 8);
        const ALIASING: u32 = 1;
        if word32(&bytes, b) == ALIASING {
            object_at(cx, &mut node, &bytes, b + 16);
        }
    }
    Some(sorted(node))
}

const MAX_RENDER_TARGETS: usize =
    windows::Win32::Graphics::Direct3D12::D3D12_SIMULTANEOUS_RENDER_TARGET_COUNT as usize;

/// `OMSetRenderTargets`'s handles: one with a single range, else as many
/// as argument 1 says (at most eight, as the method reads).
fn target_handles(cx: &mut dyn Context, at: u64, words: &[u64]) -> Option<Node> {
    let count = (words.get(1).copied().unwrap_or(0) as u32 as usize).min(MAX_RENDER_TARGETS);
    let one_range = words.get(3).copied().unwrap_or(0) as u32 != 0;
    let n = if count == 0 { 0 } else if one_range { 1 } else { count };
    Some(data(cx, read(at, n * 8)))
}

/// The present's first plane (all the present reads): frame token, then
/// its resources.
fn first_plane(cx: &mut dyn Context, at: u64, words: &[u64]) -> Option<Node> {
    if words.get(1).copied().unwrap_or(0) as u32 == 0 {
        return None;
    }
    let bytes = read(at, 24);
    let count = (word32(&bytes, 8) as usize).min(16);
    let mut node = Node::inline(bytes.clone());
    pointer_at(&mut node, &bytes, 16, |p| {
        let inner = read(p, count * 8);
        let mut child = Node::inline(inner.clone());
        for i in 0..count {
            object_at(cx, &mut child, &inner, i * 8);
        }
        Some(child)
    });
    Some(node)
}

/// List upload memory: the block the title writes and the GPU reads.
fn upload_span(words: &[u64], result: u64) -> Option<(u64, u64)> {
    (result != 0).then(|| (result, words.get(1).copied().unwrap_or(0)))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Objects by address, blobs kept in memory.
    #[derive(Default)]
    struct Fake {
        objects: Vec<u64>,
        blobs: Vec<Vec<u8>>,
    }

    impl Context for Fake {
        fn object(&mut self, p: u64) -> Fix {
            match self.objects.iter().position(|&o| o == p) {
                Some(i) => Fix::Object(i as u32 + 1),
                None => Fix::Unknown(p),
            }
        }
        fn blob(&mut self, bytes: &[u8]) -> NodeData {
            self.blobs.push(bytes.to_vec());
            NodeData::Blob(*blake3::hash(bytes).as_bytes(), bytes.len() as u32)
        }
    }

    #[test]
    fn every_method_is_named_once_and_found_by_its_function() {
        let mut names: Vec<&str> = METHODS.iter().map(|m| m.info.name).collect();
        names.sort_unstable();
        let before = names.len();
        names.dedup();
        assert_eq!(names.len(), before, "a name used twice");
        for m in METHODS {
            assert!(std::ptr::eq(by_function(m.function).unwrap(), m), "{}", m.info.name);
            assert!(std::ptr::eq(by_name(m.info.name).unwrap(), m));
            // `this` first, an object.
            assert!(matches!(m.info.codecs.first(), Some(Codec::Object)), "{}", m.info.name);
            let outs = m.info.codecs.iter().filter(|c| matches!(c, Codec::Out)).count();
            assert_eq!(outs, usize::from(m.info.creates.is_some()), "{}", m.info.name);
        }
    }

    #[test]
    fn words_round_trip_through_bits() {
        assert_eq!(<f32 as Bits>::from_bits(1.5f32.bits()), 1.5);
        assert_eq!(<i32 as Bits>::from_bits((-3i32).bits()), -3);
        assert_eq!(<u8 as Bits>::from_bits(200u8.bits()), 200);
        let p = 0x1234 as *const u8;
        assert_eq!(<*const u8 as Bits>::from_bits(p.bits()), p);
    }

    #[test]
    fn barriers_name_their_resources() {
        // A transition on resource A, an aliasing barrier between B and an
        // unknown object, a UAV barrier on every resource (null).
        let (a, b) = (0x1000u64, 0x2000u64);
        let mut raw = Vec::new();
        for (kind, first, second) in [(0u32, a, 0xffff_ffffu64), (1, b, 0x9999), (2, 0, 0)] {
            raw.extend(kind.to_le_bytes());
            raw.extend(0u32.to_le_bytes());
            raw.extend(first.to_le_bytes());
            raw.extend(second.to_le_bytes());
            raw.extend(0u64.to_le_bytes());
        }
        let mut cx = Fake {
            objects: vec![a, b],
            ..Fake::default()
        };
        let node = barriers(&mut cx, raw.as_ptr() as u64, &[0, 3]).unwrap();
        assert_eq!(
            node.fixes,
            vec![(8, Fix::Object(1)), (40, Fix::Object(2)), (48, Fix::Unknown(0x9999))]
        );
        assert_eq!(node.data, NodeData::Inline(raw));
    }

    #[test]
    fn pipeline_streams_follow_their_pointers() {
        let root = 0x5000u64;
        let code = vec![0xabu8; 1000];
        let name = b"TEXCOORD\0".to_vec();
        // One input element naming `name`.
        let mut element = (name.as_ptr() as u64).to_le_bytes().to_vec();
        element.resize(32, 0);
        let mut s = Vec::new();
        // Root signature (16), vertex shader (24), input layout (24),
        // cached blob (24), then an unknown subobject that ends the walk.
        s.extend(0u32.to_le_bytes());
        s.extend(0u32.to_le_bytes());
        s.extend(root.to_le_bytes());
        s.extend(1u32.to_le_bytes());
        s.extend(0u32.to_le_bytes());
        s.extend((code.as_ptr() as u64).to_le_bytes());
        s.extend((code.len() as u64).to_le_bytes());
        s.extend(12u32.to_le_bytes());
        s.extend(0u32.to_le_bytes());
        s.extend((element.as_ptr() as u64).to_le_bytes());
        s.extend(1u64.to_le_bytes());
        s.extend(19u32.to_le_bytes());
        s.extend(0u32.to_le_bytes());
        s.extend(0x7777u64.to_le_bytes());
        s.extend(16u64.to_le_bytes());
        s.extend(999u32.to_le_bytes());
        s.extend([0; 12]);
        let mut desc = (s.len() as u64).to_le_bytes().to_vec();
        desc.extend((s.as_ptr() as u64).to_le_bytes());
        let mut cx = Fake {
            objects: vec![root],
            ..Fake::default()
        };
        let node = stream_desc(&mut cx, desc.as_ptr() as u64, &[]).unwrap();
        let [(8, Fix::Node(stream))] = node.fixes.as_slice() else {
            panic!("{node:?}")
        };
        assert_eq!(stream.data.len(), s.len());
        let offsets: Vec<u32> = stream.fixes.iter().map(|&(at, _)| at).collect();
        assert_eq!(offsets, vec![8, 24, 48, 72]);
        assert_eq!(stream.fixes[0].1, Fix::Object(1));
        let Fix::Node(shader) = &stream.fixes[1].1 else { panic!() };
        assert_eq!(shader.data, NodeData::Blob(*blake3::hash(&code).as_bytes(), 1000));
        assert_eq!(cx.blobs, vec![code.clone()]);
        let Fix::Node(layout) = &stream.fixes[2].1 else { panic!() };
        let Fix::Node(semantic) = &layout.fixes[0].1 else { panic!() };
        assert_eq!(semantic.data, NodeData::Inline(name.clone()));
        assert_eq!(stream.fixes[3].1, Fix::Null, "the cached blob is not followed");
    }

    #[test]
    fn target_handles_are_read_as_the_method_reads_them() {
        let handles = [1u64, 2, 3, 4, 5, 6, 7, 8, 9, 10];
        let at = handles.as_ptr() as u64;
        let mut cx = Fake::default();
        let mut len = |words: &[u64]| target_handles(&mut cx, at, words).unwrap().data.len();
        assert_eq!(len(&[0, 3, 0, 0]), 24);
        assert_eq!(len(&[0, 3, 0, 1]), 8, "one range: the first handle");
        assert_eq!(len(&[0, 10, 0, 0]), 64, "at most eight");
        assert_eq!(len(&[0, 0, 0, 0]), 0);
    }
}
