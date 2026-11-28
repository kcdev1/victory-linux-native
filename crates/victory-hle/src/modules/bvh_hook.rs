//! `XboxBvhBuilder.dll`, the title's ray-tracing structure builder, seen
//! from the outside. With `VICTORY_BVH_HOOK=log` the 7 functions the exe
//! imports from it come here, are logged, and go on to the DLL's own
//! exports (stage S1(a) of the ray-tracing plan,
//! tools/raytracing-plan-2026-11-26.md). Unset, nothing is installed and
//! the exe binds to the DLL directly, as before.
//!
//! The DLL stays the title's: the loader maps it and runs its `DllMain`;
//! only its calls pass through here. run.rs looks the real exports up
//! once the title DLLs are mapped and before any image is bound
//! ([`install`]), and the resolver asks [`lookup`] before anything else.
//! This is not a registry module on purpose: a module serving the DLL
//! would make run.rs's `title_dll` leave the DLL unmapped.
//!
//! Each call logs its kind, its structure count, and the dispatches and
//! indirect executions it recorded (on the calling thread, which is where
//! the DLL records its stages); per structure: top or bottom level, flags,
//! the dest, source and scratch addresses, the instance descs' address or
//! the geometry formats; for `Rehydrate...Batched2X` the `const UINT64*`
//! values; for `GetRaytracingAccelerationStructurePrebuildInfo` the sizes
//! the DLL answered. Per-structure lines stop after [`STRUCTURE_LINES`]
//! of each kind; calls are still listed. The log reads only what the DLL
//! itself reads of the title's structures (for a rehydrate, see
//! [`first_refused`]).
//!
//! The structures are the PC D3D12 ones (d3d12.h) except the console's
//! batched desc, [`BatchedDesc2`], whose layout comes from the DLL's code
//! (addresses below at its preferred base 0x180000000). The DLL reads the
//! PC ones at the same offsets: Inputs.Type at desc+0x08 (0x18000ce77),
//! NumDescs and DescsLayout at +0x10/+0x14, the geometry pointer at +0x18
//! with a 0x38-byte geometry desc (0x180021ac2) or a pointer per geometry
//! (0x180021ad5), and SourceAccelerationStructureData at +0x20
//! (0x18001478a).
//!
//! shortcut: an exception the DLL raises (its exports throw E_INVALIDARG
//! as a C++ exception on bad arguments, e.g. at 0x180021862) now meets our
//! frame, where the exception walk ends unhandled (victory-loader
//! seh.rs); without the hook it would reach the title's handlers. The
//! title has not been seen to pass bad arguments, and the hook is opt-in.
//!
//! `VICTORY_HOST_RT` (off by default) installs the hook too, logging as
//! above, and hands every build, refit, rehydrate, top-level build and
//! copy to `victory_gpu::host_rt`, which builds host DXR structures from
//! them on the title's list at the call ([`host_build`]). The DLL is still
//! called as before.
// Title code calls these through its import table, passing pointers the
// real DLL trusts.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::ffi::c_void;
use std::fmt::Write as _;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

/// The DLL the hook serves.
pub const DLL: &str = "XboxBvhBuilder.dll";

/// The DLL's exports the exe imports (all 7: the import directory of
/// game_scarlett_master.exe), in the order of [`Hook::real`].
const IMPORTS: [&str; 7] = [
    "??0XboxBvhBuilder@@QEAA@PEAUID3D12Device11@@_N@Z",
    "??1XboxBvhBuilder@@QEAA@XZ",
    "?BuildRaytracingAccelerationStructureBatched2X@XboxBvhBuilder@@QEAAXPEAUID3D12GraphicsCommandList6@@IPEBUD3D12XBOX_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_BATCHED_DESC2@@@Z",
    "?CopyRaytracingAccelerationStructure@XboxBvhBuilder@@QEAAXPEAUID3D12GraphicsCommandList4@@_K1W4D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE@@@Z",
    "?GetRaytracingAccelerationStructurePrebuildInfo@XboxBvhBuilder@@QEAAXPEBUD3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS@@PEBUD3D12XBOX_XDXR_STREAM_DESC@@PEAUD3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO@@@Z",
    "?RehydrateRaytracingAccelerationStructureBatched2X@XboxBvhBuilder@@QEAAJPEAUID3D12GraphicsCommandList8@@IPEBUD3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC@@PEB_K@Z",
    "?Set64BitMortonCodes@XboxBvhBuilder@@QEAAX_N@Z",
];
const CONSTRUCT: usize = 0;
const DESTRUCT: usize = 1;
const BUILD: usize = 2;
const COPY: usize = 3;
const PREBUILD: usize = 4;
const REHYDRATE: usize = 5;
const MORTON: usize = 6;
/// Short names for the log, in the order of [`IMPORTS`].
const KINDS: [&str; 7] = [
    "construct",
    "destruct",
    "build-batched2",
    "copy",
    "prebuild-info",
    "rehydrate-batched2",
    "64-bit-morton-codes",
];

/// Per-structure log lines written at most for each kind of call, over
/// the run (a minute of play at about 9 frames a second builds and refits
/// hundreds of structures a frame). Each kind has its own budget, so the
/// rehydrates of streamed static structures cannot use up the lines of
/// the per-frame builds, or the other way round.
pub const STRUCTURE_LINES: usize = 20_000;

/// `D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS` (24 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Inputs {
    /// 0 top level, 1 bottom level.
    pub kind: u32,
    /// `D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS`.
    pub flags: u32,
    /// Instances (top level) or geometries (bottom level).
    pub count: u32,
    /// 0 an array, 1 an array of pointers.
    pub layout: u32,
    /// Top level: the GPU address of the instance descs; bottom level: a
    /// CPU pointer to the geometry descs.
    pub descs: u64,
}

/// `D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC` (48 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BuildDesc {
    pub dest: u64,
    pub inputs: Inputs,
    /// For a rehydrate with no value array, the CPU pointer to the
    /// serialized structure (0x18001478a).
    pub source: u64,
    pub scratch: u64,
}

/// `D3D12XBOX_XDXR_STREAM_DESC` (16 bytes): records of 16 bytes from
/// `address`, `bytes` long. The batched builder walks them from
/// `[desc+0x48]` to `[desc+0x48] + [desc+0x40]` (0x18000ce90-0x18000ced7),
/// reading a type of 0, 1 or 2 from each record's first dword.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StreamDesc {
    pub bytes: u64,
    pub address: u64,
}

/// `D3D12XBOX_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_BATCHED_DESC2`
/// (80 bytes), as the DLL lays it out:
/// - `BuildRaytracingAccelerationStructure` (0x180021610) makes one on
///   its stack from its arguments and calls the batched export with a
///   count of 1: the 48-byte PC desc copied to +0x00 (32 bytes, then 16
///   at +0x20), NumPostbuildInfoDescs to +0x30, 0 to +0x34, the postbuild
///   desc pointer to +0x38, 16 zero bytes to +0x40.
/// - `GetRaytracingAccelerationStructurePrebuildInfo` (0x180021880) makes
///   one with the inputs at +0x08 and its `XDXR_STREAM_DESC` (16 bytes)
///   at +0x40.
/// - The batched export (0x1800216a0) steps through the array 80 bytes a
///   desc (`lea rbx,[rbp+rbp*4]; shl rbx,4`), reads the postbuild count
///   at +0x30 and pointer at +0x38, 16 bytes a postbuild desc with its
///   type at +0x08, and tests the low byte of +0x00 (the dest, which must
///   be 256-byte aligned).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BatchedDesc2 {
    pub desc: BuildDesc,
    pub postbuild_count: u32,
    /// Written 0 by the single build; no read of it was found.
    pub reserved_34: u32,
    /// `const D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC*`.
    pub postbuild: u64,
    pub stream: StreamDesc,
}

/// `D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC`
/// (16 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PostbuildDesc {
    pub dest: u64,
    /// 0 compacted size, 1 tools visualization, 2 serialization, 3 current
    /// size; the DLL skips 0x10 (0x18002177f), a console type.
    pub kind: u32,
    pub pad: u32,
}

/// `D3D12_RAYTRACING_GEOMETRY_DESC` (56 bytes), with the triangles' part
/// of its union; for boxes (kind 1) `transform` is the box count.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GeometryDesc {
    /// 0 triangles, 1 boxes.
    pub kind: u32,
    pub flags: u32,
    pub transform: u64,
    /// DXGI formats.
    pub index_format: u32,
    pub vertex_format: u32,
    pub index_count: u32,
    pub vertex_count: u32,
    pub index_buffer: u64,
    pub vertex_buffer: u64,
    pub vertex_stride: u64,
}

/// `D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO` (24 bytes; the
/// DLL writes exactly +0x00, +0x08 and +0x10, 0x180011b80).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PrebuildInfo {
    pub result_max: u64,
    pub scratch: u64,
    pub update_scratch: u64,
}

const _: () = {
    use std::mem::{offset_of, size_of};
    assert!(size_of::<Inputs>() == 24);
    assert!(size_of::<BuildDesc>() == 48);
    assert!(offset_of!(BuildDesc, inputs) == 0x08);
    assert!(offset_of!(BuildDesc, source) == 0x20);
    assert!(offset_of!(BuildDesc, scratch) == 0x28);
    assert!(size_of::<BatchedDesc2>() == 80);
    assert!(offset_of!(BatchedDesc2, postbuild_count) == 0x30);
    assert!(offset_of!(BatchedDesc2, reserved_34) == 0x34);
    assert!(offset_of!(BatchedDesc2, postbuild) == 0x38);
    assert!(offset_of!(BatchedDesc2, stream) == 0x40);
    assert!(size_of::<PostbuildDesc>() == 16);
    assert!(size_of::<GeometryDesc>() == 0x38);
    assert!(offset_of!(GeometryDesc, index_format) == 0x10);
    assert!(offset_of!(GeometryDesc, vertex_buffer) == 0x28);
    assert!(size_of::<PrebuildInfo>() == 24);
};

/// The real exports, in the order of [`IMPORTS`].
struct Hook {
    real: [usize; 7],
}

static HOOK: OnceLock<Hook> = OnceLock::new();

/// Whether `VICTORY_BVH_HOOK` asks for the hook. Only `log` does for now;
/// any other value but off is reported and leaves the hook out.
fn wanted(text: Option<&str>) -> bool {
    match text.map(str::trim) {
        None | Some("" | "0" | "off") => false,
        Some("log") => true,
        Some(other) => {
            tracing::warn!(value = other, "VICTORY_BVH_HOOK: unknown mode, the hook stays off");
            false
        }
    }
}

/// Installs the hook if `VICTORY_BVH_HOOK` or `VICTORY_HOST_RT` asks for
/// it, with `export` giving the address of each of the DLL's exports by
/// name. All 7 or none: with one missing (or the DLL not mapped) the exe
/// binds as before. Returns whether the hook is in.
pub fn install(export: impl Fn(&str) -> Option<usize>) -> bool {
    (wanted(std::env::var("VICTORY_BVH_HOOK").ok().as_deref()) || victory_gpu::host_rt::on()) && install_with(export)
}

fn install_with(export: impl Fn(&str) -> Option<usize>) -> bool {
    let mut real = [0; 7];
    for (slot, name) in real.iter_mut().zip(IMPORTS) {
        match export(name) {
            Some(address) if address != 0 => *slot = address,
            _ => {
                tracing::warn!(
                    export = name,
                    "bvh hook: {DLL} is not mapped or lacks an export, the hook stays off"
                );
                return false;
            }
        }
    }
    let fresh = HOOK.set(Hook { real }).is_ok();
    if fresh {
        tracing::info!("bvh hook: the title's calls of {DLL} are logged (VICTORY_BVH_HOOK=log)");
    }
    fresh
}

/// Our wrapper for `name` imported from `dll`, once installed.
pub(crate) fn lookup(dll: &str, name: &str) -> Option<usize> {
    HOOK.get()?;
    if !dll.eq_ignore_ascii_case(DLL) {
        return None;
    }
    let i = IMPORTS.iter().position(|&n| n == name)?;
    Some(wrappers()[i])
}

fn wrappers() -> [usize; 7] {
    [
        construct as *const () as usize,
        destruct as *const () as usize,
        build_batched2 as *const () as usize,
        copy as *const () as usize,
        prebuild_info as *const () as usize,
        rehydrate_batched2 as *const () as usize,
        morton_codes as *const () as usize,
    ]
}

/// The real export `i`. The wrappers are handed out only once installed.
fn real(i: usize) -> usize {
    HOOK.get().expect("bvh hook wrappers are handed out only once installed").real[i]
}

type This = *mut c_void;
type ConstructFn = unsafe extern "win64" fn(This, *mut c_void, u8) -> This;
type DestructFn = unsafe extern "win64" fn(This);
type BuildFn = unsafe extern "win64" fn(This, *mut c_void, u32, *const BatchedDesc2);
type CopyFn = unsafe extern "win64" fn(This, *mut c_void, u64, u64, u32);
type PrebuildFn =
    unsafe extern "win64" fn(This, *const Inputs, *const StreamDesc, *mut PrebuildInfo);
type RehydrateFn =
    unsafe extern "win64" fn(This, *mut c_void, u32, *const BuildDesc, *const u64) -> i32;
type MortonFn = unsafe extern "win64" fn(This, u8);

/// Calls of each kind so far, in the order of [`IMPORTS`].
static CALLS: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];
/// Per-structure lines taken so far, per kind of call.
static LINES: [AtomicUsize; 7] = [const { AtomicUsize::new(0) }; 7];

/// The next call number of kind `i`.
fn call_number(i: usize) -> u64 {
    CALLS[i].fetch_add(1, Ordering::Relaxed)
}

/// Whether another per-structure line of kind `i` may be written; says
/// once when they stop.
fn take_line(i: usize) -> bool {
    match take_from(&LINES[i]) {
        Ok(()) => true,
        Err(first) => {
            if first {
                tracing::info!(
                    "bvh hook: per-structure lines of {} stop here ({STRUCTURE_LINES} written); calls are still listed",
                    KINDS[i]
                );
            }
            false
        }
    }
}

/// Takes one line from `taken`'s budget of [`STRUCTURE_LINES`]; once it
/// is spent, whether this is the first line refused.
fn take_from(taken: &AtomicUsize) -> Result<(), bool> {
    let n = taken.fetch_add(1, Ordering::Relaxed);
    if n < STRUCTURE_LINES { Ok(()) } else { Err(n == STRUCTURE_LINES) }
}

/// Writes the per-structure lines of call `call` of kind `i`, after its
/// call line. Each names its call: calls on other threads can come in
/// between.
fn structure_lines(i: usize, call: u64, lines: Vec<String>) {
    for (j, line) in lines.into_iter().enumerate() {
        tracing::info!("bvh hook:   {} {call} #{j}: {line}", KINDS[i]);
    }
}

/// Runs `f` and returns its result with the dispatches and indirect
/// executions it recorded on this thread.
fn counting<T>(f: impl FnOnce() -> T) -> (T, u64, u64) {
    let (d0, i0) = victory_gpu::list::recorded_on_this_thread();
    let out = f();
    let (d1, i1) = victory_gpu::list::recorded_on_this_thread();
    (out, d1.wrapping_sub(d0), i1.wrapping_sub(i0))
}

/// `XboxBvhBuilder::XboxBvhBuilder(ID3D12Device11*, bool)`.
extern "win64" fn construct(this: This, device: *mut c_void, flag: u8) -> This {
    // SAFETY: the DLL's export of this signature (`install`).
    let f: ConstructFn = unsafe { std::mem::transmute(real(CONSTRUCT)) };
    // SAFETY: the title's arguments, passed on unchanged.
    let out = unsafe { f(this, device, flag) };
    tracing::info!(
        call = call_number(CONSTRUCT),
        this = ?this,
        device = ?device,
        flag,
        "bvh hook: {}",
        KINDS[CONSTRUCT]
    );
    out
}

/// `XboxBvhBuilder::~XboxBvhBuilder()`.
extern "win64" fn destruct(this: This) {
    // SAFETY: as in `construct`.
    let f: DestructFn = unsafe { std::mem::transmute(real(DESTRUCT)) };
    tracing::info!(call = call_number(DESTRUCT), this = ?this, "bvh hook: {}", KINDS[DESTRUCT]);
    // SAFETY: as in `construct`.
    unsafe { f(this) }
}

/// `Set64BitMortonCodes(bool)`: the DLL stores the flag in a global
/// (0x180021bd0).
extern "win64" fn morton_codes(this: This, on: u8) {
    // SAFETY: as in `construct`.
    let f: MortonFn = unsafe { std::mem::transmute(real(MORTON)) };
    tracing::info!(call = call_number(MORTON), this = ?this, on, "bvh hook: {}", KINDS[MORTON]);
    // SAFETY: as in `construct`.
    unsafe { f(this, on) }
}

/// `CopyRaytracingAccelerationStructure(list, dest, source, mode)`. The
/// DLL acts on mode 1 (compact) only and returns at once otherwise
/// (0x180021980).
extern "win64" fn copy(this: This, list: *mut c_void, dest: u64, source: u64, mode: u32) {
    // SAFETY: as in `construct`.
    let f: CopyFn = unsafe { std::mem::transmute(real(COPY)) };
    victory_gpu::host_rt::copy(dest, source, mode);
    // SAFETY: as in `construct`.
    let ((), dispatches, indirect) = counting(|| unsafe { f(this, list, dest, source, mode) });
    tracing::info!(
        call = call_number(COPY),
        dest = format_args!("{dest:#x}"),
        source = format_args!("{source:#x}"),
        mode = copy_mode(mode),
        dispatches,
        indirect,
        "bvh hook: {}",
        KINDS[COPY]
    );
}

/// `BuildRaytracingAccelerationStructureBatched2X(list, count, descs)`.
extern "win64" fn build_batched2(
    this: This,
    list: *mut c_void,
    count: u32,
    descs: *const BatchedDesc2,
) {
    // SAFETY: as in `construct`.
    let f: BuildFn = unsafe { std::mem::transmute(real(BUILD)) };
    let call = call_number(BUILD);
    // Described before the call: the descs are the title's for the call.
    let lines: Vec<String> = (0..count as usize)
        .take_while(|_| take_line(BUILD))
        .map(|i| {
            if descs.is_null() {
                return "no descs".to_owned();
            }
            // SAFETY: the title's array of `count` descs, which the DLL reads.
            let d = unsafe { descs.add(i).read_unaligned() };
            // SAFETY: the desc's pointers, which the DLL follows.
            unsafe { batched_text(&d) }.unwrap_or_else(|| "?".to_owned())
        })
        .collect();
    if victory_gpu::host_rt::on() && !descs.is_null() {
        let builds = (0..count as usize)
            // SAFETY: the title's descs and the geometry they point at, as
            // the DLL reads them.
            .map(|i| unsafe { host_build(&descs.add(i).read_unaligned().desc, false) })
            .collect();
        // Instance descs and packed geometry are read without faulting.
        victory_gpu::host_rt::build(list, builds);
    }
    // SAFETY: as in `construct`.
    let ((), dispatches, indirect) = counting(|| unsafe { f(this, list, count, descs) });
    tracing::info!(call, count, dispatches, indirect, "bvh hook: {}", KINDS[BUILD]);
    structure_lines(BUILD, call, lines);
}

/// `RehydrateRaytracingAccelerationStructureBatched2X(list, count, descs,
/// values)`: `values` holds one CPU pointer to a serialized structure per
/// desc, or is null and each desc's source is that pointer (0x180014780).
extern "win64" fn rehydrate_batched2(
    this: This,
    list: *mut c_void,
    count: u32,
    descs: *const BuildDesc,
    values: *const u64,
) -> i32 {
    // SAFETY: as in `construct`.
    let f: RehydrateFn = unsafe { std::mem::transmute(real(REHYDRATE)) };
    let call = call_number(REHYDRATE);
    // SAFETY: the title's arrays, read as the DLL reads them.
    let refused = unsafe { first_refused(count, descs, values) };
    let lines: Vec<String> = (0..count as usize)
        .take_while(|_| take_line(REHYDRATE))
        .map(|i| {
            if descs.is_null() {
                return "no descs".to_owned();
            }
            // SAFETY: the title's arrays of `count` entries, which the DLL reads.
            let d = unsafe { descs.add(i).read_unaligned() };
            // SAFETY: as `descs`.
            let value = (!values.is_null()).then(|| unsafe { values.add(i).read_unaligned() });
            // SAFETY: the DLL reads each desc's geometry when it refuses
            // none of them (`first_refused`).
            let mut text = unsafe { rehydrate_text(&d, refused.is_none()) };
            let blob = value.unwrap_or(d.source);
            match value {
                Some(v) => {
                    let _ = write!(text, " value={v:#x}");
                }
                None => text.push_str(" value=none (the source)"),
            }
            // Read up to the desc the DLL refuses, as it does.
            if blob != 0 && d.dest != 0 && refused.is_none_or(|r| i <= r) {
                // SAFETY: as the DLL reads it.
                let head = unsafe { (blob as *const u32).read_unaligned() };
                let _ = write!(text, " header={head:#x}");
            }
            if refused == Some(i) {
                text.push_str(" refused");
            }
            text
        })
        .collect();
    // Only what the DLL takes: it refuses the whole call otherwise.
    if victory_gpu::host_rt::on() && refused.is_none() && !descs.is_null() {
        let builds = (0..count as usize)
            // SAFETY: as the DLL reads them once it refuses none.
            .map(|i| unsafe { host_build(&descs.add(i).read_unaligned(), true) })
            .collect();
        victory_gpu::host_rt::build(list, builds);
    }
    // SAFETY: as in `construct`.
    let (hr, dispatches, indirect) = counting(|| unsafe { f(this, list, count, descs, values) });
    tracing::info!(
        call,
        count,
        values = !values.is_null(),
        result = format_args!("{:#x}", hr as u32),
        dispatches,
        indirect,
        "bvh hook: {}",
        KINDS[REHYDRATE]
    );
    structure_lines(REHYDRATE, call, lines);
    hr
}

/// Bit 24 of a serialized structure's first dword, which the DLL wants
/// set (0x1800147a1).
const SERIALIZED: u32 = 0x0100_0000;

/// The first desc `RehydrateRaytracingAccelerationStructureBatched2X`
/// refuses, if any. The DLL checks every desc before it reads anything
/// else (0x180014780-0x1800147b7): its blob (the value, or with no
/// values the desc's source at +0x20) and its dest must not be null, and
/// the blob's first dword must have bit 24 set; the first that fails
/// ends the call with E_INVALIDARG.
///
/// # Safety
/// `descs` and `values` (or null) are the title's arrays of `count`, as
/// the DLL reads them.
unsafe fn first_refused(count: u32, descs: *const BuildDesc, values: *const u64) -> Option<usize> {
    if descs.is_null() {
        return (count != 0).then_some(0);
    }
    (0..count as usize).find(|&i| {
        // SAFETY: the caller's.
        let d = unsafe { descs.add(i).read_unaligned() };
        // SAFETY: the caller's.
        let blob = if values.is_null() { d.source } else { unsafe { values.add(i).read_unaligned() } };
        // SAFETY: the caller's; the DLL reads it here.
        blob == 0 || d.dest == 0 || unsafe { (blob as *const u32).read_unaligned() } & SERIALIZED == 0
    })
}

/// A rehydrate desc as a log line. Only once it refuses none of the
/// descs does the DLL read their geometry: NumDescs geometry descs at
/// +0x18, as an array of 0x38-byte descs whatever DescsLayout says
/// (0x180014b08), and so does the log.
///
/// # Safety
/// With `read`, the desc's geometry descs as the DLL reads them.
unsafe fn rehydrate_text(d: &BuildDesc, read: bool) -> String {
    let inputs = if read && d.inputs.kind == 1 {
        let array = Inputs { layout: 0, ..d.inputs };
        // SAFETY: the caller's.
        let mut text = unsafe { inputs_text(&array) };
        if d.inputs.layout != 0 {
            let _ = write!(text, " (layout {} read as an array)", d.inputs.layout);
        }
        text
    } else {
        let i = &d.inputs;
        format!(
            "type {} flags={:#x} count={} descs={:#x} layout {} (not read)",
            i.kind, i.flags, i.count, i.descs, i.layout
        )
    };
    format!(
        "{inputs} dest={:#x} source={:#x} scratch={:#x}",
        d.dest, d.source, d.scratch
    )
}

/// `GetRaytracingAccelerationStructurePrebuildInfo(inputs, stream, out)`.
extern "win64" fn prebuild_info(
    this: This,
    inputs: *const Inputs,
    stream: *const StreamDesc,
    out: *mut PrebuildInfo,
) {
    // SAFETY: as in `construct`.
    let f: PrebuildFn = unsafe { std::mem::transmute(real(PREBUILD)) };
    let call = call_number(PREBUILD);
    let line = take_line(PREBUILD).then(|| {
        // SAFETY: the title's inputs and stream desc, or null; the DLL
        // reads them the same way (0x1800218bb, 0x1800218d5).
        let inputs = (!inputs.is_null()).then(|| unsafe { inputs.read_unaligned() });
        // SAFETY: as `inputs`.
        let stream = (!stream.is_null()).then(|| unsafe { stream.read_unaligned() });
        let mut text = match inputs {
            // SAFETY: the inputs' pointers, which the DLL follows.
            Some(i) => unsafe { inputs_text(&i) },
            None => "no inputs".to_owned(),
        };
        if let Some(s) = stream.filter(|s| *s != StreamDesc::default()) {
            let _ = write!(text, " stream={:#x} bytes at {:#x}", s.bytes, s.address);
        }
        text
    });
    // SAFETY: as in `construct`.
    let ((), dispatches, indirect) = counting(|| unsafe { f(this, inputs, stream, out) });
    // SAFETY: the title's out struct, which the DLL just wrote.
    let info = (!out.is_null()).then(|| unsafe { out.read_unaligned() });
    let sizes = info.map_or_else(
        || "no out struct".to_owned(),
        |p| {
            format!(
                "result {:#x} scratch {:#x} update scratch {:#x}",
                p.result_max, p.scratch, p.update_scratch
            )
        },
    );
    tracing::info!(call, dispatches, indirect, "bvh hook: {}: {sizes}", KINDS[PREBUILD]);
    structure_lines(PREBUILD, call, line.into_iter().collect());
}

/// A build desc as `victory_gpu::host_rt` takes it: a top level's
/// instance descs by address, a bottom level's geometry descs read (for a
/// rehydrate as an array whatever DescsLayout says, as the DLL reads
/// them). Geometry that cannot be read is passed as none, so that the
/// host side counts the build refused.
///
/// # Safety
/// A bottom level's geometry pointers are the title's, as the DLL reads
/// them.
unsafe fn host_build(d: &BuildDesc, rehydrate: bool) -> victory_gpu::host_rt::TitleBuild {
    use victory_gpu::host_rt::{MOST_GEOMETRIES, TitleBuild, TitleGeometry, TitleInputs};
    let i = &d.inputs;
    let inputs = match i.kind {
        0 => TitleInputs::Top { count: i.count, layout: i.layout, descs: i.descs },
        1 if i.count <= MOST_GEOMETRIES && (i.descs != 0 || i.count == 0) => {
            let layout = if rehydrate { 0 } else { i.layout };
            let mut geometries = Vec::with_capacity(i.count as usize);
            for n in 0..u64::from(i.count) {
                let at = match layout {
                    0 => i.descs + n * size_of::<GeometryDesc>() as u64,
                    // SAFETY: the caller's: an array of pointers.
                    1 => unsafe { ((i.descs + 8 * n) as *const u64).read_unaligned() },
                    _ => 0,
                };
                if at == 0 {
                    geometries.clear();
                    break;
                }
                // SAFETY: the caller's.
                let g = unsafe { (at as *const GeometryDesc).read_unaligned() };
                geometries.push(TitleGeometry {
                    kind: g.kind,
                    flags: g.flags,
                    transform: g.transform,
                    index_format: g.index_format,
                    vertex_format: g.vertex_format,
                    index_count: g.index_count,
                    vertex_count: g.vertex_count,
                    index_buffer: g.index_buffer,
                    vertex_buffer: g.vertex_buffer,
                    vertex_stride: g.vertex_stride,
                });
            }
            TitleInputs::Bottom(geometries)
        }
        _ => TitleInputs::Bottom(Vec::new()),
    };
    TitleBuild { dest: d.dest, source: d.source, flags: i.flags, inputs, rehydrate }
}

fn copy_mode(mode: u32) -> String {
    match mode {
        0 => "clone".to_owned(),
        1 => "compact".to_owned(),
        2 => "visualize".to_owned(),
        3 => "serialize".to_owned(),
        4 => "deserialize".to_owned(),
        m => format!("{m}"),
    }
}

/// One batched desc as a log line; `None` where its postbuild pointer is
/// null with a nonzero count.
///
/// # Safety
/// The desc's pointers are the title's, valid as the DLL reads them.
unsafe fn batched_text(d: &BatchedDesc2) -> Option<String> {
    // SAFETY: the caller's.
    let mut text = unsafe { desc_text(&d.desc) };
    if d.postbuild_count != 0 {
        if d.postbuild == 0 {
            return None;
        }
        text.push_str(" postbuild=[");
        for j in 0..d.postbuild_count.min(16) as usize {
            // SAFETY: the caller's; the DLL reads `postbuild_count` of them.
            let p = unsafe { (d.postbuild as *const PostbuildDesc).add(j).read_unaligned() };
            let kind = match p.kind {
                0 => "compacted".to_owned(),
                1 => "visualization".to_owned(),
                2 => "serialization".to_owned(),
                3 => "current".to_owned(),
                k => format!("{k:#x}"),
            };
            let comma = if j == 0 { "" } else { "," };
            let _ = write!(text, "{comma}{kind}@{:#x}", p.dest);
        }
        if d.postbuild_count > 16 {
            let _ = write!(text, ",+{}", d.postbuild_count - 16);
        }
        text.push(']');
    }
    if d.reserved_34 != 0 {
        let _ = write!(text, " +0x34={:#x}", d.reserved_34);
    }
    if d.stream != StreamDesc::default() {
        let _ = write!(text, " stream={:#x} bytes at {:#x}", d.stream.bytes, d.stream.address);
    }
    Some(text)
}

/// One PC build desc as a log line.
///
/// # Safety
/// As [`inputs_text`].
unsafe fn desc_text(d: &BuildDesc) -> String {
    // SAFETY: the caller's.
    let inputs = unsafe { inputs_text(&d.inputs) };
    format!(
        "{inputs} dest={:#x} source={:#x} scratch={:#x}",
        d.dest, d.source, d.scratch
    )
}

/// Geometries summed per kind and formats.
#[derive(Debug, Default, PartialEq, Eq)]
struct Formats {
    /// (kind, index format, vertex format): (geometries, indices or boxes,
    /// vertices).
    groups: Vec<((u32, u32, u32), (u32, u64, u64))>,
    transformed: u32,
    /// The first geometry's index and vertex buffers and stride.
    first: Option<(u64, u64, u64)>,
    missing: u32,
}

/// The geometry formats of bottom-level inputs (the first 4,096
/// geometries).
///
/// # Safety
/// `inputs.descs` with `inputs.layout` leads to `inputs.count` geometry
/// descs, as the DLL reads them.
unsafe fn formats(inputs: &Inputs) -> Formats {
    let mut f = Formats::default();
    for i in 0..inputs.count.min(4096) as u64 {
        let at = match inputs.layout {
            0 => inputs.descs + i * size_of::<GeometryDesc>() as u64,
            // SAFETY: the caller's: an array of pointers.
            _ => unsafe { ((inputs.descs + 8 * i) as *const u64).read_unaligned() },
        };
        if at == 0 {
            f.missing += 1;
            continue;
        }
        // SAFETY: the caller's.
        let g = unsafe { (at as *const GeometryDesc).read_unaligned() };
        let (key, items, vertices) = match g.kind {
            0 => {
                let items = if g.index_format == 0 { 0 } else { g.index_count };
                f.transformed += u32::from(g.transform != 0);
                f.first.get_or_insert((g.index_buffer, g.vertex_buffer, g.vertex_stride));
                ((0, g.index_format, g.vertex_format), u64::from(items), u64::from(g.vertex_count))
            }
            k => ((k, 0, 0), g.transform, 0),
        };
        match f.groups.iter_mut().find(|(k, _)| *k == key) {
            Some((_, (n, a, b))) => {
                *n += 1;
                *a += items;
                *b += vertices;
            }
            None => f.groups.push((key, (1, items, vertices))),
        }
    }
    f
}

/// Inputs as a log line: the kind, flags (with `refit` for 0x20,
/// PERFORM_UPDATE in the PC headers), and the instance descs' address or
/// the geometry formats.
///
/// # Safety
/// For bottom-level inputs, as [`formats`].
unsafe fn inputs_text(inputs: &Inputs) -> String {
    let refit = if inputs.flags & 0x20 != 0 { " refit" } else { "" };
    let layout = match inputs.layout {
        0 => String::new(),
        1 => " (pointers)".to_owned(),
        l => format!(" (layout {l})"),
    };
    match inputs.kind {
        0 => format!(
            "tlas flags={:#x}{refit} instances={} at {:#x}{layout}",
            inputs.flags, inputs.count, inputs.descs
        ),
        1 if inputs.layout <= 1 && (inputs.descs != 0 || inputs.count == 0) => {
            // SAFETY: the caller's.
            let f = unsafe { formats(inputs) };
            let mut text = format!(
                "blas flags={:#x}{refit} geometries={}{layout} [",
                inputs.flags, inputs.count
            );
            for (j, ((kind, index, vertex), (n, items, vertices))) in f.groups.iter().enumerate() {
                let comma = if j == 0 { "" } else { ", " };
                let _ = match kind {
                    0 => write!(
                        text,
                        "{comma}triangles index {index} vertex {vertex} x{n} ({items} indices, {vertices} vertices)"
                    ),
                    1 => write!(text, "{comma}boxes x{n} ({items} boxes)"),
                    k => write!(text, "{comma}kind {k} x{n}"),
                };
            }
            text.push(']');
            if f.transformed != 0 {
                let _ = write!(text, " transformed={}", f.transformed);
            }
            if f.missing != 0 {
                let _ = write!(text, " null={}", f.missing);
            }
            if let Some((index, vertex, stride)) = f.first {
                let _ = write!(text, " first: index {index:#x} vertex {vertex:#x} stride {stride}");
            }
            text
        }
        k => format!(
            "type {k} flags={:#x}{refit} count={} descs={:#x}{layout}",
            inputs.flags, inputs.count, inputs.descs
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    /// Writes the low `width` bytes of `value` at `at`.
    fn put(bytes: &mut [u8], at: usize, value: u64, width: usize) {
        bytes[at..at + width].copy_from_slice(&value.to_le_bytes()[..width]);
    }

    /// The 8-bit displacement an instruction ends in.
    fn d8(code: &[u8]) -> usize {
        code[code.len() - 1] as usize
    }
    /// The 32-bit displacement an instruction ends in.
    fn d32(code: &[u8]) -> usize {
        let n = code.len();
        u32::from_le_bytes(code[n - 4..].try_into().unwrap()) as usize
    }
    /// The scale of an instruction's SIB byte.
    fn scale(sib: u8) -> usize {
        1 << (sib >> 6)
    }

    /// The DLL's own instructions at the addresses [`BatchedDesc2`] cites,
    /// byte for byte (XboxBvhBuilder.dll, preferred base 0x180000000), and
    /// the offsets and sizes they encode: the structs here have those.
    #[test]
    fn layout_is_the_one_the_dll_code_uses() {
        use std::mem::{offset_of, size_of};
        // BuildRaytracingAccelerationStructure (0x180021610) builds one
        // desc on its stack from rsp+0x20 (0x18002165a lea r9,[rsp+0x20],
        // the batched export's descs) up to its cookie at rsp+0x70
        // (0x180021621 mov [rsp+0x70],rax).
        let at = d8(&[0x4c, 0x8d, 0x4c, 0x24, 0x20]);
        assert_eq!(d8(&[0x48, 0x89, 0x44, 0x24, 0x70]) - at, size_of::<BatchedDesc2>());
        // 0x18002165f vmovups [rsp+0x20],ymm1 and 0x18002164f vmovups
        // [rsp+0x40],xmm0: the PC desc's 32 and 16 bytes (ymm1 from [r8],
        // xmm0 from [r8+0x20], 0x180021626 and 0x180021640).
        assert_eq!(d8(&[0xc5, 0xfc, 0x11, 0x4c, 0x24, 0x20]) - at, offset_of!(BatchedDesc2, desc));
        assert_eq!(d8(&[0xc4, 0xc1, 0x78, 0x10, 0x40, 0x20]), offset_of!(BuildDesc, source));
        assert_eq!(d8(&[0xc5, 0xf8, 0x11, 0x44, 0x24, 0x40]) - at, offset_of!(BuildDesc, source));
        assert_eq!(32 + 16, size_of::<BuildDesc>());
        // 0x180021646 mov [rsp+0x50],r9d: NumPostbuildInfoDescs (the 4th
        // argument); 0x180021655 mov [rsp+0x54],r10d: 0; 0x180021665 mov
        // [rsp+0x58],rax: the postbuild descs (the 5th, [rsp+0xb0]);
        // 0x18002163a vmovdqu [rsp+0x60],xmm0: 16 zero bytes, the stream.
        assert_eq!(d8(&[0x44, 0x89, 0x4c, 0x24, 0x50]) - at, offset_of!(BatchedDesc2, postbuild_count));
        assert_eq!(d8(&[0x44, 0x89, 0x54, 0x24, 0x54]) - at, offset_of!(BatchedDesc2, reserved_34));
        assert_eq!(d8(&[0x48, 0x89, 0x44, 0x24, 0x58]) - at, offset_of!(BatchedDesc2, postbuild));
        assert_eq!(d8(&[0xc5, 0xfa, 0x7f, 0x44, 0x24, 0x60]) - at, offset_of!(BatchedDesc2, stream));
        assert_eq!(size_of::<StreamDesc>(), 16);

        // The batched export (0x1800216a0) steps 80 bytes a desc:
        // 0x18002174e lea rbx,[rbp+rbp*4], 0x180021753 shl rbx,4.
        let lea = [0x48, 0x8d, 0x5c, 0xad, 0x00];
        let shl = [0x48, 0xc1, 0xe3, 0x04];
        assert_eq!((1 + scale(lea[3])) << d8(&shl), size_of::<BatchedDesc2>());
        // 0x180021767 cmp [rbx+0x30],edi and 0x180021777 add r8,[rbx+0x38]:
        // the postbuild count and descs; 0x180021773 shl r8,4 and
        // 0x18002177b mov r9d,[r8+0x8]: 16 bytes a postbuild desc, its type.
        assert_eq!(d8(&[0x39, 0x7b, 0x30]), offset_of!(BatchedDesc2, postbuild_count));
        assert_eq!(d8(&[0x4c, 0x03, 0x43, 0x38]), offset_of!(BatchedDesc2, postbuild));
        assert_eq!(1 << d8(&[0x49, 0xc1, 0xe0, 0x04]), size_of::<PostbuildDesc>());
        assert_eq!(d8(&[0x45, 0x8b, 0x48, 0x08]), offset_of!(PostbuildDesc, kind));
        // 0x18000ce77 cmp dword [rcx+0x8],0: Inputs.Type of desc i (the
        // displacement before the immediate).
        let cmp = [0x83, 0x79, 0x08, 0x00];
        assert_eq!(d8(&cmp[..3]), offset_of!(BatchedDesc2, desc) + offset_of!(BuildDesc, inputs));
        assert_eq!(offset_of!(Inputs, kind), 0);
        // 0x18000ce89 lea rdx,[rax+rax*4], 0x18000ce8d add rdx,rdx, then
        // 0x18000ce90 mov rax,[r8+rdx*8+0x40] and 0x18000ce9a mov
        // rdx,[r8+rdx*8+0x48]: desc i's stream length and address, walked
        // from the address to the address plus the length (0x18000cea4).
        let lea = [0x48, 0x8d, 0x14, 0x80];
        let bytes = [0x49, 0x8b, 0x44, 0xd0, 0x40];
        let address = [0x49, 0x8b, 0x54, 0xd0, 0x48];
        assert_eq!((1 + scale(lea[3])) * 2 * scale(bytes[3]), size_of::<BatchedDesc2>());
        assert_eq!(scale(address[3]), scale(bytes[3]));
        assert_eq!(d8(&bytes), offset_of!(BatchedDesc2, stream) + offset_of!(StreamDesc, bytes));
        assert_eq!(d8(&address), offset_of!(BatchedDesc2, stream) + offset_of!(StreamDesc, address));

        // GetRaytracingAccelerationStructurePrebuildInfo (0x180021880)
        // builds one from rsp+0x50 (0x1800218e8 lea rax,[rsp+0x50]) up to
        // its cookie at rsp+0xa0 (0x180021891), the inputs at rsp+0x58
        // (0x1800218c9 vmovups [rsp+0x58],xmm0; 0x1800218cf vmovsd
        // [rsp+0x68],xmm1: 16 and 8 bytes) and its stream desc at rsp+0x90
        // (0x1800218df vmovups [rsp+0x90],xmm0).
        let at = d8(&[0x48, 0x8d, 0x44, 0x24, 0x50]);
        assert_eq!(d32(&[0x48, 0x89, 0x84, 0x24, 0xa0, 0, 0, 0]) - at, size_of::<BatchedDesc2>());
        assert_eq!(d8(&[0xc5, 0xf8, 0x11, 0x44, 0x24, 0x58]) - at, offset_of!(BuildDesc, inputs));
        assert_eq!(d8(&[0xc5, 0xfb, 0x11, 0x4c, 0x24, 0x68]) + 8 - at, offset_of!(BuildDesc, source));
        assert_eq!(16 + 8, size_of::<Inputs>());
        assert_eq!(
            d32(&[0xc5, 0xf8, 0x11, 0x84, 0x24, 0x90, 0, 0, 0]) - at,
            offset_of!(BatchedDesc2, stream)
        );

        // RehydrateRaytracingAccelerationStructureBatched2X: 48 bytes a
        // PC desc (0x1800147ac add rax,0x30), the source at +0x20
        // (0x18001478a mov rcx,[rax+0x20]).
        assert_eq!(d8(&[0x48, 0x83, 0xc0, 0x30]), size_of::<BuildDesc>());
        assert_eq!(d8(&[0x48, 0x8b, 0x48, 0x20]), offset_of!(BuildDesc, source));
    }

    /// A byte image of two batched descs, written at the offsets the DLL's
    /// code uses (see [`BatchedDesc2`]), reads back field for field.
    #[test]
    fn batched_desc2_reads_as_the_dll_lays_it_out() {
        let mut bytes = vec![0u8; 2 * 80];
        for (n, base) in [(1u64, 0usize), (2, 80)] {
            put(&mut bytes, base, 0x1000_0000 * n, 8); // dest (low byte tested)
            put(&mut bytes, base + 0x08, 1, 4); // Inputs.Type: bottom level
            put(&mut bytes, base + 0x0c, 0x21, 4); // flags
            put(&mut bytes, base + 0x10, 3 * n, 4); // NumDescs
            put(&mut bytes, base + 0x14, 1, 4); // DescsLayout
            put(&mut bytes, base + 0x18, 0xdead_0000 + n, 8); // geometry pointer
            put(&mut bytes, base + 0x20, 0x2000_0000 * n, 8); // source
            put(&mut bytes, base + 0x28, 0x3000_0000 * n, 8); // scratch
            put(&mut bytes, base + 0x30, n, 4); // NumPostbuildInfoDescs
            put(&mut bytes, base + 0x38, 0x4000_0000 * n, 8); // pPostbuildInfoDescs
            put(&mut bytes, base + 0x40, 0x40 * n, 8); // stream bytes
            put(&mut bytes, base + 0x48, 0x5000_0000 * n, 8); // stream address
        }
        let descs = bytes.as_ptr() as *const BatchedDesc2;
        for n in [1u64, 2] {
            // SAFETY: two descs' worth of bytes.
            let d = unsafe { descs.add(n as usize - 1).read_unaligned() };
            assert_eq!(
                d,
                BatchedDesc2 {
                    desc: BuildDesc {
                        dest: 0x1000_0000 * n,
                        inputs: Inputs {
                            kind: 1,
                            flags: 0x21,
                            count: 3 * n as u32,
                            layout: 1,
                            descs: 0xdead_0000 + n,
                        },
                        source: 0x2000_0000 * n,
                        scratch: 0x3000_0000 * n,
                    },
                    postbuild_count: n as u32,
                    reserved_34: 0,
                    postbuild: 0x4000_0000 * n,
                    stream: StreamDesc {
                        bytes: 0x40 * n,
                        address: 0x5000_0000 * n,
                    },
                }
            );
        }
    }

    #[test]
    fn single_build_as_the_dll_wraps_it() {
        // BuildRaytracingAccelerationStructure (0x180021610): the PC desc
        // at +0, the postbuild count at +0x30 and pointer at +0x38.
        let pc = BuildDesc {
            dest: 0x100,
            inputs: Inputs { kind: 0, flags: 4, count: 7, layout: 0, descs: 0x7000 },
            source: 0,
            scratch: 0x9000,
        };
        let mut bytes = [0u8; 80];
        // SAFETY: 48 bytes of a plain struct.
        let raw = unsafe { std::slice::from_raw_parts(&pc as *const BuildDesc as *const u8, 48) };
        bytes[..48].copy_from_slice(raw);
        put(&mut bytes, 0x30, 2, 4);
        put(&mut bytes, 0x38, 0x8000, 8);
        // SAFETY: 80 bytes.
        let d = unsafe { (bytes.as_ptr() as *const BatchedDesc2).read_unaligned() };
        assert_eq!((d.desc, d.postbuild_count, d.postbuild), (pc, 2, 0x8000));
        assert_eq!(d.stream, StreamDesc::default());
    }

    fn triangles(index_format: u32, vertex_format: u32, indices: u32, vertices: u32) -> GeometryDesc {
        GeometryDesc {
            kind: 0,
            flags: 1,
            transform: 0,
            index_format,
            vertex_format,
            index_count: indices,
            vertex_count: vertices,
            index_buffer: 0x10_0000,
            vertex_buffer: 0x20_0000,
            vertex_stride: 12,
        }
    }

    #[test]
    fn bottom_level_formats_are_summed() {
        let mut boxes = GeometryDesc { kind: 1, transform: 5, ..GeometryDesc::default() };
        boxes.flags = 2;
        let geometries = [
            triangles(57, 6, 300, 100),
            GeometryDesc { transform: 0xabc0, ..triangles(57, 6, 30, 10) },
            triangles(0, 13, 0, 9),
            boxes,
        ];
        let inputs = Inputs {
            kind: 1,
            flags: 0x20,
            count: 4,
            layout: 0,
            descs: geometries.as_ptr() as u64,
        };
        // SAFETY: four geometry descs.
        let text = unsafe { inputs_text(&inputs) };
        assert_eq!(
            text,
            "blas flags=0x20 refit geometries=4 [triangles index 57 vertex 6 x2 (330 indices, 110 vertices), \
             triangles index 0 vertex 13 x1 (0 indices, 9 vertices), boxes x1 (5 boxes)] transformed=1 \
             first: index 0x100000 vertex 0x200000 stride 12"
        );
        // The same through an array of pointers, one of them null.
        let pointers = [
            &geometries[0] as *const GeometryDesc as u64,
            0,
            &geometries[3] as *const GeometryDesc as u64,
        ];
        let inputs = Inputs { flags: 0, count: 3, layout: 1, descs: pointers.as_ptr() as u64, ..inputs };
        // SAFETY: three pointers, two to geometry descs.
        let text = unsafe { inputs_text(&inputs) };
        assert_eq!(
            text,
            "blas flags=0x0 geometries=3 (pointers) [triangles index 57 vertex 6 x1 (300 indices, 100 vertices), \
             boxes x1 (5 boxes)] null=1 first: index 0x100000 vertex 0x200000 stride 12"
        );
    }

    #[test]
    fn top_level_inputs_are_not_followed() {
        let inputs = Inputs { kind: 0, flags: 1, count: 900, layout: 0, descs: 0x1234_5600 };
        // SAFETY: nothing is read for a top level.
        assert_eq!(unsafe { inputs_text(&inputs) }, "tlas flags=0x1 instances=900 at 0x12345600");
        let odd = Inputs { kind: 1, layout: 2, ..inputs };
        // SAFETY: nothing is read for an unknown layout.
        assert_eq!(unsafe { inputs_text(&odd) }, "type 1 flags=0x1 count=900 descs=0x12345600 (layout 2)");
    }

    #[test]
    fn batched_line_lists_postbuild_descs() {
        let post = [
            PostbuildDesc { dest: 0x500, kind: 0, pad: 0 },
            PostbuildDesc { dest: 0x600, kind: 0x10, pad: 0 },
        ];
        let d = BatchedDesc2 {
            desc: BuildDesc {
                dest: 0x100,
                inputs: Inputs { kind: 0, flags: 0, count: 2, layout: 0, descs: 0x7000 },
                source: 0,
                scratch: 0x200,
            },
            postbuild_count: 2,
            reserved_34: 0,
            postbuild: post.as_ptr() as u64,
            stream: StreamDesc { bytes: 0x20, address: 0x900 },
        };
        // SAFETY: two postbuild descs; a top level reads nothing more.
        assert_eq!(
            unsafe { batched_text(&d) }.as_deref(),
            Some(
                "tlas flags=0x0 instances=2 at 0x7000 dest=0x100 source=0x0 scratch=0x200 \
                 postbuild=[compacted@0x500,0x10@0x600] stream=0x20 bytes at 0x900"
            )
        );
        let none = BatchedDesc2 { postbuild: 0, ..d };
        // SAFETY: nothing is followed.
        assert_eq!(unsafe { batched_text(&none) }, None);
    }

    #[test]
    fn switch_values() {
        assert!(!wanted(None));
        assert!(!wanted(Some("")));
        assert!(!wanted(Some("0")));
        assert!(!wanted(Some("off")));
        assert!(!wanted(Some("bound")));
        assert!(wanted(Some("log")));
        assert!(wanted(Some(" log\n")));
    }

    #[test]
    fn a_line_budget_says_once_when_it_is_spent() {
        let taken = AtomicUsize::new(STRUCTURE_LINES - 1);
        assert_eq!(take_from(&taken), Ok(()));
        assert_eq!(take_from(&taken), Err(true));
        assert_eq!(take_from(&taken), Err(false));
        // Each kind has its own.
        assert_eq!(LINES.len(), KINDS.len());
    }

    /// A rehydrate desc whose blob is `blob` and dest `dest`, with one
    /// geometry desc at `geometry`.
    fn rehydrate_desc(dest: u64, blob: u64, geometry: u64, layout: u32) -> BuildDesc {
        BuildDesc {
            dest,
            inputs: Inputs { kind: 1, flags: 0, count: 1, layout, descs: geometry },
            source: blob,
            scratch: 0,
        }
    }

    #[test]
    fn rehydrate_reads_what_the_dll_reads() {
        let good = [SERIALIZED | 7, 0];
        let bad = [7u32, 0];
        let geometry = [triangles(42, 2, 6, 4)];
        let g = geometry.as_ptr() as u64;
        let ok = rehydrate_desc(0x100, good.as_ptr() as u64, g, 0);
        // No values: the sources; the first desc with a null blob or dest,
        // or a blob without bit 24, is refused.
        // SAFETY: the test's arrays.
        unsafe {
            assert_eq!(first_refused(1, &ok, std::ptr::null()), None);
            let descs = [ok, rehydrate_desc(0, good.as_ptr() as u64, g, 0)];
            assert_eq!(first_refused(2, descs.as_ptr(), std::ptr::null()), Some(1));
            let descs = [ok, rehydrate_desc(0x200, bad.as_ptr() as u64, g, 0), ok];
            assert_eq!(first_refused(3, descs.as_ptr(), std::ptr::null()), Some(1));
            let descs = [rehydrate_desc(0x100, 0, g, 0)];
            assert_eq!(first_refused(1, descs.as_ptr(), std::ptr::null()), Some(0));
            // With values, those are the blobs and the sources are not read.
            let values = [good.as_ptr() as u64];
            let descs = [rehydrate_desc(0x100, 0, g, 0)];
            assert_eq!(first_refused(1, descs.as_ptr(), values.as_ptr()), None);
            assert_eq!(first_refused(0, std::ptr::null(), std::ptr::null()), None);
            assert_eq!(first_refused(1, std::ptr::null(), std::ptr::null()), Some(0));
        }
        // The geometry is read as an array, whatever the layout, and only
        // when no desc is refused.
        let pointers = rehydrate_desc(0x100, 0x300, g, 1);
        // SAFETY: one geometry desc at `g`.
        let read = unsafe { rehydrate_text(&pointers, true) };
        assert_eq!(
            read,
            "blas flags=0x0 geometries=1 [triangles index 42 vertex 2 x1 (6 indices, 4 vertices)] \
             first: index 0x100000 vertex 0x200000 stride 12 (layout 1 read as an array) \
             dest=0x100 source=0x300 scratch=0x0"
        );
        let wild = rehydrate_desc(0x100, 0x300, 0xdead_0000, 0);
        // SAFETY: nothing is followed.
        let unread = unsafe { rehydrate_text(&wild, false) };
        assert_eq!(
            unread,
            "type 1 flags=0x0 count=1 descs=0xdead0000 layout 0 (not read) dest=0x100 source=0x300 scratch=0x0"
        );
    }

    static SEEN: Mutex<Vec<String>> = Mutex::new(Vec::new());
    fn seen(text: String) {
        SEEN.lock().unwrap().push(text);
    }
    extern "win64" fn fake_construct(this: This, device: *mut c_void, flag: u8) -> This {
        seen(format!("construct {this:?} {device:?} {flag}"));
        this
    }
    extern "win64" fn fake_destruct(this: This) {
        seen(format!("destruct {this:?}"));
    }
    extern "win64" fn fake_build(this: This, list: *mut c_void, count: u32, descs: *const BatchedDesc2) {
        // SAFETY: the test's desc.
        let dest = unsafe { (*descs).desc.dest };
        seen(format!("build {this:?} {list:?} {count} {dest:#x}"));
    }
    extern "win64" fn fake_copy(this: This, list: *mut c_void, dest: u64, source: u64, mode: u32) {
        seen(format!("copy {this:?} {list:?} {dest:#x} {source:#x} {mode}"));
    }
    extern "win64" fn fake_prebuild(
        this: This,
        inputs: *const Inputs,
        stream: *const StreamDesc,
        out: *mut PrebuildInfo,
    ) {
        // SAFETY: the test's structs.
        let count = unsafe { (*inputs).count };
        seen(format!("prebuild {this:?} {count} {}", stream.is_null()));
        // SAFETY: the test's out struct.
        unsafe { *out = PrebuildInfo { result_max: 0x1000, scratch: 0x200, update_scratch: 0x80 } };
    }
    extern "win64" fn fake_rehydrate(
        this: This,
        list: *mut c_void,
        count: u32,
        _descs: *const BuildDesc,
        values: *const u64,
    ) -> i32 {
        // SAFETY: the test's values.
        let v = unsafe { *values };
        seen(format!("rehydrate {this:?} {list:?} {count} {v:#x}"));
        0x8007_0057_u32 as i32
    }
    extern "win64" fn fake_morton(this: This, on: u8) {
        seen(format!("morton {this:?} {on}"));
    }

    /// The one test that installs the hook (it is global).
    #[test]
    fn wrappers_forward_each_call_unchanged() {
        let fakes = [
            fake_construct as *const () as usize,
            fake_destruct as *const () as usize,
            fake_build as *const () as usize,
            fake_copy as *const () as usize,
            fake_prebuild as *const () as usize,
            fake_rehydrate as *const () as usize,
            fake_morton as *const () as usize,
        ];
        assert_eq!(lookup(DLL, IMPORTS[0]), None, "nothing before install");
        // All or none.
        assert!(!install_with(|name| (name != IMPORTS[MORTON]).then_some(1)));
        assert_eq!(lookup(DLL, IMPORTS[0]), None);
        let export = |name: &str| IMPORTS.iter().position(|&n| n == name).map(|i| fakes[i]);
        assert!(install_with(export));
        assert_eq!(lookup("xboxbvhbuilder.DLL", IMPORTS[BUILD]), Some(wrappers()[BUILD]));
        assert_eq!(lookup("other.dll", IMPORTS[BUILD]), None);
        assert_eq!(lookup(DLL, "?Unknown@@"), None);
        let at = |i| lookup(DLL, IMPORTS[i]).unwrap();

        // A blob whose header the log reads.
        let blob = [0x0100_0000u32, 0, 0, 0];
        let values = [blob.as_ptr() as u64];
        let this = 0x1111 as This;
        let list = 0x2222 as *mut c_void;
        // SAFETY: each wrapper has the signature of its import.
        unsafe {
            let f: ConstructFn = std::mem::transmute(at(CONSTRUCT));
            assert_eq!(f(this, 0x3333 as *mut c_void, 1), this);
            let f: MortonFn = std::mem::transmute(at(MORTON));
            f(this, 1);
            let geometry = [triangles(42, 2, 6, 4)];
            let desc = BatchedDesc2 {
                desc: BuildDesc {
                    dest: 0xa00,
                    inputs: Inputs {
                        kind: 1,
                        flags: 0,
                        count: 1,
                        layout: 0,
                        descs: geometry.as_ptr() as u64,
                    },
                    source: 0,
                    scratch: 0xb00,
                },
                ..BatchedDesc2::default()
            };
            let f: BuildFn = std::mem::transmute(at(BUILD));
            f(this, list, 1, &desc);
            let f: CopyFn = std::mem::transmute(at(COPY));
            f(this, list, 0xc00, 0xd00, 1);
            let mut out = PrebuildInfo::default();
            let f: PrebuildFn = std::mem::transmute(at(PREBUILD));
            f(this, &desc.desc.inputs, std::ptr::null(), &mut out);
            assert_eq!(out, PrebuildInfo { result_max: 0x1000, scratch: 0x200, update_scratch: 0x80 });
            let f: RehydrateFn = std::mem::transmute(at(REHYDRATE));
            assert_eq!(f(this, list, 1, &desc.desc, values.as_ptr()), 0x8007_0057_u32 as i32);
            let f: DestructFn = std::mem::transmute(at(DESTRUCT));
            f(this);
        }
        let seen = SEEN.lock().unwrap().clone();
        assert_eq!(
            seen,
            [
                "construct 0x1111 0x3333 1".to_owned(),
                "morton 0x1111 1".to_owned(),
                "build 0x1111 0x2222 1 0xa00".to_owned(),
                "copy 0x1111 0x2222 0xc00 0xd00 1".to_owned(),
                "prebuild 0x1111 1 true".to_owned(),
                format!("rehydrate 0x1111 0x2222 1 {:#x}", values[0]),
                "destruct 0x1111".to_owned(),
            ]
        );
    }

    /// What the host side gets of a desc: the geometry as laid out (an
    /// array, or pointers; a rehydrate's as an array), a top level by
    /// address, and none where a pointer is null.
    #[test]
    fn host_builds_read_the_geometry() {
        use victory_gpu::host_rt::TitleInputs;
        let geometries = [triangles(53, 16, 48, 32), triangles(57, 6, 36, 8)];
        let inputs = Inputs { kind: 1, flags: 0x2b, count: 2, layout: 0, descs: geometries.as_ptr() as u64 };
        let desc = BuildDesc { dest: 0x100, inputs, source: 0x200, scratch: 0x300 };
        // SAFETY: two geometry descs.
        let b = unsafe { host_build(&desc, false) };
        assert_eq!((b.dest, b.source, b.flags, b.rehydrate), (0x100, 0x200, 0x2b, false));
        let TitleInputs::Bottom(g) = &b.inputs else { panic!() };
        assert_eq!(g.len(), 2);
        assert_eq!((g[0].index_format, g[0].vertex_format, g[0].index_count, g[0].vertex_count), (53, 16, 48, 32));
        assert_eq!((g[1].index_buffer, g[1].vertex_buffer, g[1].vertex_stride, g[1].flags), (0x10_0000, 0x20_0000, 12, 1));
        // Pointers, one of them null: none.
        let pointers = [&geometries[1] as *const GeometryDesc as u64, 0];
        let desc = BuildDesc { inputs: Inputs { layout: 1, descs: pointers.as_ptr() as u64, ..inputs }, ..desc };
        // SAFETY: two pointers, one to a geometry desc.
        let b = unsafe { host_build(&desc, false) };
        assert_eq!(b.inputs, TitleInputs::Bottom(Vec::new()));
        let desc = BuildDesc { inputs: Inputs { count: 1, ..desc.inputs }, ..desc };
        // SAFETY: one pointer to a geometry desc.
        let TitleInputs::Bottom(g) = unsafe { host_build(&desc, false) }.inputs else { panic!() };
        assert_eq!(g[0].index_count, 36);
        // A rehydrate reads an array whatever the layout says.
        let desc = BuildDesc { inputs: Inputs { layout: 1, descs: geometries.as_ptr() as u64, ..inputs }, ..desc };
        // SAFETY: two geometry descs.
        let b = unsafe { host_build(&desc, true) };
        let TitleInputs::Bottom(g) = &b.inputs else { panic!() };
        assert_eq!((g.len(), g[0].vertex_count, b.rehydrate), (2, 32, true));
        // A top level: by address, unread.
        let top = Inputs { kind: 0, flags: 4, count: 7, layout: 0, descs: 0x7000 };
        // SAFETY: nothing is read.
        let b = unsafe { host_build(&BuildDesc { inputs: top, ..desc }, false) };
        assert_eq!(b.inputs, TitleInputs::Top { count: 7, layout: 0, descs: 0x7000 });
    }
}
