//! Host ray-tracing structures, built by the driver from what the title
//! hands its builder DLL (`VICTORY_HOST_RT`, off by default; step 1 of the
//! host DXR pilot, tools/host-dxr-feasibility-2026-11-27.md section 5).
//!
//! victory-hle's `bvh_hook` passes on every build, refit, rehydrate,
//! top-level build and compaction copy the title asks of
//! `XboxBvhBuilder.dll` ([`build`], [`copy`]). Each becomes a plan here:
//! the PC `D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS` for the
//! host driver, with the geometry in formats the host takes, the build
//! flags (updates of structures this side built to allow one, with the
//! same flags), room in a pool of host structure memory sized by the
//! driver's prebuild answers, and a map from the title's dest address to
//! the host structure. A compaction copy names the source's host
//! structure at the dest as well (no host copy). A top level's instance
//! descs are read on the CPU at the call and their bottom-level address
//! (+56) moved to the host structure; an address this side holds nothing
//! for makes the instance inactive (address 0, mask 0) and is counted.
//!
//! Geometry (tools/host-rt-checks-2026-11-27.md section 1, read in the
//! builder's program @0x802d0 and the title's static mesh programs):
//! - vertex format 6 (R32G32B32_FLOAT, skinned peds and props) is built
//!   from the host copy of its title memory (`crate::shadow`), as a draw's
//!   vertex buffers are;
//! - vertex format 16 with stride 8 (every static and rehydrated mesh) is
//!   no DXGI format: a 24:24:16-bit quantized position with a 32-byte
//!   decode block just before the buffer ([`Quantized`]). It is unpacked
//!   on the CPU at the call into R32G32B32_FLOAT, stride 12, in upload
//!   memory the build reads;
//! - index format 53 is the console's meshlet index layout
//!   ([`unpack_meshlets`]), unpacked on the CPU in the title's triangle
//!   order (PrimitiveIndex is the title's triangle number); indices 57
//!   (R16) and 42 (R32) are copied. Every index is checked against the
//!   vertex count (an index past it is undefined in Vulkan) and the host
//!   reads only the copy that was checked.
//!
//! Title memory is read only through the kernel's copy
//! (`crate::host::read_into`), which reports a page that is not there
//! instead of faulting; a geometry not all readable is refused and counted.
//!
//! The CPU reads that memory (packed vertices and their block, indices,
//! instance descs) when the build is recorded, but the card would read it
//! when the list runs: the title may still write it in between, on the
//! CPU or through its list's copies, and shaders of the same submission
//! may write it where title memory shows it only after the copy-back.
//! So each structure's reads are done again at the list's submission, in
//! order with the list's other steps (its buffer copies before the build
//! have landed in title memory then; [`run_checks`]). A range shaders may
//! still be writing (`crate::shadow::shaders_may_write`), a page gone, or
//! bytes other than those read at the record are a late refusal: what was
//! uploaded at the record stays (a valid build of the bytes read then),
//! and the structure is marked doubtful at the planner's next call, if no
//! build or update of it came after. A doubtful bottom level is unknown to
//! top levels; a doubtful top level is not given out ([`host_tlas`]).
//!
//! A top level holds the bottom levels its instances name ([`Planner`]'s
//! `refs` and `users`): one of them built, updated, let go of or found
//! doubtful leaves the top level invalid until the title builds it again
//! (the DXR spec has a top level built or updated again after a bottom
//! level it names changes), so a top level never points at memory given to
//! another structure.
//!
//! The builds are recorded on the host list at the place of the hooked
//! call in the title's list, between UAV barriers. Every step that can
//! fail (prebuild, structure memory, build scratch, uploads) is taken in
//! the planning of a structure, before anything of it is named
//! ([`Planner::plan_on`]: reserve, then commit or abort); recording the
//! planned ops cannot fail, so a title address names a host structure
//! only if its build was recorded. The probe tracer's splice (step 2,
//! `VICTORY_HOST_RT=probes`) takes a top level by the title's address
//! ([`host_tlas`]) for a dispatch, only if its build and its bottom
//! levels' run before that dispatch: each build's [`Mark`] says on which
//! list's recording it is and whether that list was submitted (a list
//! reset without a submission discards its builds: [`Recording`]). The
//! dispatch's list then holds what it traces until it is reset ([`Hold`]):
//! not built or updated in place (into new memory instead, the source
//! kept), its memory not given out again. The title's builder DLL is
//! still called as before; its dispatches are dropped while
//! `VICTORY_BVH_BUILDER` is off, and host structures are refused when it
//! is 1 (never both builders).
//!
//! The title records a frame's top-level build and the dispatch that
//! traces it on different lists of one submission (hp1, the diner: 85-95%
//! of binds "not submitted yet"), so a dispatch is given the address's
//! previous top level when the one named there is not submitted yet or
//! is invalid ([`Planner::promote`]): the last one whose build and its
//! bottom levels' builds were submitted, usually a frame older and given
//! only while it is at most [`PREVIOUS_FRAMES`] older, which is fine for
//! probe lighting. Only addresses a dispatch asked for get one. It is
//! kept as it was, with the bottom levels it names, until a newer one is
//! submitted (and the newest one built at the address too, while it is
//! not): what they keep is built or updated into new memory, and named by
//! nothing any more it stays ([`Structure::orphan`]) until nothing keeps
//! it, then goes [`KEEP_FRAMES`] on (or later, held by tracing lists). The
//! line counts what that costs; at the cap, once what they keep passes an
//! eighth of the cap, the oldest previous top level that keeps such
//! structures is given up first (never one of an address a dispatch asked
//! for within [`PREVIOUS_FRAMES`]). In a picture whose light is the
//! tracer's, a previous top level up to [`STRETCH_FRAMES`] older than that
//! is given before the picture is taken back ([`Taken::Stretched`]).
//! A previous top level is given only while the title's newest top-level
//! build at the address orders its instances alike ([`instance_layout`],
//! [`Miss::Shifted`]): the probes' resolves look a hit's InstanceIndex up
//! in the title's instance buffer of the frame they run in.
//!
//! The title builds a frame's top levels on its compute queue's list and
//! traces them on a direct list it may record first (hp4 frame 600: the
//! builds at operations 2787-3797 of list 0x...e850, compute, the tracer
//! at 4501 on 0x...7730, direct; the cell's tracer at operation 1042 of
//! about 6700, the diner's at 3783-4501 of about 5000), both submitted
//! later (inferred: the direct submission after the compute one, by the
//! title's queue waits; no frame listing holds both): when the tracer's
//! dispatch is
//! recorded, the build named at the address is on a list not submitted
//! yet ([`Miss::NotSubmitted`]: every bind of the cell in hp4 and hp5, with
//! no top level left invalid there), and the previous top level orders
//! its instances otherwise in the cell, every frame. So such a dispatch
//! (`VICTORY_HOST_RT_BIND`, [`at_submission`]) is given a stand-in top
//! level of its own address's ([`Planner::bind_for`], [`Taken::Deferred`]:
//! host structure memory the list holds) and its list's prelude, recorded
//! when the list is submitted, fills it ([`fill_at_submission`]): a clone
//! of the top level whose build was submitted before that list, in
//! submission order, for that address (the build named there when the
//! dispatch was recorded, [`Pending`], its builds and its bottom levels'
//! submitted and on no list but the dispatch's own, which it may build
//! after the dispatch), the card having run that build before the prelude
//! (one queue, the builds' and the prelude's UAV barriers); else, the
//! address naming a newer build since (the title's next frame recorded
//! before the tracer's list was submitted), that one only while it orders
//! its instances as the build at the record; else the previous top level
//! as before, under the same rule; else an empty top level (every ray a
//! miss). [`Planner::resolve`] says which. A program that reads only hit
//! or miss (the irradiance cache's shadow trace, [`Fill::ordered`]) is
//! given them whatever their instance order, from stand-ins of its own.
//!
//! Room under the cap: a bottom level's new buffer of structure memory
//! leaves an eighth of the cap, and bottom levels' scratch and uploads
//! leave [`TOP_ROOM`] to top levels, which have buffers of their own
//! ([`TOP_CHUNK`]); a batch's scratch is a ring of [`SCRATCH_RING`] bytes.
//! (hp1: the pool grew to 416 MiB in the street, then held 60% free; its
//! memory, 85-94 MiB of lists' scratch and the uploads left no room for
//! top levels' instance uploads, so every top level built again was
//! refused at the cap, its address named nothing, and every bind after
//! the middle of the run was "retired".) Every instance naming nothing is
//! counted by why: the refusal of its bottom level, let go of at the cap,
//! or never built here.
//!
//! What the device does is in [`device`], reached only with the switch
//! set; the planning ([`Planner`]) has no device and is what the tests
//! check. Structure memory, build scratch and the uploads of the last
//! frames together stay under `VICTORY_HOST_RT_MB` (default 512): a build
//! past it is refused and counted, after structures neither built, named
//! by a live top level nor given out lately were let go. This machine
//! lost the GPU twice to full VRAM.
//!
//! Every 5 s a line counts what was built, refit, unpacked, remapped and
//! refused (by reason).

use std::collections::{BTreeMap, HashMap, HashSet};
use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

/// `D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS`.
const ALLOW_UPDATE: u32 = 0x1;
const PREFER_FAST_TRACE: u32 = 0x4;
const PREFER_FAST_BUILD: u32 = 0x8;
const MINIMIZE_MEMORY: u32 = 0x10;
const PERFORM_UPDATE: u32 = 0x20;
/// The title's flags the host builds keep. ALLOW_COMPACTION (0x2) goes: a
/// compaction copy here names the source's structure, nothing compacts.
const KEPT_FLAGS: u32 = ALLOW_UPDATE | PREFER_FAST_TRACE | PREFER_FAST_BUILD | MINIMIZE_MEMORY;

/// DXGI formats the title's builder takes (0x18001c889, 0x18001c8af).
pub(crate) const R32G32B32_FLOAT: u32 = 6;
pub(crate) const QUANTIZED: u32 = 16;
pub(crate) const R32_UINT: u32 = 42;
pub(crate) const MESHLETS: u32 = 53;
pub(crate) const R16_UINT: u32 = 57;

/// `D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BYTE_ALIGNMENT`, for results
/// and scratch alike.
const ALIGN: u64 = 256;
/// Host structure memory is made in buffers of this size (a structure
/// larger than one gets a buffer of its own): one committed buffer per
/// structure would round each of the title's small ones to 64 KiB.
const CHUNK: u64 = 16 << 20;
/// Top levels' own buffers are made this size (or the structure's): a top
/// level is small, and finds room when bottom levels' buffers have none.
const TOP_CHUNK: u64 = 1 << 20;
/// A list's build scratch grows in steps of this.
const SCRATCH_STEP: u64 = 1 << 20;
/// The ops of one batch take their scratch one after the other up to this
/// many bytes; the op past it waits (a UAV barrier) for those before it and
/// takes it from the start again. One list's scratch is then this large, or
/// its largest op's, not the sum of its largest batch's (hp1: 85-94 MiB of
/// scratch over the lists, a sixth of the cap).
const SCRATCH_RING: u64 = 8 << 20;
/// Of the room under the cap, bottom levels' scratch and uploads leave
/// this much (at most a sixteenth of the cap) to top levels; a new buffer
/// of bottom-level memory leaves an eighth of the cap besides, for the
/// scratch and uploads of the frames to come. Before, structure memory
/// once grown to the cap (hp1: a 416 MiB pool, then 60% of it free) left
/// no room for the uploads of top levels' instances: every top level
/// built again was refused at the cap, and the address its views name
/// named nothing from then on ("retired").
const TOP_ROOM: u64 = 8 << 20;
/// A previous top level ([`Planner::promote`]) is given only while its
/// build is at most this many frames older than the frame that traces it
/// (one is usual: built in a frame, submitted, traced in the next), and
/// given up past that. Before, nothing bounded its age: while every top
/// level built at the address after it was invalid (a bottom level it
/// names found changed each frame) or refused at the cap, every dispatch
/// traced the same old one, for minutes and across scenes if the title
/// used the address again, and the light counted those binds as given.
const PREVIOUS_FRAMES: u64 = 3;
/// While the probes' light is the spliced tracer's
/// (`crate::host_rt_probes::Light`), a dispatch whose view finds no top
/// level it may be given is given the address's previous one up to this
/// many frames older than [`PREVIOUS_FRAMES`] allows ([`Taken::Stretched`],
/// counted apart), before its picture is taken back to the ambient
/// stand-in: a held, bounded age, and still only a top level whose builds
/// and its bottom levels' were submitted and are valid, and whose
/// instances the title's newest build there orders alike
/// ([`Miss::Shifted`]). A picture with a view given none ends the
/// tracer's light (`crate::host_rt_probes::Light`); in hp2's diner the
/// views were given one in 16-75% of binds. Previous top levels are kept
/// that long.
const STRETCH_FRAMES: u64 = 4;
/// Memory a structure let go of is used again only this many frames
/// later: lists recorded before may not have run. Uploads count against
/// the cap for as long. A list that traces a structure holds it longer,
/// until it is reset ([`Hold`]): it may be submitted later than that.
const KEEP_FRAMES: u64 = 4;
/// A stand-in for binds resolved at submission ([`Taken::Deferred`]) is
/// this many bytes at least.
const STAND_IN_LEAST: u64 = 64 << 10;
/// Top levels neither built nor asked for ([`host_tlas`]) for this many
/// frames, and bottom levels neither built nor named by a top level for
/// as long and held by no top level that is not stale itself, are let go
/// at the cap.
const STALE_FRAMES: u64 = 120;
/// A list's build scratch unused for this many frames is let go.
const SCRATCH_IDLE_FRAMES: u64 = 240;
/// `D3D12_RAYTRACING_INSTANCE_DESC`: 64 bytes, the bottom level's address
/// at +56, InstanceID (24 bits) and InstanceMask (8) in the dword at +48.
const INSTANCE: usize = 64;
const INSTANCE_ADDRESS: usize = 56;
const INSTANCE_MASK: usize = 51;
/// InstanceContributionToHitGroupIndex (24 bits) and the flags (8) in the
/// dword at +52.
const INSTANCE_CONTRIBUTION: usize = 52;
/// Instances read from one top level at most.
const MOST_INSTANCES: u32 = 1 << 20;
/// Geometries of one bottom level the hook reads at most.
pub const MOST_GEOMETRIES: u32 = 1 << 16;
/// Bytes of title memory one geometry's vertices, or its indices, may be
/// read from (more is refused as inputs).
const MOST_READ: u64 = 64 << 20;
/// Vertex format 16's decode block sits this many bytes before the
/// vertex buffer.
pub(crate) const BLOCK: u64 = 0x20;
const DEFAULT_CAP_MIB: u64 = 512;
const REPORT: Duration = Duration::from_secs(5);

/// Whether `VICTORY_HOST_RT` (`text`) asks for host structures: `1`, `on`
/// or `structures` (built, nothing traces them), or `probes` (built, and
/// the screen-probe tracer spliced to trace them: `victory_shader::splice`,
/// `crate::host_rt_probes`). Any other value but off is reported and
/// leaves them off, and so does the title's own
/// builder turned on (`VICTORY_BVH_BUILDER=1`, `builder`): the two never
/// run side by side (study section 7).
fn wanted(text: Option<&str>, builder: Option<&str>) -> bool {
    let asked = match text.map(str::trim) {
        None | Some("" | "0" | "off") => false,
        Some("1" | "on" | "structures" | "probes") => true,
        Some(other) => {
            tracing::warn!(value = other, "VICTORY_HOST_RT: unknown mode, host structures stay off");
            false
        }
    };
    if asked && builder == Some("1") {
        tracing::warn!("VICTORY_HOST_RT: refused with VICTORY_BVH_BUILDER=1 (the title's builder runs), host structures stay off");
        return false;
    }
    asked
}

/// Whether host structures are built (`VICTORY_HOST_RT`).
pub fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let builder = std::env::var("VICTORY_BVH_BUILDER").ok();
        wanted(std::env::var("VICTORY_HOST_RT").ok().as_deref(), builder.as_deref())
    })
}

/// Whether a spliced dispatch whose top level is on a list not submitted
/// yet when it is recorded is given one resolved at its list's submission
/// (`VICTORY_HOST_RT_BIND`, `text`: `submit`, the default, or `record`: the
/// previous top level then, as before).
fn bind_at_submission(text: Option<&str>) -> bool {
    match text.map(str::trim) {
        None | Some("" | "submit") => true,
        Some("record") => false,
        Some(other) => {
            tracing::warn!(value = other, "VICTORY_HOST_RT_BIND: unknown mode, binds are resolved at submission");
            true
        }
    }
}

/// [`bind_at_submission`] from the environment.
pub(crate) fn at_submission() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| bind_at_submission(std::env::var("VICTORY_HOST_RT_BIND").ok().as_deref()))
}

/// The cap in bytes from `VICTORY_HOST_RT_MB` (MiB, default 512).
fn cap_from(text: Option<&str>) -> u64 {
    let mib = match text.map(str::trim) {
        None | Some("") => DEFAULT_CAP_MIB,
        Some(t) => match t.parse::<u64>() {
            Ok(m) if m > 0 && m <= 1 << 20 => m,
            _ => {
                tracing::warn!(value = t, "VICTORY_HOST_RT_MB: not a size in MiB, {DEFAULT_CAP_MIB} taken");
                DEFAULT_CAP_MIB
            }
        },
    };
    mib << 20
}

/// `D3D12_RAYTRACING_GEOMETRY_DESC` with the triangles' part of its union
/// (56 bytes), as the title hands it to its builder.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TitleGeometry {
    /// 0 triangles, 1 boxes.
    pub kind: u32,
    pub flags: u32,
    /// The GPU address of a 3x4 matrix, or 0.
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

const _: () = assert!(size_of::<TitleGeometry>() == 0x38);

/// What a build is of, as the title gives it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TitleInputs {
    /// A bottom level's geometries (empty: the hook could not read them).
    Bottom(Vec<TitleGeometry>),
    /// A top level: `count` instance descs at the title GPU address
    /// `descs`, an array (`layout` 0) or an array of addresses of them (1).
    Top { count: u32, layout: u32, descs: u64 },
}

/// One structure the title builds, refits or rehydrates.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TitleBuild {
    pub dest: u64,
    pub source: u64,
    /// The title's build flags (PERFORM_UPDATE 0x20 for a refit).
    pub flags: u32,
    pub inputs: TitleInputs,
    /// From `Rehydrate...Batched2X`: built anew from its geometry, the
    /// serialized console structure behind it unread.
    pub rehydrate: bool,
}

/// Why a structure was not built.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Refusal {
    /// An index or vertex format the host does not build from.
    Format,
    /// Procedural boxes.
    Boxes,
    /// Vertex or transform memory outside every title memory range the
    /// host has a copy of.
    Unmapped,
    /// Title memory the CPU reads (packed vertices and their block,
    /// indices, instance descs) with a page that is not there.
    Unreadable,
    /// Meshlet indices that do not hold together (a triangle's group past
    /// the header's count, more triangles than the header's words).
    Packed,
    /// An index at or past the geometry's vertex count.
    IndexRange,
    /// A vertex or index address, or a stride, Vulkan does not take
    /// (misaligned for its format, or a stride the builder would not read).
    Align,
    /// PREFER_FAST_TRACE with PREFER_FAST_BUILD (D3D12 refuses both).
    Flags,
    /// Inputs that cannot be built (no geometry, no vertices, a
    /// misaligned dest or transform, an unknown layout, too much to read).
    Inputs,
    /// The driver gave no size.
    Prebuild,
    /// Past `VICTORY_HOST_RT_MB`.
    Cap,
    /// A compaction copy of a structure this side holds nothing for.
    CopyUnknown,
    /// A copy mode other than compaction (the DLL ignores those too).
    CopyMode,
    /// No host device, list or DXR support, or no memory for scratch or
    /// an upload.
    Device,
    /// At the submission: title memory the CPU read at the record holds
    /// other bytes.
    Changed,
    /// At the submission: shaders may be writing title memory the CPU
    /// read, which title memory does not show yet.
    GpuWritten,
    /// The list it was recorded on was reset (or went) without being
    /// submitted: its structure holds nothing of that build.
    Discarded,
    /// At the submission: a top level whose bottom levels' last builds are
    /// on a list not submitted yet (later in this submission, a later one
    /// or none), so it was built from what their memory held before.
    Order,
}

const REFUSALS: [(Refusal, &str); 18] = [
    (Refusal::Format, "format"),
    (Refusal::Boxes, "boxes"),
    (Refusal::Unmapped, "unmapped"),
    (Refusal::Unreadable, "unreadable"),
    (Refusal::Packed, "packed"),
    (Refusal::IndexRange, "index-range"),
    (Refusal::Align, "align"),
    (Refusal::Flags, "flags"),
    (Refusal::Inputs, "inputs"),
    (Refusal::Prebuild, "prebuild"),
    (Refusal::Cap, "cap"),
    (Refusal::CopyUnknown, "copy-unknown"),
    (Refusal::CopyMode, "copy-mode"),
    (Refusal::Device, "device"),
    (Refusal::Changed, "changed"),
    (Refusal::GpuWritten, "gpu-written"),
    (Refusal::Discarded, "discarded"),
    (Refusal::Order, "order"),
];

/// Vertex format 16 as the title's builder reads it (program @0x802d0,
/// code 0, 0x4a0-0x628; the static mesh programs MS_VS_Transform(D) decode
/// the same): 8 bytes a vertex, d0 = dword +0, d1 = dword +4,
///   C = d0 >> 8, B = (d0 & 0xff) | (d1 & 0xffff) << 8, A = d1 >> 16,
///   c0 = scale0 * C + off0, c1 = scale1 * B + off1, c2 = scale2 * A + off2,
/// the offsets, mode and scales from the 32 bytes before the vertex buffer
/// (VB-0x20 off0, off1, off2, mode; VB-0x10 scale0, scale1, scale2), and
/// (x, y, z) = (c2, c1, c0) in mode 0, (c1, c2, c0) in mode 1, (c0, c1, c2)
/// otherwise.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Quantized {
    offset: [f32; 3],
    mode: u32,
    scale: [f32; 3],
}

impl Quantized {
    /// The decode block: the 32 bytes at VB-0x20 (the last dword unread).
    pub(crate) fn from_block(block: &[u8]) -> Quantized {
        let dword = |i: usize| u32::from_le_bytes(block[4 * i..4 * i + 4].try_into().unwrap());
        let float = |i: usize| f32::from_bits(dword(i));
        Quantized { offset: [float(0), float(1), float(2)], mode: dword(3), scale: [float(4), float(5), float(6)] }
    }

    /// The position of the vertex `d0`, `d1`.
    pub(crate) fn position(&self, d0: u32, d1: u32) -> [f32; 3] {
        let c = d0 >> 8;
        let b = (d0 & 0xff) | (d1 & 0xffff) << 8;
        let a = d1 >> 16;
        // v_mad_f32: rounded after the multiply, not fused (the mesh
        // programs fuse; the builder's is what the title's structures
        // hold). The integers are at most 24 bits: exact as floats.
        let at = |i: usize, q: u32| {
            let scaled = self.scale[i] * q as f32;
            scaled + self.offset[i]
        };
        let (c0, c1, c2) = (at(0, c), at(1, b), at(2, a));
        match self.mode {
            0 => [c2, c1, c0],
            1 => [c1, c2, c0],
            _ => [c0, c1, c2],
        }
    }
}

/// Title memory from VB-0x20 on (`bytes`: the block, then `count`
/// vertices of `stride` bytes) unpacked to R32G32B32_FLOAT, stride 12.
fn unpack_quantized(bytes: &[u8], count: u32, stride: u64) -> Vec<u8> {
    let q = Quantized::from_block(&bytes[..BLOCK as usize]);
    let mut out = Vec::with_capacity(count as usize * 12);
    for i in 0..u64::from(count) {
        let at = (BLOCK + i * stride) as usize;
        let d0 = u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap());
        let d1 = u32::from_le_bytes(bytes[at + 4..at + 8].try_into().unwrap());
        for c in q.position(d0, d1) {
            out.extend_from_slice(&c.to_le_bytes());
        }
    }
    out
}

/// Index format 53 as the title's builder reads it (program @0x802d0,
/// mode 4: 0x16c-0x2b0 for a thread's first triangle, 0xa44-0xb88 for its
/// second; the static mesh programs read the same layout, MS 0x148-0x1f4
/// and 0x994-0x9e4). `read(offset, out)` reads the index buffer at
/// `offset`; false if a page is not there.
/// - dwords h0, h1 at +0: tri_base = 12 + 16 * (h0 & 0x1ffff) (a 12-byte
///   header, then one 16-byte record a group), idx_base = tri_base + 4 * h1
///   (h1 triangle words);
/// - triangle k: the word w at tri_base + 4k; three local indices w & 0x7f,
///   (w >> 7) & 0x7f, (w >> 14) & 0x7f, and its group g = w >> 21;
/// - group g: dwords r0, r1 at 12 + 16g (its other two are read by
///   neither the builder nor the mesh programs' index path); base =
///   (r1 & 0xffff) | ((r0 >> 14) & 1) << 16;
/// - index j of triangle k: the u16 at idx_base + 2 * (base + local_j).
///
/// With `winding` (bit 15 of the geometry's stride, which the DLL ORs into
/// the program's constant 6 at 0x18001c971; s27 at 0x0d4-0x0e8) indices 0
/// and 2 swap (0x28c-0x294, 0xb5c-0xb64).
/// Out: 3 indices a triangle, in the title's order. Refused: a group past
/// the header's count or more triangles than its words (the builder does
/// not check: it would read other parts of the buffer as these).
pub(crate) fn unpack_meshlets(
    read: &mut dyn FnMut(u64, &mut [u8]) -> bool,
    triangles: u32,
    winding: bool,
) -> Result<Vec<u32>, Refusal> {
    let mut head = [0u8; 8];
    if !read(0, &mut head) {
        return Err(Refusal::Unreadable);
    }
    let h0 = u32::from_le_bytes(head[0..4].try_into().unwrap());
    let h1 = u32::from_le_bytes(head[4..8].try_into().unwrap());
    let groups = u64::from(h0 & 0x1ffff);
    let (words, triangles) = (u64::from(h1), u64::from(triangles));
    if triangles > words {
        return Err(Refusal::Packed);
    }
    let tri_base = 12 + 16 * groups;
    let idx_base = tri_base + 4 * words;
    // The group records and the triangles' words, after the header.
    let table_len = tri_base + 4 * triangles - 12;
    if table_len > MOST_READ {
        return Err(Refusal::Inputs);
    }
    let mut table = vec![0u8; table_len as usize];
    if !read(12, &mut table) {
        return Err(Refusal::Unreadable);
    }
    let dword = |at: u64| u32::from_le_bytes(table[at as usize..at as usize + 4].try_into().unwrap());
    let mut places = Vec::with_capacity(3 * triangles as usize);
    let mut most = 0;
    for k in 0..triangles {
        let w = dword(tri_base - 12 + 4 * k);
        let g = u64::from(w >> 21);
        if g >= groups {
            return Err(Refusal::Packed);
        }
        let (r0, r1) = (dword(16 * g), dword(16 * g + 4));
        let base = u64::from((r1 & 0xffff) | ((r0 >> 14) & 1) << 16);
        let p = [w & 0x7f, (w >> 7) & 0x7f, (w >> 14) & 0x7f].map(|l| base + u64::from(l));
        let p = if winding { [p[2], p[1], p[0]] } else { p };
        most = most.max(p[0]).max(p[1]).max(p[2]);
        places.extend_from_slice(&p);
    }
    if places.is_empty() {
        return Ok(Vec::new());
    }
    let len = 2 * (most + 1);
    if len > MOST_READ {
        return Err(Refusal::Inputs);
    }
    let mut values = vec![0u8; len as usize];
    if !read(idx_base, &mut values) {
        return Err(Refusal::Unreadable);
    }
    Ok(places
        .into_iter()
        .map(|p| u32::from(u16::from_le_bytes([values[2 * p as usize], values[2 * p as usize + 1]])))
        .collect())
}

/// The title's StrideInBytes as its builder takes it: the low dword ORed
/// into a constant whose bits 0-14 are the stride, bit 15 the meshlet
/// winding flag and bits 16-19 the vertex code (0x18001c971, program
/// 0x2c8-0x2d0). A stride past 0xffff would change the code: refused.
fn stride_of(raw: u64) -> Result<(u64, bool), Refusal> {
    if raw > 0xffff {
        return Err(Refusal::Align);
    }
    Ok((raw & 0x7fff, raw & 0x8000 != 0))
}

/// `indices` checked against `vertex_count` and laid out for the host:
/// R16_UINT while every index fits under 0xffff (no strip-cut value can
/// come up), R32_UINT otherwise, or when the title's were R32 already.
fn host_indices(indices: &[u32], vertex_count: u32, wide: bool) -> Result<(u32, Vec<u8>), Refusal> {
    if indices.iter().any(|&i| i >= vertex_count) {
        return Err(Refusal::IndexRange);
    }
    if wide || vertex_count > 0xffff {
        Ok((R32_UINT, indices.iter().flat_map(|i| i.to_le_bytes()).collect()))
    } else {
        Ok((R16_UINT, indices.iter().flat_map(|&i| (i as u16).to_le_bytes()).collect()))
    }
}

/// What an update's indices must match of its source's, and what title
/// memory read at the record must still hold at the submission: FNV-1a
/// over 8-byte words (each step a bijection of the state, so bytes that
/// differ in one word always give another hash), the length first.
fn hash(bytes: &[u8]) -> u64 {
    const PRIME: u64 = 0x100_0000_01b3;
    let mut words = bytes.chunks_exact(8);
    let mut h = (0xcbf2_9ce4_8422_2325 ^ bytes.len() as u64).wrapping_mul(PRIME);
    for w in &mut words {
        h = (h ^ u64::from_le_bytes(w.try_into().unwrap())).wrapping_mul(PRIME).rotate_left(29);
    }
    words.remainder().iter().fold(h, |h, &b| (h ^ u64::from(b)).wrapping_mul(PRIME))
}

/// What an instance index means to the title's passes after the tracer,
/// for a top level's instance descs as the title gave them (before
/// [`Planner::remap`]): per instance its InstanceID, its contribution to
/// the hit group index (24 bits each) and its bottom level's title
/// address, hashed in order. A probe resolve (CS_RaytracingResolve,
/// study section 2) looks the hit's InstanceIndex up in the title's
/// instance buffer of the frame it runs in: the transform, the
/// contribution (which picks the 0x74-byte material record and the
/// geometry's index buffer) and the id. A previous top level whose
/// instances are ordered otherwise than the title's newest build at its
/// address would have its hits shaded with another instance's material
/// ([`Miss::Shifted`]). The transforms are left out: an instance moved
/// since is traced where it was a frame or a few before.
fn instance_layout(instances: &[u8]) -> u64 {
    let mut key = Vec::with_capacity(instances.len() / INSTANCE * 16);
    for d in instances.chunks_exact(INSTANCE) {
        let word = |at: usize| u32::from_le_bytes(d[at..at + 4].try_into().unwrap()) & 0xff_ffff;
        key.extend_from_slice(&word(48).to_le_bytes());
        key.extend_from_slice(&word(INSTANCE_CONTRIBUTION).to_le_bytes());
        key.extend_from_slice(&d[INSTANCE_ADDRESS..INSTANCE]);
    }
    hash(&key)
}

/// Title memory the CPU read for a structure at the record, by its hash.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Region {
    address: u64,
    len: u64,
    hash: u64,
}

impl Region {
    fn of(address: u64, bytes: &[u8]) -> Region {
        Region { address, len: bytes.len() as u64, hash: hash(bytes) }
    }
}

/// A structure's reads, done again at the list's submission
/// ([`run_checks`]): its id and which of its builds (`build`, counted per
/// structure) they were for.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Check {
    id: u64,
    build: u64,
    regions: Vec<Region>,
}

/// A late refusal: `why` for the build `build` of the structure `id`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Note {
    id: u64,
    build: u64,
    why: Refusal,
}

/// What submissions tell the planner, taken at its next call
/// ([`Planner::drain`]): the late refusals, the checks done, the bytes
/// read again and the time it took.
#[derive(Default)]
pub(crate) struct Sink {
    notes: Mutex<Vec<Note>>,
    checks: AtomicU64,
    bytes: AtomicU64,
    us: AtomicU64,
    /// Structures a list that traced them no longer holds ([`Hold`]).
    unpins: Mutex<Vec<u64>>,
}

impl Sink {
    fn note(&self, notes: Vec<Note>) {
        if !notes.is_empty() {
            self.notes.lock().unwrap_or_else(|e| e.into_inner()).extend(notes);
        }
    }
}

/// A list's recording a structure's last build or update is on
/// (`recording`, [`crate::host::HostList::recording`]: not the host list's
/// address, which a title list's next host list takes while this one
/// waits for its submission, `crate::list::detach`) and whether that
/// recording was submitted ([`Recording`]). The card runs the build before a
/// dispatch only if the dispatch is later on the same recording, or on a
/// list submitted after it (one queue, a full barrier after each
/// submission in vkd3d-proton; the builds' UAV barriers order lists of one
/// submission).
#[derive(Debug)]
pub(crate) struct Mark {
    recording: u64,
    state: std::sync::atomic::AtomicU8,
}

const RECORDED: u8 = 0;
const SUBMITTED: u8 = 1;
const DISCARDED: u8 = 2;

impl Mark {
    pub(crate) fn new(recording: u64) -> Arc<Mark> {
        Arc::new(Mark { recording, state: std::sync::atomic::AtomicU8::new(RECORDED) })
    }

    fn state(&self) -> u8 {
        self.state.load(Ordering::Acquire)
    }

    /// Whether what was built under this mark has run before work recorded
    /// now on the recording `recording` runs: submitted, or recorded
    /// earlier on that same recording.
    fn before(&self, recording: u64) -> bool {
        match self.state() {
            SUBMITTED => true,
            RECORDED => self.recording == recording,
            _ => false,
        }
    }
}

/// A list's builds as the step it runs at its submission holds them
/// (`device::record`): run, they are submitted ([`Recording::submitted`]);
/// dropped first (the list reset or gone without a submission), what they
/// built is nothing (late refusals, [`Refusal::Discarded`]).
pub(crate) struct Recording {
    mark: Arc<Mark>,
    /// Each structure's id and build.
    builds: Vec<(u64, u64)>,
    /// The top levels' ids and builds with the marks of the bottom levels
    /// they name, as they were when they were planned.
    tops: Vec<(u64, u64, Vec<Arc<Mark>>)>,
    sink: Arc<Sink>,
}

impl Recording {
    pub(crate) fn new(mark: Arc<Mark>, batch: &mut Batch, sink: Arc<Sink>) -> Recording {
        Recording { mark, builds: std::mem::take(&mut batch.built), tops: std::mem::take(&mut batch.tops), sink }
    }

    /// The list is submitted: its builds run before every list submitted
    /// after it. A top level of it whose bottom levels' builds are on a
    /// list not submitted by now read their memory before they were built
    /// (late refusal [`Refusal::Order`]). The notes go out before the mark
    /// says submitted (as the list's checks, run before this step): a
    /// planner that sees the mark submitted and then takes the notes
    /// ([`Planner::promote`]) misses none of them.
    pub(crate) fn submitted(&self) {
        let recording = self.mark.recording;
        if self.mark.state() == DISCARDED {
            return;
        }
        let notes = self
            .tops
            .iter()
            .filter(|(_, _, refs)| refs.iter().any(|m| !m.before(recording)))
            .map(|&(id, build, _)| Note { id, build, why: Refusal::Order })
            .collect();
        self.sink.note(notes);
        let _ = self.mark.state.compare_exchange(RECORDED, SUBMITTED, Ordering::AcqRel, Ordering::Acquire);
    }
}

impl Drop for Recording {
    fn drop(&mut self) {
        if self.mark.state.compare_exchange(RECORDED, DISCARDED, Ordering::AcqRel, Ordering::Acquire).is_ok() {
            let notes = self.builds.iter().map(|&(id, build)| Note { id, build, why: Refusal::Discarded }).collect();
            self.sink.note(notes);
        }
    }
}

/// The structures a list that traces a top level holds, until it is reset
/// or goes (every submission of it has run then): neither built or
/// updated in place nor their memory given to another structure.
pub(crate) struct Hold {
    ids: Vec<u64>,
    sink: Arc<Sink>,
}

impl Drop for Hold {
    fn drop(&mut self) {
        let ids = std::mem::take(&mut self.ids);
        self.sink.unpins.lock().unwrap_or_else(|e| e.into_inner()).extend(ids);
    }
}

/// Which top level a dispatch is given for a title address
/// ([`Planner::bind_for`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Taken {
    /// The one named there.
    Now,
    /// The address's previous one, at most [`PREVIOUS_FRAMES`] older.
    Previous,
    /// The previous one, older than that but at most [`STRETCH_FRAMES`]
    /// more, asked for in a picture whose light is the tracer's.
    Stretched,
    /// The one named there is on a list not submitted yet: a stand-in of
    /// this many bytes, filled at the dispatch's list's submission
    /// ([`Planner::resolve`], [`fill_at_submission`]).
    Deferred(u64),
}

/// A spliced dispatch's top level to be resolved at its list's submission
/// ([`Taken::Deferred`]): the title's address, the stand-in's host GPU
/// address and bytes, whether the previous top level may be given
/// stretched, whether the program reads which instance it hit (the probe
/// tracer: a top level given must order its instances as the title's
/// build of the dispatch's frame; the shadow trace reads only hit or
/// miss), the dispatch's view (for the probes' line), and the top level
/// named at the address when it was recorded ([`Pending`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Fill {
    pub(crate) address: u64,
    pub(crate) gpu: u64,
    pub(crate) len: u64,
    pub(crate) stretch: bool,
    pub(crate) ordered: bool,
    pub(crate) view: usize,
    pub(crate) pending: Option<Pending>,
}

/// The title's top-level build named at an address when a dispatch left
/// to its list's submission was recorded ([`Planner::pending`]): the
/// structure's id, its build count then and its [`instance_layout`]. At
/// the submission the address may name a newer build (the title's next
/// frame recorded before the tracer's list was submitted): that one is
/// not the dispatch's own ([`Resolved::replaced`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Pending {
    pub(crate) id: u64,
    pub(crate) builds: u64,
    pub(crate) layout: u64,
}

/// What a [`Fill`] was given at its list's submission
/// ([`Planner::resolve`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum AtSubmission {
    /// The top level named at the address at the record (the same build),
    /// its builds and its bottom levels' submitted before the list.
    Own,
    /// A newer build named at the address since the record, submitted
    /// before the list as [`AtSubmission::Own`] is, whose instances are
    /// ordered as the one at the record (or the program does not read
    /// them, [`Fill::ordered`]).
    Newer,
    /// The address's previous one (as [`Taken::Previous`] and
    /// [`Taken::Stretched`]).
    Previous,
    Stretched,
    /// None, for this reason: the stand-in is an empty top level.
    None(Miss),
}

/// A [`Fill`] resolved: what it was given (with the host GPU address of
/// the top level cloned, none for an empty one); whether the build named
/// at the address at the record was then still on a list not submitted
/// (or built on the dispatch's own list, after it): the title's build of
/// it comes after the tracer in submission order; and whether the address
/// names another build since the record (`later` is then false: that
/// build's list is not known any more).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Resolved {
    pub(crate) given: AtSubmission,
    pub(crate) source: Option<u64>,
    pub(crate) later: bool,
    pub(crate) replaced: bool,
}

/// Why no host top level is given for a title address ([`Planner::bind`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Miss {
    /// No top level was ever built at that address (or host structures
    /// are off).
    NeverBuilt,
    /// Its last build, or the last build of a bottom level it names, is on
    /// a list not submitted yet, and not earlier on the dispatch's.
    NotSubmitted,
    /// One was, and was let go of since (refused, evicted, written over by
    /// the title).
    Retired,
    /// It is held, but doubtful, discarded, built in the wrong order, or a
    /// bottom level it names changed or went since its build; or the
    /// address names a bottom level.
    Invalid,
    /// The one named there is not given (for one of the reasons above),
    /// and the address's previous one would be, but the title's newest
    /// build there orders its instances otherwise ([`instance_layout`]),
    /// or its instances could not be read: the title's passes after the
    /// tracer would shade its hits with other instances' materials.
    Shifted,
}

/// Why title memory read at the record cannot be trusted at the
/// submission: shaders may be writing a range (`written`), a range is not
/// readable (`read`) or holds other bytes. Ok: the bytes read again.
fn late(regions: &[Region], read: &mut dyn FnMut(u64, &mut [u8]) -> bool, written: &mut dyn FnMut(u64, u64) -> bool) -> Result<u64, Refusal> {
    let mut bytes = Vec::new();
    let mut total = 0;
    for r in regions {
        if written(r.address, r.len) {
            return Err(Refusal::GpuWritten);
        }
        bytes.clear();
        bytes.resize(r.len as usize, 0);
        if !read(r.address, &mut bytes) {
            return Err(Refusal::Unreadable);
        }
        total += r.len;
        if hash(&bytes) != r.hash {
            return Err(Refusal::Changed);
        }
    }
    Ok(total)
}

/// At a list's submission, in order with its steps: each structure's
/// reads done again ([`late`]); what fails goes to `sink`.
fn run_checks(checks: &[Check], sink: &Sink, read: &mut dyn FnMut(u64, &mut [u8]) -> bool, written: &mut dyn FnMut(u64, u64) -> bool) {
    let started = Instant::now();
    let mut notes = Vec::new();
    for c in checks {
        match late(&c.regions, read, written) {
            Ok(n) => {
                sink.bytes.fetch_add(n, Ordering::Relaxed);
            }
            Err(why) => notes.push(Note { id: c.id, build: c.build, why }),
        }
    }
    sink.checks.fetch_add(checks.len() as u64, Ordering::Relaxed);
    sink.us.fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
    sink.note(notes);
}

/// A geometry as the host builds it: host GPU addresses, host formats.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct HostGeometry {
    pub(crate) flags: u32,
    pub(crate) transform: u64,
    pub(crate) index_format: u32,
    pub(crate) vertex_format: u32,
    pub(crate) index_count: u32,
    pub(crate) vertex_count: u32,
    pub(crate) index_buffer: u64,
    pub(crate) vertex_buffer: u64,
    pub(crate) vertex_stride: u64,
}

/// What must not change between a geometry's build and an update of it:
/// flags, formats, counts, a transform or none, and the indices' bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct GeometryKey {
    flags: u32,
    index_format: u32,
    vertex_format: u32,
    index_count: u32,
    vertex_count: u32,
    transform: bool,
    indices: u64,
}

/// What an update must match of its source: the build flags kept (D3D12
/// wants an update's flags to be its source's, PERFORM_UPDATE aside) and
/// each geometry's key. Empty for a top level.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct Signature {
    flags: u32,
    geometries: Vec<GeometryKey>,
}

/// A build's inputs as the host driver gets them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum HostInputs {
    Bottom(Vec<HostGeometry>),
    /// Instance descs already remapped, and where they were uploaded for
    /// the build (0 with none).
    Top { count: u32, instances: Vec<u8>, address: u64 },
}

/// The driver's sizes for some inputs
/// (`D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Prebuild {
    pub(crate) result: u64,
    pub(crate) scratch: u64,
    pub(crate) update_scratch: u64,
}

/// One host build or update.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Op {
    pub(crate) flags: u32,
    pub(crate) inputs: HostInputs,
    /// Host GPU addresses.
    pub(crate) dest: u64,
    /// For an update; 0 otherwise.
    pub(crate) source: u64,
    /// The offset of its scratch in the list's scratch buffer.
    pub(crate) scratch: u64,
    /// A UAV barrier first: it reads or writes what an earlier op of the
    /// batch wrote.
    pub(crate) barrier: bool,
}

/// The ops of one hooked call, in its order, the scratch they need, and
/// the reads to do again at the list's submission.
#[derive(Debug, Default)]
pub(crate) struct Batch {
    pub(crate) ops: Vec<Op>,
    /// Where the next op's scratch begins in the list's scratch, and the
    /// end of the furthest any op takes ([`SCRATCH_RING`]).
    pub(crate) scratch: u64,
    pub(crate) scratch_end: u64,
    pub(crate) checks: Vec<Check>,
    /// The structures built or updated (id, build), for [`Recording`].
    pub(crate) built: Vec<(u64, u64)>,
    /// Of them the top levels, with their bottom levels' marks.
    pub(crate) tops: Vec<(u64, u64, Vec<Arc<Mark>>)>,
}

/// What the planner asks of the device, for the list of the hooked call.
pub(crate) trait Backend {
    /// The driver's sizes for `inputs` built with `flags`.
    fn prebuild(&mut self, flags: u32, inputs: &HostInputs) -> Option<Prebuild>;
    /// A new buffer of structure memory, `size` bytes: its GPU address.
    fn chunk(&mut self, size: u64) -> Option<u64>;
    /// The host GPU address of `len` bytes of title memory at `address`,
    /// up to date when the list runs.
    fn memory(&mut self, address: u64, len: u64) -> Option<u64>;
    /// Reads title memory at `address` into `out` without faulting; false
    /// if a page of it is not there.
    fn read(&mut self, address: u64, out: &mut [u8]) -> bool;
    /// Upload memory holding `bytes` until the list is reset: its host GPU
    /// address, 256-byte aligned.
    fn upload(&mut self, bytes: &[u8]) -> Option<u64>;
    /// The size of the list's build scratch now (0: none yet).
    fn scratch_size(&self) -> u64;
    /// Makes the list's build scratch `size` bytes; the one it had is kept
    /// until the list is reset. False if it cannot be made.
    fn grow_scratch(&mut self, size: u64) -> bool;
}

/// A range of a pool buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Span {
    chunk: usize,
    offset: u64,
    len: u64,
}

struct Chunk {
    gpu: u64,
    /// Free ranges: offset to length.
    free: BTreeMap<u64, u64>,
    /// Made for top levels ([`TOP_CHUNK`]): bottom levels take none of it.
    tops: bool,
}

/// Host structure memory: buffers made as needed, never given back,
/// handed out in 256-byte multiples, first fit. A top level takes from
/// top levels' buffers first, then from any; a bottom level only from
/// bottom levels'.
#[derive(Default)]
struct Pool {
    chunks: Vec<Chunk>,
    made: u64,
}

impl Pool {
    fn take(&mut self, len: u64, top: bool) -> Option<Span> {
        let passes: &[bool] = if top { &[true, false] } else { &[false] };
        for &tops in passes {
            for (i, c) in self.chunks.iter_mut().enumerate().filter(|(_, c)| c.tops == tops) {
                let Some((&at, &n)) = c.free.iter().find(|&(_, &n)| n >= len) else {
                    continue;
                };
                c.free.remove(&at);
                if n > len {
                    c.free.insert(at + len, n - len);
                }
                return Some(Span { chunk: i, offset: at, len });
            }
        }
        None
    }

    fn add(&mut self, gpu: u64, size: u64, tops: bool) {
        self.chunks.push(Chunk { gpu, free: BTreeMap::from([(0, size)]), tops });
        self.made += size;
    }

    /// Gives `s` back, joined with free neighbours.
    fn give(&mut self, s: Span) {
        let free = &mut self.chunks[s.chunk].free;
        let (mut at, mut len) = (s.offset, s.len);
        if let Some((&before, &n)) = free.range(..at).next_back()
            && before + n == at
        {
            free.remove(&before);
            at = before;
            len += n;
        }
        if let Some(n) = free.remove(&(s.offset + s.len)) {
            len += n;
        }
        free.insert(at, len);
    }

    fn gpu(&self, s: Span) -> u64 {
        self.chunks[s.chunk].gpu + s.offset
    }

    fn free(&self) -> u64 {
        self.chunks.iter().flat_map(|c| c.free.values()).sum()
    }
}

/// A host structure.
struct Structure {
    span: Span,
    gpu: u64,
    top: bool,
    /// Its build flags (ALLOW_UPDATE: it may be updated) and geometry.
    signature: Signature,
    prebuild: Prebuild,
    /// The title addresses that name it (its dest, compaction copies').
    names: Vec<u64>,
    /// The last frame it was built, updated, named by a top level or given
    /// out ([`host_tlas`]).
    used: u64,
    /// The frame of its last build or update (a previous top level's age,
    /// [`PREVIOUS_FRAMES`]).
    built: u64,
    /// Its builds and updates so far (a late refusal is for the last one).
    builds: u64,
    /// No late refusal of its last build or update; for a top level also
    /// none of the bottom levels it holds changed or went since.
    valid: bool,
    /// A top level's bottom levels (ids), while it is valid.
    refs: Vec<u64>,
    /// A bottom level's valid top levels that hold it (ids).
    users: Vec<u64>,
    /// Where its last build or update was recorded, and whether that list
    /// was submitted.
    mark: Arc<Mark>,
    /// Named by nothing any more (built again elsewhere, refused, let go
    /// of) but kept, as it was, for a previous top level ([`Planner`]'s
    /// `keeps`): its memory and the top levels that hold it stay valid
    /// until no previous top level keeps it.
    orphan: bool,
    /// A top level's [`instance_layout`] (0 for a bottom level).
    layout: u64,
}

impl Structure {
    fn updatable(&self) -> bool {
        self.signature.flags & ALLOW_UPDATE != 0
    }
}

/// Counts over a report window.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct Counters {
    pub(crate) built: u64,
    pub(crate) rehydrated: u64,
    pub(crate) refit: u64,
    /// Refits built anew: their source was not updatable here, or was
    /// built with other flags, or its geometry changed, or nothing was
    /// held for it.
    pub(crate) refit_rebuilt: u64,
    pub(crate) tlas: u64,
    pub(crate) bytes: u64,
    pub(crate) remapped: u64,
    pub(crate) unknown: u64,
    /// Of `unknown`: instances naming a bottom level found doubtful.
    pub(crate) doubtful: u64,
    /// Instances with a null bottom-level address (inactive already).
    pub(crate) inactive: u64,
    pub(crate) aliases: u64,
    pub(crate) evicted: u64,
    /// Top levels left invalid: a bottom level they hold was built,
    /// updated, let go of or found doubtful.
    pub(crate) invalidated: u64,
    /// Structures' reads done again at submissions, the bytes, the time.
    pub(crate) checks: u64,
    pub(crate) checked: u64,
    pub(crate) check_us: u64,
    /// Late refusals by reason (at submissions).
    pub(crate) late: [u64; REFUSALS.len()],
    /// Geometries whose vertices (format 16) or indices (format 53) were
    /// unpacked, and whose indices (57, 42) were copied.
    pub(crate) quantized: u64,
    pub(crate) meshlets: u64,
    pub(crate) copied: u64,
    /// Title memory read on the CPU, bytes uploaded for builds, and the
    /// time reading, unpacking and uploading took.
    pub(crate) read: u64,
    pub(crate) staged: u64,
    pub(crate) unpack_us: u64,
    pub(crate) refused: [u64; REFUSALS.len()],
    /// Of `unknown`, by why their address names nothing: refused (by
    /// reason, [`REFUSALS`]), let go of at the cap ([`EVICTED`]), or never
    /// built here ([`NEVER_SEEN`]: before the hook, or not a bottom level).
    pub(crate) unknown_by: [u64; GONE_KINDS],
    /// Top levels that became an address's previous top level, and
    /// previous top levels given up (at the cap, stale, found invalid, or
    /// older than [`PREVIOUS_FRAMES`]; of them, those too old).
    pub(crate) promoted: u64,
    pub(crate) shed: u64,
    pub(crate) aged: u64,
    /// Structures named by nothing any more and kept for a previous top
    /// level ([`Structure::orphan`]).
    pub(crate) orphaned: u64,
    /// Refusals at the cap that gave up no previous or newest top level:
    /// what they keep named by nothing was under [`Planner::orphan_budget`].
    pub(crate) unshed: u64,
    /// Previous top levels given past [`PREVIOUS_FRAMES`] ([`Taken::Stretched`]).
    pub(crate) stretched: u64,
    /// Previous top levels not given: the title's newest build at the
    /// address orders its instances otherwise ([`Miss::Shifted`]).
    pub(crate) shifted: u64,
    /// Binds left to their list's submission ([`Taken::Deferred`]), the
    /// stand-ins made for them and their bytes, and binds that found no
    /// room for one (given as at the record).
    pub(crate) deferred: u64,
    pub(crate) stand_ins: u64,
    pub(crate) stand_in_bytes: u64,
    pub(crate) stand_in_refused: u64,
    /// Of the stand-ins filled at their submission ([`Planner::resolve`]):
    /// given the build named there at the record, a newer one named there
    /// since, the previous one, none; those whose build named there at the
    /// record was still not submitted then, and those whose address names
    /// another build since the record.
    pub(crate) own: u64,
    pub(crate) newer: u64,
    pub(crate) previous: u64,
    pub(crate) none: u64,
    pub(crate) later: u64,
    pub(crate) replaced: u64,
    /// Per spliced view (`victory_shader::splice::VIEWS`, as `Fill::view`)
    /// whose address a dispatch asked for: the top levels built there,
    /// those of them empty, and their instances: all, those given a host
    /// bottom level, those masked out as none was (or it was doubtful) and
    /// those with a null address ([`Planner::remap`]). A view whose builds
    /// give no instance a host bottom level commits no hit.
    pub(crate) views: [[u64; VIEW_TOP_KINDS]; SPLICED_VIEWS],
}

/// The spliced programs' views, and what [`Counters::views`] counts of
/// each.
const SPLICED_VIEWS: usize = victory_shader::splice::VIEWS as usize;
const VIEW_TOP_KINDS: usize = 6;

/// [`Counters::unknown_by`]: after the refusals, let go of at the cap,
/// never built here.
const EVICTED: usize = REFUSALS.len();
const NEVER_SEEN: usize = REFUSALS.len() + 1;
const GONE_KINDS: usize = REFUSALS.len() + 2;

impl Counters {
    fn refuse(&mut self, why: Refusal) {
        self.refused[why as usize] += 1;
    }
}

/// One build the planner takes: a [`TitleBuild`] with its instance descs
/// read.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Build {
    pub(crate) dest: u64,
    pub(crate) source: u64,
    pub(crate) flags: u32,
    pub(crate) given: Given,
    pub(crate) rehydrate: bool,
    /// What the CPU read of title memory for it before the planner (a top
    /// level's instance descs).
    pub(crate) regions: Vec<Region>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Given {
    Bottom(Vec<TitleGeometry>),
    /// The instance descs' bytes, 64 a desc.
    Top(Vec<u8>),
}

/// What a structure being planned holds until it is committed: a range of
/// the pool taken for it (none when built or updated in place) and its
/// scratch. Aborting gives the range straight back: nothing was recorded
/// that uses it.
struct Reserved {
    span: Option<Span>,
    scratch: u64,
    /// Where in the list's scratch it begins, and whether it begins again
    /// from the start ([`SCRATCH_RING`]: after a UAV barrier).
    base: u64,
    wrap: bool,
}

/// An address's previous top level ([`Planner::promote`]): the last top
/// level built there whose build and its bottom levels' builds were
/// submitted, while one built since is not (yet); and what it keeps, as it
/// was: itself and those bottom levels.
struct Good {
    id: u64,
    ids: Vec<u64>,
    /// The frame it became the address's previous top level.
    since: u64,
}

/// Host structures and the title addresses that name them. No device:
/// what it needs of one goes through a [`Backend`].
pub(crate) struct Planner {
    cap: u64,
    pool: Pool,
    /// Ranges let go of, with the frame and the structure's id, until
    /// [`KEEP_FRAMES`] later and no list that traces it holds it.
    held: Vec<(u64, Span, u64)>,
    /// Structures lists that trace top levels hold ([`Hold`]), by id: how
    /// many holds. Never built or updated in place, their memory not given
    /// out again.
    pins: HashMap<u64, u32>,
    /// Structures previous top levels keep ([`Good`]), by id: how many.
    /// Never built or updated in place; named by nothing, they stay as
    /// they were ([`Structure::orphan`]).
    keeps: HashMap<u64, u32>,
    /// Each title address's previous top level.
    goods: HashMap<u64, Good>,
    /// The top level built last at each address a dispatch asked for, kept
    /// as it was too, while its builds are not submitted (it becomes the
    /// previous one then): a bottom level updated after it in the same
    /// frame goes into new memory instead of leaving it invalid (the
    /// title may build a top level before the updates of what it names).
    fresh: HashMap<u64, Good>,
    /// Title addresses whose top level may become their previous one once
    /// its builds are submitted ([`Planner::promote`]).
    pending: HashSet<u64>,
    /// Title addresses a dispatch asked a top level for ([`Planner::bind`]),
    /// and the last frame it did: only they get a previous top level (what
    /// no spliced dispatch traces needs none).
    asked: HashMap<u64, u64>,
    /// The spliced views (bits by `Fill::view`) that asked for each
    /// address ([`Counters::views`]).
    views: HashMap<u64, u8>,
    /// Title addresses of bottom levels let go of, by why
    /// ([`Counters::unknown_by`]), to name why an instance finds none.
    gone: HashMap<u64, u8>,
    /// Title addresses a top level was built at (to tell a top level let go
    /// of from one never built, [`Miss`]).
    tops_seen: HashSet<u64>,
    /// The [`instance_layout`] of the title's last top-level build at each
    /// address, refused or not (`None`: its instances could not be read):
    /// what the title's passes after the tracer index by InstanceIndex in
    /// that frame, which a previous top level given there must match.
    layouts: HashMap<u64, Option<u64>>,
    /// Each title address's stand-ins for binds resolved at submission
    /// ([`Taken::Deferred`]), one for programs that read which instance
    /// they hit and one for those that do not ([`Fill::ordered`]: their
    /// fills are resolved apart, and a stand-in named twice on a list is
    /// filled once): its id (held as a structure's is, [`Hold`]) and its
    /// range of top levels' memory. One a list may still read is let go as
    /// a structure is (`held`).
    stand_ins: HashMap<(u64, bool), (u64, Span)>,
    structures: HashMap<u64, Structure>,
    names: HashMap<u64, u64>,
    next: u64,
    /// The frame of the call being planned.
    now: u64,
    /// The lists' build scratch buffers' bytes, counted against the cap.
    pub(crate) scratch: u64,
    /// Bytes uploaded, by frame, while they count against the cap.
    staged: Vec<(u64, u64)>,
    /// What the submissions' checks of this planner's builds report.
    pub(crate) sink: Arc<Sink>,
    pub(crate) window: Counters,
}

impl Planner {
    pub(crate) fn new(cap: u64) -> Planner {
        Planner {
            cap,
            pool: Pool::default(),
            held: Vec::new(),
            pins: HashMap::new(),
            keeps: HashMap::new(),
            goods: HashMap::new(),
            fresh: HashMap::new(),
            pending: HashSet::new(),
            asked: HashMap::new(),
            views: HashMap::new(),
            gone: HashMap::new(),
            tops_seen: HashSet::new(),
            layouts: HashMap::new(),
            stand_ins: HashMap::new(),
            structures: HashMap::new(),
            names: HashMap::new(),
            next: 1,
            now: 0,
            scratch: 0,
            staged: Vec::new(),
            sink: Arc::default(),
            window: Counters::default(),
        }
    }

    /// Uploads that may still be read: those of the last [`KEEP_FRAMES`].
    fn staged(&self) -> u64 {
        self.staged.iter().map(|&(_, n)| n).sum()
    }

    /// Room past what is made, under the cap.
    fn headroom(&self) -> u64 {
        self.cap.saturating_sub(self.pool.made + self.scratch + self.staged())
    }

    /// The room a top level's (`top`) or a bottom level's scratch and
    /// uploads may take: a bottom level's leaves [`TOP_ROOM`] to top
    /// levels.
    fn room_for(&self, top: bool) -> u64 {
        let h = self.headroom();
        if top { h } else { h.saturating_sub(TOP_ROOM.min(self.cap / 16)) }
    }

    /// The frame is `frame`: ranges let go of [`KEEP_FRAMES`] frames ago or
    /// more are free again, uploads as old stop counting, and what the
    /// submissions reported is taken ([`Planner::drain`]).
    pub(crate) fn frame(&mut self, frame: u64) {
        self.now = self.now.max(frame);
        let now = self.now;
        self.drain();
        let pins = &self.pins;
        let (done, kept) = std::mem::take(&mut self.held)
            .into_iter()
            .partition(|&(f, _, id)| f + KEEP_FRAMES <= now && !pins.contains_key(&id));
        self.held = kept;
        for (_, s, _) in done {
            self.pool.give(s);
        }
        self.staged.retain(|&(f, _)| f + KEEP_FRAMES > now);
        self.promote();
        self.age();
    }

    /// Frames since the previous top level `g` was built, if it is there.
    fn age_of(&self, g: &Good) -> Option<u64> {
        self.structures.get(&g.id).map(|s| self.now.saturating_sub(s.built))
    }

    /// Whether the previous top level `g` is young enough to be kept: to
    /// be given in a picture whose light is the tracer's
    /// ([`PREVIOUS_FRAMES`] and [`STRETCH_FRAMES`]).
    fn keepable(&self, g: &Good) -> bool {
        self.age_of(g).is_some_and(|a| a <= PREVIOUS_FRAMES + STRETCH_FRAMES)
    }

    /// Previous top levels older than [`PREVIOUS_FRAMES`] and
    /// [`STRETCH_FRAMES`] are given up (what they keep and nothing names
    /// goes [`KEEP_FRAMES`] on), and so are the stand-ins of addresses no
    /// dispatch asked for lately ([`Planner::drop_stale_stand_ins`]).
    fn age(&mut self) {
        let old: Vec<u64> = self.goods.iter().filter(|(_, g)| !self.keepable(g)).map(|(&a, _)| a).collect();
        for address in old {
            self.drop_good(address);
            self.window.aged += 1;
        }
        self.drop_stale_stand_ins();
    }

    /// Whether a list that traces it holds the structure `id`.
    fn pinned(&self, id: u64) -> bool {
        self.pins.contains_key(&id)
    }

    /// Whether a previous top level keeps the structure `id`.
    fn kept(&self, id: u64) -> bool {
        self.keeps.contains_key(&id)
    }

    fn keep(&mut self, ids: &[u64]) {
        for &i in ids {
            *self.keeps.entry(i).or_insert(0) += 1;
        }
    }

    /// `ids` kept once less; one no longer kept and named by nothing goes.
    fn unkeep(&mut self, ids: &[u64]) {
        for &i in ids {
            if let std::collections::hash_map::Entry::Occupied(mut n) = self.keeps.entry(i) {
                *n.get_mut() -= 1;
                if *n.get() == 0 {
                    n.remove();
                    if self.structures.get(&i).is_some_and(|s| s.orphan) {
                        self.retire(i);
                    }
                }
            }
        }
    }

    /// Whether every structure of `ids` is valid and its last build was
    /// submitted (a [`Good`]'s, or one to become one).
    fn all_submitted(&self, ids: &[u64]) -> bool {
        ids.iter().all(|i| self.structures.get(i).is_some_and(|s| s.valid && s.mark.state() == SUBMITTED))
    }

    /// The top levels named at the addresses [`Planner::pending`] holds
    /// whose builds and their bottom levels' builds were all submitted
    /// become the addresses' previous top levels, kept as they are; the
    /// one before each is given up. The marks are read before the
    /// submissions' reports are taken (a submission notes its late
    /// refusals before its mark says submitted, [`Recording::submitted`]),
    /// so none that was found doubtful at its submission is taken.
    fn promote(&mut self) {
        if self.pending.is_empty() {
            return;
        }
        let (names, structures, asked, now) = (&self.names, &self.structures, &self.asked, self.now);
        let mut ready = Vec::new();
        self.pending.retain(|address| {
            if asked.get(address).is_none_or(|&f| f + STALE_FRAMES <= now) {
                return false;
            }
            let Some(s) = names.get(address).and_then(|id| structures.get(id).map(|s| (*id, s))) else {
                return false;
            };
            let (id, s) = s;
            // Invalid or discarded: built again first, then pending again.
            if !s.top || !s.valid || s.mark.state() == DISCARDED {
                return false;
            }
            let marks = std::iter::once(&s.mark).chain(s.refs.iter().filter_map(|r| structures.get(r).map(|b| &b.mark)));
            if marks.map(|m| m.state()).all(|m| m == SUBMITTED) {
                ready.push((*address, id));
                return false;
            }
            true
        });
        self.drain();
        for (address, id) in ready {
            if self.names.get(&address) != Some(&id) || self.goods.get(&address).is_some_and(|g| g.id == id) {
                continue;
            }
            let mut ids = vec![id];
            ids.extend(self.structures[&id].refs.iter().copied());
            if !self.all_submitted(&ids) {
                continue;
            }
            // Kept already as the address's newest (the same structures),
            // or kept now.
            match self.fresh.remove(&address) {
                Some(f) if f.id == id && f.ids == ids => {}
                other => {
                    if let Some(f) = other {
                        self.fresh.insert(address, f);
                    }
                    self.keep(&ids);
                }
            }
            let since = self.now;
            if let Some(old) = self.goods.insert(address, Good { id, ids, since }) {
                self.unkeep(&old.ids);
            }
            self.window.promoted += 1;
        }
    }

    /// The address `address` has no previous top level any more.
    fn drop_good(&mut self, address: u64) {
        if let Some(g) = self.goods.remove(&address) {
            self.unkeep(&g.ids);
            self.window.shed += 1;
        }
    }

    /// What the previous top level at `address` keeps, if it is still
    /// whole (valid, built in submitted lists) and young enough
    /// ([`PREVIOUS_FRAMES`]; with `stretch`, [`STRETCH_FRAMES`] more:
    /// [`Taken::Stretched`]); given up if not whole or too old to keep, and
    /// kept (none given) when older than that but not too old to keep.
    fn good_ids(&mut self, address: u64, stretch: bool) -> Option<(Vec<u64>, Taken)> {
        let g = self.goods.get(&address)?;
        let (ids, age) = (g.ids.clone(), self.age_of(g));
        let whole = self.all_submitted(&ids);
        match age {
            Some(a) if whole && a <= PREVIOUS_FRAMES => return Some((ids, Taken::Previous)),
            Some(a) if whole && a <= PREVIOUS_FRAMES + STRETCH_FRAMES => {
                return stretch.then_some((ids, Taken::Stretched));
            }
            _ => {}
        }
        self.drop_good(address);
        if age.is_none_or(|a| a > PREVIOUS_FRAMES + STRETCH_FRAMES) {
            self.window.aged += 1;
        }
        None
    }

    /// Bytes of structures named by nothing that previous top levels keep:
    /// what keeping them costs past the structures named now.
    fn orphan_bytes(&self) -> (u64, u64) {
        let orphans = self.structures.values().filter(|s| s.orphan);
        orphans.fold((0, 0), |(n, b), s| (n + 1, b + s.span.len))
    }

    /// What previous and newest top levels may keep named by nothing
    /// before a refusal at the cap gives one up ([`Planner::room`]): an
    /// eighth of the cap. Giving one up frees nothing for the build
    /// refused (memory comes back [`KEEP_FRAMES`] later), and in hp2's
    /// diner it gave up the top levels the views were fed from at every
    /// refusal (78-1903 a window): the fed binds fell from 90-100% to
    /// 16-75%, the field view's top level was left invalid 9-18 times a
    /// window (its bottom levels kept only for it retired), while what
    /// they kept was at most 31.6 MiB of 512.
    fn orphan_budget(&self) -> u64 {
        self.cap / 8
    }

    /// At the cap: the oldest previous top level that keeps structures
    /// named by nothing is given up (they go [`KEEP_FRAMES`] on), but not
    /// one of an address a dispatch asked for within [`PREVIOUS_FRAMES`]
    /// (the views' own); with none, the oldest newest one that keeps such
    /// structures.
    fn shed(&mut self) {
        let (structures, asked, now) = (&self.structures, &self.asked, self.now);
        let costly = |g: &Good| g.ids.iter().any(|i| structures.get(i).is_some_and(|s| s.orphan));
        let spared = |a: &u64| asked.get(a).is_some_and(|&f| f + PREVIOUS_FRAMES >= now);
        let oldest = |m: &HashMap<u64, Good>, spare: bool| {
            m.iter()
                .filter(|(a, g)| costly(g) && !(spare && spared(a)))
                .min_by_key(|(_, g)| g.since)
                .map(|(&a, _)| a)
        };
        if let Some(address) = oldest(&self.goods, true) {
            self.drop_good(address);
        } else if let Some(address) = oldest(&self.fresh, false) {
            self.drop_fresh(address);
            self.window.shed += 1;
        }
    }

    /// The address's newest top level is no longer kept for it.
    fn drop_fresh(&mut self, address: u64) {
        if let Some(f) = self.fresh.remove(&address) {
            self.unkeep(&f.ids);
        }
    }

    /// Takes the submissions' reports: a late refusal of a structure's
    /// last build or update makes it doubtful (a later one was checked on
    /// its own); the checks are counted.
    fn drain(&mut self) {
        let notes = std::mem::take(&mut *self.sink.notes.lock().unwrap_or_else(|e| e.into_inner()));
        for n in notes {
            self.window.late[n.why as usize] += 1;
            let Some(s) = self.structures.get_mut(&n.id).filter(|s| s.builds == n.build && s.valid) else {
                continue;
            };
            s.valid = false;
            self.changed(n.id);
        }
        self.window.checks += self.sink.checks.swap(0, Ordering::Relaxed);
        self.window.checked += self.sink.bytes.swap(0, Ordering::Relaxed);
        self.window.check_us += self.sink.us.swap(0, Ordering::Relaxed);
        let unpins = std::mem::take(&mut *self.sink.unpins.lock().unwrap_or_else(|e| e.into_inner()));
        for id in unpins {
            if let std::collections::hash_map::Entry::Occupied(mut n) = self.pins.entry(id) {
                *n.get_mut() -= 1;
                if *n.get() == 0 {
                    n.remove();
                }
            }
        }
    }

    /// The structure `id` changed or goes: a bottom level's top levels
    /// are left invalid; a top level gives up the bottom levels it held.
    fn changed(&mut self, id: u64) {
        let Some(s) = self.structures.get_mut(&id) else {
            return;
        };
        if s.top {
            let refs = std::mem::take(&mut s.refs);
            for r in refs {
                if let Some(b) = self.structures.get_mut(&r) {
                    b.users.retain(|&u| u != id);
                }
            }
            return;
        }
        let users = std::mem::take(&mut s.users);
        for u in users {
            if let Some(t) = self.structures.get_mut(&u).filter(|t| t.valid) {
                t.valid = false;
                self.window.invalidated += 1;
            }
            self.changed(u);
        }
    }

    /// The host structure `address` names.
    #[cfg(test)]
    fn named(&self, address: u64) -> Option<&Structure> {
        self.structures.get(self.names.get(&address)?)
    }

    /// The host GPU address of the top level the title built at `address`
    /// for a dispatch recorded now on the recording `recording` of a host
    /// list ([`crate::host::HostList::recording`]), with what that list
    /// then holds ([`Hold`], to be kept until it is reset), and whether it
    /// is the address's previous top level: the one named there if it is
    /// valid and its last build, and the last builds of the bottom levels
    /// it names, run before the dispatch ([`Mark::before`]); else the
    /// previous one ([`Planner::promote`]: its builds and its bottom
    /// levels' submitted, built at most [`PREVIOUS_FRAMES`] frames ago), if
    /// the address has one. Without
    /// either, why the one named there is not given. The top level named
    /// at the address is stamped as used now whether it is given or not:
    /// a top level the title's views name is not stale. [`Taken`] says
    /// which one was given; with `stretch` (the picture's light is the
    /// tracer's) the previous one may be up to [`STRETCH_FRAMES`] older
    /// than [`PREVIOUS_FRAMES`] allows. With `defer` (a backend that may
    /// make top levels' memory), when the one named there is on a list not
    /// submitted yet, the address's stand-in instead ([`Taken::Deferred`],
    /// held by the list as a structure is): its list's prelude fills it at
    /// the submission ([`Planner::resolve`]); without room for one, as
    /// without `defer`. With `ordered` false (a program that reads only hit
    /// or miss, [`Fill::ordered`]) the previous one is given whatever order
    /// the title's newest build there gives its instances.
    /// Spliced view `view` asks for the top level at `address`
    /// ([`Counters::views`]).
    pub(crate) fn note_view(&mut self, address: u64, view: usize) {
        if view < SPLICED_VIEWS {
            if self.views.len() > 1 << 12 {
                let asked = &self.asked;
                self.views.retain(|a, _| asked.contains_key(a));
            }
            *self.views.entry(address).or_insert(0) |= 1 << view;
        }
    }

    pub(crate) fn bind_for(
        &mut self,
        address: u64,
        recording: u64,
        stretch: bool,
        ordered: bool,
        defer: Option<&mut dyn Backend>,
    ) -> Result<(u64, Hold, Taken), Miss> {
        if self.asked.insert(address, self.now).is_none() {
            if self.asked.len() > 1 << 12 {
                let now = self.now;
                self.asked.retain(|_, f| *f + STALE_FRAMES > now);
            }
            // Asked for the first time: its top level may be the previous
            // one already.
            self.pending.insert(address);
        }
        self.promote();
        self.drain();
        let current = self.current(address, recording);
        if let (Err(Miss::NotSubmitted), Some(backend)) = (&current, defer) {
            if let Some((id, span)) = self.stand_in(backend, address, ordered) {
                *self.pins.entry(id).or_insert(0) += 1;
                self.window.deferred += 1;
                return Ok((self.pool.gpu(span), Hold { ids: vec![id], sink: self.sink.clone() }, Taken::Deferred(span.len)));
            }
            self.window.stand_in_refused += 1;
        }
        let (ids, taken) = match current {
            Ok(ids) => (ids, Taken::Now),
            Err(miss) => match self.good_ids(address, stretch) {
                Some(given) if ordered && !self.ordered_alike(address, given.0[0]) => {
                    self.window.shifted += 1;
                    return Err(Miss::Shifted);
                }
                Some(given) => given,
                None => return Err(miss),
            },
        };
        if taken == Taken::Stretched {
            self.window.stretched += 1;
        }
        for &i in &ids {
            *self.pins.entry(i).or_insert(0) += 1;
        }
        let now = self.now;
        let s = self.structures.get_mut(&ids[0]).unwrap();
        s.used = now;
        Ok((s.gpu, Hold { ids, sink: self.sink.clone() }, taken))
    }

    /// Whether the top level `id` orders its instances as the title's
    /// newest top-level build at `address` does ([`instance_layout`]): the
    /// same structure, or none built there since. A build there whose
    /// instances could not be read matches nothing.
    /// shortcut: a bottom level built anew at the same title address (not
    /// updated) since is not seen here: the previous top level keeps the
    /// one it named, whose primitive numbers may index other triangles.
    /// And a newest build recorded after the dispatch (on another thread)
    /// is not known at the bind.
    fn ordered_alike(&self, address: u64, id: u64) -> bool {
        match self.layouts.get(&address) {
            None => true,
            Some(layout) => self.structures.get(&id).is_some_and(|s| Some(s.layout) == *layout),
        }
    }

    /// [`Planner::bind_for`] without stretching, and whether it gave the
    /// previous top level.
    #[cfg(test)]
    fn bind(&mut self, address: u64, recording: u64) -> Result<(u64, Hold, bool), Miss> {
        self.bind_for(address, recording, false, true, None).map(|(gpu, hold, taken)| (gpu, hold, taken != Taken::Now))
    }

    /// The bytes a stand-in for `address` needs: the largest of the top
    /// level named there and its previous one, and a quarter more (the
    /// title's next build may have more instances).
    fn stand_in_need(&self, address: u64) -> u64 {
        let named = self.names.get(&address).and_then(|id| self.structures.get(id)).filter(|s| s.top);
        let good = self.goods.get(&address).and_then(|g| self.structures.get(&g.id));
        let most = named.into_iter().chain(good).map(|s| s.span.len).max().unwrap_or(0);
        (most + most / 4).max(STAND_IN_LEAST).next_multiple_of(ALIGN)
    }

    /// The build named at `address` now, for a [`Fill`] of a dispatch
    /// recorded now ([`Pending`]).
    pub(crate) fn pending(&self, address: u64) -> Option<Pending> {
        let id = *self.names.get(&address)?;
        let s = self.structures.get(&id).filter(|s| s.top)?;
        Some(Pending { id, builds: s.builds, layout: s.layout })
    }

    /// The stand-in of `address` for programs that read which instance
    /// they hit or not (`ordered`, [`Planner::stand_ins`]), large enough
    /// for what may be cloned into it ([`Planner::stand_in_need`]): the one
    /// it has, or a new one in top levels' memory (the old one let go of,
    /// as a structure is: lists that hold it may still read it). `None`
    /// without room under the cap; nothing is shed or evicted for it.
    fn stand_in(&mut self, backend: &mut dyn Backend, address: u64, ordered: bool) -> Option<(u64, Span)> {
        let need = self.stand_in_need(address);
        if let Some(&(id, span)) = self.stand_ins.get(&(address, ordered))
            && span.len >= need
        {
            return Some((id, span));
        }
        let span = match self.pool.take(need, true) {
            Some(span) => span,
            None => {
                let size = need.max(TOP_CHUNK).next_multiple_of(64 << 10);
                if size > self.headroom() {
                    return None;
                }
                let gpu = backend.chunk(size)?;
                self.pool.add(gpu, size, true);
                self.pool.take(need, true)?
            }
        };
        let id = self.next;
        self.next += 1;
        if let Some((old, s)) = self.stand_ins.insert((address, ordered), (id, span)) {
            self.held.push((self.now, s, old));
        }
        self.window.stand_ins += 1;
        self.window.stand_in_bytes += span.len;
        Some((id, span))
    }

    /// The stand-ins of addresses no dispatch asked for in
    /// [`STALE_FRAMES`] are let go of (as a structure is).
    fn drop_stale_stand_ins(&mut self) {
        let (asked, now) = (&self.asked, self.now);
        let stale: Vec<(u64, bool)> = self
            .stand_ins
            .keys()
            .filter(|(a, _)| asked.get(a).is_none_or(|&f| f + STALE_FRAMES <= now))
            .copied()
            .collect();
        for a in stale {
            if let Some((id, s)) = self.stand_ins.remove(&a) {
                self.held.push((now, s, id));
            }
        }
    }

    /// The top level a [`Fill`] (a stand-in of `len` bytes for `address`)
    /// is given at the submission of its list, the recording `recording`
    /// (in its prelude: every list before it in submission order has run
    /// its submission steps, and so has this one), with what the list
    /// holds from then on until it is reset:
    /// - the build named there at the record ([`Fill::pending`]), if it is
    ///   valid and its last build and its bottom levels' were submitted, on
    ///   lists other than `recording` (built there, it was built after the
    ///   dispatch: at the record it was on another list) and it fits
    ///   ([`AtSubmission::Own`]);
    /// - else, the address naming another build since the record (the
    ///   title's next frame), that one as the build at the record would be
    ///   given, only while it orders its instances as the build at the
    ///   record ([`AtSubmission::Newer`]);
    /// - else the previous one as [`Planner::bind_for`] gives it (its
    ///   builds on lists other than `recording` too), only while it orders
    ///   its instances as the build at the record (as the title's newest
    ///   build there without one);
    /// - else none, and why.
    ///
    /// The instance order is not asked for a program that reads only hit
    /// or miss ([`Fill::ordered`]). [`Resolved::later`] says whether the
    /// build named there at the record was still on a list not submitted,
    /// or on `recording`: the title builds it after the tracer in
    /// submission order; [`Resolved::replaced`] whether the address names
    /// another build since the record.
    pub(crate) fn resolve(&mut self, fill: &Fill, recording: u64) -> (Resolved, Option<Hold>) {
        let (address, stretch, len) = (fill.address, fill.stretch, fill.len);
        self.promote();
        self.drain();
        // The marks of `ids` all submitted, none on this recording.
        let before = |structures: &HashMap<u64, Structure>, ids: &[u64]| {
            ids.iter().all(|i| {
                structures.get(i).is_some_and(|s| s.mark.state() == SUBMITTED && s.mark.recording != recording)
            })
        };
        let named = self.names.get(&address).copied().filter(|id| self.structures.get(id).is_some_and(|s| s.top));
        let replaced = fill
            .pending
            .is_some_and(|p| named != Some(p.id) || self.structures.get(&p.id).is_none_or(|s| s.builds != p.builds));
        let named_ids = named.map(|id| {
            let mut ids = vec![id];
            ids.extend(self.structures[&id].refs.iter().copied());
            ids
        });
        // The one named there now still on a list not submitted, or on
        // this one.
        let unsubmitted = named_ids.as_ref().is_some_and(|ids| {
            ids.iter().any(|i| {
                self.structures.get(i).is_some_and(|s| match s.mark.state() {
                    RECORDED => true,
                    SUBMITTED => s.mark.recording == recording,
                    _ => false,
                })
            })
        });
        let later = unsubmitted && !replaced;
        // Ordered as the build at the record (without one, as the title's
        // newest build there), or not asked.
        let alike = |p: &Planner, id: u64| {
            !fill.ordered
                || match fill.pending {
                    Some(pending) => p.structures.get(&id).is_some_and(|s| s.layout == pending.layout),
                    None => p.ordered_alike(address, id),
                }
        };
        let fits = |structures: &HashMap<u64, Structure>, id: u64| structures.get(&id).is_some_and(|s| s.span.len <= len);
        let own = named_ids.filter(|ids| {
            let s = &self.structures[&ids[0]];
            s.valid && s.mark.state() != DISCARDED && before(&self.structures, ids) && fits(&self.structures, ids[0])
        });
        let mut shifted = false;
        let own = match own {
            Some(ids) if !replaced => Some((ids, AtSubmission::Own)),
            Some(ids) if alike(self, ids[0]) => Some((ids, AtSubmission::Newer)),
            Some(_) => {
                shifted = true;
                None
            }
            None => None,
        };
        let (ids, given) = match own {
            Some(given) => given,
            None => match self.good_ids(address, stretch) {
                Some((ids, taken)) if before(&self.structures, &ids) && fits(&self.structures, ids[0]) => {
                    if !alike(self, ids[0]) {
                        self.window.shifted += 1;
                        return self.resolved_none(Miss::Shifted, later, replaced);
                    }
                    if taken == Taken::Stretched {
                        self.window.stretched += 1;
                    }
                    (ids, if taken == Taken::Stretched { AtSubmission::Stretched } else { AtSubmission::Previous })
                }
                _ => {
                    let why = match named {
                        _ if shifted => Miss::Shifted,
                        _ if unsubmitted => Miss::NotSubmitted,
                        Some(_) => Miss::Invalid,
                        None if self.tops_seen.contains(&address) => Miss::Retired,
                        None => Miss::NeverBuilt,
                    };
                    if shifted {
                        self.window.shifted += 1;
                    }
                    return self.resolved_none(why, later, replaced);
                }
            },
        };
        for &i in &ids {
            *self.pins.entry(i).or_insert(0) += 1;
        }
        let now = self.now;
        let s = self.structures.get_mut(&ids[0]).unwrap();
        s.used = now;
        let source = Some(s.gpu);
        match given {
            AtSubmission::Own => self.window.own += 1,
            AtSubmission::Newer => self.window.newer += 1,
            _ => self.window.previous += 1,
        }
        self.window.later += u64::from(later);
        self.window.replaced += u64::from(replaced);
        (Resolved { given, source, later, replaced }, Some(Hold { ids, sink: self.sink.clone() }))
    }

    /// [`Planner::resolve`] gives none, for `why`.
    fn resolved_none(&mut self, why: Miss, later: bool, replaced: bool) -> (Resolved, Option<Hold>) {
        self.window.none += 1;
        self.window.later += u64::from(later);
        self.window.replaced += u64::from(replaced);
        (Resolved { given: AtSubmission::None(why), source: None, later, replaced }, None)
    }

    /// What the top level named at `address` and the bottom levels it
    /// names are (ids), if it is valid and their last builds run before a
    /// dispatch recorded now on the recording `recording`; else why not.
    fn current(&mut self, address: u64, recording: u64) -> Result<Vec<u64>, Miss> {
        let Some(&id) = self.names.get(&address) else {
            return Err(if self.tops_seen.contains(&address) || self.goods.contains_key(&address) {
                Miss::Retired
            } else {
                Miss::NeverBuilt
            });
        };
        let now = self.now;
        let s = self.structures.get_mut(&id).unwrap();
        if s.top {
            s.used = now;
        }
        let s = &self.structures[&id];
        if !s.top || !s.valid || s.mark.state() == DISCARDED {
            return Err(Miss::Invalid);
        }
        let mut ids = Vec::with_capacity(1 + s.refs.len());
        ids.push(id);
        let mut late = !s.mark.before(recording);
        for r in &s.refs {
            let b = self.structures.get(r).filter(|b| b.valid && b.mark.state() != DISCARDED).ok_or(Miss::Invalid)?;
            late |= !b.mark.before(recording);
            ids.push(*r);
        }
        if late {
            return Err(Miss::NotSubmitted);
        }
        Ok(ids)
    }

    /// The top level named at `address` if it is valid and built in lists
    /// submitted: what a dispatch would be given now, asking nothing (so no
    /// previous top level is made for the address).
    #[cfg(test)]
    fn named_tlas(&mut self, address: u64) -> Option<u64> {
        self.drain();
        let ids = self.current(address, 0).ok()?;
        Some(self.structures[&ids[0]].gpu)
    }

    /// [`Planner::bind`] for a list that built nothing, holding nothing.
    #[cfg(test)]
    fn tlas(&mut self, address: u64) -> Option<u64> {
        self.bind(address, 0).ok().map(|(gpu, hold, _)| {
            drop(hold);
            self.drain();
            gpu
        })
    }

    fn name(&mut self, address: u64, id: u64) {
        self.unname(address);
        self.names.insert(address, id);
        self.gone.remove(&address);
        if let Some(s) = self.structures.get_mut(&id) {
            s.names.push(address);
            if s.top {
                self.pending.insert(address);
            }
        }
    }

    /// `address` names nothing now, for `why` (a [`REFUSALS`] index or
    /// [`EVICTED`]), kept to name why an instance finds nothing there.
    fn unname_for(&mut self, address: u64, why: usize) {
        self.unname(address);
        if self.gone.len() >= 1 << 17 {
            self.gone.clear();
        }
        self.gone.insert(address, why as u8);
    }

    /// `address` names nothing now; a structure nothing names is let go.
    fn unname(&mut self, address: u64) {
        let Some(id) = self.names.remove(&address) else {
            return;
        };
        let Some(s) = self.structures.get_mut(&id) else {
            return;
        };
        s.names.retain(|&a| a != address);
        if s.names.is_empty() {
            self.retire(id);
        }
    }

    /// Lets go of a structure: its memory is held until lists that may
    /// read it have run (stamped with the current frame, which every entry
    /// point sets first). The top levels that hold a bottom level let go
    /// of are left invalid: they point at memory given out again later.
    /// A structure a previous top level keeps is only named by nothing
    /// ([`Structure::orphan`]): it goes once nothing keeps it.
    fn retire(&mut self, id: u64) {
        if self.kept(id) {
            if let Some(s) = self.structures.get_mut(&id) {
                let names = std::mem::take(&mut s.names);
                if !s.orphan {
                    s.orphan = true;
                    self.window.orphaned += 1;
                }
                for a in names {
                    if self.names.get(&a) == Some(&id) {
                        self.names.remove(&a);
                    }
                }
            }
            return;
        }
        self.changed(id);
        if let Some(s) = self.structures.remove(&id) {
            for a in &s.names {
                self.names.remove(a);
            }
            self.held.push((self.now, s.span, id));
        }
    }

    /// `why` refuses the title's build at `dest` in frame `frame`: what the
    /// title now holds there is nothing of ours.
    pub(crate) fn refuse(&mut self, dest: u64, why: Refusal, frame: u64) {
        self.frame(frame);
        self.window.refuse(why);
        self.unname_for(dest, why as usize);
    }

    /// The title's top-level build at `dest` in frame `frame` whose
    /// instances could not be read: refused, and no previous top level is
    /// given there until the title builds one there again
    /// ([`Planner::ordered_alike`]).
    pub(crate) fn refuse_unread_top(&mut self, dest: u64, frame: u64) {
        self.note_layout(dest, None);
        self.refuse(dest, Refusal::Unreadable, frame);
    }

    /// The title's newest top-level build at `dest` has the instance
    /// layout `layout` ([`Planner::layouts`]).
    fn note_layout(&mut self, dest: u64, layout: Option<u64>) {
        if self.layouts.len() >= 1 << 16 && !self.layouts.contains_key(&dest) {
            self.layouts.clear();
        }
        self.layouts.insert(dest, layout);
    }

    /// Room for `len` bytes of structure memory: free pool memory, a new
    /// buffer under the cap, or the memory of stale structures (free only
    /// [`KEEP_FRAMES`] later: this build is refused all the same).
    /// (A top level, `top`, takes from top levels' own buffers first and
    /// may make one ([`TOP_CHUNK`]) in all the room under the cap; a
    /// bottom level's new buffer leaves an eighth of the cap and
    /// [`TOP_ROOM`].) At the cap the oldest previous top level that keeps
    /// structures named by nothing is given up first ([`Planner::shed`]),
    /// once what they keep is past [`Planner::orphan_budget`].
    fn room(&mut self, backend: &mut dyn Backend, len: u64, top: bool) -> Result<Span, Refusal> {
        if let Some(s) = self.pool.take(len, top) {
            return Ok(s);
        }
        let (size, fits) = if top {
            let size = len.max(TOP_CHUNK).next_multiple_of(64 << 10);
            (size, size <= self.headroom())
        } else {
            let size = len.max(CHUNK).next_multiple_of(64 << 10);
            (size, size + self.cap / 8 <= self.room_for(false))
        };
        if fits {
            let gpu = backend.chunk(size).ok_or(Refusal::Device)?;
            self.pool.add(gpu, size, top);
            return self.pool.take(len, top).ok_or(Refusal::Device);
        }
        if self.orphan_bytes().1 > self.orphan_budget() {
            self.shed();
        } else {
            self.window.unshed += 1;
        }
        self.evict();
        Err(Refusal::Cap)
    }

    /// Lets go of the structures nothing built, named, asked for or gave
    /// out for [`STALE_FRAMES`] frames: previous top levels, then top
    /// levels, then bottom levels no top level that stays holds (what a
    /// previous top level keeps stays).
    fn evict(&mut self) {
        let now = self.now;
        let old = |s: &Structure| s.used + STALE_FRAMES <= now;
        let stale_goods: Vec<u64> = self
            .goods
            .iter()
            .filter(|(_, g)| self.structures.get(&g.id).is_none_or(old))
            .map(|(&a, _)| a)
            .collect();
        for a in stale_goods {
            self.drop_good(a);
        }
        let (asked, now) = (&self.asked, self.now);
        let stale_fresh: Vec<u64> =
            self.fresh.keys().filter(|a| asked.get(a).is_none_or(|&f| f + STALE_FRAMES <= now)).copied().collect();
        for a in stale_fresh {
            self.drop_fresh(a);
        }
        let keeps = &self.keeps;
        let tops: HashSet<u64> = self
            .structures
            .iter()
            .filter(|(id, s)| s.top && old(s) && !keeps.contains_key(id))
            .map(|(&id, _)| id)
            .collect();
        let bottoms = self
            .structures
            .iter()
            .filter(|(id, s)| !s.top && old(s) && !keeps.contains_key(id) && s.users.iter().all(|u| tops.contains(u)))
            .map(|(&id, _)| id);
        let stale: Vec<u64> = tops.iter().copied().chain(bottoms).collect();
        for id in stale {
            let names = self.structures.get(&id).map(|s| s.names.clone()).unwrap_or_default();
            self.retire(id);
            for a in names {
                if self.gone.len() < 1 << 17 {
                    self.gone.insert(a, EVICTED as u8);
                }
            }
            self.window.evicted += 1;
        }
    }

    /// Uploads `bytes` for this call's builds, under the cap (a bottom
    /// level's leaving [`TOP_ROOM`] to top levels, `top`).
    fn stage(&mut self, backend: &mut dyn Backend, bytes: &[u8], top: bool) -> Result<u64, Refusal> {
        let len = (bytes.len() as u64).next_multiple_of(ALIGN);
        if len > self.room_for(top) {
            return Err(Refusal::Cap);
        }
        let at = backend.upload(bytes).ok_or(Refusal::Device)?;
        if !at.is_multiple_of(ALIGN) {
            return Err(Refusal::Device);
        }
        self.staged.push((self.now, len));
        self.window.staged += len;
        Ok(at)
    }

    /// Reads `out.len()` bytes of title memory at `address`, counted, and
    /// notes them in `regions` (read again at the submission).
    fn read(&mut self, backend: &mut dyn Backend, address: u64, out: &mut [u8], regions: &mut Vec<Region>) -> Result<(), Refusal> {
        if !backend.read(address, out) {
            return Err(Refusal::Unreadable);
        }
        self.window.read += out.len() as u64;
        regions.push(Region::of(address, out));
        Ok(())
    }

    /// The title geometry `g` as the host builds it, and what an update of
    /// it must match; the title memory the CPU read for it goes to
    /// `regions`.
    fn host_geometry(
        &mut self,
        backend: &mut dyn Backend,
        g: &TitleGeometry,
        regions: &mut Vec<Region>,
    ) -> Result<(HostGeometry, GeometryKey), Refusal> {
        if g.kind != 0 {
            return Err(if g.kind == 1 { Refusal::Boxes } else { Refusal::Inputs });
        }
        let (stride, winding) = stride_of(g.vertex_stride)?;
        if g.vertex_count == 0 || g.vertex_buffer == 0 {
            return Err(Refusal::Inputs);
        }
        let started = Instant::now();
        let last = u64::from(g.vertex_count - 1) * stride;
        let (vertex_buffer, vertex_stride) = match g.vertex_format {
            R32G32B32_FLOAT => {
                // Vulkan: the address and the stride a multiple of the
                // component's size.
                if stride < 12 || !stride.is_multiple_of(4) {
                    return Err(Refusal::Align);
                }
                let at = backend.memory(g.vertex_buffer, last + 12).ok_or(Refusal::Unmapped)?;
                if !at.is_multiple_of(4) {
                    return Err(Refusal::Align);
                }
                (at, stride)
            }
            QUANTIZED => {
                if stride < 8 {
                    return Err(Refusal::Align);
                }
                let len = BLOCK + last + 8;
                if g.vertex_buffer < BLOCK || len > MOST_READ {
                    return Err(Refusal::Inputs);
                }
                let mut bytes = vec![0u8; len as usize];
                self.read(backend, g.vertex_buffer - BLOCK, &mut bytes, regions)?;
                let floats = unpack_quantized(&bytes, g.vertex_count, stride);
                let at = self.stage(backend, &floats, false)?;
                self.window.quantized += 1;
                (at, 12)
            }
            _ => return Err(Refusal::Format),
        };
        let (index_format, index_count, index_buffer, indices) = match (g.index_format, g.index_buffer) {
            // The builder takes no index buffer with format 0 and no other
            // format without one (0x18001c875-0x18001c8a2).
            (0, 0) => (0, 0, 0, 0),
            (0, _) | (_, 0) => return Err(Refusal::Inputs),
            (format @ (R16_UINT | R32_UINT | MESHLETS), ib) => {
                if g.index_count == 0 || !g.index_count.is_multiple_of(3) {
                    return Err(Refusal::Inputs);
                }
                let wide = format == R32_UINT;
                let values = if format == MESHLETS {
                    // Its header's dwords are read through a buffer view at
                    // IB & ~3; the host asks for them aligned.
                    if !ib.is_multiple_of(4) {
                        return Err(Refusal::Align);
                    }
                    let mut read = 0;
                    let values = unpack_meshlets(
                        &mut |offset, out| {
                            let fine = backend.read(ib + offset, out);
                            if fine {
                                read += out.len() as u64;
                                regions.push(Region::of(ib + offset, out));
                            }
                            fine
                        },
                        g.index_count / 3,
                        winding,
                    );
                    self.window.read += read;
                    let values = values?;
                    self.window.meshlets += 1;
                    values
                } else {
                    let size = if wide { 4 } else { 2 };
                    let len = u64::from(g.index_count) * size;
                    if !ib.is_multiple_of(size) {
                        return Err(Refusal::Align);
                    }
                    if len > MOST_READ {
                        return Err(Refusal::Inputs);
                    }
                    let mut bytes = vec![0u8; len as usize];
                    self.read(backend, ib, &mut bytes, regions)?;
                    self.window.copied += 1;
                    if wide {
                        bytes.chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect()
                    } else {
                        bytes.chunks_exact(2).map(|b| u32::from(u16::from_le_bytes([b[0], b[1]]))).collect()
                    }
                };
                let (host_format, bytes) = host_indices(&values, g.vertex_count, wide)?;
                let at = self.stage(backend, &bytes, false)?;
                (host_format, g.index_count, at, hash(&bytes))
            }
            _ => return Err(Refusal::Format),
        };
        if g.vertex_format == QUANTIZED || index_count != 0 {
            self.window.unpack_us += started.elapsed().as_micros() as u64;
        }
        let transform = match g.transform {
            0 => 0,
            t => {
                let at = backend.memory(t, 48).ok_or(Refusal::Unmapped)?;
                // D3D12_RAYTRACING_TRANSFORM3X4_BYTE_ALIGNMENT.
                if !at.is_multiple_of(16) {
                    return Err(Refusal::Inputs);
                }
                at
            }
        };
        let host = HostGeometry {
            flags: g.flags,
            transform,
            index_format,
            vertex_format: R32G32B32_FLOAT,
            index_count,
            vertex_count: g.vertex_count,
            index_buffer,
            vertex_buffer,
            vertex_stride,
        };
        let key = GeometryKey {
            flags: g.flags,
            index_format,
            vertex_format: R32G32B32_FLOAT,
            index_count,
            vertex_count: g.vertex_count,
            transform: transform != 0,
            indices,
        };
        Ok((host, key))
    }

    /// Moves each instance's bottom-level address to the host structure
    /// it names; an unknown or doubtful one makes the instance inactive
    /// (address and mask 0). The counts (remapped, unknown, of them
    /// doubtful, inactive already), the unknown ones whose address names
    /// nothing by why ([`Counters::unknown_by`]) and the bottom levels
    /// named (ids).
    fn remap(&mut self, instances: &mut [u8], frame: u64) -> ([u64; 4], [u64; GONE_KINDS], Vec<u64>) {
        let mut counts = [0; 4];
        let mut by = [0; GONE_KINDS];
        let mut refs = HashSet::new();
        for desc in instances.chunks_exact_mut(INSTANCE) {
            let title = u64::from_le_bytes(desc[INSTANCE_ADDRESS..INSTANCE].try_into().unwrap());
            if title == 0 {
                counts[3] += 1;
                continue;
            }
            let id = self.names.get(&title).copied();
            let host = match id.and_then(|id| self.structures.get_mut(&id).map(|s| (id, s))) {
                Some((id, s)) if !s.top && s.valid => {
                    s.used = frame;
                    counts[0] += 1;
                    refs.insert(id);
                    s.gpu
                }
                other => {
                    desc[INSTANCE_MASK] = 0;
                    counts[1] += 1;
                    let named = other.is_some();
                    counts[2] += u64::from(other.is_some_and(|(_, s)| !s.top));
                    if !named {
                        by[self.gone.get(&title).map_or(NEVER_SEEN, |&w| usize::from(w))] += 1;
                    }
                    0
                }
            };
            desc[INSTANCE_ADDRESS..INSTANCE].copy_from_slice(&host.to_le_bytes());
        }
        (counts, by, refs.into_iter().collect())
    }

    /// The ops for one hooked call's structures, in their order, on the
    /// list `backend` stands for, whose recording `mark` stands for. A
    /// structure that cannot be planned whole is refused, and its dest then
    /// names nothing.
    pub(crate) fn plan_on(&mut self, backend: &mut dyn Backend, builds: Vec<Build>, frame: u64, mark: &Arc<Mark>) -> Batch {
        self.frame(frame);
        let mut batch = Batch::default();
        let mut written = Vec::new();
        for b in builds {
            let dest = b.dest;
            if let Err(why) = self.plan_one(backend, b, &mut batch, &mut written, mark) {
                self.window.refuse(why);
                // What the title now holds at the dest is nothing of ours
                // (an address's previous top level stays: it was built
                // whole, in lists submitted).
                self.unname_for(dest, why as usize);
            }
        }
        batch
    }

    /// [`Planner::plan_on`] on a list submitted at once.
    #[cfg(test)]
    pub(crate) fn plan(&mut self, backend: &mut dyn Backend, builds: Vec<Build>, frame: u64) -> Batch {
        let mark = Mark::new(0);
        mark.state.store(SUBMITTED, Ordering::Release);
        self.plan_on(backend, builds, frame, &mark)
    }

    fn plan_one(
        &mut self,
        backend: &mut dyn Backend,
        b: Build,
        batch: &mut Batch,
        written: &mut Vec<u64>,
        mark: &Arc<Mark>,
    ) -> Result<(), Refusal> {
        let frame = self.now;
        if b.dest == 0 || !b.dest.is_multiple_of(ALIGN) {
            return Err(Refusal::Inputs);
        }
        let flags = b.flags & KEPT_FLAGS;
        // What the title's passes after the tracer index by InstanceIndex
        // from this frame on, whatever becomes of the build here.
        let layout = match &b.given {
            Given::Top(instances) => {
                let layout = instance_layout(instances);
                self.note_layout(b.dest, Some(layout));
                layout
            }
            Given::Bottom(_) => 0,
        };
        if b.flags & (PREFER_FAST_TRACE | PREFER_FAST_BUILD) == PREFER_FAST_TRACE | PREFER_FAST_BUILD {
            return Err(Refusal::Flags);
        }
        let mut instances_counted = [0; 4];
        let mut unknown_by = [0; GONE_KINDS];
        let mut refs = Vec::new();
        let mut regions = b.regions;
        let (inputs, top, signature) = match b.given {
            Given::Bottom(geometries) => {
                if geometries.is_empty() {
                    return Err(Refusal::Inputs);
                }
                let mut host = Vec::with_capacity(geometries.len());
                let mut keys = Vec::with_capacity(geometries.len());
                for g in &geometries {
                    let (h, k) = self.host_geometry(backend, g, &mut regions)?;
                    host.push(h);
                    keys.push(k);
                }
                (HostInputs::Bottom(host), false, Signature { flags, geometries: keys })
            }
            Given::Top(mut instances) => {
                if !instances.len().is_multiple_of(INSTANCE) {
                    return Err(Refusal::Inputs);
                }
                (instances_counted, unknown_by, refs) = self.remap(&mut instances, frame);
                let count = (instances.len() / INSTANCE) as u32;
                let address = if instances.is_empty() { 0 } else { self.stage(backend, &instances, true)? };
                (HostInputs::Top { count, instances, address }, true, Signature { flags, geometries: Vec::new() })
            }
        };
        let refit = b.flags & PERFORM_UPDATE != 0 && !b.rehydrate;
        // An update of a structure built here to allow one, with the same
        // flags, from geometry of the same shape; anything else is built
        // anew.
        let from = if b.source == 0 { b.dest } else { b.source };
        let update = (refit && !top)
            .then(|| self.names.get(&from).copied())
            .flatten()
            .filter(|id| self.structures.get(id).is_some_and(|s| !s.top && s.updatable() && s.signature == signature));

        // Reserve: everything that can fail, before anything is named.
        let (reserved, source, prebuild, reuse) = match update {
            Some(id) => {
                let s = self.structures.get_mut(&id).unwrap();
                // Used now: making room cannot let the source go.
                s.used = frame;
                let (source, prebuild, len) = (s.gpu, s.prebuild, s.span.len);
                let need = prebuild.update_scratch.max(1).next_multiple_of(ALIGN);
                // In place only if no list that traces it holds it and no
                // previous top level keeps it (else into new memory, the
                // source kept for them).
                let here = self.names.get(&b.dest) == Some(&id) && !self.pinned(id) && !self.kept(id);
                (self.reserve(backend, (!here).then_some(len), need, batch, top)?, source, prebuild, here.then_some(id))
            }
            None => {
                let prebuild = backend.prebuild(flags, &inputs).filter(|p| p.result != 0).ok_or(Refusal::Prebuild)?;
                let len = prebuild.result.next_multiple_of(ALIGN);
                let need = prebuild.scratch.max(1).next_multiple_of(ALIGN);
                // In place: what the dest names, named by nothing else, of
                // the same level and large enough (the title wrote over it).
                // Not one a list that traces it holds or a previous top
                // level keeps.
                let reuse = self.names.get(&b.dest).copied().filter(|&id| {
                    !self.pinned(id)
                        && !self.kept(id)
                        && self.structures.get(&id).is_some_and(|s| s.names.len() == 1 && s.top == top && s.span.len >= len)
                });
                let span = if reuse.is_some() { None } else { Some(len) };
                (self.reserve(backend, span, need, batch, top)?, 0, prebuild, reuse)
            }
        };

        // Commit: name the structure, count it, add its op and its check.
        let id = match (reuse, reserved.span) {
            (Some(id), _) => {
                let s = self.structures.get_mut(&id).unwrap();
                if update.is_none() {
                    (s.signature, s.prebuild) = (signature, prebuild);
                }
                id
            }
            (None, Some(span)) => self.add(b.dest, span, top, signature, prebuild, frame, mark),
            (None, None) => unreachable!("a structure built elsewhere than in place reserves a range"),
        };
        // Built or updated again: the top levels that held it as it was are
        // left invalid, and a top level holds what its instances name now.
        self.changed(id);
        // A bottom level named by an instance and let go of since (in the
        // making of room, or as what the dest named): the top level is
        // invalid from the start.
        let whole = refs.iter().all(|r| self.structures.contains_key(r));
        if whole {
            for r in &refs {
                self.structures.get_mut(r).unwrap().users.push(id);
            }
        } else {
            refs.clear();
        }
        let marks: Vec<Arc<Mark>> = if top { refs.iter().map(|r| self.structures[r].mark.clone()).collect() } else { Vec::new() };
        let s = self.structures.get_mut(&id).unwrap();
        s.used = frame;
        s.built = frame;
        s.builds += 1;
        s.valid = whole;
        s.refs = refs;
        s.mark = mark.clone();
        s.layout = layout;
        let (dest, build) = (s.gpu, s.builds);
        if !regions.is_empty() {
            batch.checks.push(Check { id, build, regions });
        }
        batch.built.push((id, build));
        if top {
            batch.tops.push((id, build, marks));
            if self.tops_seen.len() >= 1 << 16 {
                self.tops_seen.clear();
            }
            self.tops_seen.insert(b.dest);
            self.pending.insert(b.dest);
            // Asked for by a dispatch: kept as built (with what it names)
            // until it becomes the previous one or another is built there.
            if self.asked.get(&b.dest).is_some_and(|&f| f + STALE_FRAMES > frame) {
                let mut ids = vec![id];
                ids.extend(self.structures[&id].refs.iter().copied());
                self.keep(&ids);
                if let Some(old) = self.fresh.insert(b.dest, Good { id, ids, since: frame }) {
                    self.unkeep(&old.ids);
                }
            }
        }
        if update.is_some() {
            self.window.refit += 1;
        } else {
            if refit {
                self.window.refit_rebuilt += 1;
            }
            if top {
                self.window.tlas += 1;
                let [remapped, unknown, doubtful, inactive] = instances_counted;
                let views = self.views.get(&b.dest).copied().unwrap_or(0);
                for (k, n) in self.window.views.iter_mut().enumerate() {
                    if views >> k & 1 != 0 {
                        let all = remapped + unknown + inactive;
                        let counts = [1, u64::from(all == 0), all, remapped, unknown, inactive];
                        for (n, c) in n.iter_mut().zip(counts) {
                            *n += c;
                        }
                    }
                }
                self.window.remapped += remapped;
                self.window.unknown += unknown;
                self.window.doubtful += doubtful;
                self.window.inactive += inactive;
                for (n, by) in self.window.unknown_by.iter_mut().zip(unknown_by) {
                    *n += by;
                }
            } else if b.rehydrate {
                self.window.rehydrated += 1;
            } else {
                self.window.built += 1;
            }
            self.window.bytes += prebuild.result.next_multiple_of(ALIGN);
        }
        let op_flags = if update.is_some() { flags | PERFORM_UPDATE } else { flags };
        let mut op = Op { flags: op_flags, inputs, dest, source, scratch: reserved.base, barrier: false };
        // A top level reads the bottom levels built before it; an update
        // reads its source; a structure built twice is written twice; an
        // op that takes the scratch from its start again waits for the
        // ops before it.
        let after_bottom = batch.ops.iter().any(|o| matches!(o.inputs, HostInputs::Bottom(_)));
        op.barrier = (top && after_bottom)
            || written.contains(&op.dest)
            || (op.source != 0 && written.contains(&op.source))
            || reserved.wrap;
        written.push(op.dest);
        batch.scratch = reserved.base + reserved.scratch;
        batch.scratch_end = batch.scratch_end.max(batch.scratch);
        batch.ops.push(op);
        Ok(())
    }

    /// Takes what a structure needs before it is named: `span` bytes of
    /// structure memory (none in place) and `need` bytes of the list's
    /// scratch after what the batch takes already, the scratch grown under
    /// the cap if it is short. On a refusal nothing is kept ([`abort`]).
    ///
    /// [`abort`]: Planner::abort
    /// Past [`SCRATCH_RING`] bytes of the batch's scratch, it takes it
    /// from the start again (after a barrier).
    fn reserve(
        &mut self,
        backend: &mut dyn Backend,
        span: Option<u64>,
        need: u64,
        batch: &Batch,
        top: bool,
    ) -> Result<Reserved, Refusal> {
        let span = span.map(|len| self.room(backend, len, top)).transpose()?;
        let wrap = batch.scratch > 0 && batch.scratch + need > SCRATCH_RING;
        let base = if wrap { 0 } else { batch.scratch };
        let reserved = Reserved { span, scratch: need, base, wrap };
        let total = (base + need).max(batch.scratch_end);
        let have = backend.scratch_size();
        if total > have {
            let size = total.next_multiple_of(SCRATCH_STEP);
            if size - have > self.room_for(top) {
                self.abort(reserved);
                return Err(Refusal::Cap);
            }
            if !backend.grow_scratch(size) {
                self.abort(reserved);
                return Err(Refusal::Device);
            }
            self.scratch = self.scratch - have + size;
        }
        Ok(reserved)
    }

    /// A reservation not committed: its range is free at once (no list
    /// was given anything that uses it).
    fn abort(&mut self, reserved: Reserved) {
        if let Some(s) = reserved.span {
            self.pool.give(s);
        }
    }

    /// A new structure named by `dest`, not built yet: its id.
    #[allow(clippy::too_many_arguments)]
    fn add(&mut self, dest: u64, span: Span, top: bool, signature: Signature, prebuild: Prebuild, frame: u64, mark: &Arc<Mark>) -> u64 {
        let id = self.next;
        self.next += 1;
        let gpu = self.pool.gpu(span);
        self.structures.insert(
            id,
            Structure {
                span,
                gpu,
                top,
                signature,
                prebuild,
                names: Vec::new(),
                used: frame,
                built: frame,
                builds: 0,
                valid: true,
                refs: Vec::new(),
                users: Vec::new(),
                mark: mark.clone(),
                orphan: false,
                layout: 0,
            },
        );
        self.name(dest, id);
        id
    }

    /// `CopyRaytracingAccelerationStructure` in frame `frame`: a
    /// compaction names the source's host structure at the dest too.
    pub(crate) fn copy(&mut self, dest: u64, source: u64, mode: u32, frame: u64) {
        const COMPACT: u32 = 1;
        self.frame(frame);
        if mode != COMPACT {
            self.window.refuse(Refusal::CopyMode);
            return;
        }
        if dest == source {
            return;
        }
        match self.names.get(&source).copied() {
            Some(id) => {
                self.name(dest, id);
                self.window.aliases += 1;
                if self.structures.get(&id).is_some_and(|s| s.top) {
                    self.tops_seen.insert(dest);
                }
            }
            None => {
                self.window.refuse(Refusal::CopyUnknown);
                self.unname_for(dest, Refusal::CopyUnknown as usize);
            }
        }
    }

    /// A list's build scratch of `size` bytes was let go.
    fn scratch_released(&mut self, size: u64) {
        self.scratch = self.scratch.saturating_sub(size);
    }

    /// The report line, and a fresh window.
    pub(crate) fn line(&mut self) -> String {
        self.drain();
        let c = std::mem::take(&mut self.window);
        let mib = |b: u64| b as f64 / (1 << 20) as f64;
        let by_reason = |counts: &[u64; REFUSALS.len()]| {
            let mut text = String::new();
            for (i, (_, name)) in REFUSALS.iter().enumerate() {
                if counts[i] != 0 {
                    text.push_str(&format!(" {name} {}", counts[i]));
                }
            }
            if text.is_empty() {
                text.push_str(" none");
            }
            text
        };
        let (refused, late) = (by_reason(&c.refused), by_reason(&c.late));
        let mut unknown_by = String::new();
        for (i, &n) in c.unknown_by.iter().enumerate() {
            if n != 0 {
                let name = match i {
                    EVICTED => "evicted",
                    NEVER_SEEN => "never-built",
                    _ => REFUSALS[i].1,
                };
                unknown_by.push_str(&format!(" {name} {n}"));
            }
        }
        if unknown_by.is_empty() {
            unknown_by.push_str(" none");
        }
        let (orphans, orphan_bytes) = self.orphan_bytes();
        let used = self.pool.made - self.pool.free() - self.held.iter().map(|(_, s, _)| s.len).sum::<u64>();
        let held_pinned = self.held.iter().filter(|h| self.pins.contains_key(&h.2)).map(|(_, s, _)| s.len).sum::<u64>();
        format!(
            "host rt: blas built {} rehydrated {} refit {} (rebuilt {}), tlas {}, {:.1} MiB built; unpacked vertex16 {} index53 {}, indices copied {}, read {:.1} MiB, staged {:.1} MiB, {:.1} ms; checked at submit {} ({:.1} MiB, {:.1} ms), late{late}; instances remapped {} unknown {} (doubtful {}; naming nothing:{unknown_by}) inactive {}; tlas invalidated {}; aliases {}; live {} structures {:.1} MiB in a {:.1} MiB pool, scratch {:.1} MiB, uploads {:.1} MiB, cap {:.0} MiB, evicted {}; held by tracing lists {} structures, {:.1} MiB let go of; previous top levels {} (and newest kept {}; became previous {}, given up {} (too old {})), kept for them only {} structures {:.1} MiB (named by nothing since: {}); refused{refused}; at the cap kept under the orphan budget {} ({:.0} MiB), previous top levels given stretched {}, not given as the title's newest build orders its instances otherwise {}; binds left to their list's submission {} (stand-ins made {}, {:.1} MiB, no room {}), given there the top level named there at the record {}, a newer one named there since {}, the previous one {}, none {}, with the one named there at the record built later in submission order {}, with another named there since the record {}; top levels built at the spliced views' addresses (t356 near, t355 field, t357 far, shadow t356, shadow t355, gather t356, gather t355, gather t357: builds/empty/instances/given a host bottom level/masked as it had none/null) {}",
            c.built,
            c.rehydrated,
            c.refit,
            c.refit_rebuilt,
            c.tlas,
            mib(c.bytes),
            c.quantized,
            c.meshlets,
            c.copied,
            mib(c.read),
            mib(c.staged),
            c.unpack_us as f64 / 1000.0,
            c.checks,
            mib(c.checked),
            c.check_us as f64 / 1000.0,
            c.remapped,
            c.unknown,
            c.doubtful,
            c.inactive,
            c.invalidated,
            c.aliases,
            self.structures.len(),
            mib(used),
            mib(self.pool.made),
            mib(self.scratch),
            mib(self.staged()),
            mib(self.cap),
            c.evicted,
            self.pins.len(),
            mib(held_pinned),
            self.goods.len(),
            self.fresh.len(),
            c.promoted,
            c.shed,
            c.aged,
            orphans,
            mib(orphan_bytes),
            c.orphaned,
            c.unshed,
            mib(self.orphan_budget()),
            c.stretched,
            c.shifted,
            c.deferred,
            c.stand_ins,
            mib(c.stand_in_bytes),
            c.stand_in_refused,
            c.own,
            c.newer,
            c.previous,
            c.none,
            c.later,
            c.replaced,
            c.views.map(|v| v.map(|n| n.to_string()).join("/")).join(" "),
        )
    }
}

/// The instance descs of a top level, read on the CPU at the call through
/// `read` (title memory, without faulting): an array of `count` (`layout`
/// 0) or `count` addresses of them (1). `None` if any cannot be read.
fn read_instances(count: u32, layout: u32, descs: u64, read: &mut dyn FnMut(u64, &mut [u8]) -> bool) -> Option<Vec<u8>> {
    if count == 0 {
        return Some(Vec::new());
    }
    if descs == 0 || count > MOST_INSTANCES {
        return None;
    }
    let mut out = vec![0u8; count as usize * INSTANCE];
    match layout {
        0 => read(descs, &mut out).then_some(())?,
        1 => {
            let mut pointers = vec![0u8; count as usize * 8];
            read(descs, &mut pointers).then_some(())?;
            for (desc, at) in out.chunks_exact_mut(INSTANCE).zip(pointers.chunks_exact(8)) {
                let at = u64::from_le_bytes(at.try_into().unwrap());
                if at == 0 || !read(at, desc) {
                    return None;
                }
            }
        }
        _ => return None,
    }
    Some(out)
}

/// Reads title memory without faulting (`crate::host::read_into`).
fn read_title(address: u64, out: &mut [u8]) -> bool {
    out.is_empty() || (address != 0 && crate::host::read_into(address as *const u8, out))
}

/// The title's build as a planner's: a top level's instances read through
/// `read` (noted, to be read again at the submission), or the title's
/// dest if they cannot be.
fn given(b: TitleBuild, read: &mut dyn FnMut(u64, &mut [u8]) -> bool) -> Result<Build, u64> {
    let mut regions = Vec::new();
    let given = match b.inputs {
        TitleInputs::Bottom(g) => Given::Bottom(g),
        TitleInputs::Top { count, layout, descs } => {
            let mut noted = |address: u64, out: &mut [u8]| {
                let fine = read(address, out);
                if fine && !out.is_empty() {
                    regions.push(Region::of(address, out));
                }
                fine
            };
            match read_instances(count, layout, descs, &mut noted) {
                Some(bytes) => Given::Top(bytes),
                None => return Err(b.dest),
            }
        }
    };
    Ok(Build { dest: b.dest, source: b.source, flags: b.flags, given, rehydrate: b.rehydrate, regions })
}

struct State {
    planner: Planner,
    /// `None` until a device is asked for; `Some(None)` without DXR.
    device: Option<Option<device::Device>>,
    reported: Instant,
}

fn state() -> std::sync::MutexGuard<'static, Option<State>> {
    static STATE: Mutex<Option<State>> = Mutex::new(None);
    let mut s = STATE.lock().unwrap_or_else(|e| e.into_inner());
    s.get_or_insert_with(|| {
        let cap = cap_from(std::env::var("VICTORY_HOST_RT_MB").ok().as_deref());
        tracing::info!(cap_mib = cap >> 20, "host rt: host structures are built (VICTORY_HOST_RT)");
        State { planner: Planner::new(cap), device: None, reported: Instant::now() }
    });
    s
}

impl State {
    fn report(&mut self) {
        if self.reported.elapsed() >= REPORT {
            self.reported = Instant::now();
            tracing::info!("{}", self.planner.line());
        }
    }
}

/// The title's `BuildRaytracingAccelerationStructureBatched2X` or
/// `Rehydrate...Batched2X` on its list `list`: the host builds, recorded
/// on the host list at this place. Nothing without `VICTORY_HOST_RT`.
/// Title memory (instance descs, packed geometry) is read without
/// faulting; what cannot be read is refused.
pub fn build(list: *mut c_void, builds: Vec<TitleBuild>) {
    if !on() || builds.is_empty() {
        return;
    }
    let mut guard = state();
    let state = guard.as_mut().unwrap();
    let frame = crate::frame::current();
    state.planner.frame(frame);
    let mut planned = Vec::with_capacity(builds.len());
    for b in builds {
        // The bottom levels' geometry, for the light tally's replay of the
        // cache lookup at the probes' hits.
        #[cfg(feature = "diagnostics")]
        if let TitleInputs::Bottom(g) = &b.inputs {
            crate::host_rt_lookup::built(b.dest, g);
        }
        match given(b, &mut read_title) {
            Ok(b) => planned.push(b),
            Err(dest) => state.planner.refuse_unread_top(dest, frame),
        }
    }
    device::record(state, list, planned, frame);
    state.report();
}

/// The title's `CopyRaytracingAccelerationStructure`. Nothing without
/// `VICTORY_HOST_RT`.
pub fn copy(dest: u64, source: u64, mode: u32) {
    if !on() {
        return;
    }
    #[cfg(feature = "diagnostics")]
    crate::host_rt_lookup::copied(dest, source);
    let mut guard = state();
    let state = guard.as_mut().unwrap();
    state.planner.copy(dest, source, mode, crate::frame::current());
    state.report();
}

/// The host GPU address of the top level the title built at `address`,
/// for a dispatch recorded now on `list` (the probe tracer's splice,
/// `crate::host_rt_probes`): a structure in
/// `D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE`, to be bound as
/// a root SRV. Given only if it is valid (not doubtful, discarded or built
/// before its bottom levels; no bottom level it names changed or went
/// since its build) and its last build and its bottom levels' run before
/// the dispatch: recorded earlier on `list`, or on a list submitted
/// already ([`Planner::bind`]); else the address's previous top level
/// (its builds submitted, at most `PREVIOUS_FRAMES` frames older, or with
/// `stretch` `STRETCH_FRAMES` more: [`Taken`] says which) if it has one.
/// `list` then holds it and those bottom levels until it is reset: they
/// are not built or updated in place, and their memory is not given to
/// another structure, before every submission of `list` has run. What is
/// asked for is used: it is not let go for [`STALE_FRAMES`].
/// With [`at_submission`], when the top level named there is on a list not
/// submitted yet: the address's stand-in ([`Taken::Deferred`]), which
/// `list`'s prelude fills at its submission ([`fill_at_submission`]; `view`
/// is the dispatch's view, for the probes' line). With `ordered` false (a
/// program that reads only hit or miss, [`Fill::ordered`]) a previous top
/// level is given whatever order the title's newest build there gives its
/// instances.
pub(crate) fn host_tlas(
    address: u64,
    list: &crate::host::HostList,
    stretch: bool,
    ordered: bool,
    view: usize,
) -> Result<(u64, Taken), Miss> {
    if !on() {
        return Err(Miss::NeverBuilt);
    }
    let recording = list.recording();
    let (gpu, hold, taken, pending) = {
        let mut guard = state();
        let state = guard.as_mut().ok_or(Miss::NeverBuilt)?;
        state.planner.frame(crate::frame::current());
        state.planner.note_view(address, view);
        // Only once an empty top level can fill any stand-in.
        let mut dev = state.device.as_mut().and_then(Option::as_mut).filter(|_| at_submission());
        if dev.as_deref_mut().is_some_and(|d| !device::empty(d).is_some_and(|(_, p)| p.result <= STAND_IN_LEAST)) {
            dev = None;
        }
        let (gpu, hold, taken) = match dev {
            Some(dev) => {
                let mut chunks = device::Chunks(dev);
                state.planner.bind_for(address, recording, stretch, ordered, Some(&mut chunks))?
            }
            _ => state.planner.bind_for(address, recording, stretch, ordered, None)?,
        };
        // Under the same lock: the build the stand-in waits for.
        let pending = matches!(taken, Taken::Deferred(_)).then(|| state.planner.pending(address)).flatten();
        (gpu, hold, taken, pending)
    };
    // Dropped with the list's submission-time steps, at its reset.
    list.defer_host(move || {
        let _ = &hold;
    });
    if let Taken::Deferred(len) = taken {
        list.host_rt_fill(Fill { address, gpu, len, stretch, ordered, view, pending });
    }
    Ok((gpu, taken))
}

/// At the submission of `list` (the recording `recording`), in its prelude
/// `prelude` (open): each of its [`Fill`]s resolved ([`Planner::resolve`])
/// and its stand-in filled, after a UAV barrier (the builds of the lists
/// before it, and what read the stand-ins before, have run): a clone of
/// the top level given, or an empty top level built in it. What the list
/// then holds, to be kept until it is reset, and what each fill was given
/// (for the probes' line, counted by the caller once no lock of this
/// module is held).
pub(crate) fn fill_at_submission(
    prelude: &windows::Win32::Graphics::Direct3D12::ID3D12GraphicsCommandList,
    fills: &[Fill],
    recording: u64,
) -> (Vec<Hold>, Vec<(Fill, Resolved)>) {
    let mut guard = state();
    let Some(state) = guard.as_mut() else {
        return (Vec::new(), Vec::new());
    };
    state.planner.frame(crate::frame::current());
    let mut holds = Vec::new();
    let mut resolved = Vec::with_capacity(fills.len());
    let earlier = same_stand_in(fills);
    for (f, first) in fills.iter().zip(&earlier) {
        if first.is_some() {
            continue;
        }
        let (r, hold) = state.planner.resolve(f, recording);
        holds.extend(hold);
        resolved.push((*f, r));
    }
    device::fill(state, prelude, &resolved);
    state.report();
    // A stand-in named again on the list (two dispatches, or the probe
    // tracer and the shadow trace, at one address) is filled once, with
    // what its first fill was given: two fills of it in one prelude would
    // write it at once, with no barrier between them.
    let mut all: Vec<(Fill, Resolved)> = Vec::with_capacity(fills.len());
    let mut firsts = resolved.into_iter();
    for (f, first) in fills.iter().zip(&earlier) {
        match first {
            Some(i) => all.push((*f, all[*i].1)),
            None => all.extend(firsts.next()),
        }
    }
    (holds, all)
}

/// For each of `fills`, the index of an earlier one with the same
/// stand-in (`None` for the first of each).
fn same_stand_in(fills: &[Fill]) -> Vec<Option<usize>> {
    fills
        .iter()
        .enumerate()
        .map(|(n, f)| fills[..n].iter().position(|g| g.gpu == f.gpu))
        .collect()
}

/// What touches the device: reached only through [`build`] with the
/// switch set.
mod device {
    use super::{Backend, Batch, Build, HostInputs, Prebuild, Refusal, SCRATCH_IDLE_FRAMES, State};
    use crate::host::HostList;
    use crate::object::This;
    use std::collections::HashMap;
    use std::ffi::c_void;
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT, DXGI_SAMPLE_DESC};
    use windows::core::Interface;

    /// A title list's build scratch (its lists run in order, with a full
    /// barrier between submissions in vkd3d-proton, libs/vkd3d/command.c
    /// "Append a full GPU barrier between submissions"), its size and the
    /// last frame a build used it.
    struct ListScratch {
        buffer: ID3D12Resource,
        size: u64,
        used: u64,
    }

    pub(super) struct Device {
        device: ID3D12Device5,
        /// The pool's buffers, kept for the run.
        chunks: Vec<ID3D12Resource>,
        /// Build scratch per title list, let go once idle
        /// ([`SCRATCH_IDLE_FRAMES`]); a list that used one keeps it alive
        /// until it is reset.
        scratch: HashMap<usize, ListScratch>,
        /// The scratch of empty top levels built into stand-ins
        /// ([`fill`]), its address, the address of the instance descs they
        /// are built from (none read: a live range past the scratch) and the
        /// empty top level's prebuild, made once (`None` inside: it could
        /// not be).
        empty: Option<Option<(ID3D12Resource, u64, u64, super::Prebuild)>>,
    }

    // SAFETY: D3D12 devices and resources are free-threaded; used behind
    // the state's lock.
    unsafe impl Send for Device {}

    /// A [`Backend`] that only makes top levels' memory (a stand-in's,
    /// [`super::Planner::bind_for`]).
    pub(super) struct Chunks<'a>(pub(super) &'a mut Device);

    impl Backend for Chunks<'_> {
        fn prebuild(&mut self, _flags: u32, _inputs: &HostInputs) -> Option<Prebuild> {
            None
        }

        fn chunk(&mut self, size: u64) -> Option<u64> {
            let b = buffer(&self.0.device, size, D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE)?;
            crate::host::name(&b, || format!("host rt structures (stand-ins) {size:#x}"));
            // SAFETY: a live buffer.
            let gpu = unsafe { b.GetGPUVirtualAddress() };
            self.0.chunks.push(b);
            Some(gpu)
        }

        fn memory(&mut self, _address: u64, _len: u64) -> Option<u64> {
            None
        }

        fn read(&mut self, _address: u64, _out: &mut [u8]) -> bool {
            false
        }

        fn upload(&mut self, _bytes: &[u8]) -> Option<u64> {
            None
        }

        fn scratch_size(&self) -> u64 {
            0
        }

        fn grow_scratch(&mut self, _size: u64) -> bool {
            false
        }
    }

    /// An empty top level's inputs, its instance descs at `instances`.
    /// Built, that is a live buffer's address although none is read:
    /// Vulkan's rule that instance data be a valid device address
    /// (VUID-vkCmdBuildAccelerationStructuresKHR-pInfos-03804, which
    /// vkd3d-proton passes `InstanceDescs` to) does not exempt a count of 0.
    fn empty_inputs(instances: u64) -> D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
        D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
            Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL,
            Flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_NONE,
            NumDescs: 0,
            DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
            Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 { InstanceDescs: instances },
        }
    }

    /// The empty top level's scratch and prebuild, made once.
    pub(super) fn empty(dev: &mut Device) -> Option<(u64, Prebuild)> {
        let made = dev.empty.get_or_insert_with(|| {
            let mut info = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
            // SAFETY: inputs with no instances (a prebuild reads no address).
            unsafe { dev.device.GetRaytracingAccelerationStructurePrebuildInfo(&empty_inputs(0), &mut info) };
            let size = info.ScratchDataSizeInBytes.max(1).next_multiple_of(super::ALIGN);
            // Past the scratch, one instance desc's room (256-aligned, more
            // than the 16 bytes instance descs need), never written or read.
            let b = buffer(&dev.device, size + super::ALIGN, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)?;
            crate::host::name(&b, || "host rt scratch (empty top levels)".into());
            // SAFETY: a live buffer.
            let gpu = unsafe { b.GetGPUVirtualAddress() };
            let instances = gpu + size;
            let prebuild = Prebuild {
                result: info.ResultDataMaxSizeInBytes,
                scratch: info.ScratchDataSizeInBytes,
                update_scratch: 0,
            };
            Some((b, gpu, instances, prebuild))
        });
        made.as_ref().map(|(_, gpu, _, p)| (*gpu, *p))
    }

    /// The empty top level's instance descs ([`empty`]).
    fn empty_instances(dev: &Device) -> u64 {
        dev.empty.as_ref().and_then(Option::as_ref).map_or(0, |(_, _, instances, _)| *instances)
    }

    /// Fills the stand-ins of `resolved` on the prelude `list` (open): a
    /// clone of the top level each was given, an empty top level built in
    /// the others, between UAV barriers. A bind is left to the submission
    /// only once the empty top level's scratch is made and its result fits
    /// any stand-in ([`super::host_tlas`]), so every stand-in is filled.
    pub(super) fn fill(state: &mut State, list: &ID3D12GraphicsCommandList, resolved: &[(super::Fill, super::Resolved)]) {
        let Some(Some(dev)) = state.device.as_mut() else {
            return;
        };
        let Ok(list4) = list.cast::<ID3D12GraphicsCommandList4>() else {
            return;
        };
        let empty = empty(dev);
        let instances = empty_instances(dev);
        // What lists before it built, and what read the stand-ins before.
        uav_barrier(list);
        let mut built_empty = false;
        for (f, r) in resolved {
            match r.source {
                // SAFETY: an open list; both are top levels' memory in the
                // structure state, the source no larger than the stand-in.
                Some(source) => unsafe {
                    list4.CopyRaytracingAccelerationStructure(
                        f.gpu,
                        source,
                        D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE_CLONE,
                    )
                },
                None => {
                    let Some((scratch, _)) = empty.filter(|(_, p)| p.result <= f.len) else {
                        unreachable!("host rt: a bind left to the submission without an empty top level");
                    };
                    // One scratch for them all: one after the other.
                    if built_empty {
                        uav_barrier(list);
                    }
                    built_empty = true;
                    let desc = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
                        DestAccelerationStructureData: f.gpu,
                        Inputs: empty_inputs(instances),
                        SourceAccelerationStructureData: 0,
                        ScratchAccelerationStructureData: scratch,
                    };
                    // SAFETY: an open list; the stand-in is large enough and
                    // the scratch is the device's.
                    unsafe { list4.BuildRaytracingAccelerationStructure(&desc, None) };
                }
            }
        }
        // For the dispatches after.
        uav_barrier(list);
    }

    /// The device with DXR, once; `None` without.
    fn open() -> Option<Device> {
        let host = crate::host::host()?;
        let Ok(device) = host.device.cast::<ID3D12Device5>() else {
            tracing::warn!("host rt: no ID3D12Device5, host structures stay off");
            return None;
        };
        let mut o5 = D3D12_FEATURE_DATA_D3D12_OPTIONS5::default();
        // SAFETY: a plain feature query into a struct of its size.
        let asked = unsafe {
            device.CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS5, (&raw mut o5).cast(), size_of_val(&o5) as u32)
        };
        if asked.is_err() || o5.RaytracingTier.0 < D3D12_RAYTRACING_TIER_1_0.0 {
            tracing::warn!(tier = o5.RaytracingTier.0, "host rt: the host has no DXR, host structures stay off");
            return None;
        }
        tracing::info!(tier = o5.RaytracingTier.0, "host rt: DXR on the host");
        Some(Device { device, chunks: Vec::new(), scratch: HashMap::new(), empty: None })
    }

    /// A device-local buffer that shaders may write, made in `state`.
    fn buffer(device: &ID3D12Device5, size: u64, state: D3D12_RESOURCE_STATES) -> Option<ID3D12Resource> {
        let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size.max(1),
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let mut buffer: Option<ID3D12Resource> = None;
        // SAFETY: plain creation of a device-local buffer.
        let made = unsafe { device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, state, None, &mut buffer) };
        match made {
            Ok(()) => buffer,
            Err(e) => {
                tracing::warn!(error = %e, size, "host rt: no buffer");
                None
            }
        }
    }

    /// The driver's inputs for `inputs`; `geometries` holds what they
    /// point at.
    fn d3d_inputs(
        flags: u32,
        inputs: &HostInputs,
        geometries: &mut Vec<D3D12_RAYTRACING_GEOMETRY_DESC>,
    ) -> D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
        let flags = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS(flags as i32);
        match inputs {
            HostInputs::Bottom(g) => {
                geometries.clear();
                geometries.extend(g.iter().map(|g| D3D12_RAYTRACING_GEOMETRY_DESC {
                    Type: D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES,
                    Flags: D3D12_RAYTRACING_GEOMETRY_FLAGS(g.flags as i32),
                    Anonymous: D3D12_RAYTRACING_GEOMETRY_DESC_0 {
                        Triangles: D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC {
                            Transform3x4: g.transform,
                            IndexFormat: DXGI_FORMAT(g.index_format as i32),
                            VertexFormat: DXGI_FORMAT(g.vertex_format as i32),
                            IndexCount: g.index_count,
                            VertexCount: g.vertex_count,
                            IndexBuffer: g.index_buffer,
                            VertexBuffer: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE {
                                StartAddress: g.vertex_buffer,
                                StrideInBytes: g.vertex_stride,
                            },
                        },
                    },
                }));
                D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
                    Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL,
                    Flags: flags,
                    NumDescs: geometries.len() as u32,
                    DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
                    Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 {
                        pGeometryDescs: geometries.as_ptr(),
                    },
                }
            }
            HostInputs::Top { count, address, .. } => D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
                Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL,
                Flags: flags,
                NumDescs: *count,
                DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
                Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 { InstanceDescs: *address },
            },
        }
    }

    struct Driver<'a> {
        device: &'a ID3D12Device5,
        chunks: &'a mut Vec<ID3D12Resource>,
        scratch: &'a mut HashMap<usize, ListScratch>,
        key: usize,
        frame: u64,
        list: &'a HostList,
        geometries: Vec<D3D12_RAYTRACING_GEOMETRY_DESC>,
    }

    impl Backend for Driver<'_> {
        fn prebuild(&mut self, flags: u32, inputs: &HostInputs) -> Option<Prebuild> {
            let d = d3d_inputs(flags, inputs, &mut self.geometries);
            let mut info = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
            // SAFETY: inputs whose geometry descs live in `geometries`.
            unsafe { self.device.GetRaytracingAccelerationStructurePrebuildInfo(&d, &mut info) };
            Some(Prebuild {
                result: info.ResultDataMaxSizeInBytes,
                scratch: info.ScratchDataSizeInBytes,
                update_scratch: info.UpdateScratchDataSizeInBytes,
            })
        }

        fn chunk(&mut self, size: u64) -> Option<u64> {
            let b = buffer(self.device, size, D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE)?;
            crate::host::name(&b, || format!("host rt structures {size:#x}"));
            // SAFETY: a live buffer.
            let gpu = unsafe { b.GetGPUVirtualAddress() };
            self.chunks.push(b);
            Some(gpu)
        }

        fn memory(&mut self, address: u64, len: u64) -> Option<u64> {
            let shadow = crate::shadow::find_any(address, len)?;
            if shadow.left(address) < len {
                return None;
            }
            shadow.refresh(self.list, address, len);
            Some(shadow.gpu(address))
        }

        fn read(&mut self, address: u64, out: &mut [u8]) -> bool {
            super::read_title(address, out)
        }

        fn upload(&mut self, bytes: &[u8]) -> Option<u64> {
            let (gpu, data) = self.list.scratch(bytes.len() as u64)?;
            // SAFETY: upload memory of at least that length, the list's
            // until its reset.
            unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), data, bytes.len()) };
            Some(gpu)
        }

        fn scratch_size(&self) -> u64 {
            self.scratch.get(&self.key).map_or(0, |s| s.size)
        }

        fn grow_scratch(&mut self, size: u64) -> bool {
            let Some(b) = buffer(self.device, size, D3D12_RESOURCE_STATE_UNORDERED_ACCESS) else {
                return false;
            };
            crate::host::name(&b, || format!("host rt scratch {size:#x}"));
            if let Some(old) = self.scratch.insert(self.key, ListScratch { buffer: b, size, used: self.frame }) {
                // Until the list that used it last is reset.
                self.list.keep(&old.buffer);
            }
            true
        }
    }

    fn uav_barrier(list: &ID3D12GraphicsCommandList) {
        let barrier = D3D12_RESOURCE_BARRIER { Type: D3D12_RESOURCE_BARRIER_TYPE_UAV, ..Default::default() };
        // SAFETY: an open list; the barrier names no resource (all of them).
        unsafe { list.ResourceBarrier(&[barrier]) };
    }

    /// Plans `builds` and records them on the host list of the title's
    /// list `list`. Every op the planner returns is recorded: what could
    /// fail was taken in its planning.
    pub(super) fn record(state: &mut State, list: *mut c_void, builds: Vec<Build>, frame: u64) {
        let refuse_all = |state: &mut State, builds: Vec<Build>| {
            for b in builds {
                state.planner.refuse(b.dest, Refusal::Device, frame);
            }
        };
        let Some(host_list) = crate::list::host_list(list as This) else {
            return refuse_all(state, builds);
        };
        if state.device.get_or_insert_with(open).is_none() {
            return refuse_all(state, builds);
        }
        let Ok(list4) = host_list.list.cast::<ID3D12GraphicsCommandList4>() else {
            return refuse_all(state, builds);
        };
        let State { planner, device, .. } = state;
        let Some(Some(dev)) = device.as_mut() else {
            for b in builds {
                planner.refuse(b.dest, Refusal::Device, frame);
            }
            return;
        };
        let key = list as usize;
        // This recording of the host list: its builds run before a dispatch
        // recorded later on it, or on a list submitted after it.
        let mark = super::Mark::new(host_list.recording());
        // Lists that have not built for a while give their scratch back
        // (a list that used it keeps it alive until it is reset).
        dev.scratch.retain(|&k, s| {
            let idle = k != key && s.used + SCRATCH_IDLE_FRAMES <= frame;
            if idle {
                planner.scratch_released(s.size);
            }
            !idle
        });
        let mut batch: Batch = {
            let mut driver = Driver {
                device: &dev.device,
                chunks: &mut dev.chunks,
                scratch: &mut dev.scratch,
                key,
                frame,
                list: host_list,
                geometries: Vec::new(),
            };
            planner.plan_on(&mut driver, builds, frame, &mark)
        };
        if batch.ops.is_empty() {
            return;
        }
        // The structures' reads again when the list is submitted, at this
        // place among its steps (copies recorded before the builds have
        // landed in title memory then, those after not yet).
        if !batch.checks.is_empty() {
            let (checks, sink) = (std::mem::take(&mut batch.checks), planner.sink.clone());
            host_list.defer_host(move || {
                super::run_checks(&checks, &sink, &mut super::read_title, &mut crate::shadow::shaders_may_write);
            });
        }
        // Every op reserved its scratch: the list has a buffer this large.
        let Some(scratch) = dev.scratch.get_mut(&key).filter(|s| s.size >= batch.scratch_end) else {
            unreachable!("host rt: planned builds without their scratch");
        };
        scratch.used = frame;
        host_list.keep(&scratch.buffer);
        // SAFETY: a live buffer.
        let scratch = unsafe { scratch.buffer.GetGPUVirtualAddress() };
        let l = &host_list.list;
        #[cfg(feature = "diagnostics")]
        host_list.note_op(|| format!("host rt: {} builds", batch.ops.len()));
        // What the list wrote before (the skinning's vertices), first.
        uav_barrier(l);
        let mut geometries = Vec::new();
        for op in &batch.ops {
            if op.barrier {
                uav_barrier(l);
            }
            let desc = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
                DestAccelerationStructureData: op.dest,
                Inputs: d3d_inputs(op.flags, &op.inputs, &mut geometries),
                SourceAccelerationStructureData: op.source,
                ScratchAccelerationStructureData: scratch + op.scratch,
            };
            // SAFETY: an open list; the addresses are host structure,
            // scratch, upload memory and title-memory copies the list
            // keeps alive.
            unsafe { list4.BuildRaytracingAccelerationStructure(&desc, None) };
        }
        // For what reads the structures next.
        uav_barrier(l);
        // Submitted (or discarded at the reset): after every op is
        // recorded, so nothing names a build the list does not hold.
        let recording = super::Recording::new(mark, &mut batch, planner.sink.clone());
        host_list.defer_host(move || recording.submitted());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A fake device: prebuild sizes from the triangle and instance
    /// counts, buffers at made-up addresses, title memory below
    /// `0x1_0000_0000` copied at `+HOST`, title memory the CPU reads from
    /// the regions put in it, uploads kept, and one list's scratch.
    struct Fake {
        chunks: Vec<u64>,
        prebuilds: Vec<(u32, u32)>,
        title: Vec<(u64, Vec<u8>)>,
        uploads: Vec<(u64, Vec<u8>)>,
        scratch: u64,
        grows: Vec<u64>,
        fail_grow: bool,
        fail_next_upload: bool,
    }

    const HOST: u64 = 0x7000_0000_0000;
    const UPLOAD: u64 = 0x8000_0000_0000;
    /// Where [`tri`] puts its indices (R16 zeros, 4 MiB of them, unless a
    /// test puts others) and vertices.
    const IB: u64 = 0x10_0000;
    const VB: u64 = 0x20_0000;

    impl Fake {
        fn new() -> Fake {
            let mut f = Fake {
                chunks: Vec::new(),
                prebuilds: Vec::new(),
                title: Vec::new(),
                uploads: Vec::new(),
                scratch: 0,
                grows: Vec::new(),
                fail_grow: false,
                fail_next_upload: false,
            };
            f.put(IB, vec![0; 4 << 20]);
            f
        }

        /// Title memory at `address` the CPU can read (over what was
        /// there).
        fn put(&mut self, address: u64, bytes: Vec<u8>) {
            self.title.push((address, bytes));
        }

        fn upload_at(&self, address: u64) -> &[u8] {
            &self.uploads.iter().find(|(a, _)| *a == address).unwrap().1
        }
    }

    impl Backend for Fake {
        fn prebuild(&mut self, flags: u32, inputs: &HostInputs) -> Option<Prebuild> {
            let n = match inputs {
                HostInputs::Bottom(g) => {
                    g.iter().map(|g| if g.index_count != 0 { g.index_count } else { g.vertex_count } / 3).sum::<u32>()
                }
                HostInputs::Top { count, .. } => *count,
            };
            self.prebuilds.push((flags, n));
            // 50 bytes a triangle (or instance) and 1000 more, scratch
            // half of that, update scratch a tenth.
            let result = 1000 + 50 * u64::from(n);
            Some(Prebuild { result, scratch: result / 2, update_scratch: result / 10 })
        }

        fn chunk(&mut self, size: u64) -> Option<u64> {
            let gpu = 0x9000_0000_0000 + 0x1_0000_0000 * self.chunks.len() as u64;
            self.chunks.push(size);
            Some(gpu)
        }

        fn memory(&mut self, address: u64, _len: u64) -> Option<u64> {
            (address < 0x1_0000_0000).then_some(HOST + address)
        }

        fn read(&mut self, address: u64, out: &mut [u8]) -> bool {
            let end = address + out.len() as u64;
            for (at, bytes) in self.title.iter().rev() {
                if *at <= address && end <= at + bytes.len() as u64 {
                    let from = (address - at) as usize;
                    out.copy_from_slice(&bytes[from..from + out.len()]);
                    return true;
                }
            }
            false
        }

        fn upload(&mut self, bytes: &[u8]) -> Option<u64> {
            if std::mem::take(&mut self.fail_next_upload) {
                return None;
            }
            let at = UPLOAD + 0x100_0000 * self.uploads.len() as u64;
            self.uploads.push((at, bytes.to_vec()));
            Some(at)
        }

        fn scratch_size(&self) -> u64 {
            self.scratch
        }

        fn grow_scratch(&mut self, size: u64) -> bool {
            if self.fail_grow {
                return false;
            }
            self.scratch = size;
            self.grows.push(size);
            true
        }
    }

    fn tri(index_format: u32, vertex_format: u32, indices: u32, vertices: u32) -> TitleGeometry {
        TitleGeometry {
            kind: 0,
            flags: 1,
            transform: 0,
            index_format,
            vertex_format,
            index_count: indices,
            vertex_count: vertices,
            index_buffer: IB,
            vertex_buffer: VB,
            vertex_stride: 12,
        }
    }

    fn bottom(dest: u64, flags: u32, g: Vec<TitleGeometry>) -> Build {
        Build { dest, source: 0, flags, given: Given::Bottom(g), rehydrate: false, regions: Vec::new() }
    }

    fn top(dest: u64, instances: &[[u8; 64]]) -> Build {
        Build { dest, source: 0, flags: 0, given: Given::Top(instances.concat()), rehydrate: false, regions: Vec::new() }
    }

    /// One instance desc naming `blas`, with id 7 and mask 0xff.
    fn instance(blas: u64) -> [u8; 64] {
        let mut d = [0u8; 64];
        d[0..4].copy_from_slice(&1.0f32.to_le_bytes());
        d[48..52].copy_from_slice(&(7u32 | 0xff << 24).to_le_bytes());
        d[56..64].copy_from_slice(&blas.to_le_bytes());
        d
    }

    fn address_at(desc: &[u8]) -> u64 {
        u64::from_le_bytes(desc[56..64].try_into().unwrap())
    }

    fn dwords(d: &[u32]) -> Vec<u8> {
        d.iter().flat_map(|w| w.to_le_bytes()).collect()
    }

    fn halves(h: &[u16]) -> Vec<u8> {
        h.iter().flat_map(|w| w.to_le_bytes()).collect()
    }

    fn floats(bytes: &[u8]) -> Vec<f32> {
        bytes.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect()
    }

    /// The decode block: offsets, mode, scales (and the unread dword).
    fn block(offset: [f32; 3], mode: u32, scale: [f32; 3]) -> Vec<u8> {
        let mut d: Vec<u32> = offset.iter().map(|f| f.to_bits()).collect();
        d.push(mode);
        d.extend(scale.iter().map(|f| f.to_bits()));
        d.push(0xdead_beef);
        dwords(&d)
    }

    /// Packs C (24 bits), B (24) and A (16) as format 16 does.
    fn packed(c: u32, b: u32, a: u32) -> [u32; 2] {
        [(c << 8) | (b & 0xff), (a << 16) | (b >> 8)]
    }

    /// A small xorshift: the property tests' inputs, the same each run.
    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u32 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 >> 16) as u32
        }

        fn below(&mut self, n: u32) -> u32 {
            self.next() % n
        }

        /// A finite float of moderate size, either sign.
        fn float(&mut self) -> f32 {
            let bits = self.next();
            let exponent = 100 + self.below(60);
            f32::from_bits((bits & 0x807f_ffff) | exponent << 23)
        }
    }

    #[test]
    fn switch_and_cap() {
        assert!(!wanted(None, None));
        assert!(!wanted(Some("0"), None));
        assert!(!wanted(Some("off"), None));
        assert!(wanted(Some("1"), None));
        assert!(wanted(Some("structures"), Some("0")));
        // probes: structures too (the splice traces them).
        assert!(wanted(Some("probes"), None));
        assert!(!wanted(Some("rays"), None));
        // Never beside the title's own builder.
        assert!(!wanted(Some("1"), Some("1")));
        assert!(!wanted(Some("probes"), Some("1")));
        assert!(!wanted(None, Some("1")));
        assert_eq!(cap_from(None), 512 << 20);
        assert_eq!(cap_from(Some("256")), 256 << 20);
        assert_eq!(cap_from(Some("lots")), 512 << 20);
        assert_eq!(cap_from(Some("0")), 512 << 20);
    }

    /// Format 16 by hand: each mode, the largest and smallest fields, the
    /// block's unread dword, and a stride with padding.
    #[test]
    fn quantized_positions() {
        // C = 0xffffff, B = 1, A = 0x8000: exact as floats.
        let [d0, d1] = packed(0xff_ffff, 1, 0x8000);
        assert_eq!((d0, d1), (0xffff_ff01, 0x8000_0000));
        let (c0, c1, c2) = (8_388_607.0, -1.75, 65_536.5);
        for (mode, want) in [(0, [c2, c1, c0]), (1, [c1, c2, c0]), (2, [c0, c1, c2]), (u32::MAX, [c0, c1, c2])] {
            let q = Quantized::from_block(&block([-8_388_608.0, -2.0, 0.5], mode, [1.0, 0.25, 2.0]));
            assert_eq!(q.position(d0, d1), want, "mode {mode}");
        }
        let q = Quantized::from_block(&block([0.0; 3], 2, [1.0; 3]));
        assert_eq!(q.position(0, 0), [0.0; 3]);
        assert_eq!(q.position(u32::MAX, u32::MAX), [16_777_215.0, 16_777_215.0, 65_535.0]);
        // B's low byte from d0, its high 16 bits from d1.
        let [d0, d1] = packed(0, 0xab_cdef, 0);
        assert_eq!(q.position(d0, d1), [0.0, 0xab_cdef as f32, 0.0]);
        // Two vertices of stride 16 after the block.
        let mut bytes = block([1.0, 2.0, 3.0], 2, [1.0, 1.0, 1.0]);
        for v in [packed(1, 2, 3), packed(4, 5, 6)] {
            bytes.extend(dwords(&v));
            bytes.extend([0xee; 8]);
        }
        let out = unpack_quantized(&bytes[..bytes.len() - 8], 2, 16);
        assert_eq!(floats(&out), [2.0, 4.0, 6.0, 5.0, 7.0, 9.0]);
    }

    /// The builder's program, instruction by instruction (0x4a0-0x528):
    /// the bit fields, the converts, v_mad_f32 and the mode's cndmasks.
    fn reference_vertex(block: &[u32; 8], d0: u32, d1: u32) -> [f32; 3] {
        let f = |i: usize| f32::from_bits(block[i]);
        let (s4, s5, s6, s7) = (f(0), f(1), f(2), block[3]);
        let (s28, s29, s30) = (f(4), f(5), f(6));
        let mad = |a: f32, b: f32, c: f32| {
            let p = a * b;
            p + c
        };
        let v8 = d1 & 0xffff; // v_bfe_u32 v8, v7, 0, 16
        let v10 = d0 & 0xff; // v_bfe_u32 v10, v6, 0, 8
        let v6 = d0 >> 8; // v_lshrrev_b32 v6, 8, v6
        let v7 = (d1 >> 16) as f32; // v_cvt_f32_u32 v7, v7 src0_sel:WORD_1
        let v8 = (v8 << 8) | v10; // v_lshl_or_b32 v8, v8, 8, v10
        let v10 = v6 as f32; // v_cvt_f32_u32 v10, v6
        let v6 = mad(s30, v7, s6); // v_mad_f32 v6, s30, v7, s6
        let v8 = v8 as f32; // v_cvt_f32_u32 v8, v8
        let v10 = mad(s28, v10, s4); // v_mad_f32 v10, s28, v10, s4
        let v7 = mad(s29, v8, s5); // v_mad_f32 v7, s29, v8, s5
        if s7 == 0 {
            return [v6, v7, v10];
        }
        let s1 = s7 == 1;
        let cndmask = |src0: f32, src1: f32| if s1 { src1 } else { src0 };
        let v8 = cndmask(v10, v7);
        let v7 = cndmask(v7, v6);
        let v10 = cndmask(v6, v10);
        [v8, v7, v10]
    }

    #[test]
    fn quantized_matches_the_builder() {
        let mut rng = Rng(0x1234_5678_9abc_def1);
        for case in 0..20_000 {
            let mode = [0, 1, 2, 3, u32::MAX][rng.below(5) as usize];
            let mut b = [0u32; 8];
            for (i, d) in b.iter_mut().enumerate().take(7) {
                *d = if i == 3 { mode } else { rng.float().to_bits() };
            }
            let (d0, d1) = match case % 4 {
                0 => (rng.next(), rng.next()),
                1 => (u32::MAX, u32::MAX),
                2 => (0, 0),
                _ => (rng.next() | 0xff00_0000, rng.next() & 0xffff),
            };
            let q = Quantized::from_block(&dwords(&b));
            let (ours, theirs) = (q.position(d0, d1), reference_vertex(&b, d0, d1));
            assert_eq!(ours.map(f32::to_bits), theirs.map(f32::to_bits), "case {case}: {b:x?} {d0:#x} {d1:#x}");
        }
    }

    /// A meshlet index buffer: the 12-byte header, 16-byte group records,
    /// the triangles' words (and `pad` more), then the indices.
    fn meshlets(groups: &[[u32; 4]], words: &[u32], pad: u32, h0_high: u32, indices: &[u16]) -> Vec<u8> {
        let mut b = dwords(&[groups.len() as u32 | h0_high, words.len() as u32 + pad, 0x5a5a_5a5a]);
        for g in groups {
            b.extend(dwords(g));
        }
        b.extend(dwords(words));
        b.extend(dwords(&vec![0xffff_ffff; pad as usize]));
        b.extend(halves(indices));
        b
    }

    fn word(locals: [u32; 3], group: u32) -> u32 {
        locals[0] | locals[1] << 7 | locals[2] << 14 | group << 21
    }

    fn reader(bytes: &[u8]) -> impl FnMut(u64, &mut [u8]) -> bool + '_ {
        move |offset, out| {
            let (from, to) = (offset as usize, offset as usize + out.len());
            to <= bytes.len() && {
                out.copy_from_slice(&bytes[from..to]);
                true
            }
        }
    }

    /// Format 53 by hand: two groups (the second's base past 0xffff, from
    /// bit 14 of its first dword), an odd triangle count (a thread's second
    /// triangle absent), the header's high bits and the records' other
    /// dwords ignored, the winding flag, and what is refused.
    #[test]
    fn meshlet_indices() {
        let value = |p: u32| ((p * 7 + 11) & 0xffff) as u16;
        let groups = [[0x0000_3f80, 0x0002_0000, 0xdead_beef, 0xdead_beef], [1 << 14 | 0x7f, 0x0001_0003, 1, 2]];
        let words = [word([0, 1, 2], 0), word([0, 127, 5], 1), word([3, 2, 1], 0)];
        let base1 = 0x1_0003;
        let indices: Vec<u16> = (0..base1 + 128).map(value).collect();
        let buffer = meshlets(&groups, &words, 1, 0xfffe_0000, &indices);
        let got = unpack_meshlets(&mut reader(&buffer), 3, false).unwrap();
        let want: Vec<u32> = [0, 1, 2, base1, base1 + 127, base1 + 5, 3, 2, 1].iter().map(|&p| u32::from(value(p))).collect();
        assert_eq!(got, want);
        let wound = unpack_meshlets(&mut reader(&buffer), 3, true).unwrap();
        let want: Vec<u32> = want.chunks(3).flat_map(|t| [t[2], t[1], t[0]]).collect();
        assert_eq!(wound, want);
        // Fewer triangles than words: the first ones.
        assert_eq!(unpack_meshlets(&mut reader(&buffer), 1, false).unwrap(), [11, 18, 25]);
        assert_eq!(unpack_meshlets(&mut reader(&buffer), 0, false).unwrap(), Vec::<u32>::new());
        // More triangles than words, a group past the count.
        assert_eq!(unpack_meshlets(&mut reader(&buffer), 5, false), Err(Refusal::Packed));
        let stray = meshlets(&groups, &[word([0, 1, 2], 2)], 0, 0, &indices);
        assert_eq!(unpack_meshlets(&mut reader(&stray), 1, false), Err(Refusal::Packed));
        // Indices past the buffer's end, a header that is not there.
        assert_eq!(unpack_meshlets(&mut reader(&buffer[..buffer.len() - 2]), 3, false), Err(Refusal::Unreadable));
        assert_eq!(unpack_meshlets(&mut reader(&[]), 3, false), Err(Refusal::Unreadable));
    }

    /// The builder's program for mode 4, instruction by instruction: two
    /// triangles a thread (0x16c-0x2b0, 0xa44-0xb88), dword loads at
    /// `& 0x7ffffffc` and the half picked by bit 1 of the byte address.
    fn reference_meshlets(ib: &[u8], triangles: u32, s14: u32) -> Vec<u32> {
        let dword = |at: u32| u32::from_le_bytes(ib[at as usize..at as usize + 4].try_into().unwrap());
        let s27 = (s14 >> 15) & 1 == 1;
        let (s2, s3) = (dword(0), dword(4));
        let s1 = ((s2 << 4) & 0x001f_fff0) | 12;
        let idx = s1.wrapping_add(s3 << 2);
        let mut out = Vec::new();
        for thread in 0..triangles.div_ceil(2) {
            for v in [2 * thread, 2 * thread + 1] {
                if v >= triangles {
                    continue;
                }
                let w = dword(v * 4 + s1);
                let record = (w >> 17) & 0x7ff0;
                let (l0, l1, l2) = ((w << 1) & 0xfe, (w >> 6) & 0xfe, (w >> 13) & 0xfe);
                let (r0, r1) = (dword(record + 12), dword(record + 16));
                let b = ((((r0 << 2) & 0x1_0000) | (r1 & 0xffff)) << 1).wrapping_add(idx);
                let half = |a: u32| {
                    let d = dword(a & 0x7fff_fffc);
                    if (a >> 1) & 1 == 1 { d >> 16 } else { d & 0xffff }
                };
                let (i0, i1, i2) = (half(b + l0), half(b + l1), half(b + l2));
                out.extend([if s27 { i2 } else { i0 }, i1, if s27 { i0 } else { i2 }]);
            }
        }
        out
    }

    #[test]
    fn meshlets_match_the_builder() {
        let mut rng = Rng(0x0bad_cafe_f00d_0001);
        for case in 0..400 {
            let count = 1 + rng.below(8);
            let mut most = 0;
            let groups: Vec<[u32; 4]> = (0..count)
                .map(|_| {
                    let high = rng.below(16) == 0;
                    let base = rng.below(300) | if high { 1 << 16 } else { 0 };
                    most = most.max(base);
                    let r0 = (rng.next() & !(1 << 14)) | (base >> 16) << 14;
                    [r0, (rng.next() & 0xffff_0000) | (base & 0xffff), rng.next(), rng.next()]
                })
                .collect();
            let triangles = rng.below(41);
            let words: Vec<u32> =
                (0..triangles).map(|_| word([rng.below(128), rng.below(128), rng.below(128)], rng.below(count))).collect();
            let indices: Vec<u16> = (0..most + 128 + rng.below(4)).map(|_| rng.next() as u16).collect();
            let mut buffer = meshlets(&groups, &words, rng.below(4), rng.next() & 0xfffe_0000, &indices);
            // The reference loads a whole dword for the last index.
            buffer.extend([0; 2]);
            let s14 = rng.next();
            let ours = unpack_meshlets(&mut reader(&buffer), triangles, s14 & 0x8000 != 0).unwrap();
            assert_eq!(ours, reference_meshlets(&buffer, triangles, s14), "case {case}");
        }
    }

    #[test]
    fn strides_and_index_layout() {
        assert_eq!(stride_of(8), Ok((8, false)));
        assert_eq!(stride_of(0x8008), Ok((8, true)));
        assert_eq!(stride_of(0x1_0008), Err(Refusal::Align));
        assert_eq!(host_indices(&[0, 1, 2], 3, false), Ok((R16_UINT, halves(&[0, 1, 2]))));
        assert_eq!(host_indices(&[0, 1, 3], 3, false), Err(Refusal::IndexRange));
        // 0xffff as an index only with more vertices: then R32.
        assert_eq!(host_indices(&[0xffff, 1, 2], 0x1_0000, false), Ok((R32_UINT, dwords(&[0xffff, 1, 2]))));
        assert_eq!(host_indices(&[0, 1, 2], 3, true), Ok((R32_UINT, dwords(&[0, 1, 2]))));
    }

    /// A static mesh: vertex format 16 unpacked to floats, stride 12,
    /// index format 53 to R16, both read from title memory and uploaded,
    /// counted; R16 and R32 indices copied; vertex 6 from its host copy.
    #[test]
    fn geometry_is_unpacked() {
        let mut fake = Fake::new();
        let mut p = Planner::new(512 << 20);
        let vb = 0x30_0020;
        let mut bytes = block([0.0, 0.0, 0.0], 2, [1.0, 1.0, 1.0]);
        for v in [packed(1, 2, 3), packed(4, 5, 6), packed(7, 8, 9)] {
            bytes.extend(dwords(&v));
        }
        fake.put(vb - BLOCK, bytes);
        let ib = 0x40_0000;
        fake.put(ib, meshlets(&[[0, 0, 0, 0]], &[word([2, 1, 0], 0)], 0, 0, &[0, 1, 2]));
        let g = TitleGeometry { vertex_buffer: vb, index_buffer: ib, vertex_stride: 8, ..tri(MESHLETS, QUANTIZED, 3, 3) };
        let batch = p.plan(&mut fake, vec![bottom(0x4000_0000, 0xa, vec![g])], 10);
        assert_eq!(batch.ops.len(), 1);
        let HostInputs::Bottom(host) = &batch.ops[0].inputs else { panic!() };
        let h = host[0];
        assert_eq!((h.vertex_format, h.vertex_stride, h.vertex_count), (R32G32B32_FLOAT, 12, 3));
        assert_eq!((h.index_format, h.index_count), (R16_UINT, 3));
        assert_eq!(floats(fake.upload_at(h.vertex_buffer)), [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]);
        assert_eq!(fake.upload_at(h.index_buffer), halves(&[2, 1, 0]));
        assert_eq!((p.window.quantized, p.window.meshlets, p.window.copied), (1, 1, 0));
        // 56 bytes of block and vertices; of the indices' buffer the
        // header's 8, a group record and a word (20), and 3 indices (6).
        assert_eq!(p.window.read, 56 + 8 + 20 + 6);
        assert_eq!(p.window.staged, 2 * ALIGN);
        assert!(p.line().contains("unpacked vertex16 1 index53 1, indices copied 0"));
        // R16 and R32 indices are copied; vertex 6 is the host copy's,
        // with its stride; no indices at all.
        fake.put(IB, halves(&[0, 1, 2, 2, 1, 0]));
        fake.put(0x50_0000, dwords(&[2, 0, 1]));
        let mut memory_test = |g: TitleGeometry| {
            let batch = p.plan(&mut fake, vec![bottom(0x4100_0000, 0xa, vec![g])], 11);
            let HostInputs::Bottom(host) = &batch.ops[0].inputs else { panic!() };
            host[0]
        };
        let h = memory_test(TitleGeometry { vertex_stride: 16, ..tri(R16_UINT, 6, 6, 3) });
        assert_eq!((h.vertex_buffer, h.vertex_stride, h.index_format, h.index_count), (HOST + VB, 16, R16_UINT, 6));
        let h = memory_test(TitleGeometry { index_buffer: 0x50_0000, ..tri(R32_UINT, 6, 3, 3) });
        assert_eq!(h.index_format, R32_UINT);
        let h = memory_test(TitleGeometry { index_buffer: 0, ..tri(0, 6, 0, 9) });
        assert_eq!((h.index_format, h.index_buffer, h.index_count), (0, 0, 0));
        assert_eq!(p.window.copied, 2);
    }

    /// Formats the host does not build, geometry it cannot reach or read,
    /// indices past the vertices and misaligned addresses are refused and
    /// counted by reason, and the title's dest names nothing afterwards.
    #[test]
    fn geometry_is_refused() {
        let mut fake = Fake::new();
        let mut p = Planner::new(512 << 20);
        let dest = 0x4000_0000;
        p.plan(&mut fake, vec![bottom(dest, 0xb, vec![tri(57, 6, 3, 3)])], 1);
        assert!(p.named(dest).is_some());
        fake.put(0x50_0000, halves(&[0, 1, 3]));
        let at = |n: u64| dest + 0x1000 * n;
        let cases = vec![
            // The structure at dest: its second geometry is unreadable.
            bottom(at(0), 0xa, vec![tri(57, 6, 3, 3), TitleGeometry { vertex_buffer: 0x60_0020, vertex_stride: 8, ..tri(57, 16, 3, 3) }]),
            bottom(at(1), 0xa, vec![tri(57, 2, 3, 3)]),
            bottom(at(2), 0xa, vec![tri(45, 6, 3, 3)]),
            bottom(at(3), 0xa, vec![tri(39, 6, 3, 3)]),
            bottom(at(4), 0xa, vec![TitleGeometry { kind: 1, ..TitleGeometry::default() }]),
            bottom(at(5), 0xa, vec![TitleGeometry { vertex_buffer: 0x2_0000_0000, ..tri(57, 6, 3, 3) }]),
            bottom(at(6), 0xa, vec![]),
            bottom(at(7), 0xa, vec![TitleGeometry { index_buffer: 0, ..tri(57, 6, 3, 3) }]),
            bottom(at(8), 0xa, vec![TitleGeometry { index_buffer: 0x50_0000, ..tri(57, 6, 3, 3) }]),
            bottom(at(9), 0xa, vec![TitleGeometry { vertex_buffer: VB + 2, ..tri(57, 6, 3, 3) }]),
            bottom(at(10), 0xa, vec![TitleGeometry { vertex_stride: 14, ..tri(57, 6, 3, 3) }]),
            bottom(at(11), 0xa, vec![TitleGeometry { vertex_stride: 0x1_000c, ..tri(57, 6, 3, 3) }]),
            bottom(at(12), 0xa, vec![TitleGeometry { index_buffer: IB + 1, ..tri(57, 6, 3, 3) }]),
            bottom(at(13), 0xa, vec![TitleGeometry { index_buffer: IB + 2, ..tri(53, 6, 3, 3) }]),
            // Meshlets whose header says no triangles.
            bottom(at(14), 0xa, vec![tri(53, 6, 3, 3)]),
            bottom(at(15), 0xe, vec![tri(57, 6, 3, 3)]),
            bottom(at(16) + 4, 0xa, vec![tri(57, 6, 3, 3)]),
        ];
        let batch = p.plan(&mut fake, cases, 2);
        assert!(batch.ops.is_empty());
        let r = |why: Refusal| p.window.refused[why as usize];
        assert_eq!(
            [
                r(Refusal::Unreadable),
                r(Refusal::Format),
                r(Refusal::Boxes),
                r(Refusal::Unmapped),
                r(Refusal::Inputs),
                r(Refusal::IndexRange),
                r(Refusal::Align),
                r(Refusal::Packed),
                r(Refusal::Flags),
            ],
            [1, 3, 1, 1, 3, 1, 5, 1, 1]
        );
        // The structure the dest held is let go: the title wrote over it.
        assert!(p.named(dest).is_none());
        assert!(p.structures.is_empty());
        assert!(p.line().contains(
            "refused format 3 boxes 1 unmapped 1 unreadable 1 packed 1 index-range 1 align 5 flags 1 inputs 3"
        ));
    }

    /// A refit of a structure built to allow updates, with the same flags
    /// and geometry (indices included), is an update with the update
    /// scratch; one of a structure built without, or with other flags,
    /// counts or indices, is built anew.
    #[test]
    fn refits_update() {
        let mut fake = Fake::new();
        let mut p = Planner::new(512 << 20);
        let (a, b) = (0x4000_0000, 0x4001_0000);
        let built = p.plan(&mut fake, vec![bottom(a, 0xb, vec![tri(57, 6, 30, 10)]), bottom(b, 0xa, vec![tri(57, 6, 30, 10)])], 1);
        assert_eq!(built.ops[0].flags, ALLOW_UPDATE | PREFER_FAST_BUILD);
        let gpu_a = built.ops[0].dest;
        let prebuild = p.named(a).unwrap().prebuild;
        let refit = p.plan(
            &mut fake,
            vec![Build { source: a, ..bottom(a, 0x2b, vec![tri(57, 6, 30, 10)]) }, bottom(b, 0x2b, vec![tri(57, 6, 30, 10)])],
            2,
        );
        let u = &refit.ops[0];
        assert_eq!(u.flags, PERFORM_UPDATE | ALLOW_UPDATE | PREFER_FAST_BUILD);
        assert_eq!((u.dest, u.source), (gpu_a, gpu_a));
        assert_eq!(refit.ops[1].scratch, prebuild.update_scratch.next_multiple_of(ALIGN));
        // b was built without ALLOW_UPDATE: built anew, no PERFORM_UPDATE.
        assert_eq!((refit.ops[1].flags, refit.ops[1].source), (ALLOW_UPDATE | PREFER_FAST_BUILD, 0));
        assert_eq!((p.window.refit, p.window.refit_rebuilt), (1, 1));
        // Other flags than the source's (fast trace for fast build): built
        // anew with them, and then updated with them.
        let other = p.plan(&mut fake, vec![bottom(a, 0x25, vec![tri(57, 6, 30, 10)])], 3);
        assert_eq!(other.ops[0].flags, ALLOW_UPDATE | PREFER_FAST_TRACE);
        assert_eq!(p.window.refit_rebuilt, 2);
        let same = p.plan(&mut fake, vec![bottom(a, 0x25, vec![tri(57, 6, 30, 10)])], 4);
        assert_eq!(same.ops[0].flags, PERFORM_UPDATE | ALLOW_UPDATE | PREFER_FAST_TRACE);
        // Fast trace with fast build: refused (and a is let go).
        assert!(p.plan(&mut fake, vec![bottom(a, 0x2d, vec![tri(57, 6, 30, 10)])], 5).ops.is_empty());
        assert_eq!(p.window.refused[Refusal::Flags as usize], 1);
        assert!(p.named(a).is_none());
        // Other vertex counts, or other indices of the same count: anew.
        p.plan(&mut fake, vec![bottom(a, 0xb, vec![tri(57, 6, 30, 10)])], 6);
        let other = p.plan(&mut fake, vec![bottom(a, 0x2b, vec![tri(57, 6, 30, 11)])], 6);
        assert_eq!(other.ops[0].flags & PERFORM_UPDATE, 0);
        fake.put(IB, halves(&[1; 30]));
        let other = p.plan(&mut fake, vec![bottom(a, 0x2b, vec![tri(57, 6, 30, 11)])], 7);
        assert_eq!(other.ops[0].flags & PERFORM_UPDATE, 0);
        assert_eq!(p.window.refit_rebuilt, 4);
        let same = p.plan(&mut fake, vec![bottom(a, 0x2b, vec![tri(57, 6, 30, 11)])], 8);
        assert_ne!(same.ops[0].flags & PERFORM_UPDATE, 0);
        // An update into another dest: a structure of the source's size
        // there, from the source.
        let gpu_a = p.named(a).unwrap().gpu;
        let c = 0x4002_0000;
        let moved = p.plan(&mut fake, vec![Build { source: a, ..bottom(c, 0x2b, vec![tri(57, 6, 30, 11)]) }], 9);
        assert_eq!(moved.ops[0].source, gpu_a);
        assert_ne!(moved.ops[0].dest, gpu_a);
        assert_eq!(p.named(c).unwrap().span.len, p.named(a).unwrap().span.len);
        // A rehydrate is a build whatever its flags.
        let r = p.plan(&mut fake, vec![Build { rehydrate: true, source: a, ..bottom(a, 0x14 | 0x20, vec![tri(57, 6, 30, 11)]) }], 10);
        assert_eq!((r.ops[0].flags, r.ops[0].source), (PREFER_FAST_TRACE | MINIMIZE_MEMORY, 0));
        assert_eq!(p.window.rehydrated, 1);
    }

    /// Reserve, then commit or abort: a structure whose scratch or upload
    /// cannot be made is named by nothing, its range is free at once, and a
    /// top level of the same batch finds no structure at its address.
    #[test]
    fn aborted_builds_name_nothing() {
        let mut fake = Fake::new();
        let mut p = Planner::new(512 << 20);
        let (a, b, t) = (0x4000_0000, 0x4001_0000, 0x7000_0000);
        // No scratch: the first build is refused, nothing held.
        fake.fail_grow = true;
        assert!(p.plan(&mut fake, vec![bottom(a, 0xa, vec![tri(57, 6, 3, 3)])], 1).ops.is_empty());
        assert_eq!(p.window.refused[Refusal::Device as usize], 1);
        assert!(p.named(a).is_none() && p.structures.is_empty() && p.held.is_empty());
        assert_eq!(p.pool.free(), p.pool.made);
        assert_eq!(p.scratch, 0);
        fake.fail_grow = false;
        // Built, then rebuilt at its dest with an upload that fails: the
        // dest names nothing (the old structure is let go), and the top
        // level after it in the batch makes its instance inactive.
        p.plan(&mut fake, vec![bottom(a, 0xa, vec![tri(57, 6, 3, 3)]), bottom(b, 0xa, vec![tri(57, 6, 3, 3)])], 2);
        let gpu_b = p.named(b).unwrap().gpu;
        fake.fail_next_upload = true;
        let batch = p.plan(&mut fake, vec![bottom(a, 0xa, vec![tri(57, 6, 3, 3)]), top(t, &[instance(a), instance(b)])], 3);
        assert_eq!(batch.ops.len(), 1);
        let HostInputs::Top { instances, .. } = &batch.ops[0].inputs else { panic!() };
        assert_eq!((address_at(&instances[..64]), instances[INSTANCE_MASK]), (0, 0));
        assert_eq!(address_at(&instances[64..]), gpu_b);
        assert_eq!((p.window.unknown, p.window.remapped), (1, 1));
        assert!(p.named(a).is_none());
        assert_eq!(p.held.len(), 1);
        // A top level whose instances cannot be uploaded: not named, and
        // the one it held before is let go.
        assert!(p.named_tlas(t).is_some());
        fake.fail_next_upload = true;
        assert!(p.plan(&mut fake, vec![top(t, &[instance(b)])], 4).ops.is_empty());
        assert!(p.named_tlas(t).is_none());
        // Scratch past the cap (another list's, whose build would fit the
        // buffer made for the first): refused, its range free at once.
        let mut small = Planner::new(24 << 20);
        let mut first = Fake::new();
        assert_eq!(small.plan(&mut first, vec![bottom(a, 0xa, vec![tri(57, 6, 3, 3)])], 1).ops.len(), 1);
        let free = small.pool.free();
        let mut other = Fake::new();
        assert!(small.plan(&mut other, vec![bottom(b, 0xa, vec![tri(57, 6, 900_000, 10)])], 1).ops.is_empty());
        assert_eq!(small.window.refused[Refusal::Cap as usize], 1);
        assert_eq!((small.pool.free(), small.pool.made), (free, CHUNK));
        assert!(small.named(b).is_none() && small.held.is_empty());
    }

    /// A compaction copy names the source's structure at the dest; a top
    /// level naming either finds it, one naming nothing known gets an
    /// inactive instance; the structure lives while any name holds it,
    /// and what is let go is stamped with the frame it was let go in.
    #[test]
    fn aliases_and_instances() {
        let mut fake = Fake::new();
        let mut p = Planner::new(512 << 20);
        let (a, b, unknown) = (0x4000_0000u64, 0x5000_0000u64, 0x6000_0000u64);
        let built = p.plan(&mut fake, vec![bottom(a, 0xa, vec![tri(57, 6, 3, 3)])], 1);
        let gpu = built.ops[0].dest;
        p.copy(b, a, 1, 1);
        p.copy(b, a, 0, 1);
        p.copy(b + 0x100, unknown, 1, 1);
        assert_eq!(p.window.aliases, 1);
        assert_eq!(p.window.refused[Refusal::CopyMode as usize], 1);
        assert_eq!(p.window.refused[Refusal::CopyUnknown as usize], 1);
        let tlas = 0x7000_0000;
        // Asked for by the far view and the shadow trace's t355 (2, 4).
        p.note_view(tlas, 2);
        p.note_view(tlas, 4);
        p.note_view(tlas, 9);
        let topped = p.plan(&mut fake, vec![top(tlas, &[instance(a), instance(b), instance(unknown), instance(0)])], 2);
        assert_eq!(p.window.views[2], [1, 0, 4, 2, 1, 1]);
        assert_eq!((p.window.views[4], p.window.views[0]), ([1, 0, 4, 2, 1, 1], [0; VIEW_TOP_KINDS]));

        let HostInputs::Top { count, instances, address } = &topped.ops[0].inputs else { panic!() };
        assert_eq!(*count, 4);
        assert_eq!(fake.upload_at(*address), &instances[..]);
        let descs: Vec<&[u8]> = instances.chunks(64).collect();
        assert_eq!((address_at(descs[0]), address_at(descs[1]), address_at(descs[2])), (gpu, gpu, 0));
        // Known: id and mask kept; unknown: mask 0.
        assert_eq!(descs[1][48..52], (7u32 | 0xff << 24).to_le_bytes());
        assert_eq!(descs[2][48..52], 7u32.to_le_bytes());
        assert_eq!(descs[0][0..4], 1.0f32.to_le_bytes());
        assert_eq!((p.window.remapped, p.window.unknown, p.window.inactive, p.window.tlas), (2, 1, 1, 1));
        assert_eq!(p.named_tlas(tlas), Some(topped.ops[0].dest));
        assert_eq!(p.named_tlas(a), None);
        // A new build at a: a new structure (b still names the old one).
        let again = p.plan(&mut fake, vec![bottom(a, 0xa, vec![tri(57, 6, 300, 100)])], 3);
        assert_ne!(again.ops[0].dest, gpu);
        assert_eq!(p.named(b).unwrap().gpu, gpu);
        // b unnamed by a copy of nothing known, 50 frames on: the old
        // structure is named by nothing, let go, stamped with that frame.
        p.copy(b, unknown, 1, 53);
        assert_eq!(p.held.last().unwrap().0, 53);
        assert_eq!(p.structures.len(), 2);
        // Refused at the hook, later still: stamped with that frame.
        p.refuse(a, Refusal::Unreadable, 60);
        assert_eq!(p.held.last().unwrap().0, 60);
        let line = p.line();
        assert!(
            line.ends_with("null) 0/0/0/0/0/0 0/0/0/0/0/0 1/0/4/2/1/1 0/0/0/0/0/0 1/0/4/2/1/1 0/0/0/0/0/0 0/0/0/0/0/0 0/0/0/0/0/0"),
            "{line}"
        );
    }

    /// A top level is let go only at the cap, once neither built nor given
    /// out for STALE_FRAMES frames (a top level the title builds once and
    /// traces stays); a stale bottom level stays while a top level that
    /// stays holds it.
    #[test]
    fn top_levels_given_out_stay() {
        let mut fake = Fake::new();
        let mut p = Planner::new(512 << 20);
        let (x, t) = (0x4000_0000, 0x7000_0000);
        p.plan(&mut fake, vec![bottom(x, 0xa, vec![tri(57, 6, 3, 3)]), top(t, &[instance(x)])], 1);
        p.frame(100);
        assert!(p.tlas(t).is_some());
        p.frame(50 + STALE_FRAMES);
        p.evict();
        assert!(p.named(t).is_some() && p.named(x).is_some());
        assert_eq!(p.window.evicted, 0);
        p.frame(100 + STALE_FRAMES);
        p.evict();
        assert!(p.named(t).is_none() && p.named(x).is_none());
        assert_eq!(p.window.evicted, 2);
    }

    /// A top level holds the bottom levels its instances name: one of them
    /// let go of (here refused at its dest, its memory given to another
    /// structure KEEP_FRAMES on), updated or built again leaves the top
    /// level invalid (not given out) until the title builds it again; in a
    /// batch only what comes after the top level counts.
    #[test]
    fn top_levels_hold_their_bottom_levels() {
        let mut fake = Fake::new();
        let mut p = Planner::new(512 << 20);
        let (x, y, t) = (0x4000_0000, 0x4001_0000, 0x7000_0000);
        let one = || vec![tri(57, 6, 3, 3)];
        let built = p.plan(&mut fake, vec![bottom(x, 0xb, one()), bottom(y, 0xb, one()), top(t, &[instance(x), instance(y)])], 1);
        let gpu_x = built.ops[0].dest;
        assert!(p.named_tlas(t).is_some());
        assert_eq!(p.named(y).unwrap().users.len(), 1);
        // x built again from a format the host refuses: let go, t invalid.
        assert!(p.plan(&mut fake, vec![bottom(x, 0xb, vec![tri(45, 6, 3, 3)])], 2).ops.is_empty());
        assert_eq!(p.window.invalidated, 1);
        assert!(p.named_tlas(t).is_none());
        assert!(p.named(y).unwrap().users.is_empty());
        // x's memory is another structure's KEEP_FRAMES on; t stays invalid.
        let other = p.plan(&mut fake, vec![bottom(0x4002_0000, 0xb, one())], 2 + KEEP_FRAMES);
        assert_eq!(other.ops[0].dest, gpu_x);
        assert!(p.named_tlas(t).is_none());
        // Built again: valid.
        p.plan(&mut fake, vec![top(t, &[instance(y)])], 7);
        assert!(p.named_tlas(t).is_some());
        // y updated in place: t invalid.
        p.plan(&mut fake, vec![bottom(y, 0x2b, one())], 8);
        assert_eq!(p.window.refit, 1);
        assert!(p.named_tlas(t).is_none());
        assert_eq!(p.window.invalidated, 2);
        // y updated, then t built: valid; t built, then y updated: invalid.
        p.plan(&mut fake, vec![bottom(y, 0x2b, one()), top(t, &[instance(y)])], 9);
        assert!(p.named_tlas(t).is_some());
        p.plan(&mut fake, vec![top(t, &[instance(y)]), bottom(y, 0x2b, one())], 10);
        assert!(p.named_tlas(t).is_none());
        // Built again in place (no update): the same.
        p.plan(&mut fake, vec![top(t, &[instance(y)])], 11);
        p.plan(&mut fake, vec![bottom(y, 0xb, one())], 11);
        assert!(p.named_tlas(t).is_none());
        assert_eq!(p.window.invalidated, 4);
        assert!(p.named(y).unwrap().users.is_empty() && p.named(t).unwrap().refs.is_empty());
        // Let go itself, a top level gives up what it held.
        p.plan(&mut fake, vec![top(t, &[instance(y)])], 12);
        p.refuse(t, Refusal::Unreadable, 12);
        assert!(p.named(y).unwrap().users.is_empty());
    }

    /// A structure's reads are done again at the list's submission: the
    /// same bytes pass; other bytes, a page gone, or a range shaders may be
    /// writing make its last build doubtful at the planner's next call
    /// (counted by reason). A doubtful bottom level is unknown to top
    /// levels built after and leaves those that held it invalid; a note
    /// for a build that is no longer the last changes nothing.
    #[test]
    fn late_checks_make_structures_doubtful() {
        let mut fake = Fake::new();
        let mut p = Planner::new(512 << 20);
        let vb = 0x30_0020;
        let mut bytes = block([0.0; 3], 2, [1.0; 3]);
        for v in [packed(1, 2, 3), packed(4, 5, 6), packed(7, 8, 9)] {
            bytes.extend(dwords(&v));
        }
        fake.put(vb - BLOCK, bytes.clone());
        let ib = 0x40_0000;
        fake.put(ib, meshlets(&[[0, 0, 0, 0]], &[word([2, 1, 0], 0)], 0, 0, &[0, 1, 2]));
        let g = TitleGeometry { vertex_buffer: vb, index_buffer: ib, vertex_stride: 8, ..tri(MESHLETS, QUANTIZED, 3, 3) };
        let (a, t, descs) = (0x4000_0000, 0x7000_0000, 0x60_0000);
        fake.put(descs, instance(a).to_vec());
        let built = p.plan(&mut fake, vec![bottom(a, 0xa, vec![g])], 1);
        // The block and vertices; the meshlets' header, table and indices.
        assert_eq!(built.checks.len(), 1);
        let lens: Vec<u64> = built.checks[0].regions.iter().map(|r| r.len).collect();
        assert_eq!(lens, [56, 8, 20, 6]);
        let title_top = TitleBuild { dest: t, source: 0, flags: 0, inputs: TitleInputs::Top { count: 1, layout: 0, descs }, rehydrate: false };
        let topped = given(title_top.clone(), &mut |at, out| fake.read(at, out)).unwrap();
        assert_eq!(topped.regions, [Region::of(descs, &instance(a))]);
        let topped = p.plan(&mut fake, vec![topped], 1);
        assert!(p.named_tlas(t).is_some());
        let mut none_written = |_: u64, _: u64| false;
        let check = |p: &Planner, fake: &mut Fake, checks: &[Check], written: &mut dyn FnMut(u64, u64) -> bool| {
            run_checks(checks, &p.sink, &mut |at, out| fake.read(at, out), written);
        };
        // The same bytes: nothing noted.
        check(&p, &mut fake, &built.checks, &mut none_written);
        check(&p, &mut fake, &topped.checks, &mut none_written);
        p.frame(2);
        assert_eq!((p.window.checks, p.window.checked), (2, 56 + 8 + 20 + 6 + 64));
        assert_eq!(p.window.late, [0; REFUSALS.len()]);
        assert!(p.named_tlas(t).is_some());
        // A vertex the title wrote after the record: noted, taken at the
        // planner's next call.
        let mut moved = bytes.clone();
        moved[BLOCK as usize] ^= 1;
        fake.put(vb - BLOCK, moved);
        check(&p, &mut fake, &built.checks, &mut none_written);
        assert!(p.named(a).unwrap().valid);
        p.frame(2);
        assert_eq!(p.window.late[Refusal::Changed as usize], 1);
        assert!(!p.named(a).unwrap().valid);
        assert!(p.named_tlas(t).is_none());
        assert_eq!(p.window.invalidated, 1);
        // Unknown to a top level built after.
        let later = given(title_top.clone(), &mut |at, out| fake.read(at, out)).unwrap();
        let again = p.plan(&mut fake, vec![later], 2);
        let HostInputs::Top { instances, .. } = &again.ops[0].inputs else { panic!() };
        assert_eq!((address_at(instances), instances[INSTANCE_MASK]), (0, 0));
        assert_eq!((p.window.unknown, p.window.doubtful), (1, 1));
        // Built again from the bytes as they are now: valid. The first
        // build's check failing now changes nothing; shaders writing a
        // range fail a check before it is read.
        let rebuilt = p.plan(&mut fake, vec![bottom(a, 0xa, vec![g])], 3);
        assert!(p.named(a).unwrap().valid);
        check(&p, &mut fake, &built.checks, &mut |_, _| true);
        p.frame(3);
        assert_eq!(p.window.late[Refusal::GpuWritten as usize], 1);
        assert!(p.named(a).unwrap().valid);
        // A page gone at the submission.
        run_checks(&rebuilt.checks, &p.sink, &mut |_, _| false, &mut none_written);
        p.frame(3);
        assert_eq!(p.window.late[Refusal::Unreadable as usize], 1);
        assert!(!p.named(a).unwrap().valid);
        let line = p.line();
        assert!(line.contains("checked at submit 5 (0.0 MiB"), "{line}");
        assert!(line.contains("late unreadable 1 changed 1 gpu-written 1;"), "{line}");
        assert!(line.contains("instances remapped 1 unknown 1 (doubtful 1; naming nothing: none) inactive 0; tlas invalidated 1;"), "{line}");
        assert!(p.line().contains("late none"));
        // An update of a doubtful build reads and is checked on its own:
        // valid until its own check fails.
        let updatable = p.plan(&mut fake, vec![bottom(a, 0xb, vec![g])], 4);
        run_checks(&updatable.checks, &p.sink, &mut |_, _| false, &mut none_written);
        p.frame(4);
        assert!(!p.named(a).unwrap().valid);
        let refit = p.plan(&mut fake, vec![bottom(a, 0x2b, vec![g])], 5);
        assert_eq!((refit.ops[0].flags & PERFORM_UPDATE, refit.checks.len()), (PERFORM_UPDATE, 1));
        assert!(p.named(a).unwrap().valid);
    }

    /// The hash: one word or byte other, or a length other, is another hash.
    #[test]
    fn late_reads_compare_by_hash() {
        let base: Vec<u8> = (0..37u8).collect();
        let h = hash(&base);
        for i in 0..base.len() {
            let mut other = base.clone();
            other[i] ^= 0x80;
            assert_ne!(hash(&other), h, "byte {i}");
        }
        assert_ne!(hash(&base[..36]), h);
        assert_ne!(hash(&[0; 8]), hash(&[0; 16]));
        let regions = [Region::of(0x100, &base[..8]), Region::of(0x200, &base[8..])];
        let mut read = |at: u64, out: &mut [u8]| {
            let from = if at == 0x100 { 0 } else { 8 };
            out.copy_from_slice(&base[from..from + out.len()]);
            true
        };
        assert_eq!(late(&regions, &mut read, &mut |_, _| false), Ok(37));
        assert_eq!(late(&regions, &mut read, &mut |at, _| at == 0x200), Err(Refusal::GpuWritten));
        assert_eq!(late(&regions, &mut |at, out| at == 0x100 && read(at, out), &mut |_, _| false), Err(Refusal::Unreadable));
    }

    /// Pool sizing from the driver's numbers: 256-byte multiples in 16 MiB
    /// buffers, a large structure in a buffer of its own, in place when a
    /// rebuild fits, freed memory held [`KEEP_FRAMES`] frames.
    #[test]
    fn pool_is_sized_by_prebuild() {
        let mut fake = Fake::new();
        let mut p = Planner::new(512 << 20);
        let batch = p.plan(&mut fake, vec![bottom(0x4000_0000, 0xa, vec![tri(57, 6, 30, 10)]), bottom(0x4000_1000, 0xa, vec![tri(57, 6, 30, 10)])], 1);
        // 1000 + 50 x 10 triangles = 1500 bytes: 1536 each, one after
        // the other.
        assert_eq!(batch.ops[1].dest - batch.ops[0].dest, 1536);
        assert_eq!(batch.ops[0].dest % ALIGN, 0);
        // Scratch: 750 rounded to 768, the second after the first, in a
        // list scratch of one step.
        assert_eq!((batch.ops[0].scratch, batch.ops[1].scratch, batch.scratch), (0, 768, 1536));
        assert_eq!((fake.grows.clone(), p.scratch), (vec![SCRATCH_STEP], SCRATCH_STEP));
        assert_eq!(fake.chunks, [CHUNK]);
        // 400k triangles (20 MB): a buffer of its own.
        p.plan(&mut fake, vec![bottom(0x4100_0000, 0xa, vec![tri(57, 6, 1_200_000, 10)])], 1);
        assert_eq!(fake.chunks[1], (1000u64 + 50 * 400_000).next_multiple_of(ALIGN).next_multiple_of(64 << 10));
        // A smaller rebuild at the same dest: in place.
        let first = batch.ops[0].dest;
        let small = p.plan(&mut fake, vec![bottom(0x4000_0000, 0xa, vec![tri(57, 6, 3, 3)])], 2);
        assert_eq!(small.ops[0].dest, first);
        // A larger one moves; the old range comes free 4 frames on.
        let large = p.plan(&mut fake, vec![bottom(0x4000_0000, 0xa, vec![tri(57, 6, 3000, 3)])], 2);
        assert_ne!(large.ops[0].dest, first);
        let probe = || bottom(0x4200_0000, 0xa, vec![tri(57, 6, 30, 10)]);
        let early = p.plan(&mut fake, vec![probe()], 2 + KEEP_FRAMES - 1);
        assert_ne!(early.ops[0].dest, first);
        p.unname(0x4200_0000);
        let later = p.plan(&mut fake, vec![bottom(0x4300_0000, 0xa, vec![tri(57, 6, 30, 10)])], 2 + KEEP_FRAMES);
        assert_eq!(later.ops[0].dest, first);
    }

    /// Past the cap a build is refused and counted, and stale structures
    /// are let go to make room a few frames on; scratch and the uploads of
    /// the last frames count too.
    #[test]
    fn cap_refuses_and_evicts() {
        let mut fake = Fake::new();
        let mut p = Planner::new(CHUNK + (12 << 20));
        // 300k triangles x 50 bytes: 15 MB of the one 16 MiB buffer, 7.5
        // MB of scratch (a list scratch of 8 MiB), 1.8 MB of indices.
        let big = |dest| bottom(dest, 0xa, vec![tri(57, 6, 900_000, 10)]);
        let first = p.plan(&mut fake, vec![big(0x4000_0000)], 1);
        assert_eq!(first.ops.len(), 1);
        assert_eq!((fake.scratch, p.scratch), (8 << 20, 8 << 20));
        assert!(p.plan(&mut fake, vec![big(0x4100_0000)], 2).ops.is_empty());
        assert_eq!(p.window.refused[Refusal::Cap as usize], 1);
        assert_eq!(fake.chunks.len(), 1);
        // Stale by STALE_FRAMES: let go at the next refusal, free
        // KEEP_FRAMES on.
        let at = 1 + STALE_FRAMES;
        assert!(p.plan(&mut fake, vec![big(0x4100_0000)], at).ops.is_empty());
        assert_eq!(p.window.evicted, 1);
        assert!(p.named(0x4000_0000).is_none());
        assert_eq!(p.plan(&mut fake, vec![big(0x4100_0000)], at + KEEP_FRAMES).ops.len(), 1);
        assert_eq!(fake.chunks.len(), 1);
        // A small build fits the buffer, but a list without scratch has no
        // room under the cap for one: refused, its range given back.
        let free = p.pool.free();
        let refused = p.window.refused[Refusal::Cap as usize];
        let small = bottom(0x4200_0000, 0xa, vec![tri(57, 6, 30, 10)]);
        let mut other_list = Fake::new();
        assert!(p.plan(&mut other_list, vec![small.clone()], at + KEEP_FRAMES).ops.is_empty());
        assert_eq!(p.window.refused[Refusal::Cap as usize], refused + 1);
        assert_eq!(p.pool.free(), free);
        // In the list that has scratch: built.
        assert_eq!(p.plan(&mut fake, vec![small], at + KEEP_FRAMES).ops.len(), 1);
        // Uploads past the cap: a static mesh of 100k vertices (1.2 MB of
        // floats) under a 1 MiB cap.
        let mut tight = Planner::new(1 << 20);
        let mut bytes = block([0.0; 3], 2, [1.0; 3]);
        bytes.extend(vec![0; 800_000]);
        fake.put(0x80_0000 - BLOCK, bytes);
        let g = TitleGeometry { vertex_buffer: 0x80_0000, index_buffer: 0, vertex_stride: 8, ..tri(0, QUANTIZED, 0, 100_000) };
        assert!(tight.plan(&mut fake, vec![bottom(0x4000_0000, 0xa, vec![g])], 1).ops.is_empty());
        assert_eq!(tight.window.refused[Refusal::Cap as usize], 1);
    }

    /// A top level after bottom levels of its batch, an update of a
    /// structure the batch built, and a second build of one dest wait for
    /// what came before.
    #[test]
    fn barriers_inside_a_batch() {
        let mut fake = Fake::new();
        let mut p = Planner::new(512 << 20);
        let a = 0x4000_0000;
        let batch = p.plan(
            &mut fake,
            vec![
                bottom(a, 0xb, vec![tri(57, 6, 3, 3)]),
                bottom(a + 0x1000, 0xb, vec![tri(57, 6, 3, 3)]),
                bottom(a, 0x2b, vec![tri(57, 6, 3, 3)]),
                top(0x7000_0000, &[instance(a)]),
            ],
            1,
        );
        let barriers: Vec<bool> = batch.ops.iter().map(|o| o.barrier).collect();
        assert_eq!(barriers, [false, false, true, true]);
    }

    /// The instance descs of a top level are read as an array or through
    /// an array of their addresses, with the kernel's copy; what is not
    /// there is refused.
    #[test]
    fn instances_are_read_in_both_layouts() {
        let descs: Vec<[u8; 64]> = (1..=3).map(|n| instance(0x1000 * n)).collect();
        let flat: Vec<u8> = descs.concat();
        let read = read_instances(3, 0, flat.as_ptr() as u64, &mut read_title).unwrap();
        assert_eq!(read, flat);
        let pointers: Vec<u64> = descs.iter().rev().map(|d| d.as_ptr() as u64).collect();
        let read = read_instances(3, 1, pointers.as_ptr() as u64, &mut read_title).unwrap();
        assert_eq!(address_at(&read[0..64]), 0x3000);
        assert_eq!(address_at(&read[128..192]), 0x1000);
        assert_eq!(read_instances(0, 0, 0, &mut read_title), Some(Vec::new()));
        assert_eq!(read_instances(1, 0, 0, &mut read_title), None);
        assert_eq!(read_instances(1, 2, flat.as_ptr() as u64, &mut read_title), None);
        // Not mapped: refused, not a fault.
        assert_eq!(read_instances(1, 0, 0x10, &mut read_title), None);
        let wild = [0x10u64, 0];
        assert_eq!(read_instances(1, 1, wild.as_ptr() as u64, &mut read_title), None);
    }

    #[test]
    fn pool_joins_free_ranges() {
        let mut pool = Pool::default();
        pool.add(0x1000_0000, 4096, false);
        let a = pool.take(1024, false).unwrap();
        let b = pool.take(1024, false).unwrap();
        let c = pool.take(1024, false).unwrap();
        assert_eq!((a.offset, b.offset, c.offset), (0, 1024, 2048));
        pool.give(a);
        pool.give(c);
        pool.give(b);
        assert_eq!(pool.chunks[0].free, BTreeMap::from([(0, 4096)]));
        assert!(pool.take(8192, false).is_none());
        let all = pool.take(4096, false).unwrap();
        assert_eq!(pool.gpu(all), 0x1000_0000);
    }

    /// Two host lists' recordings ([`crate::host::HostList::recording`]).
    const LIST_A: u64 = 0xa000;
    const LIST_B: u64 = 0xb000;

    /// `builds` planned on the list `list`, not submitted yet: the batch
    /// and what the list's submission step holds.
    fn recorded(p: &mut Planner, fake: &mut Fake, builds: Vec<Build>, frame: u64, list: u64) -> (Batch, Recording) {
        let mark = Mark::new(list);
        let mut batch = p.plan_on(fake, builds, frame, &mark);
        let recording = Recording::new(mark, &mut batch, p.sink.clone());
        (batch, recording)
    }

    /// A top level is given to a dispatch only once its build runs before
    /// it: later on the same recording, or on a list submitted already. A
    /// list submitted and then reset discards nothing.
    #[test]
    fn top_levels_are_given_once_their_build_is_submitted() {
        let mut fake = Fake::new();
        let mut p = Planner::new(512 << 20);
        let (x, t) = (0x4000_0000, 0x7000_0000);
        assert_eq!(p.bind(t, LIST_B).err(), Some(Miss::NeverBuilt));
        let (batch, recording) =
            recorded(&mut p, &mut fake, vec![bottom(x, 0xa, vec![tri(57, 6, 3, 3)]), top(t, &[instance(x)])], 1, LIST_A);
        assert_eq!(p.bind(t, LIST_B).err(), Some(Miss::NotSubmitted));
        let (gpu, hold, _) = p.bind(t, LIST_A).unwrap();
        assert_eq!(gpu, batch.ops[1].dest);
        drop(hold);
        recording.submitted();
        let (gpu_b, hold, _) = p.bind(t, LIST_B).unwrap();
        assert_eq!(gpu_b, gpu);
        drop(hold);
        drop(recording);
        p.frame(2);
        assert!(p.bind(t, LIST_B).is_ok());
        assert_eq!(p.window.late, [0; REFUSALS.len()]);
        // A bottom level's address is no top level.
        assert_eq!(p.bind(x, LIST_A).err(), Some(Miss::Invalid));
    }

    /// The bottom levels' builds must run first too: a top level submitted
    /// before the list of a bottom level it names is not given (not
    /// submitted yet), and at its own submission it is found built from
    /// memory not built yet (late refusal "order", invalid). Built again
    /// after that list's submission: given.
    #[test]
    fn bottom_levels_on_lists_not_submitted_hold_a_top_level_back() {
        let mut fake = Fake::new();
        let mut p = Planner::new(512 << 20);
        let (x, t) = (0x4000_0000, 0x7000_0000);
        let (_, bottoms) = recorded(&mut p, &mut fake, vec![bottom(x, 0xa, vec![tri(57, 6, 3, 3)])], 1, LIST_A);
        let (_, tops) = recorded(&mut p, &mut fake, vec![top(t, &[instance(x)])], 1, LIST_B);
        assert_eq!(p.bind(t, LIST_B).err(), Some(Miss::NotSubmitted));
        assert_eq!(p.bind(t, LIST_A).err(), Some(Miss::NotSubmitted));
        tops.submitted();
        assert_eq!(p.bind(t, LIST_B).err(), Some(Miss::Invalid));
        assert_eq!(p.window.late[Refusal::Order as usize], 1);
        // In order: the bottom levels' list first.
        bottoms.submitted();
        let (_, again) = recorded(&mut p, &mut fake, vec![top(t, &[instance(x)])], 2, LIST_B);
        again.submitted();
        p.frame(2);
        assert_eq!(p.window.late[Refusal::Order as usize], 1);
        assert!(p.bind(t, LIST_A).is_ok());
    }

    /// A title list's slot holds a new host list (a new recording) while
    /// its old one waits behind a fence to be submitted
    /// (`crate::list::detach`): what the old one built is not before what
    /// the new one records. A dispatch on the new one is not given the top
    /// level the old one builds, and a top level built on the new one
    /// from a bottom level of the old one, submitted first, is found out
    /// of order.
    #[test]
    fn a_held_recording_is_not_the_one_after_it_in_its_slot() {
        let mut fake = Fake::new();
        let mut p = Planner::new(512 << 20);
        let (x, t, u) = (0x4000_0000, 0x7000_0000, 0x7100_0000);
        // The held recording, and the one that took its slot.
        let (held, fresh) = (LIST_A, LIST_A + 1);
        let (_, old) =
            recorded(&mut p, &mut fake, vec![bottom(x, 0xa, vec![tri(57, 6, 3, 3)]), top(t, &[instance(x)])], 1, held);
        assert_eq!(p.bind(t, fresh).err(), Some(Miss::NotSubmitted));
        let (_, new) = recorded(&mut p, &mut fake, vec![top(u, &[instance(x)])], 1, fresh);
        assert_eq!(p.bind(u, fresh).err(), Some(Miss::NotSubmitted));
        new.submitted();
        assert_eq!(p.bind(u, fresh).err(), Some(Miss::Invalid));
        assert_eq!(p.window.late[Refusal::Order as usize], 1);
        old.submitted();
        assert!(p.bind(t, fresh).is_ok());
    }

    /// A list reset (or gone) without a submission discards its builds:
    /// their structures hold nothing (late refusal "discarded"), a top
    /// level of them is invalid at once, and a bottom level of them is
    /// unknown to the top levels built after.
    #[test]
    fn a_list_reset_unsubmitted_discards_its_builds() {
        let mut fake = Fake::new();
        let mut p = Planner::new(512 << 20);
        let (x, t, u) = (0x4000_0000, 0x7000_0000, 0x7100_0000);
        let (_, recording) =
            recorded(&mut p, &mut fake, vec![bottom(x, 0xa, vec![tri(57, 6, 3, 3)]), top(t, &[instance(x)])], 1, LIST_A);
        drop(recording);
        assert_eq!(p.bind(t, LIST_A).err(), Some(Miss::Invalid));
        p.frame(2);
        assert_eq!(p.window.late[Refusal::Discarded as usize], 2);
        assert_eq!(p.bind(t, LIST_A).err(), Some(Miss::Invalid));
        let batch = p.plan(&mut fake, vec![top(u, &[instance(x)])], 2);
        assert_eq!(p.window.unknown, 1);
        let HostInputs::Top { instances, .. } = &batch.ops[0].inputs else { panic!("a top level") };
        assert_eq!((address_at(instances), instances[INSTANCE_MASK]), (0, 0));
    }

    /// An address a top level was built at and let go of since is told
    /// from one never built. One a dispatch asked for keeps its previous
    /// top level when the title's build of it is refused (given, as the
    /// previous one), and is retired once that one is given up too (not
    /// asked for STALE_FRAMES, at the cap).
    #[test]
    fn retired_top_levels_are_told_from_unknown_ones() {
        let mut fake = Fake::new();
        let mut p = Planner::new(512 << 20);
        let (x, t, u) = (0x4000_0000, 0x7000_0000, 0x7100_0000);
        p.plan(&mut fake, vec![bottom(x, 0xa, vec![tri(57, 6, 3, 3)]), top(t, &[instance(x)]), top(u, &[instance(x)])], 1);
        // Never asked for: refused, retired.
        p.refuse(t, Refusal::Unreadable, 2);
        assert_eq!(p.bind(t, LIST_A).err(), Some(Miss::Retired));
        assert_eq!(p.bind(0x7200_0000, LIST_A).err(), Some(Miss::NeverBuilt));
        // Asked for: refused, its previous top level given.
        let gpu_u = p.named(u).unwrap().gpu;
        assert!(matches!(p.bind(u, LIST_A), Ok((g, _, false)) if g == gpu_u));
        p.refuse(u, Refusal::Unreadable, 3);
        assert!(p.named(u).is_none());
        assert!(matches!(p.bind(u, LIST_A), Ok((g, _, true)) if g == gpu_u));
        // Not asked for since: given up at the cap's eviction, retired.
        p.frame(3 + STALE_FRAMES);
        p.evict();
        assert!(p.goods.is_empty() && p.keeps.is_empty());
        assert_eq!(p.bind(u, LIST_A).err(), Some(Miss::Retired));
        // A compaction copy of a top level names one at its dest too, and
        // its previous one stays when the copy's address names nothing.
        let at = 3 + STALE_FRAMES;
        p.plan(&mut fake, vec![bottom(x, 0xa, vec![tri(57, 6, 3, 3)]), top(t, &[instance(x)])], at);
        p.copy(0x7300_0000, t, 1, at);
        p.refuse(t, Refusal::Unreadable, at);
        assert!(matches!(p.bind(0x7300_0000, LIST_A), Ok((_, _, false))));
        p.refuse(0x7300_0000, Refusal::Unreadable, at);
        assert!(matches!(p.bind(0x7300_0000, LIST_A), Ok((_, _, true))));
    }

    /// What a tracing list holds is not built or updated in place (into
    /// new memory, the source kept) and its memory is not given out
    /// again, KEEP_FRAMES on or later, until the list is reset; then it
    /// goes KEEP_FRAMES after it was let go. (The top level built before
    /// the bottom level's update names it as it was, but is too old by
    /// then to be the previous one: given up at once, it keeps nothing.)
    #[test]
    fn a_tracing_list_holds_its_structures() {
        let mut fake = Fake::new();
        let mut p = Planner::new(512 << 20);
        let (x, t) = (0x4000_0000, 0x7000_0000);
        let one = || vec![tri(57, 6, 3, 3)];
        let first = p.plan(&mut fake, vec![bottom(x, 0xb, one()), top(t, &[instance(x)])], 1);
        let (gpu_x, gpu_t) = (first.ops[0].dest, first.ops[1].dest);
        // Not held: in place.
        assert_eq!(p.plan(&mut fake, vec![top(t, &[instance(x)])], 1).ops[0].dest, gpu_t);
        let (given, hold, previous) = p.bind(t, LIST_A).unwrap();
        assert_eq!((given, previous), (gpu_t, false));
        // Held: built again elsewhere, updated from x into new memory.
        let again = p.plan(&mut fake, vec![top(t, &[instance(x)])], 2);
        assert_ne!(again.ops[0].dest, gpu_t);
        let refit = p.plan(&mut fake, vec![bottom(x, 0x2b, one())], 2);
        assert_eq!(p.window.refit, 1);
        assert_eq!(refit.ops[0].source, gpu_x);
        assert_ne!(refit.ops[0].dest, gpu_x);
        assert_eq!(refit.ops[0].flags & PERFORM_UPDATE, PERFORM_UPDATE);
        // Let go of, both, but held: their memory stays out of use.
        let later = 2 + 2 * KEEP_FRAMES;
        let other = p.plan(&mut fake, vec![bottom(0x4100_0000, 0xa, one())], later);
        assert!(![gpu_x, gpu_t].contains(&other.ops[0].dest));
        assert_eq!(p.pins.len(), 2);
        assert_eq!((p.window.aged, p.goods.len()), (1, 0));
        // The list reset: x as it was goes KEEP_FRAMES after it was let go.
        drop(hold);
        let early = p.plan(&mut fake, vec![bottom(0x4200_0000, 0xa, one())], later + KEEP_FRAMES - 1);
        assert_ne!(early.ops[0].dest, gpu_x);
        let freed = p.plan(&mut fake, vec![bottom(0x4300_0000, 0xa, one())], later + KEEP_FRAMES);
        assert_eq!(freed.ops[0].dest, gpu_x);
        assert!(p.pins.is_empty() && p.keeps.is_empty() && p.structures.values().all(|s| !s.orphan));
    }

    /// Under the cap, a top level a tracing list holds can still be let go
    /// of once stale (no longer given), but its memory and its bottom
    /// levels' stay out of use until that list is reset.
    #[test]
    fn eviction_at_the_cap_spares_held_memory() {
        let mut fake = Fake::new();
        let mut p = Planner::new(CHUNK + (12 << 20));
        let big = |dest| bottom(dest, 0xa, vec![tri(57, 6, 900_000, 10)]);
        let (x, t) = (0x4000_0000, 0x7000_0000);
        assert_eq!(p.plan(&mut fake, vec![big(x), top(t, &[instance(x)])], 1).ops.len(), 2);
        let (_, hold, _) = p.bind(t, LIST_A).unwrap();
        let at = 1 + STALE_FRAMES;
        assert!(p.plan(&mut fake, vec![big(0x4100_0000)], at).ops.is_empty());
        assert_eq!(p.window.evicted, 2);
        assert_eq!(p.bind(t, LIST_A).err(), Some(Miss::Retired));
        // KEEP_FRAMES on, still held: no room.
        let refused = p.window.refused[Refusal::Cap as usize];
        assert!(p.plan(&mut fake, vec![big(0x4100_0000)], at + KEEP_FRAMES).ops.is_empty());
        assert_eq!(p.window.refused[Refusal::Cap as usize], refused + 1);
        assert!(p.pool.free() < 15_000_000);
        // The list reset: free (once the refused tries' uploads no longer
        // count against the cap).
        drop(hold);
        assert_eq!(p.plan(&mut fake, vec![big(0x4100_0000)], at + 2 * KEEP_FRAMES).ops.len(), 1);
        assert_eq!(fake.chunks.len(), 1);
    }
    /// hp1's diner: the title records a frame's top-level build and the
    /// dispatch that traces it on different lists of one submission. The
    /// dispatch, recorded before the build's list is submitted, is given
    /// the previous frame's top level (its build and its bottom levels'
    /// submitted), kept as it was (the bottom level updated into new
    /// memory, the top level built elsewhere) until the new one is
    /// submitted; then the new one, and the old one goes: held by the
    /// list that traced it until its reset, then KEEP_FRAMES.
    #[test]
    fn a_dispatch_is_given_the_previous_top_level_while_the_new_one_is_not_submitted() {
        let mut fake = Fake::new();
        let mut p = Planner::new(512 << 20);
        let (x, t) = (0x4000_0000, 0x7000_0000);
        let one = || vec![tri(57, 6, 3, 3)];
        // Frame 1: built on A, traced on B before A is submitted: none.
        let (f1, r1) = recorded(&mut p, &mut fake, vec![bottom(x, 0xb, one()), top(t, &[instance(x)])], 1, LIST_A);
        assert_eq!(p.bind(t, LIST_B).err(), Some(Miss::NotSubmitted));
        r1.submitted();
        // Frame 2: A's next recording updates x and builds t again.
        let (a2, b2) = (LIST_A + 1, LIST_B + 1);
        let (f2, r2) = recorded(&mut p, &mut fake, vec![bottom(x, 0x2b, one()), top(t, &[instance(x)])], 2, a2);
        assert_eq!((f2.ops[0].source, f2.ops[0].flags & PERFORM_UPDATE), (f1.ops[0].dest, PERFORM_UPDATE));
        assert_ne!(f2.ops[0].dest, f1.ops[0].dest);
        assert_ne!(f2.ops[1].dest, f1.ops[1].dest);
        // B traces before A's is submitted: frame 1's top level.
        let (gpu, hold, previous) = p.bind(t, b2).unwrap();
        assert_eq!((gpu, previous), (f1.ops[1].dest, true));
        // On A's recording after its build: the new one.
        let (gpu, hold2, previous) = p.bind(t, a2).unwrap();
        assert_eq!((gpu, previous), (f2.ops[1].dest, false));
        // What keeping the previous one costs: x and t as they were.
        let line = p.line();
        assert!(line.contains("previous top levels 1 (and newest kept 1; became previous 1, given up 0 (too old 0)), kept for them only 2 structures"), "{line}");
        // A submitted: the new one is given and is the previous one now.
        r2.submitted();
        p.frame(3);
        let (gpu, hold3, previous) = p.bind(t, LIST_B + 2).unwrap();
        assert_eq!((gpu, previous), (f2.ops[1].dest, false));
        assert_eq!(p.goods[&t].ids, [p.names[&t], p.names[&x]]);
        // The old ones: held by B's list until its reset.
        let old = [f1.ops[0].dest, f1.ops[1].dest];
        drop((hold2, hold3));
        let n = p.plan(&mut fake, vec![bottom(0x4100_0000, 0xa, one()), bottom(0x4200_0000, 0xa, one())], 3 + KEEP_FRAMES);
        assert!(n.ops.iter().all(|o| !old.contains(&o.dest)));
        drop(hold);
        let m = p.plan(&mut fake, vec![bottom(0x4300_0000, 0xa, one()), bottom(0x4400_0000, 0xa, one())], 4 + KEEP_FRAMES);
        let mut dests: Vec<u64> = m.ops.iter().map(|o| o.dest).collect();
        dests.sort();
        assert_eq!(dests, old);
        assert!(p.structures.values().all(|s| !s.orphan));
    }

    /// The probes' resolves look a hit's InstanceIndex up in the title's
    /// instance buffer of the frame they run in: a previous top level is
    /// given only while the title's newest build at the address orders its
    /// instances alike (their transforms aside); ordered otherwise, with
    /// another contribution to the hit group index, or unreadable, none
    /// (counted); alike again, given again.
    #[test]
    fn a_previous_top_level_is_given_only_while_its_instances_are_ordered_alike() {
        let mut fake = Fake::new();
        let mut p = Planner::new(512 << 20);
        let (x, y, t) = (0x4000_0000, 0x4100_0000, 0x7000_0000);
        let one = || vec![tri(57, 6, 3, 3)];
        let first = vec![bottom(x, 0xa, one()), bottom(y, 0xa, one()), top(t, &[instance(x), instance(y)])];
        let (_, r1) = recorded(&mut p, &mut fake, first, 1, LIST_A);
        assert_eq!(p.bind(t, LIST_B).err(), Some(Miss::NotSubmitted));
        r1.submitted();
        // Built again on a list not submitted, an instance moved: given.
        let mut moved = instance(x);
        moved[12..16].copy_from_slice(&5.0f32.to_le_bytes());
        let (_, _r2) = recorded(&mut p, &mut fake, vec![top(t, &[moved, instance(y)])], 2, LIST_A + 1);
        assert!(matches!(p.bind(t, LIST_B + 1), Ok((_, _, true))));
        // The instances swapped: none.
        let (_, _r3) = recorded(&mut p, &mut fake, vec![top(t, &[instance(y), instance(x)])], 3, LIST_A + 2);
        assert_eq!(p.bind(t, LIST_B + 2).err(), Some(Miss::Shifted));
        // Another contribution: none.
        let mut other = instance(x);
        other[52..56].copy_from_slice(&3u32.to_le_bytes());
        let (_, _r4) = recorded(&mut p, &mut fake, vec![top(t, &[other, instance(y)])], 3, LIST_A + 3);
        assert_eq!(p.bind(t, LIST_B + 2).err(), Some(Miss::Shifted));
        // Alike again: given.
        let (_, _r5) = recorded(&mut p, &mut fake, vec![top(t, &[instance(x), instance(y)])], 3, LIST_A + 4);
        assert!(matches!(p.bind(t, LIST_B + 2), Ok((_, _, true))));
        // Its instances unreadable: none.
        p.refuse_unread_top(t, 3);
        assert_eq!(p.bind(t, LIST_B + 2).err(), Some(Miss::Shifted));
        assert_eq!(p.window.shifted, 3);
        assert!(p.line().contains("orders its instances otherwise 3"));
    }

    /// A top level the title's views name stays even while no dispatch can
    /// be given it (its build not submitted when asked): asked is used.
    #[test]
    fn a_top_level_the_views_ask_for_is_not_stale() {
        let mut fake = Fake::new();
        let mut p = Planner::new(512 << 20);
        let (x, t) = (0x4000_0000, 0x7000_0000);
        let (_, _recording) = recorded(&mut p, &mut fake, vec![bottom(x, 0xa, vec![tri(57, 6, 3, 3)]), top(t, &[instance(x)])], 1, LIST_A);
        p.frame(100);
        assert_eq!(p.bind(t, LIST_B).err(), Some(Miss::NotSubmitted));
        p.frame(1 + STALE_FRAMES);
        p.evict();
        assert!(p.named(t).is_some() && p.named(x).is_some());
        assert_eq!(p.window.evicted, 0);
    }

    /// At the cap a previous top level is given up only once what such top
    /// levels keep named by nothing passes the orphan budget (an eighth of
    /// the cap): under it (hp2's diner kept at most 31.6 MiB of 512) the
    /// refusal gives up nothing, and the view keeps its previous top level
    /// until the new one is submitted.
    #[test]
    fn at_the_cap_previous_top_levels_under_the_budget_stay() {
        let mut fake = Fake::new();
        let mut p = Planner::new(40 << 20);
        let (x, t) = (0x4000_0000, 0x7000_0000);
        let one = || vec![tri(57, 6, 3, 3)];
        p.plan(&mut fake, vec![bottom(x, 0xb, one()), top(t, &[instance(x)])], 1);
        drop(p.bind(t, LIST_A).unwrap());
        // x updated and t built again on a list not submitted: x and t as
        // they were kept for the previous one.
        let (_, r) = recorded(&mut p, &mut fake, vec![bottom(x, 0x2b, one()), top(t, &[instance(x)])], 2, LIST_A + 1);
        assert_eq!(p.structures.values().filter(|s| s.orphan).count(), 2);
        assert!(matches!(p.bind(t, LIST_B), Ok((_, _, true))));
        // One large bottom level fills the buffer; the next finds no room.
        let big = |dest| bottom(dest, 0xa, vec![tri(57, 6, 900_000, 10)]);
        assert_eq!(p.plan(&mut fake, vec![big(0x4100_0000)], 3).ops.len(), 1);
        assert!(p.plan(&mut fake, vec![big(0x4200_0000)], 3).ops.is_empty());
        assert_eq!(p.window.refused[Refusal::Cap as usize], 1);
        assert!(p.orphan_bytes().1 <= p.orphan_budget());
        assert_eq!((p.window.shed, p.window.unshed, p.goods.len()), (0, 1, 1));
        assert_eq!(p.structures.values().filter(|s| s.orphan).count(), 2);
        assert!(matches!(p.bind(t, LIST_B), Ok((_, _, true))));
        r.submitted();
        p.frame(4);
        assert!(matches!(p.bind(t, LIST_B), Ok((_, _, false))));
        assert!(p.structures.values().all(|s| !s.orphan));
        assert!(p.line().contains("at the cap kept under the orphan budget 1 (5 MiB)"));
    }

    /// Past the orphan budget the oldest previous top level that keeps
    /// structures named by nothing is given up at the cap (what it alone
    /// keeps goes KEEP_FRAMES on), but not one of an address a dispatch
    /// asked for within PREVIOUS_FRAMES.
    #[test]
    fn past_the_budget_only_previous_top_levels_not_asked_lately_are_given_up() {
        let mut fake = Fake::new();
        let mut p = Planner::new(64 << 20);
        let (x, t, u) = (0x4000_0000, 0x7000_0000, 0x7100_0000);
        // x: 300k triangles, 15 MB, updatable; t and u name it.
        let large = |flags| bottom(x, flags, vec![tri(57, 6, 900_000, 10)]);
        assert_eq!(p.plan(&mut fake, vec![large(0xb), top(t, &[instance(x)]), top(u, &[instance(x)])], 1).ops.len(), 3);
        drop(p.bind(t, LIST_A).unwrap());
        drop(p.bind(u, LIST_A).unwrap());
        // x updated and both built again on a list not submitted: x as it
        // was kept for both previous ones, past the budget.
        let (again, _r) =
            recorded(&mut p, &mut fake, vec![large(0x2b), top(t, &[instance(x)]), top(u, &[instance(x)])], 2, LIST_A + 1);
        assert_eq!(again.ops.len(), 3);
        assert_eq!(p.structures.values().filter(|s| s.orphan).count(), 3);
        assert!(p.orphan_bytes().1 > p.orphan_budget());
        // Frame 5: t asked for again (its previous one 4 frames old, given
        // stretched), u last at frame 1.
        p.frame(5);
        assert!(matches!(p.bind_for(t, LIST_B, true, true, None), Ok((_, _, Taken::Stretched))));
        let big = |dest| bottom(dest, 0xa, vec![tri(57, 6, 900_000, 10)]);
        assert!(p.plan(&mut fake, vec![big(0x4100_0000)], 5).ops.is_empty());
        assert_eq!(p.window.refused[Refusal::Cap as usize], 1);
        assert_eq!((p.window.shed, p.window.unshed), (1, 0));
        assert!(p.goods.contains_key(&t) && !p.goods.contains_key(&u));
        assert_eq!(p.bind_for(u, LIST_B, true, true, None).err(), Some(Miss::NotSubmitted));
        assert!(matches!(p.bind_for(t, LIST_B, true, true, None), Ok((_, _, Taken::Stretched))));
        // Too old to keep: given up.
        p.frame(2 + PREVIOUS_FRAMES + STRETCH_FRAMES);
        assert!(p.goods.is_empty());
        assert_eq!(p.window.aged, 1);
    }

    /// A previous top level is given only while its build is at most
    /// PREVIOUS_FRAMES frames older than the frame that traces it (in a
    /// picture whose light is the tracer's, STRETCH_FRAMES more): with
    /// no top level built at the address since ever submitted (or each
    /// invalid, or refused), dispatches get it until then and none after;
    /// it is given up, and what it kept and nothing names goes.
    #[test]
    fn a_previous_top_level_too_old_is_not_given() {
        let mut fake = Fake::new();
        let mut p = Planner::new(512 << 20);
        let (x, t) = (0x4000_0000, 0x7000_0000);
        let one = || vec![tri(57, 6, 3, 3)];
        let (f1, r1) = recorded(&mut p, &mut fake, vec![bottom(x, 0xb, one()), top(t, &[instance(x)])], 1, LIST_A);
        assert_eq!(p.bind(t, LIST_B).err(), Some(Miss::NotSubmitted));
        r1.submitted();
        let old = [f1.ops[0].dest, f1.ops[1].dest];
        // Built again every frame on lists not submitted (kept open).
        let mut open = Vec::new();
        for frame in 2..=2 + PREVIOUS_FRAMES + STRETCH_FRAMES {
            let builds = vec![bottom(x, 0x2b, one()), top(t, &[instance(x)])];
            let (_, r) = recorded(&mut p, &mut fake, builds, frame, LIST_A + frame);
            open.push(r);
            let given = p.bind(t, LIST_B + frame).map(|(gpu, _, previous)| (gpu, previous));
            // In a picture whose light is the tracer's, STRETCH_FRAMES more.
            let stretched = p.bind_for(t, LIST_B + frame, true, true, None).map(|(gpu, _, taken)| (gpu, taken));
            if frame <= 1 + PREVIOUS_FRAMES {
                assert_eq!(given, Ok((old[1], true)), "frame {frame}");
                assert_eq!(stretched, Ok((old[1], Taken::Previous)), "frame {frame}");
            } else if frame <= 1 + PREVIOUS_FRAMES + STRETCH_FRAMES {
                assert_eq!(given, Err(Miss::NotSubmitted), "frame {frame}");
                assert_eq!(stretched, Ok((old[1], Taken::Stretched)), "frame {frame}");
            } else {
                assert_eq!(given, Err(Miss::NotSubmitted), "frame {frame}");
                assert_eq!(stretched, Err(Miss::NotSubmitted), "frame {frame}");
            }
        }
        assert_eq!(p.window.stretched, STRETCH_FRAMES);
        assert_eq!((p.window.aged, p.window.shed, p.goods.len()), (1, 1, 0));
        // x and t as they were: named by nothing and kept by nothing now.
        assert!(p.structures.values().all(|s| !old.contains(&s.gpu)));
        assert!(p.line().contains("given up 1 (too old 1))"));
    }

    /// hp1: structure memory grown to the cap left no room for the
    /// uploads of top levels' instances, and every top level built again
    /// was refused (its address retired). Bottom levels' uploads and
    /// scratch now leave TOP_ROOM to top levels, and a bottom level's new
    /// buffer an eighth of the cap: with bottom levels refused at the cap,
    /// a top level is still built (in a buffer of top levels', which
    /// bottom levels do not take).
    #[test]
    fn top_levels_find_room_when_bottom_levels_have_none() {
        let mut fake = Fake::new();
        let cap = 32u64 << 20;
        let mut p = Planner::new(cap);
        let (x, t) = (0x4000_0000, 0x7000_0000);
        p.frame(1);
        let top_room = TOP_ROOM.min(cap / 16);
        // Bottom levels' uploads up to TOP_ROOM short of the cap.
        assert!(p.stage(&mut fake, &vec![0; (cap - top_room - (1 << 20)) as usize], false).is_ok());
        assert_eq!(p.stage(&mut fake, &vec![0; 2 << 20], false), Err(Refusal::Cap));
        // A bottom level: no room for a buffer. A top level: built.
        assert!(p.plan(&mut fake, vec![bottom(x, 0xa, vec![tri(57, 6, 3, 3)])], 1).ops.is_empty());
        assert_eq!(p.window.refused[Refusal::Cap as usize], 1);
        let built = p.plan(&mut fake, vec![top(t, &[instance(x)])], 1);
        assert_eq!(built.ops.len(), 1);
        assert_eq!((p.pool.made, p.pool.chunks[0].tops), (TOP_CHUNK, true));
        assert_eq!(p.named_tlas(t), Some(built.ops[0].dest));
        // The top levels' buffer is not a bottom level's.
        assert!(p.plan(&mut fake, vec![bottom(x, 0xa, vec![tri(57, 6, 3, 3)])], 1).ops.is_empty());
        assert_eq!(p.pool.made, TOP_CHUNK);
    }

    /// A batch's ops take the list's scratch one after the other up to
    /// SCRATCH_RING bytes; the op past it takes it from the start, after a
    /// barrier: the list's scratch is the ring's size (or its largest
    /// op's), not the batch's sum.
    #[test]
    fn a_batch_takes_its_scratch_as_a_ring() {
        let mut fake = Fake::new();
        let mut p = Planner::new(512 << 20);
        // 120k triangles: 6 MB of structure, 3 MB of scratch each.
        let b = |i: u64| bottom(0x4000_0000 + i * 0x10_0000, 0xa, vec![tri(57, 6, 360_000, 10)]);
        let batch = p.plan(&mut fake, (0..5).map(b).collect(), 1);
        let each = (1000u64 + 50 * 120_000) / 2;
        let each = each.next_multiple_of(ALIGN);
        let offsets: Vec<u64> = batch.ops.iter().map(|o| o.scratch).collect();
        assert_eq!(offsets, [0, each, 0, each, 0]);
        let barriers: Vec<bool> = batch.ops.iter().map(|o| o.barrier).collect();
        assert_eq!(barriers, [false, false, true, false, true]);
        assert_eq!(batch.scratch_end, 2 * each);
        assert_eq!(fake.scratch, (2 * each).next_multiple_of(SCRATCH_STEP));
    }

    /// hr2/hp1: a fifth of the instances named a bottom level the host
    /// does not have. Why is counted: refused (by reason), let go of at
    /// the cap, or never built here.
    #[test]
    fn unknown_instances_are_counted_by_why() {
        let mut fake = Fake::new();
        let mut p = Planner::new(512 << 20);
        let (ok, refused, never, evicted, t) = (0x4000_0000, 0x4001_0000, 0x4002_0000, 0x4003_0000, 0x7000_0000);
        let one = || vec![tri(57, 6, 3, 3)];
        p.plan(&mut fake, vec![bottom(evicted, 0xa, one()), bottom(refused, 0xa, vec![tri(45, 6, 3, 3)])], 1);
        let at = 1 + STALE_FRAMES;
        p.plan(&mut fake, vec![bottom(ok, 0xa, one())], at);
        p.evict();
        assert_eq!(p.window.evicted, 1);
        let instances = [instance(ok), instance(refused), instance(never), instance(evicted), instance(evicted)];
        p.plan(&mut fake, vec![top(t, &instances)], at);
        assert_eq!((p.window.remapped, p.window.unknown), (1, 4));
        let line = p.line();
        assert!(line.contains("naming nothing: format 1 evicted 2 never-built 1)"), "{line}");
    }
    /// The title may build a top level before the updates of the bottom
    /// levels it names (hp1: the field view's top level was often
    /// invalid): the newest top level at an address a dispatch asked for
    /// is kept as built, so a bottom level updated after it in its frame
    /// goes into new memory and leaves it valid; it is given once its list
    /// is submitted, and becomes the previous one.
    #[test]
    fn a_top_level_built_before_its_bottom_levels_updates_stays_valid() {
        let mut fake = Fake::new();
        let mut p = Planner::new(512 << 20);
        let (x, t) = (0x4000_0000, 0x7000_0000);
        let one = || vec![tri(57, 6, 3, 3)];
        p.plan(&mut fake, vec![bottom(x, 0xb, one()), top(t, &[instance(x)])], 1);
        drop(p.bind(t, LIST_A).unwrap());
        for frame in 2..5 {
            let list = LIST_A + frame;
            let (batch, r) = recorded(&mut p, &mut fake, vec![top(t, &[instance(x)]), bottom(x, 0x2b, one())], frame, list);
            // The update goes into new memory: x as it was stays for t.
            assert_ne!(batch.ops[1].dest, batch.ops[1].source);
            r.submitted();
            p.frame(frame);
            let (gpu, hold, previous) = p.bind(t, LIST_B).unwrap();
            assert_eq!((gpu, previous), (batch.ops[0].dest, false));
            drop(hold);
        }
        assert_eq!(p.window.invalidated, 0);
        assert_eq!(p.window.promoted, 4);
    }

    /// `VICTORY_HOST_RT_BIND`: resolved at the submission unless `record`.
    #[test]
    fn binds_are_resolved_at_submission_unless_asked_otherwise() {
        assert!(bind_at_submission(None));
        assert!(bind_at_submission(Some("submit")));
        assert!(!bind_at_submission(Some(" record ")));
        assert!(bind_at_submission(Some("later")));
    }

    /// [`Planner::bind_for`] with a backend, for a dispatch on `recording`
    /// of a program that reads which instance it hit.
    fn deferred(p: &mut Planner, fake: &mut Fake, t: u64, recording: u64) -> Result<(u64, Hold, Taken), Miss> {
        p.bind_for(t, recording, false, true, Some(fake))
    }

    /// The [`Fill`] [`host_tlas`] leaves for a bind of `t` given a stand-in
    /// at `gpu` of `len` bytes now.
    fn fill_of(p: &Planner, t: u64, gpu: u64, len: u64, ordered: bool) -> Fill {
        Fill { address: t, gpu, len, stretch: false, ordered, view: 0, pending: p.pending(t) }
    }

    /// What a resolve was given, whether later and whether replaced.
    fn res(given: AtSubmission, source: Option<u64>, later: bool, replaced: bool) -> Resolved {
        Resolved { given, source, later, replaced }
    }

    /// The tracer's dispatch recorded while the title's top-level build is
    /// on a list not submitted yet (the cell, hp4 and hp5) is given the
    /// address's stand-in, held by its list; at the list's submission,
    /// with the build's list submitted before it, the stand-in is given the
    /// top level the title built for it (its own frame's), whatever the
    /// previous one's instance order. Given at the record when it can be.
    #[test]
    fn a_bind_left_to_the_submission_takes_the_top_level_submitted_before() {
        let mut fake = Fake::new();
        let mut p = Planner::new(512 << 20);
        let (x, y, t) = (0x4000_0000, 0x4100_0000, 0x7000_0000);
        let one = || vec![tri(57, 6, 3, 3)];
        // Frame 1, submitted: the previous one, ordered x, y.
        let first = vec![bottom(x, 0xa, one()), bottom(y, 0xa, one()), top(t, &[instance(x), instance(y)])];
        let (_, r1) = recorded(&mut p, &mut fake, first, 1, LIST_A);
        assert!(p.bind(t, LIST_B).is_err());
        r1.submitted();
        p.frame(2);
        // Frame 2 orders them y, x, on a list not submitted yet.
        let (batch, r2) = recorded(&mut p, &mut fake, vec![top(t, &[instance(y), instance(x)])], 2, LIST_A + 1);
        let own = batch.ops[0].dest;
        // At the record: a stand-in, not the top level, held.
        let (gpu, hold, taken) = deferred(&mut p, &mut fake, t, LIST_B + 1).unwrap();
        let Taken::Deferred(len) = taken else { panic!("left to the submission: {taken:?}") };
        assert_ne!(gpu, own);
        assert!(len >= STAND_IN_LEAST && len >= p.named(t).unwrap().span.len);
        assert_eq!(p.window.deferred, 1);
        let fill = fill_of(&p, t, gpu, len, true);
        assert_eq!(fill.pending.map(|f| f.id), Some(p.names[&t]));
        // The build's list is submitted first, then the dispatch's.
        r2.submitted();
        let (r, given) = p.resolve(&fill, LIST_B + 1);
        assert_eq!(r, res(AtSubmission::Own, Some(own), false, false));
        let given = given.unwrap();
        assert!(given.ids.contains(&p.names[&t]) && given.ids.contains(&p.names[&x]));
        assert!(p.pinned(p.names[&t]));
        let w = &p.window;
        assert_eq!((w.own, w.newer, w.previous, w.none, w.later, w.replaced), (1, 0, 0, 0, 0, 0));
        // The list reset: what it held goes.
        drop((hold, given));
        p.frame(3);
        assert!(p.pins.is_empty());
        // Built earlier on the dispatch's own list: given at the record.
        let (_, r3) = recorded(&mut p, &mut fake, vec![top(t, &[instance(y), instance(x)])], 3, LIST_B + 2);
        assert!(matches!(deferred(&mut p, &mut fake, t, LIST_B + 2), Ok((_, _, Taken::Now))));
        drop(r3);
        assert!(p.line().contains("binds left to their list's submission 1 (stand-ins made 1, 0.1 MiB, no room 0), given there the top level named there at the record 1, a newer one named there since 0, the previous one 0, none 0, with the one named there at the record built later in submission order 0, with another named there since the record 0"));
    }

    /// A build later in submission order than the tracer's list (still not
    /// submitted at its submission, or recorded after the dispatch on the
    /// dispatch's own list) is not given: the previous one is, while it
    /// orders its instances as the build at the record does, else none (an
    /// empty top level); counted as later.
    #[test]
    fn a_build_after_the_tracer_in_submission_order_is_not_given() {
        let mut fake = Fake::new();
        let mut p = Planner::new(512 << 20);
        let (x, y, t) = (0x4000_0000, 0x4100_0000, 0x7000_0000);
        let one = || vec![tri(57, 6, 3, 3)];
        let first = vec![bottom(x, 0xa, one()), bottom(y, 0xa, one()), top(t, &[instance(x), instance(y)])];
        let (b1, r1) = recorded(&mut p, &mut fake, first, 1, LIST_A);
        let previous = b1.ops[2].dest;
        assert!(p.bind(t, LIST_B).is_err());
        r1.submitted();
        p.frame(2);
        // Ordered alike, not submitted by the dispatch's submission.
        let (_, _r2) = recorded(&mut p, &mut fake, vec![top(t, &[instance(x), instance(y)])], 2, LIST_A + 1);
        let (gpu, _hold, taken) = deferred(&mut p, &mut fake, t, LIST_B + 1).unwrap();
        let Taken::Deferred(len) = taken else { panic!("left to the submission") };
        let alike = fill_of(&p, t, gpu, len, true);
        let (r, held) = p.resolve(&alike, LIST_B + 1);
        assert_eq!(r, res(AtSubmission::Previous, Some(previous), true, false));
        drop(held);
        let w = &p.window;
        assert_eq!((w.own, w.previous, w.none, w.later, w.replaced), (0, 1, 0, 1, 0));
    }

    /// The previous top level is given at the submission only while it
    /// orders its instances as the build at the record (the dispatch's
    /// frame's), not as whatever the title built there since; a program
    /// that reads only hit or miss is given it either way.
    #[test]
    fn the_previous_top_level_is_judged_against_the_build_at_the_record() {
        let mut fake = Fake::new();
        let mut p = Planner::new(512 << 20);
        let (x, y, t) = (0x4000_0000, 0x4100_0000, 0x7000_0000);
        let one = || vec![tri(57, 6, 3, 3)];
        let first = vec![bottom(x, 0xa, one()), bottom(y, 0xa, one()), top(t, &[instance(x), instance(y)])];
        let (b1, r1) = recorded(&mut p, &mut fake, first, 1, LIST_A);
        let previous = b1.ops[2].dest;
        assert!(p.bind(t, LIST_B).is_err());
        r1.submitted();
        p.frame(2);
        // Ordered otherwise at the record: none for the probes, the
        // previous one for the shadow trace.
        let (_, _r2) = recorded(&mut p, &mut fake, vec![top(t, &[instance(y), instance(x)])], 2, LIST_A + 1);
        let (gpu, _hold, _) = deferred(&mut p, &mut fake, t, LIST_B + 1).unwrap();
        let (_, _hold_shadow, taken) = p.bind_for(t, LIST_B + 1, false, false, Some(&mut fake)).unwrap();
        let Taken::Deferred(len) = taken else { panic!("left to the submission") };
        let (otherwise, shadow) = (fill_of(&p, t, gpu, len, true), fill_of(&p, t, gpu + len, len, false));
        let (r, held) = p.resolve(&otherwise, LIST_B + 1);
        assert_eq!(r, res(AtSubmission::None(Miss::Shifted), None, true, false));
        assert!(held.is_none());
        let (r, held) = p.resolve(&shadow, LIST_B + 1);
        assert_eq!(r, res(AtSubmission::Previous, Some(previous), true, false));
        drop(held);
        // The title then builds its next frame there ordered as the
        // previous one, not submitted either: the build at the record is
        // still the measure.
        let (_, _r3) = recorded(&mut p, &mut fake, vec![top(t, &[instance(x), instance(y)])], 3, LIST_A + 2);
        let (r, held) = p.resolve(&otherwise, LIST_B + 1);
        assert_eq!(r, res(AtSubmission::None(Miss::Shifted), None, false, true));
        assert!(held.is_none());
        let w = &p.window;
        assert_eq!((w.own, w.newer, w.previous, w.none, w.later, w.replaced), (0, 0, 1, 2, 2, 1));
    }

    /// The address naming another build since the record (the title's
    /// next frame recorded before the tracer's list was submitted, as the
    /// cell's held direct submission allows): that one is not the
    /// dispatch's own. Submitted before the list, it is given only while
    /// it orders its instances as the build at the record (counted apart
    /// as newer); built on the dispatch's own list after it, never. Either
    /// way counted as replaced, not as later.
    #[test]
    fn a_build_named_since_the_record_is_not_the_dispatchs_own() {
        let mut fake = Fake::new();
        let mut p = Planner::new(512 << 20);
        let (x, y, t) = (0x4000_0000, 0x4100_0000, 0x7000_0000);
        let one = || vec![tri(57, 6, 3, 3)];
        p.plan(&mut fake, vec![bottom(x, 0xa, one()), bottom(y, 0xa, one())], 1);
        // Frame 2's build, the one at the record, not submitted.
        let (_, _r2) = recorded(&mut p, &mut fake, vec![top(t, &[instance(x), instance(y)])], 2, LIST_A);
        let (gpu, _hold, taken) = deferred(&mut p, &mut fake, t, LIST_B).unwrap();
        let Taken::Deferred(len) = taken else { panic!("left to the submission") };
        let fill = fill_of(&p, t, gpu, len, true);
        // Frame 3's, ordered otherwise, submitted before the tracer's list.
        let (_, r3) = recorded(&mut p, &mut fake, vec![top(t, &[instance(y), instance(x)])], 3, LIST_A + 1);
        r3.submitted();
        let (r, held) = p.resolve(&fill, LIST_B);
        assert_eq!(r, res(AtSubmission::None(Miss::Shifted), None, false, true));
        assert!(held.is_none());
        // For a program that reads only hit or miss: given, as newer.
        let shadow = Fill { ordered: false, ..fill };
        let (r, held) = p.resolve(&shadow, LIST_B);
        assert_eq!((r.given, r.later, r.replaced), (AtSubmission::Newer, false, true));
        drop(held);
        // Frame 4's, ordered as frame 2's, submitted: given, as newer.
        let (b4, r4) = recorded(&mut p, &mut fake, vec![top(t, &[instance(x), instance(y)])], 4, LIST_A + 2);
        r4.submitted();
        let (r, held) = p.resolve(&fill, LIST_B);
        assert_eq!(r, res(AtSubmission::Newer, Some(b4.ops[0].dest), false, true));
        drop(held);
        // Frame 5's, ordered alike but built on the dispatch's own list
        // after it: its submission step has run before the prelude, but
        // the card runs it after the dispatch.
        let (_, r5) = recorded(&mut p, &mut fake, vec![top(t, &[instance(x), instance(y)])], 5, LIST_B);
        r5.submitted();
        let (r, held) = p.resolve(&fill, LIST_B);
        assert_eq!(r, res(AtSubmission::None(Miss::NotSubmitted), None, false, true));
        assert!(held.is_none());
        let w = &p.window;
        assert_eq!((w.own, w.newer, w.previous, w.none, w.later, w.replaced, w.shifted), (0, 2, 0, 2, 0, 4, 1));
    }

    /// One stand-in per address, used again while large enough; a top
    /// level too large for it gets a new one at the next record (the old
    /// one's memory comes back KEEP_FRAMES after, once no list holds it),
    /// and a stand-in too small for what would be given is given none.
    #[test]
    fn a_stand_in_named_twice_on_a_list_is_filled_once() {
        let fill = |gpu, view| Fill {
            address: 0x7000_0000,
            gpu,
            len: 1 << 16,
            stretch: false,
            ordered: true,
            view,
            pending: None,
        };
        let fills = [fill(0x9000_0000, 0), fill(0x9100_0000, 1), fill(0x9000_0000, 3), fill(0x9000_0000, 0)];
        assert_eq!(same_stand_in(&fills), [None, None, Some(0), Some(0)]);
        assert_eq!(same_stand_in(&[]), []);
    }

    #[test]
    fn stand_ins_are_kept_per_address_and_grow() {
        let mut fake = Fake::new();
        let mut p = Planner::new(512 << 20);
        let (x, t) = (0x4000_0000, 0x7000_0000);
        p.plan(&mut fake, vec![bottom(x, 0xa, vec![tri(57, 6, 3, 3)])], 1);
        let (_, _r1) = recorded(&mut p, &mut fake, vec![top(t, &[instance(x)])], 1, LIST_A);
        let (first, hold, taken) = deferred(&mut p, &mut fake, t, LIST_B).unwrap();
        let Taken::Deferred(len) = taken else { panic!("left to the submission") };
        let fill = Fill { len: STAND_IN_LEAST, ..fill_of(&p, t, first, len, true) };
        let (again, hold2, _) = deferred(&mut p, &mut fake, t, LIST_B + 1).unwrap();
        assert_eq!(first, again);
        assert_eq!(p.window.stand_ins, 1);
        // A program that reads only hit or miss has a stand-in of its own.
        let (apart, hold_apart, _) = p.bind_for(t, LIST_B + 1, false, false, Some(&mut fake)).unwrap();
        assert_ne!(apart, first);
        assert_eq!(p.window.stand_ins, 2);
        // 1400 instances: more than the stand-in holds.
        let many: Vec<[u8; 64]> = (0..1400).map(|_| instance(x)).collect();
        let (_, r2) = recorded(&mut p, &mut fake, vec![top(t, &many)], 1, LIST_A + 1);
        r2.submitted();
        assert!(p.named(t).unwrap().span.len > STAND_IN_LEAST);
        let (r, _) = p.resolve(&fill, LIST_B);
        assert_eq!(r.given, AtSubmission::None(Miss::Invalid));
        let (_, _r3) = recorded(&mut p, &mut fake, vec![top(t, &many)], 2, LIST_A + 2);
        let (bigger, hold3, taken) = deferred(&mut p, &mut fake, t, LIST_B + 2).unwrap();
        assert_ne!(bigger, first);
        assert!(matches!(taken, Taken::Deferred(len) if len >= p.named(t).unwrap().span.len));
        assert_eq!(p.window.stand_ins, 3);
        // The old one comes back once its lists are reset, KEEP_FRAMES on.
        let free = p.pool.free();
        drop((hold, hold2, hold3, hold_apart));
        p.frame(2 + KEEP_FRAMES);
        assert!(p.pool.free() > free);
        // Not asked for in STALE_FRAMES: let go of.
        p.frame(3 + STALE_FRAMES);
        assert!(p.stand_ins.is_empty());
    }
}
