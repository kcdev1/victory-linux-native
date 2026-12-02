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
//! Which top level that is must not hang on WHEN the submitting thread
//! reaches a list's steps. With the thread settling every flight some five
//! times a frame (`VICTORY_MERGE_UNDER_WRITES` unset), the title records
//! its next frame's build at an address before this frame's build list was
//! submitted (ra: "became previous" 8% of builds against 80%, 0 pictures
//! traced of 1,526; tools/others-study-2026-12-01/rt-run-a/
//! report-empty-tlas-*.md). Before, the build so passed was let go of on
//! the spot, and a previous top level existed only if a look happened to
//! fall between a build's submission and the next build's record. Now a
//! top level built at an address a dispatch asked for, not submitted yet
//! when the title builds the next one there, is kept as it was
//! ([`Planner::waits`], at most [`WAIT_MOST`] an address and no older than
//! a previous one may be), and the newest of them whose builds and its
//! bottom levels' are all submitted becomes the address's previous top
//! level at whichever look comes first after that, whatever the address
//! names by then ([`Planner::promote`]). A bind left to the submission
//! finds there the build named at its record, submitted since, and is
//! given it as its own ([`AtSubmission::Own`]): the top level of the
//! dispatch's own frame, so no instance order is asked.
//!
//! A dispatch recorded before its frame's build (c2, 2026-12-01: in the
//! diner's cutscene the title records the probe tracer before the frame's
//! top-level builds in 96 of 99 frames dumped, after them in the cell; it
//! submits the build list first either way). The top level named at such a
//! dispatch's record is the frame before's: given at the record it traced
//! a frame late, and at the submission the frame's own build, submitted
//! before the tracer's list, was refused for ordering its instances
//! otherwise than the frame before's (none for 16 of 18 binds a window,
//! "ordered otherwise: instance count", and no picture traced). Now a bind
//! whose address names a top level built in an earlier frame is left to
//! its list's submission even when that one is submitted, and there the
//! build recorded at the address in the dispatch's frame after it,
//! submitted with its bottom levels before the list, is the dispatch's
//! own ([`AtSubmission::Frame`]): no instance order is asked, as for the
//! one of the record. `VICTORY_HOST_RT_RECORD_ORDER=1` (or
//! `VICTORY_HOST_RT_STRICT=1`) judges by the record alone, as before.
//! `VICTORY_HOST_RT_STRICT=1` ([`strict`]) keeps the rules as they were.
//! Which programs read the instance order: the probe tracer (views 0-2)
//! and the cache's gather (5-7) write a hit's InstanceIndex to their
//! records (`victory_shader::splice`), which the title's resolves look up
//! in the instance buffer of their frame; no table of ours stands between,
//! so for them a top level of another frame is still given only while it
//! orders its instances alike. The shadow trace (3, 4) reads hit or miss.
//! A line of its own every 5 s counts the waiting, what binds were given
//! from it and its age, and the binds given none by why
//! ([`Planner::wait_line`]).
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
//! Where the builds run: on the title's own list at the hooked call, in a
//! flight like any other, and a settle (`crate::host`, every flight landed)
//! waits for them with the rest. They stay there: a refit reads the
//! vertices its list's skinning wrote just before it, and a top level runs
//! before the prelude that clones it, both by the one queue's order. (c2
//! against c0, the cell under `VICTORY_MERGE_UNDER_WRITES` unset: 5.6
//! settles a frame against 5.0, their wait 68 ms against 41, the card busy
//! 82 ms against 57: the wait grew by what the card had more to do, which
//! no counter splits into builds, traces and the resolves that run again
//! once rays hit.) What can go is the work itself:
//!
//! Refits that read nothing changed are left out
//! (`VICTORY_HOST_RT_REFIT`, [`Planner::unchanged`]). The title refits its
//! skinned structures every frame (c2, the cell: 1,824 refits and 7,909
//! geometries unpacked per 5 s, about 47 a frame), and each went into new
//! memory, the structure before it kept for the top levels and lists that
//! held it (1,928 a window named by nothing; 81 MiB of a 371 MiB pool free
//! or let go of and not yet free; with 93 MiB of scratch that left no room
//! for a new buffer under the cap: "naming nothing: cap 2240"). With the
//! launcher's `VICTORY_RT_LEAVE_OUT=skinning` nothing writes the vertices
//! those refits read. A bottom level built to take updates therefore keeps
//! what it was made from ([`Stamp`]): the geometries, the title memory the
//! CPU read, and the title memory the card read from its own copy, by
//! hash, taken only where the card never wrote that memory on its side
//! (`crate::shadow::card_ever_wrote`: with skinning running the vertices
//! are shader-written, no stamp is taken and every refit is recorded as
//! before) and confirmed when the build's list is submitted (the same
//! bytes there, read again in order with the list's steps, no shader
//! writing). A refit of the same geometries that reads those very bytes
//! again records nothing: no unpack, no upload, no op, no new memory, the
//! top levels over the structure still valid. Its reads are done once more
//! at its own list's submission, where the stamp must be confirmed by
//! then (the title records a frame's refits before the frame before is
//! submitted, so the refit does not wait for that at its record); other
//! bytes there, or a stamp not confirmed, make the structure doubtful, as
//! a failed read of a build does (it should have been refit), and after
//! one such a structure's refits are left out only against a stamp
//! confirmed already, after two never ([`Structure::doubts`]).
//! `VICTORY_HOST_RT_REFIT=always` records every refit, as before.
//!
//! Skinned geometry (`VICTORY_HOST_RT_SKINNED=1`, [`CardIndices`]). With
//! the title's skinning running (t1, 2026-12-01, `VICTORY_RT_LEAVE_OUT=0`)
//! no picture was traced: the field view was given none in every dispatch.
//! The skinned peds' vertices (format 6, the 12 MiB pool) are read on the
//! card in place and were never doubted; the hair's are not: its bottom
//! levels (index 57 in the pool at 0xced4c0000+0x180000 that
//! `CSGenerateHairIB` writes as an R16 UAV each frame, vertices 6 at
//! 0xced640000+0x6c0000 from `CSGenerateHairVB`; rtph1 frame 1024's
//! listing) had their indices copied on the CPU, at the submission shaders
//! were writing them ("late gpu-written", about 5 a frame), each was
//! doubtful and the field's top level naming them invalid ("tlas
//! invalidated", one a frame). With the switch, R16 and R32 indices the
//! card writes are taken from its copy by a pass of ours on the card
//! (`victory_shader::emit::ours::rt_indices_cs`) recorded right before the
//! batch's builds, at the hooked call in the title's list (after the
//! title's generation, in the list's order), into a buffer of the list's
//! counted with its scratch; every index is checked against the vertex
//! count there, a triangle with one past it written with no area and
//! counted on the card. The CPU reads none of them, so nothing is checked
//! again or doubted for them; the structure is built anew where the title
//! refits it (the card's indices are not compared with the build's).
//! Packed vertices (16) and meshlet indices (53) the card writes are read on
//! the CPU as before, counted: no pass of ours unpacks them on the card
//! (none in t1's steady windows: "unpacked vertex16 0").
//!
//! Build scratch is a buffer a title list (c2: 93 MiB in about eleven);
//! with `VICTORY_HOST_RT_SCRATCH=shared` the lists take it from one buffer
//! (off unless set: not yet run on a card). Each batch of builds begins
//! with a barrier over all the card was given before it, so a batch never
//! runs beside another's use of the scratch.
//!
//! Every 5 s a line counts what was built, refit, left out, unpacked,
//! remapped and refused (by reason), and what of the pool is free.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::ffi::c_void;

/// Geometry records of host top levels (`VICTORY_HOST_RT_GEORECORD=1`).
#[path = "host_rt_record.rs"]
mod record;
pub(crate) use record::{RecordFill, georecord, georecord_for};
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

/// `D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS`.
const ALLOW_UPDATE: u32 = 0x1;
/// Asked of a host build only for a compaction of our own
/// ([`Planner::compact`]).
const ALLOW_COMPACTION: u32 = 0x2;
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
/// Top levels kept at one address past the title's next build there while
/// their own builds are not submitted ([`Planner::waits`]): the submitting
/// thread runs a frame's build list about a frame after its record (ra:
/// its steps at operation 2,665-7,369 of the next frame, whose builds are
/// recorded at 5,185-9,583), so one waits in the usual frame; a second is
/// the margin, and a build passed three times is let go of as before.
const WAIT_MOST: usize = 2;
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
/// Bottom levels built to be compacted ([`Planner::compact`]) whose
/// compacted size is on its way at once at most: the slots of the buffer
/// the card writes those sizes to, 8 bytes each.
pub(crate) const COMPACT_SLOTS: u32 = 4096;
/// Bytes of bottom levels (as built) copied compacted in one frame at
/// most: until its list is submitted a compacted copy is memory beside its
/// source, and the source goes [`KEEP_FRAMES`] after that (later while a
/// previous top level keeps it).
const COMPACT_FRAME_BYTES: u64 = 8 << 20;
/// A compaction that saves less than this part of its source (1/16) is
/// not done.
const COMPACT_LEAST_SAVED: u64 = 16;
/// [`evict_from`]'s frames when only asked for (`1`), and the fewest it
/// takes: a bottom level evicted by its age gives its memory back at once
/// ([`Planner::evict_unused`]), dated by its last use, so that use must be
/// [`KEEP_FRAMES`] old and more.
const EVICT_FRAMES: u64 = 30;
const EVICT_LEAST: u64 = 2 * KEEP_FRAMES;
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

/// Whether `VICTORY_HOST_RT_STRICT` (`text`) asks for the choice of a top
/// level as it was before [`Planner::waits`]: `1`. A top level whose build
/// is not submitted when the title builds the next one at its address is
/// then let go of at once, and a bind left to the submission is given the
/// build of its record only while the address still names it.
fn strict_from(text: Option<&str>) -> bool {
    text.map(str::trim) == Some("1")
}

/// [`strict_from`] from the environment.
pub(crate) fn strict() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| strict_from(std::env::var("VICTORY_HOST_RT_STRICT").ok().as_deref()))
}

/// Whether a refit that reads nothing changed since the structure's last
/// build is left out ([`Planner::unchanged`]; `VICTORY_HOST_RT_REFIT`,
/// `text`: `changed`, the default, or `always`: every refit the title asks
/// for is recorded, as before).
fn refit_skip_from(text: Option<&str>) -> bool {
    match text.map(str::trim) {
        None | Some("" | "changed") => true,
        Some("always") => false,
        Some(other) => {
            tracing::warn!(value = other, "VICTORY_HOST_RT_REFIT: unknown mode, unchanged refits are left out");
            true
        }
    }
}

/// [`refit_skip_from`] from the environment.
fn refit_skip() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| refit_skip_from(std::env::var("VICTORY_HOST_RT_REFIT").ok().as_deref()))
}

/// Whether the title's lists take their build scratch from one buffer
/// (`VICTORY_HOST_RT_SCRATCH`, `text`: `shared`; unset or `list`: a buffer
/// a list, as before).
fn scratch_shared_from(text: Option<&str>) -> bool {
    match text.map(str::trim) {
        None | Some("" | "list") => false,
        Some("shared") => true,
        Some(other) => {
            tracing::warn!(value = other, "VICTORY_HOST_RT_SCRATCH: unknown mode, each list keeps a build scratch of its own");
            false
        }
    }
}

/// [`scratch_shared_from`], where `VICTORY_HOST_RT_SCRATCH` is unset
/// shared with a tidy pool (`tidy`, [`tidy_from`]). One buffer for all
/// lists is safe as the host has one queue (`crate::host`, decision 0007)
/// and every batch of builds begins with a UAV barrier (`device::record`)
/// over all the queue ran before it, other lists' builds among them, and
/// ends with one, its ops in between taking the scratch as a ring with a
/// barrier where it begins again ([`SCRATCH_RING`]): no two builds use it
/// at once, whatever order the lists are submitted in. The card indices'
/// buffer goes with it, its transitions the same on every list.
fn scratch_shared_with(text: Option<&str>, tidy: bool) -> bool {
    match text.map(str::trim) {
        None | Some("") => tidy,
        _ => scratch_shared_from(text),
    }
}

/// [`scratch_shared_with`] from the environment.
fn scratch_shared() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| scratch_shared_with(std::env::var("VICTORY_HOST_RT_SCRATCH").ok().as_deref(), tidy()))
}

/// Whether bottom levels the title never updates are compacted
/// (`VICTORY_HOST_RT_COMPACT`, `text`: `1`; [`Planner::compact`]).
fn compact_from(text: Option<&str>) -> bool {
    text.map(str::trim) == Some("1")
}

/// [`compact_from`] from the environment.
fn compact() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| compact_from(std::env::var("VICTORY_HOST_RT_COMPACT").ok().as_deref()))
}

/// Whether the pool hands out its ranges best fit, gives memory let go of
/// back by its last use and shares the lists' build scratch
/// (`VICTORY_HOST_RT_POOL`, `text`: `tidy`; unset or `first`: first fit,
/// as before; [`Planner::tidy`]).
fn tidy_from(text: Option<&str>) -> bool {
    match text.map(str::trim) {
        None | Some("" | "first") => false,
        Some("tidy") => true,
        Some(other) => {
            tracing::warn!(value = other, "VICTORY_HOST_RT_POOL: unknown mode, the pool hands out first fit as before");
            false
        }
    }
}

/// [`tidy_from`] from the environment.
fn tidy() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| tidy_from(std::env::var("VICTORY_HOST_RT_POOL").ok().as_deref()))
}

/// The frames a bottom level no top level named may stay at the cap
/// before it is evicted rather than a build refused
/// (`VICTORY_HOST_RT_EVICT`, `text`: `1` or `on` [`EVICT_FRAMES`], or a
/// number of frames, at least [`EVICT_LEAST`]; unset, `0` or `off`: none,
/// as before; [`Planner::evict_unused`]).
fn evict_from(text: Option<&str>) -> Option<u64> {
    match text.map(str::trim) {
        None | Some("" | "0" | "off") => None,
        Some("1" | "on") => Some(EVICT_FRAMES),
        Some(t) => match t.parse::<u64>() {
            Ok(n) => Some(n.max(EVICT_LEAST)),
            Err(_) => {
                tracing::warn!(value = t, "VICTORY_HOST_RT_EVICT: not a number of frames, nothing is evicted by its age");
                None
            }
        },
    }
}

/// [`evict_from`] from the environment.
fn evict_after() -> Option<u64> {
    static ON: OnceLock<Option<u64>> = OnceLock::new();
    *ON.get_or_init(|| evict_from(std::env::var("VICTORY_HOST_RT_EVICT").ok().as_deref()))
}

/// The memory, in MiB, that bottom levels evicted by their age at the cap
/// are set aside in with `VICTORY_HOST_RT_REBUILD=1`
/// ([`Planner::aside_cap`]), apart from the pool and its cap.
const ASIDE_MIB: u64 = 64;
/// The most MiB `VICTORY_HOST_RT_REBUILD` may name.
const ASIDE_MOST_MIB: u64 = 256;
/// A buffer of aside memory, at most (and the aside cap at most).
const ASIDE_CHUNK: u64 = 16 << 20;

/// How much memory `VICTORY_HOST_RT_REBUILD` (`text`) gives bottom levels
/// evicted by their age at the cap, set aside as they were and brought
/// back when a top level names them again ([`Planner::aside_cap`]): `1` or
/// `on` [`ASIDE_MIB`] MiB, or a number of MiB from 2 to
/// [`ASIDE_MOST_MIB`]; unset, `0` or `off`: none, nothing is set aside, as
/// before.
fn rebuild_from(text: Option<&str>) -> Option<u64> {
    match text.map(str::trim) {
        None | Some("" | "0" | "off") => None,
        Some("1" | "on") => Some(ASIDE_MIB << 20),
        Some(t) => match t.parse::<u64>() {
            Ok(mib) if (2..=ASIDE_MOST_MIB).contains(&mib) => Some(mib << 20),
            _ => {
                tracing::warn!(value = t, "VICTORY_HOST_RT_REBUILD: not 1, 0 or 2 to 256 MiB, nothing is set aside");
                None
            }
        },
    }
}

/// [`rebuild_from`] from the environment.
fn rebuild() -> Option<u64> {
    static ON: OnceLock<Option<u64>> = OnceLock::new();
    *ON.get_or_init(|| rebuild_from(std::env::var("VICTORY_HOST_RT_REBUILD").ok().as_deref()))
}

/// `VICTORY_HOST_RT_HIDE`'s value: whether the characters are hidden
/// ([`Planner::hide_card`]): only for `card`.
fn hide_card_from(value: Option<&str>) -> bool {
    match value.map(str::trim) {
        None | Some("" | "0" | "off") => false,
        Some("card") => true,
        Some(other) => {
            tracing::warn!(value = other, "VICTORY_HOST_RT_HIDE: not card or 0, nothing is hidden");
            false
        }
    }
}

/// [`hide_card_from`] from the environment.
fn hide_card() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| hide_card_from(std::env::var("VICTORY_HOST_RT_HIDE").ok().as_deref()))
}

/// The most bottom levels set aside one top level's build brings back
/// ([`Planner::bring_back`]); the rest wait for the next top level that
/// names them.
const REBUILD_MOST: usize = 256;

/// A bottom level evicted by its age at the cap, set aside as it was: a
/// clone of it (`CopyRaytracingAccelerationStructure` CLONE, the only
/// kind besides COMPACT vkd3d-proton makes: no serialising) in aside
/// memory ([`Planner::aside_cap`]), and what the structure it was is
/// made of again when it is brought back ([`Planner::bring_back`]).
struct Aside {
    /// Its range of aside memory, its host GPU address and bytes.
    span: Span,
    gpu: u64,
    len: u64,
    /// Where its clone was recorded: it holds the structure once that
    /// list is submitted, nothing if the list was discarded.
    mark: Arc<Mark>,
    /// The title addresses that named the structure, while none names
    /// anything else.
    names: Vec<u64>,
    /// The frame it was set aside: the oldest go first for room.
    since: u64,
    signature: Signature,
    prebuild: Prebuild,
    stamp: Option<Stamp>,
    doubts: u8,
    sources: Option<Arc<[victory_shader::georecord::Geometry]>>,
    /// Its [`Kind`] (none of [`Kind::DYNAMIC`]) and the title memory it was
    /// built from ([`Structure::proof`]): read again before it is brought
    /// back, the same bytes, or it is not.
    kind: u8,
    proof: Arc<[Region]>,
}

/// A bottom level set aside being brought back ([`Planner::bring_back`])
/// on a list not submitted yet: the [`Aside`] (its range still read by
/// that list) and the id of the structure brought back. Submitted, it was
/// brought back; discarded, it is set aside again
/// ([`Planner::settle_bringing`]).
struct Bringing {
    aside_id: u64,
    aside: Aside,
    id: u64,
    mark: Arc<Mark>,
    /// The frame it was planned in.
    frame: u64,
}

/// Whether `VICTORY_HOST_RT_RECORD_ORDER` (`text`) asks for a dispatch's
/// own top level to be the one named at its record whatever frame that was
/// built in, as before [`AtSubmission::Frame`]: `1`.
fn record_order_from(text: Option<&str>) -> bool {
    text.map(str::trim) == Some("1")
}

/// [`record_order_from`] from the environment.
pub(crate) fn record_order() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| record_order_from(std::env::var("VICTORY_HOST_RT_RECORD_ORDER").ok().as_deref()))
}

/// Whether `VICTORY_HOST_RT_SPARE` (`text`) asks for the newest top level
/// and those that wait at an address a dispatch asked for lately to be
/// spared at the cap, as its previous one is: `1` ([`Planner::spare`]).
fn spare_from(text: Option<&str>) -> bool {
    text.map(str::trim) == Some("1")
}

/// [`spare_from`] from the environment.
fn spare() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| spare_from(std::env::var("VICTORY_HOST_RT_SPARE").ok().as_deref()))
}

/// Whether `VICTORY_HOST_RT_SKINNED` (`text`) asks for bottom levels whose
/// indices the card writes to be built from the card's own copy: `1`
/// ([`Planner::skinned`]).
fn skinned_from(text: Option<&str>) -> bool {
    text.map(str::trim) == Some("1")
}

/// [`skinned_from`] from the environment, with host structures on: the
/// title's skinning passes must then run (`crate::pipeline::leave_out`
/// keeps them).
pub(crate) fn skinned() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| on() && skinned_from(std::env::var("VICTORY_HOST_RT_SKINNED").ok().as_deref()))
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
    /// At the submission: a refit left out ([`Planner::unchanged`]) whose
    /// structure's last build was not confirmed before it to have read what
    /// the refit reads (that build's list found other bytes at its own
    /// submission, or was not submitted first).
    Unconfirmed,
}

const REFUSALS: [(Refusal, &str); 19] = [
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
    (Refusal::Unconfirmed, "unconfirmed"),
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

/// What [`instance_layout`] is made of, coarser: how many instances, and
/// their ids and contributions hashed in order without the bottom levels'
/// addresses. Only to say how two layouts differ ([`Planner::shift_kind`],
/// counted): nothing is given or refused by it.
fn instance_shape(instances: &[u8]) -> (u32, u64) {
    let mut key = Vec::with_capacity(instances.len() / INSTANCE * 8);
    for d in instances.chunks_exact(INSTANCE) {
        let word = |at: usize| u32::from_le_bytes(d[at..at + 4].try_into().unwrap()) & 0xff_ffff;
        key.extend_from_slice(&word(48).to_le_bytes());
        key.extend_from_slice(&word(INSTANCE_CONTRIBUTION).to_le_bytes());
    }
    ((instances.len() / INSTANCE) as u32, hash(&key))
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
#[derive(Clone, Debug)]
pub(crate) struct Check {
    id: u64,
    build: u64,
    regions: Vec<Region>,
    /// What the build's [`Stamp`] holds beside `regions` (the title memory
    /// the card read for it, and the CPU's reads where the stamp has them
    /// as one span): read again too once `regions` hold, and if these hold
    /// as well the stamp is confirmed ([`Stamp::seen`]). Other bytes there,
    /// or shaders writing, leave the build as it is (the card read its own
    /// copy in the list's order).
    beside: Vec<Region>,
    /// The stamp this check confirms or not (a build's or update's; none
    /// without one), or for a refit left out, the stamp it was left out
    /// against, which must be confirmed by then ([`Refusal::Unconfirmed`]).
    stamp: Option<Arc<AtomicU8>>,
    /// The check of a refit left out ([`Planner::unchanged`]): `regions` is
    /// all its structure's stamp holds, and a refusal says the structure
    /// should have been refit after all.
    skipped: bool,
}

/// [`Stamp::seen`]: its build's list not submitted yet; submitted, and
/// everything the stamp holds read again there with the same bytes and no
/// shader writing; submitted, and not so.
const PENDING: u8 = 0;
const HELD: u8 = 1;
const FAILED: u8 = 2;

/// A late refusal: `why` for the build `build` of the structure `id`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Note {
    id: u64,
    build: u64,
    why: Refusal,
    /// Of a refit left out ([`Check::skipped`]).
    skipped: bool,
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
    /// Stamps confirmed at their list's submission ([`HELD`]).
    held: AtomicU64,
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
    state: AtomicU8,
    /// The number of the host submission that ran it (0 until it is
    /// submitted; `crate::host::started`): it has run once
    /// `crate::host::finished` reaches it ([`Backend::ran`]).
    submission: std::sync::atomic::AtomicU64,
}

const RECORDED: u8 = 0;
const SUBMITTED: u8 = 1;
const DISCARDED: u8 = 2;

impl Mark {
    pub(crate) fn new(recording: u64) -> Arc<Mark> {
        Arc::new(Mark { recording, state: AtomicU8::new(RECORDED), submission: Default::default() })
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
        let mut builds = std::mem::take(&mut batch.built);
        // The compacted copies are the list's builds too: discarded, they
        // are nothing.
        builds.extend(batch.copies.iter().map(|c| c.built));
        // So are the bottom levels brought back from aside memory.
        builds.extend(batch.back.iter().map(|c| c.built));
        Recording { mark, builds, tops: std::mem::take(&mut batch.tops), sink }
    }

    /// The list is submitted as the host submission `number`
    /// ([`Mark::submission`]); before [`Recording::submitted`].
    pub(crate) fn submission(&self, number: u64) {
        self.mark.submission.store(number, Ordering::Release);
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
            .map(|&(id, build, _)| Note { id, build, why: Refusal::Order, skipped: false })
            .collect();
        self.sink.note(notes);
        let _ = self.mark.state.compare_exchange(RECORDED, SUBMITTED, Ordering::AcqRel, Ordering::Acquire);
    }
}

impl Drop for Recording {
    fn drop(&mut self) {
        if self.mark.state.compare_exchange(RECORDED, DISCARDED, Ordering::AcqRel, Ordering::Acquire).is_ok() {
            let notes = self.builds.iter().map(|&(id, build)| Note { id, build, why: Refusal::Discarded, skipped: false }).collect();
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

impl std::fmt::Debug for Hold {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Hold").field("ids", &self.ids).finish()
    }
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
/// miss), the dispatch's view (for the probes' line), the top level
/// named at the address when it was recorded ([`Pending`]), and the frame
/// it was recorded in (a build recorded there later in that frame is the
/// dispatch's own, [`AtSubmission::Frame`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Fill {
    pub(crate) address: u64,
    pub(crate) gpu: u64,
    pub(crate) len: u64,
    pub(crate) stretch: bool,
    pub(crate) ordered: bool,
    pub(crate) view: usize,
    pub(crate) pending: Option<Pending>,
    pub(crate) frame: u64,
}

/// The title's top-level build named at an address when a dispatch left
/// to its list's submission was recorded ([`Planner::pending`]): the
/// structure's id, its build count then, its [`instance_layout`], its
/// [`instance_shape`] and the frame that build was recorded in. At the
/// submission the address may name a newer build: the title's next frame
/// recorded before the tracer's list was submitted, which is not the
/// dispatch's own ([`Resolved::replaced`]); or, the one at the record
/// built in an earlier frame than the dispatch, the dispatch's own frame's
/// recorded after it ([`AtSubmission::Frame`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Pending {
    pub(crate) id: u64,
    pub(crate) builds: u64,
    pub(crate) layout: u64,
    pub(crate) shape: (u32, u64),
    pub(crate) built: u64,
}

/// What a [`Fill`] was given at its list's submission
/// ([`Planner::resolve`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum AtSubmission {
    /// The top level named at the address at the record (the same build),
    /// its builds and its bottom levels' submitted before the list. Named
    /// there still, or (unless [`strict`]) passed by the title's next build
    /// there and kept until its own were submitted ([`Planner::waits`]):
    /// [`Resolved::replaced`] tells them apart.
    Own,
    /// A newer build named at the address since the record, submitted
    /// before the list as [`AtSubmission::Own`] is, whose instances are
    /// ordered as the one at the record (or the program does not read
    /// them, [`Fill::ordered`]).
    Newer,
    /// The build recorded at the address in the dispatch's own frame after
    /// the dispatch (the one named at its record was an earlier frame's),
    /// submitted with its bottom levels before the list: the title submits
    /// its build list before the tracer's whichever it records first, so
    /// this is the top level the console's dispatch walks and the one its
    /// frame's instance tables index. No instance order is asked. Not with
    /// [`record_order`] or [`strict`].
    Frame,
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
        // A build's stamp to confirm, or the stamp a refit was left out
        // against.
        let (own, against) = if c.skipped { (None, c.stamp.as_ref()) } else { (c.stamp.as_ref(), None) };
        let read_again = match against {
            Some(stamp) if stamp.load(Ordering::Acquire) != HELD => Err(Refusal::Unconfirmed),
            _ => late(&c.regions, read, written),
        };
        match read_again {
            Ok(n) => {
                sink.bytes.fetch_add(n, Ordering::Relaxed);
                if let Some(stamp) = own {
                    let beside = late(&c.beside, read, written);
                    sink.bytes.fetch_add(beside.unwrap_or(0), Ordering::Relaxed);
                    sink.held.fetch_add(u64::from(beside.is_ok()), Ordering::Relaxed);
                    stamp.store(if beside.is_ok() { HELD } else { FAILED }, Ordering::Release);
                }
            }
            Err(why) => {
                notes.push(Note { id: c.id, build: c.build, why, skipped: c.skipped });
                if let Some(stamp) = own {
                    stamp.store(FAILED, Ordering::Release);
                }
            }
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
    /// Indices the card writes, checked on the card from its own copy
    /// ([`CardIndices`]): `index_buffer` is then their place in the list's
    /// buffer of checked indices, not an address.
    pub(crate) card: Option<CardIndices>,
}

/// A geometry's indices that the card writes (the title's hair index pool,
/// `CSGenerateHairIB`), with `VICTORY_HOST_RT_SKINNED=1`
/// ([`Planner::skinned`]): the title's R16 or R32 indices in the card's
/// own copy of title memory, read by a pass of ours on the card
/// (`victory_shader::emit::ours::rt_indices_cs`) in order with the list's
/// steps, right before the build, and written as R32 indices, each checked
/// against the vertex count as the CPU checks those it copies (a triangle
/// with one at or past it is written with no area and counted). The CPU
/// reads none of them: no late check doubts the structure for what the card
/// wrote there, which is its source by design.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct CardIndices {
    /// The host GPU address the pass reads from (4-byte aligned), and the
    /// bytes from there to the first index (0 or 2).
    pub(crate) from: u64,
    pub(crate) skew: u32,
    pub(crate) wide: bool,
    pub(crate) triangles: u32,
    pub(crate) vertices: u32,
}

impl CardIndices {
    /// The bytes of checked indices it makes.
    fn out_len(&self) -> u64 {
        u64::from(self.triangles) * 12
    }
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
    /// The slot its compacted size is written to after the batch
    /// ([`Planner::compact`]), if it is to be compacted.
    pub(crate) postbuild: Option<u32>,
}

/// A compacting copy of a bottom level recorded at a batch's start, before
/// its builds ([`Planner::compact_ready`]): host GPU addresses, the
/// copy's bytes, the copy's structure id and build (1), and the source's
/// id and build it copies.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CompactCopy {
    pub(crate) dest: u64,
    pub(crate) source: u64,
    pub(crate) len: u64,
    pub(crate) built: (u64, u64),
    pub(crate) from: (u64, u64),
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
    /// The card indices passes the batch's builds read ([`CardIndices`]),
    /// each with its place in the list's buffer of checked indices, and the
    /// end of the furthest: run before the batch's first build.
    pub(crate) cards: Vec<(CardIndices, u64)>,
    pub(crate) cards_end: u64,
    /// Compacting copies, recorded before the builds, and what holds their
    /// sources until the list is reset ([`Hold`]).
    pub(crate) copies: Vec<CompactCopy>,
    pub(crate) holds: Vec<Hold>,
    /// [`Planner::aside_cap`]: clones of bottom levels evicted by their age
    /// into aside memory, `from` the structure's id and build, `built` the
    /// [`Aside`]'s id and 0, run in the list's prelude at its first
    /// submission only (`crate::host::HostList::host_rt_aside`), before
    /// anything of the list: a list runs again at a later submission until
    /// it is reset (and twice when a submission names it twice), and by
    /// then a build of it, or of a list after it, may have taken the range
    /// such a clone reads; and clones of bottom levels set aside back into
    /// the pool, in the list's steps after the compacting copies, before
    /// the builds (the top levels that name them), `from` the [`Aside`],
    /// `built` the new structure's id and 1: run again with the list, their
    /// source and dest held until its reset ([`Planner::bring_back`]).
    pub(crate) aside: Vec<CompactCopy>,
    pub(crate) back: Vec<CompactCopy>,
    /// With geometry records: the served transforms of the batch's bottom
    /// levels, read again at the list's submission
    /// ([`record::late_transforms`]).
    pub(crate) transforms: Vec<record::TransformCheck>,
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
    /// Whether the card ever wrote some of title memory `[address, address
    /// + len)` on its side, or may be writing it: title memory's bytes are
    /// then not what a list reads there on the card ([`Stamp`]).
    fn card_written(&mut self, address: u64, len: u64) -> bool;
    /// Upload memory holding `bytes` until the list is reset: its host GPU
    /// address, 256-byte aligned.
    fn upload(&mut self, bytes: &[u8]) -> Option<u64>;
    /// The size of the list's build scratch now (0: none yet).
    fn scratch_size(&self) -> u64;
    /// Makes the list's build scratch `size` bytes; the one it had is kept
    /// until the list is reset. False if it cannot be made.
    fn grow_scratch(&mut self, size: u64) -> bool;
    /// Whether the card indices pass can run on this list ([`CardIndices`]).
    fn card_pass(&self) -> bool {
        false
    }
    /// The size of the list's buffer of checked indices now (0: none yet).
    fn cards_size(&self) -> u64 {
        0
    }
    /// Makes the list's buffer of checked indices `size` bytes, as
    /// [`Backend::grow_scratch`] does its scratch.
    fn grow_cards(&mut self, _size: u64) -> bool {
        false
    }
    /// Whether the card can write compacted sizes for the planner to read
    /// ([`COMPACT_SLOTS`] slots).
    fn posts(&mut self) -> bool {
        false
    }
    /// The compacted size the card wrote in `slot` (0: none).
    fn compacted(&mut self, _slot: u32) -> u64 {
        0
    }
    /// Whether what was recorded under `mark` (submitted) has run on the
    /// card.
    fn ran(&self, _mark: &Mark) -> bool {
        false
    }
    /// A new buffer of record memory ([`record`]), `size` bytes the CPU
    /// writes and shaders read: its GPU address.
    fn record_chunk(&mut self, _size: u64) -> Option<u64> {
        None
    }
    /// Writes `bytes` at `gpu` in record memory; false if it is not there.
    fn record_write(&mut self, _gpu: u64, _bytes: &[u8]) -> bool {
        false
    }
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
/// With `best` ([`Planner::tidy`]), best fit: the smallest free range that
/// holds it, of all the buffers it may take from (the lowest such): large
/// free ranges stay whole for large structures.
#[derive(Default)]
struct Pool {
    chunks: Vec<Chunk>,
    made: u64,
    best: bool,
}

impl Pool {
    fn take(&mut self, len: u64, top: bool) -> Option<Span> {
        let passes: &[bool] = if top { &[true, false] } else { &[false] };
        for &tops in passes {
            if self.best {
                let found = self
                    .chunks
                    .iter()
                    .enumerate()
                    .filter(|(_, c)| c.tops == tops)
                    .flat_map(|(i, c)| c.free.iter().filter(|&(_, &n)| n >= len).map(move |(&at, &n)| (n, i, at)))
                    .min();
                let Some((n, i, at)) = found else {
                    continue;
                };
                let free = &mut self.chunks[i].free;
                free.remove(&at);
                if n > len {
                    free.insert(at + len, n - len);
                }
                return Some(Span { chunk: i, offset: at, len });
            }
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

    /// Takes what is free of `s` out of the free ranges (their parts
    /// outside it stay free): the ranges taken, in order.
    fn carve(&mut self, s: Span) -> Vec<Span> {
        let free = &mut self.chunks[s.chunk].free;
        let end = s.offset + s.len;
        let first = free.range(..=s.offset).next_back().map_or(s.offset, |(&at, _)| at);
        let over: Vec<(u64, u64)> = free.range(first..end).map(|(&at, &n)| (at, n)).filter(|&(at, n)| at + n > s.offset).collect();
        let mut taken = Vec::new();
        for (at, n) in over {
            free.remove(&at);
            if at < s.offset {
                free.insert(at, s.offset - at);
            }
            if at + n > end {
                free.insert(end, at + n - end);
            }
            let (from, to) = (at.max(s.offset), (at + n).min(end));
            taken.push(Span { chunk: s.chunk, offset: from, len: to - from });
        }
        taken
    }

    fn gpu(&self, s: Span) -> u64 {
        self.chunks[s.chunk].gpu + s.offset
    }

    fn free(&self) -> u64 {
        self.chunks.iter().flat_map(|c| c.free.values()).sum()
    }
}

/// What a bottom level's last build or update was made from, as title
/// memory tells it: the title's geometries as given, the title memory the
/// CPU read for them (`spans`: packed vertices and their block, indices)
/// and the title memory the card read from its own copy (`card`: format 6
/// vertices, transforms), each by its hash at the record, as few ranges as
/// they make ([`near_ranges`]: a meshlet buffer's header, table and indices
/// are one, and so are a structure's geometries where they lie side by
/// side). Taken only for a structure that may be updated and only where
/// the card never wrote that memory on its side (`Backend::card_written`):
/// its copy then holds what title memory held when the list was submitted.
/// `seen` says so once the list was submitted ([`HELD`]: everything read
/// again there held the same bytes, [`Check::beside`]; the submission sets
/// it, any thread reads it): the structure on the card is a build of
/// exactly these bytes, and a refit that reads the same bytes again would
/// leave it as it is ([`Planner::unchanged`]).
#[derive(Clone, Debug)]
struct Stamp {
    geometries: Vec<TitleGeometry>,
    spans: Vec<Region>,
    card: Vec<Region>,
    seen: Arc<AtomicU8>,
}

/// Ranges a [`Stamp`] reads as one where they lie this close: fewer reads
/// and fewer looks for shaders' writes, a few bytes more hashed.
const SPAN_GAP: u64 = 64;

/// `ranges` (address, length) in address order, those that overlap or lie
/// at most [`SPAN_GAP`] bytes apart as one while that stays under
/// [`MOST_READ`]. (What lies between two of them is on a page one of them
/// is on.)
fn near_ranges(mut ranges: Vec<(u64, u64)>) -> Vec<(u64, u64)> {
    ranges.sort_unstable();
    let mut out: Vec<(u64, u64)> = Vec::with_capacity(ranges.len());
    for (address, len) in ranges {
        match out.last_mut() {
            Some((at, n)) if address <= *at + *n + SPAN_GAP && (address + len).max(*at + *n) - *at <= MOST_READ => {
                *n = (address + len).max(*at + *n) - *at;
            }
            _ => out.push((address, len)),
        }
    }
    out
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
    /// A top level's [`instance_shape`].
    shape: (u32, u64),
    /// What its last build or update read, if title memory tells
    /// ([`Stamp`]; none for a top level).
    stamp: Option<Stamp>,
    /// Refits of it (or of what its address named before it) left out and
    /// found wrong at their submission ([`Check::skipped`]): after one, a
    /// refit is left out only against a stamp confirmed already; after
    /// two, none is.
    doubts: u8,
    /// A bottom level's geometries as geometry records hold them
    /// ([`record`]; with [`Planner::georecord`]).
    sources: Option<Arc<[victory_shader::georecord::Geometry]>>,
    /// A top level's geometry record ([`record`]).
    record: Option<record::RecordAt>,
    /// With [`Planner::aside_cap`], a bottom level's [`Kind`] bits: what
    /// may change it other than a build the planner sees, and whether it
    /// is a compacted copy (0 without the switch).
    kind: u8,
    /// With [`Planner::aside_cap`], a bottom level that nothing but a build
    /// of the title's changes ([`Kind::DYNAMIC`] none of it): every byte of
    /// title memory its last build was made from, by hash (the CPU's reads
    /// of it, its vertices the card read in place, its transforms). What
    /// proves it is still the title's structure when it is brought back
    /// ([`Planner::bring_back`]). None otherwise.
    proof: Option<Arc<[Region]>>,
}

impl Structure {
    fn updatable(&self) -> bool {
        self.signature.flags & ALLOW_UPDATE != 0
    }
}

/// [`Structure::kind`]'s bits, with `VICTORY_HOST_RT_REBUILD`.
struct Kind;

impl Kind {
    /// Built to take updates: the title refits it (its skinned peds and
    /// props, every frame), from what it is on the card at the time.
    const UPDATABLE: u8 = 1;
    /// Vertices or transforms the card writes (the title's skinning
    /// passes), read in place by its build.
    const CARD_WRITTEN: u8 = 2;
    /// Indices taken on the card by our skinned pass
    /// (`VICTORY_HOST_RT_SKINNED`, [`CardIndices`]).
    const CARD_INDICES: u8 = 4;
    /// Some title memory it was built from could not be read on the CPU:
    /// nothing proves it again.
    const UNREAD: u8 = 8;
    /// A compacted copy.
    const COMPACTED: u8 = 16;
    /// What keeps a bottom level from being set aside: something else than
    /// a build the planner sees may change it, or nothing proves it.
    const DYNAMIC: u8 = Self::UPDATABLE | Self::CARD_WRITTEN | Self::CARD_INDICES | Self::UNREAD;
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
    /// Refits left out: nothing they read changed since the structure's
    /// last build ([`Planner::unchanged`]); their geometries (not unpacked,
    /// nothing uploaded); the refits looked at and found to read other
    /// bytes than the last build (recorded, with the others); the title
    /// memory read to tell, and for the stamps, and the time it took.
    pub(crate) refit_skipped: u64,
    /// Of them, those left out before their structure's last build was
    /// confirmed (its list not submitted yet): their own check asks for it.
    pub(crate) skipped_ahead: u64,
    pub(crate) skipped_geometries: u64,
    pub(crate) refit_moved: u64,
    /// Refits of the geometries their structure was built from, recorded
    /// as that build is not to be gone by: its reads found other at its
    /// list's submission, the structure doubtful or its list reset, or a
    /// refit of it left out before was wrong ([`Structure::doubts`]).
    pub(crate) refit_unsure: u64,
    pub(crate) stamp_read: u64,
    pub(crate) stamp_us: u64,
    /// Updatable bottom levels built or updated with no stamp, by why: the
    /// card wrote title memory they read on its side, or a page of it was
    /// not there.
    pub(crate) unstamped_written: u64,
    pub(crate) unstamped_unreadable: u64,
    /// Refits left out whose check at their list's submission failed (the
    /// structure doubtful until its next build), and stamps confirmed
    /// there.
    pub(crate) skips_late: u64,
    pub(crate) stamps_held: u64,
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
    /// What [`Planner::shed`] gave up ([`SHED_KINDS`]: a previous top
    /// level, one that waited, the newest), of the newest those of an
    /// address a dispatch asked for within [`PREVIOUS_FRAMES`], the
    /// structures let go of as only they kept them, and the top levels that
    /// left invalid (named or about to be given); and the sheds that gave
    /// up nothing as all were spared ([`Planner::spare`]).
    pub(crate) shed_by: [u64; 3],
    pub(crate) shed_asked: u64,
    pub(crate) shed_freed: u64,
    pub(crate) shed_invalidated: u64,
    pub(crate) spared: u64,
    /// Previous top levels given past [`PREVIOUS_FRAMES`] ([`Taken::Stretched`]).
    pub(crate) stretched: u64,
    /// Previous top levels not given: the title's newest build at the
    /// address orders its instances otherwise ([`Miss::Shifted`]).
    pub(crate) shifted: u64,
    /// Binds left to their list's submission ([`Taken::Deferred`]), the
    /// stand-ins made for them and their bytes, and binds that found no
    /// room for one (given as at the record).
    pub(crate) deferred: u64,
    /// Of `deferred`: binds whose top level named there was submitted (it
    /// would have been given at the record) but built in an earlier frame
    /// than the dispatch's, left to the submission for the frame's own
    /// build ([`AtSubmission::Frame`]).
    pub(crate) deferred_earlier: u64,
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
    /// Top levels kept past the next build at their address while their
    /// own builds were not submitted ([`Planner::waits`]); of them, those
    /// that became the address's previous top level once submitted; and
    /// those given up, by why ([`WAIT_GONE`]).
    pub(crate) wait_kept: u64,
    pub(crate) wait_promoted: u64,
    pub(crate) wait_gone: [u64; WAIT_GONE.len()],
    /// Binds at their list's submission given the address's newest
    /// submitted top level where the one named there was not given
    /// (counted in `own` or `previous` too); of them, those for which it is
    /// the build of their record, named there no more; and its age then,
    /// in frames since its build: the sum and the most.
    pub(crate) fell_back: u64,
    pub(crate) fell_back_own: u64,
    pub(crate) fell_back_age: u64,
    pub(crate) fell_back_oldest: u64,
    /// Binds given at their list's submission the build of the dispatch's
    /// own frame recorded after it ([`AtSubmission::Frame`], counted in
    /// `newer` too); of them, those for which it was the address's newest
    /// submitted top level and not the one named there (in `fell_back`
    /// too), and those of a program that reads which instance it hit whose
    /// build orders its instances otherwise than the one at the record
    /// (given none before).
    pub(crate) frames_own: u64,
    pub(crate) frames_own_fell_back: u64,
    pub(crate) frames_own_shifted: u64,
    /// Of `none`: by why ([`Miss`], in its order); and of those ordered
    /// otherwise, the binds whose own build was still on a list not
    /// submitted ([`Resolved::later`]: the title's build comes after the
    /// tracer in submission order, and only a top level of another frame
    /// could be given).
    pub(crate) none_by: [u64; MISSES.len()],
    pub(crate) shifted_later: u64,
    /// Of the binds given none at their submission as a top level orders
    /// its instances otherwise than the build at the record: by how
    /// ([`SHIFTS`]).
    pub(crate) shifted_by: [u64; SHIFTS.len()],
    /// Per spliced view (`victory_shader::splice::VIEWS`, as `Fill::view`)
    /// whose address a dispatch asked for: the top levels built there,
    /// those of them empty, and their instances: all, those given a host
    /// bottom level, those masked out as none was (or it was doubtful) and
    /// those with a null address ([`Planner::remap`]). A view whose builds
    /// give no instance a host bottom level commits no hit.
    pub(crate) views: [[u64; VIEW_TOP_KINDS]; SPLICED_VIEWS],
    /// Per spliced view, what the top levels built at its address hold
    /// ([`ViewShape`]): to tell a view that commits no hit because the
    /// title gives it next to nothing from one whose structure is whole.
    pub(crate) shapes: [ViewShape; SPLICED_VIEWS],
    /// `VICTORY_HOST_RT_SKINNED=1` ([`CardIndices`]): geometries whose
    /// indices the card writes, built from its copy, their triangles, and
    /// the bottom levels so built (of them refits built anew: the card's
    /// indices are not compared); geometries whose indices the card writes
    /// read on the CPU as before: no pass on this host, or past what one
    /// pass takes; and geometries whose packed vertices (16) or meshlet
    /// indices (53) the card writes, read on the CPU as before (no pass of
    /// ours unpacks them on the card).
    pub(crate) card_geometries: u64,
    pub(crate) card_triangles: u64,
    pub(crate) card_built: u64,
    pub(crate) card_rebuilt: u64,
    pub(crate) card_cpu: u64,
    pub(crate) card_other: u64,
    /// Bottom levels compacted ([`Planner::compact`]): copies that took
    /// their source's place and the bytes they saved; copies recorded and
    /// not in place yet are counted by the line; builds that asked for a
    /// compacted size; sizes read that save too little; copies that found
    /// no range (counted once each); compactions given up as their source
    /// was built again, let go of or doubted first, or their list was
    /// discarded; builds that found no slot for their size.
    pub(crate) compacted: u64,
    pub(crate) compact_saved: u64,
    pub(crate) compact_asked: u64,
    pub(crate) compact_small: u64,
    pub(crate) compact_no_room: u64,
    pub(crate) compact_gone: u64,
    pub(crate) compact_no_slot: u64,
    /// Ranges let go of given back earlier than [`KEEP_FRAMES`] after it as
    /// their last use was that old ([`Planner::tidy`]), and their bytes.
    pub(crate) early: u64,
    pub(crate) early_bytes: u64,
    /// Bottom levels evicted by their age at the cap
    /// ([`Planner::evict_unused`]), their bytes, and the builds given room
    /// by it.
    pub(crate) aged_out: u64,
    pub(crate) aged_out_bytes: u64,
    pub(crate) aged_out_spared: u64,
    /// [`Planner::aside_cap`]: bottom levels evicted by their age set aside
    /// (cloned into aside memory) and their bytes; evicted and not set
    /// aside: aside memory had no room, or the structure was not one to
    /// clone (not valid, or its last build's list was discarded).
    pub(crate) set_aside: u64,
    /// Instances given mask 0 by [`Planner::hide_card`].
    pub(crate) hidden: u64,
    pub(crate) set_aside_bytes: u64,
    pub(crate) aside_no_room: u64,
    pub(crate) aside_unfit: u64,
    /// Set aside and let go of: the oldest, for room in aside memory (one
    /// let go of only where that makes a range of the room asked for); as
    /// the title built at (or refused a build at) every address that
    /// named them; as their clone's list was discarded (their addresses
    /// name nothing, "evicted", until the title builds there again).
    pub(crate) aside_dropped: u64,
    pub(crate) aside_replaced: u64,
    pub(crate) aside_lost: u64,
    /// Brought back into the pool (a clone of the clone) as a top level
    /// named them, counted once that list is submitted; left for a later
    /// one as their clone's list was not submitted yet; not brought back
    /// as the pool had no room (free, a new buffer under the cap, or
    /// bottom levels evicted by their age; never a top level shed: not a
    /// refused build, counted apart from the refusals at the cap and the
    /// cap's other counts).
    pub(crate) brought_back: u64,
    pub(crate) back_waiting: u64,
    pub(crate) back_no_room: u64,
    /// Brought back on a list discarded (reset without a submission): set
    /// aside again, named by its addresses as before
    /// ([`Planner::settle_bringing`]).
    pub(crate) back_undone: u64,
    /// Evicted and not set aside as something else than a build the
    /// planner sees may change them ([`Kind::DYNAMIC`]): built to take
    /// updates (the title refits them), vertices or transforms the card
    /// writes, indices our skinned pass takes, title memory not all read.
    pub(crate) aside_dynamic: [u64; 4],
    /// Of those brought back, compacted copies; set aside and not brought
    /// back as the title memory they were built from holds other bytes now
    /// (or the card writes it), let go of; the bytes read to tell, and the
    /// time; the bytes read at builds for their proof ([`Planner::kind_of`]).
    pub(crate) back_compacted: u64,
    pub(crate) back_changed: u64,
    pub(crate) back_proof_read: u64,
    pub(crate) back_proof_us: u64,
    pub(crate) proof_read: u64,
    /// Geometry records ([`record`]).
    pub(crate) records: record::RecordCounts,
}

/// What the top levels built at a spliced view's address held, over a
/// window ([`Counters::shapes`], from the title's instance descs before
/// they are remapped): the triangles of the bottom levels their instances
/// were given (counted once an instance), the instance masks and flags
/// seen (or'd; and the masks and'd), and the box of the instances'
/// translations (min, max: the fourth column of their transforms, to the
/// nearest whole unit).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct ViewShape {
    pub(crate) triangles: u64,
    pub(crate) masks: u8,
    pub(crate) masks_all: u8,
    pub(crate) flags: u8,
    pub(crate) lo: [i32; 3],
    pub(crate) hi: [i32; 3],
    pub(crate) any: bool,
    /// Its instances, and of them those of [`ViewShape::card`]'s kind.
    pub(crate) instances: u64,
    /// The instances whose bottom level the card changes between the
    /// title's builds ([`Kind::CARD_WRITTEN`] or [`Kind::CARD_INDICES`]:
    /// the skinned peds and the hair; known only with
    /// `VICTORY_HOST_RT_REBUILD`, which sorts bottom levels by kind), their
    /// triangles, and their masks or'd and and'd (0 for none).
    pub(crate) card: u64,
    pub(crate) card_triangles: u64,
    pub(crate) card_masks: u8,
    pub(crate) card_masks_all: u8,
    /// The instances no ray of the probe tracer's near loops
    /// ([`PROBE_NEAR_MASK`]) and of the irradiance cache gather
    /// ([`CACHE_GATHER_MASK`]) can hit, by their mask; and of them those of
    /// [`ViewShape::card`]'s kind.
    pub(crate) unseen: [u64; 2],
    pub(crate) card_unseen: [u64; 2],
}

/// The instance mask of the probe tracer's near loops L1-L3
/// (`victory_shader`'s `emit/hosted.rs` `NEAR_MASK`: 0xc5c, 0x1ad4, 0x2684
/// of f22a76fcb967ee59).
const PROBE_NEAR_MASK: u8 = 0xda;
/// The instance mask of the irradiance cache gather's loops but its far
/// field's (`victory_shader::splice::IC_GATHER_REGISTERS`).
const CACHE_GATHER_MASK: u8 = 0x58;

impl ViewShape {
    fn add(&mut self, other: &ViewShape) {
        if !other.any {
            return;
        }
        if !self.any {
            *self = *other;
            return;
        }
        self.triangles += other.triangles;
        self.masks |= other.masks;
        self.masks_all &= other.masks_all;
        self.flags |= other.flags;
        for k in 0..3 {
            self.lo[k] = self.lo[k].min(other.lo[k]);
            self.hi[k] = self.hi[k].max(other.hi[k]);
        }
        self.instances += other.instances;
        if other.card != 0 {
            self.card_masks_all = if self.card == 0 { other.card_masks_all } else { self.card_masks_all & other.card_masks_all };
        }
        self.card += other.card;
        self.card_triangles += other.card_triangles;
        self.card_masks |= other.card_masks;
        for k in 0..2 {
            self.unseen[k] += other.unseen[k];
            self.card_unseen[k] += other.card_unseen[k];
        }
    }
}

/// The instance flags' byte of a desc.
const INSTANCE_FLAGS: usize = 55;

/// The spliced programs' views, and what [`Counters::views`] counts of
/// each.
const SPLICED_VIEWS: usize = victory_shader::splice::VIEWS as usize;
const _: () = assert!(SPLICED_VIEWS <= u64::BITS as usize, "Planner::views holds a bit per spliced view");
const VIEW_TOP_KINDS: usize = 6;
/// The spliced views' names on the "host rt:" line, by view (a name for
/// each of [`SPLICED_VIEWS`]: `victory_shader::splice::PROGRAMS` in turn).
const VIEW_NAMES: [&str; SPLICED_VIEWS] = [
    "t356 near",
    "t355 field",
    "t357 far",
    "shadow t356",
    "shadow t355",
    "gather t356",
    "gather t355",
    "gather t357",
    "primary gather t356",
    "primary gather t355",
    "primary gather t357",
    "alpha gather t356",
    "alpha gather t355",
    "reflect shadows t355",
    "reflect shadows t354",
    "lamp shadows t353",
    "laser t354",
    "sun t356",
    "sun t355",
    // (views 19-23: programs spliced on other branches,
    // `victory_shader::splice::VIEWS_ELSEWHERE`)
    "none 19",
    "none 20",
    "none 21",
    "none 22",
    "none 23",
    "walks upsample t356",
    "walks upsample t355",
    "walks leak t357",
    "walks leak t356",
    "walks leak t355",
    "walks leakup t357",
    "walks leakup t356",
    "walks leakup t355",
];

/// [`Counters::unknown_by`]: after the refusals, let go of at the cap,
/// never built here.
const EVICTED: usize = REFUSALS.len();
const NEVER_SEEN: usize = REFUSALS.len() + 1;
const GONE_KINDS: usize = REFUSALS.len() + 2;

/// [`Counters::wait_gone`]: found invalid or discarded; a third build at
/// the address before its own were submitted ([`WAIT_MOST`]); too old to be
/// a previous top level; given up at the cap ([`Planner::shed`]); a newer
/// build of the address submitted first.
const WAIT_GONE: [&str; 5] = ["invalid or discarded", "a third build there first", "too old", "at the cap", "a newer one submitted first"];
const WAIT_INVALID: usize = 0;
const WAIT_MANY: usize = 1;
const WAIT_OLD: usize = 2;
const WAIT_CAP: usize = 3;
const WAIT_PASSED: usize = 4;

/// [`Counters::none_by`], in [`Miss`]'s order.
const MISSES: [&str; 5] = ["never built", "not submitted", "retired", "invalid", "ordered otherwise"];

/// [`Counters::shifted_by`] ([`Planner::shift_kind`]): another number of
/// instances; as many, an id or a contribution other; ids and contributions
/// alike in order, bottom levels' addresses alone other; no build at the
/// record to tell by.
const SHIFTS: [&str; 4] = ["instance count", "an id or contribution", "bottom levels' addresses alone", "no build at the record"];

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

/// A bottom level built to be compacted ([`Planner::compact`]): its id,
/// the build, its range and the slot the card writes its compacted size
/// to after the build (on the list of `mark`); the size once read.
struct Compaction {
    id: u64,
    build: u64,
    span: Span,
    slot: u32,
    mark: Arc<Mark>,
    size: Option<u64>,
    /// Counted as finding no range already.
    no_room: bool,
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
    /// Per address a dispatch asked for, the top levels that were its
    /// newest ([`Planner::fresh`]) when the title built the next one there,
    /// their own builds or their bottom levels' not all submitted yet
    /// (oldest first, at most [`WAIT_MOST`]): kept as they were, as `fresh`
    /// keeps the newest, each newer than the address's previous top level.
    /// The newest of them all submitted becomes the previous one
    /// ([`Planner::promote`]); the others go when found invalid or
    /// discarded, passed by a newer one submitted, or too old to be given.
    /// Empty with [`Planner::strict`].
    waits: HashMap<u64, Vec<Good>>,
    /// [`strict`]: nothing waits (a top level passed by the next build at
    /// its address before its own was submitted is let go of at once), and
    /// a bind is given the build of its record only while the address
    /// names it.
    pub(crate) strict: bool,
    /// [`record_order`]: a dispatch's own top level is the one named at its
    /// record whatever frame it was built in; none is left to the
    /// submission for its frame's build, and [`AtSubmission::Frame`] is
    /// not given.
    pub(crate) record_order: bool,
    /// [`spare`]: at the cap, [`Planner::shed`] spares the newest top level
    /// and those that wait at an address a dispatch asked for within
    /// [`PREVIOUS_FRAMES`], as it spares the previous one there.
    pub(crate) spare: bool,
    /// Title addresses whose top level may become their previous one once
    /// its builds are submitted ([`Planner::promote`]).
    pending: HashSet<u64>,
    /// Title addresses a dispatch asked a top level for ([`Planner::bind`]),
    /// and the last frame it did: only they get a previous top level (what
    /// no spliced dispatch traces needs none).
    asked: HashMap<u64, u64>,
    /// The spliced views (bits by `Fill::view`) that asked for each
    /// address ([`Counters::views`]): a bit for each of [`SPLICED_VIEWS`]
    /// (64 at most; it was a byte while the views were 8).
    views: HashMap<u64, u64>,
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
    /// [`refit_skip`]: a refit that reads nothing changed since its
    /// structure's last build is left out ([`Planner::unchanged`]). Off as
    /// made: every refit is recorded.
    pub(crate) skip_refits: bool,
    /// The lists' build scratch buffers alive (for the line), and whether
    /// the lists share one ([`scratch_shared`]).
    pub(crate) scratch_buffers: u64,
    pub(crate) scratch_shared: bool,
    /// [`skinned`]: a bottom level's R16 or R32 indices in memory the card
    /// writes are taken from the card's copy by a pass of ours
    /// ([`CardIndices`]), not read on the CPU and doubted at the
    /// submission. Off as made: read on the CPU, as before.
    pub(crate) skinned: bool,
    /// What the card counted of the passes so far: triangles written with
    /// no area for an index at or past the vertex count (set by the device
    /// before each line).
    pub(crate) card_past: u64,
    /// Card index geometries planned: each one's key is its own, so an
    /// update never takes another's indices for its own.
    card_keys: u64,
    /// [`compact`]: a bottom level the title builds without ALLOW_UPDATE
    /// into memory of its own is built to be compacted, its compacted size
    /// written by the card after the build; once that list has run, a
    /// compacting copy into a range of that size is recorded at the start
    /// of the next batch ([`Planner::compact_ready`]), and once the copy's
    /// list is submitted the copy takes the source's names
    /// ([`Planner::switch_copies`]): only top levels planned after that
    /// name it, and they run after it (one queue). The source is let go of
    /// then, as any structure: held by the copy's list until it is reset,
    /// by tracing lists and previous top levels while they hold it, and
    /// [`KEEP_FRAMES`] at least. Off as made.
    pub(crate) compact: bool,
    compactions: Vec<Compaction>,
    /// Copies recorded and not in place yet: the copy's id, the source's id
    /// and build.
    copies: Vec<(u64, u64, u64)>,
    /// Slots free for compacted sizes, and how many were handed out.
    slots: Vec<u32>,
    slots_made: u32,
    /// The frame and the bytes (as built) copied compacted in it
    /// ([`COMPACT_FRAME_BYTES`]).
    compact_frame: (u64, u64),
    /// [`tidy`]: the pool hands out best fit ([`Pool::best`]) and a range
    /// let go of is dated by its structure's last use
    /// ([`Planner::retire`]). Off as made.
    pub(crate) tidy: bool,
    /// [`evict_after`]: at the cap, bottom levels no top level named for
    /// this many frames go before a build is refused
    /// ([`Planner::evict_unused`]). None as made.
    pub(crate) evict_after: Option<u64>,
    /// [`rebuild`]: the most bytes of aside memory, apart from the pool
    /// and its cap. A bottom level evicted by its age at the cap
    /// ([`Planner::evict_unused`]) is set aside first ([`Aside`]: a clone
    /// run once, in its list's prelude at that list's first submission,
    /// before anything of the list: [`Batch::aside`]), the oldest set
    /// aside going for room; when a top level of the title names one of
    /// its addresses again (the title builds a structure once and names it
    /// as long as it keeps it, so that address named nothing until the
    /// title built there again, and rays went through it), it is brought
    /// back into the pool before that top level ([`Planner::bring_back`]):
    /// the very structure, cloned twice, nothing built from title memory.
    /// Only a bottom level that nothing but a build of the title's changes
    /// ([`Kind::DYNAMIC`] none of it), and only while the title memory it
    /// was built from holds the same bytes ([`Structure::proof`],
    /// [`Planner::proven`]). None as made: nothing is set aside, as before.
    pub(crate) aside_cap: Option<u64>,
    /// `VICTORY_HOST_RT_HIDE=card` (diagnostic, off): instances whose bottom
    /// level the card changes ([`Kind::CARD_WRITTEN`], [`Kind::CARD_INDICES`]:
    /// the skinned peds and the hair; known with [`Planner::aside_cap`]) are
    /// given mask 0, so no ray of any spliced tracer hits them: what the
    /// characters give the traced light, by its absence.
    pub(crate) hide_card: bool,
    aside: Pool,
    /// The bottom levels set aside, by their own ids, and the title
    /// addresses that name them.
    asides: HashMap<u64, Aside>,
    aside_names: HashMap<u64, u64>,
    /// Ranges of aside memory let go of that no bring-back reads, with the
    /// mark of the list whose prelude clones into them (once, at its first
    /// submission: [`Batch::aside`]): free once that list is submitted
    /// (any list given the range is recorded after that, so submitted
    /// after it, and runs after it on the one queue) or discarded (the
    /// clone never runs).
    aside_held: Vec<(Span, Arc<Mark>)>,
    /// Ranges of aside memory a bring-back read ([`Batch::back`]: in the
    /// list's own steps, which run again at every submission of it until
    /// its reset), as the pool's `held`: the frame, the range, and the id
    /// of the structure brought back, which that list holds until it is
    /// reset ([`Hold`]): free [`KEEP_FRAMES`] on and once no list holds it.
    aside_read: Vec<(u64, Span, u64)>,
    /// Bottom levels set aside being brought back on lists not submitted
    /// yet ([`Planner::settle_bringing`]).
    bringing: Vec<Bringing>,
    /// Ranges of the pool that the clone of a bottom level set aside,
    /// recorded under the mark, reads (in that list's prelude, once, at its
    /// first submission): not given out (on another list, which may be
    /// submitted first) until that list is submitted or discarded.
    unread: Vec<(Span, Arc<Mark>)>,
    /// While a batch is planned: its list's mark, the clones setting
    /// bottom levels aside it records first (in its prelude), and the pool
    /// ranges they read (a build of the batch may take them: the prelude
    /// runs before the list, once).
    planning: Option<Arc<Mark>>,
    setting_aside: Vec<CompactCopy>,
    reading: Vec<Span>,
    /// [`georecord`]: each top level built gets a geometry record
    /// ([`record`]). Off as made.
    pub(crate) georecord: bool,
    /// Record memory, and records let go of (as `held`: since when, the
    /// record, its top level), each kept whole until its range is free
    /// again: a list that bound it before it was let go of may still read
    /// it, so late transforms go into it too ([`Planner::transforms_late`]).
    records: Pool,
    records_held: Vec<(u64, record::RecordAt, u64)>,
    /// Device memory of stand-in records ([`record::RecordFill`]), counted
    /// under the cap with the structures'.
    stand_in_records: u64,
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
            waits: HashMap::new(),
            strict: false,
            record_order: false,
            spare: false,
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
            skip_refits: false,
            scratch_buffers: 0,
            scratch_shared: false,
            skinned: false,
            card_past: 0,
            card_keys: 0,
            compact: false,
            compactions: Vec::new(),
            copies: Vec::new(),
            slots: Vec::new(),
            slots_made: 0,
            compact_frame: (0, 0),
            tidy: false,
            evict_after: None,
            aside_cap: None,
            hide_card: false,
            aside: Pool { best: true, ..Pool::default() },
            asides: HashMap::new(),
            aside_names: HashMap::new(),
            aside_held: Vec::new(),
            aside_read: Vec::new(),
            bringing: Vec::new(),
            unread: Vec::new(),
            planning: None,
            setting_aside: Vec::new(),
            reading: Vec::new(),
            georecord: false,
            records: Pool::default(),
            records_held: Vec::new(),
            stand_in_records: 0,
        }
    }

    /// [`Planner::tidy`] on or off.
    pub(crate) fn set_tidy(&mut self, on: bool) {
        self.tidy = on;
        self.pool.best = on;
        self.records.best = on;
    }

    /// Uploads that may still be read: those of the last [`KEEP_FRAMES`].
    fn staged(&self) -> u64 {
        self.staged.iter().map(|&(_, n)| n).sum()
    }

    /// Room past what is made, under the cap.
    fn headroom(&self) -> u64 {
        self.cap.saturating_sub(self.pool.made + self.records.made + self.stand_in_records + self.scratch + self.staged())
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
        self.switch_copies();
        if !self.bringing.is_empty() {
            self.settle_bringing();
        }
        self.give_held();
        self.staged.retain(|&(f, _)| f + KEEP_FRAMES > now);
        self.promote();
        self.age();
    }

    /// Ranges let go of [`KEEP_FRAMES`] frames ago or more that no list
    /// that traces their structure holds are free again, record memory's
    /// ([`Planner::release_records`]) by the same rule.
    fn give_held(&mut self) {
        let (pins, now) = (&self.pins, self.now);
        let (done, kept) = std::mem::take(&mut self.held)
            .into_iter()
            .partition(|&(f, _, id)| f + KEEP_FRAMES <= now && !pins.contains_key(&id));
        self.held = kept;
        for (_, s, _) in done {
            self.pool.give(s);
        }
        self.release_records(now);
        self.give_read();
    }

    /// Pool ranges a clone setting a bottom level aside reads
    /// ([`Planner::unread`]), and aside memory let go of
    /// ([`Planner::aside_held`]), whose list was submitted or discarded,
    /// are free again: those clones run once, in that list's prelude at its
    /// first submission ([`Batch::aside`]), never again however often the
    /// list runs. Aside memory a bring-back read ([`Planner::aside_read`]:
    /// in the list's own steps, which run again with the list) only as the
    /// pool's ranges let go of are: [`KEEP_FRAMES`] on, once the list that
    /// holds the structure brought back is reset.
    fn give_read(&mut self) {
        let recorded = |(_, m): &(Span, Arc<Mark>)| m.state() == RECORDED;
        if !self.unread.is_empty() {
            let (keep, done): (Vec<_>, Vec<_>) = std::mem::take(&mut self.unread).into_iter().partition(recorded);
            self.unread = keep;
            for (s, _) in done {
                self.pool.give(s);
            }
        }
        if !self.aside_held.is_empty() {
            let (keep, done): (Vec<_>, Vec<_>) = std::mem::take(&mut self.aside_held).into_iter().partition(recorded);
            self.aside_held = keep;
            for (s, _) in done {
                self.aside.give(s);
            }
        }
        if !self.aside_read.is_empty() {
            let (pins, now) = (&self.pins, self.now);
            let (done, keep): (Vec<_>, Vec<_>) = std::mem::take(&mut self.aside_read)
                .into_iter()
                .partition(|&(f, _, id)| f + KEEP_FRAMES <= now && !pins.contains_key(&id));
            self.aside_read = keep;
            for (_, s, _) in done {
                self.aside.give(s);
            }
        }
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
        let keepable = |g: &Good| self.keepable(g);
        let old: Vec<(u64, u64)> =
            self.waits.iter().flat_map(|(&a, q)| q.iter().filter(|g| !keepable(g)).map(move |g| (a, g.id))).collect();
        for (address, id) in old {
            self.drop_wait(address, id, WAIT_OLD);
        }
        self.drop_stale_stand_ins();
    }

    /// The top level `id` waits at `address` no more, for `why`
    /// ([`WAIT_GONE`]): what it kept and nothing names goes.
    fn drop_wait(&mut self, address: u64, id: u64, why: usize) {
        let Some(queue) = self.waits.get_mut(&address) else {
            return;
        };
        let Some(at) = queue.iter().position(|g| g.id == id) else {
            return;
        };
        let gone = queue.remove(at);
        if queue.is_empty() {
            self.waits.remove(&address);
        }
        self.window.wait_gone[why] += 1;
        self.unkeep(&gone.ids);
    }

    /// The title built another top level at `address`: `old`, the newest
    /// there until now ([`Planner::fresh`]), was not all submitted yet (it
    /// would be the previous one). It waits, kept as it was
    /// ([`Planner::waits`]), if it may still become the previous one: valid,
    /// on no list reset without a submission, newer than the previous one
    /// the address has; the oldest waiting past [`WAIT_MOST`] goes. With
    /// [`Planner::strict`], or else, it is kept no longer (as before).
    fn passed(&mut self, address: u64, old: Good) {
        let may = !self.strict
            && self.structures.get(&old.id).is_some_and(|s| s.top && s.valid && s.mark.state() != DISCARDED)
            && self.goods.get(&address).is_none_or(|g| g.id < old.id)
            && self.waits.get(&address).is_none_or(|q| q.iter().all(|g| g.id < old.id));
        if !may {
            self.unkeep(&old.ids);
            return;
        }
        let queue = self.waits.entry(address).or_default();
        queue.push(old);
        let over = (queue.len() > WAIT_MOST).then(|| queue[0].id);
        self.window.wait_kept += 1;
        if let Some(oldest) = over {
            self.drop_wait(address, oldest, WAIT_MANY);
        }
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
    /// Then those that wait ([`Planner::promote_waiting`]): an address's
    /// previous top level is the newest built there whose builds are all
    /// submitted, whatever the address names by now.
    fn promote(&mut self) {
        self.promote_named();
        self.promote_waiting();
    }

    /// Of the top levels that wait at each address ([`Planner::waits`]),
    /// the newest whose builds and its bottom levels' were all submitted
    /// (and none found doubtful there: the marks are read before the
    /// submissions' reports are taken, as in [`Planner::promote`]) becomes
    /// the address's previous top level, unless that one is newer already;
    /// the previous one before it is given up. Those found invalid or
    /// discarded, and those older than the address's previous top level,
    /// wait no more.
    fn promote_waiting(&mut self) {
        if self.waits.is_empty() {
            return;
        }
        let structures = &self.structures;
        let submitted = |g: &Good| {
            g.ids.iter().all(|i| structures.get(i).is_some_and(|s| s.mark.state() == SUBMITTED))
        };
        // Per address, newest first.
        let mut ready: Vec<(u64, u64)> = Vec::new();
        for (&address, queue) in &self.waits {
            ready.extend(queue.iter().rev().filter(|g| submitted(g)).map(|g| (address, g.id)));
        }
        self.drain();
        let mut done = HashSet::new();
        for (address, id) in ready {
            if done.contains(&address) {
                continue;
            }
            let Some(g) = self.waits.get(&address).and_then(|q| q.iter().find(|g| g.id == id)) else {
                continue;
            };
            if !self.all_submitted(&g.ids) || self.goods.get(&address).is_some_and(|good| good.id >= id) {
                continue;
            }
            // Its keep passes to the previous top level it now is.
            let queue = self.waits.get_mut(&address).unwrap();
            let at = queue.iter().position(|g| g.id == id).unwrap();
            let g = queue.remove(at);
            let since = self.now;
            if let Some(old) = self.goods.insert(address, Good { id, ids: g.ids, since }) {
                self.unkeep(&old.ids);
            }
            self.window.promoted += 1;
            self.window.wait_promoted += 1;
            done.insert(address);
        }
        let mut gone = Vec::new();
        for (&address, queue) in &self.waits {
            let good = self.goods.get(&address).map(|g| g.id);
            for g in queue {
                let whole = self.structures.get(&g.id).is_some_and(|s| s.valid && s.mark.state() != DISCARDED);
                if !whole {
                    gone.push((address, g.id, WAIT_INVALID));
                } else if good.is_some_and(|good| good > g.id) {
                    gone.push((address, g.id, WAIT_PASSED));
                }
            }
        }
        for (address, id, why) in gone {
            self.drop_wait(address, id, why);
        }
        self.waits.retain(|_, q| !q.is_empty());
    }

    /// [`Planner::promote`] for the top levels the addresses name.
    fn promote_named(&mut self) {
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
    /// (the views' own); with none, the oldest that waits to become one
    /// ([`Planner::waits`]) and keeps such structures; with none, the oldest
    /// newest one that keeps such structures. With [`Planner::spare`] the
    /// ones that wait and the newest are spared at such an address too:
    /// the newest there is the one the views' dispatches name at their
    /// record, and the one waiting the one their binds left to the
    /// submission are given there; given up, the bottom levels kept only
    /// for it go and leave it invalid, and those binds are given none
    /// (m89x, Series X, the opening and the early diner: 9-598 builds a
    /// window refused at the cap, 1-27 top levels given up, 1-22 left
    /// invalid, and every switch back to the stand-in for a probe view
    /// given none; the light the stand-in's in about half the pictures).
    /// What is given up and what that leaves invalid is counted
    /// ([`Planner::shed_line`]).
    fn shed(&mut self) {
        let (structures, asked, now, spare) = (&self.structures, &self.asked, self.now, self.spare);
        let costly = |g: &Good| g.ids.iter().any(|i| structures.get(i).is_some_and(|s| s.orphan));
        let spared = |a: &u64| asked.get(a).is_some_and(|&f| f + PREVIOUS_FRAMES >= now);
        let oldest = |m: &HashMap<u64, Good>, spare: bool| {
            m.iter()
                .filter(|(a, g)| costly(g) && !(spare && spared(a)))
                .min_by_key(|(_, g)| g.since)
                .map(|(&a, _)| a)
        };
        let waiting = self
            .waits
            .iter()
            .filter(|(a, _)| !(spare && spared(a)))
            .flat_map(|(&a, q)| q.iter().filter(|g| costly(g)).map(move |g| (g.id, a)))
            .min();
        let (live, invalidated) = (self.structures.len(), self.window.invalidated);
        if let Some(address) = oldest(&self.goods, true) {
            self.drop_good(address);
            self.window.shed_by[0] += 1;
        } else if let Some((id, address)) = waiting {
            self.drop_wait(address, id, WAIT_CAP);
            self.window.shed += 1;
            self.window.shed_by[1] += 1;
        } else if let Some(address) = oldest(&self.fresh, spare) {
            self.window.shed_asked += u64::from(spared(&address));
            self.drop_fresh(address);
            self.window.shed += 1;
            self.window.shed_by[2] += 1;
        } else {
            let spared_any = |m: &HashMap<u64, Good>| m.iter().any(|(a, g)| costly(g) && spared(a));
            let waits_spared = self.waits.iter().any(|(a, q)| spared(a) && q.iter().any(|g| costly(g)));
            if spare && (spared_any(&self.fresh) || waits_spared) {
                self.window.spared += 1;
            }
            return;
        }
        self.window.shed_freed += live.saturating_sub(self.structures.len()) as u64;
        self.window.shed_invalidated += self.window.invalidated - invalidated;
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
            if n.skipped {
                self.window.skips_late += 1;
                if let Some(s) = self.structures.get_mut(&n.id) {
                    s.doubts = s.doubts.saturating_add(1);
                }
            }
            let Some(s) = self.structures.get_mut(&n.id).filter(|s| s.builds == n.build && s.valid) else {
                continue;
            };
            s.valid = false;
            self.changed(n.id);
        }
        self.window.checks += self.sink.checks.swap(0, Ordering::Relaxed);
        self.window.checked += self.sink.bytes.swap(0, Ordering::Relaxed);
        self.window.check_us += self.sink.us.swap(0, Ordering::Relaxed);
        self.window.stamps_held += self.sink.held.swap(0, Ordering::Relaxed);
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
        // Submitted, but an earlier frame's: this frame's build there may
        // be recorded after the dispatch and submitted before its list.
        let earlier = current.is_ok() && self.frames_build() && self.named_before(address, self.now);
        if (earlier || matches!(current, Err(Miss::NotSubmitted)))
            && let Some(backend) = defer
        {
            if let Some((id, span)) = self.stand_in(backend, address, ordered) {
                *self.pins.entry(id).or_insert(0) += 1;
                self.window.deferred += 1;
                self.window.deferred_earlier += u64::from(earlier);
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

    /// Whether a dispatch's own top level may be the build recorded at its
    /// address in its frame after it ([`AtSubmission::Frame`]): not with
    /// [`record_order`] or [`strict`].
    fn frames_build(&self) -> bool {
        !self.record_order && !self.strict
    }

    /// Whether the top level named at `address` was last built in a frame
    /// before `frame`.
    fn named_before(&self, address: u64, frame: u64) -> bool {
        self.names.get(&address).and_then(|id| self.structures.get(id)).is_some_and(|s| s.top && s.built < frame)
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
    /// level named there, its previous one and those that wait to be it,
    /// and a quarter more (the title's next build may have more instances).
    fn stand_in_need(&self, address: u64) -> u64 {
        let named = self.names.get(&address).and_then(|id| self.structures.get(id)).filter(|s| s.top);
        let good = self.goods.get(&address).and_then(|g| self.structures.get(&g.id));
        let waiting = self.waits.get(&address).into_iter().flatten().filter_map(|g| self.structures.get(&g.id));
        let most = named.into_iter().chain(good).chain(waiting).map(|s| s.span.len).max().unwrap_or(0);
        (most + most / 4).max(STAND_IN_LEAST).next_multiple_of(ALIGN)
    }

    /// The build named at `address` now, for a [`Fill`] of a dispatch
    /// recorded now ([`Pending`]).
    pub(crate) fn pending(&self, address: u64) -> Option<Pending> {
        let id = *self.names.get(&address)?;
        let s = self.structures.get(&id).filter(|s| s.top)?;
        Some(Pending { id, builds: s.builds, layout: s.layout, shape: s.shape, built: s.built })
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
    ///   record ([`AtSubmission::Newer`]), or, built in the dispatch's
    ///   frame where the build at the record was an earlier frame's, as
    ///   the dispatch's own frame's build whatever its order
    ///   ([`AtSubmission::Frame`]; so too for the previous one below);
    /// - else the previous one as [`Planner::bind_for`] gives it (its
    ///   builds on lists other than `recording` too): the newest built at
    ///   the address whose builds are all submitted, whatever the address
    ///   names now ([`Planner::promote`]). It is the build named there at
    ///   the record itself when the title's next build passed that one
    ///   before it was submitted and it was submitted since: the dispatch's
    ///   own ([`AtSubmission::Own`], with [`Resolved::replaced`]; as the
    ///   previous one with [`Planner::strict`]). Any other only while it
    ///   orders its instances as the build at the record (as the title's
    ///   newest build there without one);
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
        // The build of the dispatch's own frame, recorded after it: the
        // one at the record was an earlier frame's.
        let frames = self.frames_build();
        let frames_own = |p: &Planner, id: u64| {
            frames
                && fill.pending.is_some_and(|b| b.built < fill.frame)
                && p.structures.get(&id).is_some_and(|s| s.built == fill.frame)
        };
        let own = named_ids.filter(|ids| {
            let s = &self.structures[&ids[0]];
            s.valid && s.mark.state() != DISCARDED && before(&self.structures, ids) && fits(&self.structures, ids[0])
        });
        // The newer build named there, ordered otherwise.
        let mut shifted = None;
        let own = match own {
            Some(ids) if !replaced => Some((ids, AtSubmission::Own)),
            Some(ids) if frames_own(self, ids[0]) => Some((ids, AtSubmission::Frame)),
            Some(ids) if alike(self, ids[0]) => Some((ids, AtSubmission::Newer)),
            Some(ids) => {
                shifted = Some(ids[0]);
                None
            }
            None => None,
        };
        let (ids, given) = match own {
            Some(given) => given,
            None => match self.good_ids(address, stretch) {
                Some((ids, taken)) if before(&self.structures, &ids) && fits(&self.structures, ids[0]) => {
                    // The build of the record, passed by the title's next
                    // one there and submitted since: its own frame's.
                    let same = fill.pending.is_some_and(|p| {
                        p.id == ids[0] && self.structures.get(&p.id).is_some_and(|s| s.builds == p.builds)
                    });
                    let frame = !same && frames_own(self, ids[0]);
                    if !same && !frame && !alike(self, ids[0]) {
                        self.window.shifted += 1;
                        self.window.shifted_by[self.shift_kind(fill, ids[0])] += 1;
                        return self.resolved_none(Miss::Shifted, later, replaced);
                    }
                    if taken == Taken::Stretched {
                        self.window.stretched += 1;
                    }
                    let age = self.structures.get(&ids[0]).map_or(0, |s| self.now.saturating_sub(s.built));
                    let own = same && !self.strict;
                    self.window.fell_back += 1;
                    self.window.fell_back_own += u64::from(own);
                    self.window.fell_back_age += age;
                    self.window.fell_back_oldest = self.window.fell_back_oldest.max(age);
                    self.window.frames_own_fell_back += u64::from(frame);
                    let given = match taken {
                        _ if own => AtSubmission::Own,
                        _ if frame => AtSubmission::Frame,
                        Taken::Stretched => AtSubmission::Stretched,
                        _ => AtSubmission::Previous,
                    };
                    (ids, given)
                }
                _ => {
                    let why = match named {
                        _ if shifted.is_some() => Miss::Shifted,
                        _ if unsubmitted => Miss::NotSubmitted,
                        Some(_) => Miss::Invalid,
                        None if self.tops_seen.contains(&address) => Miss::Retired,
                        None => Miss::NeverBuilt,
                    };
                    if let Some(id) = shifted {
                        self.window.shifted += 1;
                        self.window.shifted_by[self.shift_kind(fill, id)] += 1;
                    }
                    return self.resolved_none(why, later, replaced);
                }
            },
        };
        for &i in &ids {
            *self.pins.entry(i).or_insert(0) += 1;
        }
        if given == AtSubmission::Frame {
            self.window.frames_own += 1;
            self.window.frames_own_shifted += u64::from(!alike(self, ids[0]));
        }
        let now = self.now;
        let s = self.structures.get_mut(&ids[0]).unwrap();
        s.used = now;
        let source = Some(s.gpu);
        match given {
            AtSubmission::Own => self.window.own += 1,
            AtSubmission::Newer | AtSubmission::Frame => self.window.newer += 1,
            _ => self.window.previous += 1,
        }
        self.window.later += u64::from(later);
        self.window.replaced += u64::from(replaced);
        (Resolved { given, source, later, replaced }, Some(Hold { ids, sink: self.sink.clone() }))
    }

    /// How the top level `id` orders its instances otherwise than the build
    /// at `fill`'s record ([`SHIFTS`], by [`instance_shape`]): counted, to
    /// tell a list that grew or shrank from one whose bottom levels alone
    /// moved to other title addresses.
    fn shift_kind(&self, fill: &Fill, id: u64) -> usize {
        match (fill.pending, self.structures.get(&id)) {
            (Some(p), Some(s)) if p.shape.0 != s.shape.0 => 0,
            (Some(p), Some(s)) if p.shape.1 != s.shape.1 => 1,
            (Some(_), Some(_)) => 2,
            _ => 3,
        }
    }

    /// [`Planner::resolve`] gives none, for `why`.
    fn resolved_none(&mut self, why: Miss, later: bool, replaced: bool) -> (Resolved, Option<Hold>) {
        self.window.none += 1;
        self.window.none_by[why as usize] += 1;
        self.window.shifted_later += u64::from(why == Miss::Shifted && later);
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
        self.forget_aside(address);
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
        // (what the title holds there now is not what was set aside)
        self.forget_aside(address);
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
    /// With [`Planner::tidy`] the range is dated by the structure's last use
    /// ([`Structure::used`]: its last build or update, a top level naming
    /// it, a bind giving it out; tracing lists hold it besides) rather than
    /// now, once its last build's list is not pending: what was recorded
    /// with it is as old as that.
    fn retire(&mut self, id: u64) {
        let dated = self.tidy;
        self.retire_dated(id, dated);
    }

    /// [`Planner::retire`], the range dated by the structure's last use if
    /// `dated`.
    fn retire_dated(&mut self, id: u64, dated: bool) {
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
            let since = if dated && s.mark.state() != RECORDED { s.used.min(self.now) } else { self.now };
            if since + KEEP_FRAMES <= self.now {
                self.window.early += 1;
                self.window.early_bytes += s.span.len;
            }
            self.held.push((since, s.span, id));
            // Its record goes with it, dated alike: it is bound only beside
            // its top level, by a bind that holds and marks that ([`Planner::bind`]).
            if let Some(r) = s.record {
                self.records_held.push((since, r, id));
            }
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
        let found = self.room_found(backend, len, top);
        if let Err(Refusal::Cap) = found {
            if self.orphan_bytes().1 > self.orphan_budget() {
                self.shed();
            } else {
                self.window.unshed += 1;
            }
            self.evict();
        }
        found
    }

    /// [`Planner::room`] without what it does at the cap once nothing is
    /// found (top levels shed, stale structures let go of): free pool
    /// memory, a new buffer under the cap, or bottom levels evicted by
    /// their age ([`Planner::evict_unused`]); [`Refusal::Cap`] otherwise.
    /// A bottom level brought back takes room only so
    /// ([`Planner::bring_back`]): it is not a build of the title's.
    fn room_found(&mut self, backend: &mut dyn Backend, len: u64, top: bool) -> Result<Span, Refusal> {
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
        if let Some(s) = self.evict_unused(backend, len, top) {
            return Ok(s);
        }
        Err(Refusal::Cap)
    }

    /// At the cap with [`Planner::evict_after`] (`n` frames): bottom levels
    /// no top level named for `n` frames and more go, the longest unused
    /// first, until `len` bytes find a range, rather than the build being
    /// refused. Only one named at a title address, its last build's list
    /// not pending, held by no list that traces it (submitted or being
    /// recorded, [`Hold`]) and kept by no previous or newest top level
    /// ([`Planner::keeps`]), and not a compacted copy waiting to take its
    /// place: what names it then was recorded `n` frames ago or more
    /// (a top level that names it marks it used, [`Planner::remap`]), so
    /// its memory is given back at once, dated by that use ([`KEEP_FRAMES`]
    /// at least before, `n` being [`EVICT_LEAST`] at least). At most four
    /// times `len` (or a [`CHUNK`]) bytes go for one build. The top levels
    /// that hold one are left invalid, and its address names nothing
    /// ("evicted") until the title builds there again.
    /// With [`Planner::aside_cap`] one is set aside first
    /// ([`Planner::set_aside`]) while a batch is planned; what is free of
    /// the ranges those clones read is not given out until their list is
    /// submitted ([`Planner::unread`]).
    fn evict_unused(&mut self, backend: &mut dyn Backend, len: u64, top: bool) -> Option<Span> {
        let read_before = self.reading.len();
        let found = self.evict_unused_into(backend, len, top);
        if let Some(mark) = self.planning.clone() {
            for s in self.reading[read_before..].to_vec() {
                self.unread.extend(self.pool.carve(s).into_iter().map(|c| (c, mark.clone())));
            }
        }
        found
    }

    /// [`Planner::evict_unused`] but for the ranges read.
    fn evict_unused_into(&mut self, backend: &mut dyn Backend, len: u64, top: bool) -> Option<Span> {
        let n = self.evict_after?.max(EVICT_LEAST);
        let now = self.now;
        let copying: HashSet<u64> = self.copies.iter().flat_map(|&(c, s, _)| [c, s]).collect();
        let mut old: Vec<(u64, u64)> = self
            .structures
            .iter()
            .filter(|&(id, s)| {
                !s.top
                    && !s.orphan
                    && !s.names.is_empty()
                    && s.used + n <= now
                    && s.mark.state() != RECORDED
                    && !self.pins.contains_key(id)
                    && !self.keeps.contains_key(id)
                    && !copying.contains(id)
            })
            .map(|(&id, s)| (s.used, id))
            .collect();
        old.sort_unstable();
        let most = (4 * len).max(CHUNK);
        let mut freed = 0;
        for (_, id) in old {
            if freed >= most {
                break;
            }
            let s = &self.structures[&id];
            let (names, bytes) = (s.names.clone(), s.span.len);
            self.set_aside(backend, id);
            self.retire_dated(id, true);
            for a in names {
                if self.gone.len() < 1 << 17 {
                    self.gone.insert(a, EVICTED as u8);
                }
            }
            self.window.aged_out += 1;
            self.window.aged_out_bytes += bytes;
            freed += bytes;
            self.give_held();
            if let Some(s) = self.pool.take(len, top) {
                self.window.aged_out_spared += 1;
                return Some(s);
            }
        }
        None
    }

    /// [`Planner::aside_cap`], while a batch is planned: the bottom level
    /// `id`, about to be evicted by its age, is set aside ([`Aside`]): a
    /// clone of it into aside memory, run in the list's prelude at its
    /// first submission ([`Batch::aside`]: its last build's list was
    /// submitted before, so it runs after that build, and before anything
    /// of the list, which may take its range), and its addresses name the
    /// clone until the title builds there again. Only a valid structure.
    /// Room in aside memory: a free range, a new buffer under the cap, or
    /// the oldest set aside let go of where that makes such a range
    /// ([`Planner::aside_room`]); none, it is only evicted, as before.
    /// Only a bottom level that nothing but a build of the title's changes,
    /// with the title memory it was built from to prove it by
    /// ([`Structure::proof`]): never one the title refits (ALLOW_UPDATE:
    /// its skinned peds and props), one whose vertices or transforms the
    /// card writes, one our skinned pass takes indices for, or one built
    /// from memory the CPU could not read (ux101, the diner: brought back
    /// as they were, the characters were lit as by an old copy of
    /// themselves; [`Kind::DYNAMIC`]). Those are only evicted, as before.
    /// Whether it was.
    fn set_aside(&mut self, backend: &mut dyn Backend, id: u64) -> bool {
        let (Some(cap), Some(mark)) = (self.aside_cap, self.planning.clone()) else {
            return false;
        };
        let s = &self.structures[&id];
        if !s.valid || s.top || s.mark.state() != SUBMITTED {
            self.window.aside_unfit += 1;
            return false;
        }
        let dynamic = s.kind & Kind::DYNAMIC;
        let proof = match (&s.proof, dynamic) {
            (Some(proof), 0) => proof.clone(),
            _ => {
                // Counted by the first that holds, in this order.
                let why = [Kind::UPDATABLE, Kind::CARD_WRITTEN, Kind::CARD_INDICES].iter().position(|&k| dynamic & k != 0);
                self.window.aside_dynamic[why.unwrap_or(3)] += 1;
                return false;
            }
        };
        // Its bytes as built (a compacted copy's: its compacted size); a
        // clone writes no more than that.
        let len = s.prebuild.result.next_multiple_of(ALIGN).min(s.span.len);
        // (one that would take a quarter of it is not worth the others)
        if len > cap / 4 {
            self.window.aside_no_room += 1;
            return false;
        }
        let span = loop {
            if let Some(span) = self.aside.take(len, false) {
                break span;
            }
            let size = len.max(ASIDE_CHUNK.min(cap)).next_multiple_of(64 << 10);
            if self.aside.made + size <= cap {
                let Some(gpu) = backend.chunk(size) else {
                    self.window.aside_no_room += 1;
                    return false;
                };
                self.aside.add(gpu, size, false);
                continue;
            }
            // The oldest that make a free range of `len` bytes with what is
            // free beside them, and only if some do: none goes for nothing.
            let Some(oldest) = self.aside_room(len) else {
                self.window.aside_no_room += 1;
                return false;
            };
            for a in oldest {
                self.drop_aside(a);
                self.window.aside_dropped += 1;
            }
            self.give_read();
        };
        let aside_id = self.next;
        self.next += 1;
        let gpu = self.aside.gpu(span);
        let s = &self.structures[&id];
        self.setting_aside.push(CompactCopy { dest: gpu, source: s.gpu, len, built: (aside_id, 0), from: (id, s.builds) });
        self.reading.push(s.span);
        let aside = Aside {
            span,
            gpu,
            len,
            mark,
            names: s.names.clone(),
            since: self.now,
            signature: s.signature.clone(),
            prebuild: s.prebuild,
            stamp: s.stamp.clone(),
            doubts: s.doubts,
            sources: s.sources.clone(),
            kind: s.kind,
            proof,
        };
        for &a in &aside.names {
            self.forget_aside(a);
            self.aside_names.insert(a, aside_id);
        }
        self.asides.insert(aside_id, aside);
        self.window.set_aside += 1;
        self.window.set_aside_bytes += len;
        true
    }

    /// The bottom level set aside `id` goes: its addresses name nothing,
    /// its range is free once its clone's list is no longer recorded.
    fn drop_aside(&mut self, id: u64) {
        let Some(a) = self.asides.remove(&id) else {
            return;
        };
        for n in &a.names {
            if self.aside_names.get(n) == Some(&id) {
                self.aside_names.remove(n);
            }
        }
        self.aside_held.push((a.span, a.mark));
    }

    /// Which bottom levels set aside to let go of for a free range of
    /// `len` bytes of aside memory: in one buffer, a run of free ranges and
    /// ranges of ones set aside whose clone's list is no longer recorded
    /// (free at once when let go of, [`Planner::give_read`]), side by side,
    /// of `len` bytes at least; of all such runs, the one whose newest is
    /// the oldest (then the fewest). None if there is no such run (each
    /// buffer cut by ranges not free so soon: clones on a list still
    /// recorded, ranges let go of and not free yet, ones being brought
    /// back): then none goes.
    fn aside_room(&self, len: u64) -> Option<Vec<u64>> {
        let mut best: Option<((u64, usize), Vec<u64>)> = None;
        for (i, c) in self.aside.chunks.iter().enumerate() {
            // (offset, bytes, the one set aside there and its frame, or
            // none for a free range)
            let mut parts: Vec<(u64, u64, Option<(u64, u64)>)> = c.free.iter().map(|(&at, &n)| (at, n, None)).collect();
            parts.extend(
                self.asides
                    .iter()
                    .filter(|(_, x)| x.span.chunk == i && x.mark.state() != RECORDED)
                    .map(|(&a, x)| (x.span.offset, x.span.len, Some((x.since, a)))),
            );
            parts.sort_unstable_by_key(|p| p.0);
            for first in 0..parts.len() {
                let (mut end, mut bytes, mut newest, mut ids) = (parts[first].0, 0, 0, Vec::new());
                for &(at, n, x) in &parts[first..] {
                    if at != end {
                        break;
                    }
                    end = at + n;
                    bytes += n;
                    if let Some((since, a)) = x {
                        newest = newest.max(since);
                        ids.push(a);
                    }
                    if bytes >= len {
                        break;
                    }
                }
                if bytes < len || ids.is_empty() {
                    continue;
                }
                let cost = (newest, ids.len());
                if best.as_ref().is_none_or(|(b, _)| cost < *b) {
                    best = Some((cost, ids));
                }
            }
        }
        best.map(|(_, ids)| ids)
    }

    /// `address` names something else now (or the title's build there was
    /// refused): it no longer names what was set aside; that goes once no
    /// address names it.
    fn forget_aside(&mut self, address: u64) {
        let Some(id) = self.aside_names.remove(&address) else {
            return;
        };
        let Some(a) = self.asides.get_mut(&id) else {
            return;
        };
        a.names.retain(|&n| n != address);
        if a.names.is_empty() {
            self.drop_aside(id);
            self.window.aside_replaced += 1;
        }
    }

    /// [`Planner::aside_cap`]: before a top level whose instance descs are
    /// `instances` is planned (on the list of `mark`), the bottom levels
    /// set aside that they name are brought back into the pool, at most
    /// [`REBUILD_MOST`]: a clone of the clone, recorded in the list's steps
    /// before its builds ([`Batch::back`]: after the clones setting aside,
    /// which run in its prelude), a structure as the one set aside was (its
    /// signature, sizes, stamp and geometry sources: the same bytes), named
    /// at its addresses, so the top level names it. The list holds it until
    /// its reset ([`Hold`]), and so its aside range
    /// ([`Planner::settle_bringing`], [`Planner::aside_read`]): the list
    /// may run again. What the top level names already is marked used
    /// first, so the room made is not taken from it. One whose clone was
    /// recorded on another list not submitted yet waits for a later top
    /// level; one whose clone's list was discarded goes; one the pool has
    /// no room for ([`Planner::room_found`]: never by shedding a top level)
    /// stays set aside, and so does any no smaller after it.
    fn bring_back(&mut self, backend: &mut dyn Backend, instances: &[u8], batch: &mut Batch, mark: &Arc<Mark>) {
        let mut wanted = Vec::new();
        let mut named = Vec::new();
        for desc in instances.chunks_exact(INSTANCE) {
            let title = u64::from_le_bytes(desc[INSTANCE_ADDRESS..INSTANCE].try_into().unwrap());
            if title == 0 {
                continue;
            }
            if let Some(&id) = self.names.get(&title) {
                named.push(id);
            } else if let Some(&id) = self.aside_names.get(&title)
                && !wanted.contains(&id)
                && wanted.len() < REBUILD_MOST
            {
                wanted.push(id);
            }
        }
        if wanted.is_empty() {
            return;
        }
        let now = self.now;
        let mut no_room: Option<u64> = None;
        for id in named {
            if let Some(s) = self.structures.get_mut(&id) {
                s.used = s.used.max(now);
            }
        }
        for aside_id in wanted {
            // (one let go of for room as another came back)
            let Some(a) = self.asides.get(&aside_id) else {
                continue;
            };
            match a.mark.state() {
                DISCARDED => {
                    self.drop_aside(aside_id);
                    self.window.aside_lost += 1;
                    continue;
                }
                RECORDED if a.mark.recording != mark.recording => {
                    self.window.back_waiting += 1;
                    continue;
                }
                _ => {}
            }
            // (one no smaller than one the pool had no room for finds none)
            if no_room.is_some_and(|n| a.len >= n) {
                self.window.back_no_room += 1;
                continue;
            }
            // Still the title's structure: the title memory it was built
            // from holds the same bytes (and the card writes none of it).
            // Else the title has something else there now that it did not
            // build again: it goes, its addresses name nothing ("evicted").
            let proof = a.proof.clone();
            if !self.proven(backend, &proof) {
                self.drop_aside(aside_id);
                self.window.back_changed += 1;
                continue;
            }
            // Out of the way of the room made for it, put back if none is.
            // Room as a build finds it but for the cap's last resorts: no
            // top level is shed and nothing stale let go of for it
            // ([`Planner::room_found`]).
            let a = self.asides.remove(&aside_id).unwrap();
            let span = match self.room_found(backend, a.len, false) {
                Ok(span) => span,
                Err(_) => {
                    no_room = Some(no_room.map_or(a.len, |n| n.min(a.len)));
                    self.asides.insert(aside_id, a);
                    self.window.back_no_room += 1;
                    continue;
                }
            };
            let id = self.next;
            self.next += 1;
            let gpu = self.pool.gpu(span);
            self.structures.insert(
                id,
                Structure {
                    span,
                    gpu,
                    top: false,
                    signature: a.signature.clone(),
                    prebuild: a.prebuild,
                    names: Vec::new(),
                    used: now,
                    built: now,
                    builds: 1,
                    valid: true,
                    refs: Vec::new(),
                    users: Vec::new(),
                    mark: mark.clone(),
                    orphan: false,
                    layout: 0,
                    shape: (0, 0),
                    stamp: a.stamp.clone(),
                    doubts: a.doubts,
                    sources: a.sources.clone(),
                    record: None,
                    kind: a.kind,
                    proof: Some(a.proof.clone()),
                },
            );
            for &n in &a.names {
                if self.aside_names.get(&n) == Some(&aside_id) {
                    self.aside_names.remove(&n);
                }
                self.name(n, id);
            }
            batch.back.push(CompactCopy { dest: gpu, source: a.gpu, len: a.len, built: (id, 1), from: (aside_id, 0) });
            // The list runs the clone at each of its submissions until its
            // reset: it holds the structure brought back (not built or
            // updated in place, its range not given out) and so the aside
            // range it reads ([`Planner::aside_read`]).
            *self.pins.entry(id).or_insert(0) += 1;
            batch.holds.push(Hold { ids: vec![id], sink: self.sink.clone() });
            self.bringing.push(Bringing { aside_id, aside: a, id, mark: mark.clone(), frame: now });
        }
    }

    /// The bottom levels being brought back ([`Planner::bringing`]) whose
    /// list was submitted are brought back: their aside range is read by
    /// that list until its reset ([`Planner::aside_read`]). Those whose
    /// list was discarded (reset without a submission: the clone never
    /// ran, the structure brought back is nothing, its range written by
    /// nothing) are set aside again, as they were: the addresses of theirs
    /// that still name what was brought back name what is set aside again,
    /// and that structure goes. Unless their own clone's list was
    /// discarded too (the same list): then they are lost, their addresses
    /// name nothing ("evicted", as they were before).
    fn settle_bringing(&mut self) {
        for b in std::mem::take(&mut self.bringing) {
            match b.mark.state() {
                RECORDED => self.bringing.push(b),
                SUBMITTED => {
                    self.aside_read.push((b.frame, b.aside.span, b.id));
                    self.window.brought_back += 1;
                    self.window.back_compacted += u64::from(b.aside.kind & Kind::COMPACTED != 0);
                }
                _ => {
                    let mut a = b.aside;
                    let names: Vec<u64> = a.names.iter().copied().filter(|n| self.names.get(n) == Some(&b.id)).collect();
                    for &n in &names {
                        self.unname(n);
                        if self.gone.len() < 1 << 17 {
                            self.gone.insert(n, EVICTED as u8);
                        }
                    }
                    if a.mark.state() == DISCARDED {
                        self.aside_held.push((a.span, a.mark));
                        self.window.aside_lost += 1;
                        continue;
                    }
                    if names.is_empty() {
                        self.aside_held.push((a.span, a.mark));
                        self.window.aside_replaced += 1;
                        continue;
                    }
                    for &n in &names {
                        self.aside_names.insert(n, b.aside_id);
                    }
                    a.names = names;
                    self.asides.insert(b.aside_id, a);
                    self.window.back_undone += 1;
                }
            }
        }
    }

    /// Whether the title memory a bottom level set aside was built from
    /// (`proof`, [`Structure::proof`]) holds the same bytes now, and the
    /// card writes none of it: what the title's address names is still
    /// that structure. Its reads are counted apart from the builds'.
    fn proven(&mut self, backend: &mut dyn Backend, proof: &[Region]) -> bool {
        let started = Instant::now();
        let mut bytes = Vec::new();
        let same = proof.iter().all(|r| {
            if backend.card_written(r.address, r.len) {
                return false;
            }
            bytes.clear();
            bytes.resize(r.len as usize, 0);
            self.window.back_proof_read += r.len;
            backend.read(r.address, &mut bytes) && hash(&bytes) == r.hash
        });
        self.window.back_proof_us += started.elapsed().as_micros() as u64;
        same
    }

    /// With [`Planner::aside_cap`], a bottom level's [`Kind`] and, if none
    /// of [`Kind::DYNAMIC`] holds, its [`Structure::proof`]: `regions` (what
    /// the CPU read for its build) and, read now, its vertices the card
    /// reads in place (`hosts` say which) and its transforms. `geometries`
    /// the title's, `flags` its build's.
    fn kind_of(
        &mut self,
        backend: &mut dyn Backend,
        flags: u32,
        geometries: &[TitleGeometry],
        hosts: &[HostGeometry],
        regions: &[Region],
    ) -> (u8, Option<Arc<[Region]>>) {
        let mut kind = 0;
        if flags & ALLOW_UPDATE != 0 {
            kind |= Kind::UPDATABLE;
        }
        // Title memory the card reads for it, which the CPU did not.
        let mut in_place = Vec::new();
        for (g, h) in geometries.iter().zip(hosts) {
            if h.card.is_some() {
                kind |= Kind::CARD_INDICES;
            }
            let Ok((stride, _)) = stride_of(g.vertex_stride) else {
                kind |= Kind::UNREAD;
                continue;
            };
            let last = u64::from(g.vertex_count.saturating_sub(1)) * stride;
            let vertices = match g.vertex_format {
                R32G32B32_FLOAT => (g.vertex_buffer, last + 12),
                // (read on the CPU: in `regions`)
                _ => (g.vertex_buffer.saturating_sub(BLOCK), BLOCK + last + 8),
            };
            if backend.card_written(vertices.0, vertices.1) {
                kind |= Kind::CARD_WRITTEN;
            }
            if g.vertex_format == R32G32B32_FLOAT {
                in_place.push(vertices);
            }
            if g.transform != 0 {
                if backend.card_written(g.transform, 48) {
                    kind |= Kind::CARD_WRITTEN;
                }
                in_place.push((g.transform, 48));
            }
        }
        if kind & Kind::DYNAMIC != 0 {
            return (kind, None);
        }
        let mut proof = regions.to_vec();
        for (address, len) in in_place {
            if len > MOST_READ {
                return (kind | Kind::UNREAD, None);
            }
            let mut bytes = vec![0u8; len as usize];
            if !backend.read(address, &mut bytes) {
                return (kind | Kind::UNREAD, None);
            }
            self.window.proof_read += len;
            proof.push(Region::of(address, &bytes));
        }
        (kind, Some(proof.into()))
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
                if self.skinned && backend.card_written(g.vertex_buffer - BLOCK, len) {
                    self.window.card_other += 1;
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
        // Indices the card writes, taken from its copy on the card.
        let card = match (g.index_format, g.index_buffer) {
            (format @ (R16_UINT | R32_UINT), ib) if ib != 0 && g.index_count != 0 && g.index_count.is_multiple_of(3) => {
                self.card_indices(backend, g, ib, format == R32_UINT)?
            }
            (MESHLETS, ib) if ib != 0 && self.skinned && backend.card_written(ib, 4) => {
                self.window.card_other += 1;
                None
            }
            _ => None,
        };
        let (index_format, index_count, index_buffer, indices) = match (g.index_format, g.index_buffer) {
            // The builder takes no index buffer with format 0 and no other
            // format without one (0x18001c875-0x18001c8a2).
            (0, 0) => (0, 0, 0, 0),
            (0, _) | (_, 0) => return Err(Refusal::Inputs),
            // Its place in the list's buffer of checked indices is given
            // when the structure is committed (a prebuild reads no address);
            // its key is its own.
            _ if card.is_some() => {
                self.card_keys += 1;
                let key = hash(&[&b"card indices"[..], &self.card_keys.to_le_bytes()].concat());
                (R32_UINT, g.index_count, ALIGN, key)
            }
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
            card,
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

    /// `g`'s R16 (or R32, `wide`) indices at `ib` taken from the card's
    /// copy ([`CardIndices`]), with [`Planner::skinned`], where the card
    /// writes them; `None`: read on the CPU as before (the card does not
    /// write them, or it does and no pass can take them here: counted).
    fn card_indices(&mut self, backend: &mut dyn Backend, g: &TitleGeometry, ib: u64, wide: bool) -> Result<Option<CardIndices>, Refusal> {
        let size: u32 = if wide { 4 } else { 2 };
        let len = u64::from(g.index_count) * u64::from(size);
        if !self.skinned || !backend.card_written(ib, len) {
            return Ok(None);
        }
        if !ib.is_multiple_of(u64::from(size)) {
            return Err(Refusal::Align);
        }
        let triangles = g.index_count / 3;
        // The pass reads whole dwords: from the boundary at or before the
        // first index to the one at or after the last.
        let start = ib & !3;
        let skew = (ib - start) as u32;
        let span = victory_shader::emit::ours::rt_indices_span(skew, g.index_count, size);
        let groups = triangles.div_ceil(victory_shader::emit::ours::RT_INDICES_GROUP);
        let from = if backend.card_pass() && len <= MOST_READ && groups <= 0xffff {
            backend.memory(start, span).filter(|at| at.is_multiple_of(4))
        } else {
            None
        };
        let Some(from) = from else {
            self.window.card_cpu += 1;
            return Ok(None);
        };
        Ok(Some(CardIndices { from, skew, wide, triangles, vertices: g.vertex_count }))
    }

    /// Moves each instance's bottom-level address to the host structure
    /// it names; an unknown or doubtful one makes the instance inactive
    /// (address and mask 0). The counts (remapped, unknown, of them
    /// doubtful, inactive already), the unknown ones whose address names
    /// nothing by why ([`Counters::unknown_by`]) and the bottom levels
    /// named (ids).
    /// What the title's instance descs `instances` (not remapped yet) give
    /// a top level ([`ViewShape`]): only the instances that will be given a
    /// host bottom level count.
    fn view_shape(&self, instances: &[u8]) -> ViewShape {
        let mut shape = ViewShape { masks_all: 0xff, ..ViewShape::default() };
        for desc in instances.chunks_exact(INSTANCE) {
            let title = u64::from_le_bytes(desc[INSTANCE_ADDRESS..INSTANCE].try_into().unwrap());
            let Some(s) = self.names.get(&title).and_then(|id| self.structures.get(id)).filter(|s| !s.top && s.valid) else {
                continue;
            };
            let triangles: u64 = s
                .signature
                .geometries
                .iter()
                .map(|g| u64::from(if g.index_count != 0 { g.index_count } else { g.vertex_count }) / 3)
                .sum();
            let at = |row: usize| f32::from_le_bytes(desc[row * 16 + 12..row * 16 + 16].try_into().unwrap()).round() as i32;
            let t = [at(0), at(1), at(2)];
            let mask = desc[INSTANCE_MASK];
            let card = s.kind & (Kind::CARD_WRITTEN | Kind::CARD_INDICES) != 0;
            let unseen = [mask & PROBE_NEAR_MASK == 0, mask & CACHE_GATHER_MASK == 0].map(u64::from);
            let one = ViewShape {
                triangles,
                masks: mask,
                masks_all: mask,
                flags: desc[INSTANCE_FLAGS],
                lo: t,
                hi: t,
                any: true,
                instances: 1,
                card: u64::from(card),
                card_triangles: if card { triangles } else { 0 },
                card_masks: if card { mask } else { 0 },
                card_masks_all: if card { mask } else { 0 },
                unseen,
                card_unseen: if card { unseen } else { [0; 2] },
            };
            shape.add(&one);
        }
        shape
    }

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
                    if self.hide_card && s.kind & (Kind::CARD_WRITTEN | Kind::CARD_INDICES) != 0 && desc[INSTANCE_MASK] != 0 {
                        desc[INSTANCE_MASK] = 0;
                        self.window.hidden += 1;
                    }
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

    /// What a bottom level being built or updated now from `geometries` is
    /// made from ([`Stamp`]): the title memory the card reads from its own
    /// copy (format 6 vertices, transforms) and the title memory the CPU
    /// read for it (`regions`), each as spans ([`near_ranges`]) hashed whole:
    /// read now, but for a span that is one of `regions`. With it, what the
    /// build's check reads beside `regions` to confirm it ([`Check::beside`]:
    /// the spans read now). None, counted by why, if the card ever wrote
    /// some of what it reads on its side or a page is not there: the build
    /// goes on as it would have, and its refits are all recorded.
    fn stamp_of(
        &mut self,
        backend: &mut dyn Backend,
        geometries: Vec<TitleGeometry>,
        regions: &[Region],
        card_indices: &[(u64, u64)],
    ) -> Option<(Stamp, Vec<Region>)> {
        let started = Instant::now();
        // (and indices taken from the card's copy, [`CardIndices`])
        let mut card = card_indices.to_vec();
        for g in &geometries {
            let vertices = (g.vertex_format == R32G32B32_FLOAT)
                .then(|| stride_of(g.vertex_stride).ok())
                .flatten()
                .map(|(stride, _)| (g.vertex_buffer, u64::from(g.vertex_count.saturating_sub(1)) * stride + 12));
            let transform = (g.transform != 0).then_some((g.transform, 48));
            card.extend(vertices.into_iter().chain(transform));
        }
        let card = near_ranges(card);
        // (more than one read takes: as a page not there)
        if card.iter().any(|&(_, len)| len > MOST_READ) {
            self.window.unstamped_unreadable += 1;
            return None;
        }
        if card.iter().any(|&(address, len)| backend.card_written(address, len)) {
            self.window.unstamped_written += 1;
            return None;
        }
        let spans = near_ranges(regions.iter().map(|r| (r.address, r.len)).collect());
        let mut bytes = Vec::new();
        let mut beside = Vec::new();
        let mut hashed = |ranges: Vec<(u64, u64)>, window: &mut Counters| -> Option<Vec<Region>> {
            let mut out = Vec::with_capacity(ranges.len());
            for (address, len) in ranges {
                if let Some(r) = regions.iter().find(|r| (r.address, r.len) == (address, len)) {
                    out.push(*r);
                    continue;
                }
                bytes.clear();
                bytes.resize(len as usize, 0);
                if !backend.read(address, &mut bytes) {
                    window.unstamped_unreadable += 1;
                    return None;
                }
                window.stamp_read += len;
                let r = Region::of(address, &bytes);
                beside.push(r);
                out.push(r);
            }
            Some(out)
        };
        let card = hashed(card, &mut self.window)?;
        let spans = hashed(spans, &mut self.window)?;
        self.window.stamp_us += started.elapsed().as_micros() as u64;
        Some((Stamp { geometries, spans, card, seen: Arc::new(AtomicU8::new(PENDING)) }, beside))
    }

    /// Whether the title's refit at `dest` (from `source`, or in place) of
    /// `geometries` with the kept flags `flags` reads nothing that changed
    /// since the structure's last build or update, and is left out: the
    /// structure both addresses name may be updated, is valid, was built
    /// with these flags from these very geometries on a list not reset, and
    /// its [`Stamp`] still holds (the card never wrote what the card reads
    /// of it; every range read again now has the bytes of then). Then the
    /// structure stays as it is on the card, where an update from the same
    /// bytes would have left it: no op, no upload, no new memory, its top
    /// levels still valid, its mark still its last build's (a top level
    /// that names it waits for that list, as before).
    ///
    /// The stamp need not be confirmed yet: the title records a frame's
    /// refits before the list of the frame before is submitted (c2, the
    /// cell: 120 of 120 top levels a window passed by the next build at
    /// their address before their own submission), so a refit that waited
    /// for it would never be left out. The check the refit leaves on
    /// `batch`'s list ([`Check::skipped`]) asks instead, when that list is
    /// submitted: the stamp confirmed by then (its build's list is
    /// submitted first, the title's own order for a structure;
    /// [`Refusal::Unconfirmed`] else) and the same ranges read once more
    /// with the same bytes and no shader writing. Failing, the structure is
    /// doubtful, as a build whose reads fail there is (it should have been
    /// refit), and counted against it ([`Structure::doubts`]): from then on
    /// a refit of it is left out only against a stamp confirmed already on
    /// a list submitted, and after a second failure never.
    fn unchanged(
        &mut self,
        backend: &mut dyn Backend,
        dest: u64,
        source: u64,
        flags: u32,
        geometries: &[TitleGeometry],
        batch: &mut Batch,
    ) -> bool {
        let from = if source == 0 { dest } else { source };
        let Some(&id) = self.names.get(&from).filter(|&id| self.names.get(&dest) == Some(id)) else {
            return false;
        };
        let stamp = self.structures.get(&id).and_then(|s| {
            let alike = !s.top && s.updatable() && s.signature.flags == flags;
            s.stamp.as_ref().filter(|stamp| alike && stamp.geometries == geometries).map(|stamp| {
                let (seen, mark) = (stamp.seen.load(Ordering::Acquire), s.mark.state());
                let sure = match s.doubts {
                    0 => seen != FAILED,
                    1 => seen == HELD && mark == SUBMITTED,
                    _ => false,
                };
                (stamp, s.valid && mark != DISCARDED && sure, seen == HELD)
            })
        });
        let Some((stamp, sure, confirmed)) = stamp else {
            return false;
        };
        if !sure {
            self.window.refit_unsure += 1;
            return false;
        }
        // What the card reads first: it is what moves.
        let all: Vec<Region> = stamp.card.iter().chain(&stamp.spans).copied().collect();
        let card = stamp.card.len();
        let started = Instant::now();
        let mut bytes = Vec::new();
        let mut read = 0;
        let same = all.iter().enumerate().all(|(i, r)| {
            if i < card && backend.card_written(r.address, r.len) {
                return false;
            }
            bytes.clear();
            bytes.resize(r.len as usize, 0);
            read += r.len;
            backend.read(r.address, &mut bytes) && hash(&bytes) == r.hash
        });
        self.window.stamp_read += read;
        self.window.stamp_us += started.elapsed().as_micros() as u64;
        if !same {
            self.window.refit_moved += 1;
            return false;
        }
        let seen = Some(stamp.seen.clone());
        let s = self.structures.get_mut(&id).unwrap();
        s.used = self.now;
        batch.checks.push(Check { id, build: s.builds, regions: all, beside: Vec::new(), stamp: seen, skipped: true });
        self.window.refit_skipped += 1;
        self.window.skipped_ahead += u64::from(!confirmed);
        self.window.skipped_geometries += geometries.len() as u64;
        true
    }

    /// The ops for one hooked call's structures, in their order, on the
    /// list `backend` stands for, whose recording `mark` stands for. A
    /// structure that cannot be planned whole is refused, and its dest then
    /// names nothing.
    pub(crate) fn plan_on(&mut self, backend: &mut dyn Backend, builds: Vec<Build>, frame: u64, mark: &Arc<Mark>) -> Batch {
        self.frame(frame);
        let mut batch = Batch::default();
        self.compact_ready(backend, &mut batch, mark);
        self.planning = Some(mark.clone());
        let mut written = Vec::new();
        for b in builds {
            let dest = b.dest;
            if self.aside_cap.is_some()
                && let Given::Top(instances) = &b.given
            {
                self.bring_back(backend, instances, &mut batch, mark);
            }
            if let Err(why) = self.plan_one(backend, b, &mut batch, &mut written, mark) {
                self.window.refuse(why);
                // What the title now holds at the dest is nothing of ours
                // (an address's previous top level stays: it was built
                // whole, in lists submitted).
                self.unname_for(dest, why as usize);
            }
        }
        self.planning = None;
        self.reading.clear();
        batch.aside = std::mem::take(&mut self.setting_aside);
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
        let (layout, shape) = match &b.given {
            Given::Top(instances) => {
                let layout = instance_layout(instances);
                self.note_layout(b.dest, Some(layout));
                (layout, instance_shape(instances))
            }
            Given::Bottom(_) => (0, (0, 0)),
        };
        if b.flags & (PREFER_FAST_TRACE | PREFER_FAST_BUILD) == PREFER_FAST_TRACE | PREFER_FAST_BUILD {
            return Err(Refusal::Flags);
        }
        let mut instances_counted = [0; 4];
        let mut unknown_by = [0; GONE_KINDS];
        let mut refs = Vec::new();
        let mut shape_of_view = ViewShape::default();
        let mut regions = b.regions;
        let refit = b.flags & PERFORM_UPDATE != 0 && !b.rehydrate;
        let mut stamp = None;
        let mut sources = None;
        let mut transforms = Vec::new();
        // ([`Planner::aside_cap`]: its [`Kind`] and proof)
        let mut kind = (0, None);
        let (mut inputs, top, signature) = match b.given {
            Given::Bottom(geometries) => {
                if geometries.is_empty() {
                    return Err(Refusal::Inputs);
                }
                // A refit that reads what the structure was built from last:
                // nothing is unpacked, uploaded or recorded for it.
                if refit && self.skip_refits && self.unchanged(backend, b.dest, b.source, flags, &geometries, batch) {
                    return Ok(());
                }
                let mut host = Vec::with_capacity(geometries.len());
                let mut keys = Vec::with_capacity(geometries.len());
                for g in &geometries {
                    let (h, k) = self.host_geometry(backend, g, &mut regions)?;
                    host.push(h);
                    keys.push(k);
                }
                if self.georecord {
                    let s = self.sources_of(backend, &geometries, &host);
                    transforms = record::transform_regions(&geometries, &s);
                    sources = Some(s);
                }
                if self.aside_cap.is_some() {
                    kind = self.kind_of(backend, flags, &geometries, &host, &regions);
                }
                if self.skip_refits && flags & ALLOW_UPDATE != 0 {
                    let card_indices: Vec<(u64, u64)> = geometries
                        .iter()
                        .zip(&host)
                        .filter(|(_, h)| h.card.is_some())
                        .map(|(g, h)| (g.index_buffer, u64::from(g.index_count) * if h.card.is_some_and(|c| c.wide) { 4 } else { 2 }))
                        .collect();
                    stamp = self.stamp_of(backend, geometries, &regions, &card_indices);
                }
                (HostInputs::Bottom(host), false, Signature { flags, geometries: keys })
            }
            Given::Top(mut instances) => {
                if !instances.len().is_multiple_of(INSTANCE) {
                    return Err(Refusal::Inputs);
                }
                if self.views.get(&b.dest).is_some_and(|&v| v != 0) {
                    shape_of_view = self.view_shape(&instances);
                }
                (instances_counted, unknown_by, refs) = self.remap(&mut instances, frame);
                let count = (instances.len() / INSTANCE) as u32;
                let address = if instances.is_empty() { 0 } else { self.stage(backend, &instances, true)? };
                (HostInputs::Top { count, instances, address }, true, Signature { flags, geometries: Vec::new() })
            }
        };
        // An update of a structure built here to allow one, with the same
        // flags, from geometry of the same shape; anything else is built
        // anew.
        let from = if b.source == 0 { b.dest } else { b.source };
        let update = (refit && !top)
            .then(|| self.names.get(&from).copied())
            .flatten()
            .filter(|id| self.structures.get(id).is_some_and(|s| !s.top && s.updatable() && s.signature == signature));
        // A bottom level the title never updates, built to be compacted
        // ([`Planner::compact`]).
        let compactable = self.compact && !top && update.is_none() && flags & ALLOW_UPDATE == 0;
        let build_flags = if compactable { flags | ALLOW_COMPACTION } else { flags };

        // What a refit left out and found wrong taught of the structure
        // this one comes after (its source, or what the dest named).
        let before = [self.names.get(&b.dest).copied(), update];
        let doubts = before.iter().flatten().filter_map(|id| self.structures.get(id)).map(|s| s.doubts).max().unwrap_or(0);

        // Reserve: everything that can fail, before anything is named.
        // The room its card indices passes write ([`CardIndices`]) first:
        // it holds nothing a refusal after would give back.
        let cards: u64 = match &inputs {
            HostInputs::Bottom(g) => g.iter().filter_map(|g| g.card).map(|c| c.out_len().next_multiple_of(ALIGN)).sum(),
            HostInputs::Top { .. } => 0,
        };
        if cards != 0 {
            self.reserve_cards(backend, batch.cards_end + cards, top)?;
        }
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
                let prebuild = backend.prebuild(build_flags, &inputs).filter(|p| p.result != 0).ok_or(Refusal::Prebuild)?;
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
        s.shape = shape;
        let (dest, build) = (s.gpu, s.builds);
        let (stamp, beside) = stamp.map_or((None, Vec::new()), |(stamp, beside)| (Some(stamp), beside));
        let seen = stamp.as_ref().map(|stamp| stamp.seen.clone());
        s.stamp = stamp;
        s.doubts = s.doubts.max(doubts);
        if !top {
            s.sources = sources;
            // (an update: of a structure the title refits, never set aside)
            (s.kind, s.proof) = kind;
        }
        if !regions.is_empty() || seen.is_some() {
            batch.checks.push(Check { id, build, regions, beside, stamp: seen, skipped: false });
        }
        if !transforms.is_empty() {
            batch.transforms.push(record::TransformCheck { id, build, at: transforms });
        }
        batch.built.push((id, build));
        if top && self.georecord {
            self.write_record(backend, id, &inputs);
        }
        if top {
            batch.tops.push((id, build, marks));
            if self.tops_seen.len() >= 1 << 16 {
                self.tops_seen.clear();
            }
            self.tops_seen.insert(b.dest);
            self.pending.insert(b.dest);
            // Asked for by a dispatch: kept as built (with what it names)
            // until it becomes the previous one or another is built there
            // (and then, its builds not submitted yet, while it waits to:
            // [`Planner::passed`]).
            if self.asked.get(&b.dest).is_some_and(|&f| f + STALE_FRAMES > frame) {
                let mut ids = vec![id];
                ids.extend(self.structures[&id].refs.iter().copied());
                self.keep(&ids);
                if let Some(old) = self.fresh.insert(b.dest, Good { id, ids, since: frame }) {
                    self.passed(b.dest, old);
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
                        self.window.shapes[k].add(&shape_of_view);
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
        if cards != 0 {
            self.window.card_built += 1;
            self.window.card_rebuilt += u64::from(refit);
            if let HostInputs::Bottom(geometries) = &mut inputs {
                for g in geometries.iter_mut() {
                    if let Some(c) = g.card {
                        g.index_buffer = batch.cards_end;
                        batch.cards.push((c, batch.cards_end));
                        batch.cards_end += c.out_len().next_multiple_of(ALIGN);
                        self.window.card_geometries += 1;
                        self.window.card_triangles += u64::from(c.triangles);
                    }
                }
            }
        }
        let op_flags = if update.is_some() { flags | PERFORM_UPDATE } else { build_flags };
        // Built into memory of its own (not in place): its compacted size
        // is asked for, if a slot is free.
        let postbuild = if compactable && reuse.is_none() && backend.posts() {
            let slot = self.slots.pop().or_else(|| {
                (self.slots_made < COMPACT_SLOTS).then(|| {
                    self.slots_made += 1;
                    self.slots_made - 1
                })
            });
            match slot {
                Some(slot) => {
                    let span = self.structures[&id].span;
                    self.compactions.push(Compaction { id, build, span, slot, mark: mark.clone(), size: None, no_room: false });
                    self.window.compact_asked += 1;
                }
                None => self.window.compact_no_slot += 1,
            }
            slot
        } else {
            None
        };
        let mut op = Op { flags: op_flags, inputs, dest, source, scratch: reserved.base, barrier: false, postbuild };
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

    /// Makes the list's buffer of checked indices ([`CardIndices`]) at
    /// least `total` bytes, under the cap as its scratch is ([`reserve`]),
    /// counted with the scratch.
    ///
    /// [`reserve`]: Planner::reserve
    fn reserve_cards(&mut self, backend: &mut dyn Backend, total: u64, top: bool) -> Result<(), Refusal> {
        let have = backend.cards_size();
        if total <= have {
            return Ok(());
        }
        let size = total.next_multiple_of(SCRATCH_STEP);
        if size - have > self.room_for(top) {
            return Err(Refusal::Cap);
        }
        if !backend.grow_cards(size) {
            return Err(Refusal::Device);
        }
        self.scratch = self.scratch - have + size;
        Ok(())
    }

    /// A reservation not committed: its range is free at once (no list
    /// was given anything that uses it), unless a clone of the batch
    /// setting a bottom level aside reads some of it
    /// ([`Planner::unread`]).
    fn abort(&mut self, reserved: Reserved) {
        if let Some(s) = reserved.span {
            let read = self.reading.iter().any(|r| r.chunk == s.chunk && r.offset < s.offset + s.len && s.offset < r.offset + r.len);
            match self.planning.clone() {
                Some(mark) if read => self.unread.push((s, mark)),
                _ => self.pool.give(s),
            }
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
                shape: (0, 0),
                stamp: None,
                doubts: 0,
                sources: None,
                record: None,
                kind: 0,
                proof: None,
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

    /// The compactions whose builds have run on the card ([`Backend::ran`],
    /// after their list was submitted) take their compacted sizes; those
    /// that save at least [`COMPACT_LEAST_SAVED`] of their range, while the
    /// structure is still that build, valid, named and not orphaned, are
    /// copied compacted into a range of that size at the start of `batch`
    /// (recorded under `mark`), up to [`COMPACT_FRAME_BYTES`] a frame. The
    /// copy is a structure of its own, named by nothing until its list is
    /// submitted ([`Planner::switch_copies`]); its source is held by the
    /// list until it is reset ([`Batch::holds`]). One that finds no range
    /// tries again next time. A slot is free again once its build's list
    /// has run or was discarded.
    fn compact_ready(&mut self, backend: &mut dyn Backend, batch: &mut Batch, mark: &Arc<Mark>) {
        if self.compactions.is_empty() {
            return;
        }
        if self.compact_frame.0 != self.now {
            self.compact_frame = (self.now, 0);
        }
        let mut waiting = Vec::new();
        for mut c in std::mem::take(&mut self.compactions) {
            if c.size.is_none() {
                match c.mark.state() {
                    DISCARDED => {
                        self.slots.push(c.slot);
                        self.window.compact_gone += 1;
                        continue;
                    }
                    SUBMITTED if backend.ran(&c.mark) => {
                        c.size = Some(backend.compacted(c.slot));
                        self.slots.push(c.slot);
                    }
                    _ => {
                        waiting.push(c);
                        continue;
                    }
                }
            }
            let whole = self.structures.get(&c.id).is_some_and(|s| {
                s.builds == c.build && s.span == c.span && s.valid && !s.orphan && !s.names.is_empty() && !s.top
            });
            if !whole {
                self.window.compact_gone += 1;
                continue;
            }
            let size = c.size.unwrap_or(0);
            let len = size.next_multiple_of(ALIGN);
            if size == 0 || len + c.span.len / COMPACT_LEAST_SAVED > c.span.len {
                self.window.compact_small += 1;
                continue;
            }
            if self.compact_frame.1 > 0 && self.compact_frame.1 + c.span.len > COMPACT_FRAME_BYTES {
                waiting.push(c);
                continue;
            }
            let Some(span) = self.pool.take(len, false) else {
                if !c.no_room {
                    c.no_room = true;
                    self.window.compact_no_room += 1;
                }
                waiting.push(c);
                continue;
            };
            self.compact_frame.1 += c.span.len;
            let id = self.next;
            self.next += 1;
            let gpu = self.pool.gpu(span);
            let now = self.now;
            let s = self.structures.get_mut(&c.id).unwrap();
            // Read now by the copy.
            s.used = now;
            let copy = Structure {
                span,
                gpu,
                top: false,
                signature: s.signature.clone(),
                prebuild: Prebuild { result: size, ..s.prebuild },
                names: Vec::new(),
                used: now,
                built: now,
                builds: 1,
                valid: true,
                refs: Vec::new(),
                users: Vec::new(),
                mark: mark.clone(),
                orphan: false,
                layout: 0,
                shape: (0, 0),
                stamp: s.stamp.clone(),
                doubts: s.doubts,
                // The same geometries: a top level that names the copy
                // records them as it would the source's.
                sources: s.sources.clone(),
                record: None,
                // (the same build, compacted)
                kind: if self.aside_cap.is_some() { s.kind | Kind::COMPACTED } else { 0 },
                proof: s.proof.clone(),
            };
            let source = s.gpu;
            self.structures.insert(id, copy);
            *self.pins.entry(c.id).or_insert(0) += 1;
            batch.holds.push(Hold { ids: vec![c.id], sink: self.sink.clone() });
            batch.copies.push(CompactCopy { dest: gpu, source, len, built: (id, 1), from: (c.id, c.build) });
            self.copies.push((id, c.id, c.build));
        }
        self.compactions = waiting;
    }

    /// The compacted copies whose lists were submitted take their sources'
    /// names (a top level planned from now on names the copy, and runs
    /// after it), and the sources are let go of ([`Planner::retire`]): the
    /// top levels that hold them stay valid only while a previous or newest
    /// top level keeps them. A copy whose list was discarded, or found
    /// doubtful, or whose source is no longer that build, valid and named,
    /// is let go of instead.
    fn switch_copies(&mut self) {
        if self.copies.is_empty() {
            return;
        }
        let mut waiting = Vec::new();
        for (id, from, build) in std::mem::take(&mut self.copies) {
            let state = self.structures.get(&id).map(|s| (s.mark.state(), s.valid));
            if state.is_some_and(|(m, _)| m == RECORDED) {
                waiting.push((id, from, build));
                continue;
            }
            let source = self.structures.get(&from).filter(|s| s.builds == build && s.valid && !s.orphan);
            let names = source.map(|s| s.names.clone()).unwrap_or_default();
            if state != Some((SUBMITTED, true)) || names.is_empty() {
                self.window.compact_gone += 1;
                if state.is_some() {
                    self.retire(id);
                }
                continue;
            }
            let saved = self.structures[&from].span.len - self.structures[&id].span.len;
            // Naming the copy at the source's last address lets the source go.
            for a in names {
                self.name(a, id);
            }
            self.window.compacted += 1;
            self.window.compact_saved += saved;
        }
        self.copies = waiting;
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
        let waiting = self.held.iter().map(|(_, s, _)| s.len).sum::<u64>();
        let largest = self.pool.chunks.iter().flat_map(|c| c.free.values()).copied().max().unwrap_or(0);
        let cost = format!(
            "; refits left out as they read what their structure was built from {} ({} geometries not unpacked), recorded as they read other bytes {} or as their structure's last build is not to be gone by {}, {:.1} MiB read to tell in {:.1} ms, left out before that build's reads were confirmed {}, left out and found wrong at their submission {} (structures the worse for it {}), builds whose reads were confirmed there {}, updatable builds with no record of their reads: the card wrote there {} unreadable {} (VICTORY_HOST_RT_REFIT {}); of the pool free {:.1} MiB (the largest range {:.1} MiB), let go of and not yet free {:.1} MiB; build scratch in {} buffers (VICTORY_HOST_RT_SCRATCH {})",
            c.refit_skipped,
            c.skipped_geometries,
            c.refit_moved,
            c.refit_unsure,
            mib(c.stamp_read),
            c.stamp_us as f64 / 1000.0,
            c.skipped_ahead,
            c.skips_late,
            self.structures.values().filter(|s| s.doubts != 0).count(),
            c.stamps_held,
            c.unstamped_written,
            c.unstamped_unreadable,
            if self.skip_refits { "changed" } else { "always" },
            mib(self.pool.free()),
            mib(largest),
            mib(waiting),
            self.scratch_buffers,
            if self.scratch_shared { "shared" } else { "list" },
        );
        // (`VICTORY_HOST_RT_SKINNED`, [`CardIndices`])
        let cost = format!(
            "; skinned (indices the card writes, from its copy by a pass of ours on the card, not doubted; VICTORY_HOST_RT_SKINNED {}): geometries {} triangles {} in bottom levels {} (refits built anew {}), triangles with an index past the vertex count made empty on the card (so far) {}, read on the CPU as before: no pass or too large {}, packed vertices or meshlet indices the card writes {}",
            u8::from(self.skinned),
            c.card_geometries,
            c.card_triangles,
            c.card_built,
            c.card_rebuilt,
            self.card_past,
            c.card_cpu,
            c.card_other,
        ) + &cost;
        // (`VICTORY_HOST_RT_COMPACT`, `VICTORY_HOST_RT_POOL`, `VICTORY_HOST_RT_EVICT`)
        let pool = format!(
            "; compacted {} ({:.1} MiB saved), builds asking for their compacted size {}, sizes waiting for their list to run {}, copies waiting for their list's submission {}, saving too little {}, finding no range {}, given up as their source went or their list was discarded {}, no slot {} (VICTORY_HOST_RT_COMPACT {}); ranges given back by their last use {} ({:.1} MiB) (VICTORY_HOST_RT_POOL {}); evicted by age {} ({:.1} MiB, named by no top level for {} frames), builds given room by it {}, refused at the cap {} (VICTORY_HOST_RT_EVICT {})",
            c.compacted,
            mib(c.compact_saved),
            c.compact_asked,
            self.compactions.len(),
            self.copies.len(),
            c.compact_small,
            c.compact_no_room,
            c.compact_gone,
            c.compact_no_slot,
            u8::from(self.compact),
            c.early,
            mib(c.early_bytes),
            if self.tidy { "tidy" } else { "first" },
            c.aged_out,
            mib(c.aged_out_bytes),
            self.evict_after.unwrap_or(0),
            c.aged_out_spared,
            c.refused[Refusal::Cap as usize],
            self.evict_after.map_or("off".to_string(), |n| n.to_string()),
        );
        // (`VICTORY_HOST_RT_REBUILD`: on the line only with it, which
        // changes nothing without it)
        let pool = match self.aside_cap {
            Some(cap) => pool + &self.aside_line(&c, cap),
            None => pool,
        };
        let cost = if self.georecord { cost + &self.record_line(&c.records) } else { cost };
        let view_names = VIEW_NAMES.join(", ");
        format!(
            "host rt: blas built {} rehydrated {} refit {} (rebuilt {}), tlas {}, {:.1} MiB built; unpacked vertex16 {} index53 {}, indices copied {}, read {:.1} MiB, staged {:.1} MiB, {:.1} ms; checked at submit {} ({:.1} MiB, {:.1} ms), late{late}; instances remapped {} unknown {} (doubtful {}; naming nothing:{unknown_by}) inactive {}; tlas invalidated {}; aliases {}; live {} structures {:.1} MiB in a {:.1} MiB pool, scratch {:.1} MiB, uploads {:.1} MiB, cap {:.0} MiB, evicted {}{cost}; held by tracing lists {} structures, {:.1} MiB let go of; previous top levels {} (and newest kept {}; became previous {}, given up {} (too old {})), kept for them only {} structures {:.1} MiB (named by nothing since: {}); refused{refused}{pool}; at the cap kept under the orphan budget {} ({:.0} MiB), previous top levels given stretched {}, not given as the title's newest build orders its instances otherwise {}; binds left to their list's submission {} (stand-ins made {}, {:.1} MiB, no room {}), given there the top level named there at the record {}, a newer one named there since {}, the previous one {}, none {}, with the one named there at the record built later in submission order {}, with another named there since the record {}; top levels built at the spliced views' addresses ({view_names}: builds/empty/instances/given a host bottom level/masked as it had none/null) {}",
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

impl Planner {
    /// The host rt line's part of the bottom levels set aside
    /// ([`Planner::aside_cap`], `cap` bytes) over the window `c`.
    fn aside_line(&self, c: &Counters, cap: u64) -> String {
        let mib = |b: u64| b as f64 / (1 << 20) as f64;
        let held: u64 = self.asides.values().map(|a| a.len).sum();
        let unread: u64 = self.unread.iter().map(|(s, _)| s.len).sum();
        format!(
            "; set aside as evicted by age {} ({:.1} MiB), evicted and not set aside: no aside room {}, not whole {}, as something else than a build of the title's may change them (updatable, vertices or transforms the card writes, indices our skinned pass takes, title memory not all read) {}/{}/{}/{}; let go of from aside memory for room {}, as the title built where they were named {}, as their clone's list was discarded {}; brought back into the pool as a top level named them {} (their lists submitted; compacted copies {}), waiting for their clone's list {}, no room in the pool {} (not refusals at the cap, no top level shed for them), not brought back as the title memory they were built from changed {} ({:.1} MiB read to tell in {:.1} ms; {:.1} MiB read at builds for it), their list discarded and set aside again {}, being brought back {}; set aside now {} ({:.1} MiB, named at {} addresses) in {:.1} MiB made of {:.0} MiB, {:.1} MiB let go of and not yet free; pool ranges clones still read {:.1} MiB (VICTORY_HOST_RT_REBUILD {:.0})",
            c.set_aside,
            mib(c.set_aside_bytes),
            c.aside_no_room,
            c.aside_unfit,
            c.aside_dynamic[0],
            c.aside_dynamic[1],
            c.aside_dynamic[2],
            c.aside_dynamic[3],
            c.aside_dropped,
            c.aside_replaced,
            c.aside_lost,
            c.brought_back,
            c.back_compacted,
            c.back_waiting,
            c.back_no_room,
            c.back_changed,
            mib(c.back_proof_read),
            c.back_proof_us as f64 / 1000.0,
            mib(c.proof_read),
            c.back_undone,
            self.bringing.len(),
            self.asides.len(),
            mib(held),
            self.aside_names.len(),
            mib(self.aside.made),
            mib(cap),
            mib(self.aside_held.iter().map(|(s, _)| s.len).sum::<u64>() + self.aside_read.iter().map(|h| h.1.len).sum::<u64>()),
            mib(unread),
            mib(cap),
        )
    }

    /// The line of the top levels that wait ([`Planner::waits`]) and of what
    /// binds left to their list's submission were given from them, with the
    /// binds given none there by why. Its counts are of the window
    /// [`Planner::line`] closes: taken before it.
    pub(crate) fn wait_line(&self) -> String {
        let c = &self.window;
        let named = |names: &[&str], counts: &[u64]| {
            names.iter().zip(counts).map(|(name, n)| format!("{name} {n}")).collect::<Vec<_>>().join(", ")
        };
        let waiting: usize = self.waits.values().map(Vec::len).sum();
        let mean = if c.fell_back == 0 { 0.0 } else { c.fell_back_age as f64 / c.fell_back as f64 };
        format!(
            "host rt wait: top levels kept past their address's next build while not submitted {} (waiting now {}; became previous once submitted {}; given up: {}); binds at their list's submission given the address's newest submitted top level {} (of them their own build of the record, another named there since {}; its age in frames mean {:.1} most {}); given none there: {} (of these their own build later in submission order {}; otherwise by: {}); VICTORY_HOST_RT_STRICT {}",
            c.wait_kept,
            waiting,
            c.wait_promoted,
            named(&WAIT_GONE, &c.wait_gone),
            c.fell_back,
            c.fell_back_own,
            mean,
            c.fell_back_oldest,
            named(&MISSES, &c.none_by),
            c.shifted_later,
            named(&SHIFTS, &c.shifted_by),
            u8::from(self.strict),
        )
    }

    /// The line of what the probe tracer's three views' top levels hold
    /// ([`Counters::shapes`]; the shadow trace and the gather walk the
    /// same addresses). Its counts are of the window [`Planner::line`]
    /// closes: taken before it.
    pub(crate) fn shapes_line(&self) -> String {
        let c = &self.window;
        let view = |k: usize, name: &str| {
            let (s, builds) = (&c.shapes[k], c.views[k][0].max(1));
            format!(
                "{name} {} masks {:#04x} (all {:#04x}) flags {:#04x} box {}/{}/{} {}/{}/{} instances {} unseen {}/{} \
                 card-changed {} triangles {} masks {:#04x} (all {:#04x}) unseen {}/{}",
                s.triangles / builds,
                s.masks,
                s.masks_all,
                s.flags,
                s.lo[0],
                s.lo[1],
                s.lo[2],
                s.hi[0],
                s.hi[1],
                s.hi[2],
                s.instances / builds,
                s.unseen[0] / builds,
                s.unseen[1] / builds,
                s.card / builds,
                s.card_triangles / builds,
                s.card_masks,
                s.card_masks_all,
                s.card_unseen[0] / builds,
                s.card_unseen[1] / builds,
            )
        };
        format!(
            "host rt view shapes: instances hidden (VICTORY_HOST_RT_HIDE=card) {}; what the top levels built at the probe tracer's views' addresses hold (per view: triangles of the bottom levels their instances were given, a build; the instance masks seen, or'd (and'd), and flags, or'd; the box of the instances' translations, min x/y/z max x/y/z; the instances a build, and of them those no ray of the probe tracer's near loops (mask {PROBE_NEAR_MASK:#04x}) / of the irradiance cache gather (mask {CACHE_GATHER_MASK:#04x}) can hit; of them the instances whose bottom level the card changes (skinned peds, hair; with VICTORY_HOST_RT_REBUILD), a build: their count, triangles, masks or'd (and'd), and those no such ray can hit): {}; {}; {}",
            c.hidden,
            view(0, "near"),
            view(1, "field"),
            view(2, "far"),
        )
    }

    /// The line of the dispatches recorded before their frame's top-level
    /// build ([`AtSubmission::Frame`]): the binds left to the submission
    /// for it and those given it. Its counts are of the window
    /// [`Planner::line`] closes: taken before it.
    pub(crate) fn frames_line(&self) -> String {
        let c = &self.window;
        format!(
            "host rt frame builds: dispatches recorded before their frame's top-level build: binds left to the submission as the top level named there, submitted, was an earlier frame's {}, binds given at the submission the build recorded there in their own frame after them {} (of them as the address's newest submitted, another named there since {}; ordered otherwise than the one at the record, given none before {}); VICTORY_HOST_RT_RECORD_ORDER {}",
            c.deferred_earlier,
            c.frames_own,
            c.frames_own_fell_back,
            c.frames_own_shifted,
            u8::from(self.record_order || self.strict),
        )
    }

    /// The line of what refusals at the cap past the orphan budget gave up
    /// ([`Planner::shed`]) and what that left invalid. Its counts are of
    /// the window [`Planner::line`] closes: taken before it.
    pub(crate) fn shed_line(&self) -> String {
        let c = &self.window;
        format!(
            "host rt shed: at the cap past the orphan budget ({:.0} MiB) given up: previous top levels {}, waiting {}, newest {} (of them at an address a dispatch asked for within {} frames {}); structures let go of as only they kept them {}, top levels left invalid by it {}; given up nothing as the ones there were spared {}; VICTORY_HOST_RT_SPARE {}",
            self.orphan_budget() as f64 / (1 << 20) as f64,
            c.shed_by[0],
            c.shed_by[1],
            c.shed_by[2],
            PREVIOUS_FRAMES,
            c.shed_asked,
            c.shed_freed,
            c.shed_invalidated,
            c.spared,
            u8::from(self.spare),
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
        let mut planner = Planner::new(cap);
        planner.strict = strict();
        planner.record_order = record_order();
        planner.spare = spare();
        if planner.spare {
            tracing::info!(
                "VICTORY_HOST_RT_SPARE=1: at the cap, past the orphan budget, the newest top level and those that wait \
                 at an address a dispatch asked for lately are spared as its previous one is (the host rt shed lines \
                 count what was given up and spared)"
            );
        }
        if planner.frames_build() {
            tracing::info!(
                "host rt: a bind whose address names a top level built in an earlier frame is left to its list's \
                 submission, and the build recorded there in the dispatch's own frame after it, submitted before \
                 the list, is given as the dispatch's own whatever order it gives its instances (the host rt frame \
                 builds lines count them; VICTORY_HOST_RT_RECORD_ORDER=1: judged by the record alone, as before)"
            );
        } else {
            tracing::info!(
                "VICTORY_HOST_RT_RECORD_ORDER=1 (or VICTORY_HOST_RT_STRICT=1): a dispatch's own top level is the \
                 one named at its record whatever frame it was built in, as before (the host rt frame builds lines \
                 count none left to the submission for its frame's build and none given it)"
            );
        }
        if planner.strict {
            tracing::info!(
                "VICTORY_HOST_RT_STRICT=1: a top level passed by the next build at its address before its own was \
                 submitted is let go of at once, as before (the host rt wait lines count none kept)"
            );
        } else {
            tracing::info!(
                "host rt: a top level passed by the next build at its address before its own was submitted waits \
                 (at most {WAIT_MOST} an address) and becomes the previous one once submitted; a bind left to its \
                 list's submission is given the build of its record from there (the host rt wait lines count them; \
                 VICTORY_HOST_RT_STRICT=1: as before)"
            );
        }
        planner.skip_refits = refit_skip();
        if planner.skip_refits {
            tracing::info!(
                "host rt: a refit that reads what its structure was last built from is left out (title memory the card \
                 never wrote on its side, read again at the record and at the list's submission; the host rt line counts \
                 them; VICTORY_HOST_RT_REFIT=always: every refit is recorded, as before)"
            );
        } else {
            tracing::info!("VICTORY_HOST_RT_REFIT=always: every refit the title asks for is recorded, as before");
        }
        planner.skinned = skinned();
        if planner.skinned {
            tracing::info!(
                "VICTORY_HOST_RT_SKINNED=1: a bottom level whose R16 or R32 indices the card writes (the hair the title \
                 generates) is built from the card's own copy, checked by a pass of ours on the card right before its \
                 build, and not doubted at its list's submission for what the card wrote there; it is built anew where \
                 the title refits it; the title's skinning passes run (VICTORY_RT_LEAVE_OUT leaves them in; the host rt \
                 line counts it)"
            );
        }
        planner.compact = compact();
        if planner.compact {
            tracing::info!(
                "VICTORY_HOST_RT_COMPACT=1: bottom levels the title builds without ALLOW_UPDATE are built to be compacted \
                 and copied compacted once their list has run; a copy takes its source's place once its own list is \
                 submitted (the host rt line counts them)"
            );
        }
        planner.set_tidy(tidy());
        if planner.tidy {
            tracing::info!(
                "VICTORY_HOST_RT_POOL=tidy: the pool hands out best fit, a range let go of is dated by its structure's \
                 last use, and the lists share one build scratch unless VICTORY_HOST_RT_SCRATCH says otherwise (the host \
                 rt line counts them)"
            );
        }
        planner.evict_after = evict_after();
        if let Some(n) = planner.evict_after {
            tracing::info!(
                frames = n,
                "VICTORY_HOST_RT_EVICT: at the cap, bottom levels no top level named for this many frames go before a \
                 build is refused (the host rt line counts them)"
            );
        }
        planner.aside_cap = rebuild();
        if let Some(cap) = planner.aside_cap {
            tracing::info!(
                mib = cap >> 20,
                most = REBUILD_MOST,
                evict = planner.evict_after.is_some(),
                "VICTORY_HOST_RT_REBUILD: a bottom level evicted by its age at the cap (VICTORY_HOST_RT_EVICT) is \
                 set aside first, cloned into aside memory of this many MiB apart from the pool, and brought back as it \
                 was (cloned again) when a top level of the title names it again (the host rt line counts them)"
            );
        }
        planner.hide_card = hide_card();
        if planner.hide_card {
            if planner.aside_cap.is_none() {
                tracing::warn!(
                    "VICTORY_HOST_RT_HIDE=card needs VICTORY_HOST_RT_REBUILD (which sorts bottom levels by kind): nothing \
                     is hidden"
                );
            } else {
                tracing::warn!(
                    "VICTORY_HOST_RT_HIDE=card (diagnostic): every instance whose bottom level the card changes (skinned \
                     peds, hair) is given mask 0: the characters neither cast nor take any traced light, shadows included \
                     (the view shapes line counts them)"
                );
            }
        }
        planner.georecord = georecord();
        if planner.georecord {
            tracing::info!(
                "VICTORY_HOST_RT_GEORECORD=1: each host top level gets a geometry record (per instance its bottom \
                 level's geometries: where the title keeps their vertices and indices, formats, stride; the instance's \
                 matrix), in record memory counted under the cap, bound beside the reflection tracer's top levels; \
                 each bottom level's triangles are checked through it against the build's own decode (the host rt \
                 line counts them)"
            );
        }
        planner.scratch_shared = scratch_shared();
        if planner.scratch_shared {
            tracing::info!(
                "VICTORY_HOST_RT_SCRATCH=shared: the title's lists take their build scratch from one buffer (each batch \
                 of builds waits for the card's work before it, as a list's second batch did; the host rt line counts \
                 the buffers)"
            );
        }
        State { planner, device: None, reported: Instant::now() }
    });
    s
}

impl State {
    fn report(&mut self) {
        if self.reported.elapsed() >= REPORT {
            self.reported = Instant::now();
            self.planner.card_past = device::card_past(self);
            // (the window's counts: before the line that closes it)
            let (wait, frames) = (self.planner.wait_line(), self.planner.frames_line());
            let (shapes, shed) = (self.planner.shapes_line(), self.planner.shed_line());
            tracing::info!("{}", self.planner.line());
            tracing::info!("{wait}");
            tracing::info!("{frames}");
            tracing::info!("{shapes}");
            tracing::info!("{shed}");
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
    let ours = device::record(state, list, planned, frame);
    state.report();
    drop(guard);
    // (the list's draw state, after the planner's: a dispatch's bind takes
    // them the other way round)
    if ours {
        crate::list::ours_compute_set(list as crate::object::This);
    }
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
    let (gpu, hold, taken, pending, frame) = {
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
        (gpu, hold, taken, pending, state.planner.now)
    };
    // Dropped with the list's submission-time steps, at its reset.
    list.defer_host(move || {
        let _ = &hold;
    });
    if let Taken::Deferred(len) = taken {
        list.host_rt_fill(Fill { address, gpu, len, stretch, ordered, view, pending, frame });
    }
    Ok((gpu, taken))
}

/// At the first submission of a list, in its prelude `prelude` (open):
/// the clones setting bottom levels aside that its batches planned
/// ([`Batch::aside`], `(dest, source)`), between UAV barriers: after the
/// builds of the lists submitted before (where each source was last
/// built), before the list's own steps (which may take the ranges they
/// read). Never at a later run of the list
/// (`crate::host::HostList::host_rt_aside`).
pub(crate) fn aside_at_submission(prelude: &windows::Win32::Graphics::Direct3D12::ID3D12GraphicsCommandList, asides: &[(u64, u64)]) {
    device::clone_asides(prelude, asides);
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
    records: &[RecordFill],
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
    // The stand-in records beside them ([`record::fill_records`]).
    if !records.is_empty() {
        record::fill_records(state, prelude, records, &all);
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
        /// Checked indices per title list ([`super::CardIndices`]), kept and
        /// let go of as its build scratch is; and the card indices pass,
        /// made once when first asked (`None` inside: it could not be).
        cards: HashMap<usize, ListScratch>,
        pass: Option<Option<CardPass>>,
        /// Record memory ([`super::record`]): upload buffers, mapped for
        /// the run (GPU address, size, buffer, CPU address).
        records: Vec<(u64, u64, ID3D12Resource, usize)>,
        /// Stand-in records ([`record_stand_in`]) by the GPU address of
        /// the top-level stand-in they go with (buffer, GPU address,
        /// size), and the zero bytes a record given none is copied from.
        record_stand_ins: HashMap<u64, (ID3D12Resource, u64, u64)>,
        record_zeros: Option<ID3D12Resource>,
        /// The slots the card writes compacted sizes to
        /// ([`super::COMPACT_SLOTS`]), a CPU-mapped buffer: its GPU and CPU
        /// addresses, made once when first asked (`None` inside: it could
        /// not be).
        posts: Option<Option<(ID3D12Resource, u64, usize)>>,
    }

    /// The compacted sizes' slots ([`Device::posts`]): their GPU and CPU
    /// addresses.
    fn posts(dev: &mut Device) -> Option<(u64, usize)> {
        let made = dev.posts.get_or_insert_with(|| {
            let host = crate::host::host()?;
            let size = u64::from(super::COMPACT_SLOTS) * 8;
            let Some((buffer, data)) = host.shared_buffer(size) else {
                tracing::warn!("host rt: no buffer for compacted sizes, nothing is compacted (VICTORY_HOST_RT_COMPACT=1)");
                return None;
            };
            crate::host::name(&buffer, || "host rt compacted sizes".into());
            // SAFETY: the buffer's own mapped bytes, before any list uses it.
            unsafe { std::ptr::write_bytes(data, 0, size as usize) };
            // SAFETY: a live buffer.
            let gpu = unsafe { buffer.GetGPUVirtualAddress() };
            Some((buffer, gpu, data as usize))
        });
        made.as_ref().map(|(_, gpu, data)| (*gpu, *data))
    }

    /// The card indices pass (`victory_shader::emit::ours::rt_indices_cs`):
    /// its root signature, its pipeline and its counters, a CPU-mapped
    /// buffer the pass adds to (word 0: triangles written with no area).
    struct CardPass {
        root: ID3D12RootSignature,
        pipeline: ID3D12PipelineState,
        counts: ID3D12Resource,
        counted: usize,
    }

    /// The pass's root signature: its constants at `b0` of the emitter's
    /// user data space, the title's indices as a root SRV and the checked
    /// indices and the counters as root UAVs, at their registers.
    #[cfg(not(windows))]
    fn card_root(device: &ID3D12Device) -> windows::core::Result<ID3D12RootSignature> {
        use victory_shader::emit::{ROOT_CBV_SPACE, USER_DATA_SPACE, ours};
        let view = |kind, register: u8| D3D12_ROOT_PARAMETER1 {
            ParameterType: kind,
            Anonymous: D3D12_ROOT_PARAMETER1_0 {
                Descriptor: D3D12_ROOT_DESCRIPTOR1 {
                    ShaderRegister: register.into(),
                    RegisterSpace: ROOT_CBV_SPACE,
                    Flags: D3D12_ROOT_DESCRIPTOR_FLAG_NONE,
                },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        };
        let params = [
            D3D12_ROOT_PARAMETER1 {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
                Anonymous: D3D12_ROOT_PARAMETER1_0 {
                    Constants: D3D12_ROOT_CONSTANTS {
                        ShaderRegister: 0,
                        RegisterSpace: USER_DATA_SPACE,
                        Num32BitValues: ours::RT_INDICES_DWORDS,
                    },
                },
                ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
            },
            view(D3D12_ROOT_PARAMETER_TYPE_SRV, ours::RT_INDICES_FROM),
            view(D3D12_ROOT_PARAMETER_TYPE_UAV, ours::RT_INDICES_OUT),
            view(D3D12_ROOT_PARAMETER_TYPE_UAV, ours::RT_INDICES_COUNTS),
        ];
        crate::host::own_root(device, &params, D3D12_ROOT_SIGNATURE_FLAG_NONE, "host rt card indices")
    }

    /// Windows: not made (its HLSL is in the emitter's comment): indices
    /// the card writes are read on the CPU, as before.
    #[cfg(windows)]
    fn card_root(_: &ID3D12Device) -> windows::core::Result<ID3D12RootSignature> {
        Err(windows::core::Error::from_hresult(windows::Win32::Foundation::E_NOTIMPL))
    }

    fn make_card_pass() -> windows::core::Result<CardPass> {
        let failed = || windows::core::Error::from_hresult(windows::Win32::Foundation::E_FAIL);
        let host = crate::host::host().ok_or_else(failed)?;
        let root = card_root(&host.device)?;
        let code = victory_shader::emit::ours::rt_indices_cs();
        let (counts, data) = host.shared_buffer(256).ok_or_else(failed)?;
        // SAFETY: the buffer's own mapped words, before any pass.
        unsafe { std::ptr::write_bytes(data, 0, 256) };
        // SAFETY: a plain creation; the description points at live data
        // and never releases its pointer.
        let pipeline = unsafe {
            host.device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr().cast(), BytecodeLength: code.len() },
                ..Default::default()
            })?
        };
        Ok(CardPass { root, pipeline, counts, counted: data as usize })
    }

    /// Whether the card indices pass is made (once, when first asked).
    fn card_pass(dev: &mut Device) -> bool {
        dev.pass
            .get_or_insert_with(|| {
                make_card_pass()
                    .inspect(|_| tracing::info!("host rt: the card indices pass is made (VICTORY_HOST_RT_SKINNED=1)"))
                    .inspect_err(|e| {
                        tracing::warn!(error = %e, "host rt: no card indices pass, indices the card writes are read on the CPU as before (VICTORY_HOST_RT_SKINNED=1)")
                    })
                    .ok()
            })
            .is_some()
    }

    /// What the card counted of the passes so far: triangles written with
    /// no area for an index at or past the vertex count.
    pub(super) fn card_past(state: &State) -> u64 {
        let Some(Some(dev)) = state.device.as_ref() else {
            return 0;
        };
        let Some(Some(pass)) = dev.pass.as_ref() else {
            return 0;
        };
        // SAFETY: the counters' mapped words, which only the pass writes
        // (whole aligned dwords).
        u64::from(unsafe { (pass.counted as *const u32).read_volatile() })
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

        fn card_written(&mut self, _address: u64, _len: u64) -> bool {
            true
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

    /// The clones setting bottom levels aside, `(dest, source)`, on the
    /// prelude `list` (open), between UAV barriers ([`super::aside_at_submission`]).
    pub(super) fn clone_asides(list: &ID3D12GraphicsCommandList, asides: &[(u64, u64)]) {
        if asides.is_empty() {
            return;
        }
        let Ok(list4) = list.cast::<ID3D12GraphicsCommandList4>() else {
            // (never seen: the planning list, of the same device, had it)
            tracing::error!(asides = asides.len(), "host rt: a prelude without ray tracing commands, bottom levels not set aside");
            return;
        };
        // What the lists submitted before built (where each was last built).
        uav_barrier(list);
        for &(dest, source) in asides {
            // SAFETY: an open list; both are structure memory in the
            // structure state (aside memory is made as the pool's is), the
            // source a bottom level whose last build was on a list submitted
            // before this one and whose range no list before it was given,
            // the dest a range of aside memory no other list writes or reads
            // before this one is submitted, as large as the source's
            // prebuild result (all a clone writes).
            unsafe { list4.CopyRaytracingAccelerationStructure(dest, source, D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE_CLONE) };
        }
        // Before the list's own steps (which may take the sources' ranges
        // or bring the clones back).
        uav_barrier(list);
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
        Some(Device {
            device,
            chunks: Vec::new(),
            scratch: HashMap::new(),
            empty: None,
            cards: HashMap::new(),
            pass: None,
            records: Vec::new(),
            record_stand_ins: HashMap::new(),
            record_zeros: None,
            posts: None,
        })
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
        cards: &'a mut HashMap<usize, ListScratch>,
        card_pass: bool,
        posts: Option<(u64, usize)>,
        records: &'a mut Vec<(u64, u64, ID3D12Resource, usize)>,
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

        fn card_written(&mut self, address: u64, len: u64) -> bool {
            // Ever, by declaration; or now (in place, shaders write title
            // memory itself and declare nothing).
            crate::shadow::card_ever_wrote(address, len) || crate::shadow::shaders_may_write(address, len)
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

        fn card_pass(&self) -> bool {
            self.card_pass
        }

        fn cards_size(&self) -> u64 {
            self.cards.get(&self.key).map_or(0, |s| s.size)
        }

        fn posts(&mut self) -> bool {
            self.posts.is_some()
        }

        fn compacted(&mut self, slot: u32) -> u64 {
            let Some((_, data)) = self.posts.filter(|_| slot < super::COMPACT_SLOTS) else {
                return 0;
            };
            // SAFETY: a slot of the mapped buffer, whole and aligned, that
            // the card wrote in a list that has run (`ran`) and nothing
            // writes now (a slot is handed out again only after that).
            unsafe { (data as *const u64).add(slot as usize).read_volatile() }
        }

        fn ran(&self, mark: &super::Mark) -> bool {
            let n = mark.submission.load(std::sync::atomic::Ordering::Acquire);
            n != 0 && crate::host::finished() >= n
        }

        fn grow_cards(&mut self, size: u64) -> bool {
            // In the unordered-access state between batches, as the
            // scratch is (each batch's builds read it in the
            // non-pixel-shader-resource state and give it back).
            let Some(b) = buffer(self.device, size, D3D12_RESOURCE_STATE_UNORDERED_ACCESS) else {
                return false;
            };
            crate::host::name(&b, || format!("host rt card indices {size:#x}"));
            if let Some(old) = self.cards.insert(self.key, ListScratch { buffer: b, size, used: self.frame }) {
                self.list.keep(&old.buffer);
            }
            true
        }

        fn record_chunk(&mut self, size: u64) -> Option<u64> {
            let (b, data) = crate::host::host()?.upload_buffer(size)?;
            crate::host::name(&b, || format!("host rt geometry records {size:#x}"));
            // SAFETY: a live buffer.
            let gpu = unsafe { b.GetGPUVirtualAddress() };
            self.records.push((gpu, size, b, data as usize));
            Some(gpu)
        }

        fn record_write(&mut self, gpu: u64, bytes: &[u8]) -> bool {
            record_write(self.records, gpu, bytes)
        }
    }

    /// Writes `bytes` to record memory at `gpu` (in one of `records`, the
    /// device's record buffers); false if no buffer holds it all.
    fn record_write(records: &[(u64, u64, ID3D12Resource, usize)], gpu: u64, bytes: &[u8]) -> bool {
        let len = bytes.len() as u64;
        let Some(&(base, _, _, data)) = records.iter().find(|r| r.0 <= gpu && gpu + len <= r.0 + r.1) else {
            return false;
        };
        // SAFETY: the buffer's own mapped memory, kept for the run; the
        // range is a record's no list reads yet (record memory is given out
        // again only once no list holds what read it; a record written
        // again at a submission, [`transforms_late`], is read only by lists
        // submitted after it).
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), (data as *mut u8).add((gpu - base) as usize), bytes.len()) };
        true
    }

    /// At a list's submission: served transforms found changed there
    /// ([`super::record::late_transforms`]) go into the records
    /// ([`Planner::transforms_late`]).
    fn transforms_late(late: &[super::record::LateTransforms]) {
        let mut guard = super::state();
        let Some(state) = guard.as_mut() else {
            return;
        };
        let Some(Some(dev)) = state.device.as_mut() else {
            return;
        };
        let records = &dev.records;
        state.planner.transforms_late(late, &mut |gpu, bytes| record_write(records, gpu, bytes));
    }

    /// The stand-in record for the top-level stand-in at `tlas` (its GPU
    /// address), at least `need` bytes (`super::record`): the one it has,
    /// or a new device-local one under the cap (the old one let go of here;
    /// lists that bound it hold it); with the stand-in records of top-level
    /// stand-ins gone let go of too. Its buffer, GPU address and size;
    /// `None` without room or a device (or the zero bytes to fill it with).
    pub(super) fn record_stand_in(state: &mut State, tlas: u64, need: u64) -> Option<(ID3D12Resource, u64, u64)> {
        let Some(Some(dev)) = state.device.as_mut() else {
            return None;
        };
        if dev.record_zeros.is_none() {
            let (b, data) = crate::host::host()?.upload_buffer(super::record::NO_RECORD)?;
            crate::host::name(&b, || "host rt no geometry record".to_owned());
            // SAFETY: the buffer's own mapped memory, NO_RECORD bytes.
            unsafe { std::ptr::write_bytes(data, 0, super::record::NO_RECORD as usize) };
            dev.record_zeros = Some(b);
        }
        if let Some((b, gpu, size)) = dev.record_stand_ins.get(&tlas)
            && *size >= need
        {
            return Some((b.clone(), *gpu, *size));
        }
        let planner = &mut state.planner;
        let live: Vec<u64> = planner.stand_ins.values().map(|&(_, span)| planner.pool.gpu(span)).collect();
        let gone: Vec<u64> = dev.record_stand_ins.keys().filter(|t| **t == tlas || !live.contains(t)).copied().collect();
        for t in gone {
            if let Some((_, _, size)) = dev.record_stand_ins.remove(&t) {
                planner.stand_in_records -= size;
            }
        }
        if !planner.stand_in_record_room(need) {
            return None;
        }
        let b = buffer(&dev.device, need, D3D12_RESOURCE_STATE_COMMON)?;
        crate::host::name(&b, || format!("host rt stand-in geometry record {need:#x}"));
        // SAFETY: a live buffer.
        let gpu = unsafe { b.GetGPUVirtualAddress() };
        planner.stand_in_records += need;
        dev.record_stand_ins.insert(tlas, (b.clone(), gpu, need));
        Some((b, gpu, need))
    }

    /// Fills stand-in records on the prelude `list` (open): each copied
    /// from the record at its GPU address and of its bytes, else from the
    /// zero bytes. Each between the common state and the copy's.
    /// shortcut: a stand-in record a list before it in the same submission
    /// read is in a read state its promotion left, not the common state
    /// the transition names (vkd3d-proton's buffers take no layout: the
    /// barrier is a memory barrier either way).
    pub(super) fn copy_records(state: &mut State, list: &ID3D12GraphicsCommandList, copies: &[(&super::RecordFill, Option<(u64, u64)>)]) {
        let Some(Some(dev)) = state.device.as_ref() else {
            return;
        };
        let Some(zeros) = &dev.record_zeros else {
            return;
        };
        let source = |gpu: u64, len: u64| dev.records.iter().find(|r| r.0 <= gpu && gpu + len <= r.0 + r.1).map(|r| (&r.2, gpu - r.0));
        let to: Vec<D3D12_RESOURCE_BARRIER> = copies
            .iter()
            .map(|(r, _)| crate::host::transition(&r.buffer, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST))
            .collect();
        let back: Vec<D3D12_RESOURCE_BARRIER> = copies
            .iter()
            .map(|(r, _)| crate::host::transition(&r.buffer, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COMMON))
            .collect();
        // SAFETY: an open list; the buffers are live (the list holds the
        // stand-in records, record memory lives for the run) and each copy
        // is within both.
        unsafe {
            list.ResourceBarrier(&to);
            for (r, from) in copies {
                match from.and_then(|(gpu, len)| Some((source(gpu, len)?, len))) {
                    Some(((b, offset), len)) => list.CopyBufferRegion(&r.buffer, 0, b, offset, len),
                    None => list.CopyBufferRegion(&r.buffer, 0, zeros, 0, super::record::NO_RECORD.min(r.len)),
                }
            }
            list.ResourceBarrier(&back);
        }
    }

    /// A transition of the whole of `buffer` from `before` to `after`.
    fn transition(list: &ID3D12GraphicsCommandList, buffer: &ID3D12Resource, before: D3D12_RESOURCE_STATES, after: D3D12_RESOURCE_STATES) {
        // SAFETY: an open list; a live buffer the list keeps.
        unsafe { list.ResourceBarrier(&[crate::host::transition(buffer, before, after)]) };
    }

    fn uav_barrier(list: &ID3D12GraphicsCommandList) {
        let barrier = D3D12_RESOURCE_BARRIER { Type: D3D12_RESOURCE_BARRIER_TYPE_UAV, ..Default::default() };
        // SAFETY: an open list; the barrier names no resource (all of them).
        unsafe { list.ResourceBarrier(&[barrier]) };
    }

    /// Plans `builds` and records them on the host list of the title's
    /// list `list`. Every op the planner returns is recorded: what could
    /// fail was taken in its planning.
    /// Whether it recorded the card indices pass: the title's compute root
    /// signature and pipeline are then set again by its next dispatch
    /// (`crate::list::ours_compute_set`, which the caller tells once the
    /// state is let go of).
    pub(super) fn record(state: &mut State, list: *mut c_void, builds: Vec<Build>, frame: u64) -> bool {
        let refuse_all = |state: &mut State, builds: Vec<Build>| {
            for b in builds {
                state.planner.refuse(b.dest, Refusal::Device, frame);
            }
            false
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
            return false;
        };
        // One scratch a title list, or with [`super::scratch_shared`] one
        // for them all: a batch begins with a barrier over everything the
        // card was given before it (below), other lists' builds and their
        // use of the scratch among it, as it does for a list's own batch
        // before; lists run in the order they are submitted in.
        let key = if planner.scratch_shared { 0 } else { list as usize };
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
        // The same for the checked indices of the card indices pass.
        dev.cards.retain(|&k, s| {
            let idle = k != key && s.used + SCRATCH_IDLE_FRAMES <= frame;
            if idle {
                planner.scratch_released(s.size);
            }
            !idle
        });
        let card_pass = planner.skinned && card_pass(dev);
        let posts = if planner.compact { posts(dev) } else { None };
        let mut batch: Batch = {
            let mut driver = Driver {
                device: &dev.device,
                chunks: &mut dev.chunks,
                scratch: &mut dev.scratch,
                key,
                frame,
                list: host_list,
                geometries: Vec::new(),
                cards: &mut dev.cards,
                card_pass,
                posts,
                records: &mut dev.records,
            };
            planner.plan_on(&mut driver, builds, frame, &mark)
        };
        planner.scratch_buffers = dev.scratch.len() as u64;
        // The structures' reads again when the list is submitted, at this
        // place among its steps (copies recorded before the builds have
        // landed in title memory then, those after not yet); those of the
        // refits left out too, which record nothing else.
        if !batch.checks.is_empty() {
            let (checks, sink) = (std::mem::take(&mut batch.checks), planner.sink.clone());
            host_list.defer_host(move || {
                super::run_checks(&checks, &sink, &mut super::read_title, &mut crate::shadow::shaders_may_write);
            });
        }
        // The served transforms of the geometry records there too: the
        // card's build reads them at this place. Bytes other than the
        // record's go into the records before any list that reads them is
        // submitted; at the list's first submission only (a list run again
        // may run with lists that read the records).
        if !batch.transforms.is_empty() {
            let transforms = std::mem::take(&mut batch.transforms);
            let first = std::sync::atomic::AtomicBool::new(true);
            host_list.defer_host(move || {
                if !first.swap(false, std::sync::atomic::Ordering::AcqRel) {
                    return;
                }
                let late = super::record::late_transforms(&transforms, &mut super::read_title, &mut crate::shadow::shaders_may_write);
                if !late.is_empty() {
                    transforms_late(&late);
                }
            });
        }
        if batch.ops.is_empty() && batch.copies.is_empty() && batch.aside.is_empty() && batch.back.is_empty() {
            return false;
        }
        // Every op reserved its scratch: the list has a buffer this large.
        let scratch = if batch.ops.is_empty() {
            0
        } else {
            let Some(scratch) = dev.scratch.get_mut(&key).filter(|s| s.size >= batch.scratch_end) else {
                unreachable!("host rt: planned builds without their scratch");
            };
            scratch.used = frame;
            host_list.keep(&scratch.buffer);
            // SAFETY: a live buffer.
            unsafe { scratch.buffer.GetGPUVirtualAddress() }
        };
        let l = &host_list.list;
        #[cfg(feature = "diagnostics")]
        host_list.note_op(|| format!("host rt: {} builds, {} compacting copies", batch.ops.len(), batch.copies.len()));
        #[cfg(feature = "diagnostics")]
        if !batch.aside.is_empty() || !batch.back.is_empty() {
            host_list.note_op(|| {
                format!("host rt: {} bottom levels set aside (in the prelude), {} brought back", batch.aside.len(), batch.back.len())
            });
        }
        // What the list wrote before (the skinning's vertices), first.
        uav_barrier(l);
        // The bottom levels set aside ([`super::Planner::set_aside`]): in
        // the list's prelude at its first submission only
        // (`crate::host::HostList::host_rt_aside`, [`aside_at_submission`]),
        // before anything of the list, which may take their pool ranges.
        for c in &batch.aside {
            host_list.host_rt_aside(c.dest, c.source);
        }
        // The compacting copies ([`super::Planner::compact_ready`]): their
        // sources were built in lists that have run, their ranges were
        // free; read by builds after them (a barrier).
        for c in &batch.copies {
            // SAFETY: an open list; both are structure memory in the
            // structure state, the source built with ALLOW_COMPACTION and
            // held by the list, the dest as large as its compacted size.
            unsafe {
                list4.CopyRaytracingAccelerationStructure(
                    c.dest,
                    c.source,
                    D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE_COMPACT,
                )
            };
        }
        // The bottom levels brought back ([`super::Planner::bring_back`]):
        // from clones made in lists submitted before or in this list's
        // prelude, into ranges free after the barrier above; read by the
        // top levels after them.
        for c in &batch.back {
            // SAFETY: an open list; both are structure memory in the
            // structure state, the source a clone and the dest the
            // structure brought back, both held until the list is reset
            // (it may run again), the dest as large as the source.
            unsafe {
                list4.CopyRaytracingAccelerationStructure(
                    c.dest,
                    c.source,
                    D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE_CLONE,
                )
            };
        }
        if !batch.copies.is_empty() || !batch.back.is_empty() {
            uav_barrier(l);
        }
        // The card indices passes of the batch's builds, before them: the
        // title's indices in the card's copy as the list's steps before
        // left them, checked into the list's buffer, which the builds then
        // read ([`super::CardIndices`]).
        let cards = (!batch.cards.is_empty()).then(|| {
            let Some(cards) = dev.cards.get_mut(&key).filter(|s| s.size >= batch.cards_end) else {
                unreachable!("host rt: planned card indices without their buffer");
            };
            let Some(Some(pass)) = dev.pass.as_ref() else {
                unreachable!("host rt: planned card indices without the pass");
            };
            cards.used = frame;
            host_list.keep(&cards.buffer);
            host_list.keep(&pass.counts);
            // SAFETY: live buffers.
            let (at, counts) = unsafe { (cards.buffer.GetGPUVirtualAddress(), pass.counts.GetGPUVirtualAddress()) };
            #[cfg(feature = "diagnostics")]
            host_list.note_op(|| format!("host rt: {} card indices passes", batch.cards.len()));
            // SAFETY: an open list; the root signature, the pipeline and the
            // counters live as long as the process, the checked indices'
            // buffer as long as the list (kept); each pass reads its
            // indices' span of the card's copy, which the planner asked for
            // whole (a host copy the list refreshes and keeps), and writes
            // its triangles' 12 bytes each at its place in the buffer.
            unsafe {
                l.SetComputeRootSignature(&pass.root);
                l.SetPipelineState(&pass.pipeline);
                l.SetComputeRootUnorderedAccessView(u32::from(victory_shader::emit::ours::RT_INDICES_OUT), at);
                l.SetComputeRootUnorderedAccessView(u32::from(victory_shader::emit::ours::RT_INDICES_COUNTS), counts);
                for (c, place) in &batch.cards {
                    let constants: [u32; victory_shader::emit::ours::RT_INDICES_DWORDS as usize] =
                        [c.triangles, c.vertices, c.skew, u32::from(c.wide), *place as u32, 0, 0, 0];
                    l.SetComputeRoot32BitConstants(0, constants.len() as u32, constants.as_ptr().cast(), 0);
                    l.SetComputeRootShaderResourceView(u32::from(victory_shader::emit::ours::RT_INDICES_FROM), c.from);
                    let groups = [c.triangles.div_ceil(victory_shader::emit::ours::RT_INDICES_GROUP), 1, 1];
                    if crate::launches::ours_sent(groups, "host rt card indices") {
                        crate::launches::note(host_list, crate::launches::Kind::Ours("host rt card indices"), 0, groups);
                        l.Dispatch(groups[0], groups[1], groups[2]);
                    }
                }
            }
            // Written, then read as the builds' index buffers.
            transition(l, &cards.buffer, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
            (cards.buffer.clone(), at)
        });
        if let Some((_, at)) = &cards {
            for op in &mut batch.ops {
                if let HostInputs::Bottom(g) = &mut op.inputs {
                    for g in g.iter_mut().filter(|g| g.card.is_some()) {
                        g.index_buffer += at;
                    }
                }
            }
        }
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
        // Read by the builds, given back for the next batch's passes.
        if let Some((buffer, _)) = &cards {
            transition(l, buffer, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        }
        // For what reads the structures next.
        uav_barrier(l);
        // The compacted sizes of the builds that ask for them, built by now
        // (the barrier above), into their slots: read once the list has run.
        let posted: Vec<(u64, u32)> = batch.ops.iter().filter_map(|o| o.postbuild.map(|s| (o.dest, s))).collect();
        if !posted.is_empty() {
            let Some(Some((buffer, gpu, data))) = dev.posts.as_ref() else {
                unreachable!("host rt: compacted sizes asked for without their slots");
            };
            host_list.keep(buffer);
            for (dest, slot) in posted {
                let desc = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC {
                    DestBuffer: gpu + u64::from(slot) * 8,
                    InfoType: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_COMPACTED_SIZE,
                };
                // SAFETY: the slot is the planner's to hand out, free (no
                // list that has not run writes it); then an open list, a
                // buffer that shaders may write (promoted from common, as
                // the card pass's counters are), kept by the list, and a
                // structure built with ALLOW_COMPACTION.
                unsafe {
                    (*data as *mut u64).add(slot as usize).write_volatile(0);
                    list4.EmitRaytracingAccelerationStructurePostbuildInfo(&desc, &[dest]);
                }
            }
        }
        // Submitted (or discarded at the reset): after every op is
        // recorded, so nothing names a build the list does not hold. The
        // compacting copies' sources are held until the reset.
        let recording = super::Recording::new(mark, &mut batch, planner.sink.clone());
        let holds = std::mem::take(&mut batch.holds);
        host_list.defer_host(move || {
            let _ = &holds;
            recording.submission(crate::host::started());
            recording.submitted();
        });
        cards.is_some()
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
        /// Bytes more in every bottom level's prebuild result.
        bulk: u64,
        /// Title memory the card wrote on its side (address, length).
        card_wrote: Vec<(u64, u64)>,
        /// Whether the card indices pass runs here, and the list's buffer
        /// of checked indices: its size and each size it was made.
        card_pass: bool,
        cards: u64,
        card_grows: Vec<u64>,
        /// The compacted sizes the card wrote, by slot.
        posted: HashMap<u32, u64>,
        /// Record memory: its buffers' sizes, and what was written where.
        record_chunks: Vec<u64>,
        records: Vec<(u64, Vec<u8>)>,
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
                bulk: 0,
                card_wrote: Vec::new(),
                card_pass: false,
                cards: 0,
                card_grows: Vec::new(),
                posted: HashMap::new(),
                record_chunks: Vec::new(),
                records: Vec::new(),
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
            let bulk = if matches!(inputs, HostInputs::Bottom(_)) { self.bulk } else { 0 };
            let result = 1000 + 50 * u64::from(n) + bulk;
            Some(Prebuild { result, scratch: (1000 + 50 * u64::from(n)) / 2, update_scratch: (1000 + 50 * u64::from(n)) / 10 })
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

        fn card_written(&mut self, address: u64, len: u64) -> bool {
            self.card_wrote.iter().any(|&(at, n)| at < address + len && address < at + n)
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

        fn card_pass(&self) -> bool {
            self.card_pass
        }

        fn cards_size(&self) -> u64 {
            self.cards
        }

        fn grow_cards(&mut self, size: u64) -> bool {
            self.cards = size;
            self.card_grows.push(size);
            true
        }

        fn posts(&mut self) -> bool {
            true
        }

        fn compacted(&mut self, slot: u32) -> u64 {
            self.posted.get(&slot).copied().unwrap_or(0)
        }

        /// A list submitted here has run.
        fn ran(&self, _mark: &Mark) -> bool {
            true
        }

        fn record_chunk(&mut self, size: u64) -> Option<u64> {
            let gpu = 0xa000_0000_0000 + 0x1_0000_0000 * self.record_chunks.len() as u64;
            self.record_chunks.push(size);
            Some(gpu)
        }

        fn record_write(&mut self, gpu: u64, bytes: &[u8]) -> bool {
            self.records.push((gpu, bytes.to_vec()));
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
        // (a view past the spliced ones is not noted)
        p.note_view(tlas, SPLICED_VIEWS);
        p.note_view(tlas, SPLICED_VIEWS + 1);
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
        // (the first eight views' as before there were more; the others none)
        let more = " 0/0/0/0/0/0".repeat(SPLICED_VIEWS - 8);
        let end = format!(
            "null) 0/0/0/0/0/0 0/0/0/0/0/0 1/0/4/2/1/1 0/0/0/0/0/0 1/0/4/2/1/1 0/0/0/0/0/0 0/0/0/0/0/0 0/0/0/0/0/0{more}"
        );
        assert!(line.ends_with(&end), "{line}");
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

    /// t1 (2026-12-01, the title's skinning running): the hair's bottom
    /// levels (R16 indices `CSGenerateHairIB` writes each frame, format 6
    /// vertices `CSGenerateHairVB` writes, built at 0xb and refit at 0x2b
    /// every frame) had their indices read on the CPU; at the submission
    /// shaders were writing them ("late gpu-written" about 5 a frame), so
    /// each was doubtful, the top level naming them invalid ("tlas
    /// invalidated" one a frame) and the field view given none in every
    /// dispatch. Its structures' source is what the card writes each
    /// frame, by design.
    ///
    /// With [`Planner::skinned`] such a structure is given, not doubted:
    /// its indices come from the card's copy through the pass (its span
    /// from the dword boundary, its place in the list's buffer, the buffer
    /// grown under the cap with the scratch), the CPU reads none of them,
    /// so no check reads them again; it is built anew where the title
    /// refits it, and the top level built after it each frame is valid
    /// through its submission with shaders writing those indices.
    #[test]
    fn a_structure_whose_source_the_card_writes_each_frame_is_given() {
        let (a, t, descs) = (0x4000_0000, 0x7000_0000, 0x60_0000);
        let hair_ib = (IB, 4 << 20);
        let shaders_write_the_indices = |at: u64, _: u64| at >= hair_ib.0 && at < hair_ib.0 + hair_ib.1;
        // Two triangles, their first index 2 bytes past a dword boundary.
        let g = TitleGeometry { index_buffer: IB + 2, ..tri(R16_UINT, R32G32B32_FLOAT, 6, 4) };
        let title_top = TitleBuild { dest: t, source: 0, flags: 0, inputs: TitleInputs::Top { count: 1, layout: 0, descs }, rehydrate: false };
        let frames = |skinned: bool, card_pass: bool| {
            let mut fake = Fake::new();
            fake.put(descs, instance(a).to_vec());
            fake.card_wrote.extend([hair_ib, (VB, 0x1000)]);
            fake.card_pass = card_pass;
            let mut p = Planner::new(512 << 20);
            (p.skinned, p.skip_refits) = (skinned, true);
            let mut given_tlas = Vec::new();
            let mut batches = Vec::new();
            for frame in 1..=3 {
                let flags = if frame == 1 { 0xb } else { 0x2b };
                let built = p.plan(&mut fake, vec![bottom(a, flags, vec![g])], frame);
                let topped = given(title_top.clone(), &mut |at, out| fake.read(at, out)).unwrap();
                let topped = p.plan(&mut fake, vec![topped], frame);
                for b in [&built, &topped] {
                    run_checks(&b.checks, &p.sink, &mut |at, out| fake.read(at, out), &mut |at, len| shaders_write_the_indices(at, len));
                }
                p.frame(frame);
                given_tlas.push(p.named_tlas(t).is_some());
                batches.push(built);
            }
            (p, fake, given_tlas, batches)
        };

        let (mut p, fake, given_tlas, batches) = frames(true, true);
        assert_eq!(given_tlas, [true; 3]);
        assert_eq!(p.window.late, [0; REFUSALS.len()]);
        assert!(p.named(a).unwrap().valid);
        for (frame, built) in batches.iter().enumerate() {
            // Nothing of it read on the CPU: no check of it.
            assert!(built.checks.is_empty(), "frame {frame}");
            let want = CardIndices { from: HOST + IB, skew: 2, wide: false, triangles: 2, vertices: 4 };
            assert_eq!(built.cards, [(want, 0)], "frame {frame}");
            assert_eq!(built.cards_end, ALIGN);
            assert_eq!(built.ops.len(), 1);
            // Built anew, its R32 indices at their place in the buffer.
            assert_eq!(built.ops[0].flags & PERFORM_UPDATE, 0, "frame {frame}");
            let HostInputs::Bottom(h) = &built.ops[0].inputs else { panic!() };
            assert_eq!((h[0].index_format, h[0].index_count, h[0].index_buffer, h[0].card), (R32_UINT, 6, 0, Some(want)));
        }
        // The buffer once, a scratch step, counted with the scratch.
        assert_eq!(fake.card_grows, [SCRATCH_STEP]);
        assert_eq!(p.scratch, fake.scratch + SCRATCH_STEP);
        assert_eq!(p.window.copied, 0);
        let line = p.line();
        assert!(line.contains("late none;"), "{line}");
        assert!(
            line.contains("skinned (indices the card writes, from its copy by a pass of ours on the card, not doubted; VICTORY_HOST_RT_SKINNED 1): geometries 3 triangles 6 in bottom levels 3 (refits built anew 2), triangles with an index past the vertex count made empty on the card (so far) 0, read on the CPU as before: no pass or too large 0, packed vertices or meshlet indices the card writes 0"),
            "{line}"
        );

        // As in t1, without the switch: read on the CPU, doubted at every
        // submission, the top level over it never given.
        let (mut p, fake, given_tlas, batches) = frames(false, true);
        assert_eq!(given_tlas, [false; 3]);
        assert_eq!(p.window.late[Refusal::GpuWritten as usize], 3);
        assert!(batches.iter().all(|b| b.cards.is_empty() && b.checks.len() == 1));
        assert!(fake.card_grows.is_empty());
        assert!(p.line().contains("VICTORY_HOST_RT_SKINNED 0): geometries 0 triangles 0 in bottom levels 0"));
        // With the switch and no pass on the host: as before, counted.
        let (mut p, _, given_tlas, _) = frames(true, false);
        assert_eq!(given_tlas, [false; 3]);
        assert!(p.line().contains("geometries 0 triangles 0 in bottom levels 0 (refits built anew 0), triangles with an index past the vertex count made empty on the card (so far) 0, read on the CPU as before: no pass or too large 3,"));
    }

    /// The pass is asked only for R16 and R32 indices the card writes:
    /// others are read on the CPU as before; packed vertices the card
    /// writes are too, counted apart; and the pass's buffer is refused at
    /// the cap as the scratch would be, the structure with it.
    #[test]
    fn only_indices_the_card_writes_go_to_the_pass() {
        let mut fake = Fake::new();
        fake.card_pass = true;
        fake.card_wrote.push((0x50_0000, 0x1000));
        let mut p = Planner::new(512 << 20);
        p.skinned = true;
        // Not written by the card: copied, checked, no pass.
        let plain = p.plan(&mut fake, vec![bottom(0x4000_0000, 0xa, vec![tri(R16_UINT, R32G32B32_FLOAT, 6, 4)])], 1);
        assert!(plain.cards.is_empty());
        assert_eq!(plain.checks.len(), 1);
        // R32 indices the card writes: no skew.
        let ib = 0x50_0000;
        let wide = TitleGeometry { index_buffer: ib, ..tri(R32_UINT, R32G32B32_FLOAT, 3, 3) };
        let built = p.plan(&mut fake, vec![bottom(0x4000_1000, 0xa, vec![wide])], 1);
        assert_eq!(built.cards, [(CardIndices { from: HOST + ib, skew: 0, wide: true, triangles: 1, vertices: 3 }, 0)]);
        // Packed vertices the card writes: read on the CPU as before.
        let vb = 0x50_0100;
        let mut bytes = block([0.0; 3], 2, [1.0; 3]);
        for v in [packed(1, 2, 3), packed(4, 5, 6), packed(7, 8, 9)] {
            bytes.extend(dwords(&v));
        }
        fake.put(vb - BLOCK, bytes);
        let quantized = TitleGeometry { vertex_buffer: vb, vertex_stride: 8, ..tri(R16_UINT, QUANTIZED, 3, 3) };
        let packed_built = p.plan(&mut fake, vec![bottom(0x4000_2000, 0xa, vec![quantized])], 1);
        assert!(packed_built.cards.is_empty());
        assert_eq!(p.window.card_other, 1);
        assert_eq!(p.window.card_geometries, 1);
        // No room under the cap for the pass's buffer: refused at the cap.
        let mut small = Planner::new(4 << 20);
        small.skinned = true;
        let mut fake = Fake::new();
        fake.card_pass = true;
        fake.card_wrote.push((IB, 4 << 20));
        // 400,000 triangles: 4.8 MB of checked indices, past a 4 MiB cap.
        let many = tri(R16_UINT, R32G32B32_FLOAT, 3 * 400_000, 4);
        let refused = small.plan(&mut fake, vec![bottom(0x4000_0000, 0xa, vec![many])], 1);
        assert!(refused.ops.is_empty() && refused.cards.is_empty());
        assert_eq!(small.window.refused[Refusal::Cap as usize], 1);
        assert!(fake.card_grows.is_empty());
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

    /// The instances' bottom levels' addresses of the first top-level op.
    fn named_in(batch: &Batch) -> Vec<u64> {
        let op = batch.ops.iter().find(|o| matches!(o.inputs, HostInputs::Top { .. })).unwrap();
        let HostInputs::Top { instances, .. } = &op.inputs else { unreachable!() };
        instances.chunks_exact(INSTANCE).map(address_at).collect()
    }

    /// `VICTORY_HOST_RT_COMPACT`: a bottom level the title never updates is
    /// built to be compacted and its compacted size asked for; once its
    /// list has run, the next batch copies it compacted ahead of its builds,
    /// and once that list is submitted the copy takes the source's address
    /// (top levels planned before name the source); the source is held by
    /// the copy's list until it is reset, then goes KEEP_FRAMES on.
    #[test]
    fn bottom_levels_are_compacted_once_their_list_has_run() {
        let mut fake = Fake::new();
        let mut p = Planner::new(512 << 20);
        p.compact = true;
        let (x, y, z, t) = (0x4000_0000u64, 0x4100_0000u64, 0x4200_0000u64, 0x7000_0000u64);
        // 1000 triangles: 51,000 bytes built (51,200 taken).
        let g = tri(57, 6, 3000, 10);
        let (built, r) =
            recorded(&mut p, &mut fake, vec![bottom(x, 0x8, vec![g]), bottom(y, 0x9, vec![g]), bottom(z, 0x8, vec![g])], 1, 1);
        assert_eq!((built.ops[0].flags, built.ops[0].postbuild), (0x8 | ALLOW_COMPACTION, Some(0)));
        assert_eq!(fake.prebuilds[0].0, 0x8 | ALLOW_COMPACTION);
        // One the title may update is not.
        assert_eq!((built.ops[1].flags, built.ops[1].postbuild), (0x9, None));
        assert_eq!(built.ops[2].postbuild, Some(1));
        assert_eq!(p.window.compact_asked, 2);
        let (source, id, len) = p.named(x).map(|s| (s.gpu, p.names[&x], s.span.len)).unwrap();
        assert_eq!(len, 51_200);
        // Its list has not run: nothing is copied.
        let (none, _none) = recorded(&mut p, &mut fake, vec![], 1, 2);
        assert!(none.copies.is_empty() && none.ops.is_empty());
        submitted(&p, &mut fake, &built, &r);
        fake.posted.insert(0, 20_000);
        // z saves too little.
        fake.posted.insert(1, 50_000);
        // The copy, ahead of a top level in the batch that names the
        // source still.
        let (copying, copied) = recorded(&mut p, &mut fake, vec![top(t, &[instance(x)])], 2, 3);
        assert_eq!(copying.copies.len(), 1);
        let c = copying.copies[0];
        assert_eq!((c.source, c.len, c.from), (source, 20_224, (id, 1)));
        assert_eq!(named_in(&copying), [source]);
        assert_eq!(p.window.compact_small, 1);
        assert!(p.pinned(id) && p.slots.len() == 2);
        assert_eq!(p.named(x).unwrap().gpu, source);
        // Submitted: the copy is named there; the top level that named the
        // source is left invalid with it (nothing keeps it).
        submitted(&p, &mut fake, &copying, &copied);
        p.frame(3);
        assert_eq!(p.named(x).unwrap().gpu, c.dest);
        assert_eq!((p.window.compacted, p.window.compact_saved), (1, 51_200 - 20_224));
        assert_eq!(p.window.invalidated, 1);
        let (after, _after) = recorded(&mut p, &mut fake, vec![top(t, &[instance(x)])], 3, 4);
        assert_eq!(named_in(&after), [c.dest]);
        // The source: held by the copy's list, then KEEP_FRAMES.
        assert!(p.held.iter().any(|h| h.2 == id));
        p.frame(3 + KEEP_FRAMES);
        assert!(p.held.iter().any(|h| h.2 == id));
        drop(copying);
        p.frame(3 + KEEP_FRAMES);
        assert!(p.held.is_empty());
        // A copy whose list is reset without a submission is let go of;
        // the source stays named.
        let w = 0x4300_0000;
        let (again, r) = recorded(&mut p, &mut fake, vec![bottom(w, 0x8, vec![g])], 10, 5);
        let slot = again.ops[0].postbuild.unwrap();
        submitted(&p, &mut fake, &again, &r);
        fake.posted.insert(slot, 10_000);
        let source = p.named(w).unwrap().gpu;
        let (copying, copied) = recorded(&mut p, &mut fake, vec![], 11, 6);
        assert_eq!(copying.copies.len(), 1);
        drop(copied);
        p.frame(12);
        assert_eq!(p.named(w).unwrap().gpu, source);
        assert_eq!(p.window.compact_gone, 1);
        assert!(p.copies.is_empty() && p.compactions.is_empty());
        let line = p.line();
        assert!(line.contains("refused none; compacted 1 (0.0 MiB saved), builds asking for their compacted size 3,"), "{line}");
        assert!(line.contains("(VICTORY_HOST_RT_COMPACT 1); ranges given back by their last use 0 (0.0 MiB) (VICTORY_HOST_RT_POOL first); evicted by age 0"), "{line}");
    }

    /// `VICTORY_HOST_RT_REBUILD`: a bottom level evicted by its age at the
    /// cap is set aside (a clone of it, ahead of the build that takes its
    /// range); a top level that names it again brings it back (a clone of
    /// the clone, ahead of the top level, which names it): the same
    /// structure, its sizes and signature, nothing read of title memory.
    /// Off: nothing set aside, nothing on the line, the instance masked.
    #[test]
    fn bottom_levels_evicted_at_the_cap_are_set_aside_and_brought_back() {
        for on in [false, true] {
            let mut fake = Fake::new();
            let mut p = Planner::new(CHUNK + (13 << 20));
            p.evict_after = Some(EVICT_FRAMES);
            p.aside_cap = on.then_some(ASIDE_MIB << 20);
            let big = |dest| bottom(dest, 0xa, vec![tri(57, 6, 900_000, 10)]);
            let (x, y, t) = (0x4000_0000u64, 0x4100_0000u64, 0x7000_0000u64);
            assert_eq!(p.plan(&mut fake, vec![big(x)], 1).ops.len(), 1);
            let (xid, xgpu) = (p.names[&x], p.named(x).unwrap().gpu);
            let (xsig, xpre) = (p.named(x).unwrap().signature.clone(), p.named(x).unwrap().prebuild);
            assert_eq!(p.plan(&mut fake, vec![top(t, &[instance(x)])], 10).ops.len(), 1);
            // x named by nothing for its frames: evicted for y.
            let later = 10 + EVICT_FRAMES + 2 * KEEP_FRAMES;
            let evicted = p.plan(&mut fake, vec![big(y)], later);
            assert_eq!(evicted.ops.len(), 1);
            assert!(p.named(x).is_none());
            assert_eq!(p.window.aged_out, 1);
            // The title names x again (it never built it again).
            let again = later + EVICT_FRAMES + 2 * KEEP_FRAMES;
            let (read, prebuilds) = (p.window.read, fake.prebuilds.len());
            let built = p.plan(&mut fake, vec![top(t, &[instance(x)])], again);
            check_planner(&p, "named again");
            assert_eq!(built.ops.len(), 1);
            let HostInputs::Top { instances, .. } = &built.ops[0].inputs else { panic!("not a top level") };
            if !on {
                // As before: x names nothing, the instance is masked.
                assert!(evicted.aside.is_empty() && built.aside.is_empty() && built.back.is_empty());
                assert_eq!((p.window.set_aside, p.window.unknown_by[EVICTED]), (0, 1));
                assert_eq!(address_at(instances), 0);
                assert!(p.named(x).is_none() && p.asides.is_empty() && p.aside.made == 0);
                assert!(!p.line().contains("set aside"));
                continue;
            }
            // Set aside: a clone of x's build, before y's build takes its
            // range (the same range: nothing of it left to carve).
            assert_eq!(evicted.aside.len(), 1);
            let out = evicted.aside[0];
            assert_eq!((out.source, out.from, out.len), (xgpu, (xid, 1), xpre.result.next_multiple_of(ALIGN)));
            assert_eq!(evicted.ops[0].dest, xgpu);
            assert!(p.unread.is_empty());
            // Brought back before the top level (y, named by nothing lately,
            // set aside for its room in turn), from x's clone.
            assert_eq!((built.aside.len(), built.back.len()), (1, 1));
            let back = built.back[0];
            assert_eq!((back.source, back.from, back.len), (out.dest, (out.built.0, 0), out.len));
            let restored = p.named(x).unwrap();
            assert!(restored.valid && restored.signature == xsig && restored.prebuild == xpre);
            assert_eq!((restored.gpu, back.built), (back.dest, (p.names[&x], 1)));
            assert_eq!(address_at(instances), back.dest);
            // Nothing read of title memory for it, nothing built but the
            // top level.
            assert_eq!((p.window.read, fake.prebuilds.len()), (read, prebuilds + 1));
            // (brought back: counted once its list is submitted, at the next
            // frame here)
            assert_eq!((p.window.set_aside, p.window.brought_back, p.window.aged_out), (2, 0, 2));
            assert_eq!((p.window.unknown_by[EVICTED], p.window.refused[Refusal::Cap as usize]), (0, 0));
            assert!(p.named(y).is_none() && p.aside_names.contains_key(&y) && !p.aside_names.contains_key(&x));
            // The list holds what it brought back until its reset (it may
            // run again, cloning again): not built in place, its range
            // given to nothing, nor x's clone's range.
            let xid2 = p.names[&x];
            assert!(p.pinned(xid2) && p.bringing.len() == 1 && p.aside_held.is_empty());
            p.frame(again + 1);
            assert_eq!(p.window.brought_back, 1);
            assert_eq!((p.bringing.len(), p.aside_read.len()), (0, 1));
            assert_eq!((p.aside.gpu(p.aside_read[0].1), p.aside_read[0].2), (out.dest, xid2));
            p.frame(again + 1 + KEEP_FRAMES);
            assert_eq!(p.aside_read.len(), 1);
            check_planner(&p, "read until the reset");
            drop(built);
            p.frame(again + 1 + KEEP_FRAMES);
            assert!(p.aside_read.is_empty() && !p.pinned(xid2));
            // The title's build at y refused: what was set aside there goes.
            p.refuse(y, Refusal::Unreadable, again + 1 + KEEP_FRAMES);
            assert!(p.asides.is_empty() && p.aside_names.is_empty());
            assert_eq!(p.window.aside_replaced, 1);
            let line = p.line();
            assert!(line.contains("; set aside as evicted by age 2 (28.6 MiB), evicted and not set aside: no aside room 0, not whole 0, as something else than a build of the title's may change them (updatable, vertices or transforms the card writes, indices our skinned pass takes, title memory not all read) 0/0/0/0; let go of from aside memory for room 0, as the title built where they were named 1, as their clone's list was discarded 0; brought back into the pool as a top level named them 1 (their lists submitted; compacted copies 0), waiting for their clone's list 0, no room in the pool 0 (not refusals at the cap, no top level shed for them), not brought back as the title memory they were built from changed 0 (1.7 MiB read to tell in "), "{line}");
            // (x's indices and vertices read again to prove it; its
            // vertices, 120 bytes, read at its build for that)
            assert!(line.contains(" ms; 0.0 MiB read at builds for it), their list discarded and set aside again 0, being brought back 0; set aside now 0 (0.0 MiB, named at 0 addresses) in 32.0 MiB made of 64 MiB"), "{line}");
            assert!(line.ends_with("(VICTORY_HOST_RT_REBUILD 64)") || line.contains("(VICTORY_HOST_RT_REBUILD 64);"), "{line}");
        }
    }

    /// `VICTORY_HOST_RT_REBUILD`: a bottom level that something else than a
    /// build of the title's may change is never set aside, only evicted as
    /// before (the instance that names it again masked): one built to take
    /// updates (the title refits it), one whose vertices or transform the
    /// card writes (the title's skinning), one whose indices our skinned
    /// pass takes on the card, one built from title memory the CPU cannot
    /// read (nothing proves it). Each counted on the line by why.
    #[test]
    fn bottom_levels_the_title_or_the_card_may_change_are_never_set_aside() {
        let (x, y, t) = (0x4000_0000u64, 0x4100_0000u64, 0x7000_0000u64);
        // (why, as [`Counters::aside_dynamic`] counts it)
        for why in 0..5usize {
            let mut fake = Fake::new();
            let mut p = Planner::new(CHUNK + (13 << 20));
            p.evict_after = Some(EVICT_FRAMES);
            p.aside_cap = Some(ASIDE_MIB << 20);
            // Every bottom level 14 MiB: two do not fit.
            fake.bulk = 14 << 20;
            let mut g = tri(57, 6, 3, 10);
            let mut flags = 0xa;
            match why {
                0 => flags = 0xb,
                1 => fake.card_wrote.push((VB + 24, 4)),
                2 => {
                    (p.skinned, fake.card_pass) = (true, true);
                    fake.card_wrote.push((IB, 6));
                }
                3 => g.vertex_buffer = 0x2000_0000,
                // A transform the card writes.
                _ => {
                    g.transform = 0x30_0000;
                    fake.card_wrote.push((0x30_0010, 4));
                }
            }
            assert_eq!(p.plan(&mut fake, vec![bottom(x, flags, vec![g])], 1).ops.len(), 1, "{why}");
            assert!(p.named(x).unwrap().kind & Kind::DYNAMIC != 0, "{why}");
            assert!(p.named(x).unwrap().proof.is_none(), "{why}");
            assert_eq!(p.plan(&mut fake, vec![top(t, &[instance(x)])], 10).ops.len(), 1);
            let later = 10 + EVICT_FRAMES + 2 * KEEP_FRAMES;
            let evicted = p.plan(&mut fake, vec![bottom(y, 0xa, vec![tri(57, 6, 3, 10)])], later);
            assert_eq!(evicted.ops.len(), 1, "{why}");
            assert!(evicted.aside.is_empty() && p.asides.is_empty() && p.aside.made == 0, "{why}");
            assert_eq!((p.window.aged_out, p.window.set_aside), (1, 0), "{why}");
            let mut counted = [0; 4];
            counted[[0, 1, 2, 3, 1][why]] = 1;
            assert_eq!(p.window.aside_dynamic, counted, "{why}");
            // Named again: masked, as before.
            let again = later + EVICT_FRAMES + 2 * KEEP_FRAMES;
            let built = p.plan(&mut fake, vec![top(t, &[instance(x)])], again);
            let HostInputs::Top { instances, .. } = &built.ops[0].inputs else { panic!("not a top level") };
            assert!(built.back.is_empty() && address_at(instances) == 0, "{why}");
            assert_eq!((p.window.unknown_by[EVICTED], p.window.brought_back), (1, 0), "{why}");
            check_planner(&p, &format!("{why}"));
        }
    }

    /// `VICTORY_HOST_RT_REBUILD`: a bottom level set aside comes back only
    /// while the title memory it was built from holds the same bytes (its
    /// indices the CPU read, its vertices the card reads in place): the
    /// title wrote other bytes there and named it again without building
    /// it again, so what the title holds there is no longer known; it goes,
    /// the instance masked as evicted. One whose bytes are the same comes
    /// back, a compacted copy counted as such.
    #[test]
    fn a_bottom_level_set_aside_comes_back_only_as_the_title_memory_it_was_built_from() {
        let (x, y, t) = (0x4000_0000u64, 0x4100_0000u64, 0x7000_0000u64);
        // (other bytes over its vertices, or over its indices)
        for changed in [None, Some((VB, 120)), Some((IB, 6))] {
            let mut fake = Fake::new();
            let mut p = Planner::new(CHUNK + (13 << 20));
            p.evict_after = Some(EVICT_FRAMES);
            p.aside_cap = Some(ASIDE_MIB << 20);
            fake.bulk = 14 << 20;
            let g = tri(57, 6, 3, 10);
            assert_eq!(p.plan(&mut fake, vec![bottom(x, 0xa, vec![g])], 1).ops.len(), 1);
            let proof = p.named(x).unwrap().proof.clone().unwrap();
            // Its indices (read for the build) and its vertices (read for
            // the proof only).
            assert_eq!(proof.iter().map(|r| (r.address, r.len)).collect::<Vec<_>>(), [(IB, 6), (VB, 120)]);
            assert_eq!(p.window.proof_read, 120);
            assert_eq!(p.plan(&mut fake, vec![top(t, &[instance(x)])], 10).ops.len(), 1);
            let later = 10 + EVICT_FRAMES + 2 * KEEP_FRAMES;
            let evicted = p.plan(&mut fake, vec![bottom(y, 0xa, vec![tri(57, 6, 3, 10)])], later);
            assert_eq!((evicted.aside.len(), p.window.set_aside), (1, 1));
            if let Some((at, len)) = changed {
                fake.put(at, vec![7; len]);
            }
            let again = later + EVICT_FRAMES + 2 * KEEP_FRAMES;
            let built = p.plan(&mut fake, vec![top(t, &[instance(x)])], again);
            let HostInputs::Top { instances, .. } = &built.ops[0].inputs else { panic!("not a top level") };
            p.frame(again + 1);
            assert!(p.window.back_proof_read != 0, "{changed:?}");
            if changed.is_some() {
                assert!(built.back.is_empty() && address_at(instances) == 0, "{changed:?}");
                assert_eq!((p.window.back_changed, p.window.brought_back, p.window.unknown_by[EVICTED]), (1, 0, 1));
                assert!(!p.aside_names.contains_key(&x) && p.named(x).is_none());
            } else {
                assert_eq!(built.back.len(), 1);
                assert_eq!(address_at(instances), built.back[0].dest);
                assert_eq!((p.window.back_changed, p.window.brought_back, p.window.back_compacted), (0, 1, 0));
                assert!(p.named(x).unwrap().proof.as_ref().is_some_and(|q| **q == *proof));
            }
            check_planner(&p, &format!("{changed:?}"));
        }
    }

    /// `VICTORY_HOST_RT_REBUILD` across lists: a bottom level set aside on a
    /// list not submitted is brought back by no other list until it is
    /// (the clone runs when that list does), and what is free of the range
    /// the clone reads is given to no other list before that either; once
    /// it is submitted, the next top level brings it back. One the pool has
    /// no room for stays set aside, and nothing is done at the cap for it.
    /// One brought back on a list discarded is set aside again; one whose
    /// clone's list is discarded goes when named. The aside range a list
    /// read to bring one back stays until that list is reset.
    #[test]
    fn a_bottom_level_set_aside_comes_back_only_after_its_clone() {
        let mut fake = Fake::new();
        let mut p = Planner::new(CHUNK + (13 << 20));
        p.evict_after = Some(EVICT_FRAMES);
        p.aside_cap = Some(ASIDE_MIB << 20);
        let (x, y, z, t) = (0x4000_0000u64, 0x4100_0000u64, 0x4200_0000u64, 0x7000_0000u64);
        // 15 MB, 10 MB and 4 MB built.
        let (gx, gy, gz) = (tri(57, 6, 900_000, 10), tri(57, 6, 600_000, 10), tri(57, 6, 240_000, 10));
        let (bx, r1) = recorded(&mut p, &mut fake, vec![bottom(x, 0xa, vec![gx])], 1, 1);
        submitted(&p, &mut fake, &bx, &r1);
        let xid = p.names[&x];
        let xspan = p.named(x).unwrap().span;
        let (bt, r2) = recorded(&mut p, &mut fake, vec![top(t, &[instance(x)])], 10, 2);
        submitted(&p, &mut fake, &bt, &r2);
        // y on list 3 (not submitted): x set aside there, y takes the
        // first 10 MB of its range; the rest the clone reads.
        let later = 10 + EVICT_FRAMES + 2 * KEEP_FRAMES;
        let (by, r3) = recorded(&mut p, &mut fake, vec![bottom(y, 0xa, vec![gy])], later, 3);
        assert_eq!((by.ops.len(), by.aside.len()), (1, 1));
        assert_eq!(by.aside[0].from, (xid, 1));
        let ylen = p.named(y).unwrap().span.len;
        let rest = Span { chunk: xspan.chunk, offset: xspan.offset + ylen, len: xspan.len - ylen };
        assert_eq!(p.unread.iter().map(|u| u.0).collect::<Vec<_>>(), [rest]);
        check_planner(&p, "set aside");
        // Another list names x: it waits, the instance is masked.
        let (bt4, _r4) = recorded(&mut p, &mut fake, vec![top(t, &[instance(x)])], later + 1, 4);
        assert!(bt4.back.is_empty());
        assert_eq!((p.window.back_waiting, p.window.brought_back, p.window.unknown_by[EVICTED]), (1, 0, 1));
        // Another list's build finds no room in what the clone reads.
        let (bz, _r5) = recorded(&mut p, &mut fake, vec![bottom(z, 0xa, vec![gz])], later + 2, 5);
        assert!(bz.ops.is_empty());
        assert_eq!(p.window.refused[Refusal::Cap as usize], 1);
        check_planner(&p, "unread");
        // List 3 submitted: the range is free again (its prelude cloned x,
        // once: a later run of list 3 clones nothing, so its own build of
        // y in x's range, or a later list's, cannot be read as x).
        submitted(&p, &mut fake, &by, &r3);
        let free = p.pool.free();
        p.frame(later + 2);
        assert!(p.unread.is_empty());
        assert_eq!(p.pool.free(), free + rest.len);
        // A top level on list 8 names x while the pool has no room for it
        // (y not old enough to be evicted): x stays set aside, and nothing
        // is done at the cap for it: no top level shed, nothing stale let
        // go of, no refusal.
        let (cap, unshed, shed) = (p.window.refused[Refusal::Cap as usize], p.window.unshed, p.window.shed_asked);
        let (bt8, r8) = recorded(&mut p, &mut fake, vec![top(t, &[instance(x)])], later + 3, 8);
        assert!(bt8.back.is_empty() && bt8.ops.len() == 1);
        assert_eq!(p.window.back_no_room, 1);
        assert_eq!((p.window.refused[Refusal::Cap as usize], p.window.unshed, p.window.shed_asked), (cap, unshed, shed));
        assert!(p.aside_names.contains_key(&x));
        submitted(&p, &mut fake, &bt8, &r8);
        // Then a top level on list 6 brings x back (y set aside for it).
        let at = later + 2 + EVICT_FRAMES + 2 * KEEP_FRAMES;
        let (bt6, r6) = recorded(&mut p, &mut fake, vec![top(t, &[instance(x)])], at, 6);
        assert_eq!((bt6.aside.len(), bt6.back.len()), (1, 1));
        assert_eq!(bt6.back[0].from, (by.aside[0].built.0, 0));
        let x6 = p.names[&x];
        assert!(p.named(x).is_some_and(|s| s.valid && s.mark.recording == 6));
        // (counted once list 6 is submitted)
        assert_eq!((p.window.brought_back, p.bringing.len()), (0, 1));
        check_planner(&p, "brought back");
        // List 6 discarded: x is set aside again as it was (its clone,
        // made on list 3, is whole), what was brought back goes; y, set
        // aside there (its clone never ran), goes when a top level names it.
        drop(r6);
        drop(bt6);
        p.frame(at + 1);
        assert!(p.named(x).is_none() && !p.structures.contains_key(&x6));
        assert_eq!(p.aside_names.get(&x), Some(&by.aside[0].built.0));
        assert_eq!((p.window.back_undone, p.window.brought_back, p.window.aside_lost), (1, 0, 0));
        check_planner(&p, "set aside again");
        // Once the range list 6 took is free again (its hold gone,
        // KEEP_FRAMES on), list 7 brings x back, and y is lost.
        let at = at + 1 + KEEP_FRAMES;
        let (bt7, r7) = recorded(&mut p, &mut fake, vec![top(t, &[instance(x), instance(y)])], at, 7);
        assert_eq!(bt7.back.len(), 1);
        assert_eq!(bt7.back[0].from, (by.aside[0].built.0, 0));
        assert_eq!(p.window.aside_lost, 1);
        assert!(p.named(x).is_some_and(|s| s.valid && s.mark.recording == 7));
        check_planner(&p, "brought back again");
        submitted(&p, &mut fake, &bt7, &r7);
        p.frame(at + 1);
        assert_eq!((p.window.brought_back, p.bringing.len()), (1, 0));
        assert!(p.asides.is_empty() && p.aside_names.is_empty());
        // Submitted, list 7 may run again until its reset, cloning x's
        // clone again: that range stays as it is until then (and
        // KEEP_FRAMES on), and x is not built in place.
        let x7 = p.names[&x];
        assert!(p.pinned(x7) && p.aside_read.len() == 1);
        p.frame(at + 1 + KEEP_FRAMES);
        assert_eq!(p.aside_read.len(), 1);
        drop(bt7);
        p.frame(at + 1 + KEEP_FRAMES);
        assert!(p.aside_read.is_empty() && !p.pinned(x7));
        check_planner(&p, "discarded");
    }

    /// `VICTORY_HOST_RT_REBUILD`: aside memory stays under its cap; the
    /// oldest set aside go for room (their addresses name nothing then),
    /// and one larger than a quarter of the cap is not set aside.
    #[test]
    fn the_oldest_set_aside_go_for_room() {
        let mut fake = Fake::new();
        let mut p = Planner::new(CHUNK + (13 << 20));
        p.evict_after = Some(EVICT_FRAMES);
        // Four of them (16 MiB buffers).
        p.aside_cap = Some(ASIDE_MIB << 20);
        let big = |dest| bottom(dest, 0xa, vec![tri(57, 6, 900_000, 10)]);
        let xs: Vec<u64> = (0..6).map(|k| 0x4000_0000 + (k << 24)).collect();
        let step = EVICT_FRAMES + 2 * KEEP_FRAMES;
        for (k, &x) in xs.iter().enumerate() {
            let built = p.plan(&mut fake, vec![big(x)], 1 + k as u64 * step);
            assert_eq!(built.ops.len(), 1);
            assert_eq!(built.aside.len(), usize::from(k > 0));
            check_planner(&p, &format!("{k}"));
        }
        assert_eq!((p.window.set_aside, p.window.aside_dropped, p.aside.made), (5, 1, ASIDE_MIB << 20));
        assert!(!p.aside_names.contains_key(&xs[0]) && p.aside_names.contains_key(&xs[1]));
        // The first went: masked as evicted; the second comes back.
        let t = 0x7000_0000;
        let built = p.plan(&mut fake, vec![top(t, &[instance(xs[0]), instance(xs[1])])], 1 + 6 * step);
        assert_eq!(built.back.len(), 1);
        // (counted as its list is submitted: at once here, seen at the frame)
        p.frame(1 + 6 * step);
        assert_eq!((p.window.brought_back, p.window.unknown_by[EVICTED]), (1, 1));
        check_planner(&p, "back");
        // Past a quarter of the cap: only evicted.
        let mut p = Planner::new(CHUNK + (13 << 20));
        p.evict_after = Some(EVICT_FRAMES);
        p.aside_cap = Some(32 << 20);
        p.plan(&mut fake, vec![big(xs[0])], 1);
        assert!(p.plan(&mut fake, vec![big(xs[1])], 1 + step).aside.is_empty());
        assert_eq!((p.window.aged_out, p.window.set_aside, p.window.aside_no_room, p.aside.made), (1, 0, 1, 0));
    }

    /// `VICTORY_HOST_RT_REBUILD`: with aside memory full, ones set aside go
    /// for room only where letting them go makes a free range of the room
    /// asked for (ones whose clone's list is still recorded stay, and cut
    /// the buffer): the fewest, of the oldest such run; where none does,
    /// none goes and the new one is not set aside.
    #[test]
    fn set_aside_ones_go_for_room_only_where_that_makes_room() {
        let mut fake = Fake::new();
        let mut p = Planner::new(512 << 20);
        // One 16 MiB buffer: at most 4 MiB each.
        p.aside_cap = Some(16 << 20);
        let sized = |mib: f64| tri(57, 6, ((mib * (1 << 20) as f64 - 1000.0) / 50.0).ceil() as u32 * 3, 10);
        let xs: Vec<u64> = (0..7).map(|k| 0x4000_0000 + (k << 24)).collect();
        let mibs = [3.0, 3.0, 3.0, 3.0, 3.0, 3.5, 3.9];
        for (&x, &m) in xs.iter().zip(&mibs) {
            assert_eq!(p.plan(&mut fake, vec![bottom(x, 0xa, vec![sized(m)])], 1).ops.len(), 1);
        }
        // Set aside on a list submitted (`done`) or still recorded: as
        // [`Planner::evict_unused`] does, but for which.
        let mut list = 100;
        let mut set = |p: &mut Planner, fake: &mut Fake, x: u64, done: bool| {
            list += 1;
            let mark = Mark::new(list);
            p.planning = Some(mark.clone());
            let id = p.names[&x];
            let set = p.set_aside(fake, id);
            (p.planning, p.setting_aside, p.reading) = (None, Vec::new(), Vec::new());
            if done {
                mark.state.store(SUBMITTED, Ordering::Release);
            }
            set
        };
        // a, c and e submitted, b and d not: 15 MiB, side by side, 1 MiB
        // free after e.
        for (k, done) in [true, false, true, false, true].into_iter().enumerate() {
            assert!(set(&mut p, &mut fake, xs[k], done), "{k}");
        }
        assert_eq!((p.aside.made, p.window.aside_dropped), (16 << 20, 0));
        // 3.5 MiB: only e goes (with the free MiB after it): not a and c
        // first, which make no such range between b and d.
        assert!(set(&mut p, &mut fake, xs[5], false));
        assert_eq!((p.window.set_aside, p.window.aside_dropped, p.window.aside_no_room), (6, 1, 0));
        for (k, &x) in xs[..6].iter().enumerate() {
            assert_eq!(p.aside_names.contains_key(&x), k != 4, "{k}");
        }
        // 3.9 MiB: no run of free and droppable ranges makes it (a and c
        // are 3 MiB each between ranges still recorded): none goes.
        assert!(!set(&mut p, &mut fake, xs[6], false));
        assert_eq!((p.window.set_aside, p.window.aside_dropped, p.window.aside_no_room), (6, 1, 1));
        assert!(p.aside_names.contains_key(&xs[0]) && p.aside_names.contains_key(&xs[2]));
    }

    #[test]
    fn rebuild_switch_reads_one_on_or_mib() {
        assert_eq!(rebuild_from(None), None);
        assert_eq!(rebuild_from(Some("0")), None);
        assert_eq!(rebuild_from(Some("off")), None);
        assert_eq!(rebuild_from(Some("yes")), None);
        assert_eq!(rebuild_from(Some("1000")), None);
        assert_eq!(rebuild_from(Some("1")), Some(64 << 20));
        assert_eq!(rebuild_from(Some(" on ")), Some(64 << 20));
        assert_eq!(rebuild_from(Some("128")), Some(128 << 20));
    }

    /// `VICTORY_HOST_RT_EVICT`: at the cap a bottom level no top level named
    /// for its frames goes, its memory given at once, before the build is
    /// refused; not one a list that traces it holds.
    #[test]
    fn at_the_cap_bottom_levels_named_by_none_lately_go_first() {
        let mut fake = Fake::new();
        // (a megabyte more than above for the uploads)
        let mut p = Planner::new(CHUNK + (13 << 20));
        p.evict_after = Some(EVICT_FRAMES);
        let big = |dest| bottom(dest, 0xa, vec![tri(57, 6, 900_000, 10)]);
        let (x, y, t) = (0x4000_0000u64, 0x4100_0000u64, 0x7000_0000u64);
        assert_eq!(p.plan(&mut fake, vec![big(x)], 1).ops.len(), 1);
        assert_eq!(p.plan(&mut fake, vec![top(t, &[instance(x)])], 10).ops.len(), 1);
        // Named lately: refused. (Each try uploads its indices, counted
        // against the cap for KEEP_FRAMES: the next try comes later.)
        let later = 10 + EVICT_FRAMES - 1;
        assert!(p.plan(&mut fake, vec![big(y)], later).ops.is_empty());
        assert_eq!((p.window.refused[Refusal::Cap as usize], p.window.aged_out), (1, 0));
        // Held by a list that traces it: refused.
        let (_, hold, _) = p.bind(t, 99).unwrap();
        assert!(p.plan(&mut fake, vec![big(y)], later + KEEP_FRAMES).ops.is_empty());
        assert_eq!((p.window.refused[Refusal::Cap as usize], p.window.aged_out), (2, 0));
        // Held no more: evicted, its range taken at once.
        drop(hold);
        let built = p.plan(&mut fake, vec![big(y)], later + 2 * KEEP_FRAMES);
        assert_eq!(built.ops.len(), 1);
        assert_eq!(fake.chunks.len(), 1);
        assert_eq!((p.window.refused[Refusal::Cap as usize], p.window.aged_out, p.window.aged_out_spared), (2, 1, 1));
        assert!(p.named(x).is_none() && p.held.is_empty());
        assert!(p.tlas(t).is_none());
        p.plan(&mut fake, vec![top(t, &[instance(x)])], 50);
        assert_eq!(p.window.unknown_by[EVICTED], 1);
        // Off: refused as before.
        let mut off = Planner::new(CHUNK + (12 << 20));
        let mut fake = Fake::new();
        off.plan(&mut fake, vec![big(x)], 1);
        assert!(off.plan(&mut fake, vec![big(y)], 100).ops.is_empty());
        assert_eq!(off.window.aged_out, 0);
    }

    /// `VICTORY_HOST_RT_POOL=tidy`: best fit, and a range let go of dated
    /// by its structure's last use.
    #[test]
    fn a_tidy_pool_takes_best_fit_and_dates_ranges_by_their_use() {
        for best in [false, true] {
            let mut pool = Pool { best, ..Pool::default() };
            pool.add(0x1000_0000, 4096, false);
            let a = pool.take(2048, false).unwrap();
            let _b = pool.take(1024, false).unwrap();
            let c = pool.take(1024, false).unwrap();
            pool.give(a);
            pool.give(c);
            assert_eq!(pool.take(1024, false).unwrap().offset, if best { 3072 } else { 0 });
        }
        for tidy in [false, true] {
            let mut fake = Fake::new();
            let mut p = Planner::new(512 << 20);
            p.set_tidy(tidy);
            let x = 0x4000_0000u64;
            p.plan(&mut fake, vec![bottom(x, 0xa, vec![tri(57, 6, 30, 10)])], 1);
            let free = p.pool.free();
            p.refuse(x, Refusal::Inputs, 20);
            p.frame(20);
            assert_eq!(p.pool.free() > free, tidy);
            assert_eq!(p.window.early, u64::from(tidy));
            p.frame(20 + KEEP_FRAMES);
            assert!(p.pool.free() > free && p.held.is_empty());
        }
    }

    #[test]
    fn pool_switches() {
        assert!(scratch_shared_with(None, true) && scratch_shared_with(Some(" "), true));
        assert!(!scratch_shared_with(Some("list"), true) && !scratch_shared_with(None, false));
        assert!(scratch_shared_with(Some("shared"), false));
        assert!(compact_from(Some("1")) && !compact_from(None) && !compact_from(Some("on")));
        assert!(tidy_from(Some("tidy")) && !tidy_from(None) && !tidy_from(Some("first")) && !tidy_from(Some("x")));
        assert_eq!(evict_from(Some("1")), Some(EVICT_FRAMES));
        assert_eq!(evict_from(Some("3")), Some(EVICT_LEAST));
        assert_eq!(evict_from(Some("60")), Some(60));
        assert!(evict_from(None).is_none() && evict_from(Some("off")).is_none() && evict_from(Some("x")).is_none());
        let p = Planner::new(512 << 20);
        assert!(!p.compact && !p.tidy && !p.pool.best && p.evict_after.is_none());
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
        Fill { address: t, gpu, len, stretch: false, ordered, view: 0, pending: p.pending(t), frame: p.now }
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

    /// The diner's cutscene (c2, 2026-12-01): the title records the
    /// tracer's dispatch before its frame's top-level build and submits the
    /// build list first. The top level named at the record is the frame
    /// before's, submitted: the bind is left to the submission all the
    /// same, and given there the frame's own build whatever order it gives
    /// its instances (while that one is not submitted, the one of the
    /// record: the tracer runs first). A build of a later frame is not the
    /// dispatch's. By the record alone (`VICTORY_HOST_RT_RECORD_ORDER=1`,
    /// or strict): the frame before's at the record, and for a bind left
    /// to the submission none, as before.
    #[test]
    fn a_dispatch_recorded_before_its_frames_build_is_given_that_build() {
        for (record_order, strict) in [(false, false), (true, false), (false, true)] {
            let mut fake = Fake::new();
            let mut p = Planner::new(512 << 20);
            (p.record_order, p.strict) = (record_order, strict);
            let (x, y, t) = (0x4000_0000, 0x4100_0000, 0x7000_0000);
            let one = || vec![tri(57, 6, 3, 3)];
            p.plan(&mut fake, vec![bottom(x, 0xa, one()), bottom(y, 0xa, one())], 1);
            let (b2, r2) = recorded(&mut p, &mut fake, vec![top(t, &[instance(x), instance(y)])], 2, LIST_A);
            r2.submitted();
            // Frame 3: the dispatch, then the frame's build with one
            // instance more.
            p.frame(3);
            let (gpu, _hold, taken) = deferred(&mut p, &mut fake, t, LIST_B).unwrap();
            let third = vec![top(t, &[instance(y), instance(x), instance(x)])];
            if record_order || strict {
                assert_eq!((gpu, taken), (b2.ops[0].dest, Taken::Now));
                assert_eq!((p.window.deferred, p.window.deferred_earlier), (0, 0));
                let fill = Fill { ordered: true, ..fill_of(&p, t, 0x9000_0000, 1 << 20, true) };
                let (_, r3) = recorded(&mut p, &mut fake, third, 3, LIST_A + 1);
                r3.submitted();
                let (r, held) = p.resolve(&fill, LIST_B);
                assert_eq!(r, res(AtSubmission::None(Miss::Shifted), None, false, true));
                assert!(held.is_none());
                assert_eq!((p.window.frames_own, p.window.shifted_by), (0, [1, 0, 0, 0]));
                assert!(p.frames_line().ends_with("earlier frame's 0, binds given at the submission the build recorded there in their own frame after them 0 (of them as the address's newest submitted, another named there since 0; ordered otherwise than the one at the record, given none before 0); VICTORY_HOST_RT_RECORD_ORDER 1"), "{}", p.frames_line());
                continue;
            }
            let Taken::Deferred(len) = taken else { panic!("left to the submission: {taken:?}") };
            assert_eq!((p.window.deferred, p.window.deferred_earlier), (1, 1));
            let fill = fill_of(&p, t, gpu, len, true);
            assert_eq!((fill.frame, fill.pending.map(|b| b.built)), (3, Some(2)));
            // No build there yet: the one of the record, named there still.
            let (r, held) = p.resolve(&fill, LIST_B);
            assert_eq!(r, res(AtSubmission::Own, Some(b2.ops[0].dest), false, false));
            drop(held);
            // The frame's build recorded, not submitted: the tracer's list
            // runs first, on the one of its record.
            let (b3, r3) = recorded(&mut p, &mut fake, third, 3, LIST_A + 1);
            let (r, held) = p.resolve(&fill, LIST_B);
            assert_eq!(r, res(AtSubmission::Own, Some(b2.ops[0].dest), false, true));
            drop(held);
            // Submitted before the tracer's list: the dispatch's own.
            r3.submitted();
            let (r, held) = p.resolve(&fill, LIST_B);
            assert_eq!(r, res(AtSubmission::Frame, Some(b3.ops[0].dest), false, true));
            drop(held);
            // Frame 4's build named there, not submitted: frame 3's is the
            // newest submitted, and the dispatch's own still.
            let (_, r4) = recorded(&mut p, &mut fake, vec![top(t, &[instance(x)])], 4, LIST_A + 2);
            let (r, held) = p.resolve(&fill, LIST_B);
            assert_eq!(r, res(AtSubmission::Frame, Some(b3.ops[0].dest), false, true));
            drop(held);
            // Frame 4's submitted: a later frame's build, ordered
            // otherwise, is not the dispatch's.
            r4.submitted();
            let (r, held) = p.resolve(&fill, LIST_B);
            assert_eq!(r, res(AtSubmission::None(Miss::Shifted), None, false, true));
            assert!(held.is_none());
            let w = &p.window;
            assert_eq!((w.own, w.newer, w.previous, w.none), (2, 2, 0, 1));
            assert_eq!((w.frames_own, w.frames_own_fell_back, w.frames_own_shifted), (2, 1, 2));
            assert_eq!(
                p.frames_line(),
                "host rt frame builds: dispatches recorded before their frame's top-level build: binds left to the \
                 submission as the top level named there, submitted, was an earlier frame's 1, binds given at the \
                 submission the build recorded there in their own frame after them 2 (of them as the address's \
                 newest submitted, another named there since 1; ordered otherwise than the one at the record, given \
                 none before 2); VICTORY_HOST_RT_RECORD_ORDER 0"
            );
        }
    }

    /// A dispatch recorded after its frame's build (the cell) is given at
    /// the record as before, and a build of the next frame submitted
    /// before its list is not its own frame's.
    #[test]
    fn a_dispatch_recorded_after_its_frames_build_is_judged_as_before() {
        let mut fake = Fake::new();
        let mut p = Planner::new(512 << 20);
        let (x, y, t) = (0x4000_0000, 0x4100_0000, 0x7000_0000);
        let one = || vec![tri(57, 6, 3, 3)];
        p.plan(&mut fake, vec![bottom(x, 0xa, one()), bottom(y, 0xa, one())], 1);
        let (b2, r2) = recorded(&mut p, &mut fake, vec![top(t, &[instance(x), instance(y)])], 2, LIST_A);
        r2.submitted();
        let (gpu, _hold, taken) = deferred(&mut p, &mut fake, t, LIST_B).unwrap();
        assert_eq!((gpu, taken), (b2.ops[0].dest, Taken::Now));
        assert_eq!(p.window.deferred_earlier, 0);
        // Left to the submission (its build not submitted at the record):
        // the next frame's build, ordered otherwise, is refused.
        let fill = fill_of(&p, t, 0x9000_0000, 1 << 20, true);
        assert_eq!((fill.frame, fill.pending.map(|b| b.built)), (2, Some(2)));
        let (_, r3) = recorded(&mut p, &mut fake, vec![top(t, &[instance(y), instance(x)])], 3, LIST_A + 1);
        r3.submitted();
        let (r, _) = p.resolve(&fill, LIST_B);
        assert_eq!(r, res(AtSubmission::None(Miss::Shifted), None, false, true));
        assert_eq!(p.window.frames_own, 0);
    }

    /// What a spliced view's top levels hold is told by the triangles of
    /// the bottom levels their instances are given, and those instances'
    /// masks, flags and translations; an instance given none is left out.
    #[test]
    fn a_views_top_levels_are_told_by_their_shape() {
        let mut fake = Fake::new();
        let mut p = Planner::new(512 << 20);
        let (x, y, t) = (0x4000_0000, 0x4100_0000, 0x7000_0000);
        p.plan(&mut fake, vec![bottom(x, 0xa, vec![tri(57, 6, 6, 4)]), bottom(y, 0xa, vec![tri(57, 6, 3, 3)])], 1);
        p.note_view(t, 2);
        let place = |blas: u64, at: [f32; 3], mask: u8, flags: u8| {
            let mut d = instance(blas);
            for (row, v) in at.iter().enumerate() {
                d[row * 16 + 12..row * 16 + 16].copy_from_slice(&v.to_le_bytes());
            }
            (d[INSTANCE_MASK], d[INSTANCE_FLAGS]) = (mask, flags);
            d
        };
        let descs = [
            place(x, [10.4, -20.0, 3.0], 0x01, 0x4),
            place(y, [-5.0, 7.0, 30.6], 0x03, 0x1),
            place(0x4f00_0000, [900.0; 3], 0xff, 0xff),
        ];
        p.plan(&mut fake, vec![top(t, &descs)], 2);
        let s = p.window.shapes[2];
        assert_eq!((s.triangles, s.masks, s.masks_all, s.flags), (3, 0x03, 0x01, 0x5));
        assert_eq!((s.lo, s.hi), ([-5, -20, 3], [10, 7, 31]));
        assert_eq!(p.window.shapes[0], ViewShape::default());
        let line = p.shapes_line();
        // (0x01 is outside both masks, 0x03 outside the gather's 0x58 only)
        assert_eq!((s.instances, s.unseen, s.card), (2, [1, 2], 0));
        assert!(
            line.ends_with(
                "; far 3 masks 0x03 (all 0x01) flags 0x05 box -5/-20/3 10/7/31 instances 2 unseen 1/2 card-changed 0 \
                 triangles 0 masks 0x00 (all 0x00) unseen 0/0"
            ),
            "{line}"
        );
        assert!(line.contains("): near 0 masks 0x00 (all 0x00) flags 0x00 box 0/0/0 0/0/0 instances 0 "), "{line}");
    }

    /// `VICTORY_HOST_RT_HIDE=card` (diagnostic): only the instances whose
    /// bottom level the card changes get mask 0 (counted), and only with
    /// `VICTORY_HOST_RT_REBUILD`, which sorts them; the others keep theirs.
    #[test]
    fn hiding_the_characters_masks_only_their_instances() {
        assert!(hide_card_from(Some("card")) && hide_card_from(Some(" card ")));
        for v in [None, Some(""), Some("0"), Some("off"), Some("1"), Some("peds")] {
            assert!(!hide_card_from(v), "{v:?}");
        }
        for (rebuild, hide) in [(true, true), (true, false), (false, true)] {
            let mut fake = Fake::new();
            let mut p = Planner::new(512 << 20);
            p.aside_cap = rebuild.then_some(ASIDE_MIB << 20);
            p.hide_card = hide;
            let (x, y, t) = (0x4000_0000, 0x4100_0000, 0x7000_0000);
            fake.card_wrote.push((VB + 24, 4));
            p.plan(&mut fake, vec![bottom(x, 0xa, vec![tri(57, 6, 6, 4)])], 1);
            fake.card_wrote.clear();
            p.plan(&mut fake, vec![bottom(y, 0xa, vec![tri(57, 6, 3, 3)])], 1);
            let masked = |blas: u64, mask: u8| {
                let mut d = instance(blas);
                d[INSTANCE_MASK] = mask;
                d
            };
            let built = p.plan(&mut fake, vec![top(t, &[masked(x, 0x12), masked(y, 0x40), masked(x, 0x00)])], 2);
            let HostInputs::Top { instances, .. } = &built.ops[0].inputs else { panic!("not a top level") };
            let masks: Vec<u8> = instances.chunks_exact(INSTANCE).map(|d| d[INSTANCE_MASK]).collect();
            let hidden = rebuild && hide;
            assert_eq!(masks, if hidden { vec![0, 0x40, 0] } else { vec![0x12, 0x40, 0] }, "{rebuild} {hide}");
            assert_eq!(p.window.hidden, u64::from(hidden), "{rebuild} {hide}");
            assert!(p.shapes_line().starts_with(&format!("host rt view shapes: instances hidden (VICTORY_HOST_RT_HIDE=card) {}; ", u64::from(hidden))));
        }
    }

    /// The view shapes line tells the instances whose bottom level the card
    /// changes (skinned peds and hair: `VICTORY_HOST_RT_REBUILD` sorts
    /// them by kind) from the others, with their masks and how many of them
    /// the probe tracer's near rays (0xda) and the cache gather's (0x58)
    /// cannot hit; without the switch nothing is of that kind.
    #[test]
    fn a_views_card_changed_instances_are_told_with_their_masks() {
        for rebuild in [true, false] {
            let mut fake = Fake::new();
            let mut p = Planner::new(512 << 20);
            p.aside_cap = rebuild.then_some(ASIDE_MIB << 20);
            let (x, y, t) = (0x4000_0000, 0x4100_0000, 0x7000_0000);
            // x's vertices the card writes (a skinned ped), y's it does not.
            fake.card_wrote.push((VB + 24, 4));
            p.plan(&mut fake, vec![bottom(x, 0xa, vec![tri(57, 6, 6, 4)])], 1);
            fake.card_wrote.clear();
            p.plan(&mut fake, vec![bottom(y, 0xa, vec![tri(57, 6, 3, 3)])], 1);
            assert_eq!(p.named(x).unwrap().kind & Kind::CARD_WRITTEN != 0, rebuild);
            p.note_view(t, 0);
            let masked = |blas: u64, mask: u8| {
                let mut d = instance(blas);
                d[INSTANCE_MASK] = mask;
                d
            };
            // Two peds: one only the probe rays see (0x02), one both (0x10);
            // a static wall both see (0x40).
            let descs = [masked(x, 0x02), masked(x, 0x10), masked(y, 0x40)];
            p.plan(&mut fake, vec![top(t, &descs)], 2);
            let s = p.window.shapes[0];
            assert_eq!((s.instances, s.unseen), (3, [0, 1]), "{rebuild}");
            let line = p.shapes_line();
            if rebuild {
                assert_eq!((s.card, s.card_triangles, s.card_masks, s.card_masks_all, s.card_unseen), (2, 4, 0x12, 0x00, [0, 1]));
                assert!(
                    line.contains(
                        "instances 3 unseen 0/1 card-changed 2 triangles 4 masks 0x12 (all 0x00) unseen 0/1; field "
                    ),
                    "{line}"
                );
            } else {
                assert_eq!((s.card, s.card_triangles, s.card_masks, s.card_unseen), (0, 0, 0, [0, 0]));
            }
        }
    }

    /// `VICTORY_HOST_RT_RECORD_ORDER`: by the record alone only for `1`.
    #[test]
    fn record_order_is_asked_with_1() {
        assert!(!record_order_from(None));
        assert!(!record_order_from(Some("")));
        assert!(!record_order_from(Some("0")));
        assert!(!record_order_from(Some("on")));
        assert!(record_order_from(Some("1")));
        assert!(record_order_from(Some(" 1 ")));
        assert!(Planner::new(1 << 20).frames_build());
    }

    /// `VICTORY_HOST_RT_STRICT`: the rules as they were only for `1`.
    #[test]
    fn strict_is_asked_with_1() {
        assert!(!strict_from(None));
        assert!(!strict_from(Some("")));
        assert!(!strict_from(Some("0")));
        assert!(!strict_from(Some("on")));
        assert!(strict_from(Some(" 1 ")));
        assert!(!Planner::new(1 << 20).strict);
    }

    /// The owner's default (ra, 2026-12-01: the submitting thread settles
    /// every flight, 0 pictures traced of 1,526): the title records its
    /// next frame's build at the address before this frame's build list is
    /// submitted, then that list is submitted, then the tracer's. The build
    /// at the record waits, kept as it was (the bottom level updated since
    /// goes into new memory), and the tracer's bind is given it at its
    /// submission as its own, whatever order the next build gives its
    /// instances. With `VICTORY_HOST_RT_STRICT=1`, as before: let go of
    /// when the next build was named, and the bind given none.
    #[test]
    fn a_build_passed_by_the_next_before_its_submission_is_still_the_dispatchs_own() {
        for strict in [false, true] {
            let mut fake = Fake::new();
            let mut p = Planner::new(512 << 20);
            p.strict = strict;
            let (x, y, t) = (0x4000_0000, 0x4100_0000, 0x7000_0000);
            let one = || vec![tri(57, 6, 3, 3)];
            let b1 = p.plan(&mut fake, vec![bottom(x, 0xb, one()), bottom(y, 0xa, one())], 1);
            assert_eq!(p.bind(t, LIST_B).err(), Some(Miss::NeverBuilt));
            // Frame 2's build, on a list not submitted: the tracer's bind
            // is left to its list's submission.
            let (b2, r2) = recorded(&mut p, &mut fake, vec![top(t, &[instance(x), instance(y)])], 2, LIST_A);
            let own = b2.ops[0].dest;
            let (gpu, _hold, taken) = deferred(&mut p, &mut fake, t, LIST_B).unwrap();
            let Taken::Deferred(len) = taken else { panic!("left to the submission: {taken:?}") };
            let fill = fill_of(&p, t, gpu, len, true);
            let (t2, x2, y2) = (p.names[&t], p.names[&x], p.names[&y]);
            // The title records frame 3 first: x updated, t built again
            // with its instances the other way round.
            let next = vec![bottom(x, 0x2b, one()), top(t, &[instance(y), instance(x)])];
            let (b3, _r3) = recorded(&mut p, &mut fake, next, 3, LIST_A + 1);
            assert_ne!(b3.ops[1].dest, own);
            assert_eq!(p.structures.contains_key(&t2), !strict);
            if !strict {
                // Frame 2's x stays as frame 2's top level read it.
                assert_ne!(b3.ops[0].dest, b1.ops[0].dest);
                assert!(p.structures[&x2].valid && p.structures[&t2].valid);
                assert_eq!(p.waits[&t].iter().map(|g| g.id).collect::<Vec<_>>(), [t2]);
                // Not submitted yet: not a previous top level, none given.
                let (r, held) = p.resolve(&fill, LIST_B);
                assert_eq!(r, res(AtSubmission::None(Miss::NotSubmitted), None, false, true));
                assert!(held.is_none() && p.goods.is_empty());
            }
            // Frame 2's build list is submitted, then the tracer's.
            r2.submitted();
            let (r, held) = p.resolve(&fill, LIST_B);
            if strict {
                assert_eq!(r, res(AtSubmission::None(Miss::NotSubmitted), None, false, true));
                assert!(held.is_none() && p.waits.is_empty() && p.goods.is_empty());
                let w = &p.window;
                assert_eq!((w.wait_kept, w.wait_promoted, w.fell_back, w.own, w.none), (0, 0, 0, 0, 1));
                assert!(p.wait_line().ends_with("VICTORY_HOST_RT_STRICT 1"));
                continue;
            }
            assert_eq!(r, res(AtSubmission::Own, Some(own), false, true));
            let mut held = held.unwrap();
            let mut ids = std::mem::take(&mut held.ids);
            ids.sort();
            let mut kept = vec![t2, x2, y2];
            kept.sort();
            assert_eq!(ids, kept);
            held.ids = ids;
            assert!(p.pinned(t2) && p.pinned(x2));
            assert!(p.waits.is_empty());
            assert_eq!(p.goods[&t].id, t2);
            let w = &p.window;
            assert_eq!((w.own, w.newer, w.previous, w.none, w.later, w.replaced), (1, 0, 0, 1, 0, 2));
            assert_eq!((w.wait_kept, w.wait_promoted, w.wait_gone, w.promoted), (1, 1, [0; WAIT_GONE.len()], 1));
            assert_eq!((w.fell_back, w.fell_back_own, w.fell_back_age, w.fell_back_oldest), (1, 1, 1, 1));
            assert_eq!(w.none_by, [0, 1, 0, 0, 0]);
            let line = p.wait_line();
            assert!(line.starts_with("host rt wait: top levels kept past their address's next build while not submitted 1 (waiting now 0; became previous once submitted 1; given up: invalid or discarded 0, a third build there first 0, too old 0, at the cap 0, a newer one submitted first 0); binds at their list's submission given the address's newest submitted top level 1 (of them their own build of the record, another named there since 1; its age in frames mean 1.0 most 1); given none there: never built 0, not submitted 1, retired 0, invalid 0, ordered otherwise 0 (of these their own build later in submission order 0; otherwise by: instance count 0, an id or contribution 0, bottom levels' addresses alone 0, no build at the record 0); VICTORY_HOST_RT_STRICT 0"), "{line}");
            // It is the address's previous top level now, under the rules
            // of one: a dispatch of another frame that reads which instance
            // it hit is refused it while the newest build orders its
            // instances otherwise, one that reads hit or miss is given it,
            // and past PREVIOUS_FRAMES neither is.
            assert_eq!(p.bind(t, LIST_B + 1).err(), Some(Miss::Shifted));
            let given = p.bind_for(t, LIST_B + 1, false, false, None).map(|(gpu, _, taken)| (gpu, taken));
            assert_eq!(given, Ok((own, Taken::Previous)));
            p.frame(2 + PREVIOUS_FRAMES + 1);
            assert_eq!(p.bind_for(t, LIST_B + 1, false, false, None).err(), Some(Miss::NotSubmitted));
            // The tracer's list reset: what it held is held no more.
            drop(held);
            p.frame(2 + PREVIOUS_FRAMES + 1);
            assert!(!p.pinned(t2) && !p.pinned(x2));
        }
    }

    /// What waits is handed out under the rules of any top level: not
    /// while a bottom level it names is on a list not submitted (and found
    /// built out of order when its own list is submitted first: invalid,
    /// let go of), and not one whose list was reset without a submission.
    #[test]
    fn a_waiting_top_level_is_not_given_before_its_bottom_levels_or_discarded() {
        let mut fake = Fake::new();
        let mut p = Planner::new(512 << 20);
        let (x, z, t) = (0x4000_0000, 0x4200_0000, 0x7000_0000);
        let one = || vec![tri(57, 6, 3, 3)];
        p.plan(&mut fake, vec![bottom(x, 0xa, one())], 1);
        assert!(p.bind(t, LIST_B).is_err());
        // Frame 2: z on a list of its own, t (naming z) on another.
        let (_, rz) = recorded(&mut p, &mut fake, vec![bottom(z, 0xa, one())], 2, LIST_A + 8);
        let (b2, r2) = recorded(&mut p, &mut fake, vec![top(t, &[instance(z)])], 2, LIST_A);
        let (gpu, _hold, taken) = deferred(&mut p, &mut fake, t, LIST_B).unwrap();
        let Taken::Deferred(len) = taken else { panic!("left to the submission") };
        let fill = fill_of(&p, t, gpu, len, true);
        let t2 = p.names[&t];
        let (_, _r3) = recorded(&mut p, &mut fake, vec![top(t, &[instance(x)])], 3, LIST_A + 1);
        assert_eq!(p.waits[&t].len(), 1);
        // z's list submitted, t's not: still waiting, none given.
        rz.submitted();
        let (r, held) = p.resolve(&fill, LIST_B);
        assert_eq!(r.given, AtSubmission::None(Miss::NotSubmitted));
        assert!(held.is_none() && p.waits[&t].len() == 1 && p.goods.is_empty());
        // Both submitted: given, frame 2's.
        r2.submitted();
        let (r, held) = p.resolve(&fill, LIST_B);
        assert_eq!(r, res(AtSubmission::Own, Some(b2.ops[0].dest), false, true));
        drop(held);

        // The same with t's list submitted before z's: built from memory
        // not built yet, invalid, never given.
        let mut p = Planner::new(512 << 20);
        p.plan(&mut fake, vec![bottom(x, 0xa, one())], 1);
        assert!(p.bind(t, LIST_B).is_err());
        let (_, rz) = recorded(&mut p, &mut fake, vec![bottom(z, 0xa, one())], 2, LIST_A + 8);
        let (_, r2) = recorded(&mut p, &mut fake, vec![top(t, &[instance(z)])], 2, LIST_A);
        let (gpu, _hold, taken) = deferred(&mut p, &mut fake, t, LIST_B).unwrap();
        let Taken::Deferred(len) = taken else { panic!("left to the submission") };
        let fill = fill_of(&p, t, gpu, len, true);
        let t2b = p.names[&t];
        let (_, _r3) = recorded(&mut p, &mut fake, vec![top(t, &[instance(x)])], 3, LIST_A + 1);
        r2.submitted();
        rz.submitted();
        let (r, held) = p.resolve(&fill, LIST_B);
        assert_eq!(r.given, AtSubmission::None(Miss::NotSubmitted));
        assert!(held.is_none() && p.waits.is_empty() && p.goods.is_empty());
        assert_eq!(p.window.late[Refusal::Order as usize], 1);
        assert_eq!(p.window.wait_gone[WAIT_INVALID], 1);
        assert!(!p.structures.contains_key(&t2b) && t2 != 0);

        // Its list reset without a submission: discarded, never given.
        let mut p = Planner::new(512 << 20);
        p.plan(&mut fake, vec![bottom(x, 0xa, one())], 1);
        assert!(p.bind(t, LIST_B).is_err());
        let (_, r2) = recorded(&mut p, &mut fake, vec![top(t, &[instance(x)])], 2, LIST_A);
        let (gpu, _hold, taken) = deferred(&mut p, &mut fake, t, LIST_B).unwrap();
        let Taken::Deferred(len) = taken else { panic!("left to the submission") };
        let fill = fill_of(&p, t, gpu, len, true);
        let (_, _r3) = recorded(&mut p, &mut fake, vec![top(t, &[instance(x)])], 3, LIST_A + 1);
        assert_eq!(p.waits[&t].len(), 1);
        drop(r2);
        let (r, held) = p.resolve(&fill, LIST_B);
        assert_eq!(r.given, AtSubmission::None(Miss::NotSubmitted));
        assert!(held.is_none() && p.waits.is_empty() && p.goods.is_empty());
        assert_eq!((p.window.late[Refusal::Discarded as usize], p.window.wait_gone[WAIT_INVALID]), (1, 1));
    }

    /// At most WAIT_MOST wait at an address (the oldest goes at the next
    /// build), the newest of them submitted is the previous one whatever
    /// the order their lists are submitted in (an older one submitted
    /// after it is passed), and one never submitted goes when it is too
    /// old to be a previous top level.
    #[test]
    fn waiting_top_levels_are_few_and_the_newest_submitted_is_the_previous_one() {
        let mut fake = Fake::new();
        let mut p = Planner::new(512 << 20);
        let (x, t) = (0x4000_0000, 0x7000_0000);
        p.plan(&mut fake, vec![bottom(x, 0xa, vec![tri(57, 6, 3, 3)])], 1);
        assert!(p.bind(t, LIST_B).is_err());
        let mut lists = Vec::new();
        let mut ids = Vec::new();
        for frame in 2..=5 {
            let (_, r) = recorded(&mut p, &mut fake, vec![top(t, &[instance(x)])], frame, LIST_A + frame);
            lists.push(r);
            ids.push(p.names[&t]);
            // (asked every frame, as the views do)
            assert_eq!(p.bind(t, LIST_B).err(), Some(Miss::NotSubmitted));
        }
        // Frames 3 and 4 wait, frame 5 is the newest, frame 2 went.
        assert_eq!(p.waits[&t].iter().map(|g| g.id).collect::<Vec<_>>(), ids[1..3]);
        assert_eq!(p.fresh[&t].id, ids[3]);
        assert!(!p.structures.contains_key(&ids[0]));
        assert_eq!((p.window.wait_kept, p.window.wait_gone[WAIT_MANY]), (3, 1));
        // Frame 4's list submitted before frame 3's: the previous one, and
        // frame 3's is passed.
        lists[2].submitted();
        let (gpu, hold, previous) = p.bind(t, LIST_B).unwrap();
        assert!(previous);
        assert_eq!((gpu, p.goods[&t].id), (p.structures[&ids[2]].gpu, ids[2]));
        drop(hold);
        assert!(p.waits.is_empty() && !p.structures.contains_key(&ids[1]));
        assert_eq!((p.window.wait_promoted, p.window.wait_gone[WAIT_PASSED]), (1, 1));
        lists[1].submitted();
        p.frame(5);
        assert_eq!(p.goods[&t].id, ids[2]);
        // Frame 5's submitted while named: the previous one, as ever.
        lists[3].submitted();
        p.frame(5);
        assert_eq!(p.goods[&t].id, ids[3]);
        assert_eq!(p.window.promoted, 2);

        // Never submitted: gone once too old to be given.
        let (_, _r6) = recorded(&mut p, &mut fake, vec![top(t, &[instance(x)])], 6, LIST_A + 6);
        assert_eq!(p.bind(t, LIST_B).map(|(_, _, previous)| previous), Ok(true));
        let (_, _r7) = recorded(&mut p, &mut fake, vec![top(t, &[instance(x)])], 7, LIST_A + 7);
        let waiting = p.waits[&t][0].id;
        p.frame(6 + PREVIOUS_FRAMES + STRETCH_FRAMES);
        assert_eq!(p.waits[&t].len(), 1);
        p.frame(7 + PREVIOUS_FRAMES + STRETCH_FRAMES);
        assert!(p.waits.is_empty() && !p.structures.contains_key(&waiting));
        assert_eq!(p.window.wait_gone[WAIT_OLD], 1);
    }

    /// At the cap, past the orphan budget, what waits and keeps structures
    /// named by nothing is given up before the newest top level is.
    #[test]
    fn at_the_cap_a_waiting_top_level_goes_before_the_newest() {
        let mut fake = Fake::new();
        let mut p = Planner::new(512 << 20);
        let (x, t) = (0x4000_0000, 0x7000_0000);
        let one = || vec![tri(57, 6, 3, 3)];
        p.plan(&mut fake, vec![bottom(x, 0xb, one())], 1);
        assert!(p.bind(t, LIST_B).is_err());
        let (_, _r2) = recorded(&mut p, &mut fake, vec![top(t, &[instance(x)])], 2, LIST_A);
        let (_, _r3) = recorded(&mut p, &mut fake, vec![bottom(x, 0x2b, one()), top(t, &[instance(x)])], 3, LIST_A + 1);
        let (_, _r4) = recorded(&mut p, &mut fake, vec![bottom(x, 0x2b, one()), top(t, &[instance(x)])], 4, LIST_A + 2);
        let newest = p.fresh[&t].id;
        assert_eq!(p.waits[&t].len(), 2);
        // Frame 2's and frame 3's top levels and their x: named by nothing.
        assert_eq!(p.structures.values().filter(|s| s.orphan).count(), 4);
        p.shed();
        p.shed();
        assert!(p.waits.is_empty());
        assert_eq!((p.window.wait_gone[WAIT_CAP], p.window.shed), (2, 2));
        assert_eq!(p.fresh[&t].id, newest);
        assert!(p.structures.values().all(|s| !s.orphan));
        // The newest keeps nothing named by nothing: it stays.
        p.shed();
        assert_eq!((p.fresh[&t].id, p.window.shed), (newest, 2));
    }

    /// At the cap, past the orphan budget, the newest top level of an
    /// address a dispatch asked for lately is given up last, and with it
    /// the bottom levels kept only for it: it is left invalid and the bind
    /// left to its list's submission is given none there (m89x, Series X).
    /// With [`Planner::spare`] it is spared (counted), and that bind is
    /// given it as its own; once no dispatch asked for the address within
    /// [`PREVIOUS_FRAMES`] it goes as before.
    #[test]
    fn at_the_cap_the_newest_top_level_a_view_asked_for_is_spared_with_the_switch() {
        assert_eq!([None, Some("1"), Some(" 1"), Some("0"), Some("on")].map(spare_from), [false, true, true, false, false]);
        for spare in [false, true] {
            let mut fake = Fake::new();
            let mut p = Planner::new(512 << 20);
            p.spare = spare;
            let (x, t) = (0x4000_0000, 0x7000_0000);
            let one = || vec![tri(57, 6, 3, 3)];
            p.plan(&mut fake, vec![bottom(x, 0xb, one())], 1);
            assert!(p.bind(t, LIST_B).is_err());
            // Frame 2's top level, named at a dispatch's record while its
            // list is not submitted: left to the submission.
            let (_, r2) = recorded(&mut p, &mut fake, vec![top(t, &[instance(x)])], 2, LIST_A);
            p.frame(2);
            let (gpu, _hold, taken) = p.bind_for(t, LIST_B, false, true, Some(&mut fake)).unwrap();
            let Taken::Deferred(len) = taken else { panic!("{taken:?}") };
            let newest = p.fresh[&t].id;
            let fill = Fill { address: t, gpu, len, stretch: false, ordered: true, view: 0, pending: p.pending(t), frame: 2 };
            // The title builds x again (the next frame's refit, recorded
            // before the tracer's list is submitted): the one frame 2's top
            // level names is kept only for it.
            let (_, _r3) = recorded(&mut p, &mut fake, vec![bottom(x, 0xb, one())], 3, LIST_A + 1);
            assert_eq!(p.structures.values().filter(|s| s.orphan).count(), 1);
            p.shed();
            if spare {
                assert_eq!((p.window.shed, p.window.spared, p.window.shed_by), (0, 1, [0; 3]));
                assert!(p.structures[&newest].valid);
            } else {
                assert_eq!((p.window.shed, p.window.shed_by, p.window.shed_asked), (1, [0, 0, 1], 1));
                assert_eq!((p.window.shed_freed, p.window.shed_invalidated), (1, 1));
                assert!(!p.structures[&newest].valid);
            }
            r2.submitted();
            let (r, _) = p.resolve(&fill, LIST_B);
            if spare {
                assert_eq!(r.given, AtSubmission::Own);
            } else {
                assert_eq!(r.given, AtSubmission::None(Miss::Invalid));
            }
            let line = p.shed_line();
            assert!(line.starts_with("host rt shed: at the cap past the orphan budget (64 MiB) given up: previous top levels 0, waiting 0, newest "), "{line}");
            assert!(line.ends_with(&format!("VICTORY_HOST_RT_SPARE {}", u8::from(spare))), "{line}");
            // No dispatch asks for it: given up as before.
            if spare {
                p.frame(3 + PREVIOUS_FRAMES);
                p.shed();
                assert_eq!((p.window.shed_by, p.window.shed_asked), ([1, 0, 0], 0), "the previous one, not asked lately");
            }
        }
    }

    /// A bind given none at its submission as a top level orders its
    /// instances otherwise is counted by how the two differ: the number of
    /// instances, an id or contribution, or the bottom levels' addresses
    /// alone.
    #[test]
    fn binds_refused_for_the_instance_order_are_counted_by_how_it_differs() {
        let mut fake = Fake::new();
        let mut p = Planner::new(512 << 20);
        let (x, y, t) = (0x4000_0000, 0x4100_0000, 0x7000_0000);
        let one = || vec![tri(57, 6, 3, 3)];
        let first = vec![bottom(x, 0xa, one()), bottom(y, 0xa, one()), top(t, &[instance(x), instance(y)])];
        let (_, r1) = recorded(&mut p, &mut fake, first, 1, LIST_A);
        assert!(p.bind(t, LIST_B).is_err());
        r1.submitted();
        p.frame(2);
        let mut other = instance(x);
        other[52..56].copy_from_slice(&3u32.to_le_bytes());
        let cases = [vec![instance(y), instance(x)], vec![other, instance(y)], vec![instance(x)]];
        for (n, instances) in cases.iter().enumerate() {
            let (_, _r) = recorded(&mut p, &mut fake, vec![top(t, instances)], 2, LIST_A + 1 + n as u64);
            let (gpu, _hold, taken) = deferred(&mut p, &mut fake, t, LIST_B + 1).unwrap();
            let Taken::Deferred(len) = taken else { panic!("left to the submission") };
            let (r, _) = p.resolve(&fill_of(&p, t, gpu, len, true), LIST_B + 1);
            assert_eq!(r.given, AtSubmission::None(Miss::Shifted), "case {n}");
        }
        // (addresses alone, an id or contribution, the count)
        assert_eq!(p.window.shifted_by, [1, 1, 1, 0]);
        assert_eq!((p.window.none_by, p.window.shifted_later), ([0, 0, 0, 0, 3], 3));
        assert!(p.wait_line().contains("ordered otherwise 3 (of these their own build later in submission order 3; otherwise by: instance count 1, an id or contribution 1, bottom levels' addresses alone 1, no build at the record 0)"));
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
            frame: 0,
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

    /// `VICTORY_HOST_RT_REFIT` and `VICTORY_HOST_RT_SCRATCH` as read; a
    /// planner as made records every refit.
    #[test]
    fn refit_and_scratch_switches() {
        assert!(refit_skip_from(None) && refit_skip_from(Some("")) && refit_skip_from(Some(" changed ")));
        assert!(!refit_skip_from(Some("always")));
        assert!(refit_skip_from(Some("never")));
        assert!(!scratch_shared_from(None) && !scratch_shared_from(Some("list")) && !scratch_shared_from(Some("1")));
        assert!(scratch_shared_from(Some("shared")));
        let p = Planner::new(512 << 20);
        assert!(!p.skip_refits && !p.scratch_shared);
    }

    /// The list of `batch` is submitted: its reads again from `fake`'s
    /// title memory (no shader writing), then its submission step.
    fn submitted(p: &Planner, fake: &mut Fake, batch: &Batch, recording: &Recording) {
        run_checks(&batch.checks, &p.sink, &mut |at, out| fake.read(at, out), &mut |_, _| false);
        recording.submitted();
    }

    /// What a structure's stamp says of its last build's reads.
    fn seen(p: &Planner, address: u64) -> Option<u8> {
        p.named(address).and_then(|s| s.stamp.as_ref()).map(|stamp| stamp.seen.load(Ordering::Acquire))
    }

    /// A refit is left out when its structure is a build of the bytes the
    /// refit would read: built from the same geometries, valid, every range
    /// read again now holding the bytes of that build's record. Left out,
    /// it records nothing, uploads nothing, takes no memory and leaves the
    /// top levels over it valid; when its list is submitted that build's
    /// reads must be confirmed and its own are done once more: other bytes
    /// there make the structure doubtful, and count against it.
    #[test]
    fn a_refit_that_reads_what_its_structure_was_built_from_is_left_out() {
        let mut fake = Fake::new();
        let mut p = Planner::new(512 << 20);
        p.skip_refits = true;
        let (x, t) = (0x4000_0000, 0x7000_0000);
        let vertices: Vec<u8> = (0..120u8).collect();
        fake.put(VB, vertices.clone());
        let g = tri(57, 6, 30, 10);
        // Built: the CPU read the indices (60 bytes); beside, the card
        // reads the vertices (9 strides and 12 bytes).
        let (built, r0) = recorded(&mut p, &mut fake, vec![bottom(x, 0xb, vec![g])], 1, LIST_A);
        assert_eq!(built.checks.len(), 1);
        assert_eq!(built.checks[0].regions.iter().map(|r| r.len).collect::<Vec<_>>(), [60]);
        assert_eq!(built.checks[0].beside, [Region::of(VB, &vertices)]);
        assert!(built.checks[0].stamp.is_some() && !built.checks[0].skipped);
        assert_eq!(seen(&p, x), Some(PENDING));
        let (gpu, builds, uploads) = (p.named(x).unwrap().gpu, p.named(x).unwrap().builds, fake.uploads.len());
        // The next frame's refit, recorded before that list is submitted
        // (the title's way): the same bytes, left out. A top level after it
        // names the structure as it is.
        let (skipped, r1) = recorded(&mut p, &mut fake, vec![bottom(x, 0x2b, vec![g]), top(t, &[instance(x)])], 2, LIST_B);
        assert_eq!(skipped.ops.len(), 1);
        let HostInputs::Top { instances, .. } = &skipped.ops[0].inputs else { panic!() };
        assert_eq!(address_at(instances), gpu);
        assert_eq!((p.window.refit, p.window.refit_skipped, p.window.skipped_ahead, p.window.skipped_geometries), (0, 1, 1, 1));
        assert_eq!((p.named(x).unwrap().gpu, p.named(x).unwrap().builds, p.window.refit_unsure), (gpu, builds, 0));
        // (the top level's instances alone were uploaded)
        assert_eq!(fake.uploads.len(), uploads + 1);
        // Its reads again at the submission, against the build's stamp:
        // the card's first, then the CPU's.
        assert_eq!(skipped.checks.len(), 1);
        assert!(skipped.checks[0].skipped && skipped.checks[0].stamp.is_some());
        assert_eq!(skipped.checks[0].regions.iter().map(|r| (r.address, r.len)).collect::<Vec<_>>(), [(VB, 120), (IB, 60)]);
        assert_eq!((skipped.checks[0].id, skipped.checks[0].build), (p.names[&x], builds));
        // The build's list is submitted (its reads confirmed), then the
        // refit's: nothing found.
        submitted(&p, &mut fake, &built, &r0);
        assert_eq!(seen(&p, x), Some(HELD));
        submitted(&p, &mut fake, &skipped, &r1);
        p.frame(3);
        assert_eq!((p.window.stamps_held, p.window.skips_late, p.window.late), (1, 0, [0; REFUSALS.len()]));
        assert!(p.named_tlas(t).is_some() && p.named(x).unwrap().valid);
        // Left out again in the next frame (not ahead of anything now):
        // the top level stays valid, and a list that traces it is given
        // it; held by that list, the structure still takes no new memory.
        let (hold_gpu, hold, _) = p.bind(t, LIST_A).unwrap();
        let structures = p.structures.len();
        let (skipped, r3) = recorded(&mut p, &mut fake, vec![Build { source: x, ..bottom(x, 0x2b, vec![g]) }], 3, LIST_B);
        assert!(skipped.ops.is_empty() && skipped.checks.len() == 1);
        assert_eq!((p.window.refit_skipped, p.window.skipped_ahead, p.window.invalidated, p.window.orphaned), (2, 1, 0, 0));
        assert_eq!((p.structures.len(), p.named(x).unwrap().gpu), (structures, gpu));
        assert_eq!(p.bind(t, LIST_A).map(|b| b.0).ok(), Some(hold_gpu));
        drop(hold);
        submitted(&p, &mut fake, &skipped, &r3);
        // Other geometries than it was built from (a vertex less), or
        // another dest than the one that names it: recorded.
        let (other, r4) = recorded(&mut p, &mut fake, vec![bottom(x, 0x2b, vec![tri(57, 6, 30, 9)])], 4, LIST_A);
        assert_eq!((other.ops.len(), p.window.refit_skipped, p.window.refit_moved), (1, 2, 0));
        submitted(&p, &mut fake, &other, &r4);
        let (back, r5) = recorded(&mut p, &mut fake, vec![bottom(x, 0x2b, vec![g])], 4, LIST_A);
        assert_eq!(back.ops.len(), 1);
        submitted(&p, &mut fake, &back, &r5);
        let y = 0x4001_0000;
        let (moved, r6) = recorded(&mut p, &mut fake, vec![Build { source: x, ..bottom(y, 0x2b, vec![g]) }], 5, LIST_A);
        assert_eq!((moved.ops.len(), p.window.refit_skipped, p.window.refit_unsure), (1, 2, 0));
        submitted(&p, &mut fake, &moved, &r6);
        // The title wrote a vertex: recorded, counted.
        let mut other_bytes = vertices.clone();
        other_bytes[119] ^= 1;
        fake.put(VB, other_bytes.clone());
        let (updated, r7) = recorded(&mut p, &mut fake, vec![bottom(x, 0x2b, vec![g])], 6, LIST_B);
        assert_eq!(updated.ops[0].flags & PERFORM_UPDATE, PERFORM_UPDATE);
        assert_eq!((p.window.refit_skipped, p.window.refit_moved), (2, 1));
        submitted(&p, &mut fake, &updated, &r7);
        p.frame(7);
        // Left out, and then the title writes before the list is
        // submitted: found there, the structure is doubtful (it should
        // have been refit) and the worse for it.
        let (skipped, r8) = recorded(&mut p, &mut fake, vec![bottom(x, 0x2b, vec![g])], 7, LIST_B);
        assert!(skipped.ops.is_empty());
        assert_eq!(p.window.refit_skipped, 3);
        fake.put(VB, vertices.clone());
        submitted(&p, &mut fake, &skipped, &r8);
        assert!(p.named(x).unwrap().valid);
        p.frame(8);
        assert_eq!((p.window.skips_late, p.window.late[Refusal::Changed as usize]), (1, 1));
        assert!(!p.named(x).unwrap().valid);
        assert_eq!(p.named(x).unwrap().doubts, 1);
        // Doubtful: its next refit is recorded, and valid.
        let (again, r9) = recorded(&mut p, &mut fake, vec![bottom(x, 0x2b, vec![g])], 8, LIST_B);
        assert_eq!(again.ops[0].flags & PERFORM_UPDATE, PERFORM_UPDATE);
        assert!(p.named(x).unwrap().valid);
        assert_eq!((p.window.refit_skipped, p.window.refit_unsure), (3, 1));
        // Once wrong, no refit of it is left out ahead of its last build's
        // submission any more: recorded.
        let (ahead, r10) = recorded(&mut p, &mut fake, vec![bottom(x, 0x2b, vec![g])], 8, LIST_A);
        assert_eq!((ahead.ops.len(), p.window.refit_skipped, p.window.refit_unsure), (1, 3, 2));
        submitted(&p, &mut fake, &again, &r9);
        submitted(&p, &mut fake, &ahead, &r10);
        p.frame(9);
        // That build submitted and its reads confirmed: left out.
        let (skipped, r11) = recorded(&mut p, &mut fake, vec![bottom(x, 0x2b, vec![g])], 9, LIST_B);
        assert!(skipped.ops.is_empty());
        assert_eq!((p.window.refit_skipped, p.window.skipped_ahead), (4, 1));
        // Wrong a second time: none is left out again, whatever is
        // confirmed.
        fake.put(VB, other_bytes.clone());
        submitted(&p, &mut fake, &skipped, &r11);
        p.frame(10);
        assert_eq!((p.window.skips_late, p.named(x).unwrap().doubts), (2, 2));
        let (real, r12) = recorded(&mut p, &mut fake, vec![bottom(x, 0x2b, vec![g])], 10, LIST_B);
        assert_eq!((real.ops.len(), p.window.refit_unsure), (1, 3));
        submitted(&p, &mut fake, &real, &r12);
        p.frame(11);
        assert_eq!(seen(&p, x), Some(HELD));
        let (never, _r13) = recorded(&mut p, &mut fake, vec![bottom(x, 0x2b, vec![g])], 11, LIST_B);
        assert_eq!((never.ops.len(), p.window.refit_skipped, p.window.refit_unsure), (1, 4, 4));
        // A structure built anew at the address is no better thought of.
        let (anew, _r14) = recorded(&mut p, &mut fake, vec![bottom(x, 0xb, vec![tri(57, 6, 30, 9)])], 12, LIST_B);
        assert_eq!((anew.ops.len(), p.named(x).unwrap().doubts), (1, 2));
        let line = p.line();
        assert!(
            line.contains(
                "; refits left out as they read what their structure was built from 4 (4 geometries not unpacked), \
                 recorded as they read other bytes 1 or as their structure's last build is not to be gone by 4, "
            ),
            "{line}"
        );
        assert!(
            line.contains(
                "left out before that build's reads were confirmed 1, left out and found wrong at their submission 2 \
                 (structures the worse for it 1), builds whose reads were confirmed there 8, updatable builds with no \
                 record of their reads: the card wrote there 0 unreadable 0 (VICTORY_HOST_RT_REFIT changed); of the pool free "
            ),
            "{line}"
        );
        assert!(line.contains("late changed 2;"), "{line}");
        assert!(line.contains("; build scratch in 0 buffers (VICTORY_HOST_RT_SCRATCH list); held by tracing lists 0 structures"), "{line}");
    }

    /// A refit left out ahead of its structure's last build's submission
    /// stands only if that build's reads are confirmed there, before the
    /// refit's own list is submitted: the title wrote between that build's
    /// record and its submission (the card read other bytes than the
    /// stamp's), or the refit's list is submitted first, and the structure
    /// is doubtful ("unconfirmed").
    #[test]
    fn a_refit_left_out_ahead_asks_for_its_structures_build_to_be_confirmed() {
        let (x, g) = (0x4000_0000, tri(57, 6, 30, 10));
        let vertices: Vec<u8> = (0..120u8).collect();
        for first in [false, true] {
            let mut fake = Fake::new();
            fake.put(VB, vertices.clone());
            let mut p = Planner::new(512 << 20);
            p.skip_refits = true;
            let (built, r0) = recorded(&mut p, &mut fake, vec![bottom(x, 0xb, vec![g])], 1, LIST_A);
            let (skipped, r1) = recorded(&mut p, &mut fake, vec![bottom(x, 0x2b, vec![g])], 2, LIST_B);
            assert!(skipped.ops.is_empty());
            assert_eq!((p.window.refit_skipped, p.window.skipped_ahead), (1, 1));
            if first {
                // The refit's list first: the build's reads are not
                // confirmed yet.
                submitted(&p, &mut fake, &skipped, &r1);
                submitted(&p, &mut fake, &built, &r0);
                assert_eq!(seen(&p, x), Some(HELD));
            } else {
                // Other vertices when the build's list is submitted, the
                // first again when the refit's is.
                fake.put(VB, vec![7; 120]);
                submitted(&p, &mut fake, &built, &r0);
                assert_eq!(seen(&p, x), Some(FAILED));
                fake.put(VB, vertices.clone());
                submitted(&p, &mut fake, &skipped, &r1);
            }
            p.frame(3);
            assert_eq!((p.window.late[Refusal::Unconfirmed as usize], p.window.skips_late), (1, 1));
            assert_eq!(p.window.late.iter().sum::<u64>(), 1);
            assert!(!p.named(x).unwrap().valid);
            assert_eq!(p.named(x).unwrap().doubts, 1);
            assert!(p.line().contains("late unconfirmed 1;"));
            // Its next refit is recorded and valid.
            let (refit, _r) = recorded(&mut p, &mut fake, vec![bottom(x, 0x2b, vec![g])], 3, LIST_B);
            assert_eq!((refit.ops.len(), p.window.refit, p.window.refit_skipped), (1, 1, 0));
            assert!(p.named(x).unwrap().valid);
        }
        // A build on a list reset without a submission: its structure
        // holds nothing of it, and nothing is left out against it.
        let mut fake = Fake::new();
        fake.put(VB, vertices.clone());
        let mut p = Planner::new(512 << 20);
        p.skip_refits = true;
        let (_, r0) = recorded(&mut p, &mut fake, vec![bottom(x, 0xb, vec![g])], 1, LIST_A);
        drop(r0);
        let (refit, _r) = recorded(&mut p, &mut fake, vec![bottom(x, 0x2b, vec![g])], 2, LIST_B);
        assert_eq!((refit.ops.len(), p.window.refit_skipped, p.window.refit_unsure), (1, 0, 1));
    }

    /// No stamp, so no refit left out: where the card ever wrote what it
    /// reads (shaders skin the vertices: title memory does not hold what
    /// the list reads), where title memory cannot be read, for a structure
    /// that takes no update, and without the switch. A build whose list
    /// finds other bytes beside its own reads at its submission, or shaders
    /// writing there, stays as valid as it was (the card read its copy in
    /// order): only its refits are recorded.
    #[test]
    fn refits_are_recorded_where_title_memory_does_not_tell_what_the_card_read() {
        let (x, g) = (0x4000_0000, tri(57, 6, 30, 10));
        let vertices: Vec<u8> = (0..120u8).collect();
        let refit_after = |p: &mut Planner, fake: &mut Fake, g: TitleGeometry| {
            let (built, r) = recorded(p, fake, vec![bottom(x, 0xb, vec![g])], 1, LIST_A);
            submitted(p, fake, &built, &r);
            p.frame(2);
            let (refit, r) = recorded(p, fake, vec![bottom(x, 0x2b, vec![g])], 2, LIST_B);
            r.submitted();
            (built, refit)
        };
        // The card wrote some of the vertices on its side.
        let mut fake = Fake::new();
        fake.put(VB, vertices.clone());
        fake.card_wrote.push((VB + 119, 1));
        let mut p = Planner::new(512 << 20);
        p.skip_refits = true;
        let (built, refit) = refit_after(&mut p, &mut fake, g);
        assert!(built.checks[0].stamp.is_none() && built.checks[0].beside.is_empty());
        assert_eq!((refit.ops.len(), p.window.refit, p.window.refit_skipped), (1, 1, 0));
        assert_eq!((p.window.unstamped_written, p.window.unstamped_unreadable, p.window.stamp_read), (2, 0, 0));
        // Written there only after the build's reads were confirmed.
        let mut fake = Fake::new();
        fake.put(VB, vertices.clone());
        let mut p = Planner::new(512 << 20);
        p.skip_refits = true;
        let (built, r) = recorded(&mut p, &mut fake, vec![bottom(x, 0xb, vec![g])], 1, LIST_A);
        submitted(&p, &mut fake, &built, &r);
        p.frame(2);
        fake.card_wrote.push((VB, 4));
        let (refit, _r) = recorded(&mut p, &mut fake, vec![bottom(x, 0x2b, vec![g])], 2, LIST_B);
        assert_eq!((refit.ops.len(), p.window.refit_skipped, p.window.refit_moved, p.window.unstamped_written), (1, 0, 1, 1));
        // Vertices the CPU cannot read (the card has a copy of them, as of
        // any title memory below 4 GiB here; the fake's title memory holds
        // none there).
        let mut fake = Fake::new();
        let mut p = Planner::new(512 << 20);
        p.skip_refits = true;
        let far = TitleGeometry { vertex_buffer: 0x90_0000, ..g };
        assert!(!fake.read(far.vertex_buffer, &mut [0; 120]));
        let (built, refit) = refit_after(&mut p, &mut fake, far);
        assert!(built.checks[0].stamp.is_none());
        assert_eq!((refit.ops.len(), p.window.refit_skipped, p.window.unstamped_unreadable), (1, 0, 2));
        // The title wrote the vertices between the record and the
        // submission, or shaders write them then: not confirmed, no late
        // refusal, valid; a refit after it is recorded though it reads the
        // bytes of the record again.
        for shaders in [false, true] {
            let mut fake = Fake::new();
            fake.put(VB, vertices.clone());
            let mut p = Planner::new(512 << 20);
            p.skip_refits = true;
            let (built, r) = recorded(&mut p, &mut fake, vec![bottom(x, 0xb, vec![g])], 1, LIST_A);
            assert!(built.checks[0].stamp.is_some());
            if !shaders {
                fake.put(VB, vec![7; 120]);
            }
            run_checks(&built.checks, &p.sink, &mut |at, out| fake.read(at, out), &mut |at, _| shaders && at == VB);
            r.submitted();
            p.frame(2);
            assert_eq!((p.window.stamps_held, p.window.late), (0, [0; REFUSALS.len()]));
            assert_eq!(seen(&p, x), Some(FAILED));
            assert!(p.named(x).unwrap().valid);
            fake.put(VB, vertices.clone());
            let (refit, _r) = recorded(&mut p, &mut fake, vec![bottom(x, 0x2b, vec![g])], 2, LIST_B);
            assert_eq!((refit.ops.len(), p.window.refit, p.window.refit_skipped, p.window.refit_unsure), (1, 1, 0, 1));
        }
        // A structure built to take no update has no stamp (its refits are
        // builds), and without the switch nothing is read for one.
        let mut fake = Fake::new();
        fake.put(VB, vertices.clone());
        let mut p = Planner::new(512 << 20);
        p.skip_refits = true;
        let (built, _r) = recorded(&mut p, &mut fake, vec![bottom(x, 0xa, vec![g])], 1, LIST_A);
        assert!(built.checks[0].stamp.is_none() && p.named(x).unwrap().stamp.is_none());
        let mut p = Planner::new(512 << 20);
        let (built, refit) = refit_after(&mut p, &mut fake, g);
        assert!(built.checks[0].stamp.is_none() && built.checks[0].beside.is_empty());
        assert_eq!((refit.ops.len(), refit.checks[0].skipped), (1, false));
        assert_eq!((p.window.refit, p.window.refit_skipped, p.window.stamp_read, p.window.stamps_held), (1, 0, 0, 0));
        assert!(p.line().contains("(VICTORY_HOST_RT_REFIT always)"));
    }

    /// Ranges are read as one where they overlap or lie at most
    /// [`SPAN_GAP`] bytes apart.
    #[test]
    fn near_ranges_are_one() {
        assert_eq!(near_ranges(vec![(500, 10), (100, 8), (112, 20), (132, 6), (100, 8)]), [(100, 38), (500, 10)]);
        assert_eq!(near_ranges(vec![(0, 10), (10 + SPAN_GAP, 1), (12 + 2 * SPAN_GAP, 1)]), [(0, 11 + SPAN_GAP), (12 + 2 * SPAN_GAP, 1)]);
        assert_eq!(near_ranges(vec![(0, 100), (10, 5)]), [(0, 100)]);
        // Not past the most one read takes.
        assert_eq!(near_ranges(vec![(0, MOST_READ), (MOST_READ, 1)]), [(0, MOST_READ), (MOST_READ, 1)]);
        assert!(near_ranges(Vec::new()).is_empty());
    }

    /// What the stamp holds beside the vertices: a geometry's transform
    /// (48 bytes the card reads), and for packed geometry what the CPU
    /// read, a meshlet buffer's header, table and indices as one span (read
    /// once more for it). A transform the title moved is a refit recorded.
    #[test]
    fn a_stamp_holds_transforms_and_what_the_cpu_read() {
        let mut fake = Fake::new();
        let mut p = Planner::new(512 << 20);
        p.skip_refits = true;
        let (x, y, matrix) = (0x4000_0000, 0x4001_0000, 0x50_0000);
        fake.put(VB, vec![3; 120]);
        fake.put(matrix, vec![1; 48]);
        let g = TitleGeometry { transform: matrix, ..tri(57, 6, 30, 10) };
        let vb = 0x30_0020;
        let mut bytes = block([0.0; 3], 2, [1.0; 3]);
        for v in [packed(1, 2, 3), packed(4, 5, 6), packed(7, 8, 9)] {
            bytes.extend(dwords(&v));
        }
        fake.put(vb - BLOCK, bytes);
        let ib = 0x40_0000;
        fake.put(ib, meshlets(&[[0, 0, 0, 0]], &[word([2, 1, 0], 0)], 0, 0, &[0, 1, 2]));
        let q = TitleGeometry { vertex_buffer: vb, index_buffer: ib, vertex_stride: 8, ..tri(MESHLETS, QUANTIZED, 3, 3) };
        let plain = TitleGeometry { vertex_buffer: vb, index_buffer: 0, vertex_stride: 8, ..tri(0, QUANTIZED, 0, 3) };
        let z = 0x4002_0000;
        let all = |flags| vec![bottom(x, flags, vec![g]), bottom(y, flags, vec![q]), bottom(z, flags, vec![plain])];
        let (built, r) = recorded(&mut p, &mut fake, all(0xb), 1, LIST_A);
        let places = |regions: &[Region]| regions.iter().map(|r| (r.address, r.len)).collect::<Vec<_>>();
        assert_eq!(places(&built.checks[0].beside), [(VB, 120), (matrix, 48)]);
        // The block and vertices; the meshlets' header, table and indices,
        // and beside them the buffer whole.
        assert_eq!(places(&built.checks[1].regions), [(vb - BLOCK, 56), (ib, 8), (ib + 12, 20), (ib + 32, 6)]);
        assert_eq!(places(&built.checks[1].beside), [(ib, 38)]);
        assert!(built.checks[2].stamp.is_some() && built.checks[2].beside.is_empty());
        assert_eq!(places(&built.checks[2].regions), [(vb - BLOCK, 56)]);
        submitted(&p, &mut fake, &built, &r);
        p.frame(2);
        assert_eq!(p.window.stamps_held, 3);
        let (uploads, staged) = (fake.uploads.len(), p.window.staged);
        let (skipped, r) = recorded(&mut p, &mut fake, all(0x2b), 2, LIST_B);
        assert!(skipped.ops.is_empty() && skipped.built.is_empty());
        assert_eq!((p.window.refit_skipped, p.window.quantized, p.window.meshlets), (3, 2, 1));
        assert_eq!((fake.uploads.len(), p.window.staged), (uploads, staged));
        assert_eq!(places(&skipped.checks[1].regions), [(vb - BLOCK, 56), (ib, 38)]);
        submitted(&p, &mut fake, &skipped, &r);
        // A byte between the meshlets' header and their table (unread by
        // the builder) is in the span: its refit is recorded, nothing is
        // doubtful.
        let mut buffer = meshlets(&[[0, 0, 0, 0]], &[word([2, 1, 0], 0)], 0, 0, &[0, 1, 2]);
        buffer[9] ^= 1;
        fake.put(ib, buffer);
        let (moved, r) = recorded(&mut p, &mut fake, vec![bottom(y, 0x2b, vec![q])], 2, LIST_B);
        assert_eq!((moved.ops.len(), p.window.refit, p.window.refit_moved), (1, 1, 1));
        submitted(&p, &mut fake, &moved, &r);
        p.frame(3);
        (p.window.refit, p.window.refit_moved, p.window.refit_skipped) = (0, 0, 0);
        fake.put(matrix, vec![2; 48]);
        let (moved, _r) = recorded(&mut p, &mut fake, all(0x2b), 3, LIST_B);
        assert_eq!((moved.ops.len(), p.window.refit, p.window.refit_skipped, p.window.refit_moved), (1, 1, 2, 1));
        assert_eq!(p.window.late, [0; REFUSALS.len()]);
    }

    /// What the card holds at a host GPU address in [`Card`]: the build
    /// `build` of the structure `id`, written by the `serial`th op run, and
    /// what it read: a top level's bottom levels (address and the serial of
    /// what was there), nothing for a bottom level; `None` for a top level
    /// that read an instance's bottom level in memory nothing was built in.
    #[derive(Clone, Debug, PartialEq, Eq)]
    struct OnCard {
        id: u64,
        build: u64,
        serial: u64,
        read: Option<Vec<(u64, u64)>>,
        /// Its bytes: what overlaps them is written over.
        len: u64,
        /// The build whose bytes it holds: its own, or for a copy (a
        /// compaction, a bottom level set aside or brought back) its
        /// source's.
        of: (u64, u64),
    }

    /// The card as the lists submitted so far leave it: the ops run in
    /// submission order, each list's prelude before its own. And per
    /// bottom level set aside (its [`Aside`] id) the build whose bytes its
    /// clone took.
    #[derive(Default)]
    struct Card {
        at: HashMap<u64, OnCard>,
        serial: u64,
        aside: HashMap<u64, (u64, u64)>,
    }

    /// What a copy before a batch's builds is ([`Batch`]).
    #[derive(Clone, Copy, Debug)]
    enum Copied {
        Aside,
        Compacted,
        Back,
    }

    impl Card {
        /// `len` bytes at `at` are written: what lay there or overlaps them
        /// is no more.
        fn clear(&mut self, at: u64, len: u64) {
            self.at.retain(|&a, c| a == at || a + c.len.max(1) <= at || at + len.max(1) <= a);
        }

        /// The op `op`, the build `built` of a structure of `len` bytes, runs.
        fn run(&mut self, op: &Op, built: (u64, u64), len: u64) {
            self.clear(op.dest, len);
            self.serial += 1;
            let whole = |c: &&OnCard| c.read.is_some();
            let read = match &op.inputs {
                HostInputs::Top { instances, .. } => instances
                    .chunks_exact(INSTANCE)
                    .map(address_at)
                    .filter(|&a| a != 0)
                    .map(|a| self.at.get(&a).filter(whole).map(|c| (a, c.serial)))
                    .collect(),
                // (an update's source built before it is the title's own
                // order to keep: its lists name both)
                HostInputs::Bottom(_) => Some(Vec::new()),
            };
            self.at.insert(op.dest, OnCard { id: built.0, build: built.1, serial: self.serial, read, len, of: built });
        }

        /// A compacting copy (or a clone setting a bottom level aside or
        /// bringing it back) runs: whole if its source holds the build it
        /// was planned for, built whole. The build whose bytes it holds.
        fn copy(&mut self, c: &CompactCopy) -> Option<(u64, u64)> {
            let of = self.at.get(&c.source).filter(|s| (s.id, s.build) == c.from && s.read.is_some()).map(|s| s.of);
            self.clear(c.dest, c.len);
            self.serial += 1;
            let read = of.map(|_| Vec::new());
            let of_ = of.unwrap_or(c.built);
            self.at.insert(c.dest, OnCard { id: c.built.0, build: c.built.1, serial: self.serial, read, len: c.len, of: of_ });
            of
        }

        /// A stand-in at `gpu` filled in a prelude: a clone of what is at
        /// `source`, or an empty top level.
        fn fill(&mut self, gpu: u64, len: u64, source: Option<u64>) {
            self.clear(gpu, len);
            self.serial += 1;
            let clone = match source {
                Some(s) => self.at.get(&s).cloned(),
                None => Some(OnCard { id: 0, build: 0, serial: self.serial, read: Some(Vec::new()), len, of: (0, 0) }),
            };
            match clone {
                Some(c) => self.at.insert(gpu, OnCard { len, ..c }),
                None => self.at.remove(&gpu),
            };
        }

        /// Whether a ray traced now in the top level at `gpu` walks only
        /// memory built whole: the build `want` of a structure if one is
        /// asked, built from bottom levels built before it and not written
        /// since. Else what is wrong.
        fn traced(&self, gpu: u64, want: Option<(u64, u64)>) -> Result<(), String> {
            let c = self.at.get(&gpu).ok_or("nothing was built there")?;
            if want.is_some_and(|w| w != (c.id, c.build)) {
                return Err(format!("the build {:?} is there, not {want:?}", (c.id, c.build)));
            }
            let read = c.read.as_ref().ok_or("it read a bottom level not built yet")?;
            for &(a, serial) in read {
                match self.at.get(&a) {
                    Some(b) if b.serial == serial && b.read.is_some() => {}
                    other => return Err(format!("its bottom level at {a:#x} was written since: {other:?}")),
                }
            }
            Ok(())
        }
    }

    /// One of the title's lists in [`what_a_tracer_is_given_is_built_whole_on_the_card`]:
    /// its steps in the order recorded, the title addresses its builds write
    /// (each with its place among all the builds recorded, and whether it is
    /// a bottom level's), the binds left to its submission, what it holds,
    /// and the frame it was submitted in.
    struct Listed {
        recording: u64,
        frame: u64,
        steps: Vec<Step>,
        writes: Vec<(u64, u64, bool)>,
        fills: Vec<Fill>,
        /// Per fill: the frame of its dispatch and how many top-level
        /// builds the title had recorded by then ([`TopLog`]).
        dispatched: Vec<(u64, usize)>,
        holds: Vec<Hold>,
        submitted: Option<u64>,
        /// The geometry records given beside the top levels its dispatches
        /// were given at their record ([`georecord_for`]): their GPU
        /// addresses and bytes, read by the list until it is reset.
        records: Vec<(u64, Arc<[u8]>)>,
    }

    /// The title's top-level builds in the order recorded: the structure's
    /// id and build, and the frame.
    type TopLog = Vec<((u64, u64), u64)>;

    /// Whether the build `want` is, by the title's own record ([`TopLog`]),
    /// the build of the frame of the dispatch `at` (its frame and the
    /// builds recorded by then) recorded after it, the build named at the
    /// dispatch's record (`pending`) being an earlier frame's.
    fn frames_own(log: &TopLog, at: (u64, usize), pending: Option<Pending>, want: (u64, u64)) -> bool {
        let frame_of = |b: (u64, u64)| log.iter().position(|l| l.0 == b).map(|n| (n, log[n].1));
        match (pending.and_then(|p| frame_of((p.id, p.builds))), frame_of(want)) {
            (Some((_, before)), Some((n, frame))) => before < at.0 && frame == at.0 && n >= at.1,
            _ => false,
        }
    }

    enum Step {
        /// Builds: each op with its structure's id, build and bytes, the
        /// copies before them (by kind), what the list's submission step
        /// holds, and the reads it does again there.
        Built(Vec<(Op, (u64, u64), u64)>, Vec<(CompactCopy, Copied)>, Recording, Vec<Check>),
        /// A spliced dispatch tracing the top level at this host address:
        /// that build of a structure, or a stand-in.
        Trace(u64, Option<(u64, u64)>),
    }

    /// A list not submitted that holds an earlier build at a title address
    /// the list `l` builds at too: the title submits that one first (it
    /// builds a structure before it updates it or builds it again).
    fn blocker(lists: &[Listed], l: usize) -> Option<usize> {
        let mine = &lists[l].writes;
        (0..lists.len()).find(|&o| {
            o != l
                && lists[o].submitted.is_none()
                && lists[o].writes.iter().any(|&(a, n, _)| mine.iter().any(|&(b, m, _)| a == b && n < m))
        })
    }

    /// What the planner keeps is counted once per top level that keeps it,
    /// what waits is few, ordered and between the previous and the newest
    /// one, and no two ranges of the pool handed out overlap.
    fn check_planner(p: &Planner, at: &str) {
        let mut keeps: HashMap<u64, u32> = HashMap::new();
        for g in p.goods.values().chain(p.fresh.values()).chain(p.waits.values().flatten()) {
            for i in &g.ids {
                *keeps.entry(*i).or_insert(0) += 1;
                assert!(p.structures.contains_key(i), "{at}: {i} is kept and gone");
            }
        }
        assert_eq!(p.keeps, keeps, "{at}");
        for (a, q) in &p.waits {
            assert!(!q.is_empty() && q.len() <= WAIT_MOST && q.windows(2).all(|w| w[0].id < w[1].id), "{at}");
            assert!(p.goods.get(a).is_none_or(|g| g.id < q[0].id), "{at}: waiting behind the previous one");
            assert!(p.fresh.get(a).is_none_or(|f| f.id > q[q.len() - 1].id), "{at}: waiting ahead of the newest");
            assert!(!p.strict, "{at}");
        }
        let mut spans: Vec<Span> = p.structures.values().map(|s| s.span).collect();
        spans.extend(p.held.iter().map(|h| h.1));
        spans.extend(p.stand_ins.values().map(|s| s.1));
        // (ranges a clone setting a bottom level aside still reads)
        spans.extend(p.unread.iter().map(|h| h.0));
        for (i, c) in p.pool.chunks.iter().enumerate() {
            spans.extend(c.free.iter().map(|(&offset, &len)| Span { chunk: i, offset, len }));
        }
        spans.sort_by_key(|s| (s.chunk, s.offset));
        for w in spans.windows(2) {
            assert!(w[0].chunk != w[1].chunk || w[0].offset + w[0].len <= w[1].offset, "{at}: {:?} and {:?}", w[0], w[1]);
        }
        // Aside memory alike: what is set aside, let go of and free.
        let mut spans: Vec<Span> = p.asides.values().map(|a| a.span).collect();
        spans.extend(p.aside_held.iter().map(|h| h.0));
        spans.extend(p.aside_read.iter().map(|h| h.1));
        spans.extend(p.bringing.iter().map(|b| b.aside.span));
        for (i, c) in p.aside.chunks.iter().enumerate() {
            spans.extend(c.free.iter().map(|(&offset, &len)| Span { chunk: i, offset, len }));
        }
        spans.sort_by_key(|s| (s.chunk, s.offset));
        for w in spans.windows(2) {
            assert!(w[0].chunk != w[1].chunk || w[0].offset + w[0].len <= w[1].offset, "{at}: aside {:?} and {:?}", w[0], w[1]);
        }
        assert!(p.aside.made <= p.aside_cap.unwrap_or(0), "{at}: aside memory past its cap");
        for (a, id) in &p.aside_names {
            assert!(p.asides.get(id).is_some_and(|x| x.names.contains(a)) && !p.names.contains_key(a), "{at}: {a:#x}");
        }
        // What is being brought back is named as the structure brought
        // back, which its list holds.
        for b in &p.bringing {
            assert!(p.pinned(b.id) && !p.asides.contains_key(&b.aside_id), "{at}: {}", b.id);
        }
        // Record memory alike: a live record's range is neither free nor
        // another's, live or let go of.
        let mut spans: Vec<Span> = p.structures.values().filter_map(|s| s.record.as_ref().map(|r| r.span)).collect();
        spans.extend(p.records_held.iter().map(|h| h.1.span));
        for (i, c) in p.records.chunks.iter().enumerate() {
            spans.extend(c.free.iter().map(|(&offset, &len)| Span { chunk: i, offset, len }));
        }
        spans.sort_by_key(|s| (s.chunk, s.offset));
        for w in spans.windows(2) {
            assert!(w[0].chunk != w[1].chunk || w[0].offset + w[0].len <= w[1].offset, "{at}: records {:?} and {:?}", w[0], w[1]);
        }
        for s in p.structures.values().filter_map(|s| s.record.as_ref()) {
            assert_eq!(p.records.gpu(s.span), s.gpu, "{at}");
        }
    }

    /// The geometry records the list `l` was given are what record memory
    /// holds at their addresses, nothing written over them since (the card
    /// reads them until the list is reset); counted.
    fn records_intact(fake: &Fake, l: &Listed, at: &str, checked: &mut u64) {
        for (gpu, bytes) in &l.records {
            let end = gpu + bytes.len() as u64;
            let last = fake.records.iter().rev().find(|(w, b)| *w < end && *gpu < w + b.len() as u64);
            assert!(
                last.is_some_and(|(w, b)| w == gpu && b[..] == bytes[..]),
                "{at}: the list {:#x} reads the record at {gpu:#x}, written over since",
                l.recording
            );
            *checked += 1;
        }
    }

    /// The card's side of every rule above, over made-up frames: the title
    /// records builds (bottom levels built, updated and built again, top
    /// levels over them in any order) and spliced dispatches on lists it
    /// submits in another order than it recorded them (only the builds at
    /// one title address in their order), up to two frames late, or resets
    /// without a submission, with the next frames' builds named before this
    /// frame's lists are submitted. Whatever top level a dispatch is given,
    /// at its record or at its list's submission, the card has built whole
    /// before it traces: that very build, its bottom levels built before it
    /// and none written since. With and without `VICTORY_HOST_RT_STRICT`,
    /// with room and at the cap, and with `VICTORY_HOST_RT_SPARE` in three
    /// seeds of seven (where no newest top level a view asked for lately is
    /// given up).
    #[test]
    fn what_a_tracer_is_given_is_built_whole_on_the_card() {
        let (given, reached, _, _, shed) = tracers_on_the_card(false, false, false);
        // At the cap past the orphan budget: newest top levels a view asked
        // for given up (left invalid) without the switch, spared with it.
        assert!(shed.iter().all(|&n| n > 50), "{shed:?}");
        // (the sequences do reach what they are for)
        assert!(given[..3].iter().all(|&n| n > 1000) && reached.iter().all(|&n| n > 100), "{given:?} {reached:?}");
        assert!(given[3] > 300 && given[4] > 100, "{given:?}");
    }

    /// The same with refits that read nothing changed left out
    /// ([`Planner::unchanged`]): each bottom level has vertices of its own
    /// in title memory, which the title writes anew before one build in
    /// five (lists recorded before and not submitted then find other bytes
    /// at their submission), and each list's reads are done again when it
    /// is submitted. A structure a refit was left out for is still the
    /// build the card holds, and what names it waits for that build's list.
    #[test]
    fn what_a_tracer_is_given_is_built_whole_with_refits_left_out() {
        let (given, reached, left_out, _, _) = tracers_on_the_card(true, false, false);
        assert!(given[..3].iter().all(|&n| n > 1000) && reached.iter().all(|&n| n > 100), "{given:?} {reached:?}");
        assert!(given[3] > 300 && given[4] > 100, "{given:?}");
        // Left out, found changed at the submission after all, recorded
        // for other bytes.
        assert!(left_out.iter().all(|&n| n > 1000), "{left_out:?}");
    }

    /// The same with the pool's switches on: bottom levels compacted
    /// (`VICTORY_HOST_RT_COMPACT`, two of the four the title builds never
    /// update; the card writes half their bytes as their compacted size),
    /// evicted by their age at the cap (`VICTORY_HOST_RT_EVICT`, the fewest
    /// frames), and a tidy pool in every other seed
    /// (`VICTORY_HOST_RT_POOL`), with geometry records
    /// (`VICTORY_HOST_RT_GEORECORD`). Every structure's bytes are written
    /// over by what is built or copied over any of them later
    /// ([`Card::clear`]): a tracer given a range let go of and handed out
    /// again, or a copy not made yet, finds it; a record given beside a top
    /// level is checked whole at its list's submission and reset
    /// ([`records_intact`]).
    #[test]
    fn what_a_tracer_is_given_is_built_whole_with_compaction_and_eviction() {
        let (given, reached, _, pool, shed) = tracers_on_the_card(false, true, false);
        // At the cap past the orphan budget: newest top levels a view asked
        // for given up (left invalid) without the switch, spared with it.
        assert!(shed.iter().all(|&n| n > 50), "{shed:?}");
        assert!(given[..3].iter().all(|&n| n > 1000) && reached.iter().all(|&n| n > 100), "{given:?} {reached:?}");
        assert!(given[3] > 300 && given[4] > 100, "{given:?}");
        // Compacted, copies let go of (their list reset), evicted by age,
        // ranges given back by their last use; records given beside a top
        // level found whole when their list was reset, records built.
        assert!(pool[..6].iter().all(|&n| n > 100), "{pool:?}");
        assert_eq!(pool[6..], [0; 4], "{pool:?}");
    }

    /// The same with `VICTORY_HOST_RT_REBUILD` (aside memory for five
    /// bottom levels at the cap): every bottom level evicted by its age is
    /// set aside if it can be, and brought back when a top level names it
    /// again. Each clone that sets one aside holds that very build when it
    /// runs, and each that brings one back holds the build it was set
    /// aside as ([`Card::copy`]: nothing written over either range since);
    /// what a tracer is given was built whole, as above. Lists submitted
    /// run again before their reset ([`rerun`]): the clones setting aside
    /// ran in their prelude once, and each bring-back run again finds its
    /// source and dest as they were.
    #[test]
    fn what_a_tracer_is_given_is_built_whole_with_bottom_levels_set_aside() {
        let (given, reached, _, pool, shed) = tracers_on_the_card(false, true, true);
        assert!(shed.iter().all(|&n| n > 50), "{shed:?}");
        assert!(given[..3].iter().all(|&n| n > 1000) && reached.iter().all(|&n| n > 100), "{given:?} {reached:?}");
        assert!(pool[..6].iter().all(|&n| n > 100), "{pool:?}");
        // Set aside, brought back, and lists run again.
        assert!(pool[6..8].iter().all(|&n| n > 100) && pool[9] > 100, "{pool:?}");
    }

    /// [`what_a_tracer_is_given_is_built_whole_on_the_card`]'s frames, with
    /// `skip` as [`Planner::skip_refits`] and `pool` for the pool's
    /// switches: what was given and reached there, the refits left out,
    /// those of them whose check failed at their submission, and those
    /// recorded as they read other bytes; and the pool's counts (and the
    /// records checked whole at their list's reset, and built).
    fn tracers_on_the_card(skip: bool, pool: bool, aside: bool) -> ([u64; 5], [u64; 5], [u64; 3], [u64; 10], [u64; 3]) {
        let mut left_out = [0u64; 3];
        // (and with `aside`: set aside, brought back, let go of for room,
        // and lists run again)
        let mut pooled = [0u64; 10];
        // At the cap past the orphan budget: newest top levels of an address
        // asked for lately given up (without [`Planner::spare`]), sheds that
        // spared them (with it), and top levels left invalid by a shed.
        let mut shed = [0u64; 3];
        let xs = [0x4000_0000u64, 0x4100_0000, 0x4200_0000, 0x4300_0000, 0x4400_0000, 0x4500_0000, 0x4600_0000, 0x4700_0000];
        // With the pool's switches, four more the title builds once (and
        // again one time in eight): some named by no top level for a while.
        let keys = if pool { 8 } else { 4 };
        let ts = [0x7000_0000u64, 0x7100_0000];
        // Given at the record, at the submission; of those the dispatch's
        // own build passed by the next, its own frame's build recorded
        // after it, and of these the ones ordered otherwise than the build
        // at the record, to a program that reads which instance it hit.
        let mut given = [0u64; 5];
        // Top levels that waited and became the previous one, or went at
        // the cap; refusals at the cap; top levels found built before
        // their bottom levels, or on a list reset.
        let mut reached = [0u64; 5];
        for seed in 1..=600u64 {
            let (strict, tight, record_order) = (seed % 4 == 0, seed % 3 == 0, seed % 5 == 0);
            // `VICTORY_HOST_RT_SPARE` in three seeds of seven.
            let spare = seed % 7 >= 4;
            let mut rng = Rng(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1);
            let mut fake = Fake::new();
            let mut p = Planner::new(if tight { 48 << 20 } else { 512 << 20 });
            // (at the cap: a bottom level takes a tenth of the room)
            fake.bulk = if tight { 3 << 20 } else { 0 };
            p.strict = strict;
            p.skip_refits = skip;
            p.record_order = record_order;
            p.spare = spare;
            if pool {
                p.compact = true;
                p.set_tidy(seed % 2 == 0);
                p.evict_after = Some(EVICT_LEAST);
                // With geometry records (`VICTORY_HOST_RT_GEORECORD`): each
                // record given stays whole while its list may read it.
                p.georecord = true;
            }
            if aside {
                // (at the cap a bottom level takes 3 MiB: four fit)
                p.aside_cap = Some(14 << 20);
            }
            let mut card = Card::default();
            let mut lists: Vec<Listed> = Vec::new();
            let mut log = TopLog::new();
            let mut built_once = [false; 8];
            let (mut next, mut order) = (0x1000u64, 0u64);
            // The list builds were recorded on last.
            let mut building = 0;
            for frame in 1..=48u64 {
                for _ in 0..2 + rng.below(6) {
                    let at = format!("seed {seed} frame {frame}");
                    let open: Vec<usize> = (0..lists.len()).filter(|&i| lists[i].submitted.is_none()).collect();
                    let mut new = |lists: &mut Vec<Listed>| {
                        next += 1;
                        lists.push(Listed {
                            recording: next,
                            frame,
                            steps: Vec::new(),
                            writes: Vec::new(),
                            fills: Vec::new(),
                            dispatched: Vec::new(),
                            holds: Vec::new(),
                            submitted: None,
                            records: Vec::new(),
                        });
                        lists.len() - 1
                    };
                    match rng.below(10) {
                        // Builds, on the list that built last or on a new
                        // one (so the lists' builds do not cross).
                        0..=3 => {
                            let last = lists.iter().position(|l| l.recording == building && l.submitted.is_none());
                            let l = last.filter(|_| rng.below(3) == 0).unwrap_or_else(|| new(&mut lists));
                            building = lists[l].recording;
                            let mut builds = Vec::new();
                            for _ in 0..1 + rng.below(3) {
                                order += 1;
                                if rng.below(3) == 0 {
                                    let t = ts[rng.below(2) as usize];
                                    let instances: Vec<[u8; 64]> =
                                        (0..1 + rng.below(3)).map(|_| instance(xs[rng.below(keys) as usize])).collect();
                                    lists[l].writes.push((t, order, false));
                                    builds.push(top(t, &instances));
                                } else {
                                    let k = rng.below(keys) as usize;
                                    if pool && k >= 4 && built_once[k] && rng.below(8) != 0 {
                                        continue;
                                    }
                                                                        let update = built_once[k] && rng.below(3) != 0;
                                    // (never updated: compacted)
                                    let update = update && !(pool && k >= 2);
                                    built_once[k] = true;
                                    lists[l].writes.push((xs[k], order, true));
                                    let mut g = tri(57, 6, 3, 3);
                                    if skip {
                                        // Vertices of its own, written anew
                                        // before one build in five.
                                        g.vertex_buffer = VB + 0x100 * k as u64;
                                        if order % 5 == 0 || !fake.read(g.vertex_buffer, &mut [0; 36]) {
                                            fake.put(g.vertex_buffer, vec![order as u8; 36]);
                                        }
                                    }
                                    let flags = match update {
                                        true => 0x2b,
                                        false if pool && k >= 2 => 0xa,
                                        false => 0xb,
                                    };
                                    builds.push(bottom(xs[k], flags, vec![g]));
                                }
                            }
                            let mark = Mark::new(lists[l].recording);
                            let mut batch = p.plan_on(&mut fake, builds, frame, &mark);
                            let len = |id: &u64| p.structures.get(id).map_or(ALIGN, |s| s.span.len);
                            let ops: Vec<_> =
                                batch.ops.iter().cloned().zip(batch.built.iter().copied()).map(|(o, b)| (o, b, len(&b.0))).collect();
                            log.extend(
                                ops.iter().filter(|(op, _, _)| matches!(op.inputs, HostInputs::Top { .. })).map(|o| (o.1, frame)),
                            );
                            // Set aside (run in the list's prelude at its
                            // first submission, [`submit`]), then compacted,
                            // then brought back, as the device records them.
                            let copies: Vec<(CompactCopy, Copied)> = batch
                                .aside
                                .iter()
                                .map(|c| (*c, Copied::Aside))
                                .chain(batch.copies.iter().map(|c| (*c, Copied::Compacted)))
                                .chain(batch.back.iter().map(|c| (*c, Copied::Back)))
                                .collect();
                            assert!(aside || (batch.aside.is_empty() && batch.back.is_empty()), "{at}");
                            lists[l].holds.append(&mut batch.holds);
                            let recording = Recording::new(mark, &mut batch, p.sink.clone());
                            let checks = if skip { std::mem::take(&mut batch.checks) } else { Vec::new() };
                            lists[l].steps.push(Step::Built(ops, copies, recording, checks));
                        }
                        // A spliced dispatch, on any list not submitted or
                        // on a new one.
                        4..=6 => {
                            let l = match open.len() as u32 {
                                n if n > 0 && rng.below(3) == 0 => open[rng.below(n) as usize],
                                _ => new(&mut lists),
                            };
                            let (t, stretch, ordered) = (ts[rng.below(2) as usize], rng.below(4) == 0, rng.below(2) == 0);
                            p.frame(frame);
                            let recording = lists[l].recording;
                            let (may_defer, no_room) = (rng.below(4) != 0, p.window.stand_in_refused);
                            let bound = if may_defer {
                                p.bind_for(t, recording, stretch, ordered, Some(&mut fake))
                            } else {
                                p.bind_for(t, recording, stretch, ordered, None)
                            };
                            match bound {
                                Ok((gpu, hold, Taken::Deferred(len))) => {
                                    let pending = p.pending(t);
                                    lists[l].fills.push(Fill { address: t, gpu, len, stretch, ordered, view: 0, pending, frame });
                                    lists[l].dispatched.push((frame, log.len()));
                                    lists[l].steps.push(Step::Trace(gpu, None));
                                    lists[l].holds.push(hold);
                                }
                                Ok((gpu, hold, taken)) => {
                                    let id = hold.ids[0];
                                    // The one named there is given at the
                                    // record only if it is this frame's
                                    // build (an earlier frame's is left to
                                    // the submission: this frame's may be
                                    // recorded yet), unless by the record
                                    // alone, or without room for a stand-in.
                                    if taken == Taken::Now && may_defer && !strict && !record_order {
                                        let this_frame = log.iter().any(|l| l.0 == (id, p.structures[&id].builds) && l.1 == frame);
                                        assert!(this_frame || p.window.stand_in_refused > no_room, "{at}: {id} given at the record");
                                    }
                                    lists[l].steps.push(Step::Trace(gpu, Some((id, p.structures[&id].builds))));
                                    // Its record, bound beside it as
                                    // [`georecord_for`] gives it.
                                    if let Some(r) = p.structures[&id].record.as_ref() {
                                        assert_eq!(p.record_for(gpu), Some(r.gpu), "{at}");
                                        lists[l].records.push((r.gpu, r.bytes.clone()));
                                    }
                                    assert!(p.georecord || p.record_for(gpu).is_none(), "{at}");
                                    lists[l].holds.push(hold);
                                    given[0] += 1;
                                }
                                Err(_) => {}
                            }
                        }
                        // A list is submitted (not always the oldest), or,
                        // one that builds no bottom level, reset without a
                        // submission.
                        7..=8 if !open.is_empty() => {
                            let l = if rng.below(3) == 0 { open[rng.below(open.len() as u32) as usize] } else { open[0] };
                            if rng.below(8) == 0 && lists[l].writes.iter().all(|w| !w.2) {
                                records_intact(&fake, &lists[l], &at, &mut pooled[4]);
                                lists.remove(l);
                            } else {
                                submit_after(&mut p, &mut fake, &mut card, &mut lists, l, frame, &at, &log, &mut given);
                            }
                        }
                        // A submitted list is reset; with `aside`, one time
                        // in three it runs again first, as a submission
                        // may name a list not reset since ([`rerun`]).
                        _ => {
                            if let Some(l) = lists.iter().position(|l| l.submitted.is_some()) {
                                if aside && rng.below(3) == 0 {
                                    rerun(&mut p, &mut card, &lists[l], frame, &at);
                                    pooled[9] += 1;
                                } else {
                                    records_intact(&fake, &lists[l], &at, &mut pooled[4]);
                                    lists.remove(l);
                                }
                            }
                        }
                    }
                    check_planner(&p, &at);
                }
                // No list is submitted more than two frames after its
                // record, or reset more than two after its submission
                // (KEEP_FRAMES is the planner's margin for both).
                let at = format!("seed {seed} end of frame {frame}");
                while let Some(l) = lists.iter().position(|l| l.submitted.is_none() && l.frame + 2 <= frame) {
                    submit_after(&mut p, &mut fake, &mut card, &mut lists, l, frame, &at, &log, &mut given);
                }
                for l in lists.iter().filter(|l| l.submitted.is_some_and(|f| f + 2 <= frame)) {
                    records_intact(&fake, l, &at, &mut pooled[4]);
                }
                lists.retain(|l| l.submitted.is_none_or(|f| f + 2 > frame));
                p.frame(frame);
                check_planner(&p, &at);
                let w = std::mem::take(&mut p.window);
                let now = [
                    w.wait_promoted,
                    w.wait_gone[WAIT_CAP],
                    w.refused[Refusal::Cap as usize],
                    w.late[Refusal::Order as usize],
                    w.late[Refusal::Discarded as usize],
                ];
                for (n, m) in reached.iter_mut().zip(now) {
                    *n += m;
                }
                for (n, m) in left_out.iter_mut().zip([w.refit_skipped, w.skips_late, w.refit_moved]) {
                    *n += m;
                }
                pooled[5] += w.records.built;
                if spare {
                    assert_eq!(w.shed_asked, 0, "seed {seed} frame {frame}: a newest top level asked for lately given up");
                }
                for (n, m) in shed.iter_mut().zip([w.shed_asked, w.spared, w.shed_invalidated]) {
                    *n += m;
                }
                for (n, m) in pooled.iter_mut().zip([w.compacted, w.compact_gone, w.aged_out, w.early]) {
                    *n += m;
                }
                pooled[6] += w.set_aside;
                pooled[7] += w.brought_back;
                pooled[8] += w.aside_dropped;
            }
        }
        (given, reached, left_out, pooled, shed)
    }

    /// [`submit`] for the list `l`, after the lists that hold earlier
    /// builds at the title addresses it builds at ([`blocker`]).
    #[allow(clippy::too_many_arguments)]
    fn submit_after(
        p: &mut Planner,
        fake: &mut Fake,
        card: &mut Card,
        lists: &mut [Listed],
        l: usize,
        frame: u64,
        at: &str,
        log: &TopLog,
        given: &mut [u64; 5],
    ) {
        while let Some(first) = blocker(lists, l) {
            submit_after(p, fake, card, lists, first, frame, at, log, given);
        }
        submit(p, fake, card, &mut lists[l], frame, at, log, given);
    }

    /// The list `l` is submitted in frame `frame`: its submission steps
    /// (its builds' reads done again from `fake`'s title memory, first),
    /// its prelude (each stand-in filled with what [`Planner::resolve`]
    /// gives it), then its own ops and dispatches on the card.
    #[allow(clippy::too_many_arguments)]
    fn submit(
        p: &mut Planner,
        fake: &mut Fake,
        card: &mut Card,
        l: &mut Listed,
        frame: u64,
        at: &str,
        log: &TopLog,
        given: &mut [u64; 5],
    ) {
        p.frame(frame);
        for s in &l.steps {
            if let Step::Built(_, _, recording, checks) = s {
                run_checks(checks, &p.sink, &mut |at, out| fake.read(at, out), &mut |_, _| false);
                recording.submitted();
            }
        }
        // The prelude: first the clones setting bottom levels aside, each a
        // clone of the build it was planned for, whole (the build whose
        // bytes it holds noted), before anything of the list.
        for s in &l.steps {
            if let Step::Built(_, copies, _, _) = s {
                for (c, _) in copies.iter().filter(|(_, kind)| matches!(kind, Copied::Aside)) {
                    let of = card.copy(c).unwrap_or_else(|| panic!("{at}: set aside from {:#x}, not {:?} there", c.source, c.from));
                    card.aside.insert(c.built.0, of);
                }
            }
        }
        let earlier = same_stand_in(&l.fills);
        for ((f, _), dispatched) in l.fills.iter().zip(&earlier).zip(&l.dispatched).filter(|((_, first), _)| first.is_none()) {
            let (r, hold) = p.resolve(f, l.recording);
            if let (Some(source), Some(hold)) = (r.source, &hold) {
                let id = hold.ids[0];
                let want = (id, p.structures[&id].builds);
                if let Err(e) = card.traced(source, Some(want)) {
                    panic!("{at}: the list {:#x} is given {:?} at its submission, the build {want:?}: {e}", l.recording, r.given);
                }
                // Its own: the build named there at its record, no other.
                let own = f.pending.map(|p| (p.id, p.builds)) == Some(want);
                assert_eq!(r.given == AtSubmission::Own, own && (!r.replaced || !p.strict), "{at}: {r:?} {want:?} {:?}", f.pending);
                // Its own frame's build recorded after it, by the title's
                // record: given as that, and only that is (never by the
                // record alone).
                let frames = frames_own(log, *dispatched, f.pending, want) && !p.strict && !p.record_order;
                assert_eq!(r.given == AtSubmission::Frame, frames, "{at}: {r:?} {want:?} {:?} {dispatched:?}", f.pending);
                assert!(!(own && frames), "{at}");
                // To a program that reads which instance it hit: ordered as
                // the build at the record, unless it is its own frame's.
                let alike = f.pending.is_some_and(|b| b.layout == p.structures[&id].layout);
                assert!(own || frames || alike || !f.ordered, "{at}: {r:?} {want:?} {:?}", f.pending);
                given[1] += 1;
                given[2] += u64::from(r.given == AtSubmission::Own && r.replaced);
                given[3] += u64::from(frames);
                given[4] += u64::from(frames && f.ordered && !alike);
            }
            assert_eq!(r.source.is_some(), hold.is_some());
            card.fill(f.gpu, f.len, r.source);
            l.holds.extend(hold);
        }
        for s in &l.steps {
            match s {
                Step::Built(ops, copies, _, _) => {
                    for (c, kind) in copies.iter().filter(|(_, kind)| !matches!(kind, Copied::Aside)) {
                        let of = card.copy(c);
                        // Brought back: a clone of the clone set aside,
                        // whole, those very bytes.
                        match kind {
                            Copied::Compacted | Copied::Aside => {}
                            Copied::Back => {
                                assert!(of.is_some(), "{at}: brought back from {:#x}, not the clone {:?} there", c.source, c.from);
                                assert_eq!(of, card.aside.get(&c.from.0).copied(), "{at}: brought back other bytes");
                            }
                        }
                    }
                    for (op, built, len) in ops {
                        card.run(op, *built, *len);
                        // The compacted size, once the list has run: half.
                        if let Some(slot) = op.postbuild {
                            fake.posted.insert(slot, len / 2);
                        }
                    }
                }
                Step::Trace(gpu, want) => {
                    if let Err(e) = card.traced(*gpu, *want) {
                        panic!("{at}: a dispatch of the list {:#x} traces {gpu:#x} ({want:?}): {e}", l.recording);
                    }
                }
            }
        }
        records_intact(fake, l, at, &mut 0);
        l.submitted = Some(frame);
        check_planner(p, at);
    }

    /// The submitted list `l` runs again in frame `frame` (a submission
    /// names it again before its reset): its prelude clones nothing this
    /// time (the clones setting aside ran in its first one only,
    /// `crate::host::HostList::host_rt_aside`); its own steps run again.
    /// Its builds and compacting copies write what they wrote (title memory
    /// as it was, sources the list holds: not modelled again here). Each
    /// bottom level brought back is cloned again: its source must still
    /// hold the clone set aside, whole, and its dest the structure brought
    /// back (else the rerun would write a range given out since).
    fn rerun(p: &mut Planner, card: &mut Card, l: &Listed, frame: u64, at: &str) {
        p.frame(frame);
        for s in &l.steps {
            let Step::Built(_, copies, _, _) = s else {
                continue;
            };
            for (c, _) in copies.iter().filter(|(_, kind)| matches!(kind, Copied::Back)) {
                let source = card.at.get(&c.source).filter(|s| s.read.is_some() && (s.id, s.build) == c.from);
                let of = source.map(|s| s.of);
                assert!(of.is_some(), "{at}: run again, brought back from {:#x}, not the clone {:?} there", c.source, c.from);
                assert_eq!(of, card.aside.get(&c.from.0).copied(), "{at}: run again, brought back other bytes");
                let dest = card.at.get(&c.dest);
                assert!(
                    dest.is_some_and(|d| (d.id, d.build) == c.built && Some(d.of) == of),
                    "{at}: run again, brought back into {:#x}, which holds {dest:?} now",
                    c.dest
                );
            }
        }
        check_planner(p, at);
    }

    #[test]
    fn georecord_switch() {
        assert!(!record::georecord_from(None));
        assert!(!record::georecord_from(Some("0")));
        assert!(!record::georecord_from(Some("on")));
        assert!(record::georecord_from(Some("1")));
        assert!(record::georecord_from(Some(" 1 ")));
    }

    /// Title memory of two bottom levels: a static mesh (format 16 in mode
    /// 1, meshlet indices with the winding bit) at `0x30_0020`/`0x40_0000`
    /// and a prop (format 6, stride 16, R16 indices) at [`VB`]/[`IB`]; the
    /// geometries.
    fn record_meshes(fake: &mut Fake) -> (TitleGeometry, TitleGeometry) {
        let vb = 0x30_0020;
        let mut bytes = block([0.5, -1.0, 2.0], 1, [0.25, 2.0, 0.125]);
        for v in [packed(10, 20, 30), packed(40, 50, 60), packed(70, 80, 90), packed(1, 2, 3)] {
            bytes.extend(dwords(&v));
        }
        fake.put(vb - BLOCK, bytes);
        let ib = 0x40_0000;
        fake.put(ib, meshlets(&[[0, 0, 0, 0]], &[word([2, 1, 0], 0), word([3, 0, 1], 0)], 0, 0, &[0, 1, 2, 3]));
        let mesh = TitleGeometry { vertex_buffer: vb, index_buffer: ib, vertex_stride: 0x8008, ..tri(MESHLETS, QUANTIZED, 6, 4) };
        let mut prop_vb = Vec::new();
        for i in 0..4 {
            prop_vb.extend(floats_bytes(&[i as f32, 2.0 * i as f32 + 0.5, -(i as f32), 0.0]));
        }
        fake.put(VB, prop_vb);
        fake.put(IB, halves(&[3, 1, 2, 0, 1, 3]));
        let prop = TitleGeometry { vertex_stride: 16, ..tri(R16_UINT, R32G32B32_FLOAT, 6, 4) };
        (mesh, prop)
    }

    fn floats_bytes(f: &[f32]) -> Vec<u8> {
        f.iter().flat_map(|x| x.to_le_bytes()).collect()
    }

    /// `n` bytes of the fake's title memory at `at` (as [`Fake::read`]).
    fn title_bytes(title: &[(u64, Vec<u8>)], at: u64, n: usize) -> Option<Vec<u8>> {
        title.iter().rev().find_map(|(base, bytes)| {
            let o = at.checked_sub(*base)? as usize;
            bytes.get(o..o + n).map(<[u8]>::to_vec)
        })
    }

    fn title_dword(title: &[(u64, Vec<u8>)], at: u64) -> Option<u32> {
        Some(u32::from_le_bytes(title_bytes(title, at, 4)?.try_into().unwrap()))
    }

    /// With the switch: each top level gets a record, written to record
    /// memory under the cap; through it each instance's triangles read
    /// back what the bottom level was built from (the uploads of the
    /// build); an instance with no host bottom level has none; the bottom
    /// levels' check finds no difference; the line counts it all. Without
    /// it nothing of this happens.
    #[test]
    fn top_levels_get_geometry_records() {
        for on in [false, true] {
            let mut fake = Fake::new();
            let mut p = Planner::new(512 << 20);
            p.georecord = on;
            let (mesh, prop) = record_meshes(&mut fake);
            let (a, b) = (0x4000_0000u64, 0x5000_0000u64);
            let built = p.plan(&mut fake, vec![bottom(a, 0xa, vec![mesh, prop]), bottom(b, 0xa, vec![prop])], 1);
            let HostInputs::Bottom(host) = &built.ops[0].inputs else { panic!() };
            let (mesh_host, prop_host) = (host[0], host[1]);
            let tlas = 0x7000_0000;
            let mut moved = instance(b);
            moved[12..16].copy_from_slice(&5.0f32.to_le_bytes());
            let topped = p.plan(&mut fake, vec![top(tlas, &[instance(a), instance(0x6000_0000), moved, instance(a)])], 2);
            let id = p.names[&tlas];
            assert_eq!(topped.ops.len(), 1);
            if !on {
                assert!(p.record_bytes(id).is_none() && fake.records.is_empty() && fake.record_chunks.is_empty());
                assert!(!p.line().contains("geometry records"));
                continue;
            }
            let record = p.record_bytes(id).unwrap();
            let tlas_gpu = topped.ops[0].dest;
            let gpu = p.record_for(tlas_gpu).unwrap();
            assert_eq!(fake.records, [(gpu, record.to_vec())]);
            assert_eq!(fake.record_chunks, [1 << 20]);
            // Instances 0 and 3 share a's table; 1 has none; 2 is b's.
            use victory_shader::georecord::{self as gr, Miss};
            let title = fake.title.clone();
            let mut read = |at| title_dword(&title, at);
            let built_floats = |fake: &Fake, h: &HostGeometry, i: u32| -> [f32; 3] {
                let bytes = if h.vertex_buffer >= UPLOAD {
                    fake.upload_at(h.vertex_buffer)[12 * i as usize..12 * i as usize + 12].to_vec()
                } else {
                    title_bytes(&fake.title, h.vertex_buffer - HOST + u64::from(i) * h.vertex_stride, 12).unwrap()
                };
                let f = floats(&bytes);
                [f[0], f[1], f[2]]
            };
            let built_index = |fake: &Fake, h: &HostGeometry, k: u32, j: u32| -> u32 {
                let ix = fake.upload_at(h.index_buffer);
                u32::from(u16::from_le_bytes([ix[2 * (3 * k + j) as usize], ix[2 * (3 * k + j) as usize + 1]]))
            };
            for (inst, geometry, h) in [(0, 0, &mesh_host), (0, 1, &prop_host), (3, 0, &mesh_host), (2, 0, &prop_host)] {
                for k in 0..2 {
                    let t = gr::triangle(&record, &mut read, inst, geometry, k).unwrap();
                    let want = [0, 1, 2].map(|j| built_floats(&fake, h, built_index(&fake, h, k, j)));
                    assert_eq!(t.positions, want, "instance {inst} geometry {geometry} triangle {k}");
                    assert_eq!(t.word, 0);
                }
            }
            assert_eq!(gr::triangle(&record, &mut read, 2, 0, 0).unwrap().matrix[3], 5.0);
            assert_eq!(gr::triangle(&record, &mut read, 0, 0, 0).unwrap().matrix[0], 1.0);
            assert_eq!(gr::triangle(&record, &mut read, 1, 0, 0), Err(Miss::Instance(gr::WHY_NO_BOTTOM)));
            assert_eq!(gr::triangle(&record, &mut read, 2, 1, 0), Err(Miss::Geometry));
            let c = p.window.records.clone();
            assert_eq!((c.built, c.instances, c.no_bottom, c.geometries), (1, 4, 1, 3));
            // a's two geometries twice each, b's once: no difference.
            assert_eq!((c.checked, c.differing, c.unread), (6, 0, 0));
            let line = p.line();
            assert!(line.contains("geometry records (VICTORY_HOST_RT_GEORECORD 1): built 1"), "{line}");
            assert!(line.contains("instances 4 (no host bottom level 1), geometries 3 (served through their transform 0) without a readable source: transform 0"), "{line}");
            assert!(line.contains("triangles checked against the build 6 differing 0 unread 0"), "{line}");
            // Built again in place: a new record; the old one free only
            // [`KEEP_FRAMES`] later. Let go of: its record with it.
            p.plan(&mut fake, vec![top(tlas, &[instance(b)])], 3);
            assert_eq!(p.names[&tlas], id);
            assert_eq!(fake.records.len(), 2);
            assert_eq!(p.records_held.len(), 1);
            let free = p.records.free();
            p.frame(3 + KEEP_FRAMES);
            assert!(p.records_held.is_empty() && p.records.free() > free);
            p.retire(id);
            assert_eq!(p.records_held.len(), 1);
            assert!(p.record_for(tlas_gpu).is_none());
        }
    }

    /// A bind left to the submission: the top-level stand-in's record is
    /// sized for the largest record its address names (a quarter more, in
    /// 64 KiB steps), and filled with the record of the top level the
    /// stand-in is given there when it fits, else with none (built empty,
    /// a top level with no record, or one too large).
    #[test]
    fn stand_in_records_take_the_record_given_at_the_submission() {
        assert_eq!(record::stand_in_record_size(0), 64 << 10);
        assert_eq!(record::stand_in_record_size(64 << 10), 128 << 10);
        assert_eq!(record::stand_in_record_size(100), 64 << 10);
        let mut fake = Fake::new();
        let mut p = Planner::new(512 << 20);
        p.georecord = true;
        let (mesh, prop) = record_meshes(&mut fake);
        let a = 0x4000_0000u64;
        p.plan(&mut fake, vec![bottom(a, 0xa, vec![mesh, prop])], 1);
        let tlas = 0x7000_0000;
        let topped = p.plan(&mut fake, vec![top(tlas, &[instance(a), instance(a)])], 2);
        let tlas_gpu = topped.ops[0].dest;
        let id = p.names[&tlas];
        let bytes = p.record_bytes(id).unwrap().len() as u64;
        let gpu = p.record_for(tlas_gpu).unwrap();
        // No stand-in at that address yet: not a stand-in's.
        assert_eq!(p.stand_in_record_need(tlas_gpu), None);
        let (_, span) = p.stand_in(&mut fake, tlas, true).unwrap();
        let stand_in = p.pool.gpu(span);
        assert_eq!(p.stand_in_record_need(stand_in), Some(record::stand_in_record_size(bytes)));
        assert_eq!(p.record_source(Some(tlas_gpu), 64 << 10), Some((gpu, bytes)));
        assert_eq!(p.record_source(Some(tlas_gpu), bytes - 1), None);
        assert_eq!(p.record_source(None, 64 << 10), None);
        assert_eq!(p.record_source(Some(stand_in), 64 << 10), None);
        // A record slot's bind (the reflection tracer's t244 and t245): a
        // top level given at the dispatch's record gets its own record; a
        // top-level stand-in (a bind left to the submission, as every
        // bind of a top level built in an earlier frame is) gets its
        // stand-in record, which the prelude fills with the record of the
        // top level the stand-in is given there (`record_source` above).
        use record::RecordBind;
        assert_eq!(p.record_bind(Some(tlas_gpu)), RecordBind::Record(gpu));
        assert_eq!(p.record_bind(Some(stand_in)), RecordBind::StandIn(stand_in, record::stand_in_record_size(bytes)));
        assert_eq!(p.record_bind(None), RecordBind::None);
        assert_eq!(p.record_bind(Some(0xdead_0000)), RecordBind::None);
        // Room under the cap counts the stand-in records' memory.
        assert!(p.stand_in_record_room(64 << 10));
        p.stand_in_records = p.headroom();
        assert!(!p.stand_in_record_room(64 << 10));
    }

    /// A record counts under the cap with the structures; one that finds
    /// no room is counted and its top level built all the same; a
    /// geometry with a transform is in the record and says why it is not
    /// served.
    #[test]
    fn records_stay_under_the_cap() {
        let mut fake = Fake::new();
        let mut p = Planner::new(512 << 20);
        p.georecord = true;
        let (mesh, prop) = record_meshes(&mut fake);
        let a = 0x4000_0000u64;
        // A transform the CPU reads is served through its matrix; one the
        // card wrote is not (its bytes are not what the build reads).
        let m: [f32; 12] = [0.0, 1.0, 0.0, 4.0, -1.0, 0.0, 0.0, 0.5, 0.0, 0.0, 2.0, -8.0];
        let moved = TitleGeometry { transform: 0x60_0000, ..prop };
        fake.put(0x60_0000, m.iter().flat_map(|f| f.to_le_bytes()).collect());
        let written = TitleGeometry { transform: 0x62_0000, ..prop };
        fake.put(0x62_0000, vec![0; 48]);
        fake.card_wrote.push((0x62_0000, 48));
        // A transform read for a geometry the record cannot serve for
        // another reason (packed vertices whose block the shader's dword
        // reads cannot take: 2 bytes off) serves nothing: counted under
        // align alone, not as served through it.
        let odd_vb = 0x31_0022;
        let packed_bytes = title_bytes(&fake.title, mesh.vertex_buffer - BLOCK, (BLOCK + 32) as usize).unwrap();
        fake.put(odd_vb - BLOCK, packed_bytes);
        let odd = TitleGeometry { vertex_buffer: odd_vb, transform: 0x64_0000, ..mesh };
        fake.put(0x64_0000, m.iter().flat_map(|f| f.to_le_bytes()).collect());
        p.plan(&mut fake, vec![bottom(a, 0xa, vec![prop, moved, written, odd])], 1);
        p.plan(&mut fake, vec![top(0x7000_0000, &[instance(a)])], 2);
        assert_eq!(p.window.records.whys, [1, 0, 1, 0]);
        assert_eq!((p.window.records.geometries, p.window.records.transformed), (4, 1));
        // (the transformed geometry is checked too, through its matrix)
        assert_eq!((p.window.records.checked, p.window.records.differing), (4, 0));
        let record = p.record_bytes(p.names[&0x7000_0000]).unwrap();
        let title = fake.title.clone();
        let mut read = |at| title_dword(&title, at);
        use victory_shader::georecord::{self as gr, Miss};
        let plain = gr::triangle(&record, &mut read, 0, 0, 0).unwrap().positions;
        let through = gr::triangle(&record, &mut read, 0, 1, 0).unwrap().positions;
        assert_eq!(through, plain.map(|v| gr::transformed(m, v)));
        assert_ne!(through, plain);
        assert_eq!(gr::triangle(&record, &mut read, 0, 2, 0), Err(Miss::Unreadable(gr::WHY_TRANSFORM)));
        assert_eq!(gr::triangle(&record, &mut read, 0, 3, 0), Err(Miss::Unreadable(gr::WHY_ALIGN)));
        let line = p.line();
        assert!(
            line.contains("geometries 4 (served through their transform 1) without a readable source: transform 1 past-directory 0 align 1 format 0"),
            "{line}"
        );
        // At the cap: no record, the top level built and named.
        let made = p.pool.made + p.records.made;
        p.cap = made + p.scratch + p.staged() + (64 << 10);
        p.records.chunks.iter_mut().for_each(|c| c.free.clear());
        let topped = p.plan(&mut fake, vec![top(0x7100_0000, &[instance(a)])], 3);
        assert_eq!(topped.ops.len(), 1);
        assert!(p.names.contains_key(&0x7100_0000));
        assert_eq!(p.window.records.refused_cap, 1);
        assert!(p.record_bytes(p.names[&0x7100_0000]).is_none());
        assert!(p.line().contains("top levels with no record: cap 1 device 0"));
    }

    /// A served transform is read again at its build's submission, where
    /// the card's build reads its 48 bytes: other bytes there go into the
    /// records already written for that build (the top level planned on
    /// the same list) and into the bottom level's sources for those
    /// written later; one shaders may write, or not there, leaves the
    /// geometry unserved. The same bytes, or the same news twice, change
    /// nothing. Counted on the line.
    #[test]
    fn transforms_changed_before_the_submission_go_into_the_records() {
        use record::{LateTransforms, late_transforms};
        use victory_shader::georecord::{self as gr, Miss};
        let mut fake = Fake::new();
        let mut p = Planner::new(512 << 20);
        p.georecord = true;
        let (_, prop) = record_meshes(&mut fake);
        let (a, t, at) = (0x4000_0000u64, 0x7000_0000u64, 0x60_0000u64);
        let bytes = |m: &[f32; 12]| m.iter().flat_map(|f| f.to_le_bytes()).collect::<Vec<u8>>();
        let m: [f32; 12] = [0.0, 1.0, 0.0, 4.0, -1.0, 0.0, 0.0, 0.5, 0.0, 0.0, 2.0, -8.0];
        let m2: [f32; 12] = [2.0, 0.0, 0.0, 1.0, 0.0, 2.0, 0.0, -3.0, 0.0, 0.0, 2.0, 0.25];
        fake.put(at, bytes(&m));
        let moved = TitleGeometry { transform: at, ..prop };
        let built = p.plan(&mut fake, vec![bottom(a, 0xa, vec![prop, moved])], 1);
        // One check: the served transform (geometry 1) and its bytes.
        assert_eq!(built.transforms.len(), 1);
        let entry = p.structures[&built.transforms[0].id].sources.as_ref().unwrap()[1];
        assert_eq!(entry.transform, Some(m.map(f32::to_bits)));
        assert_eq!(built.transforms[0].at, [(1, Region::of(at, &bytes(&m)), entry)]);
        p.plan(&mut fake, vec![top(t, &[instance(a)])], 1);
        let id = p.names[&t];
        let read_through = |p: &Planner, fake: &Fake| {
            let record = p.record_bytes(p.names[&t]).unwrap();
            let title = fake.title.clone();
            let mut read = |at| title_dword(&title, at);
            let plain = gr::triangle(&record, &mut read, 0, 0, 0).unwrap().positions;
            (plain, gr::triangle(&record, &mut read, 0, 1, 0).map(|t| t.positions))
        };
        let (plain, through) = read_through(&p, &fake);
        assert_eq!(through, Ok(plain.map(|v| gr::transformed(m, v))));
        let none_written = &mut |_: u64, _: u64| false;
        // The same bytes at the submission: nothing.
        let title = fake.title.clone();
        let mut read = |address: u64, out: &mut [u8]| {
            title_bytes(&title, address, out.len()).map(|b| out.copy_from_slice(&b)).is_some()
        };
        assert!(late_transforms(&built.transforms, &mut read, none_written).is_empty());
        // The title wrote the matrix between the record and the submission:
        // the record gives it, as the card's build read it.
        fake.put(at, bytes(&m2));
        let title = fake.title.clone();
        let mut read = |address: u64, out: &mut [u8]| {
            title_bytes(&title, address, out.len()).map(|b| out.copy_from_slice(&b)).is_some()
        };
        let late = late_transforms(&built.transforms, &mut read, none_written);
        let (bottom_id, build) = (built.transforms[0].id, built.transforms[0].build);
        let moved_entry = gr::Geometry { transform: Some(m2.map(f32::to_bits)), ..entry };
        assert_eq!(late, [LateTransforms { id: bottom_id, build, changed: vec![(1, moved_entry)] }]);
        p.transforms_late(&late, &mut |gpu, b| fake.record_write(gpu, b));
        assert_eq!(read_through(&p, &fake).1, Ok(plain.map(|v| gr::transformed(m2, v))));
        assert!(record_whole(&fake, p.structures[&id].record.as_ref().unwrap()));
        assert_eq!((p.window.records.late, p.window.records.late_unserved, p.window.records.late_entries), (1, 0, 1));
        // The same news again: nothing more.
        p.transforms_late(&late, &mut |gpu, b| fake.record_write(gpu, b));
        assert_eq!((p.window.records.late, p.window.records.late_entries), (1, 1));
        // A record written later (another top level) has the new matrix.
        p.plan(&mut fake, vec![top(0x7100_0000, &[instance(a)])], 2);
        let later = p.record_bytes(p.names[&0x7100_0000]).unwrap();
        let title = fake.title.clone();
        let mut dword = |at| title_dword(&title, at);
        assert_eq!(gr::triangle(&later, &mut dword, 0, 1, 0).map(|t| t.positions), Ok(plain.map(|v| gr::transformed(m2, v))));
        // Shaders may write it at the submission (or it is not there): the
        // geometry is left unserved, in both records.
        let late = late_transforms(&built.transforms, &mut read, &mut |address, _| address == at);
        assert_eq!(late[0].changed, [(1, gr::Geometry { transform: None, why: gr::WHY_TRANSFORM, ..entry })]);
        p.transforms_late(&late, &mut |gpu, b| fake.record_write(gpu, b));
        assert_eq!(read_through(&p, &fake).1, Err(Miss::Unreadable(gr::WHY_TRANSFORM)));
        let later = p.record_bytes(p.names[&0x7100_0000]).unwrap();
        assert_eq!(gr::triangle(&later, &mut dword, 0, 1, 0), Err(Miss::Unreadable(gr::WHY_TRANSFORM)));
        assert_eq!((p.window.records.late, p.window.records.late_unserved, p.window.records.late_entries), (2, 1, 3));
        let line = p.line();
        assert!(
            line.contains("transforms changed before submission 2 (read again 1, unserved 1; record entries written again 3)"),
            "{line}"
        );
        // A geometry with no transform has no check; nor one unserved.
        let plain_only = p.plan(&mut fake, vec![bottom(0x4100_0000, 0xa, vec![prop])], 3);
        assert!(plain_only.transforms.is_empty());
    }

    /// A build's late transforms go into that build's records, from its
    /// own entries, even when the bottom level was built again (on a list
    /// recorded later, submitted first) before its list's submission: the
    /// record of build b keeps b's vertices, formats and count with the
    /// matrix read there (not the later build's geometry), and is written
    /// again when the later build's sources already hold that matrix; the
    /// later build's sources and records are left to its own check. Only
    /// the changed entry is written (80 bytes), the record copied once.
    #[test]
    fn late_transforms_go_into_their_own_builds_records() {
        use record::late_transforms;
        use victory_shader::georecord::{self as gr};
        let bytes = |m: &[f32; 12]| m.iter().flat_map(|f| f.to_le_bytes()).collect::<Vec<u8>>();
        let m: [f32; 12] = [0.0, 1.0, 0.0, 4.0, -1.0, 0.0, 0.0, 0.5, 0.0, 0.0, 2.0, -8.0];
        let m2: [f32; 12] = [2.0, 0.0, 0.0, 1.0, 0.0, 2.0, 0.0, -3.0, 0.0, 0.0, 2.0, 0.25];
        let (a, t, t2, at) = (0x4000_0000u64, 0x7000_0000u64, 0x7100_0000u64, 0x60_0000u64);
        for rebuilt_as_mesh in [true, false] {
            let mut fake = Fake::new();
            let mut p = Planner::new(512 << 20);
            p.georecord = true;
            let (mesh, prop) = record_meshes(&mut fake);
            fake.put(at, bytes(&m));
            let moved = TitleGeometry { transform: at, ..prop };
            // Build b of X and a top level on list L1.
            let first = p.plan(&mut fake, vec![bottom(a, 0xa, vec![prop, moved])], 1);
            let x = first.transforms[0].id;
            let b = first.transforms[0].build;
            let entry_b = p.structures[&x].sources.as_ref().unwrap()[1];
            p.plan(&mut fake, vec![top(t, &[instance(a)])], 1);
            let id = p.names[&t];
            let place = p.structures[&id].record.as_ref().unwrap().tables[0];
            assert_eq!((place.0, place.1), (x, b));
            if !rebuilt_as_mesh {
                // The title writes the matrix before build b+1 reads it.
                fake.put(at, bytes(&m2));
            }
            // Build b+1 on list L2 (recorded first), and a top level of it.
            let again = if rebuilt_as_mesh { TitleGeometry { transform: at, ..mesh } } else { moved };
            p.plan(&mut fake, vec![bottom(a, 0xa, vec![prop, again])], 2);
            assert_eq!(p.structures[&x].builds, b + 1);
            let sources_b1 = p.structures[&x].sources.clone().unwrap();
            assert_eq!(sources_b1[1].transform, Some(if rebuilt_as_mesh { m } else { m2 }.map(f32::to_bits)));
            assert_eq!(sources_b1[1].vertex_format, if rebuilt_as_mesh { gr::QUANTIZED } else { gr::R32G32B32_FLOAT });
            p.plan(&mut fake, vec![top(t2, &[instance(a)])], 2);
            let later = p.record_bytes(p.names[&t2]).unwrap();
            // At L1's submission the transform holds m2.
            fake.put(at, bytes(&m2));
            let title = fake.title.clone();
            let mut read = |address: u64, out: &mut [u8]| {
                title_bytes(&title, address, out.len()).map(|b| out.copy_from_slice(&b)).is_some()
            };
            let late = late_transforms(&first.transforms, &mut read, &mut |_, _| false);
            let entry = gr::Geometry { transform: Some(m2.map(f32::to_bits)), ..entry_b };
            assert_eq!(late[0].changed, [(1, entry)]);
            let writes = fake.records.len();
            p.transforms_late(&late, &mut |gpu, b| fake.record_write(gpu, b));
            // Build b's record: b's entry with m2, all of it; one entry written.
            let r = p.structures[&id].record.as_ref().unwrap();
            let e = place.2 as usize + gr::GEOMETRY;
            let mut want = [0u8; gr::GEOMETRY];
            gr::put_geometry(&mut want, 0, &entry);
            assert_eq!(r.bytes[e..e + gr::GEOMETRY], want);
            assert_eq!(fake.records[writes..], [(r.gpu + e as u64, want.to_vec())]);
            assert!(record_whole(&fake, r));
            let record = p.record_bytes(id).unwrap();
            let title = fake.title.clone();
            let mut dword = |at| title_dword(&title, at);
            let plain = gr::triangle(&record, &mut dword, 0, 0, 0).unwrap().positions;
            assert_eq!(gr::triangle(&record, &mut dword, 0, 1, 0).map(|t| t.positions), Ok(plain.map(|v| gr::transformed(m2, v))));
            // Build b+1's sources and record are its own.
            assert_eq!(p.structures[&x].sources.as_deref(), Some(&sources_b1[..]));
            assert_eq!(p.record_bytes(p.names[&t2]).unwrap(), later);
            assert_eq!((p.window.records.late, p.window.records.late_unserved, p.window.records.late_entries), (1, 0, 1));
        }
    }

    /// A record a list bound and that is let go of before the list's
    /// submission (its top level built again in place, or let go of) is
    /// still read by that list, against the card's build of the top level
    /// it was written for: its build's late transforms go into it too,
    /// while its memory is held (and into the record written since, with
    /// the sources while that build is the last).
    #[test]
    fn late_transforms_go_into_records_let_go_of_before_the_submission() {
        use record::{RecordBind, late_transforms};
        use victory_shader::georecord::{self as gr};
        let bytes = |m: &[f32; 12]| m.iter().flat_map(|f| f.to_le_bytes()).collect::<Vec<u8>>();
        let m: [f32; 12] = [0.0, 1.0, 0.0, 4.0, -1.0, 0.0, 0.0, 0.5, 0.0, 0.0, 2.0, -8.0];
        let m2: [f32; 12] = [2.0, 0.0, 0.0, 1.0, 0.0, 2.0, 0.0, -3.0, 0.0, 0.0, 2.0, 0.25];
        let (a, t, at) = (0x4000_0000u64, 0x7000_0000u64, 0x60_0000u64);
        for rebuilt in [true, false] {
            let mut fake = Fake::new();
            let mut p = Planner::new(512 << 20);
            p.georecord = true;
            let (_, prop) = record_meshes(&mut fake);
            fake.put(at, bytes(&m));
            let moved = TitleGeometry { transform: at, ..prop };
            // Build b of X and build k of T on list L1: record R_k.
            let first = p.plan(&mut fake, vec![bottom(a, 0xa, vec![prop, moved])], 1);
            let (x, b) = (first.transforms[0].id, first.transforms[0].build);
            let entry_b = p.structures[&x].sources.as_ref().unwrap()[1];
            p.plan(&mut fake, vec![top(t, &[instance(a)])], 1);
            let id = p.names[&t];
            let rk = p.structures[&id].record.clone().unwrap();
            assert_eq!((rk.tables[0].0, rk.tables[0].1), (x, b));
            // A dispatch on L1 binds T: given R_k.
            assert_eq!(p.record_bind(Some(p.structures[&id].gpu)), RecordBind::Record(rk.gpu));
            // Before L1's submission T is built again in place, or let go of.
            if rebuilt {
                p.plan(&mut fake, vec![top(t, &[instance(a)])], 1);
                assert_eq!(p.names[&t], id);
                assert_ne!(p.structures[&id].record.as_ref().unwrap().span, rk.span);
            } else {
                p.retire(id);
                assert!(p.structures.get(&id).and_then(|s| s.record.as_ref()).is_none());
            }
            assert!(p.records_held.iter().any(|h| h.2 == id && h.1.span == rk.span));
            // At L1's submission the transform holds m2.
            fake.put(at, bytes(&m2));
            let title = fake.title.clone();
            let mut read = |address: u64, out: &mut [u8]| {
                title_bytes(&title, address, out.len()).map(|b| out.copy_from_slice(&b)).is_some()
            };
            let late = late_transforms(&first.transforms, &mut read, &mut |_, _| false);
            let entry = gr::Geometry { transform: Some(m2.map(f32::to_bits)), ..entry_b };
            assert_eq!(late[0].changed, [(1, entry)]);
            p.transforms_late(&late, &mut |gpu, b| fake.record_write(gpu, b));
            // R_k, held: b's entry with m2, in its memory.
            let held = &p.records_held.iter().find(|h| h.1.span == rk.span).unwrap().1;
            assert_eq!(held.gpu, rk.gpu);
            let e = rk.tables[0].2 as usize + gr::GEOMETRY;
            let mut want = [0u8; gr::GEOMETRY];
            gr::put_geometry(&mut want, 0, &entry);
            assert_eq!(held.bytes[e..e + gr::GEOMETRY], want);
            assert!(record_whole(&fake, held));
            let title = fake.title.clone();
            let mut dword = |at| title_dword(&title, at);
            let plain = gr::triangle(&held.bytes, &mut dword, 0, 0, 0).unwrap().positions;
            let through = plain.map(|v| gr::transformed(m2, v));
            assert_eq!(gr::triangle(&held.bytes, &mut dword, 0, 1, 0).map(|t| t.positions), Ok(through));
            // R_{k+1}, if any, too; one geometry counted.
            if rebuilt {
                let now = p.record_bytes(id).unwrap();
                assert_eq!(gr::triangle(&now, &mut dword, 0, 1, 0).map(|t| t.positions), Ok(through));
                assert!(record_whole(&fake, p.structures[&id].record.as_ref().unwrap()));
            }
            let entries = if rebuilt { 2 } else { 1 };
            assert_eq!((p.window.records.late, p.window.records.late_unserved, p.window.records.late_entries), (1, 0, entries));
            check_planner(&p, "late into held");
            // Its memory free: let go of whole, and no longer written.
            p.frame(1 + KEEP_FRAMES);
            assert!(p.records_held.iter().all(|h| h.1.span != rk.span) && record_free(&p, rk.span));
            let writes = fake.records.len();
            p.transforms_late(&late, &mut |gpu, b| fake.record_write(gpu, b));
            assert_eq!(fake.records.len(), writes);
        }
    }

    /// Record memory over `r`'s record: written whole last at its
    /// address with a record's bytes, and since then only within it (an
    /// entry written again, [`Planner::transforms_late`]), its own bytes
    /// as those writes leave them.
    fn record_whole(fake: &Fake, r: &record::RecordAt) -> bool {
        let end = r.gpu + r.bytes.len() as u64;
        let over = |(w, b): &&(u64, Vec<u8>)| *w < end && r.gpu < w + b.len() as u64;
        let Some(whole) = fake.records.iter().rposition(|(w, b)| *w == r.gpu && b.len() == r.bytes.len()) else {
            return false;
        };
        let mut memory = fake.records[whole].1.clone();
        for (w, b) in fake.records[whole + 1..].iter().filter(|x| over(x)) {
            if *w < r.gpu || w + b.len() as u64 > end {
                return false;
            }
            let o = (w - r.gpu) as usize;
            memory[o..o + b.len()].copy_from_slice(b);
        }
        memory[..] == r.bytes[..]
    }

    /// With a tidy pool and eviction (`VICTORY_HOST_RT_POOL=tidy`,
    /// `VICTORY_HOST_RT_EVICT`): record memory is taken best fit; a record
    /// lives exactly as long as its top level. Evicting the bottom level its
    /// top levels name frees structure memory only (the records stay where
    /// they were, whole and not free); a top level let go of takes its
    /// record with it, dated alike by its last use (given back at once when
    /// that is old), and a list that was given the top level holds both
    /// until it is reset; a record written there later finds the range
    /// free only then.
    #[test]
    fn records_go_with_their_top_levels_in_a_tidy_pool() {
        let mut fake = Fake::new();
        let mut p = Planner::new(CHUNK + (14 << 20));
        p.set_tidy(true);
        p.evict_after = Some(EVICT_FRAMES);
        p.georecord = true;
        assert!(p.pool.best && p.records.best);
        let big = |dest| bottom(dest, 0xa, vec![tri(57, 6, 900_000, 10)]);
        let (x, y, t, u) = (0x4000_0000u64, 0x4100_0000u64, 0x7000_0000u64, 0x7100_0000u64);
        assert_eq!(p.plan(&mut fake, vec![big(x)], 1).ops.len(), 1);
        assert_eq!(p.plan(&mut fake, vec![top(t, &[instance(x)]), top(u, &[instance(x)])], 10).ops.len(), 2);
        let (tid, uid) = (p.names[&t], p.names[&u]);
        let rt = p.structures[&tid].record.clone().unwrap();
        let ru = p.structures[&uid].record.clone().unwrap();
        let free = p.records.free();
        // At the cap: x, named by no top level since, is evicted; the
        // records stay.
        let built = p.plan(&mut fake, vec![big(y)], 10 + EVICT_FRAMES + KEEP_FRAMES);
        assert_eq!(built.ops.len(), 1);
        assert_eq!((p.window.aged_out, p.window.aged_out_spared), (1, 1));
        assert!(p.named(x).is_none() && p.tlas(t).is_none());
        assert_eq!(p.structures[&tid].record.as_ref().map(|r| r.span), Some(rt.span));
        assert_eq!(p.structures[&uid].record.as_ref().map(|r| r.span), Some(ru.span));
        assert!(record_whole(&fake, &rt) && record_whole(&fake, &ru));
        assert!(p.records_held.is_empty() && p.records.free() == free);
        check_planner(&p, "evicted");
        // u built again over y and given to a list: held (with y).
        let now = 10 + EVICT_FRAMES + 2 * KEEP_FRAMES;
        p.plan(&mut fake, vec![top(u, &[instance(y)])], now);
        assert_eq!(p.names[&u], uid);
        let ru2 = p.structures[&uid].record.clone().unwrap();
        assert_ne!(ru2.span, ru.span);
        let (gpu, hold, _) = p.bind(u, 99).unwrap();
        assert_eq!(p.record_for(gpu), Some(ru2.gpu));
        // t let go of: its record dated by t's last use, free at once.
        let early = p.window.early;
        p.retire(tid);
        assert!(p.record_for(rt.gpu).is_none() && p.window.early == early + 1);
        p.frame(now);
        assert!(p.records_held.iter().all(|h| h.2 != tid), "{:?}", p.records_held);
        // u let go of while the list holds it: its record stays with it (a
        // top level keeps it), or waits for the list as u does; the one it
        // had before, let go of when it was built again, waits for the list
        // past KEEP_FRAMES.
        p.retire(uid);
        p.frame(now + KEEP_FRAMES);
        let with_u = p.structures.get(&uid).and_then(|s| s.record.as_ref()).map(|r| r.span) == Some(ru2.span);
        assert!(with_u || p.records_held.iter().any(|h| h.2 == uid && h.1.span == ru2.span));
        assert!(p.records_held.iter().any(|h| h.2 == uid && h.1.span == ru.span), "{:?}", p.records_held);
        assert!(!record_free(&p, ru2.span) && !record_free(&p, ru.span) && p.pins.contains_key(&uid));
        check_planner(&p, "held");
        // Record memory taken now finds the held range taken.
        p.plan(&mut fake, vec![top(t, &[instance(y)])], now + KEEP_FRAMES);
        let rt2 = p.structures[&p.names[&t]].record.clone().unwrap();
        assert!(rt2.span.chunk != ru2.span.chunk || rt2.span.offset + rt2.span.len <= ru2.span.offset || ru2.span.offset + ru2.span.len <= rt2.span.offset);
        assert!(record_whole(&fake, &ru2));
        check_planner(&p, "taken");
        // The list reset: free, unless u stays (kept), its record with it.
        drop(hold);
        p.frame(now + KEEP_FRAMES);
        let live = p.structures.get(&uid).and_then(|s| s.record.as_ref()).map(|r| r.span);
        assert_eq!(live.is_some(), !record_free(&p, ru2.span));
        assert!(p.records_held.iter().all(|h| h.2 != uid) && record_free(&p, ru.span));
        check_planner(&p, "reset");
    }

    /// Whether `span` of record memory lies in a free range.
    fn record_free(p: &Planner, span: Span) -> bool {
        p.records.chunks[span.chunk].free.iter().any(|(&at, &n)| at <= span.offset && span.offset + span.len <= at + n)
    }
}
