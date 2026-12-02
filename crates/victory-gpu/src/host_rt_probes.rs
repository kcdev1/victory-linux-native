//! The host side of the probe tracer's splice (`VICTORY_HOST_RT=probes`;
//! `victory_shader::splice`, step 2 of the host DXR pilot): the top levels
//! a spliced program traces.
//!
//! The binding (the translator's side is `victory_shader::splice` and the
//! constants in `victory_shader::emit`): a program with the root SRV
//! `t<SLOT_TLAS + k>` in `ROOT_CBV_SPACE` (`k < HOST_TLAS_VIEWS`) reads a
//! user-data dword of kind `USER_HOST_TLAS + k`, whose slot and dword name
//! a title view in a descriptor table (root parameter `slot`, the view's
//! first dword `dword` of the table, as for `USER_VIEW_ADDRESS`). At each
//! dispatch the host takes the title's top level at that view's address
//! ([`title_tlas`]), asks [`probe_tlas`] for its host top level once
//! ([`bind`]), binds that as the root SRV and writes 1 in the dword; with
//! none it binds a live address that is not traced and writes 0, and every
//! ray of that view is a miss.
//!
//! [`probe_tlas`] is where the structures side (`host_rt`) meets it:
//! given the GPU address of the title's top level (the dest of its build,
//! which its view names) and the list the dispatch is recorded on,
//! `host_rt::host_tlas` gives the host GPU address of the top level built
//! for it, in `D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE`,
//! only if that build and the builds of the bottom levels it names run
//! before the dispatch (recorded earlier on the same list, or on a list
//! submitted already; the builds end with a UAV barrier) and none of them
//! is doubtful, discarded or changed since; the list then holds them until
//! it is reset (`host_rt::Hold`). Otherwise why not (`host_rt::Miss`):
//! never built, not submitted yet, let go of (retired), or invalid.
//!
//! When the top level named there is not given because its build (or a
//! bottom level's) is on a list not submitted yet, or it is invalid, the
//! address's previous top level is (`host_rt`'s `Planner::promote`: the
//! last one whose builds and its bottom levels' were submitted, usually a
//! frame older and never more than `PREVIOUS_FRAMES`, kept as it was until
//! a newer one is submitted): counted apart.
//!
//! The light follows what the tracer gets, picture by picture ([`Light`]):
//! in a picture decided as traced the program that picks the probes' rays
//! runs (`crate::pipeline::probe_rays_left_out`) and the ambient stand-in
//! after the probes' resolve (`crate::ambient`) steps aside, as they do
//! while the title's own builder runs. A picture is decided once, at the
//! picker's dispatch that opens it, from the pictures before: traced after
//! [`SETTLE_FRAMES`] in a row in which every view of every spliced
//! dispatch that named a structure was given a host top level, at least
//! [`SPAN_FRAMES`] pictures after the switch back (hysteresis: hp2's diner
//! switched 33 times in 110 s with 3 and none), and back to the stand-in
//! from the picture after one in which a view was not (that one is taken
//! back), or after [`LEAVE_FRAMES`] in a row with no spliced dispatch.
//! Held past a picture with a view given none, the light would alternate
//! picture by picture between the two whenever such pictures come between
//! whole ones, and no switch would count it. `VICTORY_HOST_RT_HOLD=<n>`
//! ([`hold_from`]) holds it through at most `n` such pictures in a row
//! after [`SETTLE_FRAMES`] whole ones (each keeps the stand-in itself,
//! counted): a gap of a picture or two is then one picture of the
//! stand-in, not [`SPAN_FRAMES`] (m89x, Series X at about 5 pictures a
//! second: one view given none in a 5 s window kept the stand-in for all
//! of it). In a picture decided as
//! traced a view whose top level cannot be given gets the address's
//! previous one up to `host_rt::STRETCH_FRAMES` older than usual, counted
//! apart, before the picture is taken back.
//! The tracer's binds and the ambient passes after it belong to the
//! picture the last picker's dispatch opened (while the frame tick is at
//! most [`LAG_FRAMES`] past it), not to the tick they are recorded at: the
//! game thread's frame wait can end while one picture is being recorded,
//! and the picker, the tracer and the stand-in of one picture would then
//! read different decisions (the tracer on rays not picked with the
//! stand-in aside, or both lights in one picture). And the stand-in steps
//! aside in a picture decided as traced only if its own spliced dispatches
//! were given a top level for every view (else that picture's probes
//! trace misses for that view, and without the stand-in it would have
//! neither light): such a picture is "taken back" (counted). A pass
//! recorded before the picture's first spliced dispatch (the title
//! records them on other lists; hp2: 17 traced pictures taken back in
//! windows where every bind of every view was given) steps aside on the
//! word of the last picture that had one, counted with those of them
//! then given none for a view or no spliced dispatch (neither light
//! there). With none
//! given, every picture keeps the stand-in and the picture is the one
//! without the switch. Each switch is logged with its frame.
//! shortcut: a picture taken back still picked its rays and traced the
//! views it was given; the misses of the others enter the probes' history
//! (the stand-in sets only the diffuse image, `crate::ambient::LIGHT`).
//!
//! Diagnostics builds (`victory_shader::splice::hits_on`): the spliced
//! program adds its committed hits per view (and its rays traced and
//! asked, and the rays traced that met a candidate facing front and
//! facing back: with every triangle of L4 and L5 a candidate, a far field
//! that commits no hit is told from one whose rays meet no triangle, or
//! only front faces) to a small device buffer
//! (`u<SLOT_HITS>`, [`hits`]), copied back on a tracing list every
//! [`HITS_FRAMES`] frames and counted on the line.
//!
//! A dispatch recorded while the top level named there is on a list not
//! submitted yet (the cell: every one) is bound to the address's stand-in
//! (`host_rt::Taken::Deferred`, counted apart), which its list's prelude
//! fills at the submission (`host_rt::fill_at_submission`): counted then
//! per view ([`resolved`]) as given the build named there at the record,
//! a newer one named there since, the previous one or none, and one given
//! none ends a traced light from the next picture ([`Light::late`]). For
//! the light it counts as given when it is recorded only if the last bind
//! of its view left to the submission was given a top level there
//! ([`Light::deferred`]): else the stand-in keeps the picture (where every
//! such bind is given none at the submission, as hp4's cell refused every
//! previous top level, the stand-in lights every picture, as there).
//!
//! The irradiance cache's shadow trace (`VICTORY_HOST_RT_IC=shadow`,
//! `victory_shader::splice::IC_SHADOW_PROGRAM`) binds its views 3 (t356)
//! and 4 (t355) the same way, bind at submission included, and is counted
//! on a line of its own every 5 s while it dispatches ([`shadow_dispatched`]:
//! dispatches, per view the binds as on the probes line and what those left
//! to the submission were given there, committed hits, rays traced and
//! asked). It has no say in the light: a view of it given none leaves that
//! view's rays unoccluded (each cell lit, as without the switch), and a
//! previous top level is not stretched for it, but given whatever order
//! the title's newest build gives its instances (it reads only hit or
//! miss; its stand-ins are not the probe tracer's).
//!
//! The irradiance cache's gather (`VICTORY_HOST_RT_IC=gather`,
//! `victory_shader::splice::IC_GATHER_PROGRAM`) binds its views 5 (t356),
//! 6 (t355) and 7 (t357) the same way, bind at submission included, and is
//! counted on a line of its own every 5 s while it dispatches
//! ([`gather_dispatched`]: as the shadow trace's). It has no say in the
//! light and is not stretched, but its previous top levels are given only
//! while the title orders their instances alike (its hit records name the
//! instance they hit, as the probe tracer's do).
//!
//! The reflections' sun shadow trace (`VICTORY_HOST_RT_REFLECT=shadows`,
//! `victory_shader::splice::REFLECT_SHADOWS_PROGRAM`) binds its views 13
//! (t355) and 14 (t354) the same way, bind at submission included, and is
//! counted on a line of its own every 5 s while it dispatches
//! ([`reflect_shadow_dispatched`]: as the irradiance cache shadow trace's).
//! Like that one it reads only hit or miss, has no say in any light and is
//! not stretched.
//!
//! The reflections' stand-in (`VICTORY_AMBIENT_REFLECT`, `crate::ambient`'s
//! hold after the reflections' last pass) follows the reflections' own ray
//! tracer (`victory_shader::splice::REFLECT_RAYS`), not the probe tracer:
//! [`reflect_stand_in_aside`] decides it picture by picture with the rule
//! of [`Light`] over that tracer's views ([`reflect_ray_view`]), pictures
//! opened by the frame tick (the reflections have no ray picker of ours).
//! That tracer is not spliced (alpha tests inside its loops), so no view
//! is its and the hold stays in every picture, those lit by the spliced
//! probe tracer included: its rays still miss, and without the hold a
//! glossy surface indoors shows the sky.
//!
//! The lamp shadow tracer and the laser (`VICTORY_HOST_RT_LAMPS`,
//! `victory_shader::splice::lamps`) bind their views 15 (t353) and 16 (t354)
//! the same way, each counted on a line of its own ([`lamps`]).
//!
//! The sun family's other programs (`VICTORY_HOST_RT_WALKS=upsample`,
//! `leak`, `leakup`; `victory_shader::splice::walks`) bind their views
//! (24-25, 26-28, 29-31) the same way as the sun trace below, each program
//! counted on a line of its own ([`walks`]).
//!
//! The distant sun shadow trace (`VICTORY_HOST_RT_SUN=trace`,
//! `victory_shader::splice::sun::TRACE_PROGRAM`) binds its views 17 (t356)
//! and 18 (t355) the same way, bind at submission included, and is counted
//! on a line of its own every 5 s while it dispatches ([`sun_dispatched`]:
//! as the shadow trace's). It has no say in the light and is not
//! stretched; its previous top levels are given whatever order the title's
//! newest build gives their instances (it reads whether a ray hit, the
//! hit's distance, and of the hit's instance only what the host instance
//! itself holds: its contribution).
//!
//! Counters, on a line every 5 s while a spliced program dispatches: its
//! dispatches, per view the binds whose view gave an address, those given
//! the host top level named there and those given the previous one, those
//! given none by why, those left to the submission and, per view, what
//! these were given there, the dispatches of the program that picks the rays
//! run and left out, the pictures whose light was the tracer's and the
//! stand-in's, of the tracer's those taken back, those whose stand-in
//! stepped aside before their first spliced dispatch and of them those
//! then given none for a view (`aside_early`, `aside_early_wrong`), and
//! the switches between them, the committed hits copied back
//! (diagnostics), and the console's
//! node-visit budget the program would have had (the dword at 0x78 of its CBV at table dword 112, read
//! on the CPU at the line; unknown U3 of tools/host-rt-checks-2026-11-27.md:
//! the host walks without one, so a small budget there means rays the
//! console sent to the far field get a near hit here).

use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

use crate::descriptor::View;
use crate::host_rt::{AtSubmission, Fill, Miss, Resolved, Taken};

/// The lamp shadow tracer's and the laser's lines (`VICTORY_HOST_RT_LAMPS`).
#[path = "host_rt_lamps.rs"]
pub(crate) mod lamps;

/// The distant sun family's other walks' lines (`VICTORY_HOST_RT_WALKS`).
#[path = "host_rt_walks.rs"]
pub(crate) mod walks;

/// `D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE`.
const RTAS_DIMENSION: u32 = 11;
const REPORT: Duration = Duration::from_secs(5);
/// The probe tracer's constant buffer view (table dword 112) and its
/// budget's byte in it (`s_buffer_load_dword s32, s[8:11], 0x78`).
pub(crate) const BUDGET_VIEW_DWORD: u32 = 112;
const BUDGET_BYTE: u64 = 0x78;
/// Pictures in a row whose spliced dispatches were given a host top level
/// for every view before the light is the tracer's ([`Light`]). hp2's
/// diner, with 3: 16 traced spans of 1-4 pictures and 33 switches in 110
/// s, each a step of about 40% in brightness (strobing at 2.5-10 Hz).
pub(crate) const SETTLE_FRAMES: u32 = 12;
/// Pictures in a row with no spliced dispatch (or a tick skipped) before
/// the light is the stand-in's again. A picture with a view given none
/// ends the tracer's light at once: it keeps the stand-in itself (taken
/// back, [`Light::aside`]), and held past it the tracer's light would
/// alternate with the stand-in picture by picture whenever such pictures
/// come between whole ones, a step of about 40% in brightness each time,
/// with no switch counted.
pub(crate) const LEAVE_FRAMES: u32 = 4;
/// Pictures at least from a switch to the stand-in to the next switch to
/// the tracer's light (about 2 s).
pub(crate) const SPAN_FRAMES: u32 = 24;
/// Frame ticks past the picture the last picker's dispatch opened within
/// which binds and ambient passes still belong to it ([`Light`]); past
/// that (no picker's dispatch for a while) they open frames by the tick.
pub(crate) const LAG_FRAMES: u64 = 2;
/// Switches of the light logged one by one (later ones are counted).
const SWITCHES_LOGGED: u64 = 400;

/// The host top level for the title's at `title`, for a dispatch recorded
/// now on `list` (its view `k`), and which one it is (see the module
/// notes); with `stretch` (its picture's light is the tracer's) the
/// address's previous one may be older ([`crate::host_rt`]'s
/// `STRETCH_FRAMES`).
/// The probe tracer's views read which instance they hit; the shadow
/// trace's only whether they hit (`host_rt::Fill::ordered`).
pub(crate) fn probe_tlas(title: u64, list: &crate::host::HostList, stretch: bool, k: usize) -> Result<(u64, Taken), Miss> {
    crate::host_rt::host_tlas(title, list, stretch, reads_instances(k), k)
}

/// Whether what view `k`'s program writes names the instance a ray hit
/// (the probe tracer's and the gather's hit records; the shadow trace
/// writes only hit or miss).
fn reads_instances(k: usize) -> bool {
    probe_view(k)
        || GATHER_VIEWS.contains(&k)
        || PRIMARY_GATHER_VIEWS.contains(&k)
        || ALPHA_GATHER_VIEWS.contains(&k)
        || REFLECT_RAY_VIEWS.contains(&k)
}

/// The GPU address of the ray tracing structure a title view names: an
/// acceleration structure view's location; a buffer view's start
/// otherwise (`None` for a view of neither).
pub(crate) fn title_tlas(view: &View) -> Option<u64> {
    let words = match view {
        View::Shader(_, Some(d)) => Some(&d[..]),
        View::Placed(false, _, d) => Some(&d[..10]),
        _ => None,
    };
    if let Some(d) = words
        && d[1] == RTAS_DIMENSION
    {
        // D3D12_SHADER_RESOURCE_VIEW_DESC: format, dimension, mapping, then
        // the union on 8 bytes, whose first member here is the location.
        let at = u64::from(d[4]) | u64::from(d[5]) << 32;
        return (at != 0).then_some(at);
    }
    crate::descriptor::host::buffer_range(view).map(|r| r.0).filter(|&a| a != 0)
}

/// Per view, the binds whose view gave an address, given the top level
/// named there, given the previous one, given none by why ([`Miss`]), and
/// of those given the previous one, those given it older than usual
/// ([`Taken::Stretched`]), and those given none as the previous one's
/// instances are ordered otherwise than the title's now ([`Miss::Shifted`];
/// these two last, so the fields before stay where they were on the line).
const ADDRESSED: usize = 0;
const GIVEN_NOW: usize = 1;
const GIVEN_PREVIOUS: usize = 2;
const NEVER_BUILT: usize = 3;
const NOT_SUBMITTED: usize = 4;
const RETIRED: usize = 5;
const INVALID: usize = 6;
const STRETCHED: usize = 7;
const SHIFTED: usize = 8;
/// Binds left to their list's submission ([`Taken::Deferred`]), counted
/// apart from those given at the record; what they were given there is
/// counted when the list is submitted ([`resolved`], [`AT_OWN`] ...).
const DEFERRED: usize = 9;
const KINDS: usize = 10;
/// Per view, of the binds left to their list's submission: given there the
/// build named at the address at the record, a newer one named there
/// since, the previous one, none; those whose build named there at the
/// record was then still not submitted (its build later in submission
/// order than the tracer's list), and those whose address names another
/// build since the record (`host_rt::Resolved::replaced`).
const AT_OWN: usize = 0;
const AT_NEWER: usize = 1;
const AT_PREVIOUS: usize = 2;
const AT_NONE: usize = 3;
const AT_LATER: usize = 4;
const AT_REPLACED: usize = 5;
const AT_KINDS: usize = 6;
/// Every host view (`victory_shader::emit::HOST_TLAS_VIEWS`), and whether
/// view `k` is one of the probe tracer's (the others are the shadow
/// trace's: [`shadow_dispatched`]).
const VIEWS: usize = victory_shader::emit::HOST_TLAS_VIEWS as usize;
/// Every counted view (`victory_shader::emit::HITS_VIEWS`): the host views,
/// then two that only count, the reflection tracer's second half on t355
/// and on t354 ([`REFLECT_SECOND_VIEWS`]).
const HITS_VIEWS: usize = victory_shader::emit::HITS_VIEWS as usize;
const REFLECT_SECOND_VIEWS: [usize; 2] =
    [victory_shader::emit::REFLECT_SECOND_MAIN as usize, victory_shader::emit::REFLECT_SECOND_MAIN as usize + 1];
fn probe_view(k: usize) -> bool {
    u8::try_from(k)
        .ok()
        .and_then(victory_shader::splice::view_program)
        .is_some_and(|s| std::ptr::eq(s, &victory_shader::splice::PROBES_PROGRAM))
}
/// The shadow trace's views: t356 (S2, the main structure), t355 (S1, the
/// near field).
const SHADOW_VIEWS: [usize; 2] = [
    victory_shader::splice::IC_SHADOW_PROGRAM.first_view as usize,
    victory_shader::splice::IC_SHADOW_PROGRAM.first_view as usize + 1,
];

/// The distant sun shadow trace's views: t356 (walks B, D), t355 (walks
/// A, C).
const SUN_VIEWS: [usize; 2] = [
    victory_shader::splice::sun::TRACE_PROGRAM.first_view as usize,
    victory_shader::splice::sun::TRACE_PROGRAM.first_view as usize + 1,
];

/// The gather's views: t356 (L2, L3, L6, L8), t355 (L1, L4, L5), t357
/// (L7).
const GATHER_VIEWS: [usize; 3] = [
    victory_shader::splice::IC_GATHER_PROGRAM.first_view as usize,
    victory_shader::splice::IC_GATHER_PROGRAM.first_view as usize + 1,
    victory_shader::splice::IC_GATHER_PROGRAM.first_view as usize + 2,
];

/// The reflections' sun shadow trace's views: t355 (RS2, RS3: the main
/// structure), t354 (RS1: the near field).
const REFLECT_SHADOW_VIEWS: [usize; 2] = [
    victory_shader::splice::REFLECT_SHADOWS_PROGRAM.first_view as usize,
    victory_shader::splice::REFLECT_SHADOWS_PROGRAM.first_view as usize + 1,
];

/// The reflections' ray tracer's views (`VICTORY_HOST_RT_REFLECT=
/// rays-lane`, `victory_shader::splice::reflect::RAYS_PROGRAM`): t355
/// (loops 1, 3, 5 and 6), t354 (loops 2 and 4), t356 (the far loop). They read
/// instances ([`reads_instances`]): the post-blocks name the instance hit.
const REFLECT_RAY_VIEWS: [usize; 3] = [
    victory_shader::splice::reflect::RAYS_PROGRAM.first_view as usize,
    victory_shader::splice::reflect::RAYS_PROGRAM.first_view as usize + 1,
    victory_shader::splice::reflect::RAYS_PROGRAM.first_view as usize + 2,
];

/// Whether view `k` is one of the reflections' ray tracer's
/// (`victory_shader::splice::REFLECT_RAYS`) for its stand-in's rule
/// ([`reflect_stand_in_aside`]): none while that program is not spliced
/// whole (`victory_shader::splice::reflect::WHOLE`).
fn reflect_ray_view(k: usize) -> bool {
    victory_shader::splice::reflect::WHOLE
        && victory_shader::splice::spliced_named(victory_shader::splice::REFLECT_RAYS).is_some()
        && u8::try_from(k)
            .ok()
            .and_then(victory_shader::splice::view_program)
            .is_some_and(|s| s.hash == victory_shader::splice::REFLECT_RAYS)
}

fn kind(miss: Miss) -> usize {
    match miss {
        Miss::NeverBuilt => NEVER_BUILT,
        Miss::NotSubmitted => NOT_SUBMITTED,
        Miss::Retired => RETIRED,
        Miss::Invalid => INVALID,
        Miss::Shifted => SHIFTED,
    }
}

fn miss_name(miss: Miss) -> &'static str {
    match miss {
        Miss::NeverBuilt => "never built",
        Miss::NotSubmitted => "not submitted yet",
        Miss::Retired => "retired",
        Miss::Invalid => "invalid",
        Miss::Shifted => "instances ordered otherwise",
    }
}

struct Counts {
    dispatches: AtomicU64,
    /// Dispatches of the spliced shadow trace, and of the gather.
    shadow_dispatches: AtomicU64,
    gather_dispatches: AtomicU64,
    /// Dispatches of the spliced sun shadow trace of the reflections.
    reflect_shadow_dispatches: AtomicU64,
    reflect_ray_dispatches: AtomicU64,
    /// Of those, by the half their pass picks (`s13`, the root constants'
    /// first dword: `victory_shader::splice::reflect::FIRST_HALF` the
    /// first): first, second, pass not read.
    reflect_ray_halves: [AtomicU64; 3],
    /// Dispatches of the spliced distant sun shadow trace.
    sun_dispatches: AtomicU64,
    /// Dispatches of the program that picks the probes' rays: run, left out.
    picked: AtomicU64,
    left_out: AtomicU64,
    /// Per view, by kind ([`ADDRESSED`] ...).
    binds: [[AtomicU64; KINDS]; VIEWS],
    /// Per view, by kind ([`AT_OWN`] ...).
    at_submission: [[AtomicU64; AT_KINDS]; VIEWS],
    /// Committed hits per view copied back since the line before, rays
    /// traced and rays asked per view, and the copies read ([`hits`]; the
    /// probes line and the shadow trace's each take their own views, the
    /// copies read only the probes line).
    hits: [AtomicU64; HITS_VIEWS],
    rays: [[AtomicU64; HITS_VIEWS]; 2],
    /// Per view the rays traced that met a candidate (a triangle not
    /// opaque, seen by the title's candidate code) facing front, and back.
    faces: [[AtomicU64; HITS_VIEWS]; 2],
    hit_reads: AtomicU64,
}

#[allow(clippy::declare_interior_mutable_const)]
const ZERO: AtomicU64 = AtomicU64::new(0);
#[allow(clippy::declare_interior_mutable_const)]
const VIEW: [AtomicU64; KINDS] = [ZERO; KINDS];
#[allow(clippy::declare_interior_mutable_const)]
const PER_VIEW: [AtomicU64; HITS_VIEWS] = [ZERO; HITS_VIEWS];
#[allow(clippy::declare_interior_mutable_const)]
const AT_VIEW: [AtomicU64; AT_KINDS] = [ZERO; AT_KINDS];

static COUNTS: Counts = Counts {
    dispatches: ZERO,
    shadow_dispatches: ZERO,
    gather_dispatches: ZERO,
    reflect_shadow_dispatches: ZERO,
    reflect_ray_dispatches: ZERO,
    reflect_ray_halves: [ZERO; 3],
    sun_dispatches: ZERO,
    picked: ZERO,
    left_out: ZERO,
    binds: [VIEW; VIEWS],
    at_submission: [AT_VIEW; VIEWS],
    hits: [ZERO; HITS_VIEWS],
    rays: [PER_VIEW; 2],
    faces: [PER_VIEW; 2],
    hit_reads: ZERO,
};

fn count(k: usize, what: usize) {
    if let Some(n) = COUNTS.binds.get(k) {
        n[what].fetch_add(1, Relaxed);
    }
}

/// What the spliced tracer was given, picture by picture, and the light
/// each takes from it: the tracer's (the probes' rays picked, the ambient
/// stand-in aside) or the stand-in's (as without the switch). A picture
/// is opened, and its light decided, by the dispatch of the program that
/// picks the probes' rays ([`Light::pick`]) at a frame tick the picture
/// before did not have, from the pictures before it: the tracer's after
/// [`SETTLE_FRAMES`] in a row each with a spliced dispatch and every view
/// of them that named a structure given one (now or the previous), at
/// least [`SPAN_FRAMES`] after the last switch; the stand-in's from the
/// picture after one with a view given none, or after [`LEAVE_FRAMES`] in
/// a row with no spliced dispatch. Binds and ambient passes belong to the picture opened last
/// while the tick is at most [`LAG_FRAMES`] past it ([`Light::frame_for`]);
/// without a picker's dispatch they open frames by the tick, one after
/// another (a tick skipped is a frame with no spliced dispatch). The
/// stand-in steps aside only in a picture decided as traced whose spliced
/// dispatches so far were given a structure for every view, or, before the
/// first of them, whose last picture with one was ([`Light::aside`]).
#[derive(Debug, Default)]
pub(crate) struct Light {
    started: bool,
    /// The picture being counted (the tick it was opened at), whether a
    /// picker's dispatch opened it, whether it had a spliced dispatch, the
    /// first view in it given no structure and why, and whether its
    /// stand-in was kept although it was decided as traced.
    frame: u64,
    picked: bool,
    dispatched: bool,
    short: Option<(usize, Miss)>,
    taken_back: bool,
    /// Whether its stand-in stepped aside before its first spliced
    /// dispatch, on the word of the last picture that had one.
    early: bool,
    /// The light decided for it; the pictures in a row before it given all
    /// they asked for, and those not; closed pictures since the last
    /// switch; closed pictures in a row whose light was the tracer's and
    /// that kept it (not taken back); whether the last closed picture with
    /// a spliced dispatch was given a structure for every view.
    traced: bool,
    streak: u32,
    unfed: u32,
    since: u32,
    traced_run: u32,
    last_fed: bool,
    /// A bind left to its list's submission and given none there (its
    /// view and why, [`Light::late`]), since the last picture was closed.
    late: Option<(usize, Miss)>,
    /// Per view, whether its last bind left to its list's submission was
    /// given a top level there ([`Light::deferred`]); and the binds left to
    /// the submission counted for the light as given none at the record
    /// for that, in the report window.
    deferred_given: [bool; VIEWS],
    deferred_doubted: u64,
    /// Switches between the two so far; pictures closed with each light,
    /// those decided as traced that kept the stand-in, and those whose
    /// stand-in stepped aside early and of them those that then had a
    /// view given none or no spliced dispatch, in the report window.
    switches: u64,
    traced_frames: u64,
    stand_in_frames: u64,
    taken_back_frames: u64,
    early_frames: u64,
    early_wrong_frames: u64,
    /// [`hold_from`] (`VICTORY_HOST_RT_HOLD`): pictures in a row not given
    /// every view through which a traced light stays the tracer's, after
    /// at least [`SETTLE_FRAMES`] whole ones (0: none, as before); the
    /// whole pictures in a row before the gap being closed; and, in the
    /// report window, the gaps held so and their pictures.
    hold: u32,
    gap_after: u32,
    held_gaps: u64,
    held_frames: u64,
}

/// `VICTORY_HOST_RT_HOLD` (`text`): through how many pictures in a row
/// not given a host top level for every view the probes' light stays the
/// tracer's once settled ([`Light::at`]): a number, at most one less than
/// [`LEAVE_FRAMES`]; unset, `0` or `off`: none, as before. Each such
/// picture still keeps the stand-in itself where a view was given none
/// ([`Light::aside`]: taken back), and a view given none at a submission
/// keeps it in the pictures after until a submission gives that view one
/// again ([`Light::deferred`]); only the switch back, with its
/// [`SPAN_FRAMES`] before the tracer's light may return, is left out. No
/// image of an earlier traced picture is shown in its place: none is kept.
fn hold_from(text: Option<&str>) -> u32 {
    match text.map(str::trim) {
        None | Some("" | "0" | "off") => 0,
        Some(t) => match t.parse::<u32>() {
            Ok(n) => n.min(LEAVE_FRAMES - 1),
            Err(_) => {
                tracing::warn!(value = t, "VICTORY_HOST_RT_HOLD: not a number of pictures, no gap is held");
                0
            }
        },
    }
}

/// [`hold_from`] from the environment (said once).
fn hold_frames() -> u32 {
    static ON: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let n = hold_from(std::env::var("VICTORY_HOST_RT_HOLD").ok().as_deref());
        if n > 0 {
            tracing::info!(
                pictures = n,
                "VICTORY_HOST_RT_HOLD: the probes' light stays the tracer's through this many pictures in a row not \
                 given every view once settled (each keeps the stand-in itself; host rt probes lines count them)"
            );
        }
        n
    })
}

/// A switch of the light ([`Light::at`]): its frame, the new light, and
/// for a switch back to the stand-in the picture before's first view given
/// nothing and why (`None`: that picture had no spliced dispatch).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Switch {
    pub(crate) frame: u64,
    pub(crate) traced: bool,
    pub(crate) missed: Option<(usize, Miss)>,
}

impl Light {
    /// The picture `frame` is going on (opened by a picker's dispatch,
    /// `picked`, or by the tick): the one before it, if this is a new
    /// one, is closed and the light of this one decided. The switch, if
    /// the light changed.
    fn at(&mut self, frame: u64, picked: bool) -> Option<Switch> {
        if self.started && frame == self.frame {
            return None;
        }
        let mut missed = None;
        if self.started {
            if self.traced {
                self.traced_frames += 1;
            } else {
                self.stand_in_frames += 1;
            }
            // Opened by the tick, a tick skipped had no spliced dispatch;
            // pictures opened by the picker follow one another whatever
            // the tick did between them.
            let next = picked || frame == self.frame + 1;
            // A bind given none at its list's submission counts against
            // the picture closed after it: its own may be closed already.
            let late = self.late.take();
            let fed = self.dispatched && self.short.is_none() && late.is_none();
            let whole = fed && next;
            if !whole && self.unfed == 0 {
                self.gap_after = self.streak;
            }
            self.streak = if whole { self.streak.saturating_add(1) } else { 0 };
            self.unfed = if whole { 0 } else { self.unfed.saturating_add(1) };
            self.since = self.since.saturating_add(1);
            let kept = self.traced && fed && !self.taken_back;
            self.traced_run = if kept { self.traced_run.saturating_add(1) } else { 0 };
            if self.dispatched {
                self.last_fed = self.short.is_none() && late.is_none();
            }
            if self.early && !fed {
                self.early_wrong_frames += 1;
            }
            missed = self.short.or(late);
        }
        self.started = true;
        self.frame = frame;
        self.picked = false;
        self.dispatched = false;
        self.short = None;
        self.taken_back = false;
        self.early = false;
        // Hysteresis: in after SETTLE_FRAMES whole pictures, at least
        // SPAN_FRAMES pictures after the switch out; out after a picture
        // with a view given none, or LEAVE_FRAMES in a row with no spliced
        // dispatch. With [`Light::hold`], a gap of at most that many
        // pictures with a view given none after SETTLE_FRAMES whole ones
        // is held (counted).
        let traced = if self.traced {
            let held = missed.is_some()
                && self.unfed <= self.hold
                && self.unfed < LEAVE_FRAMES
                && self.gap_after >= SETTLE_FRAMES;
            if held {
                self.held_frames += 1;
                self.held_gaps += u64::from(self.unfed == 1);
            }
            held || !(missed.is_some() || self.unfed >= LEAVE_FRAMES)
        } else {
            self.streak >= SETTLE_FRAMES && self.since >= SPAN_FRAMES
        };
        if traced == self.traced {
            return None;
        }
        self.traced = traced;
        self.switches += 1;
        self.since = 0;
        Some(Switch { frame, traced, missed: if traced { None } else { missed } })
    }

    /// The picture a bind or an ambient pass recorded at tick `tick`
    /// belongs to: the one a picker's dispatch opened, while `tick` is at
    /// most [`LAG_FRAMES`] past it; else the tick's own.
    fn frame_for(&self, tick: u64) -> u64 {
        if self.started && self.picked && tick <= self.frame + LAG_FRAMES {
            self.frame
        } else {
            tick
        }
    }

    /// A dispatch of the program that picks the probes' rays at tick
    /// `tick`: it opens a picture at a tick the one before did not have
    /// (else it is that one's), and its light is whether it is traced.
    fn pick(&mut self, tick: u64) -> (bool, Option<Switch>) {
        let switch = self.at(tick, true);
        self.picked = true;
        (self.traced, switch)
    }

    /// A spliced dispatch's view `k` recorded at tick `tick` given a
    /// structure, or none for `miss`.
    fn note(&mut self, tick: u64, k: usize, miss: Option<Miss>) -> Option<Switch> {
        let switch = self.at(self.frame_for(tick), false);
        self.dispatched = true;
        if let Some(m) = miss
            && self.short.is_none()
        {
            self.short = Some((k, m));
        }
        switch
    }

    /// A spliced dispatch's view `k` recorded at tick `tick` left to its
    /// list's submission ([`Taken::Deferred`]): as given, if the last bind
    /// of the view left to the submission was given a top level there;
    /// else as not submitted (counted): a stand-in given none at the
    /// submission traces an empty top level in a picture whose passes
    /// were already recorded with the tracer's light, and in hp4's cell
    /// every previous top level was refused. The first such bind of a view
    /// waits for a submission's word.
    fn deferred(&mut self, tick: u64, k: usize) -> Option<Switch> {
        let given = self.deferred_given.get(k).copied().unwrap_or(false);
        if !given {
            self.deferred_doubted += 1;
        }
        self.note(tick, k, (!given).then_some(Miss::NotSubmitted))
    }

    /// What a bind of view `k` left to its list's submission was given
    /// there: the word for the next such bind of the view
    /// ([`Light::deferred`]).
    fn resolved(&mut self, k: usize, given: bool) {
        if let Some(g) = self.deferred_given.get_mut(k) {
            *g = given;
        }
    }

    /// A bind of view `k` left to its list's submission was given none
    /// there, for `miss`: the picture being counted when it is closed is
    /// not whole, and a traced light goes back to the stand-in from the
    /// next one (the passes of the bind's own picture were recorded with
    /// the light it had: shortcut, counted as `none` on the line).
    fn late(&mut self, k: usize, miss: Miss) {
        if self.late.is_none() {
            self.late = Some((k, miss));
        }
    }

    /// Whether the ambient stand-in steps aside for a pass recorded at
    /// tick `tick`: its picture is decided as traced and its spliced
    /// dispatches so far were given a structure for every view (else the
    /// picture is taken back, counted once). Before its first spliced
    /// dispatch, on the word of the last picture that had one (counted:
    /// the title records the passes after the tracer on other lists, and
    /// a pass may be recorded first; hp2: 17 traced pictures taken back in
    /// windows where every bind of every view was given).
    fn aside(&mut self, tick: u64) -> (bool, Option<Switch>) {
        let switch = self.at(self.frame_for(tick), false);
        let fed = self.short.is_none() && (self.dispatched || self.last_fed);
        let aside = self.traced && fed;
        if aside && !self.dispatched && !self.early {
            self.early = true;
            self.early_frames += 1;
        }
        if self.traced && !aside && !self.taken_back {
            self.taken_back = true;
            self.taken_back_frames += 1;
        }
        (aside, switch)
    }
}

static LIGHT: Mutex<Light> = Mutex::new(Light {
    started: false,
    frame: 0,
    picked: false,
    dispatched: false,
    short: None,
    taken_back: false,
    early: false,
    traced: false,
    streak: 0,
    unfed: 0,
    since: 0,
    traced_run: 0,
    last_fed: false,
    late: None,
    deferred_given: [false; VIEWS],
    deferred_doubted: 0,
    switches: 0,
    traced_frames: 0,
    stand_in_frames: 0,
    taken_back_frames: 0,
    early_frames: 0,
    early_wrong_frames: 0,
    hold: 0,
    gap_after: 0,
    held_gaps: 0,
    held_frames: 0,
});

fn light() -> std::sync::MutexGuard<'static, Light> {
    let mut l = LIGHT.lock().unwrap_or_else(|e| e.into_inner());
    if !l.started {
        l.hold = hold_frames();
    }
    l
}

/// Logs a switch of the light (the first [`SWITCHES_LOGGED`]: the frames
/// the stand-in was back are those from each "back" to the next "the
/// tracer's").
fn said(switch: Option<Switch>, switches: u64) {
    let Some(s) = switch else { return };
    if switches > SWITCHES_LOGGED {
        return;
    }
    if s.traced {
        tracing::info!(
            frame = s.frame,
            switches,
            "host rt probes: from this frame the light is the spliced tracer's (the ambient stand-in steps aside, \
             the probes' rays are picked): every view of the pictures before was given a host top level"
        );
    } else {
        let (view, why) = match s.missed {
            Some((k, m)) => (Some(k), miss_name(m)),
            None => (None, "no spliced dispatch"),
        };
        tracing::info!(
            frame = s.frame,
            switches,
            view = ?view,
            why,
            "host rt probes: from this frame the ambient stand-in is back (and the probes' rays are left out): \
             the picture before was not given a host top level for every view"
        );
    }
}

/// The host top level for view `k` of a dispatch, whose title view is
/// `view`, counted (by why, when none) and noted for the frame's light;
/// `lookup` is [`probe_tlas`] (a test's own in tests), asked with whether
/// the picture's light is the tracer's (it may stretch the previous top
/// level's age then).
/// Asked once per view and dispatch: that one answer is both the root SRV
/// and the user-data dword (`State::host_tlas` in `draw.rs`). Two lookups
/// could disagree once the structures side's planner changes between them
/// (another thread's build, rebuild or eviction), and a dword of 1 over
/// the scratch the host binds without a structure would trace a buffer
/// that is not one.
pub(crate) fn bind(
    k: usize,
    view: Option<&View>,
    lookup: impl FnOnce(u64, bool) -> Result<(u64, Taken), Miss>,
) -> Option<u64> {
    bind_in(crate::frame::current(), k, view, lookup)
}

fn bind_in(
    frame: u64,
    k: usize,
    view: Option<&View>,
    lookup: impl FnOnce(u64, bool) -> Result<(u64, Taken), Miss>,
) -> Option<u64> {
    let title = view.and_then(title_tlas)?;
    count(k, ADDRESSED);
    let probes = probe_view(k);
    // The light of the picture this bind belongs to (opened by it, if new);
    // the shadow trace's binds have no say in it, and are not stretched.
    let stretch = probes && {
        let mut l = light();
        let at = l.frame_for(frame);
        let switch = l.at(at, false);
        let (traced, switches) = (l.traced, l.switches);
        drop(l);
        said(switch, switches);
        traced
    };
    let mut deferred = false;
    let (host, miss) = match lookup(title, stretch) {
        Ok((gpu, taken)) => {
            deferred = matches!(taken, Taken::Deferred(_));
            // (a bind left to the submission is noted there: [`resolved`])
            #[cfg(feature = "diagnostics")]
            if probes && let Some(b) = bound_at_record(taken) {
                crate::host_rt_light::bound(k, b);
            }
            count(k, match taken {
                Taken::Now => GIVEN_NOW,
                Taken::Previous | Taken::Stretched => GIVEN_PREVIOUS,
                Taken::Deferred(_) => DEFERRED,
            });
            if taken == Taken::Stretched {
                count(k, STRETCHED);
            }
            (Some(gpu), None)
        }
        Err(miss) => {
            count(k, kind(miss));
            #[cfg(feature = "diagnostics")]
            if probes {
                crate::host_rt_light::bound(k, crate::host_rt_light::Bound::None);
            }
            (None, Some(miss))
        }
    };
    // The reflections' ray tracer's views are the word for the
    // reflections' stand-in ([`reflect_stand_in_aside`]).
    if reflect_ray_view(k) {
        reflect_noted(frame, k, deferred, miss);
    }
    if !probes {
        return host;
    }
    let mut l = light();
    let switch = if deferred { l.deferred(frame, k) } else { l.note(frame, k, miss) };
    let switches = l.switches;
    drop(l);
    said(switch, switches);
    host
}

/// The binds a list's prelude resolved at its submission
/// (`crate::host_rt::fill_at_submission`): counted per view, one given
/// none ends a traced light from the picture after the one being counted
/// ([`Light::late`]), and each probe view's is the word for its next bind
/// left to the submission ([`Light::resolved`]).
pub(crate) fn resolved(resolved: &[(Fill, Resolved)]) {
    let first = tally(resolved);
    #[cfg(feature = "diagnostics")]
    for (f, r) in resolved.iter().filter(|(f, _)| probe_view(f.view)) {
        crate::host_rt_light::bound(f.view, bound_at_submission(r.given));
    }
    let mut l = light();
    for (f, r) in resolved.iter().filter(|(f, _)| probe_view(f.view)) {
        l.resolved(f.view, !matches!(r.given, AtSubmission::None(_)));
    }
    if let Some((k, miss)) = first {
        l.late(k, miss);
    }
    drop(l);
    reflect_resolved(resolved);
}

/// The light of the reflections, picture by picture: [`Light`]'s rule over
/// the views of the reflections' ray tracer ([`reflect_ray_view`]), each
/// picture opened by the frame tick of its first bind or pass.
static REFLECT_LIGHT: Mutex<Light> = Mutex::new(Light::idle());

fn reflect_light() -> std::sync::MutexGuard<'static, Light> {
    REFLECT_LIGHT.lock().unwrap_or_else(|e| e.into_inner())
}

impl Light {
    /// No picture yet, the stand-in's light.
    const fn idle() -> Self {
        Light {
            started: false,
            frame: 0,
            picked: false,
            dispatched: false,
            short: None,
            taken_back: false,
            early: false,
            traced: false,
            streak: 0,
            unfed: 0,
            since: 0,
            traced_run: 0,
            last_fed: false,
            late: None,
            deferred_given: [false; VIEWS],
            deferred_doubted: 0,
            switches: 0,
            traced_frames: 0,
            stand_in_frames: 0,
            taken_back_frames: 0,
            early_frames: 0,
            early_wrong_frames: 0,
            hold: 0,
            gap_after: 0,
            held_gaps: 0,
            held_frames: 0,
        }
    }
}

/// A bind of view `k` of the reflections' ray tracer recorded at tick
/// `frame`: given a top level, left to its list's submission (`deferred`)
/// or given none for `miss`.
fn reflect_noted(frame: u64, k: usize, deferred: bool, miss: Option<Miss>) {
    let mut l = reflect_light();
    let switch = if deferred { l.deferred(frame, k) } else { l.note(frame, k, miss) };
    let switches = l.switches;
    drop(l);
    reflect_said(switch, switches);
}

/// What the binds of the reflections' ray tracer left to their list's
/// submission were given there (as [`resolved`] does for the probe
/// tracer's): each view's is the word for its next such bind, and one
/// given none ends a traced light from the next picture.
fn reflect_resolved(resolved: &[(Fill, Resolved)]) {
    if !resolved.iter().any(|(f, _)| reflect_ray_view(f.view)) {
        return;
    }
    let mut l = reflect_light();
    for (f, r) in resolved.iter().filter(|(f, _)| reflect_ray_view(f.view)) {
        l.resolved(f.view, !matches!(r.given, AtSubmission::None(_)));
        if let AtSubmission::None(miss) = r.given {
            l.late(f.view, miss);
        }
    }
}

/// Logs a switch of the reflections' light (the first [`SWITCHES_LOGGED`]).
fn reflect_said(switch: Option<Switch>, switches: u64) {
    let Some(s) = switch else { return };
    if switches > SWITCHES_LOGGED {
        return;
    }
    if s.traced {
        tracing::info!(
            frame = s.frame,
            switches,
            "host rt reflect: from this frame the reflections are the spliced tracer's (the reflection stand-in \
             steps aside): every view of the pictures before was given a host top level"
        );
    } else {
        let (view, why) = match s.missed {
            Some((k, m)) => (Some(k), miss_name(m)),
            None => (None, "no spliced dispatch"),
        };
        tracing::info!(
            frame = s.frame,
            switches,
            view = ?view,
            why,
            "host rt reflect: from this frame the reflection stand-in is back: the picture before was not given a \
             host top level for every view"
        );
    }
}

/// The reflections' hold after their last pass (`crate::ambient::hold`,
/// `VICTORY_AMBIENT_REFLECT`): whether it steps aside, the picture's
/// reflections being the spliced ray tracer's and its spliced dispatches
/// given a structure for every view ([`Light::aside`] over
/// [`reflect_ray_view`]). False while the reflections' ray tracer is not
/// spliced whole (`victory_shader::splice::reflect::WHOLE`: `rays-lane`
/// now splices all seven loops) or not spliced in this process: the hold
/// then stays in every picture.
pub(crate) fn reflect_stand_in_aside() -> bool {
    if !victory_shader::splice::reflect::WHOLE
        || victory_shader::splice::spliced_named(victory_shader::splice::REFLECT_RAYS).is_none()
    {
        return false;
    }
    let mut l = reflect_light();
    let (aside, switch) = l.aside(crate::frame::current());
    let switches = l.switches;
    drop(l);
    reflect_said(switch, switches);
    aside
}

/// What a probe view's bind at the record gave it, for the light tally
/// (`crate::host_rt_light::Bound`): none for a bind left to the
/// submission (counted there: [`bound_at_submission`]); the previous one,
/// stretched or not, is the previous one.
#[cfg(feature = "diagnostics")]
fn bound_at_record(taken: Taken) -> Option<crate::host_rt_light::Bound> {
    use crate::host_rt_light::Bound;
    match taken {
        Taken::Now => Some(Bound::AtRecord),
        Taken::Previous | Taken::Stretched => Some(Bound::Previous),
        Taken::Deferred(_) => None,
    }
}

/// What a probe view's bind left to the submission gave it, for the light
/// tally: its own build at the record's, a newer one named there since
/// (its own frame's recorded after it among them), the previous one
/// (stretched or not), none.
#[cfg(feature = "diagnostics")]
fn bound_at_submission(given: AtSubmission) -> crate::host_rt_light::Bound {
    use crate::host_rt_light::Bound;
    match given {
        AtSubmission::Own => Bound::AtRecord,
        AtSubmission::Newer | AtSubmission::Frame => Bound::Since,
        AtSubmission::Previous | AtSubmission::Stretched => Bound::Previous,
        AtSubmission::None(_) => Bound::None,
    }
}

/// [`resolved`]'s counts; the first view given none, and why.
fn tally(resolved: &[(Fill, Resolved)]) -> Option<(usize, Miss)> {
    let mut first = None;
    for (f, r) in resolved {
        let Some(n) = COUNTS.at_submission.get(f.view) else { continue };
        let what = match r.given {
            AtSubmission::Own => AT_OWN,
            AtSubmission::Newer | AtSubmission::Frame => AT_NEWER,
            AtSubmission::Previous | AtSubmission::Stretched => AT_PREVIOUS,
            AtSubmission::None(_) => AT_NONE,
        };
        n[what].fetch_add(1, Relaxed);
        if r.later {
            n[AT_LATER].fetch_add(1, Relaxed);
        }
        if r.replaced {
            n[AT_REPLACED].fetch_add(1, Relaxed);
        }
        if let AtSubmission::None(miss) = r.given
            && probe_view(f.view)
        {
            first = first.or(Some((f.view, miss)));
        }
    }
    first
}

/// A dispatch of the program that picks the probes' rays: whether the
/// light of its picture is the spliced tracer's (its rays are picked;
/// [`Light::pick`] opens the picture). Without a structure given this
/// stays false, and the picture is the one without the switch.
pub(crate) fn rays_traced() -> bool {
    let mut l = light();
    let (traced, switch) = l.pick(crate::frame::current());
    let switches = l.switches;
    drop(l);
    said(switch, switches);
    traced
}

/// An ambient pass after the probes' resolve: whether the stand-in steps
/// aside, its picture's light being the spliced tracer's and its spliced
/// dispatches given a structure for every view ([`Light::aside`]).
pub(crate) fn stand_in_aside() -> bool {
    let mut l = light();
    let (aside, switch) = l.aside(crate::frame::current());
    let switches = l.switches;
    drop(l);
    said(switch, switches);
    aside
}

/// The picture a dispatch recorded now belongs to, whether its light is
/// the tracer's, and the closed pictures in a row before it whose light
/// was the tracer's and kept it (diagnostics: `crate::host_rt_light`).
#[cfg(feature = "diagnostics")]
pub(crate) fn picture() -> (u64, bool, u32) {
    let l = light();
    (l.frame_for(crate::frame::current()), l.traced, l.traced_run)
}

/// A dispatch of the program that picks the probes' rays, `left_out` or
/// run (counted for the line).
pub(crate) fn rays_picked(left_out: bool) {
    let n = if left_out { &COUNTS.left_out } else { &COUNTS.picked };
    n.fetch_add(1, Relaxed);
}

/// A dispatch of a spliced program; `budget_view` finds the view of its
/// constant buffer at table dword [`BUDGET_VIEW_DWORD`] (asked only for the
/// line, every 5 s).
pub(crate) fn dispatched(budget_view: impl FnOnce() -> Option<View>) {
    static LAST: Mutex<Option<Instant>> = Mutex::new(None);
    COUNTS.dispatches.fetch_add(1, Relaxed);
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    let now = Instant::now();
    let Some(was) = *last else {
        *last = Some(now);
        return;
    };
    if now.duration_since(was) < REPORT {
        return;
    }
    *last = Some(now);
    let budget = match budget_view() {
        Some(View::Constant(address, size)) if u64::from(size) >= BUDGET_BYTE + 4 => {
            let mut b = [0u8; 4];
            crate::host::read_into((address + BUDGET_BYTE) as *const u8, &mut b).then(|| u32::from_le_bytes(b))
        }
        _ => None,
    };
    let take = |a: &AtomicU64| a.swap(0, Relaxed);
    // Per view: addressed/now/previous/never/unsubmitted/retired/invalid,
    // then of the previous ones those stretched, then none as the previous
    // one's instances are ordered otherwise, then those left to their
    // list's submission.
    let view = |k: usize| {
        let n = COUNTS.binds[k].each_ref().map(take);
        format!("{}/{}/{}/{}/{}/{}/{}/{}/{}/{}", n[0], n[1], n[2], n[3], n[4], n[5], n[6], n[7], n[8], n[9])
    };
    // Per view, of those left to the submission: own/newer/previous/none,
    // then those whose build named there at the record was still not
    // submitted, and those whose address names another build since.
    let at = |k: usize| {
        let n = COUNTS.at_submission[k].each_ref().map(take);
        format!("{}/{}/{}/{}/{}/{}", n[0], n[1], n[2], n[3], n[4], n[5])
    };
    let (traced, stand_in, taken_back, early, early_wrong, doubted, switches, now_traced, held) = {
        let mut guard = light();
        let l = &mut *guard;
        let n = [
            &mut l.traced_frames,
            &mut l.stand_in_frames,
            &mut l.taken_back_frames,
            &mut l.early_frames,
            &mut l.early_wrong_frames,
            &mut l.deferred_doubted,
            &mut l.held_gaps,
            &mut l.held_frames,
        ]
        .map(std::mem::take);
        (n[0], n[1], n[2], n[3], n[4], n[5], l.switches, l.traced, format!("{}/{}/{}", n[6], n[7], l.hold))
    };
    let hits = [0, 1, 2].map(|k| take(&COUNTS.hits[k]));
    let rays = [0, 1].map(|r| [0, 1, 2].map(|k| take(&COUNTS.rays[r][k])));
    let faces = [0, 1].map(|r| [0, 1, 2].map(|k| take(&COUNTS.faces[r][k])));
    tracing::info!(
        dispatches = take(&COUNTS.dispatches),
        near = %view(0),
        field = %view(1),
        far = %view(2),
        near_at_submission = %at(0),
        field_at_submission = %at(1),
        far_at_submission = %at(2),
        rays_picked = take(&COUNTS.picked),
        rays_left_out = take(&COUNTS.left_out),
        traced_frames = traced,
        stand_in_frames = stand_in,
        taken_back,
        aside_early = early,
        aside_early_wrong = early_wrong,
        deferred_doubted = doubted,
        switches,
        traced_now = now_traced,
        held = %held,
        hits = %format!("{}/{}/{}", hits[0], hits[1], hits[2]),
        hit_reads = take(&COUNTS.hit_reads),
        rays_traced = %format!("{}/{}/{}", rays[0][0], rays[0][1], rays[0][2]),
        rays_asked = %format!("{}/{}/{}", rays[1][0], rays[1][1], rays[1][2]),
        rays_met_front = %format!("{}/{}/{}", faces[0][0], faces[0][1], faces[0][2]),
        rays_met_back = %format!("{}/{}/{}", faces[1][0], faces[1][1], faces[1][2]),
        budget = ?budget,
        "host rt probes: spliced tracer dispatches (per view t356 near, t355 field, t357 far: binds \
         addressed/given the host top level named there/given the previous one/never built/not submitted yet/\
         retired/invalid/of the previous ones given older than usual/none as the previous one's instances are \
         ordered otherwise than the title's now/left to their list's submission; and of those left to the \
         submission, given there the host top level named there at the record (its build submitted before the \
         tracer's list)/a newer one named there since, ordered alike or its own frame's build recorded after \
         it/the previous one/none (an empty top level)/\
         with the one named there at the record then still not submitted/with another named there since the \
         record; the ray picker's dispatches run and left out; pictures whose \
         light was the tracer's and the ambient stand-in's, of the tracer's those that kept the stand-in for a \
         view given none in them, those whose stand-in stepped aside before their first spliced dispatch (on \
         the word of the picture before) and of them those then given none for a view or no spliced dispatch, \
         binds left to the submission counted as given none for the light (the view's last one there was), \
         switches so far, the light now; gaps of pictures not given every view through which the tracer's \
         light was held, their pictures, and VICTORY_HOST_RT_HOLD; committed hits per view copied back \
         (diagnostics builds) and the copies read, and per view the rays traced (a walk begun on a top level \
         given) and asked (a query reached) in the same copies, and the rays traced that met a candidate (a triangle \
         not opaque, which the candidate code sees: L1-L3 their non-opaque geometry, L4-L5 every triangle) facing \
         front and facing back; the console's node-visit budget)"
    );
    #[cfg(feature = "diagnostics")]
    if crate::host_rt_light::on() {
        crate::host_rt_light::line();
    }
}

/// A dispatch of the spliced irradiance cache shadow trace: counted, and
/// its line every 5 s (its views as the probes line has the probe
/// tracer's).
pub(crate) fn shadow_dispatched() {
    static LAST: Mutex<Option<Instant>> = Mutex::new(None);
    COUNTS.shadow_dispatches.fetch_add(1, Relaxed);
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    let now = Instant::now();
    let Some(was) = *last else {
        *last = Some(now);
        return;
    };
    if now.duration_since(was) < REPORT {
        return;
    }
    *last = Some(now);
    drop(last);
    let take = |a: &AtomicU64| a.swap(0, Relaxed);
    let view = |k: usize| {
        let n = COUNTS.binds[k].each_ref().map(take);
        format!("{}/{}/{}/{}/{}/{}/{}/{}/{}/{}", n[0], n[1], n[2], n[3], n[4], n[5], n[6], n[7], n[8], n[9])
    };
    let at = |k: usize| {
        let n = COUNTS.at_submission[k].each_ref().map(take);
        format!("{}/{}/{}/{}/{}/{}", n[0], n[1], n[2], n[3], n[4], n[5])
    };
    let [main, field] = SHADOW_VIEWS;
    let per = |a: &[AtomicU64; HITS_VIEWS]| format!("{}/{}", take(&a[main]), take(&a[field]));
    tracing::info!(
        dispatches = take(&COUNTS.shadow_dispatches),
        main = %view(main),
        field = %view(field),
        main_at_submission = %at(main),
        field_at_submission = %at(field),
        hits = %per(&COUNTS.hits),
        rays_traced = %per(&COUNTS.rays[0]),
        rays_asked = %per(&COUNTS.rays[1]),
        rays_met_front = %per(&COUNTS.faces[0]),
        rays_met_back = %per(&COUNTS.faces[1]),
        "host rt ic shadow: spliced irradiance cache shadow trace f607780aa8e502d0 dispatches (VICTORY_HOST_RT_IC=shadow; \
         per view t356 main, t355 near field, as on the probes line: binds addressed/given the host top level named \
         there/given the previous one/never built/not submitted yet/retired/invalid/of the previous ones given older \
         than usual/none as the previous one's instances are ordered otherwise/left to their list's submission; of \
         those left to the submission, given there the one named there at the record/a newer one named there \
         since/the previous one (whatever order the title's newest build gives its instances: only hit or miss is \
         read)/none/with the one named there at the record then still not submitted/with another named there since \
         the record; per view main/field the committed hits (occluded cells, diagnostics builds), the \
         rays traced (a walk begun on a top level given) and asked (a query reached), from the probes line's copies, \
         and those that met a candidate facing front and back (none: every triangle is opaque to it))"
    );
}

/// A dispatch of the spliced irradiance cache gather: counted, and its
/// line every 5 s (its views as the probes line has the probe tracer's).
pub(crate) fn gather_dispatched() {
    static LAST: Mutex<Option<Instant>> = Mutex::new(None);
    COUNTS.gather_dispatches.fetch_add(1, Relaxed);
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    let now = Instant::now();
    let Some(was) = *last else {
        *last = Some(now);
        return;
    };
    if now.duration_since(was) < REPORT {
        return;
    }
    *last = Some(now);
    drop(last);
    let take = |a: &AtomicU64| a.swap(0, Relaxed);
    let view = |k: usize| {
        let n = COUNTS.binds[k].each_ref().map(take);
        format!("{}/{}/{}/{}/{}/{}/{}/{}/{}/{}", n[0], n[1], n[2], n[3], n[4], n[5], n[6], n[7], n[8], n[9])
    };
    let at = |k: usize| {
        let n = COUNTS.at_submission[k].each_ref().map(take);
        format!("{}/{}/{}/{}/{}/{}", n[0], n[1], n[2], n[3], n[4], n[5])
    };
    let [main, field, far] = GATHER_VIEWS;
    let per = |a: &[AtomicU64; HITS_VIEWS]| format!("{}/{}/{}", take(&a[main]), take(&a[field]), take(&a[far]));
    tracing::info!(
        dispatches = take(&COUNTS.gather_dispatches),
        main = %view(main),
        field = %view(field),
        far = %view(far),
        main_at_submission = %at(main),
        field_at_submission = %at(field),
        far_at_submission = %at(far),
        hits = %per(&COUNTS.hits),
        rays_traced = %per(&COUNTS.rays[0]),
        rays_asked = %per(&COUNTS.rays[1]),
        rays_met_front = %per(&COUNTS.faces[0]),
        rays_met_back = %per(&COUNTS.faces[1]),
        "host rt ic gather: spliced irradiance cache gather b58eb3ca6ee46427 dispatches (VICTORY_HOST_RT_IC=gather; \
         per view t356 main (L2, L3, L6, L8), t355 near field (L1, L4, L5), t357 far field (L7), as on the probes line: \
         binds addressed/given the host top level named there/given the previous one/never built/not submitted yet/\
         retired/invalid/of the previous ones given older than usual/none as the previous one's instances are ordered \
         otherwise than the title's now/left to their list's submission; of those left to the submission, given \
         there the one named there at the record/a newer one named there since, ordered alike or its own frame's \
         build recorded after it/the previous one/none/\
         with the one named there at the record then still not submitted/with another named there since the record; \
         per view main/field/far the committed hits (diagnostics builds), the rays traced (a walk begun on a top level \
         given) and asked (a query reached), from the probes line's copies, and those that met a candidate (a \
         triangle not opaque, which the candidate code sees) facing front and back)"
    );
}

/// The primary gather's views (`VICTORY_HOST_RT_GATHERS=primary`,
/// `victory_shader::splice::PRIMARY_GATHER_PROGRAM`): t356 (L2, L3, L6,
/// L8), t355 (L1, L4, L5), t357 (L7), bound as the irradiance cache
/// gather's are, bind at submission included. As that gather it has no say
/// in the light and is not stretched, and its previous top levels are
/// given only while the title orders their instances alike (its hit
/// records name the instance they hit: [`reads_instances`]).
const PRIMARY_GATHER_VIEWS: [usize; 3] = [
    victory_shader::splice::PRIMARY_GATHER_PROGRAM.first_view as usize,
    victory_shader::splice::PRIMARY_GATHER_PROGRAM.first_view as usize + 1,
    victory_shader::splice::PRIMARY_GATHER_PROGRAM.first_view as usize + 2,
];

/// Dispatches of the spliced primary gather since its line before.
static PRIMARY_GATHER_DISPATCHES: AtomicU64 = AtomicU64::new(0);

/// A dispatch of the spliced primary gather: counted, and its line every
/// 5 s (its views as the irradiance cache gather's line has that one's).
pub(crate) fn primary_gather_dispatched() {
    static LAST: Mutex<Option<Instant>> = Mutex::new(None);
    PRIMARY_GATHER_DISPATCHES.fetch_add(1, Relaxed);
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    let now = Instant::now();
    let Some(was) = *last else {
        *last = Some(now);
        return;
    };
    if now.duration_since(was) < REPORT {
        return;
    }
    *last = Some(now);
    drop(last);
    let take = |a: &AtomicU64| a.swap(0, Relaxed);
    let view = |k: usize| {
        let n = COUNTS.binds[k].each_ref().map(take);
        format!("{}/{}/{}/{}/{}/{}/{}/{}/{}/{}", n[0], n[1], n[2], n[3], n[4], n[5], n[6], n[7], n[8], n[9])
    };
    let at = |k: usize| {
        let n = COUNTS.at_submission[k].each_ref().map(take);
        format!("{}/{}/{}/{}/{}/{}", n[0], n[1], n[2], n[3], n[4], n[5])
    };
    let [main, field, far] = PRIMARY_GATHER_VIEWS;
    let per = |a: &[AtomicU64; HITS_VIEWS]| format!("{}/{}/{}", take(&a[main]), take(&a[field]), take(&a[far]));
    tracing::info!(
        dispatches = take(&PRIMARY_GATHER_DISPATCHES),
        main = %view(main),
        field = %view(field),
        far = %view(far),
        main_at_submission = %at(main),
        field_at_submission = %at(field),
        far_at_submission = %at(far),
        hits = %per(&COUNTS.hits),
        rays_traced = %per(&COUNTS.rays[0]),
        rays_asked = %per(&COUNTS.rays[1]),
        rays_met_front = %per(&COUNTS.faces[0]),
        rays_met_back = %per(&COUNTS.faces[1]),
        "host rt primary gather: spliced primary gather 3592426e3e9142d8 dispatches (VICTORY_HOST_RT_GATHERS=primary; \
         per view t356 main (L2, L3, L6, L8), t355 near field (L1, L4, L5), t357 far field (L7), as on the probes line: \
         binds addressed/given the host top level named there/given the previous one/never built/not submitted yet/\
         retired/invalid/of the previous ones given older than usual/none as the previous one's instances are ordered \
         otherwise than the title's now/left to their list's submission; of those left to the submission, given \
         there the one named there at the record/a newer one named there since, ordered alike or its own frame's \
         build recorded after it/the previous one/none/\
         with the one named there at the record then still not submitted/with another named there since the record; \
         per view main/field/far the committed hits (diagnostics builds), the rays traced (a walk begun on a top level \
         given) and asked (a query reached), from the probes line's copies, and those that met a candidate (a \
         triangle not opaque, which the candidate code sees) facing front and back)"
    );
}

/// The alpha gather's views (`VICTORY_HOST_RT_GATHERS=alpha`,
/// `victory_shader::splice::ALPHA_GATHER_PROGRAM`): t356 (A1's L1, A2's
/// L3), t355 (A2's L2, A4's ray up), bound as the irradiance cache
/// gather's are, bind at submission included: no say in the light, not
/// stretched, previous top levels given only while the title orders
/// their instances alike ([`reads_instances`]).
const ALPHA_GATHER_VIEWS: [usize; 2] = [
    victory_shader::splice::ALPHA_GATHER_PROGRAM.first_view as usize,
    victory_shader::splice::ALPHA_GATHER_PROGRAM.first_view as usize + 1,
];

/// Dispatches of the spliced alpha gather since its line before.
static ALPHA_GATHER_DISPATCHES: AtomicU64 = AtomicU64::new(0);

/// A dispatch of the spliced alpha gather: counted, and its line every 5
/// s (its views as the primary gather's line has that one's).
pub(crate) fn alpha_gather_dispatched() {
    static LAST: Mutex<Option<Instant>> = Mutex::new(None);
    ALPHA_GATHER_DISPATCHES.fetch_add(1, Relaxed);
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    let now = Instant::now();
    let Some(was) = *last else {
        *last = Some(now);
        return;
    };
    if now.duration_since(was) < REPORT {
        return;
    }
    *last = Some(now);
    drop(last);
    let take = |a: &AtomicU64| a.swap(0, Relaxed);
    let view = |k: usize| {
        let n = COUNTS.binds[k].each_ref().map(take);
        format!("{}/{}/{}/{}/{}/{}/{}/{}/{}/{}", n[0], n[1], n[2], n[3], n[4], n[5], n[6], n[7], n[8], n[9])
    };
    let at = |k: usize| {
        let n = COUNTS.at_submission[k].each_ref().map(take);
        format!("{}/{}/{}/{}/{}/{}", n[0], n[1], n[2], n[3], n[4], n[5])
    };
    let [main, field] = ALPHA_GATHER_VIEWS;
    let per = |a: &[AtomicU64; HITS_VIEWS]| format!("{}/{}", take(&a[main]), take(&a[field]));
    tracing::info!(
        dispatches = take(&ALPHA_GATHER_DISPATCHES),
        main = %view(main),
        field = %view(field),
        main_at_submission = %at(main),
        field_at_submission = %at(field),
        hits = %per(&COUNTS.hits),
        rays_traced = %per(&COUNTS.rays[0]),
        rays_asked = %per(&COUNTS.rays[1]),
        rays_met_front = %per(&COUNTS.faces[0]),
        rays_met_back = %per(&COUNTS.faces[1]),
        "host rt alpha gather: spliced alpha gather 36f04a4ed0ad1d9b dispatches (VICTORY_HOST_RT_GATHERS=alpha; \
         per view t356 main (A1's L1, A2's L3), t355 near field (A2's L2, A4's ray up), as on the probes line: \
         binds addressed/given the host top level named there/given the previous one/never built/not submitted yet/\
         retired/invalid/of the previous ones given older than usual/none as the previous one's instances are ordered \
         otherwise than the title's now/left to their list's submission; of those left to the submission, given \
         there the one named there at the record/a newer one named there since, ordered alike or its own frame's \
         build recorded after it/the previous one/none/\
         with the one named there at the record then still not submitted/with another named there since the record; \
         per view main/field the committed hits (diagnostics builds), the rays traced (a walk begun on a top level \
         given) and asked (a query reached), from the probes line's copies, and those that met a candidate (a \
         triangle not opaque, which the candidate code sees) facing front and back)"
    );
}

/// A dispatch of the spliced sun shadow trace of the reflections: counted,
/// and its line every 5 s (its views as the probes line has the probe
/// tracer's).
pub(crate) fn reflect_shadow_dispatched() {
    static LAST: Mutex<Option<Instant>> = Mutex::new(None);
    COUNTS.reflect_shadow_dispatches.fetch_add(1, Relaxed);
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    let now = Instant::now();
    let Some(was) = *last else {
        *last = Some(now);
        return;
    };
    if now.duration_since(was) < REPORT {
        return;
    }
    *last = Some(now);
    drop(last);
    let take = |a: &AtomicU64| a.swap(0, Relaxed);
    let view = |k: usize| {
        let n = COUNTS.binds[k].each_ref().map(take);
        format!("{}/{}/{}/{}/{}/{}/{}/{}/{}/{}", n[0], n[1], n[2], n[3], n[4], n[5], n[6], n[7], n[8], n[9])
    };
    let at = |k: usize| {
        let n = COUNTS.at_submission[k].each_ref().map(take);
        format!("{}/{}/{}/{}/{}/{}", n[0], n[1], n[2], n[3], n[4], n[5])
    };
    let [main, field] = REFLECT_SHADOW_VIEWS;
    let per = |a: &[AtomicU64; HITS_VIEWS]| format!("{}/{}", take(&a[main]), take(&a[field]));
    tracing::info!(
        dispatches = take(&COUNTS.reflect_shadow_dispatches),
        main = %view(main),
        field = %view(field),
        main_at_submission = %at(main),
        field_at_submission = %at(field),
        hits = %per(&COUNTS.hits),
        rays_traced = %per(&COUNTS.rays[0]),
        rays_asked = %per(&COUNTS.rays[1]),
        rays_met_front = %per(&COUNTS.faces[0]),
        rays_met_back = %per(&COUNTS.faces[1]),
        "host rt reflect shadows: spliced sun shadow trace of the reflections 0873f80dd84a3c5c dispatches \
         (VICTORY_HOST_RT_REFLECT=shadows; per view t355 main (RS2, RS3), t354 near field (RS1), as on the probes \
         line: binds addressed/given the host top level named there/given the previous one/never built/not submitted \
         yet/retired/invalid/of the previous ones given older than usual/none as the previous one's instances are \
         ordered otherwise/left to their list's submission; of those left to the submission, given there the one \
         named there at the record/a newer one named there since/the previous one (whatever order the title's newest \
         build gives its instances: only hit or miss is read)/none/with the one named there at the record then still \
         not submitted/with another named there since the record; per view main/field the committed hits (reflection \
         rays whose point the sun does not reach, diagnostics builds), the rays traced (a walk begun on a top level \
         given) and asked (a query reached), from the probes line's copies, and those that met a candidate facing \
         front and back (none: every triangle is opaque to it))"
    );
}

/// A dispatch of the spliced reflections' ray tracer (`rays-lane`), the
/// pass it was given (`s13`: the root constants' first dword, which picks
/// its half; `None` where it was not read): counted, and its line every
/// 5 s (its views as the probes line has the probe tracer's).
pub(crate) fn reflect_rays_dispatched(pass: Option<u32>) {
    static LAST: Mutex<Option<Instant>> = Mutex::new(None);
    COUNTS.reflect_ray_dispatches.fetch_add(1, Relaxed);
    let half = match pass {
        Some(victory_shader::splice::reflect::FIRST_HALF) => 0,
        Some(_) => 1,
        None => 2,
    };
    COUNTS.reflect_ray_halves[half].fetch_add(1, Relaxed);
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    let now = Instant::now();
    let Some(was) = *last else {
        *last = Some(now);
        return;
    };
    if now.duration_since(was) < REPORT {
        return;
    }
    *last = Some(now);
    drop(last);
    let take = |a: &AtomicU64| a.swap(0, Relaxed);
    let view = |k: usize| {
        let n = COUNTS.binds[k].each_ref().map(take);
        format!("{}/{}/{}/{}/{}/{}/{}/{}/{}/{}", n[0], n[1], n[2], n[3], n[4], n[5], n[6], n[7], n[8], n[9])
    };
    let at = |k: usize| {
        let n = COUNTS.at_submission[k].each_ref().map(take);
        format!("{}/{}/{}/{}/{}/{}", n[0], n[1], n[2], n[3], n[4], n[5])
    };
    let [main, field, far] = REFLECT_RAY_VIEWS;
    let [main2, field2] = REFLECT_SECOND_VIEWS;
    let per = |a: &[AtomicU64; HITS_VIEWS]| {
        format!("{}/{}/{}/{}/{}", take(&a[main]), take(&a[field]), take(&a[main2]), take(&a[field2]), take(&a[far]))
    };
    let halves = COUNTS.reflect_ray_halves.each_ref().map(take);
    tracing::info!(
        dispatches = take(&COUNTS.reflect_ray_dispatches),
        halves = %format!("{}/{}/{}", halves[0], halves[1], halves[2]),
        main = %view(main),
        field = %view(field),
        far = %view(far),
        main_at_submission = %at(main),
        field_at_submission = %at(field),
        far_at_submission = %at(far),
        hits = %per(&COUNTS.hits),
        rays_traced = %per(&COUNTS.rays[0]),
        rays_asked = %per(&COUNTS.rays[1]),
        rays_met_front = %per(&COUNTS.faces[0]),
        rays_met_back = %per(&COUNTS.faces[1]),
        "host rt reflect rays: spliced reflections' ray tracer 6d7fe7745ab9c6d8 dispatches \
         (VICTORY_HOST_RT_REFLECT=rays-lane; the whole program: loops 1, 2, 5, 3, 4, 6 and the far loop are host ray \
         queries, the alpha test run per candidate, so the reflections' stand-in steps aside in a picture whose \
         dispatches were given every view), of them per half, as their pass picks it (s13, the root constants' \
         first dword: 2 the first half, loops 1, 2 and 5, template A; another the second, loops 3, 4 and 6, \
         template B): first/second/pass not read; per view t355 main (loops 1, 5; 3, 6), t354 near field (loops \
         2; 4), t356 far, as on the probes line: binds addressed/given the host top level named there/given the \
         previous one/never built/not submitted yet/retired/invalid/of the previous ones given older than \
         usual/none as the previous one's instances are ordered otherwise than the title's now/left to their \
         list's submission; of those left to the submission, given there the one named there at the record/a \
         newer one named there since/the previous one/none/with the one named there at the record then still not \
         submitted/with another named there since the record; per half and view, first half main (t355)/first \
         half field (t354)/second half main (t355)/second half field (t354)/far (t356, after either half): the \
         committed hits (diagnostics builds), the rays traced (a walk begun on a top level given) and asked (a \
         query reached), from the probes line's copies, and those that met a candidate (a triangle not opaque, \
         which the title's candidate code and alpha test see) facing front and back)"
    );
}

/// A dispatch of the spliced distant sun shadow trace: counted, and its
/// line every 5 s (its views as the probes line has the probe tracer's).
pub(crate) fn sun_dispatched() {
    static LAST: Mutex<Option<Instant>> = Mutex::new(None);
    COUNTS.sun_dispatches.fetch_add(1, Relaxed);
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    let now = Instant::now();
    let Some(was) = *last else {
        *last = Some(now);
        return;
    };
    if now.duration_since(was) < REPORT {
        return;
    }
    *last = Some(now);
    drop(last);
    let take = |a: &AtomicU64| a.swap(0, Relaxed);
    let view = |k: usize| {
        let n = COUNTS.binds[k].each_ref().map(take);
        format!("{}/{}/{}/{}/{}/{}/{}/{}/{}/{}", n[0], n[1], n[2], n[3], n[4], n[5], n[6], n[7], n[8], n[9])
    };
    let at = |k: usize| {
        let n = COUNTS.at_submission[k].each_ref().map(take);
        format!("{}/{}/{}/{}/{}/{}", n[0], n[1], n[2], n[3], n[4], n[5])
    };
    let [main, field] = SUN_VIEWS;
    let per = |a: &[AtomicU64; HITS_VIEWS]| format!("{}/{}", take(&a[main]), take(&a[field]));
    tracing::info!(
        dispatches = take(&COUNTS.sun_dispatches),
        main = %view(main),
        field = %view(field),
        main_at_submission = %at(main),
        field_at_submission = %at(field),
        hits = %per(&COUNTS.hits),
        rays_traced = %per(&COUNTS.rays[0]),
        rays_asked = %per(&COUNTS.rays[1]),
        rays_met_front = %per(&COUNTS.faces[0]),
        rays_met_back = %per(&COUNTS.faces[1]),
        "host rt sun: spliced distant sun shadow trace a1b20bc47e3c9597 dispatches (VICTORY_HOST_RT_SUN=trace; \
         per view t356 main (walks B, D), t355 near field (walks A, C), as on the probes line: binds addressed/given \
         the host top level named there/given the previous one/never built/not submitted yet/retired/invalid/of the \
         previous ones given older than usual/none as the previous one's instances are ordered otherwise/left to \
         their list's submission; of those left to the submission, given there the one named there at the record/a \
         newer one named there since/the previous one (whatever order the title's newest build gives its \
         instances)/none/with the one named there at the record then still not submitted/with another named there \
         since the record; per view main/field the committed hits (rays toward the sun that met an occluder, \
         diagnostics builds), the rays traced (a walk begun on a top level given) and asked (a query reached), from \
         the probes line's copies, and those that met a candidate (a triangle not opaque, which the title's \
         candidate code and alpha test see) facing front and back)"
    );
}

/// Frames between copies of the committed hits back ([`hits`]).
pub(crate) const HITS_FRAMES: u64 = 16;

/// The committed hits and rays of the spliced program (diagnostics builds
/// of the translator, `victory_shader::splice::hits_on`): the device
/// buffer it adds to (`u<SLOT_HITS>`, `HITS_DWORDS` dwords, 32 per count
/// and view) and a
/// read-back buffer of [`hits::SLOTS`] copies of it. Every
/// [`HITS_FRAMES`] frames the first tracing dispatch recorded on a list
/// that has not bound the buffer yet copies it back there, before it binds
/// it (the buffer in the common state at the start of a list: the copy
/// promotes it to a copy source, a barrier then makes it a UAV again); the
/// copy made two copies before is read then, and what it adds to the
/// sums read before is counted for the line. shortcut: a copy of a list
/// that was never submitted leaves its slot as it was (read as no hits).
pub(crate) mod hits {
    use super::COUNTS;
    use crate::host::HostList;
    use std::collections::HashSet;
    use std::sync::Mutex;
    use std::sync::atomic::Ordering::Relaxed;
    use victory_shader::emit::{HITS_COUNTS, HITS_DWORDS, HITS_VIEWS};
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;

    /// Copies the read-back buffer holds.
    pub(crate) const SLOTS: u64 = 4;
    const BYTES: u64 = HITS_DWORDS as u64 * 4;
    const VIEWS: usize = HITS_VIEWS as usize;
    const COUNTED: usize = HITS_COUNTS as usize;

    struct Hits {
        buffer: ID3D12Resource,
        back: ID3D12Resource,
        data: *const u32,
        gpu: u64,
        /// Recordings that bound the buffer (the buffer is a UAV in them
        /// from then on).
        bound: HashSet<u64>,
        /// The frame of the next copy, copies made, and the sums read.
        next: u64,
        copies: u64,
        sums: [[u64; VIEWS]; COUNTED],
    }

    // SAFETY: the mapping is of a buffer the struct owns; used under the
    // mutex.
    unsafe impl Send for Hits {}

    static HITS: Mutex<Option<Option<Hits>>> = Mutex::new(None);

    fn make() -> Option<Hits> {
        let host = crate::host::host()?;
        let buffer = host.uav_buffer(BYTES)?;
        crate::host::name(&buffer, || "host rt probes: committed hits".into());
        let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: BYTES * SLOTS,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut back: Option<ID3D12Resource> = None;
        let mut data = std::ptr::null_mut();
        // SAFETY: plain creation and mapping of a read-back buffer.
        let made = unsafe {
            host.device
                .CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COPY_DEST, None, &mut back)
                .and_then(|()| {
                    let b = back.as_ref().ok_or_else(windows::core::Error::empty)?;
                    b.Map(0, None, Some(&mut data))
                })
        };
        if let Err(e) = made {
            tracing::warn!(error = %e, "host rt probes: no read-back buffer for the committed hits");
            return None;
        }
        // SAFETY: a fresh mapping of SLOTS copies; committed resources start
        // zeroed, and so does this.
        unsafe { std::ptr::write_bytes(data.cast::<u8>(), 0, (BYTES * SLOTS) as usize) };
        // SAFETY: a live buffer.
        let gpu = unsafe { buffer.GetGPUVirtualAddress() };
        tracing::info!("host rt probes: the spliced tracer counts its committed hits (diagnostics)");
        Some(Hits {
            buffer,
            back: back?,
            data: data.cast(),
            gpu,
            bound: HashSet::new(),
            next: 0,
            copies: 0,
            sums: [[0; VIEWS]; COUNTED],
        })
    }

    /// Per count and view, the sum of its dwords in `slot` of the
    /// read-back buffer.
    fn sums(data: *const u32, slot: u64) -> [[u64; VIEWS]; COUNTED] {
        let mut out = [[0u64; VIEWS]; COUNTED];
        for (c, counts) in out.iter_mut().enumerate() {
            for (k, sum) in counts.iter_mut().enumerate() {
                for lane in 0..32 {
                    let i = slot as usize * HITS_DWORDS as usize + (c * VIEWS + k) * 32 + lane;
                    // SAFETY: inside the mapping; the GPU may be writing a
                    // slot copied lately, never this one (two copies back).
                    *sum += u64::from(unsafe { data.add(i).read_volatile() });
                }
            }
        }
        out
    }

    /// What each view's sums add to `was` (sums that went down: a slot of a
    /// copy that never ran, read as no hits).
    pub(crate) fn added(was: &mut [u64; VIEWS], now: [u64; VIEWS]) -> [u64; VIEWS] {
        let mut out = [0; VIEWS];
        for k in 0..VIEWS {
            if now[k] >= was[k] {
                out[k] = now[k] - was[k];
                was[k] = now[k];
            }
        }
        out
    }

    /// The GPU address of the buffer for a spliced dispatch recorded now on
    /// `list`, after its copy back when one is due (see [`super::hits`]);
    /// `None` without a buffer.
    pub(crate) fn gpu(list: &HostList) -> Option<u64> {
        let mut guard = HITS.lock().unwrap_or_else(|e| e.into_inner());
        let h = guard.get_or_insert_with(make).as_mut()?;
        let recording = list.recording();
        if h.bound.len() >= 1 << 12 {
            h.bound.clear();
        }
        let first = h.bound.insert(recording);
        let frame = crate::frame::current();
        if first && frame >= h.next {
            h.next = frame + super::HITS_FRAMES;
            if h.copies >= 2 {
                let now = sums(h.data, (h.copies - 2) % SLOTS);
                let counters = [&COUNTS.hits, &COUNTS.rays[0], &COUNTS.rays[1], &COUNTS.faces[0], &COUNTS.faces[1]];
                for ((was, now), counter) in h.sums.iter_mut().zip(now).zip(counters) {
                    for (n, a) in counter.iter().zip(added(was, now)) {
                        n.fetch_add(a, Relaxed);
                    }
                }
                COUNTS.hit_reads.fetch_add(1, Relaxed);
            }
            let slot = h.copies % SLOTS;
            h.copies += 1;
            let to_uav = crate::host::transition(
                &h.buffer,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            );
            // SAFETY: an open list; both buffers live for the process. The
            // buffer is in the common state at the start of a list
            // (buffers decay to it), so the copy promotes it.
            unsafe {
                list.list.CopyBufferRegion(&h.back, slot * BYTES, &h.buffer, 0, BYTES);
                list.list.ResourceBarrier(&[to_uav]);
            }
        }
        Some(h.gpu)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn view(at: u64) -> View {
        let mut d = [0u32; 10];
        d[1] = RTAS_DIMENSION;
        d[4] = at as u32;
        d[5] = (at >> 32) as u32;
        View::Shader(0, Some(d))
    }

    /// The light tally's bind kinds: a stretched previous one counts as the
    /// previous one, a newer build named since as "since", a bind left to
    /// the submission is counted there only.
    #[cfg(feature = "diagnostics")]
    #[test]
    fn binds_map_to_the_light_tallys_kinds() {
        use crate::host_rt_light::Bound;
        assert_eq!(bound_at_record(Taken::Now), Some(Bound::AtRecord));
        assert_eq!(bound_at_record(Taken::Previous), Some(Bound::Previous));
        assert_eq!(bound_at_record(Taken::Stretched), Some(Bound::Previous));
        assert_eq!(bound_at_record(Taken::Deferred(64)), None);
        assert_eq!(bound_at_submission(AtSubmission::Own), Bound::AtRecord);
        assert_eq!(bound_at_submission(AtSubmission::Newer), Bound::Since);
        assert_eq!(bound_at_submission(AtSubmission::Previous), Bound::Previous);
        assert_eq!(bound_at_submission(AtSubmission::Stretched), Bound::Previous);
        assert_eq!(bound_at_submission(AtSubmission::None(Miss::Retired)), Bound::None);
    }

    /// An acceleration structure view names its location; a lookup's miss
    /// binds nothing (the dword is 0); no address in the view: not asked.
    #[test]
    fn a_structure_view_names_its_location_and_a_miss_binds_none() {
        let v = view(0x8_1234_5600);
        assert_eq!(title_tlas(&v), Some(0x8_1234_5600));
        assert_eq!(bind_in(1 << 40, 0, Some(&v), |_, _| Err(Miss::NeverBuilt)), None);
        assert_eq!(bind_in(1 << 40, 0, None, |_, _| unreachable!()), None);
        assert_eq!(title_tlas(&view(0)), None);
        assert_eq!(bind_in(1 << 40, 0, Some(&view(0)), |_, _| unreachable!()), None);
    }

    /// A view is looked up once: a structure gone after the first answer
    /// (another thread's eviction) cannot make the dword and the root SRV
    /// disagree, as both come from that answer; each answer is counted
    /// for its view, the previous top level apart (and of it, one given
    /// older than usual), and one left to the submission, by why when there
    /// is none.
    #[test]
    fn a_view_is_looked_up_once_and_counted() {
        let v = view(0x4000);
        let mut asked = Vec::new();
        let mut answers = [Ok((0x9_0000u64, Taken::Now)), Err(Miss::Invalid)].into_iter();
        let before = COUNTS.binds[2].each_ref().map(|a| a.load(Relaxed));
        let host = bind_in(1 << 41, 2, Some(&v), |title, _| {
            asked.push(title);
            answers.next().unwrap()
        });
        assert_eq!(host, Some(0x9_0000));
        assert_eq!(asked, [0x4000]);
        assert_eq!(bind_in(1 << 41, 2, Some(&v), |_, _| Ok((0xa_0000, Taken::Previous))), Some(0xa_0000));
        assert_eq!(bind_in(1 << 41, 2, Some(&v), |_, _| Ok((0xb_0000, Taken::Stretched))), Some(0xb_0000));
        // Left to the list's submission: bound to the stand-in, apart.
        assert_eq!(bind_in(1 << 41, 2, Some(&v), |_, _| Ok((0xc_0000, Taken::Deferred(1 << 16)))), Some(0xc_0000));
        for miss in [Miss::NeverBuilt, Miss::NotSubmitted, Miss::Retired, Miss::Invalid, Miss::NotSubmitted, Miss::Shifted] {
            assert_eq!(bind_in(1 << 41, 2, Some(&v), |_, _| Err(miss)), None);
        }
        let after = COUNTS.binds[2].each_ref().map(|a| a.load(Relaxed));
        let moved: Vec<u64> = after.iter().zip(before).map(|(a, b)| a - b).collect();
        // (other tests count on views 0 and 1 only)
        assert_eq!(moved, [10, 1, 2, 1, 2, 1, 1, 1, 1, 1]);
    }

    /// A spliced dispatch recorded at tick `tick`, every view given one.
    fn whole(l: &mut Light, tick: u64) {
        for k in 0..3 {
            l.note(tick, k, None);
        }
    }

    /// One picture: the picker's dispatch, the tracer's views, the
    /// ambient pass; the picker's light and the pass's.
    fn picture(l: &mut Light, tick: u64, misses: [Option<Miss>; 3]) -> (bool, bool) {
        let traced = l.pick(tick).0;
        for (k, m) in misses.into_iter().enumerate() {
            l.note(tick, k, m);
        }
        (traced, l.aside(tick).0)
    }

    const WHOLE: [Option<Miss>; 3] = [None; 3];
    const SHORT: [Option<Miss>; 3] = [None, Some(Miss::Invalid), None];
    const OFF: (bool, bool) = (false, false);
    const ON: (bool, bool) = (true, true);
    const TAKEN_BACK: (bool, bool) = (true, false);

    /// The light is decided once per picture, at the picker's dispatch
    /// that opens it, from the pictures before, with hysteresis: the
    /// stand-in until SETTLE_FRAMES in a row gave every view a top level
    /// (and SPAN_FRAMES pictures since the switch out), then the tracer's;
    /// a picture of it with a view given none keeps the stand-in itself
    /// (taken back) and ends the tracer's light, and so do LEAVE_FRAMES
    /// pictures in a row with no spliced dispatch. Short pictures between
    /// whole ones keep the stand-in: the light never alternates picture by
    /// picture uncounted. Each switch is counted.
    #[test]
    fn the_light_follows_what_the_tracer_gets_picture_by_picture() {
        let mut l = Light::default();
        // Nothing ever given: the stand-in, every picture.
        for tick in 1..30 {
            assert_eq!(picture(&mut l, tick, [Some(Miss::NotSubmitted), None, None]), OFF);
        }
        assert_eq!(l.switches, 0);
        // Given whole from 30: the tracer's from 30 + SETTLE_FRAMES.
        let enter = 30 + u64::from(SETTLE_FRAMES);
        for tick in 30..enter {
            assert_eq!(picture(&mut l, tick, WHOLE), OFF, "picture {tick}");
        }
        assert_eq!(picture(&mut l, enter, WHOLE), ON);
        assert_eq!(l.switches, 1);
        // One picture short: taken back, and the stand-in's from the next.
        assert_eq!(picture(&mut l, enter + 1, SHORT), TAKEN_BACK);
        assert_eq!(l.taken_back_frames, 1);
        let leave = enter + 2;
        let (traced, switch) = l.pick(leave);
        assert!(!traced);
        assert_eq!(switch, Some(Switch { frame: leave, traced: false, missed: Some((1, Miss::Invalid)) }));
        assert_eq!(l.switches, 2);
        whole(&mut l, leave);
        assert!(!l.aside(leave).0);
        // Whole again at once: SETTLE_FRAMES in a row are not enough before
        // SPAN_FRAMES pictures since the switch out.
        let back = leave + u64::from(SPAN_FRAMES);
        for tick in leave + 1..back {
            assert_eq!(picture(&mut l, tick, WHOLE), OFF, "picture {tick}");
        }
        assert_eq!(picture(&mut l, back, WHOLE), ON);
        assert_eq!(l.switches, 3);
        // hp2's diner: short pictures between whole ones. One is taken
        // back, then the stand-in holds; nothing alternates.
        let mut tick = back + 1;
        assert_eq!(picture(&mut l, tick, SHORT), TAKEN_BACK);
        tick += 1;
        for i in 0..4 * SPAN_FRAMES {
            let given = if i % 2 == 0 { WHOLE } else { SHORT };
            assert_eq!(picture(&mut l, tick, given), OFF, "picture {tick}");
            tick += 1;
        }
        assert_eq!((l.switches, l.taken_back_frames), (4, 2));
        // Whole again: the tracer's after SETTLE_FRAMES.
        for _ in 0..SETTLE_FRAMES {
            assert_eq!(picture(&mut l, tick, WHOLE), OFF, "picture {tick}");
            tick += 1;
        }
        assert_eq!(picture(&mut l, tick, WHOLE), ON);
        tick += 1;
        // Pictures with no spliced dispatch: their passes step aside on the
        // word of the picture before (counted wrong at their close), and
        // after LEAVE_FRAMES of them in a row the stand-in is back.
        for _ in 0..LEAVE_FRAMES {
            assert!(l.pick(tick).0);
            assert!(l.aside(tick).0);
            tick += 1;
        }
        assert_eq!(l.pick(tick).1.map(|s| (s.traced, s.missed)), Some((false, None)));
        assert_eq!(l.switches, 6);
        assert_eq!((l.early_frames, l.early_wrong_frames), (u64::from(LEAVE_FRAMES), u64::from(LEAVE_FRAMES)));
        assert_eq!(l.traced_frames + l.stand_in_frames, tick - 1);
    }

    /// A bind left to its list's submission counted as given when it is
    /// recorded ([`Light::deferred`]); given none at the submission, the
    /// picture being counted then is not whole: a traced light goes back to the stand-in from
    /// the next picture (with that bind's view and why), and the pictures
    /// to settle start again.
    #[test]
    fn a_bind_given_none_at_its_submission_ends_the_traced_light() {
        let mut l = Light::default();
        let mut tick = 1;
        while !l.pick(tick).0 {
            whole(&mut l, tick);
            assert!(!l.aside(tick).0);
            tick += 1;
        }
        // Traced; its list submitted later, one view given none there.
        whole(&mut l, tick);
        assert!(l.aside(tick).0);
        l.late(2, Miss::Shifted);
        let (traced, switch) = l.pick(tick + 1);
        assert!(!traced);
        assert_eq!(switch, Some(Switch { frame: tick + 1, traced: false, missed: Some((2, Miss::Shifted)) }));
        assert_eq!(l.late, None);
        // Counted once: the next picture is whole again.
        whole(&mut l, tick + 1);
        l.pick(tick + 2);
        assert_eq!(l.streak, 1);
    }

    /// `VICTORY_HOST_RT_HOLD=<n>`: a settled traced light stays the
    /// tracer's through at most `n` pictures in a row with a view given
    /// none (each keeps the stand-in itself, taken back); a longer gap, a
    /// gap before [`SETTLE_FRAMES`] whole pictures, and a gap with no
    /// spliced dispatch for [`LEAVE_FRAMES`] go back as before. Without
    /// the switch, as before.
    #[test]
    fn a_short_gap_is_held_once_settled() {
        assert_eq!(
            [None, Some(""), Some("0"), Some("off"), Some("2"), Some(" 1 "), Some("9"), Some("two")].map(hold_from),
            [0, 0, 0, 0, 2, 1, LEAVE_FRAMES - 1, 0]
        );
        let miss = [Some(Miss::Shifted), None, None];
        // Traced from the first picture the rule allows.
        let settle = |l: &mut Light, tick: &mut u64| {
            while !picture(l, *tick, [None; 3]).0 {
                *tick += 1;
            }
            *tick += 1;
        };
        for hold in [0, 1, 2] {
            let mut l = Light { hold, ..Light::default() };
            let mut tick = 1;
            settle(&mut l, &mut tick);
            for _ in 0..SETTLE_FRAMES {
                assert_eq!(picture(&mut l, tick, [None; 3]), (true, true));
                tick += 1;
            }
            let switches = l.switches;
            // A gap of `hold` pictures: each keeps the stand-in itself.
            for _ in 0..hold.max(1) {
                assert_eq!(picture(&mut l, tick, miss), (true, false));
                tick += 1;
            }
            let held = picture(&mut l, tick, [None; 3]);
            tick += 1;
            if hold == 0 {
                assert_eq!((held, l.switches, l.held_gaps), ((false, false), switches + 1, 0));
                continue;
            }
            assert_eq!((held, l.switches), ((true, true), switches), "hold {hold}");
            assert_eq!((l.held_gaps, l.held_frames, l.taken_back_frames), (1, u64::from(hold), u64::from(hold)));
            // A second gap right after: not settled again, back to the
            // stand-in as before.
            assert_eq!(picture(&mut l, tick, miss), (true, false));
            tick += 1;
            assert_eq!(picture(&mut l, tick, [None; 3]), (false, false));
            assert_eq!((l.switches, l.held_gaps), (switches + 1, 1));
            // Settled again, a gap one picture longer than held: back.
            settle(&mut l, &mut tick);
            for _ in 0..SETTLE_FRAMES {
                picture(&mut l, tick, [None; 3]);
                tick += 1;
            }
            let switches = l.switches;
            for _ in 0..=hold {
                assert!(picture(&mut l, tick, miss).0);
                tick += 1;
            }
            assert_eq!(picture(&mut l, tick, [None; 3]), (false, false));
            assert_eq!((l.switches, l.held_gaps), (switches + 1, 2));
        }
        // A bind given none at its submission: the light held, but the
        // pictures after keep the stand-in while the view's last word is
        // none, and a gap longer than held goes back.
        let mut l = Light { hold: 2, ..Light::default() };
        let mut tick = 1;
        for k in 0..3 {
            l.resolved(k, true);
        }
        let deferred = |l: &mut Light, tick: u64| {
            let traced = l.pick(tick).0;
            for k in 0..3 {
                l.deferred(tick, k);
            }
            (traced, l.aside(tick).0)
        };
        while !deferred(&mut l, tick).0 {
            tick += 1;
        }
        tick += 1;
        for _ in 0..SETTLE_FRAMES {
            assert_eq!(deferred(&mut l, tick), (true, true));
            tick += 1;
        }
        l.resolved(0, false);
        l.late(0, Miss::Invalid);
        let switches = l.switches;
        // The late none's picture closes not whole; the next ones doubt
        // view 0 and keep the stand-in themselves.
        assert_eq!(deferred(&mut l, tick), (true, false));
        assert_eq!(deferred(&mut l, tick + 1), (true, false));
        assert_eq!(deferred(&mut l, tick + 2), (false, false));
        assert_eq!((l.switches, l.held_gaps, l.held_frames), (switches + 1, 1, 2));
    }

    /// A bind left to its list's submission counts as given for the light
    /// at the record only once the view's last such bind was given a top
    /// level at its submission: before any word, and after a none, its
    /// picture keeps the stand-in (the cell with every previous top level
    /// refused stays lit as hp4's was, not dark picture after picture).
    #[test]
    fn a_bind_left_to_the_submission_waits_for_its_views_last_word() {
        let mut l = Light::default();
        let mut tick = 1;
        let settle = u64::from(SETTLE_FRAMES.max(SPAN_FRAMES)) + 2;
        for _ in 0..settle {
            assert!(!l.pick(tick).0);
            for k in 0..3 {
                l.deferred(tick, k);
            }
            assert!(!l.aside(tick).0);
            tick += 1;
        }
        assert_eq!(l.deferred_doubted, 3 * settle);
        // Every view given one at its submission: as given from then on.
        for k in 0..3 {
            l.resolved(k, true);
        }
        let mut traced = false;
        for _ in 0..settle {
            traced = l.pick(tick).0;
            for k in 0..3 {
                l.deferred(tick, k);
            }
            if traced {
                break;
            }
            tick += 1;
        }
        assert!(traced && l.aside(tick).0);
        assert_eq!(l.deferred_doubted, 3 * settle);
        // One view given none at its submission: the traced light ends
        // from the next picture, and that view's next bind left to the
        // submission keeps the stand-in.
        l.resolved(1, false);
        l.late(1, Miss::Shifted);
        tick += 1;
        assert!(!l.pick(tick).0);
        l.deferred(tick, 0);
        l.deferred(tick, 1);
        assert_eq!(l.short, Some((1, Miss::NotSubmitted)));
        assert_eq!(l.deferred_doubted, 3 * settle + 1);
        // Out of range: as not given.
        l.resolved(VIEWS, true);
        l.deferred(tick, VIEWS);
        assert_eq!(l.deferred_doubted, 3 * settle + 2);
    }

    /// Of the binds a list's prelude resolved: counted per view (a view
    /// out of range is not), and the first given none is what tells the
    /// light.
    #[test]
    fn binds_resolved_at_submission_are_counted_per_view() {
        let fill = |view| Fill {
            address: 0x7000_0000,
            gpu: 0x9000_0000,
            len: 1 << 16,
            stretch: false,
            ordered: true,
            view,
            pending: None,
            frame: 0,
        };
        let own = Resolved { given: AtSubmission::Own, source: Some(1), later: false, replaced: false };
        let newer = Resolved { given: AtSubmission::Newer, source: Some(2), later: false, replaced: true };
        let none =
            Resolved { given: AtSubmission::None(Miss::NotSubmitted), source: None, later: true, replaced: false };
        let before = COUNTS.at_submission[1].each_ref().map(|a| a.load(Relaxed));
        let resolved = [(fill(1), own), (fill(1), none), (fill(1), newer), (fill(7), own)];
        assert_eq!(tally(&resolved), Some((1, Miss::NotSubmitted)));
        let after = COUNTS.at_submission[1].each_ref().map(|a| a.load(Relaxed));
        let added: Vec<u64> = after.iter().zip(before).map(|(a, b)| a - b).collect();
        assert_eq!(added, [1, 1, 0, 1, 1, 1]);
    }

    /// The title records the passes after the tracer on other lists, and
    /// one may be recorded before the picture's first spliced dispatch
    /// (hp2: 17 traced pictures taken back in windows where every view of
    /// every bind was given). Such a pass steps aside on the word of the
    /// last picture with a spliced dispatch (counted); a pass after a view
    /// given none keeps the stand-in (taken back), and that early step
    /// counts as wrong.
    #[test]
    fn a_pass_before_the_tracer_reads_the_picture_before() {
        let mut l = Light::default();
        let mut tick = 1;
        while !l.pick(tick).0 {
            // Before the tracer in the stand-in's pictures: nothing early.
            assert!(!l.aside(tick).0);
            whole(&mut l, tick);
            tick += 1;
        }
        assert!(l.aside(tick).0);
        whole(&mut l, tick);
        assert!(l.aside(tick).0);
        assert_eq!((l.early_frames, l.taken_back_frames), (1, 0));
        tick += 1;
        assert!(l.pick(tick).0);
        assert!(l.aside(tick).0);
        l.note(tick, 0, Some(Miss::NotSubmitted));
        assert!(!l.aside(tick).0);
        tick += 1;
        assert!(!l.pick(tick).0);
        assert_eq!((l.early_frames, l.early_wrong_frames, l.taken_back_frames, l.switches), (2, 1, 1, 2));
        assert!(!l.aside(tick).0);
        assert_eq!(l.early_frames, 2);
    }

    /// hp1's diner runs at about 8 pictures a second, one picker's
    /// dispatch and one spliced dispatch each, while the game thread's
    /// frame tick moves on its own. A tick that moves between a picture's
    /// picker and its tracer or ambient pass leaves them in the picker's
    /// picture: the three read one decision. Ticks skipped between pictures
    /// opened by the picker break no streak; with no picker's dispatch for
    /// more than LAG_FRAMES ticks, binds open frames by the tick again.
    #[test]
    fn a_picture_keeps_its_light_while_the_tick_moves() {
        let mut l = Light::default();
        let first = u64::from(SPAN_FRAMES.max(SETTLE_FRAMES)) + 1;
        for tick in 1..first {
            assert!(!l.pick(tick * 2).0);
            whole(&mut l, tick * 2);
        }
        // The first traced picture, opened at tick 2 * first: its tracer
        // and its ambient pass recorded at the next two ticks are its own.
        let at = first * 2;
        assert!(l.pick(at).0);
        for k in 0..3 {
            l.note(at + 1, k, None);
        }
        assert!(l.aside(at + 2).0);
        assert_eq!((l.switches, l.frame, l.traced_run), (1, at, 0));
        // The next picture's picker opens it at tick at + 2, and a miss
        // there takes that picture back, not the one before.
        assert!(l.pick(at + 2).0);
        assert_eq!(l.traced_run, 1);
        l.note(at + 3, 0, Some(Miss::NotSubmitted));
        assert!(!l.aside(at + 3).0);
        assert_eq!(l.taken_back_frames, 1);
        // That short picture ends the tracer's light.
        let (traced, switch) = l.pick(at + 3);
        assert!(!traced);
        assert_eq!(switch.map(|s| s.missed), Some(Some((0, Miss::NotSubmitted))));
        assert_eq!(l.traced_run, 0);
        // No picker's dispatch for long: a bind past the lag opens a frame
        // by its tick.
        l.note(at + 3 + LAG_FRAMES + 1, 0, None);
        assert_eq!(l.frame, at + 3 + LAG_FRAMES + 1);
    }

    /// The shadow trace's views (3, 4) are counted on their own, asked
    /// without stretching, and a bind of theirs given none at the
    /// submission is not the light's word; the probe tracer's views are
    /// views 0-2.
    #[test]
    fn the_shadow_traces_binds_are_counted_apart() {
        assert_eq!(SHADOW_VIEWS, [3, 4]);
        assert!((0..3).all(probe_view) && !probe_view(3) && !probe_view(4) && !probe_view(VIEWS));
        let v = view(0x5000);
        let k = SHADOW_VIEWS[1];
        let before = COUNTS.binds[k].each_ref().map(|a| a.load(Relaxed));
        let mut asked = None;
        let host = bind_in(1 << 42, k, Some(&v), |title, stretch| {
            asked = Some((title, stretch));
            Err(Miss::NotSubmitted)
        });
        assert_eq!((host, asked), (None, Some((0x5000, false))));
        assert_eq!(bind_in(1 << 42, k, Some(&v), |_, _| Ok((0x6_0000, Taken::Deferred(1 << 16)))), Some(0x6_0000));
        let after = COUNTS.binds[k].each_ref().map(|a| a.load(Relaxed));
        let added: Vec<u64> = after.iter().zip(before).map(|(a, b)| a - b).collect();
        assert_eq!(added, [2, 0, 0, 0, 1, 0, 0, 0, 0, 1]);
        let fill = Fill {
            address: 0x7000_0000,
            gpu: 0x9000_0000,
            len: 1 << 16,
            stretch: false,
            ordered: false,
            view: k,
            pending: None,
            frame: 0,
        };
        let none =
            Resolved { given: AtSubmission::None(Miss::NotSubmitted), source: None, later: false, replaced: false };
        let at_before = COUNTS.at_submission[k][AT_NONE].load(Relaxed);
        assert_eq!(tally(&[(fill, none)]), None);
        assert_eq!(COUNTS.at_submission[k][AT_NONE].load(Relaxed), at_before + 1);
    }

    /// The gather's views (5-7) are counted on their own like the shadow
    /// trace's, asked without stretching, with the instance order kept
    /// (its records name the instance hit), and have no say in the light.
    #[test]
    fn the_gathers_binds_are_counted_apart() {
        assert_eq!(GATHER_VIEWS, [5, 6, 7]);
        assert!(GATHER_VIEWS.iter().all(|&k| !probe_view(k) && reads_instances(k)));
        assert!(SHADOW_VIEWS.iter().all(|&k| !reads_instances(k)));
        assert!((0..3).all(reads_instances));
        let v = view(0x5100);
        let k = GATHER_VIEWS[2];
        let before = COUNTS.binds[k].each_ref().map(|a| a.load(Relaxed));
        let mut asked = None;
        let host = bind_in(1 << 43, k, Some(&v), |title, stretch| {
            asked = Some((title, stretch));
            Ok((0x7_0000, Taken::Now))
        });
        assert_eq!((host, asked), (Some(0x7_0000), Some((0x5100, false))));
        let after = COUNTS.binds[k].each_ref().map(|a| a.load(Relaxed));
        let added: Vec<u64> = after.iter().zip(before).map(|(a, b)| a - b).collect();
        assert_eq!(added, [1, 1, 0, 0, 0, 0, 0, 0, 0, 0]);
    }

    /// The primary gather's views are its own, after the irradiance cache
    /// gather's; their binds are counted apart, have no say in the light,
    /// and name the instance they hit.
    #[test]
    fn the_primary_gathers_binds_are_counted_apart() {
        assert_eq!(PRIMARY_GATHER_VIEWS, [8, 9, 10]);
        assert!(PRIMARY_GATHER_VIEWS.iter().all(|&k| k < VIEWS && !probe_view(k) && reads_instances(k)));
        assert!(PRIMARY_GATHER_VIEWS.iter().all(|k| !GATHER_VIEWS.contains(k) && !SHADOW_VIEWS.contains(k)));
        let take = |k: usize, what: usize| COUNTS.binds[k][what].swap(0, Relaxed);
        let k = PRIMARY_GATHER_VIEWS[1];
        // (from 0)
        let _ = (take(k, ADDRESSED), take(k, GIVEN_NOW), take(k, NEVER_BUILT));
        let was = light().traced;
        assert_eq!(bind_in(7, k, Some(&view(0x4000)), |_, stretch| {
            assert!(!stretch, "the primary gather's bind is not stretched");
            Ok((0x9000, Taken::Now))
        }), Some(0x9000));
        assert_eq!(bind_in(7, k, Some(&view(0x4000)), |_, _| Err(Miss::NeverBuilt)), None);
        assert_eq!((take(k, ADDRESSED), take(k, GIVEN_NOW), take(k, NEVER_BUILT)), (2, 1, 1));
        assert_eq!(light().traced, was, "the primary gather's bind had a say in the light");
    }

    /// The alpha gather's views are its own, after the primary gather's:
    /// counted apart, no say in the light, and they name the instance they
    /// hit (A1's and A2's hit records; A4 the room id of the instance).
    #[test]
    fn the_alpha_gathers_binds_are_counted_apart() {
        assert_eq!(ALPHA_GATHER_VIEWS, [11, 12]);
        assert!(ALPHA_GATHER_VIEWS.iter().all(|&k| k < VIEWS && !probe_view(k) && reads_instances(k)));
        assert!(ALPHA_GATHER_VIEWS.iter().all(|k| {
            !GATHER_VIEWS.contains(k) && !SHADOW_VIEWS.contains(k) && !PRIMARY_GATHER_VIEWS.contains(k)
        }));
        let take = |k: usize, what: usize| COUNTS.binds[k][what].swap(0, Relaxed);
        let k = ALPHA_GATHER_VIEWS[1];
        // (from 0)
        let _ = (take(k, ADDRESSED), take(k, GIVEN_NOW), take(k, NEVER_BUILT));
        let was = light().traced;
        assert_eq!(bind_in(7, k, Some(&view(0x4000)), |_, stretch| {
            assert!(!stretch, "the alpha gather's bind is not stretched");
            Ok((0x9000, Taken::Now))
        }), Some(0x9000));
        assert_eq!(bind_in(7, k, Some(&view(0x4000)), |_, _| Err(Miss::NeverBuilt)), None);
        assert_eq!((take(k, ADDRESSED), take(k, GIVEN_NOW), take(k, NEVER_BUILT)), (2, 1, 1));
        assert_eq!(light().traced, was, "the alpha gather's bind had a say in the light");
    }

    /// The committed hits read back: what the sums add since the last
    /// read, nothing for a sum that went down (a copy that never ran).
    #[test]
    fn hits_count_what_the_sums_add() {
        // (the first eight views' sums; the views after them read 0)
        fn wide(first: [u64; 8]) -> [u64; HITS_VIEWS] {
            let mut all = [0u64; HITS_VIEWS];
            all[..8].copy_from_slice(&first);
            all
        }
        let mut was = [0u64; HITS_VIEWS];
        assert_eq!(hits::added(&mut was, wide([5, 0, 7, 0, 2, 0, 0, 4])), wide([5, 0, 7, 0, 2, 0, 0, 4]));
        assert_eq!(hits::added(&mut was, wide([9, 0, 7, 3, 2, 0, 1, 4])), wide([4, 0, 0, 3, 0, 0, 1, 0]));
        assert_eq!(hits::added(&mut was, wide([3, 1, 8, 3, 1, 0, 1, 2])), wide([0, 1, 1, 0, 0, 0, 0, 0]));
        assert_eq!(was, wide([9, 1, 8, 3, 2, 0, 1, 4]));
        // A view past the eighth counts as the others do, the counted
        // views past the host's (the reflection tracer's second half) too.
        let mut last = [0u64; HITS_VIEWS];
        last[VIEWS - 1] = 6;
        last[HITS_VIEWS - 1] = 3;
        assert_eq!(hits::added(&mut [0u64; HITS_VIEWS], last), last);
    }

    /// The reflections' sun shadow trace's views (13, 14) are counted on
    /// their own like the irradiance cache shadow trace's: asked without
    /// stretching, whatever the instance order (only hit or miss is read),
    /// a bind given none is no light's word, and none is a view of the
    /// probe tracer, the gather or the reflections' ray tracer.
    #[test]
    fn the_reflections_shadow_traces_binds_are_counted_apart() {
        assert_eq!(REFLECT_SHADOW_VIEWS, [13, 14]);
        assert!(REFLECT_SHADOW_VIEWS.iter().all(|&k| k < VIEWS && !probe_view(k) && !reads_instances(k)));
        assert!(REFLECT_SHADOW_VIEWS.iter().all(|&k| !reflect_ray_view(k) && !SHADOW_VIEWS.contains(&k)));
        let v = view(0x5200);
        let k = REFLECT_SHADOW_VIEWS[1];
        let before = COUNTS.binds[k].each_ref().map(|a| a.load(Relaxed));
        let mut asked = None;
        let host = bind_in(1 << 44, k, Some(&v), |title, stretch| {
            asked = Some((title, stretch));
            Err(Miss::NotSubmitted)
        });
        assert_eq!((host, asked), (None, Some((0x5200, false))));
        assert_eq!(bind_in(1 << 44, k, Some(&v), |_, _| Ok((0x8_0000, Taken::Now))), Some(0x8_0000));
        assert_eq!(bind_in(1 << 44, k, Some(&v), |_, _| Ok((0x9_0000, Taken::Deferred(1 << 16)))), Some(0x9_0000));
        let after = COUNTS.binds[k].each_ref().map(|a| a.load(Relaxed));
        let added: Vec<u64> = after.iter().zip(before).map(|(a, b)| a - b).collect();
        assert_eq!(added, [3, 1, 0, 0, 1, 0, 0, 0, 0, 1]);
        let fill = Fill {
            address: 0x7100_0000,
            gpu: 0x9100_0000,
            len: 1 << 16,
            stretch: false,
            ordered: false,
            view: k,
            pending: None,
            frame: 0,
        };
        let none =
            Resolved { given: AtSubmission::None(Miss::NotSubmitted), source: None, later: false, replaced: false };
        let at_before = COUNTS.at_submission[k][AT_NONE].load(Relaxed);
        assert_eq!(tally(&[(fill, none)]), None);
        assert_eq!(COUNTS.at_submission[k][AT_NONE].load(Relaxed), at_before + 1);
    }

    /// The reflections' stand-in stays while the reflections' ray tracer
    /// is not spliced in this process (no view is its), whatever the probe
    /// tracer's light, though `rays-lane` now splices it whole; and the
    /// rule it follows where it is, with pictures opened by the tick: aside
    /// after [`SETTLE_FRAMES`] pictures given every view and
    /// [`SPAN_FRAMES`] since the last switch, kept in a picture given none
    /// for a view (taken back), and back from the picture after it.
    #[test]
    fn the_reflection_stand_in_follows_the_reflections_own_tracer() {
        assert!((0..VIEWS + 1).all(|k| !reflect_ray_view(k)));
        // (spliced in part or not, its views are its own and read instances)
        assert_eq!(REFLECT_RAY_VIEWS, [19, 20, 21]);
        assert!(REFLECT_RAY_VIEWS.iter().all(|&k| reads_instances(k) && !probe_view(k) && k < VIEWS));
        assert!(victory_shader::splice::reflect::WHOLE);
        assert!(!reflect_stand_in_aside());
        assert!(victory_shader::splice::spliced_named(victory_shader::splice::REFLECT_RAYS).is_none());
        let mut l = Light::idle();
        let views = [0usize, 1, 2];
        let mut tick = 100;
        let mut frames = 0;
        // No picker: each tick's binds open its picture; the pass after
        // them asks.
        loop {
            for k in views {
                l.note(tick, k, None);
            }
            let (aside, _) = l.aside(tick);
            if aside {
                break;
            }
            frames += 1;
            tick += 1;
            assert!(frames < 200, "the stand-in never stepped aside");
        }
        assert!(l.traced && frames >= SETTLE_FRAMES.max(SPAN_FRAMES));
        // A picture with a view given none keeps the stand-in (taken back)...
        tick += 1;
        l.note(tick, 0, None);
        l.note(tick, 1, Some(Miss::Retired));
        assert!(!l.aside(tick).0);
        assert_eq!(l.taken_back_frames, 1);
        // ... and the next one is the stand-in's by decision.
        tick += 1;
        for k in views {
            l.note(tick, k, None);
        }
        let (aside, _) = l.aside(tick);
        assert!(!aside && !l.traced);
    }

    /// The sun trace's views (17, 18) are counted on their own like the
    /// shadow trace's, asked without stretching nor the instance order kept,
    /// and have no say in the light.
    #[test]
    fn the_sun_traces_binds_are_counted_apart() {
        assert_eq!(SUN_VIEWS, [17, 18]);
        assert!(SUN_VIEWS.iter().all(|&k| !probe_view(k) && !reads_instances(k) && k < VIEWS));
        assert!(SUN_VIEWS.iter().all(|&k| !SHADOW_VIEWS.contains(&k) && !GATHER_VIEWS.contains(&k)));
        let v = view(0x5200);
        let k = SUN_VIEWS[0];
        let before = COUNTS.binds[k].each_ref().map(|a| a.load(Relaxed));
        let mut asked = None;
        let host = bind_in(1 << 44, k, Some(&v), |title, stretch| {
            asked = Some((title, stretch));
            Ok((0x8_0000, Taken::Previous))
        });
        assert_eq!((host, asked), (Some(0x8_0000), Some((0x5200, false))));
        let after = COUNTS.binds[k].each_ref().map(|a| a.load(Relaxed));
        let added: Vec<u64> = after.iter().zip(before).map(|(a, b)| a - b).collect();
        assert_eq!(added, [1, 0, 1, 0, 0, 0, 0, 0, 0, 0]);
    }
}
