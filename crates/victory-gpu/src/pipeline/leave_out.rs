//! `VICTORY_RT_LEAVE_OUT`: title passes that only serve ray tracing, left
//! out while the ray-tracing structure builder cannot run (the default:
//! `VICTORY_BVH_BUILDER` unset, or the builder turned off), by program name
//! or hash at run time, as the screen probes' ray picker is
//! (`super::probe_rays_left_out`). No translation and no cache key
//! changes; their host pipelines are not made early nor by the prebuild.
//!
//! The value is a comma-separated list of [`Group`] names (`skinning`,
//! `tracers`, `binning`, `resolves`) or `all`; unset or empty, nothing
//! changes. A group is left out only if [`TABLE`] finds it exact
//! ([`exact`]): every program that reads what it writes is left out with
//! it or never runs, or it has no work while the builder is off. A group
//! named that is not exact is refused (logged once) and runs as before;
//! `all` names every group, so it leaves out the exact ones.
//!
//! The table is the data flow of three frame listings of the Series S
//! route (p200 frames 1400 and 1500 and mg1 frame 1792, 2026-11-27): for
//! each group, the ranges its dispatches bind as unordered views, and
//! every other command of the frame that binds an overlapping range.
//! - skinning (`bvh_skinning`: `CSComputeSkinning*_1c34db0a`,
//!   `CSGenerateHairIB`, `CSGenerateHairVB`; 21-111 direct dispatches a
//!   frame): writes one 12 MiB pool and the hair vertex and index pools
//!   (6.75 and 1.5 MiB). No other program binds those ranges in any of the
//!   three frames; the structure builder's dispatches (dropped while it is
//!   off) take views into them as roots. The raster passes skin their own
//!   (`ped_skinning_cs`). With `VICTORY_HOST_RT_SKINNED=1` host structures
//!   are built from these pools too ([`read_by_host_structures`]): the
//!   group runs whatever the switch names.
//! - resolves (`CS_RaytracingResolve_*`, a thousand programs, one per
//!   material, and `CS_DummyResolve_*`; 0-741 indirect dispatches a frame,
//!   each with an argument clamp in its list): what they write is read by
//!   title passes (`CS_Primary_Shade`, `CS_IrradianceCache_Shade`, the
//!   two `InsideGeometryCheck`s), so they are exact only for having no
//!   work: their records are written by `CS_GenerateShaderBinOffsets` from
//!   the bins of the tracers' hits, and with the builder off no tracer
//!   hits. Every tracer walks address 0 (its structure view has no buffer:
//!   `USER_VIEW_ADDRESS` reads 0, `crate::draw`), page 0 never has a host
//!   copy, so each node reads as zeros, and a zero node misses every ray
//!   (`victory_shader::bvh`, the test below).
//!   shortcut: that no hit gives an empty record is read from the passes'
//!   names and data flow, not from `CS_GenerateShaderBinOffsets`' code.
//!   With `VICTORY_HOST_RT=probes` the spliced screen-probe tracer hits
//!   host structures (`crate::host_rt_probes`), so the premise is false
//!   there and the resolves run whatever the switch names ([`left_out`],
//!   logged once): they shade the probe rays' hits (`CS_RaytracingResolve_*`
//!   store each hit's radiance, RGB9E5, and distance into the probes' ray
//!   buffers that `CS_ScreenProbes_Inject` reads; for a ray the tracer
//!   finds in a structure nothing else writes its light). hp2, left out:
//!   the traced picture lit only by the screen-space part of each probe
//!   and the sky through the window, the cell's wall at 50/42/33 against
//!   the reference's 90/58/45.
//! - tracers (the 14 programs with node tests the title creates): refused.
//!   A miss is a result per ray, read by title passes (`CS_Primary_Shade`,
//!   `CS_IrradianceCache_Shade`, `CS_GenerateShaderBinOffsets`,
//!   `CS_GenerateRayBinOffsets`), and they count rays into bins with
//!   atomics: no one clear stands for what they write today.
//! - binning (ray and shader bins, ray budgeting): refused. Its bins feed
//!   the tracers' and the resolves' records, and title passes read them
//!   (`CS_GenerateShaderBinOffsets`, `CS_GenerateRayBinOffsets`,
//!   `CS_IrradianceCache_Schedule`).
//!
//! The light probes' ray allocation (`CS_*_RegisterAllocationRequests`)
//! is not a group: the irradiance cache's own passes read what it writes.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

use super::Shader;

/// A group of ray-tracing passes the switch names.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Group {
    Skinning,
    Tracers,
    Binning,
    Resolves,
}

const GROUPS: [Group; 4] = [Group::Skinning, Group::Tracers, Group::Binning, Group::Resolves];

impl Group {
    fn name(self) -> &'static str {
        match self {
            Group::Skinning => "skinning",
            Group::Tracers => "tracers",
            Group::Binning => "binning",
            Group::Resolves => "resolves",
        }
    }

    fn index(self) -> usize {
        self as usize
    }
}

/// The groups chosen or left out, by [`Group::index`].
type Set = [bool; GROUPS.len()];

/// Who reads what a group writes.
#[derive(Clone, Copy, Debug)]
enum Reader {
    /// The ray-tracing structure builder's stages, which do not run.
    Builder,
    /// The passes of another group.
    Group(Group),
    /// A title pass of no group, which always runs.
    Title(&'static str),
}

/// A row of [`TABLE`].
struct Entry {
    group: Group,
    /// The readers of what it writes, from the frame listings.
    readers: &'static [Reader],
    /// It has no work while no tracer hits (see the module).
    idle_without_hits: bool,
}

/// The data flow of the groups (see the module).
const TABLE: [Entry; GROUPS.len()] = [
    Entry {
        group: Group::Skinning,
        readers: &[Reader::Builder],
        idle_without_hits: false,
    },
    Entry {
        group: Group::Tracers,
        readers: &[
            Reader::Title("CS_Primary_Shade"),
            Reader::Title("CS_IrradianceCache_Shade"),
            Reader::Title("CS_GenerateShaderBinOffsets"),
            Reader::Title("CS_GenerateRayBinOffsets"),
            Reader::Group(Group::Binning),
        ],
        idle_without_hits: false,
    },
    Entry {
        group: Group::Binning,
        readers: &[
            Reader::Group(Group::Tracers),
            Reader::Group(Group::Resolves),
            Reader::Title("CS_GenerateShaderBinOffsets"),
            Reader::Title("CS_GenerateRayBinOffsets"),
            Reader::Title("CS_IrradianceCache_Schedule"),
        ],
        idle_without_hits: false,
    },
    Entry {
        group: Group::Resolves,
        readers: &[
            Reader::Title("CS_Primary_Shade"),
            Reader::Title("CS_IrradianceCache_Shade"),
            Reader::Title("CS_Primary_InsideGeometryCheck"),
            Reader::Title("CS_IrradianceCache_InsideGeometryCheck"),
        ],
        idle_without_hits: true,
    },
];

/// Of the `chosen` groups, those that may be left out together: each has
/// no work (only while no tracer hits: not with `hits`, a host tracer
/// that hits), or each reader of it is the builder or a group left out
/// with it (narrowed until it holds for all).
fn exact(chosen: Set, hits: bool) -> Set {
    exact_in(&TABLE, chosen, hits)
}

/// [`exact`] by the rows of `table`, one per group in [`GROUPS`] order.
fn exact_in(table: &[Entry; GROUPS.len()], chosen: Set, hits: bool) -> Set {
    let mut out = chosen;
    loop {
        let mut changed = false;
        for g in GROUPS {
            let e = &table[g.index()];
            debug_assert_eq!(e.group, g, "a table row out of order");
            let ok = (e.idle_without_hits && !hits)
                || e.readers.iter().all(|r| match r {
                    Reader::Builder => true,
                    Reader::Group(other) => out[other.index()],
                    Reader::Title(_) => false,
                });
            if out[g.index()] && !ok {
                out[g.index()] = false;
                changed = true;
            }
        }
        if !changed {
            return out;
        }
    }
}

/// The title passes that read what `group` writes.
fn title_readers(group: Group) -> Vec<&'static str> {
    TABLE[group.index()]
        .readers
        .iter()
        .filter_map(|r| match r {
            Reader::Title(name) => Some(*name),
            _ => None,
        })
        .collect()
}

/// `VICTORY_RT_LEAVE_OUT` as read: the groups named, and the entries that
/// name none (reported, and left out of the list).
fn parse(value: Option<&str>) -> (Set, Vec<String>) {
    let mut chosen = [false; GROUPS.len()];
    let mut bad = Vec::new();
    for entry in value.unwrap_or("").split(',').map(str::trim).filter(|e| !e.is_empty()) {
        if entry.eq_ignore_ascii_case("all") {
            chosen = [true; GROUPS.len()];
        } else if let Some(g) = GROUPS.iter().find(|g| g.name().eq_ignore_ascii_case(entry)) {
            chosen[g.index()] = true;
        } else {
            bad.push(entry.to_owned());
        }
    }
    (chosen, bad)
}

fn names(set: Set) -> String {
    let names: Vec<_> = GROUPS.iter().filter(|g| set[g.index()]).map(|g| g.name()).collect();
    if names.is_empty() { "none".to_owned() } else { names.join(", ") }
}

/// The groups left out (while the builder cannot run), from the switch,
/// with no tracer that hits and with a host tracer that does
/// ([`exact`]); read once, and logged then.
fn left_out_sets() -> &'static [Set; 2] {
    static SETS: OnceLock<[Set; 2]> = OnceLock::new();
    SETS.get_or_init(|| {
        let value = std::env::var("VICTORY_RT_LEAVE_OUT").ok();
        let (chosen, bad) = parse(value.as_deref());
        if !bad.is_empty() {
            tracing::warn!(
                ?bad,
                "VICTORY_RT_LEAVE_OUT names groups skinning, tracers, binning, resolves or all: these are not and are ignored"
            );
        }
        let out = exact(chosen, false);
        if chosen.iter().any(|&c| c) {
            let refused: Set = std::array::from_fn(|i| chosen[i] && !out[i]);
            tracing::info!(
                left_out = names(out),
                refused = names(refused),
                "ray-tracing passes left out while the structure builder cannot run (VICTORY_RT_LEAVE_OUT)"
            );
            for g in GROUPS.iter().filter(|g| refused[g.index()]) {
                tracing::warn!(
                    group = g.name(),
                    readers = ?title_readers(*g),
                    "VICTORY_RT_LEAVE_OUT: this group runs as before, its results are read by title passes that run"
                );
            }
        }
        [out, exact(chosen, true)]
    })
}

/// Whether the switch leaves out any group: only then are pipelines
/// sorted into groups (no scan of their containers otherwise).
pub(super) fn on() -> bool {
    left_out_sets()[0].iter().any(|&g| g)
}

/// Whether a pipeline of `group` is left out, with the builder able to
/// run (`builder_may_run`) or not, and with a host tracer that hits
/// (`host_hits`: `VICTORY_HOST_RT=probes`) or not. With one, a group
/// left out only for having no work runs (the resolves): said once.
pub(super) fn left_out(group: Group, builder_may_run: bool, host_hits: bool) -> bool {
    let [without, with] = left_out_sets();
    if builder_may_run || !without[group.index()] {
        return false;
    }
    if read_by_host_structures(group, crate::host_rt::skinned()) {
        static SAID: OnceLock<()> = OnceLock::new();
        SAID.get_or_init(|| {
            tracing::info!(
                "VICTORY_HOST_RT_SKINNED=1: host structures are built from what the skinning passes write (the \
                 skinned vertices, the hair's vertices and indices), so the skinning group VICTORY_RT_LEAVE_OUT \
                 names runs all the same"
            );
        });
        return false;
    }
    if host_hits && !with[group.index()] {
        static SAID: OnceLock<()> = OnceLock::new();
        SAID.get_or_init(|| {
            let runs: Set = std::array::from_fn(|i| without[i] && !with[i]);
            tracing::info!(
                runs = names(runs),
                left_out = names(*with),
                "VICTORY_HOST_RT=probes: the spliced probe tracer hits host structures, so these groups \
                 VICTORY_RT_LEAVE_OUT names run all the same (they shade its hits)"
            );
        });
        return false;
    }
    true
}

/// Whether host structures read what `group` writes: the skinning group's
/// pools with `VICTORY_HOST_RT_SKINNED=1` (`skinned`, `crate::host_rt`:
/// the skinned peds' vertices, read in place, and the hair's vertices and
/// indices, which `CSGenerateHairVB` and `CSGenerateHairIB` write each
/// frame). The builder is then not their only reader: the group runs.
fn read_by_host_structures(group: Group, skinned: bool) -> bool {
    group == Group::Skinning && skinned
}

/// The tracers: the programs with node tests the title creates, by the
/// hashes the shader lists print (agent/rthang `tracers.rs`,
/// tools/raytracing-plan-2026-11-26.md stages G4-G9).
pub(crate) const TRACERS: [&str; 14] = [
    "f607780aa8e502d0",
    "32ed072b9f845048",
    "caf96a3229145fa6",
    "a1b20bc47e3c9597",
    "17829ac71aab4e8d",
    "e8c962358d862e3f",
    "afeea48bbb9913ad",
    "3592426e3e9142d8",
    "b58eb3ca6ee46427",
    "36f04a4ed0ad1d9b",
    "f22a76fcb967ee59",
    "6d7fe7745ab9c6d8",
    "0873f80dd84a3c5c",
    "559d9f0184e15fe3",
];

/// The binning programs, by the start of their names.
const BINNING: [&str; 11] = [
    "CS_ClearRayBins_",
    "CS_ClearShaderBins_",
    "CS_GenerateRayBins_",
    "CS_GenerateShaderBins_",
    "CS_RayBudgeting_",
    "CS_ScreenProbes_EvaluateRayRequests_RayBinning_",
    "CS_ScreenProbes_GenerateRayBins_",
    "CS_ScreenProbes_GenerateShaderBins_",
    "CS_Primary_GenerateShaderBins_",
    "CS_IrradianceCache_GenerateShaderBins_",
    "CS_Alpha_GenerateShaderBins_",
];

/// The group of a program named `name` (as its container holds it, with
/// the source hash and `_Wrapped`), if any. Skinning takes only the
/// programs whose data flow was read: the skinning family of one source
/// (`_1c34db0a`) and the two hair programs; the cables, ropes and trees of
/// the same file were not in the listings.
fn group_of_name(name: &str) -> Option<Group> {
    if name.starts_with("CSComputeSkinning") && name.ends_with("_1c34db0a_Wrapped")
        || name == "CSGenerateHairIB_6b167b2c_Wrapped"
        || name == "CSGenerateHairVB_c88a8f19_Wrapped"
    {
        return Some(Group::Skinning);
    }
    if name.starts_with("CS_RaytracingResolve_") || name.starts_with("CS_DummyResolve_") {
        return Some(Group::Resolves);
    }
    if BINNING.iter().any(|b| name.starts_with(b)) {
        return Some(Group::Binning);
    }
    None
}

/// The program names in a container: each run of name bytes that ends in
/// `_Wrapped`.
fn program_names(container: &[u8]) -> impl Iterator<Item = &str> {
    const END: &[u8] = b"_Wrapped";
    let name_byte = |b: u8| b.is_ascii_alphanumeric() || b == b'_';
    container.windows(END.len()).enumerate().filter(|(_, w)| *w == END).filter_map(move |(at, _)| {
        let end = at + END.len();
        if container.get(end).is_some_and(|&b| name_byte(b)) {
            return None;
        }
        let start = container[..at].iter().rposition(|&b| !name_byte(b)).map_or(0, |p| p + 1);
        std::str::from_utf8(&container[start..end]).ok()
    })
}

/// The group of a pipeline of `shaders`: one compute stage, named by its
/// hash (tracers) or by a program name in its container.
pub(super) fn group_of(shaders: &[std::sync::Arc<Shader>]) -> Option<Group> {
    let [shader] = shaders else { return None };
    group_of_compute(shader.stage, &shader.hash, &shader.container)
}

fn group_of_compute(stage: &str, hash: &str, container: &[u8]) -> Option<Group> {
    if stage != "compute" {
        return None;
    }
    if TRACERS.contains(&hash) {
        return Some(Group::Tracers);
    }
    program_names(container).find_map(group_of_name)
}

/// Dispatches left out since the last line, by group.
static LEFT: [AtomicU64; GROUPS.len()] = [const { AtomicU64::new(0) }; GROUPS.len()];

/// A dispatch of `group` was left out.
pub(super) fn note(group: Group) {
    LEFT[group.index()].fetch_add(1, Ordering::Relaxed);
}

/// The frame line: dispatches left out per frame, by group, over `frames`
/// frames; none unless the switch leaves out a group.
pub(crate) fn line(frames: f64) {
    if !on() {
        return;
    }
    let per = GROUPS.map(|g| LEFT[g.index()].swap(0, Ordering::Relaxed) as f64 / frames.max(1.0));
    tracing::info!(
        "ray-tracing passes left out per frame (VICTORY_RT_LEAVE_OUT, the structure builder off): {:.1} dispatches \
         in all; skinning {:.1}, tracers {:.1}, binning {:.1}, resolves {:.1}",
        per.iter().sum::<f64>(),
        per[0],
        per[1],
        per[2],
        per[3]
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    fn set(groups: &[Group]) -> Set {
        std::array::from_fn(|i| groups.iter().any(|g| g.index() == i))
    }

    #[test]
    fn table_rows_follow_the_group_order() {
        for (i, g) in GROUPS.iter().enumerate() {
            assert_eq!(TABLE[i].group, *g);
            assert_eq!(g.index(), i);
        }
    }

    #[test]
    fn only_skinning_and_resolves_are_exact() {
        use Group::*;
        let all = [true; GROUPS.len()];
        assert_eq!(exact(all, false), set(&[Skinning, Resolves]));
        assert_eq!(exact(set(&[Skinning]), false), set(&[Skinning]));
        assert_eq!(exact(set(&[Resolves]), false), set(&[Resolves]));
        // Title passes read the tracers' and the bins' results: never.
        assert_eq!(exact(set(&[Tracers]), false), set(&[]));
        assert_eq!(exact(set(&[Binning]), false), set(&[]));
        assert_eq!(exact(set(&[Tracers, Binning]), false), set(&[]));
        assert_eq!(exact(set(&[Binning, Resolves]), false), set(&[Resolves]));
        assert_eq!(exact(set(&[]), false), set(&[]));
    }

    /// t1 (2026-12-01, `VICTORY_RT_LEAVE_OUT=0`: the skinning ran): with
    /// host structures built from the skinning group's pools
    /// (`VICTORY_HOST_RT_SKINNED=1`) that group is read by more than the
    /// builder and is not left out; no other group, and nothing without the
    /// switch.
    #[test]
    fn host_structures_of_skinned_geometry_keep_the_skinning() {
        for g in GROUPS {
            assert_eq!(read_by_host_structures(g, true), g == Group::Skinning, "{g:?}");
            assert!(!read_by_host_structures(g, false), "{g:?}");
        }
    }

    /// hp2 (`VICTORY_HOST_RT=probes`, the launcher's
    /// `skinning,resolves`): the resolves were left out while the spliced
    /// tracer hit, and the probe rays' hits got no light. With a host
    /// tracer that hits, a group exact only for having no work is not:
    /// the resolves run, skinning (read by the builder only) stays out.
    #[test]
    fn a_host_tracer_that_hits_keeps_the_resolves() {
        use Group::*;
        let all = [true; GROUPS.len()];
        assert_eq!(exact(all, true), set(&[Skinning]));
        assert_eq!(exact(set(&[Skinning, Resolves]), true), set(&[Skinning]));
        assert_eq!(exact(set(&[Resolves]), true), set(&[]));
        assert_eq!(exact(set(&[Skinning]), true), set(&[Skinning]));
        // The whole chain of the synthetic table below cannot go either.
        let row = |group, readers, idle_without_hits| Entry { group, readers, idle_without_hits };
        let table = [
            row(Skinning, &[Reader::Builder][..], false),
            row(Tracers, &[Reader::Group(Binning), Reader::Group(Resolves)][..], false),
            row(Binning, &[Reader::Group(Tracers)][..], false),
            row(Resolves, &[Reader::Title("CS_Primary_Shade")][..], true),
        ];
        assert_eq!(exact_in(&table, set(&[Tracers, Binning, Resolves]), false), set(&[Tracers, Binning, Resolves]));
        assert_eq!(exact_in(&table, set(&[Tracers, Binning, Resolves]), true), set(&[]));
    }

    #[test]
    fn a_group_read_only_by_left_out_groups_goes_with_them() {
        use Group::*;
        // A table where the bins and the tracers feed only each other and
        // the resolves, and a title pass reads the resolves.
        let row = |group, readers, idle_without_hits| Entry { group, readers, idle_without_hits };
        let table = [
            row(Skinning, &[Reader::Builder][..], false),
            row(Tracers, &[Reader::Group(Binning), Reader::Group(Resolves)][..], false),
            row(Binning, &[Reader::Group(Tracers)][..], false),
            row(Resolves, &[Reader::Title("CS_Primary_Shade")][..], false),
        ];
        assert_eq!(exact_in(&table, set(&[Tracers, Binning]), false), set(&[]));
        assert_eq!(exact_in(&table, set(&[Tracers, Binning, Resolves]), false), set(&[]));
        // With the resolves idle, the chain may go out whole, and only whole.
        let mut idle = table;
        idle[Resolves.index()].idle_without_hits = true;
        assert_eq!(exact_in(&idle, set(&[Tracers, Binning, Resolves]), false), set(&[Tracers, Binning, Resolves]));
        assert_eq!(exact_in(&idle, set(&[Tracers, Resolves]), false), set(&[Resolves]));
        assert_eq!(exact_in(&idle, set(&[Binning]), false), set(&[]));
    }

    #[test]
    fn refused_groups_name_their_title_readers() {
        assert!(title_readers(Group::Skinning).is_empty());
        assert!(title_readers(Group::Tracers).contains(&"CS_Primary_Shade"));
        assert!(title_readers(Group::Binning).contains(&"CS_GenerateShaderBinOffsets"));
    }

    #[test]
    fn the_switch_names_groups_or_all() {
        use Group::*;
        assert_eq!(parse(None), (set(&[]), vec![]));
        assert_eq!(parse(Some(" , ")), (set(&[]), vec![]));
        assert_eq!(parse(Some("skinning")), (set(&[Skinning]), vec![]));
        assert_eq!(parse(Some(" Resolves ,skinning")), (set(&[Skinning, Resolves]), vec![]));
        assert_eq!(parse(Some("all")), ([true; GROUPS.len()], vec![]));
        assert_eq!(parse(Some("tracers,bogus")), (set(&[Tracers]), vec!["bogus".to_owned()]));
        assert_eq!(names(set(&[Skinning, Resolves])), "skinning, resolves");
        assert_eq!(names(set(&[])), "none");
    }

    #[test]
    fn programs_by_name_and_hash() {
        use Group::*;
        let g = |name: &str| {
            let mut c = b"DXBC\x00\x01".to_vec();
            c.extend_from_slice(name.as_bytes());
            c.extend_from_slice(b"\x00NOBCPRIVH");
            group_of_compute("compute", "0000000000000000", &c)
        };
        assert_eq!(g("CSComputeSkinningSlodPed_1c34db0a_Wrapped"), Some(Skinning));
        assert_eq!(g("CSComputeSkinningPedBlendShapesSecMotionVelocity_1c34db0a_Wrapped"), Some(Skinning));
        assert_eq!(g("CSGenerateHairVB_c88a8f19_Wrapped"), Some(Skinning));
        assert_eq!(g("CSGenerateHairIB_6b167b2c_Wrapped"), Some(Skinning));
        // Of the same file, not in the listings: not a group.
        assert_eq!(g("CSComputeSkinningTreeAnim_d2f99501_Wrapped"), None);
        assert_eq!(g("CSComputeCable_7ee38556_Wrapped"), None);
        // The raster passes' own skinning.
        assert_eq!(g("CS_PedStandardSkinning_8_15f19d85_Wrapped"), None);
        assert_eq!(g("CS_RaytracingResolve_f21e9178_Wrapped"), Some(Resolves));
        assert_eq!(g("CS_DummyResolve_14a87528_Wrapped"), Some(Resolves));
        assert_eq!(g("CS_GenerateShaderBins_Tiled_5ffbe164_Wrapped"), Some(Binning));
        assert_eq!(g("CS_ScreenProbes_EvaluateRayRequests_RayBinning_19e9e6fd_Wrapped"), Some(Binning));
        assert_eq!(g("CS_RayBudgeting_Cull_RayBinning_0123abcd_Wrapped"), Some(Binning));
        // The offsets read the bins and run.
        assert_eq!(g("CS_GenerateShaderBinOffsets_84edd24c_Wrapped"), None);
        // A tracer's name is not enough: tracers go by hash.
        assert_eq!(g("CS_ScreenProbes_TraceRays_RayBinning_BVH_Mixed_ShaderBinning_WithFar_43a82a92_Wrapped"), None);
        assert_eq!(group_of_compute("compute", "f22a76fcb967ee59", b"DXBC"), Some(Tracers));
        // A name inside a longer one does not count.
        assert_eq!(g("XCS_RaytracingResolve_f21e9178_WrappedX"), None);
        // Only compute pipelines.
        assert_eq!(group_of_compute("pixel", "0000000000000000", b"CS_RaytracingResolve_f21e9178_Wrapped"), None);
        assert_eq!(group_of_compute("compute", "0000000000000000", b"CS_ScreenProbes_TemporalResolve_Wrapped"), None);
    }

    #[test]
    fn a_name_at_either_end_of_the_container() {
        let names: Vec<_> = program_names(b"CS_DummyResolve_1_Wrapped").collect();
        assert_eq!(names, ["CS_DummyResolve_1_Wrapped"]);
        let names: Vec<_> = program_names(b"\xffA_Wrapped\x00B_Wrapped").collect();
        assert_eq!(names, ["A_Wrapped", "B_Wrapped"]);
    }

    /// The resolves' premise: a walk of an all-zero structure (what every
    /// tracer reads at address 0) ends without a hit, for rays of every
    /// kind of start and direction, from a root of every node kind.
    #[test]
    fn a_zero_structure_misses_every_ray() {
        use victory_shader::bvh::{MISS, NONE, Ray, intersect, kind};
        let zeros = [0u32; 28];
        let miss = MISS.map(f32::to_bits);
        let values = [0.0f32, -0.0, 1.0, -2.5, 1e-30, 3e5, f32::INFINITY, f32::NAN];
        let mut rays = Vec::new();
        for &x in &values {
            for &y in &values[..4] {
                for &d in &values {
                    rays.push(Ray::new([x, y, 0.0], [d, 1.0, -d], 1e30));
                    rays.push(Ray::new([0.0, 0.0, 0.0], [d, 0.0, 0.0], 1e30));
                    rays.push(Ray::new([x, x, x], [0.5, d, 0.25], 0.0));
                }
            }
        }
        for ray in &rays {
            for root in 0..8u64 {
                // Pointers to visit; every node reads as zeros.
                let mut stack = vec![root];
                let mut steps = 0;
                while let Some(pointer) = stack.pop() {
                    steps += 1;
                    assert!(steps < 64, "the walk does not end");
                    let result = intersect(&zeros, kind(pointer), ray, true);
                    match kind(pointer) {
                        4 | 5 => stack.extend(result.iter().filter(|&&c| c != NONE).map(|&c| u64::from(c))),
                        _ => assert_eq!(result, miss, "a hit from a zero node: root {root}, {ray:?}"),
                    }
                }
            }
        }
    }
}
