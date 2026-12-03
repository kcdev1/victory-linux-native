//! Translated shaders kept on disk (decision 0003): under the configured
//! cache folder, keyed by the container's content, the translator, the
//! switches that affect its output and the device limits it translates
//! for. Renderer-only rebuilds can reuse translations. Entries go through
//! `victory-pipeline`'s content-addressed cache, which writes them
//! atomically; an entry that does not read back is translated again.
//!
//! The translator in the key (`VICTORY_SHADER_CACHE_KEY`):
//! - unset or `build`: [`victory_shader::TRANSLATOR_BUILD`], a hash of the
//!   translator's source, the lock file, the compiler and the profile.
//!   Any rebuild of `victory-shader`, a comment edit or another profile
//!   (release, diag), starts a new cache.
//! - `output`: the hand-set [`victory_shader::TRANSLATOR_VERSION`] in its
//!   place. Each entry names the builds known to emit it. A translation
//!   that another build made is used as it is at runtime (counted, and said
//!   once); a failure entry another build made is translated again, so a
//!   translator fix shows without a new version (some 300 translations on
//!   a new build's first run). `victory translate --fill-cache`, or
//!   `VICTORY_SHADER_CACHE_VERIFY=1` at runtime, translates other builds'
//!   translations again and keeps them, with this build added, when the
//!   output is byte for byte the same. Other bytes under the same version
//!   break the version rule: the entry is kept and this build uses its own
//!   translation (said once at runtime); a fill fails unless told to
//!   replace such entries (`--accept-changed-output`).
//!
//! A container that does not translate is stored too (a failure entry,
//! under the key a translation would have) and not tried again;
//! `VICTORY_SHADER_CACHE_FAILURES=0` tries such containers again.
//!
//! The runtime writes what it keys on beyond the container (device limits,
//! key mode, switches) to [`KEY_FILE`] in the cache folder when it first
//! translates, for `--fill-cache` to translate for the same key
//! (`VICTORY_SHADER_KEY_FILE=0`: not written).
//!
//! The entry is our own encoding of [`HostShader`]: a field added to it
//! must be added to `encode` and `decode` too, with a new `MAGIC`.

use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

use victory_pipeline::{Cache, CacheKey};
use victory_shader::emit::{HostShader, StaticSampler, UserData};
use victory_shader::resource::RootIndexedView;
use victory_shader::{HwStage, RootType};

static CACHE: OnceLock<Cache> = OnceLock::new();
static DIR: OnceLock<PathBuf> = OnceLock::new();
static HITS: AtomicU64 = AtomicU64::new(0);
static MISSES: AtomicU64 = AtomicU64::new(0);
/// Of the hits: failure entries, and entries another build made.
static FAILURE_HITS: AtomicU64 = AtomicU64::new(0);
static OTHER_BUILD: AtomicU64 = AtomicU64::new(0);

/// Keeps translated shaders in `dir` from now on.
pub fn use_shader_cache(dir: PathBuf) {
    match Cache::open(&dir) {
        Ok(cache) => {
            let _ = CACHE.set(cache);
            let _ = DIR.set(dir);
        }
        Err(e) => tracing::warn!(error = %e, "no shader cache"),
    }
}

/// Shaders found in the cache (failure entries included) and translated
/// since the start.
pub(crate) fn counts() -> (u64, u64) {
    (HITS.load(Ordering::Relaxed), MISSES.load(Ordering::Relaxed))
}

/// Of [`counts`]' hits: failure entries, and entries another translator
/// build made (`VICTORY_SHADER_CACHE_KEY=output`, used unchecked).
pub(crate) fn hit_kinds() -> (u64, u64) {
    (
        FAILURE_HITS.load(Ordering::Relaxed),
        OTHER_BUILD.load(Ordering::Relaxed),
    )
}

/// What names the translator in the key; see the module comment.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KeyMode {
    Build,
    Output,
}

impl KeyMode {
    pub fn name(self) -> &'static str {
        match self {
            KeyMode::Build => "build",
            KeyMode::Output => "output",
        }
    }

    fn parse(value: Option<&str>) -> Option<KeyMode> {
        match value.map(str::trim) {
            None | Some("" | "build") => Some(KeyMode::Build),
            Some("output") => Some(KeyMode::Output),
            Some(_) => None,
        }
    }
}

/// `VICTORY_SHADER_CACHE_KEY`: `build` (also unset or unknown) or `output`.
pub fn key_mode() -> KeyMode {
    static MODE: OnceLock<KeyMode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let value = std::env::var("VICTORY_SHADER_CACHE_KEY").ok();
        KeyMode::parse(value.as_deref()).unwrap_or_else(|| {
            tracing::warn!(?value, "VICTORY_SHADER_CACHE_KEY is build or output; keyed by the build");
            KeyMode::Build
        })
    })
}

/// `VICTORY_SHADER_CACHE_FAILURES=0`: failure entries are not used (the
/// container is translated again and its entry replaced).
fn failures_used() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SHADER_CACHE_FAILURES").is_none_or(|v| v != "0"))
}

/// `VICTORY_SHADER_CACHE_VERIFY=1`: in `output` mode the runtime checks
/// entries other builds made as `--fill-cache` does, instead of using them.
fn verify_at_runtime() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SHADER_CACHE_VERIFY").is_some_and(|v| v == "1"))
}

/// The switches `emit` reads that the key holds the value it uses of:
/// `loop_limit`, `group_sync`, `bvh_miss`, `shader_opt`.
const PARSED_SWITCHES: [&str; 4] = [
    "VICTORY_SHADER_LOOP_LIMIT",
    "VICTORY_GROUP_SYNC",
    "VICTORY_BVH_MISS",
    "VICTORY_SHADER_OPT",
];

/// The switches the key holds as they are set.
const SET_SWITCHES: [&str; 31] = [
    "VICTORY_WAVE_WIDE",
    "VICTORY_WAVE_LOCAL",
    "VICTORY_WAVE_DEEP_SKIPS",
    "VICTORY_WAVE_OWN_BITS",
    // wave64 programs named for forms of their own on 32-lane hosts
    // (`emit::wave32_allow`), and their LDS-flag regions (avatar ad0f9dda)
    "VICTORY_WAVE32_ALLOW",
    "VICTORY_LDS_FLAGS",
    // and the loops their wave-wide branches stand in, left in the same round
    "VICTORY_WAVE_LATCH",
    // codex/wave-guard 46033d17: descriptors traced under the access's guard
    "VICTORY_ACCESS_GUARD",
    "VICTORY_F16_NEAREST",
    "VICTORY_MESH_OUTPUT_STRICT",
    "VICTORY_STRICT_JOINS",
    // fxceless 3bff182e: a first lane read in a divided console
    // wave, and paired interpolation reads used as data.
    "VICTORY_FIRSTLANE_OWN",
    "VICTORY_FIRST_HALF",
    // upstream #1733: a helper lane's first-lane read
    "VICTORY_HELPER_OWN",
    // belobug ae8967c3: SCC of s_min, s_max, s_lshl1-4_add_u32
    "VICTORY_SCC_EXACT",
    // belobug a103937b: tbuffer d16 loads packed
    "VICTORY_TBUFFER_D16",
    // belobug 765712f4: three thread id components at most
    "VICTORY_THREAD_ID_THREE",
    // belobug 808e9217, 536aa296: registers past the register files
    "VICTORY_REGISTER_BOUNDS",
    // Diagnostics (belobug 4f45ab88, cf62e1ae): words of a shader's
    // code changed, and containers replaced by files
    // (`pipeline::swapped`; the translation already goes by the
    // replacement's content, the key keeps such runs apart).
    "VICTORY_SHADER_PATCH",
    "VICTORY_SHADER_SWAP",
    // Title view indices apart from the dynamic slots, or not
    // (`descriptor::host::probe_view_limit`).
    "VICTORY_VIEW_REMAP",
    // DexNom ddb73326: a sampler chosen among immediate ones by a branch
    "VICTORY_SAMPLER_CHOICE",
    // 921d8d3b: the level of a cube's explicit gradients
    "VICTORY_CUBE_LOD_EXACT",
    // undeadhuman37 c62ce6f6, 5b18c7ed: images only measured, in programs
    // refused otherwise
    "VICTORY_MEASURED_IMAGES",
    // DexNom 76749ce5: a wave64 mask restored from scalar copies
    "VICTORY_MASK_MOVES",
    // Off by default. belobug 72655937: an image sample's derivatives
    // sized by its opcode (`_g16`), not by a16 (the decoder too)
    "VICTORY_SAMPLE_D_G16",
    // belobug 727e8844: DPP row masks name the console's rows in a wave64
    // program run as two host waves
    "VICTORY_DPP_CONSOLE_ROW",
    // belobug fa5189da: RDNA2's fused legacy multiply-adds
    "VICTORY_FMA_LEGACY",
    // scarlett 411a7452: d16 loads keep an integer view's 16 bits
    "VICTORY_D16_BITS",
    // scarlett 411a7452 after Neptune 25fbf69: NaN and infinities out of pixel
    // colour exports
    "VICTORY_NAN_GUARD",
    // upstream 4243a96a: d16 typed buffer accesses pass an integer view's
    // bits, by the view's kind in the table of strides (the host too)
    "VICTORY_D16_VIEW_KIND",
];

/// Switches the key holds as they are set, and not at all while unset: an
/// `output` mode key ([`KeyMode::Output`]) of a run without them is the
/// key it was before they were added, so a filled cache stays good for
/// such runs. For switches whose default leaves the output unchanged.
const SET_ONLY_SWITCHES: [&str; 13] = [
    // Marks of the textures programs read by heap index
    // (`descriptor::host::texture_feedback_switch`).
    "VICTORY_TEXTURE_FEEDBACK",
    // `probes`: the probe tracer's traversal as host ray queries
    // (`victory_shader::splice`); its other values change no output.
    "VICTORY_HOST_RT",
    // `shadow`, `gather` (with `VICTORY_HOST_RT=probes`): the irradiance
    // cache's shadow trace's and gather's traversals as host ray queries
    // too (`victory_shader::splice::IC_SHADOW_PROGRAM`,
    // `IC_GATHER_PROGRAM`); no other entry changes an output, so the key
    // holds those two entries alone ([`set_only_value`]).
    "VICTORY_HOST_RT_IC",
    // `1` or `on`: a cache cell with no room passes every reader's room
    // test (`victory_shader::rooms`); `count` and the other values change
    // no output, so the key holds `1` alone ([`set_only_value`]).
    "VICTORY_CACHE_ROOMS",
    // revictory f60e7a7. `1` or `on`: a cube array's 2D-array accesses are
    // lowered as a cube array's (`victory_shader::cube_arrays`); `count`
    // and the other values change no output, so the key holds it only
    // while on (with its name, [`set_only_value`]).
    "VICTORY_CUBE_ARRAYS",
    // mandy a4fcebbf1. `1` or `on`: float compares and the lowering's NaN
    // tests tell a NaN by its bits (`victory_shader::nan_exact`); the other
    // values change no output, so the key holds it only while on (with
    // its name, [`set_only_value`]).
    "VICTORY_NAN_EXACT",
    // `1` or `on`: mesh programs mark the textures they pick from the view
    // heap too (`victory_shader::feedback_mesh`, with
    // `VICTORY_TEXTURE_FEEDBACK`); the other values change no output, so
    // the key holds it only while on (with its name, [`set_only_value`]).
    "VICTORY_FEEDBACK_MESH",
    // The other gathers (with `VICTORY_HOST_RT=probes`): a named record
    // per program its entries splice, `primary=3592426e3e9142d8`,
    // `alpha=36f04a4ed0ad1d9b`
    // (`victory_shader::splice::gathers_key`); an entry that splices none
    // changes no output and no key. (`splice::GATHERS_SWITCH`, written out:
    // tools/warm.sh reads the names in these lists from this file, string
    // literals alone; `warm_sh_reads_every_key_switch` holds them equal.)
    "VICTORY_HOST_RT_GATHERS",
    // `shadows` (with `VICTORY_HOST_RT=probes`): the reflections' sun
    // shadow trace's traversal as host ray queries
    // (`victory_shader::splice::REFLECT_SHADOWS_PROGRAM`); no other entry
    // changes an output, so the key holds that entry alone, with the
    // switch's name ([`set_only_value`]).
    "VICTORY_HOST_RT_REFLECT",
    // `1`: a lane loop's branch block in its own region, a console wave64
    // program on 32-lane hosts (`emit::lower::fix_lane_loops`; programs
    // `VICTORY_WAVE32_ALLOW` lists always have it); other values change no
    // output, so the key holds it only at `1`, with its name.
    "VICTORY_WAVE_LANE_LOOPS",
    // `shadows`, `laser` (with `VICTORY_HOST_RT=probes`): the lamp shadow
    // tracer's and the laser's traversals as host ray queries
    // (`victory_shader::splice::lamps`). Listed here for the key file; the
    // key holds a record of its own per program, and only with
    // `VICTORY_HOST_RT=probes` ([`lamps_records`]), so [`set_only_value`]
    // gives none for it. (`splice::lamps::SWITCH`, written out as above.)
    "VICTORY_HOST_RT_LAMPS",
    // `trace` (with `VICTORY_HOST_RT=probes`): the distant sun shadow
    // trace's walks as host ray queries (`victory_shader::splice::sun`);
    // no other entry changes an output, so the key holds the entries that
    // do alone, with the switch's name ([`set_only_value`]).
    "VICTORY_HOST_RT_SUN",
    // `upsample` (with `VICTORY_HOST_RT=probes`): the sun family's other
    // walks as host ray queries (`victory_shader::splice::walks`). Listed
    // here for the key file; the key holds a record of its own per program,
    // and only with `VICTORY_HOST_RT=probes` ([`walks_records`]), so
    // [`set_only_value`] gives none for it. (`splice::walks::SWITCH`,
    // written out as above.)
    "VICTORY_HOST_RT_WALKS",
];

/// What the key holds of set-only switch `name` set to `value` (`None`: as
/// if unset). `VICTORY_HOST_RT_IC` by the entries that change a translation
/// alone, in a fixed order: another entry changes none (the removed
/// `bridge` among them), so `shadow,bridge=0.19` has `shadow`'s key and
/// `bridge` alone none (the key `shadow` had before).
fn set_only_value(name: &str, value: &std::ffi::OsStr) -> Option<Vec<u8>> {
    if name == "VICTORY_CACHE_ROOMS" {
        let on = victory_shader::rooms::parse(Some(&value.to_string_lossy())).unwrap_or(false);
        return on.then(|| b"1".to_vec());
    }
    if name == "VICTORY_CUBE_ARRAYS" {
        // With its name, as `VICTORY_NAN_EXACT` below: a record of `1`
        // alone is also `VICTORY_TEXTURE_FEEDBACK=1`'s and
        // `VICTORY_CACHE_ROOMS=1`'s (the launcher sets both), so a run with
        // this switch on and the rooms rule off had the launcher run's key
        // and was served its translations, and the other way round.
        let on = victory_shader::cube_arrays::parse(Some(&value.to_string_lossy())).unwrap_or(false);
        return on.then(|| b"VICTORY_CUBE_ARRAYS=1".to_vec());
    }
    if name == "VICTORY_NAN_EXACT" {
        // With its name: the key holds a set-only switch's value and not
        // its name, so `VICTORY_TEXTURE_FEEDBACK=1` and
        // `VICTORY_CACHE_ROOMS=1` have one key between them; this one's
        // record is no other's.
        let on = victory_shader::nan_exact::parse(Some(&value.to_string_lossy())).unwrap_or(false);
        return on.then(|| b"VICTORY_NAN_EXACT=1".to_vec());
    }
    if name == "VICTORY_FEEDBACK_MESH" {
        // With its name, as the two above.
        let on = victory_shader::feedback_mesh::parse(Some(&value.to_string_lossy())).unwrap_or(false);
        return on.then(|| b"VICTORY_FEEDBACK_MESH=1".to_vec());
    }
    if name == victory_shader::splice::GATHERS_SWITCH {
        return victory_shader::splice::gathers_key(&value.to_string_lossy());
    }
    if name == "VICTORY_HOST_RT_REFLECT" {
        // The spliced program's own record: its entry, with the switch's
        // name (a value alone could be another set-only switch's).
        let value = value.to_string_lossy();
        let named: Vec<&str> = REFLECT_TRANSLATED
            .into_iter()
            .filter(|n| victory_shader::splice::ic_names(Some(&value), n))
            .collect();
        return (!named.is_empty()).then(|| format!("VICTORY_HOST_RT_REFLECT={}", named.join(",")).into_bytes());
    }
    if name == "VICTORY_WAVE_LANE_LOOPS" {
        return (value == "1").then(|| b"VICTORY_WAVE_LANE_LOOPS=1".to_vec());
    }
    if name == victory_shader::splice::lamps::SWITCH {
        // (its records are the programs' own: [`lamps_records`])
        return None;
    }
    if name == victory_shader::splice::walks::SWITCH {
        // (its records are the programs' own: [`walks_records`])
        return None;
    }
    if name == "VICTORY_HOST_RT_SUN" {
        // With its name: `trace` alone is no other switch's record.
        let value = value.to_string_lossy();
        let named: Vec<&str> = victory_shader::splice::sun::TRANSLATED
            .into_iter()
            .filter(|n| victory_shader::splice::ic_names(Some(&value), n))
            .collect();
        return (!named.is_empty()).then(|| format!("VICTORY_HOST_RT_SUN={}", named.join(",")).into_bytes());
    }
    if name != "VICTORY_HOST_RT_IC" {
        return Some(value.as_encoded_bytes().to_vec());
    }
    let value = value.to_string_lossy();
    let named: Vec<&str> = IC_TRANSLATED
        .into_iter()
        .filter(|n| victory_shader::splice::ic_names(Some(&value), n))
        .collect();
    (!named.is_empty()).then(|| named.join(",").into_bytes())
}

/// `VICTORY_HOST_RT_IC`'s entries that change a translation, in the
/// order the key holds them.
const IC_TRANSLATED: [&str; 2] = ["shadow", "gather"];

/// `VICTORY_HOST_RT_REFLECT`'s entries that change a translation, in the
/// order the key holds them.
const REFLECT_TRANSLATED: [&str; 2] =
    [victory_shader::splice::REFLECT_SHADOWS_NAME, victory_shader::splice::reflect::RAYS_LANE_NAME];

/// The key's records for `VICTORY_HOST_RT_LAMPS` set to `value`: one per
/// program it splices (`shadows`: the lamp shadow tracer's, `laser`: the
/// laser's; `victory_shader::splice::lamps::TRANSLATED`), each with the
/// program's hash, in a fixed order; another entry has none. They are in
/// the key only with `VICTORY_HOST_RT=probes`, without which the switch
/// changes no translation.
fn lamps_records(value: &std::ffi::OsStr) -> Vec<&'static str> {
    let value = value.to_string_lossy();
    victory_shader::splice::lamps::TRANSLATED
        .into_iter()
        .filter(|(name, _)| victory_shader::splice::lamps::names(Some(&value), name))
        .map(|(_, record)| record)
        .collect()
}

/// The key's records for `VICTORY_HOST_RT_WALKS` set to `value`: one per
/// program it splices (`victory_shader::splice::walks::TRANSLATED`), each
/// with the program's hash, in a fixed order; another entry has none. They
/// are in the key only with `VICTORY_HOST_RT=probes`, without which the
/// switch changes no translation.
fn walks_records(value: &std::ffi::OsStr) -> Vec<&'static str> {
    let value = value.to_string_lossy();
    victory_shader::splice::walks::TRANSLATED
        .into_iter()
        .filter(|(name, _)| victory_shader::splice::walks::names(Some(&value), name))
        .map(|(_, record)| record)
        .collect()
}

/// Every environment variable the key depends on, and its value in this
/// process (`None`: unset). Values that are not UTF-8 are shown lossily.
pub fn key_switches() -> Vec<(&'static str, Option<String>)> {
    PARSED_SWITCHES
        .iter()
        .chain(&SET_SWITCHES)
        .chain(&SET_ONLY_SWITCHES)
        .map(|&name| (name, std::env::var_os(name).map(|v| v.to_string_lossy().into_owned())))
        .collect()
}

/// The texture feedback mode `VICTORY_TEXTURE_FEEDBACK` asks for, as the
/// runtime takes it (`descriptor::host::texture_feedback_switch`), for
/// offline tools that translate as the runtime would.
pub fn texture_feedback_switch() -> u8 {
    crate::descriptor::host::texture_feedback_switch()
}

/// The values `emit` uses of [`PARSED_SWITCHES`], as words for printing:
/// loop limit, group sync, BVH miss, clean-up passes.
pub fn parsed_switches() -> [u32; 4] {
    use victory_shader::emit;
    [
        emit::loop_limit(),
        u32::from(emit::group_sync()),
        u32::from(emit::bvh_miss()),
        emit::shader_opt(),
    ]
}

/// The key without the device limits: the translator (by `mode`) and the
/// switches.
fn base(mode: KeyMode) -> [u8; 32] {
    base_for(mode, victory_shader::TRANSLATOR_BUILD, victory_shader::TRANSLATOR_VERSION)
}

/// [`base`] for the translator build `build` (`build` mode) or version
/// `version` (`output` mode), which need not be this one's.
fn base_for(mode: KeyMode, build: &str, version: u32) -> [u8; 32] {
    base_with(mode, build, version, |name| std::env::var_os(name))
}

/// What the spliced reflection tracer (`VICTORY_HOST_RT_REFLECT=rays-lane`)
/// compiles in of the geometry record's layout (`victory_shader::georecord`):
/// every number of it, by name (`georecord::LAYOUT`, which a test there
/// holds to every constant the module declares and the emitted code
/// names). Its emitted code changes with any of them, so `rays-lane`'s key
/// holds them ([`base_with`]); the host writes the magic, and a tracer of
/// another layout reads a record with another as none.
type Layout = [(&'static str, u64)];
const GEORECORD_LAYOUT: &Layout = &victory_shader::georecord::LAYOUT;

/// [`base_for`] with the switches' values as `value` gives them.
fn base_with(
    mode: KeyMode,
    build: &str,
    version: u32,
    value: impl Fn(&str) -> Option<std::ffi::OsString>,
) -> [u8; 32] {
    base_with_layout(mode, build, version, value, GEORECORD_LAYOUT)
}

/// [`base_with`] for the geometry record's layout `georecord`
/// ([`GEORECORD_LAYOUT`]).
fn base_with_layout(
    mode: KeyMode,
    build: &str,
    version: u32,
    value: impl Fn(&str) -> Option<std::ffi::OsString>,
    georecord: &Layout,
) -> [u8; 32] {
    use victory_shader::emit;
    let mut hash = blake3::Hasher::new();
    match mode {
        KeyMode::Build => {
            hash.update(MAGIC);
            hash.update(build.as_bytes());
        }
        KeyMode::Output => {
            hash.update(b"VSO1");
            hash.update(&version.to_le_bytes());
        }
    }
    hash.update(&emit::loop_limit().to_le_bytes());
    hash.update(&[emit::group_sync(), u8::from(emit::bvh_miss())]);
    hash.update(&emit::shader_opt().to_le_bytes());
    for name in SET_SWITCHES {
        if let Some(value) = value(name) {
            hash.update(&[1]);
            hash.update(value.as_encoded_bytes());
        } else {
            hash.update(&[0]);
        }
        hash.update(&[0]);
    }
    for name in SET_ONLY_SWITCHES {
        if let Some(value) = value(name).and_then(|v| set_only_value(name, &v)) {
            hash.update(&[1]);
            hash.update(&value);
            hash.update(&[0]);
        }
    }
    // A translator built with diagnostics counts the spliced probe
    // tracer's hits (`victory_shader::splice::hits_on`): another output for
    // `VICTORY_HOST_RT=probes`, so another key (every other key as before).
    let probes = value("VICTORY_HOST_RT").is_some_and(|v| v.to_str().is_some_and(|v| v.trim() == "probes"));
    if victory_shader::splice::HITS_COUNTED && probes {
        hash.update(b"host rt hits and rays\0");
        // ... and the rays that met a candidate facing front or back
        // (`victory_shader::emit::HITS_COUNTS` 5): another output again.
        hash.update(&[b'h', b'c', victory_shader::emit::HITS_COUNTS as u8]);
        // ... over more counted views than host views (the reflection
        // tracer's second half: `victory_shader::emit::HITS_VIEWS`).
        hash.update(&[b'h', b'v', victory_shader::emit::HITS_VIEWS]);
    }
    // The reflection tracer spliced whole (`victory_shader::splice::
    // reflect::WHOLE`): `rays-lane`'s output changed, so another key for it
    // (any other as before).
    let rays_lane = probes
        && value("VICTORY_HOST_RT_REFLECT").is_some_and(|v| {
            victory_shader::splice::ic_names(v.to_str(), victory_shader::splice::reflect::RAYS_LANE_NAME)
        });
    if rays_lane && victory_shader::splice::reflect::WHOLE {
        hash.update(b"reflect rays whole\0");
    }
    // ... and the geometry record's layout its normal blocks read
    // ([`GEORECORD_LAYOUT`]: the geometry entry went from 32 to 80 bytes
    // with its transform), each number with its name, so a layout change
    // gives `rays-lane` another key (any other as before).
    if rays_lane {
        hash.update(b"georecord layout\0");
        for (name, value) in georecord {
            hash.update(name.as_bytes());
            hash.update(&[0]);
            hash.update(&value.to_le_bytes());
        }
    }
    // The host top levels' root SRVs moved to make room for the shadow
    // trace's (`victory_shader::emit::SLOT_TLAS`): the probe tracer's
    // output changed with `VICTORY_HOST_RT=probes` alone, so an `output`
    // mode key of such a run is another (a key without it as before).
    if probes {
        hash.update(&[b'h', b'r', b't', victory_shader::emit::SLOT_TLAS, victory_shader::emit::HOST_TLAS_VIEWS]);
        // ... and each program's first view (its root SRVs `t<SLOT_TLAS +
        // first_view + k>`): renumbered views give other keys even where
        // their count stays.
        for s in victory_shader::splice::PROGRAMS {
            hash.update(s.hash.as_bytes());
            hash.update(&[s.first_view]);
        }
    }
    // The lamp shadow tracer and the laser spliced
    // (`VICTORY_HOST_RT_LAMPS`): a record of its own for each.
    if probes && let Some(lamps) = value(victory_shader::splice::lamps::SWITCH) {
        for record in lamps_records(&lamps) {
            hash.update(record.as_bytes());
            hash.update(&[0]);
        }
    }
    // The sun family's other walks spliced (`VICTORY_HOST_RT_WALKS`): a
    // record of its own for each program.
    if probes && let Some(walks) = value(victory_shader::splice::walks::SWITCH) {
        for record in walks_records(&walks) {
            hash.update(record.as_bytes());
            hash.update(&[0]);
        }
    }
    *hash.finalize().as_bytes()
}

/// Says once which switches that change the output are on.
fn say_switches() {
    use victory_shader::emit;
    let limit = emit::loop_limit();
    if limit != emit::DEFAULT_LOOP_LIMIT {
        tracing::warn!(limit, "VICTORY_SHADER_LOOP_LIMIT: translated loops stop sooner");
    }
    if emit::bvh_miss() {
        tracing::info!("VICTORY_BVH_MISS: shader BVH node tests return misses");
    }
    if victory_shader::splice::probes_on() {
        tracing::warn!(
            program = victory_shader::splice::PROBES,
            "VICTORY_HOST_RT=probes: the screen-probe tracer's traversal is host ray queries (host rt probes lines count its binds)"
        );
    }
    if victory_shader::splice::ic_shadow_on() {
        tracing::warn!(
            program = victory_shader::splice::IC_SHADOW,
            "VICTORY_HOST_RT_IC=shadow: the irradiance cache shadow trace's traversal is host ray queries too \
             (host rt ic shadow lines count its binds)"
        );
    }
    if victory_shader::splice::ic_gather_on() {
        tracing::warn!(
            program = victory_shader::splice::IC_GATHER,
            "VICTORY_HOST_RT_IC=gather: the irradiance cache gather's traversal is host ray queries too \
             (host rt ic gather lines count its binds)"
        );
    }
    if victory_shader::splice::primary_gather_on() {
        tracing::warn!(
            program = victory_shader::splice::PRIMARY_GATHER,
            "VICTORY_HOST_RT_GATHERS=primary: the primary gather's traversal is host ray queries too \
             (host rt primary gather lines count its binds)"
        );
    }
    if victory_shader::splice::alpha_gather_on() {
        tracing::warn!(
            program = victory_shader::splice::ALPHA_GATHER,
            "VICTORY_HOST_RT_GATHERS=alpha: the alpha gather's traversal is host ray queries too \
             (host rt alpha gather lines count its binds)"
        );
    }
    let any = victory_shader::splice::primary_gather_on() || victory_shader::splice::alpha_gather_on();
    if !any && std::env::var(victory_shader::splice::GATHERS_SWITCH).is_ok() {
        tracing::warn!(
            "VICTORY_HOST_RT_GATHERS is set but changes no translation: it names neither `primary` nor `alpha`, or \
             VICTORY_HOST_RT is not `probes`"
        );
    }
    if victory_shader::splice::lamps::shadows_on() {
        tracing::warn!(
            program = victory_shader::splice::lamps::LAMP_SHADOWS,
            "VICTORY_HOST_RT_LAMPS=shadows: the lamp shadow tracer's traversal is host ray queries too (host rt \
             lamp shadows lines count its binds)"
        );
    }
    if victory_shader::splice::lamps::laser_on() {
        tracing::warn!(
            program = victory_shader::splice::lamps::LASER,
            "VICTORY_HOST_RT_LAMPS=laser: the laser tracer's traversal is host ray queries too (host rt laser \
             lines count its binds)"
        );
    }
    if !victory_shader::splice::lamps::shadows_on()
        && !victory_shader::splice::lamps::laser_on()
        && std::env::var(victory_shader::splice::lamps::SWITCH).is_ok()
    {
        tracing::warn!(
            "VICTORY_HOST_RT_LAMPS is set but changes no translation: it names no `shadows` or `laser`, or \
             VICTORY_HOST_RT is not `probes`"
        );
    }
    let mut walks_on = false;
    for (entry, record) in victory_shader::splice::walks::TRANSLATED {
        if victory_shader::splice::walks::entry_on(entry) {
            walks_on = true;
            tracing::warn!(
                entry,
                record,
                "VICTORY_HOST_RT_WALKS: this sun family program's walks are host ray queries too (host rt walks \
                 lines count its binds)"
            );
        }
    }
    if !walks_on && std::env::var(victory_shader::splice::walks::SWITCH).is_ok() {
        tracing::warn!(
            "VICTORY_HOST_RT_WALKS is set but changes no translation: it names no `upsample`, `leak` or `leakup`, or \
             VICTORY_HOST_RT is not `probes`"
        );
    }
    if victory_shader::splice::sun::trace_on() {
        tracing::warn!(
            program = victory_shader::splice::sun::TRACE,
            "VICTORY_HOST_RT_SUN=trace: the distant sun shadow trace's walks are host ray queries too \
             (host rt sun lines count its binds)"
        );
    } else if std::env::var("VICTORY_HOST_RT_SUN").is_ok() {
        tracing::warn!(
            "VICTORY_HOST_RT_SUN is set but changes no translation: it names no `trace`, or VICTORY_HOST_RT is \
             not `probes`"
        );
    }
    if std::env::var("VICTORY_HOST_RT_IC").is_ok_and(|v| {
        v.split(',').any(|e| e.trim().split('=').next().is_some_and(|n| n.trim().eq_ignore_ascii_case("bridge")))
    }) {
        tracing::warn!(
            "VICTORY_HOST_RT_IC=bridge was removed and does nothing: what the cache's readers lack is a cell \
             their lookup takes, not radiance in the cache's SH (host rt cache lookup lines count why)"
        );
    }
    if !victory_shader::splice::ic_shadow_on()
        && !victory_shader::splice::ic_gather_on()
        && std::env::var("VICTORY_HOST_RT_IC").is_ok()
    {
        tracing::warn!(
            "VICTORY_HOST_RT_IC is set but changes no translation: it names no `shadow` or `gather`, or \
             VICTORY_HOST_RT is not `probes`"
        );
    }
    if victory_shader::splice::reflect_shadows_on() {
        tracing::warn!(
            program = victory_shader::splice::REFLECT_SHADOWS,
            "VICTORY_HOST_RT_REFLECT=shadows: the reflections' sun shadow trace's traversal is host ray queries too \
             (host rt reflect shadows lines count its binds)"
        );
    }
    if victory_shader::splice::reflect::rays_on() {
        tracing::warn!(
            program = victory_shader::splice::REFLECT_RAYS,
            "VICTORY_HOST_RT_REFLECT=rays-lane: the reflections' ray tracer's seven loops (both halves and the far \
             loop) are host ray queries too, the alpha test run per candidate (host rt reflect rays lines count its \
             binds, and its dispatches and rays per half); the reflections' stand-in steps aside in a picture whose \
             dispatches of it were given every view"
        );
    }
    if !victory_shader::splice::reflect_shadows_on()
        && !victory_shader::splice::reflect::rays_on()
        && std::env::var("VICTORY_HOST_RT_REFLECT").is_ok()
    {
        tracing::warn!(
            "VICTORY_HOST_RT_REFLECT is set but changes no translation: it names no `shadows` or `rays-lane`, or \
             VICTORY_HOST_RT is not `probes`"
        );
    }
    if let Ok(list) = std::env::var("VICTORY_SHADER_PATCH") {
        let listed = list.split(',').filter(|e| !e.trim().is_empty()).count();
        let read = victory_shader::native::diagnostic_patches().len();
        tracing::warn!(listed, read, "VICTORY_SHADER_PATCH: shader code patches on");
    }
    let allow = emit::wave32_allow();
    let hashes: Vec<String> = allow
        .hashes
        .iter()
        .map(|h| format!("{h:016x}{}", if allow.loops.contains(h) { ":loops" } else { "" }))
        .collect();
    tracing::info!(
        all = allow.all,
        hashes = %hashes.join(","),
        "VICTORY_WAVE32_ALLOW: wave64 programs given their own forms on 32-lane hosts"
    );
}

/// The device limits a translation depends on (the null view slot differs
/// by host GPU, the widest wave too).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeviceKey {
    /// `emit::host_max_wave` (0: not known).
    pub host_max_wave: u32,
    /// `emit::view_heap_limit`: the null slot (0: no limit).
    pub view_heap_limit: u32,
}

impl DeviceKey {
    /// The limits the translator holds now.
    pub fn current() -> Self {
        use victory_shader::emit;
        DeviceKey {
            host_max_wave: emit::host_max_wave(),
            view_heap_limit: emit::view_heap_limit(),
        }
    }
}

/// The runtime's translation cache key, including the current device
/// limits.
fn build() -> [u8; 32] {
    static BASE: OnceLock<[u8; 32]> = OnceLock::new();
    let base = BASE.get_or_init(|| {
        say_switches();
        base(key_mode())
    });
    // The view heap's null slot is part of the key (it differs by host
    // GPU): it must be picked before the key is read.
    crate::descriptor::host::probe_view_limit();
    let device = DeviceKey::current();
    static WRITTEN: std::sync::Once = std::sync::Once::new();
    WRITTEN.call_once(|| {
        if let Some(dir) = DIR.get()
            && std::env::var_os("VICTORY_SHADER_KEY_FILE").is_none_or(|v| v != "0")
        {
            write_key_file(dir, device);
        }
    });
    let key = device_key(base, device);
    // Once, beside the key `victory translate --fill-cache` prints (and
    // tools/warm.sh after it): the two differ where the fill missed.
    static SAID: std::sync::Once = std::sync::Once::new();
    SAID.call_once(|| {
        tracing::info!(
            key = %key_hex(&key),
            mode = key_mode().name(),
            host_max_wave = device.host_max_wave,
            view_heap_limit = device.view_heap_limit,
            "shader cache key (a fill made for this run printed the same)"
        )
    });
    key
}

/// A key as the runtime logs it and `--fill-cache` prints it.
fn key_hex(key: &[u8; 32]) -> String {
    blake3::Hash::from(*key).to_hex().to_string()
}

fn device_key(base: &[u8; 32], device: DeviceKey) -> [u8; 32] {
    let mut limits = [0; 8];
    limits[..4].copy_from_slice(&device.host_max_wave.to_le_bytes());
    limits[4..].copy_from_slice(&device.view_heap_limit.to_le_bytes());
    *blake3::keyed_hash(base, &limits).as_bytes()
}

/// The file in the cache folder that names what the runtime keyed on.
pub const KEY_FILE: &str = "device-key.txt";

/// What a run keyed its translations on beyond the container: written by
/// the runtime ([`KEY_FILE`]), read by `victory translate --fill-cache`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KeyFile {
    pub device: DeviceKey,
    /// [`KeyMode::name`].
    pub mode: String,
    pub build: String,
    pub version: u32,
    /// The switches of [`key_switches`] that were set, with their values.
    pub set: Vec<(String, String)>,
    /// Switches set to a value this file cannot hold (a line break, not
    /// UTF-8).
    pub unreadable: Vec<String>,
}

impl KeyFile {
    /// This process's: the device limits given, the rest as the runtime
    /// keys now.
    pub fn current(device: DeviceKey) -> Self {
        let mut set = Vec::new();
        let mut unreadable = Vec::new();
        for name in PARSED_SWITCHES.iter().chain(&SET_SWITCHES).chain(&SET_ONLY_SWITCHES) {
            let Some(value) = std::env::var_os(name) else { continue };
            match value.to_str() {
                Some(v) if !v.contains(['\n', '\r']) => set.push(((*name).to_owned(), v.to_owned())),
                _ => unreadable.push((*name).to_owned()),
            }
        }
        KeyFile {
            device,
            mode: key_mode().name().to_owned(),
            build: victory_shader::TRANSLATOR_BUILD.to_owned(),
            version: victory_shader::TRANSLATOR_VERSION,
            set,
            unreadable,
        }
    }

    pub fn to_text(&self) -> String {
        let mut text = String::from(
            "# VIctory shader cache: what the runtime keys translations on beyond the\n\
             # container, written when it first translates (victory translate --fill-cache\n\
             # reads it). VICTORY_SHADER_KEY_FILE=0: not written.\n",
        );
        text += &format!("host_max_wave {}\n", self.device.host_max_wave);
        text += &format!("view_heap_limit {}\n", self.device.view_heap_limit);
        text += &format!("key_mode {}\n", self.mode);
        text += &format!("translator_build {}\n", self.build);
        text += &format!("translator_version {}\n", self.version);
        for (name, value) in &self.set {
            text += &format!("set {name}={value}\n");
        }
        for name in &self.unreadable {
            text += &format!("unreadable {name}\n");
        }
        text
    }

    pub fn parse(text: &str) -> Option<Self> {
        let (mut wave, mut views) = (None, None);
        let mut file = KeyFile {
            device: DeviceKey {
                host_max_wave: 0,
                view_heap_limit: 0,
            },
            mode: KeyMode::Build.name().to_owned(),
            build: String::new(),
            version: 0,
            set: Vec::new(),
            unreadable: Vec::new(),
        };
        for line in text.lines().filter(|l| !l.starts_with('#') && !l.trim().is_empty()) {
            let (what, value) = line.split_once(' ')?;
            match what {
                "host_max_wave" => wave = Some(value.parse().ok()?),
                "view_heap_limit" => views = Some(value.parse().ok()?),
                "key_mode" => file.mode = value.to_owned(),
                "translator_build" => file.build = value.to_owned(),
                "translator_version" => file.version = value.parse().ok()?,
                "set" => {
                    let (name, value) = value.split_once('=')?;
                    file.set.push((name.to_owned(), value.to_owned()));
                }
                "unreadable" => file.unreadable.push(value.to_owned()),
                // A later runtime's line: left for that runtime's tool.
                _ => {}
            }
        }
        file.device = DeviceKey {
            host_max_wave: wave?,
            view_heap_limit: views?,
        };
        Some(file)
    }

    /// The file in `dir`, `None` if there is none.
    pub fn read(dir: &Path) -> anyhow::Result<Option<Self>> {
        let path = dir.join(KEY_FILE);
        match std::fs::read_to_string(&path) {
            Ok(text) => KeyFile::parse(&text)
                .map(Some)
                .ok_or_else(|| anyhow::anyhow!("{} does not read as a key file", path.display())),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(e) => Err(anyhow::anyhow!("reading {}: {e}", path.display())),
        }
    }

    /// The switches whose value differs between the file and `other`:
    /// name, the file's value, `other`'s (`None`: unset; an unreadable
    /// value always differs).
    pub fn differences(&self, other: &KeyFile) -> Vec<(String, Option<String>, Option<String>)> {
        let value = |f: &KeyFile, name: &str| {
            f.set.iter().find(|(n, _)| n == name).map(|(_, v)| v.clone())
        };
        let mut names: Vec<&str> = PARSED_SWITCHES
            .iter()
            .chain(&SET_SWITCHES)
            .chain(&SET_ONLY_SWITCHES)
            .copied()
            .collect();
        for (name, _) in self.set.iter().chain(&other.set) {
            if !names.contains(&name.as_str()) {
                names.push(name);
            }
        }
        names
            .into_iter()
            .filter_map(|name| {
                let (mine, theirs) = (value(self, name), value(other, name));
                let unreadable = |f: &KeyFile| f.unreadable.iter().any(|n| n == name);
                (mine != theirs || unreadable(self) || unreadable(other))
                    .then(|| (name.to_owned(), mine, theirs))
            })
            .collect()
    }
}

/// Writes [`KEY_FILE`] into the cache folder `dir`, unless it already says
/// the same.
fn write_key_file(dir: &Path, device: DeviceKey) {
    let text = KeyFile::current(device).to_text();
    let path = dir.join(KEY_FILE);
    if std::fs::read_to_string(&path).is_ok_and(|old| old == text) {
        return;
    }
    let tmp = dir.join(format!("{KEY_FILE}.tmp-{}", std::process::id()));
    let written = std::fs::write(&tmp, &text).and_then(|()| std::fs::rename(&tmp, &path));
    match written {
        Ok(()) => tracing::info!(
            path = %path.display(),
            host_max_wave = device.host_max_wave,
            view_heap_limit = device.view_heap_limit,
            "shader cache key written"
        ),
        Err(e) => {
            let _ = std::fs::remove_file(&tmp);
            tracing::warn!(path = %path.display(), error = %e, "shader cache key not written");
        }
    }
}

/// The translator for one container: `VICTORY_SHADER_PATCH`'s patches for
/// it applied.
fn translator(container: &[u8]) -> impl Fn(&[u8]) -> Result<HostShader, String> + use<> {
    use victory_shader::native;
    // Diagnostics, off unless set: `VICTORY_SHADER_PATCH=<hash>:<offset>:<clear>:<set>,...`
    // changes words of the code of the containers with that hash (as logged)
    // before translation (`native::diagnostic_patches`). The key includes
    // the variable, so patched and unpatched translations do not mix.
    let patches = if native::diagnostic_patches().is_empty() {
        Vec::new()
    } else {
        let hash = blake3::hash(container).to_hex()[..16].to_owned();
        let patches = native::diagnostic_patches_for(&hash);
        if !patches.is_empty() {
            tracing::info!(%hash, ?patches, "VICTORY_SHADER_PATCH: shader code patched");
        }
        patches
    };
    move |c: &[u8]| victory_shader::emit::translate_patched(c, &patches).map_err(|e| e.to_string())
}

/// The translation of a console shader container, from the cache when
/// there is one.
pub(crate) fn host_shader(container: &[u8]) -> Result<HostShader, String> {
    let translate = translator(container);
    let Some(cache) = CACHE.get() else {
        return translate(container);
    };
    let policy = Policy {
        mode: key_mode(),
        build: victory_shader::TRANSLATOR_BUILD,
        failures: failures_used(),
        verify: verify_at_runtime(),
        replace: false,
    };
    let done = cached(cache, &build(), policy, container, translate);
    match done.outcome {
        Outcome::Hit | Outcome::OtherBuild => {
            HITS.fetch_add(1, Ordering::Relaxed);
            if done.result.is_err() {
                FAILURE_HITS.fetch_add(1, Ordering::Relaxed);
            }
            if done.outcome == Outcome::OtherBuild && OTHER_BUILD.fetch_add(1, Ordering::Relaxed) == 0 {
                tracing::warn!(
                    "VICTORY_SHADER_CACHE_KEY=output: shaders another translator build cached are used unchecked; \
                     `victory translate --fill-cache` checks them"
                );
            }
        }
        Outcome::Stored
        | Outcome::Checked
        | Outcome::Retried
        | Outcome::Replaced
        | Outcome::Changed => {
            MISSES.fetch_add(1, Ordering::Relaxed);
            if done.outcome == Outcome::Changed {
                static SAID: std::sync::Once = std::sync::Once::new();
                SAID.call_once(|| {
                    tracing::warn!(
                        version = victory_shader::TRANSLATOR_VERSION,
                        "VICTORY_SHADER_CACHE_VERIFY: a cached shader of this TRANSLATOR_VERSION translates \
                         to other bytes in this build; this build's translation used, the entry kept \
                         (raise TRANSLATOR_VERSION with changes that alter output)"
                    )
                });
            }
        }
    }
    if let Err(e) = &done.stored {
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| tracing::warn!(error = %e, "shader cache entry not written"));
    }
    done.result
}

/// Fills a cache folder ahead of a run, as the runtime would fill it on a
/// device with the given limits (`victory translate --fill-cache`).
pub struct Filler {
    cache: Cache,
    key: [u8; 32],
    failures: bool,
    replace: bool,
}

impl Filler {
    /// Opens the cache in `dir` for `device`'s limits. It sets the
    /// translator's device limits for the whole process
    /// (`set_host_max_wave`, `set_view_heap_limit`), so it is for the
    /// offline tool only; no device is opened. The key mode and switches
    /// are this process's environment's. `replace_changed`: `output` mode
    /// entries another build made that translate to other bytes here are
    /// replaced ([`Outcome::Replaced`]), else kept ([`Outcome::Changed`]).
    pub fn open(dir: &Path, device: DeviceKey, replace_changed: bool) -> anyhow::Result<Self> {
        victory_shader::emit::set_host_max_wave(device.host_max_wave);
        victory_shader::emit::set_view_heap_limit(device.view_heap_limit);
        // As the runtime sets it (`descriptor::host::probe_view_limit`):
        // an entry keyed with the switch holds the marks.
        victory_shader::emit::set_texture_feedback(crate::descriptor::host::texture_feedback_switch());
        say_switches();
        Ok(Filler {
            cache: Cache::open(dir)?,
            key: device_key(&base(key_mode()), device),
            failures: failures_used(),
            replace: replace_changed,
        })
    }

    /// The key it fills under, as the runtime logs its own ("shader cache
    /// key").
    pub fn key_hex(&self) -> String {
        key_hex(&self.key)
    }

    /// Makes sure `container` has an entry this build made or checked.
    pub fn fill(&self, container: &[u8]) -> Filled {
        let policy = Policy {
            mode: key_mode(),
            build: victory_shader::TRANSLATOR_BUILD,
            failures: self.failures,
            verify: true,
            replace: self.replace,
        };
        let done = cached(&self.cache, &self.key, policy, container, translator(container));
        Filled {
            outcome: done.outcome,
            error: done.result.err(),
            stored: done.stored,
        }
    }
}

/// What [`Filler::fill`] did with a container.
#[derive(Debug)]
pub struct Filled {
    pub outcome: Outcome,
    /// The container does not translate: why.
    pub error: Option<String>,
    /// Bytes written (0: nothing written), or why the entry could not be.
    pub stored: Result<u64, String>,
}

/// Finds translations in a cache folder as a runtime would, translating
/// and writing nothing (`victory prebuild --check`).
pub struct Lookup {
    cache: Cache,
    key: [u8; 32],
    mode: KeyMode,
    build: String,
    failures: bool,
    verify: bool,
}

impl Lookup {
    /// Opens the cache in `dir`, which must exist, for `device`'s limits,
    /// keyed as the runtime that wrote `runtime` (its key file) keys: by
    /// that file's key mode and translator build or version, which need
    /// not be this build's; with no file, as this build. The switches in
    /// the key are this process's environment's, as at runtime. Like
    /// [`Filler::open`] it sets the translator's device limits for the
    /// whole process, so it is for offline tools only; no device is opened.
    pub fn open(dir: &Path, device: DeviceKey, runtime: Option<&KeyFile>) -> anyhow::Result<Self> {
        anyhow::ensure!(dir.is_dir(), "no shader cache at {}", dir.display());
        victory_shader::emit::set_host_max_wave(device.host_max_wave);
        victory_shader::emit::set_view_heap_limit(device.view_heap_limit);
        let (mode, build, version) = match runtime {
            Some(file) => (
                KeyMode::parse(Some(&file.mode))
                    .ok_or_else(|| anyhow::anyhow!("the key file's key mode {:?} is not known here", file.mode))?,
                file.build.clone(),
                file.version,
            ),
            None => (
                key_mode(),
                victory_shader::TRANSLATOR_BUILD.to_owned(),
                victory_shader::TRANSLATOR_VERSION,
            ),
        };
        Ok(Lookup {
            cache: Cache::open(dir)?,
            key: device_key(&base_for(mode, &build, version), device),
            mode,
            build,
            failures: failures_used(),
            verify: verify_at_runtime(),
        })
    }

    /// The entry the runtime would take for `container` as it is, and
    /// whether this lookup's build made or checked it ([`Outcome::Hit`])
    /// or only others did ([`Outcome::OtherBuild`]); `None` where the
    /// runtime would translate it: no entry, one that does not read back,
    /// or one it would check or try again.
    pub fn find(&self, container: &[u8]) -> Option<(Outcome, Result<HostShader, String>)> {
        let policy = Policy {
            mode: self.mode,
            build: &self.build,
            failures: self.failures,
            verify: self.verify,
            replace: false,
        };
        let (_, _, entry) = read_entry(&self.cache, &self.key, container);
        let entry = entry?;
        Some((used_as_is(&entry, policy)?, entry.result()))
    }

    /// Stores `result` for `container` as the runtime this lookup is keyed
    /// for would (tests elsewhere in the crate).
    #[cfg(test)]
    pub(crate) fn store(&self, container: &[u8], result: Result<HostShader, String>) {
        let policy = Policy {
            mode: self.mode,
            build: &self.build,
            failures: true,
            verify: false,
            replace: false,
        };
        cached(&self.cache, &self.key, policy, container, |_| result.clone());
    }
}

/// What a lookup found and did.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Outcome {
    /// An entry this build made or checked (or any entry in `build` mode).
    Hit,
    /// `output` mode: an entry only other builds made, used unchecked.
    OtherBuild,
    /// No usable entry: translated and stored.
    Stored,
    /// Another build's entry, translated again to the same bytes: this
    /// build added to it.
    Checked,
    /// A failure entry tried again that now translates, or fails another
    /// way: replaced.
    Retried,
    /// `output` mode: another build's translation that translates to other
    /// bytes here, so the version rule was broken: replaced (a fill told
    /// to).
    Replaced,
    /// As `Replaced`, but the entry is kept; the result is this build's
    /// translation, not stored.
    Changed,
}

/// How [`cached`] treats what it finds.
#[derive(Debug, Clone, Copy)]
struct Policy<'a> {
    mode: KeyMode,
    /// This translator build.
    build: &'a str,
    /// Failure entries are used.
    failures: bool,
    /// `output` mode: other builds' entries are checked, not used.
    verify: bool,
    /// `output` mode: another build's translation that this build
    /// translates to other bytes is replaced, else kept.
    replace: bool,
}

struct Done {
    result: Result<HostShader, String>,
    outcome: Outcome,
    stored: Result<u64, String>,
}

/// The cache entry: the builds known to emit it, then the translation or
/// why there is none.
const ENTRY: &[u8; 4] = b"VSE1";
/// Builds kept per entry, the latest.
const MAX_BUILDS: usize = 8;
const ID: &str = "shader.dxil";
/// 2: entries hold the builds and failures (`ENTRY`).
const VERSION: u32 = 2;

struct Entry {
    builds: Vec<String>,
    failed: bool,
    /// The encoded translation, or the failure's message.
    payload: Vec<u8>,
    shader: Option<HostShader>,
}

impl Entry {
    fn result(&self) -> Result<HostShader, String> {
        match &self.shader {
            Some(s) => Ok(s.clone()),
            None => Err(String::from_utf8_lossy(&self.payload).into_owned()),
        }
    }
}

fn encode_entry(builds: &[String], failed: bool, payload: &[u8]) -> Vec<u8> {
    let mut out = ENTRY.to_vec();
    out.push(u8::from(failed));
    out.extend((builds.len() as u32).to_le_bytes());
    for b in builds {
        out.extend((b.len() as u32).to_le_bytes());
        out.extend(b.as_bytes());
    }
    out.extend((payload.len() as u32).to_le_bytes());
    out.extend(payload);
    out
}

fn decode_entry(bytes: &[u8]) -> Option<Entry> {
    let mut r = bytes.strip_prefix(ENTRY)?;
    let mut take = |n: usize| {
        let (head, rest) = r.split_at_checked(n)?;
        r = rest;
        Some(head)
    };
    let failed = match take(1)? {
        [0] => false,
        [1] => true,
        _ => return None,
    };
    let word = |b: &[u8]| u32::from_le_bytes(b.try_into().expect("4 bytes")) as usize;
    let n = word(take(4)?);
    let mut builds = Vec::with_capacity(n.min(MAX_BUILDS));
    for _ in 0..n {
        let len = word(take(4)?);
        builds.push(String::from_utf8(take(len)?.to_vec()).ok()?);
    }
    let len = word(take(4)?);
    let payload = take(len)?.to_vec();
    if !r.is_empty() {
        return None;
    }
    let shader = if failed { None } else { Some(decode(&payload)?) };
    Some(Entry {
        builds,
        failed,
        payload,
        shader,
    })
}

/// The entry of `container` under `key`: its cache key, its file, and the
/// entry if one reads back.
fn read_entry(cache: &Cache, key: &[u8; 32], container: &[u8]) -> (CacheKey, PathBuf, Option<Entry>) {
    let entry_key = CacheKey::of(ID, VERSION, &[&key[..], container].concat());
    let path = cache.path_for(&entry_key);
    let entry = std::fs::read(&path).ok().and_then(|bytes| {
        let entry = decode_entry(&bytes);
        if entry.is_none() {
            tracing::debug!(path = %path.display(), "unreadable shader cache entry; translating again");
        }
        entry
    });
    (entry_key, path, entry)
}

/// Whether `policy` takes the entry `e` as it is: [`Outcome::Hit`] or
/// [`Outcome::OtherBuild`]; `None` if the container is translated again.
fn used_as_is(e: &Entry, policy: Policy<'_>) -> Option<Outcome> {
    let checked = policy.mode == KeyMode::Build || e.builds.iter().any(|b| b == policy.build);
    // A failure entry is used only by builds that made or checked it:
    // a fix under the same `output` version shows at once.
    let retry = e.failed && (!policy.failures || !checked);
    (!retry && (checked || !policy.verify)).then_some(if checked { Outcome::Hit } else { Outcome::OtherBuild })
}

fn cached(
    cache: &Cache,
    key: &[u8; 32],
    policy: Policy<'_>,
    container: &[u8],
    translate: impl Fn(&[u8]) -> Result<HostShader, String>,
) -> Done {
    let (entry_key, path, old) = read_entry(cache, key, container);
    if let Some(e) = &old
        && let Some(outcome) = used_as_is(e, policy)
    {
        tracing::debug!(
            path = %path.display(),
            failed = e.failed,
            checked = outcome == Outcome::Hit,
            "shader from the cache"
        );
        return Done {
            result: e.result(),
            outcome,
            stored: Ok(0),
        };
    }
    let result = translate(container);
    let (failed, payload) = match &result {
        Ok(s) => (false, encode(s)),
        Err(m) => (true, m.as_bytes().to_vec()),
    };
    let (builds, outcome) = match old {
        Some(e) if e.failed == failed && e.payload == payload => {
            if e.builds.iter().any(|b| b == policy.build) {
                // A failure tried again that failed the same way.
                return Done {
                    result,
                    outcome: Outcome::Checked,
                    stored: Ok(0),
                };
            }
            let mut builds = e.builds;
            builds.push(policy.build.to_owned());
            let extra = builds.len().saturating_sub(MAX_BUILDS);
            builds.drain(..extra);
            (builds, Outcome::Checked)
        }
        Some(e) if e.failed => (vec![policy.build.to_owned()], Outcome::Retried),
        Some(_) if !policy.replace => {
            tracing::debug!(path = %path.display(), "shader translates to other bytes; entry kept");
            return Done {
                result,
                outcome: Outcome::Changed,
                stored: Ok(0),
            };
        }
        Some(_) => (vec![policy.build.to_owned()], Outcome::Replaced),
        None => (vec![policy.build.to_owned()], Outcome::Stored),
    };
    let bytes = encode_entry(&builds, failed, &payload);
    let stored = cache
        .put(&entry_key, &bytes)
        .map(|_| bytes.len() as u64)
        .map_err(|e| format!("{e:#}"));
    tracing::debug!(path = %path.display(), failed, ?outcome, "shader translated and cached");
    Done {
        result,
        outcome,
        stored,
    }
}

const MAGIC: &[u8; 4] = b"VSH1";
const STAGES: [HwStage; 8] = [
    HwStage::Ls,
    HwStage::Hs,
    HwStage::Es,
    HwStage::Gs,
    HwStage::Vs,
    HwStage::Ps,
    HwStage::Ms,
    HwStage::Cs,
];

fn root_code(r: RootType) -> u32 {
    match r {
        RootType::Constants => 0,
        RootType::Descriptor => 1,
        RootType::Table => 2,
        RootType::ImmediateSampler => 3,
        RootType::ResourceHeap => 4,
        RootType::SamplerHeap => 5,
        RootType::Other(x) => 6 + x,
    }
}

fn root_type(code: u32) -> RootType {
    match code {
        0 => RootType::Constants,
        1 => RootType::Descriptor,
        2 => RootType::Table,
        3 => RootType::ImmediateSampler,
        4 => RootType::ResourceHeap,
        5 => RootType::SamplerHeap,
        x => RootType::Other(x - 6),
    }
}

/// Little-endian words and length-prefixed lists.
fn encode(s: &HostShader) -> Vec<u8> {
    let mut out = MAGIC.to_vec();
    let word = |out: &mut Vec<u8>, v: u32| out.extend(v.to_le_bytes());
    let stage = STAGES.iter().position(|&x| x == s.stage).unwrap_or(0) as u32;
    word(&mut out, stage);
    word(&mut out, s.dxil.len() as u32);
    out.extend(&s.dxil);
    word(&mut out, s.user_data.len() as u32);
    for u in &s.user_data {
        for v in [u.index, u32::from(u.slot), root_code(u.root), u.dword] {
            word(&mut out, v);
        }
    }
    word(&mut out, s.samplers.len() as u32);
    for sampler in &s.samplers {
        for &v in sampler {
            word(&mut out, v);
        }
    }
    word(&mut out, s.static_samplers.len() as u32);
    for t in &s.static_samplers {
        let [u, v, w] = t.address;
        let words = [
            t.filter,
            u,
            v,
            w,
            t.mip_lod_bias.to_bits(),
            t.max_anisotropy,
            t.comparison,
            t.border,
            t.min_lod.to_bits(),
            t.max_lod.to_bits(),
        ];
        for v in words {
            word(&mut out, v);
        }
    }
    for slots in [&s.root_cbvs, &s.root_srvs, &s.root_uavs] {
        word(&mut out, slots.len() as u32);
        out.extend(slots);
    }
    word(&mut out, s.root_indexed_views.len() as u32);
    for view in &s.root_indexed_views {
        for value in [
            u32::from(view.table_slot),
            u32::from(view.constant_slot),
            view.constant_dword,
            view.byte_offset,
            u32::from(view.shift),
        ] {
            word(&mut out, value);
        }
    }
    out
}

fn decode(bytes: &[u8]) -> Option<HostShader> {
    struct Reader<'a>(&'a [u8]);
    impl<'a> Reader<'a> {
        fn take(&mut self, n: usize) -> Option<&'a [u8]> {
            let (head, rest) = self.0.split_at_checked(n)?;
            self.0 = rest;
            Some(head)
        }
        fn word(&mut self) -> Option<u32> {
            Some(u32::from_le_bytes(self.take(4)?.try_into().ok()?))
        }
        fn list(&mut self) -> Option<Vec<u8>> {
            let n = self.word()? as usize;
            Some(self.take(n)?.to_vec())
        }
    }
    let mut r = Reader(bytes);
    if r.take(4)? != MAGIC {
        return None;
    }
    let stage = *STAGES.get(r.word()? as usize)?;
    let dxil = r.list()?;
    let n = r.word()? as usize;
    let mut user_data = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        user_data.push(UserData {
            index: r.word()?,
            slot: u8::try_from(r.word()?).ok()?,
            root: root_type(r.word()?),
            dword: r.word()?,
        });
    }
    let n = r.word()? as usize;
    let mut samplers = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        samplers.push([r.word()?, r.word()?, r.word()?, r.word()?]);
    }
    let n = r.word()? as usize;
    let mut static_samplers = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        static_samplers.push(StaticSampler {
            filter: r.word()?,
            address: [r.word()?, r.word()?, r.word()?],
            mip_lod_bias: f32::from_bits(r.word()?),
            max_anisotropy: r.word()?,
            comparison: r.word()?,
            border: r.word()?,
            min_lod: f32::from_bits(r.word()?),
            max_lod: f32::from_bits(r.word()?),
        });
    }
    let root_cbvs = r.list()?;
    let root_srvs = r.list()?;
    let root_uavs = r.list()?;
    let n = r.word()? as usize;
    let mut root_indexed_views = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        root_indexed_views.push(RootIndexedView {
            table_slot: u8::try_from(r.word()?).ok()?,
            constant_slot: u8::try_from(r.word()?).ok()?,
            constant_dword: r.word()?,
            byte_offset: r.word()?,
            shift: u8::try_from(r.word()?).ok().filter(|&s| s < 32)?,
        });
    }
    r.0.is_empty().then_some(HostShader {
        stage,
        dxil,
        user_data,
        samplers,
        static_samplers,
        root_cbvs,
        root_srvs,
        root_uavs,
        root_indexed_views,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn shader() -> HostShader {
        HostShader {
            stage: HwStage::Ps,
            dxil: b"DXBC and the rest".to_vec(),
            user_data: vec![UserData {
                index: 8,
                slot: 1,
                root: RootType::Table,
                dword: 0,
            }],
            samplers: vec![[0x400, 0xc0_0000, 0x18f0_0000, 0]],
            static_samplers: vec![StaticSampler::from_words([
                0x400,
                0xc0_0000,
                0x18f0_0000,
                0,
            ])],
            root_cbvs: vec![2],
            root_srvs: vec![0, 3],
            root_uavs: vec![1],
            root_indexed_views: vec![RootIndexedView {
                table_slot: 1,
                constant_slot: 2,
                constant_dword: 3,
                byte_offset: 32,
                shift: 5,
            }],
        }
    }

    const RUN: Policy<'static> = Policy {
        mode: KeyMode::Build,
        build: "build a",
        failures: true,
        verify: false,
        replace: false,
    };
    const FILL: Policy<'static> = Policy { verify: true, ..RUN };
    const DEVICE: DeviceKey = DeviceKey {
        host_max_wave: 32,
        view_heap_limit: 999_999,
    };

    fn counted<'a>(
        runs: &'a AtomicU64,
        result: Result<HostShader, String>,
    ) -> impl Fn(&[u8]) -> Result<HostShader, String> + 'a {
        move |_| {
            runs.fetch_add(1, Ordering::Relaxed);
            result.clone()
        }
    }

    #[test]
    fn translations_come_back_from_the_cache() {
        let dir = tempfile::tempdir().unwrap();
        let cache = Cache::open(dir.path()).unwrap();
        let base = [7u8; 32];
        let build = device_key(&base, DEVICE);
        let container = b"a console container".as_slice();
        let runs = AtomicU64::new(0);
        let translate = counted(&runs, Ok(shader()));
        let done = cached(&cache, &build, RUN, container, &translate);
        assert_eq!((done.result, done.outcome), (Ok(shader()), Outcome::Stored));
        let done = cached(&cache, &build, RUN, container, &translate);
        assert_eq!((done.result, done.outcome), (Ok(shader()), Outcome::Hit));
        assert_eq!(runs.load(Ordering::Relaxed), 1, "the second came from disk");

        // Different translator code or device limits translate again.
        for other in [
            device_key(&[8; 32], DEVICE),
            device_key(&base, DeviceKey { host_max_wave: 64, ..DEVICE }),
            device_key(&base, DeviceKey { view_heap_limit: 0, ..DEVICE }),
        ] {
            let done = cached(&cache, &other, RUN, container, &translate);
            assert_eq!((done.result, done.outcome), (Ok(shader()), Outcome::Stored));
        }
        assert_eq!(runs.load(Ordering::Relaxed), 4);

        // A damaged entry is a miss, translated and stored again.
        for e in walk(dir.path()) {
            std::fs::write(e, b"VSE1 broken").unwrap();
        }
        assert_eq!(cached(&cache, &build, RUN, container, &translate).outcome, Outcome::Stored);
        assert_eq!(runs.load(Ordering::Relaxed), 5);
        assert_eq!(cached(&cache, &build, RUN, container, &translate).outcome, Outcome::Hit);
        assert_eq!(runs.load(Ordering::Relaxed), 5);
    }

    #[test]
    fn a_filled_entry_is_a_runtime_hit() {
        let dir = tempfile::tempdir().unwrap();
        let cache = Cache::open(dir.path()).unwrap();
        let key = device_key(&base(KeyMode::Build), DEVICE);
        let runs = AtomicU64::new(0);
        let translate = counted(&runs, Ok(shader()));
        for (policy, outcome) in [(FILL, Outcome::Stored), (FILL, Outcome::Hit), (RUN, Outcome::Hit)] {
            let done = cached(&cache, &key, policy, b"container", &translate);
            assert_eq!((done.result, done.outcome), (Ok(shader()), outcome));
        }
        assert_eq!(runs.load(Ordering::Relaxed), 1);
        // Another device's run does not find it.
        let other = device_key(&base(KeyMode::Build), DeviceKey { host_max_wave: 64, ..DEVICE });
        assert_eq!(cached(&cache, &other, RUN, b"container", &translate).outcome, Outcome::Stored);
        assert_eq!(runs.load(Ordering::Relaxed), 2);
    }

    #[test]
    fn the_filler_keys_as_the_runtime_does() {
        // The process's device limits as the tests leave them (no device):
        // setting them changes nothing for other tests.
        let none = DeviceKey::current();
        let dir = tempfile::tempdir().unwrap();
        let filler = Filler::open(dir.path(), none, false).unwrap();
        let filled = filler.fill(b"not a shader container");
        assert_eq!(filled.outcome, Outcome::Stored);
        assert!(filled.error.is_some());
        assert!(matches!(filled.stored, Ok(n) if n > 0));
        let again = filler.fill(b"not a shader container");
        assert_eq!((again.outcome, &again.error), (Outcome::Hit, &filled.error));
        assert_eq!(again.stored, Ok(0));
        // What `host_shader` reads for this device.
        let cache = Cache::open(dir.path()).unwrap();
        let key = device_key(&base(key_mode()), none);
        let policy = Policy {
            build: victory_shader::TRANSLATOR_BUILD,
            failures: failures_used(),
            ..RUN
        };
        let done = cached(&cache, &key, policy, b"not a shader container", |_| -> Result<HostShader, String> {
            panic!("filled, so not translated")
        });
        assert_eq!((done.outcome, done.result.err()), (Outcome::Hit, filled.error));
    }

    /// A lookup keyed by a runtime's key file finds what that runtime's
    /// build stored, translation or failure, and nothing of other builds,
    /// devices or containers; it writes nothing.
    #[test]
    fn lookups_find_what_the_runtime_stored() {
        // As the tests leave the device limits: nothing changes for others.
        let device = DeviceKey::current();
        let dir = tempfile::tempdir().unwrap();
        let cache = Cache::open(dir.path()).unwrap();
        let file = |mode: KeyMode, build: &str| KeyFile {
            mode: mode.name().to_owned(),
            build: build.to_owned(),
            ..KeyFile::current(device)
        };
        let a = file(KeyMode::Build, "build a");
        let key = device_key(&base_for(KeyMode::Build, "build a", a.version), device);
        let runs = AtomicU64::new(0);
        cached(&cache, &key, RUN, b"looked up", counted(&runs, Ok(shader())));
        cached(&cache, &key, RUN, b"looked up, fails", counted(&runs, Err("unsupported".to_owned())));
        let files = walk(dir.path()).len();
        let lookup = Lookup::open(dir.path(), device, Some(&a)).unwrap();
        assert_eq!(lookup.find(b"looked up"), Some((Outcome::Hit, Ok(shader()))));
        assert_eq!(
            lookup.find(b"looked up, fails"),
            Some((Outcome::Hit, Err("unsupported".to_owned())))
        );
        assert_eq!(lookup.find(b"never stored"), None);
        // Another build, or another device, has none of them.
        let b = Lookup::open(dir.path(), device, Some(&file(KeyMode::Build, "build b"))).unwrap();
        assert_eq!(b.find(b"looked up"), None);
        // Keyed for another device by hand: opened for it, the lookup would
        // set the process's device limits to its own for every other test.
        let wide = DeviceKey {
            host_max_wave: device.host_max_wave + 32,
            ..device
        };
        let mut lookup = Lookup::open(dir.path(), device, Some(&a)).unwrap();
        lookup.key = device_key(&base_for(KeyMode::Build, "build a", a.version), wide);
        assert_eq!(lookup.find(b"looked up"), None);
        // `output` mode: another build's translation is used unchecked, its
        // failure is tried again.
        let out = file(KeyMode::Output, "build b");
        let key = device_key(&base_for(KeyMode::Output, "", out.version), device);
        let policy = Policy {
            mode: KeyMode::Output,
            ..RUN
        };
        cached(&cache, &key, policy, b"output", counted(&runs, Ok(shader())));
        cached(&cache, &key, policy, b"output, fails", counted(&runs, Err("unsupported".to_owned())));
        let lookup = Lookup::open(dir.path(), device, Some(&out)).unwrap();
        assert_eq!(lookup.find(b"output"), Some((Outcome::OtherBuild, Ok(shader()))));
        assert_eq!(lookup.find(b"output, fails"), None);
        let lookup = Lookup::open(dir.path(), device, Some(&file(KeyMode::Output, "build a"))).unwrap();
        assert_eq!(lookup.find(b"output, fails").map(|f| f.0), Some(Outcome::Hit));
        assert_eq!(walk(dir.path()).len(), files + 2, "lookups wrote nothing");
        // No folder, or a key mode not known here: no lookup.
        assert!(Lookup::open(&dir.path().join("none"), device, Some(&a)).is_err());
        let unknown = KeyFile {
            mode: "other".to_owned(),
            ..a.clone()
        };
        assert!(Lookup::open(dir.path(), device, Some(&unknown)).is_err());
        // Without a key file: keyed as this build.
        assert!(Lookup::open(dir.path(), device, None).unwrap().find(b"looked up").is_none());
    }

    #[test]
    fn failures_are_stored_and_not_tried_again() {
        let dir = tempfile::tempdir().unwrap();
        let cache = Cache::open(dir.path()).unwrap();
        let key = device_key(&[1; 32], DEVICE);
        let runs = AtomicU64::new(0);
        let fail = counted(&runs, Err("unsupported".to_owned()));
        let done = cached(&cache, &key, RUN, b"c", &fail);
        assert_eq!((done.result, done.outcome), (Err("unsupported".to_owned()), Outcome::Stored));
        for policy in [RUN, FILL] {
            let done = cached(&cache, &key, policy, b"c", &fail);
            assert_eq!((done.result, done.outcome), (Err("unsupported".to_owned()), Outcome::Hit));
        }
        assert_eq!(runs.load(Ordering::Relaxed), 1);
        // Keyed like a translation: another device tries.
        let other = device_key(&[1; 32], DeviceKey { view_heap_limit: 5, ..DEVICE });
        assert_eq!(cached(&cache, &other, RUN, b"c", &fail).outcome, Outcome::Stored);
        assert_eq!(runs.load(Ordering::Relaxed), 2);

        // VICTORY_SHADER_CACHE_FAILURES=0: tried again; the same failure
        // leaves the entry, a translation replaces it.
        let retry = Policy { failures: false, ..RUN };
        let done = cached(&cache, &key, retry, b"c", &fail);
        assert_eq!((done.outcome, done.stored), (Outcome::Checked, Ok(0)));
        assert_eq!(runs.load(Ordering::Relaxed), 3);
        let works = counted(&runs, Ok(shader()));
        let done = cached(&cache, &key, retry, b"c", &works);
        assert_eq!((done.result, done.outcome), (Ok(shader()), Outcome::Retried));
        let done = cached(&cache, &key, RUN, b"c", &fail);
        assert_eq!((done.result, done.outcome), (Ok(shader()), Outcome::Hit));
        assert_eq!(runs.load(Ordering::Relaxed), 4);
    }

    #[test]
    fn output_keys_keep_entries_across_builds_with_the_same_output() {
        let dir = tempfile::tempdir().unwrap();
        let cache = Cache::open(dir.path()).unwrap();
        let key = device_key(&base(KeyMode::Output), DEVICE);
        let a = Policy { mode: KeyMode::Output, ..RUN };
        let b = Policy { build: "build b", ..a };
        let c = Policy { build: "build c", ..a };
        let runs = AtomicU64::new(0);
        let same = counted(&runs, Ok(shader()));
        let mut changed_shader = shader();
        changed_shader.dxil.push(0);
        let changed = counted(&runs, Ok(changed_shader.clone()));

        assert_eq!(cached(&cache, &key, a, b"c", &same).outcome, Outcome::Stored);
        // Another build at runtime: used unchecked.
        let done = cached(&cache, &key, b, b"c", &changed);
        assert_eq!((done.result, done.outcome), (Ok(shader()), Outcome::OtherBuild));
        assert_eq!(runs.load(Ordering::Relaxed), 1);
        // Checked (a fill, or VICTORY_SHADER_CACHE_VERIFY=1): the same
        // bytes keep the entry for both builds.
        let done = cached(&cache, &key, Policy { verify: true, ..b }, b"c", &same);
        assert_eq!((done.result, done.outcome), (Ok(shader()), Outcome::Checked));
        assert_eq!(runs.load(Ordering::Relaxed), 2);
        for p in [a, b, Policy { verify: true, ..a }, Policy { verify: true, ..b }] {
            assert_eq!(cached(&cache, &key, p, b"c", &same).outcome, Outcome::Hit);
        }
        assert_eq!(runs.load(Ordering::Relaxed), 2);
        let entry = decode_entry(&std::fs::read(&walk(dir.path())[0]).unwrap()).unwrap();
        assert_eq!(entry.builds, ["build a", "build b"]);
        // Other bytes under the same version: checked at runtime or by a
        // fill not told to replace, the entry is kept and the build uses
        // its own translation.
        for _ in 0..2 {
            let done = cached(&cache, &key, Policy { verify: true, ..c }, b"c", &changed);
            assert_eq!(
                (done.result, done.outcome, done.stored),
                (Ok(changed_shader.clone()), Outcome::Changed, Ok(0))
            );
        }
        assert_eq!(runs.load(Ordering::Relaxed), 4);
        let entry = decode_entry(&std::fs::read(&walk(dir.path())[0]).unwrap()).unwrap();
        assert_eq!(entry.builds, ["build a", "build b"]);
        assert_eq!(entry.shader, Some(shader()));
        // Told to replace (`--accept-changed-output`): for that build alone.
        let replace = Policy { verify: true, replace: true, ..c };
        let done = cached(&cache, &key, replace, b"c", &changed);
        assert_eq!((done.result, done.outcome), (Ok(changed_shader.clone()), Outcome::Replaced));
        assert_eq!(cached(&cache, &key, c, b"c", &same).outcome, Outcome::Hit);
        assert_eq!(cached(&cache, &key, a, b"c", &same).outcome, Outcome::OtherBuild);
        assert_eq!(runs.load(Ordering::Relaxed), 5);
        // The build keys differ from the output keys.
        assert_ne!(device_key(&base(KeyMode::Build), DEVICE), key);
    }

    #[test]
    fn output_keys_try_other_builds_failures_again() {
        let dir = tempfile::tempdir().unwrap();
        let cache = Cache::open(dir.path()).unwrap();
        let key = device_key(&base(KeyMode::Output), DEVICE);
        let a = Policy { mode: KeyMode::Output, ..RUN };
        let b = Policy { build: "build b", ..a };
        let c = Policy { build: "build c", ..a };
        let runs = AtomicU64::new(0);
        let fail = counted(&runs, Err("unsupported".to_owned()));
        let works = counted(&runs, Ok(shader()));
        assert_eq!(cached(&cache, &key, a, b"c", &fail).outcome, Outcome::Stored);
        assert_eq!(cached(&cache, &key, a, b"c", &fail).outcome, Outcome::Hit);
        assert_eq!(runs.load(Ordering::Relaxed), 1);
        // Another build at runtime, unverified: tried again. The same
        // failure adds it to the entry, so it is not tried again after.
        let done = cached(&cache, &key, b, b"c", &fail);
        assert_eq!((done.result, done.outcome), (Err("unsupported".to_owned()), Outcome::Checked));
        assert!(matches!(done.stored, Ok(n) if n > 0));
        assert_eq!(cached(&cache, &key, b, b"c", &fail).outcome, Outcome::Hit);
        assert_eq!(runs.load(Ordering::Relaxed), 2);
        // A build that fixed it translates it at runtime, unverified.
        let done = cached(&cache, &key, c, b"c", &works);
        assert_eq!((done.result, done.outcome), (Ok(shader()), Outcome::Retried));
        assert_eq!(cached(&cache, &key, c, b"c", &fail).outcome, Outcome::Hit);
        assert_eq!(runs.load(Ordering::Relaxed), 3);
        // Builds without the fix use that translation as other builds'.
        let done = cached(&cache, &key, a, b"c", &fail);
        assert_eq!((done.result, done.outcome), (Ok(shader()), Outcome::OtherBuild));
        assert_eq!(runs.load(Ordering::Relaxed), 3);
    }

    #[test]
    fn entries_keep_the_latest_builds() {
        let dir = tempfile::tempdir().unwrap();
        let cache = Cache::open(dir.path()).unwrap();
        let key = [3; 32];
        let builds: Vec<String> = (0..MAX_BUILDS + 3).map(|n| format!("build {n}")).collect();
        let runs = AtomicU64::new(0);
        let same = counted(&runs, Ok(shader()));
        for build in &builds {
            let p = Policy {
                mode: KeyMode::Output,
                build: build.as_str(),
                failures: true,
                verify: true,
                replace: false,
            };
            cached(&cache, &key, p, b"c", &same);
        }
        let entry = decode_entry(&std::fs::read(&walk(dir.path())[0]).unwrap()).unwrap();
        assert_eq!(entry.builds, builds[3..]);
    }

    #[test]
    fn the_runtime_writes_the_key_file_the_filler_reads() {
        let dir = tempfile::tempdir().unwrap();
        write_key_file(dir.path(), DEVICE);
        let file = KeyFile::read(dir.path()).unwrap().unwrap();
        assert_eq!(file, KeyFile::current(DEVICE));
        assert_eq!(file.build, victory_shader::TRANSLATOR_BUILD);
        assert!(file.differences(&KeyFile::current(DEVICE)).is_empty());
        // Written again for other limits, with no staging file left.
        let other = DeviceKey { host_max_wave: 64, ..DEVICE };
        write_key_file(dir.path(), other);
        assert_eq!(KeyFile::read(dir.path()).unwrap().unwrap().device, other);
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 1);
    }

    #[test]
    fn key_files_round_trip_and_name_their_differences() {
        let file = KeyFile {
            device: DEVICE,
            mode: "build".into(),
            build: "abc".into(),
            version: 1,
            set: vec![("VICTORY_WAVE_WIDE".into(), "last".into())],
            unreadable: vec!["VICTORY_SHADER_PATCH".into()],
        };
        assert_eq!(KeyFile::parse(&file.to_text()), Some(file.clone()));
        assert_eq!(KeyFile::parse("view_heap_limit 1\n"), None, "both limits are needed");
        let mut here = file.clone();
        here.unreadable.clear();
        here.set = vec![("VICTORY_GROUP_SYNC".into(), "1".into())];
        assert_eq!(
            file.differences(&here),
            [
                ("VICTORY_GROUP_SYNC".to_owned(), None, Some("1".to_owned())),
                ("VICTORY_WAVE_WIDE".to_owned(), Some("last".to_owned()), None),
                ("VICTORY_SHADER_PATCH".to_owned(), None, None),
            ]
        );
        assert!(here.differences(&here).is_empty());

        let dir = tempfile::tempdir().unwrap();
        assert_eq!(KeyFile::read(dir.path()).unwrap(), None);
        std::fs::write(dir.path().join(KEY_FILE), file.to_text()).unwrap();
        assert_eq!(KeyFile::read(dir.path()).unwrap(), Some(file));
        std::fs::write(dir.path().join(KEY_FILE), "nonsense").unwrap();
        assert!(KeyFile::read(dir.path()).is_err());
    }

    /// `VICTORY_TEXTURE_FEEDBACK` changes the translations, so the key
    /// holds it; unset, it is not hashed (the keys of runs without it are
    /// those from before it).
    #[test]
    fn texture_feedback_is_part_of_the_key() {
        const NAME: &str = "VICTORY_TEXTURE_FEEDBACK";
        assert!(key_switches().iter().any(|(name, _)| *name == NAME));
        for mode in [KeyMode::Build, KeyMode::Output] {
            let (build, version) = (victory_shader::TRANSLATOR_BUILD, victory_shader::TRANSLATOR_VERSION);
            let with = |v: Option<&str>| {
                base_with(mode, build, version, |name| if name == NAME { v.map(Into::into) } else { None })
            };
            let unset = with(None);
            assert_ne!(with(Some("1")), unset);
            assert_ne!(with(Some("2")), unset);
            assert_ne!(with(Some("1")), with(Some("2")));
            // Other switches still count with it unset.
            let other = base_with(mode, build, version, |name| (name == "VICTORY_VIEW_REMAP").then(|| "0".into()));
            assert_ne!(other, unset);
        }
    }

    /// `VICTORY_HOST_RT_IC` is keyed by its entries that change a
    /// translation, `shadow` and `gather`, in a fixed order: another entry
    /// (the removed `bridge`, with or without a level) changes no key,
    /// `bridge` alone is unset's key, and `shadow` keeps the key it had.
    #[test]
    fn the_irradiance_cache_switch_is_keyed_by_what_it_translates() {
        const NAME: &str = "VICTORY_HOST_RT_IC";
        for mode in [KeyMode::Build, KeyMode::Output] {
            let (build, version) = (victory_shader::TRANSLATOR_BUILD, victory_shader::TRANSLATOR_VERSION);
            let with = |v: Option<&str>| {
                base_with(mode, build, version, |name| if name == NAME { v.map(Into::into) } else { None })
            };
            let shadow = with(Some("shadow"));
            assert_ne!(shadow, with(None));
            for same in ["shadow,bridge", "shadow,bridge=0.19", " Bridge=1.5 , SHADOW", "shadow,shadow"] {
                assert_eq!(with(Some(same)), shadow, "{same}");
            }
            for unset in ["bridge", "bridge=0.19", "", "bridges"] {
                assert_eq!(with(Some(unset)), with(None), "{unset}");
            }
            let both = with(Some("shadow,gather"));
            assert_ne!(both, shadow);
            assert_ne!(with(Some("gather")), both);
            for same in ["gather,shadow", "gather,bridge=0.19,shadow"] {
                assert_eq!(with(Some(same)), both, "{same}");
            }
            // As before for `shadow`: the bytes of the value as it was set.
            assert_eq!(set_only_value(NAME, std::ffi::OsStr::new("shadow")).as_deref(), Some(&b"shadow"[..]));
        }
    }

    /// `VICTORY_HOST_RT_GATHERS` is keyed by a named record per program it
    /// splices: an entry that splices none (or the switch unset) leaves the
    /// key it was, each program's entry gives a key of its own, whatever
    /// the order or case, and no other switch's record is its.
    #[test]
    fn the_gathers_switch_is_keyed_by_a_record_per_program() {
        const NAME: &str = victory_shader::splice::GATHERS_SWITCH;
        assert_eq!(NAME, "VICTORY_HOST_RT_GATHERS");
        for mode in [KeyMode::Build, KeyMode::Output] {
            let (build, version) = (victory_shader::TRANSLATOR_BUILD, victory_shader::TRANSLATOR_VERSION);
            let with = |v: Option<&str>| {
                base_with(mode, build, version, |name| if name == NAME { v.map(Into::into) } else { None })
            };
            let primary = with(Some("primary"));
            assert_ne!(primary, with(None));
            for same in ["primary,other", " Primary ", "primary,primary"] {
                assert_eq!(with(Some(same)), primary, "{same}");
            }
            for unset in ["", "other", "primaries", "shadow,gather"] {
                assert_eq!(with(Some(unset)), with(None), "{unset}");
            }
            // Not the irradiance cache switch's key for the same word.
            let ic = base_with(mode, build, version, |name| (name == "VICTORY_HOST_RT_IC").then(|| "primary".into()));
            assert_eq!(ic, with(None));
            // `alpha` a key of its own, and both another again, in either
            // order.
            let alpha = with(Some("alpha"));
            assert!(alpha != with(None) && alpha != primary);
            let both = with(Some("alpha,primary"));
            assert!(both != alpha && both != primary);
            assert_eq!(with(Some(" primary , Alpha")), both);
        }
        let record = set_only_value(NAME, std::ffi::OsStr::new("primary")).unwrap();
        let record = String::from_utf8(record).unwrap();
        assert_eq!(record, "VICTORY_HOST_RT_GATHERS:primary=3592426e3e9142d8");
        let record = set_only_value(NAME, std::ffi::OsStr::new("alpha")).unwrap();
        let record = String::from_utf8(record).unwrap();
        assert_eq!(record, "VICTORY_HOST_RT_GATHERS:alpha=36f04a4ed0ad1d9b");
        for (name, program) in victory_shader::splice::GATHERS {
            let record = set_only_value(NAME, std::ffi::OsStr::new(name)).unwrap();
            assert!(String::from_utf8(record).unwrap().contains(&format!("{name}={program}")));
        }
    }

    /// `VICTORY_HOST_RT_REFLECT` is keyed by its entry that changes a
    /// translation, `shadows`, as a record of its own with the switch's
    /// name: another entry or none is unset's key, and the record is not
    /// the irradiance cache switch's for any of its values.
    #[test]
    fn the_reflections_switch_is_keyed_by_what_it_translates() {
        const NAME: &str = "VICTORY_HOST_RT_REFLECT";
        let key = |v: &str| set_only_value(NAME, std::ffi::OsStr::new(v));
        assert_eq!(key("shadows").as_deref(), Some(&b"VICTORY_HOST_RT_REFLECT=shadows"[..]));
        assert_eq!(key(" Shadows , rays"), key("shadows"));
        assert_eq!(key("rays-lane").as_deref(), Some(&b"VICTORY_HOST_RT_REFLECT=rays-lane"[..]));
        assert_eq!(key("Rays-Lane, shadows").as_deref(), Some(&b"VICTORY_HOST_RT_REFLECT=shadows,rays-lane"[..]));
        for none in ["", "rays", "shadow", "1", "on"] {
            assert_eq!(key(none), None, "{none}");
        }
        for mode in [KeyMode::Build, KeyMode::Output] {
            let (build, version) = (victory_shader::TRANSLATOR_BUILD, victory_shader::TRANSLATOR_VERSION);
            let with = |switch: &str, v: Option<&str>| {
                base_with(mode, build, version, |name| if name == switch { v.map(Into::into) } else { None })
            };
            let unset = with(NAME, None);
            let shadows = with(NAME, Some("shadows"));
            assert_ne!(shadows, unset);
            assert_eq!(with(NAME, Some("rays")), unset);
            assert_eq!(with(NAME, Some("shadows,rays")), shadows);
            for ic in ["shadow", "gather", "shadow,gather", "shadows"] {
                assert_ne!(with("VICTORY_HOST_RT_IC", Some(ic)), shadows, "{ic}");
            }
            assert_eq!(with("VICTORY_HOST_RT_IC", Some("shadows")), unset);
        }
        assert!(key_switches().iter().any(|s| s.0 == NAME));
    }

    /// `rays-lane`'s key holds the geometry record's layout its tracer
    /// compiles in, every number of it: another magic or another geometry
    /// entry's size (the 32-byte entry before transforms), or any one
    /// number of `georecord::LAYOUT` other, gives another key; a key
    /// without `rays-lane` (unset, `shadows`, or no `probes`) is the same
    /// for any layout.
    #[test]
    fn the_reflection_tracers_key_holds_the_record_layout() {
        use victory_shader::georecord as gr;
        let value = |layout: &Layout, n: &str| layout.iter().find(|l| l.0 == n).unwrap().1;
        assert_eq!(value(GEORECORD_LAYOUT, "MAGIC"), u64::from(gr::MAGIC));
        assert_eq!(value(GEORECORD_LAYOUT, "GEOMETRY"), gr::GEOMETRY as u64);
        assert_eq!(gr::GEOMETRY, 80);
        assert_ne!(gr::MAGIC, 0x4345_5247, "the magic of the 32-byte layout");
        let with = |changes: &[(&str, u64)]| -> Vec<(&'static str, u64)> {
            let mut l = GEORECORD_LAYOUT.to_vec();
            for &(n, v) in changes {
                l.iter_mut().find(|e| e.0 == n).unwrap().1 = v;
            }
            l
        };
        let old = with(&[("MAGIC", 0x4345_5247), ("GEOMETRY", 32)]);
        let mut others = vec![old.clone(), with(&[("MAGIC", 0x4345_5247)]), with(&[("GEOMETRY", 32)])];
        // Each number alone, once one more and once flipped high.
        for (n, v) in GEORECORD_LAYOUT {
            others.push(with(&[(n, v.wrapping_add(1))]));
            others.push(with(&[(n, v ^ 1 << 40)]));
        }
        assert_eq!(others.len(), 3 + 2 * GEORECORD_LAYOUT.len());
        assert!(GEORECORD_LAYOUT.len() >= 33);
        for mode in [KeyMode::Build, KeyMode::Output] {
            let (build, version) = (victory_shader::TRANSLATOR_BUILD, victory_shader::TRANSLATOR_VERSION);
            let env = |reflect: Option<&'static str>, probes: bool| {
                move |name: &str| match name {
                    "VICTORY_HOST_RT" => probes.then(|| "probes".into()),
                    "VICTORY_HOST_RT_REFLECT" => reflect.map(Into::into),
                    _ => None,
                }
            };
            let now = base_with(mode, build, version, env(Some("rays-lane"), true));
            for layout in &others {
                assert_ne!(base_with_layout(mode, build, version, env(Some("rays-lane"), true), layout), now, "{layout:?}");
            }
            assert_eq!(base_with_layout(mode, build, version, env(Some("rays-lane"), true), GEORECORD_LAYOUT), now);
            for (reflect, probes) in [(None, true), (Some("shadows"), true), (Some("rays-lane"), false)] {
                let here = base_with(mode, build, version, env(reflect, probes));
                assert_eq!(base_with_layout(mode, build, version, env(reflect, probes), &old), here, "{reflect:?} {probes}");
                assert_ne!(here, now);
            }
        }
    }

    /// `VICTORY_HOST_RT_LAMPS` is keyed by a record of its own for each
    /// program it splices, in a fixed order, and only with
    /// `VICTORY_HOST_RT=probes`: without it, or with entries that splice
    /// nothing, the key is the one it was.
    #[test]
    fn the_lamps_switch_is_keyed_by_a_record_per_program() {
        const NAME: &str = "VICTORY_HOST_RT_LAMPS";
        assert_eq!(NAME, victory_shader::splice::lamps::SWITCH);
        assert!(SET_ONLY_SWITCHES.contains(&NAME));
        let os = std::ffi::OsStr::new;
        assert_eq!(lamps_records(os("shadows")), ["host rt lamp shadows 559d9f0184e15fe3"]);
        assert_eq!(lamps_records(os("laser")), ["host rt laser 32ed072b9f845048"]);
        assert_eq!(lamps_records(os(" Laser , shadows,laser")).len(), 2);
        assert_eq!(lamps_records(os("laser,shadows")), lamps_records(os("shadows,laser")));
        assert!(lamps_records(os("shadow,lasers,")).is_empty());
        assert_eq!(set_only_value(NAME, os("shadows,laser")), None);
        for mode in [KeyMode::Build, KeyMode::Output] {
            let (build, version) = (victory_shader::TRANSLATOR_BUILD, victory_shader::TRANSLATOR_VERSION);
            let with = |rt: Option<&str>, lamps: Option<&str>| {
                base_with(mode, build, version, |name| match name {
                    "VICTORY_HOST_RT" => rt.map(Into::into),
                    NAME => lamps.map(Into::into),
                    _ => None,
                })
            };
            // Without the probe tracer's switch: the key it was.
            for rt in [None, Some("1"), Some("structures")] {
                for lamps in ["shadows", "laser", "shadows,laser", ""] {
                    assert_eq!(with(rt, Some(lamps)), with(rt, None), "{rt:?} {lamps}");
                }
            }
            let probes = with(Some("probes"), None);
            let shadows = with(Some("probes"), Some("shadows"));
            let laser = with(Some("probes"), Some("laser"));
            let both = with(Some("probes"), Some("shadows,laser"));
            let keys = [probes, shadows, laser, both];
            for (a, x) in keys.iter().enumerate() {
                for y in &keys[a + 1..] {
                    assert_ne!(x, y);
                }
            }
            for same in ["laser,shadows", " LASER , Shadows ", "shadows,laser,other"] {
                assert_eq!(with(Some("probes"), Some(same)), both, "{same}");
            }
            for unset in ["", "shadow", "lasers", "other"] {
                assert_eq!(with(Some("probes"), Some(unset)), probes, "{unset}");
            }
        }
    }

    /// `VICTORY_HOST_RT_WALKS` is keyed by a record of its own for each
    /// program it splices, and only with `VICTORY_HOST_RT=probes`: without
    /// it, or with entries that splice nothing, the key is the one it was.
    #[test]
    fn the_walks_switch_is_keyed_by_a_record_per_program() {
        const NAME: &str = "VICTORY_HOST_RT_WALKS";
        assert_eq!(NAME, victory_shader::splice::walks::SWITCH);
        assert!(SET_ONLY_SWITCHES.contains(&NAME));
        let os = std::ffi::OsStr::new;
        assert_eq!(walks_records(os("upsample")), ["host rt walks upsample 17829ac71aab4e8d"]);
        assert_eq!(walks_records(os("leak")), ["host rt walks leak e8c962358d862e3f"]);
        assert_eq!(walks_records(os("leak,upsample")), walks_records(os("upsample,leak")));
        assert_eq!(walks_records(os("leak,upsample")).len(), 2);
        assert_eq!(walks_records(os("leakup")), ["host rt walks leakup afeea48bbb9913ad"]);
        assert_eq!(walks_records(os("leakup,leak,upsample")).len(), 3);
        assert_eq!(walks_records(os(" Upsample ,x")), walks_records(os("upsample")));
        assert!(walks_records(os("upsampled,trace,")).is_empty());
        assert_eq!(set_only_value(NAME, os("upsample")), None);
        for mode in [KeyMode::Build, KeyMode::Output] {
            let (build, version) = (victory_shader::TRANSLATOR_BUILD, victory_shader::TRANSLATOR_VERSION);
            let with = |rt: Option<&str>, walks: Option<&str>| {
                base_with(mode, build, version, |name| match name {
                    "VICTORY_HOST_RT" => rt.map(Into::into),
                    NAME => walks.map(Into::into),
                    _ => None,
                })
            };
            // Without the probe tracer's switch: the key it was.
            for rt in [None, Some("1"), Some("structures")] {
                for walks in ["upsample", "leak", "leakup", "leak,upsample", ""] {
                    assert_eq!(with(rt, Some(walks)), with(rt, None), "{rt:?} {walks}");
                }
            }
            let probes = with(Some("probes"), None);
            let upsample = with(Some("probes"), Some("upsample"));
            let leak = with(Some("probes"), Some("leak"));
            let both = with(Some("probes"), Some("leak,upsample"));
            let leakup = with(Some("probes"), Some("leakup"));
            let all = with(Some("probes"), Some("leakup,leak,upsample"));
            let keys = [probes, upsample, leak, both, leakup, all];
            for (a, x) in keys.iter().enumerate() {
                for y in &keys[a + 1..] {
                    assert_ne!(x, y);
                }
            }
            assert_eq!(with(Some("probes"), Some(" UPSAMPLE , other")), upsample);
            for unset in ["", "trace", "upsampled", "other"] {
                assert_eq!(with(Some("probes"), Some(unset)), probes, "{unset}");
            }
            // ... and it is no other switch's record.
            let sun = base_with(mode, build, version, |name| match name {
                "VICTORY_HOST_RT" => Some("probes".into()),
                "VICTORY_HOST_RT_SUN" => Some("upsample".into()),
                _ => None,
            });
            assert_ne!(sun, upsample);
        }
    }

    /// The key switch names tools/warm.sh passes to a fill: its awk rule
    /// over this file, as it is there. Lines of a list opened by
    /// `const <NAME>SWITCHES: [&str; <n>] = [` at the start of a line, up
    /// to a line starting `];`; in them every `"VICTORY_<A-Z0-9_>"` string
    /// literal (a constant's name is not read).
    fn warm_sh_key_names(source: &str) -> std::collections::BTreeSet<String> {
        let opens = |line: &str| {
            let Some(rest) = line.strip_prefix("const ") else { return false };
            let Some((name, rest)) = rest.split_once(": [&str; ") else { return false };
            let Some((count, rest)) = rest.split_once(']') else { return false };
            name.ends_with("SWITCHES")
                && name.bytes().all(|b| b.is_ascii_uppercase() || b == b'_')
                && !count.is_empty()
                && count.bytes().all(|b| b.is_ascii_digit())
                && rest == " = ["
        };
        let mut names = std::collections::BTreeSet::new();
        let mut inside = false;
        for line in source.lines() {
            if opens(line) {
                inside = true;
                continue;
            }
            if inside && line.starts_with("];") {
                inside = false;
            }
            if !inside {
                continue;
            }
            let bytes = line.as_bytes();
            let mut at = 0;
            while let Some(found) = line[at..].find("\"VICTORY_") {
                let start = at + found + 1;
                let mut end = start + "VICTORY_".len();
                while end < bytes.len() && (bytes[end].is_ascii_uppercase() || bytes[end].is_ascii_digit() || bytes[end] == b'_') {
                    end += 1;
                }
                if end > start + "VICTORY_".len() && bytes.get(end) == Some(&b'"') {
                    names.insert(line[start..end].to_owned());
                    at = end + 1;
                } else {
                    at = start;
                }
            }
        }
        names
    }

    /// tools/warm.sh fills with the key switches it finds in this file and
    /// leaves the others out of the fill's environment, so every name the
    /// key reads must be one it finds: the w1 and v1 runs of 2026-12-01
    /// missed 2959 and 2948 translations after a fill with their switches,
    /// as `VICTORY_HOST_RT_GATHERS`, `_LAMPS` and `_WALKS` were constants
    /// in the lists and the fill ran without them.
    #[test]
    fn warm_sh_reads_every_key_switch() {
        let read = warm_sh_key_names(include_str!("shader_cache.rs"));
        let keyed: std::collections::BTreeSet<String> =
            key_switches().into_iter().map(|(name, _)| name.to_owned()).collect();
        assert_eq!(read, keyed);
        // The lists' literals are the switches' own names.
        assert!(SET_ONLY_SWITCHES.contains(&victory_shader::splice::GATHERS_SWITCH));
        assert!(SET_ONLY_SWITCHES.contains(&victory_shader::splice::lamps::SWITCH));
        assert!(SET_ONLY_SWITCHES.contains(&victory_shader::splice::walks::SWITCH));
    }

    /// The key a fill made by tools/warm.sh stores under (the switches it
    /// passes, `Filler::open`'s key) is the key the runtime reads under
    /// (the run's whole environment, `build`), for the w1 run's switches
    /// and the launcher's defaults.
    #[test]
    fn a_warm_fill_keys_as_the_ray_traced_run_does() {
        let run: [(&str, &str); 15] = [
            // the launcher's defaults (victory-sandbox.sh) in the key
            ("VICTORY_D16_VIEW_KIND", "1"),
            ("VICTORY_TEXTURE_FEEDBACK", "1"),
            ("VICTORY_CACHE_ROOMS", "1"),
            ("VICTORY_CUBE_ARRAYS", "1"),
            // the run's
            ("VICTORY_HOST_RT", "probes"),
            ("VICTORY_HOST_RT_IC", "shadow,gather"),
            ("VICTORY_HOST_RT_GATHERS", "primary,alpha"),
            ("VICTORY_HOST_RT_REFLECT", "shadows"),
            ("VICTORY_HOST_RT_LAMPS", "shadows,laser"),
            ("VICTORY_HOST_RT_SUN", "trace"),
            ("VICTORY_HOST_RT_WALKS", "upsample,leak,leakup"),
            ("VICTORY_HOST_RT_SKINNED", "1"),
            ("VICTORY_RT_LEAVE_OUT", "resolves"),
            // others the run's environment holds
            ("VICTORY_BVH_HOOK", "log"),
            ("VICTORY_SKIP_BINK", "intro"),
        ];
        let warm_names = warm_sh_key_names(include_str!("shader_cache.rs"));
        let fill_env: Vec<(&str, &str)> =
            run.iter().copied().filter(|(name, _)| warm_names.contains(*name)).collect();
        let device = DeviceKey {
            host_max_wave: 32,
            view_heap_limit: 999_999,
        };
        let lookup = |env: &[(&str, &str)], name: &str| {
            env.iter().find(|(n, _)| *n == name).map(|(_, v)| std::ffi::OsString::from(v))
        };
        for mode in [KeyMode::Build, KeyMode::Output] {
            let (build, version) = (victory_shader::TRANSLATOR_BUILD, victory_shader::TRANSLATOR_VERSION);
            let key = |env: &[(&str, &str)]| device_key(&base_with(mode, build, version, |n| lookup(env, n)), device);
            let runtime = key(&run);
            let filled = key(&fill_env);
            assert_eq!(key_hex(&filled), key_hex(&runtime), "{mode:?}");
            // The fill without the three switches (the w1 run's) keyed
            // otherwise: each is in this key.
            for left_out in ["VICTORY_HOST_RT_GATHERS", "VICTORY_HOST_RT_LAMPS", "VICTORY_HOST_RT_WALKS"] {
                let fewer: Vec<(&str, &str)> = fill_env.iter().copied().filter(|(n, _)| *n != left_out).collect();
                assert_ne!(key(&fewer), runtime, "{mode:?} {left_out}");
            }
        }
    }

    /// `VICTORY_HOST_RT_SUN` is keyed by `trace` alone, with its name:
    /// another entry changes no key, and its record is no other switch's.
    #[test]
    fn the_sun_switch_is_keyed_by_what_it_translates() {
        const NAME: &str = "VICTORY_HOST_RT_SUN";
        assert!(key_switches().iter().any(|(name, _)| *name == NAME));
        for mode in [KeyMode::Build, KeyMode::Output] {
            let (build, version) = (victory_shader::TRANSLATOR_BUILD, victory_shader::TRANSLATOR_VERSION);
            let with = |v: Option<&str>| {
                base_with(mode, build, version, |name| if name == NAME { v.map(Into::into) } else { None })
            };
            let trace = with(Some("trace"));
            assert_ne!(trace, with(None));
            for same in ["trace,upsample", " Trace ", "trace,trace", "leak,TRACE"] {
                assert_eq!(with(Some(same)), trace, "{same}");
            }
            for unset in ["", "upsample", "traces", "leak"] {
                assert_eq!(with(Some(unset)), with(None), "{unset}");
            }
            // Not the record of the irradiance cache's switch.
            let ic = base_with(mode, build, version, |name| (name == "VICTORY_HOST_RT_IC").then(|| "trace".into()));
            assert_ne!(ic, trace);
        }
        assert_eq!(set_only_value(NAME, std::ffi::OsStr::new("trace")).as_deref(), Some(&b"VICTORY_HOST_RT_SUN=trace"[..]));
    }

    /// `VICTORY_CACHE_ROOMS` keys only the translations it changes: `1` or
    /// `on` as `1`; `count`, `0`, `off` as unset.
    #[test]
    fn the_cache_rooms_rule_alone_is_in_the_key() {
        let key = |v: &str| set_only_value("VICTORY_CACHE_ROOMS", std::ffi::OsStr::new(v));
        assert_eq!(key("1").as_deref(), Some(&b"1"[..]));
        assert_eq!(key("on"), key("1"));
        for none in ["count", "0", "off", "", "2"] {
            assert_eq!(key(none), None, "{none}");
        }
    }

    /// `VICTORY_CUBE_ARRAYS` likewise: a run with it on has a key of its
    /// own, one without it (or with `count`) the key it had before the
    /// switch was there. Its record names it, so its key is not that of
    /// another set-only switch set to `1`, alone or beside the launcher's
    /// two (`VICTORY_TEXTURE_FEEDBACK=1`, `VICTORY_CACHE_ROOMS=1`), in
    /// either key mode.
    #[test]
    fn the_cube_arrays_rule_alone_is_in_the_key() {
        const NAME: &str = "VICTORY_CUBE_ARRAYS";
        let key = |v: &str| set_only_value(NAME, std::ffi::OsStr::new(v));
        assert_eq!(key("1").as_deref(), Some(&b"VICTORY_CUBE_ARRAYS=1"[..]));
        assert_eq!(key("on"), key("1"));
        for none in ["count", "0", "off", "", "2"] {
            assert_eq!(key(none), None, "{none}");
        }
        let (feedback, rooms) = (("VICTORY_TEXTURE_FEEDBACK", "1"), ("VICTORY_CACHE_ROOMS", "1"));
        for mode in [KeyMode::Output, KeyMode::Build] {
            let with = |set: &[(&str, &str)]| {
                base_with(mode, "build", 6, |n| set.iter().find(|s| s.0 == n).map(|s| std::ffi::OsString::from(s.1)))
            };
            let unset = with(&[]);
            assert_ne!(with(&[(NAME, "1")]), unset);
            assert_eq!(with(&[(NAME, "on")]), with(&[(NAME, "1")]));
            assert_eq!(with(&[(NAME, "count")]), unset);
            assert_eq!(with(&[(NAME, "0")]), unset);
            // Not another set-only switch's key, alone ...
            for other in ["VICTORY_TEXTURE_FEEDBACK", "VICTORY_CACHE_ROOMS", "VICTORY_NAN_EXACT", "VICTORY_HOST_RT"] {
                assert_ne!(with(&[(NAME, "1")]), with(&[(other, "1")]), "{other}");
            }
            // ... or beside the launcher's texture marks, with the rooms
            // rule off, counting or unset: the launcher run's key is that
            // of the marks and the rooms rule, and must be no such run's.
            let launcher = with(&[feedback, rooms]);
            for rooms_off in [None, Some("0"), Some("count"), Some("off")] {
                let mut set = vec![feedback, (NAME, "1")];
                set.extend(rooms_off.map(|v| (rooms.0, v)));
                assert_ne!(with(&set), launcher, "rooms {rooms_off:?}");
                assert_ne!(with(&set), with(&[feedback]), "rooms {rooms_off:?}");
            }
            // With the launcher's two: a key of its own, and the
            // launcher's while it is off or counting.
            assert_ne!(with(&[feedback, rooms, (NAME, "1")]), launcher);
            assert_ne!(with(&[feedback, rooms, (NAME, "1")]), with(&[feedback, (NAME, "1")]));
            assert_eq!(with(&[feedback, rooms, (NAME, "count")]), launcher);
            assert_eq!(with(&[feedback, rooms, (NAME, "0")]), launcher);
            // Beside the NaN rule: both, either, neither are four keys.
            let nan = ("VICTORY_NAN_EXACT", "1");
            let four = [with(&[]), with(&[(NAME, "1")]), with(&[nan]), with(&[(NAME, "1"), nan])];
            for (a, x) in four.iter().enumerate() {
                for y in &four[a + 1..] {
                    assert_ne!(x, y);
                }
            }
        }
    }

    /// `VICTORY_NAN_EXACT` likewise: a run with it on has a key of its
    /// own, one without it (or with a value that is not on) the key it
    /// had before the switch was there. Its record names it, so its key
    /// is not that of another set-only switch set to `1`, alone or beside
    /// the launcher's.
    #[test]
    fn the_nan_rule_alone_is_in_the_key() {
        let key = |v: &str| set_only_value("VICTORY_NAN_EXACT", std::ffi::OsStr::new(v));
        assert_eq!(key("1").as_deref(), Some(&b"VICTORY_NAN_EXACT=1"[..]));
        assert_eq!(key("on"), key("1"));
        for none in ["0", "off", "", "2", "count"] {
            assert_eq!(key(none), None, "{none}");
        }
        let with = |set: &[(&str, &str)]| {
            base_with(KeyMode::Output, "build", 6, |n| {
                set.iter().find(|s| s.0 == n).map(|s| std::ffi::OsString::from(s.1))
            })
        };
        let unset = with(&[]);
        assert_ne!(with(&[("VICTORY_NAN_EXACT", "1")]), unset);
        assert_eq!(with(&[("VICTORY_NAN_EXACT", "on")]), with(&[("VICTORY_NAN_EXACT", "1")]));
        assert_eq!(with(&[("VICTORY_NAN_EXACT", "0")]), unset);
        for other in ["VICTORY_TEXTURE_FEEDBACK", "VICTORY_CACHE_ROOMS", "VICTORY_CUBE_ARRAYS"] {
            assert_ne!(with(&[("VICTORY_NAN_EXACT", "1")]), with(&[(other, "1")]), "{other}");
            // Beside the launcher's texture marks.
            let marks = ("VICTORY_TEXTURE_FEEDBACK", "1");
            if other != marks.0 {
                assert_ne!(with(&[marks, ("VICTORY_NAN_EXACT", "1")]), with(&[marks, (other, "1")]), "{other}");
            }
        }
        // A run with it off has the launcher run's key.
        let launcher = [("VICTORY_TEXTURE_FEEDBACK", "1"), ("VICTORY_CACHE_ROOMS", "1")];
        let mut off = launcher.to_vec();
        off.push(("VICTORY_NAN_EXACT", "0"));
        assert_eq!(with(&off), with(&launcher));
        let mut on = launcher.to_vec();
        on.push(("VICTORY_NAN_EXACT", "1"));
        assert_ne!(with(&on), with(&launcher));
    }

    /// `VICTORY_FEEDBACK_MESH` likewise: a run with it on has a key of
    /// its own, one without it (or with a value that is not on) the key it
    /// had before the switch was there. Its record names it, so its key
    /// is not that of another set-only switch set to `1`, alone or beside
    /// the launcher's.
    #[test]
    fn the_mesh_feedback_rule_alone_is_in_the_key() {
        const NAME: &str = "VICTORY_FEEDBACK_MESH";
        assert!(SET_ONLY_SWITCHES.contains(&NAME));
        let key = |v: &str| set_only_value(NAME, std::ffi::OsStr::new(v));
        assert_eq!(key("1").as_deref(), Some(&b"VICTORY_FEEDBACK_MESH=1"[..]));
        assert_eq!(key("on"), key("1"));
        for none in ["0", "off", "", "2", "count"] {
            assert_eq!(key(none), None, "{none}");
        }
        for mode in [KeyMode::Output, KeyMode::Build] {
            let with = |set: &[(&str, &str)]| {
                base_with(mode, "build", 6, |n| set.iter().find(|s| s.0 == n).map(|s| std::ffi::OsString::from(s.1)))
            };
            let unset = with(&[]);
            assert_ne!(with(&[(NAME, "1")]), unset);
            assert_eq!(with(&[(NAME, "on")]), with(&[(NAME, "1")]));
            assert_eq!(with(&[(NAME, "0")]), unset);
            let marks = ("VICTORY_TEXTURE_FEEDBACK", "1");
            for other in ["VICTORY_TEXTURE_FEEDBACK", "VICTORY_CACHE_ROOMS", "VICTORY_CUBE_ARRAYS", "VICTORY_NAN_EXACT"] {
                assert_ne!(with(&[(NAME, "1")]), with(&[(other, "1")]), "{other}");
                // Beside the launcher's texture marks.
                if other != marks.0 {
                    assert_ne!(with(&[marks, (NAME, "1")]), with(&[marks, (other, "1")]), "{other}");
                }
            }
            // A run with it off has the launcher run's key; on, its own.
            let launcher = [marks, ("VICTORY_CACHE_ROOMS", "1")];
            let mut off = launcher.to_vec();
            off.push((NAME, "0"));
            assert_eq!(with(&off), with(&launcher));
            let mut on = launcher.to_vec();
            on.push((NAME, "1"));
            assert_ne!(with(&on), with(&launcher));
            assert_ne!(with(&on), with(&[marks, (NAME, "1")]));
        }
    }

    fn walk(dir: &std::path::Path) -> Vec<PathBuf> {
        let mut files = Vec::new();
        for e in std::fs::read_dir(dir).unwrap().flatten() {
            if e.path().is_dir() {
                files.extend(walk(&e.path()));
            } else {
                files.push(e.path());
            }
        }
        files
    }

    #[test]
    fn entries_round_trip_and_reject_damage() {
        let bytes = encode(&shader());
        assert_eq!(decode(&bytes), Some(shader()));
        assert_eq!(decode(&bytes[..bytes.len() - 1]), None);
        assert_eq!(decode(&[bytes.as_slice(), &[0]].concat()), None);
        assert_eq!(decode(b"VSH0"), None);
        let entry = encode_entry(&["b".into()], false, &bytes);
        let e = decode_entry(&entry).unwrap();
        assert_eq!((e.builds, e.failed, e.shader), (vec!["b".to_owned()], false, Some(shader())));
        assert!(decode_entry(&entry[..entry.len() - 1]).is_none());
        assert!(decode_entry(&[entry.as_slice(), &[0]].concat()).is_none());
        // A translation entry whose translation does not decode.
        assert!(decode_entry(&encode_entry(&[], false, b"VSH1")).is_none());
        let e = decode_entry(&encode_entry(&[], true, b"why")).unwrap();
        assert_eq!(e.result(), Err("why".to_owned()));
    }

    /// The host words of the depth test before memory writes come back as
    /// the kinds they were (no new field: the entry layout is unchanged).
    #[test]
    fn depth_test_words_round_trip() {
        use victory_shader::emit::{USER_DEPTH_FAIL, USER_DEPTH_FAIL_WAVE, USER_DEPTH_VIEW};
        let mut s = shader();
        let kinds = [(9, USER_DEPTH_FAIL), (10, USER_DEPTH_VIEW), (11, USER_DEPTH_FAIL_WAVE)];
        for (index, kind) in kinds {
            s.user_data.push(UserData {
                index,
                slot: 0,
                root: RootType::Other(kind),
                dword: 0,
            });
        }
        assert_eq!(decode(&encode(&s)), Some(s));
    }
}
