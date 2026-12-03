//! Pipeline states. Both descriptions start as on PC: the root signature,
//! then the shader stages (five for graphics, one for compute); streams
//! carry the rest of the graphics state as subobjects of the standard
//! types.
//!
//! Host pipelines are made on a pipeline's first draw, not at creation:
//! The title creates some 60,000 pipelines in its first 20
//! seconds and draws with a few dozen (decision 0007, step 3). Shader
//! containers are shared by content hash and translated once, on first
//! use (decision 0003).
//!
//! shortcut: only vertex plus pixel pipelines from streams and compute
//! pipelines get host pipelines; mesh, tessellation and geometry stages,
//! and the plain graphics description, keep their containers only. The 32-byte
//! packet after the header stays zero: titles only copy it inline, which
//! our null command-list limits keep from running.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::collections::HashMap;
use std::mem::offset_of;
use std::sync::{Arc, Mutex, OnceLock};

use crate::object::{self, E_INVALIDARG, HRESULT, Iid, Object, PIPELINE, Table, This, guid};
use crate::resource::PAGEABLE_IIDS;

const PIPELINE_IIDS: [Iid; 4] = [
    guid(
        0x765a30f3,
        0xf624,
        0x4c6f,
        [0xa8, 0x28, 0xac, 0xe9, 0x48, 0x62, 0x24, 0x45],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

#[repr(C)]
pub(crate) struct Bytecode {
    code: *const u8,
    size: usize,
}

#[repr(C)]
pub(crate) struct GraphicsHead {
    root: This,
    /// Vertex, pixel, domain, hull, geometry.
    stages: [Bytecode; 5],
}

#[repr(C)]
pub(crate) struct ComputeHead {
    root: This,
    stage: Bytecode,
}

/// A shader container a title passed, shared by every pipeline with the
/// same bytes.
pub(crate) struct Shader {
    pub(crate) stage: &'static str,
    /// The first 8 bytes of its BLAKE3, as logged.
    pub(crate) hash: String,
    /// Its whole BLAKE3, by which [`SHADERS`] knows it: of the title's
    /// bytes, also when `VICTORY_SHADER_SWAP` replaced them.
    full: [u8; 32],
    container: Vec<u8>,
    /// It resolves the screen probes' indirect light, which
    /// `crate::ambient` sets afterwards.
    pub(crate) resolves_light: bool,
    /// It writes the title's reflections for the last time in a frame
    /// (`crate::ambient::REFLECTED`, `REFLECTED_ALPHA`): at this dword of
    /// its table 1.
    pub(crate) ends_reflections: Option<u32>,
    /// It draws the sky dome the title reflects (`crate::ambient::SKY`).
    pub(crate) draws_sky: bool,
    /// It makes the image of the frame's lit colour the bounce estimate
    /// reads the next frame (`crate::ambient::BOUNCE`); only looked for
    /// with `VICTORY_AMBIENT_GI`.
    pub(crate) keeps_bounce: bool,
    /// What it is to the cache rooms (`crate::cache_rooms`): the cache's
    /// spatial filter, the light mixer; looked for only with
    /// `VICTORY_CACHE_ROOMS` set.
    pub(crate) cache_role: crate::cache_rooms::Role,
    /// It writes, for the last time in a frame, a volume of light that
    /// `crate::air_cap` holds afterwards; looked for only with
    /// `VICTORY_AIR_CAP` or `VICTORY_VOLUME_CAP` set.
    pub(crate) volume_role: crate::air_cap::Role,
    /// How many of its image accesses are a cube array's
    /// (`crate::cube_arrays`): counted when it is translated, only with
    /// `VICTORY_CUBE_ARRAYS` set (0 otherwise).
    pub(crate) cube_reads: std::sync::atomic::AtomicU32,
    /// It is the title's reflection pre-pass for see-through surfaces
    /// (`crate::glass_ssr`): the one that marches on screen (`true`) or
    /// the other; looked for only with `VICTORY_GLASS_SSR` set.
    pub(crate) glass_prepass: Option<bool>,
    translated: OnceLock<Option<Translated>>,
}

impl std::fmt::Debug for Shader {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} {}", self.stage, self.hash)
    }
}

/// Every container seen, by full content hash.
static SHADERS: Mutex<Option<HashMap<[u8; 32], Arc<Shader>>>> = Mutex::new(None);

/// For the memory lines: containers kept and their bytes, translations
/// kept and the bytes of their host code. None of them is ever let go.
static KEPT: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// What the shader table and the pipeline library keep in memory:
/// containers and their bytes, translations and their bytes, the bytes of
/// the library's file (kept whole while the library lives) and what its
/// last save wrote.
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
pub(crate) fn kept() -> [u64; 7] {
    use std::sync::atomic::Ordering::Relaxed;
    [
        KEPT[0].load(Relaxed),
        KEPT[1].load(Relaxed),
        KEPT[2].load(Relaxed),
        KEPT[3].load(Relaxed),
        library::BLOB.load(Relaxed),
        library::SAVED.load(Relaxed),
        library::TRIMMED_BYTES.load(Relaxed),
    ]
}

/// Diagnostics, off unless set: `VICTORY_SHADER_SWAP=<dir>` replaces a
/// container by the file `<hash>.<stage>.cdxil` in `<dir>` that names its
/// hash and stage, as `VICTORY_SHADER_SAVE` names them (belobug cf62e1ae):
/// save a run's shaders, edit or pick a container (e.g. another variant of
/// the same shader with the same root signature), and put it in `<dir>`
/// under the name of the one it replaces. The shader keeps the title's
/// hash (in the log, the shader lists and `VICTORY_SHADER_SAVE`, which then
/// writes the replacement); its translation and the shader cache go by the
/// replacement's content. The folder is read once, at the first shader.
fn swapped(hash: &str, stage: &str) -> Option<&'static [u8]> {
    static SWAPS: OnceLock<HashMap<String, Vec<u8>>> = OnceLock::new();
    let swaps = SWAPS.get_or_init(|| {
        let Some(dir) = std::env::var_os("VICTORY_SHADER_SWAP") else {
            return HashMap::new();
        };
        let swaps = swap_files(std::path::Path::new(&dir));
        tracing::warn!(dir = %dir.to_string_lossy(), count = swaps.len(), "VICTORY_SHADER_SWAP: shader containers replaced by files");
        swaps
    });
    if swaps.is_empty() {
        return None;
    }
    swaps.get(&format!("{hash}.{stage}")).map(Vec::as_slice)
}

/// The `.cdxil` files in `dir`, by name without the extension.
fn swap_files(dir: &std::path::Path) -> HashMap<String, Vec<u8>> {
    let mut swaps = HashMap::new();
    for entry in std::fs::read_dir(dir).into_iter().flatten().flatten() {
        let path = entry.path();
        if let Some(stem) = path.file_name().and_then(|n| n.to_str()?.strip_suffix(".cdxil"))
            && let Ok(bytes) = std::fs::read(&path)
        {
            swaps.insert(stem.to_owned(), bytes);
        }
    }
    swaps
}

/// Microseconds in the host's pipeline library loads since the start (all
/// workers summed), and the longest load.
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
pub(crate) fn library_loads() -> (u64, u64) {
    use std::sync::atomic::Ordering::Relaxed;
    (library::LOAD_US.load(Relaxed), library::LOAD_MAX_US.load(Relaxed))
}

/// The shared container for `bytes`.
fn shader(stage: &'static str, bytes: &[u8]) -> Arc<Shader> {
    let full = blake3::hash(bytes);
    let mut shaders = SHADERS.lock().unwrap_or_else(|e| e.into_inner());
    shaders
        .get_or_insert_with(HashMap::new)
        .entry(*full.as_bytes())
        .or_insert_with(|| {
            let hash = full.to_hex()[..16].to_owned();
            let container = match swapped(&hash, stage) {
                Some(file) => {
                    tracing::info!(stage, %hash, "VICTORY_SHADER_SWAP: container replaced");
                    file.to_vec()
                }
                None => bytes.to_vec(),
            };
            KEPT[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            KEPT[1].fetch_add(container.len() as u64, std::sync::atomic::Ordering::Relaxed);
            Arc::new(Shader {
                stage,
                hash,
                full: *full.as_bytes(),
                resolves_light: crate::ambient::resolves_light(&container),
                ends_reflections: crate::ambient::ends_reflections(&container),
                draws_sky: crate::ambient::draws_sky(&container),
                keeps_bounce: crate::ambient::keeps_bounce(&container),
                cache_role: crate::cache_rooms::role(&container),
                volume_role: crate::air_cap::role(stage, &container),
                cube_reads: std::sync::atomic::AtomicU32::new(0),
                glass_prepass: crate::glass_ssr::prepass(stage, &container),
                container,
                translated: OnceLock::new(),
            })
        })
        .clone()
}

/// A translated shader and the console resources its code reads.
pub(crate) struct Translated {
    pub(crate) host: victory_shader::emit::HostShader,
    pub(crate) used: Vec<victory_shader::UsedResource>,
    /// Whether the shader's code can store to buffer memory ([`stores`]);
    /// true when its code is not known.
    pub(crate) stores: bool,
    /// Whether its code can store to title memory by address
    /// ([`stores_by_address`], `crate::memory`); true when its code is not
    /// known. A shader that reads title memory by address and stores only
    /// through its views (the spliced reflection tracer, which reads the
    /// hit's vertices so) leaves the copies of that memory as they were.
    pub(crate) address_stores: bool,
    /// Its code is a stand-in of ours ([`glass_prefilter`]), not the
    /// translation.
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    pub(crate) stand_in: bool,
}

impl Shader {
    /// The translation, made on first use; a shader that does not
    /// translate is logged once.
    pub(crate) fn translated(&self) -> Option<&Translated> {
        self.translated
            .get_or_init(|| {
                #[cfg(feature = "diagnostics")]
                if let Some(dir) = std::env::var_os("VICTORY_SHADER_SAVE") {
                    let _ = std::fs::write(
                        std::path::Path::new(&dir).join(format!("{}.{}", self.hash, self.stage)),
                        &self.container,
                    );
                }
                let done = translate(&self.container).map(|t| glass_prefilter(&self.hash, t));
                // `VICTORY_SHADER_SAVE=<dir>`: each shader as the title gave it (`.cdxil`) and as
                // translated (`.dxil`), by the hash crash reports name it with
                if let Some(dir) = std::env::var_os("VICTORY_SHADER_SAVE") {
                    let dir = std::path::PathBuf::from(dir);
                    let _ = std::fs::create_dir_all(&dir);
                    let stem = format!("{}.{}", self.hash, self.stage);
                    let _ = std::fs::write(dir.join(format!("{stem}.cdxil")), &self.container);
                    if let Ok(t) = &done {
                        let _ = std::fs::write(dir.join(format!("{stem}.dxil")), &t.host.dxil);
                    }
                }
                if let Ok(t) = &done {
                    KEPT[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    KEPT[3].fetch_add(t.host.dxil.len() as u64, std::sync::atomic::Ordering::Relaxed);
                    // With `VICTORY_NAN_EXACT`: counted for its 5 s line.
                    crate::nan_exact::program();
                    // With `VICTORY_FEEDBACK_MESH`: a mesh program that marks.
                    crate::feedback_mesh::program(self.stage, &t.host.root_uavs);
                    // With `VICTORY_CUBE_ARRAYS`: its cube array accesses.
                    self.cube_reads.store(
                        crate::cube_arrays::translated(&self.container, &self.hash, self.stage),
                        std::sync::atomic::Ordering::Relaxed,
                    );
                }
                match &done {
                    Ok(t) => tracing::info!(
                        stage = self.stage,
                        hash = %self.hash,
                        user_data = t.host.user_data.len(),
                        samplers = t.host.samplers.len(),
                        "shader translated"
                    ),
                    Err(e) => tracing::warn!(
                        stage = self.stage,
                        hash = %self.hash,
                        error = %e,
                        "shader does not translate; its pipelines' draws are dropped"
                    ),
                }
                done.ok()
            })
            .as_ref()
    }

    /// The translation made from `host`, the host's translation an offline
    /// check found in a shader cache (`recipe::check`), kept as
    /// [`Shader::translated`] keeps its own, which it is afterwards; why
    /// the shader does not translate. A translation kept before stays.
    fn translated_from(
        &self,
        host: Result<victory_shader::emit::HostShader, String>,
    ) -> Result<&Translated, String> {
        let mut why = None;
        let kept = self.translated.get_or_init(|| {
            translate_by(&self.container, |_| host)
                .map(|t| glass_prefilter(&self.hash, t))
                .map_err(|e| why = Some(e))
                .ok()
        });
        kept.as_ref().ok_or_else(|| why.unwrap_or_else(|| "does not translate".to_owned()))
    }

    /// Whether its translation is known: made, kept from
    /// [`Shader::translated_from`], or found not to translate.
    fn translation_known(&self) -> bool {
        self.translated.get().is_some()
    }
}

fn translate(container: &[u8]) -> Result<Translated, String> {
    // The translation depends on it (a view index past a capped heap).
    crate::descriptor::host::probe_view_limit();
    translate_by(container, crate::shader_cache::host_shader)
}

/// [`translate`] with the host's translation from `host_shader`.
fn translate_by(
    container: &[u8],
    host_shader: impl FnOnce(&[u8]) -> Result<victory_shader::emit::HostShader, String>,
) -> Result<Translated, String> {
    use victory_shader::{Container, FourCC, HwStage};
    let c = Container::parse(container).map_err(|e| e.to_string())?;
    let programs = match c.part(FourCC::DXIL) {
        Some(part) => victory_shader::native_programs(part.data).map_err(|e| e.to_string())?,
        None => Vec::new(),
    };
    let host = host_shader(container)?;
    let stores = programs.is_empty() || programs.iter().any(stores);
    let address_stores = programs.is_empty() || programs.iter().any(stores_by_address);
    let used = programs
        .into_iter()
        .find(|p| {
            matches!(
                p.stage,
                HwStage::Vs | HwStage::Ps | HwStage::Ms | HwStage::Cs
            )
        })
        .map(|p| p.used)
        .unwrap_or_default();
    Ok(Translated {
        host,
        used,
        stores,
        address_stores,
        stand_in: false,
    })
}

/// Whether the window-glass prefilter gets its stand-in
/// (`VICTORY_GLASS_PREFILTER=0`: no, its dispatches are dropped as before).
fn glass_prefilter_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_GLASS_PREFILTER").map_or(true, |v| v.trim() != "0"))
}

/// The title's `alphaResolve:CS_AlphTransmissionPrefilterMip`
/// (`victory_shader::emit::prefilter`), the first pass of the window
/// glass, whose translation needs 64-lane waves: on a host whose waves are
/// narrower (NVIDIA) the host refuses its pipeline and every pass of the
/// glass after it reads zeros. There its code becomes a stand-in of ours
/// with the translation's bindings (the root signature and binding stay
/// the translation's). The translation is kept where the host has 64-lane
/// waves, and when the stand-in cannot take its bindings.
fn glass_prefilter(hash: &str, t: Translated) -> Translated {
    glass_prefilter_with(hash, t, glass_prefilter_on(), victory_shader::emit::host_max_wave())
}

/// [`glass_prefilter`] with the switch and the host's widest wave given.
fn glass_prefilter_with(hash: &str, mut t: Translated, on: bool, lanes: u32) -> Translated {
    use victory_shader::emit::prefilter;
    if hash != prefilter::PREFILTER_MIP_HASH || !on || lanes == 0 || lanes >= 64 {
        return t;
    }
    match prefilter::prefilter_bindings(&t.host) {
        Ok(b) => {
            t.host.dxil = prefilter::prefilter_mip_cs(b);
            t.stand_in = true;
            tracing::info!(
                hash,
                lanes,
                "window glass prefilter: a stand-in of ours replaces the translation, which needs 64-lane waves \
                 (VICTORY_GLASS_PREFILTER=0: dropped as before)"
            );
        }
        Err(why) => tracing::warn!(hash, why, "window glass prefilter: no stand-in, its dispatches are dropped"),
    }
    t
}

/// The compute pipelines of the console's ray-tracing structure builder
/// (`XboxBvhBuilder.dll`; its programs are the ones with a spilled
/// user-data table) run **all or none**. Its stages feed each other
/// through memory: a stage that runs on what a dropped stage never wrote
/// computes its store offsets from garbage. The structures lie in plain
/// title memory, between the title's own objects, and a root view has no
/// size, so those stores land on the neighbours (run 98, with 14 of 35
/// stages translated: the title died within a second of the first builder
/// submission, on pointers that had become bounding-box bit patterns).
///
/// So a builder dispatch runs only while every builder pipeline the title
/// has created has a host pipeline; the first builder dispatch makes them
/// all on the spot instead of over the next frames (a stage "still being
/// made" would be a dropped stage). One that cannot be made turns the
/// builder off for the rest of the run.
///
/// shortcut: and only with `VICTORY_BVH_BUILDER=1`, until a run has shown
/// the whole builder and the host side of title memory by address
/// (`memory.rs`) working on a card; nothing reads the structures before
/// the programs that walk them translate.
struct Builder {
    pipelines: Vec<Arc<make::Pending>>,
    /// Every one of `pipelines` has a host pipeline.
    whole: bool,
    /// One could not be made.
    off: bool,
}

static BUILDER: Mutex<Builder> = Mutex::new(Builder {
    pipelines: Vec::new(),
    whole: false,
    off: false,
});

/// Whether `shaders` are a pipeline of the structure builder.
fn of_builder(shaders: &[Arc<Shader>]) -> bool {
    use victory_shader::{Container, FourCC};
    let [shader] = shaders else { return false };
    if shader.stage != "compute" {
        return false;
    }
    let Ok(c) = Container::parse(&shader.container) else {
        return false;
    };
    c.part(FourCC::DXIL)
        .and_then(|part| victory_shader::native_programs(part.data).ok())
        .is_some_and(|programs| programs.iter().any(victory_shader::spill::is_spilled))
}

/// `VICTORY_BVH_QUARANTINE=1`: what the structure builder's stages store
/// stays in the host's copies and is not copied back into title memory. A
/// check for a first run of the whole builder: a stage that stores where
/// it should not can then not reach the title's own objects (run 98), and
/// the programs that walk the structures read the host's copies anyway.
/// shortcut: not a way to run: the title also reads results back (sizes,
/// counters) and gets none, and a copy's pages are overwritten from title
/// memory when the title writes them.
pub(crate) fn builder_quarantined(this: This) -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    is_builder(this) && *ON.get_or_init(|| std::env::var_os("VICTORY_BVH_QUARANTINE").is_some_and(|v| v == "1"))
}

/// The program that picks, for each screen probe, the rays to trace.
const ACTIVATE_RAYS: &[u8] = b"CS_ScreenProbes_ActivateRays";

/// Whether `shaders` are the pipeline of [`ACTIVATE_RAYS`], by the
/// program's name in its container (the same on every console profile).
fn probe_rays(shaders: &[Arc<Shader>]) -> bool {
    let [shader] = shaders else { return false };
    shader.stage == "compute" && shader.container.windows(ACTIVATE_RAYS.len()).any(|w| w == ACTIVATE_RAYS)
}

/// Unless `VICTORY_SKIP_PROBE_RAYS=0`: a dispatch of the program that picks
/// the screen probes' rays is left out while the ray-tracing structure
/// builder does not run (set it to 0 to test ray tracing with the program
/// running from the first frame). With no rays behind it, what it starts lights nothing
/// right (the idea and the finding of the Belobug/VIctory-Belobug-AMD
/// fork, 6986a571: there, once it ran, the picture lost light, shadows and
/// reflections); the ambient stand-in (`crate::ambient`) gives the light
/// meanwhile. Series S cell, 3+3 runs: pictures alike, ~3 ms less card
/// time a frame.
/// shortcut: by name, and for the whole run while the builder is off.
/// With `VICTORY_HOST_RT` the rays are also picked in pictures whose
/// light is the spliced tracer's (`crate::host_rt_probes::rays_traced`:
/// decided per picture, at this dispatch, from the top levels it was
/// given); this dispatch opens the picture whatever else leaves it out, so
/// the tracer's binds and the ambient passes after it read its decision.
pub(crate) fn probe_rays_left_out(this: This) -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    if this.is_null() || !pipeline(this).probe_rays {
        return false;
    }
    let traced = crate::host_rt::on() && crate::host_rt_probes::rays_traced();
    let left_out = *ON.get_or_init(|| std::env::var_os("VICTORY_SKIP_PROBE_RAYS").is_none_or(|v| v != "0"))
        && !builder_running()
        && !traced;
    crate::host_rt_probes::rays_picked(left_out);
    left_out
}

/// `VICTORY_RT_LEAVE_OUT` (`leave_out`): the group of ray-tracing passes a
/// dispatch of `this` belongs to if it is left out: the switch leaves the
/// group out and the structure builder cannot run in this run. None
/// without the switch.
pub(crate) fn rt_left_out(this: This) -> Option<leave_out::Group> {
    if this.is_null() {
        return None;
    }
    let p = pipeline(this);
    let group = p.rt_group?;
    if !leave_out::left_out(group, builder_may_run(), host_tracer_hits()) {
        return None;
    }
    // Requested, though not made: its recipe stays recorded for runs
    // without the switch.
    make::note_requested(&p.host);
    Some(group)
}

/// A dispatch of `group` was left out ([`rt_left_out`]): counted for the
/// frame line, and noted in the frame listing (diagnostics).
pub(crate) fn note_rt_left_out(group: leave_out::Group) {
    leave_out::note(group);
    #[cfg(feature = "diagnostics")]
    note_why(format!("a ray-tracing pass of group {group:?}, left out (VICTORY_RT_LEAVE_OUT)"));
}

/// The frame line of the ray-tracing passes left out (`leave_out`), over
/// `frames` frames; none without the switch.
pub(crate) fn rt_leave_out_line(frames: f64) {
    leave_out::line(frames);
}

/// Whether the title's pipeline `this` is one of the structure builder's.
pub(crate) fn is_builder(this: This) -> bool {
    !this.is_null() && pipeline(this).builder
}

/// A stage of the builder was dropped after all: none runs from here on.
pub(crate) fn builder_off(why: &'static str) {
    let mut b = BUILDER.lock().unwrap_or_else(|e| e.into_inner());
    if !b.off {
        b.off = true;
        tracing::warn!(why, "the ray-tracing structure builder is turned off for the rest of the run: its stages run all or none");
    }
}

/// Whether a dispatch of the builder found that it runs, and it was not
/// turned off since. Unlike [`builder_runs`] it decides nothing: false
/// before the builder's first dispatch.
pub(crate) fn builder_running() -> bool {
    let b = BUILDER.lock().unwrap_or_else(|e| e.into_inner());
    b.whole && !b.off
}

/// At a dispatch of a builder pipeline: whether the builder runs (see
/// [`Builder`]).
pub(crate) fn builder_runs() -> bool {
    if !builder_allowed() {
        return false;
    }
    let mut b = BUILDER.lock().unwrap_or_else(|e| e.into_inner());
    if b.off {
        return false;
    }
    if b.whole {
        return true;
    }
    let missing = b.pipelines.iter().filter(|p| !make::now(p)).count();
    if missing > 0 {
        b.off = true;
        tracing::warn!(
            missing,
            of = b.pipelines.len(),
            "the ray-tracing structure builder stays off: not all of its programs have a host pipeline, and its stages run all or none"
        );
        return false;
    }
    tracing::info!(
        pipelines = b.pipelines.len(),
        "the ray-tracing structure builder runs: all of its programs have host pipelines"
    );
    b.whole = true;
    true
}

/// Whether `VICTORY_BVH_BUILDER=1` lets the structure builder run.
fn builder_allowed() -> bool {
    static ALLOWED: OnceLock<bool> = OnceLock::new();
    *ALLOWED.get_or_init(|| std::env::var_os("VICTORY_BVH_BUILDER").is_some_and(|v| v == "1"))
}

/// Whether the structure builder may still run in this run: allowed, and
/// not turned off. Unlike [`builder_running`], true before its first
/// dispatch: what its first build reads must be there.
fn builder_may_run() -> bool {
    builder_allowed() && !BUILDER.lock().unwrap_or_else(|e| e.into_inner()).off
}

/// Whether the prebuild leaves out the pipeline of `shaders`: one of a
/// group of ray-tracing passes `VICTORY_RT_LEAVE_OUT` leaves out
/// (`leave_out`) while the structure builder cannot run.
fn rt_left_out_shaders(shaders: &[Arc<Shader>]) -> bool {
    leave_out::on()
        && leave_out::group_of(shaders).is_some_and(|g| leave_out::left_out(g, builder_may_run(), host_tracer_hits()))
}

/// What a pipeline of `shaders` is to the probes' light tally
/// (`crate::host_rt_light`): one of the title's tracers, by hash, or a
/// resolve; none without the tally.
#[cfg(feature = "diagnostics")]
fn light_role_of(shaders: &[Arc<Shader>]) -> Option<crate::host_rt_light::Role> {
    use crate::host_rt_light::Role;
    if !crate::host_rt_light::on() {
        return None;
    }
    let [shader] = shaders else { return None };
    if shader.stage != "compute" {
        return None;
    }
    if let Some(hash) = leave_out::TRACERS.iter().find(|h| **h == shader.hash) {
        let spliced = victory_shader::splice::spliced_named(hash).is_some();
        return Some(Role::Tracer { hash, spliced });
    }
    (leave_out::group_of(shaders) == Some(leave_out::Group::Resolves)).then_some(Role::Resolve)
}

/// What the title's pipeline `this` is to the probes' light tally
/// (diagnostics).
#[cfg(feature = "diagnostics")]
pub(crate) fn light_role(this: This) -> Option<crate::host_rt_light::Role> {
    if this.is_null() {
        return None;
    }
    pipeline(this).light_role
}

/// Whether a host tracer hits host structures in this run
/// (`VICTORY_HOST_RT=probes`: the spliced screen-probe tracer): then the
/// passes that shade hits are not idle (`leave_out`).
fn host_tracer_hits() -> bool {
    crate::host_rt::on() && victory_shader::splice::probes_on()
}

/// Whether a console program can store to buffer memory: it has a buffer,
/// typed-buffer, scalar-memory, flat or global store or atomic, or code
/// that is not all known (an instruction of those kinds outside our table,
/// an indirect jump, code that does not decode). Stores to textures
/// (image instructions) and to the program's own scratch memory do not
/// count: neither reaches a buffer's host copy. After upstream #413,
/// which leaves scalar-memory stores out and counts image stores.
fn stores(program: &victory_shader::NativeProgram) -> bool {
    use victory_shader::gfx10::{Encoding, decode};
    let Ok(code) = decode(&program.code) else {
        return true;
    };
    code.iter().any(|i| {
        let name = i.name();
        match i.encoding {
            Encoding::Mubuf
            | Encoding::Mtbuf
            | Encoding::Smem
            | Encoding::Flat
            | Encoding::Global => name.is_none_or(|n| {
                (n.contains("store") || n.contains("atomic")) && !n.contains("scratch")
            }),
            Encoding::Sop1 => name.is_none_or(|n| matches!(n, "s_setpc_b64" | "s_swappc_b64")),
            _ => false,
        }
    })
}

/// Whether a console program can store to memory by address, which the
/// translation turns into stores through the directory of title memory
/// (`crate::memory`): a global or flat store or atomic (not to scratch), a
/// scalar-memory store or atomic, or code that is not all known (as
/// [`stores`]). Stores through buffer descriptors (`buffer_*`, `tbuffer_*`)
/// go to the views the descriptors name, never to that directory.
fn stores_by_address(program: &victory_shader::NativeProgram) -> bool {
    use victory_shader::gfx10::{Encoding, decode};
    let Ok(code) = decode(&program.code) else {
        return true;
    };
    code.iter().any(|i| {
        let name = i.name();
        match i.encoding {
            Encoding::Smem | Encoding::Flat | Encoding::Global => name.is_none_or(|n| {
                (n.contains("store") || n.contains("atomic")) && !n.contains("scratch")
            }),
            Encoding::Sop1 => name.is_none_or(|n| matches!(n, "s_setpc_b64" | "s_swappc_b64")),
            _ => false,
        }
    })
}

#[repr(C)]
struct Pipeline {
    object: Object,
    packet: [u32; 8],
    /// Each used stage's container.
    shaders: Vec<Arc<Shader>>,
    /// Whether a list has bound it yet (its shaders are logged then).
    bound: std::sync::atomic::AtomicBool,
    /// What its host pipeline is made from, and the host pipeline once made
    /// (by a worker: the title may release the pipeline meanwhile).
    host: Arc<make::Pending>,
    /// One of the ray-tracing structure builder's ([`Builder`]).
    builder: bool,
    /// It tells the screen probes which rays to trace ([`probe_rays`]).
    probe_rays: bool,
    /// Its group of ray-tracing passes, when `VICTORY_RT_LEAVE_OUT` leaves
    /// out any (`leave_out`); else none.
    rt_group: Option<leave_out::Group>,
    /// What it is to the probes' light tally (`crate::host_rt_light`,
    /// diagnostics with `VICTORY_HOST_RT=probes`).
    #[cfg(feature = "diagnostics")]
    light_role: Option<crate::host_rt_light::Role>,
    /// Its programs as [`hashes`] says them, made at the first [`names`]:
    /// what a launch ring keeps (`crate::launches`), so that a line said
    /// after the title released the pipeline reads no freed memory.
    #[cfg(feature = "diagnostics")]
    names: std::sync::OnceLock<Arc<str>>,
}
const _: () = assert!(offset_of!(Pipeline, packet) == 0x10);

/// Stage names, in description order.
const GRAPHICS_STAGES: [&str; 5] = ["vertex", "pixel", "domain", "hull", "geometry"];

fn pipeline<'a>(this: This) -> &'a Pipeline {
    // SAFETY: the title passes one of our pipelines.
    unsafe { &*this.cast::<Pipeline>() }
}

/// List method: logs each pipeline's shaders the first time a list binds
/// it, so a run lists the shaders its frames need first.
pub(crate) fn bound(this: This) {
    if this.is_null() {
        return;
    }
    let p = pipeline(this);
    if p.bound.swap(true, std::sync::atomic::Ordering::Relaxed) {
        return;
    }
    let frame = crate::frame::current();
    for shader in &p.shaders {
        tracing::info!(pipeline = ?this, frame, stage = shader.stage, size = shader.container.len(), hash = %shader.hash, "first bind");
        // The frame the listing and target dumps count (as draw.rs does).
        #[cfg(feature = "diagnostics")]
        {
            crate::capture::shader_bound(&shader.hash, crate::queue::presented() + 1);
            crate::loop_caps::first_bind(&shader.hash, &shader.container, crate::queue::presented() + 1);
        }
    }
}

/// The hashes of a title pipeline's shaders, for the log.
pub(crate) fn hashes(this: This) -> String {
    if this.is_null() {
        return "none".to_owned();
    }
    let p = pipeline(this);
    p.shaders.iter().map(|s| format!("{} {}", s.stage, s.hash)).collect::<Vec<_>>().join(", ")
}

/// [`hashes`] of a live title pipeline, made once and shared: a launch
/// ring keeps it past the pipeline's release (`crate::launches`). None
/// for no pipeline.
#[cfg(feature = "diagnostics")]
pub(crate) fn names(this: This) -> Option<Arc<str>> {
    if this.is_null() {
        return None;
    }
    Some(pipeline(this).names.get_or_init(|| hashes(this).into()).clone())
}

/// The host pipeline of a title pipeline; `None` if one of its shaders does
/// not translate, the host refuses it, or it is still being made (its first
/// use starts that, see [`make`]).
pub(crate) fn host_pipeline<'a>(this: This) -> Option<&'a host::HostPipeline> {
    if this.is_null() {
        return None;
    }
    make::ready(&pipeline(this).host)
}

/// Whether a worker has made the host pipeline of `this` (or found it
/// cannot be made); asks for nothing (a replay waits for its pipelines).
#[cfg(feature = "diagnostics")]
#[cfg_attr(windows, allow(dead_code))]
pub(crate) fn host_made(this: This) -> bool {
    this.is_null() || make::done(&pipeline(this).host)
}

/// Host pipelines queued and not made yet.
pub(crate) fn making() -> u64 {
    make::waiting()
}

/// Draws and dispatches dropped since the last [`take_drops`], by reason
/// (diagnostics).
#[cfg(feature = "diagnostics")]
static DROPS: Mutex<Option<HashMap<String, u64>>> = Mutex::new(None);

/// Shader hashes as printed in the pipeline diagnostics.
#[cfg(feature = "diagnostics")]
fn parse_skip_hashes(value: &str) -> Vec<String> {
    value
        .split(',')
        .map(str::trim)
        .filter(|hash| !hash.is_empty())
        .filter_map(|hash| {
            if hash.len() == 16 && hash.bytes().all(|byte| byte.is_ascii_hexdigit()) {
                Some(hash.to_ascii_lowercase())
            } else {
                tracing::warn!(
                    hash,
                    "VICTORY_SKIP_PIPELINES expects 16-digit shader hashes"
                );
                None
            }
        })
        .collect()
}

#[cfg(feature = "diagnostics")]
fn skipped_shader(p: &Pipeline) -> Option<&str> {
    static HASHES: OnceLock<Vec<String>> = OnceLock::new();
    let hashes = HASHES.get_or_init(|| {
        let value = std::env::var("VICTORY_SKIP_PIPELINES").unwrap_or_default();
        parse_skip_hashes(&value)
    });
    if hashes.is_empty() {
        return None;
    }
    p.shaders
        .iter()
        .find(|shader| hashes.contains(&shader.hash))
        .map(|shader| shader.hash.as_str())
}

#[cfg(feature = "diagnostics")]
pub(crate) fn is_skipped(this: This) -> bool {
    !this.is_null() && skipped_shader(pipeline(this)).is_some()
}

/// Counts a draw or dispatch of `this` intentionally skipped or dropped
/// for want of a host pipeline (diagnostics).
#[cfg(feature = "diagnostics")]
pub(crate) fn note_drop(this: This) {
    let why = if this.is_null() {
        Some("no pipeline set".to_owned())
    } else {
        let p = pipeline(this);
        skipped_shader(p)
            .map(|hash| format!("skipped shader {hash}"))
            .or_else(|| make::missing(&p.host))
    };
    if let Some(why) = why {
        note_why(why);
    }
}

/// Counts a draw or dispatch dropped for `why` (diagnostics).
#[cfg(feature = "diagnostics")]
pub(crate) fn note_why(why: String) {
    crate::capture::op(0, || format!("DROPPED {why}"));
    let mut drops = DROPS.lock().unwrap_or_else(|e| e.into_inner());
    *drops.get_or_insert_with(HashMap::new).entry(why).or_default() += 1;
}

/// The drops counted since the last call, most first (diagnostics).
#[cfg(feature = "diagnostics")]
pub(crate) fn take_drops() -> Vec<(String, u64)> {
    let drops = DROPS.lock().unwrap_or_else(|e| e.into_inner()).take();
    let mut drops: Vec<(String, u64)> = drops.into_iter().flatten().collect();
    // Frame reports only show the first 40 reasons. Keep ties ordered so
    // a HashMap iteration order change cannot change which reasons appear.
    drops.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    drops
}

/// The stage's container, if it has one.
fn copy(stage: &'static str, code: &Bytecode) -> Option<Arc<Shader>> {
    if code.code.is_null() || code.size == 0 {
        return None;
    }
    // SAFETY: the title passes `size` bytes of shader code.
    Some(shader(stage, unsafe {
        std::slice::from_raw_parts(code.code, code.size)
    }))
}

fn hand_out(
    shaders: Vec<Arc<Shader>>,
    graphics: Option<Box<host::GraphicsState>>,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    tracing::trace!(?shaders, "pipeline state");
    let builder = of_builder(&shaders);
    let probe_rays = probe_rays(&shaders);
    let rt_group = if leave_out::on() { leave_out::group_of(&shaders) } else { None };
    let mut pending = make::Pending::new(shaders.clone(), graphics);
    // The builder's pipelines are made together at its first dispatch,
    // not from recipes.
    pending.recorded = !builder;
    // The one the prebuild made or queued under the same key, if any (never
    // for the builder): then not started again here.
    let host = prebuild::adopt(pending);
    // A pass left out for the whole run is not made ahead of its use,
    // which never comes.
    if !rt_group.is_some_and(|g| leave_out::left_out(g, builder_may_run(), host_tracer_hits())) {
        make::early(&host);
    }
    if builder {
        // Another stage: the group is looked at again at its next dispatch.
        let mut b = BUILDER.lock().unwrap_or_else(|e| e.into_inner());
        b.pipelines.push(host.clone());
        b.whole = false;
    }
    let pipeline = Box::new(Pipeline {
        object: Object::new(&FUNCTIONS),
        packet: [0; 8],
        host,
        builder,
        probe_rays,
        rt_group,
        #[cfg(feature = "diagnostics")]
        light_role: light_role_of(&shaders),
        #[cfg(feature = "diagnostics")]
        names: std::sync::OnceLock::new(),
        shaders,
        bound: std::sync::atomic::AtomicBool::new(false),
    });
    object::hand_out(PIPELINE, pipeline, iid, &PIPELINE_IIDS, out)
}

/// Device method.
pub(crate) extern "win64" fn create_graphics(
    _: This,
    desc: *const GraphicsHead,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    let stages = GRAPHICS_STAGES.iter().zip(&desc.stages);
    let shaders = stages.filter_map(|(s, c)| copy(s, c)).collect();
    hand_out(
        shaders,
        None,
        iid,
        out,
    )
}

/// Device method.
pub(crate) extern "win64" fn create_compute(
    _: This,
    desc: *const ComputeHead,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    hand_out(
        copy("compute", &desc.stage).into_iter().collect(),
        None,
        iid,
        out,
    )
}

/// Device method 0x1f0: the plain compute description plus console
/// extensions `(desc, extension count, extensions, iid, out)`.
/// shortcut: the extensions (console shader settings) are ignored, as is
/// the rest of the description.
pub(crate) extern "win64" fn create_compute_x(
    this: This,
    desc: *const ComputeHead,
    _extensions: u32,
    _extended: *const u8,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    create_compute(this, desc, iid, out)
}

/// A pipeline described as a stream: its size and the subobjects, each a
/// type then its data, padded to 8 bytes.
#[repr(C)]
pub(crate) struct StreamDesc {
    size: usize,
    stream: *const u8,
}

/// A subobject type's size (type included), and the stage it is if it is a
/// shader. The console numbers amplification and mesh shaders 23 and 24
/// (PC: 24 and 25); its own types from 25 on are not sized yet.
pub(crate) fn subobject(kind: u32) -> Option<(usize, Option<&'static str>)> {
    let stage = |name| Some((24, Some(name)));
    match kind {
        1 => stage("vertex"),
        2 => stage("pixel"),
        3 => stage("domain"),
        4 => stage("hull"),
        5 => stage("geometry"),
        6 => stage("compute"),
        23 => stage("amplification"),
        24 => stage("mesh"),
        0 => Some((16, None)),
        12 | 19 => Some((24, None)),
        7 | 15 => Some((40, None)),
        8 => Some((336, None)),
        10 => Some((48, None)),
        11 => Some((56, None)),
        17 => Some((16, None)),
        21 => Some((64, None)),
        22 => Some((32, None)),
        9 | 13 | 14 | 16 | 18 | 20 => Some((8, None)),
        _ => None,
    }
}

/// Device method: a pipeline from a stream; the shaders are kept, and the
/// graphics state for the host pipeline.
pub(crate) extern "win64" fn create_stream(
    _: This,
    desc: *const StreamDesc,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    if desc.stream.is_null() {
        return E_INVALIDARG;
    }
    let mut shaders = Vec::new();
    let mut graphics = host::GraphicsState::default();
    let mut at = 0;
    while at + 8 <= desc.size {
        // SAFETY: inside the stream the title passes.
        let kind = unsafe { desc.stream.add(at).cast::<u32>().read_unaligned() };
        let Some((size, stage)) = subobject(kind) else {
            tracing::warn!(
                kind,
                at,
                "pipeline subobject of unknown size; the rest is ignored"
            );
            break;
        };
        if let Some(stage) = stage {
            // SAFETY: a shader subobject has its bytecode at +8.
            let code = unsafe { &*desc.stream.add(at + 8).cast::<Bytecode>() };
            shaders.extend(copy(stage, code));
        }
        // SAFETY: a whole subobject of this kind lies at `at`.
        unsafe {
            graphics.read(kind, desc.stream.add(at))
        };
        at += size;
    }
    hand_out(
        shaders,
        Some(Box::new(graphics)),
        iid,
        out,
    )
}

extern "win64" fn query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    let found = object::is(iid, &PIPELINE_IIDS).then_some(this);
    object::answer(PIPELINE, iid, found, out)
}
extern "win64" fn release(this: This) -> u32 {
    object::release_boxed::<Pipeline>(this)
}

/// IUnknown 3, object 4, device child 1, pipeline 3.
static FUNCTIONS: Table<24> = {
    let mut f = object::d3d12_object(object::missing_table::<PIPELINE, 24>());
    f[0] = query as *const ();
    f[2] = release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    Table(f)
};

pub(crate) mod host;
pub(crate) mod leave_out;
mod library;
mod make;
mod prebuild;
mod recipe;
mod samplers;
mod screen;

/// Lets the pipeline library's mapped file go from memory when no pipeline
/// has loaded for a while (`library::trim`); called by the host's sweep.
pub(crate) fn trim_library() {
    library::trim();
}

/// The pipeline library's part of the report when the host device is
/// removed (`library::removal_note`).
pub(crate) fn library_removal_note() -> String {
    library::removal_note()
}

/// Keeps compiled host pipelines, and the list of title pipelines to start
/// early, in `dir` (a folder of the cache) across runs.
pub fn use_pipeline_cache(dir: std::path::PathBuf) {
    library::use_pipeline_cache(dir);
}

/// Records what each host pipeline the title asks for is made from
/// (`recipe`), beside the pipeline cache, in a file of the title build
/// whose executable has the BLAKE3 `title` (hex). Not called, or with
/// `VICTORY_PREBUILD_RECORD=0`, nothing is recorded.
pub fn record_recipes(title: &str) {
    recipe::record_for(title);
}

/// Before the title starts: the host pipelines of the recipes recorded for
/// the title build whose executable has the BLAKE3 `title` (hex), on the
/// current console model, made (`VICTORY_PREBUILD=wait`, a line on the
/// console every second, for up to `VICTORY_PREBUILD_LIMIT_S` seconds) or
/// queued for the pipeline workers (`start`); the title's pipelines of the
/// same keys then take them (`prebuild`). `VICTORY_PREBUILD=0` or unset,
/// the default: nothing is done and no host device is made here.
pub fn prebuild(title: &str) {
    prebuild::run(title);
}

pub use prebuild::Made;

/// `victory prebuild --make`: the `VICTORY_PREBUILD=wait` prebuild of the
/// recipes recorded for the title build whose executable has the BLAKE3
/// `title` (hex), on the current console model, with no title after it:
/// the same host device, plan, threads, pause and library save as a
/// title's (`prebuild`), with no limit unless `VICTORY_PREBUILD_LIMIT_S`
/// is set and nothing queued for the pipeline workers. `window`: its
/// progress shown in a window too (Linux). `VICTORY_PREBUILD` is not read.
/// The caller ends the process ([`end_prebuild_only`]).
pub fn prebuild_only(title: &str, window: bool) -> Result<Made, String> {
    prebuild::only(title, window)
}

/// After [`prebuild_only`]: waits for whatever went to the card and ends
/// the process with `code` at once, as the title's ending does (no exit
/// handlers: the host driver's faulted under threads still inside it).
pub fn end_prebuild_only(code: i32) -> ! {
    if let Some(host) = crate::host::host()
        && let Ok(list) = host.new_list()
    {
        list.close();
        host.execute(&[&list]);
    }
    victory_loader::ending::end(code)
}

pub use recipe::RecipeCheck;

/// The recipe files in the pipeline cache's folder `dir` (`recipe`), by
/// name.
pub fn recipe_files(dir: &std::path::Path) -> Vec<std::path::PathBuf> {
    recipe::files(dir)
}

/// Checks offline whether each recipe of the recipe file `file` gives its
/// host pipeline (`victory prebuild --check`): its containers from the
/// pipeline cache's folder `dir`, their translations from the shader
/// cache through `shaders`, its state decoded, its title pipeline key
/// computed again and looked up in `dir`'s early list, its root signature
/// rebuilt. Nothing is translated or written, and no host device is made:
/// from here on this process has none (formats the host may refuse to
/// render to are taken as refused, as on NVIDIA). Root signatures are
/// serialised by the host's library where there is one (on Linux,
/// vkd3d-proton's at `VICTORY_VKD3D`); else they are not, and the check
/// says why. `list`: each recipe not described is named. Not under
/// `VICTORY_SHADER_SWAP`, whose replacements are not the recorded
/// containers.
pub fn check_recipes(
    file: &std::path::Path,
    dir: &std::path::Path,
    shaders: &crate::shader_cache::Lookup,
    list: bool,
) -> anyhow::Result<RecipeCheck> {
    // The shaders would be the replacements, not the recorded containers
    // (and the shader cache's key another).
    anyhow::ensure!(
        std::env::var_os("VICTORY_SHADER_SWAP").is_none(),
        "VICTORY_SHADER_SWAP is set: the check would look up its replacements, not the recorded containers"
    );
    anyhow::ensure!(crate::host::stay_offline(), "a host device was made before the offline check");
    crate::resource::assume_stand_ins();
    #[cfg(not(windows))]
    let roots_skipped = victory_shader::hostlib::d3d12().err().map(str::to_owned);
    #[cfg(windows)]
    let roots_skipped = None;
    let early = std::fs::read_to_string(dir.join(library::EARLY_FILE)).unwrap_or_default();
    let early = early.lines().filter(|l| !l.is_empty()).map(str::to_owned).collect();
    let mut check = recipe::check(file, dir, shaders, &early, roots_skipped.is_none(), list)?;
    check.roots_skipped = roots_skipped;
    Ok(check)
}

/// Saves the pipeline cache now if anything was added (at the end of a run).
pub fn save_pipeline_cache() {
    library::save(true);
}

/// Stops the pipeline workers before the process ends (`make::stop`): no
/// more are started, those being made are finished, waited for up to
/// `limit` (`progress` is told how many are busy, about every second).
/// Whether none is busy now.
#[cfg(all(feature = "diagnostics", not(windows)))]
pub(crate) fn stop_workers(limit: std::time::Duration, progress: &mut dyn FnMut(u64)) -> bool {
    make::stop(limit, progress)
}

#[cfg(test)]
mod tests {
    fn program(words: &[u32]) -> victory_shader::NativeProgram {
        victory_shader::NativeProgram {
            stage: victory_shader::HwStage::Cs,
            wave64: false,
            vgprs: 256,
            layout: Vec::new(),
            used: Vec::new(),
            io: victory_shader::native::StageIo::None,
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        }
    }

    /// A program stores by address (through the directory of title memory)
    /// only with a global store or atomic, or code not all known; a store
    /// through a buffer descriptor stores to buffers, not by address.
    #[test]
    fn stores_by_address_are_global_stores_and_unknown_code() {
        use super::{stores, stores_by_address};
        const S_ENDPGM: u32 = 0xBF81_0000;
        // global_load_dword v2, v0, off
        let load = program(&[0xDC30_8000, 0x027D_0000, S_ENDPGM]);
        // global_store_dword v0, v2, off
        let store = program(&[0xDC70_8000, 0x007D_0200, S_ENDPGM]);
        // buffer_store_dword v2, off, s[0:3], 0
        let buffer = program(&[0xE070_0000, 0x8000_0200, S_ENDPGM]);
        // s_setpc_b64 s[0:1]
        let jump = program(&[0xBE80_2000, S_ENDPGM]);
        let unknown = program(&[0xFFFF_FFFF]);
        assert_eq!((stores(&load), stores_by_address(&load)), (false, false));
        assert_eq!((stores(&store), stores_by_address(&store)), (true, true));
        assert_eq!((stores(&buffer), stores_by_address(&buffer)), (true, false));
        assert_eq!((stores(&jump), stores_by_address(&jump)), (true, true));
        assert!(stores_by_address(&unknown));
    }

    /// The title's reflection tracer (`VICTORY_REFLECT_RAYS_CONTAINER`, the
    /// container of 6d7fe7745ab9c6d8) stores to buffers but not by address:
    /// the copies of title memory its spliced form reads the hits'
    /// vertices from are not declared written by its dispatches.
    #[test]
    fn the_reflection_tracer_does_not_store_by_address() {
        let Some(path) = std::env::var_os("VICTORY_REFLECT_RAYS_CONTAINER") else {
            eprintln!("VICTORY_REFLECT_RAYS_CONTAINER names no container; skipped");
            return;
        };
        let host = victory_shader::emit::HostShader {
            stage: victory_shader::HwStage::Cs,
            dxil: Vec::new(),
            user_data: Vec::new(),
            samplers: Vec::new(),
            static_samplers: Vec::new(),
            root_cbvs: Vec::new(),
            root_srvs: Vec::new(),
            root_uavs: Vec::new(),
            root_indexed_views: Vec::new(),
        };
        let t = super::translate_by(&std::fs::read(path).unwrap(), |_| Ok(host)).unwrap();
        assert!(t.stores);
        assert!(!t.address_stores);
    }

    #[test]
    fn probe_rays_by_name_and_stage() {
        use super::{probe_rays, shader};
        // Containers are shared by content, so each stage gets bytes of its own.
        let compute = shader("compute", b"DXBC CS_ScreenProbes_ActivateRays_d60186e6_Wrapped");
        let pixel = shader("pixel", b"DXBC PS CS_ScreenProbes_ActivateRays_test_Wrapped");
        let vertex = shader("vertex", b"DXBC VS CS_ScreenProbes_ActivateRays_test_Wrapped");
        assert!(probe_rays(std::slice::from_ref(&compute)));
        assert!(!probe_rays(std::slice::from_ref(&pixel)));
        assert!(!probe_rays(&[shader("compute", b"DXBC CS_ScreenProbes_TemporalResolve_Wrapped")]));
        assert!(!probe_rays(&[vertex, pixel]));
    }

    #[cfg(feature = "diagnostics")]
    #[test]
    fn skip_hashes_accepts_full_hashes_only() {
        assert!(super::parse_skip_hashes(" , ").is_empty());
        assert_eq!(
            super::parse_skip_hashes(" 0123456789ABCDEF, 0123456789abcde, xyz, 0011223344556677,"),
            ["0123456789abcdef", "0011223344556677"]
        );
    }

    /// `VICTORY_SHADER_SWAP` takes the files `VICTORY_SHADER_SAVE` names
    /// containers by (`<hash>.<stage>.cdxil`), and only those.
    #[test]
    fn swap_files_are_named_as_saved_containers() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("0123456789abcdef.pixel.cdxil"), [1, 2]).unwrap();
        std::fs::write(dir.path().join("0123456789abcdef.pixel.dxil"), [3]).unwrap();
        let swaps = super::swap_files(dir.path());
        assert_eq!(swaps.len(), 1);
        assert_eq!(swaps["0123456789abcdef.pixel"], [1, 2]);
        assert!(super::swap_files(&dir.path().join("absent")).is_empty());
    }

    /// The window-glass prefilter's translation, as `victory translate`
    /// shows its bindings: the two tables in user-data dwords 4 and 5, the
    /// point and the bilinear sampler.
    fn prefilter_translation() -> Translated {
        use victory_shader::emit::{HostShader, StaticSampler, UserData};
        use victory_shader::native::RootType;
        let table = |index, slot| UserData { index, slot, root: RootType::Table, dword: 0 };
        let samplers = vec![[0x92, 0x00c0_0000, 0x1400_0000, 0], [0x92, 0x00c0_0000, 0x1850_0000, 0]];
        Translated {
            host: HostShader {
                stage: victory_shader::HwStage::Cs,
                dxil: vec![1, 2, 3],
                user_data: vec![table(4, 0), table(5, 1)],
                static_samplers: samplers.iter().map(|w| StaticSampler::from_words(*w)).collect(),
                samplers,
                root_cbvs: Vec::new(),
                root_srvs: Vec::new(),
                root_uavs: Vec::new(),
                root_indexed_views: Vec::new(),
            },
            used: Vec::new(),
            stores: true,
            address_stores: true,
            stand_in: false,
        }
    }

    /// A compute shader translated already, whose translation has the
    /// immediate samplers of `words` (`s0..` in that order), made anew
    /// each call (not the shared one of its bytes).
    pub(super) fn with_samplers(words: &[[u32; 4]]) -> Arc<Shader> {
        with_translation(words, Vec::new(), Vec::new(), Vec::new())
    }

    /// [`with_samplers`] with none, whose translation reads the root CBVs
    /// `cbvs`, SRVs `srvs` and UAVs `uavs`.
    pub(super) fn with_roots(cbvs: Vec<u8>, srvs: Vec<u8>, uavs: Vec<u8>) -> Arc<Shader> {
        with_translation(&[], cbvs, srvs, uavs)
    }

    fn with_translation(words: &[[u32; 4]], cbvs: Vec<u8>, srvs: Vec<u8>, uavs: Vec<u8>) -> Arc<Shader> {
        use victory_shader::emit::{HostShader, StaticSampler};
        let t = Translated {
            host: HostShader {
                stage: victory_shader::HwStage::Cs,
                dxil: vec![1, 2, 3],
                user_data: Vec::new(),
                static_samplers: words.iter().map(|w| StaticSampler::from_words(*w)).collect(),
                samplers: words.to_vec(),
                root_cbvs: cbvs,
                root_srvs: srvs,
                root_uavs: uavs,
                root_indexed_views: Vec::new(),
            },
            used: Vec::new(),
            stores: true,
            address_stores: true,
            stand_in: false,
        };
        Arc::new(Shader {
            stage: "compute",
            hash: "5a3b1e5000000000".to_owned(),
            full: [0x5a; 32],
            container: Vec::new(),
            resolves_light: false,
            ends_reflections: None,
            draws_sky: false,
            keeps_bounce: false,
            cache_role: crate::cache_rooms::Role::None,
            volume_role: crate::air_cap::Role::None,
            cube_reads: std::sync::atomic::AtomicU32::new(0),
            glass_prepass: None,
            translated: OnceLock::from(Some(t)),
        })
    }

    /// A shuffle of `0..n` from `seed` (xorshift; no crate for it).
    pub(super) fn shuffled(n: usize, seed: u64) -> Vec<usize> {
        let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        let mut v: Vec<usize> = (0..n).collect();
        for i in (1..n).rev() {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            v.swap(i, (x % (i as u64 + 1)) as usize);
        }
        v
    }

    /// The stand-in replaces the prefilter's code on a host of 32-lane
    /// waves only, and only with the switch on; its bindings stay.
    #[test]
    fn the_glass_prefilter_gets_its_stand_in_on_32_lane_hosts() {
        let hash = victory_shader::emit::prefilter::PREFILTER_MIP_HASH;
        let t = super::glass_prefilter_with(hash, prefilter_translation(), true, 32);
        assert!(t.stand_in);
        assert_ne!(t.host.dxil, [1, 2, 3]);
        assert_eq!(t.host.user_data, prefilter_translation().host.user_data);
        for (hash, on, lanes) in [(hash, false, 32), (hash, true, 64), (hash, true, 0), ("0123456789abcdef", true, 32)] {
            let t = super::glass_prefilter_with(hash, prefilter_translation(), on, lanes);
            assert!(!t.stand_in && t.host.dxil == [1, 2, 3], "{hash} {on} {lanes}");
        }
        // Bindings it cannot take: the translation stays.
        let mut other = prefilter_translation();
        other.host.samplers.pop();
        other.host.static_samplers.pop();
        let t = super::glass_prefilter_with(hash, other, true, 32);
        assert!(!t.stand_in && t.host.dxil == [1, 2, 3]);
    }

    use super::*;
    use crate::object::{S_OK, slot};

    fn shaders(p: This) -> Vec<(&'static str, Vec<u8>)> {
        pipeline(p)
            .shaders
            .iter()
            .map(|s| (s.stage, s.container.clone()))
            .collect()
    }

    #[test]
    fn pipelines_keep_their_shaders() {
        let (vs, ps) = ([1u8, 2, 3], [4u8; 5]);
        let none = || Bytecode {
            code: std::ptr::null(),
            size: 0,
        };
        let desc = GraphicsHead {
            root: std::ptr::null(),
            stages: [
                Bytecode {
                    code: vs.as_ptr(),
                    size: vs.len(),
                },
                Bytecode {
                    code: ps.as_ptr(),
                    size: ps.len(),
                },
                none(),
                none(),
                none(),
            ],
        };
        let mut p = std::ptr::null();
        assert_eq!(
            create_graphics(std::ptr::null(), &desc, &PIPELINE_IIDS[0], &mut p),
            S_OK
        );
        assert_eq!(
            shaders(p),
            [("vertex", vs.to_vec()), ("pixel", ps.to_vec())]
        );
        // A second pipeline with the same pixel shader shares its container.
        let mut q = std::ptr::null();
        create_graphics(std::ptr::null(), &desc, &PIPELINE_IIDS[0], &mut q);
        assert!(Arc::ptr_eq(
            &pipeline(p).shaders[1],
            &pipeline(q).shaders[1]
        ));
        assert_eq!(slot::<extern "win64" fn(This) -> u32>(p, 0x10)(p), 0);
    }

    /// The stream layout the title builds (title+0x86f090): root
    /// signature, five shader slots (the first a mesh shader), blend, sample
    /// mask, rasterizer, depth-stencil 1, sample description, input layout,
    /// topology, render target and depth formats: 0x2b0 bytes.
    #[test]
    fn streams_yield_their_shaders() {
        let (ms, ps) = ([9u8; 7], [4u8; 5]);
        let mut stream = vec![0u8; 0x2b0];
        let mut put = |at: usize, v: u64| stream[at..at + 8].copy_from_slice(&v.to_le_bytes());
        for (at, kind) in [
            (0x10, 24),
            (0x28, 2),
            (0x40, 3),
            (0x58, 4),
            (0x70, 5),
            (0x88, 8),
            (0x1d8, 9),
            (0x1e0, 10),
            (0x210, 21),
            (0x250, 17),
            (0x260, 12),
            (0x278, 14),
            (0x280, 15),
            (0x2a8, 16),
        ] {
            put(at, kind);
        }
        put(0x18, ms.as_ptr() as u64);
        put(0x20, ms.len() as u64);
        put(0x30, ps.as_ptr() as u64);
        put(0x38, ps.len() as u64);
        // Topology type 3 (triangles), one render target of format 28.
        put(0x278, 14 | 3 << 32);
        put(0x280, 15 | 28 << 32);
        put(0x2a0, 1 << 32);
        let desc = StreamDesc {
            size: stream.len(),
            stream: stream.as_ptr(),
        };
        let mut p = std::ptr::null();
        let hr = create_stream(std::ptr::null(), &desc, &PIPELINE_IIDS[0], &mut p);
        assert_eq!(hr, S_OK);
        assert_eq!(shaders(p), [("mesh", ms.to_vec()), ("pixel", ps.to_vec())]);
        {
            let g = pipeline(p).host.graphics.as_deref().unwrap();
            assert_eq!(g.topology.0, 3);
            assert_eq!(
                (g.targets.NumRenderTargets, g.targets.RTFormats[0].0),
                (1, 28)
            );
        }
    }
}
