//! The prebuild (tools/pipeline-prebuild-plan-2026-11-26.md, stage 4):
//! before the title starts, the host pipelines of the recipes past runs
//! recorded (`super::recipe`) are made, or queued for the pipeline
//! workers, in the title's own process. A title pipeline created later
//! whose key is one of theirs takes that host pipeline ([`adopt`]) instead
//! of having its own made: its draws find it made, or being made since
//! before the title began loading. Without a prebuild that happened only
//! for the pipelines of the early list, and only once the title created
//! them; with the driver's cache cold or after a translator change, the
//! title's first world frames dropped 16,000 to 37,000 draws whose
//! pipelines were still being made (runs oldctl and fbrec).
//!
//! `VICTORY_PREBUILD`:
//! - `0` or unset (the default): no prebuild; nothing changes.
//! - `start`: every recipe's pipeline is queued for the workers as an
//!   early pipeline is (`make::queue_early`), and the title starts at
//!   once.
//! - `wait`: they are made before the title starts, by
//!   `VICTORY_PREBUILD_THREADS` threads (default: as many as the pipeline
//!   workers, with their stacks), with a line on the console every second.
//!   After `VICTORY_PREBUILD_LIMIT_S` seconds (default 300) no more is
//!   waited for: those not made yet are queued as with `start`, and the
//!   title starts. The pipeline library is saved at the end.
//!
//! Each thread waits while the launcher's pause file is there
//! (`queue::hold_while_asked`, the watchdog's temperature pause) before
//! each pipeline. The process is the title's, under the same guards.
//!
//! A recipe whose container is missing or damaged, whose state does not
//! decode, or of a plain graphics description (no host pipeline is made
//! for those) is left out. None is built under `VICTORY_SHADER_SWAP`
//! (whose replacements are not the recorded containers), and the
//! ray-tracing structure builder's pipelines, never recorded, are never
//! adopted either: they are made together at its first dispatch. Nor is
//! a pipeline the prebuild made with no host pipeline: the title's own is
//! made again, as without a prebuild. Nor are the ray-tracing passes
//! `VICTORY_RT_LEAVE_OUT` leaves out (`super::leave_out`), which never run.
//!
//! `VICTORY_SAMPLER_ORDER=1` (off by default) runs the sampler pass
//! (`super::samplers`) first, in either mode.
//!
//! `victory prebuild --make` ([`only`]) is the `wait` prebuild with no
//! title: the same host device, recipe file, pipelines (the one [`plan`]
//! for every mode), sampler pass, threads, pause and library save, then
//! the process ends. Unlike `wait` it has no limit unless
//! `VICTORY_PREBUILD_LIMIT_S` is set, and what it did not make is not
//! queued (no worker is ever started); its line every second adds an
//! estimate of the time left, and with `--window` a window shows the
//! progress (`super::screen`). `VICTORY_PREBUILD` is not read.
//!
//! `VICTORY_LOADING_SCREEN=1` (off when unset): the `wait` prebuild's
//! progress shown in the title's window too, before the title's first
//! instruction and only while it runs (`super::screen`, drawn with clears
//! into the swap chain's back buffer and nothing else); the console line
//! is as without it, and the title starts as before.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use super::Shader;
use super::host::GraphicsState;
use super::library::{ADOPTED, LOAD_MAX_US, LOAD_US, LOADED, MADE};
use super::make::{self, Pending};
use super::recipe::{self, Kind};

/// What `VICTORY_PREBUILD` asks for; `Only`: `victory prebuild --make`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mode {
    Off,
    Start,
    Wait,
    Only,
}

impl Mode {
    /// The mode the switch's value names; `None` for a value that names
    /// none.
    fn of(value: Option<&str>) -> Option<Mode> {
        match value.map(str::trim) {
            None | Some("" | "0") => Some(Mode::Off),
            Some("start") => Some(Mode::Start),
            Some("wait") => Some(Mode::Wait),
            Some(_) => None,
        }
    }
}

/// How long the prebuild waits (`VICTORY_PREBUILD_LIMIT_S`): 300 s unless
/// the value is a number of seconds.
fn limit(value: Option<&str>) -> Duration {
    Duration::from_secs(value.and_then(|v| v.trim().parse().ok()).unwrap_or(300))
}

/// The limit of `mode` for the value `value` of `VICTORY_PREBUILD_LIMIT_S`:
/// [`limit`]'s, but none for `Only` while the switch is unset (it is
/// there to make every pipeline).
fn limit_of(mode: Mode, value: Option<&str>) -> Duration {
    match (mode, value) {
        (Mode::Only, None) => Duration::MAX,
        _ => limit(value),
    }
}

/// How many threads make the pipelines (`VICTORY_PREBUILD_THREADS`): as
/// many as the pipeline workers unless the value is a count above 0.
fn threads(value: Option<&str>) -> usize {
    value
        .and_then(|v| v.trim().parse::<usize>().ok())
        .filter(|&n| n > 0)
        .unwrap_or_else(make::worker_count)
}

/// The pipelines the prebuild made or queued, by title pipeline key; set
/// once, before the title starts.
static PREBUILT: OnceLock<HashMap<String, Arc<Pending>>> = OnceLock::new();

/// Keeps `pipelines` for [`adopt`]; whether they are kept (only the first
/// set is).
fn keep(pipelines: &[Arc<Pending>]) -> bool {
    PREBUILT.set(pipelines.iter().map(|p| (p.key.clone(), p.clone())).collect()).is_ok()
}

/// At the title's creation of a pipeline (`super::hand_out`): the
/// pipeline the prebuild has under `p`'s key, counted in [`ADOPTED`], else
/// `p`. Without a prebuild this is one look at an empty cell.
pub(super) fn adopt(p: Pending) -> Arc<Pending> {
    match adopted(PREBUILT.get(), &p) {
        Some(prebuilt) => {
            ADOPTED.fetch_add(1, Ordering::Relaxed);
            prebuilt
        }
        None => Arc::new(p),
    }
}

/// The pipeline of `prebuilt` that the title's `p` takes: the one with
/// its key. Two title pipelines of one key have the same shaders, in the
/// same order, and the same graphics state as the host pipeline sees it
/// (`GraphicsState::describe`), so the same host pipeline. None for a
/// pipeline of the structure builder (not recorded), whose pipelines are
/// made together, and for one the prebuild made with no host pipeline: the
/// title's is then made again, as without a prebuild, so a refusal of the
/// prebuild's alone (the host short of memory while its threads all
/// compiled) is not kept for the whole run.
fn adopted(prebuilt: Option<&HashMap<String, Arc<Pending>>>, p: &Pending) -> Option<Arc<Pending>> {
    if !p.recorded {
        return None;
    }
    prebuilt?.get(&p.key).filter(|q| !make::refused(q)).cloned()
}

/// What reading a recipe file gave: its recipes, and those left out for a
/// container missing or damaged, a state that does not decode, a plain
/// graphics description, or a key another recipe gave already.
#[derive(Debug, Default, PartialEq, Eq)]
struct Read {
    recipes: usize,
    missing: usize,
    damaged: usize,
    undecoded: usize,
    plain: usize,
    same: usize,
}

/// The pipelines of the recipe file `file`'s recipes, their containers
/// read from the pipeline cache's folder `dir` (each once), one per key;
/// why the file gives none.
fn pipelines(file: &Path, dir: &Path) -> Result<(Vec<Arc<Pending>>, Read), String> {
    let bytes = std::fs::read(file).map_err(|e| format!("{}: {e}", file.display()))?;
    let (_, records) =
        recipe::parse(&bytes).ok_or_else(|| format!("{} is damaged or of another version", file.display()))?;
    let mut read = Read {
        recipes: records.len(),
        ..Read::default()
    };
    // Each container read, or why it was not.
    let mut containers: HashMap<[u8; 32], Result<Arc<Shader>, bool>> = HashMap::new();
    let mut keys = HashSet::new();
    let mut pipelines = Vec::new();
    for r in &records {
        if r.kind == Kind::Graphics {
            read.plain += 1;
            continue;
        }
        let mut shaders = Vec::with_capacity(r.stages.len());
        // Missing (true) or damaged (false), the first such container.
        let mut lacking = None;
        for (stage, full) in &r.stages {
            let stage = recipe::stage_name(*stage).expect("a recipe that parsed names its stages");
            let got = containers.entry(*full).or_insert_with(|| match std::fs::read(recipe::container(dir, full)) {
                Err(_) => Err(true),
                Ok(bytes) if blake3::hash(&bytes) != *full => Err(false),
                Ok(bytes) => Ok(super::shader(stage, &bytes)),
            });
            match got {
                Ok(s) => shaders.push(s.clone()),
                Err(missing) => {
                    lacking.get_or_insert(*missing);
                }
            }
        }
        match lacking {
            Some(true) => read.missing += 1,
            Some(false) => read.damaged += 1,
            None => {
                let state = match r.state.as_deref().map(GraphicsState::decode) {
                    Some(Some(g)) => Some(Box::new(g)),
                    Some(None) => {
                        read.undecoded += 1;
                        continue;
                    }
                    None => None,
                };
                let p = Pending::new(shaders, state);
                if !keys.insert(p.key.clone()) {
                    read.same += 1;
                } else {
                    pipelines.push(Arc::new(p));
                }
            }
        }
    }
    Ok((pipelines, read))
}

/// The library's counters: pipelines loaded and made since `from`, and
/// the milliseconds of its loads since the start (summed over threads)
/// with the longest one.
fn library_since(from: [u64; 2]) -> String {
    let (loaded, made) = (LOADED.load(Ordering::Relaxed), MADE.load(Ordering::Relaxed));
    format!(
        "{} loaded from the library, {} made, library loads {} ms (longest {} ms)",
        loaded.saturating_sub(from[0]),
        made.saturating_sub(from[1]),
        LOAD_US.load(Ordering::Relaxed) / 1000,
        LOAD_MAX_US.load(Ordering::Relaxed) / 1000
    )
}

/// The recipe file a prebuild reads and the pipelines it makes from it.
struct Plan {
    file: PathBuf,
    pipelines: Vec<Arc<Pending>>,
    read: Read,
    /// Pipelines `VICTORY_RT_LEAVE_OUT` leaves out.
    left_out: usize,
    /// The milliseconds the file took to read.
    ms: u128,
}

/// Why a prebuild makes nothing.
#[derive(Debug, PartialEq, Eq)]
enum NoPlan {
    /// `VICTORY_PREBUILD=0` or unset.
    Off,
    /// Said as `prebuild       none: <why>`.
    Line(&'static str),
    /// The recipe file gives none (why).
    Recipes(String),
}

/// What a prebuild of `mode` makes for the title build `title` (BLAKE3
/// hex, cut to 16 characters as the recipe files name it) on `console`,
/// from the recipe file in the pipeline cache's folder `dir`. One plan
/// for every mode that makes pipelines (`Start`, `Wait`, `Only`): a
/// `victory prebuild --make` makes what a title's prebuild with the same
/// switches makes. `swap`: `VICTORY_SHADER_SWAP` is set. `host`: whether
/// there is a host device, asked before any recipe is read (the formats a
/// state decodes to follow what the host can render to, as for the
/// title's own). `left_out`: whether `VICTORY_RT_LEAVE_OUT` leaves out the
/// pipeline of these shaders.
fn plan(
    mode: Mode,
    title: &str,
    console: crate::console::Console,
    dir: Option<&Path>,
    swap: bool,
    host: &dyn Fn() -> bool,
    left_out: &dyn Fn(&[Arc<Shader>]) -> bool,
) -> Result<Plan, NoPlan> {
    if mode == Mode::Off {
        return Err(NoPlan::Off);
    }
    if swap {
        return Err(NoPlan::Line("VICTORY_SHADER_SWAP replaces the recorded containers"));
    }
    let dir = dir.ok_or(NoPlan::Line("no pipeline cache"))?;
    let title: String = title.chars().take(16).collect();
    let file = dir.join(recipe::file_name(&title, console));
    if !host() {
        return Err(NoPlan::Line("no host device"));
    }
    let began = Instant::now();
    let (mut pipelines, read) = pipelines(&file, dir).map_err(NoPlan::Recipes)?;
    // Passes `VICTORY_RT_LEAVE_OUT` leaves out for the whole run are not
    // made (`super::leave_out`).
    let recorded = pipelines.len();
    pipelines.retain(|p| !left_out(&p.shaders));
    Ok(Plan {
        file,
        left_out: recorded - pipelines.len(),
        pipelines,
        read,
        ms: began.elapsed().as_millis(),
    })
}

/// The pipelines a prebuild of `mode` (not `Off`) makes, said on the
/// console and kept for [`adopt`], after the sampler pass
/// (`VICTORY_SAMPLER_ORDER=1`); `None` (said why) when it makes none.
fn prepare(title: &str, mode: Mode) -> Option<Vec<Arc<Pending>>> {
    let dir = super::library::dir();
    let swap = std::env::var_os("VICTORY_SHADER_SWAP").is_some();
    let host = || crate::host::host().is_some();
    let title: String = title.chars().take(16).collect();
    let plan = match plan(mode, &title, crate::console::current(), dir, swap, &host, &super::rt_left_out_shaders) {
        Ok(plan) => plan,
        Err(NoPlan::Off) => return None,
        Err(NoPlan::Line(why)) => {
            println!("prebuild       none: {why}");
            return None;
        }
        Err(NoPlan::Recipes(why)) => {
            println!("prebuild       none: {why}");
            tracing::info!(%why, "no pipeline prebuild");
            // The title's pipelines still meet the file's samplers after
            // them.
            if super::samplers::on()
                && let Some(dir) = dir
            {
                super::samplers::place(dir, &title, &[]);
            }
            return None;
        }
    };
    let Plan {
        file,
        pipelines,
        read,
        left_out,
        ms,
    } = plan;
    let dir = dir.expect("a plan has a pipeline cache");
    if left_out > 0 {
        println!("prebuild       {left_out} ray-tracing passes not made: VICTORY_RT_LEAVE_OUT leaves them out");
    }
    println!(
        "prebuild       {} pipelines of {} recipes in {} ({} with a container missing, {} damaged, \
         {} states that do not decode, {} plain descriptions, {} keys given twice), read in {ms} ms",
        pipelines.len(),
        read.recipes,
        file.display(),
        read.missing,
        read.damaged,
        read.undecoded,
        read.plain,
        read.same,
    );
    tracing::info!(pipelines = pipelines.len(), ?read, ?mode, "pipeline prebuild");
    keep(&pipelines);
    // `VICTORY_SAMPLER_ORDER=1`: the sampler pass, before any pipeline of
    // the recipes is made, in either mode (`super::samplers`). The recipes'
    // translations are looked up first, on the prebuild's threads, for the
    // samplers they add (the prebuild then finds them looked up).
    if super::samplers::on() {
        let looked = Instant::now();
        let threads = threads(std::env::var("VICTORY_PREBUILD_THREADS").ok().as_deref());
        let limit = limit_of(mode, std::env::var("VICTORY_PREBUILD_LIMIT_S").ok().as_deref());
        let translate = |p: &Arc<Pending>| p.shaders.iter().all(|s| s.translated().is_some());
        make_all(&pipelines, threads, limit, &translate, &|_, _| {});
        // Each once, at its first place.
        let mut seen = HashSet::new();
        let shaders: Vec<&Arc<Shader>> =
            pipelines.iter().flat_map(|p| &p.shaders).filter(|s| seen.insert(Arc::as_ptr(s))).collect();
        println!(
            "prebuild       translations of {} shaders looked up in {} ms for the sampler pass",
            shaders.len(),
            looked.elapsed().as_millis()
        );
        super::samplers::place(dir, &title, &shaders);
    }
    Some(pipelines)
}

/// Before the title starts (`super::prebuild`): the prebuild
/// `VICTORY_PREBUILD` asks for, of the recipes of the title build whose
/// executable has the BLAKE3 `title` (hex) on the current console model.
pub(super) fn run(title: &str) {
    let value = std::env::var("VICTORY_PREBUILD").ok();
    let mode = match Mode::of(value.as_deref()) {
        Some(mode) => mode,
        None => {
            println!("prebuild       none: VICTORY_PREBUILD is 0, start or wait, not {value:?}");
            tracing::warn!(?value, "VICTORY_PREBUILD is 0, start or wait; no prebuild");
            return;
        }
    };
    if mode == Mode::Off {
        if super::samplers::on() {
            println!("prebuild       samplers not placed: VICTORY_SAMPLER_ORDER needs VICTORY_PREBUILD=start or wait");
        }
        return;
    }
    let Some(pipelines) = prepare(title, mode) else { return };
    match mode {
        Mode::Off | Mode::Only => {}
        Mode::Start => {
            for p in &pipelines {
                make::queue_early(p);
            }
            println!("prebuild       {} queued for the pipeline workers; the title starts", pipelines.len());
        }
        Mode::Wait => {
            let limit = limit(std::env::var("VICTORY_PREBUILD_LIMIT_S").ok().as_deref());
            let threads = threads(std::env::var("VICTORY_PREBUILD_THREADS").ok().as_deref());
            let screen = if loading_screen(std::env::var("VICTORY_LOADING_SCREEN").ok().as_deref()) {
                super::screen::Screen::start(super::screen::Kind::Title, Progress::begun(pipelines.len()))
            } else {
                None
            };
            let began = Instant::now();
            let shown = |p: Progress| {
                if let Some(screen) = &screen {
                    screen.show(p);
                }
            };
            let [made, refused, _] = wait(&pipelines, threads, limit, false, Some(&shown));
            // The title starts once the last picture is on screen: its own
            // presents then follow ours on the same swap chain.
            if let Some(screen) = screen
                && !screen.end(Progress { done: made, total: pipelines.len(), refused, elapsed: began.elapsed(), finished: true }, Duration::from_secs(10))
            {
                println!("prebuild       the loading screen's last picture is still waiting to be shown; the title starts");
            }
        }
    }
}

/// Whether the title's `wait` prebuild shows its progress in the window
/// (`super::screen`, `Kind::Title`), for the value `value` of
/// `VICTORY_LOADING_SCREEN`: only when it is 1. Off by default: the card
/// runs of the first progress window (`victory prebuild --make`,
/// 2026-12-02) faulted, and the way it draws now has not run on the card.
fn loading_screen(value: Option<&str>) -> bool {
    value.map(str::trim) == Some("1")
}

/// Where a prebuild stands: pipelines done (made or refused) of `total`,
/// those refused, and the time since it began making them.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Progress {
    pub(crate) done: usize,
    pub(crate) total: usize,
    pub(crate) refused: usize,
    pub(crate) elapsed: Duration,
    /// The prebuild is over.
    pub(crate) finished: bool,
}

impl Progress {
    /// Before the first of `total` pipelines.
    pub(crate) fn begun(total: usize) -> Progress {
        Progress {
            done: 0,
            total,
            refused: 0,
            elapsed: Duration::ZERO,
            finished: false,
        }
    }

    /// The time left at the pace so far; `None` before the first pipeline
    /// is done.
    pub(crate) fn left(&self) -> Option<Duration> {
        if self.done >= self.total {
            return Some(Duration::ZERO);
        }
        if self.done == 0 {
            return None;
        }
        Some(self.elapsed.mul_f64((self.total - self.done) as f64 / self.done as f64))
    }

    /// The estimate as the console line says it.
    fn left_text(&self) -> String {
        match self.left() {
            Some(left) => format!("about {} s left", left.as_secs()),
            None => "the time left is not known yet".to_owned(),
        }
    }
}

/// What `victory prebuild --make` did ([`only`]).
#[derive(Clone, Copy, Debug)]
pub struct Made {
    /// Pipelines of the plan, those made (with or without a host
    /// pipeline), those refused among them, and those not begun within
    /// `VICTORY_PREBUILD_LIMIT_S`.
    pub pipelines: usize,
    pub made: usize,
    pub refused: usize,
    pub left: usize,
    pub seconds: f64,
}

/// `victory prebuild --make`: the `wait` prebuild of the title build whose
/// executable has the BLAKE3 `title` (hex) on the current console model,
/// with no title after it (module doc); `window`: its progress shown in a
/// window too (`super::screen`). The library is saved at the end. `Err`
/// when the plan makes nothing (said on the console).
pub(super) fn only(title: &str, window: bool) -> Result<Made, String> {
    let Some(pipelines) = prepare(title, Mode::Only) else {
        return Err("no prebuild: the line above says why".to_owned());
    };
    let limit = limit_of(Mode::Only, std::env::var("VICTORY_PREBUILD_LIMIT_S").ok().as_deref());
    let threads = threads(std::env::var("VICTORY_PREBUILD_THREADS").ok().as_deref());
    let screen = if window {
        super::screen::Screen::start(super::screen::Kind::Only, Progress::begun(pipelines.len()))
    } else {
        None
    };
    let began = Instant::now();
    let shown = |p: Progress| {
        if let Some(screen) = &screen {
            screen.show(p);
        }
    };
    let [made, refused, left] = wait(&pipelines, threads, limit, true, Some(&shown));
    if let Some(screen) = screen {
        screen.end(
            Progress {
                done: made,
                total: pipelines.len(),
                refused,
                elapsed: began.elapsed(),
                finished: true,
            },
            Duration::from_secs(3),
        );
    }
    Ok(Made {
        pipelines: pipelines.len(),
        made,
        refused,
        left,
        seconds: began.elapsed().as_secs_f64(),
    })
}

/// Makes `pipelines` on `threads` threads of their own, a line on the
/// console every second, for up to `limit`; then queues those not made
/// for the workers and saves the library. With `only` (`victory prebuild
/// --make`): the line adds the time left, and those not made are not
/// queued (the process ends). `shown` is given the progress every second
/// (the window, `super::screen`). The pipelines done, those refused among
/// them, and those not begun.
fn wait(
    pipelines: &[Arc<Pending>],
    threads: usize,
    limit: Duration,
    only: bool,
    shown: Option<&dyn Fn(Progress)>,
) -> [usize; 3] {
    let began = Instant::now();
    let from = [LOADED.load(Ordering::Relaxed), MADE.load(Ordering::Relaxed)];
    let progress = |done: usize, refused: usize| {
        let now = Progress {
            done,
            total: pipelines.len(),
            refused,
            elapsed: began.elapsed(),
            finished: false,
        };
        if only {
            println!(
                "prebuild       {done} of {} in {} s: {refused} refused, {}, {}",
                pipelines.len(),
                now.elapsed.as_secs(),
                library_since(from),
                now.left_text()
            );
        } else {
            println!(
                "prebuild       {done} of {} in {} s: {refused} refused, {}",
                pipelines.len(),
                now.elapsed.as_secs(),
                library_since(from)
            );
        }
        if let Some(shown) = shown {
            shown(now);
        }
    };
    let [done, refused, threads] = make_all(pipelines, threads, limit, &make::now, &progress);
    // Those no thread took: to the workers, behind what the title asks for.
    if !only {
        for p in pipelines {
            make::queue_early(p);
        }
    }
    let left = pipelines.len().saturating_sub(done);
    super::library::save(true);
    let seconds = began.elapsed().as_secs_f64();
    let after = if only {
        "not made (VICTORY_PREBUILD_LIMIT_S)"
    } else {
        "left to the workers"
    };
    println!(
        "prebuild       done: {done} of {} made in {seconds:.1} s on {threads} threads, {refused} refused, \
         {left} {after}, {}",
        pipelines.len(),
        library_since(from)
    );
    tracing::info!(
        made = done,
        of = pipelines.len(),
        refused,
        left,
        threads,
        seconds,
        loaded = LOADED.load(Ordering::Relaxed).saturating_sub(from[0]),
        compiled = MADE.load(Ordering::Relaxed).saturating_sub(from[1]),
        "pipeline prebuild done"
    );
    [done, refused, left]
}

/// Makes `pipelines` in order with `make` (whether it gave a host
/// pipeline) on up to `threads` threads, each waiting while the launcher's
/// pause file is there before every pipeline; none is begun once `limit`
/// has passed, and those begun are finished. `progress` is given the
/// pipelines done and refused about every second. The pipelines done,
/// those refused among them, and the threads that ran.
///
/// A panic in `make` counts the pipeline as refused and the thread goes
/// on: unwound, the thread never counted itself out, and the prebuild
/// waited for it for good, the title never starting. A host build that
/// panics never gets here: `super::make` takes it as no host pipeline
/// already. What is left is a panic in the rest of `make` (the sampler
/// pass's look-up of translations): that pipeline stays unmade, to the
/// workers, as it would be without a prebuild.
fn make_all(
    pipelines: &[Arc<Pending>],
    threads: usize,
    limit: Duration,
    make: &(dyn Fn(&Arc<Pending>) -> bool + Sync),
    progress: &dyn Fn(usize, usize),
) -> [usize; 3] {
    let began = Instant::now();
    let next = &AtomicUsize::new(0);
    let done = &AtomicUsize::new(0);
    let refused = &AtomicUsize::new(0);
    let running = &AtomicUsize::new(0);
    let mut ran = 0;
    std::thread::scope(|s| {
        for i in 0..threads.min(pipelines.len()) {
            running.fetch_add(1, Ordering::SeqCst);
            let work = move || {
                loop {
                    // The watchdog's pause first: nothing is made while
                    // the card is too hot.
                    crate::queue::hold_while_asked(crate::queue::PauseSite::Prebuild);
                    if began.elapsed() >= limit {
                        break;
                    }
                    let Some(p) = pipelines.get(next.fetch_add(1, Ordering::Relaxed)) else {
                        break;
                    };
                    let made = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| make(p)));
                    if made.is_err() {
                        tracing::warn!(shaders = ?p.shaders, "prebuild: a panic outside the host build; counted as refused, left to the workers");
                    }
                    if !matches!(made, Ok(true)) {
                        refused.fetch_add(1, Ordering::Relaxed);
                    }
                    done.fetch_add(1, Ordering::Relaxed);
                }
                running.fetch_sub(1, Ordering::SeqCst);
            };
            let spawned = std::thread::Builder::new()
                .name(format!("victory-prebuild-{i}"))
                .stack_size(make::WORKER_STACK)
                .spawn_scoped(s, work);
            match spawned {
                Ok(_) => ran += 1,
                Err(e) => {
                    running.fetch_sub(1, Ordering::SeqCst);
                    tracing::warn!(error = %e, "no prebuild thread");
                }
            }
        }
        let mut said = Instant::now();
        let mut limited = false;
        while running.load(Ordering::SeqCst) > 0 {
            std::thread::sleep(Duration::from_millis(50));
            if !limited && began.elapsed() >= limit {
                limited = true;
                println!(
                    "prebuild       {} s passed (VICTORY_PREBUILD_LIMIT_S): those being made are finished, the rest queued",
                    limit.as_secs()
                );
            }
            if said.elapsed() >= Duration::from_secs(1) {
                said = Instant::now();
                progress(done.load(Ordering::Relaxed), refused.load(Ordering::Relaxed));
            }
        }
    });
    [done.load(Ordering::Relaxed), refused.load(Ordering::Relaxed), ran]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::object::{S_OK, This};
    use crate::pipeline::{
        Bytecode, ComputeHead, PIPELINE_IIDS, StreamDesc, create_compute, create_stream, pipeline,
    };

    #[test]
    fn the_switches_read_as_documented() {
        assert_eq!(Mode::of(None), Some(Mode::Off));
        assert_eq!(Mode::of(Some("0")), Some(Mode::Off));
        assert_eq!(Mode::of(Some("")), Some(Mode::Off));
        assert_eq!(Mode::of(Some("start")), Some(Mode::Start));
        assert_eq!(Mode::of(Some(" wait\n")), Some(Mode::Wait));
        assert_eq!(Mode::of(Some("1")), None);
        assert_eq!(Mode::of(Some("Wait")), None);
        // The loading screen only when asked for (off when unset).
        assert!(!loading_screen(None));
        assert!(!loading_screen(Some("")));
        assert!(!loading_screen(Some("0")));
        assert!(!loading_screen(Some("yes")));
        assert!(loading_screen(Some("1")));
        assert!(loading_screen(Some(" 1\n")));
        assert_eq!(limit(None), Duration::from_secs(300));
        assert_eq!(limit(Some("soon")), Duration::from_secs(300));
        assert_eq!(limit(Some("0")), Duration::ZERO);
        assert_eq!(limit(Some(" 45 ")), Duration::from_secs(45));
        assert_eq!(threads(Some("3")), 3);
        for value in [None, Some("0"), Some("many")] {
            assert_eq!(threads(value), make::worker_count());
        }
    }

    fn pending(stages: &[(&'static str, &[u8])], graphics: Option<GraphicsState>) -> Pending {
        let shaders = stages.iter().map(|&(stage, bytes)| super::super::shader(stage, bytes)).collect();
        Pending::new(shaders, graphics.map(Box::new))
    }

    /// A title pipeline takes the prebuilt one of its key, and only that
    /// one; never one of the structure builder's.
    #[test]
    fn pipelines_are_adopted_by_their_key() {
        let a = Arc::new(pending(&[("compute", b"adopted by key a")], None));
        let b = Arc::new(pending(&[("vertex", b"adopted by key vs"), ("pixel", b"adopted by key ps")], Some(GraphicsState::default())));
        let map: HashMap<String, Arc<Pending>> = [&a, &b].map(|p| (p.key.clone(), (*p).clone())).into();
        let again = pending(&[("compute", b"adopted by key a")], None);
        assert!(Arc::ptr_eq(&adopted(Some(&map), &again).unwrap(), &a));
        let again = pending(&[("vertex", b"adopted by key vs"), ("pixel", b"adopted by key ps")], Some(GraphicsState::default()));
        assert!(Arc::ptr_eq(&adopted(Some(&map), &again).unwrap(), &b));
        // Another state, another stage order, no state, no prebuild.
        let mut g = GraphicsState::default();
        g.topology = windows::Win32::Graphics::Direct3D12::D3D12_PRIMITIVE_TOPOLOGY_TYPE_LINE;
        for other in [
            pending(&[("vertex", b"adopted by key vs"), ("pixel", b"adopted by key ps")], Some(g)),
            pending(&[("pixel", b"adopted by key ps"), ("vertex", b"adopted by key vs")], Some(GraphicsState::default())),
            pending(&[("vertex", b"adopted by key vs"), ("pixel", b"adopted by key ps")], None),
        ] {
            assert!(adopted(Some(&map), &other).is_none());
        }
        assert!(adopted(None, &pending(&[("compute", b"adopted by key a")], None)).is_none());
        let mut builder = pending(&[("compute", b"adopted by key a")], None);
        builder.recorded = false;
        assert!(adopted(Some(&map), &builder).is_none());
        // One the host refused (a stage no host pipeline has): the title's
        // is made again, not handed the refusal.
        let refused = Arc::new(pending(&[("geometry", b"adopted by key gs")], None));
        assert!(!make::now(&refused) && make::refused(&refused));
        let map: HashMap<String, Arc<Pending>> = [(refused.key.clone(), refused.clone())].into();
        assert!(adopted(Some(&map), &pending(&[("geometry", b"adopted by key gs")], None)).is_none());
    }

    /// The prebuild's threads make every pipeline once, in order, and
    /// count those with no host pipeline; past the limit they begin none;
    /// a panic while one is made counts it as refused and ends neither the
    /// thread nor the prebuild.
    #[test]
    fn the_prebuild_makes_each_pipeline_once_within_its_limit() {
        let pipelines: Vec<Arc<Pending>> = (0..40u8)
            .map(|i| Arc::new(pending(&[("geometry", &[b'p', b'b', i])], None)))
            .collect();
        let made = std::sync::Mutex::new(Vec::new());
        let make = |p: &Arc<Pending>| {
            let at = pipelines.iter().position(|q| Arc::ptr_eq(p, q)).unwrap();
            made.lock().unwrap().push(at);
            assert!(at != 7, "a panic while pipeline 7 is made");
            at % 3 != 0
        };
        let [done, refused, threads] = make_all(&pipelines, 4, Duration::from_secs(300), &make, &|_, _| {});
        let mut made = made.into_inner().unwrap();
        made.sort_unstable();
        assert_eq!(made, (0..40).collect::<Vec<_>>());
        // 0, 3, ..., 39 refused, and 7 panicked.
        assert_eq!([done, refused, threads], [40, 15, 4]);
        let never = |_: &Arc<Pending>| -> bool { panic!("nothing is made past the limit") };
        assert_eq!(make_all(&pipelines, 4, Duration::ZERO, &never, &|_, _| {}), [0, 0, 4]);
        assert_eq!(make_all(&[], 4, Duration::from_secs(300), &never, &|_, _| {}), [0, 0, 0]);
    }

    /// A recipe file read back for the prebuild: each recipe's pipeline,
    /// with the key the title's own would have, or why it is left out.
    #[test]
    fn recipe_files_give_their_pipelines() {
        let dir = tempfile::tempdir().unwrap();
        let mut g = GraphicsState::default();
        g.topology = windows::Win32::Graphics::Direct3D12::D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
        let cs = pending(&[("compute", b"recipe files give cs")], None);
        let stream = pending(&[("vertex", b"recipe files give vs"), ("pixel", b"recipe files give ps")], Some(g));
        let head = pending(&[("vertex", b"recipe files give vs"), ("pixel", b"recipe files give ps")], None);
        let missing = pending(&[("compute", b"recipe files give missing")], None);
        let damaged = pending(&[("vertex", b"recipe files give damaged"), ("pixel", b"recipe files give ps")], Some(GraphicsState::default()));
        let undecoded = pending(&[("vertex", b"recipe files give vs"), ("pixel", b"recipe files give ps2")], Some(GraphicsState::default()));
        let all = [&cs, &stream, &head, &missing, &damaged, &undecoded];
        std::fs::create_dir_all(dir.path().join("containers")).unwrap();
        for p in all {
            for s in &p.shaders {
                std::fs::write(recipe::container(dir.path(), &s.full), &s.container).unwrap();
            }
        }
        std::fs::remove_file(recipe::container(dir.path(), &missing.shaders[0].full)).unwrap();
        std::fs::write(recipe::container(dir.path(), &damaged.shaders[0].full), b"other bytes").unwrap();
        let mut records: Vec<_> = all.iter().map(|p| recipe::Recipe::of(p).unwrap()).collect();
        records[5].state = Some(vec![1, 2, 3]);
        // The stream twice: one pipeline.
        records.push(records[1].clone());
        let file = dir.path().join("recipes.bin");
        std::fs::write(&file, recipe::file_bytes(3, records)).unwrap();

        let (got, read) = pipelines(&file, dir.path()).unwrap();
        let expected = Read {
            recipes: 7,
            missing: 1,
            damaged: 1,
            undecoded: 1,
            plain: 1,
            same: 1,
        };
        assert_eq!(read, expected);
        let keys: Vec<&str> = got.iter().map(|p| p.key.as_str()).collect();
        assert_eq!(keys, [cs.key.as_str(), stream.key.as_str()]);
        // The title's shaders are the prebuilt pipelines' own.
        assert!(Arc::ptr_eq(&got[1].shaders[0], &stream.shaders[0]));

        assert!(pipelines(&dir.path().join("absent.bin"), dir.path()).is_err());
        std::fs::write(&file, b"VPRC and not much else").unwrap();
        assert!(pipelines(&file, dir.path()).err().unwrap().contains("damaged"));
    }

    /// `victory prebuild --make` (`Only`) makes what a title's `wait` (or
    /// `start`) prebuild with the same switches makes: the same recipe file
    /// for the title build and console model, the same pipelines in the
    /// same order, the same left out by `VICTORY_RT_LEAVE_OUT`; and nothing
    /// where the title's makes nothing.
    #[test]
    fn the_make_mode_plans_what_a_title_prebuild_does() {
        use crate::console::Console;
        let dir = tempfile::tempdir().unwrap();
        let mut g = GraphicsState::default();
        g.topology = windows::Win32::Graphics::Direct3D12::D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
        let a = pending(&[("compute", b"make plans a")], None);
        let traced = pending(&[("compute", b"make plans left out")], None);
        let c = pending(&[("vertex", b"make plans vs"), ("pixel", b"make plans ps")], Some(g));
        let missing = pending(&[("compute", b"make plans missing")], None);
        std::fs::create_dir_all(dir.path().join("containers")).unwrap();
        for p in [&a, &traced, &c] {
            for s in &p.shaders {
                std::fs::write(recipe::container(dir.path(), &s.full), &s.container).unwrap();
            }
        }
        // The title build's key, cut to 16 characters in the file's name.
        let title = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
        let records = [&a, &traced, &missing, &c].map(|p| recipe::Recipe::of(p).unwrap()).to_vec();
        let file = dir.path().join(recipe::file_name(&title[..16], Console::SeriesS));
        std::fs::write(&file, recipe::file_bytes(3, records)).unwrap();
        let left_out = |s: &[Arc<Shader>]| s[0].full == traced.shaders[0].full;
        let made = |mode: Mode, console: Console, dir: Option<&Path>, swap: bool, host: bool| {
            plan(mode, title, console, dir, swap, &|| host, &left_out)
                .map(|p| (p.file, p.pipelines.iter().map(|p| p.key.clone()).collect::<Vec<_>>(), p.read, p.left_out))
        };
        let title_run = made(Mode::Wait, Console::SeriesS, Some(dir.path()), false, true).unwrap();
        assert_eq!(title_run.0, file);
        assert_eq!(title_run.1, [a.key.clone(), c.key.clone()]);
        assert_eq!((title_run.2.recipes, title_run.2.missing, title_run.3), (4, 1, 1));
        assert_eq!(made(Mode::Only, Console::SeriesS, Some(dir.path()), false, true).unwrap(), title_run);
        assert_eq!(made(Mode::Start, Console::SeriesS, Some(dir.path()), false, true).unwrap(), title_run);
        // The other profile's recipes are another file (none here).
        for mode in [Mode::Wait, Mode::Only] {
            assert!(matches!(made(mode, Console::SeriesX, Some(dir.path()), false, true), Err(NoPlan::Recipes(_))));
            assert_eq!(
                made(mode, Console::SeriesS, Some(dir.path()), true, true).unwrap_err(),
                NoPlan::Line("VICTORY_SHADER_SWAP replaces the recorded containers")
            );
            assert_eq!(made(mode, Console::SeriesS, None, false, true).unwrap_err(), NoPlan::Line("no pipeline cache"));
            assert_eq!(made(mode, Console::SeriesS, Some(dir.path()), false, false).unwrap_err(), NoPlan::Line("no host device"));
        }
        assert_eq!(made(Mode::Off, Console::SeriesS, Some(dir.path()), false, true).unwrap_err(), NoPlan::Off);
        // The make mode has no limit unless one is set.
        assert_eq!(limit_of(Mode::Only, None), Duration::MAX);
        assert_eq!(limit_of(Mode::Only, Some("45")), Duration::from_secs(45));
        assert_eq!(limit_of(Mode::Wait, None), Duration::from_secs(300));
        assert_eq!(limit_of(Mode::Start, Some("7")), Duration::from_secs(7));
    }

    /// A stream with a vertex and a pixel shader, the topology type
    /// `topology` and one render target of format 28.
    fn stream(vs: &[u8], ps: &[u8], topology: u64) -> Vec<u8> {
        let mut stream = vec![0u8; 96];
        let mut put = |at: usize, v: u64| stream[at..at + 8].copy_from_slice(&v.to_le_bytes());
        put(0, 1);
        put(8, vs.as_ptr() as u64);
        put(16, vs.len() as u64);
        put(24, 2);
        put(32, ps.as_ptr() as u64);
        put(40, ps.len() as u64);
        put(48, 14 | topology << 32);
        put(56, 15 | 28 << 32);
        put(88, 1 << 32);
        stream
    }

    fn create(stream: &[u8]) -> This {
        let desc = StreamDesc {
            size: stream.len(),
            stream: stream.as_ptr(),
        };
        let mut p = std::ptr::null();
        assert_eq!(create_stream(std::ptr::null(), &desc, &PIPELINE_IIDS[0], &mut p), S_OK);
        p
    }

    /// The whole way: a pipeline the prebuild made from a compute shader's
    /// bytes, and one from a stream's recipe (its state encoded and
    /// decoded), are the host pipelines of the title pipelines later
    /// created from the same bytes and stream; a stream that differs gets
    /// its own. The only test that sets the prebuilt pipelines.
    #[test]
    fn title_pipelines_take_the_prebuilt_ones() {
        let cs = b"title takes prebuilt cs".to_vec();
        let (vs, ps) = (b"title takes prebuilt vs".to_vec(), b"title takes prebuilt ps".to_vec());
        let prebuilt_cs = Arc::new(Pending::new(vec![super::super::shader("compute", &cs)], None));
        // The run that recorded it: the title's stream, its recipe.
        let first = create(&stream(&vs, &ps, 3));
        let recorded = recipe::Recipe::of(&pipeline(first).host).unwrap();
        let state = GraphicsState::decode(recorded.state.as_deref().unwrap()).unwrap();
        let shaders = pipeline(first).shaders.clone();
        let prebuilt_stream = Arc::new(Pending::new(shaders, Some(Box::new(state))));
        assert_eq!(prebuilt_stream.key, pipeline(first).host.key);
        assert!(keep(&[prebuilt_cs.clone(), prebuilt_stream.clone()]));
        assert!(!keep(&[]), "kept once");

        let before = ADOPTED.load(Ordering::Relaxed);
        let desc = ComputeHead {
            root: std::ptr::null(),
            stage: Bytecode {
                code: cs.as_ptr(),
                size: cs.len(),
            },
        };
        let mut p = std::ptr::null();
        assert_eq!(create_compute(std::ptr::null(), &desc, &PIPELINE_IIDS[0], &mut p), S_OK);
        assert!(Arc::ptr_eq(&pipeline(p).host, &prebuilt_cs));
        let again = create(&stream(&vs, &ps, 3));
        assert!(Arc::ptr_eq(&pipeline(again).host, &prebuilt_stream));
        assert!(!Arc::ptr_eq(&pipeline(first).host, &prebuilt_stream));
        let other = create(&stream(&vs, &ps, 2));
        assert!(!Arc::ptr_eq(&pipeline(other).host, &prebuilt_stream));
        assert_eq!(ADOPTED.load(Ordering::Relaxed) - before, 2);
    }
}
