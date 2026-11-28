//! Host pipelines are made by workers, not by the title thread that first
//! records a draw with them. Translating a shader and the host driver's
//! compile take from milliseconds to seconds each (structurisation of the
//! biggest compute programs ~0.4 s, some driver compiles 3.4 s), and
//! the title's first world frame wants over 1,200 new pipelines: made
//! on its recording threads, that frame took more than 30 s and the
//! title's GPU watchdog ended the run (decision 0007, "Pipelines made off
//! the title's threads").
//!
//! A first use queues the pipeline and waits for it within a budget per
//! frame, so the cheap ones (menus, one-off passes such as a colour-grading
//! bake) are there at once as before; past the budget a draw or dispatch
//! whose pipeline is not ready is dropped, as an untranslated one is.
//!
//! The default budget is half a second per title frame. A pass the title
//! runs only once and whose pipeline takes longer is lost.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

use super::Shader;
use super::host::{GraphicsState, HostPipeline};

/// What a host pipeline is made from, and the host pipeline once made.
pub(crate) struct Pending {
    pub(super) shaders: Vec<Arc<Shader>>,
    pub(crate) graphics: Option<Box<GraphicsState>>,
    queue_state: AtomicU8,
    made: OnceLock<Option<HostPipeline>>,
    /// What identifies it across runs (shader containers and state), and
    /// whether a draw or dispatch has requested it yet.
    pub(super) key: String,
    used: AtomicBool,
    /// Whether its first request records its recipe (`super::recipe`):
    /// not for the ray-tracing structure builder's.
    pub(super) recorded: bool,
    /// The first request has claimed the only wait ([`wait_once`]).
    wait_claimed: AtomicBool,
}

// SAFETY: D3D12 objects are free-threaded; the graphics state (whose input
// elements point into its own names) is only read after creation.
unsafe impl Send for Pending {}
// SAFETY: as above.
unsafe impl Sync for Pending {}

impl Pending {
    pub(crate) fn new(shaders: Vec<Arc<Shader>>, graphics: Option<Box<GraphicsState>>) -> Pending {
        let mut key = blake3::Hasher::new();
        for s in &shaders {
            key.update(s.stage.as_bytes());
            key.update(s.hash.as_bytes());
        }
        key.update(graphics.as_ref().map(|g| g.describe()).unwrap_or_default().as_bytes());
        Pending {
            shaders,
            graphics,
            queue_state: AtomicU8::new(NOT_QUEUED),
            made: OnceLock::new(),
            key: key.finalize().to_hex()[..32].to_owned(),
            used: AtomicBool::new(false),
            recorded: true,
            wait_claimed: AtomicBool::new(false),
        }
    }

    fn make(&self) {
        self.make_with(|| HostPipeline::new(&self.shaders, self.graphics.as_deref()));
    }

    /// [`make`](Self::make) with the host's build as `build`: the tests
    /// give it one without a device.
    fn make_with(&self, build: impl FnOnce() -> Option<HostPipeline>) {
        self.made.get_or_init(|| {
            // A fault while it is made (the host's own translation of the
            // shaders among them) names the shaders.
            #[cfg(not(windows))]
            victory_loader::linux::signals::note_work(&format!("host pipeline {:?}", self.shaders));
            let made = no_panic(|| format!("{:?}", self.shaders), build);
            #[cfg(not(windows))]
            victory_loader::linux::signals::clear_work();
            made
        });
        let (lock, done) = &DONE;
        let _held = lock.lock().unwrap_or_else(|e| e.into_inner());
        done.notify_all();
    }
}

/// Pipeline builds that panicked ([`no_panic`]).
static PANICKED: AtomicU64 = AtomicU64::new(0);

/// `make`'s answer, or `None` (no host pipeline, as for one the host
/// refuses) if it panics: the panic ends there. Before, it went up through
/// the pipeline's `OnceLock`, which stayed empty, and ended the worker
/// thread; every later frame that drew with the pipeline waited for it
/// within the frame's budget, and with every worker gone nothing was made
/// any more. Whatever makes a pipeline (the workers, the prebuild, a draw
/// without workers) comes through here. The first is logged with what
/// `shaders` names, the others counted in the line of the first power of
/// two they reach.
fn no_panic<T>(shaders: impl FnOnce() -> String, make: impl FnOnce() -> Option<T>) -> Option<T> {
    let made = std::panic::catch_unwind(std::panic::AssertUnwindSafe(make));
    if made.is_err() {
        let n = PANICKED.fetch_add(1, Ordering::Relaxed) + 1;
        if n.is_power_of_two() {
            tracing::warn!(
                shaders = shaders(),
                panics = n,
                "a host pipeline build panicked: no host pipeline"
            );
        }
    }
    made.ok().flatten()
}

/// Why a pipeline has no host pipeline (diagnostics): its shaders that do
/// not translate, else "refused" or "being made"; `None` if it has one.
#[cfg(feature = "diagnostics")]
pub(crate) fn missing(p: &Pending) -> Option<String> {
    match p.made.get() {
        Some(Some(_)) => None,
        None => Some("being made".into()),
        Some(None) => {
            let failed: Vec<String> = p
                .shaders
                .iter()
                .filter(|s| matches!(s.translated.get(), Some(None)))
                .map(|s| format!("{} {}", s.stage, s.hash))
                .collect();
            Some(if failed.is_empty() {
                format!("refused {:?}", p.shaders)
            } else {
                failed.join(" + ")
            })
        }
    }
}

/// Signalled whenever a worker has made a pipeline.
static DONE: (Mutex<()>, Condvar) = (Mutex::new(()), Condvar::new());

/// Waiting allowed per title frame, over all threads.
fn wait_budget() -> Duration {
    static BUDGET: OnceLock<Duration> = OnceLock::new();
    *BUDGET.get_or_init(|| {
        let millis = std::env::var("VICTORY_PIPELINE_WAIT_MS")
            .ok()
            .and_then(|value| value.trim().parse::<u64>().ok())
            .unwrap_or(500);
        tracing::info!(millis, "host pipeline wait budget per frame");
        Duration::from_millis(millis)
    })
}

/// Pipelines queued and not made yet.
static WAITING: AtomicU64 = AtomicU64::new(0);

/// Whether a worker has made `p` (or found it cannot be made).
#[cfg(feature = "diagnostics")]
#[cfg_attr(windows, allow(dead_code))]
pub(crate) fn done(p: &Pending) -> bool {
    p.made.get().is_some()
}

/// Pipelines queued and not made yet (for the frame line).
pub(crate) fn waiting() -> u64 {
    WAITING.load(Ordering::Relaxed)
}

/// The host pipeline if it is made (or is made within the frame's budget);
/// queues it on first use.
pub(crate) fn ready(p: &Arc<Pending>) -> Option<&HostPipeline> {
    // A still-pending pipeline was requested by the title too. Prewarm it
    // on the next launch, even if this run never got to use it.
    note_requested(p);
    if p.made.get().is_none() {
        start(p, REQUESTED);
        if !wait_once() || !p.wait_claimed.swap(true, Ordering::Relaxed) {
            wait(p, crate::frame::current());
        }
    }
    p.made.get()?.as_ref()
}

/// At each request of `p`: on the first, it is noted as used (started
/// early on the next launch) and its recipe is kept (`super::recipe`),
/// so it stays recorded. Also for a request that does not make it (a pass
/// `VICTORY_RT_LEAVE_OUT` leaves out): else the recipe file would age its
/// recipe out, and a later run without the switch would make it cold.
pub(crate) fn note_requested(p: &Pending) {
    if !p.used.load(Ordering::Relaxed) && !p.used.swap(true, Ordering::Relaxed) {
        super::library::note_used(&p.key);
        super::recipe::note(p);
    }
}

/// Whether a pipeline can wait only on its first request, subject to the
/// current frame's budget (`VICTORY_PIPELINE_WAIT_ONCE=1`; off
/// by default). Without it every frame in which a draw asks for a pipeline
/// still being made waits for it again, up to the frame's budget: a
/// pipeline whose compile takes seconds costs each frame half a second
/// until it is there (on local/shaders the boot stood at 2.0 fps for
/// minutes so). With it the later frames drop its draws at once, as they
/// do past the budget: what is drawn while pipelines are being made can
/// differ (a draw that the wait would have let through is dropped).
fn wait_once() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_PIPELINE_WAIT_ONCE").is_some_and(|v| v == "1"))
}

/// Makes `p` on this thread if it is not made yet (waiting for a worker
/// that is making it); whether it has a host pipeline.
pub(crate) fn now(p: &Arc<Pending>) -> bool {
    p.make();
    p.made.get().is_some_and(|made| made.is_some())
}

/// At the title's creation of a pipeline: starts it at once if an earlier
/// run drew with it (during loading, so the world's first frames find it).
pub(crate) fn early(p: &Arc<Pending>) {
    if starts_early(p) {
        super::library::EARLY.fetch_add(1, Ordering::Relaxed);
        start(p, EARLY);
    }
}

/// Whether [`early`] starts `p`: it has shaders, an earlier run drew with
/// it, and it is neither made nor queued. A pipeline the prebuild made
/// (`super::prebuild`, through [`now`]) stays unqueued: queued again, it
/// counted as waiting and as started early, and a worker took a job that
/// did nothing.
fn starts_early(p: &Pending) -> bool {
    !p.shaders.is_empty()
        && p.made.get().is_none()
        && p.queue_state.load(Ordering::Relaxed) == NOT_QUEUED
        && super::library::wanted_early(&p.key)
}

/// Whether `p` is made and has no host pipeline: a shader of it does not
/// translate, or the host refused it.
pub(super) fn refused(p: &Pending) -> bool {
    matches!(p.made.get(), Some(None))
}

/// For the prebuild (`super::prebuild`): queues `p` for the workers as a
/// pipeline started early is, unless it is made already. Not counted as
/// started early: the title has not created it.
pub(super) fn queue_early(p: &Arc<Pending>) {
    if p.made.get().is_none() {
        start(p, EARLY);
    }
}

/// Whether the frame's budget is one for all threads together: a thread
/// that waits takes what is left of it and gives back what it did not
/// use. Counted only when a wait had ended, the budget was one per thread:
/// each of the title's five recording threads began its first wait of a
/// frame with nothing counted yet and waited the whole half second, 2.5 s
/// of waiting in every frame in which pipelines were being made (runs
/// 34-49: "2504 ms waiting for pipelines" in each such frame).
/// On by default; `VICTORY_PIPELINE_WAIT_SHARED=0` counts as before.
fn shared_budget() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_PIPELINE_WAIT_SHARED").is_none_or(|v| v != "0"))
}

/// Waits for `p` while frame `frame` has budget left.
fn wait(p: &Pending, frame: u64) {
    let budget = wait_budget();
    if budget.is_zero() {
        return;
    }
    // The frame the budget belongs to, and what was waited of it (or is
    // taken by a thread waiting now).
    static SPENT: Mutex<(u64, Duration)> = Mutex::new((u64::MAX, Duration::ZERO));
    let shared = shared_budget();
    let left = {
        let mut spent = SPENT.lock().unwrap_or_else(|e| e.into_inner());
        if spent.0 != frame {
            *spent = (frame, Duration::ZERO);
        }
        let left = budget.saturating_sub(spent.1);
        if shared {
            spent.1 += left;
        }
        left
    };
    if left.is_zero() {
        return;
    }
    let started = Instant::now();
    let (lock, done) = &DONE;
    let mut held = lock.lock().unwrap_or_else(|e| e.into_inner());
    while p.made.get().is_none() {
        let rest = left.saturating_sub(started.elapsed());
        if rest.is_zero() {
            break;
        }
        held = done.wait_timeout(held, rest).unwrap_or_else(|e| e.into_inner()).0;
    }
    drop(held);
    let waited = started.elapsed().min(left);
    {
        let mut spent = SPENT.lock().unwrap_or_else(|e| e.into_inner());
        // A frame that began meanwhile has its own budget.
        if spent.0 == frame {
            if shared {
                spent.1 = spent.1.saturating_sub(left - waited);
            } else {
                spent.1 += waited;
            }
        }
    }
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(
        crate::copystat::C::PipelineWaitUs,
        started.elapsed().as_micros() as u64,
    );
}

const NOT_QUEUED: u8 = 0;
const EARLY: u8 = 1;
const REQUESTED: u8 = 2;
const MAKING: u8 = 3;

struct Queue {
    early: VecDeque<Arc<Pending>>,
    requested: VecDeque<Arc<Pending>>,
}

impl Queue {
    const fn new() -> Self {
        Self {
            early: VecDeque::new(),
            requested: VecDeque::new(),
        }
    }

    /// Queues an unrequested pipeline or promotes one queued at creation.
    /// Returns whether it is new to the queue, or `None` if nothing changed.
    fn push(&mut self, p: &Arc<Pending>, priority: u8) -> Option<bool> {
        let prev = p.queue_state.load(Ordering::Relaxed);
        if prev >= priority {
            return None;
        }
        p.queue_state.store(priority, Ordering::Relaxed);
        if priority == REQUESTED {
            self.requested.push_back(p.clone());
        } else {
            self.early.push_back(p.clone());
        }
        Some(prev == NOT_QUEUED)
    }

    /// The next pipeline to make, claimed: requested ones first, early
    /// ones only if `early` (the first worker keeps to requested ones).
    fn pop(&mut self, early: bool) -> Option<Arc<Pending>> {
        let p = self.requested.pop_front().or_else(|| {
            // An early entry can have been promoted and claimed already.
            std::iter::from_fn(|| if early { self.early.pop_front() } else { None })
                .find(|p| p.queue_state.load(Ordering::Relaxed) == EARLY)
        })?;
        p.queue_state.store(MAKING, Ordering::Relaxed);
        Some(p)
    }
}

static QUEUE: Mutex<Queue> = Mutex::new(Queue::new());
static AVAILABLE: Condvar = Condvar::new();

/// Start or promote work for a draw without waiting behind the entire early
/// list. Queue changes and worker claims happen under the same lock.
fn start(p: &Arc<Pending>, priority: u8) {
    if p.queue_state.load(Ordering::Relaxed) >= priority {
        return;
    }
    if !workers() {
        if p.queue_state.swap(MAKING, Ordering::Relaxed) == NOT_QUEUED {
            p.make();
        }
        return;
    }
    let mut queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(new) = queue.push(p, priority) {
        if new {
            PEAK.fetch_max(WAITING.fetch_add(1, Ordering::Relaxed) + 1, Ordering::Relaxed);
        }
        // All: the one woken could be the worker that leaves early ones.
        AVAILABLE.notify_all();
    }
}

/// The next pipeline to make; counted in [`BUSY`] until [`finished`].
/// After [`stop`] none is handed out: the worker waits for good.
fn next(early: bool) -> Arc<Pending> {
    let mut queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    loop {
        // Claimed and counted under the queue's lock, which `stop` takes.
        if !STOPPED.load(Ordering::Relaxed)
            && let Some(p) = queue.pop(early)
        {
            BUSY.fetch_add(1, Ordering::SeqCst);
            return p;
        }
        queue = AVAILABLE.wait(queue).unwrap_or_else(|e| e.into_inner());
    }
}

/// Set by [`stop`]: workers take no more pipelines.
static STOPPED: AtomicBool = AtomicBool::new(false);
/// Workers making a pipeline (or saving the library after one) now.
static BUSY: AtomicU64 = AtomicU64::new(0);

fn finished() {
    BUSY.fetch_sub(1, Ordering::SeqCst);
}

/// Stops the workers before the process ends: none takes another pipeline,
/// and those making one finish it (and the library save that follows),
/// waited for up to `limit`, with `progress` called about every second.
/// Pipelines still queued are not made. Whether none is busy now. A
/// process that ends while a worker is inside the host's compiler had it
/// fault there as the driver's exit handlers ran (the replay's exit code
/// 139, a fault in libnvidia-glvkspirv.so).
#[cfg(all(feature = "diagnostics", not(windows)))]
pub(crate) fn stop(limit: Duration, progress: &mut dyn FnMut(u64)) -> bool {
    {
        let _queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
        STOPPED.store(true, Ordering::Relaxed);
    }
    let started = Instant::now();
    let mut said = Instant::now();
    loop {
        let busy = BUSY.load(Ordering::SeqCst);
        if busy == 0 {
            return true;
        }
        if started.elapsed() >= limit {
            return false;
        }
        if said.elapsed() >= Duration::from_secs(1) {
            progress(busy);
            said = Instant::now();
        }
        std::thread::sleep(Duration::from_millis(10));
    }
}

/// Each worker's stack. The host's pipeline compiler can recurse deeply on
/// the title's largest programs (vkd3d-proton's DXIL to SPIR-V translation
/// overflowed 1 MiB stacks: TuxBox commit c679f13, VIctory issue #144); the
/// default 2 MiB of a Rust thread is not enough to be sure. Only touched
/// pages are committed.
pub(super) const WORKER_STACK: usize = 64 << 20;

/// Whether every pipeline worker runs below the title's threads, the one
/// that makes only requested pipelines too (`VICTORY_PIPELINE_PRIORITY=low`).
fn all_below_the_title() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_PIPELINE_PRIORITY").is_ok_and(|v| v == "low"))
}

/// How many workers there are: half the logical processors, 2 to 8.
pub(super) fn worker_count() -> usize {
    std::thread::available_parallelism().map_or(2, |n| (n.get() / 2).clamp(2, 8))
}

/// Starts the workers ([`worker_count`]) on first use.
/// The first makes only pipelines a draw or dispatch has requested, at the
/// title's priority; the others make early ones too, below it. Below it,
/// the world's busy threads starved the workers (upstream #1505: 236
/// pipelines a minute at the start screen, 7 a minute in the world on a
/// 16-thread laptop), and a draw is dropped until its pipeline is made.
fn workers() -> bool {
    static RUNNING: OnceLock<bool> = OnceLock::new();
    *RUNNING.get_or_init(|| {
        let mut running = false;
        for i in 0..worker_count() {
            let early = i > 0;
            let spawned = std::thread::Builder::new()
                .name(format!("victory-pipelines-{i}"))
                .stack_size(WORKER_STACK)
                .spawn(move || {
                    // Below the title's own threads (loading, recording).
                    if early || all_below_the_title() {
                        // SAFETY: a plain call on our own thread.
                        #[cfg(windows)]
                        unsafe {
                            use windows::Win32::System::Threading::*;
                            let _ = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
                        }
                        // SAFETY: as above; on Linux `who` 0 is this thread.
                        #[cfg(not(windows))]
                        unsafe {
                            libc::setpriority(libc::PRIO_PROCESS, 0, 5);
                        }
                    }
                    loop {
                        next(early).make();
                        if WAITING.fetch_sub(1, Ordering::Relaxed) == 1 {
                            drained();
                        } else {
                            super::library::save(false);
                        }
                        finished();
                    }
                });
            if let Err(e) = spawned {
                tracing::warn!(error = %e, "no pipeline worker");
            } else {
                running = true;
            }
        }
        running
    })
}

/// The most pipelines waiting at once since the workers last ran out.
static PEAK: AtomicU64 = AtomicU64::new(0);

/// The workers ran out of work: logged after a batch of 10 or more, and
/// the cache saved (at most every 20 s).
fn drained() {
    use super::library::{EARLY, LOADED, MADE};
    if PEAK.swap(0, Ordering::Relaxed) >= 10 {
        tracing::info!(
            made = MADE.load(Ordering::Relaxed),
            loaded = LOADED.load(Ordering::Relaxed),
            started_early = EARLY.load(Ordering::Relaxed),
            "host pipelines all made"
        );
    }
    super::library::save(false);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A first use queues the pipeline and, within the budget, gets the
    /// worker's answer (here: no host pipeline for no shaders).
    #[test]
    fn first_use_is_made_by_a_worker() {
        let p = Arc::new(Pending::new(Vec::new(), None));
        assert!(ready(&p).is_none());
        assert_ne!(p.queue_state.load(Ordering::Relaxed), NOT_QUEUED);
        let started = Instant::now();
        while p.made.get().is_none() && started.elapsed() < Duration::from_secs(10) {
            std::thread::yield_now();
        }
        assert!(matches!(p.made.get(), Some(None)));
    }

    /// A request that does not make the pipeline (a left-out pass) still
    /// records it for the next launch, once, and neither queues nor makes
    /// it; a later `ready` does not note it again.
    #[test]
    fn unmade_request_is_recorded_and_not_queued() {
        let mut p = Pending::new(Vec::new(), None);
        p.key = "unmade-request-test".to_owned();
        let p = Arc::new(p);
        assert!(!super::super::library::wanted_early(&p.key));
        note_requested(&p);
        note_requested(&p);
        assert!(p.used.load(Ordering::Relaxed));
        assert!(super::super::library::wanted_early(&p.key));
        assert_eq!(p.queue_state.load(Ordering::Relaxed), NOT_QUEUED);
        assert!(p.made.get().is_none());
    }

    #[test]
    fn pending_pipeline_is_recorded_for_the_next_launch() {
        let mut p = Pending::new(Vec::new(), None);
        p.key = "pending-pipeline-test".to_owned();
        // Simulate a worker that has taken the job but cannot finish it yet.
        p.queue_state.store(MAKING, Ordering::Relaxed);
        let p = Arc::new(p);

        assert!(!super::super::library::wanted_early(&p.key));
        assert!(ready(&p).is_none());
        assert!(p.made.get().is_none());
        assert!(super::super::library::wanted_early(&p.key));
    }

    /// A pipeline an earlier run drew with starts at its creation, unless
    /// it is made already (by the prebuild, through `now`) or queued: then
    /// it is neither queued nor counted again.
    #[test]
    fn made_pipelines_are_not_started_early_again() {
        let shader = super::super::shader("compute", b"made pipelines are not started early");
        let key = "made-pipeline-early-test".to_owned();
        let fresh = Pending {
            key: key.clone(),
            ..Pending::new(vec![shader.clone()], None)
        };
        let made = Pending {
            key: key.clone(),
            ..Pending::new(vec![shader], None)
        };
        assert!(!starts_early(&fresh));
        super::super::library::note_used(&key);
        assert!(starts_early(&fresh));
        let _ = made.made.set(None);
        assert!(!starts_early(&made));
        let made = Arc::new(made);
        let counted = super::super::library::EARLY.load(Ordering::Relaxed);
        early(&made);
        queue_early(&made);
        assert_eq!(made.queue_state.load(Ordering::Relaxed), NOT_QUEUED);
        assert_eq!(super::super::library::EARLY.load(Ordering::Relaxed), counted);
        // Queued already (by the prebuild's `start`): not again.
        fresh.queue_state.store(EARLY, Ordering::Relaxed);
        assert!(!starts_early(&fresh));
    }

    /// A build that panics leaves its pipeline made, with no host
    /// pipeline, as a refused one is: the panic does not reach the thread
    /// that made it (through the path every maker takes, `make`'s), and
    /// those waiting for it see it done.
    #[test]
    fn a_build_that_panics_is_no_host_pipeline() {
        let p = Arc::new(Pending::new(Vec::new(), None));
        let before = PANICKED.load(Ordering::Relaxed);
        let maker = Arc::clone(&p);
        let made = std::thread::spawn(move || maker.make_with(|| panic!("a build panics"))).join();
        assert!(made.is_ok(), "the panic ended the thread that made the pipeline");
        assert!(refused(&p));
        assert!(PANICKED.load(Ordering::Relaxed) > before);
        // Made: a later maker does not build it again.
        p.make_with(|| panic!("built twice"));
        // An answer goes through as it is.
        assert_eq!(no_panic(|| "test".into(), || Some(7)), Some(7));
        assert_eq!(no_panic(|| "test".into(), || None::<u8>), None);
    }

    #[test]
    fn draws_promote_early_pipelines_without_claiming_them_twice() {
        let earlier = Arc::new(Pending::new(Vec::new(), None));
        let promoted = Arc::new(Pending::new(Vec::new(), None));
        let requested = Arc::new(Pending::new(Vec::new(), None));
        let mut queue = Queue::new();

        assert_eq!(queue.push(&earlier, EARLY), Some(true));
        assert_eq!(queue.push(&promoted, EARLY), Some(true));
        assert_eq!(queue.push(&requested, REQUESTED), Some(true));
        assert_eq!(queue.push(&promoted, REQUESTED), Some(false));
        assert_eq!(queue.push(&promoted, REQUESTED), None);

        assert!(Arc::ptr_eq(&queue.pop(true).unwrap(), &requested));
        assert!(Arc::ptr_eq(&queue.pop(false).unwrap(), &promoted));
        assert_eq!(queue.push(&promoted, REQUESTED), None);
        // The worker that keeps to requested pipelines leaves early ones.
        assert!(queue.pop(false).is_none());
        assert!(Arc::ptr_eq(&queue.pop(true).unwrap(), &earlier));
        assert!(queue.pop(true).is_none());
    }
}
