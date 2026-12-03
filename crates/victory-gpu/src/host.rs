//! The host GPU: one D3D12 device and direct queue (decision 0007), and a
//! window to present on. On Linux the device is vkd3d-proton's
//! (`victory_shader::hostlib`) and the window and swap chain are in
//! [`crate::linux`].
//!
//! shortcut: every submission is waited for, so CPU and GPU never overlap
//! (unless `VICTORY_LATE_WAIT=1`, see [`late`]);
//! overlap them with per-submission fences once more than clears run.

use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Mutex, OnceLock};

use victory_shader::emit::ours::{
    CLAMP_MESH_X_AT, CLAMP_MESH_X_NOTE, CLAMP_NOTES, CLAMP_TALLY_AT, CLAMP_TALLY_WORDS, CLAMP_WAVE_AT, CLAMP_WIDE_AT,
    CLAMP_WIDE_NOTE, CLAMP_ZERO_AT, CLAMP_ZERO_NOTES,
};
use windows::Win32::Foundation::{HANDLE, RECT};
#[cfg(windows)]
use windows::Win32::Foundation::{HWND, LPARAM, LRESULT, WPARAM};
use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::Win32::Graphics::Dxgi::*;
#[cfg(windows)]
use windows::Win32::System::LibraryLoader::GetModuleHandleW;
#[cfg(windows)]
use windows::Win32::System::Threading::{CreateEventW, INFINITE, WaitForSingleObject};
#[cfg(windows)]
use windows::Win32::UI::WindowsAndMessaging::*;
use windows::core::Interface;
#[cfg(windows)]
use windows::core::{PCWSTR, w};

/// An event of the calling thread's for [`wait_on`]. Linux: none, since
/// vkd3d-proton waits inside `SetEventOnCompletion` when given none.
pub(crate) fn new_event() -> windows::core::Result<HANDLE> {
    #[cfg(windows)]
    // SAFETY: a plain event of our own.
    return unsafe { CreateEventW(None, false, false, None) };
    #[cfg(not(windows))]
    Ok(HANDLE::default())
}

/// Waits until `fence` reaches `value`, with `event` from [`new_event`]
/// (one thread's: an auto-reset event is waited for by one).
///
/// Linux: the event is null and vkd3d-proton blocks in the call
/// (`d3d12_fence_set_native_sync_handle_on_completion_explicit`, libs/vkd3d/
/// command.c: each call gets a latch of its own on the fence's list, never
/// merged with another for the same value, and every signal wakes all
/// latches), so several threads may wait on one fence at once. There is no
/// timeout: only the value, or a removed device (which completes every
/// fence), ends it. The waits that could hang are noted for the watchdog
/// ([`crate::stall`]).
///
/// # Safety
///
/// `event` is the caller's own, from [`new_event`].
pub(crate) unsafe fn wait_on(fence: &ID3D12Fence, value: u64, event: HANDLE) -> windows::core::Result<()> {
    // SAFETY: a live fence; the caller's event (Linux: none, the call blocks).
    unsafe { fence.SetEventOnCompletion(value, event)? };
    #[cfg(windows)]
    // SAFETY: as above.
    unsafe {
        WaitForSingleObject(event, INFINITE);
    }
    Ok(())
}

/// The start of a thread of ours that may store into title memory (landing
/// flights, settling them, running what queues held). Linux: such a store
/// into a block a host copy guards faults into the loader's handler, which
/// opens the block (`victory_loader::linux::watch`), on the thread's
/// alternate signal stack; std gives its threads one of a few KiB, so the
/// thread gets the loader's 64 KiB one, as title threads do, and the fault
/// signals are let through whatever mask the thread that started it had
/// (a blocked fault signal ends the process).
pub(crate) fn host_thread() {
    #[cfg(not(windows))]
    {
        victory_loader::linux::signals::attach_thread();
        // SAFETY: plain signal-mask calls on a local set.
        unsafe {
            let mut set: libc::sigset_t = std::mem::zeroed();
            libc::sigemptyset(&mut set);
            libc::sigaddset(&mut set, libc::SIGSEGV);
            libc::sigaddset(&mut set, libc::SIGBUS);
            libc::pthread_sigmask(libc::SIG_UNBLOCK, &set, std::ptr::null_mut());
        }
    }
}

/// Resource states without the console's own bits (compression hints from
/// bit 25 up), which the host rejects.
pub(crate) fn pc_state(state: u32) -> u32 {
    state & 0x01ff_ffff
}

/// A console state as a host texture state: PC bits only, and none of the
/// buffer-only ones the console allows on textures (vertex, constant and
/// index buffer, stream out, indirect arguments, as in "generic read").
pub(crate) fn texture_state(state: u32) -> u32 {
    const BUFFER_ONLY: u32 = 0x1 | 0x2 | 0x100 | 0x200;
    pc_state(state) & !BUFFER_ONLY
}

/// Render target views live only until their command is recorded, so a
/// ring of host descriptors is enough.
const RTV_RING: u32 = 1024;

pub(crate) struct Host {
    pub(crate) device: ID3D12Device,
    queue: ID3D12CommandQueue,
    fence: ID3D12Fence,
    /// The last value signalled on `fence`, behind the submission lock.
    submitted: Mutex<u64>,
    event: HANDLE,
    rtvs: ID3D12DescriptorHeap,
    rtv_size: u32,
    /// A ring of depth views, used as `rtvs`.
    dsvs: ID3D12DescriptorHeap,
    dsv_size: u32,
    next_dsv: AtomicU32,
    /// With `VICTORY_D3D12_DEBUG` set (diagnostics builds): the debug
    /// layer's messages.
    messages: Option<ID3D12InfoQueue>,
    next_rtv: AtomicU32,
    presenter: Mutex<Option<Presenter>>,
    /// The adapter the device is on, for its memory budget
    /// ([`Host::video_memory`]); `None` if the system does not name it.
    adapter: Option<IDXGIAdapter3>,
}

// SAFETY: D3D12 devices, queues, fences and descriptor heaps are
// free-threaded; the event handle is only waited on under `submitted`.
unsafe impl Send for Host {}
// SAFETY: as above.
unsafe impl Sync for Host {}

/// Host objects the title let go of while a submission may still use them
/// (a texture its descriptors name, a descriptor slot's old resource), by
/// the submission count they wait for. The title's descriptor writes and
/// releases reach the host at once, from its own threads, while the host
/// runs a submission: freeing there is a GPU page fault on the freed
/// texture (a device hang).
static RETIRED: Mutex<Vec<(u64, Retired)>> = Mutex::new(Vec::new());
/// Submissions started and finished (waited for).
static STARTED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static FINISHED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// For the watchdog ([`stall_watch`]): the last value signalled on the
/// host's fence (`Host::submitted` is behind the submission lock), and the
/// settles and landings of flights so far.
static SIGNALLED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static LANDINGS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// A retired object, dropped on whatever thread finishes the submission.
/// With `VICTORY_RETIRE_LAG` (else both 0): the bytes of the card's memory
/// it holds ([`CardBytes`]) and when it was retired ([`now_ms`]), for the
/// lag's bounds (`crate::guards::burial`).
struct Retired(#[allow(dead_code)] Box<dyn std::any::Any>, u64, u64);
// SAFETY: what is retired is D3D12 objects (free-threaded) and the
// reference-counted wrappers holding them, dropped once.
unsafe impl Send for Retired {}

/// Milliseconds since the first call.
pub(crate) fn now_ms() -> u64 {
    static EPOCH: OnceLock<std::time::Instant> = OnceLock::new();
    EPOCH.get_or_init(std::time::Instant::now).elapsed().as_millis() as u64
}

/// This moment, for telling later how long ago it was ([`long_ago`]): the
/// frames begun so far (high half, `crate::frame::current`) and tenths of a
/// second since the start. Host copies of title memory, staging buffers and
/// host textures note when they were last used with it.
pub(crate) fn moment() -> u64 {
    (crate::frame::current() << 32) | ((now_ms() / 100) & 0xffff_ffff)
}

/// Whether `moment` lies at least `ms` milliseconds and `frames` frames
/// back. Both: at seconds per frame, what every frame uses is not touched
/// for seconds, and at many frames per second not for many frames. (A title
/// that never waits for frames has no frame count: nothing is then idle.)
pub(crate) fn long_ago(moment: u64, ms: u64, frames: u64) -> bool {
    let now = self::moment();
    let tenths = (now & 0xffff_ffff).saturating_sub(moment & 0xffff_ffff);
    (now >> 32).saturating_sub(moment >> 32) >= frames && tenths * 100 >= ms
}

/// Available physical RAM on the host in bytes, from `GlobalMemoryStatusEx`.
#[cfg(windows)]
pub(crate) fn available_physical_ram() -> Option<u64> {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    // SAFETY: plain data the call fills in.
    let mut m: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    m.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
    // SAFETY: a sized structure.
    let ok = unsafe { GlobalMemoryStatusEx(&mut m) } != 0;
    ok.then_some(m.ullAvailPhys)
}

/// Available physical RAM on the host in bytes: Linux, `MemAvailable` of
/// `/proc/meminfo`. Asked before every submission (the idle sweeps), so the
/// file is read again at most twice a second.
#[cfg(not(windows))]
pub(crate) fn available_physical_ram() -> Option<u64> {
    // The bytes (0: unknown) and when they were read (`now_ms`).
    static LAST: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];
    let now = now_ms();
    let at = LAST[1].load(Ordering::Relaxed);
    if at != 0 && now.saturating_sub(at) < 500 {
        let bytes = LAST[0].load(Ordering::Relaxed);
        return (bytes != 0).then_some(bytes);
    }
    let bytes = std::fs::read_to_string("/proc/meminfo").ok().and_then(|info| {
        let kib = info.lines().find_map(|l| l.strip_prefix("MemAvailable:"))?;
        kib.trim().strip_suffix("kB")?.trim().parse::<u64>().ok()
    });
    let bytes = bytes.map_or(0, |kib| kib.saturating_mul(1024));
    LAST[0].store(bytes, Ordering::Relaxed);
    LAST[1].store(now.max(1), Ordering::Relaxed);
    (bytes != 0).then_some(bytes)
}

/// Effective idle timeout (in milliseconds) for VRAM-backed host textures,
/// scaled down under VRAM pressure. Never returns less than 1,000 ms so
/// handles not yet recorded into a list or slot remain protected.
pub(crate) fn vram_idle_ms(video_memory: Option<[u64; 4]>) -> u64 {
    const NORMAL_MS: u64 = 5_000;
    const MODERATE_MS: u64 = 2_500;
    const HIGH_MS: u64 = 1_000;
    let Some([budget, used, ..]) = video_memory else {
        return NORMAL_MS;
    };
    if budget == 0 {
        return NORMAL_MS;
    }
    let used_pct = (u128::from(used) * 100) / u128::from(budget);
    if used_pct >= 85 {
        HIGH_MS
    } else if used_pct >= 75 {
        MODERATE_MS
    } else {
        NORMAL_MS
    }
}

/// Effective idle timeout (in milliseconds) for system-RAM caches (staging
/// buffers, loose shadows, and the mapped pipeline library), scaled down
/// when free physical RAM is low. Never returns less than 2,000 ms.
pub(crate) fn ram_idle_ms(avail_phys: Option<u64>) -> u64 {
    const GIB: u64 = 1024 * 1024 * 1024;
    const NORMAL_MS: u64 = 10_000;
    const MODERATE_MS: u64 = 5_000;
    const HIGH_MS: u64 = 2_000;
    let Some(avail) = avail_phys else {
        return NORMAL_MS;
    };
    if avail < 2 * GIB {
        HIGH_MS
    } else if avail < 4 * GIB {
        MODERATE_MS
    } else {
        NORMAL_MS
    }
}

/// How many references are held on a host object (its COM count): ours
/// all, since the host's views and commands hold none. A buffer or texture
/// with one is held by its owner alone: no descriptor slot keeps it
/// (`HostHeap::kept`) and no list (`HostList::keep`).
pub(crate) fn references(object: &impl Interface) -> u32 {
    type Method = unsafe extern "system" fn(*mut std::ffi::c_void) -> u32;
    let raw = object.as_raw();
    // SAFETY: a live COM object, whose first three methods are those of
    // `IUnknown` (query, add a reference, release one); the pair leaves the
    // count as it was, and the release returns it. The first is not called.
    unsafe {
        let methods = *raw.cast::<*const [Method; 3]>();
        ((*methods)[1])(raw);
        ((*methods)[2])(raw)
    }
}

/// Once a second, before a submission starts: lets go of what nothing
/// names any more (copies of windows of title memory, staging buffers,
/// host copies of textures the title fills).
/// `VICTORY_SWEEP=0` keeps everything, as before.
fn sweep() {
    // The in-place probe and census, if asked for (`VICTORY_INPLACE_PROBE`).
    #[cfg(windows)]
    crate::inplace::tick();
    static ON: OnceLock<bool> = OnceLock::new();
    if !*ON.get_or_init(|| std::env::var_os("VICTORY_SWEEP").is_none_or(|v| v != "0")) {
        return;
    }
    static LAST: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let now = now_ms();
    let last = LAST.load(Ordering::Relaxed);
    if now < last + 1000
        || LAST
            .compare_exchange(last, now, Ordering::Relaxed, Ordering::Relaxed)
            .is_err()
    {
        return;
    }
    crate::pipeline::trim_library();
    crate::shadow::let_go_idle();
    crate::texture::let_go_idle();
    crate::resource::let_go_idle();
    // Every 5 s: copies let go and made again, and blind changes.
    crate::keep::tick();
    // Every 5 s, with a memory guard on: what each did.
    crate::guards::tick();
}

/// Whether a submission of no host lists is skipped: it settles the flights
/// in the air, as any submission that is waited for, and does nothing more
/// (before, it sent no lists to the queue, signalled the host fence and
/// waited for it). On by default; `VICTORY_EMPTY_SUBMISSIONS=1` sends them
/// as before. After upstream PR #1424.
fn skip_empty() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_EMPTY_SUBMISSIONS").is_none_or(|v| v != "1"))
}

/// The submissions finished so far: one whose number (as
/// `Host::execute_own` gives it) is at most this has run.
pub(crate) fn finished() -> u64 {
    FINISHED.load(Ordering::Acquire)
}

thread_local! {
    /// The number of the last host submission this thread started
    /// ([`Host::execute`]'s; [`started`] may be another thread's).
    static SUBMITTED_HERE: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// The submissions started so far: inside a list's submission-time steps
/// (`HostList::defer_host`), the number of that submission ([`finished`]
/// reaches it once it has run).
pub(crate) fn started() -> u64 {
    STARTED.load(Ordering::Acquire)
}

/// What an object given to [`retire`] holds of the card's memory by the
/// ledger's count (`crate::vram`): asked only with `VICTORY_RETIRE_LAG`,
/// for the bytes the lag may hold (`crate::guards::LAG_BYTES_MOST`). None
/// for what is a reference to a host object and no more (a descriptor
/// slot's old resource): its owner tells the bytes when it is retired.
pub(crate) trait CardBytes {
    fn card_bytes(&self) -> u64 {
        0
    }
}

impl CardBytes for ID3D12Resource {}

/// A host object retired with what tells its bytes freed (`crate::room`).
impl<A: CardBytes, B> CardBytes for (A, B) {
    fn card_bytes(&self) -> u64 {
        self.0.card_bytes()
    }
}

/// With `VICTORY_RETIRE_LAG`: the bytes of the card's memory the objects in
/// [`RETIRED`] hold. Read and written under its lock.
static RETIRED_BYTES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Drops `object` once every submission running now has finished: at once
/// if none is.
///
/// `VICTORY_RETIRE_LAG=<n>` (`crate::guards::retire_lag`; off unless set):
/// `n` submissions later than that, and not at once when none is running
/// either: lists recorded and not sent yet may name the object, and a host
/// texture dropped gives its memory back to the driver in that call. After
/// foxhound (crates/victory-gpu/src/host.rs, `bury_lag`, as of 94c3c5f).
/// Bounded here in bytes and in time (`crate::guards::let_go`, `burial`):
/// with nothing running an object goes at once after all when the lag
/// holds its bytes' worth already.
pub(crate) fn retire<T: CardBytes + 'static>(object: T) {
    use crate::guards::LetGo;
    let started = STARTED.load(Ordering::Acquire);
    let running = started > FINISHED.load(Ordering::Acquire);
    let lag = crate::guards::retire_lag();
    if lag == 0 {
        // As ever: no lock for what goes at once.
        match crate::guards::let_go(running, 0, 0, 0) {
            LetGo::Wait => {
                RETIREMENTS[1].fetch_add(1, Ordering::Relaxed);
                RETIRED
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .push((started, Retired(Box::new(object), 0, 0)));
            }
            _ => {
                RETIREMENTS[0].fetch_add(1, Ordering::Relaxed);
                drop(object);
            }
        }
        return;
    }
    let bytes = object.card_bytes();
    let mut retired = RETIRED.lock().unwrap_or_else(|e| e.into_inner());
    let held = RETIRED_BYTES.load(Ordering::Relaxed);
    let how = crate::guards::let_go(running, lag, held, bytes);
    match how {
        LetGo::Now | LetGo::Full => {
            drop(retired);
            RETIREMENTS[0].fetch_add(1, Ordering::Relaxed);
            crate::guards::lagged_idle(true);
            drop(object);
        }
        LetGo::Wait | LetGo::WaitIdle => {
            if how == LetGo::Wait {
                RETIREMENTS[1].fetch_add(1, Ordering::Relaxed);
            } else {
                crate::guards::lagged_idle(false);
            }
            retired.push((started, Retired(Box::new(object), bytes, now_ms())));
            let held = held.saturating_add(bytes);
            RETIRED_BYTES.store(held, Ordering::Relaxed);
            crate::guards::waiting(retired.len(), held);
        }
    }
}

/// Drops what waited for submissions up to `finished` (with
/// `VICTORY_RETIRE_LAG`, for that many more, within its bounds:
/// `crate::guards::burial`).
fn bury(finished: u64) {
    let lag = crate::guards::retire_lag();
    let done: Vec<(u64, Retired)> = {
        let mut retired = RETIRED.lock().unwrap_or_else(|e| e.into_inner());
        if retired.is_empty() {
            return;
        }
        let now = if lag == 0 { 0 } else { now_ms() };
        let facts = |(at, object): &(u64, Retired)| crate::guards::Waiting { at: *at, bytes: object.1, since: object.2 };
        let burial = crate::guards::burial(std::mem::take(&mut *retired), facts, finished, lag, now);
        if lag != 0 {
            RETIRED_BYTES.store(burial.held, Ordering::Relaxed);
            crate::guards::waiting(burial.keep.len(), burial.held);
            crate::guards::bounded(burial.timed, burial.over);
        }
        *retired = burial.keep;
        burial.done
    };
    if lag == 0 {
        drop(done);
    } else {
        // Counted, with the card memory the drops free.
        crate::guards::buried(done.len(), move || drop(done));
    }
}

/// `VICTORY_RETIRE_LAG` (nothing without it): before a submission starts,
/// what has waited its time past its submissions goes, though none has
/// finished since (submissions seconds apart: a loading screen). Only what
/// the submissions finished so far allow, as at any burial.
fn bury_overdue() {
    if crate::guards::retire_lag() != 0 {
        bury(FINISHED.load(Ordering::Acquire));
    }
}

/// Objects [`retire`] dropped at once (no submission was running) and
/// kept until a running submission finished, since the start.
static RETIREMENTS: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// What the layer did to the host's objects lately, newest last (sweeps
/// that let host copies go, pipeline library calls, saves and trims): said
/// once when the host device is removed ([`log_removal_context`]), with
/// what the submitting thread and the pipeline workers were doing at that
/// moment. A device the driver removes "internally" names no command, and
/// the pass that happens to notice first names only the view it was at:
/// the three such losses of runs 72, 73 and 82 each came within 5 ms of a
/// pipeline library call that no line of the log tied to them.
/// `VICTORY_TRAIL=0`: nothing is kept and nothing is said.
static TRAIL: Mutex<std::collections::VecDeque<(u64, u32, String)>> = Mutex::new(std::collections::VecDeque::new());
/// The entries kept.
const TRAIL_MOST: usize = 96;

fn trail_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TRAIL").is_none_or(|v| v != "0"))
}

/// Microseconds since the first call.
pub(crate) fn now_us() -> u64 {
    static EPOCH: OnceLock<std::time::Instant> = OnceLock::new();
    EPOCH.get_or_init(std::time::Instant::now).elapsed().as_micros() as u64
}

/// The calling thread, as the log's other lines name threads.
pub(crate) fn thread_id() -> u32 {
    #[cfg(windows)]
    // SAFETY: a plain query.
    return unsafe { windows::Win32::System::Threading::GetCurrentThreadId() };
    // SAFETY: as above.
    #[cfg(not(windows))]
    return unsafe { libc::gettid() } as u32;
}

/// Notes something done to the host's objects ([`TRAIL`]); `what` is only
/// run when the trail is kept.
pub(crate) fn trail(what: impl FnOnce() -> String) {
    if !trail_on() {
        return;
    }
    let entry = (now_us(), thread_id(), what());
    let mut trail = TRAIL.lock().unwrap_or_else(|e| e.into_inner());
    if trail.len() >= TRAIL_MOST {
        trail.pop_front();
    }
    trail.push_back(entry);
}

/// What the submitting thread is doing (0 nothing: between submissions,
/// 1 preparing one, 2 waiting for the card to run it, 3 copying back what
/// it wrote), the lists of that submission, and since when ([`now_us`]).
static SUBMITTING: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

fn submitting(phase: u64, lists: usize) {
    SUBMITTING[1].store(lists as u64, Ordering::Relaxed);
    SUBMITTING[2].store(now_us(), Ordering::Relaxed);
    SUBMITTING[0].store(phase, Ordering::Relaxed);
}

/// What was going on when the host device went: whether a submission was
/// on the card, the pipeline library's state and the calls running in it,
/// and the trail.
pub(crate) fn removal_context() -> String {
    use std::fmt::Write;
    let now = now_us();
    let ms = |at: u64| now.saturating_sub(at) as f64 / 1000.0;
    let phase = match SUBMITTING[0].load(Ordering::Relaxed) {
        0 => "between submissions (nothing of ours was running on the card)",
        1 => "preparing a submission (nothing of ours was running on the card)",
        2 => "waiting for the card to run a submission",
        _ => "copying back what a submission wrote (nothing of ours was running on the card)",
    };
    let mut text = format!(
        "the submitting thread was {phase}, of {} lists, for {:.1} ms; {}; objects let go at once {} and after a running submission {}; submissions started {} finished {}",
        SUBMITTING[1].load(Ordering::Relaxed),
        ms(SUBMITTING[2].load(Ordering::Relaxed)),
        crate::pipeline::library_removal_note(),
        RETIREMENTS[0].load(Ordering::Relaxed),
        RETIREMENTS[1].load(Ordering::Relaxed),
        STARTED.load(Ordering::Relaxed),
        FINISHED.load(Ordering::Relaxed),
    );
    let trail = TRAIL.lock().unwrap_or_else(|e| e.into_inner());
    let _ = write!(text, "; the last {} things done, newest last:", trail.len());
    for (at, thread, what) in trail.iter() {
        let _ = write!(text, "\n  {:.1} ms before, thread {thread}: {what}", ms(*at));
    }
    text
}

/// Says [`removal_context`] in the log, once: called by whoever finds the
/// host device removed.
pub(crate) fn log_removal_context() {
    static SAID: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if !trail_on() || SAID.swap(true, Ordering::Relaxed) {
        return;
    }
    tracing::error!("when the host device went: {}", removal_context());
}

/// Diagnostics: where a submission's 'preparing' goes, microseconds since
/// the last copies line: refreshes flushed before a title write (a title
/// buffer copy or a deferred run, `Batch::title_written`), the final flush,
/// flushes of one copy before shaders are given its range
/// (`Batch::flush_one`), fills, preludes (`HostList::prelude`) and deferred
/// runs (their work alone). [`PREP_TOTAL`] is the whole 'preparing', so
/// the rest (`Host::card_before` and settle-side work, title buffer
/// copies, card fills, textures, the asking for the submission) is told.
#[cfg(feature = "diagnostics")]
pub(crate) static PREP_SPLIT: [std::sync::atomic::AtomicU64; 6] = [const { std::sync::atomic::AtomicU64::new(0) }; 6];
#[cfg(feature = "diagnostics")]
pub(crate) static PREP_TOTAL: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
#[cfg(feature = "diagnostics")]
pub(crate) const PREP_TITLE_WRITTEN: usize = 0;
#[cfg(feature = "diagnostics")]
pub(crate) const PREP_FINAL_FLUSH: usize = 1;
#[cfg(feature = "diagnostics")]
pub(crate) const PREP_FLUSH_ONE: usize = 2;
#[cfg(feature = "diagnostics")]
pub(crate) const PREP_FILLS: usize = 3;
#[cfg(feature = "diagnostics")]
pub(crate) const PREP_PRELUDES: usize = 4;
#[cfg(feature = "diagnostics")]
pub(crate) const PREP_RUNS: usize = 5;

/// Adds the time since its making to [`PREP_SPLIT`]`[.0]` when dropped.
#[cfg(feature = "diagnostics")]
struct PrepTimer(usize, std::time::Instant);

#[cfg(feature = "diagnostics")]
impl PrepTimer {
    fn new(at: usize) -> PrepTimer {
        PrepTimer(at, std::time::Instant::now())
    }
}

#[cfg(feature = "diagnostics")]
impl Drop for PrepTimer {
    fn drop(&mut self) {
        PREP_SPLIT[self.0].fetch_add(self.1.elapsed().as_micros() as u64, Ordering::Relaxed);
    }
}

/// Time spent in submissions since the last frame-rate line, in
/// microseconds: preparing them on the CPU (title memory copies, texture
/// detiling), then waiting for the GPU.
static SUBMISSION_US: [std::sync::atomic::AtomicU64; 2] =
    [std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0)];

/// After submissions: shader-written ranges compared and copied back into
/// title memory (microseconds, bytes that differed), since the last
/// frame-rate line.
static COPY_BACK: [std::sync::atomic::AtomicU64; 2] =
    [std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0)];

/// The card's clock, for the frame line of every run, in microseconds since
/// the last one: how long the card had nothing of ours queued; how much of
/// that while the thread that holds the submission lock was working (the
/// card idle behind us: preparing and copying back are done with the card
/// standing); and how long that thread stood waiting for the card.
///
/// Every send of lists to the queue is followed by a signal on a fence of
/// the clock's own ([`Host::card_sent`]). A thread of the clock waits for
/// the newest signal and notes the moment the card reached it with nothing
/// newer sent; the next send ends that idle stretch.
static CARD_CLOCK_US: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// Of the thread that holds the submission lock: the microseconds it has
/// worked so far (preparing, copying back; not its waits for the card), and
/// since when it works now ([`now_us`] plus one; 0: it does not).
static WORKING: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// The thread that holds the submission lock starts (`on`) or stops
/// working; whether it worked until now.
fn working(on: bool) -> bool {
    let now = now_us() + 1;
    let since = WORKING[1].swap(if on { now } else { 0 }, Ordering::Relaxed);
    if since != 0 {
        WORKING[0].fetch_add(now.saturating_sub(since), Ordering::Relaxed);
    }
    since != 0
}

/// [`WORKING`] as of now: microseconds worked so far.
fn worked() -> u64 {
    let since = WORKING[1].load(Ordering::Relaxed);
    let now = if since != 0 { (now_us() + 1).saturating_sub(since) } else { 0 };
    WORKING[0].load(Ordering::Relaxed) + now
}

/// The thread that holds the submission lock stood waiting for the card
/// from `since` until now ([`CARD_CLOCK_US`]).
fn stood(since: std::time::Instant) {
    let us = since.elapsed().as_micros() as u64;
    CARD_CLOCK_US[2].fetch_add(us, Ordering::Relaxed);
    // For the split of submissions ([`Split`]): a wait inside a settle
    // counts as the settle's.
    SPLIT.with(|s| {
        let mut v = s.get();
        if v.settling == 0 {
            v.card += us;
            s.set(v);
        }
    });
}

/// Who holds the submission lock ([`Host::lock_submission`]), by kind, for
/// the line of its holders ([`lock_line`]).
const HOLD_AHEAD: usize = 0;
const HOLD_AHEAD_HELPER: usize = 1;
const HOLD_WAITED: usize = 2;
const HOLD_WAITED_HELPER: usize = 3;
const HOLD_PRESENT: usize = 4;
const HOLD_SETTLE_SYNC: usize = 5;
const HOLD_SETTLE_FENCE: usize = 6;
const HOLD_SETTLE_VALUE: usize = 7;
const HOLD_SETTLE_DONE: usize = 8;
const HOLD_SETTLE_OTHER: usize = 9;
const HOLDERS: usize = 10;

/// The kinds' words on the line.
const HOLDER_NAMES: [&str; HOLDERS] = [
    "a title thread's submission sent ahead (with what follows it under the lock)",
    "the helper thread's submission sent ahead (work queues held)",
    "a title thread's submission waited for",
    "the helper thread's submission waited for",
    "the present's copy sent ahead",
    "a settle for a present or synchronous call",
    "a settle for a blocking fence wait",
    "a settle for a wait for a memory value",
    "the helper thread settling flights the card has run",
    "a settle for another reason",
];

/// Since the last frame-rate line, by holder kind: microseconds the
/// submission lock was held, times, and the longest hold; microseconds
/// waited for it, by the kind of the one waiting; and of the waits of
/// submissions (kinds below [`HOLD_PRESENT`]), the microseconds by the kind
/// of the holder that let it go last before the wait ended.
static LOCK_HELD: [std::sync::atomic::AtomicU64; 3 * HOLDERS] = [const { std::sync::atomic::AtomicU64::new(0) }; 3 * HOLDERS];
static LOCK_WAITED: [std::sync::atomic::AtomicU64; HOLDERS] = [const { std::sync::atomic::AtomicU64::new(0) }; HOLDERS];
static LOCK_BEHIND: [std::sync::atomic::AtomicU64; HOLDERS] = [const { std::sync::atomic::AtomicU64::new(0) }; HOLDERS];
/// The kind of the last holder of the submission lock.
static LAST_HOLDER: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(HOLD_WAITED);

thread_local! {
    /// The helper thread of [`late`] ([`late_helper`]): what it submits is
    /// counted apart.
    static HELPER: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// This thread's waits, for [`Split`]: see [`Waits`].
    static SPLIT: std::cell::Cell<Waits> =
        const { std::cell::Cell::new(Waits { lock: 0, settle: 0, card: 0, settling: 0, submitting: 0 }) };
}

/// A thread's waits so far, in microseconds: for the submission lock, in
/// settles (their whole time: [`Host::settle`], [`relay_wait`]), and for
/// the card outside settles ([`stood`]); and how deep in settles, and in
/// calls that submit ([`Split`]), it is now.
#[derive(Clone, Copy)]
struct Waits {
    lock: u64,
    settle: u64,
    card: u64,
    settling: u32,
    submitting: u32,
}

/// The submission lock, held: what it guards is the value last signalled
/// on the host's fence. Letting it go counts the hold for its kind.
struct Held<'a> {
    guard: std::sync::MutexGuard<'a, u64>,
    kind: usize,
    since: std::time::Instant,
}

impl std::ops::Deref for Held<'_> {
    type Target = u64;
    fn deref(&self) -> &u64 {
        &self.guard
    }
}

impl std::ops::DerefMut for Held<'_> {
    fn deref_mut(&mut self) -> &mut u64 {
        &mut self.guard
    }
}

impl Drop for Held<'_> {
    fn drop(&mut self) {
        let us = self.since.elapsed().as_micros() as u64;
        LOCK_HELD[3 * self.kind].fetch_add(us, Ordering::Relaxed);
        LOCK_HELD[3 * self.kind + 1].fetch_add(1, Ordering::Relaxed);
        LOCK_HELD[3 * self.kind + 2].fetch_max(us, Ordering::Relaxed);
        // Before the guard goes (fields drop after this): whoever gets
        // the lock next finds this kind.
        LAST_HOLDER.store(self.kind, Ordering::Relaxed);
    }
}

/// The holder kind of a settle for `why` ([`settle_now`]).
fn settle_holder(why: usize) -> usize {
    match why {
        WHY_SYNC => HOLD_SETTLE_SYNC,
        WHY_FENCE => HOLD_SETTLE_FENCE,
        WHY_VALUE => HOLD_SETTLE_VALUE,
        WHY_CARD_DONE => HOLD_SETTLE_DONE,
        _ => HOLD_SETTLE_OTHER,
    }
}

/// The holder kind of a submission: sent ahead (`late`) or waited for, by
/// the helper thread or not.
fn submit_holder(late: bool) -> usize {
    match (late, HELPER.with(|h| h.get())) {
        (true, false) => HOLD_AHEAD,
        (true, true) => HOLD_AHEAD_HELPER,
        (false, false) => HOLD_WAITED,
        (false, true) => HOLD_WAITED_HELPER,
    }
}

/// A settle under way on this thread ([`Split`]): its whole time counts as
/// the settle's, once however deep settles nest.
struct Settling(std::time::Instant);

impl Settling {
    fn start() -> Self {
        SPLIT.with(|s| {
            let mut v = s.get();
            v.settling += 1;
            s.set(v);
        });
        Settling(std::time::Instant::now())
    }
}

impl Drop for Settling {
    fn drop(&mut self) {
        let us = self.0.elapsed().as_micros() as u64;
        SPLIT.with(|s| {
            let mut v = s.get();
            v.settling = v.settling.saturating_sub(1);
            if v.settling == 0 {
                v.settle += us;
            }
            s.set(v);
        });
    }
}

/// This thread's processor time so far (user plus kernel), in
/// microseconds; `None` where it is not asked (Windows).
fn thread_cpu_us() -> Option<u64> {
    #[cfg(windows)]
    return None;
    #[cfg(not(windows))]
    return {
        let (user, kernel) = crate::linux::cpu_times(true);
        Some(user + kernel)
    };
}

/// Since the last frame-rate line, of the calls that submit
/// ([`Host::execute`], [`Host::execute_late`], `execute_own`) on every
/// thread, in microseconds: their whole time; of it waiting for the
/// submission lock, in settles, and for the card outside settles; the
/// processor time of their threads in them; and the calls. Then the same
/// six ([`SPLIT_OUTSIDE`] on) of the settles outside those calls
/// ([`settle_now`]: for a present, a fence, a memory value, a resize),
/// without the processor time.
static SPLIT_US: [std::sync::atomic::AtomicU64; 12] = [const { std::sync::atomic::AtomicU64::new(0) }; 12];

/// Where in [`SPLIT_US`] the settles outside calls that submit begin.
const SPLIT_OUTSIDE: usize = 6;

/// One call that submits, or a settle outside one ([`Split::outside`]),
/// timed for [`SPLIT_US`] from its start to its end (with what it does
/// after the submission lock is let go).
struct Split {
    called: std::time::Instant,
    cpu: Option<u64>,
    waits: Waits,
    /// Its first place in [`SPLIT_US`]; `None`: not counted (a settle
    /// inside a call that submits, counted there).
    at: Option<usize>,
}

impl Split {
    fn start() -> Self {
        let waits = SPLIT.with(|s| {
            let v = s.get();
            s.set(Waits { submitting: v.submitting + 1, ..v });
            v
        });
        Split { called: std::time::Instant::now(), cpu: thread_cpu_us(), waits, at: Some(0) }
    }

    /// A settle outside calls that submit ([`settle_now`]).
    fn outside() -> Self {
        let waits = SPLIT.with(|s| s.get());
        let at = (waits.submitting == 0).then_some(SPLIT_OUTSIDE);
        Split { called: std::time::Instant::now(), cpu: None, waits, at }
    }
}

impl Drop for Split {
    fn drop(&mut self) {
        let now = SPLIT.with(|s| {
            let v = s.get();
            if self.at == Some(0) {
                s.set(Waits { submitting: v.submitting.saturating_sub(1), ..v });
            }
            v
        });
        let Some(at) = self.at else {
            return;
        };
        let add = |i: usize, us: u64| SPLIT_US[at + i].fetch_add(us, Ordering::Relaxed);
        add(0, self.called.elapsed().as_micros() as u64);
        add(1, now.lock.saturating_sub(self.waits.lock));
        add(2, now.settle.saturating_sub(self.waits.settle));
        add(3, now.card.saturating_sub(self.waits.card));
        if let (Some(before), Some(after)) = (self.cpu, thread_cpu_us()) {
            add(4, after.saturating_sub(before));
        }
        add(5, 1);
    }
}

/// For the frame-rate line: who held the submission lock per frame, and
/// who waited for it (every run; two clock reads per hold).
fn lock_line(frames: f64) {
    let ms = |a: &std::sync::atomic::AtomicU64| a.swap(0, Ordering::Relaxed) as f64 / 1000.0 / frames;
    let mut held = Vec::new();
    let mut all = 0.0;
    for (kind, name) in HOLDER_NAMES.iter().enumerate() {
        let us = ms(&LOCK_HELD[3 * kind]);
        let n = LOCK_HELD[3 * kind + 1].swap(0, Ordering::Relaxed) as f64 / frames;
        let longest = LOCK_HELD[3 * kind + 2].swap(0, Ordering::Relaxed) as f64 / 1000.0;
        all += us;
        if n > 0.0 {
            held.push(format!("{name} {us:.1} ms in {n:.1} (the longest {longest:.1} ms)"));
        }
    }
    let waited: Vec<String> = HOLDER_NAMES
        .iter()
        .zip(&LOCK_WAITED)
        .filter_map(|(name, a)| {
            let w = ms(a);
            (w >= 0.05).then(|| format!("{name} {w:.1} ms"))
        })
        .collect();
    let behind: Vec<String> = HOLDER_NAMES
        .iter()
        .zip(&LOCK_BEHIND)
        .filter_map(|(name, a)| {
            let w = ms(a);
            (w >= 0.05).then(|| format!("{name} {w:.1} ms"))
        })
        .collect();
    let none = |v: Vec<String>| if v.is_empty() { "none".to_owned() } else { v.join(", ") };
    tracing::info!(
        "the submission lock per frame: held {all:.1} ms, by {}; waited for, by who waited: {}; the submissions' waits \
         by who let it go last before each ended: {}",
        none(held),
        none(waited),
        none(behind)
    );
}

/// For scripts (`tools/framestats.py`): one line per frame-rate line in
/// fixed words, every value a name and a number (`-`: not known here).
fn frame_stats_text(fields: &[(&str, Option<f64>)]) -> String {
    let mut text = String::from("frame stats:");
    for (i, (name, value)) in fields.iter().enumerate() {
        text.push_str(if i == 0 { " " } else { ", " });
        text.push_str(name);
        match value {
            Some(v) => text.push_str(&format!(" {v:.1}")),
            None => text.push_str(" -"),
        }
    }
    text
}

/// [`frame_stats_text`] of this frame-rate line: `ms` the frame's time,
/// `clock` what [`card_clock_line`] said, `settled_ms` the settles' waits
/// for the card on every thread. The waits "in submissions" are those of
/// the calls that submit ([`Split`]); those "outside submissions" of the
/// settles title threads ask for themselves ([`settle_now`]), which hold
/// the title as well.
#[allow(clippy::too_many_arguments)]
fn frame_stats_line(frame: u64, fps: f64, ms: f64, draws: f64, making: u64, clock: [f64; 3], settled_ms: f64, frames: f64) {
    let [idle, behind, _] = clock;
    let s: Vec<u64> = SPLIT_US.iter().map(|a| a.swap(0, Ordering::Relaxed)).collect();
    let per = |us: u64| us as f64 / 1000.0 / frames;
    let [total, lock, settle, card] = [s[0], s[1], s[2], s[3]].map(per);
    let o = SPLIT_OUTSIDE;
    let [outside, outside_lock, outside_settle] = [s[o], s[o + 1], s[o + 2] + s[o + 3]].map(per);
    let cpu = if cfg!(windows) { None } else { Some(per(s[4])) };
    let busy = (ms - idle).max(0.0);
    let running = (total - lock - settle - card).max(0.0);
    let fields = [
        ("frame", Some(frame as f64)),
        ("fps", Some(fps)),
        ("frame ms", Some(ms)),
        ("draws", Some(draws)),
        ("pipelines being made", Some(making as f64)),
        ("card busy ms", Some(busy)),
        ("card idle ms", Some(idle)),
        ("card idle behind us ms", Some(behind)),
        ("submissions", Some(s[5] as f64 / frames)),
        ("in submissions ms", Some(total)),
        ("running ms", Some(running)),
        ("running cpu ms", cpu),
        ("in submissions lock wait ms", Some(lock)),
        ("in submissions settle wait ms", Some(settle)),
        ("in submissions card wait ms", Some(card)),
        ("settles all threads card wait ms", Some(settled_ms)),
        ("settles outside submissions", Some(s[o + 5] as f64 / frames)),
        ("outside submissions ms", Some(outside)),
        ("outside submissions lock wait ms", Some(outside_lock)),
        ("outside submissions settle wait ms", Some(outside_settle)),
    ];
    tracing::info!("{}", frame_stats_text(&fields));
    // The phases of `VICTORY_AB` end here, on this line's numbers.
    crate::ab::window(frames, [busy, total, running]);
}

/// What [`CARD_CLOCK_US`] is measured with.
struct CardClock {
    fence: ID3D12Fence,
    /// Signals sent so far; and, while the card has reached the last of
    /// them, since when and what [`worked`] said then.
    state: Mutex<(u64, Option<(std::time::Instant, u64)>)>,
    sent: std::sync::Condvar,
}

// SAFETY: a fence (free-threaded) behind a lock.
unsafe impl Send for CardClock {}
// SAFETY: as above.
unsafe impl Sync for CardClock {}

/// The clock's thread: waits for the newest signal sent and notes when the
/// card got there with nothing newer behind it.
fn card_clock_watch(clock: &'static CardClock) {
    let Ok(event) = new_event() else {
        return;
    };
    let mut seen = 0;
    loop {
        ending_guard(victory_loader::ending::Site::Watches);
        let target = {
            let mut state = clock.state.lock().unwrap_or_else(|e| e.into_inner());
            while state.0 == seen {
                state = clock.sent.wait(state).unwrap_or_else(|e| e.into_inner());
            }
            state.0
        };
        // SAFETY: the clock's fence and this thread's event.
        let waited = unsafe { wait_on(&clock.fence, target, event) };
        seen = target;
        let mut state = clock.state.lock().unwrap_or_else(|e| e.into_inner());
        if state.0 == target && state.1.is_none() {
            state.1 = Some((std::time::Instant::now(), worked()));
        }
        drop(state);
        // The sends this signal follows have run: their stamps are read
        // (`crate::card_stamp`, off unless asked for), on the stamps' own
        // thread; here only an atomic and a wake.
        if waited.is_ok() && crate::card_stamp::on() {
            crate::card_stamp::landed(target);
        }
    }
}

/// For the frame-rate line: [`CARD_CLOCK_US`] per frame, `ms` being the
/// frame's time; what it said, in ms per frame (idle, idle behind us,
/// stood waiting).
fn card_clock_line(frames: f64, ms: f64) -> [f64; 3] {
    let [idle, behind, stood] = [0, 1, 2].map(|i| CARD_CLOCK_US[i].swap(0, Ordering::Relaxed) as f64 / 1000.0 / frames);
    tracing::info!(
        "the card's clock per frame: nothing of ours queued {idle:.1} ms (the card about {:.0}% busy by this count), \
         {behind:.1} ms of that while the submitting thread was working (the card idle behind us), the rest while the title \
         had not submitted; the submitting thread stood waiting for the card {stood:.1} ms",
        if ms > 0.0 { (100.0 * (1.0 - idle / ms)).clamp(0.0, 100.0) } else { 0.0 }
    );
    [idle, behind, stood]
}

/// Since the last frame-rate line: microseconds the swap chain's `Present`
/// took (vkd3d-proton waits there for the frames before it beyond its
/// frame latency: with presents sent ahead, [`late_free_present`], that is
/// where the title stands for the card).
static PRESENT_US: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// For the frame-rate line, every run: how far the CPU and the card
/// overlap, per frame, in one line for comparing runs with and without
/// [`late`] and [`relay`]: submissions, those sent ahead, the waits of the
/// thread holding the submission lock for the card (and of it, the settles
/// of flights and the waits for the relay), the time in `Present`, and the
/// card's idle time (of it, while the submitting thread worked).
fn overlap_line(frames: f64, ms: f64, ahead: f64, settled_ms: f64, [idle, behind, stood]: [f64; 3]) {
    static LAST: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let started = STARTED.load(Ordering::Relaxed);
    let submissions = started.saturating_sub(LAST.swap(started, Ordering::Relaxed)) as f64 / frames;
    let present = PRESENT_US.swap(0, Ordering::Relaxed) as f64 / 1000.0 / frames;
    tracing::info!(
        "overlap per frame of {ms:.1} ms: {submissions:.1} submissions, {ahead:.1} of them sent ahead without a wait \
         (VICTORY_LATE_WAIT {}, VICTORY_RELAY {}); the submitting thread waited for the card {stood:.1} ms \
         ({settled_ms:.1} of it settling flights or waiting for the relay to land them), Present took {present:.1} ms; \
         the card stood idle {idle:.1} ms, {behind:.1} of it while the submitting thread worked",
        late_stage(),
        if relay_exact() {
            2
        } else {
            u8::from(relay())
        }
    );
}

/// A frame's share of the frame line's times (diagnostics: a replay times
/// its frames with them), taken: microseconds preparing submissions, of it
/// title memory copies (and their bytes) and texture refreshes (and the
/// bytes hashed); waiting for the card; copying back (and the bytes that
/// differed).
#[cfg(feature = "diagnostics")]
#[cfg_attr(windows, allow(dead_code))]
pub(crate) fn take_frame_times() -> [u64; 8] {
    let take = |a: &std::sync::atomic::AtomicU64| a.swap(0, Ordering::Relaxed);
    [
        take(&SUBMISSION_US[0]),
        take(&PREPARING[0]),
        take(&PREPARING[1]),
        take(&PREPARING[2]),
        take(&PREPARING[3]),
        take(&SUBMISSION_US[1]),
        take(&COPY_BACK[0]),
        take(&COPY_BACK[1]),
    ]
}

/// Of the preparing: title memory copies (microseconds, bytes) and texture
/// refreshes (microseconds, bytes hashed), since the last frame-rate line.
pub(crate) static PREPARING: [std::sync::atomic::AtomicU64; 4] = [
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
];

/// Host buffers made since the start, as (count, bytes): in the upload heap
/// (staging, list scratch), shared with the processor (host copies of title
/// memory) and the graphics card's own (indirect arguments, twins' copies).
/// For the memory line: against what is alive, they show what was let go.
pub(crate) static MADE: [std::sync::atomic::AtomicU64; 6] = [const { std::sync::atomic::AtomicU64::new(0) }; 6];

/// What of that is alive now, for the memory line (`MADE` counts what was
/// ever made: 42,607 upload buffers, 77.9 GB, in five minutes of run 60,
/// and nothing said how many were alive): host lists; the lists' scratch
/// chunks and their bytes; of those, the chunks no list holds (kept for the
/// next list, [`Spare`]) and their bytes; chunks taken from those kept
/// instead of made, since the start; and the lists' other upload buffers
/// (texture data copied from buffers, scratch too big for a chunk) and
/// their bytes.
pub(crate) static ALIVE: [std::sync::atomic::AtomicU64; 8] = [const { std::sync::atomic::AtomicU64::new(0) }; 8];

/// About host lists, for the memory line: lists made by the host since the
/// start; preludes made (a list's second allocator and list, made when it
/// first needs one, [`lazy_prelude`]); and, in diagnostics builds, the
/// bytes the process's private memory grew by while lists were being made
/// (what a list costs: host objects with the driver's command memory; 631
/// lists were alive in run 65, each with a prelude it may never use).
/// Then the lists alive that were never reset since they were made: the
/// host sides of title lists the title made and has not used (a host list
/// cost 0.68 MB of private memory in run 69: 431 MB for the 632 the title
/// makes at its start).
pub(crate) static LISTS: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// The process's private bytes (diagnostics: around the making of lists).
#[cfg(all(not(windows), feature = "diagnostics"))]
fn private_bytes() -> u64 {
    crate::linux::process_memory().1
}

/// The process's private bytes (diagnostics: around the making of lists).
#[cfg(all(windows, feature = "diagnostics"))]
fn private_bytes() -> u64 {
    use windows_sys::Win32::System::ProcessStatus::{K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut c = PROCESS_MEMORY_COUNTERS {
        cb: size_of::<PROCESS_MEMORY_COUNTERS>() as u32,
        ..Default::default()
    };
    // SAFETY: our own process and a sized structure.
    unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.cb) };
    c.PagefileUsage as u64
}

/// What the runtime does when the host GPU fails for good: report it like a
/// crash and end the run. The console has no such state, and carrying on
/// draws nothing at seconds per frame.
static ON_FAILURE: OnceLock<fn(&str) -> !> = OnceLock::new();

/// Sets what a host GPU failure does (the runtime's crash report).
pub fn on_failure(report: fn(&str) -> !) {
    let _ = ON_FAILURE.set(report);
}

/// Ends the run on a host GPU failure: what failed, the removal reason and
/// the debug layer's first error, if any (`VICTORY_D3D12_DEBUG=1` in a
/// diagnostics build names the command).
///
/// The one ending of the process (`victory_loader::ending`): the first
/// thread here latches and writes the line; a second finder parks without a
/// line, and the paths into the host device taken every frame park at
/// their entry once latched ([`ending_guard`]; the ones that do not are
/// named in `victory_loader::ending`). The line ends with how many threads the
/// latch stopped, a moment later. Runs xa and xr: the relay's ending ran
/// while two title threads were in the driver, which faulted.
pub(crate) fn fail(what: std::fmt::Arguments) -> ! {
    use victory_loader::ending;
    if !ending::latch(false) {
        ending::park(ending::Site::Finder);
    }
    // If a lock this thread needs is held by a parked thread, the run still
    // ends.
    ending::backstop(10);
    let mut text = what.to_string();
    if let Some(host) = host() {
        // SAFETY: a plain query.
        if let Err(e) = unsafe { host.device.GetDeviceRemovedReason() } {
            ending::found_removed();
            // SAFETY: a plain query.
            let completed = unsafe { host.fence.GetCompletedValue() };
            text.push_str(&format!("; device removed: {e}; {}", loss_text(completed)));
            log_removal_context();
        }
        match host.log_messages() {
            Some(first) => text.push_str(&format!("; debug layer: {first}")),
            None if host.messages.is_none() => text.push_str(
                "; a diagnostics build with VICTORY_D3D12_DEBUG=1 names the command",
            ),
            None => {}
        }
    }
    // The threads that reach a guard meanwhile park there; a call already
    // in the driver that faults ends with the loss's status (the signal
    // handler waits for this line).
    std::thread::sleep(std::time::Duration::from_millis(ENDING_SETTLE_MS));
    text.push_str(&format!("; host GPU ending: {}", ending::stopped_text()));
    tracing::error!("{text}");
    // Tests have no log: the reason goes to their output.
    #[cfg(test)]
    eprintln!("host GPU failure: {text}");
    match ON_FAILURE.get() {
        Some(report) => report(&text),
        None => std::process::abort(),
    }
}

/// How long the ending waits, after the latch, for the other threads to
/// reach a guard before it counts them (milliseconds).
const ENDING_SETTLE_MS: u64 = 200;

/// At the entry of a path into the host device: parks the thread for good
/// once a host GPU failure is being ended ([`fail`]); one atomic load
/// while running.
#[inline]
pub(crate) fn ending_guard(site: victory_loader::ending::Site) {
    victory_loader::ending::guard(site);
}

/// The host GPU, created on first use; `None` without one (a run then
/// behaves as before: nothing executes), and in a process that stays
/// offline ([`stay_offline`]).
pub(crate) fn host() -> Option<&'static Host> {
    static HOST: OnceLock<Option<Host>> = OnceLock::new();
    HOST.get_or_init(|| {
        if OFFLINE.load(Ordering::Relaxed) {
            tracing::info!("no host D3D12 device: this process stays offline");
            return None;
        }
        match create() {
            Ok(host) => Some(host),
            Err(e) => {
                tracing::warn!(error = %e, "no host D3D12 device; command lists will not run");
                None
            }
        }
    })
    .as_ref()
}

/// Set by [`stay_offline`].
static OFFLINE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// No host device is made in this process from here on: [`host`] gives
/// `None`, and so whatever would ask the GPU finds none (an offline check,
/// which must not touch the GPU). Whether there is none: false if one was
/// made before.
pub(crate) fn stay_offline() -> bool {
    OFFLINE.store(true, Ordering::Relaxed);
    host().is_none()
}

/// What a stalled replay waits for (diagnostics).
#[cfg(feature = "diagnostics")]
#[cfg_attr(windows, allow(dead_code))]
pub(crate) struct GpuProgress {
    /// The last value sent to the host queue's fence (`None` while the
    /// submission lock is held), and the value the card has reached.
    pub(crate) sent: Option<u64>,
    pub(crate) reached: u64,
    pub(crate) removed: bool,
    /// Submissions started and finished.
    pub(crate) started: u64,
    pub(crate) finished: u64,
    /// What the submitting thread does ([`removal_context`]'s phases: 2 is
    /// waiting for the card) and for how many milliseconds.
    pub(crate) phase: u64,
    pub(crate) phase_ms: u64,
}

#[cfg(feature = "diagnostics")]
#[cfg_attr(windows, allow(dead_code))]
pub(crate) fn gpu_progress() -> Option<GpuProgress> {
    let host = host()?;
    let sent = host.submitted.try_lock().ok().map(|s| *s);
    // SAFETY: plain queries.
    let (reached, removed) = unsafe {
        (host.fence.GetCompletedValue(), host.device.GetDeviceRemovedReason().is_err())
    };
    Some(GpuProgress {
        sent,
        reached,
        removed,
        started: STARTED.load(Ordering::Relaxed),
        finished: FINISHED.load(Ordering::Relaxed),
        phase: SUBMITTING[0].load(Ordering::Relaxed),
        phase_ms: now_us().saturating_sub(SUBMITTING[2].load(Ordering::Relaxed)) / 1000,
    })
}

fn create() -> windows::core::Result<Host> {
    // The card's use before our device (`crate::vram::sample_driver`).
    crate::vram::driver_first();
    // The memory guards that are on say so now (`crate::guards`).
    crate::guards::startup();
    // So do the small texture rules (`crate::same`).
    crate::same::startup();
    // SAFETY: plain D3D12 object creation with valid descriptions.
    unsafe {
        // The debug layer only in builds with diagnostics (on Windows;
        // vkd3d-proton's checks are its own, `VKD3D_CONFIG`).
        let debug = cfg!(all(windows, feature = "diagnostics"))
            && std::env::var_os("VICTORY_D3D12_DEBUG").is_some();
        #[cfg(windows)]
        if debug {
            let mut layer: Option<ID3D12Debug> = None;
            match D3D12GetDebugInterface(&mut layer) {
                Ok(()) => layer.iter().for_each(|l| l.EnableDebugLayer()),
                Err(e) => tracing::warn!(error = %e, "no D3D12 debug layer"),
            }
            // GPU-based validation (`VICTORY_D3D12_GBV`): out-of-range
            // descriptor heap indices and the like become messages naming
            // the command instead of page faults. Without state tracking
            // (directly indexed textures are not transitioned).
            if std::env::var_os("VICTORY_D3D12_GBV").is_some()
                && let Some(l) = &layer
            {
                if let Ok(d1) = l.cast::<ID3D12Debug1>() {
                    d1.SetEnableGPUBasedValidation(true);
                }
                if let Ok(d2) = l.cast::<ID3D12Debug2>() {
                    d2.SetGPUBasedValidationFlags(
                        D3D12_GPU_BASED_VALIDATION_FLAGS_DISABLE_STATE_TRACKING,
                    );
                }
                tracing::info!("GPU-based validation on");
            }
        }
        // Diagnostics: device-removed data (the command that faulted, the
        // faulting address), read when the device is removed.
        #[cfg(windows)]
        if dred_on() {
            let mut dred: Option<ID3D12DeviceRemovedExtendedDataSettings> = None;
            if D3D12GetDebugInterface(&mut dred).is_ok()
                && let Some(dred) = dred
            {
                dred.SetAutoBreadcrumbsEnablement(D3D12_DRED_ENABLEMENT_FORCED_ON);
                dred.SetPageFaultEnablement(D3D12_DRED_ENABLEMENT_FORCED_ON);
            }
        }
        #[cfg(not(windows))]
        let device = {
            let mut raw = std::ptr::null_mut();
            let hr = victory_shader::hostlib::create_device(
                D3D_FEATURE_LEVEL_12_0.0,
                (&ID3D12Device::IID as *const windows::core::GUID).cast(),
                &mut raw,
            )
            .map_err(|e| {
                tracing::warn!("{e}");
                windows::core::Error::from_hresult(windows::Win32::Foundation::E_FAIL)
            })?;
            windows::core::HRESULT(hr).ok()?;
            // SAFETY: the device the call returned, one reference ours.
            Some(ID3D12Device::from_raw(raw))
        };
        #[cfg(windows)]
        let mut device: Option<ID3D12Device> = None;
        // Diagnostics: the software adapter, on which a shader's wild access
        // is an access violation in this process (a crash report with the
        // address and instruction) instead of a GPU fault and driver reset.
        #[cfg(windows)]
        if cfg!(feature = "diagnostics") && std::env::var_os("VICTORY_D3D12_WARP").is_some() {
            let adapter = warp_adapter()?;
            D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut device)?;
            tracing::info!("host device on the software adapter (WARP)");
        } else {
            D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut device)?;
        }
        let device = device.ok_or_else(windows::core::Error::empty)?;
        // `VICTORY_D3D12_BACKGROUND=0`: the runtime's background work (the
        // driver compiling shaders again on the "D3D Background Thread"s,
        // for minutes after pipelines were made or loaded) is switched off.
        // An experiment: while those threads ran, the same shot took
        // 1,000-1,200 ms a frame, and 830-950 ms from the moment they
        // stopped (run 54, 08:32:01 to 08:32:06). Left as it is by default:
        // whether the card is slower with the shaders it then keeps is not
        // known.
        if std::env::var_os("VICTORY_D3D12_BACKGROUND").is_some_and(|v| v == "0")
            && let Ok(device6) = device.cast::<ID3D12Device6>()
        {
            let set = device6.SetBackgroundProcessingMode(
                D3D12_BACKGROUND_PROCESSING_MODE_DISABLE_BACKGROUND_WORK,
                D3D12_MEASUREMENTS_ACTION_KEEP_ALL,
                None,
                None,
            );
            tracing::info!(ok = set.is_ok(), "the host's background shader work is switched off (VICTORY_D3D12_BACKGROUND=0)");
        }
        // the widest wave the GPU runs: 32 (NVIDIA) gets console wave64 compute programs whose
        // cross-lane code stays in 32-lane halves translated for waves of 32
        let mut o1 = D3D12_FEATURE_DATA_D3D12_OPTIONS1::default();
        if device
            .CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS1, (&raw mut o1).cast(), size_of_val(&o1) as u32)
            .is_ok()
        {
            tracing::info!(min = o1.WaveLaneCountMin, max = o1.WaveLaneCountMax, "host wave lanes");
            victory_shader::emit::set_host_max_wave(o1.WaveLaneCountMax);
        }
        let messages = debug
            .then(|| device.cast::<ID3D12InfoQueue>().ok())
            .flatten();
        let queue: ID3D12CommandQueue = device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
            Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
            ..Default::default()
        })?;
        let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
        #[cfg(windows)]
        let event = CreateEventW(None, false, false, None)?;
        // vkd3d-proton waits in `SetEventOnCompletion` when given no event.
        #[cfg(not(windows))]
        let event = HANDLE::default();
        let rtvs: ID3D12DescriptorHeap =
            device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
                NumDescriptors: RTV_RING,
                ..Default::default()
            })?;
        let rtv_size = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV);
        let dsvs: ID3D12DescriptorHeap =
            device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_DSV,
                NumDescriptors: RTV_RING,
                ..Default::default()
            })?;
        let dsv_size = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_DSV);
        #[cfg(windows)]
        let adapter = CreateDXGIFactory2::<IDXGIFactory4>(DXGI_CREATE_FACTORY_FLAGS(0))
            .and_then(|factory| factory.EnumAdapterByLuid::<IDXGIAdapter3>(device.GetAdapterLuid()))
            .ok();
        // shortcut: Linux has no DXGI adapter, so no memory budget from the
        // system ([`Host::video_memory`]): what asks for one takes its
        // fallback (the texture queue: 4 GiB of textures, or
        // `VICTORY_TEXTURE_BUDGET_MB`).
        #[cfg(not(windows))]
        let adapter = None;
        tracing::info!("host D3D12 device ready");
        // Said at the start if it is on (`VICTORY_MESH_X=1`).
        crate::indirect::mesh_x();
        // The widest row of groups the host names, and whether indirect
        // dispatches past 65,535 groups then run whole
        // (`VICTORY_DISPATCH_SPLIT=1`): asked before any clamp is made.
        crate::indirect::dispatch_rows(&device);
        // DXC's first compile, while nothing is guarded yet (see there):
        // the clamp's. Our other shaders are emitted as DXIL on Linux
        // (`victory_shader::emit::ours`), with no compiler.
        #[cfg(not(windows))]
        if std::env::var_os("VICTORY_DXCOMPILER").is_some() {
            let _ = crate::indirect::compiled();
        }
        Ok(Host {
            device,
            queue,
            fence,
            submitted: Mutex::new(0),
            event,
            rtvs,
            rtv_size,
            dsvs,
            dsv_size,
            next_dsv: AtomicU32::new(0),
            messages,
            next_rtv: AtomicU32::new(0),
            presenter: Mutex::new(None),
            adapter,
        })
    }
}

/// DXGI may return hardware for `EnumWarpAdapter` (notably under Proton).
/// Reject it before creating a device in diagnostics' software-only mode.
#[cfg(windows)]
fn warp_adapter() -> windows::core::Result<IDXGIAdapter> {
    // SAFETY: plain DXGI adapter queries.
    unsafe {
        let factory: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0))?;
        let adapter: IDXGIAdapter = factory.EnumWarpAdapter()?;
        let desc = adapter.cast::<IDXGIAdapter1>()?.GetDesc1()?;
        if desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 == 0 {
            tracing::warn!(
                vendor = format_args!("{:#x}", desc.VendorId),
                flags = format_args!("{:#x}", desc.Flags),
                "DXGI did not identify the WARP adapter as software; refusing device"
            );
            return Err(windows::core::Error::from_hresult(
                windows::Win32::Foundation::E_FAIL,
            ));
        }
        Ok(adapter)
    }
}

#[cfg(all(test, windows))]
mod tests {
    #[test]
    fn sparse_copies_preserve_islands_and_observe_remaps() {
        use windows_sys::Win32::System::Memory::*;
        const N: usize = 5 << 16;
        // SAFETY: we reserve a private region, commit selected pages inside it,
        // and only directly access the pages while they are writable.
        unsafe {
            let base = VirtualAlloc(std::ptr::null(), N, MEM_RESERVE, PAGE_NOACCESS).cast::<u8>();
            assert!(!base.is_null());
            let mut expected = vec![0; N];
            for (offset, value) in [(0, 9), (2 << 16, 37), (N - 4096, 85)] {
                let at = base.add(offset);
                assert_eq!(VirtualAlloc(at.cast(), 4096, MEM_COMMIT, PAGE_READWRITE), at.cast());
                at.write_bytes(value, 4096);
                expected[offset..offset + 4096].fill(value);
            }
            for remap in [false, true] {
                if remap {
                    let mut old = 0;
                    assert_ne!(VirtualProtect(base.cast(), 4096, PAGE_NOACCESS, &mut old), 0);
                    expected[..4096].fill(0);
                    let at = base.add(1 << 16);
                    assert_eq!(VirtualAlloc(at.cast(), 4096, MEM_COMMIT, PAGE_READWRITE), at.cast());
                    at.write_bytes(0xc7, 4096);
                    expected[1 << 16..(1 << 16) + 4096].fill(0xc7);
                }
                let mut out = vec![0xee; N];
                super::copy_mapped(out.as_mut_ptr().add(27), base.add(27), N - 54, false);
                assert_eq!(out[27..N - 27], expected[27..N - 27]);
                assert!(out[..27].iter().chain(&out[N - 27..]).all(|&v| v == 0xee));
            }
            assert_ne!(VirtualFree(base.cast(), 0, MEM_RELEASE), 0);
        }
    }

    use super::*;

    #[test]
    fn an_empty_submission_leaves_the_host_fence_untouched() {
        let Ok(host) = create() else { return }; // no host GPU here
        host.execute(&[]);
        let submitted = *host.submitted.lock().unwrap();
        // SAFETY: a plain query of the test's own fence.
        let completed = unsafe { host.fence.GetCompletedValue() };
        assert_eq!((submitted, completed), (0, 0));
    }

    #[test]
    fn warp_adapter_accepts_only_software() {
        // This probes DXGI without creating a D3D12 device or running a title.
        // SAFETY: plain DXGI adapter queries.
        let raw = unsafe {
            let Ok(factory) = CreateDXGIFactory2::<IDXGIFactory4>(DXGI_CREATE_FACTORY_FLAGS(0))
            else {
                return;
            };
            factory.EnumWarpAdapter::<IDXGIAdapter>()
        };
        let Ok(raw) = raw else { return };
        // SAFETY: EnumWarpAdapter returns a DXGI adapter, which implements
        // IDXGIAdapter1; `raw` owns that interface.
        let desc = unsafe { raw.cast::<IDXGIAdapter1>().unwrap().GetDesc1().unwrap() };
        eprintln!(
            "EnumWarpAdapter: vendor={:#x}, flags={:#x}",
            desc.VendorId, desc.Flags
        );
        assert_eq!(
            warp_adapter().is_ok(),
            desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 != 0,
        );
    }
}

/// A host command list and its allocator, always used together.
pub(crate) struct HostList {
    allocator: ID3D12CommandAllocator,
    pub(crate) list: ID3D12GraphicsCommandList,
    /// Work for submission time, in recorded order.
    deferred: Mutex<Deferred>,
    /// Upload memory for data the list's draws make (expanded vertices),
    /// reused after a reset.
    scratch: Mutex<Scratch>,
    /// The same for fills the card may do ([`HostList::ordered_scratch`]).
    ordered: Mutex<OrderedScratch>,
    /// Host texture states the list assumes, by host copy: at its start and
    /// at its end. Lists are recorded on many threads and run in submission
    /// order, so the transitions from a texture's real state are made at
    /// submission, in `prelude`. Holding the copies keeps every texture the
    /// list names alive until it is reset, even if the title releases the
    /// resource first.
    states: Mutex<States>,
    /// The first sample of the target selected by `VICTORY_PROBE_LIST_TARGET`.
    #[cfg(feature = "diagnostics")]
    pub(crate) draw_probe: Mutex<Option<crate::draw_probe::ListPending>>,
    /// What the list does with depth textures that have a colour twin, by
    /// twin ([`TwinUse`]).
    twins: Mutex<std::collections::HashMap<usize, TwinUse>>,
    /// Twins (keys of `twins`) whose depth plane a use since the last draw
    /// or dispatch read before the pass that gives it the twin's contents
    /// ([`HostList::planes_now`], `VICTORY_PLANE_NOW`).
    plane_late: Mutex<Vec<usize>>,
    /// The list that runs those transitions just before this one, made
    /// when the list first has such transitions ([`lazy_prelude`]).
    prelude: OnceLock<Option<Prelude>>,
    /// `VICTORY_UPLOADS_AHEAD`: the list that runs a submission's prelude
    /// uploads ahead of its first list, when this list is that first list
    /// (`Host::uploads_ahead`); made the first time, reused as the prelude
    /// is.
    uploads_ahead: OnceLock<Option<Prelude>>,
    /// The pipelines the list binds, for reports of slow submissions.
    pipelines: Mutex<std::collections::BTreeSet<String>>,
    /// The first of them since its reset, for the card stamps' listing of
    /// a send by list (`VICTORY_CARD_STAMPS=parts`, `crate::card_stamp`).
    #[cfg(feature = "diagnostics")]
    first_pipeline: Mutex<Option<std::sync::Arc<str>>>,
    /// The work its indirect executions may still do (`indirect`): a
    /// shader-writable word, zeroed when the list is submitted, and after
    /// it what the clamp notes (`CLAMP_WORDS`) and tallies
    /// (`CLAMP_ALL_WORDS`). In memory the CPU maps.
    budget: OnceLock<Option<(ID3D12Resource, usize)>>,
    /// The same words in the card's own memory ([`card_budget`]), which the
    /// clamp uses instead when there is one: zeroed in the list before its
    /// first clamp, copied to `budget` when the list closes.
    card_budget: OnceLock<Option<ID3D12Resource>>,
    /// Device-local scratch buffer for clamped indirect arguments (`indirect`),
    /// grown to the largest indirect execution recorded on the list.
    indirect_args: Mutex<IndirectArgs>,
    /// The buffers of slots the list's prelude clamps records into
    /// (`crate::indirect::clamp_ahead`), kept from reset to reset.
    ahead_slots: Mutex<Vec<ID3D12Resource>>,
    /// The table the list's prelude reads the records it clamps from when
    /// they are folded (`crate::indirect::clamp_fold`): a mapped upload
    /// buffer, its mapping and its bytes, grown when a prelude needs more,
    /// kept from reset to reset.
    ahead_table: Mutex<Option<(ID3D12Resource, usize, u64)>>,
    /// Counts the list in [`ALIVE`] while it lives.
    _alive: Counted,
    /// The texts of the markers `note_op` set, in order (for device-removed
    /// data without marker texts), with the host GPU range a copy reads.
    #[cfg(feature = "diagnostics")]
    notes: Mutex<Vec<Note>>,
    /// Its last launches since its reset, for the line that says the host
    /// device went ([`crate::launches`]).
    #[cfg(feature = "diagnostics")]
    launches: crate::launches::Shared,
    /// With `VICTORY_GPU_TIMING`: a GPU timestamp before each noted command
    /// and at the end, and where they are read back.
    #[cfg(feature = "diagnostics")]
    stamps: OnceLock<Option<(ID3D12QueryHeap, ID3D12Resource)>>,
}

/// A list's prelude: an allocator and a closed list.
type Prelude = (ID3D12CommandAllocator, ID3D12GraphicsCommandList);

/// Whether a host list's prelude is made when the list first needs one. A
/// prelude runs the texture transitions and twin copies a list needs before
/// it; lists that name no texture never have one, and every host list was
/// made with one all the same: twice the host objects per list, for the
/// title's 630 lists and for every list made anew.
/// `VICTORY_LAZY_PRELUDE=0`: made with the list, as before.
fn lazy_prelude() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_LAZY_PRELUDE").is_none_or(|v| v != "0"))
}

/// `VICTORY_PLANE_NOW=1` (off by default): a depth plane whose twin the
/// list wrote, used by a draw or dispatch before the list closes, is given
/// the twin's contents just before that draw or dispatch
/// ([`HostList::planes_now`]) instead of when the list closes. The title's
/// tiled lighting writes a material class per pixel into such a plane and
/// then draws each class with the depth test "equal": before, those draws
/// tested against the class map the plane held from before (about 0.8 such
/// uses a frame on the Series S cell). After Op-lite/victory-scarlett
/// 50bd954e (GPL-3.0), re-typed.
pub(crate) fn plane_now() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_PLANE_NOW").is_some_and(|v| v == "1"))
}

/// Timestamps per list (diagnostics); commands past them are not timed.
#[cfg(feature = "diagnostics")]
const STAMPS: u32 = 4096;

/// A marker's text and the host range its command reads (diagnostics).
#[cfg(feature = "diagnostics")]
type Note = (String, Option<(u64, u64)>);

type States = std::collections::HashMap<
    usize,
    (u32, u32, std::sync::Arc<crate::resource::HostTexture>),
>;

/// What a list does with a depth texture that has a colour twin
/// ([`crate::resource::Twin`]). Lists are recorded on many threads and run
/// in submission order, so a list cannot know which side an earlier list
/// leaves behind: it notes which sides it uses as it finds them, and its
/// prelude copies one side into the other at submission if that side is
/// behind then. From its first use of a side on, the list knows.
struct TwinUse {
    /// The depth texture (the title resource's host copy) and its twin.
    depth: std::sync::Arc<crate::resource::HostTexture>,
    twin: std::sync::Arc<crate::resource::Twin>,
    /// The sides (depth texture, twin) the list uses as it finds them.
    needs: [bool; 2],
    /// Whether each side lacks what the other was written last, where the
    /// list is now; `None`: as the list found it.
    behind: [Option<bool>; 2],
    /// The draw or dispatch being prepared writes the twin.
    writing: bool,
    /// The depth plane's twin holds what the plane lacks although the list
    /// copied the twins since: the plane's pass waits for the list's close.
    late: bool,
}

/// The pass that draws the twin of a depth plane into the plane: one
/// triangle over each mip of each slice, its pixel shader writing the
/// twin's texel as the depth, with the depth test "always" and no stencil
/// (the stencil plane is copied through a buffer and not touched here).
///
/// A 16-bit twin holds whole steps of 1/65535, and the depth written is
/// the step times the float nearest 1/65535 (0x37800080). That is how
/// The title's tiled lighting computes the depth of the
/// rectangles it then draws with the test "equal", one class of materials
/// a draw (all six of its vertex shaders multiply the class number by that
/// constant), so the pass and the draw give the host the same float, and
/// the host turns the same float into the same 24 bits. The step divided
/// by 65535 is another float for 512 of the 65,536 steps (none under 257),
/// and lands in another 24-bit step for 127 of them (none under 385).
///
/// On Linux, with no HLSL compiler, the three shaders are emitted as DXIL
/// (`victory_shader::emit::ours`, the same code): the pixel shader reads
/// the twin's view from the pass's heap at the slot a root constant names
/// ([`plane_root`]), where this HLSL has a descriptor table.
#[cfg(windows)]
const PLANE_CORNERS: &str = r#"
float4 corner(uint i : SV_VertexID) : SV_Position {
    return float4(float(i & 1) * 4.0 - 1.0, float(i >> 1) * 4.0 - 1.0, 0.0, 1.0);
}
"#;
#[cfg(windows)]
const PLANE_STEPS: &str = r#"
#define RS "DescriptorTable(SRV(t0), visibility = SHADER_VISIBILITY_PIXEL)"
Texture2DArray<uint> twin : register(t0);
[RootSignature(RS)]
float plane(float4 p : SV_Position) : SV_Depth {
    return float(twin.Load(int4(int2(p.xy), 0, 0))) * asfloat(0x37800080);
}
"#;
#[cfg(windows)]
const PLANE_FLOATS: &str = r#"
#define RS "DescriptorTable(SRV(t0), visibility = SHADER_VISIBILITY_PIXEL)"
Texture2DArray<float> twin : register(t0);
[RootSignature(RS)]
float plane(float4 p : SV_Position) : SV_Depth {
    return twin.Load(int4(int2(p.xy), 0, 0));
}
"#;

/// Views of twins the pass reads, in a heap of ours used as a ring.
/// shortcut: a view must last until its list has run; with one or two
/// passes a frame the ring is far from coming round.
const PLANE_VIEWS: u32 = 256;

/// What the pass draws with: the heap of its views of twins, and per kind
/// of twin (16-bit steps or floats) and depth format the root signature
/// and pipeline, made when first needed (`None`: the host refused).
struct PlanePass {
    views: ID3D12DescriptorHeap,
    cpu: usize,
    /// The heap's start for tables (Windows; on Linux the shader takes the
    /// slot).
    #[cfg(windows)]
    gpu: u64,
    step: u32,
    next: AtomicU32,
    made: Mutex<Vec<(bool, i32, Option<PlanePipeline>)>>,
}

/// The pass's root signature and pipeline for one kind of twin and one
/// depth format.
type PlanePipeline = (ID3D12RootSignature, ID3D12PipelineState);

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for PlanePass {}
// SAFETY: as above.
unsafe impl Sync for PlanePass {}

fn plane_pass() -> Option<&'static PlanePass> {
    static PASS: OnceLock<Option<PlanePass>> = OnceLock::new();
    PASS.get_or_init(|| {
        let host = host()?;
        let kind = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
        // SAFETY: plain heap creation and queries.
        unsafe {
            let views: ID3D12DescriptorHeap = host
                .device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: kind,
                    NumDescriptors: PLANE_VIEWS,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    NodeMask: 0,
                })
                .ok()?;
            va_note(
                views.GetGPUDescriptorHandleForHeapStart().ptr,
                u64::from(PLANE_VIEWS) * u64::from(host.device.GetDescriptorHandleIncrementSize(kind)),
                || "plane pass view heap".into(),
            );
            Some(PlanePass {
                cpu: views.GetCPUDescriptorHandleForHeapStart().ptr,
                #[cfg(windows)]
                gpu: views.GetGPUDescriptorHandleForHeapStart().ptr,
                step: host.device.GetDescriptorHandleIncrementSize(kind),
                views,
                next: AtomicU32::new(0),
                made: Mutex::default(),
            })
        }
    })
    .as_ref()
}

/// Compiles function `entry` of `source` for `target` (a 5.1 profile) with
/// the system's compiler, as the indirect-argument clamp is
/// (`crate::indirect`). Linux has none: DXC, if `VICTORY_DXCOMPILER` names
/// one, compiles it for the same stage in 6.0 (a `RootSignature` attribute
/// goes into the container as with the system's compiler); else the
/// shader is not there (logged once). Only tests compile HLSL on Linux:
/// the host's own shaders are emitted as DXIL there
/// (`victory_shader::emit::ours`).
#[cfg(all(not(windows), test))]
pub(crate) fn compile(
    source: &str,
    entry: windows::core::PCSTR,
    target: windows::core::PCSTR,
) -> windows::core::Result<Vec<u8>> {
    let fail = |why: String| {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::warn!("a shader of ours (Linux): {why}"));
        windows::core::Error::from_hresult(windows::Win32::Foundation::E_FAIL)
    };
    if std::env::var_os("VICTORY_DXCOMPILER").is_none() {
        return Err(fail("no HLSL compiler (VICTORY_DXCOMPILER names none)".into()));
    }
    // SAFETY: both are the `s!` literals of our callers, ending in a zero.
    let text = |s: windows::core::PCSTR| unsafe { std::ffi::CStr::from_ptr(s.0.cast()) }.to_string_lossy().into_owned();
    let (entry, target) = (text(entry), text(target));
    let target = target.replace("_5_1", "_6_0").replace("_5_0", "_6_0");
    let code = victory_shader::hostlib::compile_hlsl(source, &entry, &target);
    victory_loader::linux::signals::reclaim();
    code.map_err(fail)
}

/// Compiles function `entry` of `source` for `target` with the system's
/// compiler, as the indirect-argument clamp is (`crate::indirect`).
#[cfg(windows)]
pub(crate) fn compile(
    source: &str,
    entry: windows::core::PCSTR,
    target: windows::core::PCSTR,
) -> windows::core::Result<Vec<u8>> {
    use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
    use windows::Win32::Graphics::Direct3D::ID3DBlob;
    let mut code: Option<ID3DBlob> = None;
    let mut errors: Option<ID3DBlob> = None;
    // SAFETY: the source and names live through the call; out pointers ours.
    let compiled = unsafe {
        D3DCompile(
            source.as_ptr().cast(),
            source.len(),
            windows::core::s!("victory"),
            None,
            None,
            entry,
            target,
            0,
            0,
            &mut code,
            Some(&mut errors),
        )
    };
    if let Err(e) = compiled {
        if let Some(errors) = errors {
            // SAFETY: the blob's own bytes.
            let text = unsafe {
                std::slice::from_raw_parts(
                    errors.GetBufferPointer().cast::<u8>(),
                    errors.GetBufferSize(),
                )
            };
            tracing::warn!("a shader of ours: {}", String::from_utf8_lossy(text));
        }
        return Err(e);
    }
    let code = code.ok_or_else(windows::core::Error::empty)?;
    // SAFETY: the blob's own bytes.
    let bytes = unsafe {
        std::slice::from_raw_parts(code.GetBufferPointer().cast::<u8>(), code.GetBufferSize())
    };
    Ok(bytes.to_vec())
}

impl PlanePass {
    /// The root signature and pipeline for a twin of 16-bit steps (`steps`)
    /// or of floats and the depth format `format`.
    fn pipeline(&self, steps: bool, format: DXGI_FORMAT) -> Option<PlanePipeline> {
        let mut made = self.made.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((_, _, pipeline)) = made.iter().find(|m| (m.0, m.1) == (steps, format.0)) {
            return pipeline.clone();
        }
        let pipeline = match Self::make(steps, format) {
            Ok(pipeline) => Some(pipeline),
            Err(e) => {
                tracing::warn!(
                    error = %e,
                    steps,
                    format = format.0,
                    "no pipeline to draw a depth plane from its twin: such planes stay as they are"
                );
                None
            }
        };
        made.push((steps, format.0, pipeline.clone()));
        pipeline
    }

    fn make(steps: bool, format: DXGI_FORMAT) -> windows::core::Result<PlanePipeline> {
        let device = &host().ok_or_else(windows::core::Error::empty)?.device;
        // Windows: compiled HLSL, the root signature inside the pixel
        // shader. Linux: emitted DXIL and a root signature of ours.
        #[cfg(windows)]
        let (vs, ps, root) = {
            use windows::core::s;
            let vs = compile(PLANE_CORNERS, s!("corner"), s!("vs_5_1"))?;
            let source = if steps { PLANE_STEPS } else { PLANE_FLOATS };
            let ps = compile(source, s!("plane"), s!("ps_5_1"))?;
            // SAFETY: a root signature the compiler serialized.
            let root: ID3D12RootSignature = unsafe { device.CreateRootSignature(0, &ps[..])? };
            (vs, ps, root)
        };
        #[cfg(not(windows))]
        let (vs, ps, root) = {
            use victory_shader::emit::ours;
            (ours::plane_corners_vs(), ours::plane_ps(steps), plane_root(device)?)
        };
        let code = |bytes: &[u8]| D3D12_SHADER_BYTECODE {
            pShaderBytecode: bytes.as_ptr().cast(),
            BytecodeLength: bytes.len(),
        };
        // SAFETY: the description points at live data and never releases
        // its pointer.
        unsafe {
            let desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                VS: code(&vs[..]),
                PS: code(&ps[..]),
                SampleMask: u32::MAX,
                RasterizerState: D3D12_RASTERIZER_DESC {
                    FillMode: D3D12_FILL_MODE_SOLID,
                    CullMode: D3D12_CULL_MODE_NONE,
                    DepthClipEnable: true.into(),
                    ..Default::default()
                },
                // Every texel is written; stencil stays off.
                DepthStencilState: D3D12_DEPTH_STENCIL_DESC {
                    DepthEnable: true.into(),
                    DepthWriteMask: D3D12_DEPTH_WRITE_MASK_ALL,
                    DepthFunc: D3D12_COMPARISON_FUNC_ALWAYS,
                    ..Default::default()
                },
                PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
                DSVFormat: format,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                ..Default::default()
            };
            let pipeline: ID3D12PipelineState = device.CreateGraphicsPipelineState(&desc)?;
            Ok((root, pipeline))
        }
    }
}

/// The root signature of the pass's emitted shaders (Linux): the slot of
/// the twin's view in the pass's heap, one root constant at `b0` of the
/// pixel shader, which takes the view from the heap by that slot.
#[cfg(not(windows))]
fn plane_root(device: &ID3D12Device) -> windows::core::Result<ID3D12RootSignature> {
    let params = [D3D12_ROOT_PARAMETER1 {
        ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
        Anonymous: D3D12_ROOT_PARAMETER1_0 {
            Constants: D3D12_ROOT_CONSTANTS {
                ShaderRegister: 0,
                RegisterSpace: victory_shader::emit::USER_DATA_SPACE,
                Num32BitValues: 1,
            },
        },
        ShaderVisibility: D3D12_SHADER_VISIBILITY_PIXEL,
    }];
    own_root(device, &params, D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED, "depth plane pass")
}

/// A root signature of ours (version 1.1) for shaders that carry none (the
/// DXIL `victory_shader::emit::ours` emits), serialized by the host's
/// export as the translation's are.
#[cfg(not(windows))]
pub(crate) fn own_root(
    device: &ID3D12Device,
    params: &[D3D12_ROOT_PARAMETER1],
    flags: D3D12_ROOT_SIGNATURE_FLAGS,
    what: &str,
) -> windows::core::Result<ID3D12RootSignature> {
    use windows::Win32::Graphics::Direct3D::ID3DBlob;
    let desc = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
        Version: D3D_ROOT_SIGNATURE_VERSION_1_1,
        Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 {
            Desc_1_1: D3D12_ROOT_SIGNATURE_DESC1 {
                NumParameters: params.len() as u32,
                pParameters: params.as_ptr(),
                NumStaticSamplers: 0,
                pStaticSamplers: std::ptr::null(),
                Flags: flags,
            },
        },
    };
    let mut blob: Option<ID3DBlob> = None;
    let mut error: Option<ID3DBlob> = None;
    // SAFETY: the description points at a live array; vkd3d-proton's
    // export (`Option<ID3DBlob>` is a nullable pointer); the blobs' own
    // bytes, read before they are released.
    unsafe {
        let serialized = victory_shader::hostlib::serialize_versioned_root_signature(
            (&raw const desc).cast(),
            (&raw mut blob).cast(),
            (&raw mut error).cast(),
        )
        .map_err(|e| {
            tracing::warn!("{what}: {e}");
            windows::core::Error::from_hresult(windows::Win32::Foundation::E_FAIL)
        })?;
        if let Err(e) = windows::core::HRESULT(serialized).ok() {
            if let Some(error) = error {
                let text = std::slice::from_raw_parts(error.GetBufferPointer().cast::<u8>(), error.GetBufferSize());
                tracing::warn!("{what} root signature: {}", String::from_utf8_lossy(text));
            }
            return Err(e);
        }
        let blob = blob.ok_or_else(windows::core::Error::empty)?;
        let bytes = std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize());
        device.CreateRootSignature(0, bytes)
    }
}

/// Records into `list` the pass that draws `plane`, the twin of the depth
/// plane of `depth`, into that plane: `depth` in the depth-write state,
/// `plane` readable by pixel shaders. The pass sets the list's descriptor
/// heap, graphics root signature, pipeline, depth target, viewport,
/// scissor and topology and puts none of them back: it is for a list that
/// records nothing of the title's after it.
fn record_plane_pass(
    list: &ID3D12GraphicsCommandList,
    depth: &ID3D12Resource,
    plane: &ID3D12Resource,
) {
    let (Some(host), Some(pass)) = (host(), plane_pass()) else {
        return;
    };
    // SAFETY: live resources.
    let (of, twin) = unsafe { (depth.GetDesc(), plane.GetDesc()) };
    // An R16 typeless twin (53) holds steps, read as R16_UINT (57); an R32
    // typeless one floats, read as R32_FLOAT (41). The depth view names
    // the depth-stencil format of the texture's family (44: 45, 19: 20).
    let steps = twin.Format.0 == 53;
    let format = DXGI_FORMAT(match of.Format.0 {
        44 => 45,
        19 => 20,
        typed => typed,
    });
    let Some((root, pipeline)) = pass.pipeline(steps, format) else {
        return;
    };
    for slice in 0..u32::from(of.DepthOrArraySize) {
        for mip in 0..u32::from(of.MipLevels) {
            let slot = pass.next.fetch_add(1, Ordering::Relaxed) % PLANE_VIEWS;
            let view = D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: DXGI_FORMAT(if steps { 57 } else { 41 }),
                ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2DARRAY,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Texture2DArray: D3D12_TEX2D_ARRAY_SRV {
                        MostDetailedMip: mip,
                        MipLevels: 1,
                        FirstArraySlice: slice,
                        ArraySize: 1,
                        ..Default::default()
                    },
                },
            };
            let target = D3D12_DEPTH_STENCIL_VIEW_DESC {
                Format: format,
                ViewDimension: D3D12_DSV_DIMENSION_TEXTURE2DARRAY,
                Anonymous: D3D12_DEPTH_STENCIL_VIEW_DESC_0 {
                    Texture2DArray: D3D12_TEX2D_ARRAY_DSV {
                        MipSlice: mip,
                        FirstArraySlice: slice,
                        ArraySize: 1,
                    },
                },
                ..Default::default()
            };
            let target = host.dsv(depth, Some(&target));
            let (width, height) = ((of.Width >> mip).max(1) as u32, (of.Height >> mip).max(1));
            let cpu = D3D12_CPU_DESCRIPTOR_HANDLE {
                ptr: pass.cpu + (slot * pass.step) as usize,
            };
            #[cfg(windows)]
            let gpu = D3D12_GPU_DESCRIPTOR_HANDLE {
                ptr: pass.gpu + u64::from(slot * pass.step),
            };
            // SAFETY: an open list; a slot of our heap; live resources and
            // objects (the pass's own live as long as the process).
            unsafe {
                host.device
                    .CreateShaderResourceView(plane, Some(&view), cpu);
                list.SetDescriptorHeaps(&[Some(pass.views.clone())]);
                list.SetGraphicsRootSignature(&root);
                list.SetPipelineState(&pipeline);
                // The HLSL's descriptor table; the emitted shader's slot.
                #[cfg(windows)]
                list.SetGraphicsRootDescriptorTable(0, gpu);
                #[cfg(not(windows))]
                list.SetGraphicsRoot32BitConstant(0, slot, 0);
                list.OMSetRenderTargets(0, None, false, Some(&target));
                list.RSSetViewports(&[D3D12_VIEWPORT {
                    TopLeftX: 0.0,
                    TopLeftY: 0.0,
                    Width: width as f32,
                    Height: height as f32,
                    MinDepth: 0.0,
                    MaxDepth: 1.0,
                }]);
                list.RSSetScissorRects(&[RECT {
                    left: 0,
                    top: 0,
                    right: width as i32,
                    bottom: height as i32,
                }]);
                list.IASetPrimitiveTopology(
                    windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY(4),
                );
                list.DrawInstanced(3, 1, 0, 0);
            }
            crate::resource::PLANES[0].fetch_add(1, Ordering::Relaxed);
        }
    }
}

/// Records into `list` the copy of a depth texture into its colour twin
/// (`colour`) or of the twin into the depth texture, both already in their
/// copy states: whole textures of one size in one format family, which the
/// host copies as they are; or, for the twin of a stencil plane, that plane
/// alone, through the twin's buffer.
fn record_twin_copy(
    list: &ID3D12GraphicsCommandList,
    depth: &ID3D12Resource,
    twin: &crate::resource::Twin,
    colour: bool,
) {
    let (from, to) = if colour {
        (depth, &twin.colour.texture)
    } else {
        (&twin.colour.texture, depth)
    };
    crate::resource::TWINS[2 + usize::from(colour)].fetch_add(1, Ordering::Relaxed);
    // shortcut: the depth plane's twin is not given the plane (that is a
    // pass the other way: the plane read by a shader, the twin as its
    // target). The twin then lacks what draws and clears wrote to the
    // plane since shaders last wrote the twin. In the title
    // nothing writes that plane but the twin's pass (its 192 draws against
    // it only test, run 29), so the twin lacks nothing. Counted.
    if colour && twin.plane.is_some() {
        crate::resource::PLANES[1].fetch_add(1, Ordering::Relaxed);
    }
    let Some(through) = &twin.through else {
        // SAFETY: an open list and two live textures.
        unsafe { list.CopyResource(to, from) };
        return;
    };
    // A stencil plane and its twin: each mip and slice of the plane goes
    // into the buffer, laid out as the host lays the plane out for copies,
    // and from the buffer into the other texture, whole subresources both
    // times. In the depth texture the stencil plane's subresources follow
    // the depth plane's; the twin has the one plane.
    let Some(host) = host() else { return };
    // SAFETY: a live texture.
    let of = unsafe { depth.GetDesc() };
    let planes = u32::from(of.MipLevels) * u32::from(of.DepthOrArraySize);
    let mut rows = vec![D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); planes as usize];
    // SAFETY: a plain query writing `planes` footprints.
    unsafe {
        host.device.GetCopyableFootprints(
            &of,
            planes,
            planes,
            0,
            Some(rows.as_mut_ptr()),
            None,
            None,
            None,
        );
    }
    let (first_from, first_to) = if colour { (planes, 0) } else { (0, planes) };
    let subresource = |texture: &ID3D12Resource, index: u32| D3D12_TEXTURE_COPY_LOCATION {
        // SAFETY: a borrowed pointer the location never releases.
        pResource: unsafe { std::mem::transmute_copy(texture) },
        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            SubresourceIndex: index,
        },
    };
    let placed = |row: &D3D12_PLACED_SUBRESOURCE_FOOTPRINT| D3D12_TEXTURE_COPY_LOCATION {
        // SAFETY: as above.
        pResource: unsafe { std::mem::transmute_copy(through) },
        Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            PlacedFootprint: *row,
        },
    };
    let (common, source, dest) = (
        D3D12_RESOURCE_STATE_COMMON,
        D3D12_RESOURCE_STATE_COPY_SOURCE,
        D3D12_RESOURCE_STATE_COPY_DEST,
    );
    // SAFETY: an open list and live resources; the buffer was made as big
    // as these footprints, and rests in the common state between copies.
    unsafe {
        list.ResourceBarrier(&[transition(through, common, dest)]);
        for (i, row) in rows.iter().enumerate() {
            let index = first_from + i as u32;
            list.CopyTextureRegion(&placed(row), 0, 0, 0, &subresource(from, index), None);
        }
        list.ResourceBarrier(&[transition(through, dest, source)]);
        for (i, row) in rows.iter().enumerate() {
            let index = first_to + i as u32;
            list.CopyTextureRegion(&subresource(to, index), 0, 0, 0, &placed(row), None);
        }
        list.ResourceBarrier(&[transition(through, source, common)]);
    }
}

/// Whether device-removed data is on (`VICTORY_D3D12_DRED`, diagnostics
/// builds).
pub(crate) fn dred_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        cfg!(feature = "diagnostics") && std::env::var_os("VICTORY_D3D12_DRED").is_some()
    })
}

/// Indirect mesh dispatches since the last frame line: the largest group
/// count a record asked for, and the groups asked in all (from the lists'
/// budget buffers, a run late).
static MESH_GROUPS: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Indirect records the clamp cut or left empty since the last frame line,
/// by why (`victory_shader::emit::ours::CLAMP_NOTES`), then the most one
/// list charged of its budget (from the lists' budget buffers, a run late).
static CLAMP_NOTED: [std::sync::atomic::AtomicU64; CLAMP_NOTES.len() + 1] =
    [const { std::sync::atomic::AtomicU64::new(0) }; CLAMP_NOTES.len() + 1];

/// Indirect dispatch and mesh dispatch records with a zero group count
/// beside one that is not, since the last frame line, by
/// `victory_shader::emit::ours::CLAMP_ZERO_NOTES` (from the lists' budget
/// buffers, a run late); with `crate::indirect::launch_guard` each was
/// written wholly empty.
static CLAMP_ZEROS: [std::sync::atomic::AtomicU64; CLAMP_ZERO_NOTES.len()] =
    [const { std::sync::atomic::AtomicU64::new(0) }; CLAMP_ZERO_NOTES.len()];

/// Indirect mesh dispatch records the clamp ran by their first count
/// alone since the last frame line (`crate::indirect::mesh_x`,
/// `VICTORY_MESH_X=1`; from the lists' budget buffers, a run late): the
/// records the rule changed, each of x groups with a 0 in y or z.
static CLAMP_MESH_X: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Indirect dispatch records of one row past 65,535 groups the clamp ran
/// whole since the last frame line (`crate::indirect::dispatch_whole`,
/// `VICTORY_DISPATCH_SPLIT=1`; from the lists' budget buffers, a run
/// late): the records the rule changed, each cut to 65,535 groups
/// without it. One a spent budget then left empty is counted here and
/// there.
static CLAMP_WIDE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The tally of the list that charged the most since the last frame line
/// (`crate::indirect::clamp_tally`): what it charged, then its tally words
/// (`victory_shader::emit::ours::CLAMP_TALLY`); and the lists that spent
/// their whole budget.
static CLAMP_FULLEST: Mutex<(u64, [u32; CLAMP_TALLY_WORDS])> = Mutex::new((0, [0; CLAMP_TALLY_WORDS]));
static CLAMP_SPENT_LISTS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Keeps the tally of a list that charged `charged`, if it charged the
/// most since the last frame line.
fn clamp_fullest_note(charged: u64, tally: [u32; CLAMP_TALLY_WORDS]) {
    if charged >= 1 << crate::indirect::budget_power() {
        CLAMP_SPENT_LISTS.fetch_add(1, Ordering::Relaxed);
    }
    let mut fullest = CLAMP_FULLEST.lock().unwrap_or_else(|e| e.into_inner());
    if charged > fullest.0 {
        *fullest = (charged, tally);
    }
}

/// The frame line of [`CLAMP_FULLEST`]; taken.
fn clamp_fullest_line() {
    if !crate::indirect::clamp_tally() {
        return;
    }
    let (charged, t) = std::mem::take(&mut *CLAMP_FULLEST.lock().unwrap_or_else(|e| e.into_inner()));
    let spent = CLAMP_SPENT_LISTS.swap(0, Ordering::Relaxed);
    let kind = |n: usize, name: &str| format!("{name} {} records, {} work, largest {}", t[n], t[n + 6], t[n + 3]);
    tracing::info!(
        "indirect budget: the fullest list charged {charged}: {}; {}; {}; its largest draw ran {} vertices, {} \
         instances (not one draw's: each the largest); lists that spent the whole budget since the last line {spent}",
        kind(0, "draws"),
        kind(1, "dispatches"),
        kind(2, "mesh dispatches"),
        t[9],
        t[10],
    );
}

/// The frame line of launches with a zero or out-of-range group count, a
/// frame: the title's direct dispatches and mesh dispatches
/// (`crate::draw::take_unfit`) and the indirect records the clamp found
/// with a zero count beside one that is not ([`CLAMP_ZEROS`]); with
/// `VICTORY_LAUNCH_GUARD` on (the default) none of them reached the driver
/// as asked: the direct ones were not sent, the records were written
/// (0, 0, 0). Taken.
fn launch_guard_line(frames: f64) {
    use std::fmt::Write;
    let unfit = crate::draw::take_unfit();
    let mut line = String::new();
    for (why, n) in crate::draw::UNFIT_NOTES.iter().zip(unfit) {
        let _ = write!(line, "{why} {:.1}; ", n as f64 / frames);
    }
    for (why, zeros) in CLAMP_ZERO_NOTES.iter().zip(&CLAMP_ZEROS) {
        let _ = write!(line, "indirect {why} {:.1}; ", zeros.swap(0, Ordering::Relaxed) as f64 / frames);
    }
    let _ = write!(
        line,
        "dispatches of ours with a zero group count {:.1}; pipelines refused for a thread group the API does not allow \
         (in all) {}; compute and mesh pipelines made with a thread group not read (in all, must be 0) {}; ",
        crate::launches::take_ours_zero() as f64 / frames,
        crate::pipeline::host::shapes_refused(),
        crate::pipeline::host::shapes_unread()
    );
    let guard = if crate::indirect::launch_guard() {
        "with a zero count none sent: direct ones and ours skipped, records written 0x0x0; out of range sent as before; \
         the refused pipelines' launches dropped (VICTORY_LAUNCH_GUARD=1, the default)"
    } else {
        "all sent as asked, the pipelines made (VICTORY_LAUNCH_GUARD=0)"
    };
    tracing::info!("launches with a zero or out-of-range group count per frame: {line}{guard}");
}

/// The frame line's [`CLAMP_NOTED`]: records a frame by why, and the most
/// one list charged; taken.
fn clamp_noted_line(frames: f64) {
    use std::fmt::Write;
    let mut line = String::new();
    for (why, noted) in CLAMP_NOTES.iter().zip(&CLAMP_NOTED) {
        let _ = write!(line, "{why} {:.1}; ", noted.swap(0, Ordering::Relaxed) as f64 / frames);
    }
    let most = CLAMP_NOTED[CLAMP_NOTES.len()].swap(0, Ordering::Relaxed);
    tracing::info!(
        "indirect records cut or left empty per frame: {line}the most one list charged {most} (budget {})",
        1u64 << crate::indirect::budget_power()
    );
    launch_guard_line(frames);
    if crate::indirect::mesh_x() {
        tracing::info!(
            "indirect mesh records run by x alone per frame: {:.1} {CLAMP_MESH_X_NOTE} (VICTORY_MESH_X=1; without it \
             each is counted above as of 0 groups in y or z and, with the launch guard, written 0x0x0)",
            CLAMP_MESH_X.swap(0, Ordering::Relaxed) as f64 / frames
        );
    }
    if crate::indirect::dispatch_whole() {
        tracing::info!(
            "indirect dispatches run whole per frame: {:.1} {CLAMP_WIDE_NOTE} (VICTORY_DISPATCH_SPLIT=1; without it each is \
             cut to 65535 groups and counted above as past 65535 a dimension)",
            CLAMP_WIDE.swap(0, Ordering::Relaxed) as f64 / frames
        );
    }
    let r = crate::indirect::READS.each_ref().map(|n| n.swap(0, Ordering::Relaxed) as f64 / frames);
    tracing::info!(
        "indirect executions per frame by where their records were clamped: {:.0} ahead in their \
         lists' preludes (VICTORY_CLAMP_AHEAD=1), {:.0} in a window clamped before; in the list \
         {:.0} after a command of it that may write buffers, {:.0} for their shape (a count, \
         several records, a stride over 64 bytes), {:.0} else (ahead off, no slot)",
        r[0], r[1], r[2], r[3], r[4]
    );
    let g = crate::indirect::SEGMENTS.each_ref().map(|n| n.swap(0, Ordering::Relaxed) as f64 / frames);
    if crate::indirect::clamp_fold() {
        tracing::info!(
            "indirect records ahead per frame: {:.0} prelude dispatches ({:.0} runs of records folded, \
             VICTORY_CLAMP_FOLD=1); {:.0} title lists cut at a segment's first record after a writer \
             (VICTORY_CLAMP_SEGMENT=1)",
            g[1], g[2], g[0]
        );
    } else {
        tracing::info!(
            "indirect records ahead per frame: {:.0} prelude dispatches (runs of records); {:.0} title lists \
             cut at a segment's first record after a writer (VICTORY_CLAMP_SEGMENT=1)",
            g[1], g[0]
        );
    }
    clamp_fold_line(frames);
}

/// The frame lines of the folded clamp's dispatches: by the records each
/// clamped (diagnostics builds), and what the clamp that charges once a
/// wave counted (`VICTORY_CLAMP_WAVE=1`); taken. The records and waves
/// are counted when preludes are recorded, the card's counts when their
/// lists are next submitted: per frame, the two agree only on average.
fn clamp_fold_line(frames: f64) {
    use crate::indirect::{FOLD_SIZES, FOLDED, WAVE_COUNTS};
    use std::fmt::Write;
    if !crate::indirect::clamp_fold() {
        return;
    }
    let f = FOLDED.each_ref().map(|n| n.swap(0, Ordering::Relaxed) as f64 / frames);
    let [records, waves] = [f[FOLD_SIZES.len() + 1], f[FOLD_SIZES.len() + 2]];
    let w = WAVE_COUNTS.each_ref().map(|n| n.swap(0, Ordering::Relaxed) as f64 / frames);
    if cfg!(feature = "diagnostics") {
        let mut sizes = String::new();
        let mut low = 1;
        for (n, &most) in FOLD_SIZES.iter().enumerate() {
            let range = if low == most { format!("{most}") } else { format!("{low}-{most}") };
            let _ = write!(sizes, "{range} {:.1}, ", f[n]);
            low = most + 1;
        }
        let _ = write!(sizes, "over {} {:.1}", FOLD_SIZES[FOLD_SIZES.len() - 1], f[FOLD_SIZES.len()]);
        let free = if crate::indirect::clamp_wave() {
            format!(
                "; {:.0} of them cost nothing, {:.0} of the waves charged nothing (no budget read)",
                (records - w[1]).max(0.0),
                (waves - w[0]).max(0.0)
            )
        } else {
            String::new()
        };
        tracing::info!(
            "indirect fold dispatches per frame by records clamped: {sizes}; {records:.0} records in {waves:.0} waves of 32{free}"
        );
    }
    if crate::indirect::clamp_wave() {
        tracing::info!(
            "indirect fold charges per frame (VICTORY_CLAMP_WAVE=1): {:.1} wave charges (one budget read and \
             CAS loop each), {:.1} records charged, {:.1} records emptied by a spent budget, {:.1} wave parts \
             whose lanes did not meet again (their records emptied; must be 0)",
            w[0], w[1], w[2], w[3]
        );
    }
}

/// Whether a list's indirect-work budget lives in the card's own memory
/// (`VICTORY_INDIRECT_CARD_BUDGET=1`; off by default: in system memory the
/// CPU maps, as before). The clamp charges it with atomics, an atomic read
/// and at least one compare-and-swap for every clamp and one or two more
/// for each mesh record, and on a card of its own each of them crosses the
/// bus (Venglovsky 573cf4e2). The list zeroes the card's words before its
/// first clamp and copies them to the mapped ones when it closes, where the
/// next submission reads them as before. Off by default: what it saves and
/// that the copies are ordered right on vkd3d-proton needs a run on the
/// card.
fn card_budget() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_INDIRECT_CARD_BUDGET").as_deref() == Ok("1"))
}

/// Whether each list of a submission runs and is timed on its own, slow
/// ones logged with their commands (`VICTORY_GPU_TIMING`, diagnostics
/// builds; the commands are noted with `VICTORY_D3D12_DRED` on).
#[cfg(feature = "diagnostics")]
fn timing() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_GPU_TIMING").is_some())
}

/// With `VICTORY_GPU_TIMING` (diagnostics): a read-back dword each noted
/// command's predecessors set, once they finish, to its index, so a list
/// that never ends names the command it is stuck on. Lists run one at a
/// time with timing on, so one dword serves them all.
#[cfg(feature = "diagnostics")]
fn crumb() -> Option<&'static (ID3D12Resource, usize)> {
    static CRUMB: OnceLock<Option<(ID3D12Resource, usize)>> = OnceLock::new();
    CRUMB
        .get_or_init(|| {
            let device = &host()?.device;
            let mut back: Option<ID3D12Resource> = None;
            let readback = D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_READBACK,
                ..Default::default()
            };
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: 256,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                ..Default::default()
            };
            let mut data = std::ptr::null_mut();
            // SAFETY: plain object creation; a read-back buffer may stay
            // mapped while the GPU writes it.
            unsafe {
                device
                    .CreateCommittedResource(
                        &readback,
                        D3D12_HEAP_FLAG_NONE,
                        &desc,
                        D3D12_RESOURCE_STATE_COPY_DEST,
                        None,
                        &mut back,
                    )
                    .ok()?;
                let back = back?;
                back.Map(0, None, Some(&mut data)).ok()?;
                Some((back, data as usize))
            }
        })
        .as_ref()
}

/// The last index a list's commands wrote to [`crumb`].
#[cfg(feature = "diagnostics")]
fn crumb_value() -> Option<u32> {
    // SAFETY: the mapped dword of `crumb`; the GPU writes it whole.
    crumb().map(|&(_, at)| unsafe { std::ptr::read_volatile(at as *const u32) })
}

/// Names a host object for the device-removed report, which names the
/// allocations a page fault hit (only with device-removed data on).
pub(crate) fn name(object: &impl Interface, text: impl FnOnce() -> String) {
    let mut text = Some(text);
    if va_log() {
        let text = text.take().map(|t| t()).unwrap_or_default();
        if let Some((from, to)) = object.cast::<ID3D12Resource>().ok().and_then(|r| buffer_va(&r)) {
            tracing::info!("va: made {from:#x}..{to:#x} ({} KiB) {text}", (to - from) >> 10);
        }
        if dred_on()
            && let Ok(object) = object.cast::<ID3D12Object>()
        {
            // SAFETY: a plain call on a live object.
            let _ = unsafe { object.SetName(&windows::core::HSTRING::from(text)) };
        }
        return;
    }
    if dred_on()
        && let Ok(object) = object.cast::<ID3D12Object>()
        && let Some(text) = text.take()
    {
        // SAFETY: a plain call on a live object.
        let _ = unsafe { object.SetName(&windows::core::HSTRING::from(text())) };
    }
}

/// Whether the host GPU addresses of the buffers we name, and of title
/// buffers' copies as they go, are logged (`VICTORY_VA_LOG=1`; off by
/// default): to name the allocation a GPU page fault (Xid 31) hit from
/// the address the kernel reports.
pub(crate) fn va_log() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_VA_LOG").is_some_and(|v| v == "1"))
}

/// A buffer's host GPU address range, if it is a buffer of 64 KiB or more.
pub(crate) fn buffer_va(resource: &ID3D12Resource) -> Option<(u64, u64)> {
    // SAFETY: plain queries on a live resource.
    unsafe {
        let desc = resource.GetDesc();
        if desc.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER || desc.Width < 1 << 16 {
            return None;
        }
        let at = resource.GetGPUVirtualAddress();
        Some((at, at + desc.Width))
    }
}

/// For the VA log ([`va_log`]): a range of host GPU addresses made.
pub(crate) fn va_note(at: u64, bytes: u64, what: impl FnOnce() -> String) {
    if va_log() {
        tracing::info!("va: made {at:#x}..{:#x} ({} KiB) {}", at + bytes, bytes >> 10, what());
    }
}

/// For the VA log: the last submission started and the last finished.
pub(crate) fn submission_numbers() -> (u64, u64) {
    (STARTED.load(Ordering::Acquire), FINISHED.load(Ordering::Acquire))
}

/// One in [`ALIVE`]`[0]` while it lives (a host list), and one in
/// [`LISTS`]`[3]` until it is first reset.
struct Counted {
    /// Not reset since it was made.
    fresh: std::sync::atomic::AtomicBool,
}

impl Counted {
    fn new() -> Counted {
        ALIVE[0].fetch_add(1, Ordering::Relaxed);
        LISTS[3].fetch_add(1, Ordering::Relaxed);
        Counted {
            fresh: std::sync::atomic::AtomicBool::new(true),
        }
    }

    /// The list is reset: it is in use.
    fn used(&self) {
        if self.fresh.swap(false, Ordering::Relaxed) {
            LISTS[3].fetch_sub(1, Ordering::Relaxed);
        }
    }
}

impl Drop for Counted {
    fn drop(&mut self) {
        ALIVE[0].fetch_sub(1, Ordering::Relaxed);
        self.used();
    }
}

/// A chunk of upload memory for lists' scratch data: the buffer, its
/// mapping and its host GPU address.
struct Chunk {
    buffer: ID3D12Resource,
    data: usize,
    gpu: u64,
}

// SAFETY: a D3D12 resource (free-threaded) and its persistent mapping,
// written only by the list that holds the chunk.
unsafe impl Send for Chunk {}

/// Upload chunks handed out front to back: the chunks (each with its
/// bytes), the one in use and the bytes used in it.
#[derive(Default)]
struct Scratch {
    chunks: Vec<(Chunk, u64)>,
    current: usize,
    used: u64,
}

// SAFETY: the chunk pointers are persistent mappings of upload buffers.
unsafe impl Send for Scratch {}

impl Drop for Scratch {
    fn drop(&mut self) {
        give_chunks(std::mem::take(&mut self.chunks));
    }
}

const SCRATCH_CHUNK: u64 = 4 << 20;
/// A list's first chunk when the chunks are shared ([`scratch_pool`]): most
/// lists put a few constants or a rectangle's corners there, and every
/// list that did took 4 MiB of the PC's memory for it.
const SCRATCH_FIRST: u64 = 256 << 10;
/// The most bytes of chunks kept while no list holds them.
const SPARE_MOST: u64 = 128 << 20;

/// Whether lists share their scratch chunks: a list takes a chunk when it
/// first needs one, a small one first, and gives all of them back when it
/// is reset or dropped, for the next list. Before, a list kept every chunk
/// it ever took (4 MiB each) for as long as it lived, used or not, and the
/// host lists of held submissions, which live for one submission, each
/// made theirs anew: some 57 upload buffers of 4 MiB made, zeroed and
/// freed per frame of gameplay (run 60).
/// `VICTORY_SCRATCH_POOL=0`: chunks of 4 MiB kept by their list, as before.
fn scratch_pool() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SCRATCH_POOL").is_none_or(|v| v != "0"))
}

/// Things of some sizes that nothing holds now, kept for whoever next asks
/// for one of the same size.
struct Spare<T> {
    kept: Vec<(T, u64)>,
    bytes: u64,
}

impl<T> Spare<T> {
    const fn new() -> Self {
        Spare { kept: Vec::new(), bytes: 0 }
    }

    /// A kept thing of `size` bytes, the one given last.
    fn take(&mut self, size: u64) -> Option<T> {
        let at = self.kept.iter().rposition(|(_, s)| *s == size)?;
        self.bytes -= size;
        Some(self.kept.remove(at).0)
    }

    /// The smallest kept thing of `size` bytes or more (of those, the one
    /// given last).
    fn take_at_least(&mut self, size: u64) -> Option<T> {
        let (at, _) = self
            .kept
            .iter()
            .enumerate()
            .rev()
            .filter(|(_, (_, s))| *s >= size)
            .min_by_key(|(_, (_, s))| *s)?;
        self.bytes -= self.kept[at].1;
        Some(self.kept.remove(at).0)
    }

    /// Keeps `thing` (`size` bytes) unless that takes the kept bytes past
    /// `most`: then it comes back.
    fn give(&mut self, thing: T, size: u64, most: u64) -> Option<T> {
        if self.bytes + size > most {
            return Some(thing);
        }
        self.bytes += size;
        self.kept.push((thing, size));
        None
    }
}

/// Scratch chunks no list holds.
static SPARE: Mutex<Spare<Chunk>> = Mutex::new(Spare::new());

/// A scratch chunk of `size` bytes: one kept ([`SPARE`]) or a new one.
fn take_chunk(host: &Host, size: u64) -> Option<Chunk> {
    if scratch_pool()
        && let Some(chunk) = SPARE.lock().unwrap_or_else(|e| e.into_inner()).take(size)
    {
        ALIVE[3].fetch_sub(1, Ordering::Relaxed);
        ALIVE[4].fetch_sub(size, Ordering::Relaxed);
        ALIVE[5].fetch_add(1, Ordering::Relaxed);
        return Some(chunk);
    }
    let (buffer, data) = host.upload_buffer(size)?;
    name(&buffer, || "list scratch".into());
    // SAFETY: a live buffer.
    let gpu = unsafe { buffer.GetGPUVirtualAddress() };
    ALIVE[1].fetch_add(1, Ordering::Relaxed);
    ALIVE[2].fetch_add(size, Ordering::Relaxed);
    Some(Chunk {
        buffer,
        data: data as usize,
        gpu,
    })
}

/// [`Scratch`] for fills the card may do ([`HostList::ordered_scratch`]):
/// its chunks go back to [`SPARE_ORDERED`].
#[derive(Default)]
struct OrderedScratch(Scratch);

impl Drop for OrderedScratch {
    fn drop(&mut self) {
        give_ordered_chunks(std::mem::take(&mut self.0.chunks));
    }
}

/// Chunks of [`OrderedScratch`] no list holds.
static SPARE_ORDERED: Mutex<Spare<Chunk>> = Mutex::new(Spare::new());

/// A chunk of `size` bytes for [`OrderedScratch`]: one kept or a new one
/// (`Host::shared_buffer`: the card can copy into it).
fn take_ordered_chunk(host: &Host, size: u64) -> Option<Chunk> {
    if scratch_pool()
        && let Some(chunk) = SPARE_ORDERED.lock().unwrap_or_else(|e| e.into_inner()).take(size)
    {
        return Some(chunk);
    }
    let (buffer, data) = host.shared_buffer(size)?;
    name(&buffer, || "list fill memory".into());
    // SAFETY: a live buffer.
    let gpu = unsafe { buffer.GetGPUVirtualAddress() };
    Some(Chunk { buffer, data: data as usize, gpu })
}

/// As [`give_chunks`], for [`OrderedScratch`]'s chunks (at most 64 MiB
/// kept).
fn give_ordered_chunks(chunks: Vec<(Chunk, u64)>) {
    if chunks.is_empty() {
        return;
    }
    let mut freed = Vec::new();
    {
        let mut spare = SPARE_ORDERED.lock().unwrap_or_else(|e| e.into_inner());
        for (chunk, size) in chunks {
            if !scratch_pool() {
                freed.push(chunk);
            } else if let Some(chunk) = spare.give(chunk, size, 64 << 20) {
                freed.push(chunk);
            }
        }
    }
    drop(freed);
}

/// A list is done with `chunks` (it was reset after its submissions ran,
/// or dropped): kept for the next list, or freed past [`SPARE_MOST`] and
/// without the pool.
fn give_chunks(chunks: Vec<(Chunk, u64)>) {
    if chunks.is_empty() {
        return;
    }
    let mut freed = Vec::new();
    {
        let mut spare = SPARE.lock().unwrap_or_else(|e| e.into_inner());
        for (chunk, size) in chunks {
            let back = if scratch_pool() {
                spare.give(chunk, size, SPARE_MOST)
            } else {
                Some(chunk)
            };
            match back {
                None => {
                    ALIVE[3].fetch_add(1, Ordering::Relaxed);
                    ALIVE[4].fetch_add(size, Ordering::Relaxed);
                }
                Some(chunk) => {
                    ALIVE[1].fetch_sub(1, Ordering::Relaxed);
                    ALIVE[2].fetch_sub(size, Ordering::Relaxed);
                    freed.push(chunk);
                }
            }
        }
    }
    // Freed outside the lock.
    drop(freed);
}

/// Of the host lists' indirect argument scratch
/// ([`HostList::indirect_scratch`]), for the memory line: buffers alive
/// (lists' and spare ones) and their bytes; of those, the ones no list
/// holds ([`indirect_scratch_pool`]) and their bytes; buffers taken from
/// those instead of made, since the start. A buffer a list outgrew counts
/// until the list is reset.
pub(crate) static INDIRECT_SCRATCH: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];

/// Whether host lists share their indirect argument scratch buffers
/// (`VICTORY_INDIRECT_SCRATCH_POOL=1`; off by default): a list takes one
/// from the spare ones when it first clamps indirect arguments, of the
/// power of two of bytes at or above what it needs, and gives every one
/// back when it is reset or dropped, after its submissions ran. Before
/// (and without the switch) a list kept the buffer it grew to, 64 KiB at
/// least, for as long as it lived, used or not (some 797 host lists alive
/// in run r2b2). At most [`INDIRECT_SPARE_MOST`] bytes are kept spare.
///
/// From the belobug fork (e9428969, its pool of indirect batch buffers),
/// re-typed onto our scratch.
fn indirect_scratch_pool() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_INDIRECT_SCRATCH_POOL").is_some_and(|v| v == "1"))
}

/// The most bytes of indirect argument scratch kept while no list holds
/// them ([`indirect_scratch_pool`]).
const INDIRECT_SPARE_MOST: u64 = 64 << 20;

/// An indirect argument scratch buffer of `size` bytes (device-local, in
/// the common state between submissions), counted in [`INDIRECT_SCRATCH`]
/// while it lives.
struct ArgBuf {
    buffer: ID3D12Resource,
    size: u64,
}

// SAFETY: a D3D12 resource (free-threaded), used only by the list that
// holds it.
unsafe impl Send for ArgBuf {}

impl ArgBuf {
    fn new(buffer: ID3D12Resource, size: u64) -> Self {
        INDIRECT_SCRATCH[0].fetch_add(1, Ordering::Relaxed);
        INDIRECT_SCRATCH[1].fetch_add(size, Ordering::Relaxed);
        ArgBuf { buffer, size }
    }
}

impl Drop for ArgBuf {
    fn drop(&mut self) {
        INDIRECT_SCRATCH[0].fetch_sub(1, Ordering::Relaxed);
        INDIRECT_SCRATCH[1].fetch_sub(self.size, Ordering::Relaxed);
    }
}

/// A list's indirect argument scratch ([`HostList::indirect_scratch`]):
/// the buffer in use, and the ones it outgrew since its reset (its
/// commands may still read them, so they live until then).
#[derive(Default)]
struct IndirectArgs {
    current: Option<ArgBuf>,
    outgrown: Vec<ArgBuf>,
}

impl IndirectArgs {
    /// Every buffer the list holds, for the spare ones
    /// ([`indirect_scratch_pool`]).
    fn take_all(&mut self) -> Vec<ArgBuf> {
        let mut all = std::mem::take(&mut self.outgrown);
        all.extend(self.current.take());
        all
    }
}

impl Drop for IndirectArgs {
    fn drop(&mut self) {
        if indirect_scratch_pool() {
            give_arg_bufs(self.take_all());
        }
    }
}

/// Indirect argument scratch buffers no list holds.
static SPARE_ARGS: Mutex<Spare<ArgBuf>> = Mutex::new(Spare::new());

/// A spare indirect argument scratch buffer of at least `size` bytes, the
/// smallest there is.
fn take_arg_buf(size: u64) -> Option<ArgBuf> {
    let buf = SPARE_ARGS.lock().unwrap_or_else(|e| e.into_inner()).take_at_least(size)?;
    INDIRECT_SCRATCH[2].fetch_sub(1, Ordering::Relaxed);
    INDIRECT_SCRATCH[3].fetch_sub(buf.size, Ordering::Relaxed);
    INDIRECT_SCRATCH[4].fetch_add(1, Ordering::Relaxed);
    Some(buf)
}

/// A list is done with `bufs` (reset after its submissions ran, or
/// dropped): kept for the next list, or freed past [`INDIRECT_SPARE_MOST`].
fn give_arg_bufs(bufs: Vec<ArgBuf>) {
    if bufs.is_empty() {
        return;
    }
    let mut freed = Vec::new();
    {
        let mut spare = SPARE_ARGS.lock().unwrap_or_else(|e| e.into_inner());
        for buf in bufs {
            let size = buf.size;
            match spare.give(buf, size, INDIRECT_SPARE_MOST) {
                None => {
                    INDIRECT_SCRATCH[2].fetch_add(1, Ordering::Relaxed);
                    INDIRECT_SCRATCH[3].fetch_add(size, Ordering::Relaxed);
                }
                Some(buf) => freed.push(buf),
            }
        }
    }
    // Freed outside the lock.
    drop(freed);
}

/// What the host keeps for copies in the card's own memory
/// ([`crate::shadow::cards`]): three lists of ours and the compare.
struct CardWork {
    /// Before a submission's lists: what changed on the copies' CPU side
    /// goes to their card side. Those not in use: a plan takes one and
    /// gives it back when its submission has run (`Host::card_done`), so
    /// that submissions sent ahead ([`late`]) each have their own.
    sync: Vec<Prelude>,
    /// After them, in the same submission: the compare of the declared
    /// ranges with their bytes from before. As `sync`.
    check: Vec<Prelude>,
    /// After it ran: the pieces that differ come down.
    fetch: Prelude,
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
    /// One dword per piece compared, set where the piece differs: PC
    /// memory, mapped (buffer, mapping, bytes).
    differs: (ID3D12Resource, usize, u64),
    /// With `VICTORY_CARD_LOCAL_RESULTS=1`, the compare and gather use
    /// this device-local buffer, then copy each plan's flags to `differs`.
    local_differs: Option<ID3D12Resource>,
    /// Where the pieces that differ are fetched to: PC memory, mapped.
    fetched: Option<(ID3D12Resource, usize, u64)>,
    /// The dwords of `differs` taken by plans whose results were not read
    /// yet.
    taken: u32,
    /// Plans made and not done with (`Host::card_done`).
    out: u32,
    /// The gather of flagged pieces ([`card_gather`]): its root signature
    /// and pipeline, if it was made.
    gather: Option<(ID3D12RootSignature, ID3D12PipelineState)>,
    /// Gather buffers not in use (PC memory, mapped): a plan takes one and
    /// gives it back in `Host::card_done`.
    gathers: Vec<(ID3D12Resource, usize)>,
    /// With [`card_gather_local`]: where the gather writes its slots, in
    /// the card's memory ([`GATHER_SLOTS`] of them), for the check list to
    /// copy to the plan's gather buffer. One for all plans (see
    /// [`card_gather_local`]).
    gather_local: Option<ID3D12Resource>,
    /// Readback buffers for skinning constants that were filled on the card.
    preskin_buffers: Vec<(ID3D12Resource, usize, usize)>,
    /// With [`card_hash_check`]: the wide compare's pipeline (on `root`)
    /// and its own flags, a dword a piece where `differs` has the
    /// one-thread compare's (PC memory, mapped: buffer, mapping).
    wide: Option<(ID3D12PipelineState, ID3D12Resource, usize)>,
}

// SAFETY: D3D12 objects (free-threaded) and persistent mappings, used only
// under the submission lock.
unsafe impl Send for CardWork {}

static CARD_WORK: Mutex<Option<CardWork>> = Mutex::new(None);

/// Whether [`CARD_WORK`] is made: `Host::card_before` can record copies
/// on the card.
fn card_work_ready() -> bool {
    CARD_WORK.lock().unwrap_or_else(|e| e.into_inner()).is_some()
}

/// The compare of a declared range of a copy in the card's memory with
/// its bytes from before, one thread per 64 KiB piece (cut at multiples of
/// 64 KiB of title memory, as `Shadow::card_piece` cuts them): `differs`
/// gets a dword per piece, 1 where a byte differs. The offsets are widened
/// to 16 bytes; buffers are multiples of 64 KiB, and a piece flagged for a
/// byte just outside the range costs a fetch that finds nothing.
///
/// On Linux, with no HLSL compiler, the same code is emitted as DXIL
/// (`victory_shader::emit::ours::card_compare_cs`) with its root signature
/// made here ([`card_root`]); the root parameters are in this order.
#[cfg(windows)]
pub(crate) const CARD_COMPARE: &str = r#"
#define RS "RootConstants(num32BitConstants=6, b0), SRV(t0), UAV(u0), UAV(u1)"
cbuffer Span : register(b0) {
    uint first;    // the first piece
    uint skew;     // where the copy starts in its piece 0
    uint size;     // the copy's buffer, in bytes (a multiple of 64 KiB)
    uint pieces;
    uint out_at;   // the first piece's dword in `differs`, in bytes
    uint compare;  // 0: the hashes are stored; else compared with those stored (2: and then stored)
};
ByteAddressBuffer now : register(t0);
// 16 bytes per piece of the copy: the hash of its bytes when they were
// last sent up (or hashed whole, the first time).
RWByteAddressBuffer hashes : register(u0);
RWByteAddressBuffer differs : register(u1);
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    if (id.x >= pieces) return;
    uint piece = first + id.x;
    uint lo = piece * 65536u;
    lo = lo > skew ? lo - skew : 0u;
    uint hi = min((piece + 1u) * 65536u - skew, size);
    lo = lo & ~15u;
    hi = (hi + 15u) & ~15u;
    uint4 h = uint4(0x9E3779B9u, 0x85EBCA6Bu, 0xC2B2AE35u, 0x27D4EB2Fu);
    [loop]
    for (uint at = lo; at < hi; at += 16u) {
        h = (h ^ now.Load4(at)) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
        h = h.yzwx ^ (h >> 15);
    }
    if (compare != 0u) {
        differs.Store(out_at + id.x * 4u, any(h != hashes.Load4(piece * 16u)) ? 1u : 0u);
        // With the copy-back on its own thread: the next compare of the
        // piece finds what is written from here on.
        if (compare == 2u) hashes.Store4(piece * 16u, h);
    } else {
        hashes.Store4(piece * 16u, h);
    }
}
"#;

/// The root signature of the emitted card compare (Linux), parameters as
/// in [`CARD_COMPARE`]'s: the span's constants (`b0`), the copy (a root
/// SRV), the hashes and the results (root UAVs), each view at the register
/// of its parameter index in the emitter's root-view space.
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
                    Num32BitValues: ours::CARD_SPAN_DWORDS,
                },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        },
        view(D3D12_ROOT_PARAMETER_TYPE_SRV, ours::CARD_NOW),
        view(D3D12_ROOT_PARAMETER_TYPE_UAV, ours::CARD_HASHES),
        view(D3D12_ROOT_PARAMETER_TYPE_UAV, ours::CARD_DIFFERS),
    ];
    own_root(device, &params, D3D12_ROOT_SIGNATURE_FLAG_NONE, "card compare")
}

/// The root signature of the emitted card gather (Linux): its constants
/// (`b0`), the copy (a root SRV), the compare's results and the gather
/// buffer (root UAVs), as [`card_root`] makes the compare's.
#[cfg(not(windows))]
fn gather_root(device: &ID3D12Device) -> windows::core::Result<ID3D12RootSignature> {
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
                    Num32BitValues: ours::CARD_GATHER_DWORDS,
                },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        },
        view(D3D12_ROOT_PARAMETER_TYPE_SRV, ours::CARD_GATHER_NOW),
        view(D3D12_ROOT_PARAMETER_TYPE_UAV, ours::CARD_GATHER_DIFFERS),
        view(D3D12_ROOT_PARAMETER_TYPE_UAV, ours::CARD_GATHER_OUT),
    ];
    own_root(device, &params, D3D12_ROOT_SIGNATURE_FLAG_NONE, "card gather")
}

/// Whether the pieces hashed again after ranges were sent up to a copy in
/// the card's memory are hashed in runs of pieces that touch, each piece
/// once (`VICTORY_CARD_REHASH_RUNS=1`; off by default), and not in a pass
/// per range sent up.
///
/// These passes are ours, they run on the card before every submission's
/// lists, and no timing so far names them: each walks its 64 KiB pieces
/// 16 bytes at a time, 4,096 steps one after the other, so a pass takes
/// the time of one piece however few its pieces are. Run 102 sent up 514
/// ranges a frame: 514 such passes. The same pieces are hashed either way;
/// a piece hashed when it need not be, or not hashed when it should, costs
/// a fetch that finds nothing and loses no shader write.
///
/// On with [`settle_order`] too: its sends are many small runs; and with
/// [`under_writes_runs`] raised (thousands of two-byte ranges would each
/// have a pass of their own).
fn rehash_runs() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("VICTORY_CARD_REHASH_RUNS").is_some_and(|v| v == "1") || settle_order() != 0 || under_writes_runs() > 512
    })
}

/// Whether the card compare is the wide one (`VICTORY_CARD_HASH64=1`; off
/// by default): a group of 64 threads per 64 KiB piece, each hashing a
/// kilobyte of it, and the first adding their hashes up
/// (`victory_shader::emit::ours::card_compare_wide_cs`), instead of one
/// thread walking the piece's 4,096 steps alone, a pass then taking the
/// time of a whole piece with the card all but idle (vipc: some 350 such
/// passes a frame, 30 of its 136 card-busy ms). It is another hash; the
/// choice is made once a run and the one program both hashes the pieces
/// sent up and compares them after the lists, so it only ever compares
/// hashes it made itself. Linux only: the Windows build compiles
/// [`CARD_COMPARE`], the one-thread form, and ignores the switch.
///
/// From the scarlett fork (f748fb55; vipc d8ef24b0 before it), re-typed.
fn card_hash64() -> bool {
    card_hash_mode() == 1
}

/// Whether both card compares run (`VICTORY_CARD_HASH64=check`; Linux
/// only): the one-thread one as without the switch, its flags deciding
/// what is fetched and merged, and the wide one ([`card_hash64`]) beside
/// it with hashes and flags of its own ([`card_wide_hashes_at`],
/// `CardWork::wide`). Where the two disagree on whether a compared piece
/// changed is counted ([`CARD_HASH_CHECK`]) and the first few are named:
/// a piece the wide form calls unchanged and the one-thread form changed
/// is a change the wide form would miss (stale bytes in title memory),
/// the other way a fetch it would make for nothing. The picture is the
/// one-thread form's; the card does both compares' work.
fn card_hash_check() -> bool {
    card_hash_mode() == 2
}

/// `VICTORY_CARD_HASH64`: 0 off, 1 the wide compare, 2 both
/// (`check`); always 0 on Windows. Read once a run.
fn card_hash_mode() -> u8 {
    static MODE: OnceLock<u8> = OnceLock::new();
    *MODE.get_or_init(|| match std::env::var_os("VICTORY_CARD_HASH64") {
        _ if cfg!(windows) => 0,
        Some(v) if v == "1" => 1,
        Some(v) if v == "check" => 2,
        _ => 0,
    })
}

/// With [`card_hash_check`]: where the wide compare's hashes start in a
/// copy's buffer of hashes (`before`), after the one-thread compare's
/// (`crate::shadow::card_hash_bytes`), on a 256-byte boundary for its root
/// view; the buffer is made this much larger. The memory line counts only
/// the one-thread half (16 bytes a 64 KiB piece).
fn card_wide_hashes_at(size: u64) -> u64 {
    crate::shadow::card_hash_bytes(size).next_multiple_of(256)
}

/// With [`card_hash_check`], since the start: pieces both compares
/// compared (each once a plan), those the one-thread compare flagged, those it flagged and
/// the wide one did not (a change the wide form misses), and those the
/// wide one flagged and it did not (a change the wide form makes up).
static CARD_HASH_CHECK: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// Of a plan's compared pieces as the two compares' results give them
/// (`(copy, piece)`, whether the one-thread form flagged it, whether the
/// wide one did): how many pieces there are and how many the one-thread
/// form flagged, each piece once, and each piece the two disagree on, by
/// its first entry, with whether the one-thread form flagged it (a change
/// the wide form misses).
///
/// A piece in several ranges of the plan (declared spans of one copy that
/// do not touch but share a 64 KiB piece) counts as flagged by a form if
/// any of its entries is. With the relay each range's dispatch stores the
/// hash it compared (compare 2) with no barrier between them, so which of
/// them still finds the old hash depends on how the card ran them, which
/// differs between the two forms; the first to look always does, and the
/// landing fetches a piece any of its ranges flagged (`relay_card_slots`).
/// Pure, for testing.
fn card_hash_disagreements(results: &[((usize, u32), bool, bool)]) -> (u64, u64, Vec<(usize, bool)>) {
    let mut index = std::collections::HashMap::<(usize, u32), usize>::new();
    let mut pieces: Vec<(usize, bool, bool)> = Vec::new();
    for (i, &(key, one, wide)) in results.iter().enumerate() {
        match index.entry(key) {
            std::collections::hash_map::Entry::Occupied(e) => {
                let piece = &mut pieces[*e.get()];
                piece.1 |= one;
                piece.2 |= wide;
            }
            std::collections::hash_map::Entry::Vacant(e) => {
                e.insert(pieces.len());
                pieces.push((i, one, wide));
            }
        }
    }
    let flagged = pieces.iter().filter(|p| p.1).count() as u64;
    let differ = pieces.iter().filter(|p| p.1 != p.2).map(|p| (p.0, p.1)).collect();
    (pieces.len() as u64, flagged, differ)
}

/// [`card_hash_check`]: the compared ranges of a plan came back, their
/// results those of the one-thread compare (`one`) and the wide one
/// (`wide`). The disagreements are counted ([`CARD_HASH_CHECK`], each
/// piece of the plan once, as [`card_hash_disagreements`] takes them) and
/// the first 8 of each kind in a run named: the copy, the piece, the
/// bytes both forms hashed of it (as
/// `victory_shader::emit::ours::card_piece_bytes` cuts them), the part of
/// it the first range holding it merges and how many ranges hold it.
fn card_hash_check_of(ranges: &[CardRange], one: &[u32], wide: &[u32]) {
    static NAMED: [std::sync::atomic::AtomicU32; 2] = [const { std::sync::atomic::AtomicU32::new(0) }; 2];
    let mut results = Vec::new();
    // The range and its piece of each entry of `results`.
    let mut whose = Vec::new();
    for (i, r) in ranges.iter().enumerate().filter(|(_, r)| r.compared) {
        let copy = std::sync::Arc::as_ptr(&r.shadow) as usize;
        for p in 0..r.span.pieces {
            let at = (r.at + p) as usize;
            let (Some(&a), Some(&b)) = (one.get(at), wide.get(at)) else {
                continue;
            };
            results.push(((copy, r.span.first + p), a != 0, b != 0));
            whose.push((i, p));
        }
    }
    if results.is_empty() {
        return;
    }
    let (compared, flagged, differ) = card_hash_disagreements(&results);
    CARD_HASH_CHECK[0].fetch_add(compared, Ordering::Relaxed);
    CARD_HASH_CHECK[1].fetch_add(flagged, Ordering::Relaxed);
    for (entry, missed) in differ {
        CARD_HASH_CHECK[if missed { 2 } else { 3 }].fetch_add(1, Ordering::Relaxed);
        if NAMED[usize::from(!missed)].fetch_add(1, Ordering::Relaxed) >= 8 {
            continue;
        }
        let (i, p) = whose[entry];
        let r = &ranges[i];
        let holding = results.iter().filter(|e| e.0 == results[entry].0).count();
        let (start, len) = r.shadow.span();
        let size = r.shadow.card_sides().map_or(0, |(_, _, size)| size);
        let piece = r.span.first + p;
        let (lo, hi) = victory_shader::emit::ours::card_piece_bytes(piece, r.span.skew, size as u32);
        let (from, to) = r.shadow.card_piece(&r.span, p);
        let what = if missed {
            "unchanged where the one-thread compare says changed (a missed change)"
        } else {
            "changed where the one-thread compare says unchanged (a made-up change)"
        };
        tracing::warn!(
            "card compare check (VICTORY_CARD_HASH64=check): the wide compare says piece {piece} {what} of the copy of \
             {start:#x}+{len:#x} (buffer {size:#x}, skew {:#x}): both hashed its bytes {lo:#x}..{hi:#x} ({} bytes, title \
             {:#x}..{:#x}), the range merges {from:#x}..{to:#x} of the copy (declared {:#x}..{:#x}; {holding} of the plan's \
             compared ranges hold the piece)",
            r.span.skew,
            hi.wrapping_sub(lo),
            start + u64::from(lo),
            start + u64::from(hi),
            r.declared.0,
            r.declared.1,
        );
    }
}

/// The wide card compare ([`card_hash64`]) over the span `constants`
/// (`first, skew, size, pieces, out_at, compare`, as the compare's root
/// constants) in `list`, whose root signature, pipeline and views are
/// set: a group a piece, in dispatches of at most 65,535 groups, each with
/// its own first piece and first result.
///
/// # Safety
///
/// `list` is open, with the card compare's root signature and pipeline.
unsafe fn card_dispatch_wide(list: &ID3D12GraphicsCommandList, constants: [u32; 6]) {
    for part in card_wide_parts(constants) {
        // SAFETY: as the caller says.
        unsafe {
            list.SetComputeRoot32BitConstants(0, 6, part.as_ptr().cast(), 0);
            if crate::launches::ours_sent([part[3], 1, 1], "card compare (wide)") {
                list.Dispatch(part[3], 1, 1);
            }
        }
    }
}

/// The constants of each dispatch of [`card_dispatch_wide`] (its group
/// count the fourth).
fn card_wide_parts(constants: [u32; 6]) -> Vec<[u32; 6]> {
    let [mut first, skew, size, mut left, mut out_at, compare] = constants;
    let mut parts = Vec::new();
    while left > 0 {
        let groups = left.min(65_535);
        parts.push([first, skew, size, groups, out_at, compare]);
        first += groups;
        out_at += 4 * groups;
        left -= groups;
    }
    parts
}

/// Since the last frame-rate line, of our own passes over copies in the
/// card's memory: hash passes after ranges were sent up, the pieces they
/// hashed, and compare passes after the lists.
static CARD_PASSES: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// Whether what shaders wrote to copies in the card's memory is merged
/// into title memory on several threads (`VICTORY_WIDE_MERGE=1`; off by
/// default). The pieces the card's compare found differing come down in
/// one fetch and were then merged one after the other on the thread that
/// settles: about 630 pieces and 40 MB a frame (run 104), each compared
/// with the copy's CPU side byte by byte and put into title memory through
/// the kernel. A piece is its own bytes of its copy and of title memory,
/// so eight threads take an eighth of them each. Asked once a fetch, which
/// merges the same bytes either way: the switch may change during a run
/// (`VICTORY_AB`, `crate::ab`).
fn wide_merge() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    let own = *ON.get_or_init(|| std::env::var_os("VICTORY_WIDE_MERGE").is_some_and(|v| v == "1"));
    crate::ab::on("VICTORY_WIDE_MERGE", own)
}

/// One declared range of a copy in the card's memory, in a submission.
struct CardRange {
    shadow: std::sync::Arc<crate::shadow::Shadow>,
    /// As declared (title addresses), for the statistics: the span the
    /// copy's declared ranges were joined into.
    declared: (usize, usize),
    /// The declared ranges joined into it, each as the flights declared it
    /// (as the settles' causes name them), with its first piece in `span`
    /// and its pieces (diagnostics).
    #[cfg(feature = "diagnostics")]
    raw: Vec<((usize, usize), u32, u32)>,
    span: crate::shadow::CardSpan,
    /// Its first piece's dword in the compare's results.
    at: u32,
    /// Whether the card compares it; else every piece is fetched.
    compared: bool,
}

/// What a submission does for copies in the card's memory.
struct CardPlan {
    ranges: Vec<CardRange>,
    /// Exact writes in this submission, by host copy.
    writes: Vec<crate::gpu_write::Write>,
    /// Constants filled on the card, in a readback owned by this plan.
    preskin_readback: Option<((ID3D12Resource, usize, usize), Vec<crate::preskin::Dispatch>)>,
    /// The compare, run after the submission's lists.
    check: Option<ID3D12CommandList>,
    /// The copies whose card side was brought up to date, alive until the
    /// submission has run.
    _synced: Vec<std::sync::Arc<crate::shadow::Shadow>>,
    /// The lists of ours the plan recorded (whether the compare, the
    /// list), given back by `Host::card_done`.
    lists: Vec<(bool, Prelude)>,
    /// The plan's first dword in the compare's results.
    base: u32,
    /// With [`card_gather`]: where the check list put the flagged pieces
    /// (buffer, mapping): a flagged piece is in the slot of its rank among
    /// the plan's flagged results ([`gather_ranks`]), if below
    /// `gather_slots`.
    gathered: Option<(ID3D12Resource, usize)>,
    /// The gather slots the CPU may read: [`GATHER_SLOTS`] with a gather
    /// into PC memory, those the check list copied with
    /// [`card_gather_local`] (0 with `=store`), 0 without a gather. A piece
    /// ranked at or past them is fetched, as one past [`GATHER_SLOTS`].
    gather_slots: u32,
    /// With [`card_gather_local`]: the plan's [`gather_site`] and the slots
    /// its check list copied, for [`gather_landed`].
    gather_local: Option<(u64, u32)>,
    /// With [`relay`]: the number of the send that took this plan's
    /// ranges up (`crate::shadow::card_dirty`): its gathered bytes hold
    /// that send and the ones before it, no later one.
    sent_as: u64,
    /// `VICTORY_CROSS_COPY_OWN=1` (`crate::cross_copy`): lists of ours the
    /// submission sends in front of the list at that place among its
    /// title lists, each beginning a call of its own on the queue
    /// ([`Host::card_before`]'s `between`). Taken by [`Host::submit`].
    between: Vec<(usize, ID3D12CommandList)>,
}

impl CardPlan {
    /// Read only after the plan's GPU work has completed.
    fn completed_writes(&self) -> Vec<crate::gpu_write::Write> {
        let mut writes = self.writes.clone();
        if let Some(((_, data, _), fills)) = &self.preskin_readback {
            // SAFETY: one pair per fill in a mapping owned by this completed plan.
            let params = unsafe { std::slice::from_raw_parts(*data as *const [u32; 2], fills.len()) };
            writes.extend(fills.iter().zip(params).filter_map(|(dispatch, &params)| dispatch.written_from(params, self.sent_as)));
        }
        writes
    }
}

/// Since the last frame line: pieces taken from gather buffers
/// ([`card_gather`]) instead of fetched, and their bytes; pieces fetched
/// of ranges not compared, and flagged ones fetched. These four count
/// piece parts: a piece, or with several flights landed together each
/// part of it no later flight claimed. Then the flagged pieces fetched
/// (each once) by why ([`gather_miss`]).
pub(crate) static GATHERED: [std::sync::atomic::AtomicU64; 7] = [const { std::sync::atomic::AtomicU64::new(0) }; 7];

/// Why a flagged piece was fetched, not taken from a gather ([`GATHERED`]'s
/// places): its plan had no gather buffer; the plan is older than the
/// notes kept (`plan.sent_as` below the floor, [`relay`]); no slot was left
/// ([`GATHER_SLOTS`]).
const GATHER_NONE: usize = 4;
const GATHER_OLD: usize = 5;
const GATHER_FULL: usize = 6;

/// [`GATHER_NONE`], [`GATHER_OLD`] or [`GATHER_FULL`]: whether the plan
/// has a gather buffer, and whether it is new enough to be read.
fn gather_miss(has_gather: bool, fresh: bool) -> usize {
    match (has_gather, fresh) {
        (false, _) => GATHER_NONE,
        (true, false) => GATHER_OLD,
        (true, true) => GATHER_FULL,
    }
}

/// The pieces `from` (within a span of `all` pieces) and the `pieces`
/// after it, cut to the span: (first, pieces).
#[cfg(any(test, feature = "diagnostics"))]
fn pieces_within(all: u32, from: u32, pieces: u32) -> (u32, u32) {
    let from = from.min(all);
    (from, pieces.min(all - from))
}

/// Of the `pieces` results from `at` in `differs`, those flagged.
#[cfg(any(test, feature = "diagnostics"))]
fn flagged_in(differs: &[u32], at: u32, pieces: u32) -> u64 {
    (at..at.saturating_add(pieces)).filter(|&p| differs.get(p as usize).is_some_and(|&d| d != 0)).count() as u64
}

/// For the settles' causes (`crate::copystat::card_declared`): each
/// declared range of `r` came back, with its pieces found written if `r`
/// was compared (its compare's results in `differs`); else it was fetched
/// whole and what was written is not known (diagnostics).
#[cfg(feature = "diagnostics")]
fn card_declared_of(r: &CardRange, differs: &[u32]) {
    for &(declared, from, pieces) in &r.raw {
        let (from, pieces) = pieces_within(r.span.pieces, from, pieces);
        let written = r.compared.then(|| flagged_in(differs, r.at + from, pieces));
        crate::copystat::card_declared(declared, u64::from(pieces), written);
    }
}

/// Slots of a plan's gather buffer ([`card_gather`]): 1,024 flagged
/// pieces, 67 MB of PC memory a plan in the air (cardD: about 60 flagged
/// pieces a plan, 2,300 a frame). Pieces flagged past them are fetched as
/// before.
const GATHER_SLOTS: u32 = 1024;

/// Whether the pieces the card compare flags are copied to PC memory by a
/// pass of ours right after it, in the same submission, so that the
/// copy-back reads them there (`VICTORY_CARD_GATHER=0`: fetched with a
/// list and a wait of their own, as before; Linux only for now).
///
/// The fetch ran on the queue behind whatever had been sent since: with
/// the relay a fetch waited for the flights after its own (cardC, run of
/// 2026-11-24: 8 fetches a frame, 155 ms of waiting for 31 MB), and the
/// title was told its submission was done only after it. The gather
/// copies only the flagged pieces, so what crosses the bus is the same.
/// Its bytes are the card's right after the submission, which is what the
/// merge wants (the fetch could bring a later flight's).
fn card_gather() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| cfg!(not(windows)) && std::env::var_os("VICTORY_CARD_GATHER").is_none_or(|v| v != "0"))
}

/// Whether a relay landing with no plans of copies in the card's memory
/// leaves the notes of sends kept (`VICTORY_GATHER_KEEP=1`; off by
/// default), [`Host::relay_card_back`].
///
/// Without it such a landing (its flights named no copy in the card's
/// memory) moved the floor of the notes kept up to the last send so far,
/// past the plans still in the air: every one of them was then "older
/// than the notes kept", its gather was not read, and its flagged pieces
/// were fetched on the direct queue, behind every later flight (217
/// pieces and 68-74 ms of fetch waits a frame in the Series S cell,
/// rqb1-3). Notes kept longer only mean more of them to look through.
fn gather_keep() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("VICTORY_GATHER_KEEP").is_some_and(|v| v == "1");
        if on {
            tracing::info!("a relay landing with no plans keeps the notes of sends, so later plans' gathers stay readable (VICTORY_GATHER_KEEP)");
        }
        on
    })
}

/// Since the last frame-rate line: landings with no plans that kept the
/// notes ([`gather_keep`]).
static GATHER_KEPT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Where the gather ([`card_gather`]) writes, `VICTORY_CARD_GATHER_LOCAL`
/// (off by default; only with the gather on).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum GatherLocal {
    /// The slots are PC memory, written by the gather's shader stores.
    Off,
    /// `=1`: the gather writes its slots into a buffer in the card's
    /// memory, and the check list then copies the slots a plan may use to
    /// the plan's PC-memory gather buffer with `CopyBufferRegion`
    /// ([`GatherSizes`] says how many; pieces ranked past them are fetched,
    /// as pieces past [`GATHER_SLOTS`] are).
    Copy,
    /// `=store` (diagnostics, to tell where the time goes): the gather
    /// stores every slot into the card's memory, nothing is copied, and
    /// the CPU reads no slot: every flagged piece is fetched.
    StoreOnly,
}

/// Why: the gather's shader stores into PC memory (CUSTOM heap,
/// write-back, L0) ran at about 0.4 GB/s on the Series X diner (200-308 ms
/// of check lists a frame for ~120 MB; `VICTORY_CARD_GATHER=0`: 4 ms),
/// while copies to PC memory ran at 10+ GB/s elsewhere (the relay's fetch,
/// on a copy queue; this copy is on the direct queue, not measured).
/// dxil-spirv makes the store one `uvec4` store through a buffer address
/// declared `Aligned 4`, whatever alignment the DXIL declares, so the
/// stores cannot be widened from our side.
///
/// The scratch ([`CardWork::gather_local`]) is one buffer for every plan:
/// only check lists use it, one a submission, pushed last
/// ([`Host::submit`]), so two plans' check lists are always in different
/// `ExecuteCommandLists` calls on the one queue, which complete one after
/// the other; each list takes the scratch from COMMON and leaves it there
/// (as `VICTORY_CARD_LOCAL_RESULTS`).
///
/// Not done: copies sized on the card (`SetPredication` covers
/// `CopyBufferRegion` in D3D12, but whether vkd3d-proton predicates
/// copies, which `VK_EXT_conditional_rendering` does not cover, is not
/// known).
fn card_gather_local() -> GatherLocal {
    static ON: OnceLock<GatherLocal> = OnceLock::new();
    *ON.get_or_init(|| {
        let mode = match std::env::var("VICTORY_CARD_GATHER_LOCAL").as_deref() {
            Ok("1") => GatherLocal::Copy,
            Ok("store") => GatherLocal::StoreOnly,
            _ => GatherLocal::Off,
        };
        if mode == GatherLocal::Off {
            return mode;
        }
        if !card_gather() {
            tracing::info!("VICTORY_CARD_GATHER_LOCAL is set, but there is no gather (VICTORY_CARD_GATHER=0 or Windows): left off");
            return GatherLocal::Off;
        }
        match mode {
            GatherLocal::Copy => tracing::info!(
                fixed = ?gather_local_fixed(),
                "the gather writes its slots to the card's memory and the check list copies the slots a plan may use \
                 to PC memory (CopyBufferRegion); pieces ranked past them are fetched (VICTORY_CARD_GATHER_LOCAL=1, \
                 fixed slots a plan VICTORY_CARD_GATHER_LOCAL_SLOTS)"
            ),
            _ => tracing::info!(
                "the gather writes its slots to the card's memory and nothing is copied: every flagged piece is \
                 fetched (VICTORY_CARD_GATHER_LOCAL=store, diagnostics)"
            ),
        }
        mode
    })
}

/// `VICTORY_CARD_GATHER_LOCAL_SLOTS=N`: with [`GatherLocal::Copy`], copy N
/// slots a plan (at most what it could fill) instead of the estimate of
/// [`GatherSizes`] (`0`: none, the scan alone, every flagged piece
/// fetched). For measuring.
fn gather_local_fixed() -> Option<u32> {
    static N: OnceLock<Option<u32>> = OnceLock::new();
    *N.get_or_init(|| std::env::var("VICTORY_CARD_GATHER_LOCAL_SLOTS").ok().and_then(|v| v.trim().parse().ok()))
}

/// Since the last frame line, with [`card_gather_local`]: when check lists
/// were recorded, plans with a gather into the card's memory, slots
/// copied, bytes copied, plans at a site with no estimate of its own
/// ([`GatherSizes::cap`]); when plans whose slots were read landed, their
/// slots copied, slots used (pieces gathered), flagged results ranked past
/// the copied slots (within [`GATHER_SLOTS`]: fetched, or claimed by a
/// later flight), and landings with any of those.
static GATHER_LOCAL: [std::sync::atomic::AtomicU64; 8] = [const { std::sync::atomic::AtomicU64::new(0) }; 8];

/// The flagged counts a site keeps ([`GatherSizes`]).
const GATHER_WINDOW: usize = 8;
/// The landings of any site kept, for sites with none of their own.
const GATHER_RECENT: usize = 32;
/// Sites kept before they are all dropped.
const GATHER_SITES: usize = 1024;

/// A plan's site for [`GatherSizes`]: its compared ranges in order, each as
/// (copy, pieces). Not where in the copy a range starts: ranges that move
/// from frame to frame (rings, streamed buffers) keep their site. Two
/// plans sharing a site share an estimate, which costs copies or fetches,
/// never correctness.
fn gather_site(ranges: impl Iterator<Item = (u64, u32)>) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    let mut n = 0u32;
    for r in ranges {
        r.hash(&mut h);
        n += 1;
    }
    n.hash(&mut h);
    h.finish()
}

/// Slots to copy for at most `m` flagged results: a margin over the most
/// seen, as a slot too few costs a fetch, its list and a wait behind later
/// flights (about 20 ms, cardC), and a slot too many about 6.5 us of copy
/// (65,600 bytes at 10 GB/s).
fn gather_margin(m: u32) -> u32 {
    (u64::from(m) + u64::from(m / 4) + 16).next_multiple_of(8).min(u64::from(u32::MAX & !7)) as u32
}

/// Where a plan's copied slot count came from ([`GatherSizes::cap`]).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum GatherEstimate {
    /// `VICTORY_CARD_GATHER_LOCAL_SLOTS`.
    Fixed,
    /// The site's own landings.
    Site,
    /// Recent landings of any site.
    Recent,
    /// Nothing landed yet: every slot the plan could fill.
    Bound,
}

/// The flagged counts of a site's last landings ([`GatherSizes`]).
#[derive(Clone, Default, Debug)]
struct GatherSite {
    last: [u32; GATHER_WINDOW],
    filled: usize,
    next: usize,
}

/// How many slots a plan's check list copies ([`GatherLocal::Copy`]): from
/// the flagged counts of the last landings at the plan's site
/// ([`gather_site`]). The counts are exact whatever was copied (the
/// compare flags every piece; the CPU ranks them all), so a site whose
/// count rose past its copy learns it at its next landing.
#[derive(Default, Debug)]
struct GatherSizes {
    sites: std::collections::HashMap<u64, GatherSite>,
    recent: std::collections::VecDeque<u32>,
    /// Times the sites were dropped for being too many.
    clears: u64,
}

impl GatherSizes {
    /// The slots to copy for a plan at `site` whose ranks are below `bound`
    /// (its compared results, at most [`GATHER_SLOTS`]):
    /// - `fixed`: that, at most `bound`;
    /// - a site with landings: [`gather_margin`] of their most, or 0 once
    ///   [`GATHER_WINDOW`] of them flagged nothing;
    /// - else the margin of the most of the last [`GATHER_RECENT`] landings
    ///   of any site, or `bound` before any landed.
    ///
    /// Never above `bound`.
    fn cap(&self, site: u64, bound: u32, fixed: Option<u32>) -> (u32, GatherEstimate) {
        let bound = bound.min(GATHER_SLOTS);
        if let Some(n) = fixed {
            return (n.min(bound), GatherEstimate::Fixed);
        }
        if let Some(s) = self.sites.get(&site).filter(|s| s.filled > 0) {
            let most = s.last[..s.filled].iter().copied().max().unwrap_or(0);
            let cap = if most == 0 && s.filled == GATHER_WINDOW { 0 } else { gather_margin(most) };
            return (cap.min(bound), GatherEstimate::Site);
        }
        match self.recent.iter().copied().max() {
            Some(most) => (gather_margin(most).min(bound), GatherEstimate::Recent),
            None => (bound, GatherEstimate::Bound),
        }
    }

    /// A plan at `site` landed with `flagged` flagged results.
    fn landed(&mut self, site: u64, flagged: u32) {
        if self.sites.len() >= GATHER_SITES && !self.sites.contains_key(&site) {
            self.sites.clear();
            self.clears += 1;
        }
        let s = self.sites.entry(site).or_default();
        s.last[s.next] = flagged;
        s.next = (s.next + 1) % GATHER_WINDOW;
        s.filled = (s.filled + 1).min(GATHER_WINDOW);
        if self.recent.len() == GATHER_RECENT {
            self.recent.pop_front();
        }
        self.recent.push_back(flagged);
    }
}

/// [`GatherSizes`] of every plan, apart from [`CARD_WORK`] so the relay's
/// thread updates it without taking that lock again (taken after
/// [`CARD_WORK`] where both are held, never before).
static GATHER_SIZES: std::sync::LazyLock<Mutex<GatherSizes>> = std::sync::LazyLock::new(|| Mutex::new(GatherSizes::default()));

/// Of a plan's `flagged` results with `slots` slots copied: (ranked within
/// them: gathered; ranked past them but within [`GATHER_SLOTS`]; ranked
/// past [`GATHER_SLOTS`]). With `slots` = [`GATHER_SLOTS`] the middle one is
/// 0, as without [`card_gather_local`].
fn gather_split(flagged: u32, slots: u32) -> (u32, u32, u32) {
    let slots = slots.min(GATHER_SLOTS);
    let gathered = flagged.min(slots);
    (gathered, flagged.min(GATHER_SLOTS) - gathered, flagged.saturating_sub(GATHER_SLOTS))
}

/// Gather slot `rank`, if the plan's slots read hold it (`slots`, 0 for
/// none).
fn slot_within(rank: u32, slots: u32) -> Option<u32> {
    (rank < slots).then_some(rank)
}

/// The bytes the check list copies for `slots` slots: from the start of
/// both buffers, every byte of every slot below `slots`.
pub(crate) fn gather_copy_bytes(slots: u32) -> u64 {
    u64::from(slots) * u64::from(victory_shader::emit::ours::CARD_GATHER_SLOT)
}

/// Counts a landed plan's gather ([`GATHER_LOCAL`] 4-7) and feeds its site's
/// estimate, with [`card_gather_local`]: `flagged` its flagged results (the
/// rank after the last), `read` whether its slots were read (else it was
/// older than the notes kept and fetched everything: only the estimate
/// learns from it).
fn gather_landed(sizes: &mut GatherSizes, site: u64, flagged: u32, copied: u32, read: bool) {
    sizes.landed(site, flagged);
    if read {
        let (gathered, past, _) = gather_split(flagged, copied);
        GATHER_LOCAL[4].fetch_add(u64::from(copied), Ordering::Relaxed);
        GATHER_LOCAL[5].fetch_add(u64::from(gathered), Ordering::Relaxed);
        GATHER_LOCAL[6].fetch_add(u64::from(past), Ordering::Relaxed);
        GATHER_LOCAL[7].fetch_add(u64::from(past > 0), Ordering::Relaxed);
    }
}

/// The gather slot of each of a plan's results (from its first dword on,
/// `differs` being the compare's results): the rank of a flagged one among
/// the plan's flagged ones before it, as the gather counts them
/// (`victory_shader::emit::ours::card_gather_cs`); `u32::MAX` for one
/// not flagged.
fn gather_ranks(plan: &CardPlan, differs: &[u32]) -> Vec<u32> {
    let end = plan.ranges.iter().filter(|r| r.compared).map(|r| r.at + r.span.pieces).max().unwrap_or(plan.base);
    ranks_of(differs.get(plan.base as usize..end as usize).unwrap_or(&[]))
}

/// [`gather_ranks`] of a plan's results alone. Pure, for testing.
fn ranks_of(results: &[u32]) -> Vec<u32> {
    let mut rank = 0;
    results
        .iter()
        .map(|&d| {
            if d == 0 {
                u32::MAX
            } else {
                rank += 1;
                rank - 1
            }
        })
        .collect()
}

/// The slot of a plan's gather buffer where piece `p` of range `r` lies, if
/// the gather copied it there: the range was compared, the piece flagged,
/// and its rank ([`gather_ranks`]) has a slot the plan reads
/// (`plan.gather_slots`).
fn gather_slot(plan: &CardPlan, ranks: &[u32], r: &CardRange, p: u32) -> Option<u32> {
    plan.gathered.as_ref()?;
    if !r.compared {
        return None;
    }
    let slot = *ranks.get((r.at.checked_sub(plan.base)? + p) as usize)?;
    slot_within(slot, plan.gather_slots)
}

/// The offset in a gather slot of byte `lo` of the copy, for piece `piece`
/// of a copy whose start lies `skew` bytes into its piece 0: the gather
/// copies the piece from its first byte rounded down to 16, as the
/// compare reads it (`victory_shader::emit::ours::card_gather_cs`).
pub(crate) fn gather_offset(piece: u32, skew: u32, lo: usize) -> usize {
    let first = piece.wrapping_mul(65536);
    let first = if first > skew { first - skew } else { 0 };
    lo - (first & !15) as usize
}

/// One piece of submission-time work, in recorded order.
enum Step {
    /// A copy into title memory (destination, source, bytes): the title's
    /// buffer copies, which later refreshes must see.
    Copy(usize, usize, usize),
    /// A copy of title memory into the list's own upload memory
    /// (destination, source, bytes, and where it was recorded: a
    /// `FILL_` place).
    Fill(usize, usize, usize, u8),
    /// A copy of title memory into the list's own memory (`dst`, mapped;
    /// `buffer` at `offset`) from a range of `shadow`, a copy in the
    /// card's memory ([`settle_order`]): at submission, from the card's
    /// side when only `shadow`'s own flights in the air may write the
    /// bytes (the title's changed bytes go up first, in the same list:
    /// `Shadow::stage_exact`, `Host::card_before`), else as a `Fill`.
    CardFill {
        dst: usize,
        buffer: ID3D12Resource,
        offset: u64,
        shadow: std::sync::Arc<crate::shadow::Shadow>,
        src: usize,
        len: usize,
    },
    /// With [`order_copy_fills`]: a `Fill` (`dst` mapped, from title memory
    /// `src`, `len` bytes, recorded at `site`, a `FILL_` place) into memory
    /// the card can copy into (`buffer` at `offset`), for a range that lies
    /// in a title buffer copy's destination ([`copy_fill_wanted`]): at
    /// submission, on the card when a card copy holds its bytes
    /// (`Batch::copy_fill`), else as a `Fill`.
    CopyFill {
        dst: usize,
        buffer: ID3D12Resource,
        offset: u64,
        src: usize,
        len: usize,
        site: u8,
    },
    /// Brings a range (address, bytes) of a buffer's host copy up to date:
    /// once per submission, whichever lists ask, until a `Copy` or `Run`
    /// intervenes.
    Refresh(std::sync::Arc<crate::shadow::Shadow>, usize, usize),
    /// Work that may write title memory.
    Run(Box<dyn Fn() + Send>),
    /// Work that writes host memory only.
    Host(Box<dyn Fn() + Send>),
    /// Shaders write a range (address, bytes) of a buffer's host copy.
    GpuWrite(std::sync::Arc<crate::shadow::Shadow>, usize, usize),
    /// Brings a texture's staging buffer up to date: once per submission,
    /// whichever lists sample it, until a `Copy` or `Run` intervenes.
    Texture(std::sync::Arc<crate::texture::Staging>),
}

/// What a list does on the CPU when it is submitted: copies between host
/// memory regions (title buffers, upload buffers and buffer copies), and
/// the upload buffers its GPU commands read, kept until the list is reset.
#[derive(Default)]
struct Deferred {
    /// Destination, source, bytes.
    copies: Vec<Step>,
    preskin: Vec<crate::preskin::Dispatch>,
    uploads: Vec<ID3D12Resource>,
    /// The bytes of `uploads` (counted in [`ALIVE`] while they are held).
    upload_bytes: u64,
    /// Host objects the list's commands name (pipelines, root signatures,
    /// descriptor heaps): the title may release its objects before it
    /// submits the list.
    kept: Vec<windows::core::IUnknown>,
    /// Buffer ranges refreshed since the last title copy (host copy,
    /// address, bytes): refreshing them again would find the same bytes.
    refreshed: std::collections::HashSet<(usize, usize, usize)>,
    /// Ranges shaders write declared since the last title copy or step
    /// that writes title memory (host copy, address, bytes), with
    /// [`declare_once`].
    gpu_written: std::collections::HashSet<(usize, usize, usize)>,
    /// With [`order_copy_fills`]: the [`Step::CopyFill`]s recorded since
    /// the last title copy or step that may write title memory, by title
    /// memory (address, bytes), each with the GPU address and CPU pointer of its
    /// memory ([`HostList::copy_filled`]).
    copy_filled: std::collections::HashMap<(usize, usize), (u64, usize)>,
    /// Textures whose contents the list brings up to date.
    textures: std::collections::HashSet<usize>,
    /// Title memory by address (`crate::memory::ready`): how many of the
    /// numbered copies (from the first) the list declared written since
    /// the reset ([`HostList::memory_declare`]).
    memory_declared: usize,
    /// The texture last copied into each aliased view's texture in the list
    /// (`crate::texture::alias`, with `VICTORY_ALIAS_SOURCE`), both by their
    /// host resources.
    alias_sources: std::collections::HashMap<usize, usize>,
    /// Bottom-of-pipe writes, done once the list has run: address, what,
    /// bytes.
    writes: Vec<(usize, crate::queue::Written, usize)>,
    /// Textures read back (texture to buffer copies), done once the list
    /// has run: the host buffer the list copies the texels into, the title
    /// memory they go to, the bytes of a row, the rows, the title's row
    /// pitch.
    backs: Vec<(ID3D12Resource, usize, [usize; 3])>,
    /// Whether a step zeroes the indirect-work budget.
    budget_zeroed: bool,
    /// The indirect scratch buffer an execution left in `INDIRECT_ARGUMENT`
    /// (`crate::indirect::done`): the next clamp moves it on from there.
    indirect_left: Option<ID3D12Resource>,
    /// Whether the list has recorded a wait for every earlier shader write
    /// since the last command of it that may write buffers (false from its
    /// start: what lists before it wrote is not known to be waited for).
    /// The indirect clamp leaves out its own wait then
    /// (`crate::indirect`, [`HostList::writes_waited_for`]).
    writes_waited: bool,
    /// Whether a command of the list that may write buffers has been
    /// recorded since it opened ([`HostList::may_write_buffers`]): records
    /// read after it are not clamped ahead ([`HostList::clamp_ahead`]).
    buffers_written: bool,
    /// The runs of records the list's prelude clamps, in the order of
    /// their slots (`crate::indirect::clamp_ahead`).
    ahead: Vec<crate::indirect::AheadRun>,
    /// Which recording these steps are ([`HostList::recording`]).
    recording: Recording,
    /// `VICTORY_GPU_FILLED` (`crate::filled`): uploads from title memory
    /// its prelude makes, less what is GPU-filled when it is submitted
    /// ([`HostList::prelude_upload`]).
    prelude_uploads: Vec<crate::texture::PreludeUpload>,
    /// The same: the subresources of textures the title fills that the
    /// list's copies write, by title resource, GPU-filled once the list is
    /// submitted ([`HostList::commit_fills`]).
    gpu_fills: std::collections::HashMap<usize, crate::filled::Subs>,
    /// The same: textures found GPU-filled when an upload was asked for
    /// (counted once per list).
    filled_asked: std::collections::HashSet<usize>,
    /// `VICTORY_HOST_RT=probes`: the spliced tracer's top levels its
    /// prelude fills at each submission ([`HostList::host_rt_fill`]).
    host_rt_fills: Vec<crate::host_rt::Fill>,
    /// `VICTORY_HOST_RT_GEORECORD=1`: the stand-in records beside those
    /// top levels, filled there too ([`HostList::host_rt_record`]).
    host_rt_records: Vec<crate::host_rt::RecordFill>,
    /// `VICTORY_HOST_RT_REBUILD`: clones setting bottom levels aside
    /// (dest, source), which the list's prelude runs at its first
    /// submission only ([`HostList::host_rt_aside`]).
    host_rt_asides: Vec<(u64, u64)>,
    /// `VICTORY_UPLOADS_AHEAD`: its prelude uploads ran in the prelude
    /// ahead of its submission's first list (`HostList::uploads_ahead`):
    /// its own prelude leaves them out.
    uploads_ahead: bool,
    /// `VICTORY_PED_WATCH` (`crate::ped_watch`): the slots its watched draws
    /// pick textures from.
    #[cfg(feature = "diagnostics")]
    ped_slots: Vec<crate::ped_watch::Noted>,
    /// The same: the textures it uploads (title resource, host copy), to
    /// mark the copies uploaded when it is submitted.
    #[cfg(feature = "diagnostics")]
    watched_uploads: Vec<(usize, std::sync::Weak<crate::resource::HostTexture>)>,
}

/// A number no other recording of a host list has: new with each
/// [`Deferred`] (a new host list, each reset), and gone with the steps
/// when they go. A title list's slot can hold another host list while its
/// own is still waiting to be submitted (`crate::list::detach`, `cut`), so
/// the host list's address does not tell its recordings apart.
struct Recording(u64);

impl Default for Recording {
    fn default() -> Recording {
        // 0 is no recording.
        static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
        Recording(NEXT.fetch_add(1, Ordering::Relaxed))
    }
}

/// A reset's new steps are a new recording, and steps moved elsewhere
/// (a host list detached from its title list) keep theirs.
#[test]
fn each_deferred_is_its_own_recording() {
    let mut deferred = Deferred::default();
    let first = deferred.recording.0;
    assert_ne!(first, 0);
    let moved = std::mem::take(&mut deferred);
    assert_eq!(moved.recording.0, first);
    assert_ne!(deferred.recording.0, first);
    assert_ne!(deferred.recording.0, 0);
    let again = deferred.recording.0;
    deferred = Deferred::default();
    assert!(![first, again, 0].contains(&deferred.recording.0));
}

impl Deferred {
    /// Holds `buffer` (`size` bytes of upload memory) until the list is
    /// reset.
    fn hold_upload(&mut self, buffer: ID3D12Resource, size: u64) {
        ALIVE[6].fetch_add(1, Ordering::Relaxed);
        ALIVE[7].fetch_add(size, Ordering::Relaxed);
        self.upload_bytes += size;
        self.uploads.push(buffer);
    }
}

impl Drop for Deferred {
    fn drop(&mut self) {
        ALIVE[6].fetch_sub(self.uploads.len() as u64, Ordering::Relaxed);
        ALIVE[7].fetch_sub(self.upload_bytes, Ordering::Relaxed);
    }
}

/// Whether a queue's submissions go to the card without a wait for each
/// (`VICTORY_LATE_WAIT=1`; off by default, and off in the timing run, which
/// waits for every list on its own).
///
/// Every submission was prepared, sent, waited for and copied back before
/// the next one was looked at, so the card stood idle while we prepared
/// and we stood idle while it ran: in run 86 a frame of 446 ms is 134 ms of
/// preparing, 194 ms of waiting and 78 ms of copying back, one after the
/// other, on the one thread that submits.
///
/// With the switch a queue's submission is sent and joins a line of
/// "flights" ([`Flight`]); the thread goes on to the next one while the
/// card runs. The flights are settled together ([`Host::settle`]: one wait
/// for the card, what their shaders wrote copied back once per byte, then
/// their bottom-of-pipe writes and the fence signals behind them, in
/// order) at the next point where the title, or our own preparing, can
/// observe what they do. Those points, exactly:
///
/// 1. a synchronous submission of ours ([`Host::execute`]): a present, a
///    read-back or map of a texture, a clear or upload run at once;
/// 2. the next submission reads title memory that a flight's shaders may
///    write: a title buffer copy, a fill of upload memory, a texture's
///    memory, any step that runs code of ours on title memory
///    ([`late_blocked`]);
/// 3. the next submission refreshes a range of a host copy that a flight's
///    shaders may write, and the title wrote a page of it since it was last
///    copied ([`stale_under_flights`]): the refresh leaves such a range
///    alone until the flight's writes are back, as it always did within a
///    submission;
/// 4. a queue stands at a wait for a memory value that no flight's
///    bottom-of-pipe write is known to satisfy, at an address a flight may
///    write ([`late_met`]);
/// 5. the title blocks on a fence without an event;
/// 6. the card has run every flight (a thread of ours waits for that:
///    [`late_helper`]), or the flights hold [`late_most`] host lists.
///
/// What the title is told (bottom-of-pipe writes, fence values) is told
/// when the card has really run the work, later than before and never
/// earlier; a fence signalled on a queue while flights are in the air is
/// set behind them. A wait for a memory value that a flight's
/// bottom-of-pipe write satisfies counts as met: the waiting part goes to
/// the card behind that flight, which is the order the wait asks for.
///
/// What it assumes beyond today: memory the title rewrites between two of
/// its submissions, without waiting for the first, may be seen by the
/// first's shaders (as on the console, where the card reads title memory
/// when it runs, not when the list is submitted).
pub(crate) fn late() -> bool {
    late_stage() > 0
}

/// `VICTORY_LATE_WAIT`: 0 (off), 1, or 2 ([`late_exact`]).
fn late_stage() -> u8 {
    static STAGE: OnceLock<u8> = OnceLock::new();
    *STAGE.get_or_init(|| {
        if std::env::var_os("VICTORY_GPU_TIMING").is_some() {
            return 0;
        }
        match std::env::var("VICTORY_LATE_WAIT").as_deref() {
            Ok("1") => 1,
            Ok("2") => 2,
            Ok("3") => 3,
            // The relay alone: on top of stage 3.
            Err(_) if crate::shadow::relay() => 3,
            _ => 0,
        }
    })
}

/// Stage 2 of [`late`] (`VICTORY_LATE_WAIT=2`) allows the ordered-copy
/// optimizations and the optional [`merge_under_writes`] path.
/// With the merge on, where the title wrote a page that lies in a range a
/// flight's shaders may write, the bytes the title changed are found (the
/// page as it is now against what the copy held when the flight was
/// prepared) and put into the copy, and only those: what the flight's
/// shaders write beside them stays (`Shadow::merge_under_writes`). The
/// flights are settled for it only where that cannot be done: memory that
/// is not write-watched, or a copy in the card's memory with more changed
/// runs than a submission should send up one by one.
///
/// In run 92 (stage 1) this point settled the flights five times a frame
/// of twelve, each time with the card's work still to wait for: 172 ms a
/// frame of waiting were left of 200.
///
/// With the merge, a byte both the title and a flight's
/// shader wrote is the title's if the shader wrote it first, the shader's
/// if it wrote it afterwards; settled first it was always the shader's.
/// The title writing a byte a shader of its own is writing is a race on
/// the console too.
fn late_exact() -> bool {
    late_stage() > 1
}

/// Comparing title bytes against a CPU mirror while GPU writes are pending
/// can stage an older value over a newer GPU result. Wait for the writes
/// before refreshing changed ranges. `VICTORY_MERGE_UNDER_WRITES=1`
/// restores the speculative merge for comparisons.
fn merge_under_writes() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_MERGE_UNDER_WRITES").is_some_and(|v| v == "1"))
}

/// Stage 3 of [`late`] (`VICTORY_LATE_WAIT=3`: stage 2, and the present is
/// no longer a point where flights are settled). The copy to the back
/// buffer is sent as a flight of its own (`Host::execute_own`, a list of
/// its own for each present in the air) and the swap chain is told to
/// present behind it; the queue's call returns, and the card finishes the
/// frame while the title records the next one. What the title is told
/// about the frame (bottom-of-pipe writes, fences) is told when the card
/// has run it, by the settling thread.
///
/// What is left out with it: the look whether the presented frame is black
/// (diagnostics; it reads the frame back at once). A frame that is saved
/// or listed is presented the old way. Once every second and a half a
/// submission settles the flights all the same, for the sweep that lets
/// idle host objects go (it needs nothing in the air).
pub(crate) fn late_free_present() -> bool {
    late_stage() > 2
}

/// The relay's first stage (`VICTORY_RELAY=1`; off by default; it turns
/// [`late`] on at stage 3 unless `VICTORY_LATE_WAIT` says another stage,
/// and is off with it, in the timing run and with kept snapshots).
///
/// With [`late`] alone every settle does three things on the thread that
/// holds the submission lock: it waits for everything in the air, copies
/// back with the card standing, and only then goes on preparing. The frame
/// stays a relay: the card works about 242 ms of it and one thread
/// prepares, waits and copies back for about 220.
///
/// With the switch a thread of its own ([`relay_worker`]) lands flights as
/// soon as the card has run them, in the order they were sent and without
/// the submission lock: it fetches and merges what their shaders wrote to
/// copies in the card's memory, compares and merges the other copies,
/// frees the flights' ranges, and then does their read-backs, their
/// bottom-of-pipe writes and the fence signals behind them, in the line's
/// order. The submitting thread meanwhile prepares and sends the next
/// submissions. [`Host::settle`] no longer settles anything: it waits until
/// that thread has landed everything in the air, at the same points as
/// before (the list in [`late`]), so whoever can observe title memory, a
/// fence or a present still does so only after the flights before it are
/// merged.
///
/// What makes that safe is in `crate::shadow::relay` (ranges counted per
/// flight; a merge that never stores into memory the card may be writing;
/// sends to card copies numbered) and here: flights land in the order of
/// [`LINE`] by one thread, so a later flight's results never reach title
/// memory before an earlier flight's; the compare on the card stores the
/// hash it made, so each flight's compare flags exactly what changed since
/// the compare before it, however late the pieces are fetched; the fetch
/// goes to the queue under [`QUEUE_ORDER`], which says which sends of
/// title bytes the card had received when it ran.
pub(crate) fn relay() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| late_stage() > 0 && crate::shadow::relay())
}

/// The relay's second stage (`VICTORY_RELAY=2`): a submission that reads
/// title memory a flight's shaders may write (a title buffer copy, a fill
/// of upload memory, a texture) waits only until the flights that declared
/// that memory have landed, not for everything in the air; and at
/// [`late_most`] lists in the air it waits until there are fewer. At `1`
/// both wait for everything.
fn relay_exact() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    // Stage 2 unless `VICTORY_RELAY=1` asks for the first one (the default
    // since the walls of the first room were found drawn in every run with
    // this set and in fewer than half without it).
    *ON.get_or_init(|| relay() && std::env::var_os("VICTORY_RELAY").is_none_or(|v| v == "2"))
}

/// Where a fill of upload memory was recorded ([`Step::Fill`]): a root
/// constant buffer, a constant buffer in a table, the source of a buffer
/// to texture copy.
pub(crate) const FILL_ROOT: u8 = 0;
pub(crate) const FILL_TABLE: u8 = 1;
pub(crate) const FILL_TEXTURE: u8 = 2;

/// `VICTORY_SETTLE_ORDER` as asked: unset, `0` or anything else 0 (off);
/// `1` the first three bits (7, as before the later ones were made);
/// else words joined by commas, each a bit: `fills` 1, `stale` 2,
/// `copies` 4, `card_copies` 8, `aliased` 32, `copy_fills` 64, `chains`
/// 128, `holders` 256 (`fills,copies` is 5; 16 is left for
/// agent/settle2's masked merge). A word it does not know makes the whole
/// 0.
fn parse_settle_order(asked: Option<&str>) -> u16 {
    let Some(asked) = asked.map(str::trim) else {
        return 0;
    };
    if asked == "1" {
        return 7;
    }
    let mut bits = 0;
    for word in asked.split(',').map(str::trim) {
        bits |= match word {
            "fills" => 1,
            "stale" => 2,
            "copies" => 4,
            "card_copies" => 8,
            "aliased" => 32,
            "copy_fills" => 64,
            "chains" => 128,
            "holders" => 256,
            _ => return 0,
        };
    }
    bits
}

/// What a submission puts on the queue, in order, instead of settling the
/// flights in the air (`VICTORY_SETTLE_ORDER=1`; off by default; `fills`,
/// `stale` or `copies`, joined by commas, for some of its three parts
/// alone, [`parse_settle_order`]). Needs [`relay_exact`],
/// [`late_exact`] and copies in the card's memory (`crate::shadow::cards`);
/// without them it says so once and stays off.
///
/// In run m38 the submitting thread waited 54 ms a frame for the card in
/// settles for two reasons, both about copies in the card's memory whose
/// flights declare big ranges and write little of them: a fill of upload
/// memory from the world's 182 MB heap (31 ms), and title memory changed
/// under shader writes in five ranges of 8-25 MB (25 ms).
///
/// Bit 1 (fills): a fill of upload memory from a copy in the card's memory
/// that only its own flights may be writing is a copy on the card, from
/// the copy's card side to the list's memory ([`Step::CardFill`]), in the
/// list that sends the copies' changed bytes up ahead of the submission's
/// lists (`Host::card_before`). That list goes to the queue behind every
/// flight before it, so the copy reads what their shaders wrote; the bytes
/// the title's CPU changed since the copy last took them are found by
/// exact compare and go up first (`Shadow::stage_exact`), numbered as the
/// other sends, so that the landing of a flight leaves them alone.
///
/// Bit 2 (stale): where `Shadow::merge_under_writes` had to settle because
/// the journal could not say what the title wrote (memory not
/// write-watched, a range not asked about), a copy in the card's memory is
/// compared byte for byte the same way, where only its own flights
/// declared the bytes; and up to [`order_runs`] changed runs go up a
/// submission (512 before). A settle still due for such a span waits only
/// until the flights of that copy that declared it have landed
/// ([`Host::settle_stale`]), not for everything in the air.
///
/// Bit 4 (copies): a title buffer copy into bytes that only the flights
/// of the copy in the card's memory holding them may write is done at
/// its step as before, and all of its bytes go up to the card's side as
/// one numbered send, behind the flights on the queue
/// (`Shadow::copy_in_order`): on the card they end over the flights'
/// writes, and the landing leaves them alone. Run so41c (fills and stale
/// on) still waited 20-27 ms a frame for one such copy into the 182 MB
/// heap per frame, once its fills were on the card. A copy that reads
/// what flights may write still waits (counted, as are the other
/// reasons a copy waits), unless bit 8 does it on the card.
///
/// Bit 8 (`card_copies`, not part of `1`): [`order_card_copies`].
///
/// Bit 32 (`aliased`, not part of `1`; with `card_copies` only):
/// [`order_aliased`].
///
/// Bit 64 (`copy_fills`, not part of `1`; with `card_copies` only):
/// [`order_copy_fills`].
///
/// Bit 128 (`chains`, not part of `1`; with `card_copies` only):
/// [`order_chains`].
///
/// Bit 256 (`holders`, not part of `1`; with `card_copies` and `aliased`
/// only): [`order_holders`].
///
/// What differs from settling: a byte the title's CPU wrote while a flight
/// that writes it was in the air, with no fence between, ends as the CPU's
/// value (settled, it was the shader's): the same race as with
/// [`late_exact`], and one on the console too.
pub(crate) fn settle_order() -> u16 {
    static ORDER: OnceLock<u16> = OnceLock::new();
    *ORDER.get_or_init(|| {
        let asked = parse_settle_order(std::env::var("VICTORY_SETTLE_ORDER").ok().as_deref());
        if asked == 0 {
            return 0;
        }
        if !(relay() && relay_exact() && crate::shadow::cards() && late_exact()) {
            tracing::warn!(
                "VICTORY_SETTLE_ORDER needs the relay at stage 2 (VICTORY_RELAY), copies in the card's memory \
                 (VICTORY_CARD_BUFFERS) and VICTORY_LATE_WAIT 2 or more: it stays off"
            );
            return 0;
        }
        tracing::info!(
            fills = asked & 1 != 0,
            stale = asked & 2 != 0,
            copies = asked & 4 != 0,
            card_copies = asked & 8 != 0,
            aliased = asked & 32 != 0,
            copy_fills = asked & 64 != 0,
            chains = asked & 128 != 0,
            holders = asked & 256 != 0,
            runs = order_runs(),
            compare_mb = order_compare_bytes() >> 20,
            card_copy_mb = order_card_copy_bytes() >> 20,
            "what submissions read of copies in the card's memory is put on the queue in order instead of settling \
             (VICTORY_SETTLE_ORDER)"
        );
        if asked & 40 == 32 {
            tracing::warn!("VICTORY_SETTLE_ORDER: aliased acts only with card_copies: it does nothing here");
        }
        if asked & 72 == 64 {
            tracing::warn!("VICTORY_SETTLE_ORDER: copy_fills acts only with card_copies: it does nothing here");
        }
        if asked & 136 == 128 {
            tracing::warn!("VICTORY_SETTLE_ORDER: chains acts only with card_copies: it does nothing here");
        }
        if asked & 296 != 296 && asked & 256 != 0 {
            tracing::warn!(
                "VICTORY_SETTLE_ORDER: holders acts only with card_copies and aliased: it does nothing here"
            );
        }
        asked
    })
}

/// [`settle_order`]'s card copies bit (8): a title buffer copy whose
/// source is in a copy in the card's memory that flights in the air may
/// write is done on the card, in order with them ([`Batch::card_copy`]),
/// instead of waiting for them.
///
/// The copy becomes a write of the submission's own into the
/// destination's host copy: its source's changed title bytes go up first
/// (`Shadow::stage_exact`, as for a fill on the card), the destination's
/// host copy is brought up to date and declared written
/// (`Shadow::update`, `Shadow::writing`), and `Host::card_before` records
/// the copy, card side to destination, in a list of its own on the queue
/// behind the list that sends the copies' changed bytes up and hashes
/// them, ahead of the submission's lists. Its bytes reach title memory
/// as a shader's would: through the landing of the submission's flight
/// (the compare and merge of a copy in the card's memory, the snapshot
/// merge of one in the PC's), before its bottom-of-pipe writes and fence
/// signals. Until then the destination is in the line as written by that
/// flight, so later reads of it wait or are ordered on the card.
///
/// In runs so41c and so44b one such copy a frame (20 KiB out of the
/// world's 182 MB heap) made every submission behind it wait 20-25 ms
/// for the flights that may write the heap.
pub(crate) fn order_card_copies() -> bool {
    settle_order() & 8 != 0
}

/// [`settle_order`]'s aliased bit (32, with the card copies bit): a title
/// buffer copy done on the card ([`order_card_copies`]) whose destination
/// other host copies hold too is no longer refused for that alone
/// ([`alias_rule`]).
///
/// The copy still writes one host copy, the destination's
/// (`crate::shadow::copy_target`), declared written by the submission's
/// flight; the others keep title memory's bytes there, which are older
/// than the copy until the flight lands and its merge puts the copy's
/// bytes into title memory (and tells the write watch, so their next
/// refresh takes them). So: refused when another host copy of the
/// destination is refreshed by the same submission (it would take the
/// old bytes to its shaders), or is title memory in place (its shaders
/// read the old bytes with no refresh at all); and while the flight is in
/// the air a later submission that refreshes another host copy over the
/// destination waits for that landing ([`Line::copied`], `Read::Refresh`
/// in [`blocked_reads`]), as with the bit off where no such copy existed
/// when the copy was taken. (The rule is the one the Kemerd fork's card
/// steps use for such copies, re-typed; its copy through a buffer of its
/// own in between is not needed here: the source and the destination are
/// always two buffers, `Batch::card_copy` and `Host::card_before` refuse
/// one buffer as both, and no card copy of a submission reads what
/// another writes, [`copy_alone`].)
///
/// Run so45d (all bits of agent/settle2): the one heap copy a frame that
/// still settled (20-25 ms) was refused as aliased every frame.
fn order_aliased() -> bool {
    settle_order() & 40 == 40
}

/// [`settle_order`]'s copy fills bit (64, with the card copies bit): the
/// fills of upload memory that read a card copy's destination are taken on
/// the card too, so that they no longer keep the copy on the CPU.
///
/// Run cand1 (`fills,card_copies,aliased`): the one copy a frame that still
/// settled (28.8 ms a frame, "destination touched 1.0") was 3,424 bytes from
/// the 182 MB heap (0x1925260, which the flights declare written) into
/// 0xb8fede180, the frame's constant buffer that some 1,300 draws of the
/// frame read through their descriptor tables ("Cbv s0+1464:
/// Constant(0xb8fede180, 3424)" in the frame listings). Each such read is a
/// fill of upload memory (`FILL_TABLE`) recorded behind the copy in the same
/// submission: [`copy_alone`] counts their sources as touching the
/// destination, rightly, since on the CPU they read title memory, which a
/// copy on the card writes only at the landing. The submission then waited
/// for the flights over the copy's source, and its other card copies (the
/// five a frame the aliased rule took among them) found them landed at
/// their step and were plain copies: none done on the card.
///
/// With the bit, a fill of a range that lies whole in the destination of a
/// title buffer copy looked at for the card before ([`copy_fill_wanted`]) is
/// recorded in memory the card can copy into ([`Step::CopyFill`],
/// `HostList::ordered_scratch`). At its step: after a copy of the same
/// submission done on the card whose destination holds it whole, it is
/// copied on the card from that copy's source, where the card copy takes
/// those bytes, in the same place in the queue ([`copy_fill_source`]); in a
/// later submission, while that destination is in the air and only its
/// host copy's flights declared those bytes, from that copy's buffer behind
/// them ([`copied_holder`]), as a fill on the card is from its copy;
/// otherwise as a fill of upload memory. A fill on the card
/// ([`Step::CardFill`], already in such memory) after such a card copy is
/// taken from the copy's source the same way. And a fill touches a card
/// copy's destination only if it reads bytes the copy writes after the
/// copy and is not one of those two lying whole in it ([`fill_touches`]):
/// one before the copy reads title memory on the CPU, the bytes from before
/// the copy, on either way.
///
/// Not changed without the bit: no fill is recorded as a copy fill, a
/// card copy candidate's fills are looked at as before, no new line.
fn order_copy_fills() -> bool {
    settle_order() & 72 == 72
}

/// [`settle_order`]'s chains bit (128, with the card copies bit): a title
/// buffer copy that may be done on the card ([`Cand`]) whose destination
/// flights in the air declared only as destinations of earlier card copies
/// into the same host copy ([`Line::copied`]: the previous frame's copy, or
/// an earlier submission's, into the same buffer) no longer waits for their
/// landing ([`chained`]). The card runs the queue in order: the new copy
/// writes `d` behind the earlier ones, as on the CPU it writes behind them.
/// The destination stays declared by every flight that wrote it, and each
/// landing merges by difference against the copy's CPU side or snapshot,
/// which the merge itself keeps current (`Shadow::card_merge_relay`,
/// `Shadow::relay_merge`: nothing is sent up from a landing), as for the
/// shaders of two flights writing the same bytes; the earlier landing may
/// find the later copy's bytes already there (title memory takes them a
/// landing early, while the later flight still declares them), never the
/// other way round, and the last landing leaves what the later copy wrote.
/// The new copy's preparing brings `d` up to date only outside what is
/// declared (`Shadow::update` leaves declared ranges alone) and snapshots
/// only what no flight declared (`Shadow::writing`). A destination that a
/// flight's shader writes or another host copy's flight declared still
/// waits, as before.
///
/// Run st5 (`fills,card_copies,aliased,copy_fills`): 0.6 copies a frame
/// waited with "destination in the air" in frames 802-811, each wait also
/// counted as a read moved onto a card copy's destination in the air (0.7).
///
/// Not changed without the bit: such a copy waits as before; the new
/// counters are counted and said either way.
fn order_chains() -> bool {
    settle_order() & 136 == 136
}

/// Of the flights in the air (`owners`, the line's, and `copied`, its card
/// copy destinations): whether every declaration touching `[from, to)` is
/// a card copy destination (an entry of `copied`), all of one host copy;
/// that copy (`Shadow::id`) if so, `None` if one is not or none touches
/// it. Pure, for testing.
fn card_copies_over(
    owners: &[crate::shadow::Owner],
    copied: &[crate::shadow::Owner],
    from: usize,
    to: usize,
) -> Option<u64> {
    if from >= to {
        return None;
    }
    let mut of = None;
    for o in owners.iter().filter(|o| o.0 < to && from < o.1) {
        if !copied.contains(o) || of.is_some_and(|id| id != o.2) {
            return None;
        }
        of = Some(o.2);
    }
    of
}

/// With [`order_chains`]: whether a card copy into `[from, to)` of host
/// copy `d` (`Shadow::id`, 0 for none) may be recorded behind the flights
/// in the air that declared its destination: only earlier card copies into
/// `d` did ([`card_copies_over`]). Pure, for testing.
fn chained(owners: &[crate::shadow::Owner], copied: &[crate::shadow::Owner], d: u64, from: usize, to: usize) -> bool {
    d != 0 && card_copies_over(owners, copied, from, to) == Some(d)
}

/// [`settle_order`]'s holders bit (256, with the card copies and aliased
/// bits): a title buffer copy done on the card whose destination other
/// host copies hold too ([`order_aliased`]) writes every one of them that
/// can be written, not only the destination's: one more copy on the card
/// per such holder, from the same source bytes, in the same list and
/// queue position as the copy into the destination's copy
/// (`Host::card_before`), over the part of the destination the holder
/// holds; each holder is brought up to date and declared written by the
/// submission's flight there (`Shadow::update`, `Shadow::writing`), as the
/// destination's copy is ([`Batch::card_copy`]). Every holder then has the
/// copy's bytes in card order: a later submission's refresh of a holder
/// goes around them (they are declared) and its shaders read the copy's
/// bytes, as on the CPU they read title memory after the copy, so it no
/// longer waits for the landing ([`refresh_waits`]). The landing merges
/// each holder's range by difference as the destination's, from the same
/// bytes; title memory takes the copy's bytes from whichever merges first.
///
/// What may be written: a holder not in place (one in place refuses the
/// copy, [`alias_rule`]) and write-watched unless it is in the card's
/// memory and the stale bit compares it (as the destination's copy must
/// be: its next refresh under the flight would settle). One that may not
/// is left as with the bit off: its title bytes are older than the copy
/// until the landing, and a refresh of it over them still waits. A holder
/// the submission refreshes over the destination no longer refuses the
/// copy for that alone; it is judged as the destination's copy is
/// ([`read_before`]): refreshed before the copy and not after, its lists
/// would read the copy's result where on the CPU they read the bytes
/// before it. One that may not be written, refreshed over it, still
/// refuses.
///
/// Nothing else may write such bytes on the card until the landing: each
/// holder is merged from what it holds when it is read (a copy in the
/// card's memory by a fetch on the queue, one in the PC's by the landing
/// thread, each any time after the flight ran), so a later write into one
/// of them would leave title memory with one holder's bytes and another
/// holder's reference with the other's, and a later refresh of that one
/// would take title memory's bytes for the title's and put them in under
/// the newer write (`Shadow::merge_under_writes`). So with the bit a
/// shader write over a card copy destination in the air of another host
/// copy waits for its landing ([`Read::Written`], [`shader_write_waits`]:
/// a shader write over the destination's copy alone is as before), and a
/// card copy into a destination in the air is recorded behind the earlier
/// ones only as before, when they wrote the destination's copy alone there
/// ([`chained`]), and only when it writes no holder itself: a holder the
/// earlier ones did not write (one made, or become writable, since) takes
/// title memory from before them as its reference (`Shadow::update`), their
/// landing changes title memory there under the holder's declared range,
/// and a later refresh of the holder, its own entry covering the others'
/// ([`refresh_waits`]), would put their bytes in over this copy's
/// (`Shadow::merge_under_writes`). Such a copy waits for the earlier ones'
/// landing at the first wait (`submission_reads` gives it no chain).
/// shortcut: refused even when no holder part touches the earlier ones'
/// entries, where it would be exact. A fill copied on the card from a card
/// copy destination in the air takes it from the copy whose entry holds it
/// whole ([`copied_holder_any`]): other host copies over it in the air are
/// holders the same card copy wrote.
///
/// Run st6 (`fills,card_copies,aliased,copy_fills,chains` = 233): in its
/// last two windows no copy waited, and the frame still settled 0.3 and
/// 0.8 times a frame (11.8 and 12.2 ms) for title memory read by none of a
/// buffer copy, a fill or a texture; the card copies line's "refreshes
/// that waited for a destination's landing" was 0.3 and 0.8 there (0.0-0.3
/// in the windows before, beside 0.1-0.6 waits of buffer copies, most with
/// their destination touched): the alias guard. The aliased copy
/// said once was 20,480 bytes into 0xb89ca6cd0 (title buffer copy 3184, in
/// the PC's memory) whose other holders were two windows, 0xb89800000+8 MiB
/// (copy 3225, the PC's) and 0xb89c00000+4 MiB (copy 283, the card's); the
/// refresh said once over such a copy was of copy 283, 0xb89ca6a60 to
/// 0xb89d0ff34 (431,316 bytes, the 20,480 of the destination among them).
/// (Which refreshes waited was not said: the line that says the first one
/// is new.)
///
/// Not changed without the bit: nothing else is written, the guard and
/// the chains are as before; the new counters are counted and said either
/// way.
fn order_holders() -> bool {
    settle_order() & 296 == 296
}

/// With [`order_holders`]: as [`copied_holder`], with holders written by
/// the card copies in the air: the copy of the first card copy destination
/// in the air (`copied`) that holds `[src, end)` whole, if every
/// declaration touching it (`owners`) is that copy's or a card copy
/// destination. Over a destination that holders hold too nothing writes
/// on the card until the landing ([`shader_write_waits`], [`chained`]):
/// the copy holds what the title's CPU order gives there. Pure, for
/// testing.
fn copied_holder_any(
    copied: &[crate::shadow::Owner],
    owners: &[crate::shadow::Owner],
    src: usize,
    end: usize,
) -> Option<u64> {
    if src >= end {
        return None;
    }
    let id = copied.iter().find(|&&(a, e, _)| a <= src && end <= e).map(|&(_, _, id)| id)?;
    copied_holder_is(copied, owners, src, end, id).then_some(id)
}

/// With [`order_holders`]: whether a fill of `[src, end)` may be copied on
/// the card from host copy `id`'s buffer ([`copied_holder_any`], for the
/// copy `Batch::copy_fill` finds). Pure, for testing.
fn copied_holder_is(
    copied: &[crate::shadow::Owner],
    owners: &[crate::shadow::Owner],
    src: usize,
    end: usize,
    id: u64,
) -> bool {
    src < end
        && copied.iter().any(|&(a, e, of)| of == id && a <= src && end <= e)
        && owners.iter().filter(|o| o.0 < end && src < o.1).all(|o| o.2 == id || copied.contains(o))
}

/// With [`order_holders`]: of a shader write of host copy `id` over
/// `[from, to)`, the first card copy destination in the air (`copied`) of
/// another copy over it, if any (the bytes it shares with the write): the
/// write waits for its landing ([`order_holders`]). Pure, for testing.
fn shader_write_waits(copied: &[crate::shadow::Owner], id: u64, from: usize, to: usize) -> Option<(usize, usize)> {
    copied.iter().find(|&&(a, e, of)| of != id && a < to && from < e).map(|&(a, e, _)| (a.max(from), e.min(to)))
}

/// The alias guard ([`blocked_reads`]): of a refresh of host copy `id`
/// over `[from, to)`, the first bytes that a card copy destination in the
/// air (`copied`) of another copy holds and the title's bytes there are
/// older than, if any. With `holders` ([`order_holders`]) bytes that a card
/// copy destination in the air of `id` itself covers are not: the copies
/// that wrote the other one wrote `id` too, and the refresh goes around
/// them (declared). Pure, for testing.
fn refresh_waits(
    copied: &[crate::shadow::Owner],
    id: u64,
    from: usize,
    to: usize,
    holders: bool,
) -> Option<(usize, usize)> {
    for &(a, e, of) in copied {
        if of == id || a >= to || from >= e {
            continue;
        }
        let (lo, hi) = (a.max(from), e.min(to));
        if !holders {
            return Some((lo, hi));
        }
        // What `id`'s own entries leave of it.
        let mut own: Vec<(usize, usize)> =
            copied.iter().filter(|&&(b, f, k)| k == id && b < hi && lo < f).map(|&(b, f, _)| (b, f)).collect();
        own.sort_unstable();
        let mut at = lo;
        for (b, f) in own {
            if b > at {
                break;
            }
            at = at.max(f);
        }
        if at < hi {
            return Some((at, hi.min(own_next(copied, id, at, hi))));
        }
    }
    None
}

/// [`refresh_waits`]' end of an uncovered span from `at`: the first start
/// of one of `id`'s entries after it, or `hi`.
fn own_next(copied: &[crate::shadow::Owner], id: u64, at: usize, hi: usize) -> usize {
    copied.iter().filter(|&&(b, _, k)| k == id && at < b && b < hi).map(|&(b, _, _)| b).min().unwrap_or(hi)
}

/// With [`order_copy_fills`]: the destinations (from, to) of title buffer
/// copies that [`card_copy_candidates`] looked at for the card, the
/// [`COPY_FILL_DSTS_MOST`] looked at last ([`note_dst_in`]). Only which
/// memory a fill is recorded in follows from them: a [`Step::CopyFill`]
/// with no card copy to take its bytes from is a fill of upload memory.
///
/// Run st5: the 64 there were (oldest out first, one looked at again kept
/// its place) were full the whole run ("destinations noted 64"), with some
/// 30 copies a frame looked at. A destination every frame's card copy
/// writes, as the frame's constant buffer (0xb8fede180, 3,424 bytes, the
/// copy said once with "destination touched"), then falls out once 64
/// newer ones went in, however often it is looked at; the next frame's
/// fills of it are recorded as fills of upload memory, which refuse the
/// copy (the one said listed three such fills after the copy, of exactly
/// its bytes; "destination touched" 0.2-0.8 a frame), and its submission
/// waits for the flights over the copy's source. (That it falls out is
/// read from the counts, not seen: no line names a destination that fell
/// out.)
static COPY_FILL_DSTS: std::sync::RwLock<Vec<(usize, usize)>> = std::sync::RwLock::new(Vec::new());
const COPY_FILL_DSTS_MOST: usize = 128;

/// With [`order_copy_fills`]: whether a fill of `[address, address + len)`
/// is recorded as a [`Step::CopyFill`]: it lies whole in a destination of
/// [`COPY_FILL_DSTS`].
pub(crate) fn copy_fill_wanted(address: u64, len: u64) -> bool {
    if !order_copy_fills() || len == 0 {
        return false;
    }
    let (Ok(from), Ok(len)) = (usize::try_from(address), usize::try_from(len)) else {
        return false;
    };
    let Some(to) = from.checked_add(len) else {
        return false;
    };
    COPY_FILL_DSTS.read().unwrap_or_else(|e| e.into_inner()).iter().any(|&(a, e)| a <= from && to <= e)
}

/// Notes a destination for [`copy_fill_wanted`] ([`note_dst_in`]); one
/// not held before is counted.
fn note_copy_fill_dst(from: usize, to: usize) {
    if from >= to {
        return;
    }
    // Already the latest: nothing moves.
    if COPY_FILL_DSTS.read().unwrap_or_else(|e| e.into_inner()).last() == Some(&(from, to)) {
        return;
    }
    let mut dsts = COPY_FILL_DSTS.write().unwrap_or_else(|e| e.into_inner());
    if note_dst_in(&mut dsts, (from, to), COPY_FILL_DSTS_MOST) {
        ORDER_COPY_FILLS[CF_NOTED_ANEW].fetch_add(1, Ordering::Relaxed);
    }
}

/// `dst` noted in `dsts` (oldest first) as looked at last: moved to the
/// end if held, else pushed there, the one looked at longest ago going
/// first past `most`. Whether it was not held. Pure, for testing.
fn note_dst_in(dsts: &mut Vec<(usize, usize)>, dst: (usize, usize), most: usize) -> bool {
    if let Some(at) = dsts.iter().position(|&d| d == dst) {
        dsts.remove(at);
        dsts.push(dst);
        return false;
    }
    if dsts.len() >= most.max(1) {
        dsts.remove(0);
    }
    dsts.push(dst);
    true
}

/// With [`order_copy_fills`], since the last five-second line: fills
/// recorded as [`Step::CopyFill`]; at their step, those copied on the card
/// from a card copy's source (and their bytes), from a card copy
/// destination's copy in the air (and their bytes), done on the CPU with no
/// flight over them, and done on the CPU after waiting for the flights over
/// them (must stay near 0: the submission's first wait looked at the same);
/// views given the memory of one recorded before instead; destinations
/// noted that [`COPY_FILL_DSTS`] did not hold.
static ORDER_COPY_FILLS: [std::sync::atomic::AtomicU64; 9] = [const { std::sync::atomic::AtomicU64::new(0) }; 9];
const CF_RECORDED: usize = 0;
const CF_FROM_SOURCE: usize = 1;
const CF_FROM_SOURCE_BYTES: usize = 2;
const CF_FROM_COPIED: usize = 3;
const CF_FROM_COPIED_BYTES: usize = 4;
const CF_PLAIN: usize = 5;
const CF_WAITED: usize = 6;
/// Views given the memory of a fill recorded before ([`HostList::copy_filled`]).
const CF_SHARED: usize = 7;
const CF_NOTED_ANEW: usize = 8;

/// With [`order_card_copies`]: the bytes of title buffer copies a
/// submission does on the card at most (`VICTORY_SETTLE_ORDER_CARD_COPY_MB`,
/// 16); and at most [`CARD_COPIES_MOST`] of them.
fn order_card_copy_bytes() -> usize {
    static MOST: OnceLock<usize> = OnceLock::new();
    *MOST.get_or_init(|| {
        std::env::var("VICTORY_SETTLE_ORDER_CARD_COPY_MB").ok().and_then(|v| v.trim().parse::<usize>().ok()).unwrap_or(16)
            << 20
    })
}

/// The title buffer copies a submission does on the card at most, and the
/// most it looks at for that ([`copy_alone`]).
const CARD_COPIES_MOST: usize = 256;

/// [`settle_order`]'s fills bit.
pub(crate) fn order_fills() -> bool {
    settle_order() & 1 != 0
}

/// [`settle_order`]'s stale bit.
fn order_stale() -> bool {
    settle_order() & 2 != 0
}

/// [`settle_order`]'s copies bit.
fn order_copies() -> bool {
    settle_order() & 4 != 0
}

/// With [`settle_order`]: the changed runs a submission sends up at most
/// (`VICTORY_SETTLE_ORDER_RUNS`, 4096).
fn order_runs() -> usize {
    static MOST: OnceLock<usize> = OnceLock::new();
    *MOST.get_or_init(|| {
        std::env::var("VICTORY_SETTLE_ORDER_RUNS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(4096)
    })
}

/// With [`settle_order`]: the readable bytes of title memory a submission
/// compares at most, for fills and stale ranges together
/// (`VICTORY_SETTLE_ORDER_COMPARE_MB`, 64).
fn order_compare_bytes() -> usize {
    static MOST: OnceLock<usize> = OnceLock::new();
    *MOST.get_or_init(|| {
        std::env::var("VICTORY_SETTLE_ORDER_COMPARE_MB").ok().and_then(|v| v.trim().parse::<usize>().ok()).unwrap_or(64)
            << 20
    })
}

/// The check of fills done on the card (`VICTORY_SETTLE_ORDER_CHECK=1`,
/// diagnostics, with [`settle_order`]'s fills bit): see [`order_check`].
#[cfg(feature = "diagnostics")]
pub(crate) fn settle_check() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| order_fills() && std::env::var_os("VICTORY_SETTLE_ORDER_CHECK").is_some_and(|v| v == "1"))
}

/// Since the last frame line, of [`settle_order`]'s fills: done on the
/// card, and their bytes; fills that waited for flights and could not be
/// done on the card (recorded as plain fills), by where they were
/// recorded (the `FILL_` places); fills on the card that waited because
/// another copy's flight declared their bytes, because a title buffer copy
/// of the submission writes them, because the runs or bytes to compare ran
/// out; changed runs sent up and bytes compared for fills; fills that had
/// to wait while being prepared (one of the four reasons, after the
/// submission's first wait); the line's owners found not to match its
/// joined ranges (diagnostics; must stay 0); and fills that waited for a
/// difference nothing explains (`StageWhy::Unexplained`).
static ORDER_FILLS: [std::sync::atomic::AtomicU64; 13] = [const { std::sync::atomic::AtomicU64::new(0) }; 13];
const FILLS_CARD: usize = 0;
const FILLS_CARD_BYTES: usize = 1;
const FILLS_PLAIN: usize = 2;
const FILLS_OTHER_COPY: usize = 5;
const FILLS_TITLE_COPY: usize = 6;
const FILLS_BUDGET: usize = 7;
const FILLS_RUNS: usize = 8;
const FILLS_COMPARED: usize = 9;
const FILLS_FELL_BACK: usize = 10;
#[cfg(feature = "diagnostics")]
const FILLS_DRIFT: usize = 11;
const FILLS_UNEXPLAINED: usize = 12;

/// Since the last frame line, of the title buffer copies that read or
/// write what flights in the air may write (counted with the switch off
/// too, as the settles they make): copies that waited because their
/// source is such memory (a copy then reads what the flights write: only
/// their landing brings it), because their destination is and no copy in
/// the card's memory holds it whole (or [`settle_order`]'s copies bit is
/// off), because another copy's flight declared it too; and with the
/// copies bit: copies put in order with the flights instead
/// (`Shadow::copy_in_order`) and their bytes, those whose title memory
/// could not be read (nothing sent), and those that had to wait while
/// being prepared after all (must stay 0: the submission's first wait
/// sees the same).
static ORDER_COPIES: [std::sync::atomic::AtomicU64; 7] = [const { std::sync::atomic::AtomicU64::new(0) }; 7];
const COPIES_SOURCE: usize = 0;
const COPIES_NO_CARD: usize = 1;
const COPIES_OTHER_COPY: usize = 2;
const COPIES_ORDERED: usize = 3;
const COPIES_ORDERED_BYTES: usize = 4;
const COPIES_UNREADABLE: usize = 5;
const COPIES_FELL_BACK: usize = 6;

/// Since the last frame line, of [`order_card_copies`]: title buffer copies
/// done on the card, and their bytes; of those whose source flights in the
/// air may write that still waited, why (the source is in no copy in the
/// card's memory that holds it whole and is not in place; another copy's
/// flight declared the source; a flight declared the destination; the
/// destination has no copy that holds it whole and is not in place, or is
/// not all mapped; the destination is the source's copy, overlaps the
/// source or lies in the source copy's buffer; another copy of the
/// destination's bytes is made; another copy of the submission writes the
/// source; another step of the submission reads or writes the
/// destination; more than [`CARD_COPIES_MOST`] such copies; the
/// destination's copy is refreshed over it before the copy and not after,
/// so a step before the copy would read its bytes; the destination's copy
/// is not write-watched, and its next refresh under the flight would
/// settle); copies that found their flights landed at their step (done on
/// the CPU, as without the switch); copies that had to wait while being
/// prepared after all (must stay near 0), refreshes that waited because
/// another copy of a destination in the air is refreshed, destinations
/// taken through `crate::shadow::find` (a copy made, or a window found);
/// the waits a card copy's destination in the air moved to a later
/// submission: its reads (fills, title buffer copies, textures) that
/// waited for flights and touch one, and stale settles of a span that
/// holds one; and the copies that fell back, by why (the runs cap, the
/// bytes to compare, a difference nothing explains, a buffer that would
/// be both a source and a destination, the submission's own bytes or
/// count of card copies, a flight in the air over the source of another
/// copy or over the destination, no card work, the bounds). With
/// [`order_aliased`]: the copies refused because another host copy of the
/// destination is title memory in place (with the bit, "aliased" counts
/// only another copy refreshed by the submission); the copies taken although
/// other host copies hold their destination, the other copies those had
/// (windows among them, and in the card's memory), and of the taken ones
/// those done on the card. Of the copies that waited with their
/// destination in the air, those whose destination only card copies into
/// one host copy declared ([`card_copies_over`]); with [`order_chains`],
/// the copies done on the card behind such copies ([`chained`]); of the
/// copies refused with their destination touched, those refused only by
/// fills of upload memory lying whole in the destination (a copy fill
/// would have taken them, [`COPY_FILL_DSTS`]). Of the refreshes that
/// waited for a destination's landing, their bytes and those of them under
/// other copies' card copy destinations ([`say_refresh`]); with
/// [`order_holders`], the refreshes over such destinations that waited for
/// nothing, the other host copies card copies wrote (and their bytes), and
/// the shader writes that waited for such a destination of another copy.
static ORDER_CARD_COPIES: [std::sync::atomic::AtomicU64; 42] = [const { std::sync::atomic::AtomicU64::new(0) }; 42];
const CC_DONE: usize = 0;
const CC_BYTES: usize = 1;
const CC_NO_SOURCE: u8 = 2;
const CC_OTHER_COPY: u8 = 3;
const CC_DST_IN_AIR: u8 = 4;
const CC_NO_DST: u8 = 5;
const CC_SAME: u8 = 6;
const CC_ALIAS: u8 = 7;
const CC_SRC_WRITTEN: u8 = 8;
const CC_DST_TOUCHED: u8 = 9;
const CC_BUDGET: u8 = 10;
const CC_LANDED: usize = 11;
const CC_FELL_BACK: usize = 12;
const CC_ALIAS_WAITS: usize = 13;
const CC_DST_MADE: usize = 14;
const CC_DST_READ_BEFORE: u8 = 15;
const CC_FB_RUNS: usize = 16;
const CC_FB_COMPARE: usize = 17;
const CC_FB_UNEXPLAINED: usize = 18;
const CC_FB_CHAIN: usize = 19;
const CC_FB_COPY_BUDGET: usize = 20;
const CC_FB_AIR: usize = 21;
const CC_FB_NO_WORK: usize = 22;
const CC_FB_BOUNDS: usize = 23;
const CC_DST_UNWATCHED: u8 = 24;
const CC_MOVED_READS: usize = 25;
const CC_MOVED_STALE: usize = 26;
const CC_ALIAS_IN_PLACE: u8 = 27;
const CC_ALIAS_TAKEN: usize = 28;
const CC_ALIAS_OTHERS: usize = 29;
const CC_ALIAS_WINDOWS: usize = 30;
const CC_ALIAS_CARDED: usize = 31;
const CC_ALIAS_DONE: usize = 32;
const CC_DST_IN_AIR_COPIES: usize = 33;
const CC_CHAINED: usize = 34;
const CC_TOUCHED_PLAIN: usize = 35;
const CC_ALIAS_WAIT_BYTES: usize = 36;
const CC_ALIAS_WAIT_OVER: usize = 37;
const CC_HOLDERS_FREE: usize = 38;
const CC_HOLDER_WRITES: usize = 39;
const CC_HOLDER_BYTES: usize = 40;
const CC_HOLDERS_WRITE_WAITS: usize = 41;
/// A copy whose source no flight in the air may write: not looked at.
const CC_UNNEEDED: u8 = u8::MAX;

/// Since the last frame line, of the settles for title memory changed
/// under shader writes with [`settle_order`]'s stale bit
/// ([`Host::settle_stale`]): waits only for the flights of the span's copy
/// that declared it, and settles of everything in the air after all (the
/// same span found again, or too many spans one after the other).
static STALE_WAITS: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Told when something joins [`LINE`], for the thread that lands flights
/// ([`relay`]); [`LINE_MOVED`] stays the word for the thread that looks at
/// what queues hold.
static RELAY_MOVED: std::sync::Condvar = std::sync::Condvar::new();

/// Told when flights have landed ([`relay`]): who waits for that looks
/// again.
static LINE_LANDED: std::sync::Condvar = std::sync::Condvar::new();

/// With [`relay`], the order of what we put on the queue: the number of
/// sends of changed ranges to copies in the card's memory so far
/// (`Host::card_before`). Held from the taking of the ranges until their
/// list is on the queue, and while a fetch of pieces goes to the queue: a
/// fetch sent with the count at N ran behind sends 1..N and ahead of every
/// later one.
static QUEUE_ORDER: Mutex<u64> = Mutex::new(0);

/// Since the last frame-rate line, of the thread that lands flights
/// ([`relay`]): landings, flights landed, microseconds it waited for the
/// card with nothing to land, microseconds it waited for fetches of card
/// copies' pieces, microseconds of landing in all.
static RELAY_STATS: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];

/// Of the line's things in order (a flight: the value signalled on the
/// host's fence behind it; a write or a signal behind a flight: `None`):
/// how many, from the front, can be landed when the card has reached
/// `completed`: everything ahead of the first flight it has not run. A
/// later flight never lands before an earlier one, and what follows a
/// flight (its bottom-of-pipe writes, signals) never before the flight.
fn landable(line: &[Option<u64>], completed: u64) -> usize {
    line.iter().position(|f| f.is_some_and(|f| f > completed)).unwrap_or(line.len())
}

/// The pieces to take from one plan, by (copy, piece), with their gather
/// slots when available. Results arrive in compare order. An absent result
/// means the piece was not compared and must be taken too, without using up
/// a gather slot. If two ranges hold parts of the same piece, a flag under
/// either range covers both: the compare hashed the whole piece. A flagged
/// result has a slot if its rank is below `slots` (the plan's
/// `gather_slots`, 0 when its gather is not read). Also the plan's flagged
/// results, the rank after the last ([`GatherSizes`]).
fn relay_card_slots(
    results: impl Iterator<Item = ((usize, u32), Option<u32>)>,
    slots: u32,
) -> (std::collections::HashMap<(usize, u32), Option<u32>>, u32) {
    let mut taken = std::collections::HashMap::new();
    let mut rank = 0;
    for (piece, result) in results {
        match result {
            Some(0) => continue,
            Some(_) => {
                match slot_within(rank, slots) {
                    Some(slot) => {
                        taken.insert(piece, Some(slot));
                    }
                    None => {
                        taken.entry(piece).or_insert(None);
                    }
                }
                rank += 1;
            }
            None => {
                taken.entry(piece).or_insert(None);
            }
        }
    }
    (taken, rank)
}

/// Take the bytes of this range that no newer flight claimed. Keep the
/// claims joined, so full pieces of the same buffer become one range.
fn claim_card_range(claimed: &mut Vec<(usize, usize)>, from: usize, to: usize, mut take: impl FnMut(usize, usize)) {
    let first = claimed.partition_point(|&(_, end)| end < from);
    let next = claimed.partition_point(|&(start, _)| start <= to);
    if first == next {
        take(from, to);
        claimed.insert(first, (from, to));
        return;
    }
    let mut at = from;
    for &(lo, hi) in &claimed[first..next] {
        if at < lo {
            take(at, lo);
        }
        at = at.max(hi);
    }
    if at < to {
        take(at, to);
    }
    claimed[first] = (from.min(claimed[first].0), to.max(claimed[next - 1].1));
    claimed.drain(first + 1..next);
}

#[cfg(test)]
mod order_tests {
    use super::{
        CC_ALIAS, CC_ALIAS_IN_PLACE, CC_BUDGET, CC_DST_TOUCHED, CC_MOVED_READS, CC_SRC_WRITTEN, FILL_ROOT, FillAt,
        NO_CARD, ORDER_CARD_COPIES, Read, WHY_READ, WHY_RUN, alias_rule, blocked_reads, blocked_reads_as,
        card_copies_over, card_copy_region, chained, copied_holder, copied_holder_any, copied_holder_is, copy_alone,
        copy_fill_source, copy_fill_waits, count_moved, fill_touches, holder_refused, join_ranges, note_dst_in,
        parse_settle_order, read_before, rebuild_copied, rebuild_owners, refresh_waits, shader_write_waits,
        touched_by_plain_fills_only, writable,
    };
    use std::sync::atomic::Ordering;

    #[test]
    fn the_switch_is_read_as_its_bits() {
        assert_eq!(parse_settle_order(None), 0);
        assert_eq!(parse_settle_order(Some("0")), 0);
        assert_eq!(parse_settle_order(Some("1")), 7);
        assert_eq!(parse_settle_order(Some("fills")), 1);
        assert_eq!(parse_settle_order(Some("stale")), 2);
        assert_eq!(parse_settle_order(Some("copies")), 4);
        assert_eq!(parse_settle_order(Some(" 1 ")), 7);
        assert_eq!(parse_settle_order(Some("fills,copies")), 5);
        assert_eq!(parse_settle_order(Some("stale, copies")), 6);
        assert_eq!(parse_settle_order(Some("copies,fills,stale")), 7);
        for junk in ["", "2", "yes", "Fills", "on", "fills,", "fills,on", ",stale", "1,fills"] {
            assert_eq!(parse_settle_order(Some(junk)), 0, "{junk:?}");
        }
        // The card copies bit; "1" keeps its meaning.
        assert_eq!(parse_settle_order(Some("card_copies")), 8);
        assert_eq!(parse_settle_order(Some("fills,card_copies")), 9);
        assert_eq!(parse_settle_order(Some("fills, stale, copies, card_copies")), 15);
        assert_eq!(parse_settle_order(Some("card_copies,bogus")), 0);
        assert_eq!(parse_settle_order(Some("cardcopies")), 0);
        // The aliased bit; alone it parses, and does nothing without 8.
        assert_eq!(parse_settle_order(Some("card_copies,aliased")), 40);
        assert_eq!(parse_settle_order(Some("fills,card_copies,aliased")), 41);
        assert_eq!(parse_settle_order(Some("aliased")), 32);
        assert_eq!(parse_settle_order(Some("aliased,merge")), 0);
        assert_eq!(parse_settle_order(Some("alias")), 0);
        // The copy fills bit; alone it parses, and does nothing without 8.
        assert_eq!(parse_settle_order(Some("card_copies,copy_fills")), 72);
        assert_eq!(parse_settle_order(Some("fills,card_copies,aliased,copy_fills")), 105);
        assert_eq!(parse_settle_order(Some("copy_fills")), 64);
        assert_eq!(parse_settle_order(Some("copyfills")), 0);
        assert_eq!(parse_settle_order(Some("copy_fills,")), 0);
        // The chains bit; alone it parses, and does nothing without 8.
        assert_eq!(parse_settle_order(Some("fills,card_copies,aliased,copy_fills,chains")), 233);
        assert_eq!(parse_settle_order(Some("card_copies,chains")), 136);
        assert_eq!(parse_settle_order(Some("chains")), 128);
        assert_eq!(parse_settle_order(Some("chain")), 0);
        // The holders bit; alone it parses, and does nothing without 8 and 32.
        assert_eq!(parse_settle_order(Some("fills,card_copies,aliased,copy_fills,chains,holders")), 489);
        assert_eq!(parse_settle_order(Some("card_copies,aliased,holders")), 296);
        assert_eq!(parse_settle_order(Some("holders")), 256);
        assert_eq!(parse_settle_order(Some("holder")), 0);
    }

    /// With the copy fills bit a fill touches a card copy's destination
    /// only after the copy, and not as a copy fill lying whole in it.
    #[test]
    fn a_fill_touches_a_card_copy_destination_only_if_it_reads_the_copy_on_the_cpu() {
        // The copy at place 5 over [1000, 1100).
        let touches = |fills: &[FillAt]| fill_touches(fills, 1000, 1100, 5);
        assert!(!touches(&[]));
        assert!(touches(&[(1000, 1100, 6, false)]), "a fill of upload memory after it");
        assert!(!touches(&[(1000, 1100, 4, false)]), "before it: the bytes from before, on the CPU either way");
        assert!(!touches(&[(1000, 1100, 6, true)]), "a copy fill after it, whole in it");
        assert!(!touches(&[(1010, 1020, 9, true), (1099, 1100, 7, true)]), "inside it");
        assert!(touches(&[(990, 1010, 6, true)]), "a copy fill over its start");
        assert!(touches(&[(1090, 1110, 6, true)]), "over its end");
        assert!(!touches(&[(900, 1000, 6, false), (1100, 1200, 6, false)]), "half open");
        assert!(!touches(&[(1050, 1050, 6, false)]), "no bytes");
        assert!(touches(&[(1000, 1100, 4, true), (1000, 1100, 6, true), (1050, 1060, 7, false)]));
        assert!(!touches(&[(1000, 1100, 5, false)]), "its own place is the copy's");
    }

    /// A copy fill after card copies takes its bytes from the source of the
    /// one whose destination holds it whole, at the same offset.
    #[test]
    fn a_copy_fill_reads_the_card_copy_source_where_the_copy_does() {
        // (destination, source, bytes)
        let done = [(1000usize, 50_000usize, 100usize), (3000, 70_000, 16)];
        let source = |src: usize, len: usize| copy_fill_source(done.iter().copied(), src, len);
        assert_eq!(source(1000, 100), Some((0, 50_000)));
        assert_eq!(source(1010, 20), Some((0, 50_010)));
        assert_eq!(source(1099, 1), Some((0, 50_099)));
        assert_eq!(source(3004, 12), Some((1, 70_004)));
        assert_eq!(source(1099, 2), None, "past its end");
        assert_eq!(source(999, 2), None, "before its start");
        assert_eq!(source(1050, 0), None, "no bytes");
        assert_eq!(source(2000, 10), None);
        assert_eq!(copy_fill_source(std::iter::empty(), 1000, 10), None, "no card copy yet");
        assert_eq!(copy_fill_source([(usize::MAX - 4, 0, 8)].into_iter(), usize::MAX - 2, 1), None, "an overflow");
    }

    /// A copy fill waits for nothing where a card copy destination in the
    /// air holds it whole and only its copy's flights declared it; else it
    /// waits as a fill of upload memory does.
    #[test]
    fn a_copy_fill_of_a_card_copy_destination_in_the_air_waits_for_nothing() {
        let copied = [(1000usize, 1100usize, 5u64)];
        let owners = [(1000usize, 1100usize, 5u64), (5000, 6000, 7)];
        let written = [(1000usize, 1100usize), (5000, 6000)];
        assert_eq!(copied_holder(&copied, &owners, 1000, 1100), Some(5));
        assert_eq!(copied_holder(&copied, &owners, 1040, 1060), Some(5));
        assert_eq!(copied_holder(&copied, &owners, 990, 1010), None, "partly outside");
        assert_eq!(copied_holder(&copied, &owners, 1050, 1050), None, "no bytes");
        assert_eq!(copied_holder(&[], &owners, 1000, 1100), None);
        let mixed = [(1000usize, 1100usize, 5u64), (1050, 1200, 9)];
        assert_eq!(copied_holder(&copied, &mixed, 1000, 1100), None, "another copy's flight declared some");
        assert_eq!(copied_holder(&copied, &mixed, 1000, 1040), Some(5));
        let blocked = |reads: &[Read]| blocked_reads(&written, &owners, &copied, || reads.iter().copied(), false);
        assert_eq!(blocked(&[Read::CopyFill(1010, 20, FILL_ROOT)]), None);
        assert_eq!(blocked(&[Read::Fill(1010, 20, FILL_ROOT)]), Some(WHY_READ), "a fill of upload memory");
        assert_eq!(blocked(&[Read::CopyFill(1090, 20, FILL_ROOT)]), Some(WHY_READ));
        assert_eq!(blocked(&[Read::CopyFill(5010, 20, FILL_ROOT)]), Some(WHY_READ), "the source copy's flights");
        assert_eq!(blocked(&[Read::CopyFill(2000, 20, FILL_ROOT)]), None, "nothing in the air");
        assert_eq!(blocked(&[Read::CopyFill(1010, 20, FILL_ROOT), Read::Run]), Some(WHY_RUN));
    }

    /// A copy fill with no card copy to take it from waits only for a
    /// flight that both the submission's look and the line now hold: one
    /// the look saw that has landed since leaves nothing to wait for.
    #[test]
    fn a_copy_fill_waits_only_for_flights_still_in_the_line() {
        let air = [(1000usize, 1100usize, 5u64), (2000, 2100, 6)];
        let both = [(1000usize, 1100usize), (2000, 2100)];
        let one_landed = [(2000usize, 2100usize)];
        assert!(copy_fill_waits(&air, &both, 1010, 1020));
        assert!(!copy_fill_waits(&air, &one_landed, 1010, 1020), "landed since the look");
        assert!(copy_fill_waits(&air, &one_landed, 2090, 2110));
        assert!(!copy_fill_waits(&air, &both, 1100, 1200), "half open");
        assert!(!copy_fill_waits(&[], &both, 1010, 1020), "not in the look");
        assert!(!copy_fill_waits(&air, &both, 1050, 1050), "no bytes");
    }

    /// A byte model of a title buffer copy a submission from a copy in the
    /// card's memory that its flights write (`s`) into a destination (held
    /// by host copy `d`), with fills of the destination before and after it,
    /// as fills of upload memory or copy fills, and copy fills in later
    /// submissions while the card copy is in the air; the title's CPU
    /// writes the destination between submissions outside what is in the
    /// air. The code decides: `fill_touches` whether the copy may be done on
    /// the card, `blocked_reads` (with `copied_holder`) the submission's
    /// first wait, `copy_fill_source` and `copied_holder` where a copy fill
    /// takes its bytes, and with the chains bit `chained` whether a copy
    /// into a destination earlier card copies in the air declared is
    /// recorded behind them. A copy done on the card writes `d` ahead of
    /// the lists, from what the source's flights wrote, after `d` took title
    /// memory where nothing in the air declared it (`Shadow::update`, with
    /// its CPU side or snapshot); a copy fill taken from the copy's source
    /// reads the card's side at the same place in the queue, one taken from
    /// `d` reads `d`. A landing merges each of its flight's card copy
    /// destinations by difference against `d`'s CPU side or snapshot
    /// (`Shadow::card_merge_relay`, `Shadow::relay_merge`), which it keeps,
    /// from `d` as it was any time from the flight's end to now, byte by
    /// byte (a fetch or a look that ran when later flights had run, or
    /// while one ran). The reference waits for every flight and does each
    /// copy and fill on the CPU at its step. Every fill reads the
    /// reference's bytes, title memory ends as the reference's, and no fill
    /// or copy waits after the first wait. With the copy fills bit off (no
    /// copy fills, any fill refuses the copy) and with the chains bit off
    /// the same holds. The relay also lands flights between the steps,
    /// after the look the steps go by (`Order::in_air`: the line's owners
    /// and card copy destinations from one look), which `copy_fill_waits`
    /// checks against the line as it is; and a copy fill of bytes the list
    /// filled since its last title copy is no step of its own but reads the
    /// earlier one's memory (`HostList::copy_filled`).
    #[test]
    fn fills_of_a_card_copy_destination_read_what_doing_every_copy_on_the_cpu_gives() {
        #[derive(Clone, Copy, Debug)]
        enum S {
            Copy(usize, usize, usize),
            Fill(usize, usize, bool),
            /// A copy fill reading an earlier one's memory.
            Shared(usize, usize),
        }
        /// A flight in the air: whether it declared the source, its card
        /// copies (offset, bytes), and `d` when it had run.
        type Air = std::collections::VecDeque<(bool, Vec<(usize, usize)>, Vec<u8>)>;
        const NS: usize = 48;
        const ND: usize = 64;
        const BASE_S: usize = 0x10_000;
        const BASE_D: usize = 0x40_000;
        let (s_id, d_id) = (7u64, 5u64);
        let mut seed = 0x2545_f491_4f6c_dd1du64;
        let mut next = move |n: usize| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed % n as u64) as usize
        };
        let overlaps = |a: usize, n: usize, b: usize, m: usize| a < b + m && b < a + n;
        let (mut taken, mut from_source, mut from_copied, mut before_kept, mut waited) = (0, 0, 0, 0, 0);
        let (mut shared, mut landed_between, mut copied_landed) = (0, 0, 0);
        let (mut chained_taken, mut late_seen, mut chain_landed_between) = (0, 0, 0);
        // Copy fills over bytes in the air at the first wait, taken from a
        // chained copy's source with no wait.
        let mut chain_fills_unwaited = 0;
        for (rule, chains) in [(true, true), (true, false), (false, true), (false, false)] {
            for _ in 0..3000 {
                let mut card_s: Vec<u8> = (0..NS as u8).map(|v| v | 0x80).collect();
                let mut title_d: Vec<u8> = (0..ND as u8).collect();
                let mut d = title_d.clone();
                // `d`'s CPU side (in the card's memory) or snapshot (in the
                // PC's): what a landing's merge compares with.
                let mut held = title_d.clone();
                let mut ref_d = title_d.clone();
                let mut air: Air = Default::default();
                // The oldest lands: each byte of its card copies from `d` as
                // it was at the end of this flight or of a later one sent
                // (the card runs nothing not yet sent).
                let land_one = |air: &mut Air,
                                title_d: &mut [u8],
                                held: &mut [u8],
                                pick: &mut dyn FnMut(usize) -> usize,
                                late: &mut usize| {
                    let Some((_, copies, _)) = air.front() else {
                        return;
                    };
                    let mut now = [0u8; ND];
                    for (x, n) in copies.iter().copied() {
                        for i in x..x + n {
                            now[i] = air[pick(air.len())].2[i];
                            if now[i] != air[0].2[i] {
                                *late += 1;
                            }
                        }
                        crate::shadow::merge_piece(&now[x..x + n], &mut held[x..x + n], &mut title_d[x..x + n]);
                    }
                    air.pop_front();
                };
                let line = |air: &Air| {
                    let mut owners: Vec<crate::shadow::Owner> = Vec::new();
                    let mut copied: Vec<crate::shadow::Owner> = Vec::new();
                    for (source, copies, _) in air {
                        if *source {
                            owners.push((BASE_S, BASE_S + NS, s_id));
                        }
                        for &(x, n) in copies {
                            owners.push((BASE_D + x, BASE_D + x + n, d_id));
                            copied.push((BASE_D + x, BASE_D + x + n, d_id));
                        }
                    }
                    let mut written = Vec::new();
                    join_ranges(&mut written, owners.iter().map(|&(a, e, _)| (a, e)));
                    (written, owners, copied)
                };
                let held_in_air =
                    |air: &Air, at: usize| air.iter().flat_map(|f| f.1.iter()).any(|&(x, n)| overlaps(at, 1, x, n));
                for _ in 0..12 {
                    // The title's CPU, outside the card copies in the air.
                    for _ in 0..next(4) {
                        let at = next(ND);
                        if !held_in_air(&air, at) {
                            let v = next(0x80) as u8;
                            (title_d[at], ref_d[at]) = (v, v);
                        }
                    }
                    let mut steps: Vec<S> = Vec::new();
                    // A third of the submissions without them, and with
                    // copy fills only inside the copy, so that more copies
                    // find their destination in the air.
                    let quiet = next(3) == 0;
                    let anywhere = if quiet { 0 } else { 1 + next(4) };
                    for _ in 0..anywhere {
                        let a = next(ND - 1);
                        let b = if next(2) == 0 { (a + 1 + next(16)).min(ND) } else { a + 1 + next(ND - a) };
                        steps.push(S::Fill(a, b, rule && next(3) != 0));
                    }
                    // Fills inside a card copy in the air, and inside this
                    // submission's copy (before or after it).
                    let in_air: Vec<(usize, usize)> = air.iter().flat_map(|f| f.1.iter().copied()).collect();
                    if !quiet && !in_air.is_empty() && next(2) == 0 {
                        let (x, n) = in_air[next(in_air.len())];
                        let a = x + next(n);
                        steps.insert(next(steps.len() + 1), S::Fill(a, a + 1 + next(x + n - a), rule && next(4) != 0));
                    }
                    if next(3) != 0 {
                        let n = 1 + next(24);
                        // Often into, or over, a card copy in the air.
                        let x = match in_air.get(next(2 * in_air.len() + 1)) {
                            Some(&(y, _)) if next(2) == 0 => y.min(ND - n),
                            Some(&(y, k)) => (y + next(k)).min(ND - n),
                            None => next(ND - n + 1),
                        };
                        let a = next(NS - n + 1);
                        let at = next(steps.len() + 1);
                        steps.insert(at, S::Copy(a, x, n));
                        for _ in 0..next(3) {
                            let f = x + next(n);
                            let fill = S::Fill(f, f + 1 + next(x + n - f), rule && (quiet || next(4) != 0));
                            steps.insert(next(steps.len() + 1), fill);
                        }
                    }
                    // The same fill again, later in the list.
                    for _ in 0..next(3) {
                        if steps.is_empty() {
                            break;
                        }
                        let at = next(steps.len());
                        if let S::Fill(..) = steps[at] {
                            let again = steps[at];
                            steps.insert(at + 1 + next(steps.len() - at), again);
                        }
                    }
                    // As recorded: a copy fill of bytes copy filled since
                    // the list's last title copy reads that one's memory.
                    let mut since = std::collections::HashSet::new();
                    for step in steps.iter_mut() {
                        match *step {
                            S::Copy(..) => since.clear(),
                            S::Fill(a, b, true) if !since.insert((a, b)) => *step = S::Shared(a, b),
                            _ => {}
                        }
                    }
                    let fills: Vec<FillAt> = steps
                        .iter()
                        .enumerate()
                        .filter_map(|(i, s)| match *s {
                            S::Fill(a, b, ordered) => Some((BASE_D + a, BASE_D + b, i + 1, ordered)),
                            S::Copy(..) | S::Shared(..) => None,
                        })
                        .collect();
                    // The submission's title buffer copy destinations
                    // (`Order::copy_dsts`).
                    let copy_dst = |a: usize, b: usize| {
                        steps.iter().any(|s| matches!(*s, S::Copy(_, x, n) if overlaps(x, n, a, b - a)))
                    };
                    let source_flying = air.iter().any(|f| f.0);
                    // What the code's candidates say of the copy.
                    let card_of = |i: usize, (x, n): (usize, usize)| {
                        let (dst, end) = (BASE_D + x, BASE_D + x + n);
                        let touched = if rule {
                            fill_touches(&fills, dst, end, i + 1)
                        } else {
                            fills.iter().any(|&(a, e, _, _)| a < end && dst < e)
                        };
                        if !source_flying {
                            NO_CARD
                        } else if touched {
                            (0, CC_DST_TOUCHED, 0)
                        } else {
                            (s_id, 0, if chains { d_id } else { 0 })
                        }
                    };
                    let reads: Vec<Read> = steps
                        .iter()
                        .enumerate()
                        .filter_map(|(i, s)| match *s {
                            S::Copy(a, x, n) => Some(Read::Copy(BASE_D + x, BASE_S + a, n, 0, card_of(i, (x, n)))),
                            S::Fill(a, b, false) => Some(Read::Fill(BASE_D + a, b - a, FILL_ROOT)),
                            S::Fill(a, b, true) => Some(Read::CopyFill(BASE_D + a, b - a, FILL_ROOT)),
                            S::Shared(..) => None,
                        })
                        .collect();
                    // The submission's first wait.
                    let (written, owners, copied) = line(&air);
                    let first_wait =
                        blocked_reads(&written, &owners, &copied, || reads.iter().copied(), false).is_some();
                    if first_wait {
                        waited += 1;
                        while !air.is_empty() {
                            land_one(&mut air, &mut title_d, &mut held, &mut next, &mut late_seen);
                        }
                    }
                    // What the steps find (taken after the wait, as `Order`'s).
                    let (_, owners, copied) = line(&air);
                    let mut done: Vec<(usize, usize, usize)> = Vec::new();
                    let mut done_behind: Vec<bool> = Vec::new();
                    let mut ours: Vec<(usize, usize)> = Vec::new();
                    let mut filled: std::collections::HashMap<(usize, usize), Vec<u8>> = Default::default();
                    for (i, step) in steps.iter().enumerate() {
                        // The relay lands one meanwhile (the steps keep the look).
                        if next(4) == 0 && !air.is_empty() {
                            landed_between += 1;
                            land_one(&mut air, &mut title_d, &mut held, &mut next, &mut late_seen);
                        }
                        match *step {
                            S::Copy(a, x, n) => {
                                filled.clear();
                                ref_d[x..x + n].copy_from_slice(&card_s[a..a + n]);
                                let (dst, end) = (BASE_D + x, BASE_D + x + n);
                                let source_air = owners.iter().any(|o| o.2 == s_id);
                                let into = owners.iter().any(|o| overlaps(o.0, o.1 - o.0, dst, n));
                                let behind = into && chains && chained(&owners, &copied, d_id, dst, end);
                                if card_of(i, (x, n)).0 != 0 && source_air && (!into || behind) {
                                    taken += 1;
                                    if behind {
                                        chained_taken += 1;
                                        let now = line(&air).1;
                                        let landed = !now.iter().any(|o| overlaps(o.0, o.1 - o.0, dst, n));
                                        chain_landed_between += usize::from(landed);
                                    }
                                    if fills.iter().any(|&(fa, fe, p, _)| p < i + 1 && fa < end && dst < fe) {
                                        before_kept += 1;
                                    }
                                    // `Shadow::update` and `Shadow::writing`:
                                    // what nothing in the air declares
                                    // takes title memory, on both sides.
                                    for k in x..x + n {
                                        if !held_in_air(&air, k) {
                                            (d[k], held[k]) = (title_d[k], title_d[k]);
                                        }
                                    }
                                    d[x..x + n].copy_from_slice(&card_s[a..a + n]);
                                    done.push((dst, BASE_S + a, n));
                                    done_behind.push(behind);
                                    ours.push((x, n));
                                } else {
                                    assert!(!source_air && !into, "a copy waits after the first wait");
                                    title_d[x..x + n].copy_from_slice(&card_s[a..a + n]);
                                }
                            }
                            S::Fill(a, b, ordered) => {
                                let (src, len) = (BASE_D + a, b - a);
                                let got = if let Some((k, from)) =
                                    copy_fill_source(done.iter().copied(), src, len).filter(|_| ordered)
                                {
                                    from_source += 1;
                                    let in_air = super::touches(&written, src, src + len);
                                    chain_fills_unwaited += usize::from(done_behind[k] && in_air && !first_wait);
                                    card_s[from - BASE_S..from - BASE_S + len].to_vec()
                                } else if ordered
                                    && copied_holder(&copied, &owners, src, src + len) == Some(d_id)
                                    && !copy_dst(a, b)
                                {
                                    from_copied += 1;
                                    // Landed since the look: `d` still holds it.
                                    let now = line(&air).1;
                                    let landed = !now.iter().any(|o| overlaps(o.0, o.1 - o.0, src, len));
                                    copied_landed += usize::from(landed);
                                    d[a..b].to_vec()
                                } else {
                                    if ordered {
                                        let now = line(&air).0;
                                        assert!(!copy_fill_waits(&owners, &now, src, src + len), "a copy fill waits");
                                    }
                                    assert!(
                                        !owners.iter().any(|o| overlaps(o.0, o.1 - o.0, src, len)),
                                        "a fill waits after the first wait"
                                    );
                                    assert!(
                                        !done.iter().any(|&(dst, _, n)| overlaps(dst, n, src, len)),
                                        "a fill on the CPU after a card copy over it"
                                    );
                                    title_d[a..b].to_vec()
                                };
                                assert_eq!(
                                    got,
                                    ref_d[a..b],
                                    "rule {rule} chains {chains}: fill {a}..{b} (ordered {ordered}) in {steps:?}"
                                );
                                if ordered {
                                    filled.insert((a, b), got);
                                }
                            }
                            S::Shared(a, b) => {
                                shared += 1;
                                let got = filled.get(&(a, b)).expect("the fill it shares");
                                let what = format!("rule {rule} chains {chains}: shared fill {a}..{b} in {steps:?}");
                                assert_eq!(*got, ref_d[a..b], "{what}");
                            }
                        }
                    }
                    // Its flight: its shaders write the source after its
                    // card copies and fills read it.
                    let source = next(3) != 0;
                    if source {
                        for _ in 0..1 + next(6) {
                            card_s[next(NS)] = 0x80 | next(0x80) as u8;
                        }
                    }
                    if source || !ours.is_empty() {
                        air.push_back((source, ours, d.clone()));
                    }
                    // The relay lands some (fewer after a quiet one).
                    for _ in 0..next(if quiet { 2 } else { 3 }) {
                        land_one(&mut air, &mut title_d, &mut held, &mut next, &mut late_seen);
                    }
                }
                while !air.is_empty() {
                    land_one(&mut air, &mut title_d, &mut held, &mut next, &mut late_seen);
                }
                assert_eq!(title_d, ref_d, "rule {rule} chains {chains}: title memory after the last landing");
            }
        }
        assert!(
            taken > 600 && from_source > 200 && from_copied > 50 && before_kept > 100 && waited > 600,
            "{taken} {from_source} {from_copied} {before_kept} {waited}"
        );
        assert!(
            shared > 2000 && landed_between > 2000 && copied_landed > 20,
            "{shared} {landed_between} {copied_landed}"
        );
        assert!(
            chained_taken > 150 && late_seen > 300 && chain_landed_between > 20 && chain_fills_unwaited > 20,
            "{chained_taken} {late_seen} {chain_landed_between} {chain_fills_unwaited}"
        );
    }

    /// A copy is alone (may be done on the card) only if nothing else of
    /// the submission touches its destination and no other copy writes
    /// its source.
    #[test]
    fn a_card_copy_is_alone_only_if_nothing_else_touches_it() {
        // (destination, source, bytes)
        let copies = [(1000usize, 5000usize, 100usize), (2000, 6000, 100), (5050, 7000, 10), (1000, 5000, 100), (3000, 1150, 20)];
        // Two copies apart, nothing else: both alone.
        assert_eq!(copy_alone(&copies[..2], &[0, 1], &[]), [None, None]);
        // Their destinations under a fill, a texture, a shader write.
        assert_eq!(copy_alone(&copies[..2], &[0, 1], &[(1099, 1200)]), [Some(CC_DST_TOUCHED), None]);
        assert_eq!(copy_alone(&copies[..2], &[0, 1], &[(1100, 1200)]), [None, None], "half open");
        assert_eq!(copy_alone(&copies[..2], &[0, 1], &[(0, 1001), (2099, 2100)]), [Some(CC_DST_TOUCHED); 2]);
        // Copy 2 writes copy 0's source: 0's source is written, 2's
        // destination is another copy's source.
        assert_eq!(copy_alone(&copies[..3], &[0, 2], &[]), [Some(CC_SRC_WRITTEN), Some(CC_DST_TOUCHED)]);
        // The same copy twice (its list named twice): neither.
        assert_eq!(copy_alone(&[copies[0], copies[1], copies[3]], &[0, 2], &[]), [Some(CC_DST_TOUCHED); 2]);
        // Another copy's source reads the destination.
        assert_eq!(copy_alone(&[copies[0], copies[4]], &[0], &[]), [None], "1150 is past 1100");
        assert_eq!(copy_alone(&[copies[0], (3000, 1090, 20)], &[0], &[]), [Some(CC_DST_TOUCHED)]);
        // An empty copy beside it touches nothing.
        assert_eq!(copy_alone(&[copies[0], (1050, 1050, 0)], &[0], &[]), [None]);
        // More than the most at once: none.
        let many: Vec<(usize, usize, usize)> = (0..257).map(|i| (i * 1000, 1 << 30 | i * 1000, 10)).collect();
        let wanted: Vec<usize> = (0..257).collect();
        assert!(copy_alone(&many, &wanted, &[]).iter().all(|w| *w == Some(CC_BUDGET)));
        assert!(copy_alone(&many, &wanted[..256], &[]).iter().all(Option::is_none));
    }

    /// A card copy's destination copy refreshed over it only before the
    /// copy would show the copy's result to the steps before it: not done
    /// on the card. Refreshed after it too (or only after), or another
    /// copy, other bytes: done.
    #[test]
    fn a_card_copy_destination_read_only_before_it_is_not_done_on_the_card() {
        // (from, to, copy) and places; the copy is at 5, over [1000, 1100).
        let refreshes = [
            (900usize, 1001usize, 7u64),
            (1099, 1200, 7),
            (1000, 1100, 8),
            (1100, 1200, 7),
            (950, 1010, 7),
            (1050, 1099, 7),
            (1099, 1100, 7),
            (1000, 1005, 7),
            (1005, 1010, 7),
        ];
        let before = |which: &[usize], at: &[usize]| {
            let r: Vec<_> = which.iter().map(|&i| refreshes[i]).collect();
            read_before(&r, at, 7, 1000, 1100, 5)
        };
        assert!(before(&[0], &[3]), "only before");
        assert!(before(&[0, 1], &[3, 4]), "twice before");
        assert!(before(&[0, 1], &[3, 6]), "before, and after over other bytes of it");
        assert!(!before(&[0, 4], &[3, 6]), "before and after over the same bytes");
        assert!(!before(&[0, 4, 1], &[3, 6, 7]), "and more after");
        assert!(before(&[0, 1, 4], &[3, 4, 6]), "twice before, once after over part of it");
        assert!(!before(&[1, 5, 6], &[3, 6, 7]), "the second piece after takes it");
        assert!(!before(&[4, 7, 8], &[3, 6, 7]), "after in two touching pieces");
        assert!(before(&[4, 7], &[3, 6]), "after over half of it");
        assert!(!before(&[1], &[6]), "only after");
        assert!(!before(&[], &[]));
        assert!(!before(&[2], &[3]), "another copy (the alias guard's)");
        assert!(!before(&[3], &[3]), "half open");
        assert!(before(&[0, 3], &[3, 6]), "after, but not over the destination");
    }

    /// A read that waits and touches a card copy's destination in the air
    /// is counted as a wait the copy moved; others are not.
    #[test]
    fn waits_on_a_card_copy_destination_are_counted() {
        let copied = [(1000usize, 1100usize, 5u64)];
        let moved = |copied: &[crate::shadow::Owner], spans: &[(usize, usize)]| {
            let was = ORDER_CARD_COPIES[CC_MOVED_READS].load(Ordering::Relaxed);
            count_moved(copied, spans);
            ORDER_CARD_COPIES[CC_MOVED_READS].load(Ordering::Relaxed) - was
        };
        assert_eq!(moved(&copied, &[(1099, 1200)]), 1);
        assert_eq!(moved(&copied, &[(0, 10), (1050, 1051)]), 1, "once a read");
        assert_eq!(moved(&copied, &[(1100, 1200), (900, 1000)]), 0, "half open");
        assert_eq!(moved(&[], &[(1000, 1100)]), 0);
    }

    /// A copy whose source only its source copy's flights may write, and
    /// whose destination no flight writes, waits for nothing when it has a
    /// card copy; else it waits as before.
    #[test]
    fn a_card_copy_waits_only_for_other_copies_or_its_destination() {
        let owners = [(100usize, 200usize, 7u64), (150, 250, 7), (400, 500, 9)];
        let mut written = Vec::new();
        join_ranges(&mut written, owners.iter().map(|o| (o.0, o.1)));
        let blocked = |reads: &[Read]| blocked_reads(&written, &owners, &[], || reads.iter().copied(), false);
        // From copy 7's flights' bytes, to bytes no flight writes.
        assert_eq!(blocked(&[Read::Copy(300, 120, 40, 0, (7, 0, 0))]), None);
        assert_eq!(blocked(&[Read::Copy(600, 90, 200, 0, (7, 0, 0))]), None, "partly outside what flights write");
        // Without a card copy, or named for another copy.
        assert_eq!(blocked(&[Read::Copy(300, 120, 40, 0, NO_CARD)]), Some(WHY_READ));
        assert_eq!(blocked(&[Read::Copy(300, 120, 40, 0, (0, CC_SRC_WRITTEN, 0))]), Some(WHY_READ));
        assert_eq!(blocked(&[Read::Copy(300, 120, 40, 0, (9, 0, 0))]), Some(WHY_READ));
        // Another copy's flight declared some of the source.
        assert_eq!(blocked(&[Read::Copy(300, 240, 200, 0, (7, 0, 0))]), Some(WHY_READ));
        // A flight declared the destination.
        assert_eq!(blocked(&[Read::Copy(450, 120, 40, 0, (7, 0, 0))]), Some(WHY_READ));
        assert_eq!(blocked(&[Read::Copy(160, 120, 10, 7, (7, 0, 0))]), Some(WHY_READ), "even its own copy's");
        // A step of ours after it still waits.
        assert_eq!(blocked(&[Read::Copy(300, 120, 40, 0, (7, 0, 0)), Read::Run]), Some(WHY_RUN));
    }

    /// With the chains bit, a card copy whose destination only earlier card
    /// copies into the same host copy declared waits for nothing; one over
    /// a shader write, another copy's card copy or bytes past them waits.
    #[test]
    fn a_card_copy_behind_card_copies_into_its_destination_waits_for_nothing() {
        // Copy 7's flights write the sources; card copies into copy 5 at
        // [1000, 1100) and [1100, 1150), into copy 6 at [3000, 3100); a
        // shader write of copy 5 at [2000, 2100).
        let copied = [(1000usize, 1100usize, 5u64), (1100, 1150, 5), (3000, 3100, 6)];
        let owners = [(100usize, 200usize, 7u64), (5000, 9000, 7), copied[0], copied[1], copied[2], (2000, 2100, 5)];
        let mut written = Vec::new();
        join_ranges(&mut written, owners.iter().map(|o| (o.0, o.1)));
        assert_eq!(card_copies_over(&owners, &copied, 1000, 1100), Some(5));
        assert_eq!(card_copies_over(&owners, &copied, 1050, 1120), Some(5), "two of them");
        assert_eq!(card_copies_over(&owners, &copied, 1050, 1200), Some(5), "past them nothing is declared");
        assert_eq!(card_copies_over(&owners, &copied, 1050, 3050), None, "a shader write and another copy's");
        assert_eq!(card_copies_over(&owners, &copied, 2000, 2010), None, "a shader write");
        assert_eq!(card_copies_over(&owners, &copied, 1150, 1200), None, "half open: nothing");
        assert_eq!(card_copies_over(&owners, &copied, 1010, 1010), None, "no bytes");
        assert_eq!(card_copies_over(&owners, &[], 1000, 1100), None, "not the line's card copies");
        assert!(chained(&owners, &copied, 5, 1010, 1040));
        assert!(!chained(&owners, &copied, 6, 1010, 1040), "another copy's destination");
        assert!(!chained(&owners, &copied, 0, 1010, 1040), "the bit off");
        assert!(chained(&owners, &copied, 6, 3000, 3100));
        // A shader write of the same copy, its range one a card copy had.
        let shader = [(100usize, 200usize, 7u64), (1000, 1100, 5)];
        assert!(!chained(&shader, &[], 5, 1010, 1040));
        let blocked = |reads: &[Read]| blocked_reads(&written, &owners, &copied, || reads.iter().copied(), false);
        assert_eq!(blocked(&[Read::Copy(1010, 120, 40, 0, (7, 0, 5))]), None);
        assert_eq!(blocked(&[Read::Copy(1090, 120, 40, 0, (7, 0, 5))]), None, "over two of them");
        assert_eq!(blocked(&[Read::Copy(1010, 120, 40, 0, (7, 0, 0))]), Some(WHY_READ), "the bit off");
        assert_eq!(blocked(&[Read::Copy(1010, 120, 40, 0, (7, 0, 6))]), Some(WHY_READ), "into another copy");
        assert_eq!(blocked(&[Read::Copy(2010, 120, 40, 0, (7, 0, 5))]), Some(WHY_READ), "a shader write");
        assert_eq!(blocked(&[Read::Copy(1090, 5000, 960, 0, (7, 0, 5))]), Some(WHY_READ), "and a shader write");
        assert_eq!(blocked(&[Read::Copy(1010, 5000, 140, 0, (7, 0, 5))]), None, "past them nothing");
        let over_source = Read::Copy(1010, 180, 900, 0, (7, 0, 5));
        assert_eq!(blocked(&[over_source]), Some(WHY_READ), "copy 5's flights over the source");
        assert_eq!(blocked(&[Read::Copy(1010, 120, 40, 0, (0, CC_DST_TOUCHED, 0))]), Some(WHY_READ));
        assert_eq!(blocked(&[Read::Copy(1010, 120, 40, 0, (7, 0, 5)), Read::Run]), Some(WHY_RUN));
        // A copy fill after it lying whole in its destination is copied on
        // the card from its source (`Order::copy_fill_from_source`): no
        // wait. Before it, or reaching past it, it reads the destination's
        // bytes in the air and waits, as with the bit off.
        let chain = Read::Copy(1010, 120, 40, 0, (7, 0, 5));
        assert_eq!(blocked(&[chain, Read::CopyFill(1010, 40, FILL_ROOT)]), None);
        assert_eq!(blocked(&[chain, Read::CopyFill(1020, 10, FILL_ROOT)]), None, "inside it");
        assert_eq!(blocked(&[Read::CopyFill(1010, 40, FILL_ROOT), chain]), Some(WHY_READ), "before it");
        assert_eq!(blocked(&[chain, Read::CopyFill(1000, 60, FILL_ROOT)]), Some(WHY_READ), "past its start");
        assert_eq!(blocked(&[chain, Read::Fill(1010, 40, FILL_ROOT)]), Some(WHY_READ), "a fill of upload memory");
        let off = Read::Copy(1010, 120, 40, 0, (7, 0, 0));
        assert_eq!(blocked(&[off, Read::CopyFill(1010, 40, FILL_ROOT)]), Some(WHY_READ), "the bit off");
        // A copy done on the CPU into the same bytes is no source for it.
        let own = Read::Copy(1010, 3000, 40, 5, NO_CARD);
        assert_eq!(blocked(&[own, Read::CopyFill(1010, 40, FILL_ROOT)]), Some(WHY_READ));
        // A fill on the card: the same, with the copy fills bit only
        // (`Batch::card_fill` asks `copy_fill_from_source` with it).
        let card_fill = blocked(&[chain, Read::CardFill(5, 1010, 40)]);
        assert_eq!(card_fill, if super::order_copy_fills() { None } else { Some(WHY_READ) });
        assert_eq!(blocked(&[Read::CardFill(5, 1010, 40), chain]), Some(WHY_READ), "before it");
    }

    /// A destination looked at again moves to the end; the one looked at
    /// longest ago goes first, however often it was looked at before.
    #[test]
    fn copy_fill_destinations_keep_those_looked_at_last() {
        let mut dsts = Vec::new();
        assert!(note_dst_in(&mut dsts, (10, 20), 3));
        assert!(note_dst_in(&mut dsts, (30, 40), 3));
        assert!(!note_dst_in(&mut dsts, (10, 20), 3), "held");
        assert_eq!(dsts, [(30, 40), (10, 20)]);
        assert!(note_dst_in(&mut dsts, (50, 60), 3));
        assert!(note_dst_in(&mut dsts, (70, 80), 3));
        assert_eq!(dsts, [(10, 20), (50, 60), (70, 80)], "(30, 40) looked at longest ago");
        // One looked at every round of more than `most` others stays.
        let mut dsts = Vec::new();
        for round in 0..10 {
            note_dst_in(&mut dsts, (1, 2), 4);
            for k in 0..3 {
                note_dst_in(&mut dsts, (100 * round + 10 * k + 10, 100 * round + 10 * k + 15), 4);
            }
            assert!(dsts.contains(&(1, 2)), "round {round}");
        }
        assert!(note_dst_in(&mut Vec::new(), (1, 2), 0), "room for one at least");
    }

    /// A copy refused only by fills of upload memory lying whole in its
    /// destination is told apart from one that another fill refuses.
    #[test]
    fn a_destination_touched_only_by_plain_fills_inside_it_is_told() {
        // The copy at place 5 over [1000, 1100).
        let only = |fills: &[FillAt]| touched_by_plain_fills_only(fills, 1000, 1100, 5);
        assert!(only(&[(1000, 1100, 6, false), (1010, 1020, 9, false)]));
        assert!(only(&[(1000, 1100, 6, false), (1000, 1100, 7, true), (900, 1200, 2, false)]), "the others refuse not");
        assert!(!only(&[(1000, 1100, 6, false), (1090, 1110, 7, false)]), "one past its end");
        assert!(!only(&[(1000, 1100, 6, false), (1000, 1110, 7, true)]), "a copy fill past its end");
    }

    /// While the line holds a card copy's destination, a refresh of
    /// another copy of those bytes waits; the destination's own copy and
    /// other bytes do not.
    #[test]
    fn a_refresh_of_another_copy_of_a_card_copy_destination_waits() {
        let owners = [(1000usize, 1100usize, 5u64)];
        let written = [(1000usize, 1100usize)];
        let copied = [(1000usize, 1100usize, 5u64)];
        let blocked = |copied: &[crate::shadow::Owner], reads: &[Read]| {
            blocked_reads(&written, &owners, copied, || reads.iter().copied(), false)
        };
        assert_eq!(blocked(&copied, &[Read::Refresh(6, 900, 1001, 0)]), Some(WHY_READ));
        assert_eq!(blocked(&copied, &[Read::Refresh(6, 1099, 1200, 0)]), Some(WHY_READ));
        assert_eq!(blocked(&copied, &[Read::Refresh(5, 900, 1200, 0)]), None, "its own copy");
        assert_eq!(blocked(&copied, &[Read::Refresh(6, 1100, 1200, 0)]), None, "half open");
        assert_eq!(blocked(&copied, &[Read::Refresh(6, 0, 1000, 0)]), None);
        assert_eq!(blocked(&[], &[Read::Refresh(6, 900, 1200, 0)]), None, "no card copy in the air");
    }

    /// The aliased rule: another host copy of the destination refused
    /// only when the submission refreshes one over it or one is in place;
    /// with the rule off, any other copy is refused, as before.
    #[test]
    fn an_aliased_destination_is_refused_only_when_another_copy_reads_it_now() {
        let other = |in_place: bool, window: bool| crate::shadow::Holder {
            start: 0x1000,
            end: 0x2000,
            id: 6,
            in_place,
            window,
            carded: !window,
        };
        let (buffer, window, placed) = (other(false, false), other(false, true), other(true, false));
        assert_eq!(alias_rule(true, &[], false), Ok(false));
        assert_eq!(alias_rule(true, &[buffer], false), Ok(true));
        assert_eq!(alias_rule(true, &[buffer, window], false), Ok(true));
        assert_eq!(alias_rule(true, &[buffer], true), Err(CC_ALIAS), "refreshed by the submission");
        assert_eq!(alias_rule(true, &[], true), Err(CC_ALIAS), "refreshed, though no copy was found");
        assert_eq!(alias_rule(true, &[window, placed], false), Err(CC_ALIAS_IN_PLACE));
        assert_eq!(alias_rule(true, &[placed], true), Err(CC_ALIAS), "the refresh is said first");
        // The bit off: as `alias_free` and the refresh check were.
        assert_eq!(alias_rule(false, &[], false), Ok(false));
        assert_eq!(alias_rule(false, &[buffer], false), Err(CC_ALIAS));
        assert_eq!(alias_rule(false, &[placed], false), Err(CC_ALIAS));
        assert_eq!(alias_rule(false, &[], true), Err(CC_ALIAS));
    }

    /// A byte model of a card copy into host copy `d` whose destination a
    /// second host copy `o` holds too, over many random submissions, each
    /// with refreshes of either copy and at most one title buffer copy into
    /// the region, in a random order, and title CPU writes between them.
    /// The card side follows the code's decisions: `alias_rule`,
    /// `read_before` and `blocked_reads` (the alias guard) with the line's
    /// card copy in the air; a copy taken writes `d` ahead of the lists and
    /// title memory only at the landing; one refused waits for the landing
    /// and is done on the CPU. The reference does every copy on the CPU at
    /// its step. After each submission's steps both copies hold, over what
    /// it refreshed (what its lists may read), the reference's bytes; at the
    /// end title memory is the reference's. With the rule off nothing is
    /// taken while `o` holds bytes of the destination.
    #[test]
    fn an_aliased_card_copy_reaches_the_other_copy_only_through_its_landing() {
        #[derive(Clone, Copy, Debug)]
        enum S {
            RefreshD(usize, usize),
            RefreshO(usize, usize),
            Copy(usize, usize, u8),
        }
        const M: usize = 64;
        const BASE: usize = 0x4000;
        let (d_id, o_id) = (5u64, 6u64);
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = move |n: usize| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed % n as u64) as usize
        };
        let overlaps = |air: &[(usize, usize)], a: usize, b: usize| air.iter().any(|&(c, e)| c < b && a < e);
        // Every card copy in the air lands, in order: title memory takes
        // what the copy wrote into `d` (nothing else writes it there).
        let land = |air: &mut Vec<(usize, usize)>, title: &mut [u8], d: &[u8]| {
            for (a, b) in air.drain(..) {
                title[a..b].copy_from_slice(&d[a..b]);
            }
        };
        let (mut taken, mut refused_now, mut waited) = (0, 0, 0);
        for rule in [true, false] {
            for _ in 0..600 {
                let mut title: Vec<u8> = (0..M as u8).collect();
                let mut ref_title = title.clone();
                let (mut d, mut o) = (title.clone(), title.clone());
                let (mut ref_d, mut ref_o) = (title.clone(), title.clone());
                // `o` holds [o_lo, o_hi) of the region `d` holds.
                let o_lo = next(M / 2);
                let o_hi = o_lo + 1 + next(M - o_lo);
                let mut air: Vec<(usize, usize)> = Vec::new();
                for _ in 0..10 {
                    // The title's CPU between submissions, outside a copy in
                    // the air (a write there races the card, as a shader's).
                    for _ in 0..next(4) {
                        let at = next(M);
                        if !overlaps(&air, at, at + 1) {
                            let v = next(256) as u8;
                            (title[at], ref_title[at]) = (v, v);
                        }
                    }
                    let mut steps = Vec::new();
                    for _ in 0..1 + next(4) {
                        let a = next(M - 1);
                        let b = a + 1 + next(M - a);
                        if next(2) == 0 {
                            steps.push(S::RefreshD(a, b));
                        } else if a.max(o_lo) < b.min(o_hi) {
                            steps.push(S::RefreshO(a.max(o_lo), b.min(o_hi)));
                        }
                    }
                    if next(3) != 0 {
                        let a = next(M - 1);
                        let b = a + 1 + next(M - a);
                        steps.insert(next(steps.len() + 1), S::Copy(a, b, next(256) as u8));
                    }
                    let mut refreshes: Vec<crate::shadow::Owner> = Vec::new();
                    let mut places: Vec<usize> = Vec::new();
                    for (i, step) in steps.iter().enumerate() {
                        match *step {
                            S::RefreshD(a, b) => refreshes.push((BASE + a, BASE + b, d_id)),
                            S::RefreshO(a, b) => refreshes.push((BASE + a, BASE + b, o_id)),
                            S::Copy(..) => continue,
                        }
                        places.push(i);
                    }
                    // The submission's first wait: its refreshes against the
                    // line (the alias guard), and a copy into a destination
                    // in the air.
                    if !air.is_empty() {
                        let line: Vec<crate::shadow::Owner> =
                            air.iter().map(|&(a, b)| (BASE + a, BASE + b, d_id)).collect();
                        let mut written = Vec::new();
                        join_ranges(&mut written, line.iter().map(|&(a, b, _)| (a, b)));
                        let reads: Vec<Read> = refreshes.iter().map(|&(f, t, id)| Read::Refresh(id, f, t, 0)).collect();
                        let into = steps.iter().any(|s| matches!(*s, S::Copy(a, b, _) if overlaps(&air, a, b)));
                        if blocked_reads(&written, &line, &line, || reads.iter().copied(), false).is_some() || into {
                            waited += 1;
                            land(&mut air, &mut title, &d);
                        }
                    }
                    for (i, step) in steps.iter().enumerate() {
                        match *step {
                            S::RefreshD(a, b) => {
                                ref_d[a..b].copy_from_slice(&ref_title[a..b]);
                                for x in a..b {
                                    // Declared written: no refresh writes it
                                    // until the landing.
                                    if !overlaps(&air, x, x + 1) {
                                        d[x] = title[x];
                                    }
                                }
                            }
                            S::RefreshO(a, b) => {
                                assert!(!overlaps(&air, a, b), "another copy refreshed over a card copy in the air");
                                ref_o[a..b].copy_from_slice(&ref_title[a..b]);
                                o[a..b].copy_from_slice(&title[a..b]);
                            }
                            S::Copy(a, b, v) => {
                                ref_title[a..b].fill(v);
                                let others: Vec<crate::shadow::Holder> = (o_lo < b && a < o_hi)
                                    .then_some(crate::shadow::Holder {
                                        start: (BASE + o_lo) as u64,
                                        end: (BASE + o_hi) as u64,
                                        id: o_id,
                                        in_place: false,
                                        window: false,
                                        carded: true,
                                    })
                                    .into_iter()
                                    .collect();
                                let (dst, end) = (BASE + a, BASE + b);
                                let elsewhere = refreshes.iter().any(|&(f, t, of)| of != d_id && f < end && dst < t);
                                let ruled = alias_rule(rule, &others, elsewhere);
                                if ruled.is_ok() && !read_before(&refreshes, &places, d_id, dst, end, i) {
                                    if ruled == Ok(true) {
                                        assert!(rule, "taken with the rule off");
                                        taken += 1;
                                    }
                                    // On the card, into `d` only, ahead of the
                                    // lists; the flight declares it.
                                    d[a..b].fill(v);
                                    air.push((a, b));
                                } else {
                                    if rule && ruled == Err(CC_ALIAS) && !others.is_empty() {
                                        refused_now += 1;
                                    }
                                    // Waits for the flights, then on the CPU.
                                    land(&mut air, &mut title, &d);
                                    title[a..b].fill(v);
                                }
                            }
                        }
                    }
                    // What the submission's lists read: each copy's buffer
                    // over what it refreshed.
                    for step in &steps {
                        match *step {
                            S::RefreshD(a, b) => assert_eq!(d[a..b], ref_d[a..b], "d's shaders read {a}..{b}"),
                            S::RefreshO(a, b) => assert_eq!(o[a..b], ref_o[a..b], "o's shaders read {a}..{b}"),
                            S::Copy(..) => {}
                        }
                    }
                }
                land(&mut air, &mut title, &d);
                assert_eq!(title, ref_title, "title memory after the last landing");
            }
        }
        assert!(taken > 100 && refused_now > 100 && waited > 100, "{taken} {refused_now} {waited}");
    }

    /// The holders bit's pieces: a fill from a destination in the air from
    /// the copy whose entry holds it whole, with other copies over it only
    /// as card copy destinations; a chain only behind the destination's
    /// copy alone; a shader write waits over another copy's card copy
    /// destination; a refresh waits only for bytes another copy's card copy
    /// destination holds that its own entries do not.
    #[test]
    fn the_holders_bit_waits_only_where_a_copy_was_not_written() {
        let copied = [(1000usize, 1100usize, 5u64), (1000, 1050, 6), (1200, 1300, 5)];
        let mut owners = copied.to_vec();
        owners.extend([(5000, 6000, 7), (1250, 1260, 5), (1280, 1290, 9)]);
        assert_eq!(copied_holder_any(&copied, &owners, 1010, 1040), Some(5));
        assert_eq!(copied_holder_any(&copied, &owners, 1210, 1260), Some(5), "its own shader write");
        assert_eq!(copied_holder_any(&copied, &owners, 1210, 1285), None, "another copy's shader write");
        assert_eq!(copied_holder_any(&copied, &owners, 1090, 1210), None, "no entry holds it whole");
        assert_eq!(copied_holder_any(&copied, &owners, 1040, 1040), None, "no bytes");
        assert_eq!(copied_holder(&copied, &owners, 1010, 1040), None, "the bit off: 6's entry is another copy's");
        assert_eq!(copied_holder(&copied, &owners, 1210, 1260), Some(5));
        assert!(copied_holder_is(&copied, &owners, 1010, 1040, 6));
        assert!(!copied_holder_is(&copied, &owners, 1010, 1060, 6), "past 6's part");
        // A chain behind holders' entries is no chain.
        assert!(!chained(&owners, &copied, 5, 1000, 1100));
        assert!(chained(&owners, &copied, 5, 1060, 1100), "past 6's part");
        // Shader writes.
        assert_eq!(shader_write_waits(&copied, 5, 1060, 1100), None, "the destination's copy alone");
        assert_eq!(shader_write_waits(&copied, 5, 1040, 1100), Some((1040, 1050)), "over 6's part");
        assert_eq!(shader_write_waits(&copied, 6, 1040, 1045), Some((1040, 1045)));
        assert_eq!(shader_write_waits(&copied, 9, 1100, 1200), None, "half open");
        assert_eq!(shader_write_waits(&copied, 9, 1250, 1251), Some((1250, 1251)), "another copy's alone");
        // The guard.
        assert_eq!(refresh_waits(&copied, 6, 1000, 1050, true), None, "6 was written there");
        assert_eq!(refresh_waits(&copied, 6, 1000, 1050, false), Some((1000, 1050)), "the bit off");
        assert_eq!(refresh_waits(&copied, 6, 990, 1080, true), Some((1050, 1080)));
        assert_eq!(refresh_waits(&copied, 6, 1210, 1220, true), Some((1210, 1220)));
        assert_eq!(refresh_waits(&copied, 5, 900, 1400, true), None, "its own");
        assert_eq!(refresh_waits(&copied, 9, 1100, 1200, true), None, "half open");
        let split = [(1000usize, 1100usize, 5u64), (1000, 1030, 6), (1030, 1060, 6), (1070, 1100, 6)];
        assert_eq!(refresh_waits(&split, 6, 1000, 1100, true), Some((1060, 1070)), "pieces joined, one gap");
        // A holder refreshed over the destination refuses the copy only if
        // the copy does not write it or it is read only before.
        // Copy at place 5 over [1000, 1100): 6 refreshed before it only, 8
        // after it only.
        let refreshes = [(1000usize, 1100usize, 6u64), (1000, 1100, 8u64)];
        let places = [2usize, 9];
        let refused = |written: &[u64], of: u64| holder_refused(&refreshes, &places, written, of, (1000, 1100), 5);
        assert!(refused(&[6, 8], 6), "read before the copy only");
        assert!(!refused(&[6, 8], 8), "read after it: it holds the copy's bytes");
        assert!(refused(&[6], 8), "not written");
        assert!(refused(&[6, 8], 9), "not written");
    }

    /// A byte model of card copies into a destination that several host
    /// copies hold (`d`, the destination's copy, and holders that may be
    /// written or not: one not write-watched, one dropped while card copies
    /// that wrote it are in the air, one made in the middle), over many
    /// random submissions, each with refreshes of any holder (the bytes its
    /// shaders read), at most one shader write through a holder (after its
    /// refresh), at most one title buffer copy into the region and copy
    /// fills of it, in a random order, with title CPU writes between
    /// submissions outside what is in the air. The code decides: the
    /// candidate (`alias_rule`, `read_before`, `holder_refused`, the
    /// holders `writable`, `fill_touches`, a shader write over it), the
    /// first wait (`blocked_reads_as`: the guard `refresh_waits`,
    /// `shader_write_waits`, `chained`, `copied_holder_any`), at the step
    /// `chained`, and for the copy fills `copy_fill_source`,
    /// `copied_holder_is` (or `copied_holder`). A copy taken updates and
    /// declares every host copy it writes (`Shadow::update` goes around
    /// declared bytes) and writes them ahead of the lists; one refused, or
    /// one that falls back at its step, waits for what it needs and is done
    /// on the CPU. The relay lands flights between any steps (after the
    /// submission's look), each merging every range its flight declared of
    /// each host copy by difference against that copy's reference
    /// (`merge_piece`), from that copy as it was at the end of its flight
    /// or of any later one, byte by byte. A refresh of a copy over what it
    /// has declared puts title bytes that differ from its reference into
    /// the copy and the reference (`Shadow::merge_under_writes`, which takes
    /// them for the title CPU's). The reference does every copy on the CPU
    /// at its step, every refresh at its step, and the shader write after
    /// the steps. Checked: every fill reads the reference's bytes; after
    /// each submission every host copy holds the reference's bytes over
    /// what it refreshed (what its lists read); after every landing title
    /// memory holds the reference's bytes wherever nothing in the air or of
    /// the submission being prepared declared them (a title CPU read); at
    /// the end all of it; and no refresh ever found a reference unlike
    /// title memory under a declared range. With the holders bit off, and
    /// with the chains bit off, the same. (A refresh of a copy over bytes
    /// another copy's shaders write in the air is not made: that refresh
    /// takes title memory from before those shaders with the bit or
    /// without, as for any two host copies of the same bytes.)
    #[test]
    fn card_copies_into_several_holders_read_what_the_cpu_order_gives() {
        #[derive(Clone, Copy, Debug)]
        enum S {
            Refresh(usize, usize, usize),
            /// A refresh and a shader write of the same bytes.
            Write(usize, usize, usize),
            Copy(usize, usize, usize),
            Fill(usize, usize),
        }
        struct H {
            id: u64,
            lo: usize,
            hi: usize,
            alive: bool,
            unwatched: bool,
            buf: Vec<u8>,
            held: Vec<u8>,
            ref_buf: Vec<u8>,
        }
        /// A flight: its shaders write the source; its card copies' writes
        /// and its shader writes (holder, from, to); every holder's buffer
        /// when it had run.
        struct F {
            source: bool,
            writes: Vec<(usize, usize, usize)>,
            shader: Vec<(usize, usize, usize)>,
            after: Vec<Vec<u8>>,
        }
        const M: usize = 64;
        const NS: usize = 48;
        const BASE: usize = 0x40_000;
        const BASE_S: usize = 0x10_000;
        let s_id = 7u64;
        let mut seed = 0x51_7cc1_b727_220au64;
        let mut next = move |n: usize| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed % n as u64) as usize
        };
        type Ours<'a> = &'a [(usize, usize, usize)];
        let declared = |air: &[F], ours: Ours, h: usize, k: usize| {
            air.iter()
                .flat_map(|f| f.writes.iter().chain(&f.shader))
                .chain(ours)
                .any(|&(g, a, e)| g == h && a <= k && k < e)
        };
        let any_declared = |air: &[F], ours: Ours, k: usize| {
            air.iter().flat_map(|f| f.writes.iter().chain(&f.shader)).chain(ours).any(|&(_, a, e)| a <= k && k < e)
        };
        // Bytes other copies' shaders than `h`'s write in the air.
        let others_shaders = |air: &[F], h: usize, a: usize, b: usize| {
            air.iter().flat_map(|f| f.shader.iter()).any(|&(g, c, e)| g != h && c < b && a < e)
        };
        let line = |air: &[F], hs: &[H]| {
            let mut owners: Vec<crate::shadow::Owner> = Vec::new();
            let mut copied: Vec<crate::shadow::Owner> = Vec::new();
            for f in air {
                if f.source {
                    owners.push((BASE_S, BASE_S + NS, s_id));
                }
                for &(h, a, e) in &f.writes {
                    owners.push((BASE + a, BASE + e, hs[h].id));
                    copied.push((BASE + a, BASE + e, hs[h].id));
                }
                for &(h, a, e) in &f.shader {
                    owners.push((BASE + a, BASE + e, hs[h].id));
                }
            }
            let mut written = Vec::new();
            join_ranges(&mut written, owners.iter().map(|&(a, e, _)| (a, e)));
            (written, owners, copied)
        };
        // A refresh of `h` over `[a, b)`: what it has declared keeps its
        // bytes but for those title memory changed under it (as the title
        // CPU's), the rest takes title memory on both sides. Counts what
        // it put in under a declared range.
        let refresh = |hs: &mut [H], air: &[F], ours: Ours, title: &[u8], (h, a, b): (usize, usize, usize)| {
            let mut put = 0;
            for k in a..b {
                if !declared(air, ours, h, k) {
                    (hs[h].buf[k], hs[h].held[k]) = (title[k], title[k]);
                } else if hs[h].held[k] != title[k] {
                    (hs[h].buf[k], hs[h].held[k]) = (title[k], title[k]);
                    put += 1;
                }
            }
            put
        };
        let mut n = [0usize; 15];
        let (taken, with_holders, holder_writes, refresh_free, write_waited, chained_n) = (0, 1, 2, 3, 4, 5);
        let (shader_writes, fell_back, from_copied, dropped_in_air, late_seen, landed_between) = (6, 7, 8, 9, 10, 11);
        let (put_under, holders_chain_refused, chain_withheld) = (12, 13, 14);
        // Quiet: nothing lands between steps and the holder made mid-run
        // comes early, so that card copies into a destination in the air
        // meet holders the earlier ones did not write.
        let configs =
            [(true, true, false), (true, false, false), (false, true, false), (false, false, false), (true, true, true)];
        for (holders, chains, quiet) in configs {
            for trial in 0..1500 {
                let mut title: Vec<u8> = (0..M as u8).collect();
                let mut ref_title = title.clone();
                let mut card_s: Vec<u8> = (0..NS as u8).map(|v| v | 0x80).collect();
                let span = |next: &mut dyn FnMut(usize) -> usize| {
                    let lo = next(M - 1);
                    (lo, lo + 1 + next(M - lo))
                };
                let holder = |id: u64, (lo, hi): (usize, usize), alive: bool, unwatched: bool, title: &[u8]| H {
                    id,
                    lo,
                    hi,
                    alive,
                    unwatched,
                    buf: if alive { title.to_vec() } else { vec![0xee; M] },
                    held: title.to_vec(),
                    ref_buf: title.to_vec(),
                };
                let mut hs: Vec<H> = Vec::new();
                hs.push(holder(5, (0, M), true, false, &title));
                let spans = [span(&mut next), span(&mut next), span(&mut next)];
                let unwatched = next(3) == 0;
                hs.push(holder(6, spans[0], true, false, &title));
                hs.push(holder(8, spans[1], true, unwatched, &title));
                hs.push(holder(9, spans[2], false, false, &title));
                let (drop_at, make_at) = (next(14), next(14));
                let make_at = if quiet { 1 + make_at % 4 } else { make_at };
                let mut air: Vec<F> = Vec::new();
                // The oldest lands: every range its flight declared of each
                // host copy, from that copy as it was after this flight or a
                // later one.
                let land_one = |air: &mut Vec<F>,
                                hs: &mut [H],
                                title: &mut [u8],
                                next: &mut dyn FnMut(usize) -> usize,
                                late: &mut usize| {
                    if air.is_empty() {
                        return;
                    }
                    let ranges: Vec<(usize, usize, usize)> = air[0].writes.iter().chain(&air[0].shader).copied().collect();
                    for (h, a, e) in ranges {
                        // Each byte from the flight it was fetched after.
                        let now: Vec<u8> = (a..e).map(|k| air[next(air.len())].after[h][k]).collect();
                        *late += now.iter().zip(&air[0].after[h][a..e]).filter(|(x, y)| x != y).count();
                        crate::shadow::merge_piece(&now, &mut hs[h].held[a..e], &mut title[a..e]);
                    }
                    air.remove(0);
                };
                for sub in 0..14 {
                    if sub == drop_at && hs[1].alive {
                        hs[1].alive = false;
                        if air.iter().any(|f| f.writes.iter().any(|w| w.0 == 1)) {
                            n[dropped_in_air] += 1;
                        }
                    }
                    if sub == make_at && !hs[3].alive {
                        hs[3].alive = true;
                    }
                    // The title's CPU, outside what is in the air.
                    for _ in 0..next(4) {
                        let k = next(M);
                        if !any_declared(&air, &[], k) {
                            let v = next(0x80) as u8;
                            (title[k], ref_title[k]) = (v, v);
                        }
                    }
                    let alive: Vec<usize> = (0..hs.len()).filter(|&h| hs[h].alive).collect();
                    let air_writes: Vec<(usize, usize)> =
                        air.iter().flat_map(|f| f.writes.iter().map(|w| (w.1, w.2))).collect();
                    // In or over a card copy in the air, often.
                    let pick = |next: &mut dyn FnMut(usize) -> usize, lo: usize, hi: usize| {
                        let (a, e) = match air_writes.get(next(2 * air_writes.len() + 1)) {
                            Some(&(a, e)) if a.max(lo) < e.min(hi) => (a.max(lo), e.min(hi)),
                            _ => (lo, hi),
                        };
                        let f = a + next(e - a);
                        (f, f + 1 + next(e - f))
                    };
                    let mut steps: Vec<S> = Vec::new();
                    // The shader write, last: its snapshot is taken after
                    // the steps (`crate::shadow::take_snapshots`), its
                    // shaders run after them.
                    let mut write = None;
                    if next(3) == 0 {
                        let h = alive[next(alive.len())];
                        let (a, b) = pick(&mut next, hs[h].lo, hs[h].hi);
                        if !others_shaders(&air, h, a, b) {
                            write = Some(S::Write(h, a, b));
                        }
                    }
                    for _ in 0..next(5) {
                        let h = alive[next(alive.len())];
                        let (a, b) = pick(&mut next, hs[h].lo, hs[h].hi);
                        // Not over another copy's shader write, in the air
                        // or this submission's.
                        let over_write = matches!(write, Some(S::Write(g, c, e)) if g != h && c < b && a < e);
                        if !others_shaders(&air, h, a, b) && !over_write {
                            steps.insert(next(steps.len() + 1), S::Refresh(h, a, b));
                        }
                    }
                    if next(4) != 0 {
                        let len = 1 + next(24);
                        let x = match air_writes.get(next(2 * air_writes.len() + 1)) {
                            Some(&(a, e)) => (a + next(e - a)).min(M - len),
                            None => next(M - len + 1),
                        };
                        steps.insert(next(steps.len() + 1), S::Copy(next(NS - len + 1), x, len));
                    }
                    for _ in 0..next(3) {
                        let (a, b) = pick(&mut next, 0, M);
                        steps.insert(next(steps.len() + 1), S::Fill(a, b));
                    }
                    steps.extend(write);
                    // What the code's candidate says of the copy.
                    let (_, owners0, _) = line(&air, &hs);
                    let source_flying = owners0.iter().any(|o| o.2 == s_id);
                    let fills: Vec<FillAt> = steps
                        .iter()
                        .enumerate()
                        .filter_map(|(i, s)| match *s {
                            S::Fill(a, b) => Some((BASE + a, BASE + b, i + 1, true)),
                            _ => None,
                        })
                        .collect();
                    let refreshes: Vec<crate::shadow::Owner> = steps
                        .iter()
                        .filter_map(|s| match *s {
                            S::Refresh(h, a, b) | S::Write(h, a, b) => Some((BASE + a, BASE + b, hs[h].id)),
                            _ => None,
                        })
                        .collect();
                    let places: Vec<usize> = steps
                        .iter()
                        .enumerate()
                        .filter_map(|(i, s)| matches!(s, S::Refresh(..) | S::Write(..)).then_some(i + 1))
                        .collect();
                    let mut cand: Option<((u64, u8, u64), Vec<usize>)> = None;
                    for (i, step) in steps.iter().enumerate() {
                        let S::Copy(_, x, len) = *step else {
                            continue;
                        };
                        let (dst, end) = (BASE + x, BASE + x + len);
                        let found: Vec<(usize, crate::shadow::Holder)> = alive
                            .iter()
                            .filter(|&&h| h != 0 && hs[h].lo < x + len && x < hs[h].hi)
                            .map(|&h| {
                                let o = crate::shadow::Holder {
                                    start: (BASE + hs[h].lo) as u64,
                                    end: (BASE + hs[h].hi) as u64,
                                    id: hs[h].id,
                                    in_place: false,
                                    window: true,
                                    carded: h % 2 == 1,
                                };
                                (h, o)
                            })
                            .collect();
                        let others: Vec<crate::shadow::Holder> = found.iter().map(|f| f.1).collect();
                        let written: Vec<usize> = if holders {
                            found.iter().filter(|(h, o)| writable(o, hs[*h].unwatched)).map(|f| f.0).collect()
                        } else {
                            Vec::new()
                        };
                        let ids: Vec<u64> = written.iter().map(|&h| hs[h].id).collect();
                        let elsewhere = refreshes.iter().any(|&(a, e, of)| {
                            of != 5
                                && a < end
                                && dst < e
                                && (!holders || holder_refused(&refreshes, &places, &ids, of, (dst, end), i + 1))
                        });
                        // A shader write of the submission over it
                        // (`copy_alone`).
                        let written_over = matches!(write, Some(S::Write(_, a, b)) if a < x + len && x < b);
                        let card = if !source_flying {
                            NO_CARD
                        } else if fill_touches(&fills, dst, end, i + 1) || written_over {
                            (0, CC_DST_TOUCHED, 0)
                        } else if alias_rule(true, &others, elsewhere).is_err()
                            || read_before(&refreshes, &places, 5, dst, end, i + 1)
                        {
                            (0, CC_ALIAS, 0)
                        } else {
                            // `submission_reads`: no chain for one that
                            // writes holders.
                            let parts = written.iter().any(|&h| hs[h].lo < x + len && x < hs[h].hi);
                            let (_, _, copied) = line(&air, &hs);
                            let in_air = copied.iter().any(|o| o.0 < end && dst < o.1);
                            n[chain_withheld] += usize::from(chains && parts && in_air);
                            (s_id, 0, if chains && !parts { 5 } else { 0 })
                        };
                        cand = Some((card, written));
                    }
                    let mut reads: Vec<Read> = Vec::new();
                    for s in &steps {
                        match *s {
                            S::Refresh(h, a, b) => reads.push(Read::Refresh(hs[h].id, BASE + a, BASE + b, 0)),
                            S::Write(h, a, b) => {
                                reads.push(Read::Refresh(hs[h].id, BASE + a, BASE + b, 0));
                                reads.push(Read::Written(hs[h].id, BASE + a, BASE + b));
                            }
                            S::Copy(sa, x, len) => {
                                let card = cand.as_ref().map_or(NO_CARD, |c| c.0);
                                reads.push(Read::Copy(BASE + x, BASE_S + sa, len, 0, card));
                            }
                            S::Fill(a, b) => reads.push(Read::CopyFill(BASE + a, b - a, FILL_ROOT)),
                        }
                    }
                    // A copy that may be done on the card into a destination in
                    // the air that holders' card copies wrote: no chain.
                    if let (Some(((id, ..), _)), Some(&S::Copy(_, x, len))) =
                        (cand.as_ref(), steps.iter().find(|s| matches!(s, S::Copy(..))))
                    {
                        let (_, _, copied) = line(&air, &hs);
                        let over = copied.iter().any(|o| o.2 != 5 && o.0 < BASE + x + len && BASE + x < o.1);
                        n[holders_chain_refused] += usize::from(*id != 0 && chains && over);
                    }
                    // The first wait: until nothing read is blocked.
                    loop {
                        let (written, owners, copied) = line(&air, &hs);
                        let blocked =
                            blocked_reads_as(holders, &written, &owners, &copied, || reads.iter().copied(), false);
                        if blocked.is_none() {
                            break;
                        }
                        if let Some(S::Write(h, a, b)) = write
                            && copied.iter().any(|&(c, e, of)| of != hs[h].id && c < BASE + b && BASE + a < e)
                            && blocked_reads_as(holders, &written, &owners, &copied, || {
                                reads.iter().copied().filter(|r| matches!(r, Read::Written(..)))
                            }, false)
                            .is_some()
                        {
                            n[write_waited] += 1;
                        }
                        land_one(&mut air, &mut hs, &mut title, &mut next, &mut n[late_seen]);
                    }
                    // Refreshes over other copies' card copies in the air
                    // that the guard let go.
                    {
                        let (_, _, copied) = line(&air, &hs);
                        for s in &steps {
                            if let S::Refresh(h, a, b) | S::Write(h, a, b) = *s
                                && copied.iter().any(|&(c, e, of)| of != hs[h].id && c < BASE + b && BASE + a < e)
                            {
                                n[refresh_free] += 1;
                            }
                        }
                    }
                    // The look the steps go by.
                    let (_, look_owners, look_copied) = line(&air, &hs);
                    let mut ours: Vec<(usize, usize, usize)> = Vec::new();
                    let mut done: Vec<(usize, usize, usize)> = Vec::new();
                    let copy_dsts: Vec<(usize, usize)> = steps
                        .iter()
                        .filter_map(|s| match *s {
                            S::Copy(_, x, len) => Some((x, x + len)),
                            _ => None,
                        })
                        .collect();
                    for step in &steps {
                        if next(4) == 0 && !air.is_empty() && !quiet {
                            n[landed_between] += 1;
                            land_one(&mut air, &mut hs, &mut title, &mut next, &mut n[late_seen]);
                            for k in 0..M {
                                if !any_declared(&air, &ours, k) {
                                    let what = format!("trial {trial}: title byte {k} after a landing between steps");
                                    assert_eq!(title[k], ref_title[k], "{what}");
                                }
                            }
                        }
                        match *step {
                            S::Refresh(h, a, b) | S::Write(h, a, b) => {
                                let src = ref_title[a..b].to_vec();
                                hs[h].ref_buf[a..b].copy_from_slice(&src);
                                n[put_under] += refresh(&mut hs, &air, &ours, &title, (h, a, b));
                                // Declared: the snapshot takes what no range
                                // declared yet (just refreshed).
                                if matches!(step, S::Write(..)) {
                                    ours.push((h, a, b));
                                }
                            }
                            S::Copy(sa, x, len) => {
                                let src = card_s[sa..sa + len].to_vec();
                                ref_title[x..x + len].copy_from_slice(&src);
                                let (dst, end) = (BASE + x, BASE + x + len);
                                let (card, written) = cand.clone().expect("the copy's candidate");
                                let source = look_owners.iter().any(|o| o.2 == s_id);
                                let into = look_owners.iter().any(|o| o.0 < end && dst < o.1);
                                // `holder_parts`.
                                let also: Vec<(usize, usize, usize)> = written
                                    .iter()
                                    .map(|&h| (h, x.max(hs[h].lo), (x + len).min(hs[h].hi)))
                                    .filter(|w| w.1 < w.2)
                                    .collect();
                                let behind = into && chains && chained(&look_owners, &look_copied, 5, dst, end);
                                if card.0 != 0 && (source || into) {
                                    if !source || (into && (!behind || !also.is_empty())) {
                                        // Waits at its step, then on the CPU.
                                        n[fell_back] += 1;
                                        let touching = |air: &[F]| {
                                            air.iter().any(|f| {
                                                f.source
                                                    || f.writes.iter().chain(&f.shader).any(|w| w.1 < x + len && x < w.2)
                                            })
                                        };
                                        while touching(&air) {
                                            land_one(&mut air, &mut hs, &mut title, &mut next, &mut n[late_seen]);
                                        }
                                        title[x..x + len].copy_from_slice(&src);
                                        continue;
                                    }
                                    n[taken] += 1;
                                    n[chained_n] += usize::from(behind);
                                    n[with_holders] += usize::from(!also.is_empty());
                                    n[holder_writes] += also.len();
                                    for &(h, a, e) in std::iter::once(&(0, x, x + len)).chain(&also) {
                                        // `Shadow::update` and `Shadow::writing`.
                                        n[put_under] += refresh(&mut hs, &air, &ours, &title, (h, a, e));
                                        ours.push((h, a, e));
                                        hs[h].buf[a..e].copy_from_slice(&card_s[sa + (a - x)..sa + (e - x)]);
                                    }
                                    done.push((dst, BASE_S + sa, len));
                                } else {
                                    let (written, ..) = line(&air, &hs);
                                    assert!(
                                        !super::touches(&written, dst, end) && !air.iter().any(|f| f.source),
                                        "a copy on the CPU over what is in the air"
                                    );
                                    title[x..x + len].copy_from_slice(&src);
                                }
                            }
                            S::Fill(a, b) => {
                                let (src, len) = (BASE + a, b - a);
                                let copy_dst = copy_dsts.iter().any(|&(c, e)| c < b && a < e);
                                let from_d = if holders {
                                    copied_holder_is(&look_copied, &look_owners, src, src + len, 5)
                                } else {
                                    copied_holder(&look_copied, &look_owners, src, src + len) == Some(5)
                                };
                                let got = if let Some((_, from)) = copy_fill_source(done.iter().copied(), src, len) {
                                    card_s[from - BASE_S..from - BASE_S + len].to_vec()
                                } else if from_d && !copy_dst {
                                    n[from_copied] += usize::from(look_copied.iter().any(|o| o.2 != 5));
                                    hs[0].buf[a..b].to_vec()
                                } else {
                                    let touched = |air: &[F]| {
                                        air.iter().any(|f| f.writes.iter().chain(&f.shader).any(|w| w.1 < b && a < w.2))
                                    };
                                    while touched(&air) {
                                        land_one(&mut air, &mut hs, &mut title, &mut next, &mut n[late_seen]);
                                    }
                                    title[a..b].to_vec()
                                };
                                assert_eq!(
                                    got,
                                    ref_title[a..b],
                                    "holders {holders} chains {chains} trial {trial}: fill {a}..{b} in {steps:?}"
                                );
                            }
                        }
                    }
                    // What the lists read: each host copy over what it
                    // refreshed.
                    for step in &steps {
                        if let S::Refresh(h, a, b) | S::Write(h, a, b) = *step {
                            assert_eq!(
                                hs[h].buf[a..b],
                                hs[h].ref_buf[a..b],
                                "holders {holders} chains {chains} trial {trial}: copy {} read {a}..{b} in {steps:?}",
                                hs[h].id
                            );
                        }
                    }
                    // Then their shaders write.
                    let mut shader = Vec::new();
                    if let Some(S::Write(h, a, b)) = write {
                        n[shader_writes] += 1;
                        for k in a..b {
                            let v = next(0x100) as u8;
                            (hs[h].buf[k], hs[h].ref_buf[k], ref_title[k]) = (v, v, v);
                        }
                        ours.retain(|&w| w != (h, a, b));
                        shader.push((h, a, b));
                    }
                    let source = next(3) != 0;
                    if source {
                        for _ in 0..1 + next(6) {
                            card_s[next(NS)] = 0x80 | next(0x80) as u8;
                        }
                    }
                    if source || !ours.is_empty() || !shader.is_empty() {
                        let after = hs.iter().map(|h| h.buf.clone()).collect();
                        air.push(F { source, writes: ours, shader, after });
                    }
                    for _ in 0..next(3) {
                        land_one(&mut air, &mut hs, &mut title, &mut next, &mut n[late_seen]);
                        for k in 0..M {
                            if !any_declared(&air, &[], k) {
                                let what = format!("holders {holders} chains {chains} trial {trial}: title byte {k}");
                                assert_eq!(title[k], ref_title[k], "{what}");
                            }
                        }
                    }
                }
                while !air.is_empty() {
                    land_one(&mut air, &mut hs, &mut title, &mut next, &mut n[late_seen]);
                }
                let what = format!("holders {holders} chains {chains} trial {trial}: title memory at the end");
                assert_eq!(title, ref_title, "{what}");
            }
        }
        assert_eq!(n[put_under], 0, "a reference unlike title memory under a declared range: {n:?}");
        assert!(
            n[taken] > 3000 && n[with_holders] > 1000 && n[holder_writes] > 1500 && n[refresh_free] > 100,
            "{n:?}"
        );
        assert!(n[chained_n] > 100 && n[holders_chain_refused] > 20 && n[from_copied] > 50, "{n:?}");
        assert!(n[chain_withheld] > 100, "{n:?}");
        assert!(n[shader_writes] > 5000 && n[write_waited] > 50 && n[dropped_in_air] > 10, "{n:?}");
        assert!(n[late_seen] > 300 && n[landed_between] > 2000, "{n:?}");
    }

    /// A card copy's offsets lie whole in both copies and their buffers,
    /// or there are none.
    #[test]
    fn a_card_copy_lies_whole_in_both_copies() {
        let s = (0x10_0000u64, 0x2_0000u64, 0x2_0000u64);
        let d = (0x50_0100u64, 0x300u64, 0x1_0000u64);
        assert_eq!(card_copy_region(s, d, 0x10_0000, 0x50_0100, 0x300), Some((0, 0, 0x300)));
        assert_eq!(card_copy_region(s, d, 0x11_fd00, 0x50_0100, 0x300), Some((0x1_fd00, 0, 0x300)));
        assert_eq!(card_copy_region(s, d, 0x10_0010, 0x50_0200, 0x200), Some((0x10, 0x100, 0x200)));
        // No bytes; past either copy's end; below either's start.
        assert_eq!(card_copy_region(s, d, 0x10_0000, 0x50_0100, 0), None);
        assert_eq!(card_copy_region(s, d, 0x11_fd01, 0x50_0100, 0x300), None);
        assert_eq!(card_copy_region(s, d, 0x10_0000, 0x50_0101, 0x300), None);
        assert_eq!(card_copy_region(s, d, 0xf_ffff, 0x50_0100, 0x10), None);
        assert_eq!(card_copy_region(s, d, 0x10_0000, 0x50_00ff, 0x10), None);
        // Overflows.
        assert_eq!(card_copy_region(s, d, u64::MAX, 0x50_0100, 2), None);
        assert_eq!(card_copy_region(s, d, 0x10_0000, 0x50_0100, u64::MAX), None);
        assert_eq!(card_copy_region((0, u64::MAX, u64::MAX), (0, u64::MAX, u64::MAX), u64::MAX - 1, 0, 2), None);
        // A copy longer than its buffer.
        assert_eq!(card_copy_region((0x10_0000, 0x2_0001, 0x2_0000), d, 0x10_0000, 0x50_0100, 0x10), None);
        assert_eq!(card_copy_region(s, (0x50_0100, 0x300, 0x2ff), 0x10_0000, 0x50_0100, 0x10), None);
    }

    /// The line's card copy destinations, rebuilt after a landing, are
    /// those of the flights still in it, whatever lands.
    #[test]
    fn the_lines_card_copies_are_those_of_the_flights_in_it() {
        let mut x = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = move |n: u64| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x % n
        };
        for _ in 0..200 {
            let mut flights: std::collections::VecDeque<Vec<(usize, usize, u64)>> = Default::default();
            let mut copied: Vec<(usize, usize, u64)> = Vec::new();
            for _ in 0..40 {
                if next(3) > 0 {
                    let flight: Vec<(usize, usize, u64)> = (0..next(3))
                        .map(|_| {
                            let a = next(1000) as usize;
                            (a, a + next(40) as usize, next(4))
                        })
                        .collect();
                    copied.extend(flight.iter().copied().filter(|o| o.0 < o.1));
                    flights.push_back(flight);
                } else {
                    for _ in 0..=next(flights.len() as u64 + 1) {
                        flights.pop_front();
                    }
                    copied = rebuild_copied(flights.iter().flatten().copied());
                }
                let mut want: Vec<(usize, usize, u64)> = flights.iter().flatten().copied().filter(|o| o.0 < o.1).collect();
                let mut have = copied.clone();
                want.sort_unstable();
                have.sort_unstable();
                assert_eq!(have, want);
            }
        }
    }

    /// The line's owners hold exactly its joined ranges, whatever flights
    /// join it and however many land from its front.
    #[test]
    fn the_owners_hold_the_lines_joined_ranges() {
        let mut x = 0x2545_f491_4f6c_dd1du64;
        let mut next = move |n: u64| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x % n
        };
        for _ in 0..200 {
            let mut flights: std::collections::VecDeque<Vec<(usize, usize, u64)>> = Default::default();
            let (mut owners, mut written): (Vec<(usize, usize, u64)>, Vec<(usize, usize)>) = (Vec::new(), Vec::new());
            for _ in 0..40 {
                if next(3) > 0 {
                    // A flight joins (`execute_late`): some ranges, some
                    // empty, of a few copies.
                    let back: Vec<(usize, usize, u64)> = (0..next(5))
                        .map(|_| {
                            let a = next(1000) as usize;
                            (a, a + next(80) as usize, next(3))
                        })
                        .collect();
                    join_ranges(&mut written, back.iter().map(|o| (o.0, o.1)));
                    owners.extend(back.iter().copied().filter(|o| o.0 < o.1));
                    flights.push_back(back);
                } else {
                    // Some land (`relay_land`): rebuilt from the rest.
                    for _ in 0..=next(flights.len() as u64 + 1) {
                        flights.pop_front();
                    }
                    (owners, written) = rebuild_owners(flights.iter().flatten().copied());
                }
                let mut joined = Vec::new();
                join_ranges(&mut joined, owners.iter().map(|o| (o.0, o.1)));
                assert_eq!(joined, written);
                // Built up flight by flight, or rebuilt: the same.
                let (again, rebuilt) = rebuild_owners(flights.iter().flatten().copied());
                assert_eq!(rebuilt, written);
                let mut sorted = owners.clone();
                let mut sorted_again = again;
                sorted.sort_unstable();
                sorted_again.sort_unstable();
                assert_eq!(sorted, sorted_again);
            }
        }
    }

    /// A fill that may be done on the card waits only if another copy's
    /// flight may write its bytes or a title buffer copy of the
    /// submission writes them; a plain fill waits as before.
    #[test]
    fn a_fill_on_the_card_waits_only_for_other_copies_or_title_copies() {
        let owners = [(100usize, 200usize, 7u64), (150, 250, 7), (400, 500, 9)];
        let mut written = Vec::new();
        join_ranges(&mut written, owners.iter().map(|o| (o.0, o.1)));
        let blocked = |reads: &[Read]| blocked_reads(&written, &owners, &[], || reads.iter().copied(), false);
        // Its own copy's flights only.
        assert_eq!(blocked(&[Read::CardFill(7, 120, 40)]), None);
        assert_eq!(blocked(&[Read::CardFill(7, 90, 200)]), None, "partly outside what flights write");
        // Nothing in the air writes it.
        assert_eq!(blocked(&[Read::CardFill(9, 300, 50)]), None);
        // Another copy's flight.
        assert_eq!(blocked(&[Read::CardFill(9, 120, 40)]), Some(WHY_READ));
        assert_eq!(blocked(&[Read::CardFill(7, 240, 200)]), Some(WHY_READ), "over copy 9's range too");
        // A title buffer copy of the submission writes it, before or after
        // (into bytes no flight writes: a copy into what flights write
        // waits on its own account).
        assert_eq!(blocked(&[Read::CardFill(7, 90, 200), Read::Copy(260, 9000, 4, 0, NO_CARD)]), Some(WHY_READ));
        assert_eq!(blocked(&[Read::Copy(260, 9000, 4, 0, NO_CARD), Read::CardFill(7, 90, 200)]), Some(WHY_READ));
        assert_eq!(blocked(&[Read::Copy(300, 9000, 4, 0, NO_CARD), Read::CardFill(7, 90, 200)]), None, "a copy beside it");
        assert_eq!(blocked(&[Read::Copy(130, 9000, 4, 0, NO_CARD)]), Some(WHY_READ));
        // A plain fill waits whose copy's flights write it.
        assert_eq!(blocked(&[Read::Fill(120, 40, FILL_ROOT)]), Some(WHY_READ));
        assert_eq!(blocked(&[Read::Fill(300, 50, FILL_ROOT)]), None);
        // A step of ours still waits for everything; nothing waits with
        // nothing in the air.
        assert_eq!(blocked(&[Read::CardFill(7, 120, 40), Read::Run]), Some(WHY_RUN));
        assert_eq!(blocked_reads(&[], &[], &[], || [Read::CardFill(9, 120, 40)].into_iter(), false), None);
    }

    /// A title buffer copy waits if it reads what flights may write; one
    /// into what flights may write waits unless the copy in the card's
    /// memory holding its destination is named and only that copy's
    /// flights declared the bytes (it is put in order with them then).
    #[test]
    fn a_copy_waits_unless_only_its_destinations_own_flights_write_there() {
        let owners = [(100usize, 200usize, 7u64), (150, 250, 7), (400, 500, 9)];
        let mut written = Vec::new();
        join_ranges(&mut written, owners.iter().map(|o| (o.0, o.1)));
        let blocked = |reads: &[Read]| blocked_reads(&written, &owners, &[], || reads.iter().copied(), false);
        // Nothing in the air writes either side.
        assert_eq!(blocked(&[Read::Copy(300, 600, 50, 0, NO_CARD)]), None);
        assert_eq!(blocked(&[Read::Copy(300, 600, 50, 7, NO_CARD)]), None);
        // Into copy 7's flights' bytes, copy 7 named: in order.
        assert_eq!(blocked(&[Read::Copy(120, 600, 40, 7, NO_CARD)]), None);
        assert_eq!(blocked(&[Read::Copy(90, 600, 200, 7, NO_CARD)]), None, "partly outside what flights write");
        // Not named (none holds it whole, or the copies bit is off).
        assert_eq!(blocked(&[Read::Copy(120, 600, 40, 0, NO_CARD)]), Some(WHY_READ));
        // Another copy's flight declared some of it, or it is named wrong.
        assert_eq!(blocked(&[Read::Copy(240, 600, 200, 7, NO_CARD)]), Some(WHY_READ));
        assert_eq!(blocked(&[Read::Copy(120, 600, 40, 9, NO_CARD)]), Some(WHY_READ));
        // Its source is what flights may write: it waits, whatever is named.
        assert_eq!(blocked(&[Read::Copy(300, 120, 40, 7, NO_CARD)]), Some(WHY_READ));
        assert_eq!(blocked(&[Read::Copy(120, 450, 40, 7, NO_CARD)]), Some(WHY_READ));
        // Half open: a copy ending where flights' bytes start reads none.
        assert_eq!(blocked(&[Read::Copy(300, 60, 40, 0, NO_CARD)]), None);
        assert_eq!(blocked(&[Read::Copy(60, 600, 40, 0, NO_CARD)]), None);
        // A copy in order still makes a fill on the card of its bytes wait.
        assert_eq!(blocked(&[Read::Copy(120, 600, 40, 7, NO_CARD), Read::CardFill(7, 110, 30)]), Some(WHY_READ));
        assert_eq!(blocked(&[Read::Copy(120, 600, 40, 7, NO_CARD), Read::CardFill(7, 170, 20)]), None);
    }
}

#[cfg(test)]
mod gather_local_tests {
    use super::{
        GATHER_RECENT, GATHER_SITES, GATHER_SLOTS, GATHER_WINDOW, GatherEstimate, GatherSizes, gather_copy_bytes,
        gather_margin, gather_site, gather_split, slot_within,
    };

    #[test]
    fn a_slot_is_read_only_below_the_slots_copied() {
        assert_eq!(slot_within(0, 64), Some(0));
        assert_eq!(slot_within(63, 64), Some(63));
        assert_eq!(slot_within(64, 64), None);
        assert_eq!(slot_within(0, 0), None);
        assert_eq!(slot_within(u32::MAX, GATHER_SLOTS), None);
        assert_eq!(slot_within(u32::MAX, u32::MAX), None);
    }

    /// Before any landing a plan copies every slot it could fill; then the
    /// most of recent landings anywhere, with the margin; a site with its
    /// own landings, the most of those.
    #[test]
    fn the_estimate_starts_at_the_bound_then_learns() {
        let mut sizes = GatherSizes::default();
        assert_eq!(sizes.cap(1, 300, None), (300, GatherEstimate::Bound));
        assert_eq!(sizes.cap(1, 5000, None), (GATHER_SLOTS, GatherEstimate::Bound));
        sizes.landed(2, 40);
        assert_eq!(sizes.cap(1, 300, None), (gather_margin(40), GatherEstimate::Recent));
        sizes.landed(1, 100);
        sizes.landed(1, 60);
        assert_eq!(sizes.cap(1, 1000, None), (gather_margin(100), GatherEstimate::Site));
        // Never above what the plan could fill.
        assert_eq!(sizes.cap(1, 3, None), (3, GatherEstimate::Site));
        assert_eq!(sizes.cap(1, 0, None), (0, GatherEstimate::Site));
    }

    #[test]
    fn the_margin_is_a_quarter_and_16_rounded_up_to_8() {
        assert_eq!(gather_margin(0), 16);
        assert_eq!(gather_margin(1), 24);
        assert_eq!(gather_margin(60), 96);
        assert_eq!(gather_margin(100), 144);
        assert!((0..5000).all(|m| gather_margin(m) >= m + 16 && gather_margin(m) % 8 == 0));
        assert_eq!(gather_margin(u32::MAX), u32::MAX & !7);
    }

    /// A big landing leaves the window after [`GATHER_WINDOW`] newer ones.
    #[test]
    fn a_big_landing_ages_out() {
        let mut sizes = GatherSizes::default();
        sizes.landed(7, 900);
        for _ in 0..GATHER_WINDOW - 1 {
            sizes.landed(7, 10);
        }
        assert_eq!(sizes.cap(7, GATHER_SLOTS, None).0, GATHER_SLOTS.min(gather_margin(900)));
        sizes.landed(7, 10);
        assert_eq!(sizes.cap(7, GATHER_SLOTS, None).0, gather_margin(10));
    }

    /// A site that flagged nothing in a full window copies nothing; one
    /// that flagged nothing in fewer landings copies the margin.
    #[test]
    fn a_quiet_site_copies_nothing_once_its_window_is_full() {
        let mut sizes = GatherSizes::default();
        for n in 0..GATHER_WINDOW {
            assert_eq!(sizes.cap(3, 500, None).0, if n == 0 { 500 } else { gather_margin(0) }, "{n}");
            sizes.landed(3, 0);
        }
        assert_eq!(sizes.cap(3, 500, None), (0, GatherEstimate::Site));
        sizes.landed(3, 2);
        assert_eq!(sizes.cap(3, 500, None).0, gather_margin(2));
    }

    #[test]
    fn the_fixed_count_overrides_the_estimate() {
        let mut sizes = GatherSizes::default();
        sizes.landed(1, 500);
        assert_eq!(sizes.cap(1, 1000, Some(64)), (64, GatherEstimate::Fixed));
        assert_eq!(sizes.cap(1, 10, Some(64)), (10, GatherEstimate::Fixed));
        assert_eq!(sizes.cap(1, 1000, Some(0)), (0, GatherEstimate::Fixed));
        assert_eq!(sizes.cap(1, 5000, Some(5000)), (GATHER_SLOTS, GatherEstimate::Fixed));
    }

    /// Never above the bound or [`GATHER_SLOTS`], for any history.
    #[test]
    fn the_cap_stays_within_its_bounds() {
        let mut sizes = GatherSizes::default();
        for (i, flagged) in [0u32, 1, 7, 8, 100, 1023, 1024, 4000, 0, 0].into_iter().enumerate() {
            sizes.landed(i as u64 % 3, flagged);
            for bound in [0u32, 1, 5, 7, 8, 9, 64, 1024, 5000] {
                for site in 0..4 {
                    let (cap, _) = sizes.cap(site, bound, None);
                    assert!(cap <= bound.min(GATHER_SLOTS), "{site} {bound} {cap}");
                }
            }
        }
    }

    /// The recent landings of any site are the last [`GATHER_RECENT`].
    #[test]
    fn sites_without_landings_take_the_recent_ones() {
        let mut sizes = GatherSizes::default();
        sizes.landed(1, 700);
        for site in 0..GATHER_RECENT as u64 - 1 {
            sizes.landed(100 + site, 20);
        }
        assert_eq!(sizes.cap(9, GATHER_SLOTS, None), (gather_margin(700).min(GATHER_SLOTS), GatherEstimate::Recent));
        sizes.landed(200, 20);
        assert_eq!(sizes.cap(9, GATHER_SLOTS, None), (gather_margin(20), GatherEstimate::Recent));
    }

    /// Past [`GATHER_SITES`] sites, all are dropped (and counted); the
    /// recent landings stay.
    #[test]
    fn too_many_sites_are_dropped() {
        let mut sizes = GatherSizes::default();
        for site in 0..GATHER_SITES as u64 {
            sizes.landed(site, 5);
        }
        assert_eq!((sizes.sites.len(), sizes.clears), (GATHER_SITES, 0));
        sizes.landed(3, 6);
        assert_eq!((sizes.sites.len(), sizes.clears), (GATHER_SITES, 0));
        sizes.landed(GATHER_SITES as u64, 6);
        assert_eq!((sizes.sites.len(), sizes.clears), (1, 1));
        assert_eq!(sizes.cap(3, 500, None).1, GatherEstimate::Recent);
    }

    /// A site is its ranges in order, each (copy, pieces), not where they
    /// start.
    #[test]
    fn a_site_is_its_ranges_in_order() {
        let a = [(1u64, 10u32), (2, 3)];
        assert_eq!(gather_site(a.into_iter()), gather_site(a.into_iter()));
        assert_ne!(gather_site(a.into_iter()), gather_site(a.into_iter().rev()));
        assert_ne!(gather_site(a.into_iter()), gather_site([(1u64, 10u32), (2, 4)].into_iter()));
        assert_ne!(gather_site(a.into_iter()), gather_site([(1u64, 10u32), (3, 3)].into_iter()));
        assert_ne!(gather_site(a.into_iter()), gather_site([(1u64, 10u32)].into_iter()));
    }

    #[test]
    fn flagged_results_split_by_where_their_rank_falls() {
        assert_eq!(gather_split(100, 64), (64, 36, 0));
        assert_eq!(gather_split(2000, 1024), (1024, 0, 976));
        assert_eq!(gather_split(2000, 64), (64, 960, 976));
        assert_eq!(gather_split(10, 64), (10, 0, 0));
        assert_eq!(gather_split(10, 0), (0, 10, 0));
        assert_eq!(gather_split(0, 0), (0, 0, 0));
        // Every slot copied: nothing past the copied ones, as before.
        for flagged in [0, 1, 500, 1023, 1024, 1025, 9000] {
            let (gathered, past, beyond) = gather_split(flagged, GATHER_SLOTS);
            assert_eq!(past, 0);
            assert_eq!(gathered + beyond, flagged);
        }
    }

    /// The copy covers whole slots from the start, at most the scratch.
    #[test]
    fn the_copy_covers_the_slots_read() {
        let slot = u64::from(victory_shader::emit::ours::CARD_GATHER_SLOT);
        assert_eq!(gather_copy_bytes(0), 0);
        assert_eq!(gather_copy_bytes(64), 64 * slot);
        assert_eq!(gather_copy_bytes(GATHER_SLOTS), 67_174_400);
        for cap in [1u32, 8, 64, 1024] {
            for rank in [0, cap / 2, cap - 1] {
                assert!(slot_within(rank, cap).is_some());
                assert!(u64::from(rank + 1) * slot <= gather_copy_bytes(cap));
            }
        }
    }
}

#[cfg(test)]
mod relay_tests {
    use super::{GATHER_SLOTS, claim_card_range, landable, relay_card_slots};

    #[test]
    fn older_card_ranges_only_supply_bytes_not_claimed_by_newer_flights() {
        let mut claimed = Vec::new();
        let mut taken = Vec::new();
        let mut take = |a, b| taken.push((a, b));
        claim_card_range(&mut claimed, 16, 64, &mut take);
        claim_card_range(&mut claimed, 80, 96, &mut take);
        claim_card_range(&mut claimed, 0, 48, &mut take);
        claim_card_range(&mut claimed, 32, 104, &mut take);
        claim_card_range(&mut claimed, 2, 32, &mut take);
        claim_card_range(&mut claimed, 104, 112, &mut take);
        assert_eq!(claimed, [(0, 112)]);
        assert_eq!(taken, [(16, 64), (80, 96), (0, 16), (64, 80), (96, 104), (104, 112)]);
    }

    /// A flagged result's gather slot is the count of flagged ones before
    /// it, as the gather's wave sum counts them.
    #[test]
    fn gather_slots_are_ranks_among_the_flagged() {
        let n = u32::MAX;
        assert_eq!(super::ranks_of(&[0, 1, 1, 0, 0, 1, 0]), [n, 0, 1, n, n, 2, n]);
        assert!(super::ranks_of(&[]).is_empty());
        assert_eq!(super::ranks_of(&[1, 1]), [0, 1]);
    }

    /// Two flights and what follows each: nothing of the second lands
    /// before the card has run it, and nothing behind a flight lands
    /// before the flight.
    #[test]
    fn flights_land_in_the_order_they_were_sent() {
        // Flight (fence 5), its write, a signal, flight (fence 6), its write.
        let line = [Some(5), None, None, Some(6), None];
        assert_eq!(landable(&line, 4), 0);
        assert_eq!(landable(&line, 5), 3);
        assert_eq!(landable(&line, 6), 5);
        assert_eq!(landable(&line, u64::MAX), 5);
        // Signals with no flight ahead land at once; behind one they wait.
        assert_eq!(landable(&[None, None], 0), 2);
        assert_eq!(landable(&[None, Some(9), None], 8), 1);
        assert_eq!(landable(&[], 3), 0);
        // After the first three landed, the rest when its turn comes.
        assert_eq!(landable(&line[3..], 5), 0);
        assert_eq!(landable(&line[3..], 6), 2);
    }

    /// A piece flagged under one range of a plan is fetched under every
    /// range that holds a part of it; pieces of other copies are not.
    #[test]
    fn a_piece_flagged_under_one_range_is_fetched_under_all() {
        let (a, b) = (0x1000usize, 0x2000usize);
        // Copy a: piece 3 under two ranges, flagged under the first only;
        // piece 4 not flagged; copy b: piece 3 not flagged, piece 9 flagged.
        let results = [
            ((a, 3), Some(1)),
            ((a, 4), Some(0)),
            ((a, 3), Some(0)),
            ((a, 3), None),
            ((b, 3), Some(0)),
            ((b, 9), Some(1)),
            ((b, 12), None),
        ];
        let (slots, flagged) = relay_card_slots(results.into_iter(), GATHER_SLOTS);
        assert_eq!(slots, [((a, 3), Some(0)), ((b, 9), Some(1)), ((b, 12), None)].into());
        assert_eq!(flagged, 2);
        let (slots, flagged) = relay_card_slots(results.into_iter(), 0);
        assert_eq!(slots, [((a, 3), None), ((b, 9), None), ((b, 12), None)].into());
        assert_eq!(flagged, 2);
    }

    #[test]
    fn a_piece_flagged_beyond_the_gather_uses_an_earlier_slot_if_it_has_one() {
        let results = (0..GATHER_SLOTS + 1).map(|piece| ((1, piece), Some(1))).chain([((1, 0), Some(1))]);
        let (slots, flagged) = relay_card_slots(results, GATHER_SLOTS);
        assert_eq!(slots[&(1, 0)], Some(0));
        assert_eq!(slots[&(1, GATHER_SLOTS - 1)], Some(GATHER_SLOTS - 1));
        assert_eq!(slots[&(1, GATHER_SLOTS)], None);
        assert_eq!(flagged, GATHER_SLOTS + 2);
    }

    /// With fewer slots copied (`card_gather_local`): ranks below them get
    /// theirs, the rest none (fetched), and the flagged count is all of
    /// them.
    #[test]
    fn ranks_at_or_past_the_copied_slots_have_none() {
        let results = (0..6).map(|piece| ((1, piece), Some(1)));
        let (slots, flagged) = relay_card_slots(results, 3);
        assert_eq!(flagged, 6);
        for piece in 0..3 {
            assert_eq!(slots[&(1, piece)], Some(piece));
        }
        for piece in 3..6 {
            assert_eq!(slots[&(1, piece)], None);
        }
    }

    /// A piece flagged under two ranges keeps its slot from the first when
    /// the second's rank is past the copied slots; past them under both, it
    /// has none.
    #[test]
    fn a_piece_past_the_copied_slots_keeps_an_earlier_slot() {
        let results = [((1, 0), Some(1)), ((1, 1), Some(1)), ((1, 2), Some(1)), ((1, 0), Some(1))];
        let (slots, flagged) = relay_card_slots(results.into_iter(), 2);
        assert_eq!(flagged, 4);
        assert_eq!(slots[&(1, 0)], Some(0));
        assert_eq!(slots[&(1, 1)], Some(1));
        assert_eq!(slots[&(1, 2)], None);
        let results = [((1, 0), Some(0)), ((1, 5), Some(1)), ((1, 6), Some(1)), ((1, 5), Some(1))];
        let (slots, flagged) = relay_card_slots(results.into_iter(), 1);
        assert_eq!(flagged, 3);
        assert_eq!(slots[&(1, 5)], Some(0));
        assert_eq!(slots[&(1, 6)], None);
        let results = [((1, 0), Some(1)), ((1, 5), Some(1)), ((1, 6), Some(1)), ((1, 5), Some(1))];
        let (slots, _) = relay_card_slots(results.into_iter(), 1);
        assert_eq!(slots[&(1, 5)], None);
        assert_eq!(slots[&(1, 6)], None);
    }
}

/// The most host lists in the air before the flights are settled
/// (`VICTORY_LATE_WAIT_LISTS`, 256; `=128` is the value before: with the
/// relay it stopped the submitting thread twice a frame for 92-103 ms in
/// all while the card stood idle 64-113 ms a frame, runs 158, 159 and 162;
/// 32 settled the flights three times a
/// frame in run 92 and 64 still 1.3-1.7 times in run 99, with 12,919 tables
/// asked and none refused; watch "tables asked, N refused"): their dynamic
/// descriptor slots, upload
/// memory and scratch chunks are held until then, and a frame's lists held
/// all at once ran the slots out before (run 45).
fn late_most() -> usize {
    static MOST: OnceLock<usize> = OnceLock::new();
    *MOST.get_or_init(|| {
        std::env::var("VICTORY_LATE_WAIT_LISTS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(256).max(1)
    })
}

/// Whether a submission with bottom-of-pipe writes may fly
/// (`VICTORY_LATE_WAIT_WRITES=0`: it is settled as soon as it is sent, so
/// the title is told at once, as before; for telling a title that polls
/// such a value from one that does not).
fn late_writes() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_LATE_WAIT_WRITES").is_none_or(|v| v != "0"))
}

/// Per host copy, the ranges a submission's shaders may write, as declared
/// (address, end).
type Declared = (std::sync::Arc<crate::shadow::Shadow>, Vec<(usize, usize)>);

/// What [`Host::submit`] hands back for a submission it sent and did not
/// wait for.
struct Sent {
    /// Its number among the submissions started.
    number: u64,
    card: Option<CardPlan>,
    back: Vec<Declared>,
    /// Its title buffer copies done on the card ([`order_card_copies`]):
    /// the destinations, each with its host copy (`Shadow::id`).
    copied: Vec<crate::shadow::Owner>,
    /// Its bottom-of-pipe writes.
    writes: Vec<(usize, crate::queue::Written, usize)>,
}

/// A submission on the card that has not been waited for ([`late`]): its
/// host lists, taken from the title's (which it may reset meanwhile), and
/// what is to be done once it has run.
struct Flight {
    number: u64,
    /// The value signalled on the host's fence behind it.
    fence: u64,
    lists: Vec<crate::list::Detached>,
    order: Vec<usize>,
    card: Option<CardPlan>,
    back: Vec<Declared>,
    /// As [`Sent::copied`].
    copied: Vec<crate::shadow::Owner>,
}

/// One thing in the line of what waits for the card, in order.
enum Late {
    Run(Flight),
    /// A bottom-of-pipe write of the flight before it: address, what, bytes.
    Write(usize, crate::queue::Written, usize),
    /// A fence (its address) signalled behind the flights before it.
    Signal(usize, u64),
}

struct Line {
    line: Vec<Late>,
    /// The title memory the flights' shaders may write (address, end), in
    /// order and joined.
    written: Vec<(usize, usize)>,
    /// The same, unjoined, each declared range with the copy it is of
    /// (`Shadow::id`): kept wherever `written` is, so that the two hold
    /// the same bytes ([`rebuild_owners`]). What [`settle_order`] asks:
    /// whether a copy's own flights are the only ones that may write some
    /// bytes. In the flights' order, an older flight's ranges first (they
    /// are added behind at a send and rebuilt in the line's order): the
    /// last entry over a byte is its newest declared writer
    /// (`crate::crossing`, diagnostics).
    owners: Vec<crate::shadow::Owner>,
    /// The destinations of the flights' title buffer copies done on the
    /// card ([`order_card_copies`]), each with its host copy: a refresh of
    /// another copy of those bytes waits for their landing
    /// ([`blocked_reads`]). Empty without the switch.
    copied: Vec<crate::shadow::Owner>,
    /// Host lists in the flights.
    lists: usize,
    /// The value signalled on the host's fence behind the last flight.
    target: u64,
    /// A settle has taken the line and is not done: a signal still goes
    /// behind it.
    settling: bool,
    /// Something was settled away from a queue's own calls: the helper
    /// thread looks at what queues hold.
    poke: bool,
    /// Host lists of settled flights, reset and given back outside the
    /// submission lock ([`land`]: a settle may run under a caller's own
    /// locks).
    landed: Vec<(Vec<crate::list::Detached>, Vec<usize>)>,
    /// With [`relay`]: the bottom-of-pipe writes of the flights being
    /// landed (taken out of `line`, not done yet), for [`late_met`].
    in_hand: Vec<(usize, crate::queue::Written, usize)>,
    /// With [`relay`] and `VICTORY_CROSS_COPY` (`crate::cross_copy`; else
    /// empty): the copies the flights being landed declared written,
    /// while their owners stay in `owners`: a refresh that crosses such a
    /// flight is mended from its copy as from one in the air.
    landing: Vec<std::sync::Arc<crate::shadow::Shadow>>,
}

// SAFETY: D3D12 objects (free-threaded) and host lists nothing records
// into; touched under the lock.
unsafe impl Send for Line {}

static LINE: Mutex<Line> = Mutex::new(Line {
    line: Vec::new(),
    written: Vec::new(),
    owners: Vec::new(),
    copied: Vec::new(),
    lists: 0,
    target: 0,
    settling: false,
    poke: false,
    landed: Vec::new(),
    in_hand: Vec::new(),
    landing: Vec::new(),
});
/// Told when a flight joins [`LINE`] or it is poked.
static LINE_MOVED: std::sync::Condvar = std::sync::Condvar::new();

fn line() -> std::sync::MutexGuard<'static, Line> {
    LINE.lock().unwrap_or_else(|e| e.into_inner())
}

/// Why flights were settled ([`LATE_STATS`]' places from 2 on).
const WHY_SYNC: usize = 2;
const WHY_CARD_DONE: usize = 3;
const WHY_VALUE: usize = 4;
const WHY_STALE: usize = 5;
const WHY_READ: usize = 6;
const WHY_RUN: usize = 7;
const WHY_MOST: usize = 8;
const WHY_WRITES: usize = 9;
const WHY_FENCE: usize = 10;

/// Since the last frame-rate line: submissions sent without a wait;
/// settles; settles by reason ([`WHY_SYNC`]..); flights settled;
/// microseconds settles waited for the card; value waits met by a flight's
/// bottom-of-pipe write; fence signals set behind flights.
/// Then: the settles for title memory read, by what read it (a buffer
/// copy, a fill of upload memory, a texture, and at 18 a refresh of another
/// host copy over a card copy destination in the air, [`say_refresh`], and
/// at 19 with [`order_holders`] a shader write over one,
/// [`say_shader_write`]).
static LATE_STATS: [std::sync::atomic::AtomicU64; 20] = [const { std::sync::atomic::AtomicU64::new(0) }; 20];

/// Since the last frame-rate line: the microseconds settles waited for the
/// card, by why they settled (the `WHY_` places).
static LATE_WAITED: [std::sync::atomic::AtomicU64; 11] = [const { std::sync::atomic::AtomicU64::new(0) }; 11];

/// Whether `[from, to)` touches one of `ranges` (in order, joined).
pub(crate) fn touches(ranges: &[(usize, usize)], from: usize, to: usize) -> bool {
    if from >= to {
        return false;
    }
    let at = ranges.partition_point(|r| r.1 <= from);
    ranges.get(at).is_some_and(|r| r.0 < to)
}

/// `ranges` with `more`, in order, joined where they overlap or touch.
pub(crate) fn join_ranges(ranges: &mut Vec<(usize, usize)>, more: impl IntoIterator<Item = (usize, usize)>) {
    ranges.extend(more.into_iter().filter(|r| r.0 < r.1));
    ranges.sort_unstable();
    let mut out: Vec<(usize, usize)> = Vec::with_capacity(ranges.len());
    for &(from, to) in ranges.iter() {
        match out.last_mut() {
            Some(last) if from <= last.1 => last.1 = last.1.max(to),
            _ => out.push((from, to)),
        }
    }
    *ranges = out;
}

/// The owners of a submission's declared ranges ([`Line::owners`]).
fn owners_of(back: &[Declared]) -> impl Iterator<Item = crate::shadow::Owner> + '_ {
    back.iter().flat_map(|(shadow, ranges)| ranges.iter().map(|&(a, e)| (a, e, shadow.id())))
}

/// The line's owners and its joined ranges ([`Line::owners`],
/// [`Line::written`]) from the owners of the flights still in it.
fn rebuild_owners(owners: impl IntoIterator<Item = crate::shadow::Owner>) -> (Vec<crate::shadow::Owner>, Vec<(usize, usize)>) {
    let owners: Vec<crate::shadow::Owner> = owners.into_iter().filter(|o| o.0 < o.1).collect();
    let mut written = Vec::new();
    join_ranges(&mut written, owners.iter().map(|o| (o.0, o.1)));
    (owners, written)
}

/// The line's card copy destinations ([`Line::copied`]) from those of the
/// flights still in it.
fn rebuild_copied(copied: impl IntoIterator<Item = crate::shadow::Owner>) -> Vec<crate::shadow::Owner> {
    copied.into_iter().filter(|o| o.0 < o.1).collect()
}

/// Whether the line's owners hold exactly its joined ranges (the check of
/// [`Line::owners`], diagnostics): counted if not.
#[cfg(feature = "diagnostics")]
fn owners_checked(line: &Line) {
    let mut joined = Vec::new();
    join_ranges(&mut joined, line.owners.iter().map(|o| (o.0, o.1)));
    if joined != line.written {
        let drifted = ORDER_FILLS[FILLS_DRIFT].fetch_add(1, Ordering::Relaxed) + 1;
        if drifted.is_power_of_two() {
            tracing::warn!(
                drifted,
                owners = line.owners.len(),
                written = line.written.len(),
                "the line's owners of declared ranges do not hold its joined ranges (VICTORY_SETTLE_ORDER)"
            );
        }
    }
}

/// A fill done on the card, to be checked when its flight lands
/// ([`order_check`]): the submission's number, the copy, the title
/// address, where the fill's bytes are (mapped), the title's bytes as
/// `Shadow::stage_exact` compared them, and the relay's merge count then
/// (`crate::shadow::merge_seq`).
#[cfg(feature = "diagnostics")]
struct OrderCheck {
    number: u64,
    id: u64,
    address: usize,
    dst: usize,
    staged: Vec<u8>,
    seq: u64,
}

/// Fills waiting for their check, and how many were noted in the frame
/// (the frame, the count).
#[cfg(feature = "diagnostics")]
static ORDER_CHECKS: Mutex<(u64, u32, Vec<OrderCheck>)> = Mutex::new((0, 0, Vec::new()));

/// Since the last frame line, of [`order_check`]: fills checked; fills
/// not checked (their flight landed together with the one before it, or
/// never came); bytes of them as title memory holds them once the flights
/// before have landed; bytes as staged only (title memory has another
/// value: the title's CPU wrote them since, or a shader write the card's
/// copy did not see); bytes that are neither (an order that is wrong, or
/// a shader write outside what was declared); bytes of title memory that
/// could not be read.
#[cfg(feature = "diagnostics")]
static ORDER_CHECK: [std::sync::atomic::AtomicU64; 6] = [const { std::sync::atomic::AtomicU64::new(0) }; 6];

/// Whether a fill done on the card now is checked: [`settle_check`], up to
/// 64 fills a frame.
#[cfg(feature = "diagnostics")]
fn order_check_wanted() -> bool {
    if !settle_check() {
        return false;
    }
    let checks = ORDER_CHECKS.lock().unwrap_or_else(|e| e.into_inner());
    checks.0 != crate::frame::current() || checks.1 < 64
}

#[cfg(feature = "diagnostics")]
fn order_check_note(check: OrderCheck) {
    let mut checks = ORDER_CHECKS.lock().unwrap_or_else(|e| e.into_inner());
    let frame = crate::frame::current();
    if checks.0 != frame {
        (checks.0, checks.1) = (frame, 0);
    }
    checks.1 += 1;
    checks.2.push(check);
}

/// The check of fills done on the card (`VICTORY_SETTLE_ORDER_CHECK=1`,
/// diagnostics), when the relay lands `items`, before anything of them is
/// merged: a fill of the first flight among them is compared with title
/// memory, which now holds what every flight before it wrote and none of
/// its own. Its bytes should be those (or, where the title's CPU wrote
/// since the fill was prepared, the ones it was staged with). Bytes that
/// are neither are said, with the copy, the address and the three values;
/// so are bytes as staged only in memory the relay merged for the copy
/// since. A fill whose flight lands together with the one before it is
/// not checked (title memory then holds neither's writes yet).
#[cfg(feature = "diagnostics")]
fn order_check(items: &[Late]) {
    if !settle_check() {
        return;
    }
    let numbers: Vec<u64> = items
        .iter()
        .filter_map(|l| match l {
            Late::Run(f) => Some(f.number),
            _ => None,
        })
        .collect();
    let (Some(&first), Some(&last)) = (numbers.first(), numbers.last()) else {
        return;
    };
    let due: Vec<OrderCheck> = {
        let mut checks = ORDER_CHECKS.lock().unwrap_or_else(|e| e.into_inner());
        let (due, kept) = std::mem::take(&mut checks.2).into_iter().partition(|c| c.number <= last);
        checks.2 = kept;
        due
    };
    static SAID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    for c in due {
        if c.number != first {
            ORDER_CHECK[1].fetch_add(1, Ordering::Relaxed);
            continue;
        }
        let n = c.staged.len();
        // SAFETY: the list's own memory, held by the flight being landed;
        // the card has run its copy into it.
        let dst = unsafe { std::slice::from_raw_parts(c.dst as *const u8, n) };
        let mut landed = vec![0u8; n];
        if !read_into(c.address as *const u8, &mut landed) {
            ORDER_CHECK[5].fetch_add(n as u64, Ordering::Relaxed);
            continue;
        }
        ORDER_CHECK[0].fetch_add(1, Ordering::Relaxed);
        let (mut same, mut staged_only, mut neither) = (0u64, 0u64, 0u64);
        let (mut first_staged, mut first_neither) = (None, None);
        for i in 0..n {
            if dst[i] == landed[i] {
                same += 1;
            } else if dst[i] == c.staged[i] {
                staged_only += 1;
                first_staged.get_or_insert(i);
            } else {
                neither += 1;
                first_neither.get_or_insert(i);
            }
        }
        ORDER_CHECK[2].fetch_add(same, Ordering::Relaxed);
        ORDER_CHECK[3].fetch_add(staged_only, Ordering::Relaxed);
        ORDER_CHECK[4].fetch_add(neither, Ordering::Relaxed);
        let merged = staged_only > 0 && crate::shadow::merged_since(c.seq, c.id, c.address, c.address + n);
        let at = match (first_neither, first_staged) {
            (Some(i), _) => Some((i, "neither the staged bytes nor title memory's")),
            (None, Some(i)) if merged => Some((i, "the staged bytes, where the relay merged shader writes since")),
            _ => None,
        };
        if let Some((i, what)) = at {
            let said = SAID.fetch_add(1, Ordering::Relaxed) + 1;
            if said <= 64 || said.is_power_of_two() {
                tracing::warn!(
                    said,
                    copy = c.id,
                    address = format_args!("{:#x}", c.address),
                    submission = c.number,
                    len = n,
                    offset = i,
                    fill = dst[i],
                    staged = c.staged[i],
                    landed = landed[i],
                    neither,
                    staged_only,
                    "a fill done on the card holds {what} (VICTORY_SETTLE_ORDER_CHECK=1)"
                );
            }
        }
    }
}

/// Whether anything is in the air.
fn flying() -> bool {
    if !late() {
        return false;
    }
    let line = line();
    // (With the relay: also while flights are being landed.)
    line.settling || line.line.iter().any(|l| matches!(l, Late::Run(_)))
}

/// `VICTORY_PED_WATCH` (`crate::ped_watch`): list `i` of submission
/// `runs` is about to be put in it. Its own uploads run before its draws
/// (in its prelude, or on it ahead of the draws that asked for them): their
/// copies count as uploaded. What its watched slots show is counted, and
/// each slot with its key now is added to `sent`.
///
/// shortcut: without `VICTORY_GPU_FILLED` an upload is recorded on the
/// list where it was asked for, and one asked for after a watched draw
/// runs after it, yet counts as uploaded here; read the counts of the main
/// build with that in mind (the planned runs set `VICTORY_GPU_FILLED`).
#[cfg(feature = "diagnostics")]
fn watch_ped_submitted(runs: &[&HostList], i: usize, sent: &mut Vec<(usize, u32, u64)>) {
    use crate::ped_watch::{Copy, LISTS, REPOINTED, Seen, count, counter};
    let list = runs[i];
    let slots = {
        let deferred = list.deferred();
        for (_, copy) in &deferred.watched_uploads {
            if let Some(copy) = copy.upgrade() {
                copy.uploaded.store(true, Ordering::Relaxed);
            }
        }
        deferred.ped_slots.clone()
    };
    if slots.is_empty() {
        return;
    }
    count(LISTS, 1);
    // The textures lists after it in the submission upload (those run ahead
    // with `VICTORY_UPLOADS_AHEAD` were marked uploaded already).
    let later: std::collections::HashSet<usize> = runs[i + 1..]
        .iter()
        .flat_map(|l| l.deferred().watched_uploads.iter().map(|(r, _)| *r).collect::<Vec<_>>())
        .collect();
    for n in &slots {
        let key = crate::ped_watch::key(n.heap, n.index);
        if key != n.key {
            count(REPOINTED, 1);
        }
        // What the slot holds decides: `HostHeap::mirror` keeps the key of
        // a view it could not make (no host copy then, or one that does not
        // fit), and the slot stays null while the key is unchanged.
        let shown = if key != 0 { crate::ped_watch::shown(n.heap, n.index) } else { None };
        let resource = if key != 0 { crate::ped_watch::texture(key) } else { None };
        let mut raw = None;
        let copy = resource.and_then(|r| {
            crate::resource::host_copy_made(r).map(|c| {
                let texture = windows::core::Interface::as_raw(&c.texture) as usize;
                raw = Some(texture);
                Copy {
                    shown: shown == Some(texture),
                    filled: c.uploaded.load(Ordering::Relaxed)
                        || crate::texture::host_wrote(r as usize)
                        || !crate::texture::title_written(&c.texture),
                    later_here: later.contains(&(r as usize)),
                }
            })
        });
        let standin = key == 0 && crate::ped_watch::standin(n.heap, n.index);
        let seen = crate::ped_watch::classify_slot(standin, key, shown.is_some(), copy);
        count(counter(seen), 1);
        if seen != Seen::Filled {
            let list = std::ptr::from_ref(list) as usize;
            crate::ped_watch::tell(list, i, runs.len(), n, seen, key, resource, (shown, raw));
        }
        sent.push((n.heap, n.index, key));
    }
}

/// Diagnostics, counting only (`crate::crossing`): what `runs` refresh of
/// title memory that a flight in the line declares written through
/// another host copy, and (apart) that `runs`' own shaders write through
/// another. Called after the submission's first waits and before its
/// refreshes run. Nothing is changed: the steps and the line are read.
///
/// It runs on the submitting thread for every submission of a diagnostics
/// build, so it builds only what it needs. With nothing declared in the
/// line and no step of the submission's own shaders writing title memory,
/// nothing can cross: the submission is counted as looked at and nothing
/// is built (most submissions). Else the steps, one list's lock at a time
/// and the line's not held; then, only if a refresh touches what flights
/// may write, the line's owners that meet those refreshes, in their
/// order; and only if a crossing was found, what its copies are, from the
/// steps and from the flights still in the line (a flight being landed is
/// out of `Line::line` while its owners stay: its copy is then told by
/// number alone).
#[cfg(feature = "diagnostics")]
fn count_crossings(runs: &[&HostList]) {
    use crate::crossing::Noted;
    let behind = !line().written.is_empty();
    let writes = || runs.iter().any(|list| list.deferred().copies.iter().any(|step| matches!(step, Step::GpuWrite(..))));
    if !behind && !writes() {
        crate::crossing::looked();
        return;
    }
    // (Flights may have landed since: none declared now is not behind.)
    let written = if behind { line().written.clone() } else { Vec::new() };
    let mut refreshed: Vec<crate::crossing::Refreshed> = Vec::new();
    let mut own: Vec<crate::shadow::Owner> = Vec::new();
    for list in runs {
        for step in &list.deferred().copies {
            match step {
                Step::Refresh(shadow, address, len) => refreshed.push((shadow.id(), *address, address.saturating_add(*len))),
                Step::GpuWrite(shadow, address, len) => own.push((*address, address.saturating_add(*len), shadow.id())),
                _ => {}
            }
        }
    }
    let flights = (!written.is_empty()).then(|| {
        let mut read = Vec::new();
        join_ranges(&mut read, refreshed.iter().filter(|r| touches(&written, r.1, r.2)).map(|r| (r.1, r.2)));
        if read.is_empty() {
            return Vec::new();
        }
        line().owners.iter().copied().filter(|o| touches(&read, o.0, o.1)).collect::<Vec<_>>()
    });
    let crossings = crate::crossing::found(&mut refreshed, flights.as_deref(), &own);
    // What the copies of a crossing are, for the line: none to look up in
    // a submission without one.
    let mut copies: std::collections::HashMap<u64, Noted> = std::collections::HashMap::new();
    if crossings.iter().any(|found| !found.is_empty()) {
        let told: std::collections::HashSet<u64> = crossings.iter().flatten().flat_map(|c| [c.reader, c.writer]).collect();
        let what = |s: &crate::shadow::Shadow| {
            let (start, len) = s.span();
            Noted { start, len, carded: s.carded(), window: s.window() }
        };
        for list in runs {
            for step in &list.deferred().copies {
                if let Step::Refresh(shadow, ..) | Step::GpuWrite(shadow, ..) = step
                    && told.contains(&shadow.id())
                {
                    copies.entry(shadow.id()).or_insert_with(|| what(shadow));
                }
            }
        }
        let line = line();
        for item in &line.line {
            if let Late::Run(flight) = item {
                for (shadow, _) in &flight.back {
                    if told.contains(&shadow.id()) {
                        copies.entry(shadow.id()).or_insert_with(|| what(shadow));
                    }
                }
            }
        }
    }
    crate::crossing::submitted(&refreshed, flights.is_some(), &crossings, &|id| copies.get(&id).copied());
}

/// Records `mends` into `list` (open; a list of ours that begins a call
/// of its own on the queue, so every buffer is in its decayed, common
/// state): each copy promotes its source and its destination. A reader
/// with hashed pieces (`Shadow::card_sides`) has those the copies wrote
/// hashed again, as after a send: the compare after a later submission's
/// lists must find what its shaders wrote, not these bytes.
///
/// `declared`: for a list that runs BETWEEN the submission's lists, the
/// ranges the submission's shaders may write, per copy (empty for the
/// list ahead of them all). A piece one of them holds is not hashed
/// again: the compare after the lists needs its hash from before them, to
/// find what earlier lists' shaders wrote in it (the copied bytes then
/// flag the piece; they lie outside every declared range, and only
/// declared ranges are fetched and merged).
///
/// # Safety
/// An open list; the mends' buffers live until it has run, and each range
/// lies in both of its copies.
unsafe fn cross_record(list: &ID3D12GraphicsCommandList, work: &CardWork, mends: &[CrossCopy], declared: &[Declared]) {
    use std::sync::Arc;
    // The readers, each once, with the offsets copied into them.
    let mut readers: Vec<(&Arc<crate::shadow::Shadow>, Vec<(usize, usize)>)> = Vec::new();
    for c in mends {
        let at = c.reader.offset(c.from as u64) as usize;
        let range = (at, at + (c.to - c.from));
        match readers.iter_mut().find(|(s, _)| Arc::ptr_eq(s, &c.reader)) {
            Some((_, ranges)) => ranges.push(range),
            None => readers.push((&c.reader, vec![range])),
        }
    }
    // The state each buffer was last used in: its first use promotes it
    // from the common state; a copy read by one mend and written by
    // another (never the same bytes: a byte's source is its newest writer,
    // which is no reader of it) moves between the two with a barrier.
    let mut states: Vec<(usize, D3D12_RESOURCE_STATES)> = Vec::new();
    let mut used_as = |buffer: &ID3D12Resource, state: D3D12_RESOURCE_STATES| {
        let key = buffer.as_raw() as usize;
        match states.iter_mut().find(|s| s.0 == key) {
            Some(s) if s.1 != state => {
                // SAFETY: the caller's.
                unsafe { list.ResourceBarrier(&[transition(buffer, s.1, state)]) };
                s.1 = state;
            }
            Some(_) => {}
            None => states.push((key, state)),
        }
    };
    for c in mends {
        let (dst, src) = (c.reader.offset(c.from as u64), c.writer.offset(c.from as u64));
        used_as(&c.writer.buffer, D3D12_RESOURCE_STATE_COPY_SOURCE);
        used_as(&c.reader.buffer, D3D12_RESOURCE_STATE_COPY_DEST);
        // SAFETY: the caller's.
        unsafe { list.CopyBufferRegion(&c.reader.buffer, dst, &c.writer.buffer, src, (c.to - c.from) as u64) };
    }
    for (shadow, ranges) in &readers {
        let Some((_, Some(before), size)) = shadow.card_sides() else {
            continue;
        };
        let held = declared.iter().find(|(s, _)| Arc::ptr_eq(s, shadow)).map_or(&[][..], |(_, ranges)| &ranges[..]);
        let runs: Vec<crate::shadow::CardSpan> = ranges
            .iter()
            .flat_map(|&(a, b)| shadow.parts_outside_declared(a, b, held))
            .map(|(a, b)| shadow.card_run(a, b))
            .collect();
        if runs.is_empty() {
            continue;
        }
        used_as(&shadow.buffer, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        let runs = crate::shadow::joined_piece_runs(runs);
        CARD_PASSES[0].fetch_add(runs.len() as u64, Ordering::Relaxed);
        CARD_PASSES[1].fetch_add(runs.iter().map(|r| u64::from(r.pieces)).sum::<u64>(), Ordering::Relaxed);
        // SAFETY: the caller's; the compare's own root signature.
        unsafe {
            list.SetComputeRootSignature(&work.root);
            list.SetPipelineState(&work.pso);
            list.SetComputeRootShaderResourceView(1, shadow.buffer.GetGPUVirtualAddress());
            list.SetComputeRootUnorderedAccessView(2, before.GetGPUVirtualAddress());
            list.SetComputeRootUnorderedAccessView(3, work.differs.0.GetGPUVirtualAddress());
            for run in &runs {
                let constants = [run.first, run.skew, size as u32, run.pieces, 0, 0];
                if card_hash64() {
                    card_dispatch_wide(list, constants);
                    continue;
                }
                list.SetComputeRoot32BitConstants(0, 6, constants.as_ptr().cast(), 0);
                if crate::launches::ours_sent([run.pieces.div_ceil(64), 1, 1], "card hash") {
                    list.Dispatch(run.pieces.div_ceil(64), 1, 1);
                }
            }
            // The wide compare's own hashes of the same pieces
            // (`card_hash_check`), as the sync list keeps them.
            if let Some((wide, _, _)) = &work.wide {
                list.SetPipelineState(wide);
                let hashes = before.GetGPUVirtualAddress() + card_wide_hashes_at(size);
                list.SetComputeRootUnorderedAccessView(2, hashes);
                for run in &runs {
                    card_dispatch_wide(list, [run.first, run.skew, size as u32, run.pieces, 0, 0]);
                }
            }
        }
    }
}

/// A mend of `crate::cross_copy` (`VICTORY_CROSS_COPY=1`): title memory
/// `[from, to)` goes from `writer`'s buffer to `reader`'s on the card, in
/// a list of ours behind the sends and ahead of the submission's lists
/// ([`Host::card_before`]).
struct CrossCopy {
    reader: std::sync::Arc<crate::shadow::Shadow>,
    writer: std::sync::Arc<crate::shadow::Shadow>,
    from: usize,
    to: usize,
}

/// What a submission's steps say, for `crate::cross_copy`: the ranges it
/// refreshes (in order, each once) and their copies, the ranges its own
/// shaders declare written (in recorded order), and both by the list they
/// are recorded in, for the ordering decision inside the submission.
#[derive(Default)]
struct CrossSteps {
    refreshed: Vec<crate::cross_copy::Refreshed>,
    readers: std::collections::HashMap<u64, std::sync::Arc<crate::shadow::Shadow>>,
    own: Vec<crate::shadow::Owner>,
    placed: Vec<crate::cross_copy::Placed>,
    /// The copies its own shaders write through.
    writers: std::collections::HashMap<u64, std::sync::Arc<crate::shadow::Shadow>>,
    /// The ordering decision inside the submission
    /// (`crate::cross_copy::own_order` of `placed`), with shader writes.
    own_found: Vec<(crate::cross_copy::Crossing, crate::cross_copy::Order, usize)>,
    /// The destinations of its title buffer copies done on the card
    /// ([`order_card_copies`]), each with its host copy: written through
    /// that copy as a shader's range is. Known once its steps have run.
    copied: Vec<crate::shadow::Owner>,
    /// The parts [`Host::cross_first`] left for a mend at its last look,
    /// before the refreshes: what of them crosses nothing after the
    /// refreshes had its flight land in between
    /// (`crate::cross_copy::landed_since`).
    left: Vec<crate::cross_copy::Crossing>,
}

/// [`CrossSteps`] of `runs`, one list's lock at a time.
fn cross_steps(runs: &[&HostList]) -> CrossSteps {
    use crate::cross_copy::Placed;
    let mut steps = CrossSteps::default();
    for (list, run) in runs.iter().enumerate() {
        for step in &run.deferred().copies {
            match step {
                Step::Refresh(shadow, address, len) => {
                    let (id, from, to) = (shadow.id(), *address, address.saturating_add(*len));
                    steps.refreshed.push((id, from, to));
                    steps.readers.entry(id).or_insert_with(|| shadow.clone());
                    steps.placed.push(Placed { list, write: false, id, from, to });
                }
                Step::GpuWrite(shadow, address, len) => {
                    let (id, from, to) = (shadow.id(), *address, address.saturating_add(*len));
                    steps.own.push((from, to, id));
                    steps.writers.entry(id).or_insert_with(|| shadow.clone());
                    steps.placed.push(Placed { list, write: true, id, from, to });
                }
                _ => {}
            }
        }
    }
    steps.refreshed.sort_unstable();
    steps.refreshed.dedup();
    steps
}

/// The crossings of `steps`' refreshes against the line as it is now
/// (`crate::cross_copy::find`), with the line's owners that meet those
/// refreshes (in the flights' order) and the writers' copies, from the
/// flights still in the line and those being landed (`Line::landing`:
/// such a flight is out of `Line::line` while its owners stay).
/// `None` if nothing crosses: nothing declared in the line, nothing of it
/// refreshed (most submissions stop there), or every newest writer the
/// reader itself. Under the line's lock: the look is short, and the
/// owners and the copies are of one moment.
#[allow(clippy::type_complexity)]
fn cross_found(
    steps: &CrossSteps,
) -> Option<(
    Vec<crate::cross_copy::Crossing>,
    Vec<crate::shadow::Owner>,
    std::collections::HashMap<u64, std::sync::Arc<crate::shadow::Shadow>>,
)> {
    let line = line();
    if line.written.is_empty() {
        return None;
    }
    let mut read = Vec::new();
    join_ranges(&mut read, steps.refreshed.iter().filter(|r| touches(&line.written, r.1, r.2)).map(|r| (r.1, r.2)));
    if read.is_empty() {
        return None;
    }
    let owners: Vec<crate::shadow::Owner> = line.owners.iter().copied().filter(|o| touches(&read, o.0, o.1)).collect();
    let found = crate::cross_copy::find(&steps.refreshed, &owners);
    if found.is_empty() {
        return None;
    }
    let mut writers = std::collections::HashMap::new();
    let flying = line.line.iter().filter_map(|item| match item {
        Late::Run(flight) => Some(flight.back.iter().map(|(shadow, _)| shadow)),
        _ => None,
    });
    for shadow in flying.flatten().chain(&line.landing) {
        if found.iter().any(|c| c.writer == shadow.id()) {
            writers.entry(shadow.id()).or_insert_with(|| shadow.clone());
        }
    }
    Some((found, owners, writers))
}

/// Whether the part `c` is mended (`crate::cross_copy::decide`): its two
/// copies, or why not. `owners`, `writers`: [`cross_found`]'s.
fn cross_decide(
    c: &crate::cross_copy::Crossing,
    steps: &CrossSteps,
    owners: &[crate::shadow::Owner],
    writers: &std::collections::HashMap<u64, std::sync::Arc<crate::shadow::Shadow>>,
) -> Result<(std::sync::Arc<crate::shadow::Shadow>, std::sync::Arc<crate::shadow::Shadow>), usize> {
    use crate::cross_copy::Side;
    let side = |s: &crate::shadow::Shadow| {
        let (start, len) = s.span();
        Side { start: start as usize, end: (start + len) as usize, carded: s.carded(), in_place: s.in_place() }
    };
    // Every crossing's reader is one of the steps' copies.
    let Some(reader) = steps.readers.get(&c.reader) else {
        return Err(crate::cross_copy::WHY_PLACE);
    };
    let writer = writers.get(&c.writer);
    // What is declared written through the reader itself: by flights in
    // the line, and by this submission's own shaders and card copies.
    let written: Vec<(usize, usize)> =
        owners.iter().chain(&steps.own).chain(&steps.copied).filter(|o| o.2 == c.reader).map(|o| (o.0, o.1)).collect();
    // What flights declare through a third copy (the submission's own
    // writes are no flight's: they stand behind the mend on the queue).
    let others: Vec<(usize, usize)> =
        owners.iter().filter(|o| o.2 != c.reader && o.2 != c.writer).map(|o| (o.0, o.1)).collect();
    crate::cross_copy::decide(c, &side(reader), writer.map(|w| side(w)).as_ref(), &written, &others)?;
    match writer {
        Some(writer) => Ok((reader.clone(), writer.clone())),
        None => Err(crate::cross_copy::WHY_LANDING),
    }
}

/// `VICTORY_CROSS_COPY_OWN=1` (`crate::cross_copy::own_on`; else
/// nothing): the copies that mend what a list of the submission reads
/// through one copy behind an EARLIER list's shader writes through
/// another (`crate::cross_copy::Order::Between`), by the reading list's
/// place, in order, for [`Host::card_before`]. The same rule as across
/// flights decides ([`cross_decide`]): the reader in the card's memory,
/// the part written through the reader by nothing (no flight in the line,
/// no shader of the submission), and by no flight through a third copy
/// (the writer's card side has nothing of that flight's, and the copy
/// would put its older bytes over what the mend across flights brought).
/// The writer needs no merge: its refresh
/// ran just before its range was given to the shaders
/// (`Step::GpuWrite`), and its changed bytes go up with the submission's
/// sends. A part that is not mended stays as it is today (there is no
/// flight to wait for: the write is the submission's own).
fn cross_between(steps: &CrossSteps) -> Vec<(usize, Vec<CrossCopy>)> {
    use crate::cross_copy::Order;
    if !crate::cross_copy::own_on() || !steps.own_found.iter().any(|f| f.1 == Order::Between) {
        return Vec::new();
    }
    let between = || steps.own_found.iter().filter(|f| f.1 == Order::Between);
    // What flights in the line declare written over the parts, through
    // the readers or any other copy.
    let owners: Vec<crate::shadow::Owner> = {
        let line = line();
        let over = |o: &crate::shadow::Owner| between().any(|(c, ..)| o.0 < c.to && c.from < o.1);
        line.owners.iter().copied().filter(over).collect()
    };
    let mut out: Vec<(usize, Vec<CrossCopy>)> = Vec::new();
    let (mut parts, mut bytes) = (0, 0u64);
    for (c, _, reading) in between() {
        let Ok((reader, writer)) = cross_decide(c, steps, &owners, &steps.writers) else {
            continue;
        };
        // (Its next refresh takes the part from title memory again.)
        reader.forget(c.from, c.to);
        let mend = CrossCopy { reader, writer, from: c.from, to: c.to };
        parts += 1;
        bytes += (c.to - c.from) as u64;
        match out.iter_mut().find(|o| o.0 == *reading) {
            Some((_, mends)) => mends.push(mend),
            None => out.push((*reading, vec![mend])),
        }
    }
    out.sort_by_key(|o| o.0);
    crate::cross_copy::own_mended(parts, bytes);
    out
}

/// [`cut_calls`] with each call's labels (`VICTORY_CARD_STAMPS=parts`,
/// one per list in the same places; empty labels give each call none).
fn labelled_calls<'a, T, L>(lists: &'a [T], labels: &'a [L], cuts: &[usize]) -> Vec<(&'a [T], &'a [L])> {
    let calls = cut_calls(lists, cuts);
    if labels.len() != lists.len() {
        return calls.into_iter().map(|call| (call, &[][..])).collect();
    }
    let label_calls = cut_calls(labels, cuts);
    calls.into_iter().zip(label_calls).collect()
}

/// `lists` in calls on the queue: one, or with `cuts` (places in `lists`,
/// in order) a call up to each cut and one from the last on. The parts,
/// none empty.
fn cut_calls<'a, T>(lists: &'a [T], cuts: &[usize]) -> Vec<&'a [T]> {
    let mut out = Vec::with_capacity(cuts.len() + 1);
    let mut at = 0;
    for &cut in cuts {
        let cut = cut.min(lists.len());
        if cut > at {
            out.push(&lists[at..cut]);
            at = cut;
        }
    }
    if at < lists.len() || out.is_empty() {
        out.push(&lists[at..]);
    }
    out
}

#[cfg(test)]
mod cross_tests {
    use super::cut_calls;

    /// The order on the queue with a mend between lists: everything ahead
    /// of the mend's list in one call, the mend's list first in the next.
    #[test]
    fn a_mend_between_lists_begins_a_call_of_its_own() {
        // Prelude 0, list 0, mend, prelude 1, list 1, the compare.
        let lists = ["p0", "l0", "mend", "p1", "l1", "check"];
        assert_eq!(cut_calls(&lists, &[2]), [&["p0", "l0"][..], &["mend", "p1", "l1", "check"][..]]);
        // Unset: one call, as before, and so for no lists at all.
        assert_eq!(cut_calls(&lists, &[]), [&lists[..]]);
        let none: [&str; 0] = [];
        assert_eq!(cut_calls(&none, &[]), [&none[..]]);
        // Two mends; a cut at the start or past the end makes no empty call.
        assert_eq!(cut_calls(&lists, &[2, 4]), [&["p0", "l0"][..], &["mend", "p1"][..], &["l1", "check"][..]]);
        assert_eq!(cut_calls(&lists, &[0, 6, 9]), [&lists[..]]);
        // Every list goes once, in order, whatever the cuts.
        for cuts in [&[1usize][..], &[1, 2, 3, 4, 5], &[3, 3], &[5]] {
            let calls = cut_calls(&lists, cuts);
            assert!(calls.iter().all(|c| !c.is_empty()), "{cuts:?}");
            assert_eq!(calls.concat(), lists, "{cuts:?}");
        }
    }

    /// `VICTORY_CARD_STAMPS=parts`: each call's labels are its lists'.
    #[test]
    fn calls_keep_their_lists_labels() {
        use super::labelled_calls;
        let lists = ["p0", "l0", "mend", "p1", "l1", "check"];
        let labels = ["prelude", "part 1", "mend", "prelude", "part 2", "check"];
        let calls = labelled_calls(&lists, &labels, &[2]);
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0], (&lists[..2], &labels[..2]));
        assert_eq!(calls[1], (&lists[2..], &labels[2..]));
        // No labels (stamps off or `=1`): the same calls, none labelled.
        let none: [&str; 0] = [];
        let calls = labelled_calls(&lists, &none, &[2]);
        assert_eq!(calls, [(&lists[..2], &none[..]), (&lists[2..], &none[..])]);
    }
}

/// With flights in the air ([`late`]): why `runs` cannot be prepared
/// before they are settled, if so. Preparing reads title memory on the
/// CPU (the title's buffer copies, fills of upload memory, textures) and
/// runs steps of ours that may read or write it anywhere; what the
/// flights' shaders write is not there yet. With the reason, the
/// submission's reads ([`submission_reads`]), for the wait to look at
/// again ([`blocked_reads`]).
///
/// With [`order_card_copies`] `cands` gets, for each title buffer copy of
/// `runs` in order, what doing it on the card would take
/// ([`card_copy_candidates`]); left empty with nothing in the air.
fn late_blocked(runs: &[&HostList], cands: &mut Vec<CopyCand>) -> Option<(usize, Vec<Read>)> {
    let (written, owners, copied) = {
        let line = line();
        if line.written.is_empty() {
            return None;
        }
        (line.written.clone(), line.owners.clone(), line.copied.clone())
    };
    if order_card_copies() {
        *cands = card_copy_candidates(runs, &written);
    }
    let reads = submission_reads(runs, cands, !copied.is_empty());
    blocked_reads(&written, &owners, &copied, || reads.iter().copied(), true).map(|why| (why, reads))
}

/// What `runs` read of title memory before the flights in the air land,
/// in order ([`step_read`]). With [`settle_order`]'s copies bit a title
/// buffer copy names the copy in the card's memory that holds its
/// destination whole, if one does (`crate::shadow::order_holder`): looked
/// up here, once a submission and with no list's lock held, not in the
/// wait, which looks at the reads under the line's lock.
///
/// With [`order_card_copies`]: each title buffer copy carries what
/// `cands` says of it (by its place among the copies), and with
/// `refreshes` (the line holds card copy destinations) the refreshes come
/// too, for the alias guard of [`blocked_reads`], and with
/// [`order_holders`] the declared shader writes.
fn submission_reads(runs: &[&HostList], cands: &[CopyCand], refreshes: bool) -> Vec<Read> {
    // A list may be named twice in a submission: one list's lock at a time.
    let mut reads: Vec<Read> = Vec::new();
    let refreshes = refreshes && order_card_copies();
    for list in runs {
        reads.extend(
            list.deferred()
                .copies
                .iter()
                .map(|step| match step {
                    Step::Refresh(shadow, address, len) if refreshes => {
                        let kind = u8::from(shadow.window()) | u8::from(shadow.carded()) << 1;
                        Read::Refresh(shadow.id(), *address, *address + *len, kind)
                    }
                    Step::GpuWrite(shadow, address, len) if refreshes && order_holders() => {
                        Read::Written(shadow.id(), *address, *address + *len)
                    }
                    step => step_read(step),
                })
                .filter(|r| !matches!(r, Read::Nothing)),
        );
    }
    if order_copies() {
        for read in &mut reads {
            if let Read::Copy(dst, _, len, copy, _) = read {
                *copy = crate::shadow::order_holder(*dst, *len).map_or(0, |s| s.id());
            }
        }
    }
    if !cands.is_empty() {
        let mut ordinal = 0;
        for read in &mut reads {
            if let Read::Copy(dst, _, len, _, card) = read {
                *card = match cands.get(ordinal) {
                    Some(Ok(c)) => {
                        // One that writes holders is not recorded behind
                        // earlier card copies (`order_holders`): it waits
                        // for them here, at the first wait, not at its step.
                        let chain = order_chains() && holder_parts(&c.holders, *dst, *dst + *len).is_empty();
                        (c.s.id(), 0, if chain { c.d.id() } else { 0 })
                    }
                    Some(Err(why)) => (0, *why, 0),
                    None => NO_CARD,
                };
                ordinal += 1;
            }
        }
    }
    reads
}

/// [`Read::Copy`]'s card copy part when nothing was looked at.
const NO_CARD: (u64, u8, u64) = (0, CC_UNNEEDED, 0);

/// What a step reads of title memory before the flights in the air land,
/// for [`blocked_reads`].
#[derive(Clone, Copy, Debug)]
enum Read {
    /// A title buffer copy: destination, source, bytes, and the copy in
    /// the card's memory (`Shadow::id`) that holds the destination whole,
    /// 0 for none or with [`settle_order`]'s copies bit off
    /// ([`submission_reads`]); and with [`order_card_copies`] the copy in
    /// the card's memory it would be done from on the card (0 for none)
    /// and else why not (a `CC_` reason, [`CC_UNNEEDED`] if not looked
    /// at), and with [`order_chains`] the host copy it would write (0 for
    /// none or the bit off: [`chained`]).
    Copy(usize, usize, usize, u64, (u64, u8, u64)),
    /// With [`order_card_copies`], while the line holds card copy
    /// destinations: a refresh of a host copy (`Shadow::id`), from, to,
    /// and what the copy is (1 a window, 2 in the card's memory; for the
    /// line that says the first that waits).
    Refresh(u64, usize, usize, u8),
    /// With [`order_holders`], while the line holds card copy destinations:
    /// a declared shader write of a host copy (`Shadow::id`), from, to.
    Written(u64, usize, usize),
    /// A fill of upload memory: source, bytes, a `FILL_` place.
    Fill(usize, usize, u8),
    /// A [`Step::CopyFill`]: as a `Fill`, which waits for nothing in
    /// [`blocked_reads`] where [`copied_holder`] names a copy to take it
    /// from on the card.
    CopyFill(usize, usize, u8),
    /// A fill that may be done on the card ([`Step::CardFill`]): the copy
    /// (`Shadow::id`), source, bytes.
    CardFill(u64, usize, usize),
    /// A texture's memory: address, bytes.
    Texture(usize, usize),
    /// A step of ours that may read or write title memory anywhere.
    Run,
    Nothing,
}

fn step_read(step: &Step) -> Read {
    match step {
        &Step::Copy(dst, src, len) => Read::Copy(dst, src, len, 0, NO_CARD),
        &Step::Fill(_, src, len, site) => Read::Fill(src, len, site),
        &Step::CopyFill { src, len, site, .. } => Read::CopyFill(src, len, site),
        Step::CardFill { shadow, src, len, .. } => Read::CardFill(shadow.id(), *src, *len),
        Step::Texture(staging) => {
            let (at, len) = staging.memory();
            Read::Texture(at, len)
        }
        Step::Run(_) => Read::Run,
        Step::Refresh(..) | Step::GpuWrite(..) | Step::Host(_) => Read::Nothing,
    }
}

/// The destinations of a submission's title buffer copies, in order and
/// joined: a fill on the card must not read bytes one of them writes (the
/// copy runs on the CPU at its step; its bytes would go up ahead of the
/// fill whatever the order of the two).
fn copy_dsts(reads: impl Iterator<Item = Read>) -> Vec<(usize, usize)> {
    let mut dsts = Vec::new();
    join_ranges(
        &mut dsts,
        reads.filter_map(|r| match r {
            Read::Copy(dst, _, len, ..) => Some((dst, dst + len)),
            _ => None,
        }),
    );
    dsts
}

/// [`blocked_by`] of a submission's reads (`reads` gives them in order,
/// again each time it is called). A fill that may be done on the card
/// waits for nothing if only its own copy's flights may write its bytes
/// and no title buffer copy of the submission writes them.
///
/// With [`order_card_copies`]: a title buffer copy whose source only the
/// flights of the copy it would be done from may write, and whose
/// destination no flight may write, waits for nothing (it is done on the
/// card); with [`order_chains`] one whose destination only earlier card
/// copies into its destination's host copy declared does not either
/// ([`chained`]), nor a copy fill after such a copy lying whole in its
/// destination ([`copy_fill_source`]; a fill on the card too, with
/// [`order_copy_fills`]); and a refresh of a host copy waits while
/// `copied` (the line's card copy destinations) holds bytes of it as
/// another copy's: its title bytes there are older than the card copy,
/// until the landing ([`refresh_waits`]; with [`order_holders`] not where
/// the card copies wrote it too).
fn blocked_reads<I: Iterator<Item = Read>>(
    written: &[(usize, usize)],
    owners: &[crate::shadow::Owner],
    copied: &[crate::shadow::Owner],
    reads: impl Fn() -> I,
    count: bool,
) -> Option<usize> {
    blocked_reads_as(order_holders(), written, owners, copied, reads, count)
}

/// [`blocked_reads`], with [`order_holders`] as `holders` (for testing).
fn blocked_reads_as<I: Iterator<Item = Read>>(
    holders: bool,
    written: &[(usize, usize)],
    owners: &[crate::shadow::Owner],
    copied: &[crate::shadow::Owner],
    reads: impl Fn() -> I,
    count: bool,
) -> Option<usize> {
    if written.is_empty() {
        return None;
    }
    let mut dsts: Option<Vec<(usize, usize)>> = None;
    // The title buffer copies so far that pass for the card (destination,
    // source, bytes), for the fills after them (`copy_fill_source`).
    let mut on_card: Vec<(usize, usize, usize)> = Vec::new();
    for read in reads() {
        match read {
            Read::Copy(dst, src, len, copy, card) => {
                let source = touches(written, src, src + len);
                let destination = touches(written, dst, dst + len);
                if !source && !destination {
                    continue;
                }
                // On the card, in order with the source's own flights
                // (`Batch::card_copy`), and with `order_chains` behind
                // earlier card copies into the same host copy.
                if source
                    && card.0 != 0
                    && (!destination || chained(owners, copied, card.2, dst, dst + len))
                    && crate::shadow::fill_owned(owners, card.0, src, src + len) == Some(true)
                {
                    on_card.push((dst, src, len));
                    continue;
                }
                // Only reads what flights may write: not waited for, and
                // checked when they land (`fill_ahead`, level 2).
                if !destination && fill_ahead::copies() {
                    if count {
                        fill_ahead::read(src, len, true);
                    }
                    continue;
                }
                // Into what only the flights of the copy holding it may
                // write: in order with them (`Shadow::copy_in_order`).
                let own = !source && copy != 0 && crate::shadow::fill_owned(owners, copy, dst, dst + len) == Some(true);
                if own {
                    continue;
                }
                if count {
                    LATE_STATS[15].fetch_add(1, Ordering::Relaxed);
                    count_moved(copied, &[(src, src + len), (dst, dst + len)]);
                    let why = if source {
                        COPIES_SOURCE
                    } else if copy == 0 {
                        COPIES_NO_CARD
                    } else {
                        COPIES_OTHER_COPY
                    };
                    ORDER_COPIES[why].fetch_add(1, Ordering::Relaxed);
                    if source && order_card_copies() {
                        let cc = if card.0 == 0 {
                            card.1
                        } else if destination {
                            CC_DST_IN_AIR
                        } else {
                            CC_OTHER_COPY
                        };
                        if let Some(n) = ORDER_CARD_COPIES.get(usize::from(cc)) {
                            n.fetch_add(1, Ordering::Relaxed);
                        }
                        if cc == CC_DST_IN_AIR {
                            say_dst_in_air((dst, src, len), card, owners, copied);
                        }
                    }
                    // Which copy, the first time for each reason.
                    static SAID: [std::sync::Once; 3] = [const { std::sync::Once::new() }; 3];
                    SAID[why].call_once(|| {
                        tracing::info!(
                            dst = format_args!("{dst:#x}"),
                            src = format_args!("{src:#x}"),
                            len,
                            source,
                            destination,
                            copy,
                            why = match why {
                                COPIES_SOURCE => "its source is memory flights in the air may write",
                                COPIES_NO_CARD => {
                                    "its destination is, and no copy in the card's memory holds it whole \
                                     (or the copies bit is off)"
                                }
                                _ => "its destination is, and another copy's flight declared it",
                            },
                            "a title buffer copy waits for flights (said once for each reason)"
                        );
                    });
                }
                return Some(WHY_READ);
            }
            Read::Fill(src, len, site) | Read::CopyFill(src, len, site) => {
                // Copied on the card from the source of an earlier card
                // copy of the submission that holds it whole
                // (`Order::copy_fill_from_source`): with `order_chains`
                // that copy may be into a destination in the air. Should
                // the copy fall back at its step, it waits there first,
                // and the fill after it reads title memory then.
                if matches!(read, Read::CopyFill(..)) && copy_fill_source(on_card.iter().copied(), src, len).is_some() {
                    continue;
                }
                // On the card behind the flights of the copy holding it
                // (`Batch::copy_fill`), which takes none that a title
                // buffer copy of the submission writes into (with
                // `order_chains` one may be into such a destination).
                let holder = if holders {
                    copied_holder_any(copied, owners, src, src + len)
                } else {
                    copied_holder(copied, owners, src, src + len)
                };
                if matches!(read, Read::CopyFill(..)) && holder.is_some() {
                    let dsts = dsts.get_or_insert_with(|| copy_dsts(reads()));
                    if !touches(dsts, src, src + len) {
                        continue;
                    }
                }
                if touches(written, src, src + len) {
                    // Not waited for, and checked when the flights land
                    // (`fill_ahead`).
                    if fill_ahead::on() {
                        if count {
                            fill_ahead::read(src, len, false);
                        }
                        continue;
                    }
                    if count {
                        LATE_STATS[16].fetch_add(1, Ordering::Relaxed);
                        count_moved(copied, &[(src, src + len)]);
                        if order_fills() {
                            ORDER_FILLS[FILLS_PLAIN + usize::from(site.min(2))].fetch_add(1, Ordering::Relaxed);
                        }
                    }
                    return Some(WHY_READ);
                }
            }
            Read::CardFill(id, src, len) => {
                if !touches(written, src, src + len) {
                    continue;
                }
                // As a copy fill after a card copy holding it
                // (`Batch::card_fill` asks `copy_fill_from_source` first,
                // with `order_copy_fills` only).
                if order_copy_fills() && copy_fill_source(on_card.iter().copied(), src, len).is_some() {
                    continue;
                }
                let own = crate::shadow::fill_owned(owners, id, src, src + len) == Some(true);
                let dsts = dsts.get_or_insert_with(|| copy_dsts(reads()));
                let title_copy = touches(dsts, src, src + len);
                if own && !title_copy {
                    continue;
                }
                if count {
                    LATE_STATS[16].fetch_add(1, Ordering::Relaxed);
                    count_moved(copied, &[(src, src + len)]);
                    ORDER_FILLS[if own { FILLS_TITLE_COPY } else { FILLS_OTHER_COPY }].fetch_add(1, Ordering::Relaxed);
                }
                return Some(WHY_READ);
            }
            Read::Texture(at, len) => {
                if touches(written, at, at + len) {
                    if count {
                        LATE_STATS[17].fetch_add(1, Ordering::Relaxed);
                        count_moved(copied, &[(at, at + len)]);
                    }
                    return Some(WHY_READ);
                }
            }
            Read::Refresh(id, from, to, kind) => {
                let waits = refresh_waits(copied, id, from, to, holders);
                if count {
                    say_refresh(id, (from, to), kind, copied, waits, holders);
                }
                if waits.is_some() {
                    return Some(WHY_READ);
                }
            }
            Read::Written(id, from, to) if holders => {
                let waits = shader_write_waits(copied, id, from, to);
                if count && let Some((lo, hi)) = waits {
                    say_shader_write(id, (from, to), (lo, hi), copied);
                }
                if waits.is_some() {
                    return Some(WHY_READ);
                }
            }
            Read::Run => return Some(WHY_RUN),
            Read::Written(..) | Read::Nothing => {}
        }
    }
    None
}

/// With [`order_card_copies`]: a title buffer copy that may be done on the
/// card (`card`, its [`Read::Copy`] part) waits because flights in the air
/// (`owners`, the line's, with its card copy destinations `copied`)
/// declared its destination: counted if only card copies into one host
/// copy did ([`CC_DST_IN_AIR_COPIES`]), and the first said, with the
/// declarations over the destination.
fn say_dst_in_air(
    (dst, src, len): (usize, usize, usize),
    card: (u64, u8, u64),
    owners: &[crate::shadow::Owner],
    copied: &[crate::shadow::Owner],
) {
    let end = dst + len;
    let by_copies = card_copies_over(owners, copied, dst, end);
    if by_copies.is_some() {
        ORDER_CARD_COPIES[CC_DST_IN_AIR_COPIES].fetch_add(1, Ordering::Relaxed);
    }
    static SAID: std::sync::Once = std::sync::Once::new();
    if SAID.is_completed() {
        return;
    }
    let over: Vec<String> = owners
        .iter()
        .filter(|o| o.0 < end && dst < o.1)
        .take(8)
        .map(|o| {
            let what = if copied.contains(o) { "a card copy's destination" } else { "a shader write" };
            format!("{what} {:#x}..{:#x} of copy {}", o.0, o.1, o.2)
        })
        .collect();
    let touching = owners.iter().filter(|o| o.0 < end && dst < o.1).count();
    SAID.call_once(|| {
        tracing::info!(
            dst = format_args!("{dst:#x}"),
            src = format_args!("{src:#x}"),
            len,
            source_copy = card.0,
            destination_copy = card.2,
            only_card_copies_of = by_copies.unwrap_or(0),
            touching,
            listed = over.join("; "),
            "a card copy waits: flights in the air declared its destination (VICTORY_SETTLE_ORDER card_copies; said \
             once; destination_copy 0 with the chains bit off)"
        );
    });
}

/// With [`order_card_copies`]: a read of `spans` that waits for flights
/// touches a card copy's destination in the air (`copied`, the line's):
/// counted ([`CC_MOVED_READS`]), as it may be the wait the copy done on
/// the card saved its own submission, moved here. Before the copy's
/// landing the destination is declared written, as a shader write is.
fn count_moved(copied: &[crate::shadow::Owner], spans: &[(usize, usize)]) {
    if !copied.is_empty() && spans.iter().any(|&(from, to)| copied.iter().any(|&(a, e, _)| a < to && from < e)) {
        ORDER_CARD_COPIES[CC_MOVED_READS].fetch_add(1, Ordering::Relaxed);
    }
}

/// With [`order_holders`]: a submission's shader write of host copy `id`
/// over `[from, to)` waits at its first wait for the landing of another
/// copy's card copy destination over it (`first`, the bytes they share;
/// `copied`, the line's): counted, and the first said once.
fn say_shader_write(id: u64, (from, to): (usize, usize), first: (usize, usize), copied: &[crate::shadow::Owner]) {
    ORDER_CARD_COPIES[CC_HOLDERS_WRITE_WAITS].fetch_add(1, Ordering::Relaxed);
    LATE_STATS[19].fetch_add(1, Ordering::Relaxed);
    static SAID: std::sync::Once = std::sync::Once::new();
    SAID.call_once(|| {
        let listed: Vec<String> = copied
            .iter()
            .filter(|&&(a, e, of)| of != id && a < to && from < e)
            .take(8)
            .map(|&(a, e, of)| format!("{a:#x}+{} of copy {of}", e - a))
            .collect();
        tracing::info!(
            copy = id,
            from = format_args!("{from:#x}"),
            to = format_args!("{to:#x}"),
            first = format_args!("{:#x}..{:#x}", first.0, first.1),
            listed = listed.join("; "),
            "a shader write waits for the landing of a card copy destination of another host copy over it \
             (VICTORY_SETTLE_ORDER holders; said once)"
        );
    });
}

/// The alias guard's verdict on a submission's refresh of host copy `id`
/// over `[from, to)` (`kind`, as [`Read::Refresh`]) at its first wait,
/// against the line's card copy destinations `copied`: `waits`, the first
/// bytes that keep it waiting ([`refresh_waits`]). Counted: a refresh that
/// waits (a settle for title memory read by a refresh of another copy, its
/// bytes and those of it over card copy destinations of other copies), and
/// with `holders` one over such destinations that waits for nothing; the
/// first that waits said once, with the destinations over it.
fn say_refresh(
    id: u64,
    (from, to): (usize, usize),
    kind: u8,
    copied: &[crate::shadow::Owner],
    waits: Option<(usize, usize)>,
    holders: bool,
) {
    let others: Vec<&crate::shadow::Owner> =
        copied.iter().filter(|&&(a, e, of)| of != id && a < to && from < e).collect();
    if others.is_empty() {
        return;
    }
    // The bytes of the refresh under other copies' card copy destinations.
    let mut over = Vec::new();
    join_ranges(&mut over, others.iter().map(|&&(a, e, _)| (a.max(from), e.min(to))));
    let over_bytes: usize = over.iter().map(|&(a, e)| e - a).sum();
    let Some((lo, hi)) = waits else {
        if holders {
            ORDER_CARD_COPIES[CC_HOLDERS_FREE].fetch_add(1, Ordering::Relaxed);
        }
        return;
    };
    ORDER_CARD_COPIES[CC_ALIAS_WAITS].fetch_add(1, Ordering::Relaxed);
    ORDER_CARD_COPIES[CC_ALIAS_WAIT_BYTES].fetch_add((to - from) as u64, Ordering::Relaxed);
    ORDER_CARD_COPIES[CC_ALIAS_WAIT_OVER].fetch_add(over_bytes as u64, Ordering::Relaxed);
    LATE_STATS[18].fetch_add(1, Ordering::Relaxed);
    static SAID: std::sync::Once = std::sync::Once::new();
    if SAID.is_completed() {
        return;
    }
    let listed: Vec<String> = others
        .iter()
        .take(8)
        .map(|&&(a, e, of)| {
            let (lo, hi) = (a.max(from), e.min(to));
            let own = copied.iter().any(|&(b, f, k)| k == id && b <= lo && hi <= f);
            format!(
                "{a:#x}+{} of copy {of} ({} bytes over the refresh{})",
                e - a,
                hi - lo,
                if own { ", this copy's too" } else { "" }
            )
        })
        .collect();
    SAID.call_once(|| {
        tracing::info!(
            copy = id,
            window = kind & 1 != 0,
            card = kind & 2 != 0,
            from = format_args!("{from:#x}"),
            to = format_args!("{to:#x}"),
            len = to - from,
            over = over_bytes,
            first_waiting = format_args!("{lo:#x}..{hi:#x}"),
            destinations = others.len(),
            listed = listed.join("; "),
            holders,
            "a refresh of a host copy waits for the landing of card copy destinations of other copies over it \
             (VICTORY_SETTLE_ORDER aliased; said once)"
        );
    });
}

/// For the submitting threads' line (diagnostics): of a submission's time
/// before it starts preparing (from `called` to `started`), in
/// microseconds: waiting for the submission lock (until `locked`), the
/// settle of flights first (`settled_first`, from `locked`), and the rest
/// (the sweep, with its settle every second and a half, and the slots that
/// waited for a texture's host copy). The three were one "waiting for the
/// submission lock" before.
#[cfg(feature = "diagnostics")]
fn before_preparing(
    called: std::time::Instant,
    locked: std::time::Instant,
    settled_first: std::time::Duration,
    started: std::time::Instant,
) -> [u64; 3] {
    let lock = locked.saturating_duration_since(called).as_micros() as u64;
    let after = started.saturating_duration_since(locked);
    let first = settled_first.min(after);
    [lock, first.as_micros() as u64, (after - first).as_micros() as u64]
}

/// The ranges among `declared` (the title memory flights' shaders may
/// write, as declared) that `reads` touch, each once: what a settle for
/// those reads waits on. A read that touches `joined` (the line's joined
/// ranges) and no declared range there is put on the joined range it
/// touches, marked so (its flights were being landed). At most `most`.
#[cfg(any(test, feature = "diagnostics"))]
fn causes_of(
    declared: &[(usize, usize)],
    joined: &[(usize, usize)],
    reads: &[(usize, usize)],
    most: usize,
) -> Vec<((usize, usize), bool)> {
    let mut out: Vec<((usize, usize), bool)> = Vec::new();
    for &(from, to) in reads {
        if out.len() >= most {
            break;
        }
        if !touches(joined, from, to) {
            continue;
        }
        let mut found = false;
        for &d in declared.iter().filter(|d| d.0 < to && from < d.1) {
            found = true;
            if !out.contains(&(d, false)) {
                out.push((d, false));
            }
        }
        if !found {
            for &j in joined.iter().filter(|j| j.0 < to && from < j.1) {
                if !out.contains(&(j, true)) {
                    out.push((j, true));
                }
            }
        }
    }
    out.truncate(most);
    out
}

/// The flights' declared ranges in the line now, each once, in order:
/// all of them, or with `of` those of that host copy only.
#[cfg(feature = "diagnostics")]
fn line_declared(of: Option<&std::sync::Arc<crate::shadow::Shadow>>) -> (Vec<(usize, usize)>, Vec<(usize, usize)>) {
    let line = line();
    let mut declared: Vec<(usize, usize)> = line
        .line
        .iter()
        .filter_map(|item| match item {
            Late::Run(flight) => Some(flight),
            _ => None,
        })
        .flat_map(|flight| flight.back.iter())
        .filter(|(shadow, _)| of.is_none_or(|of| std::sync::Arc::ptr_eq(of, shadow)))
        .flat_map(|(_, ranges)| ranges.iter().copied())
        .collect();
    declared.sort_unstable();
    declared.dedup();
    (declared, line.written.clone())
}

/// Fills of upload memory that read title memory flights in the air may
/// write are not waited for (`VICTORY_FILL_NO_WAIT=1`; off by default;
/// `=2` also title buffer copies that only read such memory): what the
/// flights' shaders then put into title memory is compared with what such
/// fills read, and the first fill found to have read bytes a flight
/// changed afterwards turns the waiting back on for the rest of the run.
///
/// Why: a flight declares every range its shaders can store to, and the
/// title has an unordered view over the whole of a 182 MB heap
/// (0xb10000), whose copy is in the card's memory; its per-draw constants
/// lie in the same heap. So about one fill and one title buffer copy a
/// frame waited until those flights had landed ("title memory read" on
/// the settle line, 40-47 ms a frame in small5), while only about 1% of
/// the heap's pieces were found written when the flights landed.
///
/// shortcut: speculative. A fill that reads bytes a flight in the air is
/// about to change takes the old bytes, and that one submission draws
/// with them before the check turns the waiting on (said once in the
/// log). A title buffer copy (level 2) leaves the old bytes in its
/// destination until the title writes it again. The idea and the name
/// are neptune-fps's (VICTORY_FILL_NO_WAIT), re-typed for our reads.
mod fill_ahead {
    use std::collections::HashMap;
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
    use std::sync::{Mutex, OnceLock};

    /// Reads are looked up by the 64 KiB of title memory they lie in.
    const PIECE: usize = 1 << 16;
    /// A read is checked against flights that land this many frames after
    /// it at most (flights are settled at every present that waits, and
    /// at 256 lists in the air).
    const KEEP: u64 = 16;

    /// A flight changed bytes a read had taken ahead of it: reads wait.
    static WAIT: AtomicBool = AtomicBool::new(false);
    /// Since the last frame line: fills that read ahead, title buffer
    /// copies that did, landings' writes that fell in the same piece as a
    /// read and were compared. Since the start: reads that took bytes a
    /// flight then changed.
    static COUNT: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

    /// A read ahead: from, to, the frame it was in, and the last
    /// submission started then (the flights in the air had that number or
    /// a lower one; only their writes can be ones it missed).
    type Ahead = (usize, usize, u64, u64);

    #[derive(Default)]
    struct Piece {
        /// The frame its old reads were last dropped in.
        pruned: u64,
        reads: Vec<Ahead>,
    }

    static READS: Mutex<Option<HashMap<usize, Piece>>> = Mutex::new(None);

    /// The lowest submission number among the flights the relay is
    /// landing now; 0 when not known (a settle on the submitting thread),
    /// and then every write is compared.
    static LANDING: AtomicU64 = AtomicU64::new(0);

    pub(super) fn landing(first: u64) {
        LANDING.store(first, Relaxed);
    }

    /// The switch's level: 0 off, 1 fills, 2 fills and copies.
    fn level() -> u8 {
        static LEVEL: OnceLock<u8> = OnceLock::new();
        *LEVEL.get_or_init(|| {
            let level = match std::env::var("VICTORY_FILL_NO_WAIT").as_deref().map(str::trim) {
                Ok("1") => 1,
                Ok("2") => 2,
                _ => 0,
            };
            if level > 0 {
                tracing::info!(
                    level,
                    "fills of upload memory{} that read what flights in the air may write are not waited for, and are \
                     checked when the flights land (VICTORY_FILL_NO_WAIT)",
                    if level > 1 { " and title buffer copies" } else { "" }
                );
            }
            level
        })
    }

    /// Whether fills read ahead of the flights now.
    pub(super) fn on() -> bool {
        level() >= 1 && !WAIT.load(Relaxed)
    }

    /// Whether title buffer copies that only read what flights may write
    /// do too.
    pub(super) fn copies() -> bool {
        level() >= 2 && !WAIT.load(Relaxed)
    }

    /// A fill (or a copy) reads `len` bytes at `src` ahead of flights that
    /// may write them.
    pub(super) fn read(src: usize, len: usize, copy: bool) {
        if len == 0 {
            return;
        }
        COUNT[usize::from(copy)].fetch_add(1, Relaxed);
        let frame = crate::frame::current();
        let started = super::STARTED.load(Relaxed);
        let mut reads = READS.lock().unwrap_or_else(|e| e.into_inner());
        let map = reads.get_or_insert_with(HashMap::new);
        for piece in src / PIECE..=(src + len - 1) / PIECE {
            let p = map.entry(piece).or_default();
            if p.pruned != frame {
                p.pruned = frame;
                p.reads.retain(|r| r.2 + KEEP >= frame);
            }
            p.reads.push((src, src + len, frame, started));
        }
    }

    /// A landing is about to put `new` into title memory at `at` (what
    /// shaders wrote, merged into the title's bytes).
    pub(crate) fn wrote(at: usize, new: &[u8]) {
        if new.is_empty() || level() == 0 || WAIT.load(Relaxed) {
            return;
        }
        let frame = crate::frame::current();
        let landing = LANDING.load(Relaxed);
        let end = at + new.len();
        let hits: Vec<(usize, usize, u64)> = {
            let reads = READS.lock().unwrap_or_else(|e| e.into_inner());
            let Some(map) = reads.as_ref() else {
                return;
            };
            let mut hits: Vec<(usize, usize, u64)> = (at / PIECE..=(end - 1) / PIECE)
                .filter_map(|piece| map.get(&piece))
                .flat_map(|p| p.reads.iter().copied())
                .filter(|r| r.0 < end && r.1 > at && r.2 + KEEP >= frame && (landing == 0 || landing <= r.3))
                .map(|r| (r.0, r.1, r.2))
                .collect();
            hits.sort_unstable();
            hits.dedup();
            hits
        };
        if hits.is_empty() {
            return;
        }
        COUNT[2].fetch_add(1, Relaxed);
        let mut now = Vec::new();
        for (from, to, read_in) in hits {
            let (a, b) = (from.max(at), to.min(end));
            now.clear();
            now.resize(b - a, 0);
            // Title memory as it is, which is what the read took unless
            // the title wrote it since; not there: nothing to say.
            if !super::read_into(a as *const u8, &mut now) || now[..] == new[a - at..b - at] {
                continue;
            }
            let n = COUNT[3].fetch_add(1, Relaxed) + 1;
            let first = now.iter().zip(&new[a - at..b - at]).position(|(x, y)| x != y).unwrap_or(0);
            if !WAIT.swap(true, Relaxed) {
                tracing::warn!(
                    "a read of {} bytes at {from:#x} in frame {read_in} went ahead of a flight whose shaders changed them \
                     (first at {:#x}, landed in frame {frame}): that submission used the bytes from before. Fills and copies \
                     wait for flights again from here on (VICTORY_FILL_NO_WAIT; {n} such reads)",
                    to - from,
                    a + first
                );
            }
            return;
        }
    }

    /// With the frame-rate line.
    pub(super) fn line(frames: f64) {
        if level() == 0 {
            return;
        }
        let [fills, copies, looked] = [0, 1, 2].map(|i| COUNT[i].swap(0, Relaxed));
        let kept = {
            let frame = crate::frame::current();
            let mut reads = READS.lock().unwrap_or_else(|e| e.into_inner());
            reads.as_mut().map_or(0, |map| {
                map.retain(|_, p| {
                    p.reads.retain(|r| r.2 + KEEP >= frame);
                    !p.reads.is_empty()
                });
                map.values().map(|p| p.reads.len()).sum::<usize>()
            })
        };
        tracing::info!(
            "reads of title memory flights may write, not waited for, per frame (VICTORY_FILL_NO_WAIT={}): fills {:.1}, \
             title buffer copies {:.1}; landings' writes compared with one {:.1}; reads that took bytes a flight then \
             changed, since the start: {}{}; {kept} reads kept to check",
            level(),
            fills as f64 / frames,
            copies as f64 / frames,
            looked as f64 / frames,
            COUNT[3].load(Relaxed),
            if WAIT.load(Relaxed) { " (they wait again)" } else { "" }
        );
    }
}

pub(crate) use fill_ahead::wrote as shaders_wrote;

/// The ranges a settle for title memory read waits on ([`causes_of`]), and
/// what read it: the kind of the first read that touched them (0 a buffer
/// copy, 1 a fill of upload memory, 2 a texture) and the bytes of all such
/// reads (diagnostics).
#[cfg(feature = "diagnostics")]
fn read_causes(runs: &[&HostList]) -> (Vec<((usize, usize), bool)>, (u8, u64)) {
    let mut reads: Vec<(usize, usize, u8)> = Vec::new();
    for list in runs {
        for step in &list.deferred().copies {
            match step {
                &Step::Copy(dst, src, len) => {
                    reads.push((src, src + len, 0));
                    reads.push((dst, dst + len, 0));
                }
                &Step::Fill(_, src, len, _) | &Step::CopyFill { src, len, .. } => reads.push((src, src + len, 1)),
                Step::CardFill { src, len, .. } => reads.push((*src, *src + *len, 1)),
                Step::Texture(staging) => {
                    let (at, len) = staging.memory();
                    reads.push((at, at + len, 2));
                }
                _ => {}
            }
        }
    }
    let (declared, joined) = line_declared(None);
    let touching: Vec<(usize, usize, u8)> = reads.into_iter().filter(|r| touches(&joined, r.0, r.1)).collect();
    let kind = touching.first().map_or(1, |r| r.2);
    let bytes = touching.iter().map(|r| (r.1 - r.0) as u64).sum();
    let spans: Vec<(usize, usize)> = touching.iter().map(|r| (r.0, r.1)).collect();
    (causes_of(&declared, &joined, &spans, 16), (kind, bytes))
}

/// The ranges a settle for title memory changed under shader writes waits
/// on: the declared ranges of the stale span's host copy that it touches,
/// or the span itself, marked, if none (diagnostics).
#[cfg(feature = "diagnostics")]
fn stale_causes(stale: &StaleSpan) -> Vec<((usize, usize), bool)> {
    let (shadow, from, to) = stale;
    let (declared, _) = line_declared(Some(shadow));
    let span = [(*from, *to)];
    let causes = causes_of(&declared, &span, &span, 16);
    if causes.is_empty() { vec![((*from, *to), true)] } else { causes }
}

/// With flights in the air, after the submission's write-watch asking:
/// whether `runs` refresh a range of a host copy that a flight's shaders
/// may write and that the title wrote since it was last copied. The
/// refresh leaves ranges shaders are writing alone (`Shadow::update`), so
/// the title's bytes there would reach the card a submission late. The
/// first span found so, if any (the spans after it are not looked at).
///
/// With `order` ([`settle_order`]) its budgets are spent: with the stale
/// bit, a copy in the card's memory whose title bytes the journal cannot
/// tell is compared instead, against the line's owners as they are now.
///
/// With [`order_card_copies`], a span found that holds a card copy's
/// destination in the air ([`Line::copied`], of the span's own copy) is
/// counted ([`CC_MOVED_STALE`]): the settle may be the wait that copy
/// saved its own submission, moved here.
fn stale_under_flights(runs: &[&HostList], order: Option<&mut Order>) -> Option<StaleSpan> {
    let stale = first_stale(runs, order);
    if order_card_copies()
        && let Some((shadow, from, to)) = &stale
    {
        let id = shadow.id();
        if line().copied.iter().any(|&(a, e, of)| of == id && a < *to && *from < e) {
            ORDER_CARD_COPIES[CC_MOVED_STALE].fetch_add(1, Ordering::Relaxed);
        }
    }
    stale
}

/// [`stale_under_flights`]' search.
fn first_stale(runs: &[&HostList], order: Option<&mut Order>) -> Option<StaleSpan> {
    use std::sync::Arc;
    // Per copy, the span of what is refreshed (a flush brings that much
    // up to date at most).
    let mut spans: Vec<(Arc<crate::shadow::Shadow>, usize, usize)> = Vec::new();
    for list in runs {
        for step in &list.deferred().copies {
            if let Step::Refresh(shadow, address, len) = step
                && shadow.writes_pending()
            {
                match spans.iter_mut().find(|s| Arc::ptr_eq(&s.0, shadow)) {
                    Some(s) => (s.1, s.2) = (s.1.min(*address), s.2.max(*address + *len)),
                    None => spans.push((shadow.clone(), *address, *address + *len)),
                }
            }
        }
    }
    if late_exact() && merge_under_writes() {
        // The title's bytes are put in beside the flights' writes; a
        // settle is still due where that could not be done. At most this
        // many changed runs go up to copies in the card's memory, each a
        // copy of its own there (`under_writes_runs`).
        let mut runs_left = under_writes_runs();
        let Some(order) = order.filter(|_| order_stale()) else {
            return spans
                .into_iter()
                .find(|(shadow, from, to)| shadow.merge_under_writes(*from, *to - *from, &mut runs_left, None));
        };
        // The owners once: flights only land meanwhile, so these are more
        // than are in the air, never fewer.
        let owners = line().owners.clone();
        let Order { runs_left, bytes_left, .. } = order;
        return spans.into_iter().find(|(shadow, from, to)| {
            let compare = crate::shadow::Compare { owners: &owners, bytes_left: &mut *bytes_left };
            shadow.merge_under_writes(*from, *to - *from, runs_left, Some(compare))
        });
    }
    spans.into_iter().find(|(shadow, from, to)| shadow.stale_under_writes(*from, *to - *from))
}

/// The most changed runs of title bytes a submission sends up to copies
/// in the card's memory under flights' shader writes, each a copy of its
/// own bytes, before the flights are settled instead
/// (`VICTORY_UNDER_WRITES_RUNS`, 512 by default; 1 to 2^20).
///
/// The cell scene's title changes 13,000-16,000 runs in one 64 KiB piece
/// there, about two bytes each, so 512 ran out about every other frame
/// and the submitting thread stood 14-21 ms a frame in those settles
/// ("pieces over the runs cap" on the settle order line). Raised, the
/// runs go up in the sync list (one copy each; with
/// `crate::shadow::under_writes_words` neighbouring ones are one) and
/// the pieces they lie in are hashed in joined passes ([`rehash_runs`]).
/// The idea and the name are neptune-fps's (VICTORY_UNDER_WRITES_RUNS).
fn under_writes_runs() -> usize {
    static RUNS: OnceLock<usize> = OnceLock::new();
    *RUNS.get_or_init(|| {
        let runs = std::env::var("VICTORY_UNDER_WRITES_RUNS").ok().and_then(|v| v.trim().parse::<usize>().ok());
        let runs = runs.map_or(512, |n| n.clamp(1, 1 << 20));
        if runs != 512 {
            tracing::info!(
                runs,
                words = crate::shadow::under_writes_words(),
                "changed runs of title bytes under flights' shader writes sent up per submission before a settle \
                 (VICTORY_UNDER_WRITES_RUNS)"
            );
        }
        runs
    })
}

/// Whether a list declares a range its shaders write once until it next
/// writes title memory (`VICTORY_DECLARE_ONCE=1`; off by default), not at
/// every dispatch or draw that names it ([`HostList::defer_gpu_write`]).
///
/// The dispatches of a frame declare the same few ranges thousands of
/// times; each declaration is a step for the submitting thread (a flush of
/// its copy's pending refresh and a snapshot of the range) and a look for
/// every walk over the steps. A second declaration of a range with no
/// title write between finds the range pending already: the refreshes
/// leave it alone, and its snapshot is the one taken at the first. The
/// idea is avatarmanz/VIctory-7900XTX b32fb997 (from Belobug dd799aad), as
/// neptune-fps took it (VICTORY_DECLARE_ONCE), re-typed.
fn declare_once() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("VICTORY_DECLARE_ONCE").is_some_and(|v| v == "1");
        if on {
            tracing::info!("a list declares a range its shaders write once until it next writes title memory (VICTORY_DECLARE_ONCE)");
        }
        on
    })
}

/// Since the last frame-rate line: ranges shaders write declared as steps,
/// and declared again and left out ([`declare_once`]).
static DECLARED_ONCE: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// A refreshed span of a host copy (the copy, from, to).
type StaleSpan = (std::sync::Arc<crate::shadow::Shadow>, usize, usize);

/// A fence signal on a queue ([`late`]): goes behind the flights in the
/// air, if there are any, and is set when they are settled. Whether it
/// did; if not the caller sets the fence now.
pub(crate) fn late_signal(fence: usize, value: u64) -> bool {
    if !late() {
        return false;
    }
    let mut line = line();
    if line.line.is_empty() && !line.settling {
        return false;
    }
    line.line.push(Late::Signal(fence, value));
    LATE_STATS[14].fetch_add(1, Ordering::Relaxed);
    drop(line);
    // A signal alone (behind a settle under way) has no flight to wake
    // the helper thread for it.
    LINE_MOVED.notify_one();
    RELAY_MOVED.notify_one();
    true
}

/// Diagnostics (`crate::wait_order`): whether a signal of `fence` to
/// `value` or more is in the line of flights (sent to the host queue,
/// not set yet).
/// shortcut: one a landing has taken out of the line and not set yet is
/// not seen (the wait then counts as passed early).
#[cfg(feature = "diagnostics")]
pub(crate) fn late_signal_ahead(fence: usize, value: u64) -> bool {
    late() && line().line.iter().any(|item| matches!(item, Late::Signal(f, v) if *f == fence && *v >= value))
}

/// A queue stands at `wait`, which memory does not meet now ([`late`]):
/// whether it is met once the flights in the air have run. A flight's
/// bottom-of-pipe write of a value that meets it says yes without a wait
/// for the card: the part behind the wait goes to the card behind that
/// flight, which is the order the wait asks for. If the flights may write
/// the value in a way not known here (shaders, a timestamp, another
/// width), they are settled and memory is asked again.
pub(crate) fn late_met(wait: &crate::list::ValueWait) -> bool {
    let (address, bytes) = wait.place();
    {
        let line = line();
        if line.line.is_empty() && line.in_hand.is_empty() {
            return false;
        }
        let mut unsure = touches(&line.written, address, address + bytes);
        // (With the relay: first the writes of flights being landed.)
        let writes = line.in_hand.iter().map(|(at, what, n)| (at, what, n)).chain(line.line.iter().filter_map(|item| match item {
            Late::Write(at, what, n) => Some((at, what, n)),
            _ => None,
        }));
        for (at, what, n) in writes {
            if *at >= address + bytes || address >= *at + *n {
                continue;
            }
            match what {
                crate::queue::Written::Value(v) if *at == address && *n >= bytes => {
                    if wait.holds_for(*v) {
                        LATE_STATS[13].fetch_add(1, Ordering::Relaxed);
                        return true;
                    }
                }
                _ => unsure = true,
            }
        }
        if !unsure {
            return false;
        }
    }
    settle_now(WHY_VALUE);
    wait.met()
}

/// Settles the flights in the air, if any ([`Host::settle`]), for reason
/// `why` (one of the `WHY_` places). Not from inside a submission.
pub(crate) fn settle_now(why: usize) {
    if !late() {
        return;
    }
    let Some(host) = host() else {
        return;
    };
    let _split = Split::outside();
    let noted = crate::stall::begin("the submission lock, to settle flights for reason", why as u64);
    let mut submitted = host.lock_submission(settle_holder(why));
    drop(noted);
    host.settle(&mut submitted, why);
}

/// [`settle_now`] at a present, and for a fence the title blocks on.
pub(crate) fn settle_for_present() {
    settle_now(WHY_SYNC);
}

/// For the pause's counters (`crate::queue::hold_while_asked`): the
/// submissions sent past the host fence's completed value, and those
/// started and not finished (waited for).
pub(crate) fn outstanding() -> (u64, u64) {
    let unfinished = STARTED.load(Ordering::Relaxed).saturating_sub(FINISHED.load(Ordering::Relaxed));
    let Some(host) = host() else {
        return (0, unfinished);
    };
    // SAFETY: a plain query.
    let completed = unsafe { host.fence.GetCompletedValue() };
    let sent = if completed == u64::MAX { 0 } else { SIGNALLED.load(Ordering::Relaxed).saturating_sub(completed) };
    (sent, unfinished)
}
pub(crate) fn settle_for_fence() {
    settle_now(WHY_FENCE);
}

/// Resets the host lists of settled flights and keeps them for reuse, as
/// a queue does for the lists it ran (`crate::list::recycle`).
fn land() {
    let landed = std::mem::take(&mut line().landed);
    for (lists, order) in landed {
        crate::list::recycle(lists, &order);
    }
}

/// The thread that settles the flights once the card has run them all
/// ([`late`]): without it a bottom-of-pipe write would reach the title only
/// at the next call that settles, and a title thread that polls such a
/// value while the submitting thread waits for that thread would never
/// see it.
fn late_helper() {
    host_thread();
    HELPER.with(|h| h.set(true));
    let Some(host) = host() else {
        return;
    };
    let Ok(event) = new_event() else {
        tracing::warn!("no event for the thread that settles submissions sent ahead");
        return;
    };
    loop {
        ending_guard(victory_loader::ending::Site::Watches);
        let target = {
            let mut line = line();
            loop {
                if line.poke {
                    line.poke = false;
                    break None;
                }
                // (With the relay the flights are another thread's.)
                if !relay() && !line.line.is_empty() && !line.settling {
                    break Some(line.target);
                }
                line = LINE_MOVED.wait(line).unwrap_or_else(|e| e.into_inner());
            }
        };
        let Some(target) = target else {
            land();
            let _noted = crate::stall::begin("what queues hold, run behind landed flights (lock or submission)", 0);
            crate::queue::release_held(false);
            continue;
        };
        // The card first, without the submission lock: the submitting
        // thread prepares and sends meanwhile.
        {
            let _noted = crate::stall::begin("the card to run the last flight (host fence value)", target);
            // SAFETY: our fence and event.
            let _ = unsafe { wait_on(&host.fence, target, event) };
        }
        {
            let noted = crate::stall::begin("the submission lock, to settle flights the card has run", target);
            let mut submitted = host.lock_submission(HOLD_SETTLE_DONE);
            drop(noted);
            // Something newer went up meanwhile: the card is waited for
            // again, the submitting thread is not held up for it.
            if line().target != target {
                continue;
            }
            host.settle(&mut submitted, WHY_CARD_DONE);
        }
        land();
        let _noted = crate::stall::begin("what queues hold, run behind settled flights (lock or submission)", 0);
        crate::queue::release_held(false);
    }
}

/// Starts the threads of [`late`], once: the one that settles flights when
/// the card has run them and looks at what queues hold, and with [`relay`]
/// the one that lands flights.
fn late_threads() {
    static HELPER: std::sync::Once = std::sync::Once::new();
    HELPER.call_once(|| {
        if let Err(e) = std::thread::Builder::new().name("victory-late-wait".into()).spawn(late_helper) {
            tracing::warn!(error = %e, "no thread to settle submissions sent ahead: they are settled by the calls that follow");
        }
        tracing::info!(
            stage = late_stage(),
            most = late_most(),
            writes = late_writes(),
            "submissions are sent to the card without a wait for each (VICTORY_LATE_WAIT=1)"
        );
        if relay() {
            // Without it nothing would ever land.
            if let Err(e) = std::thread::Builder::new().name("victory-relay".into()).spawn(relay_worker) {
                fail(format_args!("no thread to land submissions sent ahead (VICTORY_RELAY=1): {e}"));
            }
            tracing::info!(
                exact = relay_exact(),
                "what shaders wrote is copied back by a thread of its own, beside the submitting thread (VICTORY_RELAY=1)"
            );
        }
    });
}

/// How long a wait lasts before the watchdog names it, in milliseconds
/// (`VICTORY_STALL_SECS`, 10).
fn stall_limit() -> u64 {
    static SECS: OnceLock<u64> = OnceLock::new();
    let secs = SECS.get_or_init(|| {
        std::env::var("VICTORY_STALL_SECS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(10).max(1)
    });
    secs * 1000
}

/// The frame, the host fence and, in diagnostics builds, the first
/// submission of title lists the card has not finished at `completed`
/// with its lists' last launches ([`crate::launches`]): what the lines
/// that say the host device went or stopped add.
fn loss_text(completed: u64) -> String {
    // A removed device may complete every fence (all ones): the value the
    // loss watch saw last stands for it.
    let (completed, how) = if completed == u64::MAX {
        (LOSS_SEEN.load(Ordering::Relaxed), " (all ones now: the loss watch's last look, up to 1 s old)")
    } else {
        (completed, " (read now)")
    };
    let head = format!(
        "frame {}; host fence completed {completed}{how}, last signalled {}; {}",
        crate::frame::current(),
        SIGNALLED.load(Ordering::Relaxed),
        crate::queue::pause_since_text()
    );
    #[cfg(feature = "diagnostics")]
    {
        format!("{head}; {}", crate::launches::unfinished_text(completed))
    }
    #[cfg(not(feature = "diagnostics"))]
    format!("{head}; a diagnostics build names the launches of the unfinished submission")
}

/// How long the host fence stands still, with submissions past it, before
/// the loss watch says so and probes the device ([`loss_watch`]), in
/// milliseconds. The host resets a device whose submission runs for about
/// 2 s; the title's own hang watchdog ends the process about 30 s in.
const LOSS_MS: u64 = 5_000;

/// The host fence's value the loss watch saw last, all ones aside.
static LOSS_SEEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Starts the loss watch ([`loss_watch`]) once, at the first submission,
/// unless `VICTORY_LOSS_WATCH=0`.
fn loss_watch_start() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        if std::env::var("VICTORY_LOSS_WATCH").as_deref() == Ok("0") {
            return;
        }
        match std::thread::Builder::new().name("victory-loss-watch".into()).spawn(loss_watch) {
            Ok(_) => tracing::info!(
                secs = LOSS_MS / 1000,
                "the host device is watched for loss and the host fence for standing still (VICTORY_LOSS_WATCH)"
            ),
            Err(e) => tracing::warn!(error = %e, "no thread to watch the host device: a loss may not be said"),
        }
    });
}

/// The loss watch, once a second: whether the host device was removed,
/// said once in one line (the reason, then [`loss_text`]: the frame, the
/// fence, the unfinished submission's lists and their last launches); and
/// whether the host fence has stood still for [`LOSS_MS`] with
/// submissions past it, said once a stretch, each stretch with a probe
/// ([`loss_probe`], at most [`PROBES`] a process) that lets the runtime see
/// a device the driver lost.
///
/// Why a probe: after the Xid 13 of sx1 (Series X, frame 1219) the fence
/// stopped and nothing ever found the device removed. vkd3d-proton marks it
/// so when a Vulkan call returns `VK_ERROR_DEVICE_LOST`; its fence waits
/// have no timeout, the relay thread waited on the fence, the submitting
/// thread behind it, so no call was made, and about 30 s later the title's
/// own watchdog ended the process. The watch makes none of those waits and
/// takes no lock they hold.
fn loss_watch() {
    let mut said_removed = false;
    let (mut seen, mut since, mut said_stall) = (0u64, now_ms(), false);
    loop {
        std::thread::sleep(std::time::Duration::from_secs(1));
        ending_guard(victory_loader::ending::Site::Watches);
        let Some(host) = host() else { continue };
        // SAFETY: plain queries.
        let (completed, removed) = unsafe { (host.fence.GetCompletedValue(), host.device.GetDeviceRemovedReason()) };
        if let Err(e) = removed {
            if !said_removed {
                said_removed = true;
                tracing::error!("host GPU device lost: {e}; {}", loss_text(completed));
                log_removal_context();
            } else if !victory_loader::ending::ending() {
                // A look later nobody has ended the run (the relay and the
                // submitting thread may wait on fences that never come):
                // the watch ends it, as any finder does.
                fail(format_args!("host GPU device lost (found by the loss watch, nobody else ended the run)"));
            }
            continue;
        }
        LOSS_SEEN.store(completed, Ordering::Relaxed);
        let now = now_ms();
        let signalled = SIGNALLED.load(Ordering::Relaxed);
        if completed != seen || signalled <= completed {
            (seen, since, said_stall) = (completed, now, false);
            continue;
        }
        let stood = now.saturating_sub(since);
        if stood >= LOSS_MS && !said_stall {
            said_stall = true;
            let probed = loss_probe(host);
            tracing::error!(
                "host GPU stopped: the host fence has stood at {completed} for {:.1} s with {} submissions past it, and the \
                 device is not reported removed; {}; {probed}",
                stood as f64 / 1000.0,
                signalled - completed,
                loss_text(completed)
            );
        }
    }
}

/// The device probes a process makes at most ([`loss_probe`]): each
/// leaves a queue, allocator and list behind for good.
const PROBES: u32 = 4;

/// Once a stretch of the host fence standing still, at most [`PROBES`] a
/// process: an empty list sent on a direct queue of its own, so that
/// vkd3d-proton submits to Vulkan and, if the driver lost the device, sees
/// `VK_ERROR_DEVICE_LOST` and marks it removed (the loss watch's next look
/// says so). On a card that is only slow it runs at once and does nothing;
/// a later stretch probes again, so a slow stretch first does not use the
/// probe up. With `VKD3D_CONFIG` breadcrumbs or fault, vkd3d-proton's
/// fences stay blocked after a loss: the line then still says the stretch.
/// What was done, in words.
fn loss_probe(host: &Host) -> &'static str {
    static PROBED: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    if PROBED.fetch_add(1, Ordering::Relaxed) >= PROBES {
        return "the device was not probed: the probes a process makes were made";
    }
    // SAFETY: plain D3D12 object creation with valid descriptions; the
    // list is closed empty and sent once, its objects kept for good.
    let sent = unsafe {
        (|| -> windows::core::Result<()> {
            let queue: ID3D12CommandQueue = host.device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                ..Default::default()
            })?;
            let allocator: ID3D12CommandAllocator = host.device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)?;
            let list: ID3D12GraphicsCommandList =
                host.device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None)?;
            list.Close()?;
            queue.ExecuteCommandLists(&[Some(list.cast()?)]);
            // Kept for good: letting a queue go waits for what it runs,
            // which on a lost device may never end.
            std::mem::forget((queue, allocator, list));
            Ok(())
        })()
    };
    match sent {
        Ok(()) => "an empty list was sent on a queue of its own to probe the device (the next second's look says whether it was lost)",
        Err(e) => {
            tracing::warn!(error = %e, "the device probe could not be made");
            "the device probe could not be made"
        }
    }
}

/// Starts the watchdog of waits that could hang the title
/// ([`crate::stall`], [`stall_watch`]), once, at the first submission: with
/// [`late`], or with `VICTORY_STALL_WATCH=1` (`0` keeps it off).
fn stall_watch_start() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let on = match std::env::var_os("VICTORY_STALL_WATCH") {
            Some(v) => v != "0",
            None => late(),
        };
        if !on {
            return;
        }
        crate::stall::start();
        match std::thread::Builder::new().name("victory-stall-watch".into()).spawn(stall_watch) {
            Ok(_) => tracing::info!(
                secs = stall_limit() / 1000,
                "waits for the card and for the relay are watched (VICTORY_STALL_WATCH)"
            ),
            Err(e) => tracing::warn!(error = %e, "no thread to watch waits for the card: a stall is not reported"),
        }
    });
}

/// The watchdog: once a second, every wait of [`crate::stall`] that has
/// lasted [`stall_limit`] (once more since it was last named) is named with
/// what the host and the line of flights are at; and so is a line whose
/// first flights the card has run but nobody lands (a thread that should
/// land them waits for something else, or the wake-up was lost).
fn stall_watch() {
    let limit = stall_limit();
    let mut progress = crate::stall::Progress::default();
    loop {
        std::thread::sleep(std::time::Duration::from_secs(1));
        let now = now_ms();
        let (due, all) = crate::stall::overdue(now, limit);
        let (ready, line_text) = line_state();
        let stuck = progress.stuck(ready, LANDINGS.load(Ordering::Relaxed), now, limit);
        if due.is_empty() && stuck.is_none() {
            continue;
        }
        let context = stall_context(&line_text);
        let under_way = |all: &[crate::stall::Wait]| -> String {
            if all.is_empty() {
                return "none".into();
            }
            all.iter().map(|w| crate::stall::describe(w, now)).collect::<Vec<_>>().join("; ")
        };
        for wait in &due {
            tracing::warn!(
                "stall: {} has not ended; {context}; every wait under way: {}",
                crate::stall::describe(wait, now),
                under_way(&all)
            );
        }
        if let Some(ms) = stuck {
            let all = if all.is_empty() { crate::stall::under_way() } else { all };
            tracing::warn!(
                "stall: flights the card has run have waited {:.1} s and nobody landed them; {context}; \
                 every wait under way: {}",
                ms as f64 / 1000.0,
                under_way(&all)
            );
        }
    }
}

/// For the watchdog: whether the line's first thing can be landed (the
/// card has run it), and what the line holds, in words. The line's lock is
/// only tried: a watchdog that blocks on what it watches says nothing.
fn line_state() -> (bool, String) {
    let completed = host().map(|h| {
        // SAFETY: a plain query.
        unsafe { h.fence.GetCompletedValue() }
    });
    for _ in 0..100 {
        let line = match LINE.try_lock() {
            Ok(line) => line,
            Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
            Err(std::sync::TryLockError::WouldBlock) => {
                std::thread::sleep(std::time::Duration::from_millis(1));
                continue;
            }
        };
        let fences: Vec<Option<u64>> = line
            .line
            .iter()
            .map(|l| match l {
                Late::Run(flight) => Some(flight.fence),
                _ => None,
            })
            .collect();
        let flights = fences.iter().flatten().count();
        let first = fences.iter().flatten().next().copied();
        let ready = completed.is_some_and(|c| landable(&fences, c) > 0);
        let text = format!(
            "{} things, {flights} flights ({} lists; the first at host fence value {}), being landed or settled {}, \
             {} bottom-of-pipe writes in hand, {} landed lists not given back yet",
            fences.len(),
            line.lists,
            first.map_or_else(|| "-".into(), |f| f.to_string()),
            line.settling,
            line.in_hand.len(),
            line.landed.len()
        );
        return (ready, text);
    }
    (false, "its lock is held (for over 100 ms)".into())
}

/// For the watchdog's line: the host's fence and submissions, and what the
/// thread holding the submission lock does.
fn stall_context(line: &str) -> String {
    let completed = host().map_or_else(
        || "-".into(),
        |h| {
            // SAFETY: a plain query.
            unsafe { h.fence.GetCompletedValue() }.to_string()
        },
    );
    let phase = match SUBMITTING[0].load(Ordering::Relaxed) {
        0 => "is between submissions",
        1 => "is preparing a submission",
        2 => "waits for the card",
        _ => "copies back what a submission wrote",
    };
    format!(
        "host fence completed {completed}, last signalled {}; submissions started {}, finished {}; the thread holding the \
         submission lock {phase} (of {} lists) for {:.1} s; the line of flights: {line}; queues holding work: {}. \
         (A stall that does not end: the title's own hang watchdog ends the process about 30 s into it, with a write to \
         address 0 at game_scarlett_master.exe+0x23cf683.)",
        SIGNALLED.load(Ordering::Relaxed),
        STARTED.load(Ordering::Relaxed),
        FINISHED.load(Ordering::Relaxed),
        SUBMITTING[1].load(Ordering::Relaxed),
        now_us().saturating_sub(SUBMITTING[2].load(Ordering::Relaxed)) as f64 / 1e6,
        crate::queue::holding()
    )
}

/// With [`relay`]: waits until `done` says so of the line, looked at each
/// time flights have landed. Counted as a settle for `why`, and its time
/// as waiting for the card. The caller may hold the submission lock: the
/// thread that lands flights never takes it.
fn relay_wait(why: usize, done: impl Fn(&Line) -> bool) {
    let mut line = line();
    if done(&line) {
        return;
    }
    let _settling = Settling::start();
    LATE_STATS[1].fetch_add(1, Ordering::Relaxed);
    LATE_STATS[why].fetch_add(1, Ordering::Relaxed);
    let was_working = working(false);
    let waiting = std::time::Instant::now();
    let noted = crate::stall::begin(relay_wait_what(why), line.lists as u64);
    while !done(&line) {
        line = LINE_LANDED.wait(line).unwrap_or_else(|e| e.into_inner());
    }
    drop(line);
    drop(noted);
    stood(waiting);
    working(was_working);
    let us = waiting.elapsed().as_micros() as u64;
    LATE_STATS[12].fetch_add(us, Ordering::Relaxed);
    LATE_WAITED[why.min(10)].fetch_add(us, Ordering::Relaxed);
    SUBMISSION_US[1].fetch_add(us, Ordering::Relaxed);
}

/// What a [`relay_wait`] for `why` (a `WHY_` place) waits for, as the
/// watchdog names it (the number with it: host lists in the air then).
fn relay_wait_what(why: usize) -> &'static str {
    match why {
        WHY_SYNC => "the relay thread to land every flight, for a synchronous submission or present; lists in the air",
        WHY_VALUE => "the relay thread to land every flight, for a wait for a memory value; lists in the air",
        WHY_STALE => {
            "the relay thread to land every flight, for title memory changed under shader writes; lists in the air"
        }
        WHY_READ => "the relay thread to land the flights that write title memory a submission reads; lists in the air",
        WHY_RUN => "the relay thread to land every flight, for a step of ours; lists in the air",
        WHY_MOST => "the relay thread to land flights, too many lists in the air",
        WHY_WRITES => "the relay thread to land every flight, for bottom-of-pipe writes; lists in the air",
        WHY_FENCE => "the relay thread to land every flight, for a blocking fence wait; lists in the air",
        _ => "the relay thread to land flights; lists in the air",
    }
}

/// What the thread that lands flights fetches card copies' pieces with
/// ([`relay`]): a list, a fence and an event of its own (the host's are
/// behind the submission lock), and the memory the pieces come down to.
struct RelayFetch {
    list: Prelude,
    fence: ID3D12Fence,
    event: HANDLE,
    /// The last value signalled on `fence`.
    sent: u64,
    /// Buffer, mapping, bytes.
    buffer: Option<(ID3D12Resource, usize, u64)>,
    /// With [`fetch_queue`]: a copy queue and a list of the copy type of
    /// the thread's own, made at its first fetch.
    copy: Option<(ID3D12CommandQueue, Prelude)>,
}

/// Whether the relay's fetches of the pieces shaders wrote in copies in
/// the card's memory go to a copy queue of their own (`VICTORY_QUEUE2=1`;
/// off by default), not to the one direct queue ([`Host::relay_card_back`]).
///
/// On the direct queue a fetch stands behind every flight sent since the
/// ones being landed: the relay waited 46-55 ms a frame for its fetches in
/// the Series S cell (67 ms with VICTORY_UNDER_WRITES_RUNS and
/// VICTORY_FILL_NO_WAIT=2, where the submitting thread then waits for the
/// relay, "256 lists in the air"). On a copy queue it waits (`Wait`) only
/// for the host fence's value behind the last flight it lands, which the
/// card has passed already (the relay lands only flights it has run), and
/// it runs on the copy engine beside the later flights.
///
/// Sends of title bytes: the fetch takes for "the sends ahead of me" those
/// up to the last landed flight's (its sync list ran before its lists);
/// a later send the card ran before the fetch is left out by the merge as
/// one that came after (`Shadow::card_merge_relay`): the title's bytes
/// stand, as they should. Only buffers are read on the copy queue: a
/// buffer may be read on one queue while another queue's work on it is in
/// the air.
///
/// shortcut: the fetch may read a piece while a later flight is writing
/// it, so a byte can come down as a value that flight later overwrites.
/// The later value comes down at that flight's landing if its compare
/// flags the piece; a flight that changes a byte and puts the old value
/// back leaves the passing value in title memory. On the direct queue the
/// fetch saw only later flights' final bytes.
///
/// The idea and the name are neptune-fps's (VICTORY_QUEUE2, its down
/// lane), re-typed; its up lane (bit 2) is not here.
fn fetch_queue() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("VICTORY_QUEUE2").ok().and_then(|v| v.trim().parse::<u32>().ok()).is_some_and(|v| v & 1 != 0);
        if on {
            tracing::info!(
                "the relay fetches what shaders wrote to copies in the card's memory on a copy queue of its own (VICTORY_QUEUE2=1)"
            );
        }
        on
    })
}

/// The thread that lands flights ([`relay`]): as soon as the card has run
/// the first flights of the line it takes them, with what follows them,
/// and does what they left to do ([`Host::relay_land`]); else it waits for
/// the card, or for a flight. It takes neither the submission lock nor
/// anything a caller of [`Host::settle`] may hold: resetting the landed
/// lists and looking at what queues hold are left to [`late_helper`].
fn relay_worker() {
    host_thread();
    let Some(host) = host() else {
        return;
    };
    let Ok(event) = new_event() else {
        fail(format_args!("no event for the thread that lands submissions sent ahead (VICTORY_RELAY=1)"));
    };
    let mut fetch: Option<RelayFetch> = None;
    loop {
        ending_guard(victory_loader::ending::Site::Relay);
        let next = {
            let mut line = line();
            loop {
                if line.line.is_empty() {
                    line = RELAY_MOVED.wait(line).unwrap_or_else(|e| e.into_inner());
                    continue;
                }
                let fences: Vec<Option<u64>> = line
                    .line
                    .iter()
                    .map(|l| match l {
                        Late::Run(flight) => Some(flight.fence),
                        _ => None,
                    })
                    .collect();
                // SAFETY: a plain query.
                let completed = unsafe { host.fence.GetCompletedValue() };
                let n = landable(&fences, completed);
                if n == 0 {
                    // The first thing is a flight the card has not run.
                    break Err(fences[0].unwrap_or(0));
                }
                line.settling = true;
                let items: Vec<Late> = line.line.drain(..n).collect();
                line.in_hand = items
                    .iter()
                    .filter_map(|l| match l {
                        Late::Write(at, what, bytes) => Some((*at, *what, *bytes)),
                        _ => None,
                    })
                    .collect();
                if crate::cross_copy::on() {
                    line.landing = items
                        .iter()
                        .filter_map(|l| match l {
                            Late::Run(flight) => Some(flight.back.iter().map(|(shadow, _)| shadow.clone())),
                            _ => None,
                        })
                        .flatten()
                        .collect();
                }
                break Ok(items);
            }
        };
        match next {
            Ok(items) => {
                let _noted =
                    crate::stall::begin("landing flights (merges, read-backs, writes, signals); things", items.len() as u64);
                host.relay_land(items, &mut fetch);
            }
            Err(target) => {
                let waiting = std::time::Instant::now();
                let _noted = crate::stall::begin("the card to run the line's first flight (host fence value)", target);
                // SAFETY: the host's fence and this thread's event.
                let waited = unsafe { wait_on(&host.fence, target, event) };
                if waited.is_err() {
                    std::thread::sleep(std::time::Duration::from_millis(1));
                }
                RELAY_STATS[2].fetch_add(waiting.elapsed().as_micros() as u64, Ordering::Relaxed);
            }
        }
    }
}

/// [`relay`]: what shaders wrote to the declared ranges `back` of copies
/// in the PC's memory goes into title memory. As [`hand_back`], each byte
/// once, the pieces that differ found on several threads; but the merge is
/// `Shadow::relay_merge`, which does not write the copy, and the ranges
/// are not done with here (each flight's are, afterwards).
fn relay_hand_back(back: &[Declared]) {
    let mut work: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)> = Vec::new();
    for (shadow, declared) in back {
        if shadow.carded() {
            continue;
        }
        let mut spans: Vec<(usize, usize)> = Vec::new();
        join_ranges(&mut spans, declared.iter().copied());
        for &(from, to) in &spans {
            shadow.relay_compared(from, to - from);
        }
        work.extend(spans.into_iter().map(|(from, to)| (shadow.clone(), from, to)));
    }
    if work.is_empty() {
        return;
    }
    #[cfg(feature = "diagnostics")]
    let scanning = std::time::Instant::now();
    // Looked through without a lock: a piece that changes meanwhile (a
    // later flight writing, the title's bytes going in) is found now or by
    // that flight's landing, and the merge looks again under the lock.
    let found = crate::shadow::find_all(&work);
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(crate::copystat::C::BackScanUs, scanning.elapsed().as_micros() as u64);
    let (mut now, mut title) = (Vec::new(), Vec::new());
    for ((shadow, from, to), found) in work.iter().zip(found) {
        let mut written = 0;
        for (at, n) in found {
            written += shadow.relay_merge(at, n, &mut now, &mut title);
        }
        COPY_BACK[1].fetch_add(written as u64, Ordering::Relaxed);
        #[cfg(feature = "diagnostics")]
        crate::copystat::compared(*from, to - from, written);
        let _ = (from, to);
    }
}

/// For the frame-rate line, with [`late`]: what the line of flights did
/// per frame since the last one. The submissions sent ahead per frame.
fn late_line(frames: f64) -> f64 {
    if !late() {
        return 0.0;
    }
    let s: Vec<f64> = LATE_STATS.iter().map(|s| s.swap(0, Ordering::Relaxed) as f64 / frames).collect();
    tracing::info!(
        "submissions sent ahead per frame: {:.1} in {:.1} settles ({:.1} flights each time), {:.1} ms waiting for the card in them; \
         settled for: a synchronous submission or present {:.1}, the card had run them {:.1}, a wait for a memory value {:.1}, \
         title memory changed under shader writes {:.1}, title memory read {:.1} (by a buffer copy {:.1}, a fill of upload memory {:.1}, \
         a texture {:.1}, a refresh of another copy {:.1}, a shader write over another copy's card copy {:.1}), \
         a step of ours {:.1}, {} lists in the air {:.1}, \
         bottom-of-pipe writes (VICTORY_LATE_WAIT_WRITES=0) {:.1}, a blocking fence wait {:.1}; \
         {:.1} waits for memory values met by a flight's bottom-of-pipe write, {:.1} fence signals set behind flights",
        s[0],
        s[1],
        if s[1] > 0.0 { s[11] / s[1] } else { 0.0 },
        s[12] / 1000.0,
        s[WHY_SYNC],
        s[WHY_CARD_DONE],
        s[WHY_VALUE],
        s[WHY_STALE],
        s[WHY_READ],
        s[15],
        s[16],
        s[17],
        s[18],
        s[19],
        s[WHY_RUN],
        late_most(),
        s[WHY_MOST],
        s[WHY_WRITES],
        s[WHY_FENCE],
        s[13],
        s[14],
    );
    {
        let w: Vec<f64> = LATE_WAITED.iter().map(|w| w.swap(0, Ordering::Relaxed) as f64 / 1000.0 / frames).collect();
        tracing::info!(
            "of the waiting for the card in settles, per frame, by what settled: a synchronous submission or present {:.1} ms, \
             the card had run them {:.1}, a wait for a memory value {:.1}, title memory changed under shader writes {:.1}, \
             title memory read {:.1}, a step of ours {:.1}, lists in the air {:.1}, bottom-of-pipe writes {:.1}, a blocking fence wait {:.1}",
            w[WHY_SYNC],
            w[WHY_CARD_DONE],
            w[WHY_VALUE],
            w[WHY_STALE],
            w[WHY_READ],
            w[WHY_RUN],
            w[WHY_MOST],
            w[WHY_WRITES],
            w[WHY_FENCE],
        );
    }
    if relay() {
        let r: Vec<f64> = RELAY_STATS.iter().map(|r| r.swap(0, Ordering::Relaxed) as f64 / frames).collect();
        tracing::info!(
            "the relay per frame (VICTORY_RELAY=1): {:.1} flights landed in {:.1} landings by the thread that copies back, \
             beside the submitting thread; that thread waited {:.1} ms for the card with nothing to land and {:.1} ms for \
             fetches of card copies' pieces, and was {:.1} ms landing in all (the frame line's \"copying back\" is its time; \
             \"settles\" above are waits of other threads for it)",
            r[1],
            r[0],
            r[2] / 1000.0,
            r[3] / 1000.0,
            r[4] / 1000.0,
        );
    }
    if late_exact() && merge_under_writes() {
        let [pages, runs, bytes] = crate::shadow::merged_stats().map(|n| n as f64 / frames);
        tracing::info!(
            "title bytes put in under flights' shader writes per frame (VICTORY_LATE_WAIT=2): {pages:.0} pages looked at, \
             {runs:.0} changed runs, {:.2} MB",
            bytes / (1 << 20) as f64
        );
    }
    #[cfg(feature = "diagnostics")]
    if late_exact() {
        order_line(frames);
    }
    fill_ahead::line(frames);
    let [declared, left_out] = [0, 1].map(|i| DECLARED_ONCE[i].swap(0, Ordering::Relaxed) as f64 / frames);
    if declare_once() {
        tracing::info!(
            "ranges shaders write per frame (VICTORY_DECLARE_ONCE=1): {declared:.0} declared as steps, {left_out:.0} \
             declared again by the same list with no title write between and left out"
        );
    }
    s[0]
}

/// For the frame-rate line (diagnostics): what [`settle_order`] did per
/// frame, and why flights were still settled for title memory changed
/// under shader writes (`crate::shadow::MERGE_SETTLE`; counted with the
/// switch off too).
#[cfg(feature = "diagnostics")]
fn order_line(frames: f64) {
    let f: Vec<f64> = ORDER_FILLS.iter().map(|n| n.swap(0, Ordering::Relaxed) as f64 / frames).collect();
    let m: Vec<f64> = crate::shadow::MERGE_SETTLE.iter().map(|n| n.swap(0, Ordering::Relaxed) as f64 / frames).collect();
    let st: Vec<f64> = crate::shadow::STAGED.iter().map(|n| n.swap(0, Ordering::Relaxed) as f64 / frames).collect();
    let c: Vec<f64> = ORDER_CHECK.iter().map(|n| n.swap(0, Ordering::Relaxed) as f64 / frames).collect();
    let mb = |b: f64| b / (1 << 20) as f64;
    tracing::info!(
        "settle order per frame (VICTORY_SETTLE_ORDER={}): fills on the card {:.1} ({:.2} MB), waited {:.1} (another copy {:.1}, \
         a title copy {:.1}, budget {:.1}, unexplained {:.1}; while preparing {:.1}), not eligible {:.1}/{:.1}/{:.1} \
         (root/table/texture); fills sent {:.0} runs, {:.2} MB compared; stale merged by compare {:.1} spans, {:.0} runs, \
         {:.2} MB compared; still settled: not watched {:.1}, no journal {:.1}, runs cap {:.1}, no snapshot {:.1}, \
         another copy {:.1}, budget {:.1}, unexplained {:.1}; owners drift {:.1}; check: {:.1} fills ({:.1} not checked), \
         bytes as landed {:.0}, as staged only {:.0}, neither {:.0}, unreadable {:.0}",
        settle_order(),
        f[FILLS_CARD],
        mb(f[FILLS_CARD_BYTES]),
        f[FILLS_OTHER_COPY] + f[FILLS_TITLE_COPY] + f[FILLS_BUDGET] + f[FILLS_UNEXPLAINED],
        f[FILLS_OTHER_COPY],
        f[FILLS_TITLE_COPY],
        f[FILLS_BUDGET],
        f[FILLS_UNEXPLAINED],
        f[FILLS_FELL_BACK],
        f[FILLS_PLAIN],
        f[FILLS_PLAIN + 1],
        f[FILLS_PLAIN + 2],
        f[FILLS_RUNS],
        mb(f[FILLS_COMPARED]),
        st[0],
        st[1],
        mb(st[2]),
        m[crate::shadow::SETTLE_NOT_WATCHED],
        m[crate::shadow::SETTLE_NO_JOURNAL],
        m[crate::shadow::SETTLE_RUNS_CAP],
        m[crate::shadow::SETTLE_NO_SNAPSHOT],
        m[crate::shadow::SETTLE_OTHER_COPY],
        m[crate::shadow::SETTLE_BUDGET],
        m[crate::shadow::SETTLE_UNEXPLAINED],
        f[FILLS_DRIFT],
        c[0],
        c[1],
        c[2],
        c[3],
        c[4],
        c[5],
    );
    let k: Vec<f64> = ORDER_COPIES.iter().map(|n| n.swap(0, Ordering::Relaxed) as f64 / frames).collect();
    let w: Vec<f64> = STALE_WAITS.iter().map(|n| n.swap(0, Ordering::Relaxed) as f64 / frames).collect();
    let [caps, had, left, most] = [0, 1, 2, 3].map(|i| crate::shadow::RUNS_CAP[i].swap(0, Ordering::Relaxed));
    let per = |n: u64| if caps > 0 { n as f64 / caps as f64 } else { 0.0 };
    tracing::info!(
        "settle order per frame, more (VICTORY_SETTLE_ORDER={}): title buffer copies put in order with the flights {:.1} \
         ({:.2} MB; {:.1} of them with title memory not readable, nothing sent; {:.1} waited while being prepared); \
         copies that waited: reading what flights may write {:.1}, into it with no copy in the card's memory holding it \
         whole (or the copies bit off) {:.1}, into what another copy's flight declared {:.1}; pieces over the runs cap \
         {:.1}, {:.0} runs each and {:.0} left then on average, {} the most since the last line; stale settles that \
         waited for the span's own flights only {:.1}, that settled everything after all {:.1}",
        settle_order(),
        k[COPIES_ORDERED],
        mb(k[COPIES_ORDERED_BYTES]),
        k[COPIES_UNREADABLE],
        k[COPIES_FELL_BACK],
        k[COPIES_SOURCE],
        k[COPIES_NO_CARD],
        k[COPIES_OTHER_COPY],
        caps as f64 / frames,
        per(had),
        per(left),
        most,
        w[0],
        w[1],
    );
    if order_card_copies() {
        let c: Vec<f64> = ORDER_CARD_COPIES.iter().map(|n| n.swap(0, Ordering::Relaxed) as f64 / frames).collect();
        tracing::info!(
            "settle order per frame, card copies (VICTORY_SETTLE_ORDER={}): title buffer copies done on the card {:.1} \
             ({:.3} MB; behind earlier card copies into the same copy {:.1}); copies reading what flights may write \
             that waited: no source copy {:.1}, another copy's flight {:.1}, destination in the air {:.1} (only card \
             copies' destinations of one copy {:.1}), no destination copy {:.1}, same copy {:.1}, aliased {:.1}, source \
             written by another copy {:.1}, destination touched {:.1} (only by fills of upload memory inside it \
             {:.1}), over budget {:.1}, destination read before it \
             {:.1}, destination not watched {:.1}; landed at their step {:.1}; fell back while being prepared {:.1} (runs \
             cap {:.1}, compare bytes {:.1}, unexplained {:.1}, both source and destination {:.1}, card copy budget \
             {:.1}, flights {:.1}, no card work {:.1}, bounds {:.1}); refreshes that waited for a destination's landing \
             {:.1}; destinations through find {:.1}; waits moved onto a destination in the air: reads {:.1}, stale \
             settles {:.1}",
            settle_order(),
            c[CC_DONE],
            mb(c[CC_BYTES]),
            c[CC_CHAINED],
            c[usize::from(CC_NO_SOURCE)],
            c[usize::from(CC_OTHER_COPY)],
            c[usize::from(CC_DST_IN_AIR)],
            c[CC_DST_IN_AIR_COPIES],
            c[usize::from(CC_NO_DST)],
            c[usize::from(CC_SAME)],
            c[usize::from(CC_ALIAS)],
            c[usize::from(CC_SRC_WRITTEN)],
            c[usize::from(CC_DST_TOUCHED)],
            c[CC_TOUCHED_PLAIN],
            c[usize::from(CC_BUDGET)],
            c[usize::from(CC_DST_READ_BEFORE)],
            c[usize::from(CC_DST_UNWATCHED)],
            c[CC_LANDED],
            c[CC_FELL_BACK],
            c[CC_FB_RUNS],
            c[CC_FB_COMPARE],
            c[CC_FB_UNEXPLAINED],
            c[CC_FB_CHAIN],
            c[CC_FB_COPY_BUDGET],
            c[CC_FB_AIR],
            c[CC_FB_NO_WORK],
            c[CC_FB_BOUNDS],
            c[CC_ALIAS_WAITS],
            c[CC_DST_MADE],
            c[CC_MOVED_READS],
            c[CC_MOVED_STALE],
        );
        if order_aliased() {
            tracing::info!(
                "settle order per frame, aliased destinations (VICTORY_SETTLE_ORDER={}): card copies taken with \
                 other host copies of the destination {:.1} (done on the card {:.1}; other copies {:.1}, windows \
                 {:.1}, in the card's memory {:.1}); refused: another copy refreshed by the submission {:.1}, another \
                 copy in place {:.1}; refreshes of another copy that waited for a destination's landing {:.1} ({:.3} \
                 MB refreshed, {:.3} MB of it under destinations of other copies); with holders (VICTORY_SETTLE_ORDER \
                 holders, {}): other host copies written by the card copies {:.1} ({:.3} MB), refreshes over a \
                 destination in the air that waited for nothing {:.1}, shader writes that waited for another copy's \
                 destination {:.1}",
                settle_order(),
                c[CC_ALIAS_TAKEN],
                c[CC_ALIAS_DONE],
                c[CC_ALIAS_OTHERS],
                c[CC_ALIAS_WINDOWS],
                c[CC_ALIAS_CARDED],
                c[usize::from(CC_ALIAS)],
                c[usize::from(CC_ALIAS_IN_PLACE)],
                c[CC_ALIAS_WAITS],
                mb(c[CC_ALIAS_WAIT_BYTES]),
                mb(c[CC_ALIAS_WAIT_OVER]),
                if order_holders() { "on" } else { "off" },
                c[CC_HOLDER_WRITES],
                mb(c[CC_HOLDER_BYTES]),
                c[CC_HOLDERS_FREE],
                c[CC_HOLDERS_WRITE_WAITS],
            );
        }
        if order_copy_fills() {
            let f: Vec<f64> = ORDER_COPY_FILLS.iter().map(|n| n.swap(0, Ordering::Relaxed) as f64 / frames).collect();
            let noted = COPY_FILL_DSTS.read().unwrap_or_else(|e| e.into_inner()).len();
            tracing::info!(
                "settle order per frame, fills of card copy destinations (VICTORY_SETTLE_ORDER={}): recorded for the \
                 card {:.1} (views reading an earlier one's memory {:.1}); copied on the card from a card copy's \
                 source {:.1} ({:.3} MB), from a destination's copy in the air {:.1} ({:.3} MB); on the CPU {:.1}, \
                 after waiting for flights {:.1}; destinations noted {} ({:.1} not held before)",
                settle_order(),
                f[CF_RECORDED],
                f[CF_SHARED],
                f[CF_FROM_SOURCE],
                mb(f[CF_FROM_SOURCE_BYTES]),
                f[CF_FROM_COPIED],
                mb(f[CF_FROM_COPIED_BYTES]),
                f[CF_PLAIN],
                f[CF_WAITED],
                noted,
                f[CF_NOTED_ANEW],
            );
        }
    }
}

#[cfg(test)]
mod meter_tests {
    use super::{
        GATHER_FULL, GATHER_NONE, GATHER_OLD, SPLIT_OUTSIDE, SPLIT_US, Split, causes_of, flagged_in, frame_stats_text,
        gather_miss, pieces_within,
    };
    use std::sync::atomic::Ordering;

    /// A read waits on the declared ranges it touches, each once; a read
    /// whose memory no declared range in the line holds (its flights are
    /// being landed) is put on the joined range, marked; a read outside
    /// the joined ranges waits on nothing.
    #[test]
    fn settles_are_put_on_the_declared_ranges_they_wait_on() {
        let declared = [(100, 200), (150, 300), (1000, 1100)];
        let joined = [(100, 300), (1000, 1100), (5000, 6000)];
        assert_eq!(causes_of(&declared, &joined, &[(160, 170)], 16), [((100, 200), false), ((150, 300), false)]);
        // Each range once, whatever reads met it.
        assert_eq!(causes_of(&declared, &joined, &[(1000, 1001), (1050, 1060)], 16), [((1000, 1100), false)]);
        // A read that only touches a range's end does not wait on it.
        assert!(causes_of(&declared, &joined, &[(300, 400)], 16).is_empty());
        assert_eq!(causes_of(&declared, &joined, &[(5500, 5600)], 16), [((5000, 6000), true)]);
        assert!(causes_of(&declared, &joined, &[(7000, 8000)], 16).is_empty());
        assert_eq!(causes_of(&declared, &joined, &[(160, 170)], 1), [((100, 200), false)]);
    }

    /// The scripts' line: a name and a number each, `-` for what is not known.
    #[test]
    fn the_frame_stats_line_is_names_and_numbers() {
        let text = frame_stats_text(&[("frame", Some(1300.0)), ("frame ms", Some(172.34)), ("running cpu ms", None)]);
        assert_eq!(text, "frame stats: frame 1300.0, frame ms 172.3, running cpu ms -");
    }

    /// A flagged piece fetched counts by why: no gather buffer first, then
    /// a plan too old, else no slot left.
    #[test]
    fn gather_misses_have_one_reason() {
        assert_eq!(gather_miss(false, true), GATHER_NONE);
        assert_eq!(gather_miss(false, false), GATHER_NONE);
        assert_eq!(gather_miss(true, false), GATHER_OLD);
        assert_eq!(gather_miss(true, true), GATHER_FULL);
    }

    /// A declared range's pieces within its joined span are cut to the
    /// span, and only its own results are counted.
    #[test]
    fn a_declared_range_counts_its_own_pieces() {
        assert_eq!(pieces_within(10, 2, 3), (2, 3));
        assert_eq!(pieces_within(10, 8, 5), (8, 2));
        assert_eq!(pieces_within(10, 12, 5), (10, 0));
        let differs = [0, 1, 1, 0, 1, 0];
        assert_eq!(flagged_in(&differs, 0, 6), 3);
        assert_eq!(flagged_in(&differs, 1, 2), 2);
        assert_eq!(flagged_in(&differs, 3, 1), 0);
        // Past the results: not flagged.
        assert_eq!(flagged_in(&differs, 4, 10), 1);
    }

    /// A settle outside calls that submit counts apart, and not at all
    /// inside one (it is the call's then).
    #[test]
    fn settles_outside_submissions_count_apart() {
        std::thread::spawn(|| {
            let calls = || SPLIT_US[SPLIT_OUTSIDE + 5].load(Ordering::Relaxed);
            let before = calls();
            {
                let _call = Split::start();
                let _inside = Split::outside();
            }
            assert_eq!(calls(), before);
            drop(Split::outside());
            assert_eq!(calls(), before + 1);
        })
        .join()
        .unwrap();
    }
}

#[cfg(test)]
mod late_tests {
    use super::{continues, join_ranges, touches};

    /// Copies join only when both ends continue and the whole does not
    /// overlap itself.
    #[test]
    fn copies_join_only_end_to_end_and_apart() {
        // (destination, source, bytes)
        assert!(continues((1000, 5000, 16), (1016, 5016, 32)));
        assert!(continues((5000, 1000, 16), (5016, 1016, 32)));
        // A gap, or only one side continues.
        assert!(!continues((1000, 5000, 16), (1020, 5016, 32)));
        assert!(!continues((1000, 5000, 16), (1016, 5020, 32)));
        assert!(!continues((1000, 5000, 16), (1000, 5000, 16)));
        // Together they would overlap: the second reads what the first wrote.
        assert!(!continues((1000, 1016, 16), (1016, 1032, 16)));
        assert!(!continues((1016, 1000, 16), (1032, 1016, 16)));
        // They touch without overlapping.
        assert!(continues((1000, 1032, 16), (1016, 1048, 16)));
        assert!(!continues((usize::MAX - 8, 0, 8), (0, 8, 8)));
    }

    /// Ranges are found by what they hold, not by where they start, and a
    /// range that only touches another's end does not touch it.
    #[test]
    fn ranges_touch_where_they_overlap() {
        let mut ranges = Vec::new();
        join_ranges(&mut ranges, [(40, 50), (10, 20), (20, 25), (45, 60), (7, 7)]);
        assert_eq!(ranges, [(10, 25), (40, 60)]);
        join_ranges(&mut ranges, [(25, 40)]);
        assert_eq!(ranges, [(10, 60)]);
        let ranges = [(10usize, 25usize), (40, 60), (100, 101)];
        for (from, to, hit) in [
            (0, 10, false),
            (0, 11, true),
            (24, 25, true),
            (25, 40, false),
            (25, 41, true),
            (59, 200, true),
            (60, 100, false),
            (100, 101, true),
            (101, 500, false),
            (30, 30, false),
            (50, 50, false),
        ] {
            assert_eq!(touches(&ranges, from, to), hit, "{from}..{to}");
        }
        assert!(!touches(&[], 0, usize::MAX));
    }
}

/// Whether a title buffer copy that continues the one recorded before it
/// in its list becomes one step with it (`VICTORY_JOIN_COPIES=1`; off by
/// default).
///
/// Each copy is done at submission through the kernel, which reports a
/// page that is not there instead of faulting (`copy_mapped`), tells the
/// write watch and the guards, and ends the refreshes gathered so far: a
/// call into the kernel for some 480 bytes, 14,042 times a frame in run 86
/// (6.8 MB; "moves 19 ms" with the refreshes' own reads). How many of them
/// continue the one before is counted either way and said on its own line
/// with the frame rate; the switch is worth that many kernel calls.
///
/// Joined, the same bytes move: [`continues`] joins only copies whose
/// ranges, taken together, do not overlap, and nothing is recorded between
/// two steps that follow each other. What differs: a page that is not
/// mapped now fails the joined copy as a whole (it then goes page by page,
/// zeros for what cannot be read, as a single copy does), where before
/// only the copy that held it did.
fn join_copies() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_JOIN_COPIES").is_some_and(|v| v == "1"))
}

/// Since the last frame-rate line: title buffer copies recorded, and those
/// that continue the one before ([`join_copies`]).
static COPIES_JOINED: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Whether the copy `next` (destination, source, bytes) goes on exactly
/// where `last` ended, source and destination both, and the two as one do
/// not overlap (source over destination): then one copy of both moves the
/// bytes the two would move in turn.
fn continues(last: (usize, usize, usize), next: (usize, usize, usize)) -> bool {
    let ((d, s, n), (dst, src, len)) = (last, next);
    let Some(all) = n.checked_add(len) else {
        return false;
    };
    d.checked_add(n) == Some(dst)
        && s.checked_add(n) == Some(src)
        && (d.checked_add(all).is_some_and(|end| end <= s) || s.checked_add(all).is_some_and(|end| end <= d))
}

/// `back` with `extra` (more ranges written by the submission, per host
/// copy: its title buffer copies done on the card), each range once.
fn with_extra(mut back: Vec<Declared>, extra: Vec<Declared>) -> Vec<Declared> {
    for (shadow, ranges) in extra {
        match back.iter_mut().find(|(s, _)| std::sync::Arc::ptr_eq(s, &shadow)) {
            Some((_, all)) => {
                for range in ranges {
                    if !all.contains(&range) {
                        all.push(range);
                    }
                }
            }
            None => back.push((shadow, ranges)),
        }
    }
    back
}

/// The ranges the shaders of `runs` may write, per host copy, as declared.
/// One list's lock at a time: a submission may name a list twice.
fn declared_writes(runs: &[&HostList]) -> Vec<Declared> {
    let mut back: Vec<Declared> = Vec::new();
    for list in runs {
        for step in &list.deferred().copies {
            if let Step::GpuWrite(shadow, address, len) = step {
                let range = (*address, *address + *len);
                match back.iter_mut().find(|(s, _)| std::sync::Arc::ptr_eq(s, shadow)) {
                    Some((_, ranges)) => {
                        if !ranges.contains(&range) {
                            ranges.push(range);
                        }
                    }
                    None => back.push((shadow.clone(), vec![range])),
                }
            }
        }
    }
    back
}

/// The walls trace (`VICTORY_WALLS_TRACE=1` or `2`; off by default): log
/// lines that say what the title's CPU was given while it decided whether
/// the camera is in a room. The values of the small read-backs
/// ([`read_backs`]), the frame's main pass by scissor rectangle with its
/// culling dispatches (`draw.rs`, `walls_census`), the shader-written
/// buffers merged into title memory (`shadow.rs`, `walls_merged`), host
/// copies found stale after their refresh (`shadow.rs`), and, in the
/// runtime, the read requests that fail (with 2: every request).
pub(crate) fn walls_trace() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WALLS_TRACE").is_some_and(|v| v == "1" || v == "2"))
}

/// After `list` has run: the texels its read-backs copied into host
/// buffers of ours go to the title's memory (`HostList::defer_read_back`).
///
/// A submission that is waited for did this itself. One sent ahead
/// ([`late`]) did not, at any stage: the flights' lists were settled
/// without it, so the title read a buffer nobody wrote, as before read-backs
/// were made (the exposure metering's two small float targets, every frame).
fn read_backs(list: &HostList) {
    for (buffer, at, [row, rows, pitch]) in &list.deferred().backs {
        let mut data = std::ptr::null_mut();
        // SAFETY: a read-back buffer of ours, written by the list that has
        // run; the title's destination holds every row (checked when the
        // copy was recorded).
        unsafe {
            if buffer.Map(0, None, Some(&mut data)).is_ok() && !data.is_null() {
                let from = data.cast::<u8>().cast_const();
                for line in 0..*rows {
                    std::ptr::copy_nonoverlapping(from.add(line * row.next_multiple_of(256)), (*at as *mut u8).add(line * pitch), *row);
                }
                // The walls trace: what the title is handed (one row of at
                // most 24 values: its 5x1 and 1x1 float targets).
                if walls_trace() && *rows == 1 && *row <= 96 {
                    let mut values = [0f32; 24];
                    std::ptr::copy_nonoverlapping(from, values.as_mut_ptr().cast::<u8>(), *row & !3);
                    tracing::info!(
                        frame = crate::frame::current(),
                        to = format_args!("{:#x}", *at),
                        bytes = *row,
                        values = ?&values[..*row / 4],
                        "walls trace: a read-back lands in title memory"
                    );
                }
                buffer.Unmap(0, None);
                // The replay reads the texels back itself (`crate::replay`).
                #[cfg(feature = "diagnostics")]
                if *rows > 0 {
                    crate::replay::wrote(*at as u64, (*rows - 1) * pitch + *row);
                }
            }
        }
    }
}

/// After the card ran what declared `back`: what shaders wrote there goes
/// into title memory, and the ranges are done with.
fn hand_back(back: &[Declared]) {
    if crate::shadow::wide_back() {
        // Every range first (the pieces that differ, found on several
        // threads), then the merges, in order, as below.
        let mut work: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)> = Vec::new();
        for (shadow, declared) in back {
            if shadow.carded() {
                continue;
            }
            let mut sorted = declared.clone();
            sorted.sort_unstable();
            let mut spans: Vec<(usize, usize)> = Vec::new();
            for (from, to) in sorted {
                match spans.last_mut() {
                    Some(last) if from <= last.1 => last.1 = last.1.max(to),
                    _ => spans.push((from, to)),
                }
            }
            work.extend(spans.into_iter().map(|(from, to)| (shadow.clone(), from, to)));
        }
        #[cfg(feature = "diagnostics")]
        let scanning = std::time::Instant::now();
        let found = crate::shadow::find_all(&work);
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::BackScanUs, scanning.elapsed().as_micros() as u64);
        for ((shadow, from, to), found) in work.iter().zip(found) {
            let written = shadow.copy_back_with(*from, to - from, Some(found));
            COPY_BACK[1].fetch_add(written as u64, Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            crate::copystat::compared(*from, to - from, written);
        }
        for (shadow, declared) in back {
            shadow.copy_back_done(declared);
        }
        return;
    }
    for (shadow, declared) in back {
        if shadow.carded() {
            // Done before (`Host::card_back`).
            shadow.copy_back_done(declared);
            continue;
        }
        // Each byte compared once: the world declares dozens of views
        // of its 174 MB heap that overlap almost entirely, and comparing
        // every one whole was gigabytes a frame (0.3-0.5 s) for the few
        // MB shaders wrote. Only ranges that overlap or touch are
        // joined: what lies between two was not given to shaders (the
        // snapshot does not hold it).
        let mut sorted = declared.clone();
        sorted.sort_unstable();
        let mut spans: Vec<(usize, usize)> = Vec::new();
        for (from, to) in sorted {
            match spans.last_mut() {
                Some(last) if from <= last.1 => last.1 = last.1.max(to),
                _ => spans.push((from, to)),
            }
        }
        for (from, to) in spans {
            let written = shadow.copy_back(from, to - from);
            COPY_BACK[1].fetch_add(written as u64, Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            crate::copystat::compared(from, to - from, written);
        }
        shadow.copy_back_done(declared);
    }
}

impl Host {
    /// Whether the host runs mesh shaders at shader model 6.6 (translated
    /// mesh shaders need both); logged once.
    pub(crate) fn mesh_shaders(&self) -> bool {
        static MESH: OnceLock<bool> = OnceLock::new();
        *MESH.get_or_init(|| {
            let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS7::default();
            let mut model = D3D12_FEATURE_DATA_SHADER_MODEL {
                HighestShaderModel: D3D_SHADER_MODEL_6_6,
            };
            // SAFETY: each query writes its own structure of the given size.
            let ok = unsafe {
                self.device
                    .CheckFeatureSupport(
                        D3D12_FEATURE_D3D12_OPTIONS7,
                        (&raw mut options).cast(),
                        size_of_val(&options) as u32,
                    )
                    .is_ok()
                    && self
                        .device
                        .CheckFeatureSupport(
                            D3D12_FEATURE_SHADER_MODEL,
                            (&raw mut model).cast(),
                            size_of_val(&model) as u32,
                        )
                        .is_ok()
            };
            let mesh = ok
                && options.MeshShaderTier != D3D12_MESH_SHADER_TIER_NOT_SUPPORTED
                && model.HighestShaderModel.0 >= D3D_SHADER_MODEL_6_6.0;
            tracing::info!(mesh, "host mesh shader support");
            mesh
        })
    }

    /// Whether the host GPU supports the depth bounds test; logged once.
    /// `VICTORY_DEPTH_BOUNDS=0` answers no, so pipelines and lists are
    /// made as before the test was given to the host (draws pass at every
    /// depth): an A/B of the lit rooms against the earlier pictures.
    pub(crate) fn depth_bounds(&self) -> bool {
        static BOUNDS: OnceLock<bool> = OnceLock::new();
        *BOUNDS.get_or_init(|| {
            if std::env::var_os("VICTORY_DEPTH_BOUNDS").is_some_and(|v| v == "0") {
                tracing::info!("VICTORY_DEPTH_BOUNDS=0: the depth bounds test is not given to the host");
                return false;
            }
            let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS2::default();
            // SAFETY: writes `options` of the given size.
            let ok = unsafe {
                self.device
                    .CheckFeatureSupport(
                        D3D12_FEATURE_D3D12_OPTIONS2,
                        (&raw mut options).cast(),
                        size_of_val(&options) as u32,
                    )
                    .is_ok()
            };
            let supported = ok && options.DepthBoundsTestSupported.as_bool();
            tracing::info!(supported, "host depth bounds support");
            supported
        })
    }

    /// A new list, open for recording.
    pub(crate) fn new_list(&self) -> windows::core::Result<HostList> {
        #[cfg(feature = "diagnostics")]
        let started = std::time::Instant::now();
        #[cfg(feature = "diagnostics")]
        let before = private_bytes();
        let list = self.make_list();
        LISTS[0].fetch_add(1, Ordering::Relaxed);
        // (May shrink while a list is made, on another thread's account:
        // added as it is, the sum is what counts.)
        #[cfg(feature = "diagnostics")]
        LISTS[2].fetch_add(private_bytes().wrapping_sub(before), Ordering::Relaxed);
        #[cfg(feature = "diagnostics")]
        {
            use crate::copystat::{C, add};
            add(C::HostLists, 1);
            add(C::HostListNs, started.elapsed().as_nanos() as u64);
        }
        list
    }

    /// `VICTORY_UPLOADS_AHEAD` (`crate::texture::uploads_ahead`): a list
    /// with the prelude uploads of every list of submission `runs`, to run
    /// ahead of its first list; their lists' own preludes leave them out.
    /// Each texture goes to the copy destination state and back to its real
    /// state, which the lists' preludes then move on from. The list and its
    /// allocator belong to the first list and are used again whenever it is
    /// first in a submission with uploads.
    ///
    /// shortcut: this is one host submission. A title submission split at
    /// its waits runs part by part (gf5 494 op 2129: 1 list, then 8), each
    /// part with its own uploads ahead: a list of an earlier part still runs
    /// before the uploads of a later one (`not_filled_no_upload_run` with
    /// `VICTORY_PED_WATCH`).
    fn uploads_ahead(&self, runs: &[&HostList]) -> Option<ID3D12CommandList> {
        const COPY_DEST: u32 = 0x400;
        let mut uploads = Vec::new();
        for (place, list) in runs.iter().enumerate() {
            // A list named twice: its uploads once, at its first place.
            if runs[..place].iter().any(|l| std::ptr::eq(*l, *list)) {
                continue;
            }
            let mut deferred = list.deferred();
            if deferred.prelude_uploads.is_empty() {
                continue;
            }
            deferred.uploads_ahead = true;
            uploads.extend(deferred.prelude_uploads.iter().cloned().map(|u| (place, u)));
        }
        if uploads.is_empty() {
            return None;
        }
        let places: Vec<usize> = runs.iter().map(|l| std::ptr::from_ref(*l) as usize).collect();
        let planned = crate::texture::plan_ahead(&uploads, &places);
        if planned.is_empty() {
            return None;
        }
        let host_state = |state: u32| D3D12_RESOURCE_STATES(state as i32);
        let (mut to_copy, mut back) = (Vec::new(), Vec::new());
        for (upload, _) in &planned {
            #[cfg(feature = "diagnostics")]
            if crate::ped_watch::on() {
                upload.copy.uploaded.store(true, Ordering::Relaxed);
            }
            let real = upload.copy.state.load(Ordering::Relaxed);
            if real != COPY_DEST {
                to_copy.push(transition(&upload.copy.texture, host_state(real), host_state(COPY_DEST)));
                back.push(transition(&upload.copy.texture, host_state(COPY_DEST), host_state(real)));
            }
        }
        let Some((allocator, list)) = runs[0].uploads_ahead.get_or_init(|| self.make_prelude()) else {
            fail(format_args!("no host list for the uploads ahead of a submission"));
        };
        let list = list.clone();
        // SAFETY: the list is not executing (every submission is waited
        // for, as for the prelude); the textures are live (their lists hold
        // the copies).
        let recorded = unsafe {
            allocator.Reset().and_then(|()| {
                list.Reset(allocator, None)?;
                if !to_copy.is_empty() {
                    list.ResourceBarrier(&to_copy);
                }
                for (upload, subs) in &planned {
                    crate::texture::record_upload(&list, upload, subs);
                }
                if !back.is_empty() {
                    list.ResourceBarrier(&back);
                }
                list.Close()
            })
        };
        if let Err(e) = recorded {
            fail(format_args!("the uploads ahead of a submission did not record ({e})"));
        }
        list.cast().ok()
    }

    /// The host fence's completed value; a removed device's all ones is
    /// the loss watch's last look instead ([`LOSS_SEEN`]), never more than
    /// what completed (diagnostics: what the kept submissions may let go,
    /// `crate::launches::Sends::push`).
    #[cfg(feature = "diagnostics")]
    fn completed_or_seen(&self) -> u64 {
        // SAFETY: a plain query.
        match unsafe { self.fence.GetCompletedValue() } {
            u64::MAX => LOSS_SEEN.load(Ordering::Relaxed),
            completed => completed,
        }
    }

    /// An allocator and a closed list for a prelude.
    fn make_prelude(&self) -> Option<Prelude> {
        ending_guard(victory_loader::ending::Site::Lists);
        // SAFETY: plain object creation.
        let made: windows::core::Result<Prelude> = unsafe {
            (|| {
                let allocator: ID3D12CommandAllocator =
                    self.device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)?;
                let list: ID3D12GraphicsCommandList =
                    self.device
                        .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None)?;
                list.Close()?;
                Ok((allocator, list))
            })()
        };
        LISTS[1].fetch_add(1, Ordering::Relaxed);
        match made {
            Ok(prelude) => Some(prelude),
            Err(e) => {
                tracing::warn!(error = %e, "no host list for a prelude");
                None
            }
        }
    }

    fn make_list(&self) -> windows::core::Result<HostList> {
        ending_guard(victory_loader::ending::Site::Lists);
        // SAFETY: plain object creation.
        unsafe {
            let allocator: ID3D12CommandAllocator = self
                .device
                .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)?;
            let list: ID3D12GraphicsCommandList = self.device.CreateCommandList(
                0,
                D3D12_COMMAND_LIST_TYPE_DIRECT,
                &allocator,
                None,
            )?;
            let prelude = OnceLock::new();
            if !lazy_prelude() {
                let _ = prelude.set(self.make_prelude());
            }
            Ok(HostList {
                allocator,
                list,
                deferred: Mutex::default(),
                scratch: Mutex::default(),
                ordered: Mutex::default(),
                states: Mutex::default(),
                #[cfg(feature = "diagnostics")]
                draw_probe: Mutex::default(),
                twins: Mutex::default(),
                plane_late: Mutex::default(),
                prelude,
                uploads_ahead: OnceLock::new(),
                pipelines: Mutex::default(),
                #[cfg(feature = "diagnostics")]
                first_pipeline: Mutex::default(),
                budget: OnceLock::new(),
                card_budget: OnceLock::new(),
                indirect_args: Mutex::default(),
                ahead_slots: Mutex::default(),
                ahead_table: Mutex::default(),
                _alive: Counted::new(),
                #[cfg(feature = "diagnostics")]
                notes: Mutex::default(),
                #[cfg(feature = "diagnostics")]
                launches: std::sync::Arc::default(),
                #[cfg(feature = "diagnostics")]
                stamps: OnceLock::new(),
            })
        }
    }

    /// The card's clock ([`CARD_CLOCK_US`]), made at the first send.
    fn card_clock(&self) -> Option<&'static CardClock> {
        static CLOCK: OnceLock<Option<CardClock>> = OnceLock::new();
        static WATCH: std::sync::Once = std::sync::Once::new();
        let clock = CLOCK
            .get_or_init(|| {
                // SAFETY: a plain fence on our device.
                let fence = unsafe { self.device.CreateFence::<ID3D12Fence>(0, D3D12_FENCE_FLAG_NONE) }.ok()?;
                Some(CardClock {
                    fence,
                    state: Mutex::new((0, None)),
                    sent: std::sync::Condvar::new(),
                })
            })
            .as_ref()?;
        WATCH.call_once(|| {
            if let Err(e) = std::thread::Builder::new().name("victory-card-clock".into()).spawn(move || card_clock_watch(clock)) {
                tracing::warn!(error = %e, "no thread for the card's clock: the frame line's idle times stay 0");
            }
        });
        Some(clock)
    }

    /// `ExecuteCommandLists(lists)` on the host queue, for every send of
    /// ours there: with card stamps on (`crate::card_stamp`, diagnostics,
    /// `VICTORY_CARD_STAMPS=1`) a time stamp goes first and last in the
    /// same call, and with `=parts` after every list too, `labels` saying
    /// what each list is (none: by the send's kind); off, just the call.
    ///
    /// # Safety
    /// As `ExecuteCommandLists`.
    unsafe fn send(
        &self,
        lists: &[Option<ID3D12CommandList>],
        what: crate::card_stamp::What,
        labels: &[crate::card_stamp::Label],
    ) {
        if crate::card_stamp::on()
            && let Some(clock) = self.card_clock()
        {
            // The next signal of the card's clock follows this send in the
            // queue (every send is followed by one, `card_sent`).
            let next = || clock.state.lock().unwrap_or_else(|e| e.into_inner()).0 + 1;
            // SAFETY: the caller's.
            unsafe { crate::card_stamp::send(&self.device, &self.queue, lists, what, labels, next) };
            return;
        }
        // SAFETY: the caller's.
        unsafe { self.queue.ExecuteCommandLists(lists) };
    }

    /// Lists of ours just went to the queue: the clock's signal goes
    /// behind them, and an idle stretch of the card, if one was under way,
    /// ends here ([`CARD_CLOCK_US`]).
    fn card_sent(&self) {
        let Some(clock) = self.card_clock() else {
            return;
        };
        let mut state = clock.state.lock().unwrap_or_else(|e| e.into_inner());
        state.0 += 1;
        // SAFETY: our queue and the clock's fence.
        let _ = unsafe { self.queue.Signal(&clock.fence, state.0) };
        if let Some((since, worked_then)) = state.1.take() {
            CARD_CLOCK_US[0].fetch_add(since.elapsed().as_micros() as u64, Ordering::Relaxed);
            CARD_CLOCK_US[1].fetch_add(worked().saturating_sub(worked_then), Ordering::Relaxed);
        }
        drop(state);
        clock.sent.notify_one();
    }

    /// Whether the host has what copies in the card's memory need (three
    /// lists and the compare); made at the first ask. A copy goes to the
    /// card's memory only if it has.
    pub(crate) fn card_ready(&self) -> bool {
        static READY: OnceLock<bool> = OnceLock::new();
        *READY.get_or_init(|| match self.make_card_work() {
            Ok(work) => {
                *CARD_WORK.lock().unwrap_or_else(|e| e.into_inner()) = Some(work);
                true
            }
            Err(e) => {
                tracing::warn!(error = %e, "no host copies in the card's memory: the compare could not be made");
                false
            }
        })
    }

    fn make_card_work(&self) -> windows::core::Result<CardWork> {
        #[cfg(windows)]
        let code = compile(CARD_COMPARE, windows::core::s!("main"), windows::core::s!("cs_5_1"))?;
        #[cfg(not(windows))]
        let code = if card_hash64() {
            victory_shader::emit::ours::card_compare_wide_cs()
        } else {
            victory_shader::emit::ours::card_compare_cs()
        };
        let list = || self.make_prelude().ok_or_else(windows::core::Error::empty);
        // A megabyte of results: 262,144 pieces, 16 GB of declared ranges
        // in one submission.
        const RESULTS: u64 = 1 << 20;
        let (differs, data) = self.shared_buffer(RESULTS).ok_or_else(windows::core::Error::empty)?;
        name(&differs, || "card compare results".into());
        // SAFETY: the blob's own bytes (on Windows the root signature is
        // inside the shader).
        unsafe {
            let bytes = &code[..];
            #[cfg(windows)]
            let root: ID3D12RootSignature = self.device.CreateRootSignature(0, bytes)?;
            #[cfg(not(windows))]
            let root = card_root(&self.device)?;
            let pso: ID3D12PipelineState = self.device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE {
                    pShaderBytecode: bytes.as_ptr().cast(),
                    BytecodeLength: bytes.len(),
                },
                ..Default::default()
            })?;
            // The gather (Linux): left out, with the fetch as before, if it
            // cannot be made.
            #[cfg(not(windows))]
            let gather = match self.make_gather() {
                Ok(g) => card_gather().then_some(g),
                Err(e) => {
                    tracing::warn!(error = %e, "no gather of card pieces: they are fetched");
                    None
                }
            };
            #[cfg(windows)]
            let gather = None;
            // Without it, the gather writes PC memory as before.
            let gather_local = if gather.is_some() && card_gather_local() != GatherLocal::Off {
                let size = gather_copy_bytes(GATHER_SLOTS);
                let local = self.uav_buffer(size);
                match &local {
                    Some(buffer) => {
                        name(buffer, || "card pieces gathered, on the card".into());
                        tracing::info!(mb = size >> 20, "gather slots in the card's memory (VICTORY_CARD_GATHER_LOCAL)");
                    }
                    None => tracing::warn!(
                        mb = size >> 20,
                        "no buffer in the card's memory for the gather: it writes PC memory (VICTORY_CARD_GATHER_LOCAL)"
                    ),
                }
                local
            } else {
                None
            };
            let local_differs = if gather.is_some() && std::env::var_os("VICTORY_CARD_LOCAL_RESULTS").is_some_and(|v| v == "1") {
                let local = self.uav_buffer(RESULTS);
                if let Some(buffer) = &local {
                    name(buffer, || "card compare flags on the card".into());
                }
                tracing::info!(active = local.is_some(), "device-local card compare flags (VICTORY_CARD_LOCAL_RESULTS=1)");
                local
            } else {
                None
            };
            // Both compares (`card_hash_check`), the wide one beside the
            // one-thread one, on the same root signature.
            #[cfg(not(windows))]
            let wide = if card_hash_check() {
                let code = victory_shader::emit::ours::card_compare_wide_cs();
                let pso: ID3D12PipelineState = self.device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root),
                    CS: D3D12_SHADER_BYTECODE {
                        pShaderBytecode: code.as_ptr().cast(),
                        BytecodeLength: code.len(),
                    },
                    ..Default::default()
                })?;
                let (flags, data) = self.shared_buffer(RESULTS).ok_or_else(windows::core::Error::empty)?;
                name(&flags, || "card compare results, the wide form (VICTORY_CARD_HASH64=check)".into());
                tracing::info!(
                    "card compare check (VICTORY_CARD_HASH64=check): both compares run, the one-thread one deciding what is \
                     fetched; the 5 s line counts the pieces where the wide one disagrees"
                );
                Some((pso, flags, data as usize))
            } else {
                None
            };
            #[cfg(windows)]
            let wide = None;
            Ok(CardWork {
                sync: vec![list()?],
                check: vec![list()?],
                fetch: list()?,
                root,
                pso,
                differs: (differs, data as usize, RESULTS),
                local_differs,
                fetched: None,
                taken: 0,
                out: 0,
                gather,
                gathers: Vec::new(),
                gather_local,
                preskin_buffers: Vec::new(),
                wide,
            })
        }
    }

    /// The root signature and pipeline of the gather of flagged pieces
    /// ([`card_gather`]), emitted as DXIL.
    #[cfg(not(windows))]
    fn make_gather(&self) -> windows::core::Result<(ID3D12RootSignature, ID3D12PipelineState)> {
        let code = victory_shader::emit::ours::card_gather_cs();
        let root = gather_root(&self.device)?;
        // SAFETY: the blob's own bytes; our root signature.
        let pso: ID3D12PipelineState = unsafe {
            self.device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE {
                    pShaderBytecode: code.as_ptr().cast(),
                    BytecodeLength: code.len(),
                },
                ..Default::default()
            })?
        };
        Ok((root, pso))
    }

    /// Before a submission's lists run, for copies in the card's memory
    /// ([`crate::shadow::cards`]): what changed on their CPU side since
    /// the last submission goes to their card side (a list of ours, run
    /// now; the submission's lists follow it on the queue), and the ranges
    /// this submission's shaders may write get a compare to run after its
    /// lists. `None` if there is nothing to do.
    ///
    /// `flown`: the submission is sent ahead with [`relay`]. Its compare
    /// then stores the hashes it makes (see [`relay_card_slots`] and
    /// `relay`).
    ///
    /// `fills` ([`settle_order`]): fills of upload memory done on the
    /// card, copied in the same list right after the copies' changed bytes
    /// go up (and before their pieces are hashed): behind every flight
    /// before this submission on the queue, ahead of its lists.
    ///
    /// `copies` ([`order_card_copies`]): title buffer copies done on the
    /// card, from a copy's card side to another host copy, each in a list
    /// of their own on the queue right behind the one that sends the
    /// copies' changed bytes up and hashes them, ahead of the submission's
    /// lists; `extra`: their destinations, declared written as shader
    /// writes are (those in the card's memory are compared after the
    /// lists, as the submission's declared ranges).
    ///
    /// `cross` (`crate::cross_copy`, `VICTORY_CROSS_COPY=1`; else empty):
    /// copies that mend what the submission refreshed across flights'
    /// writes through another copy, in a list of their own on the queue
    /// right behind the one that sends the copies' changed bytes up (the
    /// writers' merged title bytes among them) and ahead of the title
    /// buffer copies and of the submission's lists. `between`
    /// (`VICTORY_CROSS_COPY_OWN=1`; else empty): for a list of `runs` (its
    /// place), the copies that mend what it reads through one copy behind
    /// an earlier list's writes through another: recorded here, a list
    /// each, and handed back in the plan for the caller to send in front
    /// of that list (`CardPlan::between`).
    fn card_before(
        &self,
        runs: &[&HostList],
        flown: bool,
        fills: &[CardFillDone],
        copies: &[CardCopyDone],
        extra: &[Declared],
        cross: &[CrossCopy],
        between: &[(usize, Vec<CrossCopy>)],
    ) -> Option<CardPlan> {
        use std::sync::Arc;
        if !crate::shadow::cards() {
            if !copies.is_empty() {
                fail(format_args!("title buffer copies to be done on the card, with no copies in the card's memory"));
            }
            return None;
        }
        // The ranges this submission's shaders may write, per copy.
        let mut declared: Vec<(Arc<crate::shadow::Shadow>, Vec<(usize, usize)>)> = Vec::new();
        for list in runs {
            for step in &list.deferred().copies {
                if let Step::GpuWrite(shadow, address, len) = step
                    && shadow.carded()
                {
                    let range = (*address, *address + *len);
                    match declared.iter_mut().find(|(s, _)| Arc::ptr_eq(s, shadow)) {
                        Some((_, ranges)) => {
                            if !ranges.contains(&range) {
                                ranges.push(range);
                            }
                        }
                        None => declared.push((shadow.clone(), vec![range])),
                    }
                }
            }
        }
        // The card copies' destinations in the card's memory: compared as
        // a declared range.
        for (shadow, ranges) in extra.iter().filter(|(s, _)| s.carded()) {
            for &range in ranges {
                match declared.iter_mut().find(|(s, _)| Arc::ptr_eq(s, shadow)) {
                    Some((_, all)) => {
                        if !all.contains(&range) {
                            all.push(range);
                        }
                    }
                    None => declared.push((shadow.clone(), vec![range])),
                }
            }
        }
        // With the relay: the order of the queue is held from here until
        // what is taken is on the queue, and the taking is numbered.
        let mut order = relay().then(|| QUEUE_ORDER.lock().unwrap_or_else(|e| e.into_inner()));
        let sent_as = match order.as_mut() {
            Some(order) => {
                **order += 1;
                **order
            }
            None => 0,
        };
        // Diagnostics: the race check's fence reading from before any of
        // the changes taken now was made (`crate::title_race::taking`).
        #[cfg(feature = "diagnostics")]
        // SAFETY: a plain query.
        let race_early = crate::title_race::sends_on()
            .then(|| crate::title_race::taking(unsafe { self.fence.GetCompletedValue() }));
        let mut dirty = crate::shadow::card_dirty(sent_as);
        // Diagnostics: ranges of earlier sends the card may not have run
        // when the CPU side took new bytes for them since
        // (`crate::title_race`): run before `early`, not begun at `late`.
        // The send below goes after the last signal so far.
        #[cfg(feature = "diagnostics")]
        if let Some(early) = race_early
            && !dirty.is_empty()
        {
            // SAFETY: a plain query.
            let late = unsafe { self.fence.GetCompletedValue() };
            crate::title_race::sent(
                dirty.iter().filter(|(_, r)| !r.is_empty()).map(|(shadow, ranges)| {
                    let (start, len) = shadow.title_span();
                    let reader: Box<dyn Fn(usize, &mut [u8]) + '_> = Box::new(move |at, out| shadow.cpu_bytes(at, out));
                    (shadow.id(), start, len, ranges.as_slice(), reader)
                }),
                SIGNALLED.load(Ordering::Relaxed),
                early,
                late,
            );
        }
        if declared.is_empty() && dirty.is_empty() && fills.is_empty() && copies.is_empty() && cross.is_empty() && between.is_empty()
        {
            return None;
        }
        let mut work = CARD_WORK.lock().unwrap_or_else(|e| e.into_inner());
        let Some(work) = work.as_mut() else {
            if !copies.is_empty() {
                fail(format_args!("title buffer copies to be done on the card, with no card work"));
            }
            return None;
        };
        // A copy whose shader writes are declared for the first time gets
        // its bytes from before, whole.
        let mut whole: Vec<Arc<crate::shadow::Shadow>> = Vec::new();
        for (shadow, _) in &declared {
            if shadow.card_make_before(|size| {
                // Both compares' hashes with `card_hash_check`.
                let bytes = crate::shadow::card_hash_bytes(size);
                let bytes = if card_hash_check() { card_wide_hashes_at(size) + bytes } else { bytes };
                let before = self.uav_buffer(bytes)?;
                name(&before, || "title buffer on the card, hashes of its pieces".into());
                Some(before)
            }) {
                whole.push(shadow.clone());
                if !dirty.iter().any(|(s, _)| Arc::ptr_eq(s, shadow)) {
                    dirty.push((shadow.clone(), Vec::new()));
                }
            }
        }
        let mut used: Vec<(bool, Prelude)> = Vec::new();
        let mut writes = Vec::new();
        if relay() && crate::gpu_write::exact_copies() {
            writes.extend(copies.iter().flat_map(|copy| {
                std::iter::once((&copy.d, copy.dst, copy.len)).chain(copy.also.iter().map(|(s, at, len)| (s, *at, *len)))
            }).filter_map(|(shadow, address, len)| crate::gpu_write::Write::new(shadow, address as u64, len, sent_as)));
        }
        let mut preskin_fills = Vec::new();
        for list in runs {
            for dispatch in &list.deferred().preskin {
                if let Some(fill) = fills.iter().find(|fill| fill.cpu_dst == dispatch.constants) {
                    if dispatch.pools.iter().flatten().any(|(shadow, _, _)| shadow.carded()) {
                        preskin_fills.push((fill, dispatch.clone()));
                    }
                } else {
                    // SAFETY: the list keeps the scratch and its fill ran on the CPU.
                    writes.extend(unsafe { dispatch.written(sent_as) });
                }
            }
        }
        let preskin_buffer = if preskin_fills.is_empty() {
            None
        } else {
            let bytes = preskin_fills.len() * crate::preskin::PARAM_SIZE as usize;
            if let Some(i) = work.preskin_buffers.iter().position(|b| b.2 >= bytes) {
                Some(work.preskin_buffers.swap_remove(i))
            } else {
                let size = bytes.next_multiple_of(4096);
                self.shared_buffer(size as u64).map(|(buffer, data)| (buffer, data as usize, size))
            }
        };
        // The fills by copy, those that follow on each other in both
        // buffers as one copy.
        let fill_copies = |list: &ID3D12GraphicsCommandList, shadow: &Arc<crate::shadow::Shadow>| {
            let mut at: Option<(&ID3D12Resource, u64, u64, u64)> = None;
            for f in fills.iter().filter(|f| Arc::ptr_eq(&f.shadow, shadow)) {
                if let Some((buffer, dst, src, len)) = &mut at
                    && buffer.as_raw() == f.buffer.as_raw()
                    && *dst + *len == f.dst_offset
                    && *src + *len == f.src_offset
                {
                    *len += f.len;
                    continue;
                }
                if let Some((buffer, dst, src, len)) = at.take() {
                    // SAFETY: an open list; live buffers, the ranges in them.
                    unsafe { list.CopyBufferRegion(buffer, dst, &shadow.buffer, src, len) };
                }
                at = Some((&f.buffer, f.dst_offset, f.src_offset, f.len));
            }
            if let Some((buffer, dst, src, len)) = at {
                // SAFETY: as above.
                unsafe { list.CopyBufferRegion(buffer, dst, &shadow.buffer, src, len) };
            }
            if let Some((readback, _, _)) = &preskin_buffer {
                for (i, (fill, _)) in preskin_fills.iter().enumerate().filter(|(_, (f, _))| Arc::ptr_eq(&f.shadow, shadow)) {
                    use crate::preskin::{PARAM_OFFSET, PARAM_SIZE};
                    // SAFETY: read the same source bytes as the CBV fill above.
                    unsafe { list.CopyBufferRegion(readback, i as u64 * PARAM_SIZE, &shadow.buffer, fill.src_offset + PARAM_OFFSET, PARAM_SIZE) };
                }
            }
        };
        if !dirty.is_empty() || !fills.is_empty() {
            let Some(sync) = work.sync.pop().or_else(|| self.make_prelude()) else {
                fail(format_args!("no host list to bring host copies in the card's memory up to date"));
            };
            let (allocator, list) = &sync;
            // SAFETY: the list's last run finished (it ran ahead of a
            // submission that was waited for, and came back after that);
            // live buffers, and the ranges lie in them.
            let recorded = unsafe {
                (|| -> windows::core::Result<()> {
                    allocator.Reset()?;
                    list.Reset(allocator, None)?;
                    // The copies whose fills are recorded below the sends.
                    let mut done: Vec<&Arc<crate::shadow::Shadow>> = Vec::new();
                    for (shadow, ranges) in &dirty {
                        let Some((staging, before, size)) = shadow.card_sides() else {
                            continue;
                        };
                        for &(a, b) in ranges {
                            #[cfg(feature = "diagnostics")]
                            crate::geo_lag::trace_card_upload(
                                shadow.id(), sent_as, shadow.title_span().0 as usize + a, b - a,
                                |offset, bytes| shadow.cpu_bytes(a + offset, bytes),
                            );
                            list.CopyBufferRegion(&shadow.buffer, a as u64, staging, a as u64, (b - a) as u64);
                            crate::shadow::CARD_STATS[0].fetch_add((b - a) as u64, Ordering::Relaxed);
                        }
                        crate::shadow::CARD_STATS[1].fetch_add(ranges.len() as u64, Ordering::Relaxed);
                        // No twin (it cost the card the copy's size again,
                        // 399 MB in run 75): `before`, if made, holds a
                        // 128-bit hash of each 64 KiB piece. The pieces
                        // just sent up are hashed again, all of them the
                        // first time; the compare after the lists hashes
                        // the declared pieces and flags those whose hash is
                        // another. Without it (no memory for it) nothing is
                        // hashed, and the fills from the copy are still
                        // recorded here.
                        let filled = fills.iter().any(|f| Arc::ptr_eq(&f.shadow, shadow));
                        if !ranges.is_empty() && (filled || before.is_some()) {
                            let mut after = D3D12_RESOURCE_STATE_COMMON;
                            if before.is_some() {
                                after = after | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
                            }
                            if filled {
                                after = after | D3D12_RESOURCE_STATE_COPY_SOURCE;
                            }
                            list.ResourceBarrier(&[transition(&shadow.buffer, D3D12_RESOURCE_STATE_COPY_DEST, after)]);
                        }
                        // The fills from it, now that its changed bytes are
                        // up (from its decayed state, by promotion, if none
                        // went up).
                        if filled {
                            fill_copies(list, shadow);
                            done.push(shadow);
                        }
                        let Some(before) = before else {
                            continue;
                        };
                        list.SetComputeRootSignature(&work.root);
                        list.SetPipelineState(&work.pso);
                        list.SetComputeRootShaderResourceView(1, shadow.buffer.GetGPUVirtualAddress());
                        list.SetComputeRootUnorderedAccessView(2, before.GetGPUVirtualAddress());
                        list.SetComputeRootUnorderedAccessView(3, work.differs.0.GetGPUVirtualAddress());
                        let runs: Vec<crate::shadow::CardSpan> = if whole.iter().any(|s| Arc::ptr_eq(s, shadow)) {
                            vec![shadow.card_run(0, usize::MAX)]
                        } else {
                            ranges.iter().map(|&(a, b)| shadow.card_run(a, b)).collect()
                        };
                        // The same pieces in fewer passes (`rehash_runs`).
                        let runs = if rehash_runs() { crate::shadow::joined_piece_runs(runs) } else { runs };
                        CARD_PASSES[0].fetch_add(runs.len() as u64, Ordering::Relaxed);
                        CARD_PASSES[1].fetch_add(runs.iter().map(|r| u64::from(r.pieces)).sum::<u64>(), Ordering::Relaxed);
                        for run in &runs {
                            let constants = [run.first, run.skew, size as u32, run.pieces, 0, 0];
                            if card_hash64() {
                                card_dispatch_wide(list, constants);
                                continue;
                            }
                            list.SetComputeRoot32BitConstants(0, 6, constants.as_ptr().cast(), 0);
                            if crate::launches::ours_sent([run.pieces.div_ceil(64), 1, 1], "card hash") {
                                list.Dispatch(run.pieces.div_ceil(64), 1, 1);
                            }
                        }
                        // The wide compare's own hashes of the same pieces
                        // (`card_hash_check`); the next copy sets the
                        // one-thread pipeline again.
                        if let Some((wide, _, _)) = &work.wide {
                            list.SetPipelineState(wide);
                            let hashes = before.GetGPUVirtualAddress() + card_wide_hashes_at(size);
                            list.SetComputeRootUnorderedAccessView(2, hashes);
                            for run in &runs {
                                card_dispatch_wide(list, [run.first, run.skew, size as u32, run.pieces, 0, 0]);
                            }
                        }
                    }
                    // Fills from copies nothing went up to (and any not
                    // recorded above): copied from the buffer's decayed
                    // state, by promotion.
                    for f in fills {
                        if done.iter().any(|s| Arc::ptr_eq(s, &f.shadow)) {
                            continue;
                        }
                        done.push(&f.shadow);
                        fill_copies(list, &f.shadow);
                    }
                    list.Close()?;
                    self.send(&[Some(list.cast()?)], crate::card_stamp::What::one(crate::card_stamp::SYNC), &[]);
                    Ok(())
                })()
            };
            if let Err(e) = recorded {
                fail(format_args!("host copies in the card's memory could not be brought up to date ({e})"));
            }
            used.push((false, sync));
        }
        // `VICTORY_CROSS_COPY=1` (`crate::cross_copy`): the mends, in a
        // list of their own behind that one (still under the queue's
        // order): every buffer is back in its decayed state, and each copy
        // promotes its source and its destination. The writers' flights
        // are ahead on the queue, and so are their title bytes merged for
        // this (the sends above). A reader with hashed pieces has those the
        // copies wrote hashed again, as after a send: the compare after a
        // later submission's lists must find what its shaders wrote, not
        // these bytes.
        if !cross.is_empty() {
            let Some(listed) = work.sync.pop().or_else(|| self.make_prelude()) else {
                fail(format_args!("no host list to mend refreshes that cross flights' writes (VICTORY_CROSS_COPY=1)"));
            };
            let (allocator, list) = &listed;
            // SAFETY: the list's last run finished (as the sync list's);
            // live buffers (the plan holds the copies until it has run);
            // each range lies in both copies (`crate::cross_copy::decide`).
            let recorded = unsafe {
                (|| -> windows::core::Result<()> {
                    allocator.Reset()?;
                    list.Reset(allocator, None)?;
                    cross_record(list, work, cross, &[]);
                    list.Close()?;
                    self.send(&[Some(list.cast()?)], crate::card_stamp::What::one(crate::card_stamp::CARD_COPY), &[]);
                    Ok(())
                })()
            };
            if let Err(e) = recorded {
                fail(format_args!("the mends of refreshes that cross flights' writes could not be recorded ({e})"));
            }
            used.push((false, listed));
        }
        // `VICTORY_CROSS_COPY_OWN=1`: the mends of what the submission's
        // own shaders write in an earlier list than the one that reads it
        // through another copy, a list for each reading list, recorded
        // here and sent by the caller in front of that list.
        let mut between_lists: Vec<(usize, ID3D12CommandList)> = Vec::new();
        for (reading, mends) in between {
            let Some(listed) = work.sync.pop().or_else(|| self.make_prelude()) else {
                fail(format_args!("no host list to mend a refresh behind the submission's own writes (VICTORY_CROSS_COPY_OWN=1)"));
            };
            let (allocator, list) = &listed;
            // SAFETY: as above.
            let recorded = unsafe {
                (|| -> windows::core::Result<ID3D12CommandList> {
                    allocator.Reset()?;
                    list.Reset(allocator, None)?;
                    cross_record(list, work, mends, &declared);
                    list.Close()?;
                    list.cast()
                })()
            };
            match recorded {
                Ok(list) => between_lists.push((*reading, list)),
                Err(e) => fail(format_args!("a mend behind the submission's own writes could not be recorded ({e})")),
            }
            used.push((false, listed));
        }
        // The title buffer copies done on the card, in a list of their own
        // behind that one (still under the queue's order): each buffer is
        // back in its decayed state, and the copies promote source and
        // destination. Every hash of the list before has run, so the
        // compare after the lists finds what they wrote.
        if !copies.is_empty() {
            let Some(listed) = work.sync.pop().or_else(|| self.make_prelude()) else {
                fail(format_args!("no host list for title buffer copies done on the card"));
            };
            let (allocator, list) = &listed;
            // SAFETY: the list's last run finished (as the sync list's);
            // live buffers, each copy bounds-checked against both copies'
            // title spans and buffers just before it is recorded.
            let recorded = unsafe {
                (|| -> windows::core::Result<()> {
                    allocator.Reset()?;
                    list.Reset(allocator, None)?;
                    for c in copies {
                        let room = |shadow: &crate::shadow::Shadow| {
                            let (start, len) = shadow.span();
                            (start, len, shadow.buffer.GetDesc().Width)
                        };
                        let region = (c.s.buffer.as_raw() != c.d.buffer.as_raw())
                            .then(|| card_copy_region(room(&c.s), room(&c.d), c.src as u64, c.dst as u64, c.len as u64))
                            .flatten();
                        // Checked the same way when it was prepared: not
                        // met. Its destination is declared written and its
                        // CPU side holds title memory, so a copy left out
                        // here would be lost without a word.
                        let Some((src_off, dst_off, len)) = region else {
                            fail(format_args!(
                                "a title buffer copy to be done on the card ({:#x} to {:#x}, {} bytes) is out of its \
                                 copies' bounds (VICTORY_SETTLE_ORDER)",
                                c.src, c.dst, c.len
                            ));
                        };
                        list.CopyBufferRegion(&c.d.buffer, dst_off, &c.s.buffer, src_off, len);
                        // Into the destination's holders too (`order_holders`),
                        // checked the same way.
                        for (o, at, n) in &c.also {
                            let from = c.src + (at - c.dst);
                            let Some((src_off, dst_off, len)) =
                                card_copy_region(room(&c.s), room(o), from as u64, *at as u64, *n as u64)
                            else {
                                fail(format_args!(
                                    "a title buffer copy to be done on the card ({from:#x} to {at:#x}, {n} bytes) is \
                                     out of a holder's bounds (VICTORY_SETTLE_ORDER holders)"
                                ));
                            };
                            list.CopyBufferRegion(&o.buffer, dst_off, &c.s.buffer, src_off, len);
                        }
                    }
                    list.Close()?;
                    self.send(&[Some(list.cast()?)], crate::card_stamp::What::one(crate::card_stamp::CARD_COPY), &[]);
                    Ok(())
                })()
            };
            if let Err(e) = recorded {
                fail(format_args!("title buffer copies done on the card could not be recorded ({e})"));
            }
            used.push((false, listed));
        }
        drop(order);
        let mut synced: Vec<Arc<crate::shadow::Shadow>> = dirty.into_iter().map(|(shadow, _)| shadow).collect();
        synced.extend(fills.iter().map(|f| f.shadow.clone()));
        for c in copies {
            synced.extend([c.s.clone(), c.d.clone()]);
        }
        for c in cross.iter().chain(between.iter().flat_map(|b| &b.1)) {
            synced.extend([c.reader.clone(), c.writer.clone()]);
        }
        let mut plan = CardPlan {
            between: between_lists,
            ranges: Vec::new(),
            writes,
            preskin_readback: preskin_buffer.map(|b| (b, preskin_fills.into_iter().map(|(_, dispatch)| dispatch).collect())),
            check: None,
            _synced: synced,
            lists: used,
            base: work.taken,
            gathered: None,
            gather_slots: 0,
            gather_local: None,
            sent_as,
        };
        // Each byte once, as the copy-back joins the declared ranges. The
        // results go behind those of plans still in the air.
        let mut at = work.taken;
        for (shadow, ranges) in &declared {
            let mut sorted = ranges.clone();
            sorted.sort_unstable();
            let mut spans: Vec<(usize, usize)> = Vec::new();
            for (from, to) in sorted {
                match spans.last_mut() {
                    Some(last) if from <= last.1 => last.1 = last.1.max(to),
                    _ => spans.push((from, to)),
                }
            }
            let twin = shadow.card_sides().is_some_and(|(_, before, _)| before.is_some());
            for (from, to) in spans {
                let Some(span) = shadow.card_span(from, to) else {
                    continue;
                };
                let compared = twin && u64::from(at + span.pieces) * 4 <= work.differs.2;
                #[cfg(feature = "diagnostics")]
                let raw = ranges
                    .iter()
                    .filter(|r| from <= r.0 && r.1 <= to)
                    .filter_map(|&r| {
                        let of = shadow.card_span(r.0, r.1)?;
                        Some((r, of.first.saturating_sub(span.first), of.pieces))
                    })
                    .collect();
                plan.ranges.push(CardRange {
                    shadow: shadow.clone(),
                    declared: (from, to),
                    #[cfg(feature = "diagnostics")]
                    raw,
                    span,
                    at,
                    compared,
                });
                if compared {
                    at += span.pieces;
                }
            }
        }
        work.taken = at;
        if work.gather.is_some() && plan.ranges.iter().any(|r| r.compared) {
            plan.gathered = work.gathers.pop().or_else(|| {
                let size = u64::from(GATHER_SLOTS) * u64::from(victory_shader::emit::ours::CARD_GATHER_SLOT);
                let (buffer, data) = self.shared_buffer(size)?;
                name(&buffer, || "card pieces gathered".into());
                Some((buffer, data as usize))
            });
        }
        // The slots the CPU reads, and with `card_gather_local` those the
        // gather fills in the card's memory and the check list copies (the
        // scratch, its states and the copy go together: a plan with a
        // gather buffer and the scratch made).
        let mut shader_slots = GATHER_SLOTS;
        if plan.gathered.is_some() {
            plan.gather_slots = GATHER_SLOTS;
            if work.gather_local.is_some() {
                let bound = (at - plan.base).min(GATHER_SLOTS);
                let site = gather_site(plan.ranges.iter().filter(|r| r.compared).map(|r| (r.shadow.id(), r.span.pieces)));
                let copied = if card_gather_local() == GatherLocal::StoreOnly {
                    // Every slot stored on the card, none read.
                    shader_slots = bound;
                    0
                } else {
                    let (cap, how) = GATHER_SIZES.lock().unwrap_or_else(|e| e.into_inner()).cap(site, bound, gather_local_fixed());
                    if matches!(how, GatherEstimate::Recent | GatherEstimate::Bound) {
                        GATHER_LOCAL[3].fetch_add(1, Ordering::Relaxed);
                    }
                    shader_slots = cap;
                    cap
                };
                plan.gather_slots = copied;
                plan.gather_local = Some((site, copied));
                GATHER_LOCAL[0].fetch_add(1, Ordering::Relaxed);
                GATHER_LOCAL[1].fetch_add(u64::from(copied), Ordering::Relaxed);
                GATHER_LOCAL[2].fetch_add(gather_copy_bytes(copied), Ordering::Relaxed);
            }
        }
        if plan.ranges.iter().any(|r| r.compared) {
            let Some(check) = work.check.pop().or_else(|| self.make_prelude()) else {
                fail(format_args!("no host list for the compare of host copies in the card's memory"));
            };
            let (allocator, list) = &check;
            // SAFETY: the list's last run finished (its submission was
            // waited for, and it came back after that); live buffers; the
            // compare's own root signature.
            let recorded = unsafe {
                (|| -> windows::core::Result<ID3D12CommandList> {
                    allocator.Reset()?;
                    list.Reset(allocator, None)?;
                    // What the submission's shaders wrote, first.
                    list.ResourceBarrier(&[D3D12_RESOURCE_BARRIER {
                        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
                        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                        Anonymous: D3D12_RESOURCE_BARRIER_0 {
                            UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                                pResource: std::mem::ManuallyDrop::new(None),
                            }),
                        },
                    }]);
                    let differs = work.local_differs.as_ref().unwrap_or(&work.differs.0);
                    if work.local_differs.is_some() {
                        list.ResourceBarrier(&[transition(
                            differs,
                            D3D12_RESOURCE_STATE_COMMON,
                            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                        )]);
                    }
                    list.SetComputeRootSignature(&work.root);
                    list.SetPipelineState(&work.pso);
                    list.SetComputeRootUnorderedAccessView(3, differs.GetGPUVirtualAddress());
                    for r in plan.ranges.iter().filter(|r| r.compared) {
                        let Some((_, Some(before), size)) = r.shadow.card_sides() else {
                            continue;
                        };
                        let constants = [r.span.first, r.span.skew, size as u32, r.span.pieces, r.at * 4, if flown { 2 } else { 1 }];
                        if card_hash64() {
                            list.SetComputeRootShaderResourceView(1, r.shadow.buffer.GetGPUVirtualAddress());
                            list.SetComputeRootUnorderedAccessView(2, before.GetGPUVirtualAddress());
                            card_dispatch_wide(list, constants);
                            CARD_PASSES[2].fetch_add(1, Ordering::Relaxed);
                            continue;
                        }
                        list.SetComputeRoot32BitConstants(0, 6, constants.as_ptr().cast(), 0);
                        list.SetComputeRootShaderResourceView(1, r.shadow.buffer.GetGPUVirtualAddress());
                        list.SetComputeRootUnorderedAccessView(2, before.GetGPUVirtualAddress());
                        if crate::launches::ours_sent([r.span.pieces.div_ceil(64), 1, 1], "card compare") {
                            list.Dispatch(r.span.pieces.div_ceil(64), 1, 1);
                        }
                        CARD_PASSES[2].fetch_add(1, Ordering::Relaxed);
                    }
                    // The wide compare of the same ranges, with its own
                    // hashes and flags (`card_hash_check`): nothing reads
                    // them but the count of where the two disagree.
                    if let Some((wide, flags, _)) = &work.wide {
                        list.SetPipelineState(wide);
                        list.SetComputeRootUnorderedAccessView(3, flags.GetGPUVirtualAddress());
                        for r in plan.ranges.iter().filter(|r| r.compared) {
                            let Some((_, Some(before), size)) = r.shadow.card_sides() else {
                                continue;
                            };
                            let mode = if flown { 2 } else { 1 };
                            let constants = [r.span.first, r.span.skew, size as u32, r.span.pieces, r.at * 4, mode];
                            let hashes = before.GetGPUVirtualAddress() + card_wide_hashes_at(size);
                            list.SetComputeRootShaderResourceView(1, r.shadow.buffer.GetGPUVirtualAddress());
                            list.SetComputeRootUnorderedAccessView(2, hashes);
                            card_dispatch_wide(list, constants);
                        }
                    }
                    // The flagged pieces, to PC memory (`card_gather`),
                    // once the compare's results are written.
                    if let (Some((groot, gpso)), Some((gathered, _))) = (&work.gather, &plan.gathered) {
                        // With `card_gather_local`, the slots go to the
                        // scratch in the card's memory first: from COMMON
                        // (where the last check list left it, in an
                        // earlier `ExecuteCommandLists` call) to unordered
                        // access, with the barrier that makes the
                        // compare's flags visible.
                        let scratch = work.gather_local.as_ref();
                        let uav_all = D3D12_RESOURCE_BARRIER {
                            Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
                            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                                UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                                    pResource: std::mem::ManuallyDrop::new(None),
                                }),
                            },
                        };
                        match scratch {
                            Some(scratch) => list.ResourceBarrier(&[
                                uav_all,
                                transition(scratch, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
                            ]),
                            None => list.ResourceBarrier(&[uav_all]),
                        }
                        let out = scratch.unwrap_or(gathered);
                        list.SetComputeRootSignature(groot);
                        list.SetPipelineState(gpso);
                        list.SetComputeRootUnorderedAccessView(2, differs.GetGPUVirtualAddress());
                        list.SetComputeRootUnorderedAccessView(3, out.GetGPUVirtualAddress());
                        for r in plan.ranges.iter().filter(|r| r.compared) {
                            let Some((_, Some(_), size)) = r.shadow.card_sides() else {
                                continue;
                            };
                            let constants =
                                [r.span.first, r.span.skew, size as u32, r.span.pieces, r.at * 4, plan.base * 4, shader_slots, 0];
                            list.SetComputeRoot32BitConstants(0, 8, constants.as_ptr().cast(), 0);
                            list.SetComputeRootShaderResourceView(1, r.shadow.buffer.GetGPUVirtualAddress());
                            if crate::launches::ours_sent([r.span.pieces, 1, 1], "card gather") {
                                list.Dispatch(r.span.pieces, 1, 1);
                            }
                        }
                        if let Some(scratch) = scratch {
                            // The transition completes the gather's stores
                            // and makes them visible to the copy. The PC
                            // buffer (a CUSTOM heap buffer, in COMMON) is
                            // promoted to COPY_DEST and decays at the end of
                            // the call; the CPU reads it after the plan's
                            // fence. Slots at or past `copied` hold an
                            // earlier plan's bytes, which nothing reads
                            // (`plan.gather_slots`).
                            list.ResourceBarrier(&[transition(
                                scratch,
                                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                                D3D12_RESOURCE_STATE_COPY_SOURCE,
                            )]);
                            let copied = plan.gather_local.map_or(0, |(_, copied)| copied);
                            if copied > 0 {
                                list.CopyBufferRegion(gathered, 0, scratch, 0, gather_copy_bytes(copied));
                            }
                            list.ResourceBarrier(&[transition(
                                scratch,
                                D3D12_RESOURCE_STATE_COPY_SOURCE,
                                D3D12_RESOURCE_STATE_COMMON,
                            )]);
                        }
                    }
                    if work.local_differs.is_some() {
                        // The CPU still reads its own plan's dwords after
                        // the same fence. The shared buffer promotes to
                        // COPY_DEST; the scratch returns to COMMON for
                        // the next check on this queue.
                        list.ResourceBarrier(&[transition(
                            differs,
                            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                            D3D12_RESOURCE_STATE_COPY_SOURCE,
                        )]);
                        let offset = u64::from(plan.base) * 4;
                        let bytes = u64::from(at - plan.base) * 4;
                        list.CopyBufferRegion(&work.differs.0, offset, differs, offset, bytes);
                        list.ResourceBarrier(&[transition(
                            differs,
                            D3D12_RESOURCE_STATE_COPY_SOURCE,
                            D3D12_RESOURCE_STATE_COMMON,
                        )]);
                    }
                    list.Close()?;
                    list.cast()
                })()
            };
            match recorded {
                Ok(list) => plan.check = Some(list),
                Err(e) => fail(format_args!("the compare of host copies in the card's memory could not be recorded ({e})")),
            }
            plan.lists.push((true, check));
        }
        work.out += 1;
        Some(plan)
    }

    /// With [`relay`]: whether the compare's result area is half taken by
    /// plans in the air. It starts from the beginning only when no plan is
    /// out, so the caller lets the flights land first.
    fn card_results_low(&self) -> bool {
        CARD_WORK
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .is_some_and(|work| u64::from(work.taken) * 8 > work.differs.2)
    }

    /// The plan's submission has run and its results were read
    /// ([`Host::card_back`]): its lists are free for the next plan. Called
    /// when nothing of ours is on the card, so the compare's results start
    /// from the beginning again.
    fn card_done(&self, plan: CardPlan) {
        let mut work = CARD_WORK.lock().unwrap_or_else(|e| e.into_inner());
        let Some(work) = work.as_mut() else {
            return;
        };
        for (check, list) in plan.lists {
            if check { work.check.push(list) } else { work.sync.push(list) }
        }
        if let Some(g) = plan.gathered {
            work.gathers.push(g);
        }
        if let Some((buffer, _)) = plan.preskin_readback {
            work.preskin_buffers.push(buffer);
        }
        work.out = work.out.saturating_sub(1);
        // With the relay other plans may be on the card, their results
        // not read yet: the area starts again only when none is out.
        if !relay() || work.out == 0 {
            work.taken = 0;
        }
    }

    /// A copy queue and a list of the copy type for the relay's fetches
    /// ([`fetch_queue`]).
    fn make_fetch_queue(&self) -> Option<(ID3D12CommandQueue, Prelude)> {
        // SAFETY: plain object creation.
        let made: windows::core::Result<(ID3D12CommandQueue, Prelude)> = unsafe {
            (|| {
                let queue: ID3D12CommandQueue = self.device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                    Type: D3D12_COMMAND_LIST_TYPE_COPY,
                    ..Default::default()
                })?;
                name(&queue, || "relay fetch queue".into());
                let allocator: ID3D12CommandAllocator = self.device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COPY)?;
                let list: ID3D12GraphicsCommandList =
                    self.device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COPY, &allocator, None)?;
                list.Close()?;
                Ok((queue, (allocator, list)))
            })()
        };
        match made {
            Ok(made) => Some(made),
            Err(e) => {
                tracing::warn!(error = %e, "no copy queue for the relay's fetches; they stay on the direct queue (VICTORY_QUEUE2)");
                None
            }
        }
    }

    /// The relay's own list, fence, event for [`Host::relay_card_back`].
    fn make_relay_fetch(&self) -> Option<RelayFetch> {
        let list = self.make_prelude()?;
        // SAFETY: plain objects of our own.
        unsafe {
            let fence: ID3D12Fence = self.device.CreateFence(0, D3D12_FENCE_FLAG_NONE).ok()?;
            let event = new_event().ok()?;
            Some(RelayFetch {
                list,
                fence,
                event,
                sent: 0,
                buffer: None,
                copy: None,
            })
        }
    }

    /// [`relay`], on the thread that lands flights: for the plans of the
    /// flights being landed (the card has run them), the pieces their
    /// compares flagged are fetched, once each, with a list and a wait of
    /// this thread's own, and what shaders wrote in them goes into title
    /// memory (`Shadow::card_merge_relay`). As [`Host::card_back`], but:
    /// no submission lock; a piece flagged under one range of a plan is
    /// fetched under all ([`relay_card_slots`]); the fetch runs behind
    /// whatever was sent meanwhile, so it may bring a later flight's
    /// bytes, which that flight's landing then finds merged already; and
    /// nothing is sent back up.
    ///
    /// `behind`: the host fence's value behind the last flight landed
    /// (a fetch on the copy queue waits for it, [`fetch_queue`]).
    fn relay_card_back(&self, plans: &[&CardPlan], behind: u64, fetch: &mut Option<RelayFetch>) {
        let (differs, wide) = {
            let work = CARD_WORK.lock().unwrap_or_else(|e| e.into_inner());
            let differs = work.as_ref().map(|work| (work.differs.1, (work.differs.2 / 4) as usize));
            (differs, work.as_ref().and_then(|work| work.wide.as_ref().map(|w| w.2)))
        };
        let mut writes_by_copy = std::collections::HashMap::<u64, Vec<crate::gpu_write::Write>>::new();
        for write in plans.iter().flat_map(|plan| plan.completed_writes()) {
            writes_by_copy.entry(write.copy).or_default().push(write);
        }
        let writes_of = |id| writes_by_copy.get(&id).map(Vec::as_slice).unwrap_or_default();
        let mut pieces: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize, u64, bool)> = Vec::new();
        // Each producer opts in when it attaches a proved range to the
        // plan. All published ranges can bypass an unchanged-piece hash.
        let fetch_exact = !writes_by_copy.is_empty();
        // Pieces a check list gathered (`card_gather`): the copy, the
        // offsets, where their bytes are, and the send their plan's bytes
        // hold.
        let mut gathered: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize, usize, u64)> = Vec::new();
        // With `card_gather_local`, each plan's (site, flagged results,
        // slots copied, slots read), for its estimate: taken in before any
        // return below, so a landing that fetched nothing teaches it too.
        let mut landings: Vec<(u64, u32, u32, bool)> = Vec::new();
        let mut total = 0u64;
        if let Some((differs, dwords)) = differs {
            // SAFETY: the mapping of the results. The compares of these
            // plans have run, and their dwords are given to no other plan
            // before these are done with (`card_done`).
            let differs = unsafe { std::slice::from_raw_parts(differs as *const u32, dwords) };
            // SAFETY: as `differs`, the wide compare's flags (as many).
            let wide = wide.map(|wide| unsafe { std::slice::from_raw_parts(wide as *const u32, dwords) });
            let mut claimed = std::collections::HashMap::<usize, Vec<(usize, usize)>>::new();
            // A plan's gather tells the title's later sends apart only if
            // their notes are kept (`crate::shadow::card_dirty` drops the
            // notes of sends up to this number).
            let floor = crate::shadow::relay_fetched_now();
            // The latest flight first: a piece several flights wrote is
            // taken from the last one's gather (or the fetch, which runs
            // after them all).
            for plan in plans.iter().rev() {
                let gather = plan.gathered.as_ref().filter(|_| plan.sent_as >= floor);
                let results = plan.ranges.iter().flat_map(|r| {
                    let copy = std::sync::Arc::as_ptr(&r.shadow) as usize;
                    (0..r.span.pieces).map(move |p| {
                        let result = if r.compared { differs.get((r.at + p) as usize).copied() } else { None };
                        ((copy, r.span.first + p), result)
                    })
                });
                let (slots, flagged) = relay_card_slots(results, if gather.is_some() { plan.gather_slots } else { 0 });
                if let Some((site, copied)) = plan.gather_local {
                    landings.push((site, flagged, copied, gather.is_some()));
                }
                for r in &plan.ranges {
                    let copy = std::sync::Arc::as_ptr(&r.shadow) as usize;
                    let writes = writes_of(r.shadow.id());
                    for p in 0..r.span.pieces {
                        let slot = slots.get(&(copy, r.span.first + p)).copied();
                        if slot.is_none() && (!fetch_exact || writes.is_empty() || plan.sent_as < floor) {
                            continue;
                        }
                        let (lo, hi) = r.shadow.card_piece(&r.span, p);
                        if lo >= hi {
                            continue;
                        }
                        let Some(slot) = slot else {
                            // A matching hash says the final values are the
                            // same. It cannot rule out an exact write. Take
                            // only the written bytes of an unflagged piece.
                            for write in writes.iter().filter(|w| w.sent_as == plan.sent_as) {
                                let (lo, hi) = (lo.max(write.start), hi.min(write.end));
                                if lo < hi {
                                    claim_card_range(claimed.entry(copy).or_default(), lo, hi, |lo, hi| {
                                        pieces.push((r.shadow.clone(), lo, hi, total, true));
                                        total += (hi - lo) as u64;
                                    });
                                }
                            }
                            continue;
                        };
                        // The piece counts once by why it was fetched,
                        // however many parts of it are.
                        let mut counted = false;
                        let mut take = |lo, hi| {
                            match (slot, gather) {
                                (Some(slot), Some((_, data))) => {
                                    let slot_at = slot as usize * victory_shader::emit::ours::CARD_GATHER_SLOT as usize;
                                    let at = data + slot_at + gather_offset(r.span.first + p, r.span.skew, lo);
                                    gathered.push((r.shadow.clone(), lo, hi, at, plan.sent_as));
                                }
                                _ => {
                                    GATHERED[if r.compared { 3 } else { 2 }].fetch_add(1, Ordering::Relaxed);
                                    if r.compared && !counted {
                                        counted = true;
                                        let why = gather_miss(plan.gathered.is_some(), gather.is_some());
                                        GATHERED[why].fetch_add(1, Ordering::Relaxed);
                                    }
                                    pieces.push((r.shadow.clone(), lo, hi, total, false));
                                    total += (hi - lo) as u64;
                                }
                            }
                        };
                        if plans.len() == 1 && !fetch_exact {
                            // The plan's declared ranges were already joined.
                            take(lo, hi);
                        } else {
                            claim_card_range(claimed.entry(copy).or_default(), lo, hi, take);
                        }
                    }
                    #[cfg(feature = "diagnostics")]
                    card_declared_of(r, differs);
                    crate::shadow::CARD_STATS[2].fetch_add(u64::from(r.span.pieces), Ordering::Relaxed);
                }
                if let Some(wide) = wide {
                    card_hash_check_of(&plan.ranges, differs, wide);
                }
            }
        }
        if !landings.is_empty() {
            let mut sizes = GATHER_SIZES.lock().unwrap_or_else(|e| e.into_inner());
            for (site, flagged, copied, read) in landings {
                gather_landed(&mut sizes, site, flagged, copied, read);
            }
        }
        if !gathered.is_empty() {
            GATHERED[0].fetch_add(gathered.len() as u64, Ordering::Relaxed);
            GATHERED[1].fetch_add(gathered.iter().map(|g| (g.2 - g.1) as u64).sum::<u64>(), Ordering::Relaxed);
            let mut title = Vec::new();
            let mut written = 0;
            for (shadow, lo, hi, at, sent_as) in &gathered {
                // SAFETY: the mapping of the plan's gather buffer, inside
                // the piece's slot; the flight (and its check list) has run,
                // and the buffer goes to no other plan before `card_done`.
                let gpu = unsafe { std::slice::from_raw_parts(*at as *const u8, hi - lo) };
                written += shadow.card_merge_relay(*lo, gpu, *sent_as, &mut title, writes_of(shadow.id()), false);
            }
            COPY_BACK[1].fetch_add(written as u64, Ordering::Relaxed);
        }
        // With the gather, the notes kept are those of sends after the
        // last flight landed: a later flight's gather holds its own send
        // and the ones before it. (Without it, those of sends after the
        // fetch: every later merge is of a later fetch.)
        let landed = plans.iter().map(|p| p.sent_as).max().filter(|_| card_gather());
        if pieces.is_empty() {
            // A landing with no plans of copies in the card's memory, with
            // the gather and `gather_keep`: the notes stay. Plans still in
            // the air read their gathers only while the notes of the sends
            // after theirs are kept.
            if landed.is_none() && card_gather() && gather_keep() {
                GATHER_KEPT.fetch_add(1, Ordering::Relaxed);
                return;
            }
            // Nothing to fetch: every send so far is older than the next fetch.
            crate::shadow::relay_fetched(
                landed.unwrap_or_else(|| *QUEUE_ORDER.lock().unwrap_or_else(|e| e.into_inner())),
            );
            return;
        }
        if fetch.is_none() {
            *fetch = self.make_relay_fetch();
        }
        let Some(f) = fetch.as_mut() else {
            fail(format_args!("no list, fence or event to fetch what shaders wrote to the card's memory (VICTORY_RELAY=1)"));
        };
        if f.buffer.as_ref().is_none_or(|b| b.2 < total) {
            let size = total.next_multiple_of(16 << 20);
            f.buffer = self.shared_buffer(size).map(|(buffer, data)| (buffer, data as usize, size));
        }
        let Some((buffer, data, _)) = f.buffer.clone() else {
            fail(format_args!("no memory to fetch what shaders wrote to the card's memory ({total} bytes, VICTORY_RELAY=1)"));
        };
        f.sent += 1;
        if fetch_queue() && f.copy.is_none() {
            f.copy = self.make_fetch_queue();
        }
        // On the copy queue the sends ahead are those up to the last
        // landed flight's (see `fetch_queue`).
        let copy = f.copy.clone().map(|(queue, prelude)| (queue, prelude, plans.iter().map(|p| p.sent_as).max().unwrap_or(0)));
        let (allocator, list) = match &copy {
            Some((_, prelude, _)) => prelude.clone(),
            None => f.list.clone(),
        };
        let (fence, event, sent) = (f.fence.clone(), f.event, f.sent);
        let waiting = std::time::Instant::now();
        // SAFETY: the list's last run was waited for by this thread; live
        // buffers (the copies are held by the plans); the fence and the
        // event are this thread's.
        let ran = unsafe {
            (|| -> windows::core::Result<u64> {
                allocator.Reset()?;
                list.Reset(&allocator, None)?;
                for (shadow, lo, hi, at, _) in &pieces {
                    list.CopyBufferRegion(&buffer, *at, &shadow.buffer, *lo as u64, (*hi - *lo) as u64);
                }
                list.Close()?;
                let lists = [Some(list.cast::<ID3D12CommandList>()?)];
                if let Some((queue, _, ahead)) = &copy {
                    queue.Wait(&self.fence, behind)?;
                    queue.ExecuteCommandLists(&lists);
                    queue.Signal(&fence, sent)?;
                    let _noted = crate::stall::begin(
                        "the copy queue to run the relay's fetch of card pieces (own fence value, VICTORY_QUEUE2)",
                        sent,
                    );
                    wait_on(&fence, sent, event)?;
                    return Ok(*ahead);
                }
                // In the order of the queue: the sends of title bytes so
                // far are ahead of this fetch, every later one behind it.
                let order = QUEUE_ORDER.lock().unwrap_or_else(|e| e.into_inner());
                self.send(&lists, crate::card_stamp::What::one(crate::card_stamp::RELAY_FETCH), &[]);
                let after = *order;
                drop(order);
                self.card_sent();
                self.queue.Signal(&fence, sent)?;
                let _noted =
                    crate::stall::begin("the card to run the relay's fetch of card pieces (own fence value)", sent);
                wait_on(&fence, sent, event)?;
                Ok(after)
            })()
        };
        let after = match ran {
            Ok(after) => after,
            Err(e) => fail(format_args!("what shaders wrote to the card's memory could not be fetched ({e}, VICTORY_RELAY=1)")),
        };
        let us = waiting.elapsed().as_micros() as u64;
        RELAY_STATS[3].fetch_add(us, Ordering::Relaxed);
        {
            use crate::shadow::CARD_STATS;
            CARD_STATS[3].fetch_add(pieces.len() as u64, Ordering::Relaxed);
            CARD_STATS[4].fetch_add(total, Ordering::Relaxed);
            CARD_STATS[5].fetch_add(1, Ordering::Relaxed);
            CARD_STATS[6].fetch_add(us, Ordering::Relaxed);
        }
        let mut title = Vec::new();
        let mut written = 0;
        for (shadow, lo, hi, at, exact_only) in &pieces {
            // SAFETY: the mapping of the fetched bytes, `total` of them;
            // the copy into it has run.
            let gpu = unsafe { std::slice::from_raw_parts((data + *at as usize) as *const u8, hi - lo) };
            if *exact_only {
                crate::gpu_write::EXACT_STATS[0].fetch_add(gpu.len() as u64, Ordering::Relaxed);
            }
            let merged = shadow.card_merge_relay(*lo, gpu, after, &mut title, writes_of(shadow.id()), *exact_only);
            shadow.walls_merged(gpu.len(), merged);
            written += merged;
        }
        COPY_BACK[1].fetch_add(written as u64, Ordering::Relaxed);
        // Sends up to `after` are of no use to any later merge (with the
        // gather, up to the last flight landed: see above).
        crate::shadow::relay_fetched(landed.unwrap_or(after));
    }

    /// [`relay`], on the thread that lands flights: `items` are the first
    /// things of the line, flights the card has run and what follows them.
    /// What their shaders wrote goes into title memory (copies in the
    /// card's memory first, then the others, each byte once whichever
    /// flights declared it); then every flight's ranges are done with;
    /// then, in the line's order, each flight's read-backs, its
    /// bottom-of-pipe writes and the fence signals behind it. Title memory
    /// is complete before the title is told anything.
    fn relay_land(&self, items: Vec<Late>, fetch: &mut Option<RelayFetch>) {
        let landing = std::time::Instant::now();
        #[cfg(feature = "diagnostics")]
        order_check(&items);
        {
            let flights: Vec<&Flight> = items
                .iter()
                .filter_map(|l| match l {
                    Late::Run(flight) => Some(flight),
                    _ => None,
                })
                .collect();
            if !flights.is_empty() {
                // SAFETY: a plain query.
                if unsafe { self.device.GetDeviceRemovedReason() }.is_err() {
                    let runs: Vec<&HostList> = flights.iter().flat_map(|f| f.order.iter().map(|&i| f.lists[i].host())).collect();
                    fail(format_args!(
                        "host GPU device removed after {} submissions sent ahead (VICTORY_RELAY=1) of {} lists{}{}",
                        flights.len(),
                        runs.len(),
                        self.removal_data(&runs),
                        last_notes(&runs)
                    ));
                }
                fill_ahead::landing(flights.iter().map(|f| f.number).min().unwrap_or(0));
                let plans: Vec<&CardPlan> = flights.iter().filter_map(|f| f.card.as_ref()).collect();
                let behind = flights.iter().map(|f| f.fence).max().unwrap_or(0);
                self.relay_card_back(&plans, behind, fetch);
                let mut back: Vec<Declared> = Vec::new();
                for flight in &flights {
                    for (shadow, ranges) in &flight.back {
                        match back.iter_mut().find(|(s, _)| std::sync::Arc::ptr_eq(s, shadow)) {
                            Some((_, all)) => {
                                for range in ranges {
                                    if !all.contains(range) {
                                        all.push(*range);
                                    }
                                }
                            }
                            None => back.push((shadow.clone(), ranges.clone())),
                        }
                    }
                }
                relay_hand_back(&back);
                // Only now, and flight by flight: a range another flight
                // in the air declared too stays closed to refreshes.
                for flight in &flights {
                    for (shadow, ranges) in &flight.back {
                        shadow.copy_back_done(ranges);
                    }
                }
                COPY_BACK[0].fetch_add(landing.elapsed().as_micros() as u64, Ordering::Relaxed);
                RELAY_STATS[0].fetch_add(1, Ordering::Relaxed);
                RELAY_STATS[1].fetch_add(flights.len() as u64, Ordering::Relaxed);
            }
        }
        // In the order given: what tells the title the card is done.
        let mut last = 0;
        let mut landed = Vec::new();
        for item in items {
            match item {
                Late::Run(flight) => {
                    last = flight.number;
                    for &i in &flight.order {
                        read_backs(flight.lists[i].host());
                    }
                    if let Some(card) = flight.card {
                        self.card_done(card);
                    }
                    landed.push((flight.lists, flight.order));
                }
                Late::Write(at, what, bytes) => what.write(at as *mut u8, bytes),
                Late::Signal(fence, value) => crate::fence::set(fence as crate::object::This, value),
            }
        }
        if last > 0 {
            FINISHED.store(last, Ordering::Release);
            bury(last);
        }
        self.log_messages();
        fill_ahead::landing(0);
        RELAY_STATS[4].fetch_add(landing.elapsed().as_micros() as u64, Ordering::Relaxed);
        {
            let mut line = line();
            let Line {
                line: items,
                written,
                owners,
                copied,
                lists,
                settling,
                poke,
                landed: kept,
                in_hand,
                landing,
                ..
            } = &mut *line;
            kept.extend(landed);
            in_hand.clear();
            landing.clear();
            // What is still in the air, from the flights that are.
            *lists = 0;
            let mut still = Vec::new();
            let mut still_copied = Vec::new();
            for item in items.iter() {
                if let Late::Run(flight) = item {
                    *lists += flight.order.len().max(1);
                    still.extend(owners_of(&flight.back));
                    still_copied.extend(flight.copied.iter().copied());
                }
            }
            (*owners, *written) = rebuild_owners(still);
            *copied = rebuild_copied(still_copied);
            *settling = false;
            // The landed lists are reset, and what queues hold looked at,
            // by the helper thread (they take locks a waiter may hold).
            *poke = true;
            #[cfg(feature = "diagnostics")]
            owners_checked(&line);
        }
        LANDINGS.fetch_add(1, Ordering::Relaxed);
        LINE_MOVED.notify_all();
        LINE_LANDED.notify_all();
    }

    /// After a submission ran, for copies in the card's memory: the pieces
    /// of the declared ranges that the compare found differing (all of a
    /// range it did not compare) are fetched, with one more wait for the
    /// card, and what shaders wrote in them goes into title memory.
    /// `submitted` is the last value signalled on the fence. `seen` holds
    /// the pieces fetched already since the card was last waited for
    /// (several submissions settled together name the same ones).
    fn card_back(
        &self,
        plan: &CardPlan,
        submitted: &mut u64,
        seen: &mut std::collections::HashSet<(usize, usize, usize)>,
    ) {
        if plan.ranges.is_empty() {
            return;
        }
        let mut work = CARD_WORK.lock().unwrap_or_else(|e| e.into_inner());
        let Some(work) = work.as_mut() else {
            return;
        };
        // SAFETY: the mapping of the results, which the compare (it has
        // run) wrote.
        let differs = unsafe { std::slice::from_raw_parts(work.differs.1 as *const u32, (work.differs.2 / 4) as usize) };
        // SAFETY: as `differs`, the wide compare's flags (as many), with
        // `card_hash_check`.
        let dwords = (work.differs.2 / 4) as usize;
        let wide = work.wide.as_ref().map(|w| unsafe { std::slice::from_raw_parts(w.2 as *const u32, dwords) });
        // The pieces to fetch: the range, the offsets in its copy, and
        // where the bytes come down.
        let mut pieces: Vec<(usize, usize, usize, u64)> = Vec::new();
        // Pieces the check list gathered (`card_gather`): the range, the
        // offsets, and where their bytes are in PC memory.
        let mut gathered: Vec<(usize, usize, usize, usize)> = Vec::new();
        let ranks = gather_ranks(plan, differs);
        if let Some((site, copied)) = plan.gather_local {
            // Every flagged result has a rank, whatever was copied.
            let flagged = ranks.iter().filter(|&&r| r != u32::MAX).count() as u32;
            gather_landed(&mut GATHER_SIZES.lock().unwrap_or_else(|e| e.into_inner()), site, flagged, copied, true);
        }
        let mut total = 0u64;
        for (i, r) in plan.ranges.iter().enumerate() {
            for p in 0..r.span.pieces {
                if r.compared && differs[(r.at + p) as usize] == 0 {
                    continue;
                }
                let (lo, hi) = r.shadow.card_piece(&r.span, p);
                if lo < hi && seen.insert((std::sync::Arc::as_ptr(&r.shadow) as usize, lo, hi)) {
                    match (gather_slot(plan, &ranks, r, p), &plan.gathered) {
                        (Some(slot), Some((_, data))) => {
                            let slot_at = slot as usize * victory_shader::emit::ours::CARD_GATHER_SLOT as usize;
                            let at = data + slot_at + gather_offset(r.span.first + p, r.span.skew, lo);
                            gathered.push((i, lo, hi, at));
                        }
                        _ => {
                            GATHERED[if r.compared { 3 } else { 2 }].fetch_add(1, Ordering::Relaxed);
                            if r.compared {
                                GATHERED[gather_miss(plan.gathered.is_some(), true)].fetch_add(1, Ordering::Relaxed);
                            }
                            pieces.push((i, lo, hi, total));
                            total += (hi - lo) as u64;
                        }
                    }
                }
            }
            #[cfg(feature = "diagnostics")]
            card_declared_of(r, differs);
            crate::shadow::CARD_STATS[2].fetch_add(u64::from(r.span.pieces), Ordering::Relaxed);
        }
        if let Some(wide) = wide {
            card_hash_check_of(&plan.ranges, differs, wide);
        }
        let mut written = vec![0usize; plan.ranges.len()];
        if !gathered.is_empty() {
            GATHERED[0].fetch_add(gathered.len() as u64, Ordering::Relaxed);
            GATHERED[1].fetch_add(gathered.iter().map(|g| (g.2 - g.1) as u64).sum::<u64>(), Ordering::Relaxed);
            let mut title = Vec::new();
            for &(i, lo, hi, at) in &gathered {
                // SAFETY: the mapping of the gather buffer, inside the
                // piece's slot; the submission (and its check list) has run.
                let gpu = unsafe { std::slice::from_raw_parts(at as *const u8, hi - lo) };
                written[i] += plan.ranges[i].shadow.card_merge(lo, gpu, &mut title);
            }
        }
        if !pieces.is_empty() {
            if work.fetched.as_ref().is_none_or(|f| f.2 < total) {
                let size = total.next_multiple_of(16 << 20);
                work.fetched = self.shared_buffer(size).map(|(buffer, data)| (buffer, data as usize, size));
            }
            let Some((fetched, data, _)) = &work.fetched else {
                fail(format_args!("no memory to fetch what shaders wrote to the card's memory ({total} bytes)"));
            };
            let waiting = std::time::Instant::now();
            let (allocator, list) = &work.fetch;
            // SAFETY: the list's last run was waited for; live buffers; the
            // fence and event are ours, under the submission lock.
            let ran = unsafe {
                (|| -> windows::core::Result<()> {
                    allocator.Reset()?;
                    list.Reset(allocator, None)?;
                    for &(i, lo, hi, at) in &pieces {
                        list.CopyBufferRegion(fetched, at, &plan.ranges[i].shadow.buffer, lo as u64, (hi - lo) as u64);
                    }
                    list.Close()?;
                    self.send(&[Some(list.cast()?)], crate::card_stamp::What::one(crate::card_stamp::FETCH), &[]);
                    self.card_sent();
                    *submitted += 1;
                    self.queue.Signal(&self.fence, *submitted)?;
                    SIGNALLED.fetch_max(*submitted, Ordering::Relaxed);
                    #[cfg(feature = "diagnostics")]
                    crate::launches::sent_ours(*submitted, "a fetch of card pieces (copies only)", || self.completed_or_seen());
                    let was_working = working(false);
                    let _noted =
                        crate::stall::begin("the card to run a fetch of card pieces (host fence value)", *submitted);
                    wait_on(&self.fence, *submitted, self.event)?;
                    stood(waiting);
                    working(was_working);
                    Ok(())
                })()
            };
            if let Err(e) = ran {
                fail(format_args!("what shaders wrote to the card's memory could not be fetched ({e})"));
            }
            {
                use crate::shadow::CARD_STATS;
                CARD_STATS[3].fetch_add(pieces.len() as u64, Ordering::Relaxed);
                CARD_STATS[4].fetch_add(total, Ordering::Relaxed);
                CARD_STATS[5].fetch_add(1, Ordering::Relaxed);
                CARD_STATS[6].fetch_add(waiting.elapsed().as_micros() as u64, Ordering::Relaxed);
            }
            if wide_merge() && pieces.len() >= 8 {
                // The pieces are apart from one another (each its own bytes
                // of its copy and of title memory): several at a time.
                let fetched = *data;
                let counts: std::sync::Arc<Vec<std::sync::atomic::AtomicUsize>> =
                    std::sync::Arc::new((0..plan.ranges.len()).map(|_| std::sync::atomic::AtomicUsize::new(0)).collect());
                let each = pieces.len().div_ceil(8);
                let jobs: Vec<Box<dyn FnOnce() + Send>> = pieces
                    .chunks(each)
                    .map(|chunk| {
                        let chunk: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize, usize, u64)> =
                            chunk.iter().map(|&(i, lo, hi, at)| (plan.ranges[i].shadow.clone(), i, lo, hi, at)).collect();
                        let counts = counts.clone();
                        Box::new(move || {
                            let mut title = Vec::new();
                            for (shadow, i, lo, hi, at) in chunk {
                                // SAFETY: the mapping of the fetched bytes;
                                // the copy into it has run, and the caller
                                // waits for this job.
                                let gpu = unsafe { std::slice::from_raw_parts((fetched + at as usize) as *const u8, hi - lo) };
                                let merged = shadow.card_merge(lo, gpu, &mut title);
                                shadow.walls_merged(gpu.len(), merged);
                                counts[i].fetch_add(merged, Ordering::Relaxed);
                            }
                        }) as Box<dyn FnOnce() + Send>
                    })
                    .collect();
                crate::shadow::wide_run(jobs);
                for (written, count) in written.iter_mut().zip(counts.iter()) {
                    *written += count.load(Ordering::Relaxed);
                }
            } else {
                let mut title = Vec::new();
                for &(i, lo, hi, at) in &pieces {
                    // SAFETY: the mapping of the fetched bytes, `total` of
                    // them; the copy into it has run.
                    let gpu = unsafe { std::slice::from_raw_parts((*data + at as usize) as *const u8, hi - lo) };
                    let merged = plan.ranges[i].shadow.card_merge(lo, gpu, &mut title);
                    plan.ranges[i].shadow.walls_merged(gpu.len(), merged);
                    written[i] += merged;
                }
            }
        }
        for (r, written) in plan.ranges.iter().zip(written) {
            COPY_BACK[1].fetch_add(written as u64, Ordering::Relaxed);
            let (from, to) = r.declared;
            #[cfg(feature = "diagnostics")]
            crate::copystat::compared(from, to - from, written);
            let _ = (from, to);
        }
    }

    /// Runs closed lists and waits for them, and with [`late`] for
    /// everything sent to the card before them, which is settled first.
    /// The host submission's number (0: it ran no lists, and none may
    /// have been made).
    pub(crate) fn execute(&self, runs: &[&HostList]) -> u64 {
        let _split = Split::start();
        SUBMITTED_HERE.set(0);
        let _ = self.submit(runs, false, submit_holder(false));
        if runs.is_empty() { 0 } else { SUBMITTED_HERE.get() }
    }

    /// A queue's submission with [`late`]: the host lists `lists`, taken
    /// from the title's, go to the card in `order` and are not waited for.
    /// They join the line of flights and are settled, with the others in
    /// the air, at the next point where what they do can be observed
    /// ([`late`] lists those points); their host lists are reset and kept
    /// for reuse then, as a queue does for the lists it ran. The host
    /// submission's number (0 for none).
    pub(crate) fn execute_late(&self, lists: Vec<crate::list::Detached>, order: Vec<usize>) -> u64 {
        if order.is_empty() {
            crate::list::recycle(lists, &order);
            return 0;
        }
        let _split = Split::start();
        late_threads();
        let sent = {
            let runs: Vec<&HostList> = order.iter().map(|&i| lists[i].host()).collect();
            self.submit(&runs, true, submit_holder(true))
        };
        let Some((mut submitted, sent)) = sent else {
            // (Not reached: a submission sent ahead always comes back.)
            crate::list::recycle(lists, &order);
            return 0;
        };
        let number = sent.number;
        let told = !sent.writes.is_empty();
        let most = {
            let mut line = line();
            let Line { line: items, written, owners, copied, lists: flying, target, .. } = &mut *line;
            join_ranges(written, sent.back.iter().flat_map(|(_, ranges)| ranges.iter().copied()));
            owners.extend(owners_of(&sent.back).filter(|o| o.0 < o.1));
            copied.extend(sent.copied.iter().copied().filter(|o| o.0 < o.1));
            *flying += order.len();
            *target = *submitted;
            items.push(Late::Run(Flight {
                number: sent.number,
                fence: *target,
                lists,
                order,
                card: sent.card,
                back: sent.back,
                copied: sent.copied,
            }));
            items.extend(sent.writes.into_iter().map(|(at, what, bytes)| Late::Write(at, what, bytes)));
            let most = *flying >= late_most();
            #[cfg(feature = "diagnostics")]
            owners_checked(&line);
            most
        };
        LATE_STATS[0].fetch_add(1, Ordering::Relaxed);
        RELAY_MOVED.notify_one();
        if told && !late_writes() {
            self.settle(&mut submitted, WHY_WRITES);
        } else if most && relay_exact() {
            // Until there are fewer, not until there are none.
            relay_wait(WHY_MOST, |line| line.lists < late_most());
        } else if most {
            self.settle(&mut submitted, WHY_MOST);
        } else {
            LINE_MOVED.notify_one();
        }
        drop(submitted);
        land();
        number
    }

    /// Sends `list`, a closed list of ours (the present's copy), as a
    /// flight ([`late_free_present`]): not waited for, settled with the
    /// others. The caller keeps the list and does not reset it before the
    /// submission whose number comes back has finished ([`FINISHED`]); 0 if
    /// it ran and was waited for after all.
    fn execute_own(&self, list: &HostList) -> u64 {
        let _split = Split::start();
        late_threads();
        let Some((submitted, sent)) = self.submit(&[list], true, HOLD_PRESENT) else {
            return 0;
        };
        let number = sent.number;
        {
            let mut line = line();
            let Line { line: items, written, owners, copied, lists: flying, target, .. } = &mut *line;
            join_ranges(written, sent.back.iter().flat_map(|(_, ranges)| ranges.iter().copied()));
            owners.extend(owners_of(&sent.back).filter(|o| o.0 < o.1));
            copied.extend(sent.copied.iter().copied().filter(|o| o.0 < o.1));
            *flying += 1;
            *target = *submitted;
            items.push(Late::Run(Flight {
                number,
                fence: *target,
                lists: Vec::new(),
                order: Vec::new(),
                card: sent.card,
                back: sent.back,
                copied: sent.copied,
            }));
            items.extend(sent.writes.into_iter().map(|(at, what, bytes)| Late::Write(at, what, bytes)));
            #[cfg(feature = "diagnostics")]
            owners_checked(&line);
        }
        LATE_STATS[0].fetch_add(1, Ordering::Relaxed);
        LINE_MOVED.notify_one();
        RELAY_MOVED.notify_one();
        drop(submitted);
        number
    }

    /// Settles the flights for title memory changed under their shader
    /// writes: `stale` is the refreshed span found so (a host copy, from,
    /// to); the settle's time goes to `settled`. With [`settle_order`]'s
    /// stale bit it waits only for that copy's flights over the span, and
    /// looks for the next such span of `runs` (`order` holds the
    /// submission's budgets, [`stale_under_flights`]).
    ///
    /// In run so41c every settle left for this was a page with more changed
    /// runs than the submission could still send (the runs cap), in copies
    /// of 8-25 MB whose flights declare all of them and were found writing
    /// none of it in most landings; settling waited for every flight in
    /// the air (11-25 ms a frame).
    fn settle_stale(
        &self,
        submitted: &mut u64,
        mut stale: StaleSpan,
        settled: &mut std::time::Duration,
        runs: &[&HostList],
        order: &mut Option<Order>,
    ) {
        // With the stale bit: only until the flights of the span's copy
        // that declared it have landed (their landing frees the span for
        // the refresh: `copy_back_done` comes before the line's owners are
        // rebuilt), then the next span found so, if any. The same span
        // found again, or a sixteenth one, settles everything as before.
        let targeted = relay_exact() && order_stale() && order.is_some() && merge_under_writes();
        let mut waited: Vec<(u64, usize, usize)> = Vec::new();
        loop {
            #[cfg(feature = "diagnostics")]
            let causes = stale_causes(&stale);
            let settling = std::time::Instant::now();
            let (id, from, to) = (stale.0.id(), stale.1, stale.2);
            let again = waited.contains(&(id, from, to)) || waited.len() >= 16;
            if targeted && !again {
                relay_wait(WHY_STALE, |line| {
                    !line.owners.iter().any(|&(a, e, of)| of == id && a < to && from < e)
                });
                STALE_WAITS[0].fetch_add(1, Ordering::Relaxed);
                // The landings wrote title memory: the spans looked at
                // next ask the kernel, not the submission's one asking
                // (the caller asks again once this is done).
                crate::watch::ask_once_end();
            } else {
                if targeted {
                    STALE_WAITS[1].fetch_add(1, Ordering::Relaxed);
                }
                self.settle(submitted, WHY_STALE);
            }
            *settled += settling.elapsed();
            #[cfg(feature = "diagnostics")]
            crate::copystat::settled_by(true, &causes, (3, (to - from) as u64), settling.elapsed().as_micros() as u64);
            if !targeted || again {
                return;
            }
            waited.push((id, from, to));
            match stale_under_flights(runs, order.as_mut()) {
                Some(next) => stale = next,
                None => return,
            }
        }
    }

    /// `VICTORY_CROSS_COPY=1` (`crate::cross_copy`), before a submission's
    /// refreshes run: its steps, read once. What its own shaders write
    /// through another copy is counted by where the write stands (nothing
    /// is mended there). With flights in the air (`behind`): the parts it
    /// refreshes whose newest declared writer is another copy are looked
    /// at, and those that cannot be mended on the card are waited for
    /// here, so that the refresh takes their bytes from title memory; the
    /// others are left for [`Host::cross_mend`], after the refreshes, and
    /// kept (`CrossSteps::left`). The time waited goes to `settled`.
    fn cross_first(
        &self,
        submitted: &mut u64,
        runs: &[&HostList],
        behind: bool,
        settled: &mut std::time::Duration,
    ) -> CrossSteps {
        let mut steps = cross_steps(runs);
        if !steps.own.is_empty() {
            steps.own_found = crate::cross_copy::own_order(&steps.placed);
            crate::cross_copy::own(&steps.own_found);
        }
        if !behind || steps.refreshed.is_empty() {
            return steps;
        }
        // The landings of a wait uncover no part that cannot be mended
        // but under a newer flight's that landed too (flights land in
        // order); the third look settles everything all the same.
        for round in 0..3 {
            let Some((found, owners, writers)) = cross_found(&steps) else {
                if round == 0 {
                    crate::cross_copy::looked(&[]);
                }
                // (Everything left at the look before has landed.)
                steps.left.clear();
                break;
            };
            if round == 0 {
                crate::cross_copy::looked(&found);
            }
            let waits: Vec<(crate::cross_copy::Crossing, usize)> =
                found.iter().filter_map(|c| cross_decide(c, &steps, &owners, &writers).err().map(|why| (*c, why))).collect();
            // What is left for the mend (what is waited for has landed
            // before the refreshes run).
            steps.left = found.iter().copied().filter(|c| !waits.iter().any(|w| w.0 == *c)).collect();
            if waits.is_empty() {
                break;
            }
            self.cross_wait(submitted, &waits, round == 2, settled);
        }
        steps
    }

    /// `crate::cross_copy`: waits until the flights that write `parts`
    /// through another copy than their reader have landed (everything in
    /// the air with `all`, or without the relay's second stage), counted
    /// by the parts' reasons; the time goes to `settled`.
    fn cross_wait(
        &self,
        submitted: &mut u64,
        parts: &[(crate::cross_copy::Crossing, usize)],
        all: bool,
        settled: &mut std::time::Duration,
    ) {
        let waiting = std::time::Instant::now();
        if all || !relay_exact() {
            self.settle(submitted, WHY_READ);
        } else {
            relay_wait(WHY_READ, |line| {
                !parts.iter().any(|(c, _)| line.owners.iter().any(|&(a, e, of)| of != c.reader && a < c.to && c.from < e))
            });
        }
        // The landings wrote title memory: what is refreshed next asks the
        // kernel, not the submission's one asking.
        crate::watch::ask_once_end();
        let waited = waiting.elapsed();
        crate::cross_copy::waited(parts.iter().map(|p| p.1), waited.as_micros() as u64);
        *settled += waited;
    }

    /// `crate::cross_copy`, after a submission's refreshes and before its
    /// sends: the copies that mend what it refreshed across flights'
    /// writes, for [`Host::card_before`].
    ///
    /// The line is looked at again (flights landed since
    /// [`Host::cross_first`]). What that look left for a mend and crosses
    /// nothing now had its flight land between the two looks, and the
    /// refresh in between read title memory before, while or after the
    /// landing wrote it: those bytes are refreshed again (the landing is
    /// done: the line lets go of a flight's ranges last), which goes up
    /// with the sends. For each part that crosses now, with
    /// `VICTORY_CROSS_COPY=merge` the title's own changes under the
    /// flight's writes go into the WRITER first
    /// (`Shadow::merge_under_writes`: its changed runs go up with this
    /// submission's sends, ahead of the copy). Then what of the part is
    /// still a flight's (`Shadow::pending_within`) is copied. If that is
    /// not all of it, a flight landed meanwhile and title memory holds its
    /// bytes: the reader's part is refreshed again from there, which goes
    /// up with the sends, ahead of the copy of what is left. A part that
    /// cannot be mended after all (a merge that says to settle; a writer
    /// the line does not name) is waited for and refreshed again. A
    /// mended reader forgets the part's pages (`Shadow::forget`): its next
    /// refresh takes them from title memory again.
    fn cross_mend(&self, submitted: &mut u64, steps: &CrossSteps, settled: &mut std::time::Duration) -> Vec<CrossCopy> {
        use crate::cross_copy::Crossing;
        let (found, owners, writers) = cross_found(steps).unwrap_or_default();
        let refresh = |id: u64, from: usize, to: usize| {
            let Some(reader) = steps.readers.get(&id) else {
                return;
            };
            Batch::update(reader, from, to);
            // Where shaders write the part through the reader too, the
            // refresh leaves it alone: the title's changed bytes there
            // (the landing's) go in beside them, where that can be done.
            if reader.writes_pending() {
                let mut runs_left = under_writes_runs();
                let _ = reader.merge_under_writes(from, to - from, &mut runs_left, None);
            }
        };
        let again = |c: &Crossing| refresh(c.reader, c.from, c.to);
        let mut copies = Vec::new();
        let mut waits: Vec<(Crossing, usize)> = Vec::new();
        // Landed between the two looks.
        let gone = crate::cross_copy::landed_since(&steps.left, &found);
        for &(reader, from, to) in &gone {
            refresh(reader, from, to);
        }
        let mut landed = gone.len();
        let mut runs_left = under_writes_runs();
        for c in &found {
            let (reader, writer) = match cross_decide(c, steps, &owners, &writers) {
                Ok(copies) => copies,
                Err(why) => {
                    waits.push((*c, why));
                    continue;
                }
            };
            if crate::cross_copy::merge_first() && writer.merge_under_writes(c.from, c.to - c.from, &mut runs_left, None) {
                waits.push((*c, crate::cross_copy::WHY_MERGE));
                continue;
            }
            let still = writer.pending_within(c.from, c.to);
            if still != [(c.from, c.to)] {
                landed += 1;
                again(c);
            }
            for (from, to) in still {
                // Counted only: where title memory is no longer what the
                // writer took of it, its bytes the shaders did not write
                // are older than those the refresh brought. (The first
                // MiB of a part: the look reads title memory.)
                if let Some(bytes) = writer.title_differs(from, to.min(from + (1 << 20))).filter(|&bytes| bytes > 0) {
                    crate::cross_copy::behind(bytes);
                }
                reader.forget(from, to);
                copies.push(CrossCopy { reader: reader.clone(), writer: writer.clone(), from, to });
            }
        }
        if !waits.is_empty() {
            self.cross_wait(submitted, &waits, false, settled);
            for (c, _) in &waits {
                again(c);
            }
        }
        crate::cross_copy::again(landed);
        crate::cross_copy::mended(copies.len(), copies.iter().map(|c| (c.to - c.from) as u64).sum());
        copies
    }

    /// Takes the submission lock for a holder of kind `kind` (one of the
    /// `HOLD_` places), counting the wait for it ([`lock_line`]).
    fn lock_submission(&self, kind: usize) -> Held<'_> {
        let asked = std::time::Instant::now();
        let guard = self.submitted.lock().unwrap_or_else(|e| e.into_inner());
        let us = asked.elapsed().as_micros() as u64;
        LOCK_WAITED[kind].fetch_add(us, Ordering::Relaxed);
        if kind < HOLD_PRESENT {
            LOCK_BEHIND[LAST_HOLDER.load(Ordering::Relaxed)].fetch_add(us, Ordering::Relaxed);
        }
        SPLIT.with(|s| {
            let mut v = s.get();
            v.lock += us;
            s.set(v);
        });
        Held { guard, kind, since: std::time::Instant::now() }
    }

    /// Waits for the card to run every flight in the air ([`late`]) and
    /// does what they left to do, as [`Host::execute`] does for one
    /// submission after its wait: the pieces their shaders wrote in copies
    /// in the card's memory are fetched and merged (each once), the ranges
    /// they declared in the other copies are compared and copied back
    /// (each byte once, whichever flights declared it), and then, in the
    /// order they were given: their bottom-of-pipe writes and the fence
    /// signals behind them. `submitted` is the submission lock's value;
    /// `why` one of the `WHY_` places. Nothing happens if nothing flies.
    ///
    /// Everything in the air is settled, never the first flights alone:
    /// the merge writes the copies' CPU side, which a flight still on the
    /// card may be writing too.
    fn settle(&self, submitted: &mut u64, why: usize) {
        if !late() {
            return;
        }
        let _settling = Settling::start();
        if relay() {
            // Nothing is settled here: the thread that lands flights does
            // it, in order, and this waits until nothing is in the air and
            // nothing is being landed. Every point that settled before
            // comes here, so each still sees title memory, fences and
            // bottom-of-pipe values as after a settle.
            relay_wait(why, |line| line.line.is_empty() && !line.settling);
            return;
        }
        let was_working = working(true);
        let mut counted = false;
        loop {
            let items = {
                let mut line = line();
                if line.line.is_empty() {
                    line.settling = false;
                    break;
                }
                line.settling = true;
                line.written.clear();
                line.owners.clear();
                line.copied.clear();
                line.lists = 0;
                std::mem::take(&mut line.line)
            };
            let flights = items.iter().filter(|i| matches!(i, Late::Run(_))).count();
            if !counted {
                counted = true;
                LATE_STATS[1].fetch_add(1, Ordering::Relaxed);
                LATE_STATS[why].fetch_add(1, Ordering::Relaxed);
            }
            LATE_STATS[11].fetch_add(flights as u64, Ordering::Relaxed);
            if flights > 0 {
                submitting(2, flights);
                let waiting = std::time::Instant::now();
                // SAFETY: the fence and event are ours, under the
                // submission lock; `submitted` is the last value signalled.
                unsafe {
                    working(false);
                    let _noted =
                        crate::stall::begin("the card to run every flight, to settle (host fence)", *submitted);
                    match wait_on(&self.fence, *submitted, self.event) {
                        Ok(()) => stood(waiting),
                        Err(e) => tracing::warn!(error = %e, "submissions sent ahead not waited for"),
                    }
                    working(true);
                }
                let gpu = waiting.elapsed();
                LATE_STATS[12].fetch_add(gpu.as_micros() as u64, Ordering::Relaxed);
                LATE_WAITED[why.min(10)].fetch_add(gpu.as_micros() as u64, Ordering::Relaxed);
                SUBMISSION_US[1].fetch_add(gpu.as_micros() as u64, Ordering::Relaxed);
                #[cfg(feature = "diagnostics")]
                crate::copystat::card_waited(gpu.as_micros() as u64, || {
                    format!("{flights} submissions sent ahead, settled together")
                });
                // SAFETY: a plain query.
                if unsafe { self.device.GetDeviceRemovedReason() }.is_err() {
                    let runs: Vec<&HostList> = items
                        .iter()
                        .filter_map(|i| match i {
                            Late::Run(f) => Some(f),
                            _ => None,
                        })
                        .flat_map(|f| f.order.iter().map(|&i| f.lists[i].host()))
                        .collect();
                    fail(format_args!(
                        "host GPU device removed after {flights} submissions sent ahead (VICTORY_LATE_WAIT=1) of {} lists{}{}",
                        runs.len(),
                        self.removal_data(&runs),
                        last_notes(&runs)
                    ));
                }
                submitting(3, flights);
                let copying = std::time::Instant::now();
                let mut seen = std::collections::HashSet::new();
                let mut back: Vec<Declared> = Vec::new();
                for item in &items {
                    let Late::Run(flight) = item else {
                        continue;
                    };
                    if let Some(card) = &flight.card {
                        self.card_back(card, submitted, &mut seen);
                    }
                    for (shadow, ranges) in &flight.back {
                        match back.iter_mut().find(|(s, _)| std::sync::Arc::ptr_eq(s, shadow)) {
                            Some((_, all)) => {
                                for range in ranges {
                                    if !all.contains(range) {
                                        all.push(*range);
                                    }
                                }
                            }
                            None => back.push((shadow.clone(), ranges.clone())),
                        }
                    }
                }
                hand_back(&back);
                COPY_BACK[0].fetch_add(copying.elapsed().as_micros() as u64, Ordering::Relaxed);
            }
            // In the order given: what tells the title the card is done.
            let mut last = 0;
            let mut landed = Vec::new();
            for item in items {
                match item {
                    Late::Run(flight) => {
                        last = flight.number;
                        for &i in &flight.order {
                            read_backs(flight.lists[i].host());
                        }
                        if let Some(card) = flight.card {
                            self.card_done(card);
                        }
                        landed.push((flight.lists, flight.order));
                    }
                    Late::Write(at, what, bytes) => what.write(at as *mut u8, bytes),
                    Late::Signal(fence, value) => crate::fence::set(fence as crate::object::This, value),
                }
            }
            if last > 0 {
                FINISHED.store(last, Ordering::Release);
                bury(last);
            }
            LANDINGS.fetch_add(1, Ordering::Relaxed);
            line().landed.extend(landed);
        }
        if counted {
            self.log_messages();
            submitting(0, 0);
            // What was settled may be what a queue stands at, and the
            // caller may not be one that looks (a read-back, a present).
            if why != WHY_CARD_DONE {
                line().poke = true;
                LINE_MOVED.notify_one();
            }
        }
        working(was_working);
    }

    /// [`Host::execute`], or with `late` the first half of
    /// [`Host::execute_late`]: the lists are prepared and sent, and what is
    /// to be done once they have run comes back with the submission lock
    /// still held.
    fn submit<'a>(&'a self, runs: &[&HostList], late: bool, holder: usize) -> Option<(Held<'a>, Sent)> {
        ending_guard(victory_loader::ending::Site::Submit);
        // Nothing goes to the card while the pause file is there, whoever
        // submits (`crate::queue::hold_while_asked`).
        crate::queue::hold_while_asked(crate::queue::PauseSite::Submit);
        stall_watch_start();
        loss_watch_start();
        #[cfg(feature = "diagnostics")]
        let called = std::time::Instant::now();
        #[cfg(feature = "diagnostics")]
        crate::copystat::submission_begins();
        // One submission at a time from preparation to copy-back: snapshots
        // and the ranges shaders write are per host copy, not per submission.
        let noted = crate::stall::begin("the submission lock, to prepare a submission; lists", runs.len() as u64);
        let mut submitted = self.lock_submission(holder);
        #[cfg(feature = "diagnostics")]
        let locked = std::time::Instant::now();
        // Diagnostics: the race check's fence reading from before this
        // submission refreshes or settles anything (`crate::title_race`).
        #[cfg(feature = "diagnostics")]
        if crate::title_race::sends_on() {
            // SAFETY: a plain query.
            crate::title_race::preparing(unsafe { self.fence.GetCompletedValue() });
        }
        drop(noted);
        let was_working = working(true);
        submitting(1, runs.len());
        // With `order_card_copies`: what doing its title buffer copies on
        // the card takes (`late_blocked`), for `Order`.
        let mut cands: Vec<CopyCand> = Vec::new();
        // Flights in the air ([`late`]): a submission that is waited for
        // settles them first, one sent ahead only if preparing it reads
        // what they write.
        if !late {
            self.settle(&mut submitted, WHY_SYNC);
        } else if let Some((why, reads)) = late_blocked(runs, &mut cands) {
            // Which declared ranges of the flights made it wait (diagnostics).
            #[cfg(feature = "diagnostics")]
            let causes = (why == WHY_READ).then(|| read_causes(runs));
            #[cfg(feature = "diagnostics")]
            let settling = std::time::Instant::now();
            if relay_exact() && why == WHY_READ {
                // Only until the flights that may write what is read have
                // landed: their copy-back's end, not the card's other work.
                relay_wait(why, |line| {
                    blocked_reads(&line.written, &line.owners, &line.copied, || reads.iter().copied(), false).is_none()
                });
            } else {
                self.settle(&mut submitted, why);
            }
            #[cfg(feature = "diagnostics")]
            if let Some((causes, read)) = causes {
                crate::copystat::settled_by(false, &causes, read, settling.elapsed().as_micros() as u64);
            }
        }
        #[cfg(feature = "diagnostics")]
        let settled_first = locked.elapsed();
        let behind = late && flying();
        // Before this submission counts as started: what the sweep lets go
        // of is named by no list, and nothing runs now (behind flights the
        // sweep waits for a submission that finds none in the air: there is
        // one at every present).
        static SWEPT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        bury_overdue();
        if !behind {
            sweep();
            SWEPT.store(now_ms(), Ordering::Relaxed);
        } else if late_free_present() && now_ms() > SWEPT.load(Ordering::Relaxed) + 1500 {
            // With the present sent ahead nothing else brings a moment
            // with nothing in the air: one is made for the sweep.
            self.settle(&mut submitted, WHY_SYNC);
            sweep();
            SWEPT.store(now_ms(), Ordering::Relaxed);
        }
        // A submission of no host lists (every title list of it empty, or
        // none ours) runs nothing: with the flights settled above it is
        // done. It went to the card as no lists, a signal and a wait.
        if runs.is_empty() && !late && skip_empty() {
            #[cfg(feature = "diagnostics")]
            {
                crate::copystat::add(crate::copystat::C::EmptySubmissions, 1);
                crate::copystat::submission_ends(before_preparing(called, locked, settled_first, std::time::Instant::now()));
            }
            submitting(0, 0);
            if relay() {
                crate::shadow::relay_fetched(*QUEUE_ORDER.lock().unwrap_or_else(|e| e.into_inner()));
            }
            working(was_working);
            return None;
        }
        let behind = late && flying();
        // The slots that waited for a texture's host copy, before the
        // lists that may read them run.
        crate::descriptor::make_waiting();
        let this_submission = STARTED.fetch_add(1, Ordering::AcqRel) + 1;
        // Its number for [`Host::execute`] on this thread.
        SUBMITTED_HERE.set(this_submission);
        #[cfg(feature = "diagnostics")]
        crate::capture::host_submission(this_submission, runs);
        // Diagnostics: its bottom-of-pipe writes, kept, and the waits they
        // meet of queues whose work went to the card before them
        // (`crate::wait_order`).
        #[cfg(feature = "diagnostics")]
        for l in runs {
            crate::wait_order::wrote(this_submission, l.deferred().writes.iter());
        }
        // The ranges shaders write are counted for it (with the relay).
        crate::shadow::preparing(this_submission);
        // `VICTORY_TEXTURE_STANDIN`: the stand-ins made since the last
        // submission are filled ahead of its lists; those whose fill has run
        // ahead of every list that may read their slots are shown now. A
        // submission of no lists (sent late) leaves them for the next: its
        // list would go nowhere and its shows be applied unfilled.
        let mut standins = if runs.is_empty() { None } else { crate::standin::flush(this_submission) };
        if crate::standin::on() {
            crate::descriptor::standin_show_all(crate::standin::ready_shows(), crate::frame::current());
        }
        let started = std::time::Instant::now();
        #[cfg(feature = "diagnostics")]
        let lock = before_preparing(called, locked, settled_first, started);
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::Submissions, 1);
        let mut lists: Vec<Option<ID3D12CommandList>> = Vec::with_capacity(2 * runs.len());
        // Where each run's lists start in `lists`.
        let mut firsts = Vec::with_capacity(runs.len());
        let mut batch = Batch::default();
        // Of `lists`, the preludes (for card stamps, `crate::card_stamp`).
        let mut preludes = 0;
        // With `VICTORY_CARD_STAMPS=parts`: what each of `lists` is, in the
        // same places (else empty).
        let by_list = crate::card_stamp::parts();
        let mut labels: Vec<crate::card_stamp::Label> = Vec::new();
        let mut label = |l: crate::card_stamp::Label| {
            if by_list {
                labels.push(l);
            }
        };
        // With `settle_order`: the submission's budgets, spent by the stale
        // check below and by its fills.
        let mut order = (settle_order() != 0).then(|| Order::new(runs));
        // The time a settle of flights takes inside this preparing: the
        // wait for the card and the copy-back have their own places on the
        // frame line (run 92 showed them twice, "preparing" 250 ms for 135).
        let mut settled = std::time::Duration::ZERO;
        // `VICTORY_CROSS_COPY=1` (`crate::cross_copy`; unset, nothing):
        // what it refreshes across flights' writes through another copy
        // is looked at; what cannot be mended on the card is waited for
        // here, ahead of the asking and the refreshes.
        let mut cross = crate::cross_copy::on().then(|| self.cross_first(&mut submitted, runs, behind, &mut settled));
        // One write-watch asking for everything the submission refreshes
        // (`VICTORY_ASK_ONCE`): per copy, the span of its refreshed ranges.
        if crate::watch::once() {
            let mut spans: std::collections::HashMap<usize, (usize, usize)> = std::collections::HashMap::new();
            for list in runs {
                for step in &list.deferred().copies {
                    if let Step::Refresh(shadow, address, len) = step
                        && !shadow.unwatched()
                    {
                        let span = spans
                            .entry(std::sync::Arc::as_ptr(shadow) as usize)
                            .or_insert((*address, *address + *len));
                        *span = (span.0.min(*address), span.1.max(*address + *len));
                    }
                }
            }
            let ranges: Vec<(usize, usize)> = spans.into_values().collect();
            crate::watch::ask_once(&ranges);
            // Behind flights: the title wrote memory that a flight's shaders
            // may write too, and this submission refreshes it. The flights
            // are settled, and the asking made again: the copy-back wrote
            // title memory, which other copies of it must see.
            if behind && let Some(stale) = stale_under_flights(runs, order.as_mut()) {
                self.settle_stale(&mut submitted, stale, &mut settled, runs, &mut order);
                crate::watch::ask_once(&ranges);
            }
        } else if behind && let Some(stale) = stale_under_flights(runs, order.as_mut()) {
            self.settle_stale(&mut submitted, stale, &mut settled, runs, &mut order);
        }
        if let Some(order) = order.as_mut() {
            order.cand = std::mem::take(&mut cands);
        }
        batch.order = order;
        // Diagnostics, counting only: the refreshes that cross a flight's
        // writes through another copy, where a mend of them would stand
        // (`crate::crossing`; the mechanism is mandy's `host/cross.rs`).
        #[cfg(feature = "diagnostics")]
        count_crossings(runs);
        // `VICTORY_UPLOADS_AHEAD`: planned before any list of this
        // submission commits its copies (they run after the uploads).
        let mut ahead = if crate::texture::uploads_ahead() { self.uploads_ahead(runs) } else { None };
        #[cfg(feature = "diagnostics")]
        let mut watched_sent = Vec::new();
        for (i, list) in runs.iter().enumerate() {
            list.run_deferred(&mut batch);
            #[cfg(feature = "diagnostics")]
            if crate::ped_watch::on() {
                watch_ped_submitted(runs, i, &mut watched_sent);
            }
            firsts.push(lists.len());
            if let Some(standins) = standins.take() {
                lists.push(Some(standins));
                label(crate::card_stamp::Label::StandIn);
            }
            if let Some(ahead) = ahead.take() {
                lists.push(Some(ahead));
                label(crate::card_stamp::Label::Upload);
            }
            // A list named twice in one submission: its own prelude already
            // holds the first run's barriers.
            let again = runs[..i].iter().any(|l| std::ptr::eq(*l, *list));
            if let Some(prelude) = list.prelude(again) {
                lists.push(Some(prelude));
                label(crate::card_stamp::Label::Prelude);
                preludes += 1;
            }
            lists.push(list.list.cast().ok());
            if by_list {
                label(crate::card_stamp::Label::Part((i + 1).min(usize::from(u16::MAX)) as u16, list.first_pipeline()));
            }
            // Its copies run before the lists after it (and its own second
            // run): their preludes leave out the uploads they would undo.
            if crate::filled::on() {
                list.commit_fills();
            }
        }
        #[cfg(feature = "diagnostics")]
        if !watched_sent.is_empty() {
            crate::ped_watch::after(watched_sent);
        }
        {
            #[cfg(feature = "diagnostics")]
            let _timed = PrepTimer::new(PREP_FINAL_FLUSH);
            batch.flush();
        }
        // `VICTORY_PICK_FRESH` (`crate::pick_fresh`, counting only) and
        // diagnostics (`VICTORY_GEO_CHECK`): every list of the submission
        // reads the host copies as they are now (`crate::geo_lag`).
        crate::pick_fresh::submitted();
        // `VICTORY_SLOT_NOW` (`crate::slot_now`): slots made at the title's
        // write that this submission brought up to date no longer wait.
        crate::slot_now::submitted(this_submission);
        #[cfg(feature = "diagnostics")]
        crate::geo_lag::submitted(this_submission);
        crate::watch::ask_once_end();
        // The snapshots of the ranges shaders may write, if they were left
        // for now (`crate::shadow::wide_back`): the refreshes are done, the
        // lists have not gone to the card.
        {
            #[cfg(feature = "diagnostics")]
            let snapshots = std::time::Instant::now();
            crate::shadow::take_snapshots();
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::SnapshotUs, snapshots.elapsed().as_micros() as u64);
        }
        // Copies in the card's memory: what changed on their CPU side goes
        // up ahead of the lists, and a compare of what the shaders may
        // write follows them in the same submission.
        let flown = late && relay();
        if flown && self.card_results_low() {
            let settling = std::time::Instant::now();
            self.settle(&mut submitted, WHY_MOST);
            settled += settling.elapsed();
        }
        let fills = batch.order.as_mut().map(|o| std::mem::take(&mut o.card_fills)).unwrap_or_default();
        let card_copies = batch.order.as_mut().map(|o| std::mem::take(&mut o.card_copies)).unwrap_or_default();
        let extra = batch.order.as_mut().map(|o| std::mem::take(&mut o.extra)).unwrap_or_default();
        // `VICTORY_CROSS_COPY=1`: the copies that mend what was refreshed
        // across flights' writes, recorded behind the sends.
        let (cross, between) = match cross.as_mut() {
            Some(steps) => {
                steps.copied = card_copies.iter().flat_map(CardCopyDone::copied).collect();
                let steps = &*steps;
                // (Also with nothing in the air any more: what was left
                // for a mend before the refreshes landed since.)
                let mending = !steps.left.is_empty() || (late && flying());
                let across = if mending { self.cross_mend(&mut submitted, steps, &mut settled) } else { Vec::new() };
                (across, cross_between(steps))
            }
            None => (Vec::new(), Vec::new()),
        };
        let mut card = self.card_before(runs, flown, &fills, &card_copies, &extra, &cross, &between);
        drop((cross, between));
        // `VICTORY_CROSS_COPY_OWN=1`: each list that mends between lists
        // goes in front of the list it is for (ahead of that list's
        // prelude), and begins a call of its own on the queue: `cuts`, the
        // places in `lists` (none unset: the lists go in one call).
        let mut cuts: Vec<usize> = Vec::new();
        if let Some(card) = card.as_mut() {
            let mut mends = std::mem::take(&mut card.between);
            // The last first: a list put in leaves the places before it.
            mends.sort_by_key(|m| std::cmp::Reverse(m.0));
            for (reading, list) in mends {
                let Some(&at) = firsts.get(reading) else {
                    continue;
                };
                lists.insert(at, Some(list));
                if by_list {
                    labels.insert(at, crate::card_stamp::Label::Mend);
                }
                cuts.iter_mut().for_each(|cut| *cut += 1);
                cuts.push(at);
            }
            cuts.sort_unstable();
        }
        // The card copies' destinations are written by this submission, as
        // its shaders' declared ranges are.
        let copied: Vec<crate::shadow::Owner> = card_copies.iter().flat_map(CardCopyDone::copied).collect();
        drop(card_copies);
        let checks = card.as_ref().is_some_and(|c| c.check.is_some());
        // One check list a submission, last, so in the last of its
        // `ExecuteCommandLists` calls (also with the timing groups and the
        // cuts of `VICTORY_CROSS_COPY_OWN`): two plans' check lists never
        // share a call, which the scratches they share rely on
        // (`VICTORY_CARD_LOCAL_RESULTS`, `card_gather_local`).
        if let Some(check) = card.as_ref().and_then(|c| c.check.clone()) {
            lists.push(Some(check));
            if by_list {
                labels.push(crate::card_stamp::Label::Check);
            }
        }
        let what = crate::card_stamp::What::submission(holder == HOLD_PRESENT, runs.len(), preludes, usize::from(checks));
        let prepared = std::time::Instant::now();
        if late {
            *submitted += 1;
            // SAFETY: closed lists; the fence is ours.
            let signalled = unsafe {
                for (call, labels) in labelled_calls(&lists, &labels, &cuts) {
                    self.send(call, what, labels);
                }
                self.queue.Signal(&self.fence, *submitted)
            };
            SIGNALLED.fetch_max(*submitted, Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            crate::launches::sent(*submitted, runs.iter().map(|l| l.launches.clone()), || self.completed_or_seen());
            self.card_sent();
            if let Err(e) = signalled {
                fail(format_args!("a submission sent ahead could not be followed by a signal ({e})"));
            }
            let back = with_extra(declared_writes(runs), extra);
            let writes = runs.iter().flat_map(|l| l.deferred().writes.clone()).collect();
            SUBMISSION_US[0].fetch_add((prepared - started).saturating_sub(settled).as_micros() as u64, Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            PREP_TOTAL.fetch_add((prepared - started).saturating_sub(settled).as_micros() as u64, Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            crate::replay::submitted(runs.len(), (prepared - started).saturating_sub(settled), None, std::time::Duration::ZERO);
            submitting(0, 0);
            #[cfg(feature = "diagnostics")]
            crate::copystat::submission_ends(lock);
            let sent = Sent {
                number: this_submission,
                card,
                back,
                copied,
                writes,
            };
            working(was_working);
            return Some((submitted, sent));
        }
        // Diagnostics: each list on its own, timed (`VICTORY_GPU_TIMING`).
        // With their labels (`VICTORY_CARD_STAMPS=parts`; else empty).
        #[cfg(feature = "diagnostics")]
        let groups: Vec<(&[Option<ID3D12CommandList>], &[crate::card_stamp::Label])> = if timing() {
            firsts
                .iter()
                .zip(firsts.iter().skip(1).chain([&lists.len()]))
                .map(|(&a, &b)| (&lists[a..b], labels.get(a..b).unwrap_or(&[])))
                .collect()
        } else {
            vec![(&lists[..], &labels[..])]
        };
        #[cfg(not(feature = "diagnostics"))]
        let groups = [(&lists[..], &labels[..])];
        submitting(2, runs.len());
        for (i, &(group, group_labels)) in groups.iter().enumerate() {
            *submitted += 1;
            let started = std::time::Instant::now();
            #[cfg(feature = "diagnostics")]
            if timing() {
                let notes = runs[i].notes.lock().unwrap_or_else(|e| e.into_inner());
                let last: Vec<&String> = notes.iter().rev().take(8).map(|(n, _)| n).collect();
                let pipelines = runs[i].pipelines.lock().unwrap_or_else(|e| e.into_inner());
                stuck::watch(
                    format!("{} commands, pipelines {pipelines:?}, last {last:?}", notes.len()),
                    notes.iter().map(|(n, _)| n.clone()).collect(),
                );
            }
            // In groups (`VICTORY_GPU_TIMING`) each is one of `runs`, its
            // prelude before it and the check after the last.
            let what = if groups.len() > 1 {
                let check = usize::from(checks && i + 1 == groups.len());
                crate::card_stamp::What::submission(holder == HOLD_PRESENT, 1, group.len().saturating_sub(1 + check), check)
            } else {
                what
            };
            // SAFETY: closed lists; the fence and event are ours.
            unsafe {
                // (No cuts in the timing run, whose groups are one list each.)
                for (call, labels) in labelled_calls(group, group_labels, &cuts) {
                    self.send(call, what, labels);
                }
                self.card_sent();
                working(false);
                SIGNALLED.fetch_max(*submitted, Ordering::Relaxed);
                // In groups (`VICTORY_GPU_TIMING`) each is one of `runs`.
                #[cfg(feature = "diagnostics")]
                {
                    let sent = if groups.len() > 1 { runs.get(i..=i).unwrap_or(runs) } else { runs };
                    crate::launches::sent(*submitted, sent.iter().map(|l| l.launches.clone()), || self.completed_or_seen());
                }
                let _noted =
                    crate::stall::begin("the card to run a submission waited for (host fence value)", *submitted);
                let waited = self
                    .queue
                    .Signal(&self.fence, *submitted)
                    .and_then(|()| wait_on(&self.fence, *submitted, self.event));
                match waited {
                    Ok(()) => stood(started),
                    Err(e) => tracing::warn!(error = %e, "host submission not waited for"),
                }
                working(true);
            }
            // With timing on each group is one of `runs` (and the compare
            // of copies in the card's memory, with the last): every
            // command's time on the card goes to the sums by pipeline.
            #[cfg(feature = "diagnostics")]
            if timing() {
                // SAFETY: a plain query.
                let frequency = unsafe { self.queue.GetTimestampFrequency() }.unwrap_or(1);
                for (ms, op) in runs[i].slowest(frequency, usize::MAX) {
                    crate::copystat::command_took(&op, ms);
                }
            }
            // A submission of one list was never named here (`groups.len()
            // > 1` was the test): the two 50 ms lists of the gameplay
            // frame, each a submission of its own, printed nothing.
            #[cfg(feature = "diagnostics")]
            if timing() && started.elapsed() > std::time::Duration::from_millis(50) {
                // SAFETY: a plain query.
                let frequency = unsafe { self.queue.GetTimestampFrequency() }.unwrap_or(1);
                let commands = runs[i].notes.lock().unwrap_or_else(|e| e.into_inner()).len();
                tracing::warn!(ms = started.elapsed().as_millis(), commands, "slow host list");
                for (ms, op) in runs[i].slowest(frequency, 6) {
                    tracing::warn!("slow list command, {ms:.1} ms: {op}");
                }
            }
            #[cfg(feature = "diagnostics")]
            stuck::done();
            let _ = (i, started);
        }
        let _ = &firsts;
        FINISHED.store(this_submission, Ordering::Release);
        bury(this_submission);
        let gpu = prepared.elapsed();
        SUBMISSION_US[0].fetch_add((prepared - started).as_micros() as u64, Ordering::Relaxed);
        SUBMISSION_US[1].fetch_add(gpu.as_micros() as u64, Ordering::Relaxed);
        #[cfg(feature = "diagnostics")]
        PREP_TOTAL.fetch_add((prepared - started).as_micros() as u64, Ordering::Relaxed);
        #[cfg(feature = "diagnostics")]
        crate::copystat::card_waited(gpu.as_micros() as u64, || {
            let pipelines: std::collections::BTreeSet<String> = runs
                .iter()
                .flat_map(|l| l.pipelines.lock().unwrap_or_else(|e| e.into_inner()).clone())
                .collect();
            let text = format!("{} lists, pipelines {pipelines:?}", runs.len());
            text.chars().take(1200).collect()
        });
        // The host resets a device whose submission runs for about 2 s.
        if gpu > std::time::Duration::from_millis(250) {
            let pipelines: std::collections::BTreeSet<String> = runs
                .iter()
                .flat_map(|l| l.pipelines.lock().unwrap_or_else(|e| e.into_inner()).clone())
                .collect();
            tracing::warn!(ms = gpu.as_millis(), lists = runs.len(), ?pipelines, "slow host submission");
        }
        // SAFETY: a plain query.
        if unsafe { self.device.GetDeviceRemovedReason() }.is_err() {
            fail(format_args!(
                "host GPU device removed after a submission of {} lists{}{}",
                runs.len(),
                self.removal_data(runs),
                last_notes(runs)
            ));
        }
        submitting(3, runs.len());
        // What shaders wrote goes back before the bottom-of-pipe writes,
        // which tell the title the GPU is done; each range once per
        // submission, however many dispatches declared it (the world's
        // passes declare the same big ranges dozens of times).
        let copying = std::time::Instant::now();
        // For copies in the card's memory the compare has run there: the
        // pieces that differ are fetched and merged.
        if let Some(card) = &card {
            self.card_back(card, &mut submitted, &mut std::collections::HashSet::new());
        }
        let back = with_extra(declared_writes(runs), extra);
        let _ = copied;
        hand_back(&back);
        if let Some(card) = card {
            self.card_done(card);
        }
        #[cfg(feature = "diagnostics")]
        if !back.is_empty() {
            crate::copystat::add(crate::copystat::C::BackSubmissions, 1);
        }
        // Nothing of this submission goes back to the title: no range of
        // shader writes, no value written when it is done. The wait for
        // such a one is only for order and for what the card still holds.
        #[cfg(feature = "diagnostics")]
        if back.is_empty() && runs.iter().all(|l| l.deferred().writes.is_empty()) {
            use crate::copystat::{C, add};
            add(C::NothingBack, 1);
            add(C::NothingBackUs, gpu.as_micros() as u64);
        }
        COPY_BACK[0].fetch_add(copying.elapsed().as_micros() as u64, Ordering::Relaxed);
        // A replay's timing of each submission (`crate::replay`).
        #[cfg(feature = "diagnostics")]
        crate::replay::submitted(runs.len(), prepared - started, Some(gpu), copying.elapsed());
        for list in runs {
            // Read backs first: a value written at the bottom of the pipe
            // may be what tells the title that they are there.
            read_backs(list);
            for &(at, what, bytes) in &list.deferred().writes {
                what.write(at as *mut u8, bytes);
            }
        }
        self.log_messages();
        submitting(0, 0);
        #[cfg(feature = "diagnostics")]
        crate::copystat::submission_ends(lock);
        // With the relay: nothing is in the air now, so no fetch still to
        // be merged is older than the sends to card copies so far, and
        // their notes can go.
        if relay() {
            crate::shadow::relay_fetched(*QUEUE_ORDER.lock().unwrap_or_else(|e| e.into_inner()));
        }
        working(was_working);
        None
    }

    /// With `VICTORY_D3D12_DRED`: the faulting address and the allocations
    /// it lies in (by the names we give them) or the title memory copy just
    /// below it; for each list that did not finish, the command it stopped
    /// at and what the draws and dispatches in flight there run (or, in
    /// lists that never started, the pipelines they bind).
    fn removal_data(&self, runs: &[&HostList]) -> String {
        let Ok(dred) = self.device.cast::<ID3D12DeviceRemovedExtendedData1>() else {
            return String::new();
        };
        let mut text = String::new();
        let mut fault_va = None;
        // SAFETY: the outputs are the runtime's, valid while the device
        // lives; nodes are walked as linked, histories have their counts.
        unsafe {
            if let Ok(fault) = dred.GetPageFaultAllocationOutput1()
                && fault.PageFaultVA != 0
            {
                let va = fault.PageFaultVA;
                fault_va = Some(va);
                text.push_str(&format!("; page fault at {va:#x}"));
                for (what, head) in [
                    ("inside", fault.pHeadExistingAllocationNode),
                    ("inside freed", fault.pHeadRecentFreedAllocationNode),
                ] {
                    let mut names = Vec::new();
                    let mut node = head;
                    while let Some(n) = node.as_ref()
                        && names.len() < 8
                    {
                        let name = if n.ObjectNameW.is_null() {
                            "unnamed".to_owned()
                        } else {
                            n.ObjectNameW.to_string().unwrap_or_default()
                        };
                        names.push(format!("{name} (type {})", n.AllocationType.0));
                        node = n.pNext;
                    }
                    if !names.is_empty() {
                        text.push_str(&format!("; {what} {names:?}"));
                    }
                }
                text.push_str(&crate::shadow::near(va));
                text.push_str(&crate::descriptor::host::near_heaps(va));
            }
            // The plain output: the extended one (with marker texts) came
            // back without stopped lists on this host.
            let crumbs = match dred.GetAutoBreadcrumbsOutput() {
                Ok(crumbs) => crumbs,
                Err(e) => {
                    text.push_str(&format!("; no breadcrumbs ({e})"));
                    return text;
                }
            };
            // Every list's progress (done/count), in the runtime's order.
            let mut progress = Vec::new();
            let mut node = crumbs.pHeadAutoBreadcrumbNode;
            while let Some(p) = node.as_ref() {
                let done = p.pLastBreadcrumbValue.as_ref().copied().unwrap_or(0);
                let ours = p.pCommandList.as_ref().map(|l| l.as_raw());
                let index = runs.iter().position(|r| Some(r.list.as_raw()) == ours);
                progress.push(format!("{done}/{} {index:?}", p.BreadcrumbCount));
                node = p.pNext;
            }
            text.push_str(&format!("; breadcrumbs (done/count, list) {progress:?}"));
            let mut plain = crumbs.pHeadAutoBreadcrumbNode;
            while let Some(p) = plain.as_ref() {
                let done = p.pLastBreadcrumbValue.as_ref().copied().unwrap_or(0);
                if done < p.BreadcrumbCount && !p.pCommandHistory.is_null() {
                    let history =
                        std::slice::from_raw_parts(p.pCommandHistory, p.BreadcrumbCount as usize);
                    text.push_str(&format!(
                        "; a list stopped at command {done} of {} (op {})",
                        p.BreadcrumbCount, history[done as usize].0
                    ));
                    let list = p.pCommandList.as_ref().map(|l| l.as_raw());
                    let run = runs.iter().find(|r| Some(r.list.as_raw()) == list);
                    // The k-th marker command is the k-th note.
                    #[cfg(feature = "diagnostics")]
                    let markers: Vec<(u32, String)> = run.map_or_else(Vec::new, |r| {
                        let notes = r.notes.lock().unwrap_or_else(|e| e.into_inner());
                        history
                            .iter()
                            .enumerate()
                            .filter(|(_, op)| **op == D3D12_AUTO_BREADCRUMB_OP_SETMARKER)
                            .zip(notes.iter())
                            .map(|((at, _), (note, range))| {
                                let place = fault_va.zip(*range).map(|(va, r)| fault_in(va, r));
                                (at as u32, format!("{note}{}", place.unwrap_or_default()))
                            })
                            .collect()
                    });
                    #[cfg(not(feature = "diagnostics"))]
                    let markers: Vec<(u32, String)> = Vec::new();
                    #[cfg(not(feature = "diagnostics"))]
                    let _ = fault_va;
                    if done > 0 {
                        text.push_str(&in_flight(history, &markers, done as usize));
                    } else if let Some(r) = run {
                        let pipelines = r.pipelines.lock().unwrap_or_else(|e| e.into_inner());
                        text.push_str(&format!(", its pipelines {pipelines:?}"));
                    }
                }
                plain = p.pNext;
            }
        }
        text
    }

    /// Moves the debug layer's messages into our log; returns the first
    /// error among them.
    pub(crate) fn log_messages(&self) -> Option<String> {
        let Some(queue) = &self.messages else {
            return None;
        };
        let mut first_error = None;
        // SAFETY: each message is read into a buffer of the size the queue
        // reports, then the queue is emptied.
        unsafe {
            for i in 0..queue.GetNumStoredMessages() {
                let mut size = 0;
                if queue.GetMessage(i, None, &mut size).is_err() || size == 0 {
                    continue;
                }
                let mut buffer = vec![0u64; size.div_ceil(8)];
                let message = buffer.as_mut_ptr().cast::<D3D12_MESSAGE>();
                if queue.GetMessage(i, Some(message), &mut size).is_ok() {
                    let m = &*message;
                    let text = std::slice::from_raw_parts(m.pDescription, m.DescriptionByteLength);
                    let text = String::from_utf8_lossy(text);
                    let text = text.trim_end_matches('\0');
                    tracing::warn!(id = m.ID.0, severity = m.Severity.0, "D3D12: {text}");
                    if m.Severity.0 <= D3D12_MESSAGE_SEVERITY_ERROR.0 && first_error.is_none() {
                        first_error = Some(text.to_owned());
                    }
                }
            }
            queue.ClearStoredMessages();
        }
        first_error
    }

    /// A host render target view of `resource`, valid until it is recorded.
    pub(crate) fn rtv(
        &self,
        resource: Option<&ID3D12Resource>,
        desc: Option<&D3D12_RENDER_TARGET_VIEW_DESC>,
    ) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        let slot = self.next_rtv.fetch_add(1, Ordering::Relaxed) % RTV_RING;
        // SAFETY: a slot of our heap and a live resource, or none with a
        // description (a typed null view).
        unsafe {
            let mut handle = self.rtvs.GetCPUDescriptorHandleForHeapStart();
            handle.ptr += (slot * self.rtv_size) as usize;
            self.device
                .CreateRenderTargetView(resource, desc.map(|d| d as *const _), handle);
            handle
        }
    }

    /// A host depth view of `resource`, valid until it is recorded.
    pub(crate) fn dsv(
        &self,
        resource: &ID3D12Resource,
        desc: Option<&D3D12_DEPTH_STENCIL_VIEW_DESC>,
    ) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        let slot = self.next_dsv.fetch_add(1, Ordering::Relaxed) % RTV_RING;
        // SAFETY: a slot of our heap and a live resource.
        unsafe {
            let mut handle = self.dsvs.GetCPUDescriptorHandleForHeapStart();
            handle.ptr += (slot * self.dsv_size) as usize;
            self.device
                .CreateDepthStencilView(resource, desc.map(|d| d as *const _), handle);
            handle
        }
    }
}

impl HostList {
    /// The timestamp heap and its read-back buffer (diagnostics, timing on).
    #[cfg(feature = "diagnostics")]
    fn stamps(&self) -> Option<&(ID3D12QueryHeap, ID3D12Resource)> {
        if !timing() {
            return None;
        }
        self.stamps
            .get_or_init(|| {
                let device = &host()?.device;
                let mut heap: Option<ID3D12QueryHeap> = None;
                let mut back: Option<ID3D12Resource> = None;
                let readback = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() };
                let desc = D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                    Width: u64::from(STAMPS) * 8,
                    Height: 1,
                    DepthOrArraySize: 1,
                    MipLevels: 1,
                    SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                    Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                    ..Default::default()
                };
                // SAFETY: plain object creation.
                unsafe {
                    device
                        .CreateQueryHeap(
                            &D3D12_QUERY_HEAP_DESC { Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP, Count: STAMPS, NodeMask: 0 },
                            &mut heap,
                        )
                        .ok()?;
                    device
                        .CreateCommittedResource(
                            &readback,
                            D3D12_HEAP_FLAG_NONE,
                            &desc,
                            D3D12_RESOURCE_STATE_COPY_DEST,
                            None,
                            &mut back,
                        )
                        .ok()?;
                }
                Some((heap?, back?))
            })
            .as_ref()
    }

    /// The noted commands that took longest on the GPU, longest first, as
    /// (milliseconds, text) (diagnostics, timing on, after the list ran).
    #[cfg(feature = "diagnostics")]
    fn slowest(&self, frequency: u64, n: usize) -> Vec<(f64, String)> {
        let notes = self.notes.lock().unwrap_or_else(|e| e.into_inner());
        let (Some((_, back)), count) = (self.stamps(), notes.len().min(STAMPS as usize - 1)) else {
            return Vec::new();
        };
        let mut data = std::ptr::null_mut();
        let range = D3D12_RANGE { Begin: 0, End: (count + 1) * 8 };
        // SAFETY: a read-back buffer the finished list resolved into.
        let stamps: Vec<u64> = unsafe {
            if back.Map(0, Some(&range), Some(&mut data)).is_err() {
                return Vec::new();
            }
            let s = std::slice::from_raw_parts(data.cast::<u64>(), count + 1).to_vec();
            back.Unmap(0, None);
            s
        };
        let mut times: Vec<(f64, String)> = (0..count)
            .map(|i| {
                let ticks = stamps[i + 1].saturating_sub(stamps[i]);
                (ticks as f64 * 1e3 / frequency.max(1) as f64, notes[i].0.chars().take(300).collect())
            })
            .collect();
        times.sort_by(|a, b| b.0.total_cmp(&a.0));
        times.truncate(n);
        times
    }

    /// Has the commands before this point set [`crumb`] to `at` once they
    /// finish.
    #[cfg(feature = "diagnostics")]
    fn write_crumb(&self, at: u32) {
        let list = self.list.cast::<ID3D12GraphicsCommandList2>();
        let (Some((back, _)), Ok(list)) = (crumb(), list) else {
            return;
        };
        // SAFETY: an open list; our read-back buffer, always a copy destination.
        unsafe {
            // Each command runs alone, so the crumb names the one that hangs.
            self.list.ResourceBarrier(&[D3D12_RESOURCE_BARRIER {
                Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
                Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                Anonymous: D3D12_RESOURCE_BARRIER_0 {
                    UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                        pResource: std::mem::ManuallyDrop::new(None),
                    }),
                },
            }]);
            let param = D3D12_WRITEBUFFERIMMEDIATE_PARAMETER {
                Dest: back.GetGPUVirtualAddress(),
                Value: at,
            };
            let mode = D3D12_WRITEBUFFERIMMEDIATE_MODE_MARKER_OUT;
            list.WriteBufferImmediate(1, &param, Some(&mode));
        }
    }

    pub(crate) fn close(&self) {
        // The light tally's copy of what the list left (diagnostics).
        #[cfg(feature = "diagnostics")]
        crate::host_rt_light::list_closing(self);
        // The list's draw statistics or the last sample of its target.
        #[cfg(feature = "diagnostics")]
        crate::draw_probe::list_closing(self);
        #[cfg(feature = "diagnostics")]
        self.dump_pool_at_close();
        self.twins_to_depth();
        self.card_budget_out();
        #[cfg(feature = "diagnostics")]
        if timing() {
            let count = self.notes.lock().unwrap_or_else(|e| e.into_inner()).len() as u32;
            self.write_crumb(count);
        }
        #[cfg(feature = "diagnostics")]
        if let Some((heap, back)) = self.stamps() {
            let count = (self.notes.lock().unwrap_or_else(|e| e.into_inner()).len() as u32).min(STAMPS - 1);
            // SAFETY: an open list, our heap and read-back buffer.
            unsafe {
                self.list.EndQuery(heap, D3D12_QUERY_TYPE_TIMESTAMP, count);
                self.list.ResolveQueryData(heap, D3D12_QUERY_TYPE_TIMESTAMP, 0, count + 1, back, 0);
            }
        }
        // SAFETY: our list.
        if let Err(e) = unsafe { self.list.Close() } {
            fail(format_args!(
                "a host command list did not close ({e}): a command recorded into it was invalid"
            ));
        }
    }

    /// Only after the list's last submission finished (every one is waited
    /// for).
    pub(crate) fn reset(&self) {
        #[cfg(feature = "diagnostics")]
        let started = std::time::Instant::now();
        self._alive.used();
        *self.deferred() = Deferred::default();
        {
            // Every submission of the list has run: the buffers it outgrew
            // go, and with the pool its own too.
            let mut args = self.indirect_args.lock().unwrap_or_else(|e| e.into_inner());
            if indirect_scratch_pool() {
                give_arg_bufs(args.take_all());
            } else {
                args.outgrown.clear();
            }
        }
        self.states.lock().unwrap_or_else(|e| e.into_inner()).clear();
        #[cfg(feature = "diagnostics")]
        let _ = self.draw_probe.lock().unwrap_or_else(|e| e.into_inner()).take();
        self.twins.lock().unwrap_or_else(|e| e.into_inner()).clear();
        self.plane_late.lock().unwrap_or_else(|e| e.into_inner()).clear();
        self.pipelines.lock().unwrap_or_else(|e| e.into_inner()).clear();
        #[cfg(feature = "diagnostics")]
        let _ = self.first_pipeline.lock().unwrap_or_else(|e| e.into_inner()).take();
        #[cfg(feature = "diagnostics")]
        self.notes.lock().unwrap_or_else(|e| e.into_inner()).clear();
        #[cfg(feature = "diagnostics")]
        self.launches.lock().unwrap_or_else(|e| e.into_inner()).reset();
        {
            let mut scratch = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
            (scratch.current, scratch.used) = (0, 0);
            // Every submission of the list has run: nothing reads its
            // scratch memory any more, and the next list to ask takes it.
            if scratch_pool() {
                give_chunks(std::mem::take(&mut scratch.chunks));
            }
        }
        {
            let mut ordered = self.ordered.lock().unwrap_or_else(|e| e.into_inner());
            (ordered.0.current, ordered.0.used) = (0, 0);
            if scratch_pool() {
                give_ordered_chunks(std::mem::take(&mut ordered.0.chunks));
            }
        }
        // SAFETY: the list is not executing.
        let reset = unsafe {
            self.allocator
                .Reset()
                .and_then(|()| self.list.Reset(&self.allocator, None))
        };
        if let Err(e) = reset {
            fail(format_args!("a host command list did not reset ({e})"));
        }
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::ResetNs, started.elapsed().as_nanos() as u64);
    }

    /// Moves a title texture's host copy to `wanted` (a host state) in this
    /// list: the host texture and the state it leaves, if that is a change.
    /// The list's first use of a texture records nothing: its prelude brings
    /// the texture there at submission.
    pub(crate) fn transition(
        &self,
        resource: crate::object::This,
        wanted: u32,
    ) -> Option<(&'static ID3D12Resource, u32)> {
        let texture = crate::resource::host_resource(resource)?;
        let copy = crate::resource::host_copy(resource)?;
        let wanted = legal_state(texture, wanted);
        let mut states = self.states.lock().unwrap_or_else(|e| e.into_inner());
        match states.entry(std::sync::Arc::as_ptr(&copy) as usize) {
            std::collections::hash_map::Entry::Vacant(v) => {
                v.insert((wanted, wanted, copy));
                None
            }
            std::collections::hash_map::Entry::Occupied(mut o) => {
                let before = std::mem::replace(&mut o.get_mut().1, wanted);
                (before != wanted).then_some((texture, before))
            }
        }
    }

    #[cfg(feature = "diagnostics")]
    pub(crate) fn probe_texture_state(&self, copy: &std::sync::Arc<crate::resource::HostTexture>) -> Option<D3D12_RESOURCE_STATES> {
        let states = self.states.lock().unwrap_or_else(|e| e.into_inner());
        let (_, state, _) = states.get(&(std::sync::Arc::as_ptr(copy) as usize))?;
        Some(D3D12_RESOURCE_STATES(*state as i32))
    }

    /// Moves host texture `copy` to `wanted` (a host state) in this list,
    /// as [`HostList::transition`] does a title resource's host copy, and
    /// records the barrier: for textures that are not a title resource's
    /// host copy (colour twins) and for the copies between the two.
    pub(crate) fn settle(&self, copy: &std::sync::Arc<crate::resource::HostTexture>, wanted: u32) {
        let wanted = legal_state(&copy.texture, wanted);
        let mut states = self.states.lock().unwrap_or_else(|e| e.into_inner());
        let before = match states.entry(std::sync::Arc::as_ptr(copy) as usize) {
            std::collections::hash_map::Entry::Vacant(v) => {
                v.insert((wanted, wanted, copy.clone()));
                None
            }
            std::collections::hash_map::Entry::Occupied(mut o) => {
                let before = std::mem::replace(&mut o.get_mut().1, wanted);
                (before != wanted).then_some(before)
            }
        };
        drop(states);
        if let Some(before) = before {
            let barrier = transition(
                &copy.texture,
                D3D12_RESOURCE_STATES(before as i32),
                D3D12_RESOURCE_STATES(wanted as i32),
            );
            // SAFETY: an open list and a live texture.
            unsafe { self.list.ResourceBarrier(&[barrier]) };
        }
    }

    /// A use of title texture `resource` about to be recorded, if it is a
    /// depth texture with a colour twin (false if it is not): of the twin
    /// (`colour`: unordered access) or of the depth texture (depth target,
    /// clear, shader read, copy, resolve), writing it or only reading. The
    /// side used is first brought up to date: by a copy recorded here if
    /// this list wrote the other side since, by the list's prelude if the
    /// list uses the side as it finds it. The twin is left in the
    /// unordered access state; the caller moves the depth texture to the
    /// state its use needs, as for any texture. A twin still ahead when the
    /// list closes is copied then (`twins_to_depth`).
    /// shortcut: every depth target bound for a draw counts as written
    /// (also when the draw only tests), and every unordered access view a
    /// shader names as written; views a shader picks from the heap by a
    /// computed index are not seen here at all.
    pub(crate) fn twin_use(
        &self,
        resource: crate::object::This,
        colour: bool,
        write: bool,
    ) -> bool {
        const UNORDERED_ACCESS: u32 = 0x8;
        // Asked for every texture a draw reads: most have no twin.
        let Some(twin) = crate::resource::twin(resource) else {
            return false;
        };
        let Some(depth) = crate::resource::host_copy(resource) else {
            return false;
        };
        let side = usize::from(colour);
        let mut twins = self.twins.lock().unwrap_or_else(|e| e.into_inner());
        let u = twins
            .entry(std::sync::Arc::as_ptr(&twin) as usize)
            .or_insert_with(|| TwinUse {
                depth: depth.clone(),
                twin: twin.clone(),
                needs: [false; 2],
                behind: [None; 2],
                writing: false,
                late: false,
            });
        let copy = match u.behind[side] {
            Some(behind) => behind,
            None => {
                u.needs[side] = true;
                false
            }
        };
        u.behind[side] = Some(false);
        match (write, colour) {
            // Shaders write the twin when the draw or dispatch runs: what
            // the same one reads of the depth texture is prepared before
            // (`twins_written`).
            (true, true) => u.writing = true,
            (true, false) => u.behind[1] = Some(true),
            (false, _) => {}
        }
        // shortcut: the depth plane's twin is not drawn into the plane
        // here: the pass sets a pipeline and a target of ours, which a list
        // still recording the title's commands cannot take. This use sees
        // the plane as it was; the pass runs when the list closes
        // (`twins_to_depth`). Counted.
        if copy && !colour && twin.plane.is_some() {
            u.late = true;
            crate::resource::PLANES[2].fetch_add(1, Ordering::Relaxed);
            // `VICTORY_PLANE_NOW`: given the plane before the draw or
            // dispatch being prepared runs (`planes_now`).
            self.plane_late
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push(std::sync::Arc::as_ptr(&twin) as usize);
        }
        drop(twins);
        if copy {
            self.twin_copy(&depth, &twin, colour);
        } else if colour {
            self.settle(&twin.colour, UNORDERED_ACCESS);
        }
        // The depth plane's twin is written through unordered access too.
        if colour && let Some(plane) = &twin.plane {
            self.settle(plane, UNORDERED_ACCESS);
        }
        true
    }

    /// The depth planes used before their pass since the last
    /// [`HostList::planes_now`] or [`HostList::forget_plane_late`], as
    /// sizes and formats (for the log).
    pub(crate) fn plane_late_formats(&self) -> Vec<String> {
        let keys = self.plane_late.lock().unwrap_or_else(|e| e.into_inner()).clone();
        let twins = self.twins.lock().unwrap_or_else(|e| e.into_inner());
        keys.iter()
            .filter_map(|k| twins.get(k))
            .map(|u| {
                // SAFETY: a live texture.
                let d = unsafe { u.depth.texture.GetDesc() };
                format!("{}x{}x{} format {}", d.Width, d.Height, d.DepthOrArraySize, d.Format.0)
            })
            .collect()
    }

    /// Those uses forgotten: their planes wait for the list's close.
    pub(crate) fn forget_plane_late(&self) {
        self.plane_late.lock().unwrap_or_else(|e| e.into_inner()).clear();
    }

    /// Whether a use since the last call read a depth plane before its pass.
    pub(crate) fn has_plane_late(&self) -> bool {
        !self.plane_late.lock().unwrap_or_else(|e| e.into_inner()).is_empty()
    }

    /// (`VICTORY_PLANE_NOW=1`) Records now, for the depth planes used before
    /// their pass since the last call, the pass that gives each plane its
    /// twin's contents, which otherwise runs when the list closes. The pass
    /// sets a pipeline, root signature, heap, target, viewport, scissor and
    /// topology of ours: the caller sets the title's state again
    /// (`crate::draw::State::replay`) and binds anew. The number of planes.
    pub(crate) fn planes_now(&self) -> usize {
        let keys = std::mem::take(&mut *self.plane_late.lock().unwrap_or_else(|e| e.into_inner()));
        let mut twins = self.twins.lock().unwrap_or_else(|e| e.into_inner());
        let mut due = Vec::new();
        for k in keys {
            // A plane noted twice is given its pass once.
            if let Some(u) = twins.get_mut(&k)
                && u.late
            {
                // The close's pass is not needed for it any more, unless
                // the list writes the twin again (a later use sets `late`).
                u.late = false;
                due.push((u.depth.clone(), u.twin.clone()));
            }
        }
        drop(twins);
        for (depth, twin) in &due {
            self.pass_plane(depth, twin);
        }
        due.len()
    }

    /// Records the pass that draws the twin of the depth plane of `depth`
    /// into the plane, if `twin` has one, with the moves to the states the
    /// pass needs; the twin is left in the unordered access state. Only
    /// for a list that records nothing of the title's afterwards
    /// (`record_plane_pass`).
    fn pass_plane(
        &self,
        depth: &std::sync::Arc<crate::resource::HostTexture>,
        twin: &crate::resource::Twin,
    ) {
        const UNORDERED_ACCESS: u32 = 0x8;
        const DEPTH_WRITE: u32 = 0x10;
        const PIXEL_SHADER_RESOURCE: u32 = 0x80;
        let Some(plane) = &twin.plane else { return };
        self.settle(depth, DEPTH_WRITE);
        self.settle(plane, PIXEL_SHADER_RESOURCE);
        record_plane_pass(&self.list, &depth.texture, &plane.texture);
        self.settle(plane, UNORDERED_ACCESS);
    }

    /// Records the copy of a depth texture into its colour twin (`colour`)
    /// or of the twin into the depth texture, with the moves to the copy
    /// states. The twin is left in the unordered access state.
    fn twin_copy(
        &self,
        depth: &std::sync::Arc<crate::resource::HostTexture>,
        twin: &crate::resource::Twin,
        colour: bool,
    ) {
        const UNORDERED_ACCESS: u32 = 0x8;
        const COPY_DEST: u32 = 0x400;
        const COPY_SOURCE: u32 = 0x800;
        let (from, to) = if colour {
            (depth, &twin.colour)
        } else {
            (&twin.colour, depth)
        };
        self.settle(from, COPY_SOURCE);
        self.settle(to, COPY_DEST);
        record_twin_copy(&self.list, &depth.texture, twin, colour);
        self.settle(&twin.colour, UNORDERED_ACCESS);
    }

    /// Before the list closes: the depth textures whose twins it wrote last
    /// are given what was written, and left readable by shaders. Shaders
    /// that pick a view from the heap by a computed index are not seen by
    /// `twin_use` and read the depth texture in lists that never name it
    /// (in a captured frame of the title no table names a shadow
    /// map for reading but the pass that fills the next one).
    fn twins_to_depth(&self) {
        const SHADER_RESOURCE: u32 = 0x40 | 0x80;
        let mut twins = self.twins.lock().unwrap_or_else(|e| e.into_inner());
        let written: Vec<_> = twins
            .values_mut()
            .filter(|u| u.behind[0] == Some(true) || u.late)
            .map(|u| {
                // Not copied again if the list copied since the last write
                // and only the depth plane's pass is left.
                let copy = u.behind[0] == Some(true);
                u.behind[0] = Some(false);
                u.late = false;
                (u.depth.clone(), u.twin.clone(), copy)
            })
            .collect();
        drop(twins);
        for (depth, twin, copy) in &written {
            if *copy {
                self.twin_copy(depth, twin, false);
            }
            // Nothing of the title's is recorded after this: the pass may
            // leave its own pipeline and target set.
            self.pass_plane(depth, twin);
            self.settle(depth, SHADER_RESOURCE);
        }
    }

    /// The draw or dispatch just prepared is recorded: the twins it writes
    /// now hold what their depth textures lack.
    pub(crate) fn twins_written(&self) {
        let mut twins = self.twins.lock().unwrap_or_else(|e| e.into_inner());
        for u in twins.values_mut().filter(|u| u.writing) {
            u.writing = false;
            u.behind[0] = Some(true);
        }
    }

    /// At submission: the list that moves each texture this list uses from
    /// its real state to the one the list starts with; the textures' real
    /// states become those the list ends with. For depth textures with a
    /// colour twin it first copies the side the list uses as it finds it
    /// from the other, if a list submitted earlier left it behind.
    /// `again`: the list runs a second time in the same submission, and the
    /// prelude is a list of its own (kept until this one is reset), not the
    /// list's prelude, which the first run still needs (PR #1414).
    fn prelude(&self, again: bool) -> Option<ID3D12CommandList> {
        #[cfg(feature = "diagnostics")]
        let _timed = PrepTimer::new(PREP_PRELUDES);
        const COPY_DEST: u32 = 0x400;
        const COPY_SOURCE: u32 = 0x800;
        let host_state = |state: u32| D3D12_RESOURCE_STATES(state as i32);
        let states = self.states.lock().unwrap_or_else(|e| e.into_inner());
        // The copies (depth texture, twin, whether into the twin); the
        // sides are then as this list leaves them.
        let mut syncs = Vec::new();
        let twins = self.twins.lock().unwrap_or_else(|e| e.into_inner());
        for u in twins.values() {
            let real = u.twin.behind.load(Ordering::Relaxed);
            let mut behind = [real & 1 != 0, real & 2 != 0];
            for side in [0, 1] {
                if u.needs[side] && behind[side] {
                    syncs.push((u.depth.clone(), u.twin.clone(), side == 1));
                    behind = [false; 2];
                }
            }
            let left = [0, 1].map(|side| u.behind[side].unwrap_or(behind[side]));
            let left = u32::from(left[0]) | (u32::from(left[1]) << 1);
            u.twin.behind.store(left, Ordering::Relaxed);
        }
        drop(twins);
        // A copy runs with its textures in the copy states: each moves
        // there from its real state, and from there to the state the list
        // starts with (back to its real state if the list does not use it).
        let mut to_copy = Vec::new();
        let mut barriers = Vec::new();
        let mut copying = std::collections::HashMap::new();
        for (depth, twin, colour) in &syncs {
            let (from, to) = if *colour {
                (depth, &twin.colour)
            } else {
                (&twin.colour, depth)
            };
            for (texture, state) in [(from, COPY_SOURCE), (to, COPY_DEST)] {
                let key = std::sync::Arc::as_ptr(texture) as usize;
                let real = texture.state.load(Ordering::Relaxed);
                copying.insert(key, state);
                if real != state {
                    to_copy.push(transition(
                        &texture.texture,
                        host_state(real),
                        host_state(state),
                    ));
                    if !states.contains_key(&key) {
                        barriers.push(transition(
                            &texture.texture,
                            host_state(state),
                            host_state(real),
                        ));
                    }
                }
            }
        }
        // `VICTORY_GPU_FILLED`: the list's uploads from title memory, less
        // what copies on lists submitted before filled; their textures go
        // to the copy destination state and from there on as the twins'.
        let uploads = {
            let deferred = self.deferred();
            if deferred.uploads_ahead {
                Vec::new()
            } else {
                crate::texture::plan_uploads(&deferred.prelude_uploads, std::ptr::from_ref(self) as usize)
            }
        };
        for (upload, _) in &uploads {
            let key = std::sync::Arc::as_ptr(&upload.copy) as usize;
            if copying.contains_key(&key) {
                continue;
            }
            let real = upload.copy.state.load(Ordering::Relaxed);
            copying.insert(key, COPY_DEST);
            if real != COPY_DEST {
                to_copy.push(transition(&upload.copy.texture, host_state(real), host_state(COPY_DEST)));
                if !states.contains_key(&key) {
                    barriers.push(transition(&upload.copy.texture, host_state(COPY_DEST), host_state(real)));
                }
            }
        }
        barriers.extend(states.iter().filter_map(|(key, (first, last, copy))| {
            let real = copy.state.swap(*last, Ordering::Relaxed);
            let real = copying.get(key).copied().unwrap_or(real);
            (real != *first)
                .then(|| transition(&copy.texture, host_state(real), host_state(*first)))
        }));
        // The records the list's commands read clamped ahead
        // (`HostList::clamp_ahead`).
        // (Cloned: a second run of the list in the submission clamps them
        // again in its own prelude, after the first run's writes.)
        let ahead = self.deferred().ahead.clone();
        let budget = (!ahead.is_empty()).then(|| self.budget()).flatten();
        // The spliced tracer's top levels resolved now (each run of the
        // list in the submission resolves them again, after the lists
        // before it).
        let host_rt_fills = self.deferred().host_rt_fills.clone();
        let host_rt_records = self.deferred().host_rt_records.clone();
        // The clones setting bottom levels aside: taken by the first run's
        // prelude, so no later run of the list has them
        // ([`HostList::host_rt_aside`]).
        let host_rt_asides = if again { Vec::new() } else { std::mem::take(&mut self.deferred().host_rt_asides) };
        if barriers.is_empty()
            && syncs.is_empty()
            && budget.is_none()
            && uploads.is_empty()
            && host_rt_fills.is_empty()
            && host_rt_asides.is_empty()
        {
            return None;
        }
        drop(states);
        let extra = again.then(|| host().and_then(|h| h.make_prelude())).flatten();
        if let Some((allocator, list)) = &extra {
            self.keep(allocator);
            self.keep(list);
        }
        let made = match &extra {
            Some(made) => Some(made),
            None if again => None,
            None => self
                .prelude
                .get_or_init(|| host().and_then(|h| h.make_prelude()))
                .as_ref(),
        };
        let Some((allocator, list)) = made else {
            fail(format_args!("no host list for a state prelude"));
        };
        // SAFETY: the prelude is not executing: a host list is submitted
        // once (taken from the title's list at its submission,
        // `crate::list::detach`; a second run in the same submission has a
        // prelude of its own, `again`) and reset for reuse only once that
        // submission has run (waited for, or with [`late`] its flight
        // landed: `crate::list::recycle`); the textures are live.
        let recorded = unsafe {
            allocator.Reset().and_then(|()| {
                list.Reset(allocator, None)?;
                // First: the list's own steps after this prelude may take
                // the ranges these clones read.
                crate::host_rt::aside_at_submission(list, &host_rt_asides);
                if !to_copy.is_empty() {
                    list.ResourceBarrier(&to_copy);
                }
                for (depth, twin, colour) in &syncs {
                    record_twin_copy(list, &depth.texture, twin, *colour);
                }
                for (upload, subs) in &uploads {
                    crate::texture::record_upload(list, upload, subs);
                }
                if !barriers.is_empty() {
                    list.ResourceBarrier(&barriers);
                }
                if let Some(budget) = budget {
                    let chunks = self.ahead_slots.lock().unwrap_or_else(|e| e.into_inner()).clone();
                    // A list's second run in a submission: its first run's
                    // prelude left them for its draws.
                    let from = if again {
                        D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT
                    } else {
                        D3D12_RESOURCE_STATE_COMMON
                    };
                    crate::indirect::record_ahead(list, budget, &chunks, from, &ahead, &|bytes| self.ahead_table(bytes));
                    // (Run before the list, noted after its launches: x is
                    // the runs of records, one dispatch each or folded.)
                    let runs = ahead.len() as u32;
                    crate::launches::note(self, crate::launches::Kind::Ours("prelude argument clamp, run before the launches above"), 0, [runs, 1, 1]);
                }
                if !host_rt_fills.is_empty() {
                    let (holds, resolved) =
                        crate::host_rt::fill_at_submission(list, &host_rt_fills, &host_rt_records, self.recording());
                    crate::host_rt_probes::resolved(&resolved);
                    // Held until the list is reset.
                    self.defer_host(move || {
                        let _ = &holds;
                    });
                }
                list.Close()
            })
        };
        if let Err(e) = recorded {
            fail(format_args!("a host state prelude did not record ({e})"));
        }
        list.cast().ok()
    }

    /// Notes what the command about to be recorded does, as a marker
    /// command whose text the list keeps (diagnostics, with device-removed
    /// data on): the report pairs the breadcrumbs' marker commands with the
    /// texts in order and names the commands a fault stopped among.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn note_op(&self, what: impl FnOnce() -> String) {
        self.note(what, None);
    }

    /// As [`HostList::note_op`], only in a timing run (`VICTORY_GPU_TIMING`
    /// with device-removed data on): for work of ours recorded before a
    /// title command (the indirect clamp), so the card's time by command
    /// (`crate::copystat::commands_report`) gives it apart instead of
    /// adding it to the command before. Otherwise nothing, not even the
    /// text: the frame captures' operation lists stay as they were.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn note_timed(&self, what: impl FnOnce() -> String) {
        if dred_on() && timing() {
            self.note(what, None);
        }
    }

    /// As [`HostList::note_op`], for a copy that reads the host GPU range
    /// `(address, bytes)`: the report places the faulting address in it.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn note_read(&self, what: impl FnOnce() -> String, range: (u64, u64)) {
        self.note(what, Some(range));
    }

    #[cfg(feature = "diagnostics")]
    fn note(&self, what: impl FnOnce() -> String, range: Option<(u64, u64)>) {
        if !dred_on() {
            crate::capture::host_op(self, what);
            return;
        }
        {
            let started = std::time::Instant::now();
            let at = self.notes.lock().unwrap_or_else(|e| e.into_inner()).len() as u32;
            if let Some((heap, _)) = self.stamps() && at < STAMPS - 1 {
                // SAFETY: an open list and our query heap.
                unsafe { self.list.EndQuery(heap, D3D12_QUERY_TYPE_TIMESTAMP, at) };
            }
            if timing() {
                self.write_crumb(at);
            }
            let what = what();
            crate::capture::host_op(self, || what.clone());
            let text: Vec<u16> = what.encode_utf16().chain([0]).collect();
            const UNICODE: u32 = 0;
            // SAFETY: an open list; the marker is copied when recorded.
            unsafe {
                self.list.SetMarker(UNICODE, Some(text.as_ptr().cast()), 2 * text.len() as u32)
            };
            self.notes
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push((what, range));
            crate::copystat::add(crate::copystat::C::NoteNs, started.elapsed().as_nanos() as u64);
        }
    }

    /// Whether nothing recorded since the list was opened does any work:
    /// no draw or dispatch (the first keeps its pipeline), no copy, clear,
    /// upload or resolve (they defer a step or move a texture's state), no
    /// bottom-of-pipe write. State set on the list does not count.
    pub(crate) fn untouched(&self) -> bool {
        {
            let deferred = self.deferred();
            if !(deferred.copies.is_empty()
                && deferred.uploads.is_empty()
                && deferred.kept.is_empty()
                && deferred.textures.is_empty()
                && deferred.writes.is_empty()
                && deferred.backs.is_empty()
                && deferred.prelude_uploads.is_empty()
                && deferred.gpu_fills.is_empty())
            {
                return false;
            }
        }
        self.states.lock().unwrap_or_else(|e| e.into_inner()).is_empty()
            && self.twins.lock().unwrap_or_else(|e| e.into_inner()).is_empty()
    }

    /// Notes a launch the list records ([`crate::launches`]).
    #[cfg(feature = "diagnostics")]
    pub(crate) fn launch(&self, kind: crate::launches::Kind, pipeline: Option<std::sync::Arc<str>>, groups: [u32; 3]) {
        self.launches.lock().unwrap_or_else(|e| e.into_inner()).push(kind, pipeline, groups);
    }

    /// Notes a pipeline the list binds.
    pub(crate) fn used_pipeline(&self, name: &str) {
        let mut pipelines = self.pipelines.lock().unwrap_or_else(|e| e.into_inner());
        if !pipelines.contains(name) {
            // The first since the reset, kept apart (diagnostics; once a
            // recording).
            #[cfg(feature = "diagnostics")]
            if pipelines.is_empty() {
                *self.first_pipeline.lock().unwrap_or_else(|e| e.into_inner()) = Some(name.into());
            }
            pipelines.insert(name.to_owned());
        }
    }

    /// The first pipeline the list bound since its reset, if any
    /// (diagnostics; none without).
    fn first_pipeline(&self) -> Option<std::sync::Arc<str>> {
        #[cfg(feature = "diagnostics")]
        {
            self.first_pipeline.lock().unwrap_or_else(|e| e.into_inner()).clone()
        }
        #[cfg(not(feature = "diagnostics"))]
        {
            None
        }
    }

    fn deferred(&self) -> std::sync::MutexGuard<'_, Deferred> {
        self.deferred.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// The list's current recording, from its creation or last reset to
    /// its next: no other recording of any host list has the same number,
    /// whichever title list's slot it is in (`crate::host_rt`'s ordering
    /// of structure builds against the dispatches that trace them).
    pub(crate) fn recording(&self) -> u64 {
        self.deferred().recording.0
    }

    /// Copies `len` bytes from `src` to `dst` when the list is submitted.
    pub(crate) fn defer_copy(&self, dst: *mut u8, src: *const u8, len: usize) {
        let mut deferred = self.deferred();
        COPIES_JOINED[0].fetch_add(1, Ordering::Relaxed);
        // A copy that goes on where the one recorded just before it ended,
        // source and destination both: with `join_copies` the two are one
        // step.
        if let Some(Step::Copy(d, s, n)) = deferred.copies.last_mut()
            && continues((*d, *s, *n), (dst as usize, src as usize, len))
        {
            COPIES_JOINED[1].fetch_add(1, Ordering::Relaxed);
            if join_copies() {
                *n += len;
                return;
            }
        }
        deferred
            .copies
            .push(Step::Copy(dst as usize, src as usize, len));
        deferred.refreshed.clear();
        deferred.gpu_written.clear();
        deferred.copy_filled.clear();
    }

    /// Copies `len` bytes of title memory at `src` into the list's upload
    /// memory at `dst` when the list is submitted; `site` is where it was
    /// recorded (a `FILL_` place).
    pub(crate) fn defer_fill(&self, dst: *mut u8, src: *const u8, len: usize, site: u8) {
        self.deferred()
            .copies
            .push(Step::Fill(dst as usize, src as usize, len, site));
    }

    /// As [`HostList::defer_fill`], from a range of `shadow`, a copy in the
    /// card's memory ([`settle_order`]): `dst` maps `buffer` at `offset`
    /// (the list's memory from [`HostList::ordered_scratch`] or
    /// [`HostList::upload_ordered`]), which the card can copy into.
    pub(crate) fn defer_card_fill(
        &self,
        dst: *mut u8,
        buffer: ID3D12Resource,
        offset: u64,
        shadow: &std::sync::Arc<crate::shadow::Shadow>,
        src: usize,
        len: usize,
    ) {
        self.deferred().copies.push(Step::CardFill {
            dst: dst as usize,
            buffer,
            offset,
            shadow: shadow.clone(),
            src,
            len,
        });
    }

    /// With [`order_copy_fills`]: the GPU address and CPU pointer of a
    /// [`Step::CopyFill`] of `[src, src + len)` the list recorded since its
    /// last title copy or step that may write title memory (`Copy`,
    /// `Run`), if there is one. Its step fills what a new one would: the
    /// list's other steps between the two write no title memory, and at
    /// submission a fill reads title memory as of its list's place in the
    /// submission (the lists' steps run in order). A view of the same bytes
    /// reads that memory: one fill a submission instead of one for each
    /// view (one card copy each, ahead of the lists: in run cand1 about
    /// 1,000 views a frame of one 3,424-byte constant buffer).
    pub(crate) fn copy_filled(&self, src: usize, len: usize) -> Option<(u64, usize)> {
        let found = self.deferred().copy_filled.get(&(src, len)).copied();
        if found.is_some() {
            ORDER_COPY_FILLS[CF_SHARED].fetch_add(1, Ordering::Relaxed);
        }
        found
    }

    /// As [`HostList::defer_fill`], into memory the card can copy into
    /// (`dst` maps `buffer` at `offset`, at host GPU address `gpu`, from
    /// [`HostList::ordered_scratch`]): [`Step::CopyFill`].
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn defer_copy_fill(
        &self,
        gpu: u64,
        dst: *mut u8,
        buffer: ID3D12Resource,
        offset: u64,
        src: usize,
        len: usize,
        site: u8,
    ) {
        ORDER_COPY_FILLS[CF_RECORDED].fetch_add(1, Ordering::Relaxed);
        let mut deferred = self.deferred();
        deferred.copy_filled.insert((src, len), (gpu, dst as usize));
        deferred.copies.push(Step::CopyFill {
            dst: dst as usize,
            buffer,
            offset,
            src,
            len,
            site,
        });
    }

    /// Brings `[address, address + len)` of a buffer's host copy up to date
    /// when the list is submitted (once per range until a title copy
    /// intervenes), keeping the copy alive until the list is reset.
    pub(crate) fn defer_refresh(
        &self,
        shadow: &std::sync::Arc<crate::shadow::Shadow>,
        address: usize,
        len: usize,
    ) {
        let mut deferred = self.deferred();
        let key = (std::sync::Arc::as_ptr(shadow) as usize, address, len);
        if deferred.refreshed.insert(key) {
            deferred
                .copies
                .push(Step::Refresh(shadow.clone(), address, len));
        }
    }

    /// Shaders of the list write `[address, address + len)` of a buffer's
    /// host copy: copied back into title memory once the list has run.
    ///
    /// With [`declare_once`] a range is declared once until the list next
    /// writes title memory (a title copy or a step that may write it).
    pub(crate) fn defer_gpu_write(
        &self,
        shadow: &std::sync::Arc<crate::shadow::Shadow>,
        address: usize,
        len: usize,
    ) {
        let mut deferred = self.deferred();
        if declare_once() && !deferred.gpu_written.insert((std::sync::Arc::as_ptr(shadow) as usize, address, len)) {
            DECLARED_ONCE[1].fetch_add(1, Ordering::Relaxed);
            return;
        }
        DECLARED_ONCE[0].fetch_add(1, Ordering::Relaxed);
        deferred.copies.push(Step::GpuWrite(shadow.clone(), address, len));
    }

    pub(crate) fn defer_preskin(&self, dispatch: crate::preskin::Dispatch) {
        self.deferred().preskin.push(dispatch);
    }

    /// The pool window from each copy the list's declarations may write.
    #[cfg(feature = "diagnostics")]
    fn dump_pool_at_close(&self) {
        use crate::capture::{Binding, Snap, pool_window, snapshot_buffers};
        let Some((address, len)) = pool_window() else { return };
        let mut copies = Vec::new();
        for step in &self.deferred().copies {
            if let Step::GpuWrite(copy, start, bytes) = step
                && *bytes > 0
                && (*start as u64) < address + len
                && start.saturating_add(*bytes) as u64 > address
                && copy.offset_in(address).is_some()
                && copy.left(address) >= len
                && !copies.iter().any(|c| std::sync::Arc::ptr_eq(c, copy))
            {
                copies.push(copy.clone());
            }
        }
        if copies.is_empty() {
            return;
        }
        let why = format!("pool at close, recording {}", self.recording());
        let bindings: Vec<_> = copies.into_iter().map(|copy| Binding {
            label: format!("pool{}", copy.id()),
            address,
            len,
            copy: Some(copy),
            filled: false,
            scratch: None,
            card_only: true,
            picked: None,
        }).collect();
        if let Some(line) = snapshot_buffers(self, &bindings, "pool", &why, Snap::Pool) {
            self.note_op(|| line);
        }
    }

    /// A read back: once the list has run, `rows` rows of `row` bytes go
    /// from `buffer` (rows 256-byte pitched, see `PlacedFootprint::host_rows`)
    /// to title memory at `dst`, pitched `pitch`. The buffer lives until
    /// the list is reset.
    pub(crate) fn defer_read_back(&self, buffer: ID3D12Resource, dst: *mut u8, [row, rows, pitch]: [usize; 3]) {
        self.deferred().backs.push((buffer, dst as usize, [row, rows, pitch]));
    }

    /// Stores `what` (`bytes` of it) at `dst` once the list has run.
    pub(crate) fn defer_write(&self, dst: *mut u8, what: crate::queue::Written, bytes: usize) {
        self.deferred().writes.push((dst as usize, what, bytes));
    }

    /// A mapped upload buffer of `size` bytes, alive until the list is
    /// reset.
    ///
    /// shortcut: one buffer per copy; pool them once uploads are frequent.
    pub(crate) fn upload(&self, host: &Host, size: u64) -> Option<(ID3D12Resource, *mut u8)> {
        let (buffer, data) = host.upload_buffer(size)?;
        name(&buffer, || format!("list upload {size:#x}"));
        self.deferred().hold_upload(buffer.clone(), size);
        Some((buffer, data))
    }

    /// `len` bytes of upload memory (256-byte aligned) until the list is
    /// reset: the host GPU address and the CPU pointer.
    pub(crate) fn scratch(&self, len: u64) -> Option<(u64, *mut u8)> {
        let host = host()?;
        let mut s = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
        let len = len.max(1).next_multiple_of(256);
        if len > SCRATCH_CHUNK {
            let (buffer, data) = host.upload_buffer(len)?;
            name(&buffer, || format!("list scratch {len:#x}"));
            // SAFETY: a live buffer.
            let gpu = unsafe { buffer.GetGPUVirtualAddress() };
            self.deferred().hold_upload(buffer, len);
            return Some((gpu, data));
        }
        // The chunk in use while `len` fits in what is left of it, else the
        // next one (a list's first chunk may be a small one).
        while s.current < s.chunks.len() && s.used + len > s.chunks[s.current].1 {
            (s.current, s.used) = (s.current + 1, 0);
        }
        if s.current == s.chunks.len() {
            let size = if scratch_pool() && s.chunks.is_empty() && len <= SCRATCH_FIRST {
                SCRATCH_FIRST
            } else {
                SCRATCH_CHUNK
            };
            let chunk = take_chunk(host, size)?;
            s.chunks.push((chunk, size));
            s.used = 0;
        }
        let (data, gpu) = (s.chunks[s.current].0.data, s.chunks[s.current].0.gpu);
        let at = s.used;
        s.used += len;
        Some((gpu + at, (data + at as usize) as *mut u8))
    }

    /// As [`HostList::scratch`], in memory the card can also copy into
    /// (for [`Step::CardFill`]: `Host::shared_buffer`, the PC's memory):
    /// the host GPU address, the CPU pointer, the buffer and the offset in
    /// it. Chunks of their own, kept apart from the scratch chunks.
    pub(crate) fn ordered_scratch(&self, len: u64) -> Option<(u64, *mut u8, ID3D12Resource, u64)> {
        let host = host()?;
        let len = len.max(1).next_multiple_of(256);
        if len > SCRATCH_CHUNK {
            let (buffer, data) = host.shared_buffer(len)?;
            name(&buffer, || format!("list fill memory {len:#x}"));
            // SAFETY: a live buffer.
            let gpu = unsafe { buffer.GetGPUVirtualAddress() };
            self.deferred().hold_upload(buffer.clone(), len);
            return Some((gpu, data, buffer, 0));
        }
        let mut s = self.ordered.lock().unwrap_or_else(|e| e.into_inner());
        let s = &mut s.0;
        while s.current < s.chunks.len() && s.used + len > s.chunks[s.current].1 {
            (s.current, s.used) = (s.current + 1, 0);
        }
        if s.current == s.chunks.len() {
            let size = if s.chunks.is_empty() && len <= SCRATCH_FIRST { SCRATCH_FIRST } else { SCRATCH_CHUNK };
            let chunk = take_ordered_chunk(host, size)?;
            s.chunks.push((chunk, size));
            s.used = 0;
        }
        let chunk = &s.chunks[s.current].0;
        let at = s.used;
        s.used += len;
        Some((chunk.gpu + at, (chunk.data + at as usize) as *mut u8, chunk.buffer.clone(), at))
    }

    /// As [`HostList::upload`], in memory the card can also copy into
    /// (`Host::shared_buffer`), for [`Step::CardFill`].
    pub(crate) fn upload_ordered(&self, host: &Host, size: u64) -> Option<(ID3D12Resource, *mut u8)> {
        let (buffer, data) = host.shared_buffer(size)?;
        name(&buffer, || format!("list fill upload {size:#x}"));
        self.deferred().hold_upload(buffer.clone(), size);
        Some((buffer, data))
    }

    /// The bytes of scratch chunks the list holds now (after a reset:
    /// none while lists share their chunks).
    pub(crate) fn scratch_kept(&self) -> u64 {
        let scratch = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
        scratch.chunks.iter().map(|c| c.1).sum()
    }

    /// The host address of the list's indirect-work budget, zeroed at each
    /// submission of the list from the first use after a reset on.
    pub(crate) fn budget(&self) -> Option<u64> {
        let (buffer, data) = self
            .budget
            .get_or_init(|| {
                let (b, d) = host()?.shared_buffer(256)?;
                Some((b, d as usize))
            })
            .as_ref()?;
        let card = self.card_budget.get_or_init(|| self.make_card_budget()).as_ref();
        let mut deferred = self.deferred();
        if !deferred.budget_zeroed {
            deferred.budget_zeroed = true;
            let at = *data;
            // SAFETY: the list's own mapped words, written before it runs.
            // The words hold what the clamp noted about the list's last run
            // (with the card's copy, as the list's end copied them here):
            // the work charged, for mesh dispatches the largest group count
            // asked for and the groups asked in all, the records cut or left
            // empty by why. Taken, then zeroed.
            deferred.copies.push(Step::Host(Box::new(move || unsafe {
                let words = at as *mut u32;
                let word = |k: usize| u64::from(words.add(k).read_volatile());
                MESH_GROUPS[0].fetch_max(word(1), Ordering::Relaxed);
                MESH_GROUPS[1].fetch_add(word(2), Ordering::Relaxed);
                for (n, noted) in CLAMP_NOTED[..CLAMP_NOTES.len()].iter().enumerate() {
                    noted.fetch_add(word(3 + n), Ordering::Relaxed);
                }
                CLAMP_NOTED[CLAMP_NOTES.len()].fetch_max(word(0), Ordering::Relaxed);
                for (n, zeros) in CLAMP_ZEROS.iter().enumerate() {
                    zeros.fetch_add(word(CLAMP_ZERO_AT + n), Ordering::Relaxed);
                }
                if crate::indirect::mesh_x() {
                    CLAMP_MESH_X.fetch_add(word(CLAMP_MESH_X_AT), Ordering::Relaxed);
                }
                // (its word is past the others: zeroed below with it)
                let words_in_all = crate::indirect::budget_words();
                if words_in_all > CLAMP_WIDE_AT {
                    CLAMP_WIDE.fetch_add(word(CLAMP_WIDE_AT), Ordering::Relaxed);
                }
                if crate::indirect::clamp_tally() {
                    let tally = std::array::from_fn(|n| word(CLAMP_TALLY_AT + n) as u32);
                    clamp_fullest_note(word(0), tally);
                }
                if crate::indirect::clamp_wave() {
                    for (n, counted) in crate::indirect::WAVE_COUNTS.iter().enumerate() {
                        counted.fetch_add(word(CLAMP_WAVE_AT + n), Ordering::Relaxed);
                    }
                }
                for k in 0..words_in_all {
                    words.add(k).write_volatile(0);
                }
            })));
            drop(deferred);
            if let Some(card) = card {
                self.zero_card_budget(card);
            }
        }
        // SAFETY: a live buffer.
        Some(unsafe { card.unwrap_or(buffer).GetGPUVirtualAddress() })
    }

    /// The budget's words in the card's own memory ([`card_budget`]), if
    /// the list can zero them itself (`WriteBufferImmediate`).
    fn make_card_budget(&self) -> Option<ID3D12Resource> {
        if !card_budget() {
            return None;
        }
        self.list.cast::<ID3D12GraphicsCommandList2>().ok()?;
        let buffer = host()?.uav_buffer(256)?;
        name(&buffer, || "indirect budget".to_owned());
        Some(buffer)
    }

    /// Records, before the list's first clamp, the zeroing of the card's
    /// copy of the budget: from common, written as a copy, then left for
    /// unordered access until the list closes ([`HostList::card_budget_out`]).
    fn zero_card_budget(&self, card: &ID3D12Resource) {
        let Ok(list2) = self.list.cast::<ID3D12GraphicsCommandList2>() else {
            return;
        };
        // SAFETY: a live buffer.
        let at = unsafe { card.GetGPUVirtualAddress() };
        // (one more than every clamp writes: the word of the rows run
        // whole, zeroed only with `crate::indirect::dispatch_whole`)
        let zeros: [D3D12_WRITEBUFFERIMMEDIATE_PARAMETER; CLAMP_WIDE_AT + 1] =
            std::array::from_fn(|k| D3D12_WRITEBUFFERIMMEDIATE_PARAMETER {
                Dest: at + 4 * k as u64,
                Value: 0,
            });
        let zeros = &zeros[..crate::indirect::budget_words()];
        // SAFETY: an open list; the buffer is the list's own and in the
        // common state at the start of every recording (it decays there,
        // or `card_budget_out` left it there).
        unsafe {
            self.list.ResourceBarrier(&[transition(
                card,
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_STATE_COPY_DEST,
            )]);
            list2.WriteBufferImmediate(zeros.len() as u32, zeros.as_ptr(), None);
            self.list.ResourceBarrier(&[transition(
                card,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            )]);
        }
    }

    /// Before the list closes, if this recording charged the card's copy
    /// of the budget: its words go to the mapped ones (read at the next
    /// submission), and it goes back to common.
    fn card_budget_out(&self) {
        if !self.deferred().budget_zeroed {
            return;
        }
        let (Some(Some(card)), Some(Some((mapped, _)))) = (self.card_budget.get(), self.budget.get()) else {
            return;
        };
        // SAFETY: an open list; both buffers are the list's own. The
        // mapped one is promoted from common to the copy destination.
        unsafe {
            self.list.ResourceBarrier(&[transition(
                card,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            )]);
            self.list.CopyBufferRegion(mapped, 0, card, 0, 4 * crate::indirect::budget_words() as u64);
            self.list.ResourceBarrier(&[transition(
                card,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
                D3D12_RESOURCE_STATE_COMMON,
            )]);
        }
    }

    /// A device-local unordered-access buffer of at least `size` bytes for
    /// clamped indirect arguments, reused across executions and resets of the
    /// list (with [`indirect_scratch_pool`], across lists: given back at the
    /// reset). Smaller buffers replaced mid-list stay alive until
    /// [`HostList::reset`].
    pub(crate) fn indirect_scratch(&self, size: u64) -> Option<ID3D12Resource> {
        let needed = size.max(64 << 10);
        let mut args = self.indirect_args.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(current) = &args.current
            && current.size >= needed
        {
            return Some(current.buffer.clone());
        }
        // Shared ([`indirect_scratch_pool`]): whole powers of two, so that
        // one given back serves the next list asking about as much.
        let pooled = indirect_scratch_pool();
        let alloc = if pooled {
            needed.next_power_of_two()
        } else {
            let prev = args.current.as_ref().map_or(0, |c| c.size);
            prev.saturating_mul(2).max(needed).next_multiple_of(64 << 10)
        };
        let made = match pooled.then(|| take_arg_buf(alloc)).flatten() {
            Some(spare) => spare,
            None => {
                let buffer = host()?.uav_buffer(alloc)?;
                name(&buffer, || format!("indirect arguments {alloc:#x}"));
                ArgBuf::new(buffer, alloc)
            }
        };
        let buffer = made.buffer.clone();
        let Some(old) = args.current.replace(made) else {
            return Some(buffer);
        };
        let old_buffer = old.buffer.clone();
        args.outgrown.push(old);
        drop(args);
        // Held by the list until its reset, as before the pool (which it
        // also tells that the list did something).
        self.keep(&old_buffer);
        Some(buffer)
    }

    /// Notes that `scratch` (an indirect scratch buffer) stays in
    /// `INDIRECT_ARGUMENT` after an execution read it.
    pub(crate) fn leave_indirect(&self, scratch: &ID3D12Resource) {
        self.deferred().indirect_left = Some(scratch.clone());
    }

    /// The indirect scratch buffer left in `INDIRECT_ARGUMENT`, if any (the
    /// caller moves it on, or gives it back with [`HostList::leave_indirect`]).
    pub(crate) fn take_indirect_left(&self) -> Option<ID3D12Resource> {
        self.deferred().indirect_left.take()
    }

    /// A command that may write buffers on the card (a dispatch, a draw
    /// whose shaders store) is being recorded: a wait for every earlier
    /// shader write is needed again before the indirect clamp reads
    /// arguments ([`HostList::writes_waited_for`]). The list's copies write
    /// no host copy of a title buffer: title buffer copies run on the CPU
    /// at submission, and the card's copies write textures or buffers of
    /// ours that no shader reads.
    pub(crate) fn may_write_buffers(&self) {
        let mut deferred = self.deferred();
        deferred.writes_waited = false;
        deferred.buffers_written = true;
    }

    /// Whether a command that may write buffers has been recorded in the
    /// list since it opened.
    pub(crate) fn buffers_written(&self) -> bool {
        self.deferred().buffers_written
    }

    /// Takes a slot for one indirect record that the list's prelude clamps
    /// (`crate::indirect::clamp_ahead`): the record of `kind`, `stride`
    /// bytes long, at `offset` of the host copy `src`. The buffer and the
    /// byte in it the list's command reads the clamped record at; `None`
    /// when it cannot go ahead (a command recorded before it may write
    /// buffers, no slot left, the budget in the card's memory, which the
    /// list zeroes only in itself), and the record is then clamped in the
    /// list.
    pub(crate) fn clamp_ahead(
        &self,
        src: &ID3D12Resource,
        offset: u64,
        kind: u32,
        stride: u32,
    ) -> Option<(ID3D12Resource, u64)> {
        use crate::indirect::{AHEAD_BYTES, AHEAD_SLOT, AheadRun};
        /// The most buffers of slots a list has (1 MiB, 16,384 records at
        /// the least).
        const MOST: u64 = 16;
        if card_budget() || self.deferred().buffers_written {
            return None;
        }
        // SAFETY: a live buffer.
        if !unsafe { src.GetGPUVirtualAddress() }.is_multiple_of(4) {
            return None;
        }
        // The step that zeroes the budget, if the list has none yet.
        self.budget()?;
        let mut deferred = self.deferred();
        // A record a step after the last run's last joins it; else a run
        // of its own at the next free slot (not across two buffers).
        let joined = deferred.ahead.last().and_then(|run| Some((run.joins(src, offset, kind, stride)?, run.at, run.records)));
        let at = match joined {
            Some((step, at, records)) => at + u64::from(records) * u64::from(step),
            None => {
                let end = deferred.ahead.last().map_or(0, |run| run.at + u64::from(run.records - 1) * u64::from(run.step) + AHEAD_SLOT);
                let end = end.next_multiple_of(16);
                if end % AHEAD_BYTES + AHEAD_SLOT > AHEAD_BYTES { end.next_multiple_of(AHEAD_BYTES) } else { end }
            }
        };
        let chunk = at / AHEAD_BYTES;
        if chunk >= MOST {
            return None;
        }
        let buffer = {
            let mut chunks = self.ahead_slots.lock().unwrap_or_else(|e| e.into_inner());
            while chunks.len() as u64 <= chunk {
                let buffer = host()?.uav_buffer(AHEAD_BYTES)?;
                name(&buffer, || "indirect records clamped ahead".to_owned());
                chunks.push(buffer);
            }
            chunks[chunk as usize].clone()
        };
        match joined {
            Some((step, ..)) => {
                let run = deferred.ahead.last_mut()?;
                run.step = step;
                run.records += 1;
            }
            None => deferred.ahead.push(AheadRun { src: src.clone(), offset, kind, step: stride, records: 1, at }),
        }
        Some((buffer, at % AHEAD_BYTES))
    }

    /// Room for `bytes` of the table the list's prelude reads folded
    /// records from (`crate::indirect::clamp_fold`): the buffer and its
    /// mapping. A table grown out of is kept until the list is reset (a
    /// prelude recorded before may still read it).
    fn ahead_table(&self, bytes: u64) -> Option<(ID3D12Resource, *mut u8)> {
        let mut table = self.ahead_table.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((buffer, data, size)) = table.as_ref()
            && *size >= bytes
        {
            return Some((buffer.clone(), *data as *mut u8));
        }
        let size = bytes.next_power_of_two().max(4096);
        let (buffer, data) = host()?.upload_buffer(size)?;
        name(&buffer, || "indirect records folded ahead: their table".to_owned());
        if let Some((old, ..)) = table.replace((buffer.clone(), data as usize, size)) {
            self.keep(&old);
        }
        Some((buffer, data))
    }

    /// A wait for every earlier shader write (a UAV barrier on no resource)
    /// was just recorded.
    pub(crate) fn waited_for_writes(&self) {
        self.deferred().writes_waited = true;
    }

    /// Whether everything that may have written buffers since the list
    /// opened is behind a wait for every earlier shader write that the
    /// list recorded: another such wait before the indirect clamp would
    /// wait for nothing more.
    pub(crate) fn writes_waited_for(&self) -> bool {
        self.deferred().writes_waited
    }

    /// Keeps `object` alive until the list is reset.
    pub(crate) fn keep(&self, object: &impl Interface) {
        if let Ok(object) = object.cast::<windows::core::IUnknown>() {
            self.deferred().kept.push(object);
        }
    }

    /// Whether this is the first time since the reset that the list asks
    /// about `key` (a texture to bring up to date).
    pub(crate) fn first_use(&self, key: usize) -> bool {
        self.deferred().textures.insert(key)
    }

    /// Title memory by address (`crate::memory::ready`, with host
    /// structures on): of the `numbered` copies, those a shader that stores
    /// by address must declare written in this list now (`writes`): every
    /// one not declared since the reset, each once
    /// ([`crate::memory::to_declare`]).
    pub(crate) fn memory_declare(&self, numbered: usize, writes: bool) -> std::ops::Range<usize> {
        crate::memory::to_declare(&mut self.deferred().memory_declared, numbered, writes)
    }

    /// `VICTORY_GPU_FILLED`: whether this is the first time since the
    /// reset that the list found texture `key` GPU-filled when it asked
    /// for its upload.
    pub(crate) fn first_filled_ask(&self, key: usize) -> bool {
        self.deferred().filled_asked.insert(key)
    }

    /// `VICTORY_GPU_FILLED`: an upload the list's prelude makes when the
    /// list is submitted (`crate::texture::upload`).
    pub(crate) fn prelude_upload(&self, upload: crate::texture::PreludeUpload) {
        self.deferred().prelude_uploads.push(upload);
    }

    /// `VICTORY_HOST_RT=probes`: a spliced dispatch's top level the list's
    /// prelude fills at each of its submissions
    /// (`crate::host_rt::fill_at_submission`).
    pub(crate) fn host_rt_fill(&self, fill: crate::host_rt::Fill) {
        self.deferred().host_rt_fills.push(fill);
    }

    /// A stand-in record bound beside a top-level stand-in of the list,
    /// which its prelude fills at each of its submissions after the
    /// stand-in (`crate::host_rt::fill_at_submission`); the list holds it
    /// until it is reset.
    pub(crate) fn host_rt_record(&self, record: crate::host_rt::RecordFill) {
        self.deferred().host_rt_records.push(record);
    }

    /// `VICTORY_HOST_RT_REBUILD`: a clone setting a bottom level aside
    /// (`crate::host_rt::Batch::aside`), which the list's prelude runs at
    /// the list's first submission, before anything of the list, and never
    /// again: a later run of the list (at a later submission before its
    /// reset, or its second in one submission) may find the source's range
    /// given to a build since (`crate::host_rt::aside_at_submission`).
    pub(crate) fn host_rt_aside(&self, dest: u64, source: u64) {
        self.deferred().host_rt_asides.push((dest, source));
    }

    /// `VICTORY_PED_WATCH`: a watched draw picks a texture from `slot`.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn watch_ped_slot(&self, slot: crate::ped_watch::Noted) {
        self.deferred().ped_slots.push(slot);
    }

    /// `VICTORY_PED_WATCH`: the list uploads into host copy `copy` of title
    /// texture `resource` (on itself or in its prelude).
    #[cfg(feature = "diagnostics")]
    pub(crate) fn watch_upload(&self, resource: usize, copy: &std::sync::Arc<crate::resource::HostTexture>) {
        if crate::ped_watch::on() {
            self.deferred().watched_uploads.push((resource, std::sync::Arc::downgrade(copy)));
        }
    }

    /// `VICTORY_GPU_FILLED`: a copy recorded on the list writes
    /// subresources `subs` of `resource`, a texture the title fills.
    pub(crate) fn fill(&self, resource: usize, subs: &crate::filled::Subs) {
        self.deferred().gpu_fills.entry(resource).or_default().add(subs);
    }

    /// `VICTORY_GPU_FILLED`: the subresources of `resource` the list's
    /// copies recorded so far write.
    pub(crate) fn filled_here(&self, resource: usize) -> Option<crate::filled::Subs> {
        self.deferred().gpu_fills.get(&resource).cloned()
    }

    /// `VICTORY_GPU_FILLED`: the list is submitted (after its prelude):
    /// what its copies write is GPU-filled for the lists after it.
    fn commit_fills(&self) {
        let fills: Vec<(usize, crate::filled::Subs)> =
            self.deferred().gpu_fills.iter().map(|(&r, s)| (r, s.clone())).collect();
        for (resource, subs) in fills {
            crate::texture::commit_fill(resource, &subs);
        }
    }

    /// Whether `source` is not the texture last copied into the aliased
    /// view's texture `view` in this list since the reset (and notes it as
    /// that now): fxceless 19a45d1 as scarlett c45b43e9 has it
    /// (`crate::texture::alias`).
    pub(crate) fn alias_source_changed(&self, view: &ID3D12Resource, source: &ID3D12Resource) -> bool {
        let (view, source) = (view.as_raw() as usize, source.as_raw() as usize);
        self.deferred().alias_sources.insert(view, source) != Some(source)
    }

    /// Runs `work` when the list is submitted, in order with its copies.
    /// `work` may write title memory (refreshes after it copy again).
    pub(crate) fn defer(&self, work: impl Fn() + Send + 'static) {
        let mut deferred = self.deferred();
        deferred.copies.push(Step::Run(Box::new(work)));
        deferred.refreshed.clear();
        deferred.gpu_written.clear();
        deferred.copy_filled.clear();
    }

    /// As [`HostList::defer`], for work that writes only host memory.
    pub(crate) fn defer_host(&self, work: impl Fn() + Send + 'static) {
        self.deferred().copies.push(Step::Host(Box::new(work)));
    }

    /// Brings a texture's staging buffer up to date when the list is
    /// submitted, keeping it alive until the list is reset.
    pub(crate) fn defer_texture(&self, staging: std::sync::Arc<crate::texture::Staging>) {
        self.deferred().copies.push(Step::Texture(staging));
    }

    /// Runs the list's submission-time steps; refreshes go into `batch`
    /// (the title's big buffers, a 174 MB one among them, are read by most
    /// lists of a submission, through many ranges).
    fn run_deferred(&self, batch: &mut Batch) {
        #[cfg(feature = "diagnostics")]
        use crate::copystat::{C, add};
        for step in &self.deferred().copies {
            let started = std::time::Instant::now();
            let copied = match step {
                &Step::Copy(dst, src, len) => {
                    #[cfg(feature = "diagnostics")]
                    {
                        add(C::Copies, 1);
                        add(C::CopyBytes, len as u64);
                    }
                    batch.title_written();
                    #[cfg(feature = "diagnostics")]
                    crate::replay::read(src as u64, len);
                    let done = batch.copy_in_order(dst, src, len);
                    if done == CopyDone::Caller {
                        copy_mapped(dst as *mut u8, src as *const u8, len, true);
                    }
                    // With the submission's one asking: the journal learns it.
                    // (Done on the card, title memory is written when the
                    // flight lands, by the merge, which tells the watch.)
                    if done != CopyDone::OnCard {
                        crate::watch::wrote(dst, len);
                    }
                    len
                }
                &Step::Fill(dst, src, len, _) => {
                    #[cfg(feature = "diagnostics")]
                    let _timed = PrepTimer::new(PREP_FILLS);
                    #[cfg(feature = "diagnostics")]
                    {
                        add(C::Copies, 1);
                        add(C::CopyBytes, len as u64);
                    }
                    fill_from_title(dst, src, len);
                    len
                }
                Step::CardFill { dst, buffer, offset, shadow, src, len } => {
                    #[cfg(feature = "diagnostics")]
                    {
                        add(C::Copies, 1);
                        add(C::CopyBytes, *len as u64);
                    }
                    batch.card_fill(*dst, buffer, *offset, shadow, *src, *len);
                    *len
                }
                Step::CopyFill { dst, buffer, offset, src, len, .. } => {
                    #[cfg(feature = "diagnostics")]
                    {
                        add(C::Copies, 1);
                        add(C::CopyBytes, *len as u64);
                    }
                    batch.copy_fill(*dst, buffer, *offset, *src, *len);
                    *len
                }
                Step::Refresh(shadow, address, len) => {
                    #[cfg(feature = "diagnostics")]
                    {
                        add(C::Refreshes, 1);
                        add(C::RefreshBytes, *len as u64);
                    }
                    batch.add(shadow, *address, *len);
                    continue;
                }
                Step::Run(work) | Step::Host(work) => {
                    if matches!(step, Step::Run(_)) {
                        batch.title_written();
                    }
                    #[cfg(feature = "diagnostics")]
                    let timed = matches!(step, Step::Run(_)).then(|| PrepTimer::new(PREP_RUNS));
                    work();
                    // It wrote title memory, where is not known here: the
                    // submission's one asking ends, later refreshes ask anew.
                    if matches!(step, Step::Run(_)) {
                        crate::watch::ask_once_end();
                    }
                    #[cfg(feature = "diagnostics")]
                    drop(timed);
                    #[cfg(feature = "diagnostics")]
                    {
                        add(C::Runs, 1);
                        add(C::RunUs, started.elapsed().as_micros() as u64);
                    }
                    continue;
                }
                Step::GpuWrite(shadow, address, len) => {
                    // The shaders start from the title's data: this copy's
                    // pending refresh first. The other copies' wait for
                    // the next flush of all (flushing all of them at every
                    // range a dispatch writes made thousands of write-watch
                    // askings a frame).
                    batch.flush_one(shadow);
                    #[cfg(feature = "diagnostics")]
                    let snapshot = std::time::Instant::now();
                    shadow.writing(*address, *len);
                    #[cfg(feature = "diagnostics")]
                    {
                        add(C::GpuWrites, 1);
                        add(C::SnapshotUs, snapshot.elapsed().as_micros() as u64);
                    }
                    continue;
                }
                Step::Texture(staging) => {
                    if batch.texture_due(staging) {
                        staging.refresh();
                    }
                    continue;
                }
            };
            PREPARING[0].fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
            PREPARING[1].fetch_add(copied as u64, Ordering::Relaxed);
        }
    }
}

/// Whether a submission's refreshes of host copies run on several threads,
/// a copy to a thread (`VICTORY_WIDE_REFRESH=1`; off by default).
///
/// A submission brings some sixty copies up to date, one after the other
/// on the submitting thread: for each, the pages the title wrote are asked
/// for and read through the kernel into the copy. That is the frame line's
/// "copies", 45-50 ms a frame, and the copies have nothing to do with one
/// another: each refresh writes its own copy and its own notes, and reads
/// title memory. With the switch the copies of a flush (four or more) are
/// spread over the threads kept for the snapshots (`crate::shadow::wide`).
/// The write-watch journal and the guards are behind their own locks, as
/// they are for the title's threads. Asked once a flush, which brings the
/// same copies up to date either way: the switch may change during a run
/// (`VICTORY_AB`, `crate::ab`).
fn wide_refresh() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    let own = *ON.get_or_init(|| std::env::var_os("VICTORY_WIDE_REFRESH").is_some_and(|v| v == "1"));
    crate::ab::on("VICTORY_WIDE_REFRESH", own)
}

/// A submission's refreshes not done yet, merged per buffer copy into the
/// range that covers them: done before a step that writes title memory or
/// gives a range to shaders, and before the lists run.
///
/// Also the textures brought up to date in the submission so far: most
/// lists of a world submission sample the same textures, and a texture in
/// physical-page memory is hashed whole each time it is checked. Checked
/// once, it is checked again only after a step that writes title memory.
#[derive(Default)]
struct Batch {
    refreshes: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)>,
    /// Where each copy (by address) is in `refreshes`: the list that makes
    /// the heap's buffers ready adds some 4,100 copies, and searching them
    /// for every refresh of a submission was tens of millions of
    /// comparisons a frame.
    index: std::collections::HashMap<usize, usize>,
    /// Staging buffers (by address) refreshed since the last title write.
    textures: std::collections::HashSet<usize>,
    /// With [`settle_order`]: the submission's budgets and its fills done
    /// on the card.
    order: Option<Order>,
}

/// Who did a [`Step::Copy`] at its step ([`Batch::copy_in_order`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CopyDone {
    /// Nobody: the caller copies.
    Caller,
    /// It was done (on the CPU) and put in order with the flights.
    Here,
    /// It is done on the card ([`Batch::card_copy`]); title memory is
    /// written when the flight lands.
    OnCard,
}

/// What a submission keeps for [`settle_order`].
struct Order {
    /// Changed runs it may still send up, bytes of title memory it may
    /// still compare ([`order_runs`], [`order_compare_bytes`]).
    runs_left: usize,
    bytes_left: usize,
    /// The line's owners ([`Line::owners`]), taken at the first fill that
    /// may be done on the card (after the submission's wait, under the
    /// submission lock: flights only land from then on, so these are more
    /// than are in the air, never fewer).
    air: Option<Vec<crate::shadow::Owner>>,
    /// With [`order_copy_fills`] or [`order_chains`]: the line's card copy
    /// destinations ([`Line::copied`]), taken with `air` ([`Order::in_air`]).
    copied: Option<Vec<crate::shadow::Owner>>,
    /// The destinations of its title buffer copies ([`copy_dsts`]).
    copy_dsts: Vec<(usize, usize)>,
    /// Its fills done on the card, for `Host::card_before`.
    card_fills: Vec<CardFillDone>,
    /// With [`order_card_copies`]: for each of its title buffer copies in
    /// order, what doing it on the card takes ([`card_copy_candidates`];
    /// empty if nothing was in the air), and the next copy's place.
    cand: Vec<CopyCand>,
    next_copy: usize,
    /// Its title buffer copies done on the card, for `Host::card_before`,
    /// and their destinations as written by the submission.
    card_copies: Vec<CardCopyDone>,
    extra: Vec<Declared>,
    /// The buffers those copies read and write (`as_raw`): none may be
    /// both in one list.
    used_as_src: Vec<usize>,
    used_as_dst: Vec<usize>,
    /// The bytes and the copies it may still do on the card
    /// ([`order_card_copy_bytes`], [`CARD_COPIES_MOST`]).
    copy_bytes_left: usize,
    copies_left: usize,
}

impl Order {
    fn new(runs: &[&HostList]) -> Order {
        let mut reads = Vec::new();
        for list in runs {
            reads.extend(list.deferred().copies.iter().filter(|s| matches!(s, Step::Copy(..))).map(step_read));
        }
        Order {
            runs_left: order_runs(),
            bytes_left: order_compare_bytes(),
            air: None,
            copied: None,
            copy_dsts: copy_dsts(reads.into_iter()),
            card_fills: Vec::new(),
            cand: Vec::new(),
            next_copy: 0,
            card_copies: Vec::new(),
            extra: Vec::new(),
            used_as_src: Vec::new(),
            used_as_dst: Vec::new(),
            copy_bytes_left: order_card_copy_bytes(),
            copies_left: CARD_COPIES_MOST,
        }
    }
}

impl Order {
    /// `air`, taken from the line if it is not yet; with
    /// [`order_copy_fills`] or [`order_chains`], `copied` with it, in the
    /// same look: a flight that landed between two looks would be in the
    /// older and not the newer, and a fill of a destination it wrote would
    /// seem to wait for it ([`Batch::copy_fill`]), a copy into one would
    /// seem to be into another copy's bytes ([`Batch::card_copy`]).
    fn in_air(&mut self) -> &[crate::shadow::Owner] {
        if self.air.is_none() {
            let line = line();
            self.air = Some(line.owners.clone());
            if order_copy_fills() || order_chains() {
                self.copied = Some(line.copied.clone());
            }
        }
        self.air.as_deref().unwrap_or_default()
    }

    /// With [`order_copy_fills`]: a fill of `[src, src + len)` into `buffer`
    /// at `offset` (memory the card copies into) after a title buffer copy
    /// of the submission done on the card whose destination holds it whole
    /// is copied on the card from where that copy takes its bytes
    /// ([`copy_fill_source`]); whether it was.
    fn copy_fill_from_source(&mut self, dst: usize, buffer: &ID3D12Resource, offset: u64, src: usize, len: usize) -> bool {
        if !order_copy_fills() {
            return false;
        }
        let Some((k, from)) = copy_fill_source(self.card_copies.iter().map(|c| (c.dst, c.src, c.len)), src, len) else {
            return false;
        };
        let s = self.card_copies[k].s.clone();
        self.take_copy_fill(s, from, CF_FROM_SOURCE, dst, buffer, offset, src, len);
        true
    }

    /// A fill of `[src, src + len)` copied on the card from title memory
    /// `from` of `shadow` into `buffer` at `offset`, counted as `how`
    /// (`CF_FROM_SOURCE` or `CF_FROM_COPIED`), the first of each said.
    #[allow(clippy::too_many_arguments)]
    fn take_copy_fill(
        &mut self,
        shadow: std::sync::Arc<crate::shadow::Shadow>,
        from: usize,
        how: usize,
        dst: usize,
        buffer: &ID3D12Resource,
        offset: u64,
        src: usize,
        len: usize,
    ) {
        let bytes = if how == CF_FROM_SOURCE { CF_FROM_SOURCE_BYTES } else { CF_FROM_COPIED_BYTES };
        ORDER_COPY_FILLS[how].fetch_add(1, Ordering::Relaxed);
        ORDER_COPY_FILLS[bytes].fetch_add(len as u64, Ordering::Relaxed);
        // A capture records the title's bytes for it, as for a fill on the
        // card.
        #[cfg(feature = "diagnostics")]
        crate::replay::read(src as u64, len);
        static SAID: [std::sync::Once; 2] = [const { std::sync::Once::new() }; 2];
        SAID[usize::from(how == CF_FROM_COPIED)].call_once(|| {
            tracing::info!(
                fill = format_args!("{src:#x}"),
                len,
                from = format_args!("{from:#x}"),
                copy = shadow.id(),
                card = shadow.carded(),
                "a fill of a card copy's destination is copied on the card from {} (VICTORY_SETTLE_ORDER copy_fills; \
                 said once)",
                if how == CF_FROM_SOURCE {
                    "the copy's source, as the copy is"
                } else {
                    "the destination's copy, behind its flights"
                }
            );
        });
        self.card_fills.push(CardFillDone {
            cpu_dst: dst,
            buffer: buffer.clone(),
            dst_offset: offset,
            src_offset: shadow.offset(from as u64),
            len: len as u64,
            shadow,
        });
    }
}

/// What doing a title buffer copy on the card takes ([`order_card_copies`]):
/// the copy in the card's memory that holds its source (`s`), and the host
/// copy that holds its destination (`d`); whether other host copies hold
/// the destination too ([`order_aliased`]; counted when it is done); and
/// with [`order_holders`] those of them it writes as well ([`writable`]).
struct Cand {
    s: std::sync::Arc<crate::shadow::Shadow>,
    d: std::sync::Arc<crate::shadow::Shadow>,
    aliased: bool,
    holders: Vec<std::sync::Arc<crate::shadow::Shadow>>,
}

/// With [`order_holders`]: whether a card copy may write host copy `o`, a
/// holder of its destination: not in place (one in place refuses the copy)
/// and, as the destination's copy, write-watched unless it is in the
/// card's memory and the stale bit compares it.
fn writable(o: &crate::shadow::Holder, unwatched: bool) -> bool {
    !o.in_place && !(unwatched && !(o.carded && order_stale()))
}

/// With [`order_holders`]: whether a refresh of another host copy than the
/// destination's (`of`) over a card copy's destination refuses the copy:
/// it is not one the copy writes (`written`), or it is refreshed over the
/// destination before the copy and not after ([`read_before`], as the
/// destination's copy). Pure, for testing.
fn holder_refused(
    refreshes: &[crate::shadow::Owner],
    refresh_at: &[usize],
    written: &[u64],
    of: u64,
    (dst, end): (usize, usize),
    at: usize,
) -> bool {
    !written.contains(&of) || read_before(refreshes, refresh_at, of, dst, end, at)
}

/// A title buffer copy's [`Cand`], or why it has none (a `CC_` reason).
type CopyCand = Result<Cand, u8>;

/// A title buffer copy done on the card ([`order_card_copies`]):
/// `Host::card_before` copies `len` bytes of title memory `src` from `s`'s
/// card side to `d`'s buffer at title memory `dst`; with [`order_holders`]
/// also into each of `also` (a holder, the title memory written in it and
/// its bytes, from the source at the same offset).
struct CardCopyDone {
    s: std::sync::Arc<crate::shadow::Shadow>,
    src: usize,
    d: std::sync::Arc<crate::shadow::Shadow>,
    dst: usize,
    len: usize,
    also: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)>,
}

impl CardCopyDone {
    /// Its destinations as the line keeps them ([`Line::copied`]): the
    /// destination's copy first, then the holders written.
    fn copied(&self) -> impl Iterator<Item = crate::shadow::Owner> + '_ {
        std::iter::once((self.dst, self.dst + self.len, self.d.id()))
            .chain(self.also.iter().map(|(o, at, n)| (*at, *at + *n, o.id())))
    }
}

/// With [`order_holders`]: the part of a card copy's destination
/// `[dst, end)` each of `holders` holds (title memory from, bytes), those
/// that hold none left out.
fn holder_parts(
    holders: &[std::sync::Arc<crate::shadow::Shadow>],
    dst: usize,
    end: usize,
) -> Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)> {
    holders
        .iter()
        .filter_map(|o| {
            let (start, n) = o.span();
            let (a, e) = (dst.max(start as usize), end.min((start + n) as usize));
            (a < e).then(|| (o.clone(), a, e - a))
        })
        .collect()
}

/// The buffer offsets of a title buffer copy done on the card (source
/// offset, destination offset, bytes), if it lies whole in both copies:
/// `src` in the title memory `[s_start, s_start + s_len)` a copy holds,
/// whose buffer has `s_room` bytes, `dst` likewise in the destination's.
/// `None` for no bytes, an overflow, or any byte outside.
fn card_copy_region(
    (s_start, s_len, s_room): (u64, u64, u64),
    (d_start, d_len, d_room): (u64, u64, u64),
    src: u64,
    dst: u64,
    len: u64,
) -> Option<(u64, u64, u64)> {
    if len == 0 || s_len > s_room || d_len > d_room {
        return None;
    }
    let src_off = src.checked_sub(s_start)?;
    let dst_off = dst.checked_sub(d_start)?;
    (src_off.checked_add(len)? <= s_len && dst_off.checked_add(len)? <= d_len).then_some((src_off, dst_off, len))
}

/// Whether `[a, a + n)` and `[b, b + m)` overlap (empty ranges never do).
fn overlap(a: usize, n: usize, b: usize, m: usize) -> bool {
    n > 0 && m > 0 && a < b.saturating_add(m) && b < a.saturating_add(n)
}

/// Of a submission's title buffer copies (`copies`: destination, source,
/// bytes, in order), those at `wanted`: whether each is alone enough to be
/// done on the card ([`order_card_copies`]), `None` if so, else why not.
/// Its destination must touch nothing else the submission reads or writes
/// (`others`: fills' and fills on the card's sources, textures' memory,
/// declared shader writes; and every other copy's source and destination),
/// and its source no other copy's destination: the card copy runs ahead
/// of the submission's lists, after every title byte of the submission
/// went up. A copy named twice (its list twice) is not alone. More than
/// [`CARD_COPIES_MOST`] wanted: none.
fn copy_alone(copies: &[(usize, usize, usize)], wanted: &[usize], others: &[(usize, usize)]) -> Vec<Option<u8>> {
    if wanted.len() > CARD_COPIES_MOST {
        return vec![Some(CC_BUDGET); wanted.len()];
    }
    let mut joined = Vec::new();
    join_ranges(&mut joined, others.iter().copied());
    wanted
        .iter()
        .map(|&i| {
            let (dst, src, len) = copies[i];
            if touches(&joined, dst, dst.saturating_add(len)) {
                return Some(CC_DST_TOUCHED);
            }
            for (j, &(d, s, n)) in copies.iter().enumerate() {
                if j == i {
                    continue;
                }
                if overlap(dst, len, s, n) || overlap(dst, len, d, n) {
                    return Some(CC_DST_TOUCHED);
                }
                if overlap(src, len, d, n) {
                    return Some(CC_SRC_WRITTEN);
                }
            }
            None
        })
        .collect()
}

/// With [`order_card_copies`], once a submission before its first wait
/// (with no list's lock held while copies are looked up or made): for
/// each title buffer copy of `runs` in order, what doing it on the card
/// takes, if its source touches `written` (the line's joined ranges);
/// [`CC_UNNEEDED`] for the others.
///
/// The source must lie whole in a copy in the card's memory, not in
/// place (`crate::shadow::order_holder`); the destination in a host copy
/// not in place, found or made (`crate::shadow::copy_target`), all of it
/// mapped, outside the source and its copy's buffer, with no other copy
/// made of its bytes (`crate::shadow::alias_free`) and no other copy of
/// them refreshed by the submission, not refreshed over them by the
/// submission before the copy unless also after it ([`read_before`]), and
/// write-watched unless it is in the card's memory and the stale bit
/// compares it; and the copy alone in it ([`copy_alone`]; with
/// [`order_copy_fills`] its fills are looked at by [`fill_touches`]).
/// With that bit the destinations looked at are noted for
/// [`copy_fill_wanted`].
fn card_copy_candidates(runs: &[&HostList], written: &[(usize, usize)]) -> Vec<CopyCand> {
    let mut copies: Vec<(usize, usize, usize)> = Vec::new();
    // Each copy's and refresh's place among the submission's steps.
    let mut copy_at: Vec<usize> = Vec::new();
    let mut others: Vec<(usize, usize)> = Vec::new();
    let mut refreshes: Vec<crate::shadow::Owner> = Vec::new();
    let mut refresh_at: Vec<usize> = Vec::new();
    // With `order_copy_fills`: the fills of upload memory apart, with their
    // places ([`fill_touches`]); and what each of `others` is, for the
    // line that says once what touched a destination.
    let by_place = order_copy_fills();
    let mut fills: Vec<FillAt> = Vec::new();
    let mut kinds: Vec<(&'static str, usize)> = Vec::new();
    let mut at = 0;
    // A list may be named twice in a submission: one list's lock at a time.
    for list in runs {
        for step in &list.deferred().copies {
            at += 1;
            let (range, kind) = match step {
                &Step::Copy(dst, src, len) => {
                    copies.push((dst, src, len));
                    copy_at.push(at);
                    continue;
                }
                &Step::Fill(_, src, len, _) if by_place => {
                    fills.push((src, src.saturating_add(len), at, false));
                    continue;
                }
                &Step::CopyFill { src, len, .. } if by_place => {
                    fills.push((src, src.saturating_add(len), at, true));
                    continue;
                }
                // Into memory the card copies into as well.
                Step::CardFill { src, len, .. } if by_place => {
                    fills.push((*src, src.saturating_add(*len), at, true));
                    continue;
                }
                &Step::Fill(_, src, len, _) | &Step::CopyFill { src, len, .. } => {
                    ((src, src.saturating_add(len)), "a fill of upload memory")
                }
                Step::CardFill { src, len, .. } => ((*src, src.saturating_add(*len)), "a fill on the card"),
                Step::Texture(staging) => {
                    let (at, len) = staging.memory();
                    ((at, at.saturating_add(len)), "a texture's memory")
                }
                Step::GpuWrite(_, address, len) => ((*address, address.saturating_add(*len)), "a shader write"),
                Step::Refresh(shadow, address, len) => {
                    refreshes.push((*address, address.saturating_add(*len), shadow.id()));
                    refresh_at.push(at);
                    continue;
                }
                Step::Run(_) | Step::Host(_) => continue,
            };
            others.push(range);
            if by_place {
                kinds.push((kind, at));
            }
        }
    }
    let mut out: Vec<CopyCand> = copies.iter().map(|_| Err(CC_UNNEEDED)).collect();
    let wanted: Vec<usize> = (0..copies.len())
        .filter(|&i| {
            let (_, src, len) = copies[i];
            src.checked_add(len).is_some_and(|end| touches(written, src, end))
        })
        .collect();
    if wanted.is_empty() {
        return out;
    }
    let alone = copy_alone(&copies, &wanted, &others);
    for (&i, alone) in wanted.iter().zip(alone) {
        let (dst, src, len) = copies[i];
        let alone = if by_place {
            let end = dst.saturating_add(len);
            note_copy_fill_dst(dst, end);
            let touched = alone != Some(CC_BUDGET) && fill_touches(&fills, dst, end, copy_at[i]);
            if touched && alone.is_none() && touched_by_plain_fills_only(&fills, dst, end, copy_at[i]) {
                ORDER_CARD_COPIES[CC_TOUCHED_PLAIN].fetch_add(1, Ordering::Relaxed);
            }
            let alone = if touched { Some(CC_DST_TOUCHED) } else { alone };
            if alone == Some(CC_DST_TOUCHED) {
                say_touched((dst, src, len), copy_at[i], (&copies, &copy_at), (&others, &kinds), &fills);
            }
            alone
        } else {
            alone
        };
        out[i] = (|| {
            if let Some(why) = alone {
                return Err(why);
            }
            let s = crate::shadow::order_holder(src, len).ok_or(CC_NO_SOURCE)?;
            let (s_start, s_len) = s.span();
            if overlap(src, len, dst, len) || overlap(dst, len, s_start as usize, s_len as usize) {
                return Err(CC_SAME);
            }
            let end = dst.checked_add(len).ok_or(CC_NO_DST)?;
            if readable_spans(dst, end) != [(dst, end)] {
                return Err(CC_NO_DST);
            }
            let (d, found) = crate::shadow::copy_target(dst, len).ok_or(CC_NO_DST)?;
            if found {
                ORDER_CARD_COPIES[CC_DST_MADE].fetch_add(1, Ordering::Relaxed);
            }
            if d.id() == s.id() {
                return Err(CC_SAME);
            }
            let mut holders = Vec::new();
            let aliased = if order_aliased() {
                let found = crate::shadow::alias_holder_copies(dst, len, &d);
                let others: Vec<crate::shadow::Holder> = found.iter().map(|(h, _)| *h).collect();
                if order_holders() {
                    holders = found.into_iter().filter(|(h, o)| writable(h, o.unwatched())).map(|(_, o)| o).collect();
                }
                let ids: Vec<u64> = holders.iter().map(|o| o.id()).collect();
                let elsewhere = refreshes.iter().position(|&(a, e, of)| {
                    of != d.id()
                        && a < end
                        && dst < e
                        && (!order_holders()
                            || holder_refused(&refreshes, &refresh_at, &ids, of, (dst, end), copy_at[i]))
                });
                let ruled = alias_rule(true, &others, elsewhere.is_some());
                if !others.is_empty() || elsewhere.is_some() {
                    let refreshed = elsewhere.map(|k| (refreshes[k], refresh_at[k] < copy_at[i]));
                    say_alias(&ruled, (dst, src, len), &d, &others, refreshed);
                }
                ruled?
            } else {
                if !crate::shadow::alias_free(dst, len, &d)
                    || refreshes.iter().any(|&(a, e, of)| of != d.id() && a < end && dst < e)
                {
                    return Err(CC_ALIAS);
                }
                false
            };
            if read_before(&refreshes, &refresh_at, d.id(), dst, end, copy_at[i]) {
                return Err(CC_DST_READ_BEFORE);
            }
            // Its next refresh while the flight is in the air would
            // settle (`Shadow::merge_under_writes`), where the copy on the
            // CPU waited for nothing more.
            if d.unwatched() && !(d.carded() && order_stale()) {
                return Err(CC_DST_UNWATCHED);
            }
            Ok(Cand { s, d, aliased, holders })
        })();
    }
    out
}

/// With [`order_copy_fills`], a fill of a submission: its source from, to,
/// its place among the submission's steps, and whether it is in memory the
/// card copies into ([`Step::CopyFill`] or [`Step::CardFill`]; else a
/// [`Step::Fill`]).
type FillAt = (usize, usize, usize, bool);

/// With [`order_copy_fills`]: whether one of a submission's `fills` reads
/// bytes of `[dst, end)`, the destination of its title buffer copy at
/// place `at`, so that the copy cannot be done on the card. A fill before
/// the copy reads title memory on the CPU at its step: the bytes from
/// before the copy, which a card copy leaves in title memory until the
/// landing. One after it must read what the copy wrote: only a fill into
/// memory the card copies into lying whole in the destination does, copied
/// on the card from where the card copy takes those bytes
/// ([`copy_fill_source`]). Pure, for testing.
fn fill_touches(fills: &[FillAt], dst: usize, end: usize, at: usize) -> bool {
    fills
        .iter()
        .any(|&(a, e, p, ordered)| a < e && a < end && dst < e && p > at && !(ordered && dst <= a && e <= end))
}

/// With [`order_copy_fills`]: whether every one of `fills` that touches
/// the destination `[dst, end)` of the copy at place `at`
/// ([`fill_touches`]) is a fill of upload memory lying whole in it: one
/// that a copy fill would not have refused, had its destination been
/// noted when it was recorded ([`copy_fill_wanted`]). Pure, for testing.
fn touched_by_plain_fills_only(fills: &[FillAt], dst: usize, end: usize, at: usize) -> bool {
    fills
        .iter()
        .filter(|&&f| fill_touches(&[f], dst, end, at))
        .all(|&(a, e, _, ordered)| !ordered && dst <= a && e <= end)
}

/// With [`order_copy_fills`]: of a submission's title buffer copies done
/// on the card so far (`done`: destination, source, bytes, in order), the
/// first whose destination holds `[src, src + len)` whole, and the title
/// address in its source of the fill's first byte. The card copies the
/// source's card side there into the destination's copy, behind the
/// submission's sends and ahead of its lists; a fill copied on the card
/// from the same bytes in the list before (the sends' list, after the
/// sends) takes what the copy writes: nothing of the submission writes
/// the source or the destination on the card between the two
/// ([`copy_alone`]: no other copy writes either; the source copy's sends
/// are all ahead of both). Pure, for testing.
fn copy_fill_source(done: impl Iterator<Item = (usize, usize, usize)>, src: usize, len: usize) -> Option<(usize, usize)> {
    let end = src.checked_add(len).filter(|_| len > 0)?;
    done.enumerate()
        .find(|&(_, (d, _, n))| d <= src && d.checked_add(n).is_some_and(|e| end <= e))
        .map(|(k, (d, s, _))| (k, s + (src - d)))
}

/// With [`order_copy_fills`]: the host copy (`Shadow::id`) whose card copy
/// destination in the air (`copied`, the line's) holds `[src, end)` whole,
/// if only that copy's flights declared those bytes (`owners`): a fill of
/// them waits for nothing, it is copied on the card from that copy's
/// buffer, behind those flights on the queue, as a fill on the card is
/// from its copy. Until the landing nothing on the CPU writes that copy
/// there (declared written: refreshes leave it alone), and the copy wrote
/// every byte of it. Pure, for testing.
fn copied_holder(copied: &[crate::shadow::Owner], owners: &[crate::shadow::Owner], src: usize, end: usize) -> Option<u64> {
    if src >= end {
        return None;
    }
    copied
        .iter()
        .find(|&&(a, e, _)| a <= src && end <= e)
        .map(|&(_, _, id)| id)
        .filter(|&id| crate::shadow::fill_owned(owners, id, src, end) == Some(true))
}

/// With [`order_copy_fills`]: whether a fill of `[src, end)` with no card
/// copy to take it from waits for flights: a flight the submission's look
/// at the line saw (`air`) may write it, and one in the line now
/// (`written`, the line's) still may. Flights only land after the look,
/// so one that is in `written` is in `air`; one in `air` alone has landed.
/// Pure, for testing.
fn copy_fill_waits(air: &[crate::shadow::Owner], written: &[(usize, usize)], src: usize, end: usize) -> bool {
    crate::shadow::fill_owned(air, 0, src, end).is_some() && touches(written, src, end)
}

/// With [`order_copy_fills`]: the first card copy candidate refused because
/// another step of its submission touches its destination, said once with
/// those steps (`copies` with their places, `others` with what they are and
/// their places, `fills`).
fn say_touched(
    (dst, src, len): (usize, usize, usize),
    at: usize,
    (copies, copy_at): (&[(usize, usize, usize)], &[usize]),
    (others, kinds): (&[(usize, usize)], &[(&'static str, usize)]),
    fills: &[FillAt],
) {
    static SAID: std::sync::Once = std::sync::Once::new();
    if SAID.is_completed() {
        return;
    }
    let end = dst.saturating_add(len);
    let side = |p: usize| if p < at { "before" } else { "after" };
    // Those that refuse it first, then fills that do not.
    let mut touching: Vec<(bool, String)> = Vec::new();
    for (&(a, e), &(kind, p)) in others.iter().zip(kinds) {
        if a < end && dst < e {
            touching.push((true, format!("{kind} {a:#x}..{e:#x} at step {p} ({} the copy)", side(p))));
        }
    }
    for (&(d, s, n), &p) in copies.iter().zip(copy_at) {
        if p != at && (overlap(dst, len, s, n) || overlap(dst, len, d, n)) {
            touching.push((true, format!("a title buffer copy {s:#x} to {d:#x} ({n} bytes) at step {p}")));
        }
    }
    for &fill in fills.iter().filter(|f| f.0 < end && dst < f.1) {
        let (a, e, p, ordered) = fill;
        let kind = if ordered { "a fill into memory the card copies into" } else { "a fill of upload memory" };
        let refuses = fill_touches(&[fill], dst, end, at);
        touching.push((refuses, format!("{kind} {a:#x}..{e:#x} at step {p} ({} the copy)", side(p))));
    }
    touching.sort_by_key(|t| !t.0);
    let refusing = touching.iter().filter(|t| t.0).count();
    let touching: Vec<String> = touching.into_iter().map(|t| t.1).collect();
    let shown = touching.len().min(8);
    SAID.call_once(|| {
        tracing::info!(
            dst = format_args!("{dst:#x}"),
            src = format_args!("{src:#x}"),
            len,
            at,
            touching = touching.len(),
            refusing,
            listed = touching[..shown].join("; "),
            "a card copy's destination is touched by other steps of its submission (VICTORY_SETTLE_ORDER copy_fills; \
             said once)"
        );
    });
}

/// What [`order_aliased`] (`rule`; off: as without the bit) says of a
/// card copy's destination: `others`, the host copies but the
/// destination's that hold bytes of it (`crate::shadow::alias_holder_copies`);
/// `elsewhere`, whether the submission refreshes another host copy over
/// it. `Ok(false)`: no other copy; `Ok(true)`: other copies, taken; else
/// why not ([`CC_ALIAS`]: refreshed by the submission, or any other copy
/// with the rule off; [`CC_ALIAS_IN_PLACE`]). Pure, for testing.
fn alias_rule(rule: bool, others: &[crate::shadow::Holder], elsewhere: bool) -> Result<bool, u8> {
    if elsewhere {
        return Err(CC_ALIAS);
    }
    if others.is_empty() {
        return Ok(false);
    }
    if !rule {
        return Err(CC_ALIAS);
    }
    // Its shaders read title memory itself, with no refresh to wait.
    if others.iter().any(|o| o.in_place) {
        return Err(CC_ALIAS_IN_PLACE);
    }
    Ok(true)
}

/// [`alias_rule`]'s verdict on a card copy (`copy`: destination, source,
/// bytes) into `d` with other host copies of its destination (`others`)
/// or a refresh of another copy over it in the submission (`elsewhere`:
/// the refresh, and whether it stands before the copy): counted, and the
/// first of each verdict said with what the copies are.
fn say_alias(
    ruled: &Result<bool, u8>,
    (dst, src, len): (usize, usize, usize),
    d: &crate::shadow::Shadow,
    others: &[crate::shadow::Holder],
    elsewhere: Option<(crate::shadow::Owner, bool)>,
) {
    if *ruled == Ok(true) {
        let add = |at: usize, n: usize| ORDER_CARD_COPIES[at].fetch_add(n as u64, Ordering::Relaxed);
        add(CC_ALIAS_TAKEN, 1);
        add(CC_ALIAS_OTHERS, others.len());
        add(CC_ALIAS_WINDOWS, others.iter().filter(|o| o.window).count());
        add(CC_ALIAS_CARDED, others.iter().filter(|o| o.carded).count());
    }
    static SAID: [std::sync::Once; 3] = [const { std::sync::Once::new() }; 3];
    let (k, verdict) = match ruled {
        Ok(_) => (0, "taken: done on the card into the destination's copy, the others wait for its landing"),
        Err(CC_ALIAS_IN_PLACE) => (1, "refused: another copy is title memory in place"),
        Err(_) => (2, "refused: the submission refreshes another copy over it"),
    };
    SAID[k].call_once(|| {
        let ((start, n), carded) = (d.span(), d.carded());
        let listed: Vec<String> = others
            .iter()
            .take(6)
            .map(|o| {
                format!(
                    "{:#x}+{:#x} (copy {}{}{}{})",
                    o.start,
                    o.end - o.start,
                    o.id,
                    if o.window { ", window" } else { ", title buffer" },
                    if o.carded { ", card" } else { ", PC" },
                    if o.in_place { ", in place" } else { "" }
                )
            })
            .collect();
        let refresh = elsewhere.map(|((a, e, of), before)| {
            format!("copy {of} {a:#x}..{e:#x}, {} the copy", if before { "before" } else { "after" })
        });
        tracing::info!(
            dst = format_args!("{dst:#x}"),
            src = format_args!("{src:#x}"),
            len,
            destination_copy = format_args!("{} {start:#x}+{n:#x} card {carded}", d.id()),
            others = others.len(),
            listed = listed.join("; "),
            refreshed = refresh.as_deref().unwrap_or("none"),
            "a card copy's destination has other host copies: {verdict} (VICTORY_SETTLE_ORDER aliased; said once)"
        );
    });
}

/// Whether copy `id` is refreshed over bytes of `[dst, end)`
/// (`refreshes`: from, to, copy; `refresh_at`: each one's place among the
/// submission's steps) before the step at `at` that no refresh of it after
/// that step takes again. A title buffer copy at `at` done on the card
/// writes the copy's buffer ahead of all the submission's lists, so a
/// step before it that reads those bytes would read the copy's result,
/// where on the CPU (and on the console) it reads the bytes before.
/// Refreshed after it too, the buffer holds the copy's result for every
/// list on the CPU as well, but only over what that later refresh takes:
/// a byte refreshed before and not after keeps the old value on the CPU.
/// (agent/settle2 asked only for any refresh after over the destination;
/// the aliased byte model found a byte that was refreshed before and kept
/// its old value on the CPU.) Pure, for testing.
fn read_before(refreshes: &[crate::shadow::Owner], refresh_at: &[usize], id: u64, dst: usize, end: usize, at: usize) -> bool {
    let over = |before: bool| {
        refreshes
            .iter()
            .zip(refresh_at)
            .filter(move |&(&(a, e, of), &p)| of == id && a < end && dst < e && p != at && (p < at) == before)
            .map(move |(&(a, e, _), _)| (a.max(dst), e.min(end)))
    };
    let mut after = Vec::new();
    join_ranges(&mut after, over(false));
    over(true).any(|(from, to)| {
        let i = after.partition_point(|r| r.1 <= from);
        !after.get(i).is_some_and(|r| r.0 <= from && to <= r.1)
    })
}

/// A fill done on the card ([`Step::CardFill`]): `Host::card_before`
/// copies `len` bytes at `src_offset` of `shadow`'s card side to `buffer`
/// at `dst_offset`.
struct CardFillDone {
    /// The same destination by CPU pointer, to identify fills done on the card.
    cpu_dst: usize,
    shadow: std::sync::Arc<crate::shadow::Shadow>,
    buffer: ID3D12Resource,
    dst_offset: u64,
    src_offset: u64,
    len: u64,
}

impl Batch {
    /// [`Step::CardFill`] at its step: on the card if only `shadow`'s own
    /// flights may write `[src, src + len)` and no title buffer copy of
    /// the submission writes it (the title's changed bytes are found and
    /// go up first, `Shadow::stage_exact`); as a plain fill if no flight
    /// may write it; else (another copy's flight, a title copy, the
    /// budgets ran out, a difference the write journal does not explain)
    /// after the flights that may write it have landed, as a plain fill.
    fn card_fill(
        &mut self,
        dst: usize,
        buffer: &ID3D12Resource,
        offset: u64,
        shadow: &std::sync::Arc<crate::shadow::Shadow>,
        src: usize,
        len: usize,
    ) {
        let end = src + len;
        let Some(order) = self.order.as_mut() else {
            fill_from_title(dst, src, len);
            return;
        };
        // After a card copy of the submission that writes it
        // (`order_copy_fills`).
        if order.copy_fill_from_source(dst, buffer, offset, src, len) {
            return;
        }
        let id = shadow.id();
        let air = order.in_air();
        let owned = crate::shadow::fill_owned(air, id, src, end);
        let Some(own) = owned else {
            fill_from_title(dst, src, len);
            return;
        };
        let why = if !own {
            FILLS_OTHER_COPY
        } else if touches(&order.copy_dsts, src, end) {
            FILLS_TITLE_COPY
        } else if !card_work_ready() {
            FILLS_BUDGET
        } else {
            let (runs, bytes) = (order.runs_left, order.bytes_left);
            #[cfg(feature = "diagnostics")]
            let mut staged = order_check_wanted().then(Vec::new);
            #[cfg(feature = "diagnostics")]
            let seq = crate::shadow::merge_seq();
            #[cfg(feature = "diagnostics")]
            let capture = staged.as_mut();
            #[cfg(not(feature = "diagnostics"))]
            let capture = None;
            let done = shadow.stage_exact(src, end, &mut order.runs_left, &mut order.bytes_left, capture);
            ORDER_FILLS[FILLS_RUNS].fetch_add((runs - order.runs_left) as u64, Ordering::Relaxed);
            ORDER_FILLS[FILLS_COMPARED].fetch_add((bytes - order.bytes_left) as u64, Ordering::Relaxed);
            if done.is_ok() {
                ORDER_FILLS[FILLS_CARD].fetch_add(1, Ordering::Relaxed);
                ORDER_FILLS[FILLS_CARD_BYTES].fetch_add(len as u64, Ordering::Relaxed);
                // A capture records the title's bytes for it: the card's,
                // which the list reads, are not in title memory yet.
                #[cfg(feature = "diagnostics")]
                {
                    crate::replay::read(src as u64, len);
                    if let Some(staged) = staged {
                        order_check_note(OrderCheck {
                            number: crate::shadow::prepared_now(),
                            id,
                            address: src,
                            dst,
                            staged,
                            seq,
                        });
                    }
                }
                order.card_fills.push(CardFillDone {
                    cpu_dst: dst,
                    shadow: shadow.clone(),
                    buffer: buffer.clone(),
                    dst_offset: offset,
                    src_offset: shadow.offset(src as u64),
                    len: len as u64,
                });
                return;
            }
            if done == Err(crate::shadow::StageWhy::Unexplained) { FILLS_UNEXPLAINED } else { FILLS_BUDGET }
        };
        // Should not be met after the submission's first wait (which waits
        // for the first two), but for the budgets and differences nothing
        // explains.
        ORDER_FILLS[why].fetch_add(1, Ordering::Relaxed);
        ORDER_FILLS[FILLS_FELL_BACK].fetch_add(1, Ordering::Relaxed);
        {
            static SAID: std::sync::Once = std::sync::Once::new();
            SAID.call_once(|| {
                tracing::warn!(
                    copy = id,
                    address = format_args!("{src:#x}"),
                    len,
                    why = match why {
                        FILLS_OTHER_COPY => "another copy's flight may write it",
                        FILLS_TITLE_COPY => "a title buffer copy of the submission writes it",
                        FILLS_UNEXPLAINED => "title memory differs from the copy where the write journal says nothing was written",
                        _ => "the changed runs or bytes to compare ran out, or no compare on the card",
                    },
                    "a fill of upload memory waits for flights after all (VICTORY_SETTLE_ORDER; said once)"
                );
            });
        }
        relay_wait(WHY_READ, |l| crate::shadow::fill_owned(&l.owners, id, src, end).is_none());
        // Title memory changed under the submission's one asking.
        crate::watch::ask_once_end();
        fill_from_title(dst, src, len);
    }

    /// [`Step::CopyFill`] at its step: with [`order_copy_fills`], copied on
    /// the card from where a card copy of the submission before it takes
    /// its bytes ([`copy_fill_source`]), or from the copy of a card copy
    /// destination in the air that alone declared them ([`copied_holder`]);
    /// else as a fill of upload memory: plain if no flight in the air may
    /// write its bytes, after the flights that may have landed if one may
    /// (should not be met: the submission's first wait looked at the same).
    fn copy_fill(&mut self, dst: usize, buffer: &ID3D12Resource, offset: u64, src: usize, len: usize) {
        let end = src + len;
        let count = |at: usize, n: u64| ORDER_COPY_FILLS[at].fetch_add(n, Ordering::Relaxed);
        let Some(order) = self.order.as_mut().filter(|_| order_copy_fills()) else {
            count(CF_PLAIN, 1);
            fill_from_title(dst, src, len);
            return;
        };
        if order.copy_fill_from_source(dst, buffer, offset, src, len) {
            return;
        }
        let taken = (|| {
            order.in_air();
            let (air, copied) = (order.air.as_deref().unwrap_or_default(), order.copied.as_deref().unwrap_or_default());
            if touches(&order.copy_dsts, src, end) {
                return None;
            }
            // With `order_holders` any host copy a card copy in the air
            // wrote there holds its bytes: the one found, if it is one.
            let id = if order_holders() {
                None
            } else {
                Some(copied_holder(copied, air, src, end)?)
            };
            let d = crate::shadow::existing(src as u64, len as u64).filter(|d| {
                let (start, n) = d.span();
                id.is_none_or(|id| d.id() == id) && start <= src as u64 && end as u64 <= start + n
            })?;
            (id.is_some() || copied_holder_is(copied, air, src, end, d.id())).then_some(d)
        })();
        if let Some(d) = taken {
            order.take_copy_fill(d, src, CF_FROM_COPIED, dst, buffer, offset, src, len);
            return;
        }
        // A flight the look saw may have landed since: then there is
        // nothing to wait for, as if the look had been taken now.
        if copy_fill_waits(order.in_air(), &line().written, src, end) {
            count(CF_WAITED, 1);
            relay_wait(WHY_READ, |l| !touches(&l.written, src, end));
            // Title memory changed under the submission's one asking.
            crate::watch::ask_once_end();
        } else {
            count(CF_PLAIN, 1);
        }
        fill_from_title(dst, src, len);
    }

    /// [`Step::Copy`] at its step, with [`settle_order`]'s copies bit:
    /// whether it was done here. Into bytes that only the flights of the
    /// copy in the card's memory holding them may write, it is put in
    /// order with them (`Shadow::copy_in_order`); if no flight may write
    /// its source or destination it is left to the caller, as without the
    /// switch; else (should not be met after the submission's first wait,
    /// which looked at the same) the flights that may write either are
    /// waited for first, and the caller copies.
    ///
    /// With [`order_card_copies`], first: a copy that has what doing it
    /// on the card takes ([`Cand`]) goes through [`Batch::card_copy`].
    fn copy_in_order(&mut self, dst: usize, src: usize, len: usize) -> CopyDone {
        let Some(order) = self.order.as_mut().filter(|_| order_copies() || order_card_copies()) else {
            return CopyDone::Caller;
        };
        let ordinal = order.next_copy;
        order.next_copy += 1;
        if order_card_copies()
            && let Some(on_card) = self.card_copy(dst, src, len, ordinal)
        {
            return if on_card { CopyDone::OnCard } else { CopyDone::Caller };
        }
        let Some(order) = self.order.as_mut().filter(|_| order_copies()) else {
            return CopyDone::Caller;
        };
        let air = order.in_air();
        // Copy 0 is no copy: any entry touching a span is another's.
        let (source, into) = (
            crate::shadow::fill_owned(air, 0, src, src + len).is_some(),
            crate::shadow::fill_owned(air, 0, dst, dst + len).is_some(),
        );
        if !source && !into {
            return CopyDone::Caller;
        }
        if !source
            && let Some(shadow) = crate::shadow::order_holder(dst, len)
            && crate::shadow::fill_owned(air, shadow.id(), dst, dst + len) == Some(true)
        {
            if shadow.copy_in_order(dst, src, len) {
                ORDER_COPIES[COPIES_ORDERED].fetch_add(1, Ordering::Relaxed);
                ORDER_COPIES[COPIES_ORDERED_BYTES].fetch_add(len as u64, Ordering::Relaxed);
            } else {
                ORDER_COPIES[COPIES_UNREADABLE].fetch_add(1, Ordering::Relaxed);
            }
            return CopyDone::Here;
        }
        ORDER_COPIES[COPIES_FELL_BACK].fetch_add(1, Ordering::Relaxed);
        {
            static SAID: std::sync::Once = std::sync::Once::new();
            SAID.call_once(|| {
                tracing::warn!(
                    dst = format_args!("{dst:#x}"),
                    src = format_args!("{src:#x}"),
                    len,
                    source,
                    "a title buffer copy waits for flights while being prepared after all (VICTORY_SETTLE_ORDER; said once)"
                );
            });
        }
        relay_wait(WHY_READ, |l| !touches(&l.written, src, src + len) && !touches(&l.written, dst, dst + len));
        // Title memory changed under the submission's one asking.
        crate::watch::ask_once_end();
        CopyDone::Caller
    }

    /// [`Step::Copy`] number `ordinal` of the submission at its step, with
    /// [`order_card_copies`]: `None` if it has no [`Cand`] (the caller goes
    /// on as without the bit); else whether it was done on the card.
    ///
    /// If no flight in the air may write its source or destination any
    /// more, it is left to the caller (a plain copy, [`CC_LANDED`]). If
    /// only its source copy's own flights may write the source, nothing
    /// may write the destination (with [`order_chains`]: nothing but
    /// earlier card copies into the same host copy, [`chained`]; they
    /// stay declared, and this copy is recorded behind them on the
    /// queue), and the budgets hold: the title's
    /// changed bytes of the source go up first (`Shadow::stage_exact`),
    /// the destination's host copy is brought up to date (its changed
    /// bytes go up too, if it is in the card's memory) and declared
    /// written by this submission (`Shadow::writing`), and the copy is
    /// noted for `Host::card_before`, which records it behind those sends.
    /// With [`order_holders`] the same for every holder of the destination
    /// the candidate named, over what it holds of it. Title memory is not
    /// written here: the flight's landing merges the
    /// copy's bytes into it. Else (counted, should stay near 0) the
    /// flights that may write either are waited for, and the caller
    /// copies.
    fn card_copy(&mut self, dst: usize, src: usize, len: usize, ordinal: usize) -> Option<bool> {
        let order = self.order.as_mut()?;
        let cand = order.cand.get(ordinal)?.as_ref().ok()?;
        let (s, d, aliased) = (cand.s.clone(), cand.d.clone(), cand.aliased);
        let (end, dst_end) = (src.checked_add(len)?, dst.checked_add(len)?);
        // The holders it writes too (`order_holders`).
        let also = holder_parts(&cand.holders, dst, dst_end);
        let also_bytes: usize = also.iter().map(|(_, _, n)| n).sum();
        order.in_air();
        let (air, copied) = (order.air.as_deref().unwrap_or_default(), order.copied.as_deref().unwrap_or_default());
        // Copy 0 is no copy: any entry touching a span is another's.
        let (source, into) = (
            crate::shadow::fill_owned(air, 0, src, end).is_some(),
            crate::shadow::fill_owned(air, 0, dst, dst_end).is_some(),
        );
        if !source && !into {
            ORDER_CARD_COPIES[CC_LANDED].fetch_add(1, Ordering::Relaxed);
            return Some(false);
        }
        // Behind earlier card copies into the same host copy, on the queue
        // (with `order_holders` not behind any that wrote holders there,
        // and not when it writes holders itself: `order_holders`).
        let behind = into && order_chains() && chained(air, copied, d.id(), dst, dst_end);
        let room = |shadow: &crate::shadow::Shadow| {
            let (start, len) = shadow.span();
            // SAFETY: a plain query of a live buffer.
            (start, len, unsafe { shadow.buffer.GetDesc() }.Width)
        };
        let why = if (into && (!behind || !also.is_empty()))
            || crate::shadow::fill_owned(air, s.id(), src, end) != Some(true)
        {
            CC_FB_AIR
        } else if !card_work_ready() {
            CC_FB_NO_WORK
        } else if order.copies_left == 0 || order.copy_bytes_left < len + also_bytes {
            CC_FB_COPY_BUDGET
        } else if order.used_as_src.contains(&(d.buffer.as_raw() as usize))
            || order.used_as_dst.contains(&(s.buffer.as_raw() as usize))
            || also.iter().any(|(o, _, _)| {
                order.used_as_src.contains(&(o.buffer.as_raw() as usize)) || o.buffer.as_raw() == s.buffer.as_raw()
            })
        {
            CC_FB_CHAIN
        } else if s.buffer.as_raw() == d.buffer.as_raw()
            || card_copy_region(room(&s), room(&d), src as u64, dst as u64, len as u64).is_none()
            || also.iter().any(|(o, at, n)| {
                o.buffer.as_raw() == d.buffer.as_raw()
                    || card_copy_region(room(&s), room(o), (src + (at - dst)) as u64, *at as u64, *n as u64).is_none()
            })
        {
            CC_FB_BOUNDS
        } else {
            match s.stage_exact(src, end, &mut order.runs_left, &mut order.bytes_left, None) {
                Ok(()) => {
                    // The destination's copy holds title memory there
                    // (sent up first if it is on the card), then is
                    // declared written: no refresh writes it until the
                    // landing, which merges the copy's bytes by difference.
                    // Behind earlier card copies, what they declared is
                    // left alone by both (`Shadow::update` goes around
                    // declared ranges; `Shadow::writing` snapshots only
                    // what no range declared).
                    // With `order_holders` each holder the same way, over
                    // what it holds of the destination.
                    let all = std::iter::once((&d, dst, len)).chain(also.iter().map(|(o, at, n)| (o, *at, *n)));
                    for (o, at, n) in all {
                        Self::update(o, at, at + n);
                        o.writing(at, n);
                        order.used_as_dst.push(o.buffer.as_raw() as usize);
                        match order.extra.iter_mut().find(|(x, _)| std::sync::Arc::ptr_eq(x, o)) {
                            Some((_, ranges)) => ranges.push((at, at + n)),
                            None => order.extra.push((o.clone(), vec![(at, at + n)])),
                        }
                    }
                    order.copies_left -= 1;
                    order.copy_bytes_left -= len + also_bytes;
                    order.used_as_src.push(s.buffer.as_raw() as usize);
                    if !also.is_empty() {
                        ORDER_CARD_COPIES[CC_HOLDER_WRITES].fetch_add(also.len() as u64, Ordering::Relaxed);
                        ORDER_CARD_COPIES[CC_HOLDER_BYTES].fetch_add(also_bytes as u64, Ordering::Relaxed);
                    }
                    order.card_copies.push(CardCopyDone { s, src, d, dst, len, also });
                    ORDER_CARD_COPIES[CC_DONE].fetch_add(1, Ordering::Relaxed);
                    ORDER_CARD_COPIES[CC_BYTES].fetch_add(len as u64, Ordering::Relaxed);
                    if behind {
                        ORDER_CARD_COPIES[CC_CHAINED].fetch_add(1, Ordering::Relaxed);
                    }
                    if aliased {
                        ORDER_CARD_COPIES[CC_ALIAS_DONE].fetch_add(1, Ordering::Relaxed);
                    }
                    return Some(true);
                }
                Err(crate::shadow::StageWhy::RunsCap) => CC_FB_RUNS,
                Err(crate::shadow::StageWhy::Budget) => CC_FB_COMPARE,
                Err(crate::shadow::StageWhy::Unexplained) => CC_FB_UNEXPLAINED,
            }
        };
        ORDER_CARD_COPIES[CC_FELL_BACK].fetch_add(1, Ordering::Relaxed);
        ORDER_CARD_COPIES[why].fetch_add(1, Ordering::Relaxed);
        {
            static SAID: std::sync::Once = std::sync::Once::new();
            SAID.call_once(|| {
                tracing::warn!(
                    dst = format_args!("{dst:#x}"),
                    src = format_args!("{src:#x}"),
                    len,
                    why = match why {
                        CC_FB_RUNS => "the source had more changed runs than were left",
                        CC_FB_COMPARE => "the bytes to compare ran out",
                        CC_FB_UNEXPLAINED => "the source differs where the write journal says nothing was written",
                        CC_FB_CHAIN => "a buffer would be both a source and a destination of the submission's card copies",
                        CC_FB_COPY_BUDGET => "the submission's card copies ran out",
                        CC_FB_AIR => "another copy's flight may write the source, or a flight the destination",
                        CC_FB_NO_WORK => "no card work",
                        _ => "its bounds",
                    },
                    "a title buffer copy to be done on the card waits for flights after all (VICTORY_SETTLE_ORDER; said once)"
                );
            });
        }
        relay_wait(WHY_READ, |l| !touches(&l.written, src, end) && !touches(&l.written, dst, dst_end));
        // Title memory changed under the submission's one asking.
        crate::watch::ask_once_end();
        Some(false)
    }

    fn add(&mut self, shadow: &std::sync::Arc<crate::shadow::Shadow>, address: usize, len: usize) {
        let end = address + len;
        let key = std::sync::Arc::as_ptr(shadow) as usize;
        match self.index.get(&key) {
            Some(&at) => {
                let r = &mut self.refreshes[at];
                (r.1, r.2) = (r.1.min(address), r.2.max(end));
            }
            None => {
                self.index.insert(key, self.refreshes.len());
                self.refreshes.push((shadow.clone(), address, end));
            }
        }
    }

    /// Before shaders are given a range of `shadow`'s copy: its pending
    /// refresh is done, the others stay pending.
    fn flush_one(&mut self, shadow: &std::sync::Arc<crate::shadow::Shadow>) {
        let Some(at) = self.index.remove(&(std::sync::Arc::as_ptr(shadow) as usize)) else {
            return;
        };
        let (shadow, from, to) = self.refreshes.swap_remove(at);
        // The last entry took its place.
        if let Some(moved) = self.refreshes.get(at) {
            self.index.insert(std::sync::Arc::as_ptr(&moved.0) as usize, at);
        }
        #[cfg(feature = "diagnostics")]
        let _timed = PrepTimer::new(PREP_FLUSH_ONE);
        Self::update(&shadow, from, to);
    }

    /// Brings `[from, to)` of a copy up to date, timed.
    fn update(shadow: &crate::shadow::Shadow, from: usize, to: usize) {
        let started = std::time::Instant::now();
        let copied = shadow.update(from, to - from);
        let us = started.elapsed().as_micros() as u64;
        #[cfg(feature = "diagnostics")]
        crate::copystat::range(from, to - from, us, 0);
        PREPARING[0].fetch_add(us, Ordering::Relaxed);
        PREPARING[1].fetch_add(copied as u64, Ordering::Relaxed);
    }

    /// Whether `staging` is still to be refreshed in this submission (and
    /// notes it refreshed).
    fn texture_due<T>(&mut self, staging: &std::sync::Arc<T>) -> bool {
        self.textures.insert(std::sync::Arc::as_ptr(staging) as *const () as usize)
    }

    /// Before a step that writes title memory: pending refreshes are done
    /// first, and textures are checked again after it.
    fn title_written(&mut self) {
        #[cfg(feature = "diagnostics")]
        let _timed = PrepTimer::new(PREP_TITLE_WRITTEN);
        self.flush();
        self.textures.clear();
    }

    fn flush(&mut self) {
        self.index.clear();
        // One write-watch asking for the copies that lie close together,
        // not one per copy.
        let ahead = self.refreshes.len() > 1;
        if ahead {
            let started = std::time::Instant::now();
            let ranges: Vec<(usize, usize)> = self
                .refreshes
                .iter()
                .filter(|r| !r.0.unwatched())
                .map(|r| (r.1, r.2))
                .collect();
            crate::watch::ask_ahead(&ranges);
            PREPARING[0].fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
        }
        if wide_refresh() && self.refreshes.len() >= 4 {
            // Each copy on its own, several at a time: a copy's refresh
            // writes that copy and reads title memory, nothing of another's.
            // The time counted is the time it took, not the threads' sum.
            let started = std::time::Instant::now();
            let before = PREPARING[0].load(Ordering::Relaxed);
            let jobs: Vec<Box<dyn FnOnce() + Send>> = self
                .refreshes
                .drain(..)
                .map(|(shadow, from, to)| Box::new(move || Self::update(&shadow, from, to)) as Box<dyn FnOnce() + Send>)
                .collect();
            crate::shadow::wide_run(jobs);
            let summed = PREPARING[0].load(Ordering::Relaxed).saturating_sub(before);
            PREPARING[0].fetch_sub(summed.saturating_sub(started.elapsed().as_micros() as u64), Ordering::Relaxed);
        } else {
            for (shadow, from, to) in self.refreshes.drain(..) {
                Self::update(&shadow, from, to);
            }
        }
        if ahead {
            crate::watch::ask_ahead_done();
        }
    }
}

/// Copies title memory at submission. The ranges were checked against their
/// resources when recorded, but the title may since have unmapped pages of
/// them (tiled memory, page mappings), which read as zeros here; a title
/// destination (`title_dst`) that is not all mapped is left alone.
///
/// The source is read through the kernel (`ReadProcessMemory`), which
/// reports an unmapped page instead of faulting. Asking `VirtualQuery` first
/// cost about 2 ms per copy in the title's big pools (it walks the page
/// tables to the region's end), which made copies run at 100-200 MB/s.
pub(crate) fn copy_mapped(dst: *mut u8, src: *const u8, len: usize, title_dst: bool) {
    // A capture records what is read of title memory, and notes what we
    // write into it (`crate::replay`).
    #[cfg(feature = "diagnostics")]
    let _noted = crate::replay::Copying::new(src as u64, dst as u64, len, title_dst);
    #[cfg(feature = "diagnostics")]
    match crate::copystat::mode() {
        1 => {
            // SAFETY: timing only: the caller vouches for the source.
            unsafe { std::ptr::copy(src, dst, len) };
            return;
        }
        2 => return,
        _ => {}
    }
    if len == 0 {
        return;
    }
    // A title destination that is not all mapped is left alone. Asking
    // Windows first (`VirtualQuery`) walks the page tables to the end of
    // the destination's region: in the title's big blocks that is
    // milliseconds a copy, and it was a seventh of the submitting thread's
    // time in gameplay (run 60: 71 of 500 looks). The kernel's copy below
    // says the same when it fails, so the question is only asked then.
    // `VICTORY_COPY_ASK=1` asks first, as before.
    static ASK: OnceLock<bool> = OnceLock::new();
    let ask_first = title_dst
        && *ASK.get_or_init(|| std::env::var_os("VICTORY_COPY_ASK").is_some_and(|v| v == "1"));
    if ask_first && !crate::texture::committed(dst, len) {
        return;
    }
    // A write of ours into title memory, for the race check.
    #[cfg(feature = "diagnostics")]
    let _ours = title_dst.then(crate::title_race::ours).flatten();
    if title_dst {
        // The kernel writes the destination: it must not be guarded.
        crate::watch::writing(dst as usize, len);
    }
    #[cfg(feature = "diagnostics")]
    let moved = std::time::Instant::now();
    let whole = read(src, dst, len, title_dst);
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(crate::copystat::C::MoveUs, moved.elapsed().as_micros() as u64);
    if whole {
        return;
    }
    // The copy failed: a source page is not there, or the destination is
    // not all mapped. Then the destination stays as it is (the kernel may
    // have written its first pages).
    if title_dst && !ask_first && !crate::texture::committed(dst, len) {
        return;
    }
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(crate::copystat::C::Fallbacks, 1);
    #[cfg(feature = "diagnostics")]
    let sparse = std::time::Instant::now();
    if !title_dst && len >= 64 << 10 {
        read_sparse(src, dst, len);
    } else {
        read_pieces(src, dst, len, title_dst);
    }
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(crate::copystat::C::SparseUs, sparse.elapsed().as_micros() as u64);
}

/// Linux: as Windows' below, the region table standing for `VirtualQuery`
/// (`victory_loader::linux::vm::query`, which asks the kernel for memory
/// outside the table): what is not committed, or cannot be read, is zeros
/// in one step. Piece by piece ([`read_pieces`]: two kernel calls per
/// 4 KiB page that cannot be read) it was most of the copies' time in the
/// world, 381 ms a frame for 1,186 MB of zeros (fork run 2).
/// `VICTORY_SPARSE_TABLE=0` reads piece by piece, as before.
#[cfg(not(windows))]
fn read_sparse(src: *const u8, dst: *mut u8, len: usize) {
    use victory_loader::linux::vm;
    static TABLE: OnceLock<bool> = OnceLock::new();
    if !*TABLE.get_or_init(|| std::env::var_os("VICTORY_SPARSE_TABLE").is_none_or(|v| v != "0")) {
        read_pieces(src, dst, len, false);
        return;
    }
    let mut offset = 0;
    while offset < len {
        let at = src.wrapping_add(offset);
        let to = dst.wrapping_add(offset);
        let remaining = len - offset;
        let Ok(info) = vm::query(at as usize) else {
            read_pieces(at, to, remaining, false);
            break;
        };
        let n = (info.base_address + info.region_size).saturating_sub(at as usize).min(remaining);
        if n == 0 {
            read_pieces(at, to, remaining, false);
            break;
        }
        let readable = info.state == vm::MEM_COMMIT
            && vm::native_protect(info.protect).is_some_and(|p| p & libc::PROT_READ != 0);
        if !readable {
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::Unmapped, n as u64);
            // SAFETY: this path is only used with a writable host destination.
            unsafe { to.write_bytes(0, n) };
        } else if !read(at, to, n, false) {
            // A mapping may change between query and read.
            read_pieces(at, to, n, false);
        }
        offset += n;
    }
}

/// After a failed bulk read into host memory, skip contiguous holes. Never
/// cache the query across copies: the title may remap the same address.
#[cfg(windows)]
fn read_sparse(src: *const u8, dst: *mut u8, len: usize) {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_NOACCESS, VirtualQuery,
    };
    let mut offset = 0;
    while offset < len {
        let at = src.wrapping_add(offset);
        let to = dst.wrapping_add(offset);
        let remaining = len - offset;
        // SAFETY: the query inspects an address and fills a local structure.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        let size = unsafe { VirtualQuery(at.cast(), &mut info, size_of_val(&info)) };
        let n = (info.BaseAddress as usize).saturating_add(info.RegionSize)
            .saturating_sub(at as usize).min(remaining);
        if size != size_of_val(&info) || n == 0 {
            read_pieces(at, to, remaining, false);
            break;
        }
        if info.State != MEM_COMMIT || info.Protect == PAGE_NOACCESS {
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::Unmapped, n as u64);
            // SAFETY: this path is only used with a writable host destination.
            unsafe { to.write_bytes(0, n) };
        } else if !read(at, to, n, false) {
            // A mapping may change between query and read.
            read_pieces(at, to, n, false);
        }
        offset += n;
    }
}

/// The parts of title memory `[from, to)` that can be read, in order, as
/// [`read_sparse`] finds them (one look at the region table a region, not
/// a kernel call a piece): what `Shadow::stage_exact` compares. Where the
/// table cannot say, the rest as one part (the reads then tell).
#[cfg(not(windows))]
pub(crate) fn readable_spans(from: usize, to: usize) -> Vec<(usize, usize)> {
    use victory_loader::linux::vm;
    let mut spans: Vec<(usize, usize)> = Vec::new();
    let mut at = from;
    while at < to {
        let Ok(info) = vm::query(at) else {
            spans.push((at, to));
            break;
        };
        let n = (info.base_address + info.region_size).saturating_sub(at).min(to - at);
        if n == 0 {
            spans.push((at, to));
            break;
        }
        let readable = info.state == vm::MEM_COMMIT
            && vm::native_protect(info.protect).is_some_and(|p| p & libc::PROT_READ != 0);
        if readable {
            match spans.last_mut() {
                Some(last) if last.1 == at => last.1 = at + n,
                _ => spans.push((at, at + n)),
            }
        }
        at += n;
    }
    spans
}

/// Windows: all of it (the reads tell what cannot be read).
#[cfg(windows)]
pub(crate) fn readable_spans(from: usize, to: usize) -> Vec<(usize, usize)> {
    if from < to { vec![(from, to)] } else { Vec::new() }
}

fn read_pieces(src: *const u8, dst: *mut u8, len: usize, title_dst: bool) {
    // Something is unmapped: page by page (64 KiB, then 4 KiB in a piece
    // that fails), zeros for what cannot be read.
    for_pieces(src as usize, len, 64 << 10, |at, n| {
        let to = dst.wrapping_add(at - src as usize);
        if !read(at as *const u8, to, n, title_dst) {
            for_pieces(at, n, 4 << 10, |at, n| {
                let to = dst.wrapping_add(at - src as usize);
                if !read(at as *const u8, to, n, title_dst) {
                    #[cfg(feature = "diagnostics")]
                    crate::copystat::add(crate::copystat::C::Unmapped, n as u64);
                    // SAFETY: inside the destination, which is mapped.
                    unsafe { to.write_bytes(0, n) };
                }
            });
        }
    });
}

/// Reads title memory at `src` into `dst`; false if a page of it is not
/// readable.
pub(crate) fn read_into(src: *const u8, dst: &mut [u8]) -> bool {
    #[cfg(feature = "diagnostics")]
    crate::replay::read(src as u64, dst.len());
    read(src, dst.as_mut_ptr(), dst.len(), false)
}

/// A fill of our memory `dst` from title memory `src` ([`copy_mapped`]);
/// with the race check, a guarded block written while it is read is
/// counted torn (`crate::title_race`).
fn fill_from_title(dst: usize, src: usize, len: usize) {
    #[cfg(feature = "diagnostics")]
    let race = crate::title_race::refresh_begin(src, src + len);
    copy_mapped(dst as *mut u8, src as *const u8, len, false);
    #[cfg(feature = "diagnostics")]
    if let Some(race) = race {
        crate::title_race::refresh_end(race, crate::title_race::Reader::Fill, src, src + len);
    }
}

/// [`read_into`] that a capture does not record: a look of the race check
/// (`crate::title_race`), not a read the lists depend on.
#[cfg(feature = "diagnostics")]
pub(crate) fn read_quiet(src: *const u8, dst: &mut [u8]) -> bool {
    read(src, dst.as_mut_ptr(), dst.len(), false)
}

/// Copies `len` bytes from `src` to `dst` unless a source page is not
/// readable.
#[cfg(windows)]
fn read(src: *const u8, dst: *mut u8, len: usize, _title_dst: bool) -> bool {
    use windows_sys::Win32::System::Diagnostics::Debug::ReadProcessMemory;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut done = 0;
    // SAFETY: the destination is mapped writable memory of `len` bytes; the
    // kernel checks the source.
    unsafe { ReadProcessMemory(GetCurrentProcess(), src.cast(), dst.cast(), len, &mut done) != 0 }
}

/// Copies `len` bytes from `src` to `dst` unless a page of either is not
/// accessible; `title_dst` when the destination is title memory, not ours.
///
/// The kernel copies (`process_vm_readv` on this process), as Windows'
/// `ReadProcessMemory` does: a page the title unmaps between the check and
/// the copy ends the copy short instead of faulting. A plain copy faulted
/// there and ended runs ab-base2, glasslive, nvcold and pbwait (signal 11
/// in libc's memcpy on title-main, called from the texture fingerprint of
/// the pass over textures picked by index: the title streams textures out
/// while we look at them). Ranges that overlap are copied as before.
#[cfg(not(windows))]
fn read(src: *const u8, dst: *mut u8, len: usize, title_dst: bool) -> bool {
    read_as(src, dst, len, title_dst, read_fast())
}

/// How [`read`] looks before the kernel copies (`VICTORY_READ_FAST`).
///
/// Unset or 0, as before: every page of the source and of the destination
/// is looked at first ([`readable`]), two more kernel calls, two
/// allocations and two `getpid` calls a read. That was the busiest
/// submitting thread's ~5 ms more CPU and ~8 ms more 'moves' a frame since
/// the kernel copy (f8d8d2d4): ~12,000 title copies a frame, most of a few
/// hundred bytes, and the settles' reads.
///
/// 1: the source is not looked at (the kernel's copy of a page it cannot
/// read stops short, which is what the look would have said, and it never
/// faults: the race f8d8d2d4 closed stays closed), nor a host destination
/// (ours and mapped); a title destination still is, so that one not all
/// there is left alone as before. Looks put the pages on the stack, not in
/// two allocations, and the process id is asked once.
///
/// 2: a title destination is not looked at either: the kernel's copy then
/// writes the pages before its first one that cannot be written and ends
/// short (with 0 and 1 such a destination is left alone, unless the title
/// unmaps it meanwhile).
///
/// What fails costs more with 1 and 2: a source with a hole is copied up to
/// the hole before the pieces are read (`fallbacks` in the copy figures).
#[cfg(not(windows))]
fn read_fast() -> u8 {
    static LEVEL: OnceLock<u8> = OnceLock::new();
    *LEVEL.get_or_init(|| {
        let level = match std::env::var("VICTORY_READ_FAST").as_deref() {
            Ok("1") => 1,
            Ok("2") => 2,
            _ => 0,
        };
        if level != 0 {
            tracing::info!(
                "VICTORY_READ_FAST={level}: copies from title memory look first only at {}",
                if level == 1 { "title destinations" } else { "ranges that overlap" }
            );
        }
        level
    })
}

/// This process's id for the kernel's copies: asked each time with
/// `VICTORY_READ_FAST` off, as before (`getpid` is a system call), else
/// once. shortcut: a child forked from a process that has read keeps the
/// parent's id here; VIctory forks only in tests, which end in `_exit`.
#[cfg(not(windows))]
fn own_pid(fast: u8) -> libc::pid_t {
    static PID: OnceLock<libc::pid_t> = OnceLock::new();
    if fast == 0 {
        // SAFETY: no arguments, cannot fail.
        return unsafe { libc::getpid() };
    }
    // SAFETY: as above.
    *PID.get_or_init(|| unsafe { libc::getpid() })
}

/// [`read`] with the level of [`read_fast`] given (the tests and the
/// benchmark run them side by side).
#[cfg(not(windows))]
fn read_as(src: *const u8, dst: *mut u8, len: usize, title_dst: bool, fast: u8) -> bool {
    let overlap = (src as usize) < (dst as usize).saturating_add(len) && (dst as usize) < (src as usize).saturating_add(len);
    let looked = if fast == 0 || overlap {
        readable_as(src, len, fast) && readable_as(dst, len, fast)
    } else {
        // The kernel checks both ranges as it copies.
        !title_dst || fast >= 2 || readable_as(dst, len, fast)
    };
    if !looked {
        return false;
    }
    if overlap {
        // SAFETY: both ranges are mapped with access (just checked).
        unsafe { std::ptr::copy(src, dst, len) };
    } else {
        let local = libc::iovec { iov_base: dst.cast(), iov_len: len };
        let remote = libc::iovec { iov_base: src.cast_mut().cast(), iov_len: len };
        // SAFETY: our own process; the kernel checks both ranges and
        // copies what it can, returning the bytes copied or -1.
        let done = unsafe { libc::process_vm_readv(own_pid(fast), &local, 1, &remote, 1, 0) };
        if usize::try_from(done).ok() != Some(len) {
            return false;
        }
    }
    // Something was there to read: blocks a guard found empty are not any
    // more, and count written at the next (after the read, so that a guard
    // that looks meanwhile cannot undo it).
    victory_loader::linux::watch::forget_absent(src as usize, len);
    true
}

/// Whether every 4 KiB page of `[at, at + len)` can be read (Linux: title
/// memory reserved but not committed is mapped without access). One byte
/// of each page goes through `process_vm_writev` as our side, which the
/// kernel reads like a system call argument: that works on any mapping,
/// device memory of the host GPU's heaps too, and fails where access does.
#[cfg(not(windows))]
pub(crate) fn readable(at: *const u8, len: usize) -> bool {
    readable_as(at, len, read_fast())
}

/// [`readable`]: with `VICTORY_READ_FAST` on ([`read_fast`]) the same
/// question with up to 512 pages a call on the stack, and no allocation.
#[cfg(not(windows))]
fn readable_as(at: *const u8, len: usize, fast: u8) -> bool {
    const PAGE: usize = 4096;
    let (first, end) = (at as usize & !(PAGE - 1), at as usize + len);
    if fast != 0 {
        const BATCH: usize = 512;
        let mut pages = [libc::iovec { iov_base: std::ptr::null_mut(), iov_len: 1 }; BATCH];
        let mut sink = [0u8; BATCH];
        let mut page = first;
        while page < end {
            let mut n = 0;
            while n < BATCH && page < end {
                pages[n].iov_base = page as *mut _;
                n += 1;
                page += PAGE;
            }
            let remote = libc::iovec { iov_base: sink.as_mut_ptr().cast(), iov_len: n };
            // SAFETY: the sink is ours, with room for one byte per page; the
            // kernel checks the pages.
            let done = unsafe { libc::process_vm_writev(own_pid(fast), pages.as_ptr(), n as _, &remote, 1, 0) };
            if done != n as isize {
                return false;
            }
        }
        return true;
    }
    let pages: Vec<libc::iovec> = (first..end)
        .step_by(PAGE)
        .map(|p| libc::iovec { iov_base: p as *mut _, iov_len: 1 })
        .collect();
    let mut sink = vec![0u8; 1024];
    pages.chunks(1024).all(|chunk| {
        let remote = libc::iovec { iov_base: sink.as_mut_ptr().cast(), iov_len: chunk.len() };
        // SAFETY: the sink is ours, with room for one byte per page; the
        // kernel checks the pages.
        let done = unsafe {
            libc::process_vm_writev(libc::getpid(), chunk.as_ptr(), chunk.len() as _, &remote, 1, 0)
        };
        done == chunk.len() as isize
    })
}

#[cfg(windows)]
#[link(name = "ntdll", kind = "raw-dylib")]
unsafe extern "system" {
    /// The kernel's write into a process's memory, `(process, address,
    /// bytes, length, written out)`: an NTSTATUS, negative when a page of
    /// the range is not there or not writable. It changes no protection.
    fn NtWriteVirtualMemory(
        process: *mut std::ffi::c_void,
        base: *mut std::ffi::c_void,
        buffer: *const std::ffi::c_void,
        size: usize,
        written: *mut usize,
    ) -> i32;
}

/// Whether title memory is written with the kernel's own call
/// (`NtWriteVirtualMemory`) and not `WriteProcessMemory`, which first asks
/// what the pages are (as `VirtualQuery` does: about 2 ms a call in the
/// title's big pools, see [`copy_mapped`]): putting back what shaders wrote
/// cost 1.2-1.9 s a frame for 430-800 pieces, 2 ms each whatever their size
/// (run 24). On by default; `VICTORY_DIRECT_WRITES=0` writes as before.
/// (Windows only: Linux copies after its own page check.)
#[cfg(windows)]
fn direct_writes() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_DIRECT_WRITES").is_none_or(|v| v != "0"))
}

/// Copies host memory into title memory after a submission (what shaders
/// wrote), leaving pages that are not mapped alone.
pub(crate) fn write_mapped(dst: *mut u8, src: *const u8, len: usize) {
    #[cfg(windows)]
    let direct = direct_writes();
    let write = |at: usize, n: usize| {
        let from = src.wrapping_add(at - dst as usize);
        #[cfg(windows)]
        {
            use windows_sys::Win32::System::Diagnostics::Debug::WriteProcessMemory;
            use windows_sys::Win32::System::Threading::GetCurrentProcess;
            let mut done = 0;
            if direct {
                // SAFETY: as below; the kernel checks the destination and
                // writes nothing it cannot (the caller opened its guards:
                // `crate::watch::writing`).
                return unsafe {
                    NtWriteVirtualMemory(GetCurrentProcess(), at as _, from.cast(), n, &mut done) >= 0
                };
            }
            // SAFETY: the source is our mapped host copy; the kernel checks
            // the destination.
            unsafe { WriteProcessMemory(GetCurrentProcess(), at as _, from.cast(), n, &mut done) != 0 }
        }
        #[cfg(not(windows))]
        read(from, at as *mut u8, n, true)
    };
    #[cfg(feature = "diagnostics")]
    let _noted = crate::replay::Copying::new(0, dst as u64, len, true);
    if len == 0 || write(dst as usize, len) {
        return;
    }
    for_pieces(dst as usize, len, 64 << 10, |at, n| {
        if !write(at, n) {
            for_pieces(at, n, 4 << 10, |at, n| {
                write(at, n);
            });
        }
    });
}

/// Calls `f` with the pieces of `[start, start + len)` cut at multiples of
/// `step`.
fn for_pieces(start: usize, len: usize, step: usize, mut f: impl FnMut(usize, usize)) {
    let end = start + len;
    let mut at = start;
    while at < end {
        let next = ((at / step + 1) * step).min(end);
        f(at, next - at);
        at = next;
    }
}

impl Host {
    /// A buffer in the upload heap, mapped for writing.
    /// A buffer of `size` bytes the card writes and we read (a read back),
    /// in the state copies into it need.
    pub(crate) fn read_back_buffer(&self, size: u64) -> Option<ID3D12Resource> {
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_READBACK,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size.max(1),
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut buffer: Option<ID3D12Resource> = None;
        // SAFETY: plain creation of a read-back buffer.
        let made = unsafe {
            self.device.CreateCommittedResource(
                &heap,
                D3D12_HEAP_FLAG_NONE,
                &desc,
                D3D12_RESOURCE_STATE_COPY_DEST,
                None,
                &mut buffer,
            )
        };
        match made {
            Ok(()) => buffer,
            Err(e) => {
                tracing::warn!(error = %e, size, "no read-back buffer");
                None
            }
        }
    }

    pub(crate) fn upload_buffer(&self, size: u64) -> Option<(ID3D12Resource, *mut u8)> {
        MADE[0].fetch_add(1, Ordering::Relaxed);
        MADE[1].fetch_add(size, Ordering::Relaxed);
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_UPLOAD,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size.max(1),
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut buffer: Option<ID3D12Resource> = None;
        let mut data = std::ptr::null_mut();
        // SAFETY: plain creation and mapping of an upload buffer.
        let made = unsafe {
            self.device
                .CreateCommittedResource(
                    &heap,
                    D3D12_HEAP_FLAG_NONE,
                    &desc,
                    D3D12_RESOURCE_STATE_GENERIC_READ,
                    None,
                    &mut buffer,
                )
                .and_then(|()| {
                    let b = buffer.as_ref().ok_or_else(windows::core::Error::empty)?;
                    b.Map(0, None, Some(&mut data))
                })
        };
        match made {
            Ok(()) => Some((buffer?, data.cast())),
            Err(e) => {
                tracing::warn!(error = %e, size, "no upload buffer");
                None
            }
        }
    }
}

/// The swap chain formats a presented texture can be copied into: its own
/// family's.
fn swap_format(format: DXGI_FORMAT) -> Option<DXGI_FORMAT> {
    Some(match format.0 {
        27..=32 => DXGI_FORMAT_R8G8B8A8_UNORM,
        87 | 90 | 91 => DXGI_FORMAT_B8G8R8A8_UNORM,
        23..=25 => DXGI_FORMAT_R10G10B10A2_UNORM,
        9..=14 => DXGI_FORMAT_R16G16B16A16_FLOAT,
        _ => return None,
    })
}

const BUFFERS: u32 = 2;

#[cfg(windows)]
type SwapChain = IDXGISwapChain3;
#[cfg(not(windows))]
type SwapChain = crate::linux::SwapChain;
/// The window presented to (Linux: ours, the only one).
#[cfg(windows)]
type Window = HWND;
#[cfg(not(windows))]
type Window = ();

struct Presenter {
    swap_chain: SwapChain,
    width: u32,
    height: u32,
    format: DXGI_FORMAT,
    copy: HostList,
    /// With presents sent ahead ([`late_free_present`]): a list for each
    /// present in the air, and the submission it last flew as (it is used
    /// again once that one has finished).
    ahead: Vec<(HostList, u64)>,
    hwnd: Window,
    meter: Meter,
    /// The frame-rate counter and the settings menu drawn over the picture
    /// (`crate::fps_overlay`).
    overlay: Option<crate::fps_overlay::Overlay>,
}

/// The frame rate, shown in the window's caption every second and logged
/// every few seconds.
struct Meter {
    since: std::time::Instant,
    frames: u32,
    #[cfg(feature = "diagnostics")]
    copy_stats_frames: u64,
    drawn: u64,
    logged: std::time::Instant,
    /// Frames since the last five-second line, for the counters that run
    /// from one such line to the next.
    long_frames: u64,
}

impl Meter {
    fn new() -> Self {
        let now = std::time::Instant::now();
        Meter {
            since: now,
            frames: 0,
            #[cfg(feature = "diagnostics")]
            copy_stats_frames: 0,
            drawn: crate::draw::drawn(),
            logged: now,
            long_frames: 0,
        }
    }

    /// Counts a presented frame.
    fn frame(&mut self, hwnd: Window) {
        #[cfg(feature = "diagnostics")]
        tracing::debug!(target: "victory_gpu::frame", token = crate::frame::current(), "present");
        #[cfg(feature = "diagnostics")]
        crate::copystat::presented();
        crate::ab::presented();
        self.frames += 1;
        self.long_frames += 1;
        #[cfg(feature = "diagnostics")]
        {
            self.copy_stats_frames += 1;
        }
        let elapsed = self.since.elapsed();
        if elapsed < std::time::Duration::from_secs(1) {
            return;
        }
        let drawn = crate::draw::drawn();
        let frames = f64::from(self.frames);
        let fps = frames / elapsed.as_secs_f64();
        let ms = elapsed.as_secs_f64() * 1000.0 / frames;
        let draws = (drawn - self.drawn) as f64 / frames;
        (self.since, self.frames, self.drawn) = (std::time::Instant::now(), 0, drawn);
        // Of a frame, ms preparing submissions and ms waiting for the GPU.
        let [cpu, gpu] = [0, 1].map(|i| {
            SUBMISSION_US[i].swap(0, Ordering::Relaxed) as f64 / 1000.0 / frames
        });
        let [copy_ms, copy_mb, texture_ms, texture_mb] = [0, 1, 2, 3].map(|i| {
            let scale = if i % 2 == 0 { 1e3 } else { 1e6 };
            PREPARING[i].swap(0, Ordering::Relaxed) as f64 / scale / frames
        });
        let [back_ms, back_mb] = [0, 1].map(|i| {
            COPY_BACK[i].swap(0, Ordering::Relaxed) as f64 / [1e3, 1e6][i] / frames
        });
        let dropped = crate::draw::take_dropped() as f64 / frames;
        let indirect = crate::list::take_indirect() as f64 / frames;
        let mesh_largest = MESH_GROUPS[0].swap(0, Ordering::Relaxed);
        let mesh_groups = MESH_GROUPS[1].swap(0, Ordering::Relaxed) as f64 / frames;
        tracing::info!(
            "indirect mesh dispatches: the largest group count asked for {mesh_largest} (run: at most 65535), {mesh_groups:.0} groups asked per frame"
        );
        clamp_noted_line(frames);
        clamp_fullest_line();
        crate::queue::pause_line();
        crate::pipeline::rt_leave_out_line(frames);
        let settled_ms = LATE_STATS[12].load(Ordering::Relaxed) as f64 / 1000.0 / frames;
        let ahead = late_line(frames);
        let clock = card_clock_line(frames, ms);
        if crate::card_stamp::on() {
            crate::card_stamp::line(frames, (ms - clock[0]).max(0.0));
        }
        overlap_line(frames, ms, ahead, settled_ms, clock);
        lock_line(frames);
        frame_stats_line(crate::frame::current(), fps, ms, draws, crate::pipeline::making(), clock, settled_ms, frames);
        crate::shadow::back_line(frames);
        crate::simd::line(frames);
        {
            let [passes, pieces, compares] = [0, 1, 2].map(|i| CARD_PASSES[i].swap(0, Ordering::Relaxed) as f64 / frames);
            if passes + compares > 0.0 {
                tracing::info!(
                    "our passes over copies in the card's memory per frame: {passes:.0} hash passes over {pieces:.0} pieces after \
                     ranges were sent up (VICTORY_CARD_REHASH_RUNS=1 joins them: now {}), {compares:.0} compare passes",
                    if rehash_runs() { "on" } else { "off" }
                );
            }
        }
        {
            let [own, asking, still, all] =
                [0, 1, 2, 3].map(|i| crate::texture::REFRESH_WAITS[i].swap(0, Ordering::Relaxed) as f64 / 1000.0 / frames);
            if all >= 1.0 {
                tracing::info!(
                    "texture refreshes per frame, all threads: {all:.1} ms, of them {own:.1} ms waiting for a texture another thread \
                     is refreshing, {asking:.1} ms asking the write watch and the guards, {still:.1} ms waiting for title memory to \
                     hold still (the runtime remapping it); the rest is reading, hashing and detiling"
                );
            }
            let [through, left] = [0, 1].map(|i| crate::texture::UNLOCKED[i].swap(0, Ordering::Relaxed) as f64 / frames);
            if through + left > 0.0 {
                tracing::info!(
                    "texture refreshes that did not wait for title memory to hold still, per frame (VICTORY_TEXTURE_NO_WAIT=1): \
                     {through:.1} read through the kernel, {left:.1} left for the next refresh (a page was not there)"
                );
            }
        }
        {
            let [copies, joined] = [0, 1].map(|i| COPIES_JOINED[i].swap(0, Ordering::Relaxed) as f64 / frames);
            if copies > 0.0 {
                tracing::info!(
                    "title buffer copies recorded per frame: {copies:.0}, of them {joined:.0} continue the one before \
                     (VICTORY_JOIN_COPIES=1 makes those one copy with it: now {})",
                    if join_copies() { "on" } else { "off" }
                );
            }
        }
        // Passes over the heap's buffer views for shaders that pick them by index.
        let picked = crate::draw::HEAP_BUFFER_PASSES.swap(0, Ordering::Relaxed) as f64 / frames;
        let picked_ms =
            crate::draw::HEAP_BUFFER_MICROS.swap(0, Ordering::Relaxed) as f64 / 1e3 / frames;
        // Copies between depth textures and their colour twins, each way.
        let [twin_to_depth, twin_to_colour] =
            [2, 3].map(|i| crate::resource::TWINS[i].swap(0, Ordering::Relaxed) as f64 / frames);
        // Depth planes drawn from their twins.
        let planes = crate::resource::PLANES[0].swap(0, Ordering::Relaxed) as f64 / frames;
        // Copies in the card's memory (`crate::shadow::cards`).
        let card = crate::shadow::card_stats();
        #[cfg(feature = "diagnostics")]
        let slow = crate::watch::slow_asks();
        // Over the same frames as the counts above.
        #[cfg(feature = "diagnostics")]
        let drops = crate::pipeline::take_drops();
        if self.logged.elapsed() >= std::time::Duration::from_secs(5) {
            self.logged = std::time::Instant::now();
            // The frames the counters kept until this line ran over.
            let long_frames = std::mem::take(&mut self.long_frames).max(1) as f64;
            crate::vram::sample_driver();
            if let Some(line) = crate::vram::driver_line() {
                tracing::info!("{line}");
            }
            #[cfg(feature = "diagnostics")]
            if let Some(line) = crate::draw::view_heaps_line() {
                tracing::info!("{line}");
            }
            tracing::info!(
                "placed texture views: {} writes of another view of the texture a slot showed (it kept the old view until the new was made), \
                 {} of another texture of the kind (VICTORY_KEEP_VIEWS=2); copies made without top mips not mapped yet {}, made whole \
                 although their top mips were not mapped (they could not be dropped) {} (VICTORY_TEXTURE_PARTIAL_MIPS); \
                 placed views written {}, of them with words nothing reads set (left out of the record): {} in the resource \
                 description, {} in the view description, {} rewrites with them that kept the slot's record; views of \
                 objects written with a description {}, of them with such words set {}, {} rewrites with them that kept the \
                 slot's record; slots made null, filler only: {}",
                crate::descriptor::host::KEPT_VIEWS.load(Ordering::Relaxed),
                crate::descriptor::host::KEPT_VIEWS_OTHER.load(Ordering::Relaxed),
                crate::resource::PARTIAL_MADE[0].load(Ordering::Relaxed),
                crate::resource::PARTIAL_MADE[1].load(Ordering::Relaxed),
                crate::descriptor::PLACED_WRITTEN[0].load(Ordering::Relaxed),
                crate::descriptor::PLACED_WRITTEN[1].load(Ordering::Relaxed),
                crate::descriptor::PLACED_WRITTEN[2].load(Ordering::Relaxed),
                crate::descriptor::PLACED_WRITTEN[3].load(Ordering::Relaxed),
                crate::descriptor::OBJECT_WRITTEN[0].load(Ordering::Relaxed),
                crate::descriptor::OBJECT_WRITTEN[1].load(Ordering::Relaxed),
                crate::descriptor::OBJECT_WRITTEN[2].load(Ordering::Relaxed),
                crate::descriptor::host::NULLED_FILLER_ONLY.load(Ordering::Relaxed)
            );
            if let Some(line) = crate::filled::line() {
                tracing::info!("{line}");
            }
            if let Some(line) = crate::texture::ahead_line() {
                tracing::info!("{line}");
            }
            if let Some(line) = crate::ped_watch::line() {
                tracing::info!("{line}");
            }
            if let Some(line) = crate::cache_rooms::line() {
                tracing::info!("{line}");
            }
            for line in crate::air_cap::lines() {
                tracing::info!("{line}");
            }
            if let Some(line) = crate::cube_arrays::line() {
                tracing::info!("{line}");
            }
            if let Some(line) = crate::nan_exact::line() {
                tracing::info!("{line}");
            }
            if let Some(line) = crate::feedback_mesh::line() {
                tracing::info!("{line}");
            }
            if let Some(line) = crate::sighting::line() {
                tracing::info!("{line}");
            }
            if let Some(line) = crate::glass_ssr::line() {
                tracing::info!("{line}");
            }
            if let Some(line) = crate::ambient::follow_line() {
                tracing::info!("{line}");
            }
            if let Some(line) = crate::standin::line() {
                tracing::info!("{line}");
            }
            if let Some(line) = crate::show_after::line() {
                tracing::info!("{line}");
            }
            #[cfg(feature = "diagnostics")]
            let geo = crate::geo_lag::on();
            #[cfg(not(feature = "diagnostics"))]
            let geo = false;
            if let Some(line) = crate::slot_now::line(long_frames, geo) {
                tracing::info!("{line}");
            }
            if let Some(line) = crate::pick_fresh::line(long_frames) {
                tracing::info!("{line}");
            }
            #[cfg(feature = "diagnostics")]
            if let Some(line) = crate::crossing::line(long_frames) {
                tracing::info!("{line}");
            }
            if let Some(line) = crate::cross_copy::line(long_frames) {
                tracing::info!("{line}");
            }
            if let Some(line) = crate::relook::line() {
                tracing::info!("{line}");
            }
            if let Some(line) = crate::same::line() {
                tracing::info!("{line}");
            }
            let sampled = |index: u32| crate::feedback::sampled_within(index, crate::relook::SAMPLED_FRAMES);
            if let Some(line) = crate::relook::done_line(&sampled) {
                tracing::info!("{line}");
            }
            if let Some(line) = crate::popout::line(crate::frame::current()) {
                tracing::info!("{line}");
            }
            if crate::watch::title_writes_tracked() {
                let w = |i: usize| crate::watch::WRITES[i].load(Ordering::Relaxed);
                tracing::info!(
                    begun = w(0),
                    ended = w(1),
                    put_off = w(2),
                    "DirectStorage writes into title memory since the start (VICTORY_TEXTURE_WRITE_WAIT): begun, ended, and \
                     uploads of textures picked by index put off while their memory was being written"
                );
            }
            if card_hash_check() {
                let [compared, flagged, missed, made_up] = [0, 1, 2, 3].map(|i| CARD_HASH_CHECK[i].load(Ordering::Relaxed));
                tracing::info!(
                    "card compare check (VICTORY_CARD_HASH64=check), since the start: {compared} pieces compared by both forms \
                     (each once a plan), {flagged} changed by the one-thread form (what is fetched); the wide form disagrees on {missed} it calls \
                     unchanged (missed changes: stale bytes with VICTORY_CARD_HASH64=1) and {made_up} it calls changed (fetches \
                     for nothing)"
                );
            }
            {
                let [queued, due, away, partly, oldest] =
                    [0, 1, 2, 3, 4].map(|i| crate::draw::HEAP_TEXTURES_QUEUE[i].load(Ordering::Relaxed));
                let [same, parts, tails] =
                    [0, 1, 2].map(|i| crate::draw::HEAP_TEXTURES_PARTLY[i].load(Ordering::Relaxed));
                tracing::info!(
                    "textures picked by index, the queue: {queued} slots, {due} of them due (the oldest written {oldest} frames ago), \
                     {away} waiting for their memory, {partly} uploaded in part; since the start: {} slots found uploaded already by \
                     the draws that read them through tables, {} writes of tables' slots (due some frames later), {} slots taken out \
                     as read through a table, {parts} uploads of textures not all mapped ({tails} of them without their first page), \
                     {same} looks that found no more mapped; {} slots made stale by a newer view of other memory there, \
                     {} ranges of memory mapped, unmapped or written under texture views ({} dropped), {} slots made due by them, \
                     {} made slots found unmapped and made null",
                    crate::draw::HEAP_TEXTURES_TABLED.load(Ordering::Relaxed),
                    crate::descriptor::host::TABLED_WRITES[0].load(Ordering::Relaxed),
                    crate::descriptor::host::TABLED_WRITES[1].load(Ordering::Relaxed),
                    crate::descriptor::host::STALE[0].load(Ordering::Relaxed),
                    crate::descriptor::host::STALE[1].load(Ordering::Relaxed),
                    crate::descriptor::host::STALE[2].load(Ordering::Relaxed),
                    crate::descriptor::host::STALE[3].load(Ordering::Relaxed),
                    crate::descriptor::host::STALE[4].load(Ordering::Relaxed)
                );
                use crate::descriptor::host::{DUE_AWAY, DUE_FRESH, DUE_LET_GO, DUE_PARTLY, DUE_RECHECK};
                use crate::draw::{
                    HEAP_PASS, HEAP_PASS_BROKE, HEAP_PASS_FIRST, HEAP_PASS_PASSES, HEAP_PASS_REFUSED, HEAP_PASS_REFUSED_BY,
                    HEAP_PASS_REFUSING, HEAP_PASS_SEEN, HEAP_PASS_SERVED, HEAP_PASS_STOPPED, HEAP_PASS_UPLOADED,
                    HEAP_PASS_WAITS, HEAP_TEXTURES_QUEUE,
                };
                let q = |i: usize| HEAP_TEXTURES_QUEUE[i].load(Ordering::Relaxed);
                let p: Vec<u64> = HEAP_PASS.iter().map(|a| a.swap(0, Ordering::Relaxed)).collect();
                let first = HEAP_PASS_FIRST.swap(0, Ordering::Relaxed) as f64 / long_frames;
                let seen = HEAP_PASS_SEEN.each_ref().map(|a| a.swap(0, Ordering::Relaxed) as f64 / long_frames);
                let per = |i: usize| p[i] as f64 / long_frames;
                // `VICTORY_TEXTURE_SAME` (nothing unset: the line as it
                // was): slots served with no upload, as the host copy held
                // the bytes; they are not among the uploaded.
                let left_out = if crate::same::on() {
                    let left = crate::draw::HEAP_PASS_LEFT_OUT.swap(0, Ordering::Relaxed) as f64 / long_frames;
                    format!(" (and {left:.1} served with their upload left out as the bytes the host copy holds, VICTORY_TEXTURE_SAME)")
                } else {
                    String::new()
                };
                let classes = |at: usize| {
                    format!(
                        "{:.1} fresh, {:.1} waiting for their memory, {:.1} uploaded in part, {:.1} rechecks, {:.1} let go \
                         for room",
                        per(at + DUE_FRESH),
                        per(at + DUE_AWAY),
                        per(at + DUE_PARTLY),
                        per(at + DUE_RECHECK),
                        per(at + DUE_LET_GO)
                    )
                };
                tracing::info!(
                    "textures picked by index, the passes per frame since the last such line: {:.1} passes, {:.1} of them \
                     stopped at their bytes or time with slots due left; slots handed out: {} ({:.1} of them ahead of their \
                     turn, VICTORY_TEXTURE_FIRST or VICTORY_SEEN_FIRST; {:.1} of those seen read by the shaders, of which \
                     {:.1} refused all the same; {:.1} null slots seen read put in the queue); uploaded: {}{}; refused for want \
                     of room on the card: {:.1} ({:.1} a pass that refused, in {:.1} passes, {:.1} of which stopped at 256 \
                     refusals): {}; first uploads since the last line by the frames from the slot's first being due: {} under 1, \
                     {} under 10, {} under 100, {} more; due at the last pass: {} fresh (the oldest first due {} frames ago), \
                     {} waiting for their memory, {} uploaded in part, {} rechecks, {} let go for room",
                    per(HEAP_PASS_PASSES),
                    per(HEAP_PASS_STOPPED),
                    classes(HEAP_PASS_SERVED),
                    first,
                    seen[0],
                    seen[2],
                    seen[1],
                    classes(HEAP_PASS_UPLOADED),
                    left_out,
                    per(HEAP_PASS_REFUSED),
                    p[HEAP_PASS_REFUSED] as f64 / p[HEAP_PASS_REFUSING].max(1) as f64,
                    per(HEAP_PASS_REFUSING),
                    per(HEAP_PASS_BROKE),
                    classes(HEAP_PASS_REFUSED_BY),
                    p[HEAP_PASS_WAITS],
                    p[HEAP_PASS_WAITS + 1],
                    p[HEAP_PASS_WAITS + 2],
                    p[HEAP_PASS_WAITS + 3],
                    q(5 + DUE_FRESH),
                    q(10),
                    q(5 + DUE_AWAY),
                    q(5 + DUE_PARTLY),
                    q(5 + DUE_RECHECK),
                    q(5 + DUE_LET_GO),
                );
                // Room made for them (`crate::room`), over the same frames.
                {
                    use crate::room::{
                        MADE, MADE_BYTES, MADE_COPIES, MADE_GUARDED, MADE_KEPT, MADE_MIPS, MADE_PASSED, MADE_SHORT, MADE_SLOTS,
                        MADE_TIMES, MADE_WANTED, PENDING,
                    };
                    let m: Vec<u64> = MADE.iter().map(|a| a.swap(0, Ordering::Relaxed)).collect();
                    let per_mb = |i: usize| m[i] as f64 / 1048576.0 / long_frames;
                    tracing::info!(
                        "textures picked by index, room made per frame since the last such line (VICTORY_TEXTURE_MAKE_ROOM {}): \
                         {:.2} times, {:.1} MB wanted by the slots refused; made room: {:.1} host copies let go {:.1} MB, \
                         {:.1} of them to come back without their top mip, {:.1} title slots made null and due again; \
                         {:.1} copies passed over (read through a table lately, served by the pass within {} s, or held \
                         by something else); {:.2} times the idle copies could not bring the card under the line, {:.2} \
                         copies kept at the last check (their slots made again), {:.2} times held back by the guard (the \
                         card's use did not fall); {} MB let go and not freed yet; refused remaining: {:.1} ({:.1} fresh, \
                         {:.1} let go for room; uploaded: {:.1} fresh, {:.1} let go for room)",
                        if crate::room::on() { "on" } else { "off" },
                        m[MADE_TIMES] as f64 / long_frames,
                        per_mb(MADE_WANTED),
                        m[MADE_COPIES] as f64 / long_frames,
                        per_mb(MADE_BYTES),
                        m[MADE_MIPS] as f64 / long_frames,
                        m[MADE_SLOTS] as f64 / long_frames,
                        m[MADE_PASSED] as f64 / long_frames,
                        crate::room::idle().0 / 1000,
                        m[MADE_SHORT] as f64 / long_frames,
                        m[MADE_KEPT] as f64 / long_frames,
                        m[MADE_GUARDED] as f64 / long_frames,
                        PENDING.load(Ordering::Relaxed) >> 20,
                        per(HEAP_PASS_REFUSED),
                        per(HEAP_PASS_REFUSED_BY + DUE_FRESH),
                        per(HEAP_PASS_REFUSED_BY + DUE_LET_GO),
                        per(HEAP_PASS_UPLOADED + DUE_FRESH),
                        per(HEAP_PASS_UPLOADED + DUE_LET_GO),
                    );
                }
                // The same passes and room by whether the slots were read
                // lately (`crate::room::lately`).
                tracing::info!("{}", crate::room::lately::line(long_frames));
            }
            #[cfg(feature = "diagnostics")]
            tracing::info!(
                "write-watch askings of a millisecond or more: {:.1} a frame, {:.1} ms a frame; the longest asking {:.1} ms",
                slow[0] as f64 / frames,
                slow[1] as f64 / 1e3 / frames,
                slow[2] as f64 / 1e3
            );
            if crate::shadow::cards() {
                let per_frame = |i: usize| card[i] as f64 / frames;
                tracing::info!(
                    "host copies in the card's memory: {} copies {} MB (title buffers {} MB, windows {} MB), their \
                     bytes from before {} MB; per frame: \
                     {:.1} MB sent up in {:.0} ranges, {:.0} pieces compared on the card, {:.0} of them fetched \
                     ({:.1} MB) with {:.1} more waits for the card ({:.1} ms); per frame since the last such line \
                     (these counts are of piece parts: a piece, or each part of it no later flight claimed): {:.0} \
                     taken from the gather ({:.1} MB; VICTORY_CARD_GATHER {}); of the fetched, {:.0} of ranges not \
                     compared and {:.0} flagged ones the gather did not hold; those flagged ones as pieces, by why: \
                     {:.0} past the gather's {GATHER_SLOTS} slots (or the slots copied, VICTORY_CARD_GATHER_LOCAL), {:.0} of a plan older than the notes kept, {:.0} \
                     of a plan without a gather; landings with no plans that kept the notes {:.1} \
                     (VICTORY_GATHER_KEEP); kept for them ahead of textures {} MB (VICTORY_CARD_RESERVE); \
                     not put on the card since the start: {}",
                    card[7],
                    card[8] >> 20,
                    card[10] >> 20,
                    card[11] >> 20,
                    card[9] >> 20,
                    per_frame(0) / 1e6,
                    per_frame(1),
                    per_frame(2),
                    per_frame(3),
                    per_frame(4) / 1e6,
                    per_frame(5),
                    per_frame(6) / 1e3,
                    GATHERED[0].swap(0, Ordering::Relaxed) as f64 / long_frames,
                    GATHERED[1].swap(0, Ordering::Relaxed) as f64 / long_frames / 1e6,
                    if card_gather() { "on" } else { "off" },
                    GATHERED[2].swap(0, Ordering::Relaxed) as f64 / long_frames,
                    GATHERED[3].swap(0, Ordering::Relaxed) as f64 / long_frames,
                    GATHERED[GATHER_FULL].swap(0, Ordering::Relaxed) as f64 / long_frames,
                    GATHERED[GATHER_OLD].swap(0, Ordering::Relaxed) as f64 / long_frames,
                    GATHERED[GATHER_NONE].swap(0, Ordering::Relaxed) as f64 / long_frames,
                    GATHER_KEPT.swap(0, Ordering::Relaxed) as f64 / long_frames,
                    crate::vram::reserve() >> 20,
                    crate::shadow::card_refusals()
                );
                if card_gather_local() != GatherLocal::Off {
                    let g = GATHER_LOCAL.each_ref().map(|n| n.swap(0, Ordering::Relaxed));
                    let per = |n: u64| n as f64 / long_frames;
                    let (sites, clears) = {
                        let sizes = GATHER_SIZES.lock().unwrap_or_else(|e| e.into_inner());
                        (sizes.sites.len(), sizes.clears)
                    };
                    tracing::info!(
                        "gather into the card's memory (VICTORY_CARD_GATHER_LOCAL), per frame since the last such \
                         line; as check lists were recorded: {:.1} plans, {:.0} slots copied ({:.1} MB), {:.1} plans \
                         at a site with no estimate of its own; as plans whose slots were read landed (other \
                         flights with the relay): {:.0} slots copied, {:.0} used ({:.0} %), {:.1} flagged results \
                         ranked past the copied slots (fetched, or a later flight's), {:.2} landings with any; \
                         sites {sites}, dropped {clears} times",
                        per(g[0]),
                        per(g[1]),
                        per(g[2]) / 1e6,
                        per(g[3]),
                        per(g[4]),
                        per(g[5]),
                        if g[4] > 0 { g[5] as f64 * 100.0 / g[4] as f64 } else { 0.0 },
                        per(g[6]),
                        per(g[7]),
                    );
                }
                if crate::gpu_write::exact_copies() || crate::preskin::enabled() {
                    let [unchanged, recovered] = crate::gpu_write::EXACT_STATS.each_ref().map(|n| n.swap(0, Ordering::Relaxed));
                    tracing::info!(unchanged, recovered, "exact GPU copy-back bytes since the last report");
                }
                let (on, off, cold) = crate::shadow::window_binds();
                let cold: Vec<String> = cold
                    .iter()
                    .map(|&(n, start, len)| format!("{start:#x}+{len:#x} {:.0}", n as f64 / frames))
                    .collect();
                tracing::info!(
                    "windows bound per frame: {:.0} on the card, {:.0} in the PC's memory; bound most there: {}",
                    on as f64 / frames,
                    off as f64 / frames,
                    cold.join(", ")
                );
            }
            tracing::info!(
                "{fps:.1} fps, {ms:.1} ms/frame ({cpu:.1} preparing: copies {copy_ms:.1} ms \
                 {copy_mb:.1} MB, textures {texture_ms:.1} ms {texture_mb:.1} MB; {gpu:.1} on the \
                 GPU; {back_ms:.1} copying back {back_mb:.1} MB), {draws:.0} draws/frame, \
                 dropped {dropped:.0} without a host pipeline ({making} being made) and \
                 {indirect:.0} indirect; heap buffers {picked:.1} passes {picked_ms:.1} ms;                  texture slots written so far: {placed} placed, {objects} of objects; \
                 textures picked by index: {picked_textures} uploaded so far ({picked_mb} MB), \
                 {picked_waiting} waiting, {picked_away} passed over unmapped; depth textures with                  unordered access: {du0} made, bound as depth {du1}x, cleared as depth {du2}x,                  unordered views refused {du3}x; buffer views left null as the host would refuse them: {refused}",
                picked_textures = crate::draw::HEAP_TEXTURES.load(Ordering::Relaxed),
                picked_mb = crate::draw::HEAP_TEXTURE_BYTES.load(Ordering::Relaxed) >> 20,
                picked_waiting = crate::draw::HEAP_TEXTURES_WAITING.load(Ordering::Relaxed),
                picked_away = crate::draw::HEAP_TEXTURES_AWAY.load(Ordering::Relaxed),
                du0 = crate::resource::DEPTH_UNORDERED[0].load(Ordering::Relaxed),
                du1 = crate::resource::DEPTH_UNORDERED[1].load(Ordering::Relaxed),
                du2 = crate::resource::DEPTH_UNORDERED[2].load(Ordering::Relaxed),
                du3 = crate::resource::DEPTH_UNORDERED[3].load(Ordering::Relaxed),
                refused = format!(
                    "{}; depth twins: {} alive, {} depth textures left without one; twin copies per frame: {twin_to_depth:.1} into depth textures, {twin_to_colour:.1} into twins; depth planes: {planes:.1} drawn from their twins per frame, {} times not given back to a twin, {} times used before the pass, {} of them given it first (VICTORY_PLANE_NOW)",
                    crate::descriptor::host::REFUSED_VIEWS.load(Ordering::Relaxed),
                    crate::resource::TWINS[0].load(Ordering::Relaxed),
                    crate::resource::TWINS[1].load(Ordering::Relaxed),
                    crate::resource::PLANES[1].load(Ordering::Relaxed),
                    crate::resource::PLANES[2].load(Ordering::Relaxed),
                    crate::resource::PLANES_NOW.load(Ordering::Relaxed)
                ),
                making = crate::pipeline::making(),
                placed = crate::descriptor::host::PLACED_TEXTURE_SLOTS.load(Ordering::Relaxed),
                objects = crate::descriptor::host::OBJECT_TEXTURE_SLOTS.load(Ordering::Relaxed)
            );
            tracing::info!("{}", crate::draw::depth_guard_line(frames));
            let unformatted =
                crate::descriptor::host::UNFORMATTED_TYPELESS_VIEWS.load(Ordering::Relaxed);
            if unformatted > 0 {
                tracing::info!(
                    "texture views with no format of a typeless texture, made null: {unformatted} since the start"
                );
            }
            #[cfg(feature = "diagnostics")]
            {
                crate::copystat::log(std::mem::take(&mut self.copy_stats_frames) as f64);
                tracing::info!("{}", crate::wait_order::line());
                for (why, n) in drops.iter().take(40) {
                    tracing::info!(
                        "dropped {:.1}/frame without a host pipeline: {why}",
                        *n as f64 / frames
                    );
                }
            }
        }
        let text = caption_text(fps, ms, draws);
        #[cfg(not(windows))]
        {
            let _ = hwnd;
            crate::linux::caption(text);
        }
        #[cfg(windows)]
        self.caption(hwnd, text);
    }

    /// Sets the window's caption to `text` (the title's own caption, its
    /// name, is not kept).
    #[cfg(windows)]
    fn caption(&mut self, hwnd: HWND, text: String) {
        let mut text: Vec<u16> = text.encode_utf16().collect();
        text.push(0);
        // Setting the text waits for the window's thread (a title thread,
        // which may not pump for a while), so a thread of ours does it and
        // presenting never waits; it takes the newest text when free.
        static PENDING: Mutex<Option<(usize, Vec<u16>)>> = Mutex::new(None);
        static SETTER: std::sync::Once = std::sync::Once::new();
        *PENDING.lock().unwrap_or_else(|e| e.into_inner()) = Some((hwnd.0 as usize, text));
        SETTER.call_once(|| {
            let _ = std::thread::Builder::new()
                .name("victory-caption".into())
                .spawn(|| {
                    loop {
                        let next = PENDING.lock().unwrap_or_else(|e| e.into_inner()).take();
                        match next {
                            // SAFETY: a window handle and a NUL-terminated text.
                            Some((hwnd, text)) => unsafe {
                                let _ = SetWindowTextW(HWND(hwnd as *mut _), PCWSTR(text.as_ptr()));
                            },
                            None => std::thread::sleep(std::time::Duration::from_millis(100)),
                        }
                    }
                });
        });
    }
}

/// The window's caption, every second: "VIctory | 8.0 fps 125.0
/// ms/frame 2400 draws/frame".
fn caption_text(fps: f64, ms: f64, draws: f64) -> String {
    format!("{} | {fps:.1} fps {ms:.1} ms/frame {draws:.0} draws/frame", crate::APP_NAME)
}

/// Diagnostics: the first frame whose planes were scaled into the window
/// (`crate::present`), logged once.
#[cfg(feature = "diagnostics")]
fn composed_once(frame: u64) {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| tracing::info!(frame, "the first frame presented through the present pass"));
}

impl Host {
    /// Shows `texture`, which is in `state` (a host state) and stays in it,
    /// as frame `frame` (saved if captures are on), in a swap chain of its
    /// size: copied, or with `layers` (the present's plane resources, the
    /// first usually `texture`) scaled and placed by `crate::present` when
    /// they are not just `texture` whole. `None` if nothing was shown;
    /// else, in diagnostics builds, whether the frame was black (of
    /// `texture`).
    pub(crate) fn present(
        &self,
        texture: &ID3D12Resource,
        state: u32,
        layers: &[crate::present::Layer],
        frame: u64,
    ) -> Option<bool> {
        ending_guard(victory_loader::ending::Site::Present);
        // SAFETY: a live resource.
        let desc = unsafe { texture.GetDesc() };
        let Some(format) = swap_format(desc.Format) else {
            tracing::warn!(format = desc.Format.0, "cannot present this format");
            return None;
        };
        let (width, height) = (desc.Width as u32, desc.Height);
        let mut presenter = self.presenter.lock().unwrap_or_else(|e| e.into_inner());
        if presenter.is_none() {
            *presenter = match self.presenter(width, height, format) {
                Ok(p) => Some(p),
                Err(e) => {
                    tracing::warn!(error = %e, "no swap chain");
                    return None;
                }
            };
        }
        let p = presenter.as_mut()?;
        if (p.width, p.height, p.format) != (width, height, format) {
            // Presents sent ahead hold back buffers until they have run.
            settle_now(WHY_SYNC);
            // SAFETY: no back buffer is held; every submission was waited for.
            let resized = unsafe {
                p.swap_chain
                    .ResizeBuffers(BUFFERS, width, height, format, DXGI_SWAP_CHAIN_FLAG(0))
            };
            match resized {
                Ok(()) => {
                    (p.width, p.height, p.format) = (width, height, format);
                    if let Some(overlay) = &mut p.overlay {
                        overlay.forget_views();
                    }
                    tracing::info!(
                        width,
                        height,
                        format = format.0,
                        frame,
                        "the swap chain's buffers were made again for another size or format"
                    );
                    self.log_video_memory("right after the swap chain's buffers were made again");
                }
                Err(e) => {
                    tracing::warn!(error = %e, width, height, "swap chain not resized");
                    return None;
                }
            }
        }
        let state = D3D12_RESOURCE_STATES(state as i32);
        // SAFETY: our swap chain, list and a live source texture.
        unsafe {
            let index = p.swap_chain.GetCurrentBackBufferIndex();
            let Ok(back) = p.swap_chain.GetBuffer::<ID3D12Resource>(index) else {
                return None;
            };
            // Sent ahead ([`late_free_present`]) unless the frame is to be
            // read back at once (a saved or listed frame): then a list of
            // its own, one whose last flight has finished or a new one.
            // A sighting (`crate::sighting`, F9) is read back at once in
            // every build; two atomic loads when none is armed.
            let sighted = crate::sighting::shot(frame);
            #[cfg(feature = "diagnostics")]
            let read_now = crate::capture::wanted(frame)
                || crate::capture::listed(frame)
                || crate::fps_overlay::shot(frame)
                || sighted;
            #[cfg(not(feature = "diagnostics"))]
            let read_now = sighted;
            let slot = if late_free_present() && !read_now {
                let finished = FINISHED.load(Ordering::Acquire);
                p.ahead.iter().position(|(_, flown)| *flown <= finished).or_else(|| {
                    let list = self.new_list().ok()?;
                    list.close();
                    p.ahead.push((list, 0));
                    Some(p.ahead.len() - 1)
                })
            } else {
                None
            };
            let copy = match slot {
                Some(i) => &p.ahead[i].0,
                None => &p.copy,
            };
            copy.reset();
            let list = &copy.list;
            // The planes scaled into the back buffer (left as a render
            // target), or `texture` copied there.
            let composed = crate::present::needed(layers, p.width, p.height)
                && crate::present::record(self, list, &back, (p.width, p.height, p.format), layers);
            // With `VICTORY_CAPTURE_WINDOW`: a saved frame's composed back
            // buffer (every plane; `texture` is the first alone), read
            // before the counter and the menu are drawn over it.
            #[cfg(feature = "diagnostics")]
            let window = if composed && slot.is_none() && crate::capture::wanted(frame) && crate::capture::window() {
                list.ResourceBarrier(&[transition(
                    &back,
                    D3D12_RESOURCE_STATE_RENDER_TARGET,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                )]);
                let read = crate::capture::read_back(&self.device, list, &back);
                list.ResourceBarrier(&[transition(
                    &back,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                    D3D12_RESOURCE_STATE_RENDER_TARGET,
                )]);
                read
            } else {
                None
            };
            if composed {
                #[cfg(feature = "diagnostics")]
                composed_once(frame);
            } else {
                list.ResourceBarrier(&[
                    transition(texture, state, D3D12_RESOURCE_STATE_COPY_SOURCE),
                    transition(
                        &back,
                        D3D12_RESOURCE_STATE_PRESENT,
                        D3D12_RESOURCE_STATE_COPY_DEST,
                    ),
                ]);
                list.CopyResource(&back, texture);
            }
            // Saved frames and the black-frame probe read `texture` itself
            // whichever way it was shown.
            #[cfg(feature = "diagnostics")]
            let read = (crate::capture::wanted(frame) || slot.is_none())
                && state != D3D12_RESOURCE_STATE_COPY_SOURCE;
            #[cfg(feature = "diagnostics")]
            if composed && read {
                list.ResourceBarrier(&[transition(texture, state, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
            }
            #[cfg(feature = "diagnostics")]
            let capture = crate::capture::wanted(frame)
                .then(|| crate::capture::read_back(&self.device, list, texture))
                .flatten();
            #[cfg(feature = "diagnostics")]
            let probe = if slot.is_some() { None } else { crate::capture::probe(&self.device, list, texture) };
            #[cfg(feature = "diagnostics")]
            if composed && read {
                list.ResourceBarrier(&[transition(texture, D3D12_RESOURCE_STATE_COPY_SOURCE, state)]);
            }
            #[cfg(not(feature = "diagnostics"))]
            let _ = frame;
            // The frame-rate counter and the settings menu, drawn over the
            // picture in the back buffer (never into `texture`, which saved
            // frames read); nothing while the counter is off and the menu
            // closed.
            let drawn = p.overlay.as_mut().is_some_and(|o| {
                o.frame(std::time::Instant::now(), frame);
                o.showing() && o.drawable(&back)
            });
            let overlay = if drawn { p.overlay.as_mut() } else { None };
            let after_copy = if overlay.is_some() {
                D3D12_RESOURCE_STATE_RENDER_TARGET
            } else {
                D3D12_RESOURCE_STATE_PRESENT
            };
            if !composed {
                list.ResourceBarrier(&[
                    transition(texture, D3D12_RESOURCE_STATE_COPY_SOURCE, state),
                    transition(&back, D3D12_RESOURCE_STATE_COPY_DEST, after_copy),
                ]);
            } else if after_copy != D3D12_RESOURCE_STATE_RENDER_TARGET {
                list.ResourceBarrier(&[transition(&back, D3D12_RESOURCE_STATE_RENDER_TARGET, after_copy)]);
            }
            // A sighting: the back buffer as the window shows it (the
            // planes composed), before the counter and the menu.
            let sighting = if sighted {
                list.ResourceBarrier(&[transition(&back, after_copy, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
                let read = crate::shot::read_back(&self.device, list, &back);
                list.ResourceBarrier(&[transition(&back, D3D12_RESOURCE_STATE_COPY_SOURCE, after_copy)]);
                read
            } else {
                None
            };
            #[cfg(feature = "diagnostics")]
            let mut shot = None;
            if let Some(overlay) = overlay {
                overlay.draw(&self.device, list, &back, index, p.width, p.height);
                // With `VICTORY_FPS_OVERLAY_SHOT`: the back buffer as shown.
                #[cfg(feature = "diagnostics")]
                if slot.is_none() && crate::fps_overlay::shot(frame) {
                    list.ResourceBarrier(&[transition(
                        &back,
                        D3D12_RESOURCE_STATE_RENDER_TARGET,
                        D3D12_RESOURCE_STATE_COPY_SOURCE,
                    )]);
                    shot = crate::capture::read_back(&self.device, list, &back);
                    list.ResourceBarrier(&[transition(
                        &back,
                        D3D12_RESOURCE_STATE_COPY_SOURCE,
                        D3D12_RESOURCE_STATE_RENDER_TARGET,
                    )]);
                }
                list.ResourceBarrier(&[transition(
                    &back,
                    D3D12_RESOURCE_STATE_RENDER_TARGET,
                    D3D12_RESOURCE_STATE_PRESENT,
                )]);
            }
            // Texture feedback (`VICTORY_TEXTURE_FEEDBACK`): the frame's
            // marks copied out to a read back and cleared.
            let fed = crate::feedback::record(list);
            copy.close();
            match slot {
                Some(i) => {
                    let flown = self.execute_own(copy);
                    p.ahead[i].1 = flown;
                    crate::feedback::sent(fed, flown);
                }
                None => {
                    let _present = crate::card_stamp::presenting();
                    self.execute(&[copy]);
                    crate::feedback::sent(fed, 0);
                }
            }
            #[cfg(feature = "diagnostics")]
            if let Some((buffer, footprint)) = capture {
                crate::capture::save_read_back(frame, &buffer, &footprint);
            }
            #[cfg(feature = "diagnostics")]
            if let Some((buffer, footprint)) = window {
                crate::capture::save_window(frame, layers.len(), &buffer, &footprint);
            }
            #[cfg(feature = "diagnostics")]
            if let Some((buffer, footprint)) = shot {
                crate::capture::save_read_back_as(&format!("window-{frame}"), &buffer, &footprint);
            }
            // (`sighted` frames are not sent ahead: the copy has run.)
            if sighted {
                crate::sighting::taken(frame, sighting);
            }
            {
                let presenting = std::time::Instant::now();
                let _noted =
                    crate::stall::begin("the swap chain's Present (vkd3d-proton's frame latency wait); frame", frame);
                let _ = p.swap_chain.Present(0, DXGI_PRESENT(0));
                PRESENT_US.fetch_add(presenting.elapsed().as_micros() as u64, Ordering::Relaxed);
            }
            p.meter.frame(p.hwnd);
            #[cfg(feature = "diagnostics")]
            return Some(probe.is_some_and(|b| crate::capture::black(&b)));
            #[cfg(not(feature = "diagnostics"))]
            Some(false)
        }
    }

    /// The prebuild's progress picture (`crate::pipeline::screen`):
    /// `background`, then each colour of `drawn` on its rectangles,
    /// cleared straight into the current back buffer of the swap chain the
    /// title's presents use, made here at `size` in R8G8B8A8 if there is
    /// none; then shown. `view`, a render-target view slot of the caller's,
    /// is written for the back buffer; `list` (closed, idle) records it.
    ///
    /// Nothing but that reaches the card: the back buffer's transitions
    /// present to render target and back (as around the present pass in
    /// [`Host::present`]), the clears, in one list run and waited for as
    /// [`Host::execute`] runs any (nothing sent ahead: no flight, nothing
    /// for the relay), and the swap chain's `Present`. No copy, frame-rate
    /// counter, menu, texture feedback, capture or sighting; never a new
    /// size for a swap chain made already (false then, as when nothing
    /// could be shown).
    #[cfg_attr(windows, allow(dead_code))]
    pub(crate) fn present_clears(
        &self,
        list: &HostList,
        view: D3D12_CPU_DESCRIPTOR_HANDLE,
        size: (u32, u32),
        background: &[f32; 4],
        drawn: &[([f32; 4], Vec<RECT>)],
    ) -> bool {
        ending_guard(victory_loader::ending::Site::Present);
        let format = DXGI_FORMAT_R8G8B8A8_UNORM;
        let mut presenter = self.presenter.lock().unwrap_or_else(|e| e.into_inner());
        if presenter.is_none() {
            *presenter = match self.presenter(size.0, size.1, format) {
                Ok(p) => Some(p),
                Err(e) => {
                    tracing::warn!(error = %e, "no swap chain");
                    return false;
                }
            };
        }
        let Some(p) = presenter.as_mut() else { return false };
        if (p.width, p.height, p.format) != (size.0, size.1, format) {
            return false;
        }
        // SAFETY: our swap chain, its back buffer, the caller's view slot
        // and idle list; rectangles inside the buffer (the caller's).
        unsafe {
            let index = p.swap_chain.GetCurrentBackBufferIndex();
            let Ok(back) = p.swap_chain.GetBuffer::<ID3D12Resource>(index) else {
                return false;
            };
            self.device.CreateRenderTargetView(&back, None, view);
            list.reset();
            let l = &list.list;
            l.ResourceBarrier(&[transition(&back, D3D12_RESOURCE_STATE_PRESENT, D3D12_RESOURCE_STATE_RENDER_TARGET)]);
            l.ClearRenderTargetView(view, background, None);
            for (colour, rects) in drawn.iter().filter(|(_, rects)| !rects.is_empty()) {
                l.ClearRenderTargetView(view, colour, Some(rects));
            }
            l.ResourceBarrier(&[transition(&back, D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_PRESENT)]);
            list.close();
            self.execute(&[list]);
            let _noted = crate::stall::begin("the swap chain's Present of the prebuild's picture; frame", 0);
            p.swap_chain.Present(0, DXGI_PRESENT(0)).is_ok()
        }
    }

    #[cfg(not(windows))]
    fn presenter(
        &self,
        width: u32,
        height: u32,
        format: DXGI_FORMAT,
    ) -> windows::core::Result<Presenter> {
        let swap_chain = crate::linux::SwapChain::new(&self.queue, width, height, format, BUFFERS)?;
        let copy = self.new_list()?;
        copy.close();
        tracing::info!(width, height, format = format.0, "presenting to a window");
        Ok(Presenter {
            swap_chain,
            width,
            height,
            format,
            copy,
            ahead: Vec::new(),
            hwnd: (),
            meter: Meter::new(),
            overlay: crate::fps_overlay::Overlay::new(&self.device),
        })
    }

    #[cfg(windows)]
    fn presenter(
        &self,
        width: u32,
        height: u32,
        format: DXGI_FORMAT,
    ) -> windows::core::Result<Presenter> {
        let hwnd = match title_window() {
            Some(hwnd) => hwnd,
            None => window(width, height)?,
        };
        self.log_video_memory("right before the swap chain is made");
        // SAFETY: plain object creation for our window.
        unsafe {
            let factory: IDXGIFactory2 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0))?;
            let desc = DXGI_SWAP_CHAIN_DESC1 {
                Width: width,
                Height: height,
                Format: format,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                BufferUsage: DXGI_USAGE_RENDER_TARGET_OUTPUT,
                BufferCount: BUFFERS,
                SwapEffect: DXGI_SWAP_EFFECT_FLIP_DISCARD,
                ..Default::default()
            };
            let swap_chain = factory
                .CreateSwapChainForHwnd(&self.queue, hwnd, &desc, None, None)?
                .cast::<IDXGISwapChain3>()?;
            let copy = self.new_list()?;
            copy.close();
            tracing::info!(width, height, format = format.0, "presenting to a window");
            self.log_video_memory("right after the swap chain is made");
            Ok(Presenter {
                swap_chain,
                width,
                height,
                format,
                copy,
                ahead: Vec::new(),
                hwnd,
                meter: Meter::new(),
                overlay: crate::fps_overlay::Overlay::new(&self.device),
            })
        }
    }
}

/// A visible top-level window of this process: the one the title made, if
/// it made one.
#[cfg(windows)]
fn title_window() -> Option<HWND> {
    extern "system" fn visit(hwnd: HWND, found: LPARAM) -> windows::core::BOOL {
        let mut process = 0;
        // SAFETY: a window handle from the enumeration; `found` is ours.
        unsafe {
            GetWindowThreadProcessId(hwnd, Some(&mut process));
            if process == windows::Win32::System::Threading::GetCurrentProcessId()
                && IsWindowVisible(hwnd).as_bool()
            {
                *(found.0 as *mut Option<HWND>) = Some(hwnd);
                return false.into();
            }
        }
        true.into()
    }
    let mut found: Option<HWND> = None;
    // SAFETY: the callback only writes `found`, which outlives the call.
    let _ = unsafe { EnumWindows(Some(visit), LPARAM(&raw mut found as isize)) };
    found
}

/// `state` without the bits the host texture's flags forbid: the console
/// lets the title name states its own resources allow (unordered access on
/// a depth target, whose host copy cannot have both).
pub(crate) fn legal_state(texture: &ID3D12Resource, state: u32) -> u32 {
    // SAFETY: a plain query.
    legal_for(unsafe { texture.GetDesc() }.Flags.0 as u32, state)
}

/// [`legal_state`] for a texture with resource flags `flags`.
pub(crate) fn legal_for(flags: u32, state: u32) -> u32 {
    // (flag, set or clear forbids, state bits): render target, unordered
    // access, depth, denied shader resource.
    const FORBIDDEN: [(u32, bool, u32); 4] = [
        (0x1, false, 0x4),
        (0x4, false, 0x8),
        (0x2, false, 0x10 | 0x20),
        (0x8, true, 0x40 | 0x80),
    ];
    FORBIDDEN
        .iter()
        .filter(|&&(flag, deny, _)| (flags & flag != 0) == deny)
        .fold(state, |s, &(_, _, bits)| s & !bits)
}

impl Host {
    /// The card's memory as the system accounts it to this process, in
    /// bytes: the budget and the use of the card's own memory, then of the
    /// PC's memory shared with the card (where the system moves what does
    /// not fit on the card).
    /// Linux (no adapter): with `VICTORY_VRAM_CAP_MIB`, the cap and the
    /// live host textures (`crate::vram`) stand for the card's own memory.
    pub(crate) fn video_memory(&self) -> Option<[u64; 4]> {
        #[cfg(not(windows))]
        if self.adapter.is_none() {
            return crate::vram::capped().map(|(cap, live)| [cap, live, 0, 0]);
        }
        let adapter = self.adapter.as_ref()?;
        let mut own = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
        let mut shared = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
        // SAFETY: plain queries that fill our structures.
        unsafe {
            adapter
                .QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &mut own)
                .ok()?;
            adapter
                .QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, &mut shared)
                .ok()?;
        }
        // The card's budget moved by 256 MB or more since the last look:
        // said at once, with what was in use at the last look, so the log
        // has the moment. (It fell from 11,242 MB to some 10,300 MB with
        // the first world frame in runs 179 to 185, and the memory line,
        // seconds later, was the first to show it. We reserve nothing
        // and make the swap chain once, at the start.)
        static LAST: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];
        let now = [own.Budget, own.CurrentUsage, shared.CurrentUsage];
        let last = [0, 1, 2].map(|i| LAST[i].swap(now[i], Ordering::Relaxed));
        if last[0] != 0 && last[0].abs_diff(own.Budget) >= (256u64 << 20) {
            tracing::info!(
                "the system changed the budget of the card's memory from {} MB to {} MB (frame {}); at the last look {} MB of the card's and {} MB of the PC's shared memory were in use",
                last[0] >> 20,
                own.Budget >> 20,
                crate::frame::current(),
                last[1] >> 20,
                last[2] >> 20
            );
            self.log_video_memory("right after that change");
        }
        Some([own.Budget, own.CurrentUsage, shared.Budget, shared.CurrentUsage])
    }

    /// Both of the system's memory groups for this process, in bytes: for
    /// the card's own memory and then for the PC's memory shared with the
    /// card, the budget, the use, what could still be reserved and what
    /// is reserved (the layer reserves none).
    pub(crate) fn video_memory_groups(&self) -> Option<[[u64; 4]; 2]> {
        let adapter = self.adapter.as_ref()?;
        let mut own = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
        let mut shared = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
        // SAFETY: plain queries that fill our structures.
        unsafe {
            adapter
                .QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &mut own)
                .ok()?;
            adapter
                .QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, &mut shared)
                .ok()?;
        }
        let all = |m: &DXGI_QUERY_VIDEO_MEMORY_INFO| {
            [m.Budget, m.CurrentUsage, m.AvailableForReservation, m.CurrentReservation]
        };
        Some([all(&own), all(&shared)])
    }

    /// Logs [`Self::video_memory_groups`], with `when` it is said.
    pub(crate) fn log_video_memory(&self, when: &str) {
        let Some([own, shared]) = self.video_memory_groups() else {
            return;
        };
        tracing::info!(
            "video memory as the system counts it, {}: the card's own: budget {} MB, in use {} MB, {} MB could still be reserved, {} MB reserved; the PC's shared with the card: budget {} MB, in use {} MB, {} MB could still be reserved, {} MB reserved (the layer reserves none)",
            when,
            own[0] >> 20,
            own[1] >> 20,
            own[2] >> 20,
            own[3] >> 20,
            shared[0] >> 20,
            shared[1] >> 20,
            shared[2] >> 20,
            shared[3] >> 20
        );
    }

    /// A buffer in system memory that the CPU maps (write-back, so reading
    /// it is fast too) and shaders read and write: for host copies of title
    /// memory that shaders write, which upload memory cannot be. Starts in
    /// the common state (buffers move out of it implicitly).
    pub(crate) fn shared_buffer(&self, size: u64) -> Option<(ID3D12Resource, *mut u8)> {
        MADE[2].fetch_add(1, Ordering::Relaxed);
        MADE[3].fetch_add(size, Ordering::Relaxed);
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_CUSTOM,
            CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
            MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size.max(1),
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let mut buffer: Option<ID3D12Resource> = None;
        let mut data = std::ptr::null_mut();
        // SAFETY: plain creation and mapping of a CPU-visible buffer.
        let made = unsafe {
            self.device
                .CreateCommittedResource(
                    &heap,
                    D3D12_HEAP_FLAG_NONE,
                    &desc,
                    D3D12_RESOURCE_STATE_COMMON,
                    None,
                    &mut buffer,
                )
                .and_then(|()| {
                    let b = buffer.as_ref().ok_or_else(windows::core::Error::empty)?;
                    b.Map(0, None, Some(&mut data))
                })
        };
        match made {
            Ok(()) => Some((buffer?, data.cast())),
            Err(e) => {
                tracing::warn!(error = %e, size, "no shared buffer");
                None
            }
        }
    }

    /// A device-local buffer shaders may write (unordered access) and indirect
    /// execution may read, starting in the common state.
    pub(crate) fn uav_buffer(&self, size: u64) -> Option<ID3D12Resource> {
        MADE[4].fetch_add(1, Ordering::Relaxed);
        MADE[5].fetch_add(size, Ordering::Relaxed);
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_DEFAULT,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size.max(1),
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let mut buffer: Option<ID3D12Resource> = None;
        // SAFETY: plain creation of a device-local buffer.
        let made = unsafe {
            self.device.CreateCommittedResource(
                &heap,
                D3D12_HEAP_FLAG_NONE,
                &desc,
                D3D12_RESOURCE_STATE_COMMON,
                None,
                &mut buffer,
            )
        };
        match made {
            Ok(()) => buffer,
            Err(e) => {
                tracing::warn!(error = %e, size, "no unordered-access buffer");
                None
            }
        }
    }
}

/// For adapters without device-removed data (the software one): the last
/// commands each list of the failed submission noted (diagnostics, with
/// `VICTORY_D3D12_DRED`).
fn last_notes(runs: &[&HostList]) -> String {
    #[cfg(feature = "diagnostics")]
    {
        let mut text = String::new();
        for (i, r) in runs.iter().enumerate() {
            let notes = r.notes.lock().unwrap_or_else(|e| e.into_inner());
            for (n, _) in notes.iter().rev().take(6).rev() {
                text.push_str(&format!("; list {i} of {}, of its {}: {n}", runs.len(), notes.len()));
            }
        }
        text
    }
    #[cfg(not(feature = "diagnostics"))]
    {
        let _ = runs;
        String::new()
    }
}

/// Where the faulting address `va` lies against a range `(start, bytes)` a
/// command reads (diagnostics).
#[cfg(feature = "diagnostics")]
fn fault_in(va: u64, (start, bytes): (u64, u64)) -> String {
    let end = start + bytes;
    if va < start {
        format!(" (fault {:#x} below its source)", start - va)
    } else if va < end {
        format!(" (fault at source +{:#x})", va - start)
    } else {
        format!(" (fault {:#x} past its source's end)", va - end)
    }
}

/// The commands that may have been running where a list stopped at
/// command `done`: those between the barriers around it (work between
/// barriers overlaps on the GPU), by kind, and what the markers just
/// before them say (`HostList::note_op`: diagnostics builds with
/// device-removed data on).
fn in_flight(history: &[D3D12_AUTO_BREADCRUMB_OP], markers: &[(u32, String)], done: usize) -> String {
    let barrier = |op: &D3D12_AUTO_BREADCRUMB_OP| *op == D3D12_AUTO_BREADCRUMB_OP_RESOURCEBARRIER;
    let from = history[..done].iter().rposition(barrier).map_or(0, |b| b + 1);
    let to = history[done..]
        .iter()
        .position(barrier)
        .map_or(history.len(), |b| (done + b).max(done + 1));
    let mut text = format!(", commands {from}..{to} between its barriers:");
    let mut shown = 0;
    // From just before the command the GPU had not finished: the first
    // twelve after the barrier named draws long done when a list of 79
    // mesh draws stopped at its 45th (run 41).
    for i in from.max(done.saturating_sub(4))..to {
        let op = history[i];
        if op == D3D12_AUTO_BREADCRUMB_OP_SETMARKER || shown == 12 {
            continue;
        }
        shown += 1;
        let marker = i
            .checked_sub(1)
            .filter(|&m| history[m] == D3D12_AUTO_BREADCRUMB_OP_SETMARKER)
            .and_then(|m| markers.iter().find(|(at, _)| *at as usize == m))
            .map_or("no marker", |(_, s)| s.as_str());
        text.push_str(&format!("; command {i} (op {}): {marker}", op.0));
    }
    text
}

pub(crate) fn transition(
    resource: &ID3D12Resource,
    before: D3D12_RESOURCE_STATES,
    after: D3D12_RESOURCE_STATES,
) -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                // SAFETY: a borrowed pointer; the barrier never releases it.
                pResource: unsafe { std::mem::transmute_copy(resource) },
                Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                StateBefore: before,
                StateAfter: after,
            }),
        },
    }
}

/// A window of the given client size, owned by its own message thread.
#[cfg(windows)]
fn window(width: u32, height: u32) -> windows::core::Result<HWND> {
    let (sender, receiver) = std::sync::mpsc::channel();
    std::thread::Builder::new()
        .name("victory-window".into())
        .spawn(move || {
            let made = make_window(width, height);
            let ok = made.is_ok();
            let _ = sender.send(made.map(|h| h.0 as usize));
            if ok {
                pump();
            }
        })
        .map_err(|_| windows::core::Error::empty())?;
    let hwnd = receiver
        .recv()
        .map_err(|_| windows::core::Error::empty())??;
    Ok(HWND(hwnd as *mut _))
}

#[cfg(windows)]
extern "system" fn window_proc(
    hwnd: HWND,
    message: u32,
    wparam: WPARAM,
    lparam: LPARAM,
) -> LRESULT {
    // SAFETY: the default handling for our window.
    unsafe { DefWindowProcW(hwnd, message, wparam, lparam) }
}

#[cfg(windows)]
fn make_window(width: u32, height: u32) -> windows::core::Result<HWND> {
    const CLASS: PCWSTR = w!("VIctory");
    // SAFETY: registers our class once and creates a window of it.
    unsafe {
        let instance = GetModuleHandleW(None)?;
        let class = WNDCLASSEXW {
            cbSize: size_of::<WNDCLASSEXW>() as u32,
            lpfnWndProc: Some(window_proc),
            hInstance: instance.into(),
            lpszClassName: CLASS,
            hCursor: LoadCursorW(None, IDC_ARROW)?,
            ..Default::default()
        };
        RegisterClassExW(&class);
        let mut rect = RECT {
            left: 0,
            top: 0,
            right: width as i32,
            bottom: height as i32,
        };
        AdjustWindowRect(&mut rect, WS_OVERLAPPEDWINDOW, false)?;
        CreateWindowExW(
            WINDOW_EX_STYLE(0),
            CLASS,
            &windows::core::HSTRING::from(crate::APP_NAME),
            WS_OVERLAPPEDWINDOW | WS_VISIBLE,
            CW_USEDEFAULT,
            CW_USEDEFAULT,
            rect.right - rect.left,
            rect.bottom - rect.top,
            None,
            None,
            Some(instance.into()),
            None,
        )
    }
}

#[cfg(windows)]
fn pump() {
    let mut message = MSG::default();
    // SAFETY: the standard message loop of this thread's window.
    unsafe {
        while GetMessageW(&mut message, None, 0, 0).as_bool() {
            let _ = TranslateMessage(&message);
            DispatchMessageW(&message);
        }
    }
}

#[cfg(test)]
mod trail {
    /// The trail keeps the newest things, and the report made when the
    /// host device is removed says them and the pipeline library's state
    /// (no card is asked for any of it).
    #[test]
    fn the_removal_report_says_the_newest_things_done() {
        for n in 0..super::TRAIL_MOST + 5 {
            super::trail(|| format!("thing {n} done"));
        }
        let text = super::removal_context();
        assert!(text.contains("the submitting thread was"));
        assert!(text.contains("pipeline library: no call running"));
        assert!(text.contains(&format!("thing {} done", super::TRAIL_MOST + 4)));
        assert!(!text.contains("thing 4 done"), "the oldest entries are dropped");
    }
}

#[cfg(test)]
mod caption {
    /// The caption names the program as the user knows it, not the title.
    #[test]
    fn the_caption_reads_as_asked() {
        assert_eq!(
            super::caption_text(8.0, 125.0, 2400.4),
            "VIctory | 8.0 fps 125.0 ms/frame 2400 draws/frame"
        );
    }
}

#[cfg(test)]
mod spare {
    use super::Spare;

    /// Kept things come back by size, the last given first, and nothing is
    /// kept past the limit.
    #[test]
    fn kept_things_come_back_by_size_within_the_limit() {
        let mut spare: Spare<u32> = Spare::new();
        assert_eq!(spare.take(4), None);
        assert_eq!(spare.give(1, 4, 10), None);
        assert_eq!(spare.give(2, 1, 10), None);
        assert_eq!(spare.give(3, 4, 10), None);
        assert_eq!(spare.bytes, 9);
        // Past the limit: handed back, nothing changes.
        assert_eq!(spare.give(4, 4, 10), Some(4));
        assert_eq!(spare.bytes, 9);
        assert_eq!(spare.take(2), None, "no thing of that size");
        assert_eq!(spare.take(4), Some(3));
        assert_eq!(spare.take(4), Some(1));
        assert_eq!(spare.take(4), None);
        assert_eq!(spare.take(1), Some(2));
        assert_eq!(spare.bytes, 0);
        assert!(spare.kept.is_empty());
    }

    /// For the indirect scratch pool: the smallest thing at least the size
    /// asked for comes back (of those, the last given).
    #[test]
    fn the_smallest_thing_big_enough_comes_back() {
        let mut spare: Spare<u32> = Spare::new();
        for (thing, size) in [(1, 64), (2, 256), (3, 128), (4, 128), (5, 1024)] {
            assert_eq!(spare.give(thing, size, 4096), None);
        }
        assert_eq!(spare.take_at_least(2048), None);
        assert_eq!(spare.take_at_least(100), Some(4));
        assert_eq!(spare.take_at_least(100), Some(3));
        assert_eq!(spare.take_at_least(100), Some(2));
        assert_eq!(spare.take_at_least(64), Some(1));
        assert_eq!(spare.bytes, 1024);
        assert_eq!(spare.take_at_least(1), Some(5));
        assert_eq!(spare.bytes, 0);
    }
}

#[cfg(test)]
mod card_wide {
    use super::{card_hash_disagreements, card_wide_parts};

    /// The check of both compares (`VICTORY_CARD_HASH64=check`) counts
    /// each piece of a plan once and the one-thread form's flags of them,
    /// and names each piece the two disagree on (by its first entry), by
    /// which way. A piece several ranges hold is flagged by a form if any
    /// of its entries is, as the relay's landing fetches it: two ranges
    /// that found the old hash in other orders are no disagreement.
    #[test]
    fn the_compare_check_names_where_the_two_forms_disagree() {
        let results = [
            ((1, 0), true, true),
            ((1, 1), false, true),
            ((1, 2), true, false),
            ((1, 3), false, false),
            ((2, 2), false, false),
            // Piece 0 of copy 1 again, the old hash found by the other
            // range in the wide form only; piece 3 flagged here in both.
            ((1, 0), false, true),
            ((1, 3), true, true),
            ((2, 2), true, false),
        ];
        assert_eq!(card_hash_disagreements(&results), (5, 4, vec![(1, false), (2, true), (4, true)]));
        let same: Vec<_> = results.iter().map(|&(key, one, _)| (key, one, one)).collect();
        assert_eq!(card_hash_disagreements(&same), (5, 4, vec![]));
        assert_eq!(card_hash_disagreements(&[]), (0, 0, vec![]));
    }

    /// The wide card compare's dispatches (a group a piece) stay within
    /// 65,535 groups, and each starts at its own piece and result.
    #[test]
    fn the_wide_compare_is_cut_into_dispatches_of_65535_groups() {
        assert!(card_wide_parts([5, 7, 1 << 20, 0, 0, 1]).is_empty());
        assert_eq!(card_wide_parts([5, 7, 1 << 20, 3, 40, 1]), [[5, 7, 1 << 20, 3, 40, 1]]);
        let parts = card_wide_parts([2, 16, u32::MAX & !0xFFFF, 65_537, 8, 2]);
        assert_eq!(
            parts,
            [[2, 16, u32::MAX & !0xFFFF, 65_535, 8, 2], [65_537, 16, u32::MAX & !0xFFFF, 2, 8 + 4 * 65_535, 2]]
        );
    }
}

#[cfg(test)]
mod batch {   // Batch::texture_due lives here; `mod tests` is already taken at the top of this file
    use super::Batch;
    use std::sync::Arc;

    #[test]
    fn a_texture_is_checked_once_per_submission() {
        let mut batch = Batch::default();
        let (a, b) = (Arc::new([0u8; 16]), Arc::new([0u8; 16]));
        // The first list sampling each texture checks it ...
        assert!(batch.texture_due(&a));
        assert!(batch.texture_due(&b));
        // ... later lists of the same submission do not.
        assert!(!batch.texture_due(&a));
        assert!(!batch.texture_due(&a.clone()));
        assert!(!batch.texture_due(&b));
    }

    #[test]
    fn title_writes_make_textures_due_again() {
        let mut batch = Batch::default();
        let a = Arc::new(1u32);
        assert!(batch.texture_due(&a));
        assert!(!batch.texture_due(&a));
        // A copy into title memory or work that may write it may have
        // changed the texture's memory.
        batch.title_written();
        assert!(batch.texture_due(&a));
        assert!(!batch.texture_due(&a));
        // A fresh submission starts over.
        let mut next = Batch::default();
        assert!(next.texture_due(&a));
    }

    /// The hashing a submission does for textures in physical-page memory,
    /// with every list checking the textures it samples (before) and with
    /// each checked once (after). Run with
    /// `cargo test --release -p victory-gpu -- --ignored --nocapture texture_checks`.
    #[test]
    #[ignore = "benchmark"]
    fn texture_checks_per_submission() {
        const TEXTURES: usize = 48;
        const SIZE: usize = 4 << 20;
        const LISTS: usize = 12;
        let textures: Vec<Arc<Vec<u8>>> = (0..TEXTURES)
            .map(|t| Arc::new((0..SIZE).map(|i| (i * 31 + t) as u8).collect()))
            .collect();
        let submit = |dedupe: bool| {
            let mut batch = Batch::default();
            let mut hashed = 0usize;
            let started = std::time::Instant::now();
            for _ in 0..LISTS {
                for t in &textures {
                    if !dedupe || batch.texture_due(t) {
                        std::hint::black_box(blake3::hash(t));
                        hashed += 1;
                    }
                }
            }
            (started.elapsed(), hashed)
        };
        submit(false); // warm up
        let (before, n_before) = submit(false);
        let (after, n_after) = submit(true);
        assert_eq!((n_before, n_after), (TEXTURES * LISTS, TEXTURES));
        println!(
            "{LISTS} lists sampling {TEXTURES} textures of {} MiB: \
             before {n_before} hashes in {before:?}, after {n_after} in {after:?} ({:.1}x)",
            SIZE >> 20,
            before.as_secs_f64() / after.as_secs_f64()
        );
    }

    #[test]
    fn vram_idle_ms_scales_with_pressure() {
        use super::vram_idle_ms;
        let gib = 1024 * 1024 * 1024;
        // Normal (< 75%)
        assert_eq!(vram_idle_ms(Some([10 * gib, 0, 0, 0])), 5_000);
        assert_eq!(vram_idle_ms(Some([10 * gib, 7 * gib, 0, 0])), 5_000);
        assert_eq!(vram_idle_ms(Some([100, 74, 0, 0])), 5_000);
        // Moderate (75%..85%)
        assert_eq!(vram_idle_ms(Some([100, 75, 0, 0])), 2_500);
        assert_eq!(vram_idle_ms(Some([100, 84, 0, 0])), 2_500);
        // High (>= 85%, including over-budget)
        assert_eq!(vram_idle_ms(Some([100, 85, 0, 0])), 1_000);
        assert_eq!(vram_idle_ms(Some([10 * gib, 12 * gib, 0, 0])), 1_000);
        // Missing or zero budget falls back to normal
        assert_eq!(vram_idle_ms(None), 5_000);
        assert_eq!(vram_idle_ms(Some([0, 100, 0, 0])), 5_000);
    }

    #[test]
    fn ram_idle_ms_scales_with_pressure() {
        use super::ram_idle_ms;
        let gib = 1024 * 1024 * 1024;
        // Normal (>= 4 GiB)
        assert_eq!(ram_idle_ms(Some(8 * gib)), 10_000);
        assert_eq!(ram_idle_ms(Some(4 * gib)), 10_000);
        // Moderate (2 GiB..4 GiB)
        assert_eq!(ram_idle_ms(Some(4 * gib - 1)), 5_000);
        assert_eq!(ram_idle_ms(Some(2 * gib)), 5_000);
        // High (< 2 GiB)
        assert_eq!(ram_idle_ms(Some(2 * gib - 1)), 2_000);
        assert_eq!(ram_idle_ms(Some(0)), 2_000);
        // Missing falls back to normal
        assert_eq!(ram_idle_ms(None), 10_000);
    }
}

/// Copies of title memory on Linux, which reserves what is not committed
/// without access.
#[cfg(all(test, not(windows)))]
mod linux_copies {
    use super::copy_mapped;
    use victory_loader::linux::vm;
    const BLOCK: usize = 64 << 10;

    /// Around what is not committed: its zeros, the rest as it is, whatever
    /// the destination held, and with the table asked or piece by piece
    /// alike.
    #[test]
    fn copies_read_around_what_is_not_committed() {
        let base = vm::alloc(0, 6 * BLOCK, vm::MEM_RESERVE, vm::PAGE_READWRITE, vm::PAGE).unwrap();
        vm::alloc(base + BLOCK, BLOCK, vm::MEM_COMMIT, vm::PAGE_READWRITE, vm::PAGE).unwrap();
        // A page of the fourth block alone: a block in part.
        vm::alloc(base + 3 * BLOCK + vm::PAGE, vm::PAGE, vm::MEM_COMMIT, vm::PAGE_READWRITE, vm::PAGE).unwrap();
        // SAFETY: committed read-write just now.
        unsafe {
            ((base + BLOCK) as *mut u8).write_bytes(7, BLOCK);
            ((base + 3 * BLOCK + vm::PAGE) as *mut u8).write_bytes(9, vm::PAGE);
        }
        let mut want = vec![0u8; 5 * BLOCK];
        want[BLOCK..2 * BLOCK].fill(7);
        want[3 * BLOCK + vm::PAGE..3 * BLOCK + 2 * vm::PAGE].fill(9);
        // From the middle of the first block to the middle of the last.
        let (from, len) = (base + 100, 5 * BLOCK);
        let mut out = vec![1u8; len];
        copy_mapped(out.as_mut_ptr(), from as *const u8, len, false);
        assert!(out == want[100..].iter().chain(&[0u8; 100]).copied().collect::<Vec<_>>());
        let mut pieces = vec![1u8; len];
        super::read_pieces(from as *const u8, pieces.as_mut_ptr(), len, false);
        assert!(out == pieces);
        vm::free(base, 0, vm::MEM_RELEASE).unwrap();
    }

    /// `read` at each `VICTORY_READ_FAST` level: the same bytes where both
    /// ranges are there, false (and no fault) where a page of the source or
    /// of the destination is not, a title destination not all there left
    /// alone at 0 and 1; and the page looks alike in their two forms.
    #[test]
    fn fast_reads_answer_as_before() {
        use super::{read_as, readable_as};
        let page = vm::PAGE;
        let base = vm::alloc(0, 6 * BLOCK, vm::MEM_RESERVE, vm::PAGE_READWRITE, vm::PAGE).unwrap();
        // Blocks 1, 2 and 4 committed; 0, 3 and 5 not.
        vm::alloc(base + BLOCK, 2 * BLOCK, vm::MEM_COMMIT, vm::PAGE_READWRITE, vm::PAGE).unwrap();
        vm::alloc(base + 4 * BLOCK, BLOCK, vm::MEM_COMMIT, vm::PAGE_READWRITE, vm::PAGE).unwrap();
        let pattern: Vec<u8> = (0..BLOCK).map(|i| (i * 7 + 3) as u8).collect();
        let at = |offset: usize| (base + offset) as *mut u8;
        // SAFETY: inside block 1 or 4, committed read-write.
        let bytes = |offset: usize, n: usize| unsafe { std::slice::from_raw_parts(at(offset), n) };
        for fast in 0..=2u8 {
            // SAFETY: block 1, committed read-write.
            unsafe { at(BLOCK).copy_from_nonoverlapping(pattern.as_ptr(), BLOCK) };
            // All there, into host memory.
            let mut out = vec![0u8; BLOCK - 200];
            assert!(read_as(at(BLOCK + 100), out.as_mut_ptr(), out.len(), false, fast));
            assert!(out[..] == pattern[100..BLOCK - 100]);
            // A source that runs into block 3, and one all in it.
            let mut out = vec![0u8; BLOCK];
            assert!(!read_as(at(2 * BLOCK + 100), out.as_mut_ptr(), BLOCK, false, fast));
            assert!(!read_as(at(3 * BLOCK), out.as_mut_ptr(), 100, false, fast));
            // A title destination that runs into block 3.
            let dst = 3 * BLOCK - page;
            // SAFETY: the last page of block 2, committed read-write.
            unsafe { at(dst).write_bytes(0xa5, page) };
            assert!(!read_as(pattern.as_ptr(), at(dst), 2 * page, true, fast));
            if fast < 2 {
                assert!(bytes(dst, page).iter().all(|&b| b == 0xa5), "level {fast}");
            }
            // All there, into title memory.
            assert!(read_as(pattern.as_ptr(), at(4 * BLOCK), BLOCK, true, fast));
            assert!(bytes(4 * BLOCK, BLOCK) == pattern);
            // Ranges that overlap.
            assert!(read_as(at(BLOCK), at(BLOCK + 100), 1000, true, fast));
            assert!(bytes(BLOCK + 100, 1000) == &pattern[..1000]);
        }
        for (offset, len) in [
            (BLOCK, 0),
            (BLOCK + 1, 0),
            (BLOCK + 5, 2 * BLOCK - 5),
            (BLOCK, 2 * BLOCK + 1),
            (2 * BLOCK, BLOCK + page),
            (3 * BLOCK - 1, 1),
            (3 * BLOCK - 1, 2),
            (4 * BLOCK, BLOCK),
            (5 * BLOCK, 1),
        ] {
            assert_eq!(readable_as(at(offset), len, 0), readable_as(at(offset), len, 1), "{offset:#x} {len}");
        }
        // More pages than one call of the stack form takes: 3 MiB
        // committed, the page after not.
        let big = vm::alloc(0, 4 << 20, vm::MEM_RESERVE, vm::PAGE_READWRITE, vm::PAGE).unwrap();
        vm::alloc(big, 3 << 20, vm::MEM_COMMIT, vm::PAGE_READWRITE, vm::PAGE).unwrap();
        for fast in 0..=1u8 {
            assert!(readable_as(big as *const u8, 3 << 20, fast));
            assert!(!readable_as(big as *const u8, (3 << 20) + 1, fast));
            assert!(!readable_as((big + page) as *const u8, 3 << 20, fast));
        }
        // Memory read once and decommitted since (the title streaming a
        // texture out): false, not a fault.
        vm::free(base + 4 * BLOCK, BLOCK, vm::MEM_DECOMMIT).unwrap();
        let mut out = vec![0u8; BLOCK];
        for fast in 0..=2u8 {
            assert!(!read_as(at(4 * BLOCK), out.as_mut_ptr(), BLOCK, false, fast));
        }
        vm::free(big, 0, vm::MEM_RELEASE).unwrap();
        vm::free(base, 0, vm::MEM_RELEASE).unwrap();
    }

    /// What reading title memory costs: 80 MB in 64 KiB reads and in one,
    /// and 12,000 reads of 512 bytes (about a frame's title copies), by
    /// memcpy, by the kernel's copy alone, by `read` at each
    /// `VICTORY_READ_FAST` level, and the page looks alone. Run with
    /// `cargo test --release -p victory-gpu --lib -- --ignored --nocapture --test-threads=1 read_costs`.
    #[test]
    #[ignore = "benchmark"]
    fn read_costs() {
        use super::{read_as, readable_as};
        type Read = Box<dyn Fn(usize, usize, usize) -> bool>;
        const LEN: usize = 80 << 20;
        let both = vm::MEM_RESERVE | vm::MEM_COMMIT;
        let src = vm::alloc(0, LEN, both, vm::PAGE_READWRITE, vm::PAGE).unwrap();
        let title = vm::alloc(0, LEN, both, vm::PAGE_READWRITE, vm::PAGE).unwrap();
        // SAFETY: committed read-write just now; every page is touched
        // before the timing.
        unsafe {
            (src as *mut u8).write_bytes(0x5a, LEN);
            (title as *mut u8).write_bytes(0, LEN);
        }
        let mut host_buffer = vec![1u8; LEN];
        let host = host_buffer.as_mut_ptr() as usize;
        let reads: Vec<(&str, Read)> = vec![
            ("memcpy", Box::new(move |s, o, n| {
                // SAFETY: inside the two buffers, committed and apart.
                unsafe { std::ptr::copy_nonoverlapping(s as *const u8, (host + o) as *mut u8, n) };
                true
            })),
            ("process_vm_readv alone", Box::new(move |s, o, n| {
                let local = libc::iovec { iov_base: (host + o) as *mut _, iov_len: n };
                let remote = libc::iovec { iov_base: s as *mut _, iov_len: n };
                // SAFETY: our own process, both ranges ours.
                let done = unsafe { libc::process_vm_readv(libc::getpid(), &local, 1, &remote, 1, 0) };
                done == n as isize
            })),
            ("read, unset, host dst", Box::new(move |s, o, n| read_as(s as _, (host + o) as _, n, false, 0))),
            ("read, unset, title dst", Box::new(move |s, o, n| read_as(s as _, (title + o) as _, n, true, 0))),
            ("read, =1, host dst", Box::new(move |s, o, n| read_as(s as _, (host + o) as _, n, false, 1))),
            ("read, =1, title dst", Box::new(move |s, o, n| read_as(s as _, (title + o) as _, n, true, 1))),
            ("read, =2, title dst", Box::new(move |s, o, n| read_as(s as _, (title + o) as _, n, true, 2))),
            ("readable(src)+readable(dst), unset", Box::new(move |s, o, n| {
                readable_as(s as _, n, 0) && readable_as((host + o) as _, n, 0)
            })),
            ("readable(src)+readable(dst), =1", Box::new(move |s, o, n| {
                readable_as(s as _, n, 1) && readable_as((host + o) as _, n, 1)
            })),
        ];
        for (piece, count) in [(64 << 10, LEN / (64 << 10)), (LEN, 1), (512, 12_000)] {
            println!("{count} reads of {piece} bytes ({:.1} MB):", (piece * count) as f64 / 1e6);
            for (name, read) in &reads {
                let mut runs: Vec<std::time::Duration> = (0..7)
                    .map(|_| {
                        let started = std::time::Instant::now();
                        for i in 0..count {
                            assert!(read(src + i * piece, i * piece, piece), "{name}");
                        }
                        started.elapsed()
                    })
                    .collect();
                runs.sort();
                let median = runs[runs.len() / 2].as_secs_f64();
                println!(
                    "  {name:<36} median {:8.3} ms, best {:8.3} ms, {:6.2} GB/s, {:6.2} us a read",
                    median * 1e3,
                    runs[0].as_secs_f64() * 1e3,
                    (piece * count) as f64 / median / 1e9,
                    median * 1e6 / count as f64
                );
            }
        }
        drop(host_buffer);
        vm::free(src, 0, vm::MEM_RELEASE).unwrap();
        vm::free(title, 0, vm::MEM_RELEASE).unwrap();
    }
}

/// The host device end to end, where there is one (Windows; Linux with
/// vkd3d-proton at `VICTORY_VKD3D`): a clear read back, and with
/// `VICTORY_TEST_WINDOW=1` a few frames presented to a window.
#[cfg(test)]
mod device_tests {
    use super::*;

    /// A 4x4 RGBA8 render target in `state`.
    fn target(host: &Host) -> ID3D12Resource {
        let mut texture: Option<ID3D12Resource> = None;
        // SAFETY: plain creation with a valid description.
        unsafe {
            host.device
                .CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES {
                        Type: D3D12_HEAP_TYPE_DEFAULT,
                        ..Default::default()
                    },
                    D3D12_HEAP_FLAG_NONE,
                    &D3D12_RESOURCE_DESC {
                        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                        Width: 4,
                        Height: 4,
                        DepthOrArraySize: 1,
                        MipLevels: 1,
                        Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                        SampleDesc: DXGI_SAMPLE_DESC {
                            Count: 1,
                            Quality: 0,
                        },
                        Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
                        ..Default::default()
                    },
                    D3D12_RESOURCE_STATE_RENDER_TARGET,
                    None,
                    &mut texture,
                )
                .unwrap();
        }
        texture.unwrap()
    }

    /// Records a clear of `texture` (a render target) to `color`.
    fn clear(host: &Host, list: &HostList, texture: &ID3D12Resource, color: [f32; 4]) {
        // SAFETY: a live device, list and texture; the view's heap lives
        // until the list ran (the caller executes it before returning).
        unsafe {
            let rtv = host.rtvs.GetCPUDescriptorHandleForHeapStart();
            host.device.CreateRenderTargetView(texture, None, rtv);
            list.list.ClearRenderTargetView(rtv, &color, None);
        }
    }

    #[test]
    fn a_clear_reads_back() {
        let Some(host) = host() else {
            eprintln!("no host D3D12 device; skipped");
            return;
        };
        let texture = target(host);
        let mut readback: Option<ID3D12Resource> = None;
        // SAFETY: plain creation of a readback buffer.
        unsafe {
            host.device
                .CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES {
                        Type: D3D12_HEAP_TYPE_READBACK,
                        ..Default::default()
                    },
                    D3D12_HEAP_FLAG_NONE,
                    &D3D12_RESOURCE_DESC {
                        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                        Width: 1024,
                        Height: 1,
                        DepthOrArraySize: 1,
                        MipLevels: 1,
                        SampleDesc: DXGI_SAMPLE_DESC {
                            Count: 1,
                            Quality: 0,
                        },
                        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                        ..Default::default()
                    },
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    None,
                    &mut readback,
                )
                .unwrap();
        }
        let readback = readback.unwrap();
        let list = host.new_list().unwrap();
        clear(host, &list, &texture, [0.25, 0.5, 0.75, 1.0]);
        // SAFETY: an open list and live resources, in the host's layout.
        unsafe {
            list.list.ResourceBarrier(&[transition(
                &texture,
                D3D12_RESOURCE_STATE_RENDER_TARGET,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            )]);
            let to = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(&readback),
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                        Offset: 0,
                        Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                            Width: 4,
                            Height: 4,
                            Depth: 1,
                            RowPitch: 256,
                        },
                    },
                },
            };
            let from = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(&texture),
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    SubresourceIndex: 0,
                },
            };
            list.list.CopyTextureRegion(&to, 0, 0, 0, &from, None);
        }
        list.close();
        host.execute(&[&list]);
        let mut mapped = std::ptr::null_mut();
        // SAFETY: the copy finished (execute waits); the buffer is 1024 bytes.
        let read = unsafe {
            readback.Map(0, None, Some(&mut mapped)).unwrap();
            std::slice::from_raw_parts(mapped.cast::<u8>(), 1024)
        };
        for row in 0..4 {
            for texel in read[row * 256..row * 256 + 16].chunks(4) {
                // UNORM rounding of 0.5 (and 0.75) may go either way.
                let near = texel.iter().zip([64, 128, 191, 255]).all(|(&a, b)| a.abs_diff(b) <= 1);
                assert!(near, "row {row}: {texel:?}");
            }
        }
    }

    #[test]
    fn frames_present_to_a_window() {
        if std::env::var_os("VICTORY_TEST_WINDOW").is_none() {
            return; // opens a window
        }
        let Some(host) = host() else {
            eprintln!("no host D3D12 device; skipped");
            return;
        };
        let texture = target(host);
        let state = D3D12_RESOURCE_STATE_RENDER_TARGET.0 as u32;
        for frame in 0..120 {
            let list = host.new_list().unwrap();
            let shade = frame as f32 / 120.0;
            clear(host, &list, &texture, [shade, 0.2, 1.0 - shade, 1.0]);
            list.close();
            host.execute(&[&list]);
            assert!(host.present(&texture, state, &[], frame).is_some(), "frame {frame}");
            std::thread::sleep(std::time::Duration::from_millis(16));
        }
    }
}

/// With `VICTORY_GPU_TIMING` (diagnostics): names a host list that has run
/// for 5 s, while it still runs (one that never ends is never timed).
#[cfg(feature = "diagnostics")]
mod stuck {
    use std::sync::Mutex;
    use std::time::{Duration, Instant};

    type Running = (Instant, Option<String>, Vec<String>);
    static RUNNING: Mutex<Option<Running>> = Mutex::new(None);

    /// The list about to run, what to say if it gets stuck, and its noted
    /// commands (the one [`super::crumb`] reaches is named).
    pub(super) fn watch(what: String, notes: Vec<String>) {
        static WATCHER: std::sync::Once = std::sync::Once::new();
        WATCHER.call_once(|| {
            std::thread::spawn(|| {
                loop {
                    std::thread::sleep(Duration::from_secs(1));
                    let mut running = RUNNING.lock().unwrap_or_else(|e| e.into_inner());
                    if let Some((at, what, notes)) = running.as_mut()
                        && at.elapsed() > Duration::from_secs(5)
                        && let Some(what) = what.take()
                    {
                        tracing::warn!(what, "host list still running after 5 s");
                        let reached = super::crumb_value();
                        let command = reached.and_then(|n| notes.get(n as usize));
                        tracing::warn!(
                            ?reached,
                            ?command,
                            "the stuck list's first unfinished command"
                        );
                        for (i, n) in notes.iter().enumerate() {
                            let short: String = n.chars().take(110).collect();
                            tracing::warn!("stuck list command {i}: {short}");
                        }
                    }
                }
            });
        });
        let watched = (Instant::now(), Some(what), notes);
        *RUNNING.lock().unwrap_or_else(|e| e.into_inner()) = Some(watched);
    }

    pub(super) fn done() {
        *RUNNING.lock().unwrap_or_else(|e| e.into_inner()) = None;
    }
}
