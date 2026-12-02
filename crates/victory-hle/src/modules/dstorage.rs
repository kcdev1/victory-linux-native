//! The console's DirectStorage (`XCRDAPI.dll`): a factory that opens files
//! and creates request queues and status arrays the title polls. Its
//! interfaces have grown since 2020 (new interface ids, new slots); the
//! slots here are the ones the title calls, read from its call
//! sites. Slots nobody has needed yet log their offset.
//!
//! Submitted requests of every queue run on one pool of workers, as the
//! console's hardware runs them: in parallel, started in queue order,
//! queues served by weighted round robin over their priorities (about 10x
//! per level, counted in bytes), with at most the staging buffer's worth of
//! compressed source in flight. Each request reads its source (a file or
//! memory), inflates zlib data and/or unpacks BCPack data, and writes the
//! destination (an address, or physical pages). Completion is what stays
//! in order: a status entry is written once every request enqueued before
//! it on its queue has finished, with the first failure (in queue order)
//! since the previous status entry, or success.
//!
//! A queue half full of commands the title has not submitted submits itself,
//! as the console's does, unless `VICTORY_DSTORAGE_HALF=0` ([`half_submits`]);
//! what that starts early, and the page lists the title fills in between, are
//! counted ([`ListCounts`]).
#![allow(non_snake_case)]
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::ffi::{CStr, c_char, c_void};
#[cfg(target_os = "linux")]
use std::os::unix::fs::FileExt;
#[cfg(windows)]
use std::os::windows::fs::FileExt;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock};

use victory_formats::bcpack::{self, Tables};

use super::xasync::{E_INVALIDARG, E_NOTIMPL, E_PENDING};
use super::xgameruntime::{Guid, HRESULT, Methods, Object, S_OK, add_ref, missing, put};
#[cfg(target_os = "linux")]
use crate::host::host;
use crate::{HleModule, hle_export, registry};

/// The factory interface the title asks for.
const FACTORY: Guid = Guid::new(
    0x6295_9d11,
    0xd45f,
    0x4884,
    [0xa0, 0xa3, 0xf7, 0x86, 0x2e, 0xa2, 0x43, 0xae],
);
const E_NOINTERFACE: HRESULT = 0x8000_4002_u32 as i32;
const E_OUTOFMEMORY: HRESULT = 0x8007_000E_u32 as i32;
/// `HRESULT_FROM_WIN32(ERROR_HANDLE_EOF)`: the source ends early.
const END_OF_FILE: HRESULT = 0x8007_0026_u32 as i32;
/// `HRESULT_FROM_WIN32(ERROR_INVALID_DATA)`: a bad compressed stream.
const INVALID_DATA: HRESULT = 0x8007_000D_u32 as i32;

type Out = *mut *mut c_void;

static FACTORY_OBJECT: Object = Object::new("dstorage factory", &FACTORY_VTABLE);

pub extern "win64" fn DStorageGetFactory(iid: *const Guid, out: Out) -> HRESULT {
    // SAFETY: the title passes a GUID (null tolerated).
    match unsafe { iid.as_ref() } {
        Some(&iid) if iid == FACTORY => {
            put(out, std::ptr::from_ref(&FACTORY_OBJECT).cast_mut().cast())
        }
        iid => {
            tracing::warn!(iid = ?iid.map(Guid::to_string), "DStorageGetFactory: unknown interface");
            E_NOINTERFACE
        }
    }
}

/// One of our objects with state: the runtime's object header (method
/// table first), a reference count, then `T`.
#[repr(C)]
struct Instance<T> {
    base: Object,
    refs: AtomicU32,
    state: T,
}

impl<T> Instance<T> {
    fn create(base: Object, state: T) -> *mut c_void {
        Box::into_raw(Box::new(Instance {
            base,
            refs: AtomicU32::new(1),
            state,
        }))
        .cast()
    }
}

extern "win64" fn add_ref_instance<T>(this: *const Instance<T>) -> u32 {
    // SAFETY: an instance we created and the title still holds.
    unsafe { &*this }.refs.fetch_add(1, Ordering::Relaxed) + 1
}

extern "win64" fn release<T>(this: *mut Instance<T>) -> u32 {
    // SAFETY: as above.
    let left = unsafe { &*this }.refs.fetch_sub(1, Ordering::AcqRel) - 1;
    if left == 0 {
        // SAFETY: the last reference; created by `Instance::create`.
        drop(unsafe { Box::from_raw(this) });
    }
    left
}

fn iid_text(iid: *const Guid) -> String {
    // SAFETY: the title passes a GUID (null tolerated).
    unsafe { iid.as_ref() }.map_or_else(|| "null".into(), Guid::to_string)
}

/// `HRESULT_FROM_WIN32` of a Windows error code.
fn hresult(code: u32) -> HRESULT {
    (0x8007_0000 | (code & 0xffff)) as i32
}

/// `HRESULT_FROM_WIN32` of a host error.
fn from_win32(error: &std::io::Error) -> HRESULT {
    #[cfg(target_os = "linux")]
    let code = Some(crate::linux::kernel32_file::win32_error(error));
    #[cfg(windows)]
    let code = error.raw_os_error().map(|e| e as u32);
    code.map_or(E_INVALIDARG, hresult)
}

/// The title's last error (`GetLastError`).
fn last_error() -> u32 {
    #[cfg(target_os = "linux")]
    return victory_loader::linux::teb::last_error();
    #[cfg(windows)]
    // SAFETY: no preconditions.
    unsafe {
        windows_sys::Win32::Foundation::GetLastError()
    }
}

/// The file behind a handle from `CreateFileW`, which the file now owns.
#[cfg(windows)]
fn into_file(handle: *mut c_void) -> std::fs::File {
    use std::os::windows::io::FromRawHandle;
    // SAFETY: a handle we just opened and nobody else owns.
    unsafe { std::fs::File::from_raw_handle(handle) }
}

/// See the Windows twin: on Linux the handle is our handle table's, so the
/// file gets a duplicate of its descriptor and the handle is closed.
#[cfg(target_os = "linux")]
fn into_file(handle: *mut c_void) -> std::fs::File {
    use std::os::fd::BorrowedFd;
    let file = crate::linux::kernel32_file::file(handle).expect("CreateFileW gives a file handle");
    // SAFETY: the descriptor stays open while `file` holds it.
    let fd = unsafe { BorrowedFd::borrow_raw(file.fd()) }.try_clone_to_owned();
    drop(file);
    host!("kernel32.dll", "CloseHandle": extern "win64" fn(*mut c_void) -> i32)(handle);
    std::fs::File::from(fd.expect("a free descriptor"))
}

// The factory.

type Factory = *const Object;

/// Opens `path` for reading; the file object owns the handle.
extern "win64" fn open_file(_: Factory, path: *const u16, iid: *const Guid, out: Out) -> HRESULT {
    const GENERIC_READ: u32 = 0x8000_0000;
    const FILE_SHARE_READ: u32 = 1;
    const OPEN_EXISTING: u32 = 3;
    if path.is_null() {
        return E_INVALIDARG;
    }
    // What the title's own import is bound to (`files` where it binds it),
    // so paths on our virtual drives work too.
    type CreateFileW =
        extern "win64" fn(*const u16, u32, u32, *const c_void, u32, u32, *mut c_void) -> *mut c_void;
    static CREATE: OnceLock<usize> = OnceLock::new();
    let create = *CREATE.get_or_init(|| {
        registry::lookup("kernel32.dll", "CreateFileW")
            .or_else(|| crate::host::function("kernel32.dll", "CreateFileW"))
            .expect("CreateFileW")
    });
    // SAFETY: the address of a CreateFileW.
    let create = unsafe { std::mem::transmute::<usize, CreateFileW>(create) };
    let handle = create(
        path,
        GENERIC_READ,
        FILE_SHARE_READ,
        std::ptr::null(),
        OPEN_EXISTING,
        0,
        std::ptr::null_mut(),
    );
    // SAFETY: the title passes a NUL-terminated path.
    let name = unsafe {
        let len = (0..).take_while(|&i| *path.add(i) != 0).count();
        String::from_utf16_lossy(std::slice::from_raw_parts(path, len))
    };
    if handle as isize == -1 {
        let error = last_error();
        tracing::warn!(path = name, error, "dstorage: opening a file failed");
        return hresult(error);
    }
    let kept = name.clone();
    tracing::info!(path = name, iid = iid_text(iid), "dstorage: file opened");
    #[cfg(feature = "diagnostics")]
    super::keyscript::opened_with(|| Some(name));
    let file = into_file(handle);
    let file = Instance::create(Object::new("dstorage file", &FILE_VTABLE), File { file });
    WALLS_FILES.lock().unwrap_or_else(|e| e.into_inner()).push((file as usize, kept));
    put(out, file)
}

/// `(capacity, name, iid, out)`.
extern "win64" fn create_status_array(
    _: Factory,
    capacity: u32,
    name: *const c_char,
    iid: *const Guid,
    out: Out,
) -> HRESULT {
    tracing::info!(
        capacity,
        name = text(name),
        iid = iid_text(iid),
        "dstorage: status array"
    );
    let entries = (0..capacity).map(|_| AtomicI32::new(S_OK)).collect();
    let array = Instance::create(
        Object::new("dstorage status array", &STATUS_VTABLE),
        StatusArray { entries },
    );
    put(out, array)
}

/// The queue's description: as in 2020 (source type, capacity, priority,
/// name), plus a field the title sets to 1.
#[repr(C)]
struct QueueDesc {
    source_type: u64,
    capacity: u16,
    priority: i8,
    name: *const c_char,
    unknown: u64,
}

extern "win64" fn create_queue(
    _: Factory,
    desc: *const QueueDesc,
    iid: *const Guid,
    out: Out,
) -> HRESULT {
    // SAFETY: the title passes its description (null tolerated).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    let name = text(desc.name);
    tracing::info!(
        source = desc.source_type,
        capacity = desc.capacity,
        priority = desc.priority,
        name,
        unknown = desc.unknown,
        iid = iid_text(iid),
        "dstorage: queue"
    );
    let Some(scheduler) = scheduler() else {
        return E_OUTOFMEMORY;
    };
    let mut lanes = scheduler.lock();
    let id = lanes.next_id;
    lanes.next_id += 1;
    let lane = Lane::new(desc.priority, desc.capacity);
    lanes.lanes.insert(id, lane);
    drop(lanes);
    put(
        out,
        Instance::create(Object::new("dstorage queue", &QUEUE_VTABLE), Queue { id }),
    )
}

/// The title asks for 32 MiB and stops if this fails.
extern "win64" fn set_staging_buffer_size(_: Factory, size: u32) -> HRESULT {
    tracing::info!(size, "dstorage: staging buffer size");
    if let Some(scheduler) = scheduler() {
        scheduler.lock().staging = u64::from(size);
    }
    S_OK
}

fn text(name: *const c_char) -> String {
    if name.is_null() {
        return String::new();
    }
    // SAFETY: a NUL-terminated name from the title.
    unsafe { CStr::from_ptr(name) }
        .to_string_lossy()
        .into_owned()
}

static FACTORY_VTABLE: Methods<16> = Methods([
    missing::<0> as *const (),
    add_ref as *const (),
    add_ref as *const (),
    missing::<3> as *const (),            // 0x18 (2020: queue creation)
    open_file as *const (),               // 0x20
    create_status_array as *const (),     // 0x28
    missing::<6> as *const (),            // 0x30 (2020: CPU affinity)
    missing::<7> as *const (),            // 0x38 (2020: debug flags)
    set_staging_buffer_size as *const (), // 0x40
    missing::<9> as *const (),
    create_queue as *const (), // 0x50
    missing::<11> as *const (),
    missing::<12> as *const (),
    missing::<13> as *const (),
    missing::<14> as *const (),
    missing::<15> as *const (),
]);

// Files.

struct File {
    file: std::fs::File,
}

static FILE_VTABLE: Methods<8> = Methods([
    missing::<0> as *const (),
    add_ref_instance::<File> as *const (),
    release::<File> as *const (),
    missing::<3> as *const (),
    missing::<4> as *const (),
    missing::<5> as *const (),
    missing::<6> as *const (),
    missing::<7> as *const (),
]);

// Status arrays.

struct StatusArray {
    entries: Box<[AtomicI32]>,
}

type Array = *mut Instance<StatusArray>;

/// The result of the requests before entry `index`: pending, the first
/// failure, or success.
extern "win64" fn status_result(this: Array, index: u32) -> HRESULT {
    // SAFETY: an array we created and the title still holds.
    let entries = &unsafe { &*this }.state.entries;
    entries
        .get(index as usize)
        .map_or(E_INVALIDARG, |e| e.load(Ordering::Acquire))
}

/// The title polls this (entry 0, a `Sleep(1)` loop) and never
/// reads the result itself.
extern "win64" fn is_complete(this: Array, index: u32) -> bool {
    status_result(this, index) != E_PENDING
}

static STATUS_VTABLE: Methods<5> = Methods([
    missing::<0> as *const (),
    add_ref_instance::<StatusArray> as *const (),
    release::<StatusArray> as *const (),
    is_complete as *const (),   // 0x18
    status_result as *const (), // 0x20
]);

// Queues.

/// A queue object: its lane in the scheduler.
struct Queue {
    id: u64,
}

impl Drop for Queue {
    fn drop(&mut self) {
        close_lane(self.id);
    }
}

type QueueRef = *const Instance<Queue>;

/// Every queue's requests, run by a pool of workers.
struct Scheduler {
    lanes: Mutex<Lanes>,
    /// Requests to start, or staging space freed.
    work: Condvar,
    /// A request finished (for full queues and `close`).
    finished: Condvar,
}

/// Priority weights per class (low, normal, high and real-time), as the
/// console's: about 10x per level, counted against request sizes.
const COST: [u64; 3] = [100, 10, 1];
/// The console's default staging buffer.
const STAGING: u64 = 32 << 20;

struct Lanes {
    lanes: HashMap<u64, Lane>,
    next_id: u64,
    /// Submission order over all queues.
    next_seq: u64,
    /// Bytes of staging held by running requests, and the limit.
    staged: u64,
    staging: u64,
    /// A start waited for staging space since the last finish.
    starved: bool,
    /// Weighted round robin: each class's virtual time (bytes × cost), and
    /// the time of the last start; within a class, the lane clock of the
    /// last start.
    clock: [u64; 3],
    now: u64,
    lane_now: [u64; 3],
    /// Since the last debug summary: requests, bytes written, time spent
    /// running them.
    done: (u64, u64, std::time::Duration),
    refused: u64,
    /// BCPack bytes written and time spent on them.
    bcpack: (u64, std::time::Duration),
    since: Option<std::time::Instant>,
    /// Requests started before the title's Submit and page lists that changed
    /// under them, since the start; and what the last line said of them.
    lists: ListCounts,
    lists_said: ListCounts,
}

/// What the layer started before the title's Submit, and what the title's page
/// lists did meanwhile, since the start (always counted; the page lists' line
/// every 5 s tells them). The title fills in a request's page list after it
/// has enqueued the request and before its Submit: a request the layer
/// submits by itself can run on the list as it was, which names page 0 (the
/// request waits, "written late") or the pages its address showed before (the
/// data goes into those, with no word until this count).
///
/// Two kinds of figures for the self-submitted requests. `early_at_risk` is an
/// upper bound: every self-submitted request whose list changed between its
/// enqueue and the title's Submit, whether or not a worker had read the list
/// by then (most still wait their turn at the Submit and run on the right
/// list afterwards). `early_misdirected` is what went wrong: the request had
/// written before the Submit ([`Used`]) and its pages are not the ones the list
/// names at the Submit. A request under way at the Submit (`early_running`) is
/// in neither; the workers' `changed_after_write` tells of it, and also counts
/// a misdirected request once more if its list changed during the write.
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
struct ListCounts {
    /// Read requests the layer submitted by itself, and how often a full
    /// queue did it (`VICTORY_DSTORAGE_HALF=0`'s way out).
    self_submitted: u64,
    full_queues: u64,
    /// With `VICTORY_DSTORAGE_HALF=0`: read requests left for the title's
    /// Submit that a queue half full would have started.
    held: u64,
    /// Page lists looked at in the title's Submit; those that differ from
    /// what they held at enqueue; of them, those that named pages then (no
    /// page 0: stale, not empty).
    lists: u64,
    changed: u64,
    stale: u64,
    /// The same two for the requests the layer had submitted by itself: at
    /// risk only, an upper bound of what went wrong (see above).
    early_at_risk: u64,
    early_at_risk_stale: u64,
    /// Self-submitted requests that had written by the title's Submit; of
    /// them, those whose pages the list no longer names (data in pages the
    /// title means for something else); and those a worker had started that
    /// had not written yet.
    early_written: u64,
    early_misdirected: u64,
    early_running: u64,
    /// Self-submitted requests that were done by the title's Submit and
    /// whose list could not be read any more ([`Listed::now_if_mapped`]): in
    /// none of the counts above.
    early_unread: u64,
    /// Self-submitted requests whose list was not kept for the title's
    /// Submit ([`EARLY_KEPT`]).
    unkept: u64,
    /// The workers' ([`Rereads`]), copied in for the line.
    changed_after_write: u64,
    written_again: u64,
    not_followed: u64,
}

/// Lists of self-submitted requests a queue keeps for the title's next
/// Submit; a title that never submits must not make it grow for ever.
const EARLY_KEPT: usize = 1 << 14;

/// A queue's requests in the scheduler.
struct Lane {
    class: usize,
    capacity: usize,
    /// Bytes started, for round robin among the lanes of a class.
    clock: u64,
    /// Enqueued, not yet submitted.
    unsubmitted: Vec<Command>,
    /// The page lists of requests the layer submitted by itself, until the
    /// title's next Submit compares them.
    early: Vec<Listed>,
    /// With `VICTORY_DSTORAGE_HALF=0`: how many of `unsubmitted` a queue
    /// half full would have submitted by now (else 0).
    held: usize,
    /// Submitted, by sequence number: reads not started, status entries
    /// not written, reads running, and failures not yet reported.
    /// A read the layer submitted by itself carries its [`Used`].
    reads: VecDeque<(u64, Request, Option<Used>)>,
    statuses: VecDeque<(u64, Status)>,
    running: BTreeSet<u64>,
    failures: BTreeMap<u64, HRESULT>,
    closed: bool,
}

// SAFETY: requests point into title memory and our own objects, which stay
// valid until the title has seen them complete; status arrays count their
// references atomically.
unsafe impl Send for Lane {}

/// A read a worker runs.
struct Job {
    lane: u64,
    seq: u64,
    request: Request,
    staging: u64,
    /// Where a self-submitted read notes the pages it wrote.
    used: Option<Used>,
}

// SAFETY: as for `Lane`.
unsafe impl Send for Job {}

/// An optional limit on the shared pool, for machines where file work
/// competes with title and translation threads.
fn worker_count(limit: Option<&str>, available: usize) -> usize {
    let limit = limit.and_then(|value| value.trim().parse::<std::num::NonZeroUsize>().ok());
    limit.map_or(available, |count| count.get().min(available))
}

/// The scheduler, with its workers started on first use; `None` if not
/// even one worker could start.
fn scheduler() -> Option<&'static Scheduler> {
    static SCHEDULER: OnceLock<Option<Scheduler>> = OnceLock::new();
    static STARTED: std::sync::Once = std::sync::Once::new();
    let scheduler = SCHEDULER
        .get_or_init(|| {
            Some(Scheduler {
                lanes: Mutex::new(Lanes {
                    lanes: HashMap::new(),
                    next_id: 0,
                    next_seq: 0,
                    staged: 0,
                    staging: STAGING,
                    starved: false,
                    clock: [0; 3],
                    now: 0,
                    lane_now: [0; 3],
                    done: Default::default(),
                    refused: 0,
                    bcpack: Default::default(),
                    since: None,
                    lists: ListCounts::default(),
                    lists_said: ListCounts::default(),
                }),
                work: Condvar::new(),
                finished: Condvar::new(),
            })
        })
        .as_ref()?;
    STARTED.call_once(|| {
        let available = std::thread::available_parallelism().map_or(4, |n| n.get());
        let limit = std::env::var("VICTORY_DSTORAGE_WORKERS").ok();
        let workers = worker_count(limit.as_deref(), available);
        let started = (0..workers)
            .filter(|i| {
                std::thread::Builder::new()
                    .name(format!("dstorage {i}"))
                    .spawn(|| work(scheduler))
                    .is_ok()
            })
            .count();
        tracing::info!(workers = started, "dstorage: workers");
        // Read here so their lines stand at the start, before the first stream.
        bcpack_bc7();
        half_submits();
        rereads();
    });
    Some(scheduler)
}

impl Scheduler {
    fn lock(&self) -> MutexGuard<'_, Lanes> {
        self.lanes.lock().unwrap_or_else(|e| e.into_inner())
    }
}

/// The walls trace (`VICTORY_WALLS_TRACE`): 0 or unset: off; 1: a line for
/// every read request that fails, with its file; 2: for every request (the
/// list of a launch's reads, by file and offset, is what a launch with the
/// first room's walls and one without are compared by).
fn walls_trace() -> u8 {
    static ON: OnceLock<u8> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("VICTORY_WALLS_TRACE").ok().and_then(|v| v.trim().parse::<u8>().ok()).unwrap_or(0)
    })
}

/// The files opened, by the address of our file object, with their paths
/// (for the walls trace: a request names its file by that address).
static WALLS_FILES: Mutex<Vec<(usize, String)>> = Mutex::new(Vec::new());

/// The walls trace's line for a request that is done.
fn walls_request(request: &Request, result: &Result<(), HRESULT>, started: std::time::Instant) {
    let level = walls_trace();
    if level == 0 || (level == 1 && result.is_ok()) {
        return;
    }
    let file = if request.options & MEMORY_SOURCE != 0 {
        "memory".to_string()
    } else {
        let files = WALLS_FILES.lock().unwrap_or_else(|e| e.into_inner());
        let source = request.source as usize;
        files.iter().find(|f| f.0 == source).map_or_else(|| "?".to_string(), |f| f.1.clone())
    };
    let hr = match result {
        Ok(()) => 0,
        Err(hr) => *hr as u32,
    };
    tracing::info!(
        file,
        offset = request.offset,
        source_size = request.source_size,
        destination_size = request.destination_size,
        to_pages = request.options & PAGE_DESTINATION != 0,
        options = format_args!("{:#x}", request.options),
        ms = started.elapsed().as_millis() as u64,
        ok = result.is_ok(),
        hr = format_args!("{hr:#010x}"),
        "walls trace: a read request is done"
    );
}

/// A worker: runs the next read of the most deserving queue.
fn work(scheduler: &'static Scheduler) {
    let mut lanes = scheduler.lock();
    loop {
        let Some(job) = lanes.start() else {
            lanes = scheduler.work.wait(lanes).unwrap_or_else(|e| e.into_inner());
            continue;
        };
        drop(lanes);
        let started = std::time::Instant::now();
        let result = execute(&job.request, job.used.as_deref());
        walls_request(&job.request, &result, started);
        lanes = scheduler.lock();
        lanes.finish(&job, result);
        lanes.count(&job, started);
        if std::mem::take(&mut lanes.starved) {
            scheduler.work.notify_all();
        }
        scheduler.finished.notify_all();
    }
}

impl Lanes {
    /// Counts a finished request; every 5 s a debug line sums them up.
    fn count(&mut self, job: &Job, started: std::time::Instant) {
        let (requests, bytes, busy) = &mut self.done;
        *requests += 1;
        *bytes += u64::from(job.request.destination_size);
        *busy += started.elapsed();
        if job.request.options & BCPACK != 0 {
            self.bcpack.0 += u64::from(job.request.destination_size);
            self.bcpack.1 += started.elapsed();
        }
        let since = *self.since.get_or_insert(started);
        let elapsed = since.elapsed();
        if elapsed.as_secs() >= 5 {
            let waiting: usize = self.lanes.values().map(|l| l.reads.len()).sum();
            let reading = READING.swap(0, Ordering::Relaxed) as f64 / 1e9;
            let lists = REREADS.told(self.lists);
            let said = std::mem::replace(&mut self.lists_said, lists);
            tracing::debug!(
                requests = *requests,
                mb_per_s = format_args!("{:.1}", *bytes as f64 / elapsed.as_secs_f64() / 1e6),
                busy_workers = format_args!("{:.2}", busy.as_secs_f64() / elapsed.as_secs_f64()),
                reading_workers = format_args!("{:.2}", reading / elapsed.as_secs_f64()),
                staging_waits = std::mem::take(&mut self.refused),
                bcpack_mb = self.bcpack.0 / 1_000_000,
                bcpack_workers = format_args!("{:.2}", self.bcpack.1.as_secs_f64() / elapsed.as_secs_f64()),
                waiting,
                self_submitted = lists.self_submitted - said.self_submitted,
                lists_changed = lists.changed - said.changed,
                "dstorage: last {:.1} s",
                elapsed.as_secs_f64()
            );
            // At info, since the summary above is not in a run's log: what
            // the layer submitted by itself, the lists at the title's Submit
            // against their enqueue (at risk: an upper bound) and against
            // what the early requests wrote (misdirected), and the lists
            // after their write ([`ListCounts`]), whenever a total moved.
            if lists != said {
                tracing::info!(
                    self_submitted = lists.self_submitted,
                    full_queue_submits = lists.full_queues,
                    held_for_submit = lists.held,
                    lists = lists.lists,
                    changed = lists.changed,
                    stale = lists.stale,
                    early_at_risk = lists.early_at_risk,
                    early_at_risk_stale = lists.early_at_risk_stale,
                    early_written = lists.early_written,
                    early_misdirected = lists.early_misdirected,
                    early_running = lists.early_running,
                    early_unread = lists.early_unread,
                    early_unkept = lists.unkept,
                    changed_after_write = lists.changed_after_write,
                    written_again = lists.written_again,
                    not_followed = lists.not_followed,
                    "dstorage: page lists, since the start"
                );
            }
            self.done = Default::default();
            self.bcpack = Default::default();
            self.since = None;
            let tables = TABLES.get().and_then(|t| t.as_ref().ok());
            if let Some((new, total)) = tables.and_then(|t| bc7_progress(t, &BC7_SAID)) {
                tracing::info!(
                    "dstorage: BC7 blocks unpacked under the corrected rule (VICTORY_BCPACK_BC7): \
                     {new} in the last {:.1} s, {total} since the start",
                    elapsed.as_secs_f64()
                );
            }
        }
    }

    /// Starts the next read of the class with the least virtual time, from
    /// its lane that has started the fewest bytes, if the staging buffer
    /// has room for it (or nothing else holds any).
    fn start(&mut self) -> Option<Job> {
        let busy = || self.lanes.iter().filter(|(_, l)| !l.reads.is_empty());
        let (_, class) = busy().map(|(_, l)| (self.clock[l.class], l.class)).min()?;
        let (_, _, id) = busy()
            .filter(|(_, l)| l.class == class)
            .filter_map(|(&id, l)| Some((l.clock, l.reads.front()?.0, id)))
            .min()?;
        let lane = self.lanes.get_mut(&id)?;
        let staging = staging_bytes(&lane.reads.front()?.1);
        if self.staged > 0 && self.staged + staging > self.staging {
            self.starved = true;
            self.refused += 1;
            return None;
        }
        let (seq, request, used) = lane.reads.pop_front()?;
        if let Some(used) = &used {
            used.store(STARTED, Ordering::Release);
        }
        lane.running.insert(seq);
        self.staged += staging;
        let size = u64::from(request.destination_size.max(request.source_size)).max(1);
        self.now = self.clock[class];
        self.clock[class] += size * COST[class];
        self.lane_now[class] = lane.clock;
        lane.clock += size;
        Some(Job {
            lane: id,
            seq,
            request,
            staging,
            used,
        })
    }

    fn finish(&mut self, job: &Job, result: Result<(), HRESULT>) {
        self.staged -= job.staging;
        if let (Some(used), Err(_)) = (&job.used, &result) {
            used.store(UNWRITTEN, Ordering::Release);
        }
        if let Some(lane) = self.lanes.get_mut(&job.lane) {
            lane.running.remove(&job.seq);
            if let Err(hr) = result {
                lane.failures.insert(job.seq, hr);
            }
            lane.flush();
        }
    }

    /// Whether lane `id` takes one more command. Without `half`
    /// (`VICTORY_DSTORAGE_HALF=0`), a queue full of commands nobody
    /// submitted, with nothing waiting or running that could make room,
    /// submits itself: the caller then wakes the workers and asks again
    /// ([`wait_for_room`]). (With `half` such a queue cannot be: it submits
    /// itself long before.)
    fn room(&mut self, id: u64, half: bool) -> Room {
        let Some(lane) = self.lanes.get(&id).filter(|l| !l.closed) else {
            return Room::Gone;
        };
        // One slot stays free, as the console's count of empty slots says.
        if lane.entries() + 1 < lane.capacity.max(2) {
            return Room::Free;
        }
        if half || !lane.stuck() {
            return Room::Full;
        }
        let commands = lane.unsubmitted.len();
        self.submit_early(id, true);
        let so_far = self.lists.full_queues;
        if so_far.is_power_of_two() {
            tracing::warn!(
                queue = id,
                commands,
                so_far,
                "dstorage: a queue full of commands the title has not submitted submits itself \
                 (VICTORY_DSTORAGE_HALF=0)"
            );
        }
        Room::Escaped
    }

    /// Adds a command to a lane with room. With `half` the lane submits
    /// itself once half of it is enqueued, as the console does; whether it
    /// did. Without, the requests it would have started are counted and stay
    /// for the title's Submit.
    fn push(&mut self, id: u64, command: Command, half: bool) -> bool {
        let Some(lane) = self.lanes.get_mut(&id) else {
            return false;
        };
        lane.unsubmitted.push(command);
        let due = lane.unsubmitted.len() - lane.held >= (lane.capacity / 2).max(1);
        if due && !half {
            let reads = |c: &&Command| matches!(c, Command::Read(..));
            self.lists.held += lane.unsubmitted[lane.held..].iter().filter(reads).count() as u64;
            lane.held = lane.unsubmitted.len();
        }
        let submits = due && half;
        if submits {
            self.submit_early(id, false);
        }
        submits
    }

    /// The layer's own submit, before the title's: counted, and the page
    /// lists of its requests kept for the title's Submit to compare, each
    /// with the note of what its request wrote (`full`: by a full queue, not
    /// at half).
    fn submit_early(&mut self, id: u64, full: bool) {
        if let Some(lane) = self.lanes.get_mut(&id) {
            self.lists.full_queues += u64::from(full);
            for command in &lane.unsubmitted {
                let Command::Read(_, listed) = command else {
                    continue;
                };
                self.lists.self_submitted += 1;
                match listed {
                    Some(listed) if lane.early.len() < EARLY_KEPT => lane.early.push(listed.clone()),
                    Some(_) => self.lists.unkept += 1,
                    None => {}
                }
            }
        }
        self.release(id, true);
    }

    /// The title's Submit: moves a queue's enqueued commands to the workers.
    /// The title has filled in their page lists by now, so each is compared
    /// with what it held at enqueue, and so are those of the requests the
    /// layer had submitted by itself (they are the title's own page table,
    /// which it wrote just before this call). A changed list of a
    /// self-submitted request only says it was at risk; what it wrote, if it
    /// has written, says whether its data went astray ([`ListCounts`]).
    fn submit(&mut self, id: u64) {
        if let Some(lane) = self.lanes.get_mut(&id) {
            let counts = &mut self.lists;
            for listed in std::mem::take(&mut lane.early) {
                let used = listed.used.load(Ordering::Acquire);
                // A request that is not done still needs its list, as its
                // worker does (and none finishes while we hold the lock). One
                // that is done may have been seen done by the title, which is
                // then free to give the list's memory back: read with care.
                let now = match used {
                    WAITING | STARTED => Some(listed.now()),
                    _ => listed.now_if_mapped(),
                };
                let Some(now) = now else {
                    counts.early_unread += 1;
                    continue;
                };
                counts.lists += 1;
                if now != listed.hash {
                    counts.changed += 1;
                    counts.stale += u64::from(listed.named);
                    counts.early_at_risk += 1;
                    counts.early_at_risk_stale += u64::from(listed.named);
                }
                match used {
                    WAITING | UNWRITTEN => {}
                    STARTED => counts.early_running += 1,
                    written => {
                        counts.early_written += 1;
                        counts.early_misdirected += u64::from(written != written_mark(now));
                    }
                }
            }
            for command in &lane.unsubmitted {
                let Command::Read(_, Some(listed)) = command else {
                    continue;
                };
                counts.lists += 1;
                if listed.changed() {
                    counts.changed += 1;
                    counts.stale += u64::from(listed.named);
                }
            }
        }
        self.release(id, false);
    }

    /// Moves a queue's enqueued commands to the workers; `early`: before the
    /// title's Submit, so each read with a page list takes its [`Used`] along.
    fn release(&mut self, id: u64, early: bool) {
        let Some(class) = self.lanes.get(&id).map(|l| l.class) else {
            return;
        };
        // A class that had nothing waiting starts from now, not from the
        // credit it left behind.
        if !self
            .lanes
            .values()
            .any(|l| l.class == class && !l.reads.is_empty())
        {
            self.clock[class] = self.clock[class].max(self.now);
        }
        let Some(lane) = self.lanes.get_mut(&id) else {
            return;
        };
        if lane.reads.is_empty() {
            lane.clock = lane.clock.max(self.lane_now[class]);
        }
        lane.held = 0;
        for command in std::mem::take(&mut lane.unsubmitted) {
            let seq = self.next_seq;
            self.next_seq += 1;
            match command {
                Command::Read(request, listed) => {
                    let used = listed.filter(|_| early).map(|l| l.used);
                    lane.reads.push_back((seq, request, used));
                }
                Command::Status(status) => lane.statuses.push_back((seq, status)),
            }
        }
        lane.flush();
    }
}

impl Lane {
    fn new(priority: i8, capacity: u16) -> Lane {
        Lane {
            class: priority.clamp(-1, 1).wrapping_add(1) as usize,
            capacity: usize::from(capacity),
            clock: 0,
            unsubmitted: Vec::new(),
            early: Vec::new(),
            held: 0,
            reads: VecDeque::new(),
            statuses: VecDeque::new(),
            running: BTreeSet::new(),
            failures: BTreeMap::new(),
            closed: false,
        }
    }

    /// Requests and status entries held, submitted or not.
    fn entries(&self) -> usize {
        self.unsubmitted.len() + self.reads.len() + self.statuses.len() + self.running.len()
    }

    /// Holding commands nobody submitted, and nothing waiting or running
    /// whose end would make room.
    fn stuck(&self) -> bool {
        !self.unsubmitted.is_empty() && self.reads.is_empty() && self.running.is_empty()
    }

    /// Writes the status entries whose earlier reads have all finished.
    fn flush(&mut self) {
        while let Some(&(seq, _)) = self.statuses.front() {
            let waiting = self.reads.front().map(|r| r.0);
            if waiting.into_iter().chain(self.running.first().copied()).any(|s| s < seq) {
                return;
            }
            let Some((_, status)) = self.statuses.pop_front() else {
                return;
            };
            let later = self.failures.split_off(&seq);
            let first = std::mem::replace(&mut self.failures, later)
                .into_values()
                .next();
            status
                .entry()
                .store(first.unwrap_or(S_OK), Ordering::Release);
        }
    }
}

/// Staging bytes a request holds while it runs: what it buffers between
/// the file and the destination. Raw reads go straight to their
/// destination, memory sources need none (as on the console).
fn staging_bytes(request: &Request) -> u64 {
    let buffered = request.options & (ZLIB | BCPACK | PAGE_DESTINATION) != 0;
    if buffered && request.options & MEMORY_SOURCE == 0 {
        u64::from(request.source_size)
    } else {
        0
    }
}

/// Ends a queue: what was not started is dropped, and this waits for the
/// reads already running (they write title memory).
fn close_lane(id: u64) {
    let Some(scheduler) = scheduler() else {
        return;
    };
    let mut lanes = scheduler.lock();
    let Some(lane) = lanes.lanes.get_mut(&id) else {
        return;
    };
    lane.closed = true;
    lane.unsubmitted.clear();
    lane.early.clear();
    lane.held = 0;
    lane.reads.clear();
    lane.statuses.clear(); // releases their arrays
    while lanes.lanes.get(&id).is_some_and(|l| !l.running.is_empty()) {
        lanes = scheduler
            .finished
            .wait(lanes)
            .unwrap_or_else(|e| e.into_inner());
    }
    lanes.lanes.remove(&id);
    scheduler.finished.notify_all();
}

/// A read request as the title builds it, 0x48 bytes.
#[repr(C)]
#[derive(Clone, Copy)]
struct Request {
    options: u64,
    /// An address, or with `PAGE_DESTINATION` an array of 64 KiB page
    /// numbers.
    destination: *mut c_void,
    /// With `PAGE_DESTINATION`, the low 16 bits are where in the first page
    /// the destination starts.
    page_offset: u64,
    destination_size: u32,
    /// Our file object, or with `MEMORY_SOURCE` an address.
    source: *const c_void,
    offset: u64,
    source_size: u32,
    /// Compressed size between two decompression stages; unused here.
    intermediate_size: u32,
    /// Matched by cancellation; the title leaves it 0.
    tag: u64,
    name: *const c_char,
}

// Request options.
/// Inflate zlib (RFC 1950) data.
const ZLIB: u64 = 1;
/// Bits 1-4: decode BCPack data of this BC format number (0: none).
const BCPACK: u64 = 0xf << 1;
const PAGE_DESTINATION: u64 = 1 << 21;
const MEMORY_SOURCE: u64 = 1 << 22;
// Bits 5-20 select a further transform, bit 23 a source in physical pages;
// The title's packages need neither, so requests with them fail.

const PAGE: usize = 64 * 1024;

enum Command {
    /// A read, with its page list as the title enqueued it.
    Read(Request, Option<Listed>),
    Status(Status),
}

/// What [`Lanes::room`] says of a queue about to take a command.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Room {
    Free,
    /// Full: wait for a request to finish.
    Full,
    /// Full, and it has just submitted itself: wake the workers and ask
    /// again (status entries with no read before them are written at once,
    /// and then nobody would wake a caller that waited).
    Escaped,
    /// Closed or gone: the command is dropped.
    Gone,
}

/// A request's page list at enqueue: where it is, how many numbers the
/// request reads from it, a hash of them, and whether none was page 0; and
/// what became of the request, if the layer submits it by itself.
#[derive(Clone)]
struct Listed {
    list: *const usize,
    count: usize,
    hash: u64,
    named: bool,
    used: Used,
}

/// What became of a read the layer submitted by itself, shared by its queue
/// (for the title's Submit) and the worker that runs it: [`WAITING`],
/// [`STARTED`] by a worker, [`UNWRITTEN`] (it failed), or the mark of the
/// pages its first write went into ([`written_mark`]).
type Used = Arc<AtomicU64>;
const WAITING: u64 = 0;
const STARTED: u64 = 1;
const UNWRITTEN: u64 = 2;

/// A [`Used`] for a list that hashes to `hash` ([`list_hash`]): never one of
/// the three states above.
fn written_mark(hash: u64) -> u64 {
    hash | 1 << 63
}

impl Listed {
    /// None without a page list, or for a request `execute` refuses before
    /// it reads one. The numbers read are the ones a worker reads.
    fn of(request: &Request) -> Option<Listed> {
        let options = request.options;
        let refused = options & !(ZLIB | BCPACK | PAGE_DESTINATION | MEMORY_SOURCE) != 0
            || request.source.is_null()
            || request.destination.is_null();
        let raw = options & (ZLIB | BCPACK) == 0;
        if refused || options & PAGE_DESTINATION == 0 || (raw && request.source_size > request.destination_size) {
            return None;
        }
        let len = if raw { request.source_size } else { request.destination_size } as usize;
        let count = ((request.page_offset & 0xffff) as usize + len).div_ceil(PAGE);
        let list = request.destination.cast::<usize>().cast_const();
        let (hash, named) = hash_in_place(list, count);
        Some(Listed {
            list,
            count,
            hash,
            named,
            used: Used::default(),
        })
    }

    /// The hash of the numbers the list holds now. For a request that is
    /// not done: the title keeps its list until then.
    fn now(&self) -> u64 {
        hash_in_place(self.list, self.count).0
    }

    /// The same for a request that may be done, whose list the title may
    /// have given back: read through the kernel, which answers memory that
    /// is no longer mapped with an error where a read of ours would fault.
    /// `None`: not read.
    #[cfg(target_os = "linux")]
    fn now_if_mapped(&self) -> Option<u64> {
        let mut numbers = [0usize; 64];
        let (mut hash, mut done) = (self.count as u64, 0);
        while done < self.count {
            let n = (self.count - done).min(numbers.len());
            let bytes = n * size_of::<usize>();
            let ours = libc::iovec {
                iov_base: numbers.as_mut_ptr().cast(),
                iov_len: bytes,
            };
            let titles = libc::iovec {
                iov_base: self.list.wrapping_add(done).cast_mut().cast(),
                iov_len: bytes,
            };
            // SAFETY: the kernel writes `bytes` bytes of `numbers` at most,
            // and only reads the other side, with an error if it cannot.
            let read = unsafe { libc::process_vm_readv(libc::getpid(), &ours, 1, &titles, 1, 0) };
            if usize::try_from(read) != Ok(bytes) {
                return None;
            }
            hash = hash_more(hash, numbers[..n].iter().copied());
            done += n;
        }
        Some(hash)
    }

    /// Not on this host: nothing here reads memory that may be gone.
    #[cfg(not(target_os = "linux"))]
    fn now_if_mapped(&self) -> Option<u64> {
        None
    }

    /// Whether the list holds other numbers now.
    fn changed(&self) -> bool {
        self.now() != self.hash
    }
}

/// A hash of page numbers, for telling a list that changed.
fn list_hash(pages: &[usize]) -> u64 {
    hash_more(pages.len() as u64, pages.iter().copied())
}

/// [`list_hash`], from the count of numbers on: `hash` with `pages` in.
fn hash_more(hash: u64, pages: impl Iterator<Item = usize>) -> u64 {
    pages.fold(hash, |hash, page| {
        (hash.rotate_left(23) ^ page as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)
    })
}

/// [`list_hash`] of the `count` numbers at `list` as they are now, and
/// whether none of them is page 0: read where they are, volatile as
/// [`page_list`] reads them, with nothing allocated (the title's thread does
/// this at every enqueue, and its Submit under the scheduler's lock).
fn hash_in_place(list: *const usize, count: usize) -> (u64, bool) {
    let mut named = true;
    // SAFETY: the title's list holds `count` page numbers.
    let pages = (0..count).map(|k| unsafe { list.add(k).read_volatile() });
    let hash = hash_more(count as u64, pages.inspect(|&page| named &= page != 0));
    (hash, named)
}

/// A status entry to write, holding a reference on its array.
struct Status {
    array: Array,
    index: u32,
}

impl Drop for Status {
    fn drop(&mut self) {
        release(self.array);
    }
}

impl Status {
    fn entry(&self) -> &AtomicI32 {
        // SAFETY: we hold a reference; the index was checked when enqueued.
        &unsafe { &*self.array }.state.entries[self.index as usize]
    }
}

extern "win64" fn enqueue_request(this: QueueRef, request: *const Request) {
    // SAFETY: the title passes its request (null tolerated).
    let Some(&request) = (unsafe { request.as_ref() }) else {
        return;
    };
    queue(this, Command::Read(request, Listed::of(&request)));
}

extern "win64" fn enqueue_status(this: QueueRef, array: Array, index: u32) {
    // SAFETY: the title passes an array we created (null tolerated).
    let Some(entries) = (unsafe { array.as_ref() }).map(|a| &a.state.entries) else {
        return;
    };
    let Some(entry) = entries.get(index as usize) else {
        tracing::warn!(index, "dstorage: status entry out of range");
        return;
    };
    entry.store(E_PENDING, Ordering::Release);
    add_ref_instance(array);
    queue(this, Command::Status(Status { array, index }));
}

/// Whether a queue submits itself once half of it is enqueued, as the
/// console does: yes, unless `VICTORY_DSTORAGE_HALF=0`. The title's batches
/// hold more than half of its queues now and then, and it fills in their
/// page lists only in its own submit, after it has enqueued them all: the
/// requests started before that run on lists of page 0 or of the pages their
/// addresses showed before ([`ListCounts`] counts both). With 0, requests
/// wait for the title's Submit, and only a queue full of commands nobody
/// submitted submits itself ([`Lanes::room`]). Read once, with a line when it
/// is 0. The rule is foxhound's (crates/victory-hle/src/modules/dstorage.rs,
/// in its tree since 4000506), written afresh here.
fn half_submits() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = !std::env::var_os("VICTORY_DSTORAGE_HALF").is_some_and(|v| v == "0");
        if !on {
            tracing::info!(
                "dstorage: a queue half full no longer submits itself: requests wait for the title's \
                 Submit, and only a queue full of commands nobody submitted submits itself \
                 (VICTORY_DSTORAGE_HALF=0)"
            );
        }
        on
    })
}

/// Adds a command to the queue; blocks while the queue is full, and
/// submits on its own once half of it is enqueued, as the console does
/// (unless [`half_submits`] says no).
fn queue(this: QueueRef, command: Command) {
    // SAFETY: a queue we created and the title still holds.
    let id = unsafe { &*this }.state.id;
    let Some(scheduler) = scheduler() else {
        return;
    };
    let half = half_submits();
    let Some(mut lanes) = wait_for_room(scheduler, scheduler.lock(), id, half) else {
        return; // closed: dropped (a status releases its array)
    };
    if lanes.push(id, command, half) {
        scheduler.work.notify_all();
    }
}

/// Blocks while lane `id` is full; `None` once it is closed or gone. A full
/// queue that submits itself ([`Lanes::room`], `VICTORY_DSTORAGE_HALF=0` only)
/// is asked again before any wait, as foxhound's queue() does: if it held
/// status entries only, they are all written by now, the queue has room, and
/// no worker has a job whose end would wake a waiting caller.
fn wait_for_room<'a>(
    scheduler: &'a Scheduler,
    mut lanes: MutexGuard<'a, Lanes>,
    id: u64,
    half: bool,
) -> Option<MutexGuard<'a, Lanes>> {
    loop {
        match lanes.room(id, half) {
            Room::Gone => return None,
            Room::Free => return Some(lanes),
            Room::Escaped => {
                scheduler.work.notify_all();
                continue;
            }
            Room::Full => {}
        }
        lanes = scheduler
            .finished
            .wait(lanes)
            .unwrap_or_else(|e| e.into_inner());
    }
}

extern "win64" fn submit(this: QueueRef) {
    // SAFETY: as above.
    let id = unsafe { &*this }.state.id;
    let Some(scheduler) = scheduler() else {
        return;
    };
    let mut lanes = scheduler.lock();
    let pending = lanes.lanes.get(&id).map_or(0, |l| l.unsubmitted.len());
    tracing::debug!(commands = pending, "dstorage: submit");
    lanes.submit(id);
    scheduler.work.notify_all();
}

/// Ends the queue whatever its reference count: what was not started never
/// completes, and this returns once the reads already running have
/// finished. The title calls this, not `Release`.
extern "win64" fn close(this: QueueRef) {
    // SAFETY: as above.
    close_lane(unsafe { &*this }.state.id);
}

/// Reads, inflates and/or unpacks, and writes one request; a write into
/// physical pages notes them in `used` ([`Used`]).
fn execute(request: &Request, used: Option<&AtomicU64>) -> Result<(), HRESULT> {
    let options = request.options;
    let fail = |hr: HRESULT, why: &str| {
        tracing::warn!(
            options = format_args!("{options:#x}"),
            offset = request.offset,
            source_size = request.source_size,
            destination_size = request.destination_size,
            intermediate_size = request.intermediate_size,
            tag = request.tag,
            name = text(request.name),
            hr = format_args!("{:#010x}", hr as u32),
            "dstorage: request failed: {why}"
        );
        hr
    };
    if options & !(ZLIB | BCPACK | PAGE_DESTINATION | MEMORY_SOURCE) != 0 {
        return Err(fail(E_NOTIMPL, "unsupported options"));
    }
    if request.source.is_null() || request.destination.is_null() {
        return Err(fail(E_INVALIDARG, "no source or destination"));
    }
    let bc = ((options & BCPACK) >> 1) as u8;
    let size = request.destination_size as usize;
    if options & (ZLIB | BCPACK) == 0 {
        if request.source_size > request.destination_size {
            return Err(fail(E_INVALIDARG, "source larger than destination"));
        }
        let size = request.source_size as usize;
        return into_destination(request, size, used, |out| read_into(request, out).map(|()| size))
            .map_err(|hr| fail(hr, "copying"));
    }
    let tables = if bc != 0 { Some(bcpack_tables()?) } else { None };
    let source = read_source(request).map_err(|hr| fail(hr, "reading the source"))?;
    // The console's order: zlib first, then BCPack.
    let source = if bc != 0 && options & ZLIB != 0 {
        let mut packed = vec![0; request.intermediate_size as usize];
        let n = inflate(&source, &mut packed).map_err(|hr| fail(hr, "zlib"))?;
        packed.truncate(n);
        Cow::Owned(packed)
    } else {
        source
    };
    into_destination(request, size, used, |out| match tables {
        Some(tables) => bcpack::decode(bc, &source, out, tables)
            .map(|()| out.len())
            .map_err(|e| fail(INVALID_DATA, &e.to_string())),
        None => inflate(&source, out).map_err(|hr| fail(hr, "zlib")),
    })?;
    tracing::trace!(
        options = format_args!("{options:#x}"),
        offset = request.offset,
        size,
        "dstorage: request done"
    );
    Ok(())
}

/// Inflates a zlib stream into `out`, returning the bytes written. A stream
/// that ends short of `out` passes: the title's chunks fill it exactly, and
/// nothing says that is required.
fn inflate(source: &[u8], out: &mut [u8]) -> Result<usize, HRESULT> {
    miniz_oxide::inflate::decompress_slice_iter_to_slice(out, std::iter::once(source), true, false)
        .map_err(|status| {
            tracing::debug!(?status, "dstorage: zlib stream");
            INVALID_DATA
        })
}

/// The BCPack format's constant tables, parsed once for the process
/// ([`bcpack_tables`]).
static TABLES: OnceLock<Result<Tables, String>> = OnceLock::new();
/// The corrected rule's BC7 blocks the last 5 s line told of.
static BC7_SAID: AtomicU64 = AtomicU64::new(0);

/// Whether BC7 streams are unpacked the corrected way (`VICTORY_BCPACK_BC7=1`;
/// off unless set: `Tables::parse_with` has the two readings). Read once,
/// with a line when it is on. Nothing on disk holds unpacked blocks (they go
/// to the title's memory and from there to the card), so a launch with the
/// switch changed needs nothing emptied.
fn bcpack_bc7() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("VICTORY_BCPACK_BC7").is_some_and(|v| v == "1");
        if on {
            tracing::info!(
                "dstorage: BC7 streams unpacked under the corrected rule: all 32 index slots of a \
                 dictionary entry, a channel rotation in modes 4 and 5 only (VICTORY_BCPACK_BC7)"
            );
        }
        on
    })
}

/// For the 5 s line of the corrected BC7 rule: the blocks `tables` unpacked
/// under it since `said` was last brought up to date, and in all. None with
/// tables of the first reading (the switch unset): they count nothing.
fn bc7_progress(tables: &Tables, said: &AtomicU64) -> Option<(u64, u64)> {
    if !tables.bc7_corrected() {
        return None;
    }
    let total = tables.bc7_corrected_blocks();
    let before = said.swap(total, Ordering::Relaxed);
    Some((total.saturating_sub(before), total))
}

/// The BCPack format's constant tables, parsed once for the process. If
/// they do not parse every BCPack request fails: one warning, then debug.
fn bcpack_tables() -> Result<&'static Tables, HRESULT> {
    static WARNED: AtomicBool = AtomicBool::new(false);
    match TABLES.get_or_init(load_bcpack_tables) {
        Ok(tables) => Ok(tables),
        Err(why) if !WARNED.swap(true, Ordering::Relaxed) => {
            tracing::warn!("dstorage: BCPack requests fail: {why} (more at debug)");
            Err(E_NOTIMPL)
        }
        Err(_) => {
            tracing::debug!("dstorage: BCPack request failed: no tables");
            Err(E_NOTIMPL)
        }
    }
}

/// The tables VIctory ships with.
#[cfg(not(test))]
fn load_bcpack_tables() -> Result<Tables, String> {
    Tables::builtin_with(bcpack_bc7()).map_err(|e| format!("the built-in BCPack tables: {e}"))
}

/// Tests decode streams made against tables of their own, from this folder.
#[cfg(test)]
static BCPACK_DIR: OnceLock<std::path::PathBuf> = OnceLock::new();

#[cfg(test)]
fn use_bcpack_tables(dir: std::path::PathBuf) {
    let _ = BCPACK_DIR.set(dir);
}

#[cfg(test)]
fn load_bcpack_tables() -> Result<Tables, String> {
    let dir = BCPACK_DIR.get().ok_or("no folder set for the test tables")?;
    let bytes = std::fs::read(dir.join("tables.bin")).map_err(|e| e.to_string())?;
    Tables::parse(&bytes).map_err(|e| e.to_string())
}

/// A compressed request's source: borrowed from memory, or read from the
/// file.
fn read_source(request: &Request) -> Result<Cow<'static, [u8]>, HRESULT> {
    let size = request.source_size as usize;
    if request.options & MEMORY_SOURCE != 0 {
        // SAFETY: the title's source holds `size` bytes until completion.
        let bytes = unsafe { std::slice::from_raw_parts(request.source.cast(), size) };
        return Ok(Cow::Borrowed(bytes));
    }
    let mut bytes = vec![0; size];
    read_into(request, &mut bytes)?;
    Ok(Cow::Owned(bytes))
}

/// Nanoseconds workers spent reading files, for the debug summary.
static READING: AtomicU64 = AtomicU64::new(0);

/// Fills `out` (the source size) from the request's file or memory.
fn read_into(request: &Request, out: &mut [u8]) -> Result<(), HRESULT> {
    if request.options & MEMORY_SOURCE != 0 {
        // SAFETY: the title's source holds `out.len()` bytes until completion.
        out.copy_from_slice(unsafe { std::slice::from_raw_parts(request.source.cast(), out.len()) });
        return Ok(());
    }
    // SAFETY: a file object we created; the title keeps it open.
    let file = &unsafe { &*request.source.cast::<Instance<File>>() }
        .state
        .file;
    let started = std::time::Instant::now();
    let mut done = 0;
    let result = loop {
        if done == out.len() {
            break Ok(());
        }
        #[cfg(windows)]
        let read = file.seek_read(&mut out[done..], request.offset + done as u64);
        #[cfg(target_os = "linux")]
        let read = file.read_at(&mut out[done..], request.offset + done as u64);
        match read {
            Ok(0) => break Err(END_OF_FILE),
            Ok(n) => done += n,
            // The kernel refused to write the destination: title memory the
            // GPU side watches, protected again by another thread after
            // `kernel_will_write` opened it (a read by the kernel takes no
            // fault for the watch to open). It answered EFAULT, the title
            // got 0x8007001f and stopped at a breakpoint at world start
            // (exe+0x22106e0, runs goff2 and small2). Read into a buffer
            // instead and copy: the copy faults as the watch expects.
            #[cfg(target_os = "linux")]
            Err(error) if error.raw_os_error() == Some(libc::EFAULT) => {
                let n = BOUNCED.fetch_add(1, Ordering::Relaxed) + 1;
                if n == 1 || n.is_multiple_of(100) {
                    tracing::warn!(
                        so_far = n,
                        offset = request.offset + done as u64,
                        bytes = out.len() - done,
                        "dstorage: the kernel could not write the destination; read through a buffer"
                    );
                }
                break bounce(file, request.offset + done as u64, &mut out[done..]);
            }
            Err(error) => break Err(from_win32(&error)),
        }
    };
    READING.fetch_add(started.elapsed().as_nanos() as u64, Ordering::Relaxed);
    result
}

/// Reads [`read_into`] took through a buffer ([`bounce`]).
#[cfg(target_os = "linux")]
static BOUNCED: AtomicU64 = AtomicU64::new(0);

/// Fills `out` from `file` at `offset` through a buffer of our own, then
/// copies it: a write by this thread, which the watch on title memory
/// opens as it opens the title's own.
#[cfg(target_os = "linux")]
fn bounce(file: &std::fs::File, offset: u64, out: &mut [u8]) -> Result<(), HRESULT> {
    let mut buffer = vec![0u8; out.len()];
    let mut done = 0;
    while done < buffer.len() {
        match file.read_at(&mut buffer[done..], offset + done as u64) {
            Ok(0) => return Err(END_OF_FILE),
            Ok(n) => done += n,
            Err(error) => return Err(from_win32(&error)),
        }
    }
    out.copy_from_slice(&buffer);
    Ok(())
}

/// Runs `fill` on the destination's first `len` bytes; `fill` returns how
/// many it produced. GPU-visible destinations are host memory like the
/// rest (GPU address = CPU address), so an address is written in place;
/// physical pages are too when they are consecutive pages of one
/// allocation, and otherwise go through a buffer.
fn into_destination(
    request: &Request,
    len: usize,
    used: Option<&AtomicU64>,
    mut fill: impl FnMut(&mut [u8]) -> Result<usize, HRESULT>,
) -> Result<(), HRESULT> {
    if request.options & PAGE_DESTINATION == 0 {
        // Diagnostics (`VICTORY_GEO_CHECK`): a file read's until filled.
        let _geo = GeoFill::new(|| vec![(request.destination as usize, len)]);
        // Raw reads land through the kernel, which does not fault into the
        // GPU side's guard on title buffers; open them first.
        victory_gpu::kernel_will_write(request.destination as usize, len);
        // Under way until filled: no texture there is uploaded half written
        // (`VICTORY_TEXTURE_WRITE_WAIT`).
        let _writing = Writing::new(vec![(request.destination as usize, len)]);
        // SAFETY: the title's destination holds `destination_size` bytes, at
        // least `len`, and nothing else writes it until completion.
        let out = unsafe { std::slice::from_raw_parts_mut(request.destination.cast::<u8>(), len) };
        return fill(out).map(drop);
    }
    let offset = (request.page_offset & 0xffff) as usize;
    // The title passes a page number per 64 KiB of destination, which
    // holds at least `len` bytes from `offset`.
    let list = request.destination.cast::<usize>().cast_const();
    // The title memory that shows those pages, under way until written, as
    // above: a placed texture streamed in shows each block as it is decoded.
    #[cfg(target_os = "linux")]
    let _writing = victory_gpu::title_writes_tracked().then(|| {
        let mut w = Writing::new(super::xmem::shown_ranges(&page_list(list, (offset + len).div_ceil(PAGE)), offset, len));
        w.pages = Some((list, offset, len));
        w
    });
    // Diagnostics (`VICTORY_GEO_CHECK`): the title memory showing those
    // pages is a file read's until filled (written past its guards).
    #[cfg(target_os = "linux")]
    let _geo = GeoFill::new(|| super::xmem::shown_ranges(&page_list(list, (offset + len).div_ceil(PAGE)), offset, len));
    // A further write (`VICTORY_DSTORAGE_REREAD=1`) goes to other pages: the
    // title memory that shows those is under way for it, as the first
    // list's is above (which only knows the ranges of the first list).
    #[cfg(target_os = "linux")]
    let again = |pages: &[usize]| {
        victory_gpu::title_writes_tracked().then(|| Writing::new(super::xmem::shown_ranges(pages, offset, len)))
    };
    #[cfg(not(target_os = "linux"))]
    let again = |_: &[usize]| None::<Writing>;
    let after = After {
        follow: rereads(),
        counts: &REREADS,
        used,
        begin: &again,
    };
    into_listed_pages(list, (offset + len).div_ceil(PAGE), offset, len, fill, after)
}

/// What [`into_listed_pages`] does once the first write is done: whether a
/// list that changed is followed (`VICTORY_DSTORAGE_REREAD=1`), where that is
/// counted, where the pages of the first write are noted ([`Used`]), and what
/// says a further write into other pages is under way (called with the new
/// pages before it; what it gives is dropped after it).
struct After<'a> {
    follow: bool,
    counts: &'a Rereads,
    used: Option<&'a AtomicU64>,
    begin: &'a dyn Fn(&[usize]) -> Option<Writing>,
}

/// Whether a write into physical pages is done again when its page list
/// names other pages afterwards (`VICTORY_DSTORAGE_REREAD=1`; off unless
/// set). Read once, with a line when it is on.
///
/// A fallback for when `VICTORY_DSTORAGE_HALF=0` cannot be used, not a
/// companion to the half submit: the further write goes into whatever the
/// list names by then. If the title has given the address to another object
/// meanwhile, that object's pages take the old request's data, and if its own
/// request is done already nothing puts it right until it is streamed again.
/// Each further write runs the request's fill once more (the file read and
/// the decoding), so the BC7 block counts include it.
fn rereads() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("VICTORY_DSTORAGE_REREAD").is_some_and(|v| v == "1");
        if on {
            tracing::info!(
                "dstorage: a page list is read again after its write; if it names other pages we know, \
                 they are written too, at most {REREAD_TRIES} times (VICTORY_DSTORAGE_REREAD)"
            );
        }
        on
    })
}

/// How often one request writes again for a page list that changed.
const REREAD_TRIES: u32 = 3;

/// Page lists read again after their write, since the start: those that
/// named other pages by then (always counted), and with
/// `VICTORY_DSTORAGE_REREAD=1` the writes to the new pages and the lists
/// left as they were (new pages unknown, a list that kept changing, or a
/// write that failed).
struct Rereads {
    changed: AtomicU64,
    written: AtomicU64,
    left: AtomicU64,
}

static REREADS: Rereads = Rereads::new();

impl Rereads {
    const fn new() -> Rereads {
        Rereads {
            changed: AtomicU64::new(0),
            written: AtomicU64::new(0),
            left: AtomicU64::new(0),
        }
    }

    /// `counts` with these in, for the page lists' line.
    fn told(&self, counts: ListCounts) -> ListCounts {
        ListCounts {
            changed_after_write: self.changed.load(Ordering::Relaxed),
            written_again: self.written.load(Ordering::Relaxed),
            not_followed: self.left.load(Ordering::Relaxed),
            ..counts
        }
    }
}

/// [`into_pages`], then the list is read once more: the title sees its
/// destination through the pages the list names, so a list that names others
/// by the time the data is written is counted, and with `follow`
/// (`VICTORY_DSTORAGE_REREAD=1`) the new pages get the data as well if we
/// know them, [`REREAD_TRIES`] times at most. The first write's result
/// stands whatever comes of the others, and its pages are what `used` notes:
/// the title's Submit asks where a request it had not submitted wrote first.
/// (The second look is foxhound's,
/// crates/victory-hle/src/modules/dstorage.rs, in its tree since 4000506;
/// written afresh here.)
fn into_listed_pages(
    list: *const usize,
    count: usize,
    offset: usize,
    len: usize,
    mut fill: impl FnMut(&mut [u8]) -> Result<usize, HRESULT>,
    after: After<'_>,
) -> Result<(), HRESULT> {
    let After {
        follow,
        counts,
        used,
        begin,
    } = after;
    let mut pages = into_pages(list, count, offset, len, &mut fill)?;
    if let Some(used) = used {
        used.store(written_mark(list_hash(&pages)), Ordering::Release);
    }
    let mut tries = 0;
    loop {
        let now = page_list(list, count);
        if now == pages {
            return Ok(());
        }
        if tries == 0 {
            counts.changed.fetch_add(1, Ordering::Relaxed);
        }
        if !follow {
            return Ok(());
        }
        let known = super::xmem::pages_known(&now, offset, len);
        let followed = known && tries < REREAD_TRIES && {
            let _under_way = begin(&now);
            again_into(&now, offset, len, &mut fill)
        };
        if !followed {
            let left = counts.left.fetch_add(1, Ordering::Relaxed) + 1;
            if left.is_power_of_two() {
                tracing::warn!(
                    left,
                    known,
                    tries,
                    "dstorage: a page list changed during its write and was not followed (new pages \
                     unknown, still changing, or the write failed)"
                );
            }
            return Ok(());
        }
        tries += 1;
        let written = counts.written.fetch_add(1, Ordering::Relaxed) + 1;
        if written.is_power_of_two() {
            tracing::info!(
                written,
                tries,
                first = pages.first().copied().unwrap_or(0),
                first_now = now.first().copied().unwrap_or(0),
                "dstorage: a page list changed during its write: written to its new pages too \
                 (VICTORY_DSTORAGE_REREAD)"
            );
        }
        pages = now;
    }
}

/// Runs `fill` once more, on `pages` as given: in place when they are one
/// run, else through a buffer; no waiting and no second try. Whether the
/// data is there.
fn again_into(
    pages: &[usize],
    offset: usize,
    len: usize,
    fill: &mut impl FnMut(&mut [u8]) -> Result<usize, HRESULT>,
) -> bool {
    if let Some(mut window) = super::xmem::page_window(pages, offset, len) {
        return fill(window.bytes()).is_ok();
    }
    let mut data = vec![0; len];
    fill(&mut data).is_ok_and(|n| super::xmem::write_physical(pages, offset, &data[..n]))
}

/// Title memory a request fills, for the GPU side's geometry lag check
/// (`VICTORY_GEO_CHECK`; nothing without it): from before its first byte
/// until dropped after the last.
struct GeoFill(Vec<(usize, usize)>);

impl GeoFill {
    fn new(ranges: impl FnOnce() -> Vec<(usize, usize)>) -> Option<GeoFill> {
        victory_gpu::geometry_check_on().then(|| {
            let ranges = ranges();
            victory_gpu::file_reads_begin(&ranges);
            GeoFill(ranges)
        })
    }
}

impl Drop for GeoFill {
    fn drop(&mut self) {
        victory_gpu::file_reads_end(&self.0);
    }
}

/// Title memory a request writes, from before its first byte until it is
/// dropped after the last (`victory_gpu::title_writes_begin` and `_end`;
/// nothing unless `VICTORY_TEXTURE_WRITE_WAIT=1`). For physical pages
/// (`pages`: the title's page list, offset and bytes), the title memory
/// showing them is looked up again at the end: the title may map them
/// after the request began, and its textures there are new all the same.
struct Writing {
    ranges: Vec<(usize, usize)>,
    pages: Option<(*const usize, usize, usize)>,
}

impl Writing {
    fn new(ranges: Vec<(usize, usize)>) -> Writing {
        if victory_gpu::title_writes_tracked() {
            victory_gpu::title_writes_begin(&ranges);
            Writing { ranges, pages: None }
        } else {
            Writing { ranges: Vec::new(), pages: None }
        }
    }
}

impl Drop for Writing {
    fn drop(&mut self) {
        if !victory_gpu::title_writes_tracked() {
            return;
        }
        #[cfg(target_os = "linux")]
        if let Some((list, offset, len)) = self.pages {
            let now = super::xmem::shown_ranges(&page_list(list, (offset + len).div_ceil(PAGE)), offset, len);
            let more: Vec<(usize, usize)> = now.into_iter().filter(|r| !self.ranges.contains(r)).collect();
            victory_gpu::title_memory_written(&more);
        }
        victory_gpu::title_writes_end(&self.ranges);
    }
}

/// The title's page list of `count` numbers at `list`, as it is now: read
/// volatile, since the title may still be filling it (upstream #1726).
fn page_list(list: *const usize, count: usize) -> Vec<usize> {
    // SAFETY: the title's list holds `count` page numbers.
    (0..count).map(|k| unsafe { list.add(k).read_volatile() }).collect()
}

/// Page lists that named page 0 when their request started and were
/// written once filled (upstream #1726).
static LATE_LISTS: AtomicU32 = AtomicU32::new(0);

/// Runs `fill` on the `len` bytes from `offset` into the pages `list` names,
/// and returns the pages written.
fn into_pages(
    list: *const usize,
    count: usize,
    offset: usize,
    len: usize,
    fill: &mut impl FnMut(&mut [u8]) -> Result<usize, HRESULT>,
) -> Result<Vec<usize>, HRESULT> {
    let mut pages = page_list(list, count);
    // Consecutive pages of one allocation (the usual case): written in
    // place through one view.
    if let Some(mut window) = super::xmem::page_window(&pages, offset, len) {
        let filled = fill(window.bytes());
        drop(window);
        return filled.map(|_| pages);
    }
    let mut data = vec![0; len];
    let n = fill(&mut data)?;
    // A page the title has just made, or a view the host refuses for a moment (commit
    // or address space short while a load maps many at once), can come right a little
    // later: tried again before the request fails (`VICTORY_DSTORAGE_RETRIES`, default 12,
    // about 1.5 s in all).
    static RETRIES: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    let retries = *RETRIES.get_or_init(|| {
        std::env::var("VICTORY_DSTORAGE_RETRIES").ok().and_then(|v| v.parse().ok()).unwrap_or(12)
    });
    // Page number 0 is no page: a list naming it is one the title had not
    // filled yet. The title writes a request's page list after enqueueing
    // it, and a queue half full is submitted on its own, so a read can
    // start first (upstream #1726). Each retry reads the list again.
    let unfilled = pages.contains(&0);
    let mut written = super::xmem::write_physical(&pages, offset, &data[..n]);
    let mut tries = 0;
    while !written && tries < retries {
        std::thread::sleep(std::time::Duration::from_millis((2u64 << tries.min(6)).min(128)));
        tries += 1;
        pages = page_list(list, count);
        written = super::xmem::write_physical(&pages, offset, &data[..n]);
    }
    if written {
        if unfilled {
            let late = LATE_LISTS.fetch_add(1, Ordering::Relaxed) + 1;
            if late.is_power_of_two() {
                tracing::info!(late, tries, "dstorage: a page list filled after its request started: written late");
            }
        } else if tries > 0 {
            tracing::info!(offset, len, tries, "dstorage: a destination's physical pages written after a retry");
        }
        Ok(pages)
    } else {
        let known = super::xmem::pages_known(&pages, offset, len);
        let zero = pages.iter().filter(|&&p| p == 0).count();
        tracing::warn!(
            known,
            unfilled,
            zero,
            first = pages.first().copied().unwrap_or(0),
            last_error = std::io::Error::last_os_error().raw_os_error(),
            "dstorage: retries used up"
        );
        // Said aloud: the title never reads a request's result
        // (it only polls for completion), so a destination left unwritten
        // is a model or texture that silently holds whatever its pages
        // held before.
        tracing::warn!(
            offset,
            len,
            pages = pages.len(),
            "dstorage: a destination's physical pages could not be written (unknown page or a host failure); its request fails"
        );
        Err(E_INVALIDARG)
    }
}

/// Slots by the 2020 order, which the argument shapes at
/// the title's call sites match (0x18, 0x20, 0x30 and 0x40 are called).
static QUEUE_VTABLE: Methods<12> = Methods([
    missing::<0> as *const (),
    add_ref_instance::<Queue> as *const (),
    release::<Queue> as *const (),
    enqueue_request as *const (), // 0x18
    enqueue_status as *const (),  // 0x20
    missing::<5> as *const (),    // 0x28 (2020: fence signal)
    submit as *const (),          // 0x30
    missing::<7> as *const (),    // 0x38 (2020: cancel by tag)
    close as *const (),           // 0x40
    missing::<9> as *const (),    // 0x48 (2020: error event)
    missing::<10> as *const (),   // 0x50 (2020: error record)
    missing::<11> as *const (),   // 0x58 (2020: queue info)
]);

pub(crate) fn module() -> HleModule {
    HleModule {
        name: "dstorage",
        dlls: &["xcrdapi.dll"],
        exports: vec![hle_export!(DStorageGetFactory)],
    }
}

#[cfg(test)]
mod tests {
    use std::time::{Duration, Instant};

    use super::*;
    use crate::modules::xgameruntime::method;

    #[test]
    fn a_worker_limit_only_reduces_the_available_count() {
        assert_eq!(worker_count(Some(" 8 "), 32), 8);
        assert_eq!(worker_count(Some("64"), 32), 32);
        assert_eq!(worker_count(Some("0"), 32), 32);
        assert_eq!(worker_count(Some("bad"), 32), 32);
        assert_eq!(worker_count(None, 32), 32);
    }
    fn call<F: Copy>(object: *mut c_void, slot: usize) -> F {
        // SAFETY: every object here starts with the runtime header.
        method(unsafe { &*object.cast::<Object>() }, slot)
    }

    fn factory() -> *mut c_void {
        let mut factory = std::ptr::null_mut();
        assert_eq!(DStorageGetFactory(&FACTORY, &mut factory), S_OK);
        factory
    }

    fn open(path: &std::path::Path) -> *mut c_void {
        let wide: Vec<u16> = path.to_str().unwrap().encode_utf16().chain([0]).collect();
        let open: extern "win64" fn(*mut c_void, *const u16, *const Guid, Out) -> HRESULT =
            call(factory(), 0x20);
        let mut file = std::ptr::null_mut();
        assert_eq!(
            open(factory(), wide.as_ptr(), std::ptr::null(), &mut file),
            S_OK
        );
        file
    }

    fn status_array(capacity: u32) -> *mut c_void {
        let create: extern "win64" fn(
            *mut c_void,
            u32,
            *const c_char,
            *const Guid,
            Out,
        ) -> HRESULT = call(factory(), 0x28);
        let mut array = std::ptr::null_mut();
        let name = c"test".as_ptr();
        assert_eq!(
            create(factory(), capacity, name, std::ptr::null(), &mut array),
            S_OK
        );
        array
    }

    fn new_queue(source_type: u64) -> *mut c_void {
        let create: extern "win64" fn(*mut c_void, *const QueueDesc, *const Guid, Out) -> HRESULT =
            call(factory(), 0x50);
        let desc = QueueDesc {
            source_type,
            capacity: 0x80,
            priority: 0,
            name: c"test".as_ptr(),
            unknown: 1,
        };
        let mut queue = std::ptr::null_mut();
        assert_eq!(create(factory(), &desc, std::ptr::null(), &mut queue), S_OK);
        queue
    }

    fn request(
        options: u64,
        destination: *mut c_void,
        destination_size: usize,
        source: *const c_void,
        offset: u64,
        source_size: usize,
    ) -> Request {
        Request {
            options,
            destination,
            page_offset: 0,
            destination_size: destination_size as u32,
            source,
            offset,
            source_size: source_size as u32,
            intermediate_size: 0,
            tag: 0,
            name: std::ptr::null(),
        }
    }

    fn enqueue(queue: *mut c_void, request: &Request) {
        let f: extern "win64" fn(*mut c_void, *const Request) = call(queue, 0x18);
        f(queue, request);
    }

    fn enqueue_status(queue: *mut c_void, array: *mut c_void, index: u32) {
        let f: extern "win64" fn(*mut c_void, *mut c_void, u32) = call(queue, 0x20);
        f(queue, array, index);
    }

    fn void(object: *mut c_void, slot: usize) {
        let f: extern "win64" fn(*mut c_void) = call(object, slot);
        f(object);
    }

    fn result(array: *mut c_void, index: u32) -> HRESULT {
        let f: extern "win64" fn(*mut c_void, u32) -> HRESULT = call(array, 0x20);
        f(array, index)
    }

    /// Polls as the title does, then returns the entry's result.
    fn wait(array: *mut c_void, index: u32) -> HRESULT {
        let done: extern "win64" fn(*mut c_void, u32) -> bool = call(array, 0x18);
        let start = Instant::now();
        while !done(array, index) {
            assert!(start.elapsed() < Duration::from_secs(10), "never completed");
            std::thread::sleep(Duration::from_millis(1));
        }
        result(array, index)
    }

    fn file_with(bytes: &[u8]) -> (tempfile::TempDir, *mut c_void) {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("data.bin");
        std::fs::write(&path, bytes).unwrap();
        let file = open(&path);
        (dir, file)
    }

    fn pattern(n: usize) -> Vec<u8> {
        (0..n).map(|i| (i * 7 + i / 251) as u8).collect()
    }

    #[test]
    fn request_layout_is_the_titles() {
        assert_eq!(size_of::<Request>(), 0x48);
        assert_eq!(std::mem::offset_of!(Request, destination_size), 0x18);
        assert_eq!(std::mem::offset_of!(Request, source), 0x20);
        assert_eq!(std::mem::offset_of!(Request, source_size), 0x30);
        assert_eq!(std::mem::offset_of!(Request, name), 0x40);
        assert_eq!(std::mem::offset_of!(QueueDesc, unknown), 0x18);
    }

    fn compress_zlib(plain: &[u8]) -> Vec<u8> {
        miniz_oxide::deflate::compress_to_vec_zlib(plain, 6)
    }

    #[test]
    fn raw_and_zlib_reads_from_a_file() {
        let plain = pattern(300_000);
        let packed = compress_zlib(&plain);
        let mut contents = plain.clone();
        contents.extend_from_slice(&packed);
        let (_dir, file) = file_with(&contents);
        let (queue, array) = (new_queue(0), status_array(1));

        let mut raw = vec![0u8; 1000];
        let mut inflated = vec![0u8; plain.len()];
        let at = |b: &mut Vec<u8>| b.as_mut_ptr().cast();
        enqueue(queue, &request(0, at(&mut raw), 1000, file, 5000, 1000));
        let offset = plain.len() as u64;
        let zlib = request(
            ZLIB,
            at(&mut inflated),
            plain.len(),
            file,
            offset,
            packed.len(),
        );
        enqueue(queue, &zlib);
        enqueue_status(queue, array, 0);
        assert_eq!(result(array, 0), E_PENDING, "pending until done");
        void(queue, 0x30);
        assert_eq!(wait(array, 0), S_OK);
        assert_eq!(raw, plain[5000..6000]);
        assert_eq!(inflated, plain);
        void(queue, 0x40);
    }

    #[test]
    fn memory_sources_inflate_too() {
        let plain = pattern(70_000);
        let packed = compress_zlib(&plain);
        let (queue, array) = (new_queue(1), status_array(1));
        let mut out = vec![0u8; plain.len()];
        let options = ZLIB | MEMORY_SOURCE;
        let r = request(
            options,
            out.as_mut_ptr().cast(),
            out.len(),
            packed.as_ptr().cast(),
            0,
            packed.len(),
        );
        enqueue(queue, &r);
        enqueue_status(queue, array, 0);
        void(queue, 0x30);
        assert_eq!(wait(array, 0), S_OK);
        assert_eq!(out, plain);
    }

    #[test]
    fn statuses_complete_in_order_with_the_first_failure() {
        let contents = pattern(4096);
        let (_dir, file) = file_with(&contents);
        let (queue, array) = (new_queue(0), status_array(3));
        // Requests in flight together run in any order, so none of them
        // shares a destination (failed ones leave theirs undefined).
        let mut buffers = [[0u8; 16]; 5];
        let [failed, failed_too, out, other, bcpack] = buffers.each_mut().map(|b| b.as_mut_ptr().cast());

        // Segment 0: a read past the end, then a bad stream; the first wins.
        enqueue(queue, &request(0, failed, 16, file, 4090, 16));
        enqueue(queue, &request(ZLIB, failed_too, 16, file, 0, 16));
        enqueue_status(queue, array, 0);
        // Segment 1: two reads.
        enqueue(queue, &request(0, other, 16, file, 0, 16));
        enqueue(queue, &request(0, out, 16, file, 100, 16));
        enqueue_status(queue, array, 1);
        void(queue, 0x30);
        // Segment 2: a BCPack request (BC7) whose stream is empty fails.
        with_test_tables();
        enqueue(queue, &request(7 << 1, bcpack, 16, file, 0, 0));
        enqueue_status(queue, array, 2);
        void(queue, 0x30);

        assert_eq!(wait(array, 2), INVALID_DATA);
        assert_eq!(result(array, 0), END_OF_FILE);
        assert_eq!(result(array, 1), S_OK);
        assert_eq!(buffers[2], contents[100..116]);
        assert_eq!(buffers[3], contents[..16]);
    }

    #[test]
    fn half_a_queue_submits_itself() {
        let (_dir, file) = file_with(&pattern(64));
        let create: extern "win64" fn(*mut c_void, *const QueueDesc, *const Guid, Out) -> HRESULT =
            call(factory(), 0x50);
        let desc = QueueDesc {
            source_type: 0,
            capacity: 4,
            priority: 1,
            name: c"small".as_ptr(),
            unknown: 1,
        };
        let mut queue = std::ptr::null_mut();
        assert_eq!(create(factory(), &desc, std::ptr::null(), &mut queue), S_OK);
        let array = status_array(1);
        let mut out = [0u8; 16];
        enqueue(queue, &request(0, out.as_mut_ptr().cast(), 16, file, 8, 16));
        enqueue_status(queue, array, 0); // the second of four: no submit needed
        assert_eq!(wait(array, 0), S_OK);
        assert_eq!(out, pattern(64)[8..24]);
    }

    /// Lanes without workers: what `start` picks, and when statuses land.
    fn lanes(staging: u64) -> Lanes {
        Lanes {
            lanes: HashMap::new(),
            next_id: 0,
            next_seq: 0,
            staged: 0,
            staging,
            starved: false,
            clock: [0; 3],
            now: 0,
            lane_now: [0; 3],
            done: Default::default(),
            refused: 0,
            bcpack: Default::default(),
            since: None,
            lists: ListCounts::default(),
            lists_said: ListCounts::default(),
        }
    }

    fn read(lanes: &mut Lanes, id: u64, options: u64, size: u32) {
        let mut r = request(options, std::ptr::null_mut(), 0, std::ptr::null(), 0, 0);
        (r.destination_size, r.source_size) = (size, size);
        let lane = lanes.lanes.get_mut(&id).unwrap();
        lane.unsubmitted.push(Command::Read(r, None));
    }

    /// A read of 16 bytes from memory into the page `list` names.
    fn to_page(list: *mut usize) -> Command {
        static SOURCE: [u8; 16] = [7; 16];
        let r = request(PAGE_DESTINATION | MEMORY_SOURCE, list.cast(), 16, SOURCE.as_ptr().cast(), 0, 16);
        Command::Read(r, Listed::of(&r))
    }

    #[test]
    fn a_request_keeps_its_page_list_as_enqueued() {
        let mut list = [0x40usize, 0x41, 0];
        let source = [0u8; 8];
        let at = list.as_mut_ptr();
        let page = |options: u64, size: usize| {
            let options = options | PAGE_DESTINATION | MEMORY_SOURCE;
            request(options, at.cast(), size, source.as_ptr().cast(), 0, 8)
        };
        // No list: an address; options `execute` refuses; nothing to read;
        // a copy larger than its destination.
        let address = request(MEMORY_SOURCE, at.cast(), 8, source.as_ptr().cast(), 0, 8);
        assert!(Listed::of(&address).is_none());
        assert!(Listed::of(&page(1 << 5, 8)).is_none());
        let mut nothing = page(0, 8);
        nothing.source = std::ptr::null();
        assert!(Listed::of(&nothing).is_none());
        assert!(Listed::of(&page(0, 4)).is_none());

        // The numbers a worker reads: a copy's source size, else the
        // destination's, from where in the first page it starts.
        assert_eq!(Listed::of(&page(0, 3 * PAGE)).unwrap().count, 1);
        let mut inflated = page(ZLIB, PAGE);
        inflated.page_offset = 0x7_0000 | (PAGE as u64 - 8);
        let listed = Listed::of(&inflated).unwrap();
        assert_eq!((listed.count, listed.named), (2, true));
        assert!(!Listed::of(&page(ZLIB, 3 * PAGE)).unwrap().named, "page 0 is no page");

        assert!(!listed.changed());
        // SAFETY: our own list.
        unsafe { at.add(2).write_volatile(0x42) };
        assert!(!listed.changed(), "past what the request reads");
        // SAFETY: as above.
        unsafe { at.add(1).write_volatile(0x40) };
        assert!(listed.changed());
        // Hashed where it is: the same as a copy of it, either way of reading.
        assert_eq!(hash_in_place(at, 3), (list_hash(&[0x40, 0x40, 0x42]), true));
        assert_eq!(hash_in_place(at, 2), (list_hash(&page_list(at, 2)), true));
        assert_eq!(listed.now(), list_hash(&[0x40, 0x40]));
        #[cfg(target_os = "linux")]
        assert_eq!(listed.now_if_mapped(), Some(listed.now()));
        // More numbers than one read of the careful way takes.
        let mut long: Vec<usize> = (1..=150).collect();
        let source = [0u8; 8];
        let mut wide = request(ZLIB | PAGE_DESTINATION | MEMORY_SOURCE, long.as_mut_ptr().cast(), 150 * PAGE, source.as_ptr().cast(), 0, 8);
        let wide_listed = Listed::of(&wide).unwrap();
        assert_eq!((wide_listed.count, wide_listed.hash, wide_listed.named), (150, list_hash(&long), true));
        #[cfg(target_os = "linux")]
        assert_eq!(wide_listed.now_if_mapped(), Some(list_hash(&long)));
        long[149] = 0;
        wide.destination = long.as_mut_ptr().cast();
        assert!(!Listed::of(&wide).unwrap().named);
        assert!(wide_listed.changed());
        // The same numbers in another order are another list.
        assert_ne!(list_hash(&[0x40, 0x41]), list_hash(&[0x41, 0x40]));
        assert_ne!(list_hash(&[0]), list_hash(&[0, 0]));
    }

    #[test]
    fn requests_started_before_the_titles_submit_are_counted_with_their_lists() {
        let mut l = lanes(STAGING);
        l.lanes.insert(0, Lane::new(0, 8));
        // The title's page table: one number per request here.
        let mut table = [0usize, 0x77, 0x78, 0x79, 0];
        let at = table.as_mut_ptr();
        // SAFETY: our own table, five numbers.
        let set = |i: usize, page: usize| unsafe { at.add(i).write_volatile(page) };

        // Half of eight: the fourth command submits them all.
        // SAFETY: inside the table.
        assert!((0..3).all(|i| !l.push(0, to_page(unsafe { at.add(i) }), true)));
        assert!(l.lanes[&0].reads.is_empty());
        let mut out = [0u8; 16];
        let plain = request(MEMORY_SOURCE, out.as_mut_ptr().cast(), 16, out.as_ptr().cast(), 0, 16);
        assert!(l.push(0, Command::Read(plain, Listed::of(&plain)), true));
        assert_eq!((l.lanes[&0].reads.len(), l.lanes[&0].early.len()), (4, 3));
        let early = ListCounts { self_submitted: 4, ..ListCounts::default() };
        assert_eq!(l.lists, early, "nothing compared before the title's Submit");

        // The title fills in its lists: an empty one, a stale one, and one
        // that was right already. Two more requests wait for its Submit.
        set(0, 0x80);
        set(1, 0x81);
        // SAFETY: inside the table.
        assert!((3..5).all(|i| !l.push(0, to_page(unsafe { at.add(i) }), true)));
        set(3, 0x90);
        set(4, 0x91);
        l.submit(0);
        // No worker has run: the two changed lists of the early requests
        // were at risk, and nothing went astray.
        let told = ListCounts {
            lists: 5,
            changed: 4,
            stale: 2,
            early_at_risk: 2,
            early_at_risk_stale: 1,
            ..early
        };
        assert_eq!(l.lists, told);
        assert_eq!((told.early_written, told.early_misdirected, told.early_running), (0, 0, 0));
        assert_eq!(l.lanes[&0].reads.len(), 6);
        assert!(l.lanes[&0].early.is_empty());
        // Compared once.
        set(2, 0x99);
        l.submit(0);
        assert_eq!(l.lists, told);

        // What the workers count goes on the same line.
        let workers = Rereads::new();
        workers.changed.store(3, Ordering::Relaxed);
        workers.written.store(2, Ordering::Relaxed);
        workers.left.store(1, Ordering::Relaxed);
        let line = workers.told(told);
        assert_eq!(
            (line.changed_after_write, line.written_again, line.not_followed),
            (3, 2, 1)
        );
        assert_eq!(ListCounts { changed_after_write: 0, written_again: 0, not_followed: 0, ..line }, told);
    }

    #[test]
    fn only_what_an_early_request_wrote_elsewhere_is_misdirected() {
        let mut l = lanes(STAGING);
        l.lanes.insert(0, Lane::new(0, 12));
        // The title's page table, one number per request: each names the
        // page its address showed before (ours, so a write can go there).
        let pages = physical(10);
        let mut table: Vec<usize> = pages[..6].to_vec();
        let at = table.as_mut_ptr();
        // SAFETY: our own table, six numbers.
        let set = |i: usize, page: usize| unsafe { at.add(i).write_volatile(page) };
        // Half of twelve: the sixth command submits them all.
        // SAFETY: inside the table.
        assert!((0..5).all(|i| !l.push(0, to_page(unsafe { at.add(i) }), true)));
        // SAFETY: as above.
        assert!(l.push(0, to_page(unsafe { at.add(5) }), true));
        assert_eq!(l.lanes[&0].early.len(), 6);
        let run = |l: &mut Lanes| {
            let job = l.start().unwrap();
            let result = execute(&job.request, job.used.as_deref());
            l.finish(&job, result);
            result
        };

        // Workers get through the first two before the title's Submit, a
        // third fails, and a fourth is under way.
        assert_eq!((run(&mut l), run(&mut l)), (Ok(()), Ok(())));
        let failed = l.start().unwrap();
        l.finish(&failed, Err(INVALID_DATA));
        let under_way = l.start().unwrap();
        // The title fills in its lists: the first request's and the last
        // two's change, the second's was right already.
        set(0, pages[6]);
        set(4, pages[7]);
        set(5, pages[8]);
        l.submit(0);
        let told = ListCounts {
            self_submitted: 6,
            lists: 6,
            changed: 3,
            stale: 3,
            // Three lists changed under self-submitted requests...
            early_at_risk: 3,
            early_at_risk_stale: 3,
            // ...but only one of them had been written to by then.
            early_written: 2,
            early_misdirected: 1,
            early_running: 1,
            ..ListCounts::default()
        };
        assert_eq!(l.lists, told);
        assert_eq!(page_bytes(pages[0], 0, 16), [7; 16], "the first went into the page before");
        assert_eq!(page_bytes(pages[6], 0, 16), [0; 16], "and not where the title sees it");
        assert_eq!(page_bytes(pages[1], 0, 16), [7; 16]);

        // The two that waited run on the lists the title filled in: at risk
        // in the count, right in the pages.
        l.finish(&under_way, Ok(()));
        assert_eq!((run(&mut l), run(&mut l)), (Ok(()), Ok(())));
        assert!(l.start().is_none());
        assert_eq!(page_bytes(pages[7], 0, 16), [7; 16]);
        assert_eq!(page_bytes(pages[8], 0, 16), [7; 16]);
        assert_eq!(page_bytes(pages[4], 0, 16), [0; 16]);
        assert_eq!(page_bytes(pages[5], 0, 16), [0; 16]);
        assert_eq!(l.lists, told);

        // A request the title submits itself notes nothing.
        // SAFETY: inside the table.
        assert!(!l.push(0, to_page(unsafe { at.add(3) }), true));
        set(3, pages[9]);
        l.submit(0);
        assert!(l.lanes[&0].reads.iter().all(|r| r.2.is_none()));
        assert_eq!(run(&mut l), Ok(()));
        assert_eq!(l.lists, ListCounts { lists: 7, changed: 4, stale: 4, ..told });
    }

    /// A request that is done may have been seen done by the title, which
    /// may then give its list's memory back before its own Submit on that
    /// queue: such a list is not read (a plain read would fault).
    #[cfg(target_os = "linux")]
    #[test]
    fn a_finished_requests_list_that_is_gone_is_left_unread() {
        // A list in a page of its own, which can be taken away.
        // SAFETY: a fresh anonymous mapping of one host page.
        let map = unsafe {
            let (protection, flags) = (libc::PROT_READ | libc::PROT_WRITE, libc::MAP_PRIVATE | libc::MAP_ANONYMOUS);
            libc::mmap(std::ptr::null_mut(), 4096, protection, flags, -1, 0)
        };
        assert_ne!(map, libc::MAP_FAILED);
        let at = map.cast::<usize>();
        let pages = physical(2);
        // SAFETY: the mapping holds 512 numbers.
        unsafe {
            at.write_volatile(pages[0]);
            at.add(1).write_volatile(pages[1]);
        }
        let mut l = lanes(STAGING);
        // Half of four: the second command submits both.
        l.lanes.insert(0, Lane::new(0, 4));
        assert!(!l.push(0, to_page(at), true));
        // SAFETY: inside the mapping.
        assert!(l.push(0, to_page(unsafe { at.add(1) }), true));
        // The first is done, the second still waits.
        let job = l.start().unwrap();
        let result = execute(&job.request, job.used.as_deref());
        l.finish(&job, result);
        assert_eq!(result, Ok(()));
        let (done, waiting) = (l.lanes[&0].early[0].clone(), l.lanes[&0].early[1].clone());
        assert_eq!(done.now_if_mapped(), Some(done.hash));
        // The list's memory goes (kept reserved, so nothing else moves in).
        // SAFETY: our own mapping.
        assert_eq!(unsafe { libc::mprotect(map, 4096, libc::PROT_NONE) }, 0);
        assert_eq!((done.now_if_mapped(), waiting.now_if_mapped()), (None, None));
        // The title's Submit looks at the lists of requests that are not
        // done only: forget the waiting one, as closing its queue would.
        l.lanes.get_mut(&0).unwrap().early.truncate(1);
        l.lanes.get_mut(&0).unwrap().reads.clear();
        l.submit(0);
        let told = ListCounts { self_submitted: 2, early_unread: 1, ..ListCounts::default() };
        assert_eq!(l.lists, told);
        // SAFETY: our own mapping, not used after this.
        assert_eq!(unsafe { libc::munmap(map, 4096) }, 0);
    }

    #[test]
    fn without_half_submits_a_queue_waits_for_the_title_unless_it_is_full() {
        let mut l = lanes(STAGING);
        l.lanes.insert(0, Lane::new(0, 4));
        // One slot stays free: three commands fill a queue of four.
        for _ in 0..3 {
            assert_eq!(l.room(0, false), Room::Free);
            let mut r = request(0, std::ptr::null_mut(), 0, std::ptr::null(), 0, 0);
            (r.destination_size, r.source_size) = (16, 16);
            assert!(!l.push(0, Command::Read(r, None), false), "no submit at half");
        }
        assert!(l.lanes[&0].reads.is_empty() && l.start().is_none());
        // The two a queue half full would have started by now.
        let held = ListCounts { held: 2, ..ListCounts::default() };
        assert_eq!(l.lists, held);

        // Full, nothing submitted, nothing running: nobody else could make
        // room, so it submits itself, once.
        assert_eq!(l.room(0, false), Room::Escaped);
        assert_eq!((l.lanes[&0].reads.len(), l.lanes[&0].unsubmitted.len()), (3, 0));
        let escaped = ListCounts { self_submitted: 3, full_queues: 1, ..held };
        assert_eq!(l.lanes[&0].held, 0);
        assert_eq!(l.lists, escaped);
        assert_eq!(l.room(0, false), Room::Full);
        let job = l.start().unwrap();
        assert_eq!(l.room(0, false), Room::Full, "a running request still holds its slot");
        l.finish(&job, Ok(()));
        assert_eq!(l.room(0, false), Room::Free);
        assert_eq!(l.lists, escaped);

        // A full queue with requests under way waits for them, submitted or
        // not: no second way out.
        read(&mut l, 0, 0, 16);
        assert_eq!(l.room(0, false), Room::Full);
        assert_eq!((l.lanes[&0].unsubmitted.len(), l.lists), (1, escaped));

        // With half submits (the switch unset) there is no such way out, even
        // for a queue made to look stuck; half of four submits itself.
        l.lanes.insert(1, Lane::new(0, 4));
        (0..3).for_each(|_| read(&mut l, 1, 0, 16));
        assert_eq!(l.room(1, true), Room::Full);
        assert_eq!((l.lanes[&1].reads.len(), l.lists), (0, escaped));
        l.lanes.insert(2, Lane::new(0, 4));
        let two = |l: &mut Lanes| {
            let mut r = request(0, std::ptr::null_mut(), 0, std::ptr::null(), 0, 0);
            (r.destination_size, r.source_size) = (16, 16);
            [l.push(2, Command::Read(r, None), true), l.push(2, Command::Read(r, None), true)]
        };
        assert_eq!(two(&mut l), [false, true]);
        assert_eq!(l.lists, ListCounts { self_submitted: 5, ..escaped });

        // A closed queue takes nothing.
        l.lanes.get_mut(&2).unwrap().closed = true;
        assert_eq!(l.room(2, false), Room::Gone);
        assert_eq!(l.room(9, true), Room::Gone);

        // Full of status entries only: the way out writes them all at once
        // (no read is ahead of them), so the queue has room right away and
        // nothing is left whose end a caller could wait for.
        l.lanes.insert(3, Lane::new(0, 4));
        let array = status_array(3).cast::<Instance<StatusArray>>();
        for index in 0..3 {
            add_ref_instance(array);
            // SAFETY: an array we created.
            let entries = unsafe { &(*array).state.entries };
            entries[index as usize].store(E_PENDING, Ordering::Release);
            l.lanes.get_mut(&3).unwrap().unsubmitted.push(Command::Status(Status { array, index }));
        }
        assert_eq!(l.room(3, false), Room::Escaped);
        assert_eq!((l.lanes[&3].entries(), l.lanes[&3].stuck()), (0, false));
        assert!((0..3).all(|index| result(array.cast(), index) == S_OK));
        assert_eq!(l.room(3, false), Room::Free);
    }

    /// `wait_for_room` on another thread; what it returned, once it has.
    fn room_on_a_thread(scheduler: &Arc<Scheduler>, id: u64) -> std::sync::mpsc::Receiver<bool> {
        let (scheduler, (tell, told)) = (scheduler.clone(), std::sync::mpsc::channel());
        std::thread::spawn(move || {
            let room = wait_for_room(&scheduler, scheduler.lock(), id, false).is_some();
            let _ = tell.send(room);
        });
        told
    }

    #[test]
    fn a_full_queue_that_submitted_itself_is_asked_again_before_any_wait() {
        let scheduler = Arc::new(Scheduler {
            lanes: Mutex::new(lanes(STAGING)),
            work: Condvar::new(),
            finished: Condvar::new(),
        });
        let array = status_array(3).cast::<Instance<StatusArray>>();
        {
            let mut l = scheduler.lock();
            // Queue 0: full of status entries nobody submitted. Queue 1:
            // full of reads nobody submitted.
            l.lanes.insert(0, Lane::new(0, 4));
            for index in 0..3 {
                add_ref_instance(array);
                l.lanes.get_mut(&0).unwrap().unsubmitted.push(Command::Status(Status { array, index }));
            }
            l.lanes.insert(1, Lane::new(0, 4));
            (0..3).for_each(|_| read(&mut l, 1, 0, 16));
        }
        // No worker exists here, so nobody ever signals `finished`: a caller
        // that waited after the way out would sleep for good.
        let told = room_on_a_thread(&scheduler, 0);
        assert_eq!(told.recv_timeout(Duration::from_secs(20)), Ok(true), "room, without a wait");
        assert!((0..3).all(|index| result(array.cast(), index) == S_OK));
        assert_eq!(scheduler.lock().lists.full_queues, 1);

        // With reads the queue is still full after its way out: the caller
        // waits for one of them to finish, as before.
        let told = room_on_a_thread(&scheduler, 1);
        let job = loop {
            if let Some(job) = scheduler.lock().start() {
                break job;
            }
            std::thread::yield_now();
        };
        assert!(told.recv_timeout(Duration::from_millis(50)).is_err(), "full while it runs");
        scheduler.lock().finish(&job, Ok(()));
        scheduler.finished.notify_all();
        assert_eq!(told.recv_timeout(Duration::from_secs(20)), Ok(true));
        assert_eq!(scheduler.lock().lists.full_queues, 2);
    }

    /// Physical pages of a test's own, zeroed: the next `n` of one
    /// allocation that is never given back. (The pool hands out freed pages
    /// again, lowest first, and the page tests of `xmem` count on theirs
    /// coming as one run: pages freed here in other counts would break those
    /// runs up.)
    fn physical(n: usize) -> Vec<usize> {
        static PAGES: OnceLock<Vec<usize>> = OnceLock::new();
        static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let pages = PAGES.get_or_init(|| {
            let (mut pages, mut given) = (vec![0usize; 64], 64);
            let allocate = crate::modules::xmem::XMemAllocatePhysicalPages;
            assert_eq!(allocate(0, &mut given, pages.as_mut_ptr()), 1);
            assert_eq!(given, 64);
            pages
        });
        let first = NEXT.fetch_add(n, Ordering::Relaxed);
        pages[first..first + n].to_vec()
    }

    /// `len` bytes of `page` from `offset`.
    fn page_bytes(page: usize, offset: usize, len: usize) -> Vec<u8> {
        let window = crate::modules::xmem::page_window(&[page], offset, len);
        window.expect("a page we own").bytes().to_vec()
    }

    /// Nothing noted: a request the title submitted.
    fn after(follow: bool, counts: &Rereads) -> After<'_> {
        After {
            follow,
            counts,
            used: None,
            begin: &|_| None,
        }
    }

    fn reread_counts(counts: &Rereads) -> (u64, u64, u64) {
        let line = counts.told(ListCounts::default());
        (line.changed_after_write, line.written_again, line.not_followed)
    }

    #[test]
    fn a_page_list_that_changes_during_the_write_is_counted_and_followed_when_asked() {
        let data = pattern(100);
        for follow in [false, true] {
            let pages = physical(2);
            let (stale, right) = (pages[0], pages[1]);
            // The list names the page its address showed before; the title
            // fills it in while the request writes.
            let mut list = [stale];
            let at = list.as_mut_ptr();
            let mut calls = 0;
            let fill = |out: &mut [u8]| {
                out.copy_from_slice(&data);
                calls += 1;
                // SAFETY: our own list.
                unsafe { at.write_volatile(right) };
                Ok(out.len())
            };
            let counts = Rereads::new();
            let begun = std::cell::Cell::new(0);
            let begin = |_: &[usize]| {
                begun.set(begun.get() + 1);
                None
            };
            let said = After { begin: &begin, ..after(follow, &counts) };
            assert_eq!(into_listed_pages(at, 1, 40, 100, fill, said), Ok(()));
            assert_eq!(begun.get(), u32::from(follow), "only a further write is said");
            assert_eq!(page_bytes(stale, 40, 100), data, "the first write is as ever");
            let seen = page_bytes(right, 0, PAGE);
            if follow {
                assert_eq!(seen[40..140], data);
                assert!(seen[..40].iter().chain(&seen[140..]).all(|&b| b == 0));
            } else {
                assert!(seen.iter().all(|&b| b == 0), "the switch unset: counted only");
            }
            assert_eq!(calls, 1 + u32::from(follow));
            assert_eq!(reread_counts(&counts), (1, u64::from(follow), 0));
        }
    }

    #[test]
    fn a_page_list_that_stays_or_fails_changes_nothing() {
        let pages = physical(1);
        let mut list = [pages[0]];
        let counts = Rereads::new();
        let mut calls = 0;
        let fill = |out: &mut [u8]| {
            out.fill(0x5a);
            calls += 1;
            Ok(out.len())
        };
        assert_eq!(into_listed_pages(list.as_mut_ptr(), 1, 0, 64, fill, after(true, &counts)), Ok(()));
        assert_eq!((calls, reread_counts(&counts)), (1, (0, 0, 0)));
        assert_eq!(page_bytes(pages[0], 0, 64), [0x5a; 64]);
        // A request that fails is not looked at again.
        let at = list.as_mut_ptr();
        let failing = |_: &mut [u8]| {
            // SAFETY: our own list.
            unsafe { at.write_volatile(0) };
            Err(INVALID_DATA)
        };
        assert_eq!(into_listed_pages(at, 1, 0, 64, failing, after(true, &counts)), Err(INVALID_DATA));
        assert_eq!(reread_counts(&counts), (0, 0, 0));
    }

    #[test]
    fn a_page_list_is_followed_three_times_and_only_to_pages_we_know() {
        // A list that names another page after every write.
        let pages = physical(6);
        let mut list = [pages[0]];
        let at = list.as_mut_ptr();
        let mut calls = 0;
        // The pages said to be under way, in order.
        let begun = std::cell::RefCell::new(Vec::<Vec<usize>>::new());
        let begin = |pages: &[usize]| {
            begun.borrow_mut().push(pages.to_vec());
            None
        };
        let hopping = |out: &mut [u8]| {
            // Every further write was said first, with the pages it goes to
            // (the ones the list named after the write before).
            let said = begun.borrow();
            assert_eq!(said.len(), calls);
            assert!(calls == 0 || said[calls - 1] == [pages[calls]]);
            out.fill(0xa5);
            calls += 1;
            // SAFETY: our own list.
            unsafe { at.write_volatile(pages[calls]) };
            Ok(out.len())
        };
        let counts = Rereads::new();
        let said = After { begin: &begin, ..after(true, &counts) };
        assert_eq!(into_listed_pages(at, 1, 8, 32, hopping, said), Ok(()));
        assert_eq!(calls, 1 + REREAD_TRIES as usize);
        // Not for the list left as it was after the third.
        assert_eq!(begun.borrow().len(), REREAD_TRIES as usize);
        for (i, &page) in pages.iter().enumerate() {
            let written = page_bytes(page, 8, 32) == [0xa5; 32];
            assert_eq!(written, i <= REREAD_TRIES as usize, "page {i}");
        }
        assert_eq!(reread_counts(&counts), (1, 3, 1));

        // New pages we do not know (page 0 is no page): left alone, the
        // request still done.
        let mut list = [pages[5]];
        let at = list.as_mut_ptr();
        let emptied = |out: &mut [u8]| {
            out.fill(0x33);
            // SAFETY: our own list.
            unsafe { at.write_volatile(0) };
            Ok(out.len())
        };
        let counts = Rereads::new();
        let said = After { begin: &begin, ..after(true, &counts) };
        assert_eq!(into_listed_pages(at, 1, 0, 16, emptied, said), Ok(()));
        assert_eq!(page_bytes(pages[5], 0, 16), [0x33; 16]);
        assert_eq!(reread_counts(&counts), (1, 0, 1));
        assert_eq!(begun.borrow().len(), REREAD_TRIES as usize, "no write, nothing under way");
    }

    #[test]
    fn new_pages_out_of_order_are_written_through_a_buffer() {
        let (a, b) = (physical(2), physical(2));
        let data = pattern(PAGE + 100);
        // The new pages: two that no single view shows (in one order or
        // the other they are not consecutive).
        let one_run = |pages: &[usize]| crate::modules::xmem::page_window(pages, 10, data.len()).is_some();
        let new = if one_run(&[b[1], b[0]]) { [b[0], b[1]] } else { [b[1], b[0]] };
        assert!(!one_run(&new));
        let mut list = [a[0], a[1]];
        let at = list.as_mut_ptr();
        let fill = |out: &mut [u8]| {
            out.copy_from_slice(&data);
            // SAFETY: our own list of two.
            unsafe {
                at.write_volatile(new[0]);
                at.add(1).write_volatile(new[1]);
            }
            Ok(out.len())
        };
        let counts = Rereads::new();
        assert_eq!(into_listed_pages(at, 2, 10, data.len(), fill, after(true, &counts)), Ok(()));
        assert_eq!(reread_counts(&counts), (1, 1, 0));
        let seen = [page_bytes(new[0], 0, PAGE), page_bytes(new[1], 0, PAGE)].concat();
        assert!(seen[..10].iter().all(|&b| b == 0));
        assert_eq!(seen[10..10 + data.len()], data);
        assert!(seen[10 + data.len()..].iter().all(|&b| b == 0));
        let first = [page_bytes(a[0], 0, PAGE), page_bytes(a[1], 0, PAGE)].concat();
        assert_eq!(first[10..10 + data.len()], data);
    }

    #[test]
    fn priorities_share_by_bytes_about_tenfold() {
        let mut l = lanes(STAGING);
        l.lanes.insert(0, Lane::new(0, 4096));
        l.lanes.insert(1, Lane::new(1, 4096));
        l.lanes.insert(2, Lane::new(2, 4096)); // real-time: as high
        for _ in 0..400 {
            for id in 0..3 {
                read(&mut l, id, 0, 4096);
            }
        }
        (0..3).for_each(|id| l.submit(id));
        let mut started = [0u32; 3];
        for _ in 0..330 {
            let job = l.start().unwrap();
            started[job.lane as usize] += 1;
            l.finish(&job, Ok(()));
        }
        // Normal gets about a tenth of what high and real-time get together.
        assert_eq!(started[1] + started[2], 300, "{started:?}");
        assert_eq!(started[0], 30, "{started:?}");
        assert!(started[1].abs_diff(started[2]) <= 1, "{started:?}");
    }

    #[test]
    fn staging_bounds_compressed_bytes_in_flight() {
        let mut l = lanes(100);
        l.lanes.insert(0, Lane::new(0, 64));
        read(&mut l, 0, ZLIB, 60);
        read(&mut l, 0, ZLIB, 60);
        read(&mut l, 0, 0, 1000); // raw: straight to its destination
        l.submit(0);
        let first = l.start().unwrap();
        assert!(l.start().is_none(), "60 + 60 > 100");
        l.finish(&first, Ok(()));
        let second = l.start().unwrap();
        let raw = l.start().unwrap();
        assert_eq!((second.staging, raw.staging), (60, 0));
        // Alone, a request larger than the buffer still runs.
        read(&mut l, 0, ZLIB, 500);
        l.submit(0);
        assert!(l.start().is_none());
        l.finish(&second, Ok(()));
        assert!(l.start().is_some());
    }

    #[test]
    fn a_status_waits_for_every_earlier_read() {
        let mut l = lanes(STAGING);
        l.lanes.insert(0, Lane::new(0, 64));
        let array = status_array(2).cast::<Instance<StatusArray>>();
        let status = |index| {
            add_ref_instance(array);
            Command::Status(Status { array, index })
        };
        read(&mut l, 0, 0, 16);
        read(&mut l, 0, 0, 16);
        l.lanes.get_mut(&0).unwrap().unsubmitted.push(status(0));
        read(&mut l, 0, 0, 16);
        l.lanes.get_mut(&0).unwrap().unsubmitted.push(status(1));
        // SAFETY: an array we created.
        for entry in unsafe { &(*array).state.entries }.iter() {
            entry.store(E_PENDING, Ordering::Release);
        }
        l.submit(0);
        let jobs: Vec<Job> = (0..3).map(|_| l.start().unwrap()).collect();
        // The last read and the first finish; the second then fails.
        l.finish(&jobs[2], Ok(()));
        l.finish(&jobs[0], Ok(()));
        let results = || (result(array.cast(), 0), result(array.cast(), 1));
        assert_eq!(results(), (E_PENDING, E_PENDING));
        l.finish(&jobs[1], Err(INVALID_DATA));
        assert_eq!(results(), (INVALID_DATA, S_OK));
    }

    #[test]
    fn zlib_then_bcpack() {
        with_test_tables();
        let packed = compress_zlib(&BC4_STREAM);
        let (_dir, file) = file_with(&packed);
        let (queue, array) = (new_queue(0), status_array(1));
        let mut out = [0u8; 16];
        let options = ZLIB | 4 << 1;
        let mut r = request(options, out.as_mut_ptr().cast(), 16, file, 0, packed.len());
        r.intermediate_size = BC4_STREAM.len() as u32;
        enqueue(queue, &r);
        enqueue_status(queue, array, 0);
        void(queue, 0x30);
        assert_eq!(wait(array, 0), S_OK);
        assert_eq!(out, bc4_blocks());
    }

    /// BCPack tables we made (uniform models; BC4 index pairs: low 3 bits,
    /// next 3 bits; no BC7 control code).
    fn test_tables() -> Vec<u8> {
        let mut t = Vec::new();
        for m in 0..128 {
            let g = m / 16;
            for b in 0..9 {
                let f: u16 = if b < g + 2 { 1 << (15 - g) } else { 0 };
                t.extend_from_slice(&f.to_le_bytes());
            }
        }
        t.extend([0; 256 + 64 + 256]);
        t.extend((0..64u8).map(|v| (v & 7) | (v >> 3) << 4));
        t.resize(bcpack::TABLES_SIZE, 0);
        t
    }

    /// [`test_tables`] in a folder kept for the test process.
    fn with_test_tables() {
        static DIR: OnceLock<()> = OnceLock::new();
        DIR.get_or_init(|| {
            let dir = tempfile::tempdir().unwrap().keep();
            std::fs::write(dir.join("tables.bin"), test_tables()).unwrap();
            use_bcpack_tables(dir);
        });
    }

    /// One BC7 block (mode 6) from the format's test encoder, under control
    /// code 0, and what it unpacks to.
    const BC7_STREAM: [u8; 160] = [
        0, 0, 0, 0, 0, 0, 0, 0, 4, 4, 5, 5, 5, 5, 5, 4, 1, 1, 1, 1, 1, 1, 1, 64, 0, 0, 0, 1, 2, 1,
        2, 64, 2, 2, 170, 6, 0, 126, 0, 0, 1, 1, 1, 0, 3, 0, 3, 65, 2, 2, 0, 2, 2, 2, 2, 65, 0, 0,
        0, 0, 0, 0, 0, 0, 4, 4, 4, 5, 5, 5, 5, 4, 64, 4, 16, 1, 1, 1, 1, 4, 64, 1, 8, 2, 2, 2, 2,
        1, 0, 0, 0, 0, 0, 0, 0, 0, 65, 2, 9, 3, 3, 3, 3, 2, 65, 5, 17, 2, 2, 2, 2, 5, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0,
    ];
    const BC7_BLOCK: [u8; 16] = [64, 213, 127, 0, 0, 0, 126, 128, 1, 0, 0, 0, 0, 0, 0, 0];

    /// The corrected BC7 rule's 5 s line: nothing with tables of the first
    /// reading (the switch unset), else the blocks since the line before and
    /// in all.
    #[test]
    fn the_corrected_bc7_line_counts_blocks_since_the_last_one() {
        let mut bytes = test_tables();
        // Control code 0: mode 6, one subset.
        let ctrl = 128 * 9 * 2 + 256 + 64 + 256 + 64 + 64;
        bytes[ctrl..ctrl + 2].copy_from_slice(&0x46u16.to_le_bytes());
        let said = AtomicU64::new(0);
        let mut out = [0u8; 16];

        let first = Tables::parse(&bytes).unwrap();
        bcpack::decode(7, &BC7_STREAM, &mut out, &first).unwrap();
        assert_eq!(out, BC7_BLOCK);
        assert_eq!(bc7_progress(&first, &said), None);

        let corrected = Tables::parse_with(&bytes, true).unwrap();
        assert_eq!(bc7_progress(&corrected, &said), Some((0, 0)));
        for _ in 0..3 {
            out = [0; 16];
            bcpack::decode(7, &BC7_STREAM, &mut out, &corrected).unwrap();
            assert_eq!(out, BC7_BLOCK);
        }
        assert_eq!(bc7_progress(&corrected, &said), Some((3, 3)));
        bcpack::decode(7, &BC7_STREAM, &mut out, &corrected).unwrap();
        assert_eq!(bc7_progress(&corrected, &said), Some((1, 4)));
        assert_eq!(bc7_progress(&corrected, &said), Some((0, 4)));
    }

    /// Two BC4 blocks from the format's test encoder: endpoints 10, -3 with
    /// indices p -> p & 7, then the same block plus 1 everywhere.
    const BC4_STREAM: [u8; 88] = [
        0, 0, 0, 0, 0, 0, 0, 0, 5, 5, 5, 5, 4, 4, 4, 4, 1, 1, 1, 1, 0x10, 0x10, 0x10, 0x10, 2, 1,
        0, 0, 0, 0, 0, 0, 0, 0, 0x14, 5, 0x20, 0x68, 0xb0, 0xf8, 3, 3, 2, 2, 0x24, 0x24, 0x24,
        0x24, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 4, 4, 4, 4, 0x10, 0x10, 0x10, 0x10, 0, 0, 0, 0,
        0x20, 0x68, 0xb0, 0xf8, 0x24, 0x24, 0x24, 0x24, 0, 0, 0, 0, 0, 0, 0, 0,
    ];

    /// What `BC4_STREAM` unpacks to.
    fn bc4_blocks() -> [u8; 16] {
        let code = [0u64, 2, 3, 4, 5, 6, 7, 1];
        let block = |e0: u64, e1: u64, add: usize| {
            let bits = (0..16).fold(0, |a, p| a | code[(p + add) & 7] << (16 + 3 * p));
            (e0 | e1 << 8 | bits).to_le_bytes()
        };
        let mut out = [0; 16];
        out[..8].copy_from_slice(&block(138, 125, 0));
        out[8..].copy_from_slice(&block(139, 126, 1));
        out
    }

    #[test]
    fn bcpack_requests_unpack_into_the_destination() {
        with_test_tables();
        let mut contents = pattern(100);
        contents.extend_from_slice(&BC4_STREAM);
        let (_dir, file) = file_with(&contents);
        let (queue, array) = (new_queue(0), status_array(1));
        let mut out = [0u8; 16];
        enqueue(queue, &request(4 << 1, out.as_mut_ptr().cast(), 16, file, 100, 88));
        enqueue_status(queue, array, 0);
        void(queue, 0x30);
        assert_eq!(wait(array, 0), S_OK);
        assert_eq!(out, bc4_blocks());
    }

    #[test]
    fn a_closed_queue_completes_nothing() {
        let (_dir, file) = file_with(&pattern(64));
        let (queue, array) = (new_queue(0), status_array(1));
        let mut out = [0u8; 16];
        enqueue(queue, &request(0, out.as_mut_ptr().cast(), 16, file, 0, 16));
        enqueue_status(queue, array, 0);
        void(queue, 0x40);
        void(queue, 0x30);
        std::thread::sleep(Duration::from_millis(50));
        assert_eq!(result(array, 0), E_PENDING);
        assert_eq!(out, [0; 16]);
    }

    #[cfg(windows)]
    #[test]
    fn physical_page_destinations() {
        use crate::modules::xmem;
        let mut pages = [0usize; 2];
        let mut n = 2;
        assert_eq!(
            xmem::XMemAllocatePhysicalPages(0, &mut n, pages.as_mut_ptr()),
            1
        );
        // Where the title would see them: a reservation of 64 KiB pages.
        let mapped = xmem::XMemVirtualAlloc(
            std::ptr::null_mut(),
            2 * PAGE,
            0x2000 | 0x2040_0000, // reserve, 64 KiB pages
            0,
            0x04,
        );
        assert!(!mapped.is_null());
        assert_eq!(
            xmem::XMemMapPhysicalPages(mapped, 2, pages.as_ptr()),
            mapped
        );

        let plain = pattern(100);
        let (queue, array) = (new_queue(1), status_array(1));
        let mut r = request(
            PAGE_DESTINATION | MEMORY_SOURCE,
            pages.as_mut_ptr().cast(),
            plain.len(),
            plain.as_ptr().cast(),
            0,
            plain.len(),
        );
        r.page_offset = (PAGE - 40) as u64; // across the page boundary
        enqueue(queue, &r);
        enqueue_status(queue, array, 0);
        void(queue, 0x30);
        assert_eq!(wait(array, 0), S_OK);
        // SAFETY: both pages are mapped read-write.
        let seen = unsafe { std::slice::from_raw_parts(mapped.cast::<u8>().add(PAGE - 40), 100) };
        assert_eq!(seen, plain);
    }
    #[cfg(windows)]
    #[test]
    fn zlib_into_pages_in_place_and_across_allocations() {
        use crate::modules::xmem;
        let allocate = |n: usize| {
            let (mut pages, mut given) = (vec![0usize; n], n);
            assert_eq!(
                xmem::XMemAllocatePhysicalPages(0, &mut given, pages.as_mut_ptr()),
                1
            );
            pages
        };
        let (a, b) = (allocate(3), allocate(1));
        let plain = pattern(2 * PAGE + 100);
        let packed = compress_zlib(&plain);
        // One allocation's pages in order (one window), then pages of two
        // (through a buffer), both from 50 bytes into the first.
        let mut destinations = [a.clone(), vec![a[0], a[1], b[0]]];
        let (queue, array) = (new_queue(1), status_array(1));
        for pages in &mut destinations {
            let mut r = request(
                ZLIB | PAGE_DESTINATION | MEMORY_SOURCE,
                pages.as_mut_ptr().cast(),
                plain.len(),
                packed.as_ptr().cast(),
                0,
                packed.len(),
            );
            r.page_offset = 50;
            enqueue(queue, &r);
        }
        enqueue_status(queue, array, 0);
        void(queue, 0x30);
        assert_eq!(wait(array, 0), S_OK);
        for pages in &destinations {
            let mapped = xmem::XMemVirtualAlloc(
                std::ptr::null_mut(),
                3 * PAGE,
                0x2000 | 0x2040_0000, // reserve, 64 KiB pages
                0,
                0x04,
            );
            assert!(!mapped.is_null());
            assert_eq!(
                xmem::XMemMapPhysicalPages(mapped, 3, pages.as_ptr()),
                mapped
            );
            // SAFETY: all three pages are mapped read-write.
            let seen = unsafe { std::slice::from_raw_parts(mapped.cast::<u8>(), 3 * PAGE) };
            assert!(seen[..50].iter().all(|&b| b == 0));
            assert_eq!(seen[50..50 + plain.len()], plain);
            assert_eq!(
                xmem::XMemMapPhysicalPages(mapped, 3, std::ptr::null()),
                mapped
            );
        }
        assert_eq!(xmem::XMemFreePhysicalPages(3, a.as_ptr()), 1);
        assert_eq!(xmem::XMemFreePhysicalPages(1, b.as_ptr()), 1);
    }

    #[test]
    fn zlib_inflate_handles_short_exact_empty_and_bad_streams() {
        let plain = pattern(65_537);
        let packed = compress_zlib(&plain);

        // Exact fit.
        let mut exact = vec![0u8; plain.len()];
        assert_eq!(inflate(&packed, &mut exact), Ok(plain.len()));
        assert_eq!(exact, plain);

        // Short stream into a larger buffer passes and returns bytes written;
        // guard bytes outside the slice passed to `inflate` stay untouched.
        let mut larger = vec![0xAA; plain.len() + 64];
        assert_eq!(
            inflate(&packed, &mut larger[..plain.len() + 32]),
            Ok(plain.len())
        );
        assert_eq!(&larger[..plain.len()], &plain[..]);
        assert!(larger[plain.len() + 32..].iter().all(|&b| b == 0xAA));

        // Empty valid stream passes for empty or non-empty destinations.
        let empty = compress_zlib(&[]);
        assert_eq!(inflate(&empty, &mut []), Ok(0));
        let mut scratch = [0x55u8; 4];
        assert_eq!(inflate(&empty, &mut scratch), Ok(0));

        // Oversized stream (destination too small, including empty) fails.
        let mut small = vec![0u8; plain.len() - 1];
        assert_eq!(inflate(&packed, &mut small), Err(INVALID_DATA));
        assert_eq!(inflate(&packed, &mut []), Err(INVALID_DATA));

        // Truncated stream (missing trailer or payload bytes) fails.
        let mut out = vec![0u8; plain.len()];
        assert_eq!(
            inflate(&packed[..packed.len() - 1], &mut out),
            Err(INVALID_DATA)
        );
        assert_eq!(
            inflate(&packed[..packed.len() / 2], &mut out),
            Err(INVALID_DATA)
        );
        assert_eq!(inflate(&[], &mut out), Err(INVALID_DATA));

        // Corrupt Adler-32 trailer fails.
        let mut bad_adler = packed.clone();
        *bad_adler.last_mut().unwrap() ^= 1;
        assert_eq!(inflate(&bad_adler, &mut out), Err(INVALID_DATA));

        // Corrupt header/payload fails, and subsequent valid inflate on the
        // same thread still succeeds (verifies thread-local state reset).
        let mut bad_body = packed.clone();
        bad_body[2] ^= 0xFF;
        assert_eq!(inflate(&bad_body, &mut out), Err(INVALID_DATA));
        assert_eq!(inflate(&packed, &mut out), Ok(plain.len()));
        assert_eq!(out, plain);
    }
}
