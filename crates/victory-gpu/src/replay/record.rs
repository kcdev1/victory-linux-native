//! The recorder (`docs/replay.md`): armed by `VICTORY_REPLAY_CAPTURE` when
//! the title creates the device; from then on every object the device
//! makes calls through a recording copy of its table ([`recording_table`]).
//! The shims of [`super::methods`] come here before and after each call.
//!
//! Locks: [`SERIAL`] is held for the whole of a recorded command, submission
//! or present within the captured frames (they run one at a time, so the
//! title memory read during one is attached to it); creations are not
//! serialized (they read no title memory for the GPU, and a committed
//! resource's creation calls the title's allocator, which may wait for a
//! title thread that waits for us). [`REC`] is held only while committing a
//! call or noting memory; nothing here takes a lock of VIctory's while
//! holding it.

use std::cell::{Cell, RefCell};
use std::collections::{HashMap, HashSet};
use std::io::Write;
use std::sync::atomic::{AtomicBool, AtomicPtr, Ordering};
use std::sync::{Mutex, MutexGuard};

use super::format::{self, Enc, Fix, Hash, NodeData};
use super::memory::{Emit, PAGE, Pages, Ranges, Use};
use super::methods::{self, Class, Codec, Context, Count, Info};
use crate::object::{self, This};

/// Whether a capture is armed (the device's table records).
static ARMED: AtomicBool = AtomicBool::new(false);
/// Whether calls of the captured frames are recorded now.
static WINDOW: AtomicBool = AtomicBool::new(false);
static REC: Mutex<Option<Recorder>> = Mutex::new(None);
static SERIAL: Mutex<()> = Mutex::new(());
/// Calls in the stream so far: where a list command kept before the frames
/// was made among them.
static COMMITTED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

thread_local! {
    /// Set while this thread is in a recorded call: calls it makes in
    /// turn are ours, not the title's.
    static INSIDE: Cell<bool> = const { Cell::new(false) };
    /// Checks made by this call, which a concurrent call cannot commit.
    static CALL_WAITS: RefCell<Enc> = const { RefCell::new(Enc(Vec::new())) };
}

fn rec() -> MutexGuard<'static, Option<Recorder>> {
    REC.lock().unwrap_or_else(|e| e.into_inner())
}

/// A recorded call in progress.
pub(crate) struct Token {
    _serial: Option<MutexGuard<'static, ()>>,
    /// A list command before the captured frames: kept with its list.
    early: bool,
}

impl Drop for Token {
    fn drop(&mut self) {
        CALL_WAITS.with(|waits| waits.borrow_mut().0.clear());
    }
}

/// Before a recorded method runs: whether to record it.
pub(crate) fn enter(info: &'static Info) -> Option<Token> {
    if INSIDE.get() || !ARMED.load(Ordering::Relaxed) {
        return None;
    }
    let window = WINDOW.load(Ordering::Acquire);
    let early = !window && info.class == Class::Frames && info.on == object::LIST && lists::on();
    // Presents are watched always: they open and close the capture.
    let wanted = info.class == Class::Always || window || early || info.replay == methods::Replay::Present;
    if !wanted {
        return None;
    }
    INSIDE.set(true);
    let serial =
        (window && info.class == Class::Frames).then(|| SERIAL.lock().unwrap_or_else(|e| e.into_inner()));
    Some(Token { _serial: serial, early })
}

/// After it ran: records it (`words`: its arguments, `result`: what it
/// returned). The token goes last, so the next call waits for this one's
/// record.
pub(crate) fn leave(token: Token, info: &'static Info, words: &[u64], result: u64) {
    INSIDE.set(false);
    // Kept with its list, unless the frames started meanwhile (then the
    // list's earlier commands are in the stream and this one follows).
    if token.early && lists::keep(info, words, result) {
        return;
    }
    // What the call made is retabled before the title can call it.
    let made = made(info, words, result);
    let presented = (info.replay == methods::Replay::Present).then(crate::queue::presented);
    // The frames start after this present: what the GPU wrote before them
    // is read back first, outside the recorder's lock (the copies wait for
    // the card; other threads' creations commit meanwhile).
    let snapshot = presented.filter(|&frame| opens(frame)).map(|_| take_snapshot());
    // The frames end with this present: the textures the title fills that
    // they named without recording their memory are read back first.
    let late = presented.filter(|&frame| closes(frame)).map(|_| take_late_snapshot());
    // Within the frames, if asked: what copies of title memory hold that
    // title memory lacks, logged (`VICTORY_REPLAY_COPY_CHECK=1`).
    if let Some(frame) = presented
        && WINDOW.load(Ordering::SeqCst)
    {
        super::snapshot::check_copies(frame);
    }
    CALL_WAITS.with(|waits| {
        let waits = waits.borrow();
        let mut guard = rec();
        if let Some(r) = guard.as_mut() {
            if let Some((taken, pages)) = snapshot {
                r.snapshots(taken, pages);
            }
            if let Some(taken) = late {
                r.snapshots(taken, Vec::new());
            }
            r.call(info, words, result, &made, presented, &waits.0);
            if r.finished {
                *guard = None;
                ARMED.store(false, Ordering::Relaxed);
            }
        }
    });
    drop(token);
}

/// The capture's first and last frames (0 before one is armed).
static FIRST: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static LAST: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Whether the present of `frame` ends the captured frames, and the
/// textures the title fills that they did not record are wanted
/// (`VICTORY_REPLAY_SNAPSHOT_FILLED=0`: not).
fn closes(frame: u64) -> bool {
    WINDOW.load(Ordering::SeqCst)
        && frame >= LAST.load(Ordering::Relaxed)
        && super::snapshot::on()
        && super::snapshot::filled_on()
}

/// [`super::snapshot::take_late`] of the live textures the title fills
/// that the capture took no snapshot of at its start, that were there when
/// the frames started, and whose title memory the frames did not record
/// whole: the replay would fill their host copies from memory it does not
/// hold (zeros).
fn take_late_snapshot() -> Vec<super::snapshot::Taken> {
    let live = crate::resource::filled_live();
    let wanted: Vec<crate::resource::Written> = {
        let guard = rec();
        let Some(r) = guard.as_ref() else {
            return Vec::new();
        };
        live.into_iter().filter(|w| r.wants_late(w.resource, w.placed.as_ref(), w.span)).collect()
    };
    let mut store = |packed: Vec<super::snapshot::Packed>| {
        if let Some(r) = rec().as_mut() {
            for p in packed {
                r.store_packed(&p.hash, p.raw, p.flags, &p.stored);
            }
        }
    };
    super::snapshot::take_late(wanted, &mut store)
}

/// Whether the present of `frame` opens the captured frames, and a
/// snapshot of what the GPU wrote before them is wanted
/// (`VICTORY_REPLAY_SNAPSHOT=0`: none).
fn opens(frame: u64) -> bool {
    !WINDOW.load(Ordering::SeqCst) && frame + 1 == FIRST.load(Ordering::Relaxed) && super::snapshot::on()
}

/// Reads back the textures the GPU wrote ([`super::snapshot::take`]) and
/// what only the GPU wrote in copies of title memory
/// ([`super::snapshot::copies`]), their blobs stored as they are packed.
fn take_snapshot() -> (Vec<super::snapshot::Taken>, Vec<super::snapshot::CopyPage>) {
    let mut store = |packed: Vec<super::snapshot::Packed>| {
        if let Some(r) = rec().as_mut() {
            for p in packed {
                r.store_packed(&p.hash, p.raw, p.flags, &p.stored);
            }
        }
    };
    (super::snapshot::take(&mut store), super::snapshot::copies(&mut store))
}

/// A memory span: address, bytes, flags (`SPAN_*`).
type Span = (u64, u64, u8);

/// Objects a call made, with their memory.
type Made = Vec<(usize, Vec<Span>)>;

/// Objects the call created, retabled, with their memory.
fn made(info: &Info, words: &[u64], result: u64) -> Made {
    let Some(kind) = info.creates else {
        return Vec::new();
    };
    // A failed creation may leave the out pointer as it found it.
    if (result as u32 as i32) < 0 {
        return Vec::new();
    }
    let mut made = Vec::new();
    for (codec, &w) in info.codecs.iter().zip(words) {
        if !matches!(codec, Codec::Out) || w == 0 {
            continue;
        }
        // SAFETY: the method wrote its out pointer (or left what was there).
        let object = unsafe { (w as *const This).read() };
        if object.is_null() {
            continue;
        }
        if let Some(table) = recording_table(kind, object::table(object)) {
            object::retable(object, table);
        }
        if kind == object::LIST {
            lists::forget(object as usize);
        }
        made.push((object as usize, spans(kind, object)));
    }
    made
}

/// Span flags: memory the object allocated (the replay places it), and
/// render target or depth view records (the replay never writes pages over
/// them).
pub(crate) const SPAN_OWNED: u8 = 1;
pub(crate) const SPAN_VIEW_RECORDS: u8 = 2;

/// The memory a created object has.
fn spans(kind: usize, object: This) -> Vec<Span> {
    let span = match kind {
        object::RESOURCE => crate::resource::replay_span(object)
            .map(|(at, len, owned)| (at, len, if owned { SPAN_OWNED } else { 0 })),
        object::HEAP => crate::resource::heap_span(object).map(|(at, len)| (at, len, SPAN_OWNED)),
        object::DESCRIPTOR_HEAP => crate::descriptor::heap_span(object).map(|(at, len, owned, records)| {
            let flags = if owned { SPAN_OWNED } else { 0 } | if records { SPAN_VIEW_RECORDS } else { 0 };
            (at, len, flags)
        }),
        _ => None,
    };
    span.filter(|&(at, len, _)| at != 0 && len != 0).into_iter().collect()
}

/// The table lengths of each kind's tables (`Table<N>` where they are made).
fn table_len(kind: usize) -> usize {
    match kind {
        object::DEVICE | object::LIST => 160,
        object::QUEUE => 36,
        object::RESOURCE => 32,
        _ => 24,
    }
}

/// Recording tables, by the original table they copy.
static TABLES: Mutex<Option<HashMap<usize, usize>>> = Mutex::new(None);

/// The original releases, by kind (slot 2 of every table).
static RELEASES: [AtomicPtr<()>; 16] = [const { AtomicPtr::new(std::ptr::null_mut()) }; 16];

/// The recording copy of `original` (a table of kind `kind`): each
/// recorded method's slot holds its shim, slot 2 the release shim.
fn recording_table(kind: usize, original: *const *const ()) -> Option<*const *const ()> {
    if original.is_null() || kind >= RELEASES.len() {
        return None;
    }
    let mut tables = TABLES.lock().unwrap_or_else(|e| e.into_inner());
    let tables = tables.get_or_insert_with(HashMap::new);
    if let Some(&t) = tables.get(&(original as usize)) {
        return Some(t as *const *const ());
    }
    // A recording table handed out stays as it is.
    if tables.values().any(|&t| t == original as usize) {
        return None;
    }
    let len = table_len(kind);
    // SAFETY: tables of this kind have `len` slots.
    let slots = unsafe { std::slice::from_raw_parts(original, len) };
    let mut copy: Vec<*const ()> = slots
        .iter()
        .map(|&f| methods::by_function(f).map_or(f, |m| m.shim))
        .collect();
    RELEASES[kind].store(slots[2].cast_mut(), Ordering::Relaxed);
    copy[2] = RELEASE_SHIMS[kind];
    let table = Box::leak(copy.into_boxed_slice()).as_ptr();
    tables.insert(original as usize, table as usize);
    Some(table)
}

macro_rules! release_shims {
    ($($k:literal)*) => { [$(release_shim::<$k> as *const ()),*] };
}
const RELEASE_SHIMS: [*const (); 16] = release_shims!(0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15);

/// Slot 2 of a recording table: the release that frees an object is
/// recorded (the replay frees it then; others it need not mirror).
extern "win64" fn release_shim<const KIND: usize>(this: This) -> u32 {
    let original = RELEASES[KIND].load(Ordering::Relaxed);
    // SAFETY: the original release of tables of this kind.
    let release: extern "win64" fn(This) -> u32 = unsafe { std::mem::transmute(original) };
    let token = enter(&RELEASE);
    let left = release(this);
    if let Some(token) = token {
        INSIDE.set(false);
        if left == 0 && KIND == object::LIST {
            lists::forget(this as usize);
        }
        if left == 0 {
            let mut guard = rec();
            if let Some(r) = guard.as_mut() {
                r.release(this as usize);
            }
        }
        drop(token);
    }
    left
}

/// The release as the capture names it.
pub(crate) static RELEASE: Info = methods::release_info();

/// From the device's creation on, if `VICTORY_REPLAY_CAPTURE` names a file
/// and `VICTORY_REPLAY_FRAMES` the frames.
pub(crate) fn device_created(iid: &crate::object::Iid, version: u32) {
    if ARMED.load(Ordering::Relaxed) {
        return;
    }
    let Some(path) = std::env::var_os("VICTORY_REPLAY_CAPTURE") else {
        return;
    };
    let frames = std::env::var("VICTORY_REPLAY_FRAMES").unwrap_or_default();
    let Some((first, last)) = frame_span(&frames) else {
        tracing::warn!(frames, "VICTORY_REPLAY_FRAMES names no frames; no replay capture");
        return;
    };
    let path = std::path::PathBuf::from(path);
    if let Err(e) = arm(&path, first, last, iid, version) {
        tracing::warn!(error = %e, path = %path.display(), "replay capture not written");
    }
}

/// Starts a capture of frames `first` to `last` into `path`.
pub(crate) fn arm(
    path: &std::path::Path,
    first: u64,
    last: u64,
    iid: &crate::object::Iid,
    version: u32,
) -> std::io::Result<()> {
    let mut recorder = Recorder::create(path, first, last)?;
    let device = crate::device::device();
    recorder.objects.insert(device as usize, DEVICE_ID);
    recorder.history.insert(device as usize, vec![(0, u64::MAX, DEVICE_ID)]);
    let mut e = Enc::default();
    e.u8(format::REC_DEVICE);
    e.raw(iid);
    e.var(u64::from(version));
    recorder.stream.0.extend_from_slice(&e.0);
    if let Some(table) = recording_table(object::DEVICE, object::table(device)) {
        object::retable(device, table);
    }
    tracing::info!(path = %path.display(), first, last, "replay capture armed");
    FIRST.store(first, Ordering::Relaxed);
    LAST.store(last, Ordering::Relaxed);
    let open = first <= 1;
    *rec() = Some(recorder);
    ARMED.store(true, Ordering::Relaxed);
    if open && let Some(r) = rec().as_mut() {
        r.open(0);
    }
    Ok(())
}

/// The device's id in every capture.
pub(crate) const DEVICE_ID: u32 = 1;

/// The lowest and highest frame `list` names (`828,830` or `828-830`).
pub(crate) fn frame_span(list: &str) -> Option<(u64, u64)> {
    let mut frames = Vec::new();
    for part in list.split(',').map(str::trim).filter(|p| !p.is_empty()) {
        match part.split_once('-') {
            Some((a, b)) => {
                frames.push(a.trim().parse().ok()?);
                frames.push(b.trim().parse().ok()?);
            }
            None => frames.push(part.parse().ok()?),
        }
    }
    let first = *frames.iter().min()?;
    let last = *frames.iter().max()?;
    (first >= 1).then_some((first, last))
}

/// Title memory read now, for the GPU.
pub(crate) fn read(at: u64, len: usize) {
    note(at, len, Use::Read);
}

/// Title memory VIctory takes from a copy it made before: recorded once.
pub(crate) fn seen(at: u64, len: usize) {
    note(at, len, Use::Seen);
}

/// A wait for a memory value at `at` was looked at, and found `met` or
/// not: the replay's look during the same call answers the same, so its
/// queues hold and run what the run's did (its own value there may differ:
/// a value the GPU writes is the replay's GPU's, and pages hold the run's).
pub(crate) fn wait_checked(at: u64, met: bool) {
    if !WINDOW.load(Ordering::Relaxed) {
        return;
    }
    let write = |out: &mut Enc| {
        out.u8(format::REC_WAIT);
        out.var(at);
        out.u8(u8::from(met));
    };
    if INSIDE.get() {
        CALL_WAITS.with(|waits| write(&mut waits.borrow_mut()));
    } else if let Some(r) = rec().as_mut() {
        // A relay thread may check outside any recorded call.
        write(&mut r.pending);
    }
}

/// Title memory VIctory wrote (the replay writes it too).
pub(crate) fn wrote(at: u64, len: usize) {
    note(at, len, Use::Wrote);
}

fn note(at: u64, len: usize, how: Use) {
    if !WINDOW.load(Ordering::Relaxed) || at == 0 || len == 0 {
        return;
    }
    let mut guard = rec();
    if let Some(r) = guard.as_mut() {
        r.memory(at, len, how);
    }
}

/// The capture's state, under [`REC`].
struct Recorder {
    file: std::io::BufWriter<std::fs::File>,
    path: std::path::PathBuf,
    /// Bytes written so far.
    offset: u64,
    /// Records not yet in a chunk.
    stream: Enc,
    /// Page records of the call in progress, written before it.
    pending: Enc,
    blobs: HashSet<Hash>,
    blob_bytes: u64,
    names: HashMap<&'static str, u32>,
    objects: HashMap<usize, u32>,
    /// The live command lists.
    lists: HashSet<usize>,
    /// Every object by address: its ids, each with the calls of the stream
    /// it lived between `[from, to)` (kept list commands name objects by
    /// address; an address is reused once its object is freed).
    history: HashMap<usize, Vec<(u64, u64, u32)>>,
    next_id: u32,
    pages: Pages,
    ranges: Ranges,
    first: u64,
    last: u64,
    /// This frame's recorded draws and dispatches, and the host's counts
    /// when it started.
    draws: u64,
    dispatches: u64,
    drawn: (u64, u64),
    calls: u64,
    page_records: u64,
    failed: Option<String>,
    finished: bool,
    /// The textures snapshotted at the start (ids, and placed views' keys),
    /// and the objects alive when the frames started.
    started_ids: HashSet<u32>,
    started_placed: HashSet<(u64, [u32; 14])>,
    window_ids: HashSet<u32>,
}

impl Context for Recorder {
    fn object(&mut self, pointer: u64) -> Fix {
        match self.objects.get(&(pointer as usize)) {
            Some(&id) => Fix::Object(id),
            None => Fix::Unknown(pointer),
        }
    }

    fn blob(&mut self, bytes: &[u8]) -> NodeData {
        let hash = *blake3::hash(bytes).as_bytes();
        self.store(&hash, bytes);
        NodeData::Blob(hash, bytes.len() as u32)
    }
}

impl Recorder {
    fn create(path: &std::path::Path, first: u64, last: u64) -> std::io::Result<Recorder> {
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir)?;
        }
        let mut file = std::io::BufWriter::with_capacity(4 << 20, std::fs::File::create(path)?);
        let header = format::header_bytes();
        file.write_all(&header)?;
        Ok(Recorder {
            file,
            path: path.to_owned(),
            offset: header.len() as u64,
            stream: Enc::default(),
            pending: Enc::default(),
            blobs: HashSet::new(),
            blob_bytes: 0,
            names: HashMap::new(),
            objects: HashMap::new(),
            lists: HashSet::new(),
            history: HashMap::new(),
            next_id: DEVICE_ID + 1,
            pages: Pages::default(),
            ranges: Ranges::default(),
            first,
            last,
            draws: 0,
            dispatches: 0,
            drawn: (0, 0),
            calls: 0,
            page_records: 0,
            failed: None,
            finished: false,
            started_ids: HashSet::new(),
            started_placed: HashSet::new(),
            window_ids: HashSet::new(),
        })
    }

    fn write(&mut self, bytes: &[u8]) {
        if self.failed.is_some() {
            return;
        }
        match self.file.write_all(bytes) {
            Ok(()) => self.offset += bytes.len() as u64,
            Err(e) => {
                tracing::warn!(error = %e, path = %self.path.display(), "replay capture write failed; capture stopped");
                self.failed = Some(e.to_string());
            }
        }
    }

    fn store(&mut self, hash: &Hash, bytes: &[u8]) {
        if self.blobs.contains(hash) {
            return;
        }
        let (flags, stored) = format::pack(bytes, 1);
        self.store_packed(hash, bytes.len(), flags, &stored);
    }

    /// A blob of `raw` bytes, packed already (`flags`, `stored`).
    fn store_packed(&mut self, hash: &Hash, raw: usize, flags: u8, stored: &[u8]) {
        if !self.blobs.insert(*hash) {
            return;
        }
        let head = format::chunk_header(format::BLOB, flags, raw, stored.len(), Some(hash));
        self.write(&head);
        self.write(stored);
        self.blob_bytes += stored.len() as u64;
    }

    /// The snapshots taken before the frames, as records (before the
    /// window's): textures released meanwhile are left out. Then the pages
    /// only the GPU wrote in copies of title memory: the replay holds the
    /// copies' bytes there, and a read of the page records it only once
    /// title memory is no longer what it is now (the title wrote it).
    fn snapshots(&mut self, taken: Vec<super::snapshot::Taken>, pages: Vec<super::snapshot::CopyPage>) {
        let mut copy_pages = 0;
        for (at, hash, title) in pages {
            if !self.pages.seed(at / PAGE, title) {
                continue;
            }
            self.stream.u8(format::REC_COPY_PAGE);
            self.stream.var(at / PAGE);
            self.stream.raw(&hash);
            self.ranges.add(at, PAGE);
            self.page_records += 1;
            copy_pages += 1;
        }
        let (mut written, mut gone) = (0, 0);
        for mut t in taken {
            if let Some(key) = t.placed {
                self.started_placed.insert(key);
                t.snapshot.placed = Some(key);
                self.stream.u8(format::REC_PLACED_SNAPSHOT);
                t.snapshot.put_placed(&mut self.stream);
                written += 1;
                continue;
            }
            let Some(&id) = self.objects.get(&t.resource) else {
                gone += 1;
                continue;
            };
            t.snapshot.object = id;
            self.started_ids.insert(id);
            self.stream.u8(format::REC_SNAPSHOT);
            t.snapshot.put(&mut self.stream);
            written += 1;
            if self.stream.len() >= 1 << 20 {
                self.flush(format::STREAM);
            }
        }
        tracing::info!(written, released = gone, copy_pages, mb = self.offset >> 20, "replay capture: snapshot records written");
    }

    /// The records so far into a stream chunk.
    fn flush(&mut self, kind: u8) {
        if self.stream.0.is_empty() && kind == format::STREAM {
            return;
        }
        let raw = std::mem::take(&mut self.stream.0);
        let (flags, stored) = format::pack(&raw, 3);
        let head = format::chunk_header(kind, flags, raw.len(), stored.len(), None);
        self.write(&head);
        self.write(&stored);
    }

    fn method_id(&mut self, name: &'static str) -> u32 {
        if let Some(&id) = self.names.get(name) {
            return id;
        }
        let id = self.names.len() as u32 + 1;
        self.names.insert(name, id);
        self.stream.u8(format::REC_NAME);
        self.stream.var(u64::from(id));
        self.stream.bytes(name.as_bytes());
        id
    }

    fn call(
        &mut self,
        info: &'static Info,
        words: &[u64],
        result: u64,
        made: &Made,
        presented: Option<u64>,
        waits: &[u8],
    ) {
        let window = WINDOW.load(Ordering::Relaxed);
        if let Some(frame) = presented {
            if window {
                self.record(info, words, result, made, waits);
                self.frame(frame);
            }
            self.presented(frame);
            return;
        }
        if info.class == Class::Frames && !window {
            return;
        }
        self.record(info, words, result, made, waits);
        if window {
            match info.count {
                Count::Draw => self.draws += 1,
                Count::Dispatch => self.dispatches += 1,
                Count::None => {}
            }
        }
        if self.stream.len() >= 1 << 20 {
            self.flush(format::STREAM);
        }
    }

    fn record(&mut self, info: &'static Info, words: &[u64], result: u64, made: &Made, waits: &[u8]) {
        let id = self.method_id(info.name);
        let mut e = Enc::default();
        e.u8(format::REC_CALL);
        e.var(u64::from(id));
        e.var(info.codecs.len() as u64);
        for (codec, &w) in info.codecs.iter().zip(words) {
            match codec {
                Codec::Value => {
                    e.u8(format::ARG_VALUE);
                    e.var(w);
                }
                Codec::Object => self.object_arg(&mut e, w),
                Codec::Out => e.u8(format::ARG_OUT),
                Codec::Null => e.u8(format::ARG_NULL),
                Codec::Node(encode) => match (w != 0).then(|| encode(self, w, words)).flatten() {
                    Some(node) => {
                        e.u8(format::ARG_NODE);
                        node.put(&mut e);
                    }
                    None => e.u8(format::ARG_NULL),
                },
            }
        }
        e.var(result);
        let mut spans: Vec<Span> = Vec::new();
        e.var(made.len() as u64);
        for (object, object_spans) in made {
            let id = self.next_id;
            self.next_id += 1;
            self.objects.insert(*object, id);
            // From after this call on.
            self.history.entry(*object).or_default().push((self.calls + 1, u64::MAX, id));
            if info.creates == Some(object::LIST) {
                self.lists.insert(*object);
            }
            e.var(u64::from(id));
            e.var(object_spans.len() as u64);
            for &(at, len, flags) in object_spans {
                e.var(at);
                e.var(len);
                e.u8(flags);
                spans.push((at, len, flags));
            }
        }
        if let Some(span) = info.span.and_then(|f| f(words, result)) {
            spans.push((span.0, span.1, 0));
        }
        for (at, len, _) in spans {
            self.ranges.add(at, len);
        }
        // What the call read of title memory and the waits it checked,
        // then the call.
        let pending = std::mem::take(&mut self.pending.0);
        self.stream.raw(&pending);
        self.stream.raw(waits);
        self.stream.raw(&e.0);
        self.calls += 1;
        COMMITTED.store(self.calls, Ordering::SeqCst);
    }

    fn object_arg(&mut self, e: &mut Enc, pointer: u64) {
        if pointer == 0 {
            e.u8(format::ARG_NULL);
            return;
        }
        match self.objects.get(&(pointer as usize)) {
            Some(&id) => {
                e.u8(format::ARG_OBJECT);
                e.var(u64::from(id));
            }
            None => {
                e.u8(format::ARG_UNKNOWN);
                e.var(pointer);
            }
        }
    }

    /// The title's last reference to `object` went.
    fn release(&mut self, object: usize) {
        self.lists.remove(&object);
        let Some(id) = self.objects.remove(&object) else {
            return;
        };
        let method = self.method_id(RELEASE.name);
        self.stream.u8(format::REC_CALL);
        self.stream.var(u64::from(method));
        self.stream.var(1);
        self.stream.u8(format::ARG_OBJECT);
        self.stream.var(u64::from(id));
        self.stream.var(0);
        self.stream.var(0);
        self.calls += 1;
        COMMITTED.store(self.calls, Ordering::SeqCst);
        if let Some(last) = self.history.get_mut(&object).and_then(|h| h.last_mut()) {
            last.1 = self.calls;
        }
    }

    /// Whether the capture's end takes a snapshot of the texture `resource`
    /// (a placed view's: `placed`) whose title memory is `span`
    /// ([`take_late_snapshot`]).
    fn wants_late(&self, resource: usize, placed: Option<&(u64, [u32; 14])>, (at, len): (u64, u64)) -> bool {
        if len == 0 {
            return false;
        }
        let known = super::memory::pages(at, len as usize).all(|p| self.pages.known(p));
        if known {
            return false;
        }
        match placed {
            Some(key) => !self.started_placed.contains(key),
            None => self
                .objects
                .get(&resource)
                .is_some_and(|id| self.window_ids.contains(id) && !self.started_ids.contains(id)),
        }
    }

    /// The id of the object at `pointer` after `at` calls of the stream.
    fn id_at(&self, pointer: u64, at: u64) -> Option<u32> {
        self.history
            .get(&(pointer as usize))?
            .iter()
            .rev()
            .find(|&&(from, to, _)| from <= at && at < to)
            .map(|&(_, _, id)| id)
    }

    /// The frames start after frame `frame` was presented.
    fn open(&mut self, frame: u64) {
        // First: a list command finishing now goes to the stream (after
        // its list's earlier ones, which wait for this lock).
        WINDOW.store(true, Ordering::SeqCst);
        self.window_ids = self.objects.values().copied().collect();
        self.stream.u8(format::REC_WINDOW);
        self.stream.var(self.first);
        self.stream.var(self.last);
        let (lists, calls) = if lists::on() { self.preludes() } else { (0, 0) };
        self.drawn = (crate::draw::drawn(), crate::draw::dispatched());
        self.flush(format::STREAM);
        tracing::info!(
            after = frame,
            first = self.first,
            last = self.last,
            lists,
            list_calls = calls,
            "replay capture: frames recorded from here"
        );
    }

    /// Every live list's commands since its last reset, before the frames'
    /// own calls: lists recorded before the capture (or once, and executed
    /// every frame) replay whole. Returns the lists and calls written.
    fn preludes(&mut self) -> (usize, usize) {
        let mut buffers = lists::take_all();
        let mut live: Vec<usize> = self.lists.iter().copied().collect();
        live.sort_unstable();
        let mut calls = 0;
        let mut n = 0;
        for list in live {
            let Some(&id) = self.objects.get(&list) else {
                continue;
            };
            self.stream.u8(format::REC_LIST);
            self.stream.var(u64::from(id));
            n += 1;
            if let Some(buffer) = buffers.remove(&list) {
                match self.prelude(&buffer) {
                    Ok(k) => calls += k,
                    Err(e) => tracing::warn!(error = %e, list = id, "a list's earlier commands not written"),
                }
            }
        }
        self.stream.u8(format::REC_LISTS_DONE);
        (n, calls)
    }

    /// The calls [`lists::keep`] kept, each after where it was made and
    /// with objects by the ids they had then.
    fn prelude(&mut self, buffer: &[u8]) -> format::Result<usize> {
        let mut d = format::Dec::new(buffer);
        let mut calls = 0;
        while !d.done() {
            let position = d.var()?;
            self.stream.u8(format::REC_AT);
            self.stream.var(position);
            let index = d.len(methods::METHODS.len() - 1)?;
            let info = methods::METHODS[index].info;
            let result = d.var()?;
            let n = d.len(32)?;
            let id = self.method_id(info.name);
            let mut e = Enc::default();
            e.u8(format::REC_CALL);
            e.var(u64::from(id));
            e.var(n as u64);
            let mut words = Vec::with_capacity(n);
            for _ in 0..n {
                let tag = d.u8()?;
                match tag {
                    format::ARG_VALUE => {
                        let v = d.var()?;
                        words.push(v);
                        e.u8(tag);
                        e.var(v);
                    }
                    format::ARG_UNKNOWN => {
                        let p = d.var()?;
                        words.push(p);
                        match self.id_at(p, position) {
                            Some(id) => {
                                e.u8(format::ARG_OBJECT);
                                e.var(u64::from(id));
                            }
                            None => {
                                e.u8(format::ARG_UNKNOWN);
                                e.var(p);
                            }
                        }
                    }
                    format::ARG_NODE => {
                        let node = format::Node::get(&mut d, 0)?;
                        words.push(0);
                        let node = self.with_ids(node, position);
                        e.u8(tag);
                        node.put(&mut e);
                    }
                    _ => {
                        words.push(0);
                        e.u8(tag);
                    }
                }
            }
            e.var(result);
            e.var(0);
            if let Some((at, len)) = info.span.and_then(|f| f(&words, result)) {
                self.ranges.add(at, len);
            }
            self.stream.raw(&e.0);
            calls += 1;
        }
        Ok(calls)
    }

    /// A node kept with raw object pointers, with ids (big bytes to blobs).
    fn with_ids(&mut self, node: format::Node, position: u64) -> format::Node {
        let data = match node.data {
            NodeData::Inline(bytes) if bytes.len() > format::INLINE_LIMIT => self.blob(&bytes),
            other => other,
        };
        let fixes = node
            .fixes
            .into_iter()
            .map(|(at, fix)| {
                let fix = match fix {
                    Fix::Unknown(p) => self.id_at(p, position).map_or(Fix::Unknown(p), Fix::Object),
                    Fix::Node(child) => Fix::Node(self.with_ids(child, position)),
                    other => other,
                };
                (at, fix)
            })
            .collect();
        format::Node { data, fixes }
    }

    /// A captured frame was presented: its counts.
    fn frame(&mut self, frame: u64) {
        let drawn = (crate::draw::drawn(), crate::draw::dispatched());
        self.stream.u8(format::REC_FRAME);
        self.stream.var(frame);
        self.stream.var(self.draws);
        self.stream.var(self.dispatches);
        self.stream.var(drawn.0.saturating_sub(self.drawn.0));
        self.stream.var(drawn.1.saturating_sub(self.drawn.1));
        tracing::info!(
            frame,
            draws = self.draws,
            dispatches = self.dispatches,
            drawn = drawn.0.saturating_sub(self.drawn.0),
            pages = self.pages.len(),
            blobs = self.blobs.len(),
            mb = self.offset >> 20,
            "replay capture: frame recorded"
        );
        (self.draws, self.dispatches, self.drawn) = (0, 0, drawn);
        self.flush(format::STREAM);
    }

    fn presented(&mut self, frame: u64) {
        if !WINDOW.load(Ordering::Relaxed) && frame + 1 == self.first {
            self.open(frame);
        } else if WINDOW.load(Ordering::Relaxed) && frame >= self.last {
            self.close();
        }
    }

    fn close(&mut self) {
        WINDOW.store(false, Ordering::Release);
        self.stream.u8(format::REC_END);
        self.flush(format::STREAM);
        let footer = format::Footer {
            ranges: self.ranges.list(),
            calls: self.calls,
            pages: self.page_records,
            blobs: self.blobs.len() as u64,
            blob_bytes: self.blob_bytes,
        };
        let mut e = Enc::default();
        footer.put(&mut e);
        let at = self.offset;
        self.stream = e;
        self.flush(format::FOOTER);
        let mut trailer = at.to_le_bytes().to_vec();
        trailer.extend_from_slice(format::TRAILER_MAGIC);
        self.write(&trailer);
        if let Err(e) = self.file.flush() {
            self.failed.get_or_insert(e.to_string());
        }
        match &self.failed {
            None => tracing::info!(
                path = %self.path.display(),
                mb = self.offset >> 20,
                calls = self.calls,
                pages = self.page_records,
                blobs = self.blobs.len(),
                reserved_mb = self.ranges.bytes() >> 20,
                "replay capture closed"
            ),
            Some(e) => tracing::warn!(error = e, path = %self.path.display(), "replay capture incomplete"),
        }
        self.finished = true;
    }

    /// Title memory met as `how`.
    fn memory(&mut self, at: u64, len: usize, how: Use) {
        let pages = super::memory::pages(at, len);
        // Seen pages the replay holds already need no reading.
        if how == Use::Seen && pages.clone().all(|p| self.pages.known(p)) {
            return;
        }
        let mut buf = vec![0u8; PAGE as usize];
        for page in pages {
            if how == Use::Seen && self.pages.known(page) {
                continue;
            }
            let address = page * PAGE;
            let hash = read_page(address, &mut buf).then(|| *blake3::hash(&buf).as_bytes());
            self.ranges.add(address, PAGE);
            match self.pages.meet(page, how, hash) {
                Some(Emit::Page(h)) => {
                    let bytes = buf.clone();
                    self.store(&h, &bytes);
                    self.pending.u8(format::REC_PAGE);
                    self.pending.var(page);
                    self.pending.raw(&h);
                    self.page_records += 1;
                }
                Some(Emit::Zero) => {
                    self.pending.u8(format::REC_ZERO);
                    self.pending.var(page);
                    self.page_records += 1;
                }
                None => {}
            }
        }
    }
}

/// Reads the page at `address` into `buf`, unless it is not readable.
/// Not through `host::read_into`, which notes what it reads.
fn read_page(address: u64, buf: &mut [u8]) -> bool {
    if !crate::texture::committed(address as *const u8, buf.len()) {
        return false;
    }
    // SAFETY: committed (readable) memory, a whole page.
    unsafe { std::ptr::copy_nonoverlapping(address as *const u8, buf.as_mut_ptr(), buf.len()) };
    true
}

/// Copies through `host::copy_mapped`: the source read now (a host
/// destination), or the destination written (a title one) once the copy
/// is done.
pub(crate) struct Copying {
    wrote: Option<(u64, usize)>,
}

impl Copying {
    pub(crate) fn new(src: u64, dst: u64, len: usize, title_dst: bool) -> Copying {
        if !WINDOW.load(Ordering::Relaxed) {
            return Copying { wrote: None };
        }
        if title_dst {
            Copying { wrote: Some((dst, len)) }
        } else {
            read(src, len);
            Copying { wrote: None }
        }
    }
}

impl Copying {
    /// A copy from title memory to title memory that the replay makes too:
    /// the source read now, the destination written once it is done.
    pub(crate) fn title_to_title(src: u64, dst: u64, len: usize) -> Copying {
        if !WINDOW.load(Ordering::Relaxed) {
            return Copying { wrote: None };
        }
        read(src, len);
        Copying { wrote: Some((dst, len)) }
    }
}

impl Drop for Copying {
    fn drop(&mut self) {
        if let Some((at, len)) = self.wrote {
            wrote(at, len);
        }
    }
}

/// List commands before the captured frames, kept per list since its last
/// reset (`docs/replay.md`, "GPU-written history"), with objects as raw
/// pointers: ids are given when the frames start. Sharded by list, so
/// lists recorded on different threads do not wait for each other.
/// `VICTORY_REPLAY_LISTS=0` keeps none.
mod lists {
    use std::collections::HashMap;
    use std::sync::Mutex;
    use std::sync::atomic::Ordering;

    use super::super::format::{self, Enc, Fix, NodeData};
    use super::super::methods::{self, Codec, Context, Info};

    const SHARDS: usize = 64;
    type Shard = Mutex<Option<HashMap<usize, Vec<u8>>>>;
    static KEPT: [Shard; SHARDS] = [const { Mutex::new(None) }; SHARDS];

    fn shard(list: usize) -> std::sync::MutexGuard<'static, Option<HashMap<usize, Vec<u8>>>> {
        // Objects are 16-byte aligned boxes.
        KEPT[(list >> 4) % SHARDS].lock().unwrap_or_else(|e| e.into_inner())
    }

    pub(super) fn on() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| std::env::var("VICTORY_REPLAY_LISTS").map_or(true, |v| v != "0"))
    }

    /// Objects stay pointers; big bytes stay inline.
    struct Raw;

    impl Context for Raw {
        fn object(&mut self, pointer: u64) -> Fix {
            Fix::Unknown(pointer)
        }
        fn blob(&mut self, bytes: &[u8]) -> NodeData {
            NodeData::Inline(bytes.to_vec())
        }
    }

    /// Keeps a list command with its list; false once the frames started
    /// (the caller records it then).
    pub(super) fn keep(info: &'static Info, words: &[u64], result: u64) -> bool {
        let Some(index) = methods::index_of(info) else {
            return false;
        };
        let mut e = Enc::default();
        // Before the call's own lock: the calls of the stream so far.
        e.var(super::COMMITTED.load(Ordering::SeqCst));
        e.var(index as u64);
        e.var(result);
        e.var(words.len() as u64);
        for (codec, &w) in info.codecs.iter().zip(words) {
            match codec {
                Codec::Value => {
                    e.u8(format::ARG_VALUE);
                    e.var(w);
                }
                Codec::Object if w != 0 => {
                    e.u8(format::ARG_UNKNOWN);
                    e.var(w);
                }
                Codec::Node(encode) if w != 0 => match encode(&mut Raw, w, words) {
                    Some(node) => {
                        e.u8(format::ARG_NODE);
                        node.put(&mut e);
                    }
                    None => e.u8(format::ARG_NULL),
                },
                Codec::Out => e.u8(format::ARG_OUT),
                _ => e.u8(format::ARG_NULL),
            }
        }
        let list = words.first().copied().unwrap_or(0) as usize;
        let mut kept = shard(list);
        if super::WINDOW.load(Ordering::SeqCst) {
            return false;
        }
        let buffer = kept.get_or_insert_with(HashMap::new).entry(list).or_default();
        if info.resets {
            buffer.clear();
        }
        buffer.extend_from_slice(&e.0);
        true
    }

    /// A list was made or freed at `list`.
    pub(super) fn forget(list: usize) {
        if let Some(map) = shard(list).as_mut() {
            map.remove(&list);
        }
    }

    /// Everything kept, by list.
    pub(super) fn take_all() -> HashMap<usize, Vec<u8>> {
        let mut all = HashMap::new();
        for s in &KEPT {
            if let Some(map) = s.lock().unwrap_or_else(|e| e.into_inner()).take() {
                all.extend(map);
            }
        }
        all
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frame_lists_give_their_span() {
        assert_eq!(frame_span("830"), Some((830, 830)));
        assert_eq!(frame_span("828-830"), Some((828, 830)));
        assert_eq!(frame_span("900, 828,829"), Some((828, 900)));
        assert_eq!(frame_span(""), None);
        assert_eq!(frame_span("x"), None);
        assert_eq!(frame_span("0"), None);
    }

    #[test]
    fn late_snapshots_are_of_unrecorded_textures_there_from_the_start() {
        let dir = tempfile::tempdir().unwrap();
        let mut r = Recorder::create(&dir.path().join("late.vrc"), 1, 2).unwrap();
        // Textures at 0x10000 (id 7), 0x20000 (id 8, made in the frames)
        // and 0x30000 (id 9, snapshotted at the start); a placed view.
        r.objects.extend([(0x10000, 7), (0x20000, 8), (0x30000, 9)]);
        r.window_ids.extend([7, 9]);
        r.started_ids.insert(9);
        let span = |at: u64| (at, 2 * PAGE);
        assert!(r.wants_late(0x10000, None, span(0x10000)));
        assert!(!r.wants_late(0x20000, None, span(0x20000)), "made in the frames");
        assert!(!r.wants_late(0x30000, None, span(0x30000)), "snapshotted at the start");
        assert!(!r.wants_late(0x40000, None, span(0x40000)), "no title object");
        assert!(!r.wants_late(0x10000, None, (0x10000, 0)), "no memory");
        let key = (0x50000, [3; 14]);
        assert!(r.wants_late(0, Some(&key), span(0x50000)));
        r.started_placed.insert(key);
        assert!(!r.wants_late(0, Some(&key), span(0x50000)));
        // Its pages recorded in the frames: the replay has them.
        for p in super::super::memory::pages(0x10000, 2 * PAGE as usize) {
            r.pages.meet(p, Use::Read, Some([1; 32]));
        }
        assert!(!r.wants_late(0x10000, None, span(0x10000)));
        // One of them only: still wanted.
        r.pages.meet(0x60000 / PAGE, Use::Read, Some([1; 32]));
        r.objects.insert(0x60000, 10);
        r.window_ids.insert(10);
        assert!(r.wants_late(0x60000, None, span(0x60000)));
    }

    #[test]
    fn recording_tables_put_shims_where_recorded_methods_are() {
        // A fence: made directly (not through a recording device).
        let mut fence = std::ptr::null();
        let iid = crate::fence::FENCE_IIDS[0];
        assert_eq!(crate::fence::create(std::ptr::null(), 0, 0, &iid, &mut fence), object::S_OK);
        let original = object::table(fence);
        let table = recording_table(object::FENCE, original).unwrap();
        assert_eq!(recording_table(object::FENCE, original), Some(table), "made once");
        assert_eq!(recording_table(object::FENCE, table), None, "never a copy of a copy");
        // SAFETY: fence tables have 24 slots.
        let (old, new) = unsafe {
            (std::slice::from_raw_parts(original, 24), std::slice::from_raw_parts(table, 24))
        };
        let signal = methods::by_name("fence.signal").unwrap();
        for (slot, (&o, &n)) in old.iter().zip(new).enumerate() {
            if slot == 2 {
                assert_eq!(n, RELEASE_SHIMS[object::FENCE]);
            } else if o == signal.function {
                assert_eq!(n, signal.shim);
            } else {
                assert_eq!(n, o, "slot {slot}");
            }
        }
        // Retabled, it still works, and releases through the original.
        object::retable(fence, table);
        type Signal = extern "win64" fn(This, u64) -> crate::object::HRESULT;
        assert_eq!(object::slot::<Signal>(fence, 0x50)(fence, 3), object::S_OK);
        assert_eq!(object::slot::<extern "win64" fn(This) -> u64>(fence, 0x40)(fence), 3);
        assert_eq!(object::slot::<extern "win64" fn(This) -> u32>(fence, 0x10)(fence), 0);
    }
}
