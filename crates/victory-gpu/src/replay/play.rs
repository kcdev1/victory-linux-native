//! The replayer (`docs/replay.md`, "Replay"): reserves the memory a capture
//! names, recreates its objects through the same functions the title
//! called, feeds them the recorded calls and title memory, and saves what
//! the frames present. Linux only (fixed mappings).

use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

use super::format::{self, Chunk, Dec, Fix, Footer, Hash, Node, NodeData, Snapshot, error};
use super::memory::{PAGE, Ranges};
use super::methods::{self, Class, Codec, Method, Replay};
use super::record::{DEVICE_ID, SPAN_OWNED, SPAN_VIEW_RECORDS};
use super::watch;
use crate::object::{self, This};

mod inspect;

/// What `victory replay` asks for.
#[derive(Debug, Clone, Default)]
pub struct Options {
    /// Where PNGs go (else the capture's folder).
    pub out: Option<PathBuf>,
    /// The captured frames to replay (`a-b`, or numbers and ranges
    /// separated by commas); else every captured one. Frames before them
    /// are replayed too (they make the state), frames after them are not;
    /// these are saved and, with `repeat`, replayed again.
    pub frames: Option<String>,
    /// Also the render targets the saved frames write.
    pub targets: bool,
    /// Each host list run and timed on its own, its commands noted, and a
    /// breadcrumb per command (`VICTORY_D3D12_DRED`, `VICTORY_GPU_TIMING`,
    /// vkd3d-proton's `breadcrumbs`): a list that faults or hangs is named
    /// with the command it stopped at.
    pub debug: bool,
    /// Passes over the frames (at least 1): each prints every frame's
    /// times (`--repeat`).
    pub repeat: u32,
    /// The pass whose frames are saved (1 to `repeat`; `--save-pass`): a
    /// later one has the history (TAA, exposure, culling depth) of the
    /// passes before it.
    pub save_pass: u32,
    /// Keep the environment's `VICTORY_RELAY` and `VICTORY_LATE_WAIT`
    /// (`--late`; the launcher turns the relay on). Without it the replay
    /// submits synchronously: one thread, the same order every time.
    pub late: bool,
    /// Leave out the capture's snapshots of what the GPU wrote before the
    /// frames (`--no-snapshot`): the frames start from cleared targets, as
    /// with captures before format 2.
    pub no_snapshot: bool,
}

/// One record of the stream.
#[derive(Debug, Clone, PartialEq)]
enum Rec {
    Call(Call),
    Page(u64, Hash),
    Zero(u64),
    Frame(Counts),
    Window(u64, u64),
    /// A list's commands from before the frames follow.
    List(u32),
    /// Every live list's earlier commands were given.
    ListsDone,
    /// The next call (a list's earlier command) was made after this many
    /// calls of the stream.
    At(u64),
    /// A wait for a memory value looked at in the next call: address and
    /// whether the run found it met.
    Wait(u64, bool),
    /// A host texture's contents as the GPU had written them before the
    /// frames.
    Snapshot(Box<Snapshot>),
    /// A page as a copy of title memory had it before the frames, where
    /// only the GPU had written it: written as a page unless snapshots are
    /// left out.
    CopyPage(u64, Hash),
    End,
}

#[derive(Debug, Clone, PartialEq)]
struct Call {
    method: u32,
    args: Vec<Arg>,
    ret: u64,
    made: Vec<Made>,
}

#[derive(Debug, Clone, PartialEq)]
enum Arg {
    Value(u64),
    Object(u32),
    Unknown(u64),
    Null,
    Node(Node),
    Out,
}

#[derive(Debug, Clone, PartialEq)]
struct Made {
    id: u32,
    spans: Vec<(u64, u64, u8)>,
}

/// A frame's counts as the run had them.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
struct Counts {
    frame: u64,
    draws: u64,
    dispatches: u64,
    drawn: u64,
    dispatched: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum WaitPolicy {
    Check,
    Carry,
    Discard,
}

impl WaitPolicy {
    fn begin(self) {
        if self == Self::Check {
            super::answering(true);
        }
    }

    fn finish(self) -> usize {
        if self == Self::Carry { 0 } else { super::answering(false) }
    }
}

struct RecordedMethod {
    name: String,
    implementation: Option<&'static Method>,
    waits: WaitPolicy,
}

impl RecordedMethod {
    fn new(name: String) -> Self {
        let implementation = methods::by_name(&name);
        let waits = match implementation.map(|method| method.info) {
            // Older captures could attach a queue call's checks to an
            // always-recorded call that committed while it was running.
            Some(info) if info.class == Class::Always => WaitPolicy::Carry,
            None if name == methods::release_info().name => WaitPolicy::Carry,
            Some(info) if matches!(info.on, object::QUEUE | object::FENCE) => WaitPolicy::Check,
            _ => WaitPolicy::Discard,
        };
        Self { name, implementation, waits }
    }
}

/// A capture, parsed.
struct Capture<'a> {
    file: &'a [u8],
    footer: Option<Footer>,
    methods: HashMap<u32, RecordedMethod>,
    device: Option<([u8; 16], u32)>,
    records: Vec<Rec>,
    blobs: HashMap<Hash, Chunk>,
    /// Whether the stream reached the capture's end.
    complete: bool,
}

const MAX_ARGS: usize = 16;

fn parse(file: &[u8]) -> format::Result<Capture<'_>> {
    let mut at = format::header(file)?;
    let footer_at = format::trailer(file);
    let mut capture = Capture {
        file,
        footer: None,
        methods: HashMap::new(),
        device: None,
        records: Vec::new(),
        blobs: HashMap::new(),
        complete: false,
    };
    while let Some(chunk) = Chunk::at(file, at)? {
        match chunk.kind {
            format::BLOB => {
                capture.blobs.insert(chunk.hash.expect("blobs have hashes"), chunk);
            }
            format::STREAM => {
                let payload = chunk.payload(file)?;
                let mut d = Dec::new(&payload);
                while !d.done() {
                    record(&mut d, &mut capture)?;
                }
            }
            format::FOOTER => {
                if footer_at == Some(at) {
                    let payload = chunk.payload(file)?;
                    capture.footer = Some(Footer::get(&mut Dec::new(&payload))?);
                }
                break;
            }
            _ => unreachable!("checked by Chunk::at"),
        }
        at = chunk.end();
    }
    Ok(capture)
}

fn record(d: &mut Dec<'_>, c: &mut Capture<'_>) -> format::Result<()> {
    match d.u8()? {
        format::REC_NAME => {
            let id = u32::try_from(d.var()?).map_err(|_| error("method id"))?;
            let name = String::from_utf8(d.bytes(256)?.to_vec()).map_err(|_| error("method name"))?;
            c.methods.insert(id, RecordedMethod::new(name));
        }
        format::REC_DEVICE => {
            let iid = d.take(16)?.try_into().expect("16 bytes");
            let version = u32::try_from(d.var()?).map_err(|_| error("interface version"))?;
            c.device = Some((iid, version));
        }
        format::REC_CALL => {
            let method = u32::try_from(d.var()?).map_err(|_| error("method id"))?;
            if !c.methods.contains_key(&method) {
                return Err(error(format!("call of method {method}, never named")));
            }
            let n = d.len(MAX_ARGS)?;
            let mut args = Vec::with_capacity(n);
            for _ in 0..n {
                args.push(match d.u8()? {
                    format::ARG_VALUE => Arg::Value(d.var()?),
                    format::ARG_OBJECT => Arg::Object(u32::try_from(d.var()?).map_err(|_| error("object id"))?),
                    format::ARG_UNKNOWN => Arg::Unknown(d.var()?),
                    format::ARG_NULL => Arg::Null,
                    format::ARG_NODE => Arg::Node(Node::get(d, 0)?),
                    format::ARG_OUT => Arg::Out,
                    other => return Err(error(format!("argument kind {other}"))),
                });
            }
            let ret = d.var()?;
            let made_count = d.len(4)?;
            let mut made = Vec::with_capacity(made_count);
            for _ in 0..made_count {
                let id = u32::try_from(d.var()?).map_err(|_| error("object id"))?;
                let n = d.len(4)?;
                let mut spans = Vec::with_capacity(n);
                for _ in 0..n {
                    let (at, len) = (d.var()?, d.var()?);
                    at.checked_add(len).ok_or_else(|| error("span overflows"))?;
                    spans.push((at, len, d.u8()?));
                }
                made.push(Made { id, spans });
            }
            c.records.push(Rec::Call(Call { method, args, ret, made }));
        }
        format::REC_PAGE => {
            let page = d.var()?;
            page.checked_mul(PAGE).ok_or_else(|| error("page number"))?;
            c.records.push(Rec::Page(page, d.hash()?));
        }
        format::REC_ZERO => {
            let page = d.var()?;
            page.checked_mul(PAGE).ok_or_else(|| error("page number"))?;
            c.records.push(Rec::Zero(page));
        }
        format::REC_FRAME => {
            c.records.push(Rec::Frame(Counts {
                frame: d.var()?,
                draws: d.var()?,
                dispatches: d.var()?,
                drawn: d.var()?,
                dispatched: d.var()?,
            }));
        }
        format::REC_WINDOW => {
            let (first, last) = (d.var()?, d.var()?);
            if first == 0 || last < first {
                return Err(error(format!("frames {first} to {last}")));
            }
            c.records.push(Rec::Window(first, last));
        }
        format::REC_LIST => {
            let id = u32::try_from(d.var()?).map_err(|_| error("list id"))?;
            c.records.push(Rec::List(id));
        }
        format::REC_LISTS_DONE => c.records.push(Rec::ListsDone),
        format::REC_AT => c.records.push(Rec::At(d.var()?)),
        format::REC_WAIT => {
            let at = d.var()?;
            c.records.push(Rec::Wait(at, d.u8()? != 0));
        }
        format::REC_SNAPSHOT => c.records.push(Rec::Snapshot(Box::new(Snapshot::get(d)?))),
        format::REC_PLACED_SNAPSHOT => c.records.push(Rec::Snapshot(Box::new(Snapshot::get_placed(d)?))),
        format::REC_COPY_PAGE => {
            let page = d.var()?;
            page.checked_mul(PAGE).ok_or_else(|| error("page number"))?;
            c.records.push(Rec::CopyPage(page, d.hash()?));
        }
        format::REC_END => {
            c.records.push(Rec::End);
            c.complete = true;
        }
        other => return Err(error(format!("record kind {other}"))),
    }
    Ok(())
}

impl Capture<'_> {
    fn blob(&self, hash: &Hash, len: usize) -> format::Result<Cow<'_, [u8]>> {
        let chunk = self.blobs.get(hash).ok_or_else(|| error("a blob the stream names is missing"))?;
        if chunk.raw != len {
            return Err(error(format!("blob of {} bytes where {len} were recorded", chunk.raw)));
        }
        chunk.payload(self.file)
    }

    /// The window record's index and frames.
    fn window(&self) -> Option<(usize, u64, u64)> {
        self.records.iter().enumerate().find_map(|(i, r)| match *r {
            Rec::Window(a, b) => Some((i, a, b)),
            _ => None,
        })
    }

    /// The frame records: index and frame number, in order.
    fn frames(&self) -> Vec<(usize, u64)> {
        self.records
            .iter()
            .enumerate()
            .filter_map(|(i, r)| match r {
                Rec::Frame(c) => Some((i, c.frame)),
                _ => None,
            })
            .collect()
    }

    /// Where the first captured frame's own records start: after the
    /// window record and the lists' earlier commands.
    fn frames_start(&self) -> usize {
        let window = self.window().map_or(0, |(i, ..)| i + 1);
        let done = self.records.iter().position(|r| *r == Rec::ListsDone).map_or(0, |i| i + 1);
        window.max(done)
    }

    /// The ranges to reserve, from the records (a capture without footer).
    fn ranges(&self) -> Vec<(u64, u64)> {
        let mut r = Ranges::default();
        for rec in &self.records {
            match rec {
                Rec::Page(p, _) | Rec::Zero(p) | Rec::CopyPage(p, _) => r.add(p * PAGE, PAGE),
                Rec::Call(c) => {
                    for m in &c.made {
                        for &(at, len, _) in &m.spans {
                            r.add(at, len);
                        }
                    }
                }
                _ => {}
            }
        }
        r.list()
    }

    /// The pipelines the frames bind: set, or given at a list's creation or
    /// reset.
    fn bound(&self) -> HashSet<u32> {
        let Some((window, ..)) = self.window() else {
            return HashSet::new();
        };
        let mut bound = HashSet::new();
        for rec in &self.records[window..] {
            let Rec::Call(c) = rec else { continue };
            let arg = match self.name(c) {
                "list.set_pipeline" => 1,
                "list.reset" | "list.reset_x" => 2,
                "device.create_list" => 4,
                "device.create_list_x" => 3,
                _ => continue,
            };
            if let Some(Arg::Object(id)) = c.args.get(arg) {
                bound.insert(*id);
            }
        }
        bound
    }

    /// Calls to leave out: pipelines made before the frames and never
    /// named in them (and the calls on them).
    fn pruned(&self) -> HashSet<u32> {
        let Some((window, ..)) = self.window() else {
            return HashSet::new();
        };
        let mut before = HashSet::new();
        for rec in &self.records[..window] {
            if let Rec::Call(c) = rec
                && self.method(c).is_some_and(|m| m.info.creates == Some(object::PIPELINE))
            {
                before.extend(c.made.iter().map(|m| m.id));
            }
        }
        let mut named = HashSet::new();
        for rec in &self.records[window..] {
            if let Rec::Call(c) = rec {
                for a in &c.args {
                    match a {
                        Arg::Object(id) => {
                            named.insert(*id);
                        }
                        Arg::Node(n) => node_objects(n, &mut named),
                        _ => {}
                    }
                }
            }
        }
        before.retain(|id| !named.contains(id));
        before
    }

    fn method(&self, c: &Call) -> Option<&'static Method> {
        self.methods.get(&c.method)?.implementation
    }

    fn name(&self, c: &Call) -> &str {
        self.methods.get(&c.method).map_or("?", |method| method.name.as_str())
    }

    /// Lists used in the repeated span before they are reset or created
    /// there. Their recordings at the boundary are needed on every pass.
    fn continued_lists(&self, start: usize, end: usize) -> HashSet<u32> {
        let mut seen = HashSet::new();
        let mut continued = HashSet::new();
        for rec in &self.records[start..=end] {
            let Rec::Call(c) = rec else { continue };
            let Some(method) = self.method(c) else { continue };
            let info = method.info;
            if info.creates == Some(object::LIST) {
                seen.extend(c.made.iter().map(|m| m.id));
            } else if info.on == object::LIST {
                if let Some(Arg::Object(id)) = c.args.first()
                    && seen.insert(*id)
                    && (!info.resets || c.ret != 0)
                {
                    continued.insert(*id);
                }
            } else if info.replay == Replay::Execute && let Some(Arg::Node(n)) = c.args.get(2) {
                continued.extend(node_ids(n).into_iter().filter_map(|(_, id)| seen.insert(id).then_some(id)));
            }
        }
        continued
    }
}

fn node_objects(n: &Node, into: &mut HashSet<u32>) {
    for (_, f) in &n.fixes {
        match f {
            Fix::Object(id) => {
                into.insert(*id);
            }
            Fix::Node(child) => node_objects(child, into),
            _ => {}
        }
    }
}

/// The objects a node names, by fix-up offset.
fn node_ids(n: &Node) -> Vec<(u32, u32)> {
    n.fixes
        .iter()
        .filter_map(|(at, f)| match f {
            Fix::Object(id) => Some((*at, *id)),
            _ => None,
        })
        .collect()
}

/// Memory the replay mapped itself (`fixed_memory` and pages check it).
static OWNED: std::sync::Mutex<Option<Ranges>> = std::sync::Mutex::new(None);

fn owned(at: u64, len: u64) -> bool {
    OWNED
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .is_some_and(|r| r.holds(at, len))
}

/// Zeroes `[at, at + len)` of the replay's memory for a new object (whole
/// pages given back to the kernel read as zeros, the rest is cleared);
/// false if the replay did not reserve all of it.
pub(super) fn place(at: u64, len: u64) -> bool {
    if !owned(at, len) {
        return false;
    }
    PLACED.lock().unwrap_or_else(|e| e.into_inner()).insert(at, len);
    // Written (the kernel's zeros too): guarded blocks open.
    victory_loader::linux::watch::open(at as usize, len as usize);
    let first = at.div_ceil(PAGE) * PAGE;
    let last = (at + len) / PAGE * PAGE;
    // SAFETY: memory the replay mapped (checked); no object holds it now.
    unsafe {
        if first < last {
            std::ptr::write_bytes(at as *mut u8, 0, (first - at) as usize);
            libc::madvise(first as *mut _, (last - first) as usize, libc::MADV_DONTNEED);
            std::ptr::write_bytes(last as *mut u8, 0, (at + len - last) as usize);
        } else {
            std::ptr::write_bytes(at as *mut u8, 0, len as usize);
        }
    }
    true
}

/// Maps `[at, end)` at its address; pieces that collide with the replay's
/// own mappings are left out. Returns the bytes mapped.
fn reserve(at: u64, end: u64, into: &mut Ranges) -> u64 {
    let len = end - at;
    // SAFETY: a fixed private anonymous mapping that refuses to replace
    // anything there.
    let p = unsafe {
        libc::mmap(
            at as *mut _,
            len as usize,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE | libc::MAP_FIXED_NOREPLACE,
            -1,
            0,
        )
    };
    if p as u64 == at {
        into.add(at, len);
        return len;
    }
    if p != libc::MAP_FAILED {
        // A kernel without `MAP_FIXED_NOREPLACE` put it elsewhere.
        // SAFETY: just mapped, by us.
        unsafe { libc::munmap(p, len as usize) };
    }
    if len <= PAGE {
        return 0;
    }
    let half = (at + len / 2) / PAGE * PAGE;
    reserve(at, half, into) + reserve(half, end, into)
}

/// Reserves the capture's ranges; returns what was left out.
fn reserve_all(ranges: &[(u64, u64)]) -> u64 {
    const USER_END: u64 = 0x7fff_ffff_f000;
    let mut owned = Ranges::default();
    let mut missed = 0;
    for &(a, b) in ranges {
        if a < 0x1_0000 || b > USER_END || a % PAGE != 0 || b % PAGE != 0 || a >= b {
            tracing::warn!(start = format_args!("{a:#x}"), end = format_args!("{b:#x}"), "a capture range outside user space is left out");
            continue;
        }
        let got = reserve(a, b, &mut owned);
        missed += (b - a) - got;
    }
    tracing::info!(mb = owned.bytes() >> 20, missed_kb = missed >> 10, ranges = ranges.len(), "replay memory reserved");
    // In the region table as committed memory, as the title's is: the write
    // watch and the guards then tell what changed between submissions, as
    // in the run (without it every refresh copies its whole range).
    // `VICTORY_REPLAY_WATCH=0` leaves it out.
    if watched() {
        for (a, b) in owned.list() {
            victory_loader::linux::vm::adopt(a as usize, (b - a) as usize, victory_loader::linux::vm::PAGE_READWRITE);
        }
    }
    *OWNED.lock().unwrap_or_else(|e| e.into_inner()) = Some(owned);
    missed
}

/// The parts of `[a, b)` (page-aligned) that `owned` does not hold.
fn outside(owned: &[(u64, u64)], (a, b): (u64, u64)) -> Vec<(u64, u64)> {
    let mut out = Vec::new();
    let mut from = a;
    let i = owned.partition_point(|&(_, e)| e <= a);
    for &(oa, ob) in &owned[i..] {
        if oa >= b {
            break;
        }
        if oa > from {
            out.push((from, oa));
        }
        from = from.max(ob);
        if from >= b {
            break;
        }
    }
    if from < b {
        out.push((from, b));
    }
    out
}

/// Reserves `ranges` too, beside what [`reserve_all`] reserved (the parts
/// it holds already are left alone); returns the bytes newly reserved and
/// those left out.
fn reserve_more(ranges: &[(u64, u64)]) -> (u64, u64) {
    let mut guard = OWNED.lock().unwrap_or_else(|e| e.into_inner());
    let owned = guard.get_or_insert_with(Ranges::default);
    let held = owned.list();
    let mut wanted = Ranges::default();
    for &(a, b) in ranges {
        wanted.add(a, b - a);
    }
    let mut new = Ranges::default();
    let mut missed = 0;
    for range in wanted.list() {
        for (a, b) in outside(&held, range) {
            let got = reserve(a, b, &mut new);
            missed += (b - a) - got;
        }
    }
    if watched() {
        for (a, b) in new.list() {
            victory_loader::linux::vm::adopt(a as usize, (b - a) as usize, victory_loader::linux::vm::PAGE_READWRITE);
        }
    }
    for (a, b) in new.list() {
        owned.add(a, b - a);
    }
    (new.bytes(), missed)
}

/// The memory of the textures of placed views that the capture has
/// snapshots of: the replay maps it, so that the pass over the heap's views
/// finds it there, as the run did. Unmapped (no page of it recorded: the
/// frames never read it), the pass took such a texture for streamed out
/// and let its slots show nothing, and the shaders that pick it by index
/// sampled zeros (snap10's static room, black in the replay's albedo).
fn placed_spans(capture: &Capture<'_>) -> Vec<(u64, u64)> {
    capture
        .records
        .iter()
        .filter_map(|r| match r {
            Rec::Snapshot(s) => {
                let (address, desc) = s.placed?;
                let len = crate::resource::placed_bytes(&desc)?;
                (len > 0).then(|| (address / PAGE * PAGE, (address + len).div_ceil(PAGE) * PAGE))
            }
            _ => None,
        })
        .collect()
}

/// Whether recorded pages in shader-visible heaps make their slots
/// (`VICTORY_REPLAY_MIRROR_PAGES`, on unless 0).
fn mirror_pages() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_REPLAY_MIRROR_PAGES").is_none_or(|v| v != "0"))
}

/// Whether the replay's memory is write-watched (`VICTORY_REPLAY_WATCH`,
/// on unless 0).
fn watched() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_REPLAY_WATCH").is_none_or(|v| v != "0"))
}

/// Allocations made at recorded addresses, by address: their bytes.
static PLACED: std::sync::Mutex<std::collections::BTreeMap<u64, u64>> =
    std::sync::Mutex::new(std::collections::BTreeMap::new());

/// Whether the captured frames are being replayed (memory freed then
/// keeps its contents: the capture took them to stay).
static FRAMES: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The replay's resource allocator: the address the capture recorded.
extern "win64" fn allocate(size: usize, _: u64) -> *mut std::ffi::c_void {
    if let Some(at) = super::take_allocation(size as u64)
        && owned(at, size as u64)
    {
        PLACED.lock().unwrap_or_else(|e| e.into_inner()).insert(at, size as u64);
        return at as *mut _;
    }
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| tracing::warn!(size, "a replayed resource has no recorded address; it gets one of its own"));
    // SAFETY: a fresh private anonymous mapping, never freed (rare).
    let p = unsafe {
        libc::mmap(
            std::ptr::null_mut(),
            size.max(1),
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE,
            -1,
            0,
        )
    };
    if p == libc::MAP_FAILED { std::ptr::null_mut() } else { p }
}

/// Memory stays mapped: a later object may get the same address. Before
/// the captured frames its pages go back to the kernel (a long creation
/// log would otherwise keep every resource's memory it ever zeroed).
extern "win64" fn free(at: *mut std::ffi::c_void, _: u64) {
    let len = PLACED.lock().unwrap_or_else(|e| e.into_inner()).remove(&(at as u64));
    let at = at as u64;
    if let Some(len) = len
        && !FRAMES.load(std::sync::atomic::Ordering::Relaxed)
    {
        let (first, last) = (at.div_ceil(PAGE) * PAGE, (at + len) / PAGE * PAGE);
        if first < last {
            victory_loader::linux::watch::open(first as usize, (last - first) as usize);
            // SAFETY: whole pages of memory the replay mapped, which the
            // object that had them gave back.
            unsafe { libc::madvise(first as *mut _, (last - first) as usize, libc::MADV_DONTNEED) };
        }
    }
}

fn failed(what: &str) -> ! {
    eprintln!("VIctory replay: host GPU failure at {}: {what}", watch::position());
    // `_exit`, as the runtime's ending (`victory_loader::ending`).
    victory_loader::ending::end(3)
}

/// Bytes in byte-precise ranges the replay never writes pages over.
#[derive(Default)]
struct Spans(Vec<(u64, u64)>);

impl Spans {
    fn add(&mut self, at: u64, len: u64) {
        self.0.push((at, at.saturating_add(len)));
    }
    fn sort(&mut self) {
        self.0.sort_unstable();
    }
    /// The parts of `[at, at + len)` outside every span.
    fn outside(&self, at: u64, len: u64) -> Vec<(u64, u64)> {
        let end = at + len;
        let mut out = Vec::new();
        let mut from = at;
        for &(a, b) in &self.0 {
            if b <= from || a >= end {
                continue;
            }
            if a > from {
                out.push((from, a));
            }
            from = from.max(b);
        }
        if from < end {
            out.push((from, end));
        }
        out
    }
}

/// Memory a call's decoded nodes live in, kept until the frame is over.
#[derive(Default)]
struct Arena(Vec<Vec<u128>>);

impl Arena {
    fn alloc(&mut self, bytes: &[u8]) -> *mut u8 {
        let mut block = vec![0u128; bytes.len().div_ceil(16).max(1)];
        let p = block.as_mut_ptr().cast::<u8>();
        // SAFETY: the block holds at least `bytes.len()` bytes.
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), p, bytes.len()) };
        self.0.push(block);
        p
    }
}

struct Player<'a> {
    capture: &'a Capture<'a>,
    objects: HashMap<u32, usize>,
    /// Kinds of live objects, by id.
    kinds: HashMap<u32, usize>,
    pruned: HashSet<u32>,
    dirty: HashSet<u32>,
    excluded: Spans,
    arena: Arena,
    in_window: bool,
    presented: Option<u32>,
    /// Pipelines to make before they are drawn with: those the frames bind.
    pipelines: Vec<This>,
    bound: HashSet<u32>,
    counts: Counts,
    drawn: (u64, u64),
    skipped_lists: u64,
    /// List calls left out in frames already presented.
    left_out: u64,
    skipped_pages: u64,
    mismatches: u64,
    unknown: HashSet<u32>,
    frames: u64,
    /// Without a host GPU (tests): memory and pipelines are left alone.
    dry: bool,
    /// The capture gives the lists' commands from before its frames.
    preludes: bool,
    preluded: HashSet<u32>,
    /// Each list's commands from before the frames (record indices), played
    /// before its first use in them unless that is a reset.
    earlier: HashMap<u32, Vec<usize>>,
    collecting: Option<u32>,
    /// Draws and dispatches of the frame so far (outside earlier commands),
    /// and those of earlier commands played in it.
    counted: (u64, u64),
    earlier_counted: (u64, u64),
    earlier_dropped: u64,
    /// Lists whose host list is open (made, or reset, and not closed since).
    open_lists: HashSet<u32>,
    /// The lists' earlier commands with where they were made (calls of the
    /// stream before them), in that order, and the next one to play.
    in_place: Vec<(u64, usize)>,
    in_place_next: usize,
    /// Calls left out because their object is not the replay's.
    no_object: u64,
    /// The pass whose frames are saved.
    save_pass: u32,
    /// The run's answers to waits for memory values, given and not used.
    waits_answered: u64,
    waits_unused: u64,
    /// The pass over the frames (1 first) and how many there are.
    pass: u32,
    passes: u32,
    /// Within the frames replayed again: releases wait for the last pass
    /// (the next pass names the objects again).
    in_span: bool,
    /// List recordings that began before the repeated span and are used
    /// inside it. Each entry holds the replay order and capture index.
    continued: HashMap<u32, Vec<(usize, usize)>>,
    span_start: usize,
    recording_order: usize,
    /// Frames begun in the replay (`crate::frame::current`).
    clock: u64,
    timing: Timing,
    /// Each frame's times, by pass.
    timed: Vec<Timed>,
    /// Whether the capture's snapshots are put back (not `--no-snapshot`),
    /// the textures among them the host wrote by a copy (marked so from
    /// their creation on), and what was put back.
    snapshots: bool,
    host_wrote: HashSet<u32>,
    /// The width of the run's host copy of each texture with a snapshot.
    host_widths: HashMap<u32, u64>,
    restored: Restored,
}

/// The snapshots put back: textures and bytes, refused, left out, and the
/// time it took.
#[derive(Default)]
struct Restored {
    /// Pages only the GPU had written in copies of title memory, written,
    /// and left out.
    pages: u64,
    left_out_pages: u64,
    textures: u64,
    bytes: u64,
    refused: u64,
    left_out: u64,
    time: std::time::Duration,
}

/// The current frame's clock: since when, and the replay's own work in it.
struct Timing {
    started: std::time::Instant,
    pages: std::time::Duration,
    page_count: u64,
    pipelines: std::time::Duration,
}

impl Timing {
    fn new() -> Timing {
        Timing {
            started: std::time::Instant::now(),
            pages: std::time::Duration::ZERO,
            page_count: 0,
            pipelines: std::time::Duration::ZERO,
        }
    }
}

/// A replayed frame's times.
#[derive(Debug, Clone)]
struct Timed {
    pass: u32,
    frame: u64,
    /// Microseconds of the frame, start to present.
    wall: u64,
    /// The replay's own: writing recorded pages, waiting for pipelines.
    pages: u64,
    page_count: u64,
    pipelines: u64,
    /// `host::take_frame_times`.
    host: [u64; 8],
    submissions: Vec<super::Submission>,
}

impl Timed {
    fn line(&self) -> String {
        let ms = |us: u64| us as f64 / 1000.0;
        let mb = |b: u64| b as f64 / 1e6;
        let [preparing, copies, copy_bytes, textures, texture_bytes, gpu, back, back_bytes] = self.host;
        let sent_ahead = self.submissions.iter().filter(|s| s.gpu.is_none()).count();
        format!(
            "pass {} frame {}: {:.1} ms ({:.1} preparing: copies {:.1} ms {:.1} MB, textures {:.1} ms {:.1} MB; {:.1} on the GPU; \
             {:.1} copying back {:.1} MB); {} submissions{}; the replay's own {:.1} ms writing {} pages, {:.1} ms making pipelines",
            self.pass,
            self.frame,
            ms(self.wall),
            ms(preparing),
            ms(copies),
            mb(copy_bytes),
            ms(textures),
            mb(texture_bytes),
            ms(gpu),
            ms(back),
            mb(back_bytes),
            self.submissions.len(),
            if sent_ahead > 0 { format!(" ({sent_ahead} sent ahead, not timed on the GPU)") } else { String::new() },
            ms(self.pages),
            self.page_count,
            ms(self.pipelines)
        )
    }
}

impl Player<'_> {
    fn object(&self, id: u32) -> This {
        self.objects.get(&id).map_or(std::ptr::null(), |&p| p as This)
    }

    fn materialize(&mut self, node: &Node) -> format::Result<u64> {
        let mut bytes = match &node.data {
            NodeData::Inline(b) => b.clone(),
            NodeData::Blob(h, n) => self.capture.blob(h, *n as usize)?.into_owned(),
        };
        for (at, fix) in &node.fixes {
            let value = match fix {
                Fix::Object(id) => self.object(*id) as u64,
                Fix::Unknown(_) | Fix::Null => 0,
                Fix::Node(child) => self.materialize(child)?,
            };
            let at = *at as usize;
            // Checked when parsed: inside the node.
            bytes[at..at + 8].copy_from_slice(&value.to_le_bytes());
        }
        Ok(self.arena.alloc(&bytes) as u64)
    }

    fn page(&mut self, page: u64, bytes: Option<&[u8]>) {
        let at = page * PAGE;
        if self.dry || !owned(at, PAGE) {
            self.skipped_pages += 1;
            return;
        }
        let started = std::time::Instant::now();
        self.timing.page_count += 1;
        // A write of the title's: guarded blocks open (as its fault would
        // open them), so the next refresh finds the page written.
        victory_loader::linux::watch::open(at as usize, PAGE as usize);
        for (a, b) in self.excluded.outside(at, PAGE) {
            let (from, n) = ((a - at) as usize, (b - a) as usize);
            // SAFETY: a page the replay mapped (checked).
            unsafe {
                match bytes {
                    Some(bytes) => std::ptr::copy_nonoverlapping(bytes[from..].as_ptr(), a as *mut u8, n),
                    None => std::ptr::write_bytes(a as *mut u8, 0, n),
                }
            }
        }
        // Descriptor records the title copied as bytes: their host slots,
        // as the run made them when draws read them.
        if self.in_window && mirror_pages() {
            crate::descriptor::replay_page_written(at, PAGE);
        }
        self.timing.pages += started.elapsed();
    }

    fn play(&mut self, i: usize, c: &Call) -> format::Result<()> {
        let Some(recorded) = self.capture.methods.get(&c.method) else {
            return Ok(());
        };
        let name = recorded.name.as_str();
        if name == methods::release_info().name {
            return self.release(c);
        }
        let Some(method) = recorded.implementation else {
            if self.unknown.insert(c.method) {
                tracing::warn!(method = %name, "a recorded method this build does not know: its calls are left out");
            }
            return Ok(());
        };
        let info = method.info;
        watch::method(methods::index_of(info));
        let this = match c.args.first() {
            Some(Arg::Object(id)) => *id,
            _ => 0,
        };
        if self.pruned.contains(&this) || c.made.iter().any(|m| self.pruned.contains(&m.id)) {
            return Ok(());
        }
        // A call on an object the capture does not know (made before it
        // was armed, or not through the device) or one the replay does not
        // have: every method dereferences `this`.
        if !self.objects.contains_key(&this) {
            self.no_object += 1;
            if self.no_object <= 5 {
                tracing::warn!(method = %name, "a recorded call on an object the replay does not have is left out");
            }
            return Ok(());
        }
        // A pass after the first: what the frames made is still there (its
        // releases waited); a list made again is reset instead.
        if self.pass > 1 && c.made.first().is_some_and(|m| self.objects.contains_key(&m.id)) {
            if info.creates == Some(object::LIST) {
                self.remake_list(name, c);
            }
            return Ok(());
        }
        // The title closed a list before resetting it; a list the replay
        // left open (made, and none of its earlier recordings played) is
        // closed first, or the host reset fails.
        if info.resets && self.open_lists.contains(&this) {
            crate::list::close(self.object(this));
        }
        if self.in_window && info.on == object::LIST {
            self.first_use(this, info.resets)?;
        }
        if self.in_window && info.on == object::LIST && !info.resets && self.dirty.contains(&this) {
            self.skipped_lists += 1;
            return Ok(());
        }
        if !self.continued.is_empty() && i < self.span_start {
            let (id, starts_recording) = if info.creates == Some(object::LIST) {
                (c.made.first().map(|m| m.id), true)
            } else {
                ((info.on == object::LIST).then_some(this), info.resets && c.ret == 0)
            };
            if let Some(recording) = id.and_then(|id| self.continued.get_mut(&id)) {
                if starts_recording {
                    recording.clear();
                }
                recording.push((self.recording_order, i));
                self.recording_order += 1;
            }
        }
        if c.args.len() != info.codecs.len() {
            return Err(error(format!("{name}: {} arguments recorded, {} known", c.args.len(), info.codecs.len())));
        }
        let mut words = Vec::with_capacity(c.args.len());
        let mut out = None;
        for (arg, codec) in c.args.iter().zip(info.codecs) {
            let fits = matches!(
                (arg, codec),
                (Arg::Value(_), Codec::Value)
                    | (Arg::Object(_) | Arg::Unknown(_) | Arg::Null, Codec::Object)
                    | (Arg::Out, Codec::Out)
                    | (Arg::Null, Codec::Null | Codec::Node(_))
                    | (Arg::Node(_), Codec::Node(_))
            );
            if !fits {
                return Err(error(format!("{name}: the recorded arguments do not fit this build's")));
            }
            words.push(match arg {
                Arg::Value(v) => *v,
                Arg::Object(id) => self.object(*id) as u64,
                Arg::Unknown(_) | Arg::Null => 0,
                Arg::Node(n) => self.materialize(n)?,
                Arg::Out => {
                    let slot = self.arena.alloc(&[0; 8]) as u64;
                    out = Some(slot);
                    slot
                }
            });
        }
        // The memory the object had: the allocation made for it goes there.
        let owned_span = c
            .made
            .first()
            .and_then(|m| m.spans.iter().find(|s| s.2 & SPAN_OWNED != 0))
            .map(|&(at, len, _)| (at, len));
        if !self.dry {
            super::expect_allocation(owned_span);
        }
        // Earlier commands played above named theirs.
        watch::method(methods::index_of(info));
        let ret = match info.replay {
            Replay::Call => (method.call)(&words),
            Replay::Execute => self.execute(method, c, &mut words),
            Replay::Present => {
                self.presented = match c.args.get(2) {
                    Some(Arg::Node(n)) => n.fixes.iter().find_map(|(at, f)| match f {
                        Fix::Node(child) if *at == 16 => node_ids(child).first().map(|&(_, id)| id),
                        _ => None,
                    }),
                    _ => None,
                };
                // As the title's present, without a picture shown: what the
                // queues hold runs, flights sent ahead are settled, the
                // frame counts (the presented texture is saved at the
                // frame's record).
                if !self.dry {
                    // The present takes the counts on some frames for its
                    // log line: the frame's are taken first.
                    let (d, x) = crate::list::take_counts();
                    self.counted = (self.counted.0 + d, self.counted.1 + x);
                    crate::queue::present(self.object(this), 0, std::ptr::null(), std::ptr::null());
                }
                0
            }
            Replay::Upload => c.ret,
        };
        super::expect_allocation(None);
        if let (Some(slot), Some(kind)) = (out, info.creates) {
            // SAFETY: the out slot in the arena.
            let made = unsafe { (slot as *const This).read() };
            match c.made.first() {
                Some(m) if !made.is_null() => {
                    self.objects.insert(m.id, made as usize);
                    self.kinds.insert(m.id, kind);
                    // Its snapshot holds what the host copied into it: no
                    // upload from title memory goes over that.
                    if self.snapshots && !self.dry && self.host_wrote.contains(&m.id) {
                        crate::texture::host_written_now(made);
                    }
                    // Its host copy without the top mips the run's had
                    // (made while the run's card was tight): its snapshot
                    // fits it.
                    if self.snapshots
                        && !self.dry
                        && let Some(&width) = self.host_widths.get(&m.id)
                        && let Some((_, desc)) = crate::resource::texture_memory(made)
                    {
                        crate::resource::replay_mip_drop(made, crate::resource::dropped_mips(&desc, width));
                    }
                    // A texture with a snapshot gets its host copy (and
                    // twin) now, in the order the title made them, before
                    // the frames' passes make copies of others: past the
                    // cap on texture memory, snapshots made last found no
                    // host copy (124 in the first replay on the merged fork,
                    // whose card copies take up to 1024 MB of the cap).
                    if self.snapshots && !self.dry && self.host_widths.contains_key(&m.id) {
                        let _ = crate::resource::host_copy(made);
                    }
                    if kind == object::LIST {
                        self.open_lists.insert(m.id);
                    }
                    if kind == object::PIPELINE && self.bound.contains(&m.id) {
                        self.pipelines.push(made);
                    }
                }
                Some(m) => self.mismatch(name, format_args!("object {} was not made", m.id)),
                None if !made.is_null() => {
                    self.mismatch(name, format_args!("made an object the capture did not"));
                }
                None => {}
            }
            if ret != c.ret {
                self.mismatch(name, format_args!("returned {ret:#x}, the capture {:#x}", c.ret));
            }
        }
        if info.resets && ret == 0 {
            self.dirty.remove(&this);
            self.open_lists.insert(this);
        } else if name == "list.close" {
            self.open_lists.remove(&this);
        }
        if self.in_window && !self.pipelines.is_empty() {
            self.make_pipelines();
        }
        Ok(())
    }

    /// A submission without the lists not reset within the capture.
    fn execute(&mut self, method: &Method, c: &Call, words: &mut [u64]) -> u64 {
        let ids = match c.args.get(2) {
            Some(Arg::Node(n)) => node_ids(n),
            _ => Vec::new(),
        };
        for &(_, id) in &ids {
            if let Err(e) = self.first_use(id, false) {
                tracing::warn!(error = %e, list = id, "a list's earlier commands not replayed");
            }
        }
        watch::method(methods::index_of(method.info));
        let lists: Vec<u64> = ids
            .iter()
            .filter(|(_, id)| !self.dirty.contains(id))
            .map(|&(_, id)| self.object(id) as u64)
            .filter(|&p| p != 0)
            .collect();
        let left_out = ids.len() - lists.len();
        if left_out > 0 {
            self.skipped_lists += left_out as u64;
        }
        if lists.is_empty() {
            return 0;
        }
        let bytes: Vec<u8> = lists.iter().flat_map(|p| p.to_le_bytes()).collect();
        words[1] = lists.len() as u64;
        words[2] = self.arena.alloc(&bytes) as u64;
        (method.call)(words)
    }

    fn release(&mut self, c: &Call) -> format::Result<()> {
        let Some(&Arg::Object(id)) = c.args.first() else {
            return Ok(());
        };
        if self.in_span && self.pass < self.passes {
            return Ok(());
        }
        self.kinds.remove(&id);
        self.dirty.remove(&id);
        self.open_lists.remove(&id);
        let Some(p) = self.objects.remove(&id) else {
            return Ok(());
        };
        let this = p as This;
        let table = object::table(this);
        // SAFETY: our object's table; slot 2 is its release.
        let release: extern "win64" fn(This) -> u32 = unsafe { std::mem::transmute(*table.add(2)) };
        let left = release(this);
        if left != 0 {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| tracing::info!(left, "a replayed object outlives the capture's last release of it"));
        }
        Ok(())
    }

    /// Replays record `i`.
    fn step(&mut self, i: usize, rec: &Rec, calls: &mut u64) -> format::Result<()> {
        let capture = self.capture;
        watch::at(i);
        match rec {
            Rec::Call(_) if let Some(list) = self.collecting => {
                if self.in_place.is_empty() {
                    self.earlier.entry(list).or_default().push(i);
                }
            }
            Rec::Call(c) => {
                if !self.in_window {
                    self.play_kept_until(*calls)?;
                    *calls += 1;
                }
                let waits = capture.methods.get(&c.method).map_or(WaitPolicy::Discard, |method| method.waits);
                waits.begin();
                let played = self.play(i, c);
                self.waits_unused += waits.finish() as u64;
                played?;
            }
            Rec::Wait(at, met) => {
                super::answer(*at, *met);
                self.waits_answered += 1;
            }
            Rec::At(_) | Rec::End => {}
            // Taken at the capture's end: put back before the frames.
            Rec::Snapshot(snapshot) if snapshot.flags & format::SNAP_LATE != 0 => {}
            // Put back at the start.
            Rec::Snapshot(snapshot) if snapshot.placed.is_some() && self.snapshots && !self.dry => {}
            Rec::Snapshot(snapshot) => self.restore(snapshot),
            Rec::CopyPage(page, hash) => {
                if self.snapshots {
                    let bytes = capture.blob(hash, PAGE as usize)?;
                    self.page(*page, Some(&bytes));
                    self.restored.pages += 1;
                } else {
                    self.restored.left_out_pages += 1;
                }
            }
            Rec::Page(page, hash) => {
                let bytes = capture.blob(hash, PAGE as usize)?;
                self.page(*page, Some(&bytes));
            }
            Rec::Zero(page) => self.page(*page, None),
            Rec::Window(first, _) => {
                self.play_kept_until(u64::MAX)?;
                // The snapshots the capture took at its end, of textures
                // the frames did not change: before any of them runs.
                let late: Vec<&Snapshot> = capture
                    .records
                    .iter()
                    .filter_map(|rec| match rec {
                        Rec::Snapshot(s)
                            if s.flags & format::SNAP_LATE != 0 && (s.placed.is_none() || !self.snapshots || self.dry) =>
                        {
                            Some(&**s)
                        }
                        _ => None,
                    })
                    .collect();
                self.restore_all(&late);
                // Host slots of texture objects with a host copy that are
                // still null (made late by the snapshots), made now.
                if !self.dry && std::env::var_os("VICTORY_REPLAY_MAKE_SLOTS").is_none_or(|v| v != "0") {
                    let (seen, made) = crate::descriptor::replay_make_slots();
                    println!("{made} null host slots of {seen} that view texture objects with a host copy made as the frames start");
                }
                self.open(*first);
            }
            Rec::List(id) => {
                if self.preludes {
                    self.preluded.insert(*id);
                }
                self.collecting = Some(*id);
            }
            Rec::ListsDone => {
                self.collecting = None;
                if self.preludes {
                    self.preludes_done();
                } else {
                    self.earlier.clear();
                }
            }
            Rec::Frame(counts) => {
                self.waits_unused += super::answering(false) as u64;
                self.counts = *counts;
                self.frame(*counts);
            }
        }
        Ok(())
    }

    /// Puts a snapshot back into the replay's host texture for it (made now
    /// if it is not there yet): before the frames, so before any list that
    /// reads it runs.
    fn restore(&mut self, s: &Snapshot) {
        self.restore_all(&[s]);
    }

    /// [`Player::restore`] of several snapshots, their uploads batched
    /// (one submission for many small textures: one each took 50 s for the
    /// 11,704 placed views' textures of snap10).
    fn restore_all(&mut self, snapshots: &[&Snapshot]) {
        let started = std::time::Instant::now();
        let mut items: Vec<(&Snapshot, This, std::sync::Arc<crate::resource::HostTexture>)> = Vec::new();
        for &s in snapshots {
            if !self.snapshots || self.dry {
                self.restored.left_out += 1;
                continue;
            }
            // The texture of a placed view is made here, as a draw that
            // reads the view would make it, without its top mips if the
            // run's was.
            let this = match &s.placed {
                Some((address, desc)) => match crate::resource::texture_at(*address, desc) {
                    Some(this) => {
                        if let Some((_, title)) = crate::resource::texture_memory(this) {
                            crate::resource::replay_mip_drop(this, crate::resource::dropped_mips(&title, s.desc[1]));
                        }
                        this
                    }
                    None => std::ptr::null(),
                },
                None if self.kinds.get(&s.object) == Some(&object::RESOURCE) => self.object(s.object),
                None => std::ptr::null(),
            };
            if this.is_null() {
                self.restored.left_out += 1;
                continue;
            }
            let twin = || crate::resource::twin(this);
            let texture = match s.side {
                format::SIDE_COPY => crate::resource::host_copy(this),
                format::SIDE_TWIN => twin().map(|t| t.colour.clone()),
                _ => twin().and_then(|t| t.plane.clone()),
            };
            match texture {
                Some(texture) => items.push((s, this, texture)),
                None => self.refused(s, "no host texture (refused, or past the cap on texture memory)"),
            }
        }
        let capture = self.capture;
        let put = {
            let textures: Vec<(&Snapshot, &crate::resource::HostTexture)> =
                items.iter().map(|(s, _, t)| (*s, &**t)).collect();
            super::snapshot::restore_all(&textures, &|h, n| capture.blob(h, n))
        };
        for ((s, this, _), put) in items.iter().zip(put) {
            match put {
                Ok(bytes) => {
                    self.restored.textures += 1;
                    self.restored.bytes += bytes;
                    let how = if s.flags & format::SNAP_LATE != 0 { "snapshot end" } else { "snapshot start" };
                    if s.side == format::SIDE_COPY {
                        super::restored(*this as usize, how);
                    }
                    if s.flags & format::SNAP_HOST_WROTE != 0 {
                        crate::texture::host_written_now(*this);
                    }
                    // Which side of a depth texture and its twin lacks what
                    // the other was written last, as after the run's lists.
                    if s.side == format::SIDE_COPY
                        && let Some(t) = crate::resource::twin(*this)
                    {
                        t.behind.store(s.behind, std::sync::atomic::Ordering::Relaxed);
                    }
                }
                Err(e) => self.refused(s, &e),
            }
        }
        self.restored.time += started.elapsed();
        watch::step();
    }

    fn refused(&mut self, s: &Snapshot, why: &str) {
        self.restored.refused += 1;
        if self.restored.refused <= 10 {
            tracing::warn!(object = s.object, side = s.side, error = why, "a snapshot was not put back");
        }
    }

    /// A list the frames make, on a later pass: it is there already, open
    /// as its creation leaves it (reset with the allocator and pipeline the
    /// creation names).
    fn remake_list(&mut self, name: &str, c: &Call) {
        let (allocator, pipeline) = match name {
            "device.create_list" => (3, 4),
            _ => (2, 3),
        };
        let object = |p: &Self, i: usize| match c.args.get(i) {
            Some(Arg::Object(id)) => p.object(*id),
            _ => std::ptr::null(),
        };
        let Some(m) = c.made.first() else { return };
        let list = self.object(m.id);
        if self.open_lists.contains(&m.id) {
            crate::list::close(list);
        }
        let _ = crate::list::reset(list, object(self, allocator), object(self, pipeline));
        self.dirty.remove(&m.id);
        self.open_lists.insert(m.id);
    }

    fn mismatch(&mut self, name: &str, what: std::fmt::Arguments<'_>) {
        self.mismatches += 1;
        if self.mismatches <= 20 {
            tracing::warn!(method = name, "replay differs from the capture: {what}");
        }
    }

    /// Makes every pipeline so far, so that no captured draw waits for one.
    fn make_pipelines(&mut self) {
        if self.dry {
            self.pipelines.clear();
            return;
        }
        let started = std::time::Instant::now();
        let n = self.pipelines.len();
        let (loads_before, _) = crate::pipeline::library_loads();
        let phase = watch::phase(watch::PIPELINES);
        // All asked for first (a first use waits within a frame's budget
        // only once), then waited for, progress shown. Pipelines the frames
        // never bind are not waited for (workers may make them meanwhile,
        // after these).
        let mut waiting: Vec<This> = std::mem::take(&mut self.pipelines);
        for &p in &waiting {
            let _ = crate::pipeline::host_pipeline(p);
            watch::step();
        }
        let mut said = std::time::Instant::now();
        while !waiting.is_empty() {
            let before = waiting.len();
            waiting.retain(|&p| !crate::pipeline::host_made(p));
            if waiting.len() != before {
                watch::step();
            }
            if waiting.is_empty() {
                break;
            }
            if said.elapsed() > std::time::Duration::from_secs(5) {
                let (hits, misses) = crate::shader_cache::counts();
                let (loads, longest) = crate::pipeline::library_loads();
                println!(
                    "making pipelines: {} of {n} left ({hits} shaders from the cache, {misses} translated so far; library loads {:.1} s, the longest {:.0} ms)",
                    waiting.len(),
                    (loads - loads_before) as f64 / 1e6,
                    longest as f64 / 1e3
                );
                said = std::time::Instant::now();
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        drop(phase);
        self.timing.pipelines += started.elapsed();
        if n > 0 && started.elapsed() > std::time::Duration::from_millis(200) {
            let (hits, misses) = crate::shader_cache::counts();
            // Slow loads are the driver compiling: its own cache did not
            // hold the pipelines although the library and ours did.
            let (loads, longest) = crate::pipeline::library_loads();
            println!(
                "{n} pipelines made in {:.1} s ({hits} shaders from the cache, {misses} translated; the host's library loads took {:.1} s of the workers' time, the longest {:.0} ms so far)",
                started.elapsed().as_secs_f64(),
                (loads - loads_before) as f64 / 1e6,
                longest as f64 / 1e3
            );
        }
    }

    /// The captured frames start: lists made before are closed (their
    /// commands are not in the capture) and wait for a reset.
    fn open(&mut self, first: u64) {
        self.make_pipelines();
        self.arena = Arena::default();
        self.in_window = true;
        FRAMES.store(true, std::sync::atomic::Ordering::Relaxed);
        // An older capture without the lists' earlier commands: lists made
        // before are closed and wait for a reset.
        if !self.preludes {
            for (&id, &kind) in &self.kinds {
                if kind == object::LIST {
                    self.dirty.insert(id);
                    if self.open_lists.remove(&id)
                        && let Some(&p) = self.objects.get(&id)
                    {
                        crate::list::close(p as This);
                    }
                }
            }
        }
        crate::queue::set_presented(self.number(first) - 1);
        let _ = crate::list::take_counts();
        self.drawn = (crate::draw::drawn(), crate::draw::dispatched());
        let r = &self.restored;
        if r.textures + r.refused + r.left_out > 0 {
            println!(
                "{} GPU-written textures put back as the run had them before the frames ({} MB, {:.1} s); {} refused; {} left out{}",
                r.textures,
                r.bytes >> 20,
                r.time.as_secs_f64(),
                r.refused,
                r.left_out,
                if self.snapshots { "" } else { " (--no-snapshot)" }
            );
        }
        if r.pages + r.left_out_pages > 0 {
            println!(
                "{} pages only the GPU had written in copies of title memory put back; {} left out{}",
                r.pages,
                r.left_out_pages,
                if self.snapshots { "" } else { " (--no-snapshot)" }
            );
        }
        println!("replaying frames {first} on ({} objects, {} pipelines left out)", self.objects.len(), self.pruned.len());
        self.clock = first;
        if !self.dry {
            crate::frame::begun(first);
        }
        self.start_frame();
    }

    /// Frame `frame` as the queue counts it: the capture's number on the
    /// first pass, one no capture or dump list names on later ones.
    fn number(&self, frame: u64) -> u64 {
        if self.pass == self.save_pass { frame } else { u64::from(self.pass) << 32 | frame }
    }

    /// A frame starts: its clock and the host's counters from zero.
    fn start_frame(&mut self) {
        if !self.dry {
            let _ = crate::host::take_frame_times();
        }
        let _ = super::take_submissions();
        self.timing = Timing::new();
    }

    /// Another pass over the frames from `first` on.
    fn begin_pass(&mut self, pass: u32, first: u64, prefix: &[usize]) -> format::Result<()> {
        self.pass = pass;
        watch::pass(pass);
        self.arena = Arena::default();
        crate::queue::set_presented(self.number(first) - 1);
        self.restore_recordings(prefix)?;
        if !self.dry && !prefix.is_empty() {
            println!("pass {pass}: restored {} command-list records from before frame {first}", prefix.len());
        }
        let _ = crate::list::take_counts();
        self.drawn = (crate::draw::drawn(), crate::draw::dispatched());
        self.start_frame();
        Ok(())
    }

    fn restore_recordings(&mut self, prefix: &[usize]) -> format::Result<()> {
        let capture = self.capture;
        let mut pages = HashMap::<u64, Box<[u8]>>::new();
        let mut calls = 0;
        for &i in prefix {
            let start = capture.records[..i].iter().rposition(|record| {
                !matches!(record, Rec::Page(..) | Rec::Zero(_) | Rec::Wait(..))
            }).map_or(0, |previous| previous + 1);
            for (j, record) in capture.records.iter().enumerate().take(i + 1).skip(start) {
                if !self.dry
                    && let Rec::Page(page, _) | Rec::Zero(page) = record
                    && owned(*page * PAGE, PAGE)
                {
                    pages.entry(*page).or_insert_with(|| {
                        // SAFETY: this is a page of the replay's mapped memory.
                        unsafe { std::slice::from_raw_parts((*page * PAGE) as *const u8, PAGE as usize) }.into()
                    });
                }
                self.step(j, record, &mut calls)?;
            }
        }
        // Recording needed the earlier pages, but the next pass starts
        // with the contents left by the previous pass.
        for (page, bytes) in pages {
            self.page(page, Some(&bytes));
        }
        Ok(())
    }

    /// The lists' earlier commands were given: lists without any (made
    /// before the capture was armed) wait for a reset.
    fn preludes_done(&mut self) {
        for (&id, &kind) in &self.kinds {
            if kind == object::LIST && !self.preluded.contains(&id) {
                self.dirty.insert(id);
            }
        }
        let late: usize = self.earlier.values().map(Vec::len).sum();
        if self.in_place.is_empty() {
            println!(
                "{} lists have {late} commands from before the frames (an older capture: played before a list's first use unless that is a reset); {} lists have none",
                self.preluded.len(),
                self.dirty.len()
            );
        } else {
            println!(
                "{} lists' {} commands from before the frames were played where the title made them; {} lists have none",
                self.preluded.len(),
                self.in_place.len(),
                self.dirty.len()
            );
        }
    }

    /// The lists' earlier commands made after at most `calls` calls of the
    /// stream, in the order they were made; pipelines they may draw with
    /// are made first.
    fn play_kept_until(&mut self, calls: u64) -> format::Result<()> {
        let capture = self.capture;
        while let Some(&(at, i)) = self.in_place.get(self.in_place_next) {
            if at > calls {
                break;
            }
            self.in_place_next += 1;
            if !self.pipelines.is_empty() {
                self.make_pipelines();
            }
            watch::step();
            if let Rec::Call(c) = &capture.records[i] {
                let _earlier = super::Earlier::new();
                self.play(i, c)?;
            }
        }
        Ok(())
    }

    /// Before `list`'s first use within the frames: its commands from
    /// before them, unless that use resets it.
    fn first_use(&mut self, list: u32, resets: bool) -> format::Result<()> {
        let Some(calls) = self.earlier.remove(&list) else {
            return Ok(());
        };
        if resets {
            self.earlier_dropped += calls.len() as u64;
            return Ok(());
        }
        let (d, x) = crate::list::take_counts();
        self.counted = (self.counted.0 + d, self.counted.1 + x);
        let capture = self.capture;
        for i in calls {
            watch::step();
            if let Rec::Call(c) = &capture.records[i] {
                let _earlier = super::Earlier::new();
                self.play(i, c)?;
            }
        }
        let (d, x) = crate::list::take_counts();
        self.earlier_counted = (self.earlier_counted.0 + d, self.earlier_counted.1 + x);
        Ok(())
    }

    /// A captured frame was presented.
    fn frame(&mut self, run: Counts) {
        let frame = run.frame;
        let wall = self.timing.started.elapsed();
        if !self.dry {
            let timed = Timed {
                pass: self.pass,
                frame,
                wall: wall.as_micros() as u64,
                pages: self.timing.pages.as_micros() as u64,
                page_count: self.timing.page_count,
                pipelines: self.timing.pipelines.as_micros() as u64,
                host: crate::host::take_frame_times(),
                submissions: super::take_submissions(),
            };
            println!("{}", timed.line());
            for (i, s) in timed.submissions.iter().enumerate() {
                let ms = |d: std::time::Duration| d.as_secs_f64() * 1000.0;
                println!(
                    "  submission {}: {} lists, preparing {:.2} ms, on the GPU {}, copying back {:.2} ms",
                    i + 1,
                    s.lists,
                    ms(s.preparing),
                    s.gpu.map_or_else(|| "(sent ahead)".to_owned(), |g| format!("{:.2} ms", ms(g))),
                    ms(s.back)
                );
            }
            self.timed.push(timed);
        }
        crate::queue::set_presented(self.number(frame));
        let (draws, dispatches) = crate::list::take_counts();
        let (draws, dispatches) = (draws + self.counted.0, dispatches + self.counted.1);
        self.counted = (0, 0);
        let earlier = std::mem::take(&mut self.earlier_counted);
        let drawn = (crate::draw::drawn(), crate::draw::dispatched());
        let (host_draws, host_dispatches) = (drawn.0 - self.drawn.0, drawn.1 - self.drawn.1);
        self.drawn = drawn;
        println!(
            "pass {} frame {frame}: run {} draws {} dispatches ({} and {} on the host); replay {draws} draws {dispatches} dispatches ({host_draws} and {host_dispatches} on the host); {} list calls left out",
            self.pass, run.draws, run.dispatches, run.drawn, run.dispatched, self.skipped_lists
        );
        if self.waits_answered > 0 || super::unanswered() > 0 {
            println!(
                "  waits for memory values so far: {} answered as the run found them, {} recorded answers unused, {} looked at without one",
                self.waits_answered - self.waits_unused,
                self.waits_unused,
                super::unanswered()
            );
        }
        let unwanted = crate::draw::HEAP_TEXTURES_UNWANTED.swap(0, std::sync::atomic::Ordering::Relaxed);
        if unwanted > 0 {
            println!(
                "  {unwanted} slots of placed textures the replay holds nothing of left null (no snapshot, no host copy, no recorded page at their start; VICTORY_REPLAY_WANTED=any: anywhere in their span)"
            );
        }
        let capped = crate::draw::HEAP_TEXTURES_CAPPED.swap(0, std::sync::atomic::Ordering::Relaxed);
        if capped > 0 {
            println!(
                "  {capped} looks at slots whose texture the cap on texture memory refused a host copy; they stay due (VICTORY_REPLAY_KEEP_REFUSED=0: done, null for the replay)"
            );
        }
        if earlier != (0, 0) {
            println!(
                "  and {} draws {} dispatches of lists' commands from before the frames (counted by the run in earlier frames)",
                earlier.0, earlier.1
            );
        }
        self.left_out += self.skipped_lists;
        self.skipped_lists = 0;
        self.frames += 1;
        if !self.dry && self.pass == self.save_pass {
            // The targets were saved by the present (`queue::present`).
            let _saving = watch::phase(watch::SAVING);
            if crate::capture::wanted(frame)
                && let Some(id) = self.presented.take()
            {
                save_frame(frame, self.object(id));
            }
        }
        self.presented = None;
        self.arena = Arena::default();
        self.clock += 1;
        if !self.dry {
            crate::frame::begun(self.clock);
        }
        self.start_frame();
    }
}

/// Reads the presented texture back and saves it as `frame-<n>.png`.
fn save_frame(frame: u64, resource: This) {
    use windows::Win32::Graphics::Direct3D12::{D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATES};
    let (Some(texture), Some(host)) = (crate::resource::host_resource(resource), crate::host::host()) else {
        tracing::warn!(frame, "the presented texture has no host copy; not saved");
        return;
    };
    const COPY_SOURCE: u32 = 0x800;
    let state = crate::resource::host_transition(resource, COPY_SOURCE).map_or(COPY_SOURCE, |(_, before)| before);
    let Ok(list) = host.new_list() else { return };
    let from = D3D12_RESOURCE_STATES(crate::host::legal_state(texture, state) as i32);
    let copy = D3D12_RESOURCE_STATE_COPY_SOURCE;
    // SAFETY: an open list of ours and a live texture.
    let read = unsafe {
        if from != copy {
            list.list.ResourceBarrier(&[crate::host::transition(texture, from, copy)]);
        }
        let read = crate::capture::read_back(&host.device, &list.list, texture);
        if from != copy {
            list.list.ResourceBarrier(&[crate::host::transition(texture, copy, from)]);
        }
        read
    };
    list.close();
    host.execute(&[&list]);
    crate::resource::host_transition(resource, state);
    if let Some((buffer, footprint)) = read {
        crate::capture::save_read_back(frame, &buffer, &footprint);
    }
}

/// `victory replay --inspect a-b [--writes addresses]`: the records `a` to
/// `b` of the capture at `path`, the objects and memory they name, what of
/// their submissions names freed objects or memory no object holds, and
/// what writes or waits for values at `writes` (`inspect.rs`). Needs no GPU
/// and maps nothing at the capture's addresses.
pub fn inspect(path: &Path, records: &str, writes: &[u64]) -> Result<String, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let capture = parse(&bytes).map_err(|e| format!("{}: {e}", path.display()))?;
    let (from, to) = match records.split_once('-') {
        Some((a, b)) => (a.trim().parse::<usize>(), b.trim().parse::<usize>()),
        None => (records.trim().parse::<usize>(), records.trim().parse::<usize>()),
    };
    let (Ok(from), Ok(to)) = (from, to) else {
        return Err(format!("--inspect: {records:?} is not a record range a-b"));
    };
    Ok(inspect::report(&capture, from, to, writes))
}

/// `victory replay`: rebuilds the captured frames at `path` on the host
/// GPU and saves what they present.
pub fn run(path: &Path, options: &Options) -> Result<(), String> {
    use std::os::unix::fs::FileExt;
    let file = std::fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let len = file.metadata().map_err(|e| e.to_string())?.len() as usize;
    // The footer first, read with little memory of our own: what it names
    // is reserved before anything else maps memory.
    let mut reserved = false;
    let mut tail = [0u8; format::TRAILER_LEN];
    if len > format::HEADER_LEN + format::TRAILER_LEN
        && file.read_exact_at(&mut tail, (len - format::TRAILER_LEN) as u64).is_ok()
        && &tail[8..] == format::TRAILER_MAGIC
    {
        let at = u64::from_le_bytes(tail[..8].try_into().expect("8 bytes")) as usize;
        let mut head = [0u8; format::CHUNK_HEADER];
        if at + head.len() <= len && file.read_exact_at(&mut head, at as u64).is_ok() {
            let stored = u32::from_le_bytes(head[6..10].try_into().expect("4 bytes")) as usize;
            let mut chunk = head.to_vec();
            chunk.resize(head.len() + stored.min(format::CHUNK_LIMIT), 0);
            if at + chunk.len() <= len && file.read_exact_at(&mut chunk[head.len()..], (at + head.len()) as u64).is_ok()
                && let Ok(Some(c)) = Chunk::at(&chunk, 0)
                && c.kind == format::FOOTER
                && let Ok(payload) = c.payload(&chunk)
                && let Ok(footer) = Footer::get(&mut Dec::new(&payload))
            {
                reserve_all(&footer.ranges);
                reserved = true;
            }
        }
    }
    // SAFETY: a private read-only mapping of the whole file.
    let mapped = unsafe { libc::mmap(std::ptr::null_mut(), len.max(1), libc::PROT_READ, libc::MAP_PRIVATE, std::os::fd::AsRawFd::as_raw_fd(&file), 0) };
    if mapped == libc::MAP_FAILED {
        return Err(format!("{}: cannot map it", path.display()));
    }
    // SAFETY: mapped above, `len` bytes, for the rest of the process.
    let bytes = unsafe { std::slice::from_raw_parts(mapped.cast::<u8>(), len) };
    let capture = parse(bytes).map_err(|e| format!("{}: {e}", path.display()))?;
    if !capture.complete {
        println!("the capture is incomplete (the run ended before its last frame): replaying what it holds");
    }
    if !reserved {
        reserve_all(&capture.ranges());
    }
    // What the pass over the heap's views may make (`replay::placed_wanted`).
    let placed: HashSet<(u64, [u32; 14])> = if options.no_snapshot {
        HashSet::new()
    } else {
        capture
            .records
            .iter()
            .filter_map(|r| match r {
                Rec::Snapshot(s) => s.placed,
                _ => None,
            })
            .collect()
    };
    let _ = super::WANTED.set(super::Wanted {
        pages: capture
            .records
            .iter()
            .filter_map(|r| match r {
                Rec::Page(p, _) | Rec::CopyPage(p, _) => Some(*p),
                _ => None,
            })
            .collect(),
        unfilled: placed.iter().map(|(at, desc)| (*at, super::unfilled(desc))).collect(),
        placed,
    });
    if !options.no_snapshot {
        let spans = placed_spans(&capture);
        if !spans.is_empty() {
            let (mb, missed) = reserve_more(&spans);
            tracing::info!(textures = spans.len(), mb = mb >> 20, missed_kb = missed >> 10, "replay memory reserved for placed views' textures with snapshots");
        }
    }
    let (_, first, last) = capture.window().ok_or("the capture holds no frames")?;
    // Where PNGs go and which frames, as a run's captures are asked for.
    let out = options
        .out
        .clone()
        .unwrap_or_else(|| path.parent().unwrap_or(Path::new(".")).to_owned());
    let wanted = options.frames.as_deref().map(frame_set).transpose()?;
    let frames = match &wanted {
        Some(set) => set.iter().map(u64::to_string).collect::<Vec<_>>().join(","),
        None => (first..=last).map(|f| f.to_string()).collect::<Vec<_>>().join(","),
    };
    // SAFETY: no other thread exists yet (the host device is made below).
    unsafe {
        // A replay never captures (it would write over its own capture).
        std::env::remove_var("VICTORY_REPLAY_CAPTURE");
        std::env::set_var("VICTORY_CAPTURE", &out);
        std::env::set_var("VICTORY_CAPTURE_FRAMES", &frames);
        if options.targets {
            std::env::set_var("VICTORY_DUMP_TARGETS", "1");
        }
        if options.debug {
            std::env::set_var("VICTORY_D3D12_DRED", "1");
            std::env::set_var("VICTORY_GPU_TIMING", "1");
            let config = std::env::var("VKD3D_CONFIG").unwrap_or_default();
            if !config.split(',').any(|c| c == "breadcrumbs") {
                let config = if config.is_empty() { "breadcrumbs".to_owned() } else { format!("{config},breadcrumbs") };
                std::env::set_var("VKD3D_CONFIG", config);
            }
        }
        // One submitting thread unless asked (`--late`): the relay and
        // submissions sent ahead land shader writes and run held work on
        // threads of their own, so what a recorded page overwrites, and
        // when, changes from run to run.
        if !options.late {
            std::env::set_var("VICTORY_RELAY", "0");
            std::env::set_var("VICTORY_LATE_WAIT", "0");
        }
        // Every pipeline worker at normal priority: nothing else runs.
        if std::env::var_os("VICTORY_PIPELINE_PRIORITY").is_none() {
            std::env::set_var("VICTORY_PIPELINE_PRIORITY", "normal");
        }
    }
    std::fs::create_dir_all(&out).map_err(|e| format!("{}: {e}", out.display()))?;
    crate::resource::use_allocator(allocate, free);
    // Guarded blocks of the replay's memory open on a write, as the run's
    // do: the loader's fault handler takes the write (`watch::take_write`).
    if watched() {
        victory_loader::report_crashes();
        // This thread stores into guarded memory: the handler's stack.
        crate::host::host_thread();
    }
    crate::host::on_failure(failed);
    crate::fence::on_set_event(|_| {});
    crate::host::host().ok_or("no host GPU")?;
    HOST_MADE.store(true, std::sync::atomic::Ordering::SeqCst);
    super::REPLAYING.store(true, std::sync::atomic::Ordering::Relaxed);
    watch::start(capture.records.len());
    let started = std::time::Instant::now();
    super::TIMING.store(true, std::sync::atomic::Ordering::Relaxed);
    let summary = play(&capture, false, wanted.as_ref(), options.repeat, options.save_pass, !options.no_snapshot)?;
    println!(
        "replayed {} frames (of {first} to {last}) in {:.1} s; {} pages not written; {} differences from the capture; {} list calls left out; {} calls on unknown objects left out",
        summary.frames,
        started.elapsed().as_secs_f64(),
        summary.skipped_pages,
        summary.mismatches,
        summary.left_out,
        summary.no_object
    );
    Ok(())
}

/// Whether [`run`] made the host device ([`end`] then stops what uses it).
static HOST_MADE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Ends a replay's process with exit code `code`, after [`run`] returned. The pipeline workers are stopped first (none
/// takes another pipeline; those being made are finished, up to 30 s),
/// the pipeline cache is saved, the card is waited for, and the process
/// ends without its exit handlers, as the title's end does
/// (`lifecycle::end`): a replay that returned from `main` ended with a
/// fault in the host's shader compiler (exit code 139, a segfault in
/// libnvidia-glvkspirv.so) as the driver's exit handlers ran under a
/// worker still compiling a pipeline the host library had started early,
/// and an MMU fault of the card's (Xid 31) as the process went down.
pub fn end(code: i32) -> ! {
    use std::io::Write;
    if HOST_MADE.load(std::sync::atomic::Ordering::SeqCst) {
        let phase = watch::phase(watch::PIPELINES);
        let stopped = crate::pipeline::stop_workers(std::time::Duration::from_secs(30), &mut |busy| {
            watch::step();
            println!("ending: {busy} pipelines still being made");
        });
        drop(phase);
        if !stopped {
            println!("ending with pipelines still being made after 30 s");
        }
        crate::pipeline::save_pipeline_cache();
        // Every replayed submission was waited for; one more, empty, waits
        // for whatever else went to the card.
        if let Some(host) = crate::host::host()
            && let Ok(list) = host.new_list()
        {
            list.close();
            host.execute(&[&list]);
        }
    }
    let _ = std::io::stdout().flush();
    let _ = std::io::stderr().flush();
    // SAFETY: ends the process at once: no exit handlers (the host driver's
    // among them) run while other threads of the driver's may still work.
    unsafe { libc::_exit(code) }
}

/// The frames `list` names (`1298-1300`, or numbers and ranges separated
/// by commas).
fn frame_set(list: &str) -> Result<std::collections::BTreeSet<u64>, String> {
    let mut set = std::collections::BTreeSet::new();
    for part in list.split(',').map(str::trim).filter(|p| !p.is_empty()) {
        let number = |t: &str| t.trim().parse::<u64>().map_err(|_| format!("--frames: {t:?} is not a frame number"));
        match part.split_once('-') {
            Some((a, b)) => {
                let (a, b) = (number(a)?, number(b)?);
                if b < a || b - a > 1 << 20 {
                    return Err(format!("--frames: {part:?} is not a range"));
                }
                set.extend(a..=b);
            }
            None => {
                set.insert(number(part)?);
            }
        }
    }
    if set.is_empty() {
        return Err("--frames names no frames".to_owned());
    }
    Ok(set)
}

/// The median of `values` (sorted here).
fn median(values: &mut [u64]) -> u64 {
    values.sort_unstable();
    values.get(values.len() / 2).copied().unwrap_or(0)
}

/// Each frame's times over the passes after the first (the first made the
/// pipelines), but the one that saved the pictures: median and fastest.
fn summarize(timed: &[Timed], passes: u32, save_pass: u32) {
    let later: Vec<&Timed> = timed.iter().filter(|t| t.pass > 1 && (t.pass != save_pass || passes == 2)).collect();
    let mut frames: Vec<u64> = later.iter().map(|t| t.frame).collect();
    frames.sort_unstable();
    frames.dedup();
    let ms = |us: u64| us as f64 / 1000.0;
    if save_pass > 1 && passes > 2 {
        println!("times over passes 2 to {passes} but {save_pass}, which saved the pictures (median, fastest; ms):");
    } else {
        println!("times over passes 2 to {passes} (median, fastest; ms):");
    }
    for frame in frames {
        let of: Vec<&&Timed> = later.iter().filter(|t| t.frame == frame).collect();
        let column = |f: &dyn Fn(&Timed) -> u64| -> (u64, u64) {
            let mut v: Vec<u64> = of.iter().map(|t| f(t)).collect();
            let fastest = v.iter().copied().min().unwrap_or(0);
            (median(&mut v), fastest)
        };
        let (wall, wall_min) = column(&|t| t.wall);
        let (preparing, _) = column(&|t| t.host[0]);
        let (copies, _) = column(&|t| t.host[1]);
        let (textures, _) = column(&|t| t.host[3]);
        let (gpu, _) = column(&|t| t.host[5]);
        let (back, _) = column(&|t| t.host[6]);
        let (own, _) = column(&|t| t.pages + t.pipelines);
        println!(
            "frame {frame}: {:.1} (fastest {:.1}): preparing {:.1} (copies {:.1}, textures {:.1}), on the GPU {:.1}, copying back {:.1}; the replay's own {:.1}",
            ms(wall),
            ms(wall_min),
            ms(preparing),
            ms(copies),
            ms(textures),
            ms(gpu),
            ms(back),
            ms(own)
        );
        // Submissions by their place in the frame (the same on every pass).
        let n = of.iter().map(|t| t.submissions.len()).max().unwrap_or(0);
        let mut line = String::new();
        for i in 0..n {
            let mut gpu: Vec<u64> = of
                .iter()
                .filter_map(|t| t.submissions.get(i)?.gpu)
                .map(|d| d.as_micros() as u64)
                .collect();
            if gpu.is_empty() {
                line.push_str(" -");
            } else {
                line.push_str(&format!(" {:.2}", ms(median(&mut gpu))));
            }
        }
        if n > 0 {
            println!("  on the GPU by submission ({n}):{line}");
        }
    }
}

struct Summary {
    frames: u64,
    /// Calls on objects the replay does not have.
    no_object: u64,
    skipped_pages: u64,
    mismatches: u64,
    left_out: u64,
}

fn play(
    capture: &Capture<'_>,
    dry: bool,
    wanted: Option<&std::collections::BTreeSet<u64>>,
    passes: u32,
    save_pass: u32,
    snapshots: bool,
) -> Result<Summary, String> {
    let (iid, version) = capture.device.ok_or("the capture has no device")?;
    let mut device = std::ptr::null();
    let hr = crate::device::create(std::ptr::null(), &version, &iid, &mut device);
    if hr != object::S_OK {
        return Err(format!("the device was not made: {hr:#x}"));
    }
    let mut excluded = Spans::default();
    for rec in &capture.records {
        if let Rec::Call(c) = rec {
            for m in &c.made {
                for &(at, len, flags) in &m.spans {
                    if flags & SPAN_VIEW_RECORDS != 0 {
                        excluded.add(at, len);
                    }
                }
            }
        }
    }
    excluded.sort();
    let mut p = Player {
        capture,
        objects: HashMap::from([(DEVICE_ID, device as usize)]),
        kinds: HashMap::from([(DEVICE_ID, object::DEVICE)]),
        pruned: capture.pruned(),
        dirty: HashSet::new(),
        excluded,
        arena: Arena::default(),
        in_window: false,
        presented: None,
        pipelines: Vec::new(),
        bound: capture.bound(),
        counts: Counts::default(),
        drawn: (0, 0),
        skipped_lists: 0,
        left_out: 0,
        skipped_pages: 0,
        mismatches: 0,
        unknown: HashSet::new(),
        frames: 0,
        dry,
        // `VICTORY_REPLAY_LISTS=0`: the lists' earlier commands are left out
        // (lists not reset within the frames are skipped, as with older
        // captures).
        preludes: capture.records.contains(&Rec::ListsDone)
            && std::env::var("VICTORY_REPLAY_LISTS").map_or(true, |v| v != "0"),
        preluded: HashSet::new(),
        earlier: HashMap::new(),
        collecting: None,
        counted: (0, 0),
        earlier_counted: (0, 0),
        earlier_dropped: 0,
        open_lists: HashSet::new(),
        in_place: Vec::new(),
        in_place_next: 0,
        no_object: 0,
        save_pass: 1,
        waits_answered: 0,
        waits_unused: 0,
        pass: 1,
        passes: 1,
        in_span: false,
        continued: HashMap::new(),
        span_start: 0,
        recording_order: 0,
        clock: 0,
        timing: Timing::new(),
        timed: Vec::new(),
        snapshots,
        host_wrote: capture
            .records
            .iter()
            .filter_map(|r| match r {
                Rec::Snapshot(s) if s.flags & format::SNAP_HOST_WROTE != 0 => Some(s.object),
                _ => None,
            })
            .collect(),
        host_widths: capture
            .records
            .iter()
            .filter_map(|r| match r {
                Rec::Snapshot(s) if s.side == format::SIDE_COPY => Some((s.object, s.desc[1])),
                _ => None,
            })
            .collect(),
        restored: Restored::default(),
    };
    // Textures of placed views with a snapshot that holds their contents:
    // made, marked as the host's and put back from the start, so that no
    // upload from title memory a list records before (its memory reads as
    // zeros where the run's was not mapped) goes over them, and so that
    // they have their host copies before the pass over the heap's views
    // makes others (past the cap on texture memory a snapshot found no
    // host copy: 708 in the first replay with every due slot made ready).
    if p.snapshots && !dry {
        for rec in &capture.records {
            if let Rec::Snapshot(s) = rec
                && let Some((address, desc)) = &s.placed
                && s.flags & format::SNAP_HOST_WROTE != 0
                && let Some(this) = crate::resource::texture_at(*address, desc)
            {
                if let Some((_, title)) = crate::resource::texture_memory(this) {
                    crate::resource::replay_mip_drop(this, crate::resource::dropped_mips(&title, s.desc[1]));
                }
                crate::texture::host_written_now(this);
            }
        }
        let placed: Vec<&Snapshot> = capture
            .records
            .iter()
            .filter_map(|rec| match rec {
                Rec::Snapshot(s) if s.placed.is_some() => Some(&**s),
                _ => None,
            })
            .collect();
        p.restore_all(&placed);
    }
    // Captures from 3a6a5dc3 on give each list's earlier commands with
    // where the title made them: played there, among the creations and
    // releases around them, so that they name the objects and descriptor
    // records of that time (later the title frees and reuses them).
    if p.preludes {
        let (mut collecting, mut at) = (false, None);
        for (i, rec) in capture.records.iter().enumerate() {
            match rec {
                Rec::List(_) => collecting = true,
                Rec::ListsDone => collecting = false,
                Rec::At(position) => at = Some(*position),
                Rec::Call(_) if collecting => {
                    if let Some(position) = at.take() {
                        p.in_place.push((position, i));
                    }
                }
                _ => {}
            }
        }
        // Stable: a list's commands keep their order.
        p.in_place.sort_by_key(|&(position, _)| position);
    }
    // The frames asked for: replayed up to the last of them; with more
    // than one pass, from the first of them again.
    let frames = capture.frames();
    let wanted: Vec<&(usize, u64)> = frames.iter().filter(|(_, f)| wanted.is_none_or(|w| w.contains(f))).collect();
    let (Some(&&(_, first_wanted)), Some(&&(end, _))) = (wanted.first(), wanted.last()) else {
        return Err("none of the frames asked for is in the capture".to_owned());
    };
    let span_start = match frames.iter().take_while(|(_, f)| *f < first_wanted).last() {
        Some(&(before, _)) => before + 1,
        None => capture.frames_start(),
    };
    p.passes = passes.max(1);
    p.save_pass = save_pass.clamp(1, p.passes);
    p.pass = 1;
    p.span_start = span_start;
    if p.passes > 1 {
        p.continued = capture.continued_lists(span_start, end).into_iter().map(|id| (id, Vec::new())).collect();
    }
    let mut calls = 0u64;
    for (i, rec) in capture.records.iter().enumerate().take(end + 1) {
        p.in_span = i >= span_start;
        p.step(i, rec, &mut calls).map_err(|e| e.to_string())?;
    }
    let mut recordings: Vec<_> = std::mem::take(&mut p.continued).into_values().flatten().collect();
    recordings.sort_unstable();
    let prefix: Vec<usize> = recordings.into_iter().map(|(_, i)| i).collect();
    for pass in 2..=p.passes {
        // With `VICTORY_GPU_TIMING`: the card's time by command counts the
        // timed passes only (the first one made the pipelines).
        if pass == 2 && !dry {
            crate::copystat::commands_reset();
        }
        p.begin_pass(pass, first_wanted, &prefix).map_err(|e| e.to_string())?;
        for (i, rec) in capture.records.iter().enumerate().take(end + 1).skip(span_start) {
            p.step(i, rec, &mut calls).map_err(|e| e.to_string())?;
        }
    }
    if p.passes > 1 && !dry {
        summarize(&p.timed, p.passes, p.save_pass);
        let timed = p.timed.iter().filter(|t| t.pass > 1).count();
        crate::copystat::commands_report(timed.max(1) as f64);
        crate::copystat::clamps_report(timed.max(1) as f64);
    }
    Ok(Summary {
        frames: p.frames,
        skipped_pages: p.skipped_pages,
        mismatches: p.mismatches,
        left_out: p.left_out + p.skipped_lists,
        no_object: p.no_object,
    })
}

/// `VICTORY_REPLAY_INSPECT=<capture> VICTORY_REPLAY_RECORDS=a-b
/// [VICTORY_REPLAY_WRITES=addresses] cargo test ... -- --ignored inspect`:
/// [`inspect`] from the build sandbox (the capture passed read-only).
#[cfg(test)]
mod inspect_capture {
    #[test]
    #[ignore = "reads a capture named by VICTORY_REPLAY_INSPECT"]
    fn inspect_a_capture() {
        let path = std::env::var_os("VICTORY_REPLAY_INSPECT").expect("VICTORY_REPLAY_INSPECT");
        let records = std::env::var("VICTORY_REPLAY_RECORDS").unwrap_or_else(|_| "0-100".into());
        let writes: Vec<u64> = std::env::var("VICTORY_REPLAY_WRITES")
            .unwrap_or_default()
            .split(',')
            .filter_map(|w| u64::from_str_radix(w.trim().trim_start_matches("0x"), 16).ok())
            .collect();
        let report = super::inspect(std::path::Path::new(&path), &records, &writes).unwrap();
        let out = std::env::var_os("VICTORY_REPLAY_REPORT").expect("VICTORY_REPLAY_REPORT");
        std::fs::write(out, report).unwrap();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spans_leave_out_what_they_cover() {
        let mut s = Spans::default();
        s.add(0x1100, 0x100);
        s.add(0x1800, 0x10);
        s.sort();
        assert_eq!(
            s.outside(0x1000, 0x1000),
            vec![(0x1000, 0x1100), (0x1200, 0x1800), (0x1810, 0x2000)]
        );
        assert_eq!(s.outside(0x3000, 0x1000), vec![(0x3000, 0x4000)]);
        s.add(0x2f00, 0x2000);
        s.sort();
        assert_eq!(s.outside(0x3000, 0x1000), vec![]);
    }

    #[test]
    fn outside_leaves_out_what_is_held() {
        let held = [(0x1000, 0x3000), (0x5000, 0x6000)];
        assert_eq!(outside(&held, (0x0, 0x8000)), vec![(0x0, 0x1000), (0x3000, 0x5000), (0x6000, 0x8000)]);
        assert_eq!(outside(&held, (0x1000, 0x3000)), vec![]);
        assert_eq!(outside(&held, (0x2000, 0x5800)), vec![(0x3000, 0x5000)]);
        assert_eq!(outside(&held, (0x7000, 0x9000)), vec![(0x7000, 0x9000)]);
        assert_eq!(outside(&[], (0x7000, 0x9000)), vec![(0x7000, 0x9000)]);
    }

    #[test]
    fn frame_lists_name_frames() {
        assert_eq!(frame_set("1298-1300").unwrap().into_iter().collect::<Vec<_>>(), vec![1298, 1299, 1300]);
        assert_eq!(frame_set("5, 3-4").unwrap().into_iter().collect::<Vec<_>>(), vec![3, 4, 5]);
        assert!(frame_set("").is_err());
        assert!(frame_set("9-3").is_err());
        assert!(frame_set("x").is_err());
    }

    #[test]
    fn medians_are_the_middle() {
        assert_eq!(median(&mut [5, 1, 3]), 3);
        assert_eq!(median(&mut []), 0);
    }

    #[test]
    fn garbage_is_refused_not_trusted() {
        assert!(parse(b"").is_err());
        assert!(parse(b"VICREPL1\x01\0\0\0").is_ok_and(|c| c.records.is_empty()));
        // A stream naming a method it never named.
        let mut s = format::Enc::default();
        s.u8(format::REC_CALL);
        s.var(7);
        let mut file = format::header_bytes();
        file.extend(format::chunk_header(format::STREAM, 0, s.0.len(), s.0.len(), None));
        file.extend(&s.0);
        assert!(parse(&file).is_err());
        // Random bytes after a good header never panic.
        let mut seed = 0x1234_5678u32;
        for n in 0..200 {
            let mut f = format::header_bytes();
            f.extend(format::chunk_header(format::STREAM, 0, n, n, None));
            for _ in 0..n {
                seed ^= seed << 13;
                seed ^= seed >> 17;
                seed ^= seed << 5;
                f.push(seed as u8);
            }
            let _ = parse(&f);
        }
    }
}

/// A capture made through the recording tables, without a host GPU, read
/// back and replayed (dry: no memory or pipelines).
#[cfg(test)]
mod round_trip {
    use super::*;
    use crate::object::{HRESULT, Iid, S_OK, slot};
    use crate::resource::PAGEABLE_IIDS;

    type Create4 = extern "win64" fn(This, *const u8, *const Iid, *mut This) -> HRESULT;

    fn resource_desc(width: u64) -> [u8; 56] {
        let mut d = [0u8; 56];
        d[0..4].copy_from_slice(&1u32.to_le_bytes()); // buffer
        d[16..24].copy_from_slice(&width.to_le_bytes());
        d[24..28].copy_from_slice(&1u32.to_le_bytes()); // height
        d[28..30].copy_from_slice(&1u16.to_le_bytes()); // depth
        d[30..32].copy_from_slice(&1u16.to_le_bytes()); // mips
        d[36..40].copy_from_slice(&1u32.to_le_bytes()); // samples
        d[44..48].copy_from_slice(&1u32.to_le_bytes()); // row major
        d
    }

    #[test]
    fn a_capture_replays_without_the_title() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("round.vrc");
        // Two captured frames. The first executes a list recorded before
        // the capture and starts a recording that ends in the second.
        let first = crate::queue::presented() + 2;
        super::super::record::arm(&path, first, first + 1, &crate::device::IID, crate::device::CHECKED_VERSION).unwrap();
        let device = crate::device::device();
        let null = std::ptr::null();
        let iid = &PAGEABLE_IIDS[1];
        // A fence, a queue, an allocator and a list.
        let mut fence = null;
        let create_fence = slot::<extern "win64" fn(This, u64, u32, *const Iid, *mut This) -> HRESULT>(device, 0x120);
        assert_eq!(create_fence(device, 5, 0, &crate::fence::FENCE_IIDS[0], &mut fence), S_OK);
        let mut queue = null;
        let queue_desc = [0u8; 16];
        assert_eq!(slot::<Create4>(device, 0x40)(device, queue_desc.as_ptr(), iid, &mut queue), S_OK);
        let mut allocator = null;
        let create_allocator = slot::<extern "win64" fn(This, u32, *const Iid, *mut This) -> HRESULT>(device, 0x48);
        assert_eq!(create_allocator(device, 0, iid, &mut allocator), S_OK);
        let mut list = null;
        type CreateList = extern "win64" fn(This, u32, u32, This, This, *const Iid, *mut This) -> HRESULT;
        assert_eq!(slot::<CreateList>(device, 0x60)(device, 0, 0, allocator, null, iid, &mut list), S_OK);
        // A buffer and a shader-visible view heap with a view of it.
        let mut buffer = null;
        type Committed = extern "win64" fn(This, *const u8, u32, *const u8, u32, *const u8, *const Iid, *mut This) -> HRESULT;
        let heap = [1u8, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
        let desc = resource_desc(8192);
        let made = slot::<Committed>(device, 0xd8)(device, heap.as_ptr(), 0, desc.as_ptr(), 0, null.cast(), iid, &mut buffer);
        assert_eq!(made, S_OK);
        let mut views = null;
        let mut heap_desc = [0u8; 32];
        heap_desc[4..8].copy_from_slice(&16u32.to_le_bytes());
        heap_desc[8..12].copy_from_slice(&1u32.to_le_bytes()); // shader visible
        assert_eq!(slot::<Create4>(device, 0x70)(device, heap_desc.as_ptr(), iid, &mut views), S_OK);
        let start = slot::<extern "win64" fn(This) -> u64>(views, 0x48)(views);
        slot::<extern "win64" fn(This, This, *const u8, u64)>(device, 0x90)(device, buffer, null.cast(), start);
        // Commands before the frame, kept with the list.
        slot::<extern "win64" fn(This, u32, *const This)>(list, 0x100)(list, 1, &views);
        slot::<extern "win64" fn(This, u32, u32, u32, u32)>(list, 0x60)(list, 3, 1, 0, 0);
        assert_eq!(slot::<extern "win64" fn(This) -> HRESULT>(list, 0x48)(list), S_OK);
        // Where the present is depends on the layout another test may have
        // switched to: found by its shim.
        let shim = methods::by_name("queue.present").unwrap().shim;
        // SAFETY: queue tables have 36 slots.
        let table = unsafe { std::slice::from_raw_parts(object::table(queue), 36) };
        let present_at = 8 * table.iter().position(|&f| f == shim).unwrap();
        type Present = extern "win64" fn(This, u32, *const u8, *const u8) -> HRESULT;
        // The frame before: the capture's frames start after it.
        assert_eq!(slot::<Present>(queue, present_at)(queue, 0, null.cast(), null.cast()), S_OK);
        // The frame: a submission, a page of the buffer read, a present.
        slot::<extern "win64" fn(This, u32, *const This)>(queue, 0x50)(queue, 1, &list);
        assert_eq!(slot::<extern "win64" fn(This, This, This) -> HRESULT>(list, 0x50)(list, allocator, null), S_OK);
        slot::<extern "win64" fn(This, u32, u32, u32, u32)>(list, 0x60)(list, 3, 1, 0, 0);
        let (memory, _) = crate::resource::buffer_bytes(buffer).unwrap();
        // SAFETY: the buffer's 8192 bytes.
        unsafe { std::slice::from_raw_parts_mut(memory, 8192) }.fill(0x5a);
        super::super::record::read(memory as u64, 100);
        // A concurrent descriptor copy commits after the wait check and
        // before the present. The wait must still go with the present.
        let device_word = device as u64;
        let present_method = methods::by_name("queue.present").unwrap();
        let present_token = super::super::record::enter(present_method.info).unwrap();
        super::super::record::wait_checked(0x1234_5678, true);
        std::thread::spawn(move || {
            let copy = methods::by_name("device.copy_descriptors_simple").unwrap().info;
            let token = super::super::record::enter(copy).unwrap();
            super::super::record::leave(token, copy, &[device_word, 0, 0, 0, 0], 0);
        }).join().unwrap();
        assert_eq!(slot::<Present>(queue, present_at)(queue, 0, null.cast(), null.cast()), S_OK);
        super::super::record::leave(present_token, present_method.info, &[queue as u64, 0, 0, 0], 0);
        assert_eq!(slot::<extern "win64" fn(This) -> HRESULT>(list, 0x48)(list), S_OK);
        slot::<extern "win64" fn(This, u32, *const This)>(queue, 0x50)(queue, 1, &list);
        // Model an older capture's wait that the descriptor copy flushed.
        super::super::record::wait_checked(0x8765_4321, false);
        let copy = methods::by_name("device.copy_descriptors_simple").unwrap().info;
        let token = super::super::record::enter(copy).unwrap();
        super::super::record::leave(token, copy, &[device_word, 0, 0, 0, 0], 0);
        assert_eq!(slot::<Present>(queue, present_at)(queue, 0, null.cast(), null.cast()), S_OK);
        // The list goes; a release that frees is recorded.
        assert_eq!(slot::<extern "win64" fn(This) -> u32>(list, 0x10)(list), 0);

        let bytes = std::fs::read(&path).unwrap();
        let capture = parse(&bytes).unwrap();
        assert!(capture.complete, "the capture's frame was presented");
        let footer = capture.footer.clone().expect("a footer");
        let mut ranges = Ranges::default();
        for &(a, b) in &footer.ranges {
            ranges.add(a, b - a);
        }
        assert!(ranges.holds(memory as u64, 8192), "the buffer's memory is reserved");
        let names: HashSet<&str> = capture.methods.values().map(|method| method.name.as_str()).collect();
        for name in ["device.create_fence", "device.create_queue", "device.create_list",
            "device.create_committed_resource", "device.create_descriptor_heap", "device.create_srv",
            "list.heaps", "list.draw", "list.close", "queue.execute", "queue.present"]
        {
            assert!(names.contains(name), "{name} in {names:?}");
        }
        let page = memory as u64 / PAGE;
        let found = capture.records.iter().find_map(|r| match r {
            Rec::Page(p, h) if *p == page => Some(*h),
            _ => None,
        });
        let hash = found.expect("the page read is recorded");
        assert_eq!(capture.blob(&hash, PAGE as usize).unwrap().as_ref(), &[0x5a; PAGE as usize][..]);
        let frames: Vec<Counts> = capture.records.iter().filter_map(|r| match r {
            Rec::Frame(c) => Some(*c),
            _ => None,
        }).collect();
        assert_eq!(frames.len(), 2);
        assert_eq!(frames[0].draws, 1, "only the draw after the reset is in the frame");
        assert_eq!(frames[1].draws, 0, "the list's draw was recorded in the previous frame");
        // The list's commands from before the frame come first, then the
        // frame's submission.
        let list_id = capture.records.iter().find_map(|r| match r {
            Rec::List(id) => Some(*id),
            _ => None,
        });
        let at = |name: &str| {
            capture.records.iter().position(|r| matches!(r, Rec::Call(c) if capture.name(c) == name))
        };
        let (list_at, done_at) = (
            capture.records.iter().position(|r| matches!(r, Rec::List(_))).unwrap(),
            capture.records.iter().position(|r| *r == Rec::ListsDone).unwrap(),
        );
        assert!(list_id.is_some());
        assert!(capture.records.iter().any(|r| matches!(r, Rec::At(_))), "kept commands say where they were made");
        let draw_at = at("list.draw").unwrap();
        assert!(list_at < draw_at && draw_at < done_at && done_at < at("queue.execute").unwrap());
        // The heap names its objects by id, and the list's release is last.
        assert!(capture.records.iter().any(|r| matches!(r, Rec::Call(c) if c.args.len() == 3
            && matches!(&c.args[2], Arg::Node(n) if node_ids(n).len() == 1))));

        let wait_at = capture.records.iter().position(|r| *r == Rec::Wait(0x1234_5678, true)).unwrap();
        assert!(at("device.copy_descriptors_simple").unwrap() < wait_at);
        assert_eq!(wait_at + 1, at("queue.present").unwrap(), "the wait stays with the call that checked it");
        let old_address = 0x8765_4321;
        let old_wait = capture.records.iter().position(|r| *r == Rec::Wait(old_address, false)).unwrap();
        let policy_at = |index| {
            let Rec::Call(c) = &capture.records[index] else { panic!("expected a call at {index}") };
            capture.methods[&c.method].waits
        };
        let copy = policy_at(old_wait + 1);
        let present = policy_at(old_wait + 2);
        assert_eq!(copy, WaitPolicy::Carry);
        assert_eq!(present, WaitPolicy::Check);
        super::super::answer(old_address, false);
        copy.begin();
        assert_eq!(super::super::recorded_wait(old_address), None, "a copy does not check waits");
        assert_eq!(copy.finish(), 0, "the copy preserves the queued answer");
        present.begin();
        assert_eq!(super::super::recorded_wait(old_address), Some(false));
        assert_eq!(present.finish(), 0);
        let summary = play(&capture, true, None, 1, 1, true).unwrap();
        assert_eq!(summary.frames, 2);
        assert_eq!(summary.mismatches, 0);
        assert_eq!(summary.left_out, 0, "the list's earlier commands were replayed");
        // Three passes over the frame: the objects it names are still
        // there on the later ones.
        let summary = play(&capture, true, Some(&std::collections::BTreeSet::from([first])), 3, 3, true).unwrap();
        assert_eq!(summary.frames, 3);
        assert_eq!(summary.mismatches, 0);
        // The later frame starts with a close for a list that was still
        // recording at that boundary. Pass 2 must rebuild the recording.
        let frame_indices = capture.frames();
        let (start, end) = (frame_indices[0].0 + 1, frame_indices[1].0);
        assert_eq!(capture.continued_lists(start, end), HashSet::from([list_id.unwrap()]));
        let summary = play(&capture, true, Some(&std::collections::BTreeSet::from([first + 1])), 3, 1, true).unwrap();
        assert_eq!(summary.frames, 4);
        assert_eq!(summary.mismatches, 0);
        assert_eq!(summary.left_out, 0);
        assert!(play(&capture, true, Some(&std::collections::BTreeSet::from([first + 5])), 1, 1, true).is_err());
        for o in [fence, queue, allocator, buffer, views] {
            slot::<extern "win64" fn(This) -> u32>(o, 0x10)(o);
        }
    }
}



