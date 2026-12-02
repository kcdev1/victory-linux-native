//! Host texture memory: what is live in VRAM, by where the title's texture
//! came from and what the host does with it, and a cap on it.
//!
//! The console shares one memory between CPU and GPU; here every title
//! texture has a copy in VRAM beside its title memory. The title passes
//! 7.9 GB of copies a second into loading, and a full 12 GB card
//! took the whole machine down (the driver's own paging failed), so the
//! copies are counted and, with `VICTORY_VRAM_CAP_MIB`, capped: past the
//! cap a texture the host only reads gets no copy (its views are null,
//! draws sample zeros) instead of the driver running out. Host copies are
//! made on first use and let go when idle (`crate::resource::let_go_idle`):
//! a texture refused at the cap is asked for again at its next use.
//! Colour twins of depth textures are counted as unordered textures.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// Where the title's texture lives.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Origin {
    /// Its own memory (a committed resource).
    Committed,
    /// A range of a title heap.
    Placed,
    /// Memory the title mapped itself (streamed and interface textures).
    Address,
    /// Ours: the colour twin of a depth texture shaders write.
    Twin,
}

/// What the host does with the copy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Use {
    /// Only sampled: title memory holds its texels, so the copy can be
    /// dropped and made again.
    ReadOnly,
    Target,
    Depth,
    Unordered,
}

impl Use {
    /// From a host resource description's flags.
    pub(crate) fn of(flags: u32) -> Use {
        const TARGET: u32 = 1;
        const DEPTH: u32 = 2;
        const UNORDERED: u32 = 4;
        if flags & DEPTH != 0 {
            Use::Depth
        } else if flags & TARGET != 0 {
            Use::Target
        } else if flags & UNORDERED != 0 {
            Use::Unordered
        } else {
            Use::ReadOnly
        }
    }
}

const ORIGINS: [(Origin, &str); 4] = [
    (Origin::Committed, "committed"),
    (Origin::Placed, "placed"),
    (Origin::Address, "streamed"),
    (Origin::Twin, "twin"),
];
const USES: [(Use, &str); 4] = [
    (Use::ReadOnly, "read-only"),
    (Use::Target, "target"),
    (Use::Depth, "depth"),
    (Use::Unordered, "unordered"),
];

/// Textures the host writes are let past the cap by this much: a missing
/// target loses every draw into it, a missing read-only texture one input.
const WRITTEN_MARGIN: u64 = 1 << 30;

/// The live copies' bytes and counts, per origin and use.
pub(crate) struct Ledger {
    bytes: [[AtomicU64; 4]; 4],
    count: [[AtomicU64; 4]; 4],
    live: AtomicU64,
    peak: AtomicU64,
    made: AtomicU64,
    freed: AtomicU64,
    refused: AtomicU64,
    refused_bytes: AtomicU64,
    /// Live copies something has used since they were made (a view, a
    /// copy, an upload, a transition), and their bytes. The console makes
    /// a resource object for free, so a title may make many it never
    /// draws with; here each costs its VRAM at once.
    used: AtomicU64,
    used_bytes: AtomicU64,
    /// Textures without a copy (refused) that something then asked the
    /// copy of, and their title bytes: what the cap really cost.
    starved: AtomicU64,
    starved_bytes: AtomicU64,
}

impl Ledger {
    pub(crate) const fn new() -> Ledger {
        Ledger {
            bytes: [const { [const { AtomicU64::new(0) }; 4] }; 4],
            count: [const { [const { AtomicU64::new(0) }; 4] }; 4],
            live: AtomicU64::new(0),
            peak: AtomicU64::new(0),
            made: AtomicU64::new(0),
            freed: AtomicU64::new(0),
            refused: AtomicU64::new(0),
            refused_bytes: AtomicU64::new(0),
            used: AtomicU64::new(0),
            used_bytes: AtomicU64::new(0),
            starved: AtomicU64::new(0),
            starved_bytes: AtomicU64::new(0),
        }
    }

    /// Whether a copy of `bytes` may be made under `cap` (bytes; `None`
    /// is no cap). A refusal is counted.
    pub(crate) fn admit(&self, bytes: u64, usage: Use, cap: Option<u64>) -> bool {
        if self.fits(bytes, usage, cap) {
            return true;
        }
        self.refused.fetch_add(1, Relaxed);
        self.refused_bytes.fetch_add(bytes, Relaxed);
        false
    }

    /// [`Ledger::admit`]'s answer, nothing counted.
    fn fits(&self, bytes: u64, usage: Use, cap: Option<u64>) -> bool {
        let Some(cap) = cap else { return true };
        let limit = if usage == Use::ReadOnly {
            cap
        } else {
            cap.saturating_add(WRITTEN_MARGIN)
        };
        self.live.load(Relaxed).saturating_add(bytes) <= limit
    }

    /// The bytes of the live copies the host writes (targets, depth,
    /// unordered access; every origin).
    fn written(&self) -> u64 {
        let written = [Use::Target, Use::Depth, Use::Unordered];
        self.bytes.iter().flat_map(|origin| written.map(|usage| origin[usage as usize].load(Relaxed))).sum()
    }

    /// Counts a copy made; whether the live total crossed a `step`.
    fn add(&self, bytes: u64, origin: Origin, usage: Use, step: u64) -> bool {
        self.bytes[origin as usize][usage as usize].fetch_add(bytes, Relaxed);
        self.count[origin as usize][usage as usize].fetch_add(1, Relaxed);
        self.made.fetch_add(1, Relaxed);
        let before = self.live.fetch_add(bytes, Relaxed);
        self.peak.fetch_max(before + bytes, Relaxed);
        before / step != (before + bytes) / step
    }

    /// Counts a copy freed; whether the live total crossed a `step`.
    fn sub(&self, bytes: u64, origin: Origin, usage: Use, step: u64) -> bool {
        self.bytes[origin as usize][usage as usize].fetch_sub(bytes, Relaxed);
        self.count[origin as usize][usage as usize].fetch_sub(1, Relaxed);
        self.freed.fetch_add(1, Relaxed);
        let before = self.live.fetch_sub(bytes, Relaxed);
        before / step != before.saturating_sub(bytes) / step
    }

    #[cfg(test)]
    pub(crate) fn live(&self) -> u64 {
        self.live.load(Relaxed)
    }

    /// One line: the totals, then each origin and use that has copies, in
    /// MiB (count).
    pub(crate) fn summary(&self) -> String {
        use std::fmt::Write;
        let mb = |a: &AtomicU64| a.load(Relaxed) >> 20;
        let mut line = format!(
            "{} MiB live (peak {}), {} MiB of it used since made ({} copies), {} made, {} freed, \
             {} refused ({} MiB), {} without a copy asked for ({} MiB)",
            mb(&self.live),
            mb(&self.peak),
            mb(&self.used_bytes),
            self.used.load(Relaxed),
            self.made.load(Relaxed),
            self.freed.load(Relaxed),
            self.refused.load(Relaxed),
            mb(&self.refused_bytes),
            self.starved.load(Relaxed),
            mb(&self.starved_bytes),
        );
        for (origin, origin_name) in ORIGINS {
            for (usage, use_name) in USES {
                let count = self.count[origin as usize][usage as usize].load(Relaxed);
                if count != 0 {
                    let bytes = &self.bytes[origin as usize][usage as usize];
                    // Writing to a String does not fail.
                    let _ = write!(line, "; {origin_name} {use_name} {} ({count})", mb(bytes));
                }
            }
        }
        line
    }
}

static LEDGER: Ledger = Ledger::new();

/// The live total is logged each time it crosses this much.
const STEP: u64 = 256 << 20;

/// `VICTORY_VRAM_CAP_MIB`: the most host texture memory to have live, in
/// bytes. The launcher sets it from what the card has free.
fn cap() -> Option<u64> {
    static CAP: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *CAP.get_or_init(|| {
        let cap = std::env::var("VICTORY_VRAM_CAP_MIB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .filter(|&mb| mb != 0)
            .map(|mb| mb << 20);
        if let Some(cap) = cap {
            tracing::info!(cap_mb = cap >> 20, "host texture memory is capped");
        }
        cap
    })
}

/// The cap and the live total, in bytes, if there is a cap: on Linux the
/// only budget there is (no DXGI adapter to ask, `crate::host`'s
/// `video_memory`). The live total counts the copies of title memory in
/// the card's memory too (`crate::shadow::card_bytes`), or [`reserve`] for
/// them if that is more: what asks for the budget (the texture queue's
/// `resource::room`, its mip drops, the idle let-go) sees the room kept
/// for copies as taken.
pub(crate) fn capped() -> Option<(u64, u64)> {
    let rest = if cap_all() { DRIVER[1].load(Relaxed) } else { 0 };
    cap().map(|cap| (cap, LEDGER.live.load(Relaxed) + copies_share(reserve(), crate::shadow::card_bytes()) + rest))
}

/// The card's memory, in bytes, kept under the cap for copies of title
/// memory in the card's memory (`crate::shadow::card_for`,
/// `window_card_for`) ahead of host textures: the copies' own limits
/// (`VICTORY_CARD_BUFFERS_MB`, `VICTORY_CARD_WINDOWS_MB`) and their hashes,
/// unless `VICTORY_CARD_RESERVE_MB` says another size;
/// `VICTORY_CARD_RESERVE=0` keeps none, as before. Only with copies in the
/// card's memory on (`crate::shadow::cards`) and on Linux, where the cap is
/// the budget; Windows keeps the system's budget and none.
///
/// Why: the copies were to be made while the world loads, before the
/// textures fill the card, and they took room only while a fifth of the
/// budget was free. Since textures picked by index are uploaded while the
/// world loads (fxceless c96b4f2b: the decoration bake samples them once),
/// textures held 4.9-5.6 GB of a 6 GB cap when the world's big buffers were
/// made, and 194-402 MB of copies were made where the line before had
/// about 1 GB; draws then read their vertices, indices and constants over
/// the bus (live frames some 260 ms on the card against 130 in replays,
/// which have the copies).
///
/// The cost: textures get the reserve less, about 1.5 GB with the
/// launcher's limits, and more of them wait or are refused at the cap
/// (missing textures). The line before ran 3.9 GB of textures with no
/// refusal; this one asks about 5.5 GB. What the textures and the copies
/// hold together stays under the cap as before.
///
/// At most a third of the cap ([`reserve_within`]), the size given or not:
/// the launcher sets the cap from what the card has free (down to
/// 1,024 MiB when other programs hold the card), and a fixed reserve would
/// then leave textures little or nothing. Without the reserve the copies
/// stopped at four fifths of the cap, so textures kept a fifth.
pub(crate) fn reserve() -> u64 {
    static RESERVE: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *RESERVE.get_or_init(|| {
        if cfg!(windows) || !crate::shadow::cards() || std::env::var_os("VICTORY_CARD_RESERVE").is_some_and(|v| v == "0") {
            return 0;
        }
        let wanted = std::env::var("VICTORY_CARD_RESERVE_MB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .map_or_else(|| reserve_for(crate::shadow::card_most()), |mb| mb << 20);
        let Some(cap) = cap() else {
            return wanted;
        };
        let reserve = reserve_within(cap, wanted);
        if reserve != 0 {
            tracing::info!(
                reserve_mb = reserve >> 20,
                wanted_mb = wanted >> 20,
                cap_mb = cap >> 20,
                "card memory kept for copies of title memory ahead of host textures, at most a third of the cap (VICTORY_CARD_RESERVE=0: none)"
            );
        }
        reserve
    })
}

/// The reserve kept of `cap` when `wanted` bytes are asked: at most a third
/// of the cap, so textures keep two thirds of it however small the cap is.
/// At the launcher's usual cap (5.9-6.2 GB) a third is about 2 GB, more
/// than the default 1.5 GB, which is then kept whole. Pure, for testing.
fn reserve_within(cap: u64, wanted: u64) -> u64 {
    wanted.min(cap / 3)
}

/// The reserve for copies whose limits sum to `most` bytes: with their
/// hashes (16 bytes a 64 KiB piece, under a thousandth), rounded up.
fn reserve_for(most: u64) -> u64 {
    most + most / 1024
}

/// What of the cap textures leave to copies: the copies' bytes `held`, or
/// the `reserve` if that is more.
fn copies_share(reserve: u64, held: u64) -> u64 {
    reserve.max(held)
}

/// Whether a copy of title memory of `size` bytes may go to the card's
/// memory with [`reserve`] kept for copies; `None` without a reserve or a
/// cap (the caller then asks the budget as before). See [`copy_fits`].
pub(crate) fn copy_room(size: u64) -> Option<bool> {
    let reserve = reserve();
    let cap = cap().filter(|_| reserve != 0)?;
    let rest = if cap_all() { DRIVER[1].load(Relaxed) } else { 0 };
    Some(copy_fits(cap, LEDGER.live.load(Relaxed) + rest, crate::shadow::card_bytes(), reserve, size))
}

/// Whether a copy of `size` bytes fits with `others` bytes (host textures,
/// and with `VICTORY_VRAM_CAP_ALL` the driver's rest) and `held` bytes of
/// copies under `cap`, `reserve` bytes of it kept for copies: inside the
/// reserve while everything stays under the cap (textures were held to the
/// cap less the reserve, [`texture_cap`]); past it as before the reserve,
/// while a fifth of the cap stays free. Pure, for testing.
fn copy_fits(cap: u64, others: u64, held: u64, reserve: u64, size: u64) -> bool {
    if held + size <= reserve {
        others + held + size <= cap
    } else {
        others + copies_share(reserve, held) + size <= cap / 10 * 8
    }
}

/// What the card's driver says this process holds in VRAM, and of it what
/// the ledger and the copies of title memory do not account for (vkd3d-
/// proton's own memory, pipelines, descriptor heaps, our buffers and
/// scratch), in bytes, at the last [`sample_driver`]; 0 until then.
static DRIVER: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Whether [`cap`] covers everything this process holds in VRAM, not only
/// host textures and copies of title memory (`VICTORY_VRAM_CAP_ALL=1`; off
/// by default): textures then get the cap less the copies and less
/// [`DRIVER`]'s rest. For a launcher that sets the cap to what the card has
/// free less a margin, with no reserve of its own for the rest.
fn cap_all() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_VRAM_CAP_ALL").is_some_and(|v| v == "1"))
}

/// Asks the card's driver what this process holds in VRAM (NVIDIA's
/// management library, on Linux; nothing elsewhere) and keeps it for
/// [`driver_line`] and, with [`cap_all`], for the cap. By process id if
/// the driver lists ours; in a sandbox with its own process ids it does
/// not, and then the card's use less the use before the title
/// (`VICTORY_VRAM_BASE_MIB`, which the launcher knows, else the card's use
/// at the first asking, at device creation) stands for ours.
/// shortcut: the first NVIDIA card only.
pub(crate) fn sample_driver() {
    #[cfg(not(windows))]
    if let Some(ours) = nvml::ours() {
        let accounted = LEDGER.live.load(Relaxed) + crate::shadow::card_bytes();
        DRIVER[0].store(ours, Relaxed);
        DRIVER[1].store(ours.saturating_sub(accounted), Relaxed);
    }
}

/// The VRAM line's split, if the driver was asked ([`sample_driver`]).
pub(crate) fn driver_line() -> Option<String> {
    let ours = DRIVER[0].load(Relaxed);
    (ours != 0).then(|| {
        let [dropped, saved] = [0, 1].map(|i| crate::resource::MIPS_DROPPED[i].load(Relaxed));
        format!(
            "VRAM of ours by the driver: {} MiB; host textures {} MiB, copies of title memory on the card {} MiB, \
             the rest (vkd3d-proton, pipelines, descriptor heaps, our buffers) {} MiB; the cap {} MiB ({}); \
             host copies made without their top mip so far: {dropped} (about {} MiB less than whole)",
            ours >> 20,
            LEDGER.live.load(Relaxed) >> 20,
            crate::shadow::card_bytes() >> 20,
            DRIVER[1].load(Relaxed) >> 20,
            cap().map_or(0, |c| c >> 20),
            if cap_all() { "for all of it" } else { "for textures and copies" },
            saved >> 20,
        )
    })
}

/// NVIDIA's management library, opened at run time.
#[cfg(not(windows))]
mod nvml {
    use std::ffi::c_void;
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

    #[repr(C)]
    #[derive(Default, Clone, Copy)]
    struct Memory {
        total: u64,
        free: u64,
        used: u64,
    }

    /// `nvmlProcessInfo_t` (version 2 and 3 of the call).
    #[repr(C)]
    #[derive(Default, Clone, Copy)]
    struct Process {
        pid: u32,
        used: u64,
        gpu_instance: u32,
        compute_instance: u32,
    }

    struct Lib {
        device: *mut c_void,
        memory: unsafe extern "C" fn(*mut c_void, *mut Memory) -> i32,
        processes: Option<unsafe extern "C" fn(*mut c_void, *mut u32, *mut Process) -> i32>,
    }

    // SAFETY: the library's calls are thread-safe; the device handle is
    // a plain value.
    unsafe impl Send for Lib {}
    // SAFETY: as above.
    unsafe impl Sync for Lib {}

    fn lib() -> Option<&'static Lib> {
        static LIB: std::sync::OnceLock<Option<Lib>> = std::sync::OnceLock::new();
        LIB.get_or_init(|| {
            // SAFETY: the system's library, by its soname; symbols cast to
            // their documented signatures.
            unsafe {
                let h = libc::dlopen(c"libnvidia-ml.so.1".as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL);
                if h.is_null() {
                    return None;
                }
                let sym = |name: &std::ffi::CStr| {
                    let p = libc::dlsym(h, name.as_ptr());
                    (!p.is_null()).then_some(p)
                };
                let init: unsafe extern "C" fn() -> i32 = std::mem::transmute(sym(c"nvmlInit_v2")?);
                let by_index: unsafe extern "C" fn(u32, *mut *mut c_void) -> i32 =
                    std::mem::transmute(sym(c"nvmlDeviceGetHandleByIndex_v2")?);
                let memory = std::mem::transmute::<*mut c_void, unsafe extern "C" fn(*mut c_void, *mut Memory) -> i32>(
                    sym(c"nvmlDeviceGetMemoryInfo")?,
                );
                let processes = sym(c"nvmlDeviceGetGraphicsRunningProcesses_v3")
                    .or_else(|| sym(c"nvmlDeviceGetGraphicsRunningProcesses_v2"))
                    .map(|p| std::mem::transmute::<*mut c_void, unsafe extern "C" fn(*mut c_void, *mut u32, *mut Process) -> i32>(p));
                if init() != 0 {
                    return None;
                }
                let mut device = std::ptr::null_mut();
                if by_index(0, &mut device) != 0 {
                    return None;
                }
                Some(Lib { device, memory, processes })
            }
        })
        .as_ref()
    }

    /// Whether this process's ids are the system's (no process namespace of
    /// a sandbox: /proc/self/status names one id), as the driver lists them.
    fn own_pids() -> bool {
        static OWN: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *OWN.get_or_init(|| {
            std::fs::read_to_string("/proc/self/status").is_ok_and(|status| {
                status
                    .lines()
                    .find_map(|l| l.strip_prefix("NSpid:"))
                    .is_some_and(|ids| ids.split_whitespace().count() == 1)
            })
        })
    }

    /// The card's use before the title, in bytes (see `super::sample_driver`).
    static BASE: AtomicU64 = AtomicU64::new(u64::MAX);

    /// Asks once at device creation, for the base.
    pub(crate) fn first() {
        let _ = ours();
    }

    /// What this process holds in VRAM, in bytes.
    pub(crate) fn ours() -> Option<u64> {
        let lib = lib()?;
        let mut memory = Memory::default();
        // SAFETY: the library's own handle; an out structure of ours.
        if unsafe { (lib.memory)(lib.device, &mut memory) } != 0 {
            return None;
        }
        if BASE.load(Relaxed) == u64::MAX {
            let base = std::env::var("VICTORY_VRAM_BASE_MIB")
                .ok()
                .and_then(|v| v.trim().parse::<u64>().ok())
                .map_or(memory.used, |mb| mb << 20);
            let _ = BASE.compare_exchange(u64::MAX, base, Relaxed, Relaxed);
        }
        if let Some(processes) = lib.processes {
            let mut list = [Process::default(); 64];
            let mut count = list.len() as u32;
            // SAFETY: room for `count` entries.
            let asked = unsafe { processes(lib.device, &mut count, list.as_mut_ptr()) };
            // SAFETY: a plain call.
            let pid = unsafe { libc::getpid() } as u32;
            if asked == 0
                && own_pids()
                && let Some(p) = list[..count.min(64) as usize].iter().find(|p| p.pid == pid)
                && p.used != u64::MAX
            {
                return Some(p.used);
            }
        }
        Some(memory.used.saturating_sub(BASE.load(Relaxed)))
    }
}

/// [`nvml`]'s first asking, at device creation (the base of the card's
/// use when the process ids do not match).
pub(crate) fn driver_first() {
    #[cfg(not(windows))]
    nvml::first();
}

/// The cap textures have: [`cap`] less what copies of title memory hold of
/// the card's memory. The launcher sets the cap from what the card has
/// free, and the copies (`VICTORY_CARD_BUFFERS`, `VICTORY_CARD_WINDOWS_MB`)
/// came on top of it: cardC (2026-11-24) had textures at their 6,085 MiB
/// cap and 1,011 MB of copies, and the card at 11,130 MiB when the
/// watchdog stopped it. With a [`reserve`] for the copies, the cap less the
/// reserve while the copies hold less.
fn texture_cap() -> Option<u64> {
    let rest = if cap_all() { DRIVER[1].load(Relaxed) } else { 0 };
    cap().map(|cap| texture_cap_of(cap, copies_share(reserve(), crate::shadow::card_bytes()), rest))
}

/// [`texture_cap`] from the cap, the copies' share and the rest. Pure, for
/// testing.
fn texture_cap_of(cap: u64, copies: u64, rest: u64) -> u64 {
    cap.saturating_sub(copies).saturating_sub(rest)
}

/// Whether a host copy of `bytes` may be made (see [`Ledger::admit`]);
/// refusals are logged, ever more rarely.
pub(crate) fn admit(bytes: u64, usage: Use, desc: &dyn std::fmt::Debug) -> bool {
    let textures = texture_cap();
    // `VICTORY_ROOM_MARGIN_MB` (`crate::guards`; unset, no margin and the
    // cap as it is): a read-only copy stops that much under its cap.
    let margin = if usage == Use::ReadOnly { cap().map_or(0, crate::guards::margin_of) } else { 0 };
    if LEDGER.admit(bytes, usage, lowered_cap(textures, margin)) {
        return true;
    }
    if margin != 0 && LEDGER.fits(bytes, usage, textures) {
        crate::guards::margin_refused(bytes);
    }
    let n = LEDGER.refused.load(Relaxed);
    if n.is_power_of_two() {
        tracing::warn!(
            n,
            mb = bytes >> 20,
            ?usage,
            ?desc,
            "host texture memory is at its cap: no host copy ({})",
            LEDGER.summary()
        );
    }
    false
}

/// The cap read-only copies have with `margin` bytes kept free under it.
/// Pure, for testing: the cap itself without a margin, never more.
fn lowered_cap(cap: Option<u64>, margin: u64) -> Option<u64> {
    cap.map(|cap| cap.saturating_sub(margin))
}

/// The bytes of the live host textures the host writes: what
/// `VICTORY_TARGET_RESERVE_MB` (`crate::guards`) keeps room for ahead of
/// their making.
pub(crate) fn written() -> u64 {
    LEDGER.written()
}

/// The title memory (start, end, host-written) of each live copy of a
/// texture the title placed at an address. The console lets textures
/// share memory at no cost (transient targets do); each has its own VRAM
/// here, so how much they overlap says what sharing host memory would save.
static SPANS: std::sync::Mutex<Vec<(u64, u64, bool)>> = std::sync::Mutex::new(Vec::new());

/// The bytes the ranges cover, and their lengths' sum.
fn covered(mut ranges: Vec<(u64, u64)>) -> (u64, u64) {
    ranges.sort_unstable();
    let (mut union, mut sum, mut reach) = (0, 0, 0);
    for (start, end) in ranges {
        sum += end - start;
        union += end.saturating_sub(start.max(reach));
        reach = reach.max(end);
    }
    (union, sum)
}

/// One line: the title memory the streamed copies span against its sum,
/// for all of them and for those the host writes.
fn spans_line() -> String {
    let spans = SPANS.lock().unwrap_or_else(|e| e.into_inner());
    let all = covered(spans.iter().map(|&(s, e, _)| (s, e)).collect());
    let written = covered(spans.iter().filter(|s| s.2).map(|&(s, e, _)| (s, e)).collect());
    format!(
        "title memory of streamed copies: {} MiB spanned of {} summed; written ones {} of {}",
        all.0 >> 20,
        all.1 >> 20,
        written.0 >> 20,
        written.1 >> 20
    )
}

fn log_summary() {
    tracing::info!("host textures: {}; {}", LEDGER.summary(), spans_line());
}

/// The line again when something changed and 10 seconds have passed (the
/// 256 MiB steps say nothing while the total stands still).
fn log_now_and_then() {
    static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    static NEXT: AtomicU64 = AtomicU64::new(10);
    let now = START.get_or_init(std::time::Instant::now).elapsed().as_secs();
    let next = NEXT.load(Relaxed);
    if now >= next && NEXT.compare_exchange(next, now + 10, Relaxed, Relaxed).is_ok() {
        log_summary();
    }
}

/// Something asked for the host copy of a texture that has none, for the
/// first time; `bytes` is its size in title memory.
pub(crate) fn starved(bytes: u64) {
    LEDGER.starved.fetch_add(1, Relaxed);
    LEDGER.starved_bytes.fetch_add(bytes, Relaxed);
    log_now_and_then();
}

/// A live host copy's entry in the ledger, taken out when dropped.
pub(crate) struct Counted {
    bytes: u64,
    origin: Origin,
    usage: Use,
    span: Option<(u64, u64)>,
    used: std::sync::atomic::AtomicBool,
}

impl Counted {
    /// Something uses the copy (see [`Ledger::used`]).
    pub(crate) fn touch(&self) {
        if !self.used.swap(true, Relaxed) {
            LEDGER.used.fetch_add(1, Relaxed);
            LEDGER.used_bytes.fetch_add(self.bytes, Relaxed);
            log_now_and_then();
        }
    }

    /// `span` is the texture's title memory (start, end) when the title
    /// placed it at an address.
    pub(crate) fn new(bytes: u64, origin: Origin, usage: Use, span: Option<(u64, u64)>) -> Counted {
        if let Some((start, end)) = span {
            let mut spans = SPANS.lock().unwrap_or_else(|e| e.into_inner());
            spans.push((start, end, usage != Use::ReadOnly));
        }
        if LEDGER.add(bytes, origin, usage, STEP) {
            log_summary();
        }
        Counted {
            bytes,
            origin,
            usage,
            span,
            used: std::sync::atomic::AtomicBool::new(false),
        }
    }
}

impl Drop for Counted {
    fn drop(&mut self) {
        if *self.used.get_mut() {
            LEDGER.used.fetch_sub(1, Relaxed);
            LEDGER.used_bytes.fetch_sub(self.bytes, Relaxed);
        }
        if let Some((start, end)) = self.span {
            let mut spans = SPANS.lock().unwrap_or_else(|e| e.into_inner());
            let entry = (start, end, self.usage != Use::ReadOnly);
            if let Some(at) = spans.iter().position(|&s| s == entry) {
                spans.swap_remove(at);
            }
        }
        // Counted if this drop waited `VICTORY_RETIRE_LAG`.
        crate::guards::late(self.bytes);
        if LEDGER.sub(self.bytes, self.origin, self.usage, STEP) {
            log_summary();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MB: u64 = 1 << 20;

    #[test]
    fn uses_come_from_host_flags() {
        assert_eq!(Use::of(0), Use::ReadOnly);
        assert_eq!(Use::of(8), Use::ReadOnly);
        assert_eq!(Use::of(1), Use::Target);
        assert_eq!(Use::of(5), Use::Target);
        assert_eq!(Use::of(2), Use::Depth);
        assert_eq!(Use::of(4), Use::Unordered);
    }

    #[test]
    fn live_bytes_follow_made_and_freed_copies() {
        let ledger = Ledger::new();
        assert!(!ledger.add(100 * MB, Origin::Address, Use::ReadOnly, STEP));
        assert!(ledger.add(200 * MB, Origin::Committed, Use::Target, STEP));
        assert_eq!(ledger.live(), 300 * MB);
        assert!(ledger.sub(100 * MB, Origin::Address, Use::ReadOnly, STEP));
        assert_eq!(ledger.live(), 200 * MB);
        let line = ledger.summary();
        assert!(
            line.starts_with("200 MiB live (peak 300), 0 MiB of it used since made (0 copies), 2 made, 1 freed, 0 refused (0 MiB), 0 without"),
            "{line}"
        );
        assert!(line.contains("committed target 200 (1)"), "{line}");
        assert!(!line.contains("streamed"), "{line}");
    }

    #[test]
    fn overlapping_title_memory_is_covered_once() {
        assert_eq!(covered(vec![]), (0, 0));
        assert_eq!(covered(vec![(0, 10), (20, 30)]), (20, 20));
        // Two on the same memory, one inside another, one overlapping.
        assert_eq!(covered(vec![(0, 10), (0, 10), (2, 4), (8, 14)]), (14, 28));
    }

    #[test]
    fn no_cap_admits_everything() {
        let ledger = Ledger::new();
        ledger.add(64 * 1024 * MB, Origin::Placed, Use::ReadOnly, STEP);
        assert!(ledger.admit(1024 * MB, Use::ReadOnly, None));
    }

    #[test]
    fn the_cap_refuses_read_only_copies_first() {
        let ledger = Ledger::new();
        let cap = Some(1000 * MB);
        ledger.add(900 * MB, Origin::Address, Use::ReadOnly, STEP);
        assert!(ledger.admit(100 * MB, Use::ReadOnly, cap));
        assert!(!ledger.admit(101 * MB, Use::ReadOnly, cap));
        // Written textures have a margin past the cap, and an end to it.
        assert!(ledger.admit(101 * MB, Use::Target, cap));
        assert!(ledger.admit(1124 * MB, Use::Depth, cap));
        assert!(!ledger.admit(1125 * MB, Use::Unordered, cap));
        let line = ledger.summary();
        assert!(line.contains("2 refused (1226 MiB)"), "{line}");
    }

    #[test]
    fn textures_leave_the_reserve_to_copies() {
        let (cap, reserve) = (6000 * MB, 1536 * MB);
        // Fewer copies than the reserve: the textures' cap is the cap less
        // the reserve; more: less the copies.
        assert_eq!(texture_cap_of(cap, copies_share(reserve, 300 * MB), 0), 4464 * MB);
        assert_eq!(texture_cap_of(cap, copies_share(reserve, 1600 * MB), 0), 4400 * MB);
        // No reserve: less the copies, as before.
        assert_eq!(texture_cap_of(cap, copies_share(0, 300 * MB), 0), 5700 * MB);
        assert_eq!(texture_cap_of(cap, copies_share(reserve, 0), 7000 * MB), 0);
        let ledger = Ledger::new();
        ledger.add(4400 * MB, Origin::Address, Use::ReadOnly, STEP);
        let textures = Some(texture_cap_of(cap, copies_share(reserve, 300 * MB), 0));
        assert!(ledger.admit(64 * MB, Use::ReadOnly, textures));
        assert!(!ledger.admit(65 * MB, Use::ReadOnly, textures));
    }

    #[test]
    fn copies_take_the_reserve_up_to_the_cap() {
        let (cap, reserve) = (6000 * MB, 1536 * MB);
        // Textures at their cap (the cap less the reserve): the copies
        // fill the reserve, and the whole stays under the cap.
        let textures = cap - reserve;
        assert!(copy_fits(cap, textures, 0, reserve, 1024 * MB));
        assert!(copy_fits(cap, textures, 1024 * MB, reserve, 512 * MB));
        // Past the reserve, a fifth of the cap must stay free, as before.
        assert!(!copy_fits(cap, textures, 1536 * MB, reserve, MB));
        assert!(copy_fits(cap, 3000 * MB, 1536 * MB, reserve, 200 * MB));
        assert!(!copy_fits(cap, 3000 * MB, 1536 * MB, reserve, 265 * MB));
        // Written textures past their cap (`WRITTEN_MARGIN`): never more
        // than the cap in all.
        assert!(!copy_fits(cap, textures + 200 * MB, 1400 * MB, reserve, 136 * MB));
        assert!(copy_fits(cap, textures + 200 * MB, 1200 * MB, reserve, 100 * MB));
        // The bug: textures early at 5 GB refused every copy against a
        // fifth of the cap free; the reserve keeps them at the cap less it.
        assert!(!copy_fits(cap, 5000 * MB, 0, 0, 16 * MB));
    }

    #[test]
    fn textures_and_copies_stay_under_the_cap() {
        let (cap, reserve) = (6000 * MB, 1536 * MB);
        for held in (0..=2000).step_by(100).map(|mb| mb * MB) {
            let textures = texture_cap_of(cap, copies_share(reserve, held), 0);
            assert!(textures + held <= cap, "{held}");
            for size in [MB, 64 * MB, 512 * MB] {
                if copy_fits(cap, textures, held, reserve, size) {
                    assert!(textures + held + size <= cap, "{held} {size}");
                }
            }
        }
    }

    #[test]
    fn the_reserve_counts_the_hashes() {
        let most = 1536 * MB;
        // 16 bytes a 64 KiB piece, and two pieces more a copy of 1 MiB.
        let hashes = (most / MB) * (16 + 2) * 16;
        assert!(reserve_for(most) >= most + hashes);
        assert!(reserve_for(most) < most + 2 * MB);
    }

    #[test]
    fn a_small_cap_keeps_room_for_textures() {
        let wanted = reserve_for(1536 * MB);
        // The launcher's usual cap: the reserve is kept whole.
        assert_eq!(reserve_within(6000 * MB, wanted), wanted);
        assert_eq!(reserve_within(4800 * MB, wanted), wanted);
        // Its floor, 1,024 MiB, with other programs on the card: a third.
        let cap = 1024 * MB;
        let reserve = reserve_within(cap, wanted);
        assert_eq!(reserve, cap / 3);
        let textures = texture_cap_of(cap, copies_share(reserve, 0), 0);
        assert!(textures >= cap / 3 * 2, "{textures}");
        let ledger = Ledger::new();
        assert!(ledger.admit(600 * MB, Use::ReadOnly, Some(textures)));
        // Copies still fit their share, and all stays under the cap.
        assert!(copy_fits(cap, textures, 0, reserve, 300 * MB));
        assert!(!copy_fits(cap, textures, 300 * MB, reserve, 64 * MB));
        assert!(textures + reserve <= cap);
        // At 3 GB textures keep 2 GB, not the 1.46 GB a whole reserve left.
        assert_eq!(texture_cap_of(3000 * MB, copies_share(reserve_within(3000 * MB, wanted), 0), 0), 2000 * MB);
    }

    #[test]
    fn written_copies_are_summed_over_every_origin() {
        let ledger = Ledger::new();
        assert_eq!(ledger.written(), 0);
        ledger.add(900 * MB, Origin::Address, Use::ReadOnly, STEP);
        ledger.add(80 * MB, Origin::Committed, Use::Target, STEP);
        ledger.add(400 * MB, Origin::Address, Use::Target, STEP);
        ledger.add(150 * MB, Origin::Address, Use::Depth, STEP);
        ledger.add(240 * MB, Origin::Placed, Use::Unordered, STEP);
        ledger.add(30 * MB, Origin::Twin, Use::Unordered, STEP);
        assert_eq!(ledger.written(), 900 * MB);
        ledger.sub(400 * MB, Origin::Address, Use::Target, STEP);
        assert_eq!(ledger.written(), 500 * MB);
    }

    #[test]
    fn a_margin_stops_read_only_copies_short_of_the_cap() {
        let ledger = Ledger::new();
        let cap = Some(1000 * MB);
        ledger.add(700 * MB, Origin::Address, Use::ReadOnly, STEP);
        // No margin: the cap as it is, and no cap stays none.
        assert_eq!(lowered_cap(cap, 0), cap);
        assert_eq!(lowered_cap(None, 256 * MB), None);
        let lowered = lowered_cap(cap, 256 * MB);
        assert_eq!(lowered, Some(744 * MB));
        assert!(ledger.fits(44 * MB, Use::ReadOnly, lowered));
        assert!(!ledger.fits(45 * MB, Use::ReadOnly, lowered));
        // What the margin alone refuses fits the cap; asking counts nothing.
        assert!(ledger.fits(300 * MB, Use::ReadOnly, cap));
        assert!(ledger.summary().contains("0 refused (0 MiB)"));
        assert!(!ledger.admit(45 * MB, Use::ReadOnly, lowered));
        assert!(ledger.summary().contains("1 refused (45 MiB)"));
        // Never a higher cap, whatever the margin.
        for margin in [0, MB, 5000 * MB] {
            assert!(lowered_cap(cap, margin) <= cap);
        }
    }

    #[test]
    fn freeing_makes_room_under_the_cap() {
        let ledger = Ledger::new();
        let cap = Some(1000 * MB);
        ledger.add(1000 * MB, Origin::Address, Use::ReadOnly, STEP);
        assert!(!ledger.admit(MB, Use::ReadOnly, cap));
        ledger.sub(500 * MB, Origin::Address, Use::ReadOnly, STEP);
        assert!(ledger.admit(500 * MB, Use::ReadOnly, cap));
    }
}
