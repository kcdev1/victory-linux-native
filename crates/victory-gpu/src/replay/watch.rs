//! The replay's watchdog: when the replay makes no progress for 10 s, it
//! says where: the record and method being replayed (or the pipelines
//! waited for), the host GPU's progress (submissions signalled and done),
//! every thread's kernel state (`/proc`: what it waits in) and stack
//! (`victory_loader::linux::stacks`). If the host GPU is behind then (a
//! submission not done for 10 s: a fault or a shader that does not end) or
//! its device was removed, the replay ends at once; otherwise after
//! `VICTORY_REPLAY_STALL_EXIT` seconds without progress (default 60; 0:
//! never). It always ends with exit code 4: a fault while the stacks are
//! taken ends it so too.

use std::sync::atomic::{AtomicU8, AtomicU32, AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::time::{Duration, Instant};

/// Records played and other steps (pipelines made).
static PROGRESS: AtomicU64 = AtomicU64::new(0);
static RECORD: AtomicUsize = AtomicUsize::new(0);
static PASS: AtomicU32 = AtomicU32::new(1);
/// The method being replayed: an index in `METHODS`, or `usize::MAX`.
static METHOD: AtomicUsize = AtomicUsize::new(usize::MAX);
static PHASE: AtomicU8 = AtomicU8::new(RECORDS);

pub(super) const RECORDS: u8 = 0;
pub(super) const PIPELINES: u8 = 1;
pub(super) const SAVING: u8 = 2;

/// Record `i` is replayed now.
pub(super) fn at(i: usize) {
    RECORD.store(i, Relaxed);
    METHOD.store(usize::MAX, Relaxed);
    PROGRESS.fetch_add(1, Relaxed);
}

/// The method of the record being replayed.
pub(super) fn method(index: Option<usize>) {
    METHOD.store(index.unwrap_or(usize::MAX), Relaxed);
}

pub(super) fn pass(pass: u32) {
    PASS.store(pass, Relaxed);
}

pub(super) fn position() -> String {
    let method = METHOD.load(Relaxed);
    let name = super::methods::METHODS.get(method).map_or("(none)", |m| m.info.name);
    format!("pass {}, record {}, method {name}", PASS.load(Relaxed), RECORD.load(Relaxed))
}

/// Something else got done.
pub(super) fn step() {
    PROGRESS.fetch_add(1, Relaxed);
}

/// In `phase` until the guard goes.
pub(super) struct Phase(u8);

pub(super) fn phase(phase: u8) -> Phase {
    Phase(PHASE.swap(phase, Relaxed))
}

impl Drop for Phase {
    fn drop(&mut self) {
        PHASE.store(self.0, Relaxed);
        PROGRESS.fetch_add(1, Relaxed);
    }
}

/// Starts the watchdog thread.
pub(super) fn start(records: usize) {
    let exit_after = std::env::var("VICTORY_REPLAY_STALL_EXIT")
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .unwrap_or(60);
    let main = unsafe_gettid();
    let _ = std::thread::Builder::new()
        .name("victory-replay-watch".into())
        .spawn(move || {
            let mut last = PROGRESS.load(Relaxed);
            let mut since = Instant::now();
            let mut reported = false;
            loop {
                std::thread::sleep(Duration::from_secs(1));
                let now = PROGRESS.load(Relaxed);
                if now != last {
                    (last, since, reported) = (now, Instant::now(), false);
                    continue;
                }
                let stalled = since.elapsed();
                if !reported && stalled >= Duration::from_secs(10) {
                    reported = true;
                    let gpu_behind = report(stalled, records, main);
                    stacks();
                    if gpu_behind {
                        end("the host GPU did not finish a submission for 10 s, or its device was removed");
                    }
                }
                if exit_after > 0 && stalled >= Duration::from_secs(exit_after) {
                    report(stalled, records, main);
                    end("no progress for VICTORY_REPLAY_STALL_EXIT seconds");
                }
            }
        });
}

fn unsafe_gettid() -> i32 {
    // SAFETY: a plain query.
    unsafe { libc::gettid() }
}

/// Ends the replay with exit code 4, saying why.
fn end(why: &str) -> ! {
    use std::io::Write;
    eprintln!("VIctory replay: ending the replay (exit code 4): {why}");
    let _ = std::io::stderr().flush();
    let _ = std::io::stdout().flush();
    // SAFETY: ends the process at once; the replay thread is stuck and
    // must not run its destructors (the host device is not usable).
    unsafe { libc::_exit(4) }
}

/// Every thread's stack. A thread the dumper cannot read faults in its
/// handler: that ends the replay with exit code 4 too, not a crash.
fn stacks() {
    extern "C" fn faulted(_: libc::c_int) {
        const TEXT: &[u8] = b"VIctory replay: a fault while taking the stacks; ending the replay (exit code 4)\n";
        // SAFETY: async-signal-safe calls only.
        unsafe {
            libc::write(2, TEXT.as_ptr().cast(), TEXT.len());
            libc::_exit(4);
        }
    }
    // SAFETY: a plain handler for the two fault signals.
    unsafe {
        let mut action: libc::sigaction = std::mem::zeroed();
        action.sa_sigaction = faulted as *const () as usize;
        libc::sigemptyset(&mut action.sa_mask);
        libc::sigaction(libc::SIGSEGV, &action, std::ptr::null_mut());
        libc::sigaction(libc::SIGBUS, &action, std::ptr::null_mut());
    }
    victory_loader::linux::stacks::dump_stacks();
}

/// What the replay waits for, to stderr; whether the host GPU is behind
/// (or its device removed).
fn report(stalled: Duration, records: usize, main: i32) -> bool {
    let phase = match PHASE.load(Relaxed) {
        PIPELINES => "waiting for pipelines",
        SAVING => "saving a frame",
        _ => "replaying records",
    };
    eprintln!(
        "VIctory replay: no progress for {} s, {phase}: {} ({records} records); replay thread {main}",
        stalled.as_secs(),
        position(),
    );
    let (hits, misses) = crate::shader_cache::counts();
    eprintln!(
        "  pipelines queued and not made: {}; shaders from the cache {hits}, translated {misses}",
        crate::pipeline::making()
    );
    let behind = match crate::host::gpu_progress() {
        Some(g) => {
            let sent = g.sent.map_or_else(|| "unknown (the submission lock is held)".to_owned(), |s| s.to_string());
            // Behind: work sent and not reached, or the submitting thread
            // waiting for the card for 10 s.
            let behind = g.sent.is_some_and(|s| g.reached < s) || (g.phase == 2 && g.phase_ms >= 10_000);
            eprintln!(
                "  host GPU: fence values sent {sent}, reached {}; submissions started {}, finished {}; the submitting thread in phase {} for {} ms (2: waiting for the card){}{}",
                g.reached,
                g.started,
                g.finished,
                g.phase,
                g.phase_ms,
                if behind { " (the GPU has not finished the last ones)" } else { "" },
                if g.removed { "; the device was removed" } else { "" }
            );
            behind || g.removed
        }
        None => {
            eprintln!("  host GPU: none");
            false
        }
    };
    // Every thread: name, state, kernel wait and system call (a futex's
    // address tells threads waiting for the same lock apart).
    let mut ids: Vec<i32> = std::fs::read_dir("/proc/self/task")
        .into_iter()
        .flatten()
        .filter_map(|e| e.ok()?.file_name().to_str()?.parse().ok())
        .collect();
    ids.sort_unstable();
    for id in ids {
        let read = |what: &str| {
            std::fs::read_to_string(format!("/proc/self/task/{id}/{what}"))
                .unwrap_or_default()
                .trim()
                .to_owned()
        };
        let stat = read("stat");
        // The state follows the name in parentheses.
        let state = stat.rsplit_once(')').map_or("", |(_, rest)| rest.trim()).split(' ').next().unwrap_or("");
        let syscall: Vec<String> = read("syscall").split(' ').take(3).map(str::to_owned).collect();
        eprintln!(
            "  thread {id} \"{}\": state {state}, waits in {}, system call {}",
            read("comm"),
            read("wchan"),
            syscall.join(" ")
        );
    }
    behind
}
