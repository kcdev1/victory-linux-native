//! The one ending of the process after a host GPU failure.
//!
//! Runs xa and xr (2026-11-28, Series X): the relay thread found the host
//! device removed, wrote its line and called `exit()`; two title threads
//! were still in the driver (a `CreateCommandList` of a prelude, a
//! `SetDescriptorHeaps` of a draw), both faulted on a null inside
//! libnvidia-eglcore, and the run ended with signal 11 (status 139) instead
//! of the loss's status. `exit()` runs the C exit handlers and every
//! library's destructors while the other threads keep calling into those
//! libraries; and nothing stopped those threads from calling the host
//! device after the loss.
//!
//! So: the first thread to find a failure latches ([`latch`]); the paths
//! into the host device that the title's threads and ours take every frame
//! ask [`guard`] first and park there for good once the latch is set
//! (`Site`: host submissions, the relay, draw and dispatch recording,
//! presents, the making of lists, preludes and pipelines, the host queue's
//! watches), and so does a thread that waited out a pause; the latching
//! thread writes the evidence and ends the process with `_exit` ([`end`]),
//! which runs no exit handlers and no library destructors. A fault inside
//! the host driver's libraries after a removed device is latched ends with
//! the loss's status once the evidence is written ([`after_loss`], read by
//! the signal handler); any other fault is never hidden. Device-loss
//! handling only: the same on both console profiles.
//!
//! shortcut: resource and heap creation, descriptor view writes, `Map` and
//! the fence queries of the title's waits ask no guard. They can reach the
//! driver after a failure only while the evidence line is written (about
//! 200 ms; 10 s at most, the backstop); a fault in the driver there ends
//! with the loss's status as above.

use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU8, AtomicU32, AtomicU64, Ordering};

/// The status a host GPU failure ends the process with:
/// `DXGI_ERROR_DEVICE_REMOVED` (5 as an 8-bit status).
pub const DEVICE_REMOVED: i32 = 0x887A_0005_u32 as i32;

const RUNNING: u8 = 0;
const LATCHED: u8 = 1;
const WRITTEN: u8 = 2;

/// [`RUNNING`], [`LATCHED`] (the evidence is being written) or [`WRITTEN`].
static STATE: AtomicU8 = AtomicU8::new(RUNNING);
/// Whether the latching failure found the host device removed.
static REMOVED: AtomicBool = AtomicBool::new(false);
/// The status the process ends with.
static CODE: AtomicI32 = AtomicI32::new(DEVICE_REMOVED);
/// The latching thread's id ([`thread_id`]).
static ENDER: AtomicU64 = AtomicU64::new(0);

/// Where a thread was stopped by the latch ([`guard`]), for the ending's
/// line ([`stopped_text`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Site {
    /// A submission to the host queue.
    Submit,
    /// The thread that lands submissions sent ahead.
    Relay,
    /// A draw or dispatch being recorded.
    Bind,
    /// A present.
    Present,
    /// The making of a host list or prelude.
    Lists,
    /// The making of a pipeline.
    Pipelines,
    /// The watches and helper threads of the host queue.
    Watches,
    /// A second thread that found a failure itself.
    Finder,
}

const SITES: [(Site, &str); 8] = [
    (Site::Submit, "submit"),
    (Site::Relay, "relay"),
    (Site::Bind, "bind"),
    (Site::Present, "present"),
    (Site::Lists, "lists"),
    (Site::Pipelines, "pipelines"),
    (Site::Watches, "watches"),
    (Site::Finder, "second finders"),
];

static STOPPED: [AtomicU32; 8] = [const { AtomicU32::new(0) }; 8];

fn site_index(site: Site) -> usize {
    SITES.iter().position(|&(s, _)| s == site).unwrap_or(0)
}

/// The calling thread's id (the kernel's on Linux).
fn thread_id() -> u64 {
    #[cfg(target_os = "linux")]
    {
        // SAFETY: a plain query.
        (unsafe { libc::gettid() }) as u64
    }
    #[cfg(windows)]
    {
        // SAFETY: a plain query.
        u64::from(unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() })
    }
}

/// The first caller (true) moves the process from running to ending;
/// `removed` is whether it found the host device removed (or
/// [`found_removed`] later). Every later caller gets false and must not
/// write evidence or end the process: it parks ([`park`]).
pub fn latch(removed: bool) -> bool {
    if STATE.compare_exchange(RUNNING, LATCHED, Ordering::AcqRel, Ordering::Acquire).is_err() {
        return false;
    }
    ENDER.store(thread_id(), Ordering::Release);
    if removed {
        found_removed();
    }
    true
}

/// The latching thread found the host device removed.
pub fn found_removed() {
    REMOVED.store(true, Ordering::Release);
}

/// Whether the process is ending (latched or written).
pub fn ending() -> bool {
    STATE.load(Ordering::Acquire) != RUNNING
}

/// Whether the evidence is written: the process ends with [`CODE`] next.
pub fn is_written() -> bool {
    STATE.load(Ordering::Acquire) == WRITTEN
}

/// The evidence is written; the process ends with `code`.
pub fn written(code: i32) {
    CODE.store(code, Ordering::Release);
    STATE.store(WRITTEN, Ordering::Release);
}

/// Stops the calling thread for good: the latching thread ends the
/// process.
pub fn park(site: Site) -> ! {
    STOPPED[site_index(site)].fetch_add(1, Ordering::Relaxed);
    loop {
        std::thread::sleep(std::time::Duration::from_secs(1));
    }
}

/// At the entry of a path into the host device: parks the thread once the
/// process is ending, so that no call reaches the driver after a failure
/// was found (one atomic load while running).
#[inline]
pub fn guard(site: Site) {
    if STATE.load(Ordering::Acquire) != RUNNING {
        park(site);
    }
}

/// Threads stopped by the latch so far, in all.
pub fn stopped() -> u32 {
    STOPPED.iter().map(|s| s.load(Ordering::Relaxed)).sum()
}

/// 'N threads stopped at the latch (submit a, relay b, ...)'.
pub fn stopped_text() -> String {
    let parts: Vec<String> =
        SITES.iter().zip(&STOPPED).map(|((_, name), n)| format!("{name} {}", n.load(Ordering::Relaxed))).collect();
    format!("{} threads stopped at the latch ({})", stopped(), parts.join(", "))
}

/// Ends the process with `code` without running exit handlers or library
/// destructors (other threads may still be inside the driver), after
/// marking the evidence written and flushing stdout.
pub fn end(code: i32) -> ! {
    use std::io::Write;
    let _ = std::io::stdout().flush();
    written(code);
    #[cfg(target_os = "linux")]
    {
        // SAFETY: ends our own process.
        unsafe { libc::_exit(code) }
    }
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::Threading::{GetCurrentProcess, TerminateProcess};
        // SAFETY: ends our own process.
        unsafe { TerminateProcess(GetCurrentProcess(), code as u32) };
        unreachable!("the process has ended")
    }
}

/// If the latching thread has not ended the process `secs` from now (a
/// lock it needs held by a parked thread, say), ends it with the latched
/// status and says so.
pub fn backstop(secs: u64) {
    let _ = std::thread::Builder::new().name("victory-ending".into()).spawn(move || {
        std::thread::sleep(std::time::Duration::from_secs(secs));
        eprintln!(
            "VIctory: the ending after a host GPU failure did not finish in {secs} s; the process ends with its status"
        );
        end(CODE.load(Ordering::Acquire))
    });
}

/// For the signal handler: after a removed device was latched, a fault
/// inside the host driver's libraries (`not_driver` false) on a thread
/// other than the latching one comes from a call that was already in the
/// driver. Returns the status to end with once the evidence is written,
/// waiting up to `wait_ms` for it (nanosleep only: async-signal-safe);
/// `None` in every other case (no latch, no removed device, a fault
/// anywhere but the driver, our own code and libc among them, or the
/// latching thread itself faulted before its evidence was written).
pub fn after_loss(not_driver: bool, wait_ms: u64) -> Option<i32> {
    if not_driver || !ending() || !REMOVED.load(Ordering::Acquire) {
        return None;
    }
    if ENDER.load(Ordering::Acquire) == thread_id() && !is_written() {
        return None;
    }
    let mut waited = 0;
    while !is_written() && waited < wait_ms {
        #[cfg(target_os = "linux")]
        {
            let t = libc::timespec { tv_sec: 0, tv_nsec: 10_000_000 };
            // SAFETY: a plain sleep.
            unsafe { libc::nanosleep(&t, std::ptr::null_mut()) };
        }
        #[cfg(windows)]
        std::thread::sleep(std::time::Duration::from_millis(10));
        waited += 10;
    }
    Some(CODE.load(Ordering::Acquire))
}

#[cfg(all(test, target_os = "linux"))]
pub(crate) fn reset_for_test() {
    STATE.store(RUNNING, Ordering::SeqCst);
    REMOVED.store(false, Ordering::SeqCst);
    CODE.store(DEVICE_REMOVED, Ordering::SeqCst);
    ENDER.store(0, Ordering::SeqCst);
    STOPPED.iter().for_each(|s| s.store(0, Ordering::SeqCst));
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use super::*;

    /// The latch's states, in a child process each (the statics are the
    /// process's; the tests of this module would race on them).
    #[test]
    fn latch_child() {
        if std::env::var_os("VICTORY_ENDING_CHILD").as_deref() != Some(std::ffi::OsStr::new("latch")) {
            return;
        }
        reset_for_test();
        assert!(!ending());
        guard(Site::Submit); // returns at once while running
        assert!(latch(true));
        assert!(ending() && !is_written());
        assert!(!latch(false), "a second finder never latches");
        let other = std::thread::spawn(|| {
            guard(Site::Bind);
            println!("PASSED");
        });
        std::thread::sleep(std::time::Duration::from_millis(200));
        assert!(!other.is_finished(), "a guarded thread parks once latched");
        assert_eq!(stopped(), 1);
        assert!(stopped_text().starts_with("1 threads stopped at the latch (submit 0, relay 0, bind 1,"));
        // A fault in the driver on another thread, before and after the
        // evidence is written.
        let waited = std::thread::spawn(|| {
            let at = std::time::Instant::now();
            (after_loss(false, 2_000), at.elapsed())
        });
        std::thread::sleep(std::time::Duration::from_millis(100));
        written(DEVICE_REMOVED);
        let (code, took) = waited.join().unwrap();
        assert_eq!(code, Some(DEVICE_REMOVED));
        assert!(took < std::time::Duration::from_millis(1_500));
        assert_eq!(after_loss(true, 0), None, "a fault outside the driver is never hidden");
        println!("LATCH OK");
        // SAFETY: the test harness's threads are of no further use.
        unsafe { libc::_exit(0) }
    }

    #[test]
    fn the_latch_lets_one_finder_through_and_parks_the_rest() {
        let out = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "ending::tests::latch_child", "--nocapture"])
            .env("VICTORY_ENDING_CHILD", "latch")
            .output()
            .unwrap();
        let text = String::from_utf8_lossy(&out.stdout);
        assert!(out.status.success() && text.contains("LATCH OK") && !text.contains("PASSED"), "{text}");
    }

    /// Without a removed device, or before any latch, a fault is not the
    /// loss's.
    #[test]
    fn no_latch_no_removed_device_no_ending_status() {
        let out = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "ending::tests::unremoved_child", "--nocapture"])
            .env("VICTORY_ENDING_CHILD", "unremoved")
            .output()
            .unwrap();
        let text = String::from_utf8_lossy(&out.stdout);
        assert!(out.status.success() && text.contains("UNREMOVED OK"), "{text}");
    }

    #[test]
    fn unremoved_child() {
        if std::env::var_os("VICTORY_ENDING_CHILD").as_deref() != Some(std::ffi::OsStr::new("unremoved")) {
            return;
        }
        reset_for_test();
        assert_eq!(after_loss(false, 0), None, "no latch");
        assert!(latch(false));
        written(DEVICE_REMOVED);
        assert_eq!(after_loss(false, 0), None, "latched, but the device was not removed");
        println!("UNREMOVED OK");
        // SAFETY: as above.
        unsafe { libc::_exit(0) }
    }

    /// The ending runs no exit handlers, and its status is the loss's.
    #[test]
    fn the_ending_skips_exit_handlers_and_keeps_the_status() {
        let out = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "ending::tests::end_child", "--nocapture"])
            .env("VICTORY_ENDING_CHILD", "end")
            .output()
            .unwrap();
        let text = String::from_utf8_lossy(&out.stdout);
        assert_eq!(out.status.code(), Some(5), "{text}");
        assert!(text.contains("ENDING") && !text.contains("ATEXIT") && !text.contains("PASSED"), "{text}");
    }

    #[test]
    fn end_child() {
        if std::env::var_os("VICTORY_ENDING_CHILD").as_deref() != Some(std::ffi::OsStr::new("end")) {
            return;
        }
        extern "C" fn at_exit() {
            println!("ATEXIT");
        }
        reset_for_test();
        // SAFETY: registers a plain function.
        unsafe { libc::atexit(at_exit) };
        let latched = std::thread::spawn(|| latch(true)).join().unwrap();
        assert!(latched);
        std::thread::spawn(|| {
            guard(Site::Present);
            println!("PASSED");
        });
        std::thread::sleep(std::time::Duration::from_millis(100));
        println!("ENDING");
        end(DEVICE_REMOVED)
    }
}
