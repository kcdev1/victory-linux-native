//! Frame capture and replay (`docs/replay.md`): with
//! `VICTORY_REPLAY_CAPTURE=<file>` and `VICTORY_REPLAY_FRAMES=<frames>` a
//! diagnostics run writes the title's D3D12.X calls and the title memory
//! they read to a file ([`record`]); `victory replay <file>` rebuilds those
//! frames without the title ([`play`], Linux) and saves what they present.
//!
//! [`methods`] describes the recorded methods, [`format`] the file,
//! [`memory`] how title memory is recorded by use.

mod format;
mod memory;
mod methods;
#[cfg(not(windows))]
mod play;
mod record;
mod snapshot;
#[cfg(not(windows))]
mod watch;

pub(crate) use record::{Copying, device_created, read, seen, wait_checked, wrote};

/// The run's answers to the waits for memory values looked at during the
/// call being replayed, in order (`REC_WAIT`): address and whether met.
static WAITS: std::sync::Mutex<std::collections::VecDeque<(u64, bool)>> =
    std::sync::Mutex::new(std::collections::VecDeque::new());
/// Whether a replay answers waits ([`WAITS`]): only while it plays a call.
static ANSWERING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// A recorded answer for the next call's waits (the replay).
#[cfg_attr(windows, allow(dead_code))]
fn answer(at: u64, met: bool) {
    WAITS.lock().unwrap_or_else(|e| e.into_inner()).push_back((at, met));
}

/// The replay plays a call (`on`) or has played it: the waits looked at
/// meanwhile are answered from what the capture holds for it. Returns the
/// answers left unused.
#[cfg_attr(windows, allow(dead_code))]
fn answering(on: bool) -> usize {
    ANSWERING.store(on, std::sync::atomic::Ordering::Relaxed);
    if on {
        return 0;
    }
    let mut waits = WAITS.lock().unwrap_or_else(|e| e.into_inner());
    let left = waits.len();
    waits.clear();
    left
}

/// For `list::ValueWait`: the run's answer for a wait at `at`, if the
/// capture holds one for the call being replayed (the first not used yet
/// for that address).
pub(crate) fn recorded_wait(at: u64) -> Option<bool> {
    if !ANSWERING.load(std::sync::atomic::Ordering::Relaxed) {
        return None;
    }
    let mut waits = WAITS.lock().unwrap_or_else(|e| e.into_inner());
    let Some(i) = waits.iter().position(|&(a, _)| a == at) else {
        UNANSWERED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        return None;
    };
    waits.remove(i).map(|(_, met)| met)
}

/// Waits a replay looked at with no answer of the run's for them (the
/// replay's own memory answered).
static UNANSWERED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

#[cfg_attr(windows, allow(dead_code))]
fn unanswered() -> u64 {
    UNANSWERED.load(std::sync::atomic::Ordering::Relaxed)
}

#[cfg(not(windows))]
pub use play::{Options, end, inspect, run};

/// How deep the replay is in the lists' commands from before the captured
/// frames ([`Earlier`]).
static EARLIER: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// Whether the replay is playing commands the title recorded into its lists
/// before the captured frames (`play`, "played where the title made them",
/// or at a list's first use in an older capture). Their descriptor tables
/// point into the title's rings of views, which by the time the capture
/// began held the views of later passes: what such a command's table holds
/// now is not what it held when the title recorded it.
pub(crate) fn earlier_commands() -> bool {
    EARLIER.load(std::sync::atomic::Ordering::Relaxed) != 0
}

/// Held while the replay plays such commands ([`earlier_commands`]).
#[cfg_attr(windows, allow(dead_code))]
struct Earlier;

#[cfg_attr(windows, allow(dead_code))]
impl Earlier {
    fn new() -> Earlier {
        EARLIER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Earlier
    }
}

impl Drop for Earlier {
    fn drop(&mut self) {
        EARLIER.fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
    }
}

#[cfg(test)]
mod earlier_tests {
    use super::*;

    #[test]
    fn earlier_commands_hold_while_any_guard_lives() {
        // A first use within commands from before the frames nests a guard.
        let outer = Earlier::new();
        assert!(earlier_commands());
        {
            let _inner = Earlier::new();
            assert!(earlier_commands());
        }
        // The inner one gone, the outer still holds.
        assert!(earlier_commands());
        drop(outer);
    }
}

thread_local! {
    /// The address the replay's next allocation of memory gets: what the
    /// capture recorded for the object being made, and its length.
    static NEXT: std::cell::Cell<Option<(u64, u64)>> = const { std::cell::Cell::new(None) };
}

/// For `resource::Memory::new` in a replay: the recorded address for an
/// allocation of `size` bytes, zeroed, if the replay expects one.
pub(crate) fn fixed_memory(size: usize) -> Option<std::ptr::NonNull<u8>> {
    let (at, len) = NEXT.get()?;
    if (size as u64) > len {
        tracing::warn!(at = format_args!("{at:#x}"), size, len, "a replayed allocation is larger than the capture's");
        return None;
    }
    NEXT.set(None);
    #[cfg(not(windows))]
    if !play::place(at, size as u64) {
        tracing::warn!(at = format_args!("{at:#x}"), size, "a replayed allocation's address is not reserved");
        return None;
    }
    std::ptr::NonNull::new(at as *mut u8)
}

/// Textures a replay put a snapshot back into, by resource: from the
/// capture's start or its end (for `crate::slot_trace`).
static RESTORED: std::sync::Mutex<Option<std::collections::HashMap<usize, &'static str>>> =
    std::sync::Mutex::new(None);

#[cfg_attr(windows, allow(dead_code))]
fn restored(resource: usize, how: &'static str) {
    RESTORED.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(Default::default).insert(resource, how);
}

/// Where a replay took `resource`'s host copy's contents from, if from a
/// snapshot.
pub(crate) fn restored_as(resource: usize) -> Option<&'static str> {
    RESTORED.lock().unwrap_or_else(|e| e.into_inner()).as_ref()?.get(&resource).copied()
}

/// What a replay holds of placed views' textures: the pages the capture
/// recorded (not those it found unreadable) and the placed textures it
/// has snapshots of, as recorded and without the filler words of their
/// description ([`unfilled`]).
#[cfg_attr(windows, allow(dead_code))]
struct Wanted {
    pages: std::collections::HashSet<u64>,
    placed: std::collections::HashSet<(u64, [u32; 14])>,
    unfilled: std::collections::HashSet<(u64, [u32; 14])>,
}

static WANTED: std::sync::OnceLock<Wanted> = std::sync::OnceLock::new();

/// A placed texture's description words without the filler of its layout
/// (words 1 and 13), as `crate::resource::texture_at` keys textures: two
/// views of one texture may differ there.
#[cfg_attr(windows, allow(dead_code))]
fn unfilled(desc: &[u32; 14]) -> [u32; 14] {
    let mut key = *desc;
    key[1] = 0;
    key[13] = 0;
    key
}

/// Which recorded pages make a texture's memory count as held by the
/// replay (`VICTORY_REPLAY_WANTED`): the page of its first byte (`start`,
/// the default), or any page of the span its description covers (`any`,
/// as before).
///
/// The capture records a texture's memory when the run reads it, from its
/// first byte on (an upload, a refresh: `texture.rs`), and snapshots the
/// filled textures with a host copy that the frames never read. A texture
/// the run read or had a copy of is held either way. Any page of the span
/// also takes in textures the run never read and had no copy of: a
/// texture the title keeps only the small levels of is described at full
/// size, over the textures placed where its large levels would be, and
/// their recorded pages made it count. In snap10's replay on local/fork
/// a29c850d the pass made 20,767 host copies (3,524 MiB read-only, title
/// memory 5,635 MiB spanned of 7,045 summed) and found 4,188 more refused
/// at the cap on texture memory (919 MiB), where the capture's run had
/// 3,931 MiB live (2,531 MiB read-only, 5,279 MiB spanned of 5,414
/// summed). The slots past the cap stayed null; in that replay the
/// protagonist's jumpsuit is black in the G-buffer, where the replays
/// that met no cap (snap21/22) had it orange.
fn pages_rule_start() -> bool {
    static START: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *START.get_or_init(|| std::env::var("VICTORY_REPLAY_WANTED").as_deref() != Ok("any"))
}

/// Whether recorded `pages` hold anything of a texture whose memory is
/// `[at, at + len)`: its first page (`start`) or any page of it.
#[cfg_attr(windows, allow(dead_code))]
fn held_in(pages: &std::collections::HashSet<u64>, at: u64, len: u64, start: bool) -> bool {
    if len == 0 {
        return false;
    }
    if start {
        return pages.contains(&(at / memory::PAGE));
    }
    memory::pages(at, len as usize).any(|p| pages.contains(&p))
}

/// For the pass over the heap's views in a replay: whether the texture of
/// a view placed at `address` (description words `resource`, `len` bytes)
/// has contents the replay holds: a snapshot (also one of a view that
/// differs in the filler words only), a host copy made already, or its
/// memory recorded by the capture ([`pages_rule_start`]). One with none of
/// these had no host copy in the run when the capture took its snapshots
/// and was not read in the frames: made, it is only what other textures
/// left in its memory, and its VRAM pushed the textures the frames sample
/// past the cap. True outside a replay.
pub(crate) fn placed_wanted(address: u64, resource: &[u32; 14], len: u64) -> bool {
    let Some(w) = WANTED.get() else {
        return true;
    };
    if w.placed.contains(&(address, *resource)) {
        return true;
    }
    let start = pages_rule_start();
    if start
        && (w.unfilled.contains(&(address, unfilled(resource)))
            || crate::resource::texture_at_made(address, resource)
                .and_then(crate::resource::trace_texture)
                .is_some_and(|(_, _, copy)| copy.is_some()))
    {
        return true;
    }
    held_in(&w.pages, address, len, start)
}

/// For the pass over the heap's views in a replay: whether to make the
/// host copy of title texture object `this` (one the title fills): it has
/// one already, or the replay holds something of it (a snapshot put back
/// into it, or its memory recorded, [`pages_rule_start`]). True outside a
/// replay, and for buffers and textures the host writes.
pub(crate) fn object_wanted(this: crate::object::This) -> bool {
    let Some(w) = WANTED.get() else {
        return true;
    };
    let Some(((at, len), filled, copy)) = crate::resource::trace_texture(this) else {
        return true;
    };
    !filled
        || copy.is_some()
        || restored_as(this as usize).is_some()
        || held_in(&w.pages, at, len, pages_rule_start())
}

/// Slots of textures picked by index whose host copy the cap on texture
/// memory refused in a replay's pass stay due, their host slots null and
/// not marked made, so that a later pass makes them
/// (`VICTORY_REPLAY_KEEP_REFUSED=0`: such a slot was done, as before: its
/// host slot stayed null for the rest of the replay, and a draw reading it
/// through a table did not make it again either). False outside a replay.
pub(crate) fn keep_refused() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    replaying() && *ON.get_or_init(|| std::env::var_os("VICTORY_REPLAY_KEEP_REFUSED").is_none_or(|v| v != "0"))
}

#[cfg(test)]
mod wanted_tests {
    use super::*;

    const PAGE: u64 = memory::PAGE;

    #[test]
    fn the_first_page_holds_a_texture_by_the_start_rule() {
        // A texture at page 10, four pages long; only the page of a
        // texture placed where its large levels would be (page 12) was
        // recorded.
        let neighbour: std::collections::HashSet<u64> = [12].into_iter().collect();
        assert!(held_in(&neighbour, 10 * PAGE, 4 * PAGE, false));
        assert!(!held_in(&neighbour, 10 * PAGE, 4 * PAGE, true));
        // Its own first page recorded: held by both rules.
        let own: std::collections::HashSet<u64> = [10].into_iter().collect();
        assert!(held_in(&own, 10 * PAGE, 4 * PAGE, true));
        assert!(held_in(&own, 10 * PAGE, 4 * PAGE, false));
        // Not page aligned: the page of its first byte.
        assert!(held_in(&own, 10 * PAGE + 0x500, 0x100, true));
        // One that starts in page 9 and runs into page 10.
        assert!(!held_in(&own, 10 * PAGE - 0x100, 0x200, true));
        assert!(held_in(&own, 10 * PAGE - 0x100, 0x200, false));
    }

    #[test]
    fn nothing_holds_an_empty_span() {
        let all: std::collections::HashSet<u64> = (0..64).collect();
        assert!(!held_in(&all, 3 * PAGE, 0, true));
        assert!(!held_in(&all, 3 * PAGE, 0, false));
    }

    #[test]
    fn filler_words_do_not_tell_textures_apart() {
        let mut a = [7u32; 14];
        let mut b = a;
        a[1] = 0x1234;
        a[13] = 0xdead;
        b[1] = 0x9999;
        b[13] = 0;
        assert_eq!(unfilled(&a), unfilled(&b));
        b[4] = 8;
        assert_ne!(unfilled(&a), unfilled(&b));
    }
}

/// Whether this process replays a capture (`run`).
static REPLAYING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Whether this process replays a capture.
pub(crate) fn replaying() -> bool {
    REPLAYING.load(std::sync::atomic::Ordering::Relaxed)
}

/// Whether submissions are timed one by one (a replay, `--repeat`).
static TIMING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// One submission's times: host lists, preparing it, waiting for the card
/// (`None`: sent ahead, `VICTORY_LATE_WAIT`), copying back.
#[derive(Debug, Clone, Copy)]
#[cfg_attr(windows, allow(dead_code))]
pub(crate) struct Submission {
    pub(crate) lists: usize,
    pub(crate) preparing: std::time::Duration,
    pub(crate) gpu: Option<std::time::Duration>,
    pub(crate) back: std::time::Duration,
}

static SUBMISSIONS: std::sync::Mutex<Vec<Submission>> = std::sync::Mutex::new(Vec::new());

/// A host submission was made (`crate::host`): kept while a replay times
/// them; nothing otherwise.
pub(crate) fn submitted(
    lists: usize,
    preparing: std::time::Duration,
    gpu: Option<std::time::Duration>,
    back: std::time::Duration,
) {
    if !TIMING.load(std::sync::atomic::Ordering::Relaxed) {
        return;
    }
    SUBMISSIONS.lock().unwrap_or_else(|e| e.into_inner()).push(Submission {
        lists,
        preparing,
        gpu,
        back,
    });
}

/// The submissions timed since the last call.
#[cfg_attr(windows, allow(dead_code))]
fn take_submissions() -> Vec<Submission> {
    std::mem::take(&mut *SUBMISSIONS.lock().unwrap_or_else(|e| e.into_inner()))
}

/// Sets where the next allocation goes (a replay, before a creation).
#[cfg_attr(windows, allow(dead_code))]
fn expect_allocation(at: Option<(u64, u64)>) {
    NEXT.set(at);
}

/// The next allocation's recorded address, taken (the replay's allocator).
#[cfg_attr(windows, allow(dead_code))]
fn take_allocation(size: u64) -> Option<u64> {
    let (at, len) = NEXT.get()?;
    if size > len {
        return None;
    }
    NEXT.set(None);
    Some(at)
}
