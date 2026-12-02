//! Command queues. Submitted lists run on the host GPU and are waited for,
//! so fence signals complete at once.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use crate::object::{self, E_INVALIDARG, HRESULT, Iid, Object, QUEUE, S_OK, Table, This, guid};
use crate::resource::PAGEABLE_IIDS;

const QUEUE_IIDS: [Iid; 4] = [
    guid(
        0x0ec870a6,
        0x5d7e,
        0x4c22,
        [0x8c, 0xfc, 0x5b, 0xaa, 0xe0, 0x76, 0x16, 0xed],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct QueueDesc {
    kind: u32,
    priority: i32,
    flags: u32,
    nodes: u32,
}

/// The title reads the list type right after the header.
#[repr(C)]
struct Queue {
    object: Object,
    kind: u32,
    desc: QueueDesc,
    /// What the queue was given after a wait for a fence that had not been
    /// reached, in order; it runs when the fence gets there.
    held: std::sync::Mutex<Vec<Held>>,
}
const _: () = assert!(std::mem::offset_of!(Queue, kind) == 0x10);

/// One thing a waiting queue holds back.
enum Held {
    /// The queue waits for the fence (its address) to reach the value.
    Wait(usize, u64),
    /// A list of the next submission waits for a memory value.
    Value(crate::list::ValueWait),
    /// A submission: the lists' host sides, taken from the title's lists
    /// (which it may reset meanwhile), and the order they run in.
    Run(Vec<crate::list::Detached>, Vec<usize>),
    /// A signal of the queue's, due after what it holds before it.
    Signal(usize, u64),
}

/// The queues that hold something (their addresses).
static WAITING: std::sync::Mutex<Vec<usize>> = std::sync::Mutex::new(Vec::new());

fn lock<T>(mutex: &std::sync::Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|e| e.into_inner())
}

/// Whether queues wait for fences. `VICTORY_QUEUE_WAIT=0`: they do not,
/// and every submission runs when it is made (as before).
fn waits() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_QUEUE_WAIT").is_none_or(|v| v != "0"))
}

/// Whether a submission is held list by list: the lists before the first
/// one whose wait for a memory value is not met run at once, and each list
/// that waits is held with the lists after it, behind its own waits.
/// Holding a submission whole made the title's queues wait for each other:
/// a graphics submission was held for a value a compute list writes, and
/// that compute list for a value an earlier list of the same graphics
/// submission writes. Nothing moved until the present forced it, and the
/// title reached its present only after waiting about 2.5 s, every frame
/// (runs 27-30: 2.4-2.9 s from the last submission to the present call,
/// 13-32 ms before waits were honoured; the frame's main graphics
/// submissions, 88 lists, ran forced, the compute lists before them).
/// On by default; `VICTORY_SPLIT_WAITS=0` holds whole submissions, as
/// before.
fn split() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SPLIT_WAITS").is_none_or(|v| v != "0"))
}

/// Whether a list is cut into host lists at its waits for memory values
/// (`crate::list::cut`), and a queue runs a submission part by part: it
/// stands at each wait until the value is in memory, with everything
/// recorded before the wait run and its bottom-of-pipe writes done, as on
/// the console. Held list by list ([`split`]) a wait still held its whole
/// list: the title's lists are chains of jobs, each behind a wait for a
/// value another queue's list writes in the middle of its own chain
/// (frame 858 of run 33: a compute list of 433 commands with 13 waits;
/// graphics lists of the form "341 dispatches, wait, draws"), so two lists
/// each waited for a write behind the other's wait and only the present
/// moved them, in the wrong order.
/// On by default where waits are honoured list by list;
/// `VICTORY_CUT_WAITS=0` holds whole lists, as before.
pub(crate) fn cuts() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    waits() && split() && *ON.get_or_init(|| std::env::var_os("VICTORY_CUT_WAITS").is_none_or(|v| v != "0"))
}

/// Whether a present runs what queues still hold (on by default: a wait
/// is not kept across frames). `VICTORY_WAIT_FORCE=0` keeps it held: for
/// finding out whether the title's waits reach across its presents; a
/// wait nothing ever meets then stops the title for good.
fn forces() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WAIT_FORCE").is_none_or(|v| v != "0"))
}

/// A submission to a queue whose lists are cut at their waits ([`cuts`]).
/// The lists before the first one that waits run at once if the queue
/// holds nothing; the rest goes behind what the queue holds, part by part
/// (`crate::list::detach_parts`): the waits of a part, then its host
/// lists. [`release_held`] runs the queue's line as far as the values are
/// there, now and whenever a submission has run.
fn submit_cut(this: This, lists: &[This]) {
    let Some(host) = crate::host::host() else {
        return;
    };
    let first = if lock(&queue(this).held).is_empty() {
        lists
            .iter()
            .position(|&l| crate::list::cut_list(l))
            .unwrap_or(lists.len())
    } else {
        0
    };
    #[cfg(feature = "diagnostics")]
    crate::capture::op(this as usize, || {
        let named: Vec<String> = lists
            .iter()
            .map(|&l| match crate::list::host_list(l) {
                Some(h) => format!("{:#x}", std::ptr::from_ref(h) as usize),
                None => format!("title {l:?}"),
            })
            .collect();
        format!(
            "SUBMIT queue kind {:?} held {} lists {named:?} (the first {first} run at once, the rest part by part)",
            Some(queue(this).kind),
            first < lists.len()
        )
    });
    if first > 0 && crate::host::late() {
        // Sent to the card and not waited for: their host sides are taken
        // from the title's lists (which it may reset before they have run)
        // and come back, with their tables' slots, when they are settled.
        let (taken, order) = crate::list::detach(&lists[..first]);
        let _number = host.execute_late(taken, order);
        #[cfg(feature = "diagnostics")]
        crate::wait_order::sent(this as usize, _number);
    } else if first > 0 {
        let now: Vec<_> = lists[..first]
            .iter()
            .filter_map(|&l| crate::list::host_list(l))
            .collect();
        let _number = host.execute(&now);
        #[cfg(feature = "diagnostics")]
        crate::wait_order::sent(this as usize, _number);
        // They have run: their descriptor tables' slots are free again, as
        // on the path without cuts ([`execute`]). This path replaced that
        // one without the call, so the lists that run at once kept their
        // slots until the title's reset and the ring ran out as before
        // (run 45: 3,143 of 15,942 tables refused in one frame).
        crate::list::tables_done(&lists[..first]);
    }
    if first < lists.len() {
        let parts = crate::list::detach_parts(&lists[first..]);
        static SEEN: AtomicU64 = AtomicU64::new(0);
        if SEEN.fetch_add(1, Ordering::Relaxed) < 8 {
            tracing::info!(
                kind = queue(this).kind,
                lists = lists.len(),
                run_at_once = first,
                parts = parts.len(),
                waits = parts.iter().map(|p| p.0.len()).sum::<usize>(),
                "a submission is given to its queue part by part (its lists wait for memory values)"
            );
        }
        {
            let mut held = lock(&queue(this).held);
            for (waits, taken, order) in parts {
                held.extend(waits.into_iter().map(Held::Value));
                held.push(Held::Run(taken, order));
            }
        }
        let mut waiting = lock(&WAITING);
        if !waiting.contains(&(this as usize)) {
            waiting.push(this as usize);
        }
    }
    // What ran may be what another queue waits for, and what was just
    // given to the queue may be free to run already.
    release_held(false);
}

/// A submission to a queue that honours waits, list by list ([`split`]).
/// shortcut: a wait still holds its whole list, not only the commands
/// after it; and lists named twice among those held stay in one piece.
fn submit_split(this: This, lists: &[This]) {
    let Some(host) = crate::host::host() else {
        return;
    };
    let by = crate::list::waits_by_list(lists);
    // Behind what the queue already holds, nothing runs now.
    let cut = if lock(&queue(this).held).is_empty() {
        (0..lists.len())
            .find(|&i| by[i].iter().any(|w| !w.met()))
            .unwrap_or(lists.len())
    } else {
        0
    };
    #[cfg(feature = "diagnostics")]
    crate::capture::op(this as usize, || {
        let named: Vec<String> = lists
            .iter()
            .map(|&l| match crate::list::host_list(l) {
                Some(h) => format!("{:#x}", std::ptr::from_ref(h) as usize),
                None => format!("title {l:?}"),
            })
            .collect();
        format!(
            "SUBMIT queue kind {:?} held {} lists {named:?} (the first {cut} run at once)",
            Some(queue(this).kind),
            cut < lists.len()
        )
    });
    if cut > 0 {
        // Diagnostics: their waits are met (`crate::wait_order`).
        #[cfg(feature = "diagnostics")]
        passed_at_once(this, by[..cut].iter().flatten());
        let now: Vec<_> = lists[..cut]
            .iter()
            .filter_map(|&l| crate::list::host_list(l))
            .collect();
        let _number = host.execute(&now);
        #[cfg(feature = "diagnostics")]
        crate::wait_order::sent(this as usize, _number);
    }
    if cut < lists.len() {
        static SEEN: AtomicU64 = AtomicU64::new(0);
        if SEEN.fetch_add(1, Ordering::Relaxed) < 8 {
            tracing::info!(
                kind = queue(this).kind,
                lists = lists.len(),
                run_at_once = cut,
                waits = ?by[cut],
                "lists of a submission are held for a memory value"
            );
        }
        let rest = &lists[cut..];
        // A list's host side can be taken once.
        let twice = rest.iter().enumerate().any(|(i, l)| rest[..i].contains(l));
        let mut pieces: Vec<Held> = Vec::new();
        let mut from = cut;
        while from < lists.len() {
            // Up to the next list that waits for anything (met or not: it
            // is looked at again when its turn comes).
            let to = if twice {
                lists.len()
            } else {
                (from + 1..lists.len())
                    .find(|&i| !by[i].is_empty())
                    .unwrap_or(lists.len())
            };
            let waits: Vec<crate::list::ValueWait> = by[from..to].concat();
            pieces.extend(waits.into_iter().map(Held::Value));
            let (taken, order) = crate::list::detach(&lists[from..to]);
            pieces.push(Held::Run(taken, order));
            from = to;
        }
        lock(&queue(this).held).extend(pieces);
        let mut waiting = lock(&WAITING);
        if !waiting.contains(&(this as usize)) {
            waiting.push(this as usize);
        }
    }
    // What ran may be what another queue waits for, and what was just held
    // may be free to run already.
    release_held(false);
}

/// Adds `what()` to what the queue holds, if it holds anything (it waits
/// for a fence): whether it was added.
fn hold(this: This, what: impl FnOnce() -> Held) -> bool {
    if this.is_null() {
        return false;
    }
    let mut held = lock(&queue(this).held);
    if held.is_empty() {
        return false;
    }
    held.push(what());
    true
}

/// Runs what waiting queues hold as far as their fences have been reached
/// (`all`: all of it), each queue's in the order it was given. Called
/// where a fence may have moved: after a signal and after a submission (a
/// list's bottom-of-pipe write may be into a fence), never from inside
/// one.
pub(crate) fn release_held(all: bool) {
    // One caller at a time, so a queue's submissions keep their order.
    static RELEASING: std::sync::Mutex<()> = std::sync::Mutex::new(());
    if lock(&WAITING).is_empty() {
        return;
    }
    // `VICTORY_PAUSE_SAFE=1`: the pause is waited for here, holding no
    // lock, not in a submission below under ours.
    if pause_safe() {
        hold_while_asked(PauseSite::Release);
    }
    let _one = lock(&RELEASING);
    /// Marks this thread as running what queues hold while it lives.
    struct Releasing;
    impl Drop for Releasing {
        fn drop(&mut self) {
            RELEASING_HERE.with(|r| r.set(false));
        }
    }
    RELEASING_HERE.with(|r| r.set(true));
    let _releasing = Releasing;
    loop {
        let queues = lock(&WAITING).clone();
        let mut moved = false;
        for q in queues {
            // SAFETY: a live queue: one released is taken off the list.
            // shortcut: off the list, not out of this copy of it; a queue
            // the title releases for good while it still holds work, during
            // this loop, would be read after it is freed.
            let held = unsafe { &(*(q as *const Queue)).held };
            let mut held = lock(held);
            moved |= release_line(q, &mut held, all, &mut HostSink);
            if held.is_empty() {
                lock(&WAITING).retain(|&w| w != q);
            }
        }
        if !moved {
            break;
        }
    }
}

/// Diagnostics (`crate::wait_order`): queue `this` passed `waits`, all met,
/// without holding them (paths outside [`release_line`]).
#[cfg(feature = "diagnostics")]
fn passed_at_once<'a>(this: This, waits: impl Iterator<Item = &'a crate::list::ValueWait>) {
    use crate::wait_order::{Pass, Waited, passed};
    for w in waits {
        passed(this as usize, Waited::Value(*w), w.blind().map_or(Pass::Landed, Pass::Blind));
    }
}

/// What [`release_line`] asks of the rest of the layer and hands to it: the
/// fences and memory values a queue's line stands at, and the host queue
/// its submissions and signals go to. A trait so the order a line keeps can
/// be tested without a device.
trait Sink {
    /// The value fence `fence` (its address) has reached.
    fn reached(&mut self, fence: usize) -> u64;
    /// Whether `wait` may be passed now, and why; `None`: not yet.
    fn value(&mut self, wait: &crate::list::ValueWait) -> Option<crate::wait_order::Pass>;
    /// Whether a signal of `fence` to `value` or more has been sent to the
    /// host queue and not landed yet (diagnostics: only asked of a wait
    /// passed at a present).
    fn signal_ahead(&mut self, fence: usize, value: u64) -> bool;
    /// Queue `queue` passed a wait for `what` (why: `pass`).
    fn passed(&mut self, queue: usize, what: crate::wait_order::Waited, pass: crate::wait_order::Pass);
    /// Sends a held submission of queue `queue` to the host queue (`forced`:
    /// at a present, its waits not met); `rest` is what the queue holds
    /// behind it.
    fn run(&mut self, queue: usize, lists: Vec<crate::list::Detached>, order: Vec<usize>, forced: bool, rest: &[Held]);
    /// Queue `queue`'s signal of `fence` to `value`, behind what it sent.
    fn signal(&mut self, queue: usize, fence: usize, value: u64);
}

/// Runs queue `q`'s line `held` as far as its waits are met (`all`: all of
/// it), in order: whether anything moved.
fn release_line(q: usize, held: &mut Vec<Held>, all: bool, sink: &mut impl Sink) -> bool {
    use crate::wait_order::{Pass, Waited};
    let mut moved = false;
    loop {
        let pass = match held.first() {
            None => break,
            Some(&Held::Wait(fence, value)) => {
                if sink.reached(fence) >= value {
                    Some(Pass::Landed)
                } else if !all {
                    break;
                } else if sink.signal_ahead(fence, value) {
                    Some(Pass::Ahead)
                } else {
                    Some(Pass::Forced)
                }
            }
            Some(Held::Value(wait)) => match sink.value(wait) {
                Some(pass) => Some(pass),
                None if !all => break,
                None => Some(Pass::Forced),
            },
            Some(_) => None,
        };
        match held.remove(0) {
            Held::Wait(fence, value) => {
                if let Some(pass) = pass {
                    sink.passed(q, Waited::Fence(fence, value), pass);
                }
            }
            Held::Value(wait) => {
                // Passed at a present without being met: what the queue
                // stood at.
                if pass == Some(Pass::Forced) {
                    static SEEN: AtomicU64 = AtomicU64::new(0);
                    if SEEN.fetch_add(1, Ordering::Relaxed) < 16 {
                        tracing::warn!(
                            queue = format_args!("{q:#x}"),
                            ?wait,
                            "a wait for a memory value was not met at a present: the queue runs on"
                        );
                    }
                }
                if let Some(pass) = pass {
                    sink.passed(q, Waited::Value(wait), pass);
                }
            }
            Held::Run(lists, order) => sink.run(q, lists, order, all, held),
            Held::Signal(fence, value) => sink.signal(q, fence, value),
        }
        moved = true;
    }
    moved
}

/// The layer's [`Sink`]: title fences and memory, the host queue.
struct HostSink;

impl Sink for HostSink {
    fn reached(&mut self, fence: usize) -> u64 {
        crate::fence::completed(fence as This)
    }

    fn value(&mut self, wait: &crate::list::ValueWait) -> Option<crate::wait_order::Pass> {
        use crate::wait_order::Pass;
        // A queue may pass `wait` if memory holds the value or, with
        // submissions sent to the card without a wait
        // (`crate::host::late`), it will once those in the air have run.
        if wait.met() {
            #[cfg(feature = "diagnostics")]
            if let Some(why) = wait.blind() {
                return Some(Pass::Blind(why));
            }
            return Some(Pass::Landed);
        }
        (crate::host::late() && crate::host::late_met(wait)).then_some(Pass::Ahead)
    }

    fn signal_ahead(&mut self, fence: usize, value: u64) -> bool {
        #[cfg(feature = "diagnostics")]
        return crate::host::late_signal_ahead(fence, value);
        #[cfg(not(feature = "diagnostics"))]
        {
            let _ = (fence, value);
            false
        }
    }

    fn passed(&mut self, queue: usize, what: crate::wait_order::Waited, pass: crate::wait_order::Pass) {
        #[cfg(feature = "diagnostics")]
        crate::wait_order::passed(queue, what, pass);
        #[cfg(not(feature = "diagnostics"))]
        let _ = (queue, what, pass);
    }

    fn run(&mut self, q: usize, lists: Vec<crate::list::Detached>, order: Vec<usize>, all: bool, held: &[Held]) {
        #[cfg(feature = "diagnostics")]
        crate::capture::op(q, || {
            format!(
                "RUN held submission of {} lists (forced {all})",
                order.len()
            )
        });
        // Diagnostics: the part behind this one stands at
        // waits that are met already, so the two could have
        // been one host submission (one wait for the card,
        // each range shaders write compared once).
        #[cfg(feature = "diagnostics")]
        {
            let waits = held.iter().take_while(|h| matches!(h, Held::Value(_))).count();
            if waits > 0
                && matches!(held.get(waits), Some(Held::Run(..)))
                && held[..waits].iter().all(|h| matches!(h, Held::Value(w) if w.met()))
            {
                crate::copystat::add(crate::copystat::C::PartsTogether, 1);
            }
        }
        #[cfg(not(feature = "diagnostics"))]
        let _ = held;
        // What goes to the card from here is queue `q`'s
        // (card stamps, off unless asked for).
        // SAFETY: a live queue ([`release_held`] holds its line).
        let _stamps = crate::card_stamp::title_queue(unsafe { (*(q as *const Queue)).kind });
        if crate::host::late()
            && let Some(host) = crate::host::host()
        {
            // Not waited for: the host keeps the lists
            // until they are settled.
            let _number = host.execute_late(lists, order);
            #[cfg(feature = "diagnostics")]
            crate::wait_order::sent(q, _number);
        } else {
            let ran = {
                let runs: Vec<&crate::host::HostList> =
                    order.iter().map(|&i| lists[i].host()).collect();
                crate::host::host().map(|host| host.execute(&runs))
            };
            // They have run: their host lists are used again.
            if let Some(_number) = ran {
                #[cfg(feature = "diagnostics")]
                crate::wait_order::sent(q, _number);
                crate::list::recycle(lists, &order);
            }
        }
        if all {
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::Forced, 1);
            static ONCE: AtomicBool = AtomicBool::new(false);
            if !ONCE.swap(true, Ordering::Relaxed) {
                tracing::warn!(
                    "a queue still held a submission at a present: its fence was not reached"
                );
            }
        }
    }

    // Behind what was sent to the card and not waited
    // for, if anything was.
    fn signal(&mut self, _queue: usize, fence: usize, value: u64) {
        if !crate::host::late_signal(fence, value) {
            crate::fence::set(fence as This, value);
        }
        #[cfg(feature = "diagnostics")]
        crate::wait_order::signalled(fence, value);
    }
}

/// For the watchdog (`crate::host`'s stall line): the queues that hold
/// something, and what each stands at, in words. Locks are only tried.
pub(crate) fn holding() -> String {
    let Ok(waiting) = WAITING.try_lock() else {
        return "(their list's lock is held)".into();
    };
    if waiting.is_empty() {
        return "none".into();
    }
    waiting
        .iter()
        .map(|&q| {
            // SAFETY: a live queue: one released is taken off the list.
            let held = unsafe { &(*(q as *const Queue)).held };
            let Ok(held) = held.try_lock() else {
                return format!("{q:#x}: its lock is held");
            };
            let first = match held.first() {
                Some(Held::Wait(fence, value)) => {
                    let now = crate::fence::completed(*fence as This);
                    format!("a wait for fence {fence:#x} to reach {value} (now {now})")
                }
                Some(Held::Value(wait)) => format!("a wait for a memory value {wait:?}"),
                Some(Held::Run(_, order)) => format!("a submission of {} lists", order.len()),
                Some(Held::Signal(fence, value)) => format!("a signal of fence {fence:#x} to {value}"),
                None => "nothing".into(),
            };
            format!("{q:#x} holds {} things, first {first}", held.len())
        })
        .collect::<Vec<_>>()
        .join(", ")
}

fn queue<'a>(this: This) -> &'a Queue {
    // SAFETY: called from queue methods only.
    unsafe { &*this.cast::<Queue>() }
}

pub(crate) extern "win64" fn create(
    _: This,
    desc: *const QueueDesc,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    tracing::debug!(?desc, "command queue");
    let queue = Box::new(Queue {
        object: if crate::device::newer() {
            Object::new(&NEWER_FUNCTIONS)
        } else {
            Object::new(&FUNCTIONS)
        },
        kind: desc.kind,
        desc,
        held: Default::default(),
    });
    object::hand_out(QUEUE, queue, iid, &QUEUE_IIDS, out)
}

/// The console's queue description: an engine or pipe and a queue on it
/// in place of PC's priority and node mask.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct QueueDescX {
    kind: u32,
    flags: u32,
    engine_or_pipe: u32,
    queue: u32,
}

/// Device method `CreateCommandQueueX`. The host picks engines itself, so
/// the queue is created as on PC.
pub(crate) extern "win64" fn create_x(
    this: This,
    desc: *const QueueDescX,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&x) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    tracing::debug!(desc = ?x, "console command queue");
    let desc = QueueDesc {
        kind: x.kind,
        priority: 0,
        flags: x.flags,
        nodes: 1,
    };
    create(this, &desc, iid, out)
}

extern "win64" fn query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    object::answer(
        QUEUE,
        iid,
        object::is(iid, &QUEUE_IIDS).then_some(this),
        out,
    )
}
extern "win64" fn release(this: This) -> u32 {
    // Off the waiting list before the queue is freed: the readers that
    // reach its `held` through the list ([`holding`], [`outstanding`]) do
    // so under the list's lock.
    object::release_boxed_then::<Queue>(this, || lock(&WAITING).retain(|&q| q != this as usize))
}

/// `VICTORY_PAUSE_FILE`: while that file exists the title's submissions
/// and presents wait here, so the host GPU goes idle; the window's own
/// thread goes on answering the desktop. The launcher's watchdog makes the
/// file while the GPU is too hot (stopping the whole process instead
/// makes the desktop report the window as not responding).
///
/// Also at the start of every host submission (`crate::host`): with
/// submissions sent ahead (`crate::host::late`) a thread of ours runs what
/// queues held once flights land, and any title thread's fence signal
/// runs what waited for it; neither came through the queue's calls, so the
/// card was given work all through a pause. Work already on the card when
/// the file appears still runs to its end (a frame at most).
///
/// `site` is where the caller waits, for the pause line ([`pause_line`])
/// and the line said at each resume; with no file there nothing else is
/// done (a run that never pauses is as before). `VICTORY_PAUSE_SAFE=1`
/// ([`pause_safe`]): a submission made while this thread runs what queues
/// hold (under the release lock and a queue's lock) does not wait (the
/// release waits at its start instead, holding nothing), and a present
/// settles what is in the air before it waits.
pub(crate) fn hold_while_asked(site: PauseSite) {
    static FILE: std::sync::OnceLock<Option<std::path::PathBuf>> = std::sync::OnceLock::new();
    let file = FILE.get_or_init(|| std::env::var_os("VICTORY_PAUSE_FILE").map(Into::into));
    let Some(file) = file else { return };
    if !file.exists() {
        return;
    }
    let safe = pause_safe();
    if safe && site == PauseSite::Present {
        // Nothing of ours in the air while the card idles.
        crate::host::settle_for_present();
    }
    hold_on(file, site, safe, &PAUSE_STATS, outstanding);
    // A host GPU failure found during the hold: nothing more goes to the
    // driver from here (`victory_loader::ending`).
    use victory_loader::ending::Site;
    crate::host::ending_guard(match site {
        PauseSite::Execute | PauseSite::Submit | PauseSite::Release => Site::Submit,
        PauseSite::Present => Site::Present,
        PauseSite::Prebuild => Site::Pipelines,
    });
}

/// Where a thread waits for the pause file to go ([`hold_while_asked`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PauseSite {
    /// The top of a title queue's `ExecuteCommandLists`.
    Execute,
    /// The top of a present.
    Present,
    /// The top of a host submission (`crate::host`).
    Submit,
    /// The top of running what queues hold ([`release_held`];
    /// `VICTORY_PAUSE_SAFE=1` only).
    Release,
    /// A pipeline prebuild worker (`crate::pipeline::prebuild`).
    Prebuild,
}

const PAUSE_SITES: [(PauseSite, &str); 5] = [
    (PauseSite::Execute, "queue execute"),
    (PauseSite::Present, "present"),
    (PauseSite::Submit, "host submission"),
    (PauseSite::Release, "release of what queues hold"),
    (PauseSite::Prebuild, "pipeline prebuild"),
];

/// `VICTORY_PAUSE_SAFE=1`: no thread waits for the pause file while it
/// holds the release lock or a queue's lock ([`hold_while_asked`]). Unset:
/// as before.
fn pause_safe() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_PAUSE_SAFE").as_deref() == Ok("1"))
}

thread_local! {
    /// Whether this thread runs what queues hold ([`release_held`]): it
    /// holds the release lock and, for each queue in turn, its lock.
    static RELEASING_HERE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// What was outstanding when a hold began: submissions sent past the host
/// fence's completed value, submissions started and not finished, title
/// submissions queues hold (recorded and not sent) and queues whose lock
/// was taken (not counted), and whether this thread held the release lock.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Outstanding {
    pub(crate) sent_ahead: u64,
    pub(crate) unfinished: u64,
    pub(crate) held_runs: u64,
    pub(crate) queues_locked: u64,
    pub(crate) under_release: bool,
}

fn outstanding() -> Outstanding {
    let (sent_ahead, unfinished) = crate::host::outstanding();
    let (mut held_runs, mut queues_locked) = (0, 0);
    // Locks only tried: this thread may hold one of them.
    match WAITING.try_lock() {
        Ok(waiting) => {
            for &q in waiting.iter() {
                // SAFETY: a live queue: one released is taken off the list.
                let held = unsafe { &(*(q as *const Queue)).held };
                match held.try_lock() {
                    Ok(held) => held_runs += held.iter().filter(|h| matches!(h, Held::Run(..))).count() as u64,
                    Err(_) => queues_locked += 1,
                }
            }
        }
        Err(_) => queues_locked += 1,
    }
    let under_release = RELEASING_HERE.with(|r| r.get());
    Outstanding { sent_ahead, unfinished, held_runs, queues_locked, under_release }
}

/// The pause line's counters ([`pause_line`]): holds, by site, their
/// milliseconds and the longest, holds begun under the release lock,
/// holds skipped there (`VICTORY_PAUSE_SAFE=1`), the most outstanding at a
/// hold's start ([`Outstanding`]), frames presented during holds; and
/// since the last line, and the last resume's moment and frame.
///
/// With `VICTORY_PAUSE_SAFE=1` "begun under the release lock" is 0 by
/// construction (a submission there is skipped before it is counted; the
/// release waits before it takes the lock): what shows the switch engaged
/// is "skipped there" and the holds at "release of what queues hold". And
/// "frames presented during" a hold counts presents by other threads only
/// (a thread holding at a present has not presented yet).
pub(crate) struct PauseStats {
    holds: AtomicU64,
    by_site: [AtomicU64; 5],
    ms: AtomicU64,
    longest: AtomicU64,
    under_release: AtomicU64,
    skipped: AtomicU64,
    sent_ahead: AtomicU64,
    unfinished: AtomicU64,
    held_runs: AtomicU64,
    frames_during: AtomicU64,
    in_all: AtomicU64,
    resumed_ms: AtomicU64,
    resumed_frame: AtomicU64,
}

impl PauseStats {
    pub(crate) const fn new() -> PauseStats {
        PauseStats {
            holds: AtomicU64::new(0),
            by_site: [const { AtomicU64::new(0) }; 5],
            ms: AtomicU64::new(0),
            longest: AtomicU64::new(0),
            under_release: AtomicU64::new(0),
            skipped: AtomicU64::new(0),
            sent_ahead: AtomicU64::new(0),
            unfinished: AtomicU64::new(0),
            held_runs: AtomicU64::new(0),
            frames_during: AtomicU64::new(0),
            in_all: AtomicU64::new(0),
            resumed_ms: AtomicU64::new(0),
            resumed_frame: AtomicU64::new(0),
        }
    }
}

static PAUSE_STATS: PauseStats = PauseStats::new();

/// Waits while `file` exists, at `site`, counting into `stats`: the hold
/// itself ([`hold_while_asked`]). With `safe`, a host submission made under
/// the release lock does not wait (counted).
fn hold_on(
    file: &std::path::Path,
    site: PauseSite,
    safe: bool,
    stats: &PauseStats,
    outstanding: impl FnOnce() -> Outstanding,
) {
    if safe && site == PauseSite::Submit && RELEASING_HERE.with(|r| r.get()) {
        stats.skipped.fetch_add(1, Ordering::Relaxed);
        return;
    }
    let at = outstanding();
    let thread = crate::host::thread_id();
    tracing::info!(thread, ?site, "paused: the pause file is there");
    let frame = FRAMES.load(Ordering::Relaxed);
    let began = std::time::Instant::now();
    {
        let _noted = crate::stall::begin("the pause file to go (VICTORY_PAUSE_FILE)", 0);
        while file.exists() {
            std::thread::sleep(std::time::Duration::from_millis(50));
        }
    }
    let ms = began.elapsed().as_millis() as u64;
    let during = FRAMES.load(Ordering::Relaxed).saturating_sub(frame);
    stats.holds.fetch_add(1, Ordering::Relaxed);
    stats.in_all.fetch_add(1, Ordering::Relaxed);
    let index = PAUSE_SITES.iter().position(|&(s, _)| s == site).unwrap_or(0);
    stats.by_site[index].fetch_add(1, Ordering::Relaxed);
    stats.ms.fetch_add(ms, Ordering::Relaxed);
    stats.longest.fetch_max(ms, Ordering::Relaxed);
    stats.under_release.fetch_add(u64::from(at.under_release), Ordering::Relaxed);
    stats.sent_ahead.fetch_max(at.sent_ahead, Ordering::Relaxed);
    stats.unfinished.fetch_max(at.unfinished, Ordering::Relaxed);
    stats.held_runs.fetch_max(at.held_runs, Ordering::Relaxed);
    stats.frames_during.fetch_add(during, Ordering::Relaxed);
    stats.resumed_ms.store(crate::host::now_ms() + 1, Ordering::Relaxed);
    stats.resumed_frame.store(crate::frame::current(), Ordering::Relaxed);
    tracing::info!(
        thread,
        "resumed: the pause file is gone; pause: held {ms} ms at the {}; when it began: {} submissions sent past the \
         completed host fence, {} started and not finished, {} title submissions held by queues ({} queues' locks \
         busy, not counted), under the release lock {}; frames presented during it {during}",
        PAUSE_SITES[index].1,
        at.sent_ahead,
        at.unfinished,
        at.held_runs,
        at.queues_locked,
        if at.under_release { "yes" } else { "no" },
    );
}

/// The pause line's text of `stats` since the last one, taken; `None`
/// before the first hold (a run that never pauses says nothing).
fn pause_text(stats: &PauseStats) -> Option<String> {
    if stats.in_all.load(Ordering::Relaxed) == 0 {
        return None;
    }
    let take = |n: &AtomicU64| n.swap(0, Ordering::Relaxed);
    let sites: Vec<String> =
        PAUSE_SITES.iter().zip(&stats.by_site).map(|((_, name), n)| format!("{name} {}", take(n))).collect();
    Some(format!(
        "pause holds since the last line {} (in all {}): {} ms held, the longest {} ms; by site: {}; begun under the \
         release lock {}, skipped there {} (VICTORY_PAUSE_SAFE={}); at their start the most: submissions sent past the \
         completed host fence {}, started and not finished {}, title submissions held by queues {}; frames presented \
         during holds {}",
        take(&stats.holds),
        stats.in_all.load(Ordering::Relaxed),
        take(&stats.ms),
        take(&stats.longest),
        sites.join(", "),
        take(&stats.under_release),
        take(&stats.skipped),
        u8::from(pause_safe()),
        take(&stats.sent_ahead),
        take(&stats.unfinished),
        take(&stats.held_runs),
        take(&stats.frames_during),
    ))
}

/// Every 5 s once the run has paused (never before): the pause holds since
/// the last line ([`PauseStats`]).
pub(crate) fn pause_line() {
    static LAST: AtomicU64 = AtomicU64::new(0);
    let now = crate::host::now_ms();
    let last = LAST.load(Ordering::Relaxed);
    if now < last + 5_000 || PAUSE_STATS.in_all.load(Ordering::Relaxed) == 0 {
        return;
    }
    LAST.store(now, Ordering::Relaxed);
    if let Some(text) = pause_text(&PAUSE_STATS) {
        tracing::info!("{text}");
    }
}

/// For the device-loss line: how long ago the last pause ended, in
/// milliseconds and frames, or that none did.
pub(crate) fn pause_since_text() -> String {
    let at = PAUSE_STATS.resumed_ms.load(Ordering::Relaxed);
    if at == 0 {
        return "no pause has ended so far".into();
    }
    format!(
        "the last pause ended {} ms and {} frames ago ({} pauses in all)",
        crate::host::now_ms().saturating_sub(at - 1),
        crate::frame::current().saturating_sub(PAUSE_STATS.resumed_frame.load(Ordering::Relaxed)),
        PAUSE_STATS.in_all.load(Ordering::Relaxed)
    )
}

/// Runs the lists' host lists and waits for them (decision 0007). A queue
/// that waits for a fence keeps them until the fence is reached.
pub(crate) extern "win64" fn execute(this: This, count: u32, lists: *const This) {
    if lists.is_null() {
        return;
    }
    hold_while_asked(PauseSite::Execute);
    if let Some(host) = crate::host::host() {
        // What goes to the card from here is this queue's (card stamps,
        // off unless asked for).
        let _stamps = (!this.is_null()).then(|| crate::card_stamp::title_queue(queue(this).kind));
        // SAFETY: the title passes `count` lists.
        let lists = unsafe { std::slice::from_raw_parts(lists, count as usize) };
        if cuts() && !this.is_null() {
            submit_cut(this, lists);
            return;
        }
        if waits() && split() && !this.is_null() {
            submit_split(this, lists);
            return;
        }
        // Diagnostics: the lists' waits for memory values that are met, or,
        // with `VICTORY_QUEUE_WAIT=0`, not held (`crate::wait_order`); one
        // held below is counted when it is passed (`release_line`).
        // shortcut: memory is looked at apart from the look below; a value
        // that lands between the two is counted neither way.
        #[cfg(feature = "diagnostics")]
        if !this.is_null() {
            let waits_now = crate::list::waits_of(lists);
            let (met, not): (Vec<_>, Vec<_>) = waits_now.into_iter().partition(|w| w.looks_met());
            passed_at_once(this, met.iter());
            if !waits() {
                use crate::wait_order::{Pass, Waited, passed};
                for w in not {
                    passed(this as usize, Waited::Value(w), Pass::NotHeld);
                }
            }
        }
        // A list that waits for a memory value not there yet: the queue
        // holds the submission, as it does behind a fence.
        if waits() && !this.is_null() {
            let unmet = crate::list::unmet_waits(lists);
            if !unmet.is_empty() {
                static SEEN: AtomicU64 = AtomicU64::new(0);
                if SEEN.fetch_add(1, Ordering::Relaxed) < 8 {
                    tracing::info!(kind = queue(this).kind, ?unmet, "a submission is held for a memory value");
                }
                lock(&queue(this).held).extend(unmet.into_iter().map(Held::Value));
                let mut waiting = lock(&WAITING);
                if !waiting.contains(&(this as usize)) {
                    waiting.push(this as usize);
                }
            }
        }
        let kept = hold(this, || {
            let (taken, order) = crate::list::detach(lists);
            Held::Run(taken, order)
        });
        // Diagnostics: the order submissions are made in, next to the
        // commands of the frame's `ops` file (which are in recording order).
        #[cfg(feature = "diagnostics")]
        crate::capture::op(this as usize, || {
            let kind = (!this.is_null()).then(|| queue(this).kind);
            // The lists as the frame's other lines name them (their host sides).
            let named: Vec<String> = lists
                .iter()
                .map(|&l| match crate::list::host_list(l) {
                    Some(h) => format!("{:#x}", std::ptr::from_ref(h) as usize),
                    None => format!("title {l:?}"),
                })
                .collect();
            format!("SUBMIT queue kind {kind:?} held {kept} lists {named:?}")
        });
        if kept {
            return;
        }
        let host_lists: Vec<_> = lists
            .iter()
            .filter_map(|&l| crate::list::host_list(l))
            .collect();
        let _number = host.execute(&host_lists);
        #[cfg(feature = "diagnostics")]
        crate::wait_order::sent(this as usize, _number);
        crate::list::tables_done(lists);
        // What the lists wrote at the bottom of the pipe may be a fence
        // another queue waits for.
        release_held(false);
        return;
    }
    let _ = this;
    static ONCE: AtomicBool = AtomicBool::new(false);
    if !ONCE.swap(true, Ordering::Relaxed) {
        tracing::warn!(count, "command lists submitted; no host GPU runs them");
    }
}

/// A present plane as the title lays it out
/// (`D3D12XBOX_PRESENT_PLANE_PARAMETERS`), [`PLANE_STRIDE`] bytes, so a
/// second plane starts at +0x48: so the ports that show Series S's two
/// planes read them (trustno1-coder/VIctory-NVIDIA's `second_plane`,
/// VertexArchitect's `PLANE_STRIDE`, upstream's `Plane`). They read only
/// the frame token (+0x00), the resource count (+0x08) and the resources
/// (+0x10). The rest is our reading, a guess the plane log shows: the
/// resources' source rectangles (`RECT`s, +0x18) and destination
/// placements (four words each, +0x20), both optional and one per
/// resource, colour space (+0x28) and flags (+0x2c). What the last 24
/// bytes hold is not known; they are logged.
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct Plane {
    token: u64,
    count: u32,
    resources: *const This,
    source_rects: *const [i32; 4],
    placements: *const [u32; 4],
    colour_space: u32,
    flags: u32,
    rest: [u64; 3],
}

/// The bytes from one plane's record to the next in a present.
const PLANE_STRIDE: usize = 0x48;
const _: () = assert!(size_of::<Plane>() == PLANE_STRIDE);
const _: () = assert!(std::mem::offset_of!(Plane, count) == 0x08);
const _: () = assert!(std::mem::offset_of!(Plane, resources) == 0x10);
const _: () = assert!(std::mem::offset_of!(Plane, source_rects) == 0x18);
const _: () = assert!(std::mem::offset_of!(Plane, placements) == 0x20);
const _: () = assert!(std::mem::offset_of!(Plane, colour_space) == 0x28);
const _: () = assert!(std::mem::offset_of!(Plane, rest) == 0x30);

/// Planes read at most, and the resource count past which a record is
/// not believed (the title presents one plane on Series X, two on
/// Series S, of one resource each).
const MAX_PLANES: usize = 4;
const MAX_PLANE_RESOURCES: u32 = 8;

/// A present plane as shown: its first resource (as the ports take it),
/// with that resource's rectangles where given.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct PlaneLayer {
    /// The plane's place in the title's array.
    plane: usize,
    token: u64,
    /// Resources the plane lists (only the first is shown).
    count: u32,
    resource: This,
    source: Option<[i32; 4]>,
    place: Option<[u32; 4]>,
    colour_space: u32,
    flags: u32,
    rest: [u64; 3],
}

// SAFETY: the resource is only compared and looked up (`log_planes` keeps
// the last planes to compare), never dereferenced from another thread.
unsafe impl Send for PlaneLayer {}

/// Whether a plane record is believed: it lists at least one resource
/// and not more than [`MAX_PLANE_RESOURCES`], from a list that is there.
/// Records read at the wrong stride land on rectangle pointers and
/// colour space words, and are not.
fn believable(plane: &Plane) -> bool {
    (1..=MAX_PLANE_RESOURCES).contains(&plane.count) && !plane.resources.is_null()
}

/// The layers of the present's `planes` planes at `at` ([`PLANE_STRIDE`]
/// bytes apart), in order: each plane's first resource, with its source
/// rectangle and placement where given. A record not believed, a list
/// that cannot be read, a null resource or one an earlier plane showed
/// is left out; also the number of records not believed.
fn plane_layers(planes: u32, at: *const Plane) -> (Vec<PlaneLayer>, usize) {
    let records = crate::present::title_array(at, (planes as usize).min(MAX_PLANES)).unwrap_or_default();
    let mut out: Vec<PlaneLayer> = Vec::new();
    let mut refused = 0;
    for (p, plane) in records.iter().enumerate() {
        if !believable(plane) {
            refused += 1;
            continue;
        }
        let Some(&[resource]) = crate::present::title_array(plane.resources, 1).as_deref() else {
            continue;
        };
        if resource.is_null() || out.iter().any(|l| l.resource == resource) {
            continue;
        }
        fn first<T: Copy>(at: *const T) -> Option<T> {
            crate::present::title_array(at, 1).and_then(|v| v.first().copied())
        }
        out.push(PlaneLayer {
            plane: p,
            token: plane.token,
            count: plane.count,
            resource,
            source: first(plane.source_rects),
            place: first(plane.placements),
            colour_space: plane.colour_space,
            flags: plane.flags,
            rest: plane.rest,
        });
    }
    (out, refused)
}

/// Warns once of a present plane record not believed, with its words.
fn refused_once(planes: u32, at: *const Plane) {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let words = crate::present::title_array(at.cast::<[u64; PLANE_STRIDE / 8]>(), (planes as usize).min(MAX_PLANES));
        tracing::warn!(
            planes,
            stride = PLANE_STRIDE,
            "present planes: a plane record not believed (no resources, or more than {MAX_PLANE_RESOURCES}); \
             it is not shown. The records' words: {words:#x?}"
        );
    });
}

/// Logs the present's planes when what is shown changes (the first 32
/// changes, then every power of two; the resources and tokens themselves
/// change every frame and are not counted): each plane with its host
/// texture's size and format, source rectangle (as given, and in texels),
/// placement (raw words, and as fractions when they read as such), where
/// it goes in the window, colour space, flags and the record's last words.
fn log_planes(planes: &[PlaneLayer], window: (u32, u32), frame: u64) {
    type Key = (usize, u32, Option<(u32, u32, i32)>, Option<[i32; 4]>, Option<[u32; 4]>, u32, u32, [u64; 3]);
    let described: Vec<_> = planes
        .iter()
        .map(|p| {
            let size = crate::resource::host_resource(p.resource).map(|t| {
                // SAFETY: a live resource.
                let d = unsafe { t.GetDesc() };
                (d.Width as u32, d.Height, d.Format.0)
            });
            (p, size)
        })
        .collect();
    let key: Vec<Key> = described
        .iter()
        .map(|(p, size)| (p.plane, p.count, *size, p.source, p.place, p.colour_space, p.flags, p.rest))
        .collect();
    static LAST: std::sync::Mutex<(Vec<Key>, u64)> = std::sync::Mutex::new((Vec::new(), 0));
    let mut last = lock(&LAST);
    if last.0 == key {
        return;
    }
    last.0 = key;
    last.1 += 1;
    let changes = last.1;
    drop(last);
    if changes > 32 && !changes.is_power_of_two() {
        return;
    }
    let (ww, wh) = window;
    let mut text = String::new();
    for (i, (p, size)) in described.iter().enumerate() {
        let role = match (i, crate::present::compose()) {
            (0, _) => "shown first",
            (_, true) => "laid over",
            (_, false) => "not shown (VICTORY_COMPOSE=0)",
        };
        text += &format!(
            "[plane {} ({role}) token {:#x}, {} resource(s), first {:?}: colour space {}, flags {:#x}, ",
            p.plane, p.token, p.count, p.resource, p.colour_space, p.flags
        );
        match size {
            Some((w, h, f)) => {
                text += &format!("{w}x{h} format {f}, source {:?}", p.source);
                let texels = crate::present::texels(p.source, *w, *h);
                text += &format!(" = texels {texels:?}");
                if let Some(words) = p.place {
                    text += &format!(", placement {words:#x?} = {:?}", words.map(f32::from_bits));
                }
                let place = crate::present::placement(p.place);
                match crate::present::fractions(place) {
                    Some(f) => text += &format!(" (fractions {f:?})"),
                    None => text += " (no placement taken: the shape is kept)",
                }
                let dest = crate::present::destination(texels, place, ww, wh);
                text += &format!(", into {dest:?} of {ww}x{wh}");
            }
            None => text += "no host texture",
        }
        text += &format!(", words +0x30 {:#x?}] ", p.rest);
    }
    tracing::info!(
        frame,
        planes = planes.len(),
        changes,
        rects = crate::present::enabled(),
        compose = crate::present::compose(),
        "present planes: {text}"
    );
}
/// Submission tagged with the frame it belongs to `(count, lists, frame
/// token, flags)`; frames are paced elsewhere, so it runs as a plain one.
pub(crate) extern "win64" fn execute_x(this: This, count: u32, lists: *const This, _token: u64, _flags: u32) {
    execute(this, count, lists);
}
/// Signal with sync settings for the top and bottom of the pipe; our
/// submissions are complete when they return, so it signals at once.
pub(crate) extern "win64" fn signal2_x(
    this: This,
    fence: This,
    value: u64,
    _bottom: *const u8,
    _top: *const u8,
) -> HRESULT {
    signal(this, fence, value)
}
/// Markers and events only matter to profilers.
extern "win64" fn marker(_: This) {}
pub(crate) extern "win64" fn signal(this: This, fence: This, value: u64) -> HRESULT {
    if fence.is_null() {
        return E_INVALIDARG;
    }
    // A queue that waits signals after what it holds.
    if hold(this, || Held::Signal(fence as usize, value)) {
        return S_OK;
    }
    // Behind the submissions sent to the card and not waited for: the
    // fence is set when they are settled.
    if crate::host::late_signal(fence as usize, value) {
        // Diagnostics: behind the host submissions sent so far (the fence's
        // own signal below counts itself).
        #[cfg(feature = "diagnostics")]
        crate::wait_order::signalled(fence as usize, value);
        return S_OK;
    }
    let _ = this;
    crate::fence::signal(fence, value)
}
/// From here on the queue runs nothing it is given until `fence` reaches
/// `value`: how the console orders work between queues (the title's
/// compute queue waits for the depth the graphics queue draws). Our
/// submissions run when they are made, so a wait for a value already
/// reached is nothing; otherwise what the queue is given next is held
/// ([`Held`]) until a signal or a list's bottom-of-pipe write gets the
/// fence there.
pub(crate) extern "win64" fn wait(this: This, fence: This, value: u64) -> HRESULT {
    if fence.is_null() {
        return E_INVALIDARG;
    }
    if !this.is_null() {
        let now = crate::fence::completed(fence);
        // Whether the title uses this at all (the first calls).
        {
            static CALLS: AtomicU64 = AtomicU64::new(0);
            if CALLS.fetch_add(1, Ordering::Relaxed) < 8 {
                tracing::info!(kind = queue(this).kind, now, value, "a queue is told to wait for a fence");
            }
        }
        #[cfg(feature = "diagnostics")]
        crate::capture::op(this as usize, || format!("WAIT queue kind {} for fence {fence:?} value {value} (now {now})", queue(this).kind));
        let behind = {
            let mut held = lock(&queue(this).held);
            let behind = !held.is_empty() || now < value;
            if behind && waits() {
                held.push(Held::Wait(fence as usize, value));
            }
            behind
        };
        if behind {
            static SEEN: AtomicU64 = AtomicU64::new(0);
            if SEEN.fetch_add(1, Ordering::Relaxed) < 8 {
                tracing::info!(
                    kind = queue(this).kind,
                    now,
                    value,
                    held = waits(),
                    "a queue waits for a fence not reached yet"
                );
            }
        }
        // Diagnostics: a wait not held lets the queue's next submission go
        // before what it waits for (`crate::wait_order`).
        #[cfg(feature = "diagnostics")]
        if !waits() && now < value {
            use crate::wait_order::{Pass, Waited, passed};
            passed(this as usize, Waited::Fence(fence as usize, value), Pass::NotHeld);
        }
        if behind && waits() {
            {
                let mut waiting = lock(&WAITING);
                if !waiting.contains(&(this as usize)) {
                    waiting.push(this as usize);
                }
            }
            // The fence may have got there meanwhile.
            release_held(false);
        }
    }
    let _ = (this, value);
    S_OK
}
/// Ticks per second of GPU timestamps (see [`Written::GpuTimestamp`]).
extern "win64" fn timestamp_frequency(_: This, out: *mut u64) -> HRESULT {
    if out.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: checked non-null.
    unsafe { out.write(TIMESTAMP_FREQUENCY) };
    S_OK
}
const TIMESTAMP_FREQUENCY: u64 = 100_000_000;

/// What a list's bottom-of-pipe write stores when the list has run.
#[derive(Debug, Clone, Copy)]
pub(crate) enum Written {
    Value(u64),
    /// The GPU clock: [`TIMESTAMP_FREQUENCY`] ticks per second since the
    /// process started (our GPU work is done on the CPU's timeline).
    GpuTimestamp,
    /// The CPU's performance counter.
    SystemTimestamp,
}

impl Written {
    /// Stores the low `bytes` (4 or 8) of the value at `at`.
    pub(crate) fn write(self, at: *mut u8, bytes: usize) {
        let value = match self {
            Written::Value(v) => v,
            Written::GpuTimestamp => {
                static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
                let elapsed = START.get_or_init(std::time::Instant::now).elapsed();
                (elapsed.as_nanos() / (1_000_000_000 / u128::from(TIMESTAMP_FREQUENCY))) as u64
            }
            Written::SystemTimestamp => system_timestamp(),
        };
        // SAFETY: the title names writable GPU memory (unified with ours).
        unsafe {
            if bytes == 4 {
                at.cast::<u32>().write_unaligned(value as u32);
            } else {
                at.cast::<u64>().write_unaligned(value);
            }
        }
        // The replay makes the same write (`crate::replay`).
        #[cfg(feature = "diagnostics")]
        crate::replay::wrote(at as u64, bytes);
    }
}

fn system_timestamp() -> u64 {
    // Linux: CLOCK_MONOTONIC in 100 ns units, the 10 MHz performance
    // counter `victory-hle`'s `QueryPerformanceCounter` gives the title.
    #[cfg(not(windows))]
    {
        let mut now = libc::timespec { tv_sec: 0, tv_nsec: 0 };
        // SAFETY: a valid out pointer.
        unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut now) };
        now.tv_sec as u64 * 10_000_000 + now.tv_nsec as u64 / 100
    }
    #[cfg(windows)]
    {
        let mut count = 0;
        // SAFETY: a valid out pointer.
        unsafe { windows_sys::Win32::System::Performance::QueryPerformanceCounter(&mut count) };
        count as u64
    }
}

/// Frames presented so far.
static FRAMES: AtomicU64 = AtomicU64::new(0);

/// Frames presented so far (`crate::wait_order`'s line).
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
pub(crate) fn frames() -> u64 {
    FRAMES.load(Ordering::Relaxed)
}

/// Frames presented so far (scripted keys wait for them).
#[cfg(feature = "diagnostics")]
pub fn presented() -> u64 {
    FRAMES.load(Ordering::Relaxed)
}

/// A replay's frames count as the capture's did (`crate::replay`).
#[cfg(feature = "diagnostics")]
#[cfg_attr(windows, allow(dead_code))]
pub(crate) fn set_presented(frame: u64) {
    FRAMES.store(frame, Ordering::Relaxed);
}

/// Shows the present's planes in our window, in order, each later one
/// laid over those before (Series S: the interface over the game): the
/// first plane's first resource sizes the swap chain and is what saved
/// frames hold; each plane's source rectangle is scaled into its
/// placement (`crate::present`). One plane shown whole (Series X) is
/// copied, as before. `VICTORY_COMPOSE=0`: the first plane only;
/// `VICTORY_PRESENT_RECT=0`: the first copied 1:1.
pub(crate) extern "win64" fn present(
    _: This,
    planes: u32,
    plane_parameters: *const Plane,
    _parameters: *const u8,
) -> HRESULT {
    hold_while_asked(PauseSite::Present);
    #[cfg(feature = "diagnostics")]
    crate::copystat::present_begins();
    // Submissions sent to the card and not waited for are settled first,
    // and what that frees runs in its own order, before anything is forced.
    if crate::host::late() && !crate::host::late_free_present() {
        crate::host::settle_for_present();
        release_held(false);
        crate::host::settle_for_present();
    } else if crate::host::late() {
        // The present is sent ahead too: what waits for a value a flight
        // will write runs behind that flight, and nothing is settled here.
        release_held(false);
    }
    // shortcut: what a queue still holds at a present runs now, whatever
    // its fence: a wait is not kept across frames.
    release_held(forces());
    // A sighting asked for by key (`crate::sighting`, F9) is armed before
    // the count moves, so the frame after this one is listed from its
    // first operation; one atomic load when no key was pressed.
    crate::sighting::presenting(FRAMES.load(Ordering::Relaxed) + 1);
    let frame = FRAMES.fetch_add(1, Ordering::Relaxed) + 1;
    if frame.is_power_of_two() {
        let (draws, dispatches) = crate::list::take_counts();
        let (drawn, dispatched) = {
            static DRAWN: AtomicU64 = AtomicU64::new(0);
            static DISPATCHED: AtomicU64 = AtomicU64::new(0);
            let since = |last: &AtomicU64, now: u64| now - last.swap(now, Ordering::Relaxed);
            (
                since(&DRAWN, crate::draw::drawn()),
                since(&DISPATCHED, crate::draw::dispatched()),
            )
        };
        tracing::info!(
            frame,
            draws,
            drawn,
            dispatches,
            dispatched,
            "frame presented (since the last line: draws and dispatches, and those run on the host)"
        );
        if frame >= 256 {
            let (hits, misses) = crate::shader_cache::counts();
            let (failures, other_build) = crate::shader_cache::hit_kinds();
            tracing::info!(
                hits,
                misses,
                failures,
                other_build,
                "shaders from the cache and translated so far (of the hits: failures, entries of another translator build)"
            );
        }
    }
    #[cfg(feature = "diagnostics")]
    {
        crate::stale_probe::presented(frame);
        crate::capture::frame_drew(frame, crate::draw::drawn());
        if crate::capture::listed(frame) || crate::sighting::dumping(frame) {
            crate::capture::dump_targets(frame);
        }
        crate::capture::dump_after(frame);
        crate::loop_caps::present(frame);
        crate::draw_probe::presented(frame);
        crate::draw::target_slots(frame);
    }
    let (all, refused) = if planes > 0 { plane_layers(planes, plane_parameters) } else { (Vec::new(), 0) };
    if refused > 0 {
        refused_once(planes, plane_parameters);
    }
    if let Some(first) = all.first()
        && let Some(texture) = crate::resource::host_resource(first.resource)
        && let Some(host) = crate::host::host()
    {
        // SAFETY: a live resource.
        let size = unsafe { texture.GetDesc() };
        log_planes(&all, (size.Width as u32, size.Height), frame);
        const COPY_SOURCE: u32 = 0x800;
        // The tracked state is the copy source's while the planes are
        // shown; the present moves each texture from the state it was in,
        // and back. A texture named twice keeps its first state.
        let mut states: Vec<(This, u32)> = Vec::new();
        let mut state_of = |resource: This| match states.iter().find(|(r, _)| *r == resource) {
            Some(&(_, state)) => state,
            None => {
                let state = crate::resource::host_transition(resource, COPY_SOURCE)
                    .map_or(COPY_SOURCE, |(_, before)| before);
                states.push((resource, state));
                state
            }
        };
        let state = state_of(first.resource);
        let mut layers = Vec::new();
        if crate::present::enabled() {
            let shown = if crate::present::compose() { &all[..] } else { &all[..1] };
            for p in shown {
                let Some(t) = crate::resource::host_resource(p.resource) else {
                    continue;
                };
                // Two of the title's resources can be one host texture,
                // which is not laid over itself.
                use windows::core::Interface as _;
                if layers.iter().any(|l: &crate::present::Layer| l.texture.as_raw() == t.as_raw()) {
                    continue;
                }
                layers.push(crate::present::Layer {
                    texture: t,
                    state: state_of(p.resource),
                    source: p.source,
                    place: crate::present::placement(p.place),
                });
            }
        }
        let shown = host.present(texture, state, &layers, frame);
        // Texture feedback: the marks of the copies that have run.
        crate::feedback::poll();
        drop(layers);
        for &(resource, state) in states.iter().rev() {
            crate::resource::host_transition(resource, state);
        }
        #[cfg(feature = "diagnostics")]
        blinks(frame, first.resource, state, shown);
        #[cfg(not(feature = "diagnostics"))]
        let _ = shown;
    }
    S_OK
}
/// Diagnostics: logs a presented frame that is black after one that was
/// not, with what was presented and how many draws ran since.
#[cfg(feature = "diagnostics")]
fn blinks(frame: u64, resource: This, state: u32, shown: Option<bool>) {
    static LAST: std::sync::Mutex<(bool, u64, u64)> = std::sync::Mutex::new((false, 0, 0));
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    let drawn = crate::draw::drawn();
    let black = shown.unwrap_or(false);
    let draws = crate::draw::take_frame();
    if black && !last.0 {
        last.2 += 1;
        tracing::warn!(
            frame,
            resource = ?resource,
            state = format_args!("{state:#x}"),
            draws = drawn - last.1,
            copied = shown.is_some(),
            black_frames = last.2,
            levels = ?crate::capture::recent_levels(),
            "a black frame after a frame that was not"
        );
        for d in draws {
            tracing::warn!("black frame {frame}: {d}");
        }
        AFTER.store(frame + 6, Ordering::Relaxed);
    }
    // Six frames on: the levels around it (a fade or a single drop).
    static AFTER: AtomicU64 = AtomicU64::new(0);
    if AFTER.load(Ordering::Relaxed) == frame {
        tracing::warn!(frame, levels = ?crate::capture::recent_levels(), "levels after the black frame");
    }
    *last = (black, drawn, last.2);
}

/// A run of destination pages: how they are mapped (0 pool pages from
/// `start` on, 1 pool page `start` each, 2 unmapped, 3 left as they are)
/// and how many.
#[repr(C)]
pub(crate) struct PageRange {
    kind: u32,
    start: u32,
    count: u32,
}

/// The ranges mapped from a destination address on.
#[repr(C)]
pub(crate) struct PageBatch {
    destination: u64,
    count: u32,
    ranges: *const PageRange,
}

/// Bytes per mapped page.
const PAGE: u64 = 64 << 10;

/// `CopyPageMappingsBatchX(count, batches, pool, pool pages, flags)`: maps
/// pages of a pool (memory the title mapped physical pages into) at the
/// batches' addresses. The title streams textures into pool pages
/// and maps them into its tiled heap this way (title+0xf2c470, ranges of
/// one constant page or of unmapped pages). Done at once: every earlier
/// submission has run.
extern "win64" fn copy_page_mappings(
    _: This,
    count: u32,
    batches: *const PageBatch,
    pool: u64,
    pool_pages: u32,
    _flags: u32,
) -> HRESULT {
    let Some(map) = crate::resource::page_mapper() else {
        return E_INVALIDARG;
    };
    if batches.is_null() && count > 0 {
        return E_INVALIDARG;
    }
    let batches = (count > 0).then(|| {
        // SAFETY: the title passes `count` batches.
        unsafe { std::slice::from_raw_parts(batches, count as usize) }
    });
    let mut ok = true;
    for b in batches.into_iter().flatten() {
        if b.ranges.is_null() {
            continue;
        }
        // SAFETY: each batch holds `count` ranges.
        let ranges = unsafe { std::slice::from_raw_parts(b.ranges, b.count as usize) };
        let mut at = b.destination;
        for r in ranges {
            let len = u64::from(r.count) * PAGE;
            let inside = |pages: u32| r.start.checked_add(pages).is_some_and(|e| e <= pool_pages);
            let source = pool + u64::from(r.start) * PAGE;
            ok &= match r.kind {
                0 if inside(r.count) => map(at, source, len),
                1 if inside(1) => (0..u64::from(r.count)).all(|k| map(at + k * PAGE, source, PAGE)),
                2 => map(at, 0, len),
                3 => true,
                _ => false,
            };
            at += len;
        }
    }
    if !ok {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::warn!(pool = format_args!("{pool:#x}"), "a page mapping failed"));
    }
    S_OK
}

extern "win64" fn desc(this: This, out: *mut QueueDesc) {
    if !out.is_null() {
        // SAFETY: checked non-null; the title passes room for a description.
        unsafe { out.write(queue(this).desc) };
    }
}

/// The queue methods by their slot in older titles' queues (the 2020-era
/// layout): IUnknown 3, object 4, device child 1, queue 26 (12 as on PC,
/// then console ones).
const METHODS: [(usize, *const ()); 15] = [
    (0, query as *const ()),
    (2, release as *const ()),
    (7, object::parent_device as *const ()), // 0x38
    (10, execute as *const ()),              // 0x50
    (11, marker as *const ()),               // 0x58 set marker
    (12, marker as *const ()),               // 0x60 begin event
    (13, marker as *const ()),               // 0x68 end event
    (14, signal as *const ()),               // 0x70
    (15, wait as *const ()),                 // 0x78
    (16, timestamp_frequency as *const ()),  // 0x80
    (26, desc as *const ()),                 // 0xd0
    (29, copy_page_mappings as *const ()),   // 0xe8 page mapping batch
    (30, present as *const ()),              // 0xf0
    (33, execute_x as *const ()),            // 0x108
    (32, signal2_x as *const ()),            // 0x100
];

/// Newer titles' queues have two more methods before Signal, which moved
/// from 0x70 to 0x80: every slot from 0x70 on is two later (taken here as
/// starting exactly at 0x70, the methods before it kept in place).
/// Inferred from the title's calls: Signal 0x80 `(fence,
/// value)`, timestamp frequency 0x90 (title+0x24841a6), suspend and resume
/// 0xb8/0xc0, PresentX 0x100, the frame-token submission 0x118 `(count,
/// lists, token, flags)` (title+0x24821dd).
const fn newer_slot(slot: usize) -> usize {
    if slot >= 14 { slot + 2 } else { slot }
}

const fn queue_table(newer: bool) -> [*const (); 36] {
    let mut f = object::d3d12_object(object::missing_table::<QUEUE, 36>());
    let mut i = 0;
    while i < METHODS.len() {
        let (slot, method) = METHODS[i];
        f[if newer { newer_slot(slot) } else { slot }] = method;
        i += 1;
    }
    f
}

static FUNCTIONS: Table<36> = Table(queue_table(false));
static NEWER_FUNCTIONS: Table<36> = Table(queue_table(true));

#[cfg(test)]
mod tests {
    use super::*;
    use crate::object::slot;

    /// Words of one plane record laid out as the title's, [`PLANE_STRIDE`]
    /// bytes: token, count, resources, source rectangles, placements,
    /// colour space and flags in one word, the last three words.
    fn record(count: u64, resources: usize, sources: usize, places: usize, colour_flags: u64, rest: [u64; 3]) -> [u64; 9] {
        let r = resources as u64;
        [7, count, r, sources as u64, places as u64, colour_flags, rest[0], rest[1], rest[2]]
    }

    fn layer(plane: usize, resource: This, source: Option<[i32; 4]>, place: Option<[u32; 4]>) -> PlaneLayer {
        PlaneLayer {
            plane,
            token: 7,
            count: 1,
            resource,
            source,
            place,
            colour_space: 0,
            flags: 0,
            rest: [0; 3],
        }
    }

    /// Series S's two planes, 0x48 bytes apart: the game's with a source
    /// rectangle and no placement, the interface's with a placement, no
    /// source rectangle and words after the flags; both are read, in
    /// order, and one plane (Series X) gives the game's alone.
    #[test]
    fn present_planes_are_read_0x48_apart() {
        let (game, ui) = ([0x1000usize as This], [0x2000usize as This, 0x3000usize as This]);
        let source = [[0, 0, 1920, 1080]];
        let full = [[0.0f32, 0.0, 1.0, 1.0].map(f32::to_bits)];
        let colour_flags = 12 | (3 << 32);
        let mut words = [0u64; 18];
        words[..9].copy_from_slice(&record(1, game.as_ptr() as usize, source.as_ptr() as usize, 0, 0, [0; 3]));
        words[9..].copy_from_slice(&record(2, ui.as_ptr() as usize, 0, full.as_ptr() as usize, colour_flags, [0xa, 0xb, 0xc]));
        let at = words.as_ptr().cast::<Plane>();
        let (read, refused) = plane_layers(2, at);
        let interface = PlaneLayer {
            count: 2,
            colour_space: 12,
            flags: 3,
            rest: [0xa, 0xb, 0xc],
            ..layer(1, ui[0], None, Some(full[0]))
        };
        assert_eq!(read, [layer(0, game[0], Some(source[0]), None), interface]);
        assert_eq!(refused, 0);
        assert_eq!(plane_layers(1, at), (vec![layer(0, game[0], Some(source[0]), None)], 0));
        assert_eq!(plane_layers(0, at), (vec![], 0));
        assert_eq!(plane_layers(2, std::ptr::null()), (vec![], 0));
    }

    /// Records laid 0x30 bytes apart (as this branch first read them): the
    /// first is read as well (the fields it has sit at the same offsets),
    /// but at +0x48 the second's placement pointer is read as a count and
    /// its colour space word as the resources, and it is refused, not
    /// shown as a plane.
    #[test]
    fn present_planes_laid_0x30_apart_are_refused_past_the_first() {
        let (game, ui) = ([0x1000usize as This], [0x2000usize as This]);
        let source = [[0, 0, 960, 540]];
        for places in [0usize, 0x10_0000_2000] {
            let mut words = [0u64; 18];
            words[..6].copy_from_slice(&record(1, game.as_ptr() as usize, source.as_ptr() as usize, 0, 0, [0; 3])[..6]);
            words[6..12].copy_from_slice(&record(1, ui.as_ptr() as usize, 0, places, 0, [0; 3])[..6]);
            let (read, refused) = plane_layers(2, words.as_ptr().cast());
            // The first record's last words are the second's first.
            let first = PlaneLayer {
                rest: [7, 1, ui.as_ptr() as u64],
                ..layer(0, game[0], Some(source[0]), None)
            };
            assert_eq!(read, [first], "placements {places:#x}");
            assert_eq!(refused, 1, "placements {places:#x}");
        }
    }

    /// A plane is left out when it lists no resource, more than
    /// `MAX_PLANE_RESOURCES`, has no list, a null resource or the one an
    /// earlier plane showed; records past `MAX_PLANES` are not read.
    #[test]
    fn present_planes_not_believed_are_left_out() {
        let (game, ui) = ([0x1000usize as This], [0x2000usize as This]);
        let null = [std::ptr::null::<Object>()];
        let cases: [(u64, usize, usize); 5] = [
            (0, ui.as_ptr() as usize, 1),
            (u64::from(MAX_PLANE_RESOURCES) + 1, ui.as_ptr() as usize, 1),
            (1, 0, 1),
            (1, null.as_ptr() as usize, 0),
            (1, game.as_ptr() as usize, 0),
        ];
        for (count, resources, refused) in cases {
            let mut words = [0u64; 18];
            words[..9].copy_from_slice(&record(1, game.as_ptr() as usize, 0, 0, 0, [0; 3]));
            words[9..].copy_from_slice(&record(count, resources, 0, 0, 0, [0; 3]));
            let (read, r) = plane_layers(2, words.as_ptr().cast());
            assert_eq!(read, [layer(0, game[0], None, None)], "count {count}, resources {resources:#x}");
            assert_eq!(r, refused, "count {count}, resources {resources:#x}");
        }
        // Six planes named, four read: the fifth and sixth are past the
        // records (here zeroes, which would be refused) and not counted.
        let lists: Vec<[This; 1]> = (1..=4).map(|i| [(0x1000 * i) as This]).collect();
        let mut words = [0u64; 9 * 6];
        for (i, list) in lists.iter().enumerate() {
            words[9 * i..9 * i + 9].copy_from_slice(&record(1, list.as_ptr() as usize, 0, 0, 0, [0; 3]));
        }
        let (read, refused) = plane_layers(6, words.as_ptr().cast());
        assert_eq!(read.iter().map(|l| l.plane).collect::<Vec<_>>(), [0, 1, 2, 3]);
        assert_eq!(refused, 0);
    }

    /// Where a queue's signal is: newer layouts have it two slots later.
    /// Another test may switch layouts while this one runs, so the queue's
    /// own table decides.
    fn signal_slot(q: This) -> usize {
        // SAFETY: one of our queues; its first field is the table.
        let table = unsafe { *q.cast::<*const *const ()>() };
        if table == NEWER_FUNCTIONS.0.as_ptr() {
            0x80
        } else {
            0x70
        }
    }

    #[test]
    fn queue_signals_complete_at_once() {
        let null = std::ptr::null();
        let desc = QueueDesc {
            kind: 0,
            priority: 0,
            flags: 0,
            nodes: 0,
        };
        let mut q = null;
        assert_eq!(create(null, &desc, &QUEUE_IIDS[0], &mut q), S_OK);
        // SAFETY: the title reads the type at +0x10.
        assert_eq!(unsafe { q.cast::<u8>().add(0x10).cast::<u32>().read() }, 0);
        let mut fence = null;
        let fence_iid = &crate::fence::FENCE_IIDS[0];
        assert_eq!(
            crate::fence::create(null, 0, 0, fence_iid, &mut fence),
            S_OK
        );
        let signal = slot::<extern "win64" fn(This, This, u64) -> HRESULT>(q, signal_slot(q));
        assert_eq!(signal(q, fence, 7), S_OK);
        assert_eq!(
            slot::<extern "win64" fn(This) -> u64>(fence, 0x40)(fence),
            7
        );
        assert_eq!(slot::<extern "win64" fn(This) -> u32>(q, 0x10)(q), 0);
    }

    /// The title's compute queue: `{COMPUTE, 0, pipe 1, queue 0}`.
    #[test]
    fn console_queues_are_created_as_on_pc() {
        let null = std::ptr::null();
        let desc = QueueDescX {
            kind: 2,
            flags: 0,
            engine_or_pipe: 1,
            queue: 0,
        };
        let mut q = null;
        assert_eq!(create_x(null, &desc, &QUEUE_IIDS[0], &mut q), S_OK);
        assert_eq!(queue(q).desc.kind, 2);
        let none = std::ptr::null();
        assert_eq!(create_x(null, none, &QUEUE_IIDS[0], &mut q), E_INVALIDARG);
    }

    #[test]
    fn newer_queues_have_their_methods_two_slots_later() {
        let (old, new) = (queue_table(false), queue_table(true));
        assert_eq!(old[10], new[10]); // submission stays at 0x50
        assert_eq!(old[14], new[16]); // signal 0x70 → 0x80
        assert_eq!(old[30], new[32]); // present 0xf0 → 0x100
        assert_eq!(new[35], execute_x as *const ()); // 0x118
    }

    #[test]
    fn timestamps_and_values_are_written() {
        let mut at = [0u64; 2];
        Written::Value(0x1_0000_0002).write(at.as_mut_ptr().cast(), 4);
        assert_eq!(at[0], 2);
        Written::GpuTimestamp.write(at[1..].as_mut_ptr().cast(), 8);
        let first = at[1];
        std::thread::sleep(std::time::Duration::from_millis(2));
        Written::GpuTimestamp.write(at[1..].as_mut_ptr().cast(), 8);
        assert!(at[1] > first);
    }

    /// No pause file named (as in a run that never pauses): every site
    /// returns at once, nothing is counted, no pause line, and the loss
    /// line says no pause ended.
    #[test]
    fn without_a_pause_nothing_waits_or_is_counted() {
        if std::env::var_os("VICTORY_PAUSE_FILE").is_some() {
            return;
        }
        let at = std::time::Instant::now();
        for (site, _) in PAUSE_SITES {
            hold_while_asked(site);
        }
        assert!(at.elapsed() < std::time::Duration::from_millis(40));
        assert_eq!(PAUSE_STATS.in_all.load(Ordering::Relaxed), 0);
        assert_eq!(pause_text(&PAUSE_STATS), None);
        assert_eq!(pause_since_text(), "no pause has ended so far");
    }

    /// A hold lasts while the file is there and counts its site, length
    /// and what was outstanding when it began; the line takes them.
    #[test]
    fn a_hold_counts_its_site_length_and_what_was_outstanding() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("pause");
        std::fs::write(&file, b"").unwrap();
        let gone = file.clone();
        let remover = std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(200));
            std::fs::remove_file(gone).unwrap();
        });
        let stats = PauseStats::new();
        let at = std::time::Instant::now();
        let busy = Outstanding { sent_ahead: 7, unfinished: 2, held_runs: 3, queues_locked: 0, under_release: true };
        hold_on(&file, PauseSite::Present, false, &stats, || busy);
        remover.join().unwrap();
        assert!(at.elapsed() >= std::time::Duration::from_millis(200));
        assert!(stats.longest.load(Ordering::Relaxed) >= 150);
        assert_eq!(stats.under_release.load(Ordering::Relaxed), 1);
        let text = pause_text(&stats).unwrap();
        assert!(text.starts_with("pause holds since the last line 1 (in all 1): "), "{text}");
        assert!(text.contains("by site: queue execute 0, present 1, host submission 0,"), "{text}");
        assert!(text.contains("begun under the release lock 1, skipped there 0"), "{text}");
        assert!(text.contains("submissions sent past the completed host fence 7, started and not finished 2, title submissions held by queues 3"), "{text}");
        // Taken: the next line counts from 0, the total stays.
        let next = pause_text(&stats).unwrap();
        assert!(next.starts_with("pause holds since the last line 0 (in all 1): 0 ms held"), "{next}");
    }

    /// `VICTORY_PAUSE_SAFE=1`: a host submission made while this thread
    /// runs what queues hold does not wait (counted); others do.
    #[test]
    fn safe_holds_skip_a_submission_under_the_release_lock() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("pause");
        std::fs::write(&file, b"").unwrap();
        let stats = PauseStats::new();
        RELEASING_HERE.with(|r| r.set(true));
        let at = std::time::Instant::now();
        hold_on(&file, PauseSite::Submit, true, &stats, Outstanding::default);
        RELEASING_HERE.with(|r| r.set(false));
        assert!(at.elapsed() < std::time::Duration::from_millis(40), "did not wait");
        assert_eq!((stats.skipped.load(Ordering::Relaxed), stats.in_all.load(Ordering::Relaxed)), (1, 0));
        // Without the release lock it waits, safe or not.
        let gone = file.clone();
        let remover = std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(100));
            std::fs::remove_file(gone).unwrap();
        });
        hold_on(&file, PauseSite::Submit, true, &stats, Outstanding::default);
        remover.join().unwrap();
        assert_eq!(stats.in_all.load(Ordering::Relaxed), 1);
    }
}

/// The order a queue's line keeps ([`release_line`]), with fences, memory
/// values and the host queue played by [`Fake`].
#[cfg(test)]
mod order_tests {
    use super::*;
    use crate::wait_order::{Order, Pass};
    use std::collections::HashMap;

    const F: usize = 0xf0;

    /// Title fences and memory, and the one host queue.
    #[derive(Default)]
    struct Fake {
        /// Fences and the values they have reached (landed).
        fences: HashMap<usize, u64>,
        /// Memory values by address: why a wait for it passes.
        values: HashMap<usize, Pass>,
        /// With submissions sent ahead: signals behind flights, set when
        /// they land ([`Fake::land`]).
        late: bool,
        in_air: Vec<(usize, u64)>,
        /// What reached the host queue, in order: the held submissions
        /// (by the number each carries) and the signals.
        sent: Vec<String>,
        number: u64,
        order: Order,
    }

    impl Fake {
        fn land(&mut self) {
            for (fence, value) in self.in_air.drain(..) {
                self.fences.insert(fence, value);
            }
        }
    }

    impl Sink for Fake {
        fn reached(&mut self, fence: usize) -> u64 {
            self.fences.get(&fence).copied().unwrap_or(0)
        }
        fn value(&mut self, wait: &crate::list::ValueWait) -> Option<Pass> {
            self.values.get(&wait.place().0).copied()
        }
        fn signal_ahead(&mut self, fence: usize, value: u64) -> bool {
            self.in_air.iter().any(|&(f, v)| f == fence && v >= value)
        }
        fn passed(&mut self, queue: usize, what: crate::wait_order::Waited, pass: Pass) {
            self.order.passed(queue, what, pass);
        }
        fn run(&mut self, queue: usize, _: Vec<crate::list::Detached>, order: Vec<usize>, _: bool, _: &[Held]) {
            self.number += 1;
            self.sent.extend(order.iter().map(|i| format!("run {i}")));
            self.order.sent(queue, self.number);
            self.order.checked(queue, self.number);
        }
        fn signal(&mut self, _: usize, fence: usize, value: u64) {
            self.sent.push(format!("signal {value}"));
            self.order.signalled(self.number, fence, value);
            if self.late {
                self.in_air.push((fence, value));
            } else {
                self.fences.insert(fence, value);
            }
        }
    }

    fn run(id: usize) -> Held {
        Held::Run(Vec::new(), vec![id])
    }

    /// [`release_held`]'s rounds over the queues' lines, in their order.
    fn release(lines: &mut [(usize, Vec<Held>)], all: bool, sink: &mut Fake) {
        loop {
            let mut moved = false;
            for (q, held) in lines.iter_mut() {
                moved |= release_line(*q, held, all, sink);
            }
            if !moved {
                break;
            }
        }
    }

    /// Queue 1 waits for F to reach 1, which queue 2 signals behind its
    /// submission 20: queue 1's submission 10 reaches the host queue after
    /// it, whichever queue is looked at first, with signals set at once
    /// or only when the flights land.
    #[test]
    fn a_submission_after_a_fence_wait_is_not_sent_before_the_signalling_submission() {
        for late in [false, true] {
            for waiter_first in [true, false] {
                let waiter = (1, vec![Held::Wait(F, 1), run(10)]);
                let signaller = (2, vec![run(20), Held::Signal(F, 1)]);
                let mut lines = if waiter_first { vec![waiter, signaller] } else { vec![signaller, waiter] };
                let mut fake = Fake { late, ..Fake::default() };
                release(&mut lines, false, &mut fake);
                if late {
                    // The signal is in the air: the wait stands until it lands.
                    assert_eq!(fake.sent, ["run 20", "signal 1"], "late {late} waiter first {waiter_first}");
                    fake.land();
                    release(&mut lines, false, &mut fake);
                }
                assert_eq!(fake.sent, ["run 20", "signal 1", "run 10"], "late {late} waiter first {waiter_first}");
                assert_eq!((fake.order.early, fake.order.landed), (0, 1));
                // The signal that met it went behind submission 1, before
                // submission 2 carried the waiting work.
                let o = &fake.order;
                assert_eq!((o.before, o.unseen, o.not_before), (1, 0, 0), "late {late} waiter first {waiter_first}");
                assert!(lines.iter().all(|(_, h)| h.is_empty()));
            }
        }
    }

    /// Without waits a line goes out exactly as it was given, queue by
    /// queue in the order they are looked at, as before the counter.
    #[test]
    fn submissions_with_no_wait_keep_their_order() {
        let mut lines = vec![
            (1, vec![run(1), run(2), Held::Signal(F, 4), run(3)]),
            (2, vec![run(4), run(5)]),
        ];
        let mut fake = Fake { late: true, ..Fake::default() };
        release(&mut lines, false, &mut fake);
        assert_eq!(fake.sent, ["run 1", "run 2", "signal 4", "run 3", "run 4", "run 5"]);
        assert_eq!(fake.number, 5);
        let o = &fake.order;
        assert_eq!((o.early, o.landed, o.ahead, o.forced), (0, 0, 0, 0));
    }

    /// A wait for a fence the card has reached, or for a memory value that
    /// is there, holds nothing back and counts as passed in order.
    #[test]
    fn a_wait_already_satisfied_changes_nothing() {
        let wait = crate::list::ValueWait::for_test(0x40, 7, 1, false);
        let given = |waits: bool| {
            let mut line = Vec::new();
            if waits {
                line.push(Held::Wait(F, 3));
            }
            line.push(run(1));
            if waits {
                line.push(Held::Value(wait));
            }
            line.extend([run(2), Held::Signal(F, 6), run(3)]);
            vec![(1, line)]
        };
        let mut sent = Vec::new();
        for waits in [false, true] {
            let mut lines = given(waits);
            let mut fake = Fake::default();
            fake.fences.insert(F, 5);
            fake.values.insert(0x40, Pass::Landed);
            release(&mut lines, false, &mut fake);
            assert_eq!(fake.order.early, 0);
            assert_eq!(fake.order.landed, if waits { 2 } else { 0 });
            // Fence and memory were set here, by nothing the host queue was
            // given: met by none kept.
            assert_eq!(fake.order.unseen, if waits { 2 } else { 0 });
            sent.push(fake.sent);
        }
        assert_eq!(sent[0], sent[1]);
    }

    /// A memory value a flight on the host queue writes passes the wait at
    /// once (behind that flight); one nothing writes yet holds the line.
    #[test]
    fn value_waits_pass_behind_their_write_and_stand_without_it() {
        let wait = crate::list::ValueWait::for_test(0x40, 7, 1, false);
        let mut lines = vec![(1, vec![run(1), Held::Value(wait), run(2)])];
        let mut fake = Fake::default();
        release(&mut lines, false, &mut fake);
        assert_eq!(fake.sent, ["run 1"]);
        fake.values.insert(0x40, Pass::Ahead);
        release(&mut lines, false, &mut fake);
        assert_eq!(fake.sent, ["run 1", "run 2"]);
        assert_eq!((fake.order.early, fake.order.ahead), (0, 1));
    }

    /// At a present a wait nothing has met is passed: queue 1's submission
    /// goes before the one that signals what it waited for, and the counter
    /// says so, with the gap.
    #[test]
    fn a_wait_forced_at_a_present_is_counted_with_its_gap() {
        let mut lines = vec![
            (1, vec![Held::Wait(F, 1), run(10)]),
            (2, vec![Held::Wait(F + 8, 1), run(20), Held::Signal(F, 1)]),
        ];
        let mut fake = Fake::default();
        release(&mut lines, false, &mut fake);
        assert!(fake.sent.is_empty());
        release(&mut lines, true, &mut fake);
        assert_eq!(fake.sent, ["run 10", "run 20", "signal 1"]);
        let o = &fake.order;
        // Both submissions went before what they waited for; queue 1's wait
        // was met one submission later, queue 2's never.
        assert_eq!((o.early, o.forced, o.gap, o.open()), (2, 2, 1, 1));
    }

    /// A wait passed at a present whose signal is already on the host queue
    /// is in order.
    #[test]
    fn a_forced_wait_whose_signal_is_in_the_air_is_in_order() {
        let mut fake = Fake { late: true, ..Fake::default() };
        let mut lines = vec![(2, vec![run(20), Held::Signal(F, 1)]), (1, vec![Held::Wait(F, 1), run(10)])];
        release(&mut lines, true, &mut fake);
        assert_eq!(fake.sent, ["run 20", "signal 1", "run 10"]);
        assert_eq!((fake.order.early, fake.order.ahead), (0, 1));
        assert_eq!((fake.order.before, fake.order.unseen), (1, 0));
    }
}
