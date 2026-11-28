//! `VICTORY_TRACE_PS=<hash>,...` (diagnostics): for the first draws a
//! frame listed in `VICTORY_CAPTURE_FRAMES` makes with one of these
//! shaders (any stage), the draw's bindings as the frame listing has them
//! (root arguments, tables, constants' first values), and once per such
//! frame the state of every slot of the view heap it binds: shaders that
//! pick textures by index can read any of them. The same in a run (with or
//! without a replay capture) and in a replay, so the two logs can be
//! compared line by line: per slot its view (a placed texture's address
//! and size, or a texture object's memory), whether its host slot is made,
//! its place in the queue of textures picked by index, the host copy, and
//! where the copy's contents came from (a replay's snapshot from the
//! capture's start or end, a copy the host made into it, an upload from
//! title memory and in which frame, or none here). Bounded: a count of
//! slots per state, and per slot lines for every 64th texture slot and the
//! first ones of each state that shows nothing. Reads no title memory for
//! a capture (`descriptor::view_quiet`), counts as no use of a texture.
//! `VICTORY_TRACE_PS_DRAWS` sets the draws per shader and frame (2).

use std::collections::BTreeMap;
use std::sync::Mutex;

use crate::descriptor::{Heap, View};
use crate::object::This;

fn hashes() -> &'static [String] {
    static HASHES: std::sync::OnceLock<Vec<String>> = std::sync::OnceLock::new();
    HASHES.get_or_init(|| {
        std::env::var("VICTORY_TRACE_PS")
            .unwrap_or_default()
            .split(',')
            .map(|h| h.trim().to_ascii_lowercase())
            .filter(|h| !h.is_empty())
            .collect()
    })
}

/// Whether a trace is asked for at all (the upload map is kept only then).
pub(crate) fn on() -> bool {
    !hashes().is_empty()
}

fn draws_per_frame() -> u32 {
    static N: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("VICTORY_TRACE_PS_DRAWS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(2))
}

/// The frame being built, and the traced draws so far in it, by shader;
/// the heaps whose slots were traced in it.
static FRAME: Mutex<(u64, BTreeMap<String, u32>, Vec<usize>)> = Mutex::new((u64::MAX, BTreeMap::new(), Vec::new()));

/// The traced shader among `stages`' hashes, if this draw is to be traced
/// (a listed frame, under the cap).
pub(crate) fn traced<'a>(mut stages: impl Iterator<Item = &'a str>) -> Option<String> {
    let wanted = hashes();
    if wanted.is_empty() {
        return None;
    }
    let hash = stages.find(|h| wanted.iter().any(|w| w == h))?.to_owned();
    let frame = crate::queue::presented() + 1;
    if !crate::capture::listed(frame) {
        return None;
    }
    let mut f = FRAME.lock().unwrap_or_else(|e| e.into_inner());
    if f.0 != frame {
        *f = (frame, BTreeMap::new(), Vec::new());
    }
    let n = f.1.entry(hash.clone()).or_default();
    if *n >= draws_per_frame() {
        return None;
    }
    *n += 1;
    Some(hash)
}

/// Logs a traced draw (`op`: its bindings as the frame listing has them)
/// and, once per frame, the slots of `heap`.
pub(crate) fn draw(hash: &str, op: impl FnOnce() -> String, heap: Option<&Heap>) {
    let frame = crate::queue::presented() + 1;
    tracing::info!(frame, shader = hash, "trace: draw: {}", op());
    let Some(heap) = heap else {
        tracing::info!(frame, shader = hash, "trace: the draw binds no view heap");
        return;
    };
    let key = std::ptr::from_ref(heap) as usize;
    {
        let mut f = FRAME.lock().unwrap_or_else(|e| e.into_inner());
        if f.2.contains(&key) {
            return;
        }
        f.2.push(key);
    }
    slots(frame, heap);
}

/// One slot's texture as the trace sees it.
struct Slot {
    view: String,
    made: bool,
    /// Made from another record than the slot holds now; waiting for the
    /// texture's host copy (`descriptor::make_waiting`).
    stale: bool,
    waiting: bool,
    queue: String,
    copy: String,
    from: &'static str,
    upload: Option<u64>,
    mapped: (u64, u64),
}

fn slot(index: u32, heap: &Heap, host: &crate::descriptor::host::HostHeap) -> Option<Slot> {
    let handle = heap.handle(index)?;
    let view = crate::descriptor::view_quiet(handle)?;
    let (key, queued) = host.trace_slot(index);
    let (text, resource) = match &view {
        // Buffer views (dimension 1) are not textures.
        View::Placed(false, resource, desc) if resource[0] != 1 => {
            let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
            // Width, height and format words of the resource description.
            let (w, h, f) = (resource[4], resource[6], resource[8]);
            let r = crate::resource::placed_resource(address, resource);
            (format!("placed {address:#x} {w}x{h} f{f}"), r)
        }
        View::Shader(object, _) => (format!("object {object:#x}"), Some(*object as This)),
        _ => return None,
    };
    let traced = resource.and_then(crate::resource::trace_texture);
    let ((at, len), filled, copy) = match traced {
        Some(t) => t,
        None if resource.is_some() => return None, // a buffer
        None => ((0, 0), true, None),
    };
    let mapped = if len > 0 { (crate::texture::mapped_bytes(at as *const u8, len as usize), len) } else { (0, 0) };
    let r = resource.unwrap_or(std::ptr::null());
    let (record, waiting) = crate::descriptor::trace_record(handle, r as usize);
    let from = if r.is_null() || copy.is_none() {
        "none"
    } else if let Some(how) = crate::replay::restored_as(r as usize) {
        how
    } else if !filled {
        "the host's (target, depth, unordered)"
    } else if crate::texture::host_wrote(r as usize) {
        "a copy the host made"
    } else if crate::texture::last_upload(r).is_some() {
        "upload from title memory"
    } else {
        "no upload recorded"
    };
    Some(Slot {
        view: text,
        made: key != 0,
        stale: key != 0 && key != record,
        waiting,
        queue: match queued {
            None => "none".into(),
            Some((due, looks, part)) => format!("due {due} looks {looks} mapped {part}"),
        },
        copy: copy.map_or("none".into(), |(w, h, f, dropped)| format!("{w}x{h} f{f} dropped {dropped}")),
        from,
        upload: if r.is_null() { None } else { crate::texture::last_upload(r) },
        mapped,
    })
}

fn slots(frame: u64, heap: &Heap) {
    let Some(host) = heap.host() else {
        tracing::info!(frame, "trace: the view heap has no host heap");
        return;
    };
    let started = std::time::Instant::now();
    let mut census: BTreeMap<String, u64> = BTreeMap::new();
    let mut lines = Vec::new();
    // The first slots of each state that shows nothing, by state.
    let mut empty: BTreeMap<String, u32> = BTreeMap::new();
    const SAMPLE: u32 = 64;
    const EMPTY_LINES: u32 = 40;
    for index in 0..host.count() {
        let Some(s) = slot(index, heap, host) else { continue };
        let kind = if s.view.starts_with("placed") { "placed" } else { "object" };
        let mapped = match s.mapped {
            (_, 0) => "no memory",
            (0, _) => "unmapped",
            (m, l) if m < l => "partly mapped",
            _ => "mapped",
        };
        let state = format!(
            "{kind}, slot {}{}, queue {}, copy {}, from {}, {mapped}",
            if s.made { "made" } else { "null" },
            if s.stale { " from another record" } else if s.waiting { " waiting" } else { "" },
            if s.queue == "none" { "none" } else { "queued" },
            if s.copy == "none" { "none" } else { "made" },
            s.from
        );
        *census.entry(state.clone()).or_default() += 1;
        let line = || {
            format!(
                "slot {index}: {} slot {}{}{} queue {} copy {} from {} upload {:?} mapped {}/{}",
                s.view,
                if s.made { "made" } else { "null" },
                if s.stale { " from another record" } else { "" },
                if s.waiting { " waiting" } else { "" },
                s.queue,
                s.copy,
                s.from,
                s.upload,
                s.mapped.0,
                s.mapped.1
            )
        };
        if index % SAMPLE == 0 {
            lines.push(line());
        } else if !s.made {
            let n = empty.entry(state).or_default();
            if *n < EMPTY_LINES {
                *n += 1;
                lines.push(line());
            }
        }
    }
    let total: u64 = census.values().sum();
    tracing::info!(
        frame,
        slots = host.count(),
        textures = total,
        ms = started.elapsed().as_millis(),
        "trace: view heap's texture slots by state"
    );
    for (state, n) in &census {
        tracing::info!(frame, n, "trace: slots: {state}");
    }
    for line in lines {
        tracing::info!(frame, "trace: {line}");
    }
}
