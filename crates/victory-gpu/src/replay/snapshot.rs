//! What the GPU wrote before a capture's frames (`docs/replay.md`,
//! "GPU-written history"): when the frames are about to start, the host
//! textures that hold contents no title memory has (render targets, depth
//! and unordered access textures, their colour twins and depth plane
//! twins, textures the title fills that the host copied into) are read
//! back, the card idle, and kept in the capture ([`take`], `REC_SNAPSHOT`);
//! the replay puts them back into its own host textures before the frames
//! ([`restore`]). Without it a replay starts the frames with cleared
//! shadow maps, light grids and caches: the first try of a lit room came
//! out dark (RMSE 0.217 against the run's frame, the same after eight
//! passes).
//!
//! Copies go through read-back and upload buffers of at most [`BATCH`]
//! bytes at a time (a subresource larger than that alone, up to
//! `format::SUB_LIMIT`), in the PC's memory: nothing here takes VRAM but
//! the host textures a replay makes (through the cap of `crate::vram`, as
//! any use would).
//!
//! shortcut: every such texture is saved, also those the frames overwrite
//! before they read them (which cannot be told cheaply); multisampled
//! textures are not (the host copies them to no buffer).
#![cfg_attr(windows, allow(dead_code))]

use std::collections::HashSet;
use std::sync::Arc;
use std::sync::Mutex;

use windows::Win32::Graphics::Direct3D12::*;

use super::format::{self, Hash, SnapSub, Snapshot};
use crate::resource::HostTexture;

/// The most bytes of read-back or upload memory one batch of copies takes.
const BATCH: u64 = 64 << 20;
/// Placed footprints start on this.
const ALIGN: u64 = 512;
const COPY_DEST: u32 = 0x400;
const COPY_SOURCE: u32 = 0x800;

/// Whether a capture takes snapshots (`VICTORY_REPLAY_SNAPSHOT`, on unless
/// 0).
pub(super) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_REPLAY_SNAPSHOT").is_none_or(|v| v != "0"))
}

/// Whether textures the title fills whose memory is not all mapped are
/// saved too (`VICTORY_REPLAY_SNAPSHOT_UNMAPPED`, on unless 0).
fn unmapped_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_REPLAY_SNAPSHOT_UNMAPPED").is_none_or(|v| v != "0"))
}

/// A blob packed for the capture's store, outside its lock.
pub(super) struct Packed {
    pub(super) hash: Hash,
    pub(super) raw: usize,
    pub(super) flags: u8,
    pub(super) stored: Vec<u8>,
}

/// A snapshot taken, with the address of its title texture: its id is
/// given under the recorder's lock (`Snapshot::object` is 0 until then).
pub(super) struct Taken {
    pub(super) resource: usize,
    pub(super) snapshot: Snapshot,
    /// For the texture of a view placed in title memory: its address and
    /// description words, which name it in the replay (it has no id).
    pub(super) placed: Option<(u64, [u32; 14])>,
}

/// The kinds counted in the log line.
const KINDS: [&str; 10] = [
    "target",
    "depth",
    "unordered",
    "copied into",
    "twin",
    "depth plane twin",
    "not all mapped",
    "placed, not all mapped",
    "filled",
    "placed, filled",
];

/// Whether a capture's end also saves the textures the title fills whose
/// memory its frames did not record ([`take_late`];
/// `VICTORY_REPLAY_SNAPSHOT_FILLED`, on unless 0).
pub(super) fn filled_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_REPLAY_SNAPSHOT_FILLED").is_none_or(|v| v != "0"))
}

/// One host texture to read back.
struct Side {
    resource: usize,
    side: u8,
    texture: Arc<HostTexture>,
    kind: usize,
    flags: u8,
    behind: u32,
    placed: Option<(u64, [u32; 14])>,
}

/// A subresource's copy: its footprint at offset 0, rows per slice and the
/// bytes of a row, and the bytes it takes in a buffer.
#[derive(Clone, Copy)]
struct Part {
    sub: u32,
    footprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
    rows: u32,
    row_bytes: u64,
    total: u64,
}

impl Part {
    /// The tightly packed bytes.
    fn bytes(&self) -> u64 {
        self.row_bytes * u64::from(self.rows) * u64::from(self.footprint.Footprint.Depth)
    }
}

/// The description fields a snapshot is checked by.
fn desc_key(d: &D3D12_RESOURCE_DESC) -> [u64; 6] {
    [
        d.Dimension.0 as u64,
        d.Width,
        u64::from(d.Height),
        u64::from(d.DepthOrArraySize),
        u64::from(d.MipLevels),
        d.Format.0 as u64,
    ]
}

/// Every subresource of a texture described by `d`: mips, times layers
/// (not for volumes), times planes (two for depth with stencil).
fn parts(device: &ID3D12Device, d: &D3D12_RESOURCE_DESC) -> Vec<Part> {
    const TEXTURE_3D: i32 = 4;
    let layers = if d.Dimension.0 == TEXTURE_3D { 1 } else { u32::from(d.DepthOrArraySize) };
    let planes = if matches!(d.Format.0, 19 | 20 | 44 | 45) { 2 } else { 1 };
    let count = u32::from(d.MipLevels.max(1)) * layers.max(1) * planes;
    (0..count)
        .map(|sub| {
            let mut footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
            let (mut rows, mut row_bytes, mut total) = (0u32, 0u64, 0u64);
            // SAFETY: a description of a live texture; outputs for one
            // subresource.
            unsafe {
                device.GetCopyableFootprints(
                    d,
                    sub,
                    1,
                    0,
                    Some(&mut footprint),
                    Some(&mut rows),
                    Some(&mut row_bytes),
                    Some(&mut total),
                );
            }
            Part {
                sub,
                footprint,
                rows,
                row_bytes,
                total,
            }
        })
        .collect()
}

/// Parts in batches of at most [`BATCH`] bytes (one bigger part alone):
/// each with its offset, and the batch's bytes.
fn batches<T: Copy>(parts: &[(T, Part)]) -> Vec<(Vec<(T, Part, u64)>, u64)> {
    let mut out = Vec::new();
    let mut batch = Vec::new();
    let mut at = 0u64;
    for &(t, part) in parts {
        let start = at.next_multiple_of(ALIGN);
        if !batch.is_empty() && start + part.total > BATCH {
            out.push((std::mem::take(&mut batch), at));
            at = 0;
        }
        let start = at.next_multiple_of(ALIGN);
        batch.push((t, part, start));
        at = start + part.total;
    }
    if !batch.is_empty() {
        out.push((batch, at));
    }
    out
}

/// Records the barriers that move `textures` from their states to `to`
/// (`back`: from `to` to their states).
fn barriers(list: &ID3D12GraphicsCommandList, textures: &[&HostTexture], to: u32, back: bool) {
    let barriers: Vec<D3D12_RESOURCE_BARRIER> = textures
        .iter()
        .filter_map(|t| {
            let state = crate::host::legal_state(&t.texture, t.state.load(std::sync::atomic::Ordering::Relaxed));
            (state != to).then(|| {
                let (a, b) = if back { (to, state) } else { (state, to) };
                crate::host::transition(&t.texture, D3D12_RESOURCE_STATES(a as i32), D3D12_RESOURCE_STATES(b as i32))
            })
        })
        .collect();
    if !barriers.is_empty() {
        // SAFETY: an open list; live textures.
        unsafe { list.ResourceBarrier(&barriers) };
    }
}

/// Records copies between `buffer` and `textures`' subresources at their
/// offsets (`into_buffer`: texture to buffer), between barriers, and runs
/// them (waiting for the card, and for everything sent to it before).
fn copy(
    host: &crate::host::Host,
    buffer: &ID3D12Resource,
    batch: &[(&HostTexture, Part, u64)],
    into_buffer: bool,
) -> bool {
    let Ok(list) = host.new_list() else {
        return false;
    };
    let mut textures: Vec<&HostTexture> = Vec::new();
    for &(t, ..) in batch {
        if !textures.iter().any(|&o| std::ptr::eq(o, t)) {
            textures.push(t);
        }
    }
    let state = if into_buffer { COPY_SOURCE } else { COPY_DEST };
    barriers(&list.list, &textures, state, false);
    for &(t, part, offset) in batch {
        let mut footprint = part.footprint;
        footprint.Offset = offset;
        let placed = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: a borrowed pointer the location never releases.
            pResource: unsafe { std::mem::transmute_copy(buffer) },
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: footprint },
        };
        let sub = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: as above.
            pResource: unsafe { std::mem::transmute_copy(&t.texture) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: part.sub },
        };
        let (to, from) = if into_buffer { (&placed, &sub) } else { (&sub, &placed) };
        // SAFETY: an open list; both locations name live resources, the
        // footprint lies inside the buffer (`batches`).
        unsafe { list.list.CopyTextureRegion(to, 0, 0, 0, from, None) };
    }
    barriers(&list.list, &textures, state, true);
    list.close();
    host.execute(&[&list]);
    // Put back from a snapshot: an upload that has run (`crate::show_after`
    // would hold a slot back for one that never comes).
    if !into_buffer {
        for t in &textures {
            t.note_upload();
        }
    }
    true
}

/// Reads back every host texture the GPU wrote and packs its contents for
/// the capture's blob store (`store`, called batch by batch); the
/// snapshots, for the records. On the thread that presented the frame
/// before the capture's first, before the frames start: the copies wait
/// for the card, so what they read is what all work sent so far wrote.
pub(super) fn take(store: &mut dyn FnMut(Vec<Packed>)) -> Vec<Taken> {
    let written = crate::resource::gpu_written().into_iter().filter(|w| !w.unmapped || unmapped_on()).collect();
    take_sides(written, false, store, "replay capture: GPU-written textures saved")
}

/// At the capture's last present: the host copies of `textures` (textures
/// the title fills that the frames named without their memory being
/// recorded: textures shaders pick by index from the heap, made ready
/// before the capture and never looked at again, whose replay copies came
/// from zero memory). Their contents are what they were when the frames
/// started (nothing refreshed them since); the replay puts them back
/// before the frames (`SNAP_LATE`).
pub(super) fn take_late(textures: Vec<crate::resource::Written>, store: &mut dyn FnMut(Vec<Packed>)) -> Vec<Taken> {
    take_sides(textures, true, store, "replay capture: textures the title fills, not recorded in the frames, saved")
}

fn take_sides(
    written: Vec<crate::resource::Written>,
    late: bool,
    store: &mut dyn FnMut(Vec<Packed>),
    what: &'static str,
) -> Vec<Taken> {
    let Some(host) = crate::host::host() else {
        return Vec::new();
    };
    let started = std::time::Instant::now();
    let mut sides = Vec::new();
    for w in written {
        // SAFETY: a plain query on a live texture.
        let flags = unsafe { w.copy.texture.GetDesc() }.Flags.0;
        let kind = if late {
            if w.placed.is_some() { 9 } else { 8 }
        } else if w.unmapped {
            if w.placed.is_some() { 7 } else { 6 }
        } else if w.filled {
            3
        } else if flags & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL.0 != 0 {
            1
        } else if flags & D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET.0 != 0 {
            0
        } else {
            2
        };
        let snap_flags = if w.filled { format::SNAP_HOST_WROTE } else { 0 } | if late { format::SNAP_LATE } else { 0 };
        let behind = w.twin.as_ref().map_or(0, |t| t.behind.load(std::sync::atomic::Ordering::Relaxed));
        sides.push(Side {
            resource: w.resource,
            side: format::SIDE_COPY,
            texture: w.copy,
            kind,
            flags: snap_flags,
            behind,
            placed: w.placed,
        });
        if let Some(twin) = w.twin {
            sides.push(Side {
                resource: w.resource,
                side: format::SIDE_TWIN,
                texture: twin.colour.clone(),
                kind: 4,
                flags: 0,
                behind: 0,
                placed: None,
            });
            if let Some(plane) = &twin.plane {
                sides.push(Side {
                    resource: w.resource,
                    side: format::SIDE_PLANE,
                    texture: plane.clone(),
                    kind: 5,
                    flags: 0,
                    behind: 0,
                    placed: None,
                });
            }
        }
    }
    // Per side: its snapshot so far; the parts to read, by side.
    let mut snapshots: Vec<Option<Snapshot>> = Vec::with_capacity(sides.len());
    let mut wanted: Vec<(usize, Part)> = Vec::new();
    let (mut multisampled, mut too_big) = (0u64, 0u64);
    for (i, s) in sides.iter().enumerate() {
        // SAFETY: a plain query on a live texture.
        let d = unsafe { s.texture.texture.GetDesc() };
        if d.SampleDesc.Count > 1 {
            multisampled += 1;
            snapshots.push(None);
            continue;
        }
        let parts = parts(&host.device, &d);
        if parts.iter().any(|p| p.bytes() > format::SUB_LIMIT || p.total > format::SUB_LIMIT) {
            too_big += 1;
            snapshots.push(None);
            continue;
        }
        wanted.extend(parts.into_iter().map(|p| (i, p)));
        snapshots.push(Some(Snapshot {
            object: 0,
            side: s.side,
            desc: desc_key(&d),
            behind: s.behind,
            flags: s.flags,
            subs: Vec::new(),
            placed: None,
        }));
    }
    let seen = Mutex::new(HashSet::new());
    let (mut stored, mut failed) = (0u64, 0u64);
    for (batch, size) in batches(&wanted) {
        let Some(buffer) = host.read_back_buffer(size) else {
            failed += 1;
            continue;
        };
        let on: Vec<(&HostTexture, Part, u64)> =
            batch.iter().map(|&(i, part, at)| (&*sides[i].texture, part, at)).collect();
        if !copy(host, &buffer, &on, true) {
            failed += 1;
            continue;
        }
        let mut data = std::ptr::null_mut();
        // SAFETY: the copies finished (`copy` waits for them).
        if unsafe { buffer.Map(0, None, Some(&mut data)) }.is_err() {
            failed += 1;
            continue;
        }
        // SAFETY: the mapping spans the batch's `size` bytes.
        let mapped = unsafe { std::slice::from_raw_parts(data.cast::<u8>().cast_const(), size as usize) };
        let tight: Vec<Vec<u8>> = batch.iter().map(|&(_, part, at)| packed_rows(mapped, &part, at)).collect();
        // SAFETY: mapped above.
        unsafe { buffer.Unmap(0, None) };
        let (subs, packed) = pack_all(&batch, &tight, &seen);
        stored += packed.iter().map(|p| p.stored.len() as u64).sum::<u64>();
        store(packed);
        for (i, sub) in subs {
            if let Some(s) = snapshots[i].as_mut() {
                s.subs.push(sub);
            }
        }
    }
    let mut counts = [(0u64, 0u64); KINDS.len()];
    let mut taken = Vec::new();
    let mut raw = 0u64;
    for (s, snapshot) in sides.iter().zip(snapshots) {
        let Some(snapshot) = snapshot else { continue };
        // A texture a batch failed for is left out whole.
        if snapshot.subs.len() != parts_of(&snapshot) {
            continue;
        }
        counts[s.kind].0 += 1;
        counts[s.kind].1 += snapshot.bytes();
        raw += snapshot.bytes();
        taken.push(Taken { resource: s.resource, snapshot, placed: s.placed });
    }
    let kinds: Vec<String> = KINDS
        .iter()
        .zip(counts)
        .filter(|(_, (n, _))| *n > 0)
        .map(|(name, (n, bytes))| format!("{name} {n} ({} MB)", bytes >> 20))
        .collect();
    tracing::info!(
        textures = taken.len(),
        mb = raw >> 20,
        stored_mb = stored >> 20,
        seconds = format_args!("{:.1}", started.elapsed().as_secs_f64()),
        kinds = %kinds.join(", "),
        multisampled,
        too_big,
        failed_batches = failed,
        "{what}"
    );
    taken
}

/// A page only the GPU had written before the frames, as the copy that
/// holds it has it ([`copies`]): its address, the hash of those bytes (in
/// the blob store), and the hash of the page as title memory has it.
pub(super) type CopyPage = (u64, Hash, Hash);

/// The copies of title memory (title buffers' and windows', in the PC's
/// memory or the card's) whose bytes shaders wrote where title memory does
/// not have them (`Shadow::copy_only`): writes outside the ranges declared
/// as written never go back to title memory, and the capture would start
/// the replay's copies from title memory without them. Card sides are read
/// back in batches of at most [`BATCH`] bytes, the card idle. The pages'
/// blobs go to `store`; the pages, for the records.
pub(super) fn copies(store: &mut dyn FnMut(Vec<Packed>)) -> Vec<CopyPage> {
    copies_as(Some(store), "replay capture: bytes only the GPU wrote in copies of title memory saved")
}

/// With `VICTORY_REPLAY_COPY_CHECK=1`: at each captured frame's present,
/// the same comparison, logged only (nothing recorded): whether shaders
/// leave bytes in copies that title memory lacks during the frames too.
/// Each check waits for the card and reads the card's copies back, and
/// its submissions are made inside the frames: a diagnostic only.
pub(super) fn check_copies(frame: u64) {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var_os("VICTORY_REPLAY_COPY_CHECK").is_some_and(|v| v == "1")) {
        return;
    }
    tracing::info!(frame, "replay capture: checking copies of title memory after this frame");
    copies_as(None, "replay capture: bytes only the GPU wrote in copies of title memory (check, not recorded)");
}

fn copies_as(mut store: Option<&mut dyn FnMut(Vec<Packed>)>, what: &'static str) -> Vec<CopyPage> {
    let Some(host) = crate::host::host() else {
        return Vec::new();
    };
    let started = std::time::Instant::now();
    let all = crate::shadow::all_copies();
    let mut pages: Vec<CopyPage> = Vec::new();
    let mut at_pages = HashSet::new();
    let mut seen = HashSet::new();
    // Per copy: start, bytes, card, window, pages, bytes that differ.
    let mut found: Vec<(u64, u64, bool, bool, usize, u64)> = Vec::new();
    let (mut checked, mut card_read, mut failed) = (0u64, 0u64, 0u64);
    for shadow in &all {
        if !shadow.is_copy() {
            continue;
        }
        let (start, len, card, window) = shadow.describe();
        checked += len;
        let mut taken = Vec::new();
        let mut differ = 0;
        if let Some(bytes) = shadow.mapped() {
            (taken, differ) = shadow.copy_only(0, bytes);
        } else if card {
            // Pieces that end on a 4 KiB line of title memory, so that no
            // page is cut between two of them.
            let mut from = 0u64;
            while from < len {
                let end = ((start + from + BATCH) / 4096 * 4096).min(start + len) - start;
                let n = end - from;
                let read = host.read_back_buffer(n).filter(|buffer| copy_buffer(host, buffer, &shadow.buffer, from, n));
                let Some(buffer) = read else {
                    failed += 1;
                    break;
                };
                let mut data = std::ptr::null_mut();
                // SAFETY: the copy finished (`copy_buffer` waits for it).
                if unsafe { buffer.Map(0, None, Some(&mut data)) }.is_err() {
                    failed += 1;
                    break;
                }
                // SAFETY: the mapping spans the `n` bytes read back.
                let gpu = unsafe { std::slice::from_raw_parts(data.cast::<u8>().cast_const(), n as usize) };
                let (more, d) = shadow.copy_only(from as usize, gpu);
                // SAFETY: mapped above.
                unsafe { buffer.Unmap(0, None) };
                taken.extend(more);
                differ += d;
                card_read += n;
                from = end;
            }
        }
        if taken.is_empty() {
            continue;
        }
        found.push((start, len, card, window, taken.len(), differ));
        let Some(store) = store.as_mut() else {
            continue;
        };
        let mut packed = Vec::new();
        for (at, bytes, title) in taken {
            // The first copy holding a page has it (copies may overlap).
            if !at_pages.insert(at) {
                continue;
            }
            let hash = *blake3::hash(&bytes).as_bytes();
            if seen.insert(hash) {
                let (flags, stored) = format::pack(&bytes, 1);
                packed.push(Packed { hash, raw: bytes.len(), flags, stored: stored.into_owned() });
            }
            pages.push((at, hash, title));
        }
        store(packed);
    }
    found.sort_by_key(|f| std::cmp::Reverse(f.5));
    let differ: u64 = found.iter().map(|f| f.5).sum();
    let most: Vec<String> = found
        .iter()
        .take(8)
        .map(|&(start, len, card, window, n, d)| {
            format!(
                "{start:#x}+{len:#x}{}{}: {n} pages, {d} bytes",
                if card { " card" } else { "" },
                if window { " window" } else { "" }
            )
        })
        .collect();
    tracing::info!(
        copies = all.len(),
        checked_mb = checked >> 20,
        card_read_mb = card_read >> 20,
        with_gpu_bytes = found.len(),
        pages = pages.len(),
        bytes = differ,
        failed,
        seconds = format_args!("{:.1}", started.elapsed().as_secs_f64()),
        most = %most.join("; "),
        "{what}"
    );
    pages
}

/// Copies `n` bytes of `source` from `from` into `buffer` (a read-back
/// buffer) and runs the copy, waiting for it. A buffer between submissions
/// is in the common state, from which a copy takes it.
fn copy_buffer(host: &crate::host::Host, buffer: &ID3D12Resource, source: &ID3D12Resource, from: u64, n: u64) -> bool {
    let Ok(list) = host.new_list() else {
        return false;
    };
    // SAFETY: an open list; live buffers; the range lies in both.
    unsafe { list.list.CopyBufferRegion(buffer, 0, source, from, n) };
    list.close();
    host.execute(&[&list]);
    true
}

/// The subresources a snapshot of its description has (as [`parts`]).
fn parts_of(s: &Snapshot) -> usize {
    let [dimension, _, _, layers, mips, format] = s.desc;
    let layers = if dimension == 4 { 1 } else { layers.max(1) };
    let planes = if matches!(format, 19 | 20 | 44 | 45) { 2 } else { 1 };
    (mips.max(1) * layers * planes) as usize
}

/// `part`'s rows at `at` of `mapped`, packed tightly.
fn packed_rows(mapped: &[u8], part: &Part, at: u64) -> Vec<u8> {
    let f = part.footprint.Footprint;
    let (row, pitch) = (part.row_bytes as usize, f.RowPitch as usize);
    let mut out = Vec::with_capacity(part.bytes() as usize);
    for z in 0..f.Depth as usize {
        for y in 0..part.rows as usize {
            let from = at as usize + (z * part.rows as usize + y) * pitch;
            out.extend_from_slice(&mapped[from..from + row]);
        }
    }
    out
}

/// Hashes and deflates the pieces of a batch's subresources on several
/// threads (a piece `seen` before is only hashed): each subresource's
/// record, by side, and the blobs new to this snapshot.
fn pack_all(
    batch: &[(usize, Part, u64)],
    tight: &[Vec<u8>],
    seen: &Mutex<HashSet<Hash>>,
) -> (Vec<(usize, SnapSub)>, Vec<Packed>) {
    let pieces: Vec<&[u8]> = tight.iter().flat_map(|t| format::pieces(t)).collect();
    let threads = std::thread::available_parallelism().map_or(2, |n| n.get().clamp(1, 6));
    let mut hashes = vec![[0u8; 32]; pieces.len()];
    let packed = Mutex::new(Vec::new());
    std::thread::scope(|scope| {
        let per = pieces.len().div_ceil(threads).max(1);
        for (chunk, out) in pieces.chunks(per).zip(hashes.chunks_mut(per)) {
            let (packed, seen) = (&packed, seen);
            scope.spawn(move || {
                for (piece, hash) in chunk.iter().zip(out) {
                    *hash = *blake3::hash(piece).as_bytes();
                    if !seen.lock().unwrap_or_else(|e| e.into_inner()).insert(*hash) {
                        continue;
                    }
                    let (flags, stored) = format::pack(piece, 1);
                    packed.lock().unwrap_or_else(|e| e.into_inner()).push(Packed {
                        hash: *hash,
                        raw: piece.len(),
                        flags,
                        stored: stored.into_owned(),
                    });
                }
            });
        }
    });
    let mut next = 0;
    let mut subs = Vec::with_capacity(batch.len());
    for (&(i, part, _), t) in batch.iter().zip(tight) {
        let n = format::pieces(t).count();
        let sub = SnapSub {
            index: part.sub,
            row_bytes: part.row_bytes as u32,
            rows: part.rows,
            depth: part.footprint.Footprint.Depth,
            pieces: format::pieces(t).zip(&hashes[next..next + n]).map(|(p, h)| (*h, p.len() as u32)).collect(),
        };
        next += n;
        subs.push((i, sub));
    }
    (subs, packed.into_inner().unwrap_or_else(|e| e.into_inner()))
}

/// Puts each snapshot's contents into its texture (the replay's host
/// texture for it), reading the pieces with `blob`: the bytes put back, or
/// why not (nothing written to a texture not described as the run's was).
/// The uploads of all of them go in batches of at most [`BATCH`] bytes,
/// one submission each.
pub(super) fn restore_all<'b>(
    textures: &[(&Snapshot, &HostTexture)],
    blob: &dyn Fn(&Hash, usize) -> format::Result<std::borrow::Cow<'b, [u8]>>,
) -> Vec<Result<u64, String>> {
    let Some(host) = crate::host::host() else {
        return textures.iter().map(|_| Err("no host GPU".to_owned())).collect();
    };
    let mut out: Vec<Result<u64, String>> = Vec::with_capacity(textures.len());
    // (texture, subresource of the snapshot) for every part to upload.
    let mut wanted: Vec<((usize, usize), Part)> = Vec::new();
    for (t, &(snapshot, texture)) in textures.iter().enumerate() {
        match parts_for(host, snapshot, texture) {
            Ok(parts) => {
                wanted.extend(parts.into_iter().map(|(n, part)| ((t, n), part)));
                out.push(Ok(snapshot.bytes()));
            }
            Err(e) => out.push(Err(e)),
        }
    }
    for (batch, size) in batches(&wanted) {
        let failed = (|| -> Result<(), String> {
            let (buffer, data) = host.upload_buffer(size).ok_or("no upload buffer")?;
            for &((t, n), part, at) in &batch {
                let sub = &textures[t].0.subs[n];
                let mut tight = Vec::with_capacity(sub.bytes() as usize);
                for (hash, len) in &sub.pieces {
                    tight.extend_from_slice(&blob(hash, *len as usize).map_err(|e| e.to_string())?);
                }
                let f = part.footprint.Footprint;
                let (row, pitch) = (part.row_bytes as usize, f.RowPitch as usize);
                for z in 0..f.Depth as usize {
                    for y in 0..part.rows as usize {
                        let line = z * part.rows as usize + y;
                        // SAFETY: inside the upload buffer (`batches` placed
                        // the footprint in it); the row is inside `tight`
                        // (its pieces add up to the rows, checked when
                        // parsed).
                        unsafe {
                            std::ptr::copy_nonoverlapping(
                                tight[line * row..].as_ptr(),
                                data.add(at as usize + line * pitch),
                                row,
                            );
                        }
                    }
                }
            }
            let on: Vec<(&HostTexture, Part, u64)> =
                batch.iter().map(|&((t, _), part, at)| (textures[t].1, part, at)).collect();
            if copy(host, &buffer, &on, false) { Ok(()) } else { Err("no host list".into()) }
        })();
        if let Err(e) = failed {
            for &((t, _), ..) in &batch {
                out[t] = Err(e.clone());
            }
        }
    }
    out
}

/// The parts of `texture` that `snapshot`'s subresources fill, checked
/// against the run's description and layouts.
fn parts_for(host: &crate::host::Host, snapshot: &Snapshot, texture: &HostTexture) -> Result<Vec<(usize, Part)>, String> {
    // SAFETY: a plain query on a live texture.
    let d = unsafe { texture.texture.GetDesc() };
    if desc_key(&d) != snapshot.desc {
        return Err(format!("the host texture is {:?}, the run's was {:?}", desc_key(&d), snapshot.desc));
    }
    let parts = parts(&host.device, &d);
    let mut wanted = Vec::with_capacity(snapshot.subs.len());
    for (n, sub) in snapshot.subs.iter().enumerate() {
        let part = parts.get(sub.index as usize).ok_or("a subresource the texture does not have")?;
        if u64::from(sub.row_bytes) != part.row_bytes || sub.rows != part.rows || sub.depth != part.footprint.Footprint.Depth {
            return Err(format!("subresource {} is laid out unlike the run's", sub.index));
        }
        wanted.push((n, *part));
    }
    Ok(wanted)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn part(sub: u32, total: u64) -> Part {
        Part {
            sub,
            footprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(),
            rows: 1,
            row_bytes: total,
            total,
        }
    }

    #[test]
    fn batches_stay_bounded() {
        let parts: Vec<(usize, Part)> =
            [(0, 40 << 20), (1, 30 << 20), (2, 100), (3, 200 << 20), (4, 1000)].iter().map(|&(s, t)| (s, part(s as u32, t))).collect();
        let batches = batches(&parts);
        let shape: Vec<Vec<usize>> = batches.iter().map(|(b, _)| b.iter().map(|&(s, ..)| s).collect()).collect();
        assert_eq!(shape, vec![vec![0], vec![1, 2], vec![3], vec![4]]);
        for (batch, size) in &batches {
            for &(_, part, at) in batch {
                assert_eq!(at % ALIGN, 0);
                assert!(at + part.total <= *size);
            }
            assert!(*size <= BATCH || batch.len() == 1, "only a part bigger than a batch is alone over it");
        }
    }
}
