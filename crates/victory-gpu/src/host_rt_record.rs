//! Geometry records of host top levels (`VICTORY_HOST_RT_GEORECORD=1`, off
//! unless set; `victory_shader::georecord` has the layout and what a
//! record serves).
//!
//! Each bottom level built keeps its geometries as the record holds them
//! ([`Structure::sources`]: the title's vertex and index addresses,
//! formats, stride and winding bit, vertex count, the matrix of its
//! transform read from title memory for the build where it has one, and
//! why one cannot be served: a transform not read on the CPU or one the
//! card may write counts as `transform`). Each top level built gets a record of its instances in the
//! order of its descs (InstanceIndex): its bottom level's table (one per
//! bottom level), the word the title's normal code reads at the console
//! bottom level's +60 (0 here: see the layout's notes) and the instance
//! desc's matrix. The record lives in memory of its own (upload heap,
//! written by the CPU when the top level is planned, read by shaders as a
//! root SRV), counted under `VICTORY_HOST_RT_MB` with the structures, and
//! goes with its top level as structure memory does (a list that traces
//! the top level holds both; [`KEEP_FRAMES`] after it is let go of, or
//! after the top level's last use with a tidy pool, `VICTORY_HOST_RT_POOL`,
//! which also hands record memory out best fit; evicting bottom levels by
//! their age frees no record). A
//! record that finds no room is counted and the top level built all the
//! same: nothing is refused for a record.
//!
//! The record is bound beside its top level as the root SRV
//! `t<SLOT_GEORECORD + j>` (`victory_shader::emit::SLOT_GEORECORD`) for a
//! top level given at the dispatch's record ([`georecord_for`]). A bind
//! left to its list's submission (a stand-in top level filled there,
//! `VICTORY_HOST_RT_BIND=submit`) is given the stand-in's record: a
//! device-local buffer of its own per top-level stand-in, which the list's
//! prelude fills as it fills the stand-in ([`fill_records`]), by a copy of
//! the record of the top level the stand-in was given there (its clone's
//! source), or of 256 zero bytes (read as no record: the stand-in was
//! built empty, the top level given has no record, or it is larger than
//! the stand-in record). Counted: binds given a stand-in record, and at
//! the submission records given and none. The host line says how many
//! binds were given at the record and how many were left to the
//! submission: a tracer whose top levels were all built in an earlier
//! frame gives every bind there (the reflection tracer reads two records,
//! main and near field; the far loop reads none).
//!
//! The records' cost on the CPU is on the line too: the time spent
//! writing records and reading the bottom levels' geometries for them
//! (the checks included), over the line's window.
//!
//! A transform's matrix is read on the CPU when the build is recorded, but
//! the card's build reads its 48 bytes from the host copy at the list's
//! submission: each served transform is read again there, in order with
//! the list's steps ([`late_transforms`]), and bytes other than the
//! record's go into the records that hold that build (those let go of
//! too, until their memory is free: a list that bound one may still read
//! it) and into the bottom level's sources ([`Planner::transforms_late`]); one shaders may write
//! then, or not there, is left unserved. Counted on the line ("transforms
//! changed before submission").
//!
//! Each bottom level's geometries are checked when it is built: its first
//! triangle and one more read through a record of its own
//! (`victory_shader::georecord::triangle`, the decode the shader's is
//! written after) against the same triangle as this file's own decode for
//! the build gives it (the host's [`Quantized`], [`unpack_meshlets`], its
//! index copies), on the title memory of the build.

use super::{
    Backend, HostGeometry, KEEP_FRAMES, MESHLETS, MOST_READ, Planner, QUANTIZED, R16_UINT, R32_UINT, R32G32B32_FLOAT,
    Span, TitleGeometry, unpack_meshlets, BLOCK, HostInputs, INSTANCE, INSTANCE_ADDRESS, Quantized,
};
use std::collections::HashMap;
use std::sync::{Arc, OnceLock};
use victory_shader::georecord::{self, Geometry, WHYS};

/// Record memory is made in buffers of at least this many bytes.
const RECORD_CHUNK: u64 = 1 << 20;

/// A top level's record: its range of record memory, its GPU address and
/// its bytes (as written).
#[derive(Clone, Debug)]
pub(crate) struct RecordAt {
    pub(crate) span: Span,
    pub(crate) gpu: u64,
    pub(crate) bytes: Arc<[u8]>,
    /// Its bottom levels' tables: the bottom level (id), the build of it
    /// whose geometries the table holds, the table's offset.
    pub(crate) tables: Vec<(u64, u64, u32)>,
}

/// What the records did over a report window.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct RecordCounts {
    /// Records written and their bytes; their instances, of them those
    /// with no host bottom level; their geometry entries, and of them those
    /// whose positions cannot be read, by why (`georecord::WHYS`).
    pub(crate) built: u64,
    pub(crate) bytes: u64,
    pub(crate) instances: u64,
    pub(crate) no_bottom: u64,
    pub(crate) geometries: u64,
    pub(crate) whys: [u64; WHYS.len()],
    /// Top levels built with no record: no room under the cap, or no
    /// device memory or write.
    pub(crate) refused_cap: u64,
    pub(crate) refused_device: u64,
    /// Triangles of bottom levels built read through a record and by the
    /// build's own decode: alike, differing, and those either could not
    /// read.
    pub(crate) checked: u64,
    pub(crate) differing: u64,
    pub(crate) unread: u64,
    /// Binds of a record slot: given the record of the top level bound
    /// there, and given none (a stand-in, or a top level with no record).
    pub(crate) binds_given: u64,
    pub(crate) binds_none: u64,
    /// Binds of a record slot beside a stand-in top level given its
    /// stand-in record; and at the submissions, stand-in records filled
    /// with the record of the top level given (`given`) or with none.
    pub(crate) binds_deferred: u64,
    pub(crate) deferred_given: u64,
    pub(crate) deferred_none: u64,
    /// Microseconds spent writing records and making the bottom levels'
    /// sources (with their checks).
    pub(crate) write_us: u64,
    pub(crate) sources_us: u64,
    /// Geometries whose transform the record serves (of `geometries`; of
    /// those whose positions it serves: none counted under `whys`).
    pub(crate) transformed: u64,
    /// At their builds' submissions ([`late_transforms`]): served
    /// transforms whose 48 bytes were not the ones read for the record
    /// (the build reads them there); of them those that could not be read
    /// again (shaders may write them, or not there), left unserved; and
    /// the record entries written again for them.
    pub(crate) late: u64,
    pub(crate) late_unserved: u64,
    pub(crate) late_entries: u64,
}

/// The served transforms of a bottom level's build (`build` of the
/// structure `id`), each read again at the list's submission in order
/// with its steps, where the card's build reads its 48 bytes
/// ([`late_transforms`]): the geometry's index, the bytes read for the
/// record, and the geometry's entry as that build's records hold it (the
/// bottom level may be built again before this list is submitted: its
/// sources are then another build's).
#[derive(Clone, Debug)]
pub(crate) struct TransformCheck {
    pub(crate) id: u64,
    pub(crate) build: u64,
    pub(crate) at: Vec<(u32, super::Region, Geometry)>,
}

/// What [`late_transforms`] found of a [`TransformCheck`]: each geometry
/// whose transform holds other bytes now, with the entry of that build
/// as the card's build reads it: the matrix read there, or unserved
/// ([`georecord::WHY_TRANSFORM`]: shaders may write it, or it is not
/// there).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct LateTransforms {
    pub(crate) id: u64,
    pub(crate) build: u64,
    pub(crate) changed: Vec<(u32, Geometry)>,
}

/// The served transforms of a bottom level's geometries (`sources`, as
/// [`Planner::sources_of`] gave them) as regions of title memory, to read
/// again at the submission ([`TransformCheck`]).
pub(super) fn transform_regions(geometries: &[TitleGeometry], sources: &[Geometry]) -> Vec<(u32, super::Region, Geometry)> {
    geometries
        .iter()
        .zip(sources)
        .enumerate()
        .filter_map(|(n, (g, s))| {
            let m = s.transform.filter(|_| s.why == 0)?;
            let bytes: Vec<u8> = m.iter().flat_map(|w| w.to_le_bytes()).collect();
            Some((n as u32, super::Region::of(g.transform, &bytes), *s))
        })
        .collect()
}

/// At a list's submission, in order with its steps: each served transform
/// of `checks` read again (`read`), or found written by shaders
/// (`written`); those whose bytes are not the record's.
pub(super) fn late_transforms(
    checks: &[TransformCheck],
    read: &mut dyn FnMut(u64, &mut [u8]) -> bool,
    written: &mut dyn FnMut(u64, u64) -> bool,
) -> Vec<LateTransforms> {
    let mut late = Vec::new();
    for c in checks {
        let mut changed = Vec::new();
        for (n, r, g) in &c.at {
            let mut b = [0u8; 48];
            if written(r.address, 48) || !read(r.address, &mut b) {
                changed.push((*n, Geometry { transform: None, why: georecord::WHY_TRANSFORM, ..*g }));
            } else if super::hash(&b) != r.hash {
                let m = std::array::from_fn(|k| u32::from_le_bytes(b[4 * k..4 * k + 4].try_into().unwrap()));
                changed.push((*n, Geometry { transform: Some(m), ..*g }));
            }
        }
        if !changed.is_empty() {
            late.push(LateTransforms { id: c.id, build: c.build, changed });
        }
    }
    late
}

/// A stand-in record a list's prelude fills ([`fill_records`]): the GPU
/// address of the top-level stand-in it is bound beside, the record's
/// buffer (device-local, in the common state between preludes) and size.
#[derive(Clone)]
pub(crate) struct RecordFill {
    pub(crate) tlas: u64,
    pub(crate) buffer: windows::Win32::Graphics::Direct3D12::ID3D12Resource,
    pub(crate) len: u64,
}

/// Stand-in records are made at least this large, in steps of it.
pub(super) const STAND_IN_RECORD_LEAST: u64 = 64 << 10;

/// The bytes a stand-in record needs for the top-level stand-in whose
/// largest known record (of the top levels its address names, waits for
/// or gave before) is `most` bytes: a quarter more, as for the stand-in.
pub(super) fn stand_in_record_size(most: u64) -> u64 {
    (most + most / 4).max(STAND_IN_RECORD_LEAST).next_multiple_of(STAND_IN_RECORD_LEAST)
}

/// The bytes of zeros a stand-in record given none holds (as the scratch
/// a bind with no record reads: the header and the first entries' places).
pub(super) const NO_RECORD: u64 = 256;

/// Whether `VICTORY_HOST_RT_GEORECORD` (`text`) asks for geometry records:
/// `1`.
pub(super) fn georecord_from(text: Option<&str>) -> bool {
    text.map(str::trim) == Some("1")
}

/// [`georecord_from`] from the environment, with host structures on.
pub(crate) fn georecord() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| super::on() && georecord_from(std::env::var("VICTORY_HOST_RT_GEORECORD").ok().as_deref()))
}

/// The record of the host top level at `tlas` (its GPU address), if it has
/// one; for a top-level stand-in `list`'s prelude fills, its stand-in
/// record, which that prelude fills too ([`fill_records`]); counted as a
/// record slot's bind.
pub(crate) fn georecord_for(tlas: Option<u64>, list: &crate::host::HostList) -> Option<u64> {
    let mut guard = super::state();
    let state = guard.as_mut()?;
    match state.planner.record_bind(tlas) {
        RecordBind::Record(gpu) => {
            state.planner.window.records.binds_given += 1;
            return Some(gpu);
        }
        RecordBind::StandIn(t, need) => {
            if let Some((buffer, gpu, len)) = super::device::record_stand_in(state, t, need) {
                state.planner.window.records.binds_deferred += 1;
                list.host_rt_record(RecordFill { tlas: t, buffer, len });
                return Some(gpu);
            }
        }
        RecordBind::None => {}
    }
    state.planner.window.records.binds_none += 1;
    None
}

/// What a record slot is given for the host top level at a GPU address
/// ([`Planner::record_bind`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RecordBind {
    /// The record of the top level built there (its GPU address).
    Record(u64),
    /// A top-level stand-in filled at the list's submission (its GPU
    /// address): its stand-in record, of at least these bytes, filled there
    /// too ([`fill_records`]).
    StandIn(u64, u64),
    /// Nothing: no top level, or one with no record.
    None,
}

/// At the submission of a list, in its prelude `prelude` (open, after its
/// top-level stand-ins are filled: `all`, each fill and what it was given):
/// each of its stand-in records (`records`) filled with the record of the
/// top level its stand-in was given (the clone's source), else with none
/// ([`NO_RECORD`] zero bytes), counted. One fill per buffer.
pub(super) fn fill_records(
    state: &mut super::State,
    prelude: &windows::Win32::Graphics::Direct3D12::ID3D12GraphicsCommandList,
    records: &[RecordFill],
    all: &[(super::Fill, super::Resolved)],
) {
    let mut copies: Vec<(&RecordFill, Option<(u64, u64)>)> = Vec::with_capacity(records.len());
    for (n, r) in records.iter().enumerate() {
        if records[..n].iter().any(|e| e.buffer == r.buffer) {
            continue;
        }
        let source = all.iter().find(|(f, _)| f.gpu == r.tlas).and_then(|(_, given)| given.source);
        let from = state.planner.record_source(source, r.len);
        let c = &mut state.planner.window.records;
        if from.is_some() {
            c.deferred_given += 1;
        } else {
            c.deferred_none += 1;
        }
        copies.push((r, from));
    }
    super::device::copy_records(state, prelude, &copies);
}

impl Planner {
    /// What a record slot beside the host top level at `tlas` (its GPU
    /// address, `None`: none bound) is given: the top level's record, the
    /// stand-in record of a top-level stand-in, or none.
    pub(crate) fn record_bind(&self, tlas: Option<u64>) -> RecordBind {
        let Some(t) = tlas else {
            return RecordBind::None;
        };
        if let Some(gpu) = self.record_for(t) {
            return RecordBind::Record(gpu);
        }
        match self.stand_in_record_need(t) {
            Some(need) => RecordBind::StandIn(t, need),
            None => RecordBind::None,
        }
    }

    /// The record of the top level at the host address `tlas`.
    pub(crate) fn record_for(&self, tlas: u64) -> Option<u64> {
        self.structures.values().find(|s| s.top && s.gpu == tlas).and_then(|s| s.record.as_ref()).map(|r| r.gpu)
    }

    /// The record a stand-in record of `len` bytes is filled with when its
    /// top-level stand-in was given a clone of the top level at the host
    /// address `source` (`None`: built empty): that top level's record (its
    /// GPU address and bytes) if it has one no larger; else none.
    pub(super) fn record_source(&self, source: Option<u64>, len: u64) -> Option<(u64, u64)> {
        let s = self.structures.values().find(|s| s.top && Some(s.gpu) == source)?;
        let r = s.record.as_ref()?;
        let bytes = r.bytes.len() as u64;
        (bytes <= len).then_some((r.gpu, bytes))
    }

    /// For a top-level stand-in at the host address `tlas`, the bytes its
    /// stand-in record needs ([`stand_in_record_size`] of the largest
    /// record of the top levels its address names, gave before or waits
    /// to give); `None` if `tlas` is no stand-in's.
    pub(super) fn stand_in_record_need(&self, tlas: u64) -> Option<u64> {
        let (&(address, _), _) = self.stand_ins.iter().find(|(_, (_, span))| self.pool.gpu(*span) == tlas)?;
        let named = self.names.get(&address).copied();
        let good = self.goods.get(&address).map(|g| g.id);
        let waiting = self.waits.get(&address).into_iter().flatten().map(|g| g.id);
        let most = named
            .into_iter()
            .chain(good)
            .chain(waiting)
            .filter_map(|id| self.structures.get(&id)?.record.as_ref().map(|r| r.bytes.len() as u64))
            .max()
            .unwrap_or(0);
        Some(stand_in_record_size(most))
    }

    /// Whether the stand-in records' device memory may grow by `size`
    /// bytes under the cap (they are counted with the structures').
    pub(super) fn stand_in_record_room(&self, size: u64) -> bool {
        size <= self.headroom()
    }

    /// The record's bytes of the top level `id` (tests and checks).
    #[cfg(test)]
    pub(crate) fn record_bytes(&self, id: u64) -> Option<Arc<[u8]>> {
        self.structures.get(&id)?.record.as_ref().map(|r| r.bytes.clone())
    }

    /// Record memory let go of [`KEEP_FRAMES`] frames ago or more, held by
    /// no list, is free again.
    pub(super) fn release_records(&mut self, now: u64) {
        let pins = &self.pins;
        let (done, kept): (Vec<_>, Vec<_>) = std::mem::take(&mut self.records_held)
            .into_iter()
            .partition(|&(f, _, id)| f + KEEP_FRAMES <= now && !pins.contains_key(&id));
        self.records_held = kept;
        for (_, r, _) in done {
            self.records.give(r.span);
        }
    }

    /// A bottom level's geometries as its records hold them, each checked
    /// ([`RecordCounts::checked`]).
    pub(super) fn sources_of(
        &mut self,
        backend: &mut dyn Backend,
        geometries: &[TitleGeometry],
        host: &[HostGeometry],
    ) -> Arc<[Geometry]> {
        let started = std::time::Instant::now();
        let sources: Vec<Geometry> = geometries
            .iter()
            .map(|g| {
                Geometry::of_with(
                    g.vertex_buffer,
                    g.index_buffer,
                    g.vertex_format,
                    g.index_format,
                    g.vertex_stride,
                    g.vertex_count,
                    g.index_count,
                    g.transform,
                    transform_of(backend, g.transform),
                )
            })
            .collect();
        for ((g, h), s) in geometries.iter().zip(host).zip(&sources) {
            // (indices the card writes are not on the CPU: not checked)
            if s.why != 0 || h.card.is_some() {
                continue;
            }
            let triangles = if g.index_format == 0 { g.vertex_count / 3 } else { g.index_count / 3 };
            let last = triangles.saturating_sub(1).min(255);
            let one = [georecord::Instance { geometries: Some((std::slice::from_ref(s), 0)), word: 0, matrix: [0.0; 12] }];
            let record = georecord::build(&one);
            for k in if last == 0 { vec![0] } else { vec![0, last] } {
                let ours = georecord::triangle(&record, &mut |at| dword(backend, at), 0, 0, k);
                let built = built_triangle(backend, g, k).map(|t| match s.transform {
                    Some(m) => t.map(|p| georecord::transformed(m.map(f32::from_bits), p)),
                    None => t,
                });
                match (ours, built) {
                    (Ok(t), Some(p)) => {
                        self.window.records.checked += 1;
                        if t.positions.map(|v| v.map(f32::to_bits)) != p.map(|v| v.map(f32::to_bits)) {
                            self.window.records.differing += 1;
                        }
                    }
                    _ => self.window.records.unread += 1,
                }
            }
        }
        self.window.records.sources_us += started.elapsed().as_micros() as u64;
        sources.into()
    }

    /// The record of the top level `id` (just committed) from its remapped
    /// instance descs: written to record memory, its old one let go of.
    pub(super) fn write_record(&mut self, backend: &mut dyn Backend, id: u64, inputs: &HostInputs) {
        let HostInputs::Top { instances, .. } = inputs else {
            return;
        };
        if !self.structures.contains_key(&id) {
            return;
        }
        let started = std::time::Instant::now();
        self.write_record_timed(backend, id, instances);
        self.window.records.write_us += started.elapsed().as_micros() as u64;
    }

    /// [`Planner::write_record`] of the top level `id` from its instance
    /// descs' bytes.
    fn write_record_timed(&mut self, backend: &mut dyn Backend, id: u64, instances: &[u8]) {
        let Some(top) = self.structures.get(&id) else {
            return;
        };
        // The bottom levels it names, by their host address.
        let named: HashMap<u64, u64> =
            top.refs.iter().filter_map(|r| self.structures.get(r).map(|s| (s.gpu, *r))).collect();
        let mut list = Vec::with_capacity(instances.len() / INSTANCE);
        for d in instances.chunks_exact(INSTANCE) {
            let address = u64::from_le_bytes(d[INSTANCE_ADDRESS..INSTANCE].try_into().unwrap());
            let bottom = named.get(&address).and_then(|r| Some((self.structures[r].sources.as_deref()?, *r)));
            let mut matrix = [0.0; 12];
            for (n, m) in matrix.iter_mut().enumerate() {
                *m = f32::from_le_bytes(d[4 * n..4 * n + 4].try_into().unwrap());
            }
            list.push(georecord::Instance { geometries: bottom, word: 0, matrix });
        }
        let bytes: Arc<[u8]> = georecord::build(&list).into();
        let mut tables: Vec<(u64, u64, u32)> = Vec::new();
        for (k, i) in list.iter().enumerate() {
            let Some((_, key)) = i.geometries.filter(|(g, _)| !g.is_empty()) else {
                continue;
            };
            if tables.iter().any(|t| t.0 == key) {
                continue;
            }
            let at = georecord::HEADER + georecord::INSTANCE * k + georecord::I_TABLE;
            let place = u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap());
            tables.push((key, self.structures[&key].builds, place));
        }
        let c = &mut self.window.records;
        c.instances += list.len() as u64;
        c.no_bottom += list.iter().filter(|i| i.geometries.is_none()).count() as u64;
        let mut seen = Vec::new();
        for (g, key) in list.iter().filter_map(|i| i.geometries) {
            if seen.contains(&key) {
                continue;
            }
            seen.push(key);
            c.geometries += g.len() as u64;
            // (a transform read for a geometry unserved for another reason
            // serves nothing)
            c.transformed += g.iter().filter(|g| g.why == 0 && g.transform.is_some()).count() as u64;
            for g in g.iter().filter(|g| g.why != 0) {
                c.whys[(g.why - 1) as usize] += 1;
            }
        }
        let len = (bytes.len() as u64).next_multiple_of(super::ALIGN);
        let span = match self.record_room(backend, len) {
            Ok(s) => s,
            Err(cap) => {
                if cap {
                    self.window.records.refused_cap += 1;
                } else {
                    self.window.records.refused_device += 1;
                }
                self.drop_record(id);
                return;
            }
        };
        let gpu = self.records.gpu(span);
        if !backend.record_write(gpu, &bytes) {
            self.records.give(span);
            self.window.records.refused_device += 1;
            self.drop_record(id);
            return;
        }
        self.window.records.built += 1;
        self.window.records.bytes += len;
        self.drop_record(id);
        if let Some(s) = self.structures.get_mut(&id) {
            s.record = Some(RecordAt { span, gpu, bytes, tables });
        }
    }

    /// The top level `id`'s record, if any, let go of (kept from reuse as
    /// structure memory is, whole: lists that bound it may still read it,
    /// and late transforms go into it until it is free,
    /// [`Planner::transforms_late`]).
    pub(super) fn drop_record(&mut self, id: u64) {
        if let Some(r) = self.structures.get_mut(&id).and_then(|s| s.record.take()) {
            self.records_held.push((self.now, r, id));
        }
    }

    /// Room for `len` bytes of record memory: free, or a new buffer under
    /// the cap. `Err(true)`: at the cap; `Err(false)`: no device memory.
    fn record_room(&mut self, backend: &mut dyn Backend, len: u64) -> Result<Span, bool> {
        if let Some(s) = self.records.take(len, true) {
            return Ok(s);
        }
        let size = len.max(RECORD_CHUNK).next_multiple_of(64 << 10);
        if size > self.headroom() {
            return Err(true);
        }
        let gpu = backend.record_chunk(size).ok_or(false)?;
        self.records.add(gpu, size, true);
        self.records.take(len, true).ok_or(false)
    }

    /// What [`late_transforms`] found at a submission (`late`): each
    /// geometry's entry (its build's, with the matrix read there, or left
    /// unserved, [`georecord::WHY_TRANSFORM`], where it could not be read)
    /// written again in the records that hold that build of its bottom
    /// level (`write`: record memory at a GPU address; only the entries
    /// whose bytes change, each record copied once for all of them), and
    /// in the bottom level's sources, for records written from now on, if
    /// that build is still its last (a later build's sources and records
    /// are its own, read again at its own submission). The records are
    /// the top levels' current ones and those let go of whose memory is
    /// not yet free (`records_held`: the top level built again, or let go
    /// of, after a list bound its record and before that list's
    /// submission; the card's build of it read this build too). Counted:
    /// the geometries whose news changed a record or the sources. The
    /// records were written when their top levels were planned, after this
    /// build; no list that reads them was submitted before this one (a top
    /// level is given only once its bottom levels' builds were submitted,
    /// `Mark`), so none reads them yet.
    pub(crate) fn transforms_late(&mut self, late: &[LateTransforms], write: &mut dyn FnMut(u64, &[u8]) -> bool) {
        let mut news: HashMap<(u64, u64), Vec<(u32, Geometry)>> = HashMap::new();
        // The geometries whose news changed something: (id, build, index)
        // and whether left unserved.
        let mut took: HashMap<(u64, u64, u32), bool> = HashMap::new();
        for l in late {
            news.entry((l.id, l.build)).or_default().extend(&l.changed);
            let Some(bottom) = self.structures.get_mut(&l.id).filter(|b| b.builds == l.build) else {
                continue;
            };
            let Some(sources) = bottom.sources.as_deref() else {
                continue;
            };
            let mut now: Option<Vec<Geometry>> = None;
            for &(n, g) in &l.changed {
                if sources.get(n as usize).is_some_and(|s| *s != g) {
                    now.get_or_insert_with(|| sources.to_vec())[n as usize] = g;
                    took.insert((l.id, l.build, n), g.transform.is_none());
                }
            }
            if let Some(now) = now {
                bottom.sources = Some(now.into());
            }
        }
        if news.is_empty() {
            return;
        }
        let mut entries = 0;
        let current = self.structures.values_mut().filter(|s| s.top).filter_map(|s| s.record.as_mut());
        for r in current.chain(self.records_held.iter_mut().map(|h| &mut h.1)) {
            let mut bytes: Option<Vec<u8>> = None;
            for &(id, build, place) in &r.tables {
                let Some(changed) = news.get(&(id, build)) else {
                    continue;
                };
                for &(n, g) in changed {
                    let e = place as usize + georecord::GEOMETRY * n as usize;
                    if e + georecord::GEOMETRY > r.bytes.len() {
                        continue;
                    }
                    let mut entry = [0u8; georecord::GEOMETRY];
                    georecord::put_geometry(&mut entry, 0, &g);
                    if bytes.as_deref().unwrap_or(&r.bytes)[e..e + georecord::GEOMETRY] == entry {
                        continue;
                    }
                    // (record memory written before: there, and mapped)
                    if write(r.gpu + e as u64, &entry) {
                        bytes.get_or_insert_with(|| r.bytes.to_vec())[e..e + georecord::GEOMETRY].copy_from_slice(&entry);
                        entries += 1;
                        took.insert((id, build, n), g.transform.is_none());
                    }
                }
            }
            if let Some(bytes) = bytes {
                r.bytes = bytes.into();
            }
        }
        let c = &mut self.window.records;
        c.late += took.len() as u64;
        c.late_unserved += took.values().filter(|&&unserved| unserved).count() as u64;
        c.late_entries += entries;
    }

    /// The records' part of the line.
    pub(super) fn record_line(&self, c: &RecordCounts) -> String {
        let mib = |b: u64| b as f64 / (1 << 20) as f64;
        let mut whys = String::new();
        for (name, n) in WHYS.iter().zip(c.whys) {
            whys.push_str(&format!(" {name} {n}"));
        }
        let live: Vec<&RecordAt> = self.structures.values().filter_map(|s| s.record.as_ref()).collect();
        let live_bytes: u64 = live.iter().map(|r| r.bytes.len() as u64).sum();
        let waiting: u64 = self.records_held.iter().map(|(_, r, _)| r.span.len).sum();
        format!(
            "; geometry records (VICTORY_HOST_RT_GEORECORD 1): built {} ({:.2} MiB) in {:.1} ms, bottom levels' sources made and checked in {:.1} ms; instances {} (no host bottom level {}), geometries {} (served through their transform {}) without a readable source:{whys}; triangles checked against the build {} differing {} unread {}; transforms changed before submission {} (read again {}, unserved {}; record entries written again {}); top levels with no record: cap {} device {}; record binds at the dispatch's record given {} none {}, left to the submission (a stand-in record) {}; stand-in records filled at the submission given {} none {} ({:.2} MiB made); live {} ({:.2} MiB) in {:.1} MiB made ({:.1} MiB free, {:.1} MiB let go of and not yet free)",
            c.built,
            mib(c.bytes),
            c.write_us as f64 / 1000.0,
            c.sources_us as f64 / 1000.0,
            c.instances,
            c.no_bottom,
            c.geometries,
            c.transformed,
            c.checked,
            c.differing,
            c.unread,
            c.late,
            c.late - c.late_unserved,
            c.late_unserved,
            c.late_entries,
            c.refused_cap,
            c.refused_device,
            c.binds_given,
            c.binds_none,
            c.binds_deferred,
            c.deferred_given,
            c.deferred_none,
            mib(self.stand_in_records),
            live.len(),
            mib(live_bytes),
            mib(self.records.made),
            mib(self.records.free()),
            mib(waiting),
        )
    }
}

/// The matrix of the transform at the title address `at` (0: none), as
/// the build reads it there: read on the CPU, `None` if it is not there or
/// the card may have written it (its bytes are then not what the build
/// reads).
fn transform_of(backend: &mut dyn Backend, at: u64) -> Option<[f32; 12]> {
    if at == 0 || backend.card_written(at, 48) {
        return None;
    }
    let mut b = [0u8; 48];
    backend.read(at, &mut b).then(|| std::array::from_fn(|n| f32::from_le_bytes(b[4 * n..4 * n + 4].try_into().unwrap())))
}

/// A dword of title memory at `at` (4-byte aligned), read on the CPU.
fn dword(backend: &mut dyn Backend, at: u64) -> Option<u32> {
    let mut b = [0u8; 4];
    backend.read(at, &mut b).then(|| u32::from_le_bytes(b))
}

/// Triangle `k` of `g` as the host's own decode for its build gives it:
/// its indices as [`unpack_meshlets`] or the index copy reads them, its
/// vertices as [`Quantized`] unpacks them or as the floats the build reads
/// from the host copy (format 6). `None`: memory not there.
fn built_triangle(backend: &mut dyn Backend, g: &TitleGeometry, k: u32) -> Option<[[f32; 3]; 3]> {
    let (stride, winding) = (g.vertex_stride & 0x7fff, g.vertex_stride & 0x8000 != 0);
    let indices: [u32; 3] = match g.index_format {
        MESHLETS => {
            let ib = g.index_buffer;
            let all = unpack_meshlets(&mut |offset, out| backend.read(ib + offset, out), k + 1, winding).ok()?;
            all.get(3 * k as usize..3 * k as usize + 3)?.try_into().ok()?
        }
        R16_UINT | R32_UINT => {
            let size = if g.index_format == R32_UINT { 4 } else { 2 };
            let mut b = vec![0u8; 3 * size];
            if !backend.read(g.index_buffer + 3 * size as u64 * u64::from(k), &mut b) {
                return None;
            }
            let at = |j: usize| {
                if size == 4 {
                    u32::from_le_bytes(b[4 * j..4 * j + 4].try_into().unwrap())
                } else {
                    u32::from(u16::from_le_bytes([b[2 * j], b[2 * j + 1]]))
                }
            };
            [at(0), at(1), at(2)]
        }
        _ => [3 * k, 3 * k + 1, 3 * k + 2],
    };
    let mut out = [[0.0; 3]; 3];
    match g.vertex_format {
        QUANTIZED => {
            let mut block = [0u8; BLOCK as usize];
            if !backend.read(g.vertex_buffer - BLOCK, &mut block) {
                return None;
            }
            let q = Quantized::from_block(&block);
            for (o, i) in out.iter_mut().zip(indices) {
                let mut v = [0u8; 8];
                if !backend.read(g.vertex_buffer + u64::from(i) * stride, &mut v) {
                    return None;
                }
                *o = q.position(u32::from_le_bytes(v[0..4].try_into().unwrap()), u32::from_le_bytes(v[4..8].try_into().unwrap()));
            }
        }
        R32G32B32_FLOAT => {
            for (o, i) in out.iter_mut().zip(indices) {
                let mut v = [0u8; 12];
                if u64::from(i) * stride > MOST_READ || !backend.read(g.vertex_buffer + u64::from(i) * stride, &mut v) {
                    return None;
                }
                *o = [0, 1, 2].map(|c| f32::from_le_bytes(v[4 * c..4 * c + 4].try_into().unwrap()));
            }
        }
        _ => return None,
    }
    Some(out)
}
