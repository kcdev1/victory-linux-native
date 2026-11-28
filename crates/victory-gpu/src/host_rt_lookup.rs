//! The irradiance cache's lookup as the probe resolves run it, replayed on
//! the CPU for the probe tracer's near hits (diagnostics builds,
//! `VICTORY_HOST_RT=probes`, in the light tally's samples:
//! `crate::host_rt_light`): which step leaves a hit without the cache's
//! light, on a line of its own every 5 s.
//!
//! A near hit the sun cannot reach gets its only non-direct light from the
//! cache's SH. The probe tracer's records are read by some 90 resolve
//! programs, one dispatch a material (hb frame 600 ops 1438-1543, ha frame
//! 1150 ops 808-895); of the 91 of them disassembled, 89 hold this lookup
//! (the cascades mapped with the offsets at 0x634, the zone index at
//! InstanceID bits 10-22 with its record's word at +52, the constants
//! 0.01 and 25), 0753e7f1 also the record-based one below, b48d48f8 and
//! 6bb493a3 neither. 871583f211e7dae3 reads another tracer's records
//! (3592426e's) and looks the cache up at the point, normal and zone of a
//! 128-byte record of its table 0 dword 648 (0x24ac-0x2518, 0x26b4,
//! 0x2b28: the offsets at 0x684, the centres at 0x5e4), not at a hit: not
//! modelled. The lookup (`CS_RaytracingResolve_ae7b7f3c` 4a55d212: the
//! front lookup 0xd5e4-0xe898, its fallback over the other corners
//! 0xe1d8-0xe854), for a hit at P with normal N:
//! - P' = P + min(0.05 + 0.2 sat(4t), t) normalize(N - r) (0xd394-0xd4ec);
//! - the first cascade c with |s P' + o| < 1 on every axis, none past the
//!   last (the IC constants, one 2044-byte record: o and s_xy at
//!   0x634 + 16c, s_z at 0x690 + 16c, the count at 0x730; 0xd634-0xd7f4,
//!   0xdac0);
//! - g = max(0, R (q / 2 + 1 / 2) - 1 / 2) (R_xy and R_z at 0x58c and
//!   0x590), and the 8 cells around it, each clamped into the grid, index
//!   c R_xy^2 R_z + x R_xy R_z + y R_z + z (0xd838-0xdb4c), tried in turn
//!   (a blue-noise corner first, then the 7 others: a hit is lit if one
//!   passes). A cell passes if its table word is not -1 (no entry) and has
//!   no bit 29 (inside geometry, 0xdb8c-0xdbec); its zone (bits 17-28,
//!   0x1ffd with bit 31: 0xdd58, 0xe080) is the hit's (a hit of zone
//!   0x1ffe takes any, one of 0x1fff weighs them, 0xe08c-0xe0e4); and w =
//!   max(0, N . normalize(C - P')) (C its centre: 0x594 + 16c the centre
//!   and the xy half-size, 0x5f0 + 16c the z half-size, 0xdc64-0xdd88)
//!   times the depth test (0xe06c), 25 w^3 under 0.2, is 0.01 or more
//!   (0xe0e8-0xe114). In 4a55d212 the wrap term is 0 on the probes' path
//!   (not checked in the other programs): it is 1 for v129 lane 4,
//!   (flavour - 4) < 3 (0x138-0x148), and the probes' decode at 0x184 is
//!   taken with that clear (0x150). The cell's value of the
//!   shadow trace does not gate the SH (it only gates the sun's factor of a
//!   zone-0 hit, 0xdbcc-0xdbd8, 0xe85c-0xe8b8);
//! - the hit's zone: dword 13 of its 68-byte zone record (table 0, at bits
//!   10-22 of its instance's ID: 0xa5c, 0x1838, 0x7094-0x70a0); a negative
//!   word is a zone behind a portal (0x70b0-0x71f4). An index past the
//!   records reads 0 (a buffer load out of its view's range), zone 0.
//!
//! The hit is rebuilt from the title's own bottom level (its geometry
//! descs as the title built it, [`built`]), the record's primitive and
//! barycentrics (x weighs the second vertex, y the third: d2 bits 0-10 and
//! d0 bits 16-26 over 2047, the gather's packing at 0x8280-0x83bc), and
//! its instance desc's transform; in the cascades' space: the gather maps
//! its hit points, in the top levels' space, with the same offsets
//! (b58eb3ca 0x7c94-0x7d00, 0x634 and 0x690), but from a copy of the
//! constants of its own, so the two copies of a picture are compared
//! ([`Lookups::early`]).
//!
//! The table the hits are looked up in is the card's: a copy made on the
//! card right after the sampled picture's first probe resolve that binds
//! it (in the resolve's list, from the host copy its view is on,
//! `crate::capture::card_copy`), read once that list has run. Title
//! memory is no measure of it: the card's writes reach title memory only
//! by a submission's copy-back, and the sample reads it as the next
//! picture opens. In l1 frame 600 the picture's `ClearActivation`
//! (ba4e20a2, op 1068: -1 into every cell of the table of the picture's
//! parity) is in a submission run at once (op 4005), while its rebuild
//! (`RegisterAllocationRequests` e07a678d, `UpdateVirtualTable`
//! 5ff1c28e) and the resolves that read the table are in one held
//! (op 6587); the resolves were recorded (op 3865) before the clear was
//! submitted. So title memory may hold the clear and not the rebuild
//! when the sample reads it, and the table of two pictures before at the
//! resolves' recording: l1 and l2 read all -1 in every sample whose words
//! changed since the resolves' recording (15-16 thousand words a sample
//! in l2), and entries in the two that had not.
//! A sample whose copy is not back waits for it ([`MOST_WAIT`] pictures);
//! with no copy (no host copy found for the view) it is looked up in
//! title memory's table, counted apart. The hits are rebuilt from title
//! memory at the sample, which may hold another tracer run's records than
//! the table's picture (in l1 frame 600 the tracer, op 2782, is in the
//! resolves' held submission, and runs again at op 7810): the tracer's
//! hit records are copied on the card with its requests, and a hit is
//! counted with the card's table only where its record in title memory
//! is the card's. The view's slot is checked to show the host copy the
//! bytes are copied from (a slot made on a copy since replaced shows the
//! old one, which the copy would not see). In the same pictures the probe
//! tracer's requests (`crate::host_rt_light::TRACER_REQUESTS_DWORD`, a
//! byte a cell) are copied after its dispatch: whether host hits ask for
//! cells, and whether a hit's 8 cells hold one asked for (the tracer asks
//! at P - D/4 along its ray, the lookup looks around P': a near cell, not
//! the same one).
//!
//! The light and SH a hit is judged by come from title memory at the
//! sample, which holds another run's when the table came back after it
//! (all 3 samples of l3: the table's copy is in the list of every light and
//! SH write). So a picture with its light copied on the card right before
//! its first probe resolve is paired with one run of the resolves
//! ([`Paired`]): its light again as the list of its last probe resolve
//! closes (`crate::host_rt_light::list_closing`), its SH and the distance
//! atlas (table 0 dword 1080, a texture) with the table. Its hits are told
//! by the card's light (written by the resolves or left as it was), and the
//! written ones looked up again with the depth test ([`depth_visible`],
//! 0xdd80-0xe06c) and the card's SH.
//!
//! shortcut: not replayed (but the depth test in the paired part), so a hit
//! is counted by the steps it passes: the depth test against the distance
//! atlas; the portal's side (its 20-byte records are not told from the
//! resolves' other 20-byte views); the material flag that makes a hit exterior (0x7040-0x7050); a
//! zone-0x1fff hit's weight. P' is offset along the normal alone (the
//! ray's direction is not kept), and N is the triangle's own (the
//! resolve's is its vertices' normal), on the side DXR's front face is
//! (clockwise from the origin, left-handed: the cross product of the
//! edges, against the instance's TRIANGLE_FRONT_COUNTERCLOCKWISE flag).

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::Mutex;

use crate::host_rt::{BLOCK, MESHLETS, QUANTIZED, Quantized, R16_UINT, R32_UINT, R32G32B32_FLOAT, TitleGeometry};
use crate::host_rt_light::{Seen, Split};

/// Bottom levels whose geometry descs are kept, the first seen let go
/// first.
const MOST_BOTTOMS: usize = 1 << 16;
/// Near hits a sample rebuilds at most (spread over the sample's): each
/// is a few reads of title memory.
pub(crate) const MOST_HITS: usize = 2048;
/// Table 0 views of the probe resolves, told by their element's bytes.
const CONSTANTS: u64 = 2044;
const SH_ENTRY: u64 = 56;
const ZONE: u64 = 68;
const ZONE_WORD: usize = 52;
/// Views of 4-byte elements kept as cell table candidates.
const MOST_WORDS: usize = 32;
/// The IC constants' cascades at most (their arrays at 0x634, 0x690,
/// 0x594 and 0x5f0 hold 5 apart).
const MOST_CASCADES: u32 = 5;
const INSTANCE: usize = 64;
/// D3D12_RAYTRACING_INSTANCE_FLAG_TRIANGLE_FRONT_COUNTERCLOCKWISE.
const FRONT_COUNTERCLOCKWISE: u8 = 0x2;
/// Zones a hit's lookup takes otherwise (4a55d212 0xe08c-0xe0e4) and the
/// zone of a cell with bit 31.
const ZONE_EXTERIOR: u32 = 0x1ffd;
const ZONE_ANY: u32 = 0x1ffe;
const ZONE_WEIGHED: u32 = 0x1fff;

#[derive(Default)]
struct Bottoms {
    map: HashMap<u64, Vec<TitleGeometry>>,
    order: VecDeque<u64>,
}

impl Bottoms {
    fn put(&mut self, dest: u64, geometries: Vec<TitleGeometry>) {
        if self.map.insert(dest, geometries).is_none() {
            self.order.push_back(dest);
            while self.order.len() > MOST_BOTTOMS {
                if let Some(old) = self.order.pop_front() {
                    self.map.remove(&old);
                }
            }
        }
    }

    fn geometry(&self, blas: u64, index: u32) -> Result<TitleGeometry, Unbuilt> {
        let g = self.map.get(&blas).ok_or(Unbuilt::NoBottom)?;
        g.get(index as usize).copied().ok_or(Unbuilt::Past)
    }
}

static BOTTOMS: Mutex<Option<Bottoms>> = Mutex::new(None);

fn bottoms<R>(f: impl FnOnce(&mut Bottoms) -> R) -> R {
    let mut guard = BOTTOMS.lock().unwrap_or_else(|e| e.into_inner());
    f(guard.get_or_insert_with(Bottoms::default))
}

/// The title built (or refit, or rehydrated) the bottom level at `dest`
/// from `geometries`.
pub(crate) fn built(dest: u64, geometries: &[TitleGeometry]) {
    if geometries.is_empty() || !crate::host_rt_light::on() {
        return;
    }
    bottoms(|b| b.put(dest, geometries.to_vec()));
}

/// The title copied the structure at `source` to `dest`.
pub(crate) fn copied(dest: u64, source: u64) {
    if !crate::host_rt_light::on() {
        return;
    }
    bottoms(|b| {
        if let Some(g) = b.map.get(&source).cloned() {
            b.put(dest, g);
        }
    });
}

/// Why a hit's surface was not rebuilt: its bottom level not seen built,
/// its geometry, primitive or an index past what was, a format not read
/// here, its memory not read, a triangle of no area.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Unbuilt {
    NoBottom = 0,
    Past = 1,
    Format = 2,
    Memory = 3,
    Flat = 4,
}
const UNBUILT_KINDS: usize = 5;

type V3 = [f32; 3];

fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn dot(a: V3, b: V3) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: V3, b: V3) -> V3 {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

/// A 3x4 row-major affine transform (D3D12's instance and geometry
/// transforms) from 48 bytes.
fn rows(b: &[u8]) -> [[f32; 4]; 3] {
    let f = |i: usize| f32::from_le_bytes(b[4 * i..4 * i + 4].try_into().unwrap());
    [[f(0), f(1), f(2), f(3)], [f(4), f(5), f(6), f(7)], [f(8), f(9), f(10), f(11)]]
}

fn apply(m: &[[f32; 4]; 3], v: V3) -> V3 {
    m.map(|r| r[0] * v[0] + r[1] * v[1] + r[2] * v[2] + r[3])
}

fn det(m: &[[f32; 4]; 3]) -> f32 {
    let r = |i: usize| [m[i][0], m[i][1], m[i][2]];
    dot(r(0), cross(r(1), r(2)))
}

fn dword(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(b[at..at + 4].try_into().unwrap())
}

/// Reads `n` bytes of title memory at `at`.
fn bytes(read: &mut dyn FnMut(u64, &mut [u8]) -> bool, at: u64, n: usize) -> Result<Vec<u8>, Unbuilt> {
    let mut b = vec![0u8; n];
    if at == 0 || !read(at, &mut b) {
        return Err(Unbuilt::Memory);
    }
    Ok(b)
}

/// Triangle `k`'s three indices in a format 53 index buffer at `ib`, as
/// `crate::host_rt::unpack_meshlets` takes them for the whole buffer.
fn meshlet_triangle(read: &mut dyn FnMut(u64, &mut [u8]) -> bool, ib: u64, k: u32, winding: bool) -> Result<[u32; 3], Unbuilt> {
    let head = bytes(read, ib, 8)?;
    let (h0, h1) = (dword(&head, 0), dword(&head, 4));
    if k >= h1 {
        return Err(Unbuilt::Past);
    }
    let groups = u64::from(h0 & 0x1ffff);
    let tri_base = 12 + 16 * groups;
    let idx_base = tri_base + 4 * u64::from(h1);
    let w = dword(&bytes(read, ib + tri_base + 4 * u64::from(k), 4)?, 0);
    let g = u64::from(w >> 21);
    if g >= groups {
        return Err(Unbuilt::Past);
    }
    let r = bytes(read, ib + 12 + 16 * g, 8)?;
    let base = u64::from((dword(&r, 4) & 0xffff) | ((dword(&r, 0) >> 14) & 1) << 16);
    let p = [w & 0x7f, (w >> 7) & 0x7f, (w >> 14) & 0x7f].map(|l| base + u64::from(l));
    let p = if winding { [p[2], p[1], p[0]] } else { p };
    let mut out = [0u32; 3];
    for (o, place) in out.iter_mut().zip(p) {
        let b = bytes(read, ib + idx_base + 2 * place, 2)?;
        *o = u32::from(u16::from_le_bytes([b[0], b[1]]));
    }
    Ok(out)
}

/// Triangle `k` of geometry `g` in its bottom level's space (its own
/// transform applied), from title memory.
fn triangle(g: &TitleGeometry, k: u32, read: &mut dyn FnMut(u64, &mut [u8]) -> bool) -> Result<[V3; 3], Unbuilt> {
    if g.kind != 0 || g.vertex_stride > 0xffff {
        return Err(Unbuilt::Format);
    }
    let (stride, winding) = (g.vertex_stride & 0x7fff, g.vertex_stride & 0x8000 != 0);
    let triangles = if g.index_format == 0 { g.vertex_count / 3 } else { g.index_count / 3 };
    if k >= triangles {
        return Err(Unbuilt::Past);
    }
    let k64 = u64::from(k);
    let indices = match (g.index_format, g.index_buffer) {
        (0, 0) => [3 * k, 3 * k + 1, 3 * k + 2],
        (R16_UINT, ib) => {
            let b = bytes(read, ib + 6 * k64, 6)?;
            [0, 1, 2].map(|i| u32::from(u16::from_le_bytes([b[2 * i], b[2 * i + 1]])))
        }
        (R32_UINT, ib) => {
            let b = bytes(read, ib + 12 * k64, 12)?;
            [0, 1, 2].map(|i| dword(&b, 4 * i))
        }
        (MESHLETS, ib) => meshlet_triangle(read, ib, k, winding)?,
        _ => return Err(Unbuilt::Format),
    };
    if indices.iter().any(|&i| i >= g.vertex_count) {
        return Err(Unbuilt::Past);
    }
    let block = match g.vertex_format {
        R32G32B32_FLOAT if stride >= 12 => None,
        QUANTIZED if stride >= 8 && g.vertex_buffer >= BLOCK => {
            Some(Quantized::from_block(&bytes(read, g.vertex_buffer - BLOCK, BLOCK as usize)?))
        }
        _ => return Err(Unbuilt::Format),
    };
    let mut v = [[0f32; 3]; 3];
    for (out, i) in v.iter_mut().zip(indices) {
        let at = g.vertex_buffer + u64::from(i) * stride;
        *out = match &block {
            None => {
                let b = bytes(read, at, 12)?;
                [0, 1, 2].map(|c| f32::from_bits(dword(&b, 4 * c)))
            }
            Some(q) => {
                let b = bytes(read, at, 8)?;
                q.position(dword(&b, 0), dword(&b, 4))
            }
        };
    }
    if g.transform != 0 {
        let m = rows(&bytes(read, g.transform, 48)?);
        v = v.map(|p| apply(&m, p));
    }
    Ok(v)
}

/// A near hit as the lookup takes it: its point (P'), normal, and the
/// distance the record holds.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Surface {
    p: V3,
    n: V3,
}

/// The surface of near hit `record` (12 bytes, the probe tracer's packing)
/// on instance `instance` (its 64-byte desc), `geometry` its bottom
/// level's: P moved off it to P' (see the module notes).
fn surface(
    record: &[u8],
    instance: &[u8],
    geometry: &dyn Fn(u64, u32) -> Result<TitleGeometry, Unbuilt>,
    read: &mut dyn FnMut(u64, &mut [u8]) -> bool,
) -> Result<Surface, Unbuilt> {
    let (d0, d1, d2) = (dword(record, 0), dword(record, 4), dword(record, 8));
    let t = crate::host_rt_light::half((d0 & 0x7fff) as u16);
    let x = (d2 & 0x7ff) as f32 / 2047.0;
    let y = ((d0 >> 16) & 0x7ff) as f32 / 2047.0;
    let blas = u64::from_le_bytes(instance[56..64].try_into().unwrap());
    let g = geometry(blas, d1 & 0x3ff)?;
    let v = triangle(&g, (d2 >> 11) & 0x1ffff, read)?;
    let m = rows(&instance[..48]);
    let w = v.map(|p| apply(&m, p));
    let mut n = cross(sub(w[1], w[0]), sub(w[2], w[0]));
    // The bottom level's edges' cross product, carried by the transform.
    let mut sign = if det(&m) < 0.0 { -1.0 } else { 1.0 };
    if instance[55] & FRONT_COUNTERCLOCKWISE != 0 {
        sign = -sign;
    }
    let len = dot(n, n).sqrt();
    if !len.is_finite() || len <= 0.0 {
        return Err(Unbuilt::Flat);
    }
    n = n.map(|c| sign * c / len);
    let p: V3 = [0, 1, 2].map(|c| (1.0 - x - y) * w[0][c] + x * w[1][c] + y * w[2][c]);
    let off = (0.05 + 0.2 * (4.0 * t).clamp(0.0, 1.0)).min(t).max(0.0);
    Ok(Surface { p: [0, 1, 2].map(|c| p[c] + off * n[c]), n })
}

/// One cascade of the IC constants.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Cascade {
    offset: V3,
    scale: f32,
    scale_z: f32,
    centre: V3,
    half: f32,
    half_z: f32,
}

/// The cache's grid from its 2044-byte constants.
#[derive(Clone, Debug, PartialEq)]
struct Grid {
    res: u32,
    res_z: u32,
    cascades: Vec<Cascade>,
    /// The distance atlas's texel size, x and y (0x6d4, 0x6d8: the
    /// resolve's gather coordinates are scaled by them, 0xde70, 0xde88).
    texel: [f32; 2],
}

impl Grid {
    fn of(b: &[u8]) -> Option<Grid> {
        let d = |at: usize| b.get(at..at + 4).map(|w| u32::from_le_bytes(w.try_into().unwrap()));
        let f = |at: usize| d(at).map(f32::from_bits);
        let (count, res, res_z) = (d(0x730)?, d(0x58c)?, d(0x590)?);
        if !(1..=MOST_CASCADES).contains(&count) || !(1..=256).contains(&res) || !(1..=256).contains(&res_z) {
            return None;
        }
        let cascades = (0..count as usize)
            .map(|c| {
                let k = 16 * c;
                Some(Cascade {
                    offset: [f(0x634 + k)?, f(0x638 + k)?, f(0x63c + k)?],
                    scale: f(0x640 + k)?,
                    scale_z: f(0x690 + k)?,
                    centre: [f(0x594 + k)?, f(0x598 + k)?, f(0x59c + k)?],
                    half: f(0x5a0 + k)?,
                    half_z: f(0x5f0 + k)?,
                })
            })
            .collect::<Option<Vec<_>>>()?;
        let texel = [f(0x6d4).unwrap_or(0.0), f(0x6d8).unwrap_or(0.0)];
        Some(Grid { res, res_z, cascades, texel })
    }

    fn cells(&self) -> usize {
        self.cascades.len() * (self.res as usize).pow(2) * self.res_z as usize
    }
}

/// How far a hit's lookup got: the furthest of its 8 cells.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Step {
    Outside = 0,
    NoEntry = 1,
    Inside = 2,
    Zone = 3,
    Away = 4,
    Passed = 5,
}

/// What a cell of another zone than the hit's was: exterior (bit 31),
/// zone 0, another.
const APART_EXTERIOR: usize = 0;
const APART_ZERO: usize = 1;
const APART_OTHER: usize = 2;
const APART_KINDS: usize = 3;

#[derive(Clone, Debug, PartialEq)]
struct Looked {
    step: Step,
    /// Of the cells of another zone, the first by [`APART_EXTERIOR`] ...
    apart: Option<usize>,
    /// The entries of the cells that pass.
    entries: Vec<u32>,
    /// The 8 cells' indices (none outside the cascades).
    cells: Vec<usize>,
    /// With the distance atlas ([`look_with`]): cells that passed but for
    /// the depth test, those that failed it, and the atlas texels those
    /// cells' tests read by kind ([`TEXEL_ZERO`] ...).
    depth_tested: u32,
    depth_failed: u32,
    texels: [u64; TEXEL_KINDS],
    /// The cascade the hit is in (none outside them).
    cascade: Option<usize>,
}

/// The lookup of a hit at `s` of zone `zone` in `grid` with cell table
/// `table` (4 bytes a cell).
fn look(grid: &Grid, table: &[u8], s: &Surface, zone: u32) -> Looked {
    look_with(grid, table, s, zone, None)
}

/// [`look`], with the depth test against distance atlas `atlas` where one
/// is given: a cell that passes all else passes only if it passes the test
/// too ([`depth_visible`]; with v57 at most 0.001, 0xd6f8, a failed test
/// leaves a weight under the 0.01 cut).
fn look_with(grid: &Grid, table: &[u8], s: &Surface, zone: u32, atlas: Option<&Atlas>) -> Looked {
    let mut out = Looked {
        step: Step::Outside,
        apart: None,
        entries: Vec::new(),
        cells: Vec::new(),
        depth_tested: 0,
        depth_failed: 0,
        texels: [0; TEXEL_KINDS],
        cascade: None,
    };
    let p = s.p;
    let Some((c, k, q)) = grid.cascades.iter().enumerate().find_map(|(c, k)| {
        let q = [k.scale * p[0] + k.offset[0], k.scale * p[1] + k.offset[1], k.scale_z * p[2] + k.offset[2]];
        q.iter().all(|v| v.abs() < 1.0).then_some((c, k, q))
    }) else {
        return out;
    };
    out.cascade = Some(c);
    let (res, res_z) = (i64::from(grid.res), i64::from(grid.res_z));
    let span = [res, res, res_z];
    let base: [i64; 3] = [0, 1, 2].map(|a| ((span[a] as f32 * (0.5 * q[a] + 0.5) - 0.5).max(0.0)).floor() as i64);
    out.step = Step::NoEntry;
    for o in 0..8i64 {
        let corner = [o >> 2, (o >> 1) & 1, o & 1];
        let at: [i64; 3] = [0, 1, 2].map(|a| (base[a] + corner[a]).clamp(0, span[a] - 1));
        let index = c as i64 * res * res * res_z + at[0] * res * res_z + at[1] * res_z + at[2];
        out.cells.push(index as usize);
        let Some(w) = table.get(4 * index as usize..4 * index as usize + 4) else { continue };
        let word = u32::from_le_bytes(w.try_into().unwrap());
        if word == u32::MAX {
            continue;
        }
        if (word >> 29) & 1 != 0 {
            out.step = out.step.max(Step::Inside);
            continue;
        }
        let cell_zone = if word >> 31 != 0 { ZONE_EXTERIOR } else { (word >> 17) & 0xfff };
        if !matches!(zone, ZONE_ANY | ZONE_WEIGHED) && cell_zone != zone {
            out.step = out.step.max(Step::Zone);
            let kind = match cell_zone {
                ZONE_EXTERIOR => APART_EXTERIOR,
                0 => APART_ZERO,
                _ => APART_OTHER,
            };
            out.apart = Some(out.apart.map_or(kind, |was: usize| was.min(kind)));
            continue;
        }
        let centre = [
            k.centre[0] + k.half * (2.0 * (at[0] as f32 + 0.5) / res as f32 - 1.0),
            k.centre[1] + k.half * (2.0 * (at[1] as f32 + 0.5) / res as f32 - 1.0),
            k.centre[2] + k.half_z * (2.0 * (at[2] as f32 + 0.5) / res_z as f32 - 1.0),
        ];
        let d = sub(centre, p);
        let len = dot(d, d).sqrt();
        let w = if len > 0.0 { (dot(d, s.n) / len).max(0.0) } else { 0.0 };
        let w = if w < 0.2 { 25.0 * w * w * w } else { w };
        if w < 0.01 {
            out.step = out.step.max(Step::Away);
            continue;
        }
        if let Some(atlas) = atlas {
            out.depth_tested += 1;
            let entry = word & 0x1ffff;
            if !depth_visible(atlas, grid, k, entry, centre, p, &mut out.texels) {
                out.depth_failed += 1;
                out.step = out.step.max(Step::Away);
                continue;
            }
        }
        out.step = Step::Passed;
        out.entries.push(word & 0x1ffff);
    }
    out
}

/// The probe resolves' distance atlas (an R16_FLOAT texture: 10 by 10
/// texels an entry, 8 by 8 of them its directions and a border, at
/// (entry & 127, entry >> 7)), as the card had it at the first probe
/// resolve of a picture: its texels by row (`pitch` bytes a row).
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Atlas {
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) pitch: usize,
    pub(crate) texels: Vec<u8>,
}

impl Atlas {
    /// The texel at (x, y), clamped into the atlas; 0 past its bytes.
    fn at(&self, x: i64, y: i64) -> f32 {
        let x = x.clamp(0, i64::from(self.width) - 1) as usize;
        let y = y.clamp(0, i64::from(self.height) - 1) as usize;
        let at = y * self.pitch + 2 * x;
        self.texels.get(at..at + 2).map_or(0.0, |b| crate::host_rt_light::half(u16::from_le_bytes([b[0], b[1]])))
    }
}

/// An atlas texel a depth test reads, by kind: exactly 0, of magnitude 1
/// (the splice's miss, -1.0 with no far hit: `victory_shader::splice`),
/// short of the cell's distance from P' (the test fails on it), at or past
/// the test's cap (sqrt(3) cells), other.
const TEXEL_ZERO: usize = 0;
const TEXEL_ONE: usize = 1;
const TEXEL_SHORT: usize = 2;
const TEXEL_CAPPED: usize = 3;
const TEXEL_OTHER: usize = 4;
const TEXEL_KINDS: usize = 5;

/// The depth test of cell `centre` (its entry `entry`, cascade `k` of
/// `grid`) for a hit at `p`, as 4a55d212 runs it (0xdd80-0xe06c): the
/// direction of P' from the cell's centre, z negated (0xdd9c-0xddac),
/// mapped onto the entry's 8 by 8 texels by the octahedral map of
/// 0xddb0-0xde6c (its arctangent polynomial as the program has it), four
/// texels gathered around it (0xde8c: (0, 1), (1, 1), (1, 0), (0, 0)),
/// each |d| capped at 2 sqrt(3) half / R (0xdd78, 0xdf68, 0xe014-0xe02c),
/// blended (0xe040-0xe068); the cell is seen if the blend is at least
/// |C - P'| (0xe06c). The texels read are counted by kind in `texels`.
fn depth_visible(atlas: &Atlas, grid: &Grid, k: &Cascade, entry: u32, centre: V3, p: V3, texels: &mut [u64; TEXEL_KINDS]) -> bool {
    let d = sub(centre, p);
    let len = dot(d, d).sqrt();
    let r = 1.0 / len;
    let (ox, oy) = octahedral(-d[0] * r, -d[1] * r, d[2] * r);
    depth_gather(atlas, grid, k, entry, len, ox, oy, texels)
}

/// The depth test's map of unit direction (x, y, z) onto [-1, 1]^2
/// (4a55d212 0xddb0-0xde6c, its arctangent polynomial as the program has
/// it): z > 0 on the outer triangles, z < 0 on the inner diamond.
fn octahedral(x: f32, y: f32, z: f32) -> (f32, f32) {
    let (ax, ay) = (x.abs(), y.abs());
    let t = ax.min(ay) * (1.0 / (ax.max(ay) + f32::from_bits(0x1f80_0000)));
    let r1 = (1.0 - z.abs()).sqrt();
    let mut q = t.mul_add(f32::from_bits(0xbccd_f082), f32::from_bits(0x3d2b_a368));
    for c in [0x3db4_962e, 0xbe7d_450e, 0x3bc9_c25a, 0x3f22_dfbe] {
        q = q.mul_add(t, f32::from_bits(c));
    }
    let phi = q.mul_add(t, f32::from_bits(0x3688_7c4b));
    let rest = (-q).mul_add(t, f32::from_bits(0x3f7f_ffbc));
    let a = if ax < ay { rest } else { phi };
    let (u, v) = if z > 0.0 {
        ((-a).mul_add(r1, 1.0), 1.0 - (-a).mul_add(r1, r1))
    } else {
        ((-a).mul_add(r1, r1), a * r1)
    };
    let sign = |m: f32, of: f32| f32::from_bits(m.to_bits() ^ (of.to_bits() & 0x8000_0000));
    (sign(u, x), sign(v, y))
}

/// The rest of [`depth_visible`] past the map.
#[allow(clippy::too_many_arguments)]
fn depth_gather(atlas: &Atlas, grid: &Grid, k: &Cascade, entry: u32, len: f32, ox: f32, oy: f32, texels: &mut [u64; TEXEL_KINDS]) -> bool {
    let tile = [(10 * (entry & 127) + 1) as f32, (10 * (entry >> 7) + 1) as f32];
    let at = [
        grid.texel[0] * 4.0f32.mul_add(ox, tile[0] + 4.0),
        grid.texel[1] * 4.0f32.mul_add(oy, tile[1] + 4.0),
    ];
    let tu = at[0] * atlas.width as f32 - 0.5;
    let tv = at[1] * atlas.height as f32 - 0.5;
    let (i, j) = (tu.floor() as i64, tv.floor() as i64);
    let fract = |v: f32| v - v.floor();
    let (fx, fy) = (fract(4.0f32.mul_add(ox, 3.5)), fract(4.0f32.mul_add(oy, 3.5)));
    let cap = f32::from_bits(0x405d_b3d7) * k.half * (1.0 / grid.res as f32);
    let g = [atlas.at(i, j + 1), atlas.at(i + 1, j + 1), atlas.at(i + 1, j), atlas.at(i, j)];
    for v in g {
        let m = v.abs();
        let kind = if m == 0.0 {
            TEXEL_ZERO
        } else if m == 1.0 {
            TEXEL_ONE
        } else if m < len {
            TEXEL_SHORT
        } else if m >= cap {
            TEXEL_CAPPED
        } else {
            TEXEL_OTHER
        };
        texels[kind] += 1;
    }
    let m = g.map(|v| v.abs().min(cap));
    let near = (m[1] - m[0]).mul_add(fx, m[0]);
    let far = (m[2] - m[3]).mul_add(fx, m[3]);
    (near - far).mul_add(fy, far) >= len
}

/// What a hit's zone is ([`hit_zone`]).
const HIT_ZERO: usize = 0;
const HIT_EXTERIOR: usize = 1;
const HIT_ANY: usize = 2;
const HIT_WEIGHED: usize = 3;
const HIT_ROOM: usize = 4;
const HIT_PORTAL: usize = 5;
const HIT_KINDS: usize = 6;

/// The zone of a near hit on `instance` (its desc), `far` its record's far
/// bit, from the zone records `zones`: the zone, whether it is the
/// instance's side of a portal (not replayed), and whether its index is
/// past the records (the word read as 0, as a load past its view's range
/// gives).
fn hit_zone(far: bool, instance: &[u8], zones: &[u8]) -> (u32, bool, bool) {
    if far {
        return (ZONE_EXTERIOR, false, false);
    }
    let id = dword(instance, 48) & 0xff_ffff;
    let at = ((id >> 10) & 0x1fff) as usize * ZONE as usize + ZONE_WORD;
    let Some(w) = zones.get(at..at + 4) else { return (0, false, true) };
    let word = dword(w, 0);
    let portal = (word as i32) < 0 && (word >> 13) & 0x7ff != 0x7ff;
    (word & 0x1fff, portal, false)
}

fn zone_kind(zone: u32, portal: bool) -> usize {
    match zone {
        _ if portal => HIT_PORTAL,
        0 => HIT_ZERO,
        ZONE_EXTERIOR => HIT_EXTERIOR,
        ZONE_ANY => HIT_ANY,
        ZONE_WEIGHED => HIT_WEIGHED,
        _ => HIT_ROOM,
    }
}

/// The cell table's words by kind: no entry, inside geometry (bit 29),
/// exterior (bit 31), an entry of zone 0, of another zone; and the zones
/// held.
const CELL_NONE: usize = 0;
const CELL_INSIDE: usize = 1;
const CELL_EXTERIOR: usize = 2;
const CELL_ZERO: usize = 3;
const CELL_ROOM: usize = 4;
const CELL_KINDS: usize = 5;

fn census(table: &[u8]) -> ([u64; CELL_KINDS], HashSet<u32>) {
    let mut n = [0u64; CELL_KINDS];
    let mut zones = HashSet::new();
    for w in table.chunks_exact(4) {
        let word = u32::from_le_bytes(w.try_into().unwrap());
        let kind = if word == u32::MAX {
            CELL_NONE
        } else if (word >> 29) & 1 != 0 {
            CELL_INSIDE
        } else if word >> 31 != 0 {
            CELL_EXTERIOR
        } else if (word >> 17) & 0xfff == 0 {
            CELL_ZERO
        } else {
            zones.insert((word >> 17) & 0xfff);
            CELL_ROOM
        };
        n[kind] += 1;
    }
    (n, zones)
}

/// Why a sample was not replayed: no constants view (one of 2044-byte
/// elements) seen, the constants not read or not a grid, no cell table
/// (one view of 4-byte elements of the grid's cells) or two, the table not
/// read (or over [`MOST_READ`]), no zone records (68-byte elements) or not
/// read, no SH (56-byte elements) or not read, a view of one of these
/// kinds seen last in another picture than the sampled one (the resolves
/// of the sampled picture bound none, or two apart).
const UNREAD_CONSTANTS: usize = 0;
const UNREAD_GRID: usize = 1;
const UNREAD_TABLE: usize = 2;
const UNREAD_TABLE_MEMORY: usize = 3;
const UNREAD_ZONES: usize = 4;
const UNREAD_SH: usize = 5;
const UNREAD_OLDER: usize = 6;
const UNREAD_KINDS: usize = 7;

/// The most bytes of a view read: a longer view is not read (counted
/// unread, not cut short).
const MOST_READ: u64 = 16 << 20;
/// The IC constants' bytes the two copies are compared over (the grid's
/// sizes to the last cascade array, 0x58c-0x7f0) and those of them the
/// replay reads ([`Grid::of`]: 0x58c-0x733).
const COMPARED: std::ops::Range<usize> = 0x58c..0x7f0;
const REPLAYED: std::ops::Range<usize> = 0x58c..0x734;

/// The outcome of a rebuilt hit: [`Step`] by number, a pass split by its
/// entries' SH (all of coefficient 0 zero, or one with radiance).
const OUT_PASSED_DARK: usize = 5;
const OUT_PASSED_LIT: usize = 6;
const OUT_KINDS: usize = 7;

/// A view and the picture it was seen in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Held {
    range: (u64, u64),
    picture: u64,
}

/// The one table 0 view of `seen` (a dispatch's buffer views) of
/// `element`-byte elements, if there is one; for the IC constants a view
/// of their bytes whatever its element (a raw view of them) as well.
fn one_view(seen: &[Seen], element: u64) -> Option<(u64, u64)> {
    let mut r: Vec<(u64, u64)> = seen
        .iter()
        .filter(|s| !s.uav && s.slot == 0)
        .filter(|s| s.element == element || (element == CONSTANTS && s.range.1 == CONSTANTS))
        .map(|s| s.range)
        .collect();
    r.sort_unstable();
    r.dedup();
    if let [one] = r[..] { Some(one) } else { None }
}

/// The IC constants among a dispatch's buffer views (`seen`), if one view
/// holds them: the gather's own copy (`crate::draw`).
pub(crate) fn constants_view(seen: &[Seen]) -> Option<(u64, u64)> {
    one_view(seen, CONSTANTS)
}

/// The probe resolves' table 0 views of the cache (the last seen of each,
/// with its picture).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct Views {
    constants: Option<Held>,
    sh: Option<Held>,
    zones: Option<Held>,
    words: Vec<(u64, u64)>,
    words_picture: u64,
}

impl Views {
    /// Takes in the buffer views of a probe resolve of picture `picture`:
    /// one view of each kind (none or two apart leave the one seen before,
    /// with its picture).
    pub(crate) fn seen(&mut self, seen: &[Seen], picture: u64) {
        let held = |element: u64, was: Option<Held>| one_view(seen, element).map(|range| Held { range, picture }).or(was);
        self.constants = held(CONSTANTS, self.constants);
        self.sh = held(SH_ENTRY, self.sh);
        self.zones = held(ZONE, self.zones);
        let mut words: Vec<(u64, u64)> =
            seen.iter().filter(|s| !s.uav && s.slot == 0 && s.element == 4).map(|s| s.range).collect();
        words.sort_unstable();
        words.dedup();
        words.truncate(MOST_WORDS);
        if !words.is_empty() {
            self.words = words;
            self.words_picture = picture;
        }
    }

    /// Whether every kind was last seen in picture `picture`.
    fn of(&self, picture: u64) -> bool {
        [self.constants, self.sh, self.zones].iter().all(|h| h.is_none_or(|h| h.picture == picture))
            && (self.words.is_empty() || self.words_picture == picture)
    }
}

/// Counts over a report window.
#[derive(Clone, Debug, Default, PartialEq)]
struct Window {
    samples: u64,
    unread: [u64; UNREAD_KINDS],
    /// Near hits of the samples replayed, those rebuilt at most
    /// [`MOST_HITS`] a sample, by why not rebuilt and by outcome; rebuilt
    /// hits with a cell of another zone by what it was.
    near: u64,
    taken: Split,
    unbuilt: [Split; UNBUILT_KINDS],
    outcomes: [Split; OUT_KINDS],
    apart: [u64; APART_KINDS],
    /// Of the passing hits, those whose entry is past the SH.
    past_sh: u64,
    /// The rebuilt hits by their zone ([`HIT_ZERO`] ...); of the rooms
    /// those of a zone above 12 bits (no cell holds one: the table keeps
    /// bits 17-28) and those held by no cell of the table; the hits whose
    /// zone index is past the records (zone 0).
    zones: [Split; HIT_KINDS],
    wide_rooms: u64,
    unheld_rooms: u64,
    zone_past: u64,
    /// The pictures whose resolves' copy of the IC constants was compared
    /// with the gather's copy of the same picture over [`COMPARED`]: alike,
    /// apart (of them apart in [`REPLAYED`]), not compared (no gather copy
    /// of the picture, or a copy not read).
    copies: [u64; COPY_KINDS],
    /// The replayed hits' instance descs (all 64 bytes) rewritten between
    /// the probe resolves' recording and the sample, of those compared.
    descs_rewritten: u64,
    descs_compared: u64,
    /// The cell table by kind, summed over the samples, and the zones it
    /// held (summed).
    cells: [u64; CELL_KINDS],
    zones_held: u64,
    /// Table words read again at the sample that differ from those at the
    /// probe resolves' recording, of those compared.
    rewritten: u64,
    compared: u64,
    /// The card's copies of the table ([`Lookups::took_table`]): made;
    /// samples whose copy was back at the sample, back later, never back
    /// (lost, of another size, or not back in [`MOST_WAIT`] pictures: not
    /// looked up), of another view than the one the sample found; samples
    /// with none, looked up on title memory's table.
    card_taken: u64,
    card_at_sample: u64,
    card_later: u64,
    card_never: u64,
    card_other_view: u64,
    card_none: u64,
    /// The card's tables by kind (summed) and the zones they held; their
    /// words apart from title memory's at the resolves' recording and at
    /// the sample, of those compared.
    card_cells: [u64; CELL_KINDS],
    card_zones_held: u64,
    card_apart_early: u64,
    card_compared_early: u64,
    card_apart_title: u64,
    card_compared_title: u64,
    /// The probe tracer's requests as the card had them: copies back and
    /// not back (or of another size than a byte a cell) at the lookup,
    /// cells asked (a byte not 0) of the cells; of the hits looked up
    /// inside the cascades with requests read, those with an asked cell
    /// among their 8.
    requests_back: u64,
    requests_not_back: u64,
    asked: u64,
    asked_of: u64,
    hits_asked: u64,
    hits_asked_of: u64,
    /// The probe tracer's hit records as the card had them after its
    /// dispatch, at the lookup of a card table: samples with them back,
    /// not back, with none copied (and of those, copies of another view
    /// than the one the sample read, let go); hits whose record in title memory at the sample is apart from the
    /// card's (another tracer run's: not looked up).
    records_back: u64,
    records_not_back: u64,
    records_none: u64,
    records_other_view: u64,
    record_apart: u64,
    /// The outcomes kept apart from [`Window::outcomes`] (the card's
    /// table, each hit's record as the card's): of those, the samples
    /// whose card table came back after the sample; in the card's table
    /// with no card records to check the hits by; in title memory's
    /// table (no card table copied).
    later_outcomes: [Split; OUT_KINDS],
    unchecked_outcomes: [Split; OUT_KINDS],
    title_outcomes: [Split; OUT_KINDS],
    /// The card copies (table, requests, records) by whether the view's
    /// slot shows the host copy they were made from: another one (the
    /// slot was made on a copy since replaced), or not told (the slot
    /// not found in the bound heaps, or it shows none).
    slot_other: [u64; TAKEN_KINDS],
    slot_untold: [u64; TAKEN_KINDS],
    /// The replay paired with one run of the probe resolves ([`Paired`]):
    /// light copies taken before the first probe resolve and after the
    /// last; samples replayed with both back (of them with the card's SH,
    /// with the atlas), samples whose copies were taken and not all back.
    light_before_taken: u64,
    light_after_taken: u64,
    paired_samples: u64,
    paired_sh: u64,
    paired_atlas: u64,
    paired_void: u64,
    /// Paired samples whose atlas copy is not of the grid's shape (its
    /// texel size times its width and height not 1, or not 10 texels an
    /// entry: another program's texture at that dword), replayed without
    /// the depth test.
    paired_atlas_apart: u64,
    /// Of the hits of [`Window::outcomes`] in paired samples, by the
    /// card's light after the resolves (rays/with no light): all, those
    /// whose light word is the same after the resolves as before (not
    /// written, or written with the same word: a hit shaded black picture
    /// after picture is 0 before and after), those whose word changed;
    /// hits whose slot is past the light.
    paired_near: Split,
    paired_unwritten: Split,
    paired_written: Split,
    paired_past: u64,
    /// All of them by outcome, with the depth test (where the atlas is
    /// back) and the card's SH ([`PAIRED_DEPTH`] ...): [`PAIRED_SAME`]
    /// those whose word is the same, [`PAIRED_CHANGED`] those whose word
    /// changed.
    paired_outcomes: [[Split; PAIRED_KINDS]; 2],
    /// Their cells that passed but for the depth test, those that failed
    /// it, and the atlas texels their tests read, by cascade and kind; as
    /// [`Window::paired_outcomes`], by whether the word changed.
    depth_tested: [u64; 2],
    depth_failed: [u64; 2],
    texels: [[[u64; TEXEL_KINDS]; MOST_CASCADES as usize]; 2],
}

/// [`Window::paired_outcomes`]: a hit whose light word is the same after
/// the resolves as before, one whose word changed.
const PAIRED_SAME: usize = 0;
const PAIRED_CHANGED: usize = 1;

/// The paired replay's outcomes ([`Window::paired_outcomes`]): the steps
/// of [`Step`] up to `Away`, then every cell that passed the rest failed
/// the depth test, passing with the SH coefficient 0 zero, with radiance.
const PAIRED_DEPTH: usize = 5;
const PAIRED_ZERO: usize = 6;
const PAIRED_LIT: usize = 7;
const PAIRED_KINDS: usize = 8;

impl Window {
    /// A card copy of kind `k` ([`TAKEN_TABLE`] ...) by what its view's
    /// slot shows.
    fn slot(&mut self, k: usize, card: &dyn Card) {
        match card.on_slot_copy() {
            Some(true) => {}
            Some(false) => self.slot_other[k] += 1,
            None => self.slot_untold[k] += 1,
        }
    }
}

/// The card copies a picture's lookup takes ([`Window::slot_other`]).
const TAKEN_TABLE: usize = 0;
const TAKEN_REQUESTS: usize = 1;
const TAKEN_RECORDS: usize = 2;
const TAKEN_KINDS: usize = 3;

/// An outcome array of [`Window`] in brief.
fn brief(o: &[Split; OUT_KINDS]) -> String {
    format!(
        "outside {} no entry {} inside geometry {} another zone only {} facing away {} passing dark {} lit {}",
        o[Step::Outside as usize],
        o[Step::NoEntry as usize],
        o[Step::Inside as usize],
        o[Step::Zone as usize],
        o[Step::Away as usize],
        o[OUT_PASSED_DARK],
        o[OUT_PASSED_LIT],
    )
}

/// How the two copies of a picture's IC constants compare ([`Window`]).
const COPY_ALIKE: usize = 0;
const COPY_APART: usize = 1;
const COPY_APART_REPLAYED: usize = 2;
const COPY_UNCOMPARED: usize = 3;
const COPY_KINDS: usize = 4;

/// What a copy made on the card gives ([`Card`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum CardBytes {
    /// The list that makes it has not run yet.
    Waiting,
    Back(Vec<u8>),
    /// It ran, and its bytes could not be read.
    Lost,
}

/// A view's bytes as the card held them where a pass stood in its list
/// (`crate::capture::card_copy`, made in the list right after the pass;
/// a test's own).
pub(crate) trait Card: Send + std::fmt::Debug {
    fn bytes(&self) -> CardBytes;
    /// Whether the list that makes it has run (its bytes are not
    /// [`CardBytes::Waiting`]), without reading them.
    fn landed(&self) -> bool {
        self.bytes() != CardBytes::Waiting
    }
    /// Whether the view's slot shows the host copy the bytes were copied
    /// from (`None`: not told).
    fn on_slot_copy(&self) -> Option<bool>;
}

/// A card copy of view `range` of picture `picture`.
#[derive(Debug)]
struct Taken {
    picture: u64,
    range: (u64, u64),
    card: Box<dyn Card>,
}

/// The pictures a sample waits for its card table at most ([`Pending`]).
const MOST_WAIT: u64 = 8;

/// A near hit rebuilt: whether its ray has no light, its surface, its
/// zone and zone kind ([`HIT_ZERO`] ...), its slot and its record as
/// title memory had it at the sample.
#[derive(Clone, Copy, Debug)]
struct Hit {
    dark: bool,
    s: Surface,
    zone: u32,
    kind: usize,
    slot: usize,
    record: [u8; 12],
}

/// A sample's hits, rebuilt from title memory at the sample, and what
/// their lookup takes besides the table: the grid, the SH, and title
/// memory's table at the sample and at the resolves' recording.
#[derive(Debug)]
struct Built {
    grid: Grid,
    sh: Vec<u8>,
    title: Vec<u8>,
    early: Option<Vec<u8>>,
    hits: Vec<Hit>,
}

/// A sample whose card table had not come back by it: its hits wait
/// for it, [`MOST_WAIT`] pictures at most from `since`.
#[derive(Debug)]
struct Pending {
    since: u64,
    table: Taken,
    requests: Option<Taken>,
    records: Option<Taken>,
    built: Built,
    /// The card's light, SH and atlas of the picture ([`Paired`]); whether
    /// the table was back by the sample (the sample waits for these).
    paired: Paired,
    at_sample: bool,
}

/// The card's bytes of a picture beside its table, for the replay paired
/// with one run of the probe resolves (`crate::host_rt_light`): the
/// resolves' light as the card had it right before the picture's first
/// probe resolve and when the list of its last closed (only the resolves
/// write it: l3 frame 600 ops 3342-3446, one list), and the SH and the
/// distance atlas right after its first probe resolve that binds the
/// table. Title memory's light and SH at the sample are another run's when
/// the table came back after it (all 3 samples of l3).
#[derive(Debug, Default)]
struct Paired {
    before: Option<Taken>,
    after: Option<Taken>,
    sh: Option<Taken>,
    atlas: Option<(Taken, AtlasShape)>,
}

/// The distance atlas's copy's shape: texels across and down, bytes a row.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct AtlasShape {
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) pitch: u32,
}

/// What a paired replay has ([`Paired`]).
#[derive(Debug)]
enum Pairing {
    /// No light copied before the picture's first probe resolve.
    NotTaken,
    /// Copied, and not all back (lost, not back in [`MOST_WAIT`] pictures,
    /// or the light after it never copied).
    Void,
    Back(PairedBytes),
}

#[derive(Debug)]
struct PairedBytes {
    before: Vec<u8>,
    after: Vec<u8>,
    sh: Option<Vec<u8>>,
    atlas: Option<Atlas>,
}

impl Paired {
    /// The parts of picture `picture`, taken; others let go.
    fn of(&mut self, picture: u64) -> Paired {
        let mine = |t: Option<Taken>| t.filter(|t| t.picture == picture);
        Paired {
            before: mine(self.before.take()),
            after: mine(self.after.take()),
            sh: mine(self.sh.take()),
            atlas: self.atlas.take().filter(|(t, _)| t.picture == picture),
        }
    }

    /// Whether a replay need not wait for these: none taken, or all landed
    /// with the light after the resolves among them.
    fn ready(&self) -> bool {
        let landed = |t: &Option<Taken>| t.as_ref().is_none_or(|t| t.card.landed());
        self.before.is_none()
            || (self.after.is_some()
                && landed(&self.before)
                && landed(&self.after)
                && landed(&self.sh)
                && self.atlas.as_ref().is_none_or(|(t, _)| t.card.landed()))
    }

    /// The bytes, if the light before and after are back (of one view and
    /// size); the SH and the atlas where back.
    fn bytes(&self) -> Pairing {
        let (Some(before), Some(after)) = (&self.before, &self.after) else {
            return if self.before.is_none() { Pairing::NotTaken } else { Pairing::Void };
        };
        let (CardBytes::Back(b), CardBytes::Back(a)) = (before.card.bytes(), after.card.bytes()) else {
            return Pairing::Void;
        };
        if before.range != after.range || a.len() != b.len() {
            return Pairing::Void;
        }
        let sh = self.sh.as_ref().and_then(|t| match t.card.bytes() {
            CardBytes::Back(b) => Some(b),
            _ => None,
        });
        let atlas = self.atlas.as_ref().and_then(|(t, shape)| match t.card.bytes() {
            CardBytes::Back(texels) if texels.len() >= shape.pitch as usize * shape.height as usize => Some(Atlas {
                width: shape.width,
                height: shape.height,
                pitch: shape.pitch as usize,
                texels,
            }),
            _ => None,
        });
        Pairing::Back(PairedBytes { before: b, after: a, sh, atlas })
    }
}

/// The replay's state (kept in the light tally).
#[derive(Debug, Default)]
pub(crate) struct Lookups {
    pub(crate) views: Views,
    /// The gather's copy of the IC constants, the last seen.
    gather: Option<Held>,
    /// The cell table as the picture's first probe resolve with one was
    /// recorded; the last picture whose copies were compared.
    early: Option<(u64, Vec<u8>)>,
    compared: Option<u64>,
    /// The cell table as the card had it right after the first probe
    /// resolve of a picture that may be sampled, and the probe tracer's
    /// requests and hit records as the card had them after its first
    /// dispatch of that picture (the picture of that dispatch).
    card_table: Option<Taken>,
    card_requests: Option<Taken>,
    card_records: Option<Taken>,
    tracer_picture: Option<u64>,
    pending: Option<Pending>,
    /// The card's light, SH and atlas of the pictures being recorded; the
    /// last picture the SH and atlas were copied for.
    paired: Paired,
    sh_atlas_picture: Option<u64>,
    w: Window,
}

/// The bytes of buffer range `r`, if readable and at most [`MOST_READ`].
fn range(r: (u64, u64), read: &mut dyn FnMut(u64, &mut [u8]) -> bool) -> Option<Vec<u8>> {
    if r.0 == 0 || r.1 > MOST_READ {
        return None;
    }
    let mut b = vec![0u8; r.1 as usize];
    read(r.0, &mut b).then_some(b)
}

/// Instance desc `index` of instance table `table`.
fn desc(table: &Option<Vec<u8>>, index: usize) -> Option<&[u8]> {
    table.as_ref()?.get(INSTANCE * index..INSTANCE * index + INSTANCE)
}

/// The cell table of `views` for the grid of its constants.
fn table_range(views: &Views, read: &mut dyn FnMut(u64, &mut [u8]) -> bool) -> Result<(u64, u64), usize> {
    let constants = views.constants.ok_or(UNREAD_CONSTANTS)?.range;
    let grid = range(constants, read).and_then(|b| Grid::of(&b)).ok_or(UNREAD_GRID)?;
    let size = 4 * grid.cells() as u64;
    match views.words.iter().filter(|r| r.1 == size).collect::<Vec<_>>()[..] {
        [one] => Ok(*one),
        _ => Err(UNREAD_TABLE),
    }
}

/// Words of two tables apart, and the words compared (none for tables of
/// two sizes).
fn apart(a: &[u8], b: &[u8]) -> (u64, u64) {
    if a.len() != b.len() {
        return (0, 0);
    }
    let n = a.chunks_exact(4).zip(b.chunks_exact(4)).filter(|(x, y)| x != y).count();
    (n as u64, (a.len() / 4) as u64)
}

/// Where a sample's hit is looked up ([`replay`]): in the card's table,
/// its record as the card's (of that sample's own tracer run), of a
/// sample whose card table was back by it or came back later; in the
/// card's table with no card records to tell it by; in title memory's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LookedIn {
    Card { later: bool },
    Unchecked,
    Title,
}

/// The lookup of a sample's rebuilt hits (`built`) in the card's table
/// `card` (counted as the card's, against title memory's; `later`: back
/// after the sample), or with none in title memory's table at the sample;
/// `requests` and `records` the probe tracer's requests and hit records
/// as the card had them, if copied. A hit is counted in
/// [`Window::outcomes`] only where the table is the card's and its record
/// in title memory is the card's: the hits and the table of one picture
/// (title memory may hold another tracer run's records by the sample:
/// the tracer is in the resolves' held submission in l1, and runs twice
/// a picture in l1 frame 600). The others are counted apart.
fn replay(
    w: &mut Window,
    built: &Built,
    card: Option<(&[u8], bool)>,
    requests: Option<&CardBytes>,
    records: Option<&CardBytes>,
    paired: &Pairing,
) {
    match paired {
        Pairing::NotTaken => {}
        Pairing::Void => w.paired_void += 1,
        Pairing::Back(p) => {
            w.paired_samples += 1;
            w.paired_sh += u64::from(p.sh.is_some());
            w.paired_atlas += u64::from(p.atlas.is_some());
        }
    }
    let paired = match paired {
        Pairing::Back(p) if card.is_some() => Some(p),
        _ => None,
    };
    let atlas = paired.and_then(|p| p.atlas.as_ref());
    let atlas = match atlas {
        Some(a) if !atlas_fits(a, &built.grid) => {
            w.paired_atlas_apart += 1;
            None
        }
        a => a,
    };
    let table = card.map_or(built.title.as_slice(), |(t, _)| t);
    let (_, held) = census(table);
    if let Some((card, _)) = card {
        let (cells, zones) = census(card);
        for (s, c) in w.card_cells.iter_mut().zip(cells) {
            *s += c;
        }
        w.card_zones_held += zones.len() as u64;
        if let Some(early) = &built.early {
            let (n, of) = apart(card, early);
            w.card_apart_early += n;
            w.card_compared_early += of;
        }
        let (n, of) = apart(card, &built.title);
        w.card_apart_title += n;
        w.card_compared_title += of;
    }
    // A byte a cell, the table's order.
    let asked = match requests {
        Some(CardBytes::Back(b)) if b.len() == built.grid.cells() => {
            w.requests_back += 1;
            w.asked += b.iter().filter(|&&c| c != 0).count() as u64;
            w.asked_of += b.len() as u64;
            Some(b.as_slice())
        }
        Some(_) => {
            w.requests_not_back += 1;
            None
        }
        None => None,
    };
    // 12 bytes a slot, as title memory's.
    let records = match (card, records) {
        (None, _) => None,
        (Some(_), Some(CardBytes::Back(b))) => {
            w.records_back += 1;
            Some(b.as_slice())
        }
        (Some(_), Some(_)) => {
            w.records_not_back += 1;
            None
        }
        (Some(_), None) => {
            w.records_none += 1;
            None
        }
    };
    for h in &built.hits {
        let into = match (card, records) {
            (None, _) => LookedIn::Title,
            (Some(_), None) => LookedIn::Unchecked,
            (Some((_, later)), Some(r)) => {
                if r.get(12 * h.slot..12 * h.slot + 12) != Some(&h.record[..]) {
                    w.record_apart += 1;
                    continue;
                }
                LookedIn::Card { later }
            }
        };
        if h.kind == HIT_ROOM {
            w.unheld_rooms += u64::from(!held.contains(&h.zone));
        }
        let looked = look(&built.grid, table, &h.s, h.zone);
        let mut past_sh = false;
        let outcome = if looked.step == Step::Passed {
            let lit = |e: &u32| {
                let at = *e as usize * SH_ENTRY as usize;
                built.sh.get(at..at + 6).map(|c| {
                    [0, 2, 4].iter().any(|&k| crate::host_rt_light::half(u16::from_le_bytes([c[k], c[k + 1]])) > 0.0)
                })
            };
            past_sh = looked.entries.iter().any(|e| lit(e).is_none());
            if looked.entries.iter().any(|e| lit(e) == Some(true)) { OUT_PASSED_LIT } else { OUT_PASSED_DARK }
        } else {
            looked.step as usize
        };
        let later = match into {
            LookedIn::Title => {
                w.title_outcomes[outcome].add(h.dark);
                continue;
            }
            LookedIn::Unchecked => {
                w.unchecked_outcomes[outcome].add(h.dark);
                continue;
            }
            LookedIn::Card { later } => later,
        };
        w.outcomes[outcome].add(h.dark);
        if later {
            w.later_outcomes[outcome].add(h.dark);
        }
        if let Some(p) = paired {
            paired_hit(w, built, table, h, p, atlas);
        }
        w.past_sh += u64::from(past_sh);
        if looked.step == Step::Zone
            && let Some(a) = looked.apart
        {
            w.apart[a] += 1;
        }
        if let Some(asked) = asked.filter(|_| looked.step != Step::Outside) {
            w.hits_asked_of += 1;
            w.hits_asked += u64::from(looked.cells.iter().any(|&c| asked.get(c).is_some_and(|&b| b != 0)));
        }
    }
}

/// Whether distance atlas `atlas` is the one `grid` reads (its texel
/// size times the atlas's width and height 1, 10 texels an entry): the
/// atlas copy takes a fixed table dword (`crate::host_rt_light::ATLAS_DWORD`,
/// 4a55d212's), which another resolve's layout may give another texture.
fn atlas_fits(atlas: &Atlas, grid: &Grid) -> bool {
    let one = |texel: f32, n: u32| n > 0 && n.is_multiple_of(10) && (texel * n as f32 - 1.0).abs() < 1e-3;
    one(grid.texel[0], atlas.width) && one(grid.texel[1], atlas.height)
}

/// A hit of the main outcomes in a paired sample ([`Paired`]): told by
/// the card's light after the resolves, whether its word changed, and
/// looked up again with the depth test (`atlas`) and the card's SH, by
/// that. Whatever the word: a slot the resolves shade black again, or
/// with the same word, is not told from one they left.
fn paired_hit(w: &mut Window, built: &Built, table: &[u8], h: &Hit, p: &PairedBytes, atlas: Option<&Atlas>) {
    let word = |b: &[u8]| b.get(4 * h.slot..4 * h.slot + 4).map(|b| u32::from_le_bytes(b.try_into().unwrap()));
    let (Some(before), Some(after)) = (word(&p.before), word(&p.after)) else {
        w.paired_past += 1;
        return;
    };
    let dark = crate::host_rt_light::rgb9e5(after) == [0.0; 3];
    w.paired_near.add(dark);
    let changed = if before == after {
        w.paired_unwritten.add(dark);
        PAIRED_SAME
    } else {
        w.paired_written.add(dark);
        PAIRED_CHANGED
    };
    let looked = look_with(&built.grid, table, &h.s, h.zone, atlas);
    w.depth_tested[changed] += u64::from(looked.depth_tested);
    w.depth_failed[changed] += u64::from(looked.depth_failed);
    if let Some(row) = looked.cascade.and_then(|c| w.texels[changed].get_mut(c)) {
        for (n, k) in row.iter_mut().zip(looked.texels) {
            *n += k;
        }
    }
    let sh = p.sh.as_deref().unwrap_or(&built.sh);
    let outcome = if looked.step == Step::Passed {
        let lit = looked.entries.iter().any(|&e| {
            let at = e as usize * SH_ENTRY as usize;
            sh.get(at..at + 6).is_some_and(|c| {
                [0, 2, 4].iter().any(|&k| crate::host_rt_light::half(u16::from_le_bytes([c[k], c[k + 1]])) > 0.0)
            })
        });
        if lit { PAIRED_LIT } else { PAIRED_ZERO }
    } else if looked.depth_failed > 0 && looked.step == Step::Away {
        PAIRED_DEPTH
    } else {
        looked.step as usize
    };
    w.paired_outcomes[changed][outcome].add(dark);
}

impl Lookups {
    /// The gather's dispatch of picture `picture` with its copy of the IC
    /// constants at `constants`.
    pub(crate) fn gather(&mut self, constants: Option<(u64, u64)>, picture: u64) {
        if let Some(range) = constants {
            self.gather = Some(Held { range, picture });
        }
    }

    /// A probe resolve of picture `picture` (one that may be sampled) is
    /// recorded: the table as the first of them with one is, and, once a
    /// picture, its copy of the IC constants against the gather's copy of
    /// the same picture (both written for the picture by then: the gather
    /// is recorded before the resolves).
    pub(crate) fn early(&mut self, picture: u64, read: &mut dyn FnMut(u64, &mut [u8]) -> bool) {
        if self.compared != Some(picture)
            && let Some(mine) = self.views.constants.filter(|h| h.picture == picture)
        {
            self.compared = Some(picture);
            let theirs = self.gather.filter(|h| h.picture == picture).and_then(|h| range(h.range, read));
            let kind = match (range(mine.range, read), theirs) {
                (Some(a), Some(b)) if a.len() >= COMPARED.end && b.len() >= COMPARED.end => {
                    if a[COMPARED] == b[COMPARED] {
                        COPY_ALIKE
                    } else if a[REPLAYED] == b[REPLAYED] {
                        COPY_APART
                    } else {
                        COPY_APART_REPLAYED
                    }
                }
                _ => COPY_UNCOMPARED,
            };
            self.w.copies[kind] += 1;
        }
        if self.early.as_ref().is_some_and(|(p, _)| *p == picture) {
            return;
        }
        self.early = table_range(&self.views, read).ok().and_then(|r| range(r, read)).map(|b| (picture, b));
    }

    /// A sample of picture `picture`: `near` its near hits' slots and
    /// whether each has no light, `records` the hit records (12 bytes a
    /// slot), `instances` the resolves' two instance tables (bit 29 set:
    /// the first) and `recorded` the same as the probe resolves were
    /// recorded.
    pub(crate) fn sample(
        &mut self,
        picture: u64,
        near: &[(usize, bool)],
        records: (u64, &[u8]),
        instances: &[Option<Vec<u8>>; 2],
        recorded: Option<&[Option<Vec<u8>>; 2]>,
        read: &mut dyn FnMut(u64, &mut [u8]) -> bool,
    ) {
        let geometry = |blas: u64, index: u32| bottoms(|b| b.geometry(blas, index));
        self.sample_with(picture, near, records, instances, recorded, &geometry, read);
    }

    #[allow(clippy::too_many_arguments)]
    fn sample_with(
        &mut self,
        picture: u64,
        near: &[(usize, bool)],
        (records_at, records): (u64, &[u8]),
        instances: &[Option<Vec<u8>>; 2],
        recorded: Option<&[Option<Vec<u8>>; 2]>,
        geometry: &dyn Fn(u64, u32) -> Result<TitleGeometry, Unbuilt>,
        read: &mut dyn FnMut(u64, &mut [u8]) -> bool,
    ) {
        // A sample still waiting gets one more look; then it is let go.
        self.settle(u64::MAX);
        let early = self.early.take().filter(|(p, _)| *p == picture).map(|(_, b)| b);
        let card = self.card_table.take().filter(|t| t.picture == picture);
        let requests = self.card_requests.take().filter(|t| t.picture == picture);
        let records_card = self.card_records.take().filter(|t| t.picture == picture);
        let paired = self.paired.of(picture);
        let w = &mut self.w;
        w.samples += 1;
        // A view a resolve of another picture bound may be another
        // picture's (the cache's buffers alternate between pictures).
        if !self.views.of(picture) {
            w.unread[UNREAD_OLDER] += 1;
            return;
        }
        let at = match table_range(&self.views, read) {
            Ok(at) => at,
            Err(why) => {
                w.unread[why] += 1;
                return;
            }
        };
        let Some(grid) = self.views.constants.and_then(|h| range(h.range, read)).and_then(|b| Grid::of(&b)) else {
            w.unread[UNREAD_GRID] += 1;
            return;
        };
        let Some(table) = range(at, read) else {
            w.unread[UNREAD_TABLE_MEMORY] += 1;
            return;
        };
        let Some(zones) = self.views.zones.and_then(|h| range(h.range, read)) else {
            w.unread[UNREAD_ZONES] += 1;
            return;
        };
        let Some(sh) = self.views.sh.and_then(|h| range(h.range, read)) else {
            w.unread[UNREAD_SH] += 1;
            return;
        };
        if let Some(early) = early.as_ref().filter(|e| e.len() == table.len()) {
            w.compared += (table.len() / 4) as u64;
            w.rewritten += early.chunks_exact(4).zip(table.chunks_exact(4)).filter(|(a, b)| a != b).count() as u64;
        }
        let (cells, held) = census(&table);
        for (s, c) in w.cells.iter_mut().zip(cells) {
            *s += c;
        }
        w.zones_held += held.len() as u64;
        w.near += near.len() as u64;
        let step = near.len().div_ceil(MOST_HITS).max(1);
        let mut hits = Vec::new();
        for &(slot, dark) in near.iter().step_by(step) {
            w.taken.add(dark);
            let Some(record) = records.get(12 * slot..12 * slot + 12) else {
                w.unbuilt[Unbuilt::Memory as usize].add(dark);
                continue;
            };
            let d2 = dword(record, 8);
            let (main, far) = ((d2 >> 29) & 1 != 0, (d2 >> 28) & 1 != 0);
            let index = (dword(record, 4) >> 17) as usize;
            let k = if main { 0 } else { 1 };
            let Some(instance) = desc(&instances[k], index) else {
                w.unbuilt[Unbuilt::Memory as usize].add(dark);
                continue;
            };
            if let Some(was) = recorded.and_then(|r| desc(&r[k], index)) {
                w.descs_compared += 1;
                w.descs_rewritten += u64::from(was != instance);
            }
            let s = match surface(record, instance, geometry, read) {
                Ok(s) => s,
                Err(why) => {
                    w.unbuilt[why as usize].add(dark);
                    continue;
                }
            };
            let (zone, portal, past) = hit_zone(far, instance, &zones);
            w.zone_past += u64::from(past);
            let kind = zone_kind(zone, portal);
            w.zones[kind].add(dark);
            if kind == HIT_ROOM {
                w.wide_rooms += u64::from(zone > 0xfff);
            }
            let record: [u8; 12] = record.try_into().unwrap();
            hits.push(Hit { dark, s, zone, kind, slot, record });
        }
        let built = Built { grid, sh, title: table, early, hits };
        // The card's records of another view than the one the sample read
        // are not this sample's.
        let records_card = records_card.filter(|t| {
            let ours = t.range.0 == records_at;
            w.records_other_view += u64::from(!ours);
            ours
        });
        // The hits are looked up in the table the card had at the
        // resolves, where one was copied; else in title memory's.
        let Some(card) = card else {
            w.card_none += 1;
            let requests = requests.map(|r| r.card.bytes());
            replay(w, &built, None, requests.as_ref(), None, &Pairing::NotTaken);
            return;
        };
        if card.range != at {
            w.card_other_view += 1;
            return;
        }
        match card.card.bytes() {
            CardBytes::Back(b) if b.len() == built.title.len() => {
                w.card_at_sample += 1;
                if paired.ready() {
                    let requests = requests.map(|r| r.card.bytes());
                    let records = records_card.map(|r| r.card.bytes());
                    replay(w, &built, Some((&b, false)), requests.as_ref(), records.as_ref(), &paired.bytes());
                } else {
                    // The light after the resolves, the SH or the atlas
                    // still to come.
                    self.pending = Some(Pending {
                        since: picture,
                        table: card,
                        requests,
                        records: records_card,
                        built,
                        paired,
                        at_sample: true,
                    });
                }
            }
            CardBytes::Waiting => {
                self.pending = Some(Pending {
                    since: picture,
                    table: card,
                    requests,
                    records: records_card,
                    built,
                    paired,
                    at_sample: false,
                });
            }
            _ => w.card_never += 1,
        }
    }

    /// A sample waiting for its card table ([`Pending`]) at picture
    /// `picture` (`u64::MAX`: the last look): looked up once it is back,
    /// let go after [`MOST_WAIT`] pictures.
    pub(crate) fn settle(&mut self, picture: u64) {
        let Some(p) = self.pending.take() else { return };
        let waits = picture < p.since.saturating_add(MOST_WAIT);
        match p.table.card.bytes() {
            CardBytes::Back(b) if b.len() == p.built.title.len() => {
                if waits && !p.paired.ready() {
                    self.pending = Some(p);
                    return;
                }
                if !p.at_sample {
                    self.w.card_later += 1;
                }
                let requests = p.requests.map(|r| r.card.bytes());
                let records = p.records.map(|r| r.card.bytes());
                let paired = p.paired.bytes();
                replay(&mut self.w, &p.built, Some((&b, !p.at_sample)), requests.as_ref(), records.as_ref(), &paired);
            }
            CardBytes::Waiting if waits => self.pending = Some(p),
            _ => self.w.card_never += 1,
        }
    }

    /// Whether the probe resolves' light is wanted copied on the card before
    /// a probe resolve of picture `picture` (one that may be sampled): before
    /// its first, once a picture ([`Paired`]).
    pub(crate) fn wants_light_before(&self, picture: u64) -> bool {
        self.paired.before.as_ref().is_none_or(|t| t.picture != picture)
    }

    /// The card copy of the light (view `range`) made right before the
    /// first probe resolve of picture `picture`.
    pub(crate) fn took_light_before(&mut self, picture: u64, range: (u64, u64), card: Box<dyn Card>) {
        self.w.light_before_taken += 1;
        self.paired.before = Some(Taken { picture, range, card });
    }

    /// Whether picture `picture` has its light copied before its first
    /// probe resolve: then it is wanted after its last.
    pub(crate) fn wants_light_after(&self, picture: u64) -> bool {
        self.paired.before.as_ref().is_some_and(|t| t.picture == picture)
            || self.pending.as_ref().is_some_and(|p| p.table.picture == picture && p.paired.before.is_some())
    }

    /// The card copy of the light (view `range`) made as the list of a probe
    /// resolve of picture `picture` closed (the last such list closed gives
    /// it): to the sample waiting for it, if it was taken.
    pub(crate) fn took_light_after(&mut self, picture: u64, range: (u64, u64), card: Box<dyn Card>) {
        self.w.light_after_taken += 1;
        let taken = Some(Taken { picture, range, card });
        match &mut self.pending {
            Some(p) if p.table.picture == picture => p.paired.after = taken,
            _ => self.paired.after = taken,
        }
    }

    /// Whether the SH and the distance atlas are wanted copied after this
    /// probe resolve of picture `picture`: the first that binds the table,
    /// whose copy was just taken, in a picture with its light copied before.
    /// Once a picture, whether or not the copies could be made.
    pub(crate) fn wants_sh_and_atlas(&mut self, picture: u64) -> bool {
        let wanted = self.sh_atlas_picture != Some(picture)
            && self.card_table.as_ref().is_some_and(|t| t.picture == picture)
            && self.paired.before.as_ref().is_some_and(|t| t.picture == picture);
        if wanted {
            self.sh_atlas_picture = Some(picture);
        }
        wanted
    }

    /// The card copy of the SH (view `range`) made with the table's.
    pub(crate) fn took_sh(&mut self, picture: u64, range: (u64, u64), card: Box<dyn Card>) {
        self.paired.sh = Some(Taken { picture, range, card });
    }

    /// The card copy of the distance atlas (`shape`) made with the table's.
    pub(crate) fn took_atlas(&mut self, picture: u64, shape: AtlasShape, card: Box<dyn Card>) {
        self.paired.atlas = Some((Taken { picture, range: (0, 0), card }, shape));
    }

    /// The table view a card copy is wanted of for picture `picture`, at
    /// a probe resolve of it that may be sampled: the cache's table, once
    /// a picture.
    pub(crate) fn wants_table(&self, picture: u64, read: &mut dyn FnMut(u64, &mut [u8]) -> bool) -> Option<(u64, u64)> {
        if self.card_table.as_ref().is_some_and(|t| t.picture == picture) || !self.views.of(picture) {
            return None;
        }
        table_range(&self.views, read).ok()
    }

    /// The card copy of table view `range` made right after a probe
    /// resolve of picture `picture`.
    pub(crate) fn took_table(&mut self, picture: u64, range: (u64, u64), card: Box<dyn Card>) {
        self.w.card_taken += 1;
        self.w.slot(TAKEN_TABLE, card.as_ref());
        self.card_table = Some(Taken { picture, range, card });
    }

    /// Whether card copies of the probe tracer's requests and records are
    /// wanted for picture `picture`: at its first dispatch of it only.
    pub(crate) fn wants_requests(&self, picture: u64) -> bool {
        self.tracer_picture != Some(picture)
    }

    /// The probe tracer's first dispatch of picture `picture` that may be
    /// sampled ([`Lookups::wants_requests`]).
    pub(crate) fn tracer_seen(&mut self, picture: u64) {
        self.tracer_picture = Some(picture);
    }

    /// The card copy of the probe tracer's requests (view `range`) made
    /// right after its dispatch of picture `picture`.
    pub(crate) fn took_requests(&mut self, picture: u64, range: (u64, u64), card: Box<dyn Card>) {
        self.w.slot(TAKEN_REQUESTS, card.as_ref());
        self.card_requests = Some(Taken { picture, range, card });
    }

    /// The card copy of the probe tracer's hit records (view `range`, 12
    /// bytes a slot) made right after its dispatch of picture `picture`,
    /// with its requests: whether title memory's records at the sample are
    /// that run's.
    pub(crate) fn took_records(&mut self, picture: u64, range: (u64, u64), card: Box<dyn Card>) {
        self.w.slot(TAKEN_RECORDS, card.as_ref());
        self.card_records = Some(Taken { picture, range, card });
    }

    /// The line's text; the window starts again.
    pub(crate) fn line(&mut self) -> String {
        let w = std::mem::take(&mut self.w);
        let o = |k: usize| w.outcomes[k].to_string();
        let u = |k: usize| w.unbuilt[k].to_string();
        let z = |k: usize| w.zones[k].to_string();
        let p = |k: usize, changed: usize| w.paired_outcomes[changed][k].to_string();
        format!(
            "host rt cache lookup: the probe resolves' irradiance cache lookup replayed at the near hits of the \
             sampled pictures (4a55d212 0xd5e4-0xe898: cascade, the 8 cells around P', table word, zone, \
             weight; the depth test against the distance atlas only in the paired part below, a portal's side \
             and a zone-0x1fff hit's weight not replayed; P' along the triangle's normal) samples {} (unread: no constants view {}, constants \
             not a grid {}, no cell table of the grid's size or two {}, table memory not read {}, no zone records \
             {}, no SH {}, a view seen last in another picture {}): near hits {}, rebuilt at most {MOST_HITS} a \
             sample (rays/with no light) {}: not \
             rebuilt: no bottom level seen built {}, geometry, primitive or index past it {}, a format not read \
             {}, memory not read {}, a triangle of no area {}; looked up: outside the cascades {}, its 8 cells \
             with no entry (-1) {}, inside geometry (bit 29) {}, entries of another zone only {} (the first of \
             them exterior (bit 31) {} zone 0 {} another room {}), facing away (weight under 0.01) {}, passing \
             but for the depth test with the SH coefficient 0 zero {} or with radiance {} (entries past the SH \
             {}); the hits' zones (rays/with no light): 0 {} exterior 0x1ffd {} any 0x1ffe {} weighed 0x1fff {} a \
             room {} (above 12 bits {}, held by no cell of the table {}) behind a portal {}; with a zone index \
             past the records (read as 0: zone 0) {}; cell table (summed over the samples): no entry {} inside \
             geometry {} exterior {} zone 0 {} another zone {} (zones held {}); table words rewritten between the \
             probe resolves' recording and the sample {} of {}; the replayed hits' instance descs rewritten {} of \
             {}; the resolves' IC constants against the gather's copy of the same picture (0x58c-0x7f0, pictures): \
             alike {} apart {} apart in the fields replayed (0x58c-0x733) {} not compared {}; the card's own bytes \
             (copied on the card right after the picture's first probe resolve that binds the table, and after its \
             probe tracer for the requests and hit records; the lookup above counts only hits looked up in the \
             card's table whose record title memory had at the sample is the card's): card \
             tables copied {}, back by the sample {}, back later {}, never back (not looked up) {}, of another view \
             than the sample's {}; samples looked up in title memory's table (no card copy) {}; the card's cell \
             table (summed): no entry {} inside geometry {} exterior {} zone 0 {} another zone {} (zones held {}); \
             its words apart from title memory's at the probe resolves' recording {} of {} and at the sample {} of \
             {}; the probe tracer's requests as the card had them after its dispatch (table 1 dword 72, a byte a \
             cell): copies back {} not back {}, cells asked {} of {}; looked-up hits inside the cascades with an \
             asked cell among their 8: {} of {}; the tracer's hit records as the card had them after its dispatch \
             (table 1 dword 88), at the lookups in a card table: back {} not back {} none {} (of another view than \
             the sample's {}); hits whose record in title memory is apart from the card's (another tracer run's, \
             not looked up) {}; of the lookup above, in samples whose card table came back after the sample \
             (rays/with no light): {}; kept apart from it: in the card's table with no card records to check the \
             hits by: {}; in title memory's table (no card table): {}; card copies (the view read through a \
             table made afresh for the dispatch: its dynamic slot; else the title's) of a host copy their view's \
             bound slot does not show (table, requests, records) {} {} {}, slot not told {} {} {}; paired with one run of the probe \
             resolves (the light copied on the card right before the picture's first probe resolve and as the \
             list of its last closed, the SH and the distance atlas right after its first that binds the table): \
             light copies before {} after {}; samples paired {} (with the card's SH {}, with the atlas {}; an \
             atlas not of the grid's shape, not used {}), not all back {}; of the lookup's hits in paired \
             samples by the card's light after the resolves (rays/with no light): all {}, light word the same \
             before and after (not written, or written again with the same word: black again) {}, word changed \
             {} (slot past the light {}); all of them looked up again with the depth test and the card's SH, \
             word the same | word changed: outside {} | {} no entry {} | {} inside geometry {} | {} another \
             zone only {} | {} facing away {} | {} failed the depth test at every cell that passed the rest {} | \
             {} passing with the SH coefficient 0 zero {} | {} or with radiance {} | {}; their cells that passed \
             but for the depth test {} | {}, of them failed it {} | {}; the atlas texels those tests read by \
             cascade (exactly 0/of magnitude 1, the splice's miss/short of the cell's distance/at the cap of \
             sqrt(3) cells or past/other), word the same: {} | word changed: {}",
            w.samples,
            w.unread[UNREAD_CONSTANTS],
            w.unread[UNREAD_GRID],
            w.unread[UNREAD_TABLE],
            w.unread[UNREAD_TABLE_MEMORY],
            w.unread[UNREAD_ZONES],
            w.unread[UNREAD_SH],
            w.unread[UNREAD_OLDER],
            w.near,
            w.taken,
            u(Unbuilt::NoBottom as usize),
            u(Unbuilt::Past as usize),
            u(Unbuilt::Format as usize),
            u(Unbuilt::Memory as usize),
            u(Unbuilt::Flat as usize),
            o(Step::Outside as usize),
            o(Step::NoEntry as usize),
            o(Step::Inside as usize),
            o(Step::Zone as usize),
            w.apart[APART_EXTERIOR],
            w.apart[APART_ZERO],
            w.apart[APART_OTHER],
            o(Step::Away as usize),
            o(OUT_PASSED_DARK),
            o(OUT_PASSED_LIT),
            w.past_sh,
            z(HIT_ZERO),
            z(HIT_EXTERIOR),
            z(HIT_ANY),
            z(HIT_WEIGHED),
            z(HIT_ROOM),
            w.wide_rooms,
            w.unheld_rooms,
            z(HIT_PORTAL),
            w.zone_past,
            w.cells[CELL_NONE],
            w.cells[CELL_INSIDE],
            w.cells[CELL_EXTERIOR],
            w.cells[CELL_ZERO],
            w.cells[CELL_ROOM],
            w.zones_held,
            w.rewritten,
            w.compared,
            w.descs_rewritten,
            w.descs_compared,
            w.copies[COPY_ALIKE],
            w.copies[COPY_APART],
            w.copies[COPY_APART_REPLAYED],
            w.copies[COPY_UNCOMPARED],
            w.card_taken,
            w.card_at_sample,
            w.card_later,
            w.card_never,
            w.card_other_view,
            w.card_none,
            w.card_cells[CELL_NONE],
            w.card_cells[CELL_INSIDE],
            w.card_cells[CELL_EXTERIOR],
            w.card_cells[CELL_ZERO],
            w.card_cells[CELL_ROOM],
            w.card_zones_held,
            w.card_apart_early,
            w.card_compared_early,
            w.card_apart_title,
            w.card_compared_title,
            w.requests_back,
            w.requests_not_back,
            w.asked,
            w.asked_of,
            w.hits_asked,
            w.hits_asked_of,
            w.records_back,
            w.records_not_back,
            w.records_none,
            w.records_other_view,
            w.record_apart,
            brief(&w.later_outcomes),
            brief(&w.unchecked_outcomes),
            brief(&w.title_outcomes),
            w.slot_other[TAKEN_TABLE],
            w.slot_other[TAKEN_REQUESTS],
            w.slot_other[TAKEN_RECORDS],
            w.slot_untold[TAKEN_TABLE],
            w.slot_untold[TAKEN_REQUESTS],
            w.slot_untold[TAKEN_RECORDS],
            w.light_before_taken,
            w.light_after_taken,
            w.paired_samples,
            w.paired_sh,
            w.paired_atlas,
            w.paired_atlas_apart,
            w.paired_void,
            w.paired_near,
            w.paired_unwritten,
            w.paired_written,
            w.paired_past,
            p(Step::Outside as usize, PAIRED_SAME),
            p(Step::Outside as usize, PAIRED_CHANGED),
            p(Step::NoEntry as usize, PAIRED_SAME),
            p(Step::NoEntry as usize, PAIRED_CHANGED),
            p(Step::Inside as usize, PAIRED_SAME),
            p(Step::Inside as usize, PAIRED_CHANGED),
            p(Step::Zone as usize, PAIRED_SAME),
            p(Step::Zone as usize, PAIRED_CHANGED),
            p(Step::Away as usize, PAIRED_SAME),
            p(Step::Away as usize, PAIRED_CHANGED),
            p(PAIRED_DEPTH, PAIRED_SAME),
            p(PAIRED_DEPTH, PAIRED_CHANGED),
            p(PAIRED_ZERO, PAIRED_SAME),
            p(PAIRED_ZERO, PAIRED_CHANGED),
            p(PAIRED_LIT, PAIRED_SAME),
            p(PAIRED_LIT, PAIRED_CHANGED),
            w.depth_tested[PAIRED_SAME],
            w.depth_tested[PAIRED_CHANGED],
            w.depth_failed[PAIRED_SAME],
            w.depth_failed[PAIRED_CHANGED],
            texels(&w.texels[PAIRED_SAME]),
            texels(&w.texels[PAIRED_CHANGED]),
        )
    }
}

/// The atlas texels by cascade ([`Window::texels`]), in brief.
fn texels(t: &[[u64; TEXEL_KINDS]]) -> String {
    t.iter()
        .enumerate()
        .map(|(c, k)| format!("{c} {}", k.iter().map(u64::to_string).collect::<Vec<_>>().join("/")))
        .collect::<Vec<_>>()
        .join(" ")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn f32s(v: &[f32]) -> Vec<u8> {
        v.iter().flat_map(|f| f.to_le_bytes()).collect()
    }

    fn u32s(v: &[u32]) -> Vec<u8> {
        v.iter().flat_map(|w| w.to_le_bytes()).collect()
    }

    /// Title memory of a test: (address, bytes).
    fn memory(parts: Vec<(u64, Vec<u8>)>) -> impl FnMut(u64, &mut [u8]) -> bool {
        move |at, out| {
            for (a, b) in &parts {
                if *a <= at && at + out.len() as u64 <= a + b.len() as u64 {
                    let from = (at - a) as usize;
                    out.copy_from_slice(&b[from..from + out.len()]);
                    return true;
                }
            }
            false
        }
    }

    /// An instance desc: transform rows, ID, flags, bottom level.
    fn instance(m: [[f32; 4]; 3], id: u32, flags: u8, blas: u64) -> Vec<u8> {
        let mut b = f32s(&m.concat());
        b.extend((id | 0xff << 24).to_le_bytes());
        b.extend((u32::from(flags) << 24).to_le_bytes());
        b.extend(blas.to_le_bytes());
        b
    }

    const IDENTITY: [[f32; 4]; 3] = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]];

    /// A near hit's record: t (as a half), primitive, barycentrics x, y
    /// (in 2047ths), instance, geometry, main.
    fn record(t: u16, primitive: u32, x: u32, y: u32, instance: u32, geometry: u32, main: bool) -> Vec<u8> {
        u32s(&[u32::from(t) | y << 16, instance << 17 | geometry, x | primitive << 11 | u32::from(main) << 29 | 1 << 31])
    }

    /// One triangle, R32G32B32 vertices, R16 indices: the hit at its
    /// barycentrics, moved off along the front face's normal, through the
    /// geometry's and the instance's transforms.
    #[test]
    fn a_hit_is_rebuilt_from_its_bottom_level() {
        let vb = 0x1000;
        let ib = 0x2000;
        let tf = 0x3000;
        // Clockwise from -z (left-handed, as DXR has it): the front faces
        // -z.
        let verts = f32s(&[0.0, 0.0, 0.0, 9.0, 9.0, 9.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0]);
        let g = TitleGeometry {
            index_format: R16_UINT,
            vertex_format: R32G32B32_FLOAT,
            index_count: 3,
            vertex_count: 4,
            index_buffer: ib,
            vertex_buffer: vb,
            vertex_stride: 12,
            transform: tf,
            ..TitleGeometry::default()
        };
        let indices: Vec<u8> = [0u16, 2, 3].iter().flat_map(|i| i.to_le_bytes()).collect();
        // The geometry moves it by (0, 0, 5); the instance by (10, 0, 0).
        let geo = f32s(&[1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 5.0]);
        let mut read = memory(vec![(vb, verts), (ib, indices), (tf, geo)]);
        let mut m = IDENTITY;
        m[0][3] = 10.0;
        let inst = instance(m, 0, 0, 0xb1a5);
        let lookup = |blas: u64, index: u32| {
            if blas != 0xb1a5 {
                Err(Unbuilt::NoBottom)
            } else if index == 0 {
                Ok(g)
            } else {
                Err(Unbuilt::Past)
            }
        };
        // t = 1.0 (half 0x3c00): moved by 0.25. x weighs the second
        // vertex (0, 1, 0), y the third (1, 0, 0).
        let s = surface(&record(0x3c00, 0, 1023, 0, 0, 0, true), &inst, &lookup, &mut read).unwrap();
        assert_eq!(s.n, [0.0, 0.0, -1.0]);
        let at = 1023.0 / 2047.0;
        assert!((s.p[0] - 10.0).abs() < 1e-6 && (s.p[1] - at).abs() < 1e-6 && (s.p[2] - 4.75).abs() < 1e-6, "{s:?}");
        // The front counterclockwise: the other side; a mirrored instance
        // keeps the side its edges give.
        let ccw = instance(IDENTITY, 0, FRONT_COUNTERCLOCKWISE, 0xb1a5);
        assert_eq!(surface(&record(0, 0, 0, 0, 0, 0, true), &ccw, &lookup, &mut read).unwrap().n, [0.0, 0.0, 1.0]);
        let mut mirror = IDENTITY;
        mirror[0][0] = -1.0;
        let mirrored = instance(mirror, 0, 0, 0xb1a5);
        assert_eq!(surface(&record(0, 0, 0, 0, 0, 0, true), &mirrored, &lookup, &mut read).unwrap().n, [0.0, 0.0, -1.0]);
        // What is refused.
        let other = instance(IDENTITY, 0, 0, 0xdead);
        assert_eq!(surface(&record(0, 0, 0, 0, 0, 0, true), &other, &lookup, &mut read), Err(Unbuilt::NoBottom));
        assert_eq!(surface(&record(0, 0, 0, 0, 0, 1, true), &inst, &lookup, &mut read), Err(Unbuilt::Past));
        assert_eq!(surface(&record(0, 1, 0, 0, 0, 0, true), &inst, &lookup, &mut read), Err(Unbuilt::Past));
        let mut none = memory(Vec::new());
        assert_eq!(surface(&record(0, 0, 0, 0, 0, 0, true), &inst, &lookup, &mut none), Err(Unbuilt::Memory));
    }

    /// A format 53 triangle is the one the whole buffer's unpack gives.
    #[test]
    fn meshlet_triangles_match_the_builders_unpack() {
        let groups: [[u32; 4]; 2] = [[0x3f80, 0x2_0000, 0, 0], [1 << 14 | 0x7f, 0x1_0003, 1, 2]];
        let word = |l: [u32; 3], g: u32| l[0] | l[1] << 7 | l[2] << 14 | g << 21;
        let words = [word([0, 1, 2], 0), word([0, 127, 5], 1), word([3, 2, 1], 0)];
        let mut b = u32s(&[2, words.len() as u32, 0]);
        for g in &groups {
            b.extend(u32s(g));
        }
        b.extend(u32s(&words));
        b.extend((0..0x1_0003u32 + 128).flat_map(|p| (((p * 7 + 11) & 0xffff) as u16).to_le_bytes()));
        for winding in [false, true] {
            let mut whole = |offset: u64, out: &mut [u8]| {
                let (from, to) = (offset as usize, offset as usize + out.len());
                to <= b.len() && {
                    out.copy_from_slice(&b[from..to]);
                    true
                }
            };
            let all = crate::host_rt::unpack_meshlets(&mut whole, 3, winding).unwrap();
            let mut read = memory(vec![(0x8000, b.clone())]);
            for k in 0..3 {
                assert_eq!(meshlet_triangle(&mut read, 0x8000, k, winding).unwrap()[..], all[3 * k as usize..3 * k as usize + 3]);
            }
            assert_eq!(meshlet_triangle(&mut read, 0x8000, 3, winding), Err(Unbuilt::Past));
        }
    }

    /// IC constants of one cascade over the box centred at (4, -4, 2) with
    /// half-sizes 8 (x, y) and 4 (z), 4 cells on x and y and 2 on z: every
    /// field apart, so that an axis, a field or a sign taken for another
    /// moves the cells.
    fn constants() -> Vec<u8> {
        let mut b = vec![0u8; 2044];
        let put = |b: &mut Vec<u8>, at: usize, w: u32| b[at..at + 4].copy_from_slice(&w.to_le_bytes());
        let f = |b: &mut Vec<u8>, at: usize, v: f32| put(b, at, v.to_bits());
        put(&mut b, 0x730, 1);
        put(&mut b, 0x58c, 4);
        put(&mut b, 0x590, 2);
        // q = (P - centre) / half: s = 1 / half, o = -centre / half.
        f(&mut b, 0x634, -0.5);
        f(&mut b, 0x638, 0.5);
        f(&mut b, 0x63c, -0.5);
        f(&mut b, 0x640, 1.0 / 8.0);
        f(&mut b, 0x690, 1.0 / 4.0);
        f(&mut b, 0x594, 4.0);
        f(&mut b, 0x598, -4.0);
        f(&mut b, 0x59c, 2.0);
        f(&mut b, 0x5a0, 8.0);
        f(&mut b, 0x5f0, 4.0);
        // A distance atlas of one entry's tile, 10 by 10 texels.
        f(&mut b, 0x6d4, 0.1);
        f(&mut b, 0x6d8, 0.1);
        b
    }

    /// The index of cell (x, y, z) of [`constants`]: x R_xy R_z + y R_z + z.
    fn cell(x: u32, y: u32, z: u32) -> usize {
        (x * 8 + y * 2 + z) as usize
    }

    #[test]
    fn the_constants_are_read_field_by_field() {
        let grid = Grid::of(&constants()).unwrap();
        assert_eq!((grid.res, grid.res_z, grid.cells()), (4, 2, 32));
        let k = grid.cascades[0];
        assert_eq!((k.offset, k.scale, k.scale_z), ([-0.5, 0.5, -0.5], 0.125, 0.25));
        assert_eq!((k.centre, k.half, k.half_z), ([4.0, -4.0, 2.0], 8.0, 4.0));
        let mut none = constants();
        none[0x730..0x734].copy_from_slice(&0u32.to_le_bytes());
        assert_eq!(Grid::of(&none), None);
    }

    /// The lookup's steps, the furthest of the 8 cells counted.
    #[test]
    fn the_lookup_counts_how_far_a_hit_gets() {
        let grid = Grid::of(&constants()).unwrap();
        // P' = (5, -3, 3): q = (1/8, 1/8, 1/4); g = 4 (1/16 + 1/2) - 1/2 =
        // 1.75 on x and y (cells 1-2), 2 (1/8 + 1/2) - 1/2 = 0.75 on z
        // (cells 0-1). Centres: x 2 and 6, y -6 and -2, z 0 and 4.
        let up = Surface { p: [5.0, -3.0, 3.0], n: [0.0, 0.0, 1.0] };
        let mut table = vec![u32::MAX; 32];
        let words = |t: &Vec<u32>| u32s(t);
        assert_eq!(look(&grid, &words(&table), &up, 7).step, Step::NoEntry);
        // Past the box on x (q 1.125), and on z only (q 1.25).
        assert_eq!(look(&grid, &words(&table), &Surface { p: [13.0, -3.0, 3.0], ..up }, 7).step, Step::Outside);
        assert_eq!(look(&grid, &words(&table), &Surface { p: [5.0, -3.0, 7.0], ..up }, 7).step, Step::Outside);
        // Cells outside the 8 around P' are not looked at.
        table[cell(0, 1, 1)] = 7 << 17 | 2;
        table[cell(1, 3, 1)] = 7 << 17 | 2;
        assert_eq!(look(&grid, &words(&table), &up, 7).step, Step::NoEntry);
        table[cell(1, 1, 0)] = 1 << 29 | 5;
        assert_eq!(look(&grid, &words(&table), &up, 7).step, Step::Inside);
        // Zone 7 in bits 17-28; bit 31 is exterior.
        table[cell(2, 2, 0)] = 1 << 31 | 3;
        let looked = look(&grid, &words(&table), &up, 7);
        assert_eq!((looked.step, looked.apart), (Step::Zone, Some(APART_EXTERIOR)));
        // A cell below P' (z 0: centre 0) faces away from N = +z.
        table[cell(1, 2, 0)] = 7 << 17 | 9;
        assert_eq!(look(&grid, &words(&table), &up, 7).step, Step::Away);
        let any = look(&grid, &words(&table), &up, ZONE_ANY);
        assert_eq!((any.step, any.entries.len()), (Step::Away, 0));
        // Above it: (2, 2, 1) at (6, -2, 4), w = 1 / sqrt 3; (1, 1, 1) at
        // (2, -6, 4), w = 1 / sqrt 19 = 0.23, over 0.2 so not cubed.
        table[cell(2, 2, 1)] = 7 << 17 | 11;
        table[cell(1, 1, 1)] = 7 << 17 | 12;
        let looked = look(&grid, &words(&table), &up, 7);
        assert_eq!((looked.step, looked.entries.clone()), (Step::Passed, vec![12, 11]));
        assert_eq!(look(&grid, &words(&table), &up, 8).step, Step::Zone);
        let (n, zones) = census(&words(&table));
        assert_eq!(n, [25, 1, 1, 0, 5]);
        assert_eq!(zones, HashSet::from([7]));
    }

    /// A hit's zone from its instance's ID; a far hit is exterior; an
    /// index past the records reads 0.
    #[test]
    fn a_hits_zone_is_its_instances() {
        let mut zones = vec![0u8; 3 * ZONE as usize];
        let put = |z: &mut Vec<u8>, k: usize, w: u32| z[k * 68 + 52..k * 68 + 56].copy_from_slice(&w.to_le_bytes());
        put(&mut zones, 2, 0x4000_0000 | 0x123);
        put(&mut zones, 1, 0x8000_0000 | 5 << 13 | 0x44);
        let inst = instance(IDENTITY, 2 << 10 | 0x3ff, 0, 0);
        assert_eq!(hit_zone(false, &inst, &zones), (0x123, false, false));
        assert_eq!(hit_zone(true, &inst, &zones), (ZONE_EXTERIOR, false, false));
        assert_eq!(hit_zone(false, &instance(IDENTITY, 1 << 10, 0, 0), &zones), (0x44, true, false));
        assert_eq!(hit_zone(false, &instance(IDENTITY, 3 << 10, 0, 0), &zones), (0, false, true));
        assert_eq!(zone_kind(0x123, false), HIT_ROOM);
        assert_eq!(zone_kind(0x44, true), HIT_PORTAL);
        assert_eq!(zone_kind(ZONE_ANY, false), HIT_ANY);
    }

    fn seen(dword: u32, range: (u64, u64), element: u64) -> Seen {
        Seen { slot: 0, dword, uav: false, range, element }
    }

    const IC: u64 = 0x10_000;
    const TABLE: u64 = 0x20_000;
    const ZONES: u64 = 0x30_000;
    const SH: u64 = 0x40_000;
    const VB: u64 = 0x50_000;
    const GATHER: u64 = 0x70_000;
    const RECORDS: u64 = 0x90_000;

    /// A probe resolve's views: the constants raw, the table, a cell value
    /// view of another size, the zone records and the SH.
    fn resolve_views() -> Vec<Seen> {
        vec![
            seen(392, (IC, 2044), 4),
            seen(408, (TABLE, 128), 4),
            seen(632, (0x60_000, 32), 4),
            seen(16, (ZONES, 2 * ZONE), ZONE),
            seen(160, (SH, 112), SH_ENTRY),
        ]
    }

    /// Title memory of a sample: one entry of zone 7 above the triangle,
    /// zone records 0 (zone 7) and 1, entry 1 with radiance, the gather's
    /// copy of the constants `gather`.
    fn sample_memory(gather: Vec<u8>) -> impl FnMut(u64, &mut [u8]) -> bool {
        let mut table = vec![u32::MAX; 32];
        table[cell(2, 2, 1)] = 7 << 17 | 1;
        let mut zones = vec![0u8; 2 * ZONE as usize];
        zones[52..56].copy_from_slice(&7u32.to_le_bytes());
        let mut sh = vec![0u8; 2 * SH_ENTRY as usize];
        sh[56..58].copy_from_slice(&0x3c00u16.to_le_bytes());
        // A triangle in z = 3, its front (the edges' cross product) +z.
        let verts = f32s(&[5.0, -3.0, 3.0, 6.0, -3.0, 3.0, 5.0, -2.0, 3.0]);
        memory(vec![(IC, constants()), (TABLE, u32s(&table)), (ZONES, zones), (SH, sh), (VB, verts), (GATHER, gather)])
    }

    fn geometry() -> TitleGeometry {
        TitleGeometry { vertex_format: R32G32B32_FLOAT, vertex_count: 3, vertex_buffer: VB, vertex_stride: 12, ..TitleGeometry::default() }
    }

    /// A sample: the views told by their elements, the table by the grid's
    /// size, each near hit rebuilt and looked up, counted on the line.
    #[test]
    fn a_sample_is_replayed_and_counted() {
        let mut read = sample_memory(constants());
        let mut t = Lookups::default();
        t.gather(Some((GATHER, 2044)), 5);
        t.views.seen(&resolve_views(), 5);
        // Instances 0 (bottom level 1) and 1 (one not seen built); 2 of
        // zone index 3, past the two records.
        let insts = [Some([instance(IDENTITY, 0, 0, 1), instance(IDENTITY, 0, 0, 2), instance(IDENTITY, 3 << 10, 0, 1)].concat()), None];
        let mut moved = IDENTITY;
        moved[2][3] = 1.0;
        let recorded = [Some([instance(IDENTITY, 0, 0, 1), instance(IDENTITY, 0, 0, 2), instance(moved, 3 << 10, 0, 1)].concat()), None];
        let g = geometry();
        let lookup = |blas: u64, _: u32| if blas == 1 { Ok(g) } else { Err(Unbuilt::NoBottom) };
        // Slot 0 on the triangle, slot 1 on a bottom level not seen, slot
        // 2 on the triangle with an instance of a zone past the records.
        let records =
            [record(0, 0, 1000, 1000, 0, 0, true), record(0, 0, 0, 0, 1, 0, true), record(0, 0, 1000, 1000, 2, 0, true)].concat();
        t.early(5, &mut read);
        // The card had title memory's table and records.
        let mut table = vec![0u8; 128];
        assert!(read(TABLE, &mut table));
        t.took_table(5, (TABLE, 128), card(CardBytes::Back(table)).1);
        t.took_records(5, (RECORDS, records.len() as u64), card(CardBytes::Back(records.clone())).1);
        t.sample_with(5, &[(0, false), (1, true), (2, true)], (RECORDS, &records), &insts, Some(&recorded), &lookup, &mut read);
        let line = t.line();
        assert!(line.contains("near hits 3, rebuilt at most 2048 a sample (rays/with no light) 3/2"), "{line}");
        assert!(line.contains("no bottom level seen built 1/1"), "{line}");
        // Slot 0 passes on (2, 2, 1); slot 2, zone 0, finds only zone 7.
        assert!(line.contains("or with radiance 1/0"), "{line}");
        assert!(line.contains("entries of another zone only 1/1"), "{line}");
        assert!(line.contains("a room 1/0 (above 12 bits 0, held by no cell of the table 0)"), "{line}");
        assert!(line.contains("the hits' zones (rays/with no light): 0 1/1"), "{line}");
        assert!(line.contains("past the records (read as 0: zone 0) 1;"), "{line}");
        assert!(line.contains("no entry 31 inside geometry 0 exterior 0 zone 0 0 another zone 1"), "{line}");
        assert!(line.contains("rewritten between the probe resolves' recording and the sample 0 of 32"), "{line}");
        assert!(line.contains("instance descs rewritten 1 of 3"), "{line}");
        assert!(line.contains("alike 1 apart 0 apart in the fields replayed (0x58c-0x733) 0 not compared 0"), "{line}");
        // Without the constants' view: counted as why.
        let mut t = Lookups::default();
        t.sample_with(6, &[(0, false)], (RECORDS, &records), &insts, None, &lookup, &mut read);
        assert!(t.line().contains("unread: no constants view 1"));
    }

    /// A card copy whose bytes a test sets, and whether its view's slot
    /// shows its host copy.
    #[derive(Debug, Clone)]
    struct TestCard(std::sync::Arc<Mutex<CardBytes>>, Option<bool>);

    impl Card for TestCard {
        fn bytes(&self) -> CardBytes {
            self.0.lock().unwrap().clone()
        }

        fn on_slot_copy(&self) -> Option<bool> {
            self.1
        }
    }

    fn card(b: CardBytes) -> (TestCard, Box<dyn Card>) {
        let c = TestCard(std::sync::Arc::new(Mutex::new(b)), Some(true));
        (c.clone(), Box::new(c))
    }

    /// The card's table of [`sample_memory`]'s grid: the entry of zone 7
    /// above the triangle, and one more.
    fn card_table() -> Vec<u8> {
        let mut table = vec![u32::MAX; 32];
        table[cell(2, 2, 1)] = 7 << 17 | 1;
        table[cell(0, 0, 0)] = 3 << 17 | 4;
        u32s(&table)
    }

    /// A sample of a resolve whose table title memory has as all -1 (the
    /// next picture's clear copied back) while the card had entries.
    fn cleared_memory() -> impl FnMut(u64, &mut [u8]) -> bool {
        let mut inner = sample_memory(constants());
        let cleared = u32s(&[u32::MAX; 32]);
        move |at, out| {
            if at == TABLE && out.len() == cleared.len() {
                out.copy_from_slice(&cleared);
                return true;
            }
            inner(at, out)
        }
    }

    /// The hit of [`a_sample_is_replayed_and_counted`] on the triangle.
    fn one_hit() -> (Vec<u8>, [Option<Vec<u8>>; 2]) {
        (record(0, 0, 1000, 1000, 0, 0, true), [Some(instance(IDENTITY, 0, 0, 1)), None])
    }

    /// With a card copy back by the sample, the hits are looked up in the
    /// card's table, not title memory's; the card's table and the
    /// tracer's requests are counted.
    #[test]
    fn a_sample_looks_up_the_cards_table() {
        let mut read = cleared_memory();
        let g = geometry();
        let lookup = |_: u64, _: u32| Ok(g);
        let (records, insts) = one_hit();
        let mut t = Lookups::default();
        t.views.seen(&resolve_views(), 5);
        t.early(5, &mut read);
        assert_eq!(t.wants_table(5, &mut read), Some((TABLE, 128)));
        let (_, table) = card(CardBytes::Back(card_table()));
        t.took_table(5, (TABLE, 128), table);
        assert_eq!(t.wants_table(5, &mut read), None);
        assert!(t.wants_requests(5));
        // A byte a cell: the cell above the hit asked for, and another.
        let mut asked = vec![0u8; 32];
        asked[cell(2, 2, 1)] = 64;
        asked[cell(3, 3, 1)] = 64;
        let (_, requests) = card(CardBytes::Back(asked));
        t.tracer_seen(5);
        t.took_requests(5, (0xa0_000, 32), requests);
        t.took_records(5, (RECORDS, 12), card(CardBytes::Back(records.clone())).1);
        assert!(!t.wants_requests(5));
        t.sample_with(5, &[(0, true)], (RECORDS, &records), &insts, None, &lookup, &mut read);
        let line = t.line();
        assert!(line.contains("its 8 cells with no entry (-1) 0/0"), "{line}");
        assert!(line.contains("at the lookups in a card table: back 1 not back 0 none 0 (of another view than the sample's 0)"), "{line}");
        assert!(line.contains("apart from the card's (another tracer run's, not looked up) 0;"), "{line}");
        assert!(line.contains("slot does not show (table, requests, records) 0 0 0, slot not told 0 0 0"), "{line}");
        assert!(line.contains("or with radiance 1/1"), "{line}");
        // Title memory's table as before.
        assert!(line.contains("cell table (summed over the samples): no entry 32 inside"), "{line}");
        assert!(line.contains("card tables copied 1, back by the sample 1, back later 0, never back (not looked up) 0"), "{line}");
        assert!(line.contains("looked up in title memory's table (no card copy) 0;"), "{line}");
        assert!(line.contains("no entry 30 inside geometry 0 exterior 0 zone 0 0 another zone 2 (zones held 2)"), "{line}");
        assert!(line.contains("recording 2 of 32 and at the sample 2 of 32;"), "{line}");
        assert!(line.contains("copies back 1 not back 0, cells asked 2 of 32;"), "{line}");
        assert!(line.contains("an asked cell among their 8: 1 of 1"), "{line}");
        // Without a card copy: title memory's table, counted as such and
        // kept apart from the lookup in the card's.
        t.sample_with(5, &[(0, true)], (RECORDS, &records), &insts, None, &lookup, &mut read);
        let line = t.line();
        assert!(line.contains("its 8 cells with no entry (-1) 0/0"), "{line}");
        assert!(line.contains("looked up in title memory's table (no card copy) 1;"), "{line}");
        assert!(line.contains("in title memory's table (no card table): outside 0/0 no entry 1/1 inside"), "{line}");
        // The card's table with no card records, or records of another
        // tracer run (title memory's record apart from the card's), or of
        // another view: not in the lookup above.
        let other = record(0, 0, 0, 1000, 0, 0, true);
        for (rec, at) in [(None, RECORDS), (Some(other), RECORDS), (Some(records.clone()), RECORDS + 12)] {
            t.took_table(5, (TABLE, 128), card(CardBytes::Back(card_table())).1);
            if let Some(r) = rec {
                t.took_records(5, (at, 12), card(CardBytes::Back(r)).1);
            }
            t.sample_with(5, &[(0, true)], (RECORDS, &records), &insts, None, &lookup, &mut read);
        }
        let line = t.line();
        assert!(line.contains("its 8 cells with no entry (-1) 0/0"), "{line}");
        assert!(line.contains("or with radiance 0/0"), "{line}");
        assert!(line.contains("back 1 not back 0 none 2 (of another view than the sample's 1)"), "{line}");
        assert!(line.contains("apart from the card's (another tracer run's, not looked up) 1;"), "{line}");
        assert!(line.contains("no card records to check the hits by: outside 0/0 no entry 0/0 inside geometry 0/0 another zone only 0/0 facing away 0/0 passing dark 0/0 lit 2/2;"), "{line}");
        // A copy from a host copy the slot does not show, or not told.
        let (mut other, _) = card(CardBytes::Lost);
        other.1 = Some(false);
        t.took_table(5, (TABLE, 128), Box::new(other));
        let (mut none, _) = card(CardBytes::Lost);
        none.1 = None;
        t.took_records(5, (RECORDS, 12), Box::new(none));
        assert!(t.line().contains("slot does not show (table, requests, records) 1 0 0, slot not told 0 0 1"));
        // A copy of another picture is not this sample's.
        let (_, table) = card(CardBytes::Back(card_table()));
        t.took_table(4, (TABLE, 128), table);
        t.sample_with(5, &[(0, true)], (RECORDS, &records), &insts, None, &lookup, &mut read);
        assert!(t.line().contains("(no card copy) 1;"));
    }

    /// A card copy not back by the sample: its hits wait, and are looked
    /// up once it is back; one not back in [`MOST_WAIT`] pictures, lost,
    /// or of another size is never looked up.
    #[test]
    fn a_sample_waits_for_the_cards_table() {
        let mut read = cleared_memory();
        let g = geometry();
        let lookup = |_: u64, _: u32| Ok(g);
        let (records, insts) = one_hit();
        let mut t = Lookups::default();
        t.views.seen(&resolve_views(), 5);
        let (handle, table) = card(CardBytes::Waiting);
        t.took_table(5, (TABLE, 128), table);
        let (records_handle, records_card) = card(CardBytes::Waiting);
        t.took_records(5, (RECORDS, 12), records_card);
        t.sample_with(5, &[(0, true)], (RECORDS, &records), &insts, None, &lookup, &mut read);
        t.settle(6);
        let line = t.line();
        assert!(line.contains("back by the sample 0, back later 0, never back (not looked up) 0"), "{line}");
        assert!(line.contains("radiance 0/0"), "{line}");
        *handle.0.lock().unwrap() = CardBytes::Back(card_table());
        *records_handle.0.lock().unwrap() = CardBytes::Back(records.clone());
        t.settle(7);
        let line = t.line();
        assert!(line.contains("back by the sample 0, back later 1, never back (not looked up) 0"), "{line}");
        assert!(line.contains("or with radiance 1/1"), "{line}");
        assert!(line.contains("came back after the sample (rays/with no light): outside 0/0 no entry 0/0 inside geometry 0/0 another zone only 0/0 facing away 0/0 passing dark 0/0 lit 1/1;"), "{line}");
        // Not back in time.
        t.views.seen(&resolve_views(), 20);
        let (_, table) = card(CardBytes::Waiting);
        t.took_table(20, (TABLE, 128), table);
        t.sample_with(20, &[(0, true)], (RECORDS, &records), &insts, None, &lookup, &mut read);
        t.settle(20 + MOST_WAIT - 1);
        assert!(t.line().contains("never back (not looked up) 0,"));
        t.settle(20 + MOST_WAIT);
        let line = t.line();
        assert!(line.contains("never back (not looked up) 1,"), "{line}");
        assert!(line.contains("its 8 cells with no entry (-1) 0/0"), "{line}");
        // Lost, or of another size.
        for b in [CardBytes::Lost, CardBytes::Back(vec![0; 8])] {
            t.views.seen(&resolve_views(), 30);
            let (_, table) = card(b);
            t.took_table(30, (TABLE, 128), table);
            t.sample_with(30, &[(0, true)], (RECORDS, &records), &insts, None, &lookup, &mut read);
            assert!(t.line().contains("never back (not looked up) 1,"));
        }
        // A table of another view than the one the sample finds.
        let (_, table) = card(CardBytes::Back(card_table()));
        t.took_table(30, (TABLE + 4, 128), table);
        t.sample_with(30, &[(0, true)], (RECORDS, &records), &insts, None, &lookup, &mut read);
        assert!(t.line().contains("of another view than the sample's 1;"));
    }

    /// Views seen last in another picture, two tables of the grid's size,
    /// a table past what is read: the sample is not replayed, counted by
    /// why.
    #[test]
    fn samples_not_replayed_are_told_by_why() {
        let mut read = sample_memory(constants());
        let g = geometry();
        let lookup = |_: u64, _: u32| Ok(g);
        let insts = [Some(instance(IDENTITY, 0, 0, 1)), None];
        let records = record(0, 0, 1000, 1000, 0, 0, true);
        let mut t = Lookups::default();
        t.views.seen(&resolve_views(), 4);
        t.sample_with(5, &[(0, false)], (RECORDS, &records), &insts, None, &lookup, &mut read);
        assert!(t.line().contains("a view seen last in another picture 1)"));
        // A resolve of picture 5 that binds no SH keeps picture 4's.
        t.views.seen(&resolve_views()[..4], 5);
        t.sample_with(5, &[(0, false)], (RECORDS, &records), &insts, None, &lookup, &mut read);
        assert!(t.line().contains("a view seen last in another picture 1)"));
        let mut views = resolve_views();
        views.push(seen(700, (0x80_000, 128), 4));
        t.views.seen(&views, 5);
        t.sample_with(5, &[(0, false)], (RECORDS, &records), &insts, None, &lookup, &mut read);
        assert!(t.line().contains("no cell table of the grid's size or two 1,"));
        assert_eq!(range((TABLE, MOST_READ + 1), &mut read), None);
    }

    /// The resolves' and the gather's copies of the IC constants of a
    /// picture: alike, apart past the fields replayed, apart in them, or
    /// not compared (no copy of the picture); once a picture.
    #[test]
    fn the_constants_copies_are_compared() {
        let line = |gather: Vec<u8>, picture: u64| {
            let mut read = sample_memory(gather);
            let mut t = Lookups::default();
            t.gather(Some((GATHER, 2044)), picture);
            t.views.seen(&resolve_views(), 5);
            t.early(5, &mut read);
            t.early(5, &mut read);
            t.line()
        };
        let counts = |a, b, c, d| {
            format!("alike {a} apart {b} apart in the fields replayed (0x58c-0x733) {c} not compared {d}")
        };
        assert!(line(constants(), 5).contains(&counts(1, 0, 0, 0)));
        let mut late = constants();
        late[0x7e0] = 1;
        assert!(line(late, 5).contains(&counts(0, 1, 0, 0)));
        let mut moved = constants();
        moved[0x634] ^= 1;
        assert!(line(moved, 5).contains(&counts(0, 0, 1, 0)));
        assert!(line(constants(), 4).contains(&counts(0, 0, 0, 1)));
    }

    /// A half of `v` (normal values and 0, truncated).
    fn to_half(v: f32) -> u16 {
        if v == 0.0 {
            return 0;
        }
        let b = v.to_bits();
        let e = ((b >> 23) & 0xff) as i32 - 127 + 15;
        ((b >> 16) & 0x8000) as u16 | (e as u16) << 10 | ((b >> 13) & 0x3ff) as u16
    }

    /// The depth test's map: straight down (after the z negation) the
    /// diamond's centre, straight up a corner, the equator the diamond's
    /// edge (|u| + |v| = 1), signs those of x and y.
    #[test]
    fn the_depth_tests_map_is_the_programs() {
        let near = |a: (f32, f32), b: (f32, f32)| (a.0 - b.0).abs() < 1e-4 && (a.1 - b.1).abs() < 1e-4;
        assert!(near(octahedral(0.0, 0.0, -1.0), (0.0, 0.0)));
        assert!(near(octahedral(0.0, 0.0, 1.0), (1.0, 1.0)));
        assert!(near(octahedral(1.0, 0.0, 0.0), (1.0, 0.0)));
        assert!(near(octahedral(-1.0, 0.0, 0.0), (-1.0, 0.0)));
        for k in 0..16 {
            let a = k as f32 * std::f32::consts::PI / 8.0 + 0.1;
            let (u, v) = octahedral(a.cos(), a.sin(), 0.0);
            assert!((u.abs() + v.abs() - 1.0).abs() < 1e-3, "{a}: {u} {v}");
            assert_eq!((u < 0.0, v < 0.0), (a.cos() < 0.0, a.sin() < 0.0));
        }
        // The program's polynomial (its first coefficient s39, set to
        // 0xbccdf082 at 0xdcd8, the rest literals at 0xddf4-0xde20) is
        // (2/pi) atan2(|y|, |x|) to 4e-6: the map is the octahedral one of
        // that angle, (1 - a) r, a r below, 1 - a r, 1 - (1 - a) r above,
        // r = sqrt(1 - |z|). A coefficient 1% off is 2.5e-4 away.
        for i in 0..24 {
            for j in 1..12 {
                let (a, b) = (i as f32 * std::f32::consts::PI / 12.0 + 0.05, j as f32 * std::f32::consts::PI / 12.0);
                let (x, y, z) = (b.sin() * a.cos(), b.sin() * a.sin(), b.cos());
                let angle = 2.0 / std::f32::consts::PI * y.abs().atan2(x.abs());
                let r = (1.0 - z.abs()).sqrt();
                let (u, v) = if z > 0.0 { (1.0 - angle * r, 1.0 - (1.0 - angle) * r) } else { ((1.0 - angle) * r, angle * r) };
                let want = (u.copysign(x), v.copysign(y));
                let got = octahedral(x, y, z);
                assert!((got.0 - want.0).abs() < 2e-5 && (got.1 - want.1).abs() < 2e-5, "{x} {y} {z}: {got:?} {want:?}");
            }
        }
    }

    /// The depth test of a cell against its entry's tile of the atlas: seen
    /// where the atlas's distance (capped at sqrt(3) cells) reaches P', not
    /// where it is short of it, 0, or the splice's miss value; another
    /// entry's tile is not read.
    #[test]
    fn the_depth_test_reads_the_entrys_tile() {
        let mut c = constants();
        // A 30 by 10 atlas: entries 0, 1 and 2 across.
        c[0x6d4..0x6d8].copy_from_slice(&(1.0f32 / 30.0).to_bits().to_le_bytes());
        c[0x6d8..0x6dc].copy_from_slice(&(1.0f32 / 10.0).to_bits().to_le_bytes());
        let grid = Grid::of(&c).unwrap();
        let k = grid.cascades[0];
        // Cell (2, 2, 1) at (6, -2, 4), P' at (5, -3, 3): sqrt 3 apart; the
        // cap is 2 sqrt 3 x 8 / 4 = 6.93.
        let (centre, p) = ([6.0, -2.0, 4.0], [5.0, -3.0, 3.0]);
        let atlas = |v: f32| {
            let mut texels = vec![0u8; 30 * 2 * 10];
            for y in 0..10 {
                for x in 10..20 {
                    let h = to_half(v);
                    texels[y * 60 + 2 * x..y * 60 + 2 * x + 2].copy_from_slice(&h.to_le_bytes());
                }
            }
            Atlas { width: 30, height: 10, pitch: 60, texels }
        };
        let test = |a: &Atlas, entry: u32| {
            let mut texels = [0; TEXEL_KINDS];
            (depth_visible(a, &grid, &k, entry, centre, p, &mut texels), texels)
        };
        assert_eq!(test(&atlas(5.0), 1), (true, [0, 0, 0, 0, 4]));
        assert_eq!(test(&atlas(8.0), 1), (true, [0, 0, 0, 4, 0]));
        assert_eq!(test(&atlas(1.5), 1), (false, [0, 0, 4, 0, 0]));
        assert_eq!(test(&atlas(-1.0), 1), (false, [0, 4, 0, 0, 0]));
        assert_eq!(test(&atlas(0.0), 1), (false, [4, 0, 0, 0, 0]));
        assert_eq!(test(&atlas(5.0), 0), (false, [4, 0, 0, 0, 0]));
        assert_eq!(test(&atlas(5.0), 2), (false, [4, 0, 0, 0, 0]));
        // With the atlas, the lookup counts the cells the test failed.
        let up = Surface { p, n: [0.0, 0.0, 1.0] };
        let mut table = vec![u32::MAX; 32];
        table[cell(2, 2, 1)] = 7 << 17 | 1;
        let looked = look_with(&grid, &u32s(&table), &up, 7, Some(&atlas(0.5)));
        assert_eq!((looked.step, looked.depth_tested, looked.depth_failed, looked.cascade), (Step::Away, 1, 1, Some(0)));
        let looked = look_with(&grid, &u32s(&table), &up, 7, Some(&atlas(5.0)));
        assert_eq!((looked.step, looked.entries.clone(), looked.depth_failed), (Step::Passed, vec![1], 0));
        assert_eq!(look(&grid, &u32s(&table), &up, 7).step, Step::Passed);
    }

    /// A sample paired with one run of the resolves: the hits told by the
    /// card's light before and after them, the written ones looked up again
    /// with the depth test; a sample waits for the light after the
    /// resolves, which may come after it.
    #[test]
    fn a_sample_is_paired_with_the_cards_light() {
        const LIGHT: (u64, u64) = (0xb0_000, 4);
        let g = geometry();
        let lookup = |_: u64, _: u32| Ok(g);
        let (records, insts) = one_hit();
        let lit = 1u32;
        let setup = |t: &mut Lookups, read: &mut dyn FnMut(u64, &mut [u8]) -> bool| {
            t.views.seen(&resolve_views(), 5);
            t.early(5, read);
            t.took_table(5, (TABLE, 128), card(CardBytes::Back(card_table())).1);
            t.tracer_seen(5);
            t.took_records(5, (RECORDS, 12), card(CardBytes::Back(records.clone())).1);
            assert!(t.wants_light_before(5));
            t.took_light_before(5, LIGHT, card(CardBytes::Back(u32s(&[0]))).1);
            assert!(!t.wants_light_before(5));
            assert!(t.wants_light_after(5));
        };
        // Written and lit, no atlas: passing with radiance (title memory's SH).
        let mut read = cleared_memory();
        let mut t = Lookups::default();
        setup(&mut t, &mut read);
        t.took_light_after(5, LIGHT, card(CardBytes::Back(u32s(&[lit]))).1);
        t.sample_with(5, &[(0, true)], (RECORDS, &records), &insts, None, &lookup, &mut read);
        let line = t.line();
        assert!(line.contains("light copies before 1 after 1; samples paired 1 (with the card's SH 0, with the atlas 0; an atlas not of the grid's shape, not used 0), not all back 0"), "{line}");
        assert!(line.contains("all 1/0, light word the same before and after (not written, or written again with the same word: black again) 0/0, word changed 1/0 (slot past the light 0)"), "{line}");
        assert!(line.contains("failed the depth test at every cell that passed the rest 0/0 | 0/0 passing with the SH coefficient 0 zero 0/0 | 0/0 or with radiance 0/0 | 1/0;"), "{line}");
        // The atlas all 0: the depth test fails at every cell.
        let mut t = Lookups::default();
        setup(&mut t, &mut read);
        assert!(t.wants_sh_and_atlas(5));
        assert!(!t.wants_sh_and_atlas(5));
        let shape = AtlasShape { width: 10, height: 10, pitch: 20 };
        t.took_atlas(5, shape, card(CardBytes::Back(vec![0; 200])).1);
        t.took_light_after(5, LIGHT, card(CardBytes::Back(u32s(&[lit]))).1);
        t.sample_with(5, &[(0, true)], (RECORDS, &records), &insts, None, &lookup, &mut read);
        let line = t.line();
        assert!(line.contains("samples paired 1 (with the card's SH 0, with the atlas 1; an atlas not of the grid's shape, not used 0)"), "{line}");
        assert!(line.contains("failed the depth test at every cell that passed the rest 0/0 | 1/0 passing"), "{line}");
        assert!(line.contains("of them failed it 0 | 1;"), "{line}");
        assert!(line.contains("word the same: 0 0/0/0/0/0 1 0/0/0/0/0"), "{line}");
        assert!(line.contains("word changed: 0 4/0/0/0/0 1 0/0/0/0/0"), "{line}");
        // An atlas of another shape than the grid's: not used.
        let mut t = Lookups::default();
        setup(&mut t, &mut read);
        assert!(t.wants_sh_and_atlas(5));
        let shape = AtlasShape { width: 20, height: 10, pitch: 40 };
        t.took_atlas(5, shape, card(CardBytes::Back(vec![0; 400])).1);
        t.took_light_after(5, LIGHT, card(CardBytes::Back(u32s(&[lit]))).1);
        t.sample_with(5, &[(0, true)], (RECORDS, &records), &insts, None, &lookup, &mut read);
        let line = t.line();
        assert!(line.contains("with the atlas 1; an atlas not of the grid's shape, not used 1)"), "{line}");
        assert!(line.contains("of them failed it 0 | 0;"), "{line}");
        assert!(line.contains("or with radiance 0/0 | 1/0;"), "{line}");
        // The light word the same before and after (black again): looked
        // up again all the same, counted apart.
        let mut t = Lookups::default();
        setup(&mut t, &mut read);
        t.took_light_after(5, LIGHT, card(CardBytes::Back(u32s(&[0]))).1);
        t.sample_with(5, &[(0, true)], (RECORDS, &records), &insts, None, &lookup, &mut read);
        let line = t.line();
        assert!(line.contains("all 1/1, light word the same before and after (not written, or written again with the same word: black again) 1/1, word changed 0/0"), "{line}");
        assert!(line.contains("or with radiance 1/1 | 0/0;"), "{line}");
        // The light after the resolves not copied by the sample: the sample
        // waits, and takes it when it comes.
        let mut t = Lookups::default();
        setup(&mut t, &mut read);
        t.sample_with(5, &[(0, true)], (RECORDS, &records), &insts, None, &lookup, &mut read);
        assert!(t.line().contains("samples paired 0"));
        assert!(t.wants_light_after(5));
        let (after, boxed) = card(CardBytes::Waiting);
        t.took_light_after(5, LIGHT, boxed);
        t.settle(6);
        assert!(t.line().contains("samples paired 0"));
        *after.0.lock().unwrap() = CardBytes::Back(u32s(&[lit]));
        t.settle(7);
        let line = t.line();
        assert!(line.contains("back by the sample 0, back later 0"), "{line}");
        assert!(line.contains("samples paired 1"), "{line}");
        assert!(line.contains("or with radiance 0/0 | 1/0;"), "{line}");
        // Never back in MOST_WAIT pictures: replayed unpaired, counted.
        let mut t = Lookups::default();
        setup(&mut t, &mut read);
        t.sample_with(5, &[(0, true)], (RECORDS, &records), &insts, None, &lookup, &mut read);
        t.settle(5 + MOST_WAIT);
        let line = t.line();
        assert!(line.contains("samples paired 0 (with the card's SH 0, with the atlas 0; an atlas not of the grid's shape, not used 0), not all back 1"), "{line}");
        assert!(line.contains("or with radiance 1/1 (entries past the SH"), "{line}");
        assert!(line.contains("or with radiance 0/0 | 0/0;"), "{line}");
    }
}
